// SPDX-License-Identifier: MIT
//
// AppleANE: an ONNX Runtime plugin execution provider for the Apple Neural
// Engine accel node (ABI version 3). Static-shape Conv [+BatchNormalization]
// [+Relu] chains are compiled to one HWX program with mil-hwxc and run
// through DRM_IOCTL_ANE_H16_LOAD / DRM_IOCTL_ANE_H16_EXEC; every other node
// stays with the next execution provider.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ane_device.h"
#include "compiler.h"
#include "onnxruntime_c_api.h"

#ifndef AURORA_ANE_EP_VERSION
#define AURORA_ANE_EP_VERSION "0.1.0"
#endif

#define RETURN_IF_STATUS(expr)        \
  do {                                \
    OrtStatus* _status = (expr);      \
    if (_status != nullptr) return _status; \
  } while (0)

namespace aurora_ane {
namespace {

constexpr const char* kEpName = "AppleANE";
constexpr const char* kEpVendor = "Aurora";
constexpr uint32_t kAppleVendorId = 0x106b;

const OrtApi* g_ort = nullptr;
const OrtEpApi* g_ep = nullptr;

bool Verbose() {
  static const bool v = [] {
    const char* e = std::getenv("AURORA_ANE_EP_VERBOSE");
    return e && *e && std::strcmp(e, "0") != 0;
  }();
  return v;
}

void Log(const char* fmt, ...) {
  if (!Verbose()) return;
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "[AppleANE] ");
  std::vfprintf(stderr, fmt, ap);
  std::fprintf(stderr, "\n");
  va_end(ap);
}

OrtStatus* Fail(const std::string& msg) { return g_ort->CreateStatus(ORT_EP_FAIL, msg.c_str()); }

// ---------------------------------------------------------------------------
// Graph helpers

struct TensorDesc {
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::vector<int64_t> dims;
};

OrtStatus* DescribeValue(const OrtValueInfo* vi, TensorDesc* out, bool* ok) {
  *ok = false;
  const OrtTypeInfo* ti = nullptr;
  RETURN_IF_STATUS(g_ort->GetValueInfoTypeInfo(vi, &ti));
  if (!ti) return nullptr;
  ONNXType onnx_type;
  RETURN_IF_STATUS(g_ort->GetOnnxTypeFromTypeInfo(ti, &onnx_type));
  if (onnx_type != ONNX_TYPE_TENSOR) return nullptr;
  const OrtTensorTypeAndShapeInfo* tsi = nullptr;
  RETURN_IF_STATUS(g_ort->CastTypeInfoToTensorInfo(ti, &tsi));
  if (!tsi) return nullptr;
  RETURN_IF_STATUS(g_ort->GetTensorElementType(tsi, &out->type));
  size_t n = 0;
  RETURN_IF_STATUS(g_ort->GetDimensionsCount(tsi, &n));
  out->dims.assign(n, 0);
  if (n) RETURN_IF_STATUS(g_ort->GetDimensions(tsi, out->dims.data(), n));
  *ok = true;
  return nullptr;
}

std::string ValueName(const OrtValueInfo* vi) {
  const char* name = nullptr;
  if (!vi) return {};
  OrtStatus* s = g_ort->GetValueInfoName(vi, &name);
  if (s) {
    g_ort->ReleaseStatus(s);
    return {};
  }
  return name ? name : "";
}

OrtStatus* NodeInputs(const OrtNode* node, std::vector<const OrtValueInfo*>* out) {
  size_t n = 0;
  RETURN_IF_STATUS(g_ort->Node_GetNumInputs(node, &n));
  out->assign(n, nullptr);
  if (n) RETURN_IF_STATUS(g_ort->Node_GetInputs(node, out->data(), n));
  return nullptr;
}

OrtStatus* NodeOutputs(const OrtNode* node, std::vector<const OrtValueInfo*>* out) {
  size_t n = 0;
  RETURN_IF_STATUS(g_ort->Node_GetNumOutputs(node, &n));
  out->assign(n, nullptr);
  if (n) RETURN_IF_STATUS(g_ort->Node_GetOutputs(node, out->data(), n));
  return nullptr;
}

OrtStatus* OpType(const OrtNode* node, std::string* op) {
  const char* t = nullptr;
  const char* d = nullptr;
  RETURN_IF_STATUS(g_ort->Node_GetOperatorType(node, &t));
  RETURN_IF_STATUS(g_ort->Node_GetDomain(node, &d));
  const std::string domain = d ? d : "";
  *op = (domain.empty() || domain == "ai.onnx") ? std::string(t ? t : "") : domain + "::" + (t ? t : "");
  return nullptr;
}

// A constant initializer as floats (float or float16 storage).
OrtStatus* ConstantFloats(const OrtValueInfo* vi, std::vector<float>* data, std::vector<int64_t>* dims,
                          bool* ok) {
  *ok = false;
  if (!vi) return nullptr;
  bool is_const = false;
  RETURN_IF_STATUS(g_ort->ValueInfo_IsConstantInitializer(vi, &is_const));
  if (!is_const) return nullptr;
  const OrtValue* value = nullptr;
  RETURN_IF_STATUS(g_ort->ValueInfo_GetInitializerValue(vi, &value));
  if (!value) return nullptr;
  OrtTensorTypeAndShapeInfo* tsi = nullptr;
  RETURN_IF_STATUS(g_ort->GetTensorTypeAndShape(value, &tsi));
  ONNXTensorElementDataType type;
  size_t n = 0, count = 0;
  OrtStatus* s = g_ort->GetTensorElementType(tsi, &type);
  if (!s) s = g_ort->GetDimensionsCount(tsi, &n);
  if (!s) {
    dims->assign(n, 0);
    if (n) s = g_ort->GetDimensions(tsi, dims->data(), n);
  }
  if (!s) s = g_ort->GetTensorShapeElementCount(tsi, &count);
  g_ort->ReleaseTensorTypeAndShapeInfo(tsi);
  if (s) return s;
  const void* raw = nullptr;
  RETURN_IF_STATUS(g_ort->GetTensorData(value, &raw));
  if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const float* f = static_cast<const float*>(raw);
    data->assign(f, f + count);
  } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    const uint16_t* hbits = static_cast<const uint16_t*>(raw);
    data->resize(count);
    for (size_t i = 0; i < count; ++i) (*data)[i] = HalfToFloat(hbits[i]);
  } else {
    return nullptr;
  }
  *ok = true;
  return nullptr;
}

OrtStatus* AttrInts(const OrtNode* node, const char* name, std::vector<int64_t>* out, bool* present) {
  *present = false;
  const OrtOpAttr* attr = nullptr;
  OrtStatus* s = g_ort->Node_GetAttributeByName(node, name, &attr);
  if (s) {  // ORT_NOT_FOUND: attribute not set
    g_ort->ReleaseStatus(s);
    return nullptr;
  }
  if (!attr) return nullptr;
  size_t need = 0;
  s = g_ort->ReadOpAttr(attr, ORT_OP_ATTR_INTS, nullptr, 0, &need);
  if (s) g_ort->ReleaseStatus(s);
  out->assign(need / sizeof(int64_t), 0);
  if (need) RETURN_IF_STATUS(g_ort->ReadOpAttr(attr, ORT_OP_ATTR_INTS, out->data(), need, &need));
  *present = true;
  return nullptr;
}

OrtStatus* AttrInt(const OrtNode* node, const char* name, int64_t def, int64_t* out) {
  *out = def;
  const OrtOpAttr* attr = nullptr;
  OrtStatus* s = g_ort->Node_GetAttributeByName(node, name, &attr);
  if (s) {
    g_ort->ReleaseStatus(s);
    return nullptr;
  }
  if (!attr) return nullptr;
  size_t got = 0;
  return g_ort->ReadOpAttr(attr, ORT_OP_ATTR_INT, out, sizeof(*out), &got);
}

OrtStatus* AttrFloat(const OrtNode* node, const char* name, float def, float* out) {
  *out = def;
  const OrtOpAttr* attr = nullptr;
  OrtStatus* s = g_ort->Node_GetAttributeByName(node, name, &attr);
  if (s) {
    g_ort->ReleaseStatus(s);
    return nullptr;
  }
  if (!attr) return nullptr;
  size_t got = 0;
  return g_ort->ReadOpAttr(attr, ORT_OP_ATTR_FLOAT, out, sizeof(*out), &got);
}

OrtStatus* AttrString(const OrtNode* node, const char* name, const std::string& def, std::string* out) {
  *out = def;
  const OrtOpAttr* attr = nullptr;
  OrtStatus* s = g_ort->Node_GetAttributeByName(node, name, &attr);
  if (s) {
    g_ort->ReleaseStatus(s);
    return nullptr;
  }
  if (!attr) return nullptr;
  size_t need = 0;
  s = g_ort->ReadOpAttr(attr, ORT_OP_ATTR_STRING, nullptr, 0, &need);
  if (s) g_ort->ReleaseStatus(s);
  std::string buf(need, '\0');
  if (need) RETURN_IF_STATUS(g_ort->ReadOpAttr(attr, ORT_OP_ATTR_STRING, buf.data(), need, &need));
  while (!buf.empty() && buf.back() == '\0') buf.pop_back();
  *out = buf;
  return nullptr;
}

OrtStatus* Consumers(const OrtValueInfo* vi, std::vector<const OrtNode*>* out) {
  size_t n = 0;
  RETURN_IF_STATUS(g_ort->ValueInfo_GetValueNumConsumers(vi, &n));
  out->assign(n, nullptr);
  std::vector<int64_t> idx(n);
  if (n) RETURN_IF_STATUS(g_ort->ValueInfo_GetValueConsumers(vi, out->data(), idx.data(), n));
  return nullptr;
}

bool IsFloatType(ONNXTensorElementDataType t) {
  return t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
}

// ---------------------------------------------------------------------------
// Conv [+BN] [+Relu] layers

struct ParsedConv {
  ConvLayer layer;
  std::vector<float> w, b;  // float, folded later
  const OrtValueInfo* x = nullptr;
  const OrtValueInfo* y = nullptr;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
};

// The engine pads SAME the TensorFlow way: total = max((out-1)*s + k - in, 0),
// begin = total / 2, end = total - begin, out = ceil(in / s).
OrtStatus* ParseConv(const OrtNode* node, ParsedConv* pc, std::string* why) {
  std::vector<const OrtValueInfo*> ins, outs;
  RETURN_IF_STATUS(NodeInputs(node, &ins));
  RETURN_IF_STATUS(NodeOutputs(node, &outs));
  if (ins.size() < 2 || ins.size() > 3 || outs.size() != 1 || !ins[0] || !ins[1] || !outs[0]) {
    *why = "Conv arity";
    return nullptr;
  }
  TensorDesc xd, yd;
  bool ok = false;
  RETURN_IF_STATUS(DescribeValue(ins[0], &xd, &ok));
  if (!ok) return *why = "Conv input type unknown", nullptr;
  RETURN_IF_STATUS(DescribeValue(outs[0], &yd, &ok));
  if (!ok) return *why = "Conv output type unknown", nullptr;
  if (!IsFloatType(xd.type) || yd.type != xd.type) return *why = "Conv dtype not float/float16", nullptr;
  if (xd.dims.size() != 4 || yd.dims.size() != 4) return *why = "Conv not 2D", nullptr;
  for (int i = 0; i < 4; ++i)
    if (xd.dims[i] <= 0 || yd.dims[i] <= 0) return *why = "Conv shape not static", nullptr;
  if (xd.dims[0] != 1) return *why = "batch != 1", nullptr;

  bool is_init = false;
  RETURN_IF_STATUS(g_ort->ValueInfo_IsConstantInitializer(ins[0], &is_init));
  if (is_init) return *why = "Conv input is a constant", nullptr;

  std::vector<int64_t> wdims, bdims;
  RETURN_IF_STATUS(ConstantFloats(ins[1], &pc->w, &wdims, &ok));
  if (!ok || wdims.size() != 4) return *why = "Conv weight not a constant float tensor", nullptr;
  if (ins.size() == 3 && ins[2]) {
    RETURN_IF_STATUS(ConstantFloats(ins[2], &pc->b, &bdims, &ok));
    if (!ok || bdims.size() != 1 || bdims[0] != wdims[0]) return *why = "Conv bias not constant", nullptr;
  }

  int64_t group = 1;
  RETURN_IF_STATUS(AttrInt(node, "group", 1, &group));
  std::vector<int64_t> strides{1, 1}, dil{1, 1}, pads{0, 0, 0, 0}, ks;
  bool present;
  RETURN_IF_STATUS(AttrInts(node, "strides", &strides, &present));
  if (!present) strides = {1, 1};
  RETURN_IF_STATUS(AttrInts(node, "dilations", &dil, &present));
  if (!present) dil = {1, 1};
  RETURN_IF_STATUS(AttrInts(node, "pads", &pads, &present));
  if (!present) pads = {0, 0, 0, 0};
  RETURN_IF_STATUS(AttrInts(node, "kernel_shape", &ks, &present));
  std::string auto_pad;
  RETURN_IF_STATUS(AttrString(node, "auto_pad", "NOTSET", &auto_pad));

  const int64_t cin = xd.dims[1], H = xd.dims[2], W = xd.dims[3];
  const int64_t cout = wdims[0], kh = wdims[2], kw = wdims[3];
  if (strides.size() != 2 || dil.size() != 2 || pads.size() != 4) return *why = "Conv attribute rank", nullptr;
  if (present && (ks.size() != 2 || ks[0] != kh || ks[1] != kw)) return *why = "kernel_shape mismatch", nullptr;
  if (kh != kw) return *why = "non-square kernel", nullptr;
  if (strides[0] != strides[1]) return *why = "non-square stride", nullptr;
  if (dil[0] != 1 || dil[1] != 1) return *why = "dilation", nullptr;
  if (group < 1 || cin % group || wdims[1] != cin / group) return *why = "group shape", nullptr;
  if (!(group == 1 || (group == cin && cout == cin))) return *why = "grouped (non-depthwise) conv", nullptr;
  if (yd.dims[1] != cout) return *why = "Conv output channels", nullptr;

  const int64_t s = strides[0], k = kh;
  const int64_t in_hw[2] = {H, W};
  int64_t eff[4];
  for (int a = 0; a < 2; ++a) {
    const int64_t out = (in_hw[a] + s - 1) / s;
    const int64_t total = std::max<int64_t>((out - 1) * s + k - in_hw[a], 0);
    const int64_t begin = total / 2, end = total - begin;
    if (yd.dims[2 + a] != out) return *why = "output size is not ceil(in/stride)", nullptr;
    if (auto_pad == "SAME_UPPER") {
      eff[a] = begin, eff[a + 2] = end;
    } else if (auto_pad == "SAME_LOWER") {
      eff[a] = end, eff[a + 2] = begin;
    } else if (auto_pad == "VALID") {
      eff[a] = 0, eff[a + 2] = 0;
    } else if (auto_pad == "NOTSET") {
      eff[a] = pads[a], eff[a + 2] = pads[a + 2];
    } else {
      return *why = "auto_pad " + auto_pad, nullptr;
    }
    if (eff[a] != begin || eff[a + 2] != end) return *why = "padding is not SAME_UPPER", nullptr;
  }

  ConvLayer& L = pc->layer;
  L.cin = int(cin);
  L.cout = int(cout);
  L.kernel = int(k);
  L.stride = int(s);
  L.groups = int(group);
  L.in_h = int(H);
  L.in_w = int(W);
  L.out_h = int(yd.dims[2]);
  L.out_w = int(yd.dims[3]);
  pc->x = ins[0];
  pc->y = outs[0];
  pc->type = xd.type;
  return nullptr;
}

// Folds y = scale * (x - mean) / sqrt(var + eps) + shift into the conv.
OrtStatus* FoldBatchNorm(const OrtNode* bn, ParsedConv* pc, bool* ok) {
  *ok = false;
  std::vector<const OrtValueInfo*> ins, outs;
  RETURN_IF_STATUS(NodeInputs(bn, &ins));
  RETURN_IF_STATUS(NodeOutputs(bn, &outs));
  if (ins.size() != 5 || outs.empty() || !outs[0]) return nullptr;
  for (size_t i = 1; i < outs.size(); ++i)
    if (outs[i] && !ValueName(outs[i]).empty()) return nullptr;  // training outputs
  int64_t training = 0;
  RETURN_IF_STATUS(AttrInt(bn, "training_mode", 0, &training));
  if (training) return nullptr;
  float eps = 1e-5f;
  RETURN_IF_STATUS(AttrFloat(bn, "epsilon", 1e-5f, &eps));
  std::vector<float> p[4];
  std::vector<int64_t> d;
  for (int i = 0; i < 4; ++i) {
    bool c = false;
    RETURN_IF_STATUS(ConstantFloats(ins[1 + i], &p[i], &d, &c));
    if (!c || p[i].size() != size_t(pc->layer.cout)) return nullptr;
  }
  const int cout = pc->layer.cout;
  const size_t per = pc->w.size() / cout;
  if (pc->b.empty()) pc->b.assign(cout, 0.f);
  for (int o = 0; o < cout; ++o) {
    const double scale = double(p[0][o]) / std::sqrt(double(p[3][o]) + double(eps));
    for (size_t i = 0; i < per; ++i) pc->w[o * per + i] = float(pc->w[o * per + i] * scale);
    pc->b[o] = float((double(pc->b[o]) - double(p[2][o])) * scale + double(p[1][o]));
  }
  pc->y = outs[0];
  *ok = true;
  return nullptr;
}

void Finalize(ParsedConv* pc) {
  ConvLayer& L = pc->layer;
  L.weight.resize(pc->w.size());
  for (size_t i = 0; i < pc->w.size(); ++i) L.weight[i] = FloatToHalf(pc->w[i]);
  L.bias.clear();
  if (!pc->b.empty()) {
    L.bias.resize(pc->b.size());
    for (size_t i = 0; i < pc->b.size(); ++i) L.bias[i] = FloatToHalf(pc->b[i]);
  }
}

// One layer in the full graph: its nodes, its boundary values, its params.
struct GraphLayer {
  std::vector<const OrtNode*> nodes;
  ParsedConv pc;
};

// Starting at a Conv, absorb a BatchNormalization and a Relu that are the
// sole consumers of the value before them.
OrtStatus* GrowLayer(const OrtNode* conv, GraphLayer* gl, bool* ok, std::string* why) {
  *ok = false;
  RETURN_IF_STATUS(ParseConv(conv, &gl->pc, why));
  if (!gl->pc.x) return nullptr;
  gl->nodes = {conv};
  for (const char* next : {"BatchNormalization", "Relu"}) {
    bool is_out = false;
    RETURN_IF_STATUS(g_ort->ValueInfo_IsGraphOutput(gl->pc.y, &is_out));
    if (is_out) break;
    std::vector<const OrtNode*> cons;
    RETURN_IF_STATUS(Consumers(gl->pc.y, &cons));
    if (cons.size() != 1 || !cons[0]) break;
    std::string op;
    RETURN_IF_STATUS(OpType(cons[0], &op));
    if (op == "BatchNormalization" && std::strcmp(next, "BatchNormalization") == 0) {
      bool folded = false;
      RETURN_IF_STATUS(FoldBatchNorm(cons[0], &gl->pc, &folded));
      if (folded) gl->nodes.push_back(cons[0]);
    } else if (op == "Relu" && std::strcmp(next, "Relu") == 0) {
      std::vector<const OrtValueInfo*> outs;
      RETURN_IF_STATUS(NodeOutputs(cons[0], &outs));
      if (outs.size() != 1 || !outs[0]) break;
      gl->pc.layer.relu = true;
      gl->pc.y = outs[0];
      gl->nodes.push_back(cons[0]);
    }
  }
  Finalize(&gl->pc);
  *ok = true;
  return nullptr;
}

// ---------------------------------------------------------------------------
// Compute

struct FusedKernel {
  std::string name;
  Package pkg;
  std::unique_ptr<Program> program;
  uint32_t in_surface = 0, out_surface = 0;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  size_t input_index = 0;
  std::mutex mu;
  std::atomic<uint64_t> runs{0};
};

template <typename T>
void PackRows(const T* src, const SurfaceLayout& L, uint8_t* dst) {
  for (int c = 0; c < L.c; ++c)
    for (int h = 0; h < L.h; ++h) {
      const T* s = src + (size_t(c) * L.h + h) * L.w;
      uint16_t* d = reinterpret_cast<uint16_t*>(dst + c * L.plane + h * L.row);
      if constexpr (std::is_same_v<T, uint16_t>) {
        std::memcpy(d, s, size_t(L.w) * 2);
      } else {
        _Float16* dh = reinterpret_cast<_Float16*>(d);
        for (int w = 0; w < L.w; ++w) dh[w] = static_cast<_Float16>(s[w]);
      }
    }
}

template <typename T>
void UnpackRows(const uint8_t* src, const SurfaceLayout& L, T* dst) {
  for (int c = 0; c < L.c; ++c)
    for (int h = 0; h < L.h; ++h) {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(src + c * L.plane + h * L.row);
      T* d = dst + (size_t(c) * L.h + h) * L.w;
      if constexpr (std::is_same_v<T, uint16_t>) {
        std::memcpy(d, s, size_t(L.w) * 2);
      } else {
        const _Float16* sh = reinterpret_cast<const _Float16*>(s);
        for (int w = 0; w < L.w; ++w) d[w] = static_cast<float>(sh[w]);
      }
    }
}

struct AneNodeComputeInfo : OrtNodeComputeInfo {
  std::shared_ptr<FusedKernel> kernel;

  explicit AneNodeComputeInfo(std::shared_ptr<FusedKernel> k) : OrtNodeComputeInfo{}, kernel(std::move(k)) {
    ort_version_supported = ORT_API_VERSION;
    CreateState = CreateStateImpl;
    Compute = ComputeImpl;
    ReleaseState = ReleaseStateImpl;
  }

  static OrtStatus* ORT_API_CALL CreateStateImpl(OrtNodeComputeInfo* self, OrtNodeComputeContext*,
                                                 void** state) noexcept {
    *state = static_cast<AneNodeComputeInfo*>(self)->kernel.get();
    return nullptr;
  }
  static void ORT_API_CALL ReleaseStateImpl(OrtNodeComputeInfo*, void*) noexcept {}

  static OrtStatus* ORT_API_CALL ComputeImpl(OrtNodeComputeInfo*, void* state, OrtKernelContext* ctx) noexcept {
    FusedKernel* k = static_cast<FusedKernel*>(state);
    const OrtValue* in = nullptr;
    RETURN_IF_STATUS(g_ort->KernelContext_GetInput(ctx, k->input_index, &in));
    OrtTensorTypeAndShapeInfo* tsi = nullptr;
    RETURN_IF_STATUS(g_ort->GetTensorTypeAndShape(in, &tsi));
    size_t n = 0;
    std::vector<int64_t> dims;
    OrtStatus* s = g_ort->GetDimensionsCount(tsi, &n);
    if (!s) {
      dims.resize(n);
      s = g_ort->GetDimensions(tsi, dims.data(), n);
    }
    g_ort->ReleaseTensorTypeAndShapeInfo(tsi);
    if (s) return s;
    const SurfaceLayout& li = k->pkg.input;
    const SurfaceLayout& lo = k->pkg.output;
    if (dims != std::vector<int64_t>{1, li.c, li.h, li.w}) return Fail(k->name + ": input shape changed");
    const void* src = nullptr;
    RETURN_IF_STATUS(g_ort->GetTensorData(in, &src));
    const int64_t out_dims[4] = {1, lo.c, lo.h, lo.w};
    OrtValue* out = nullptr;
    RETURN_IF_STATUS(g_ort->KernelContext_GetOutput(ctx, 0, out_dims, 4, &out));
    void* dst = nullptr;
    RETURN_IF_STATUS(g_ort->GetTensorMutableData(out, &dst));

    std::lock_guard<std::mutex> lock(k->mu);
    uint8_t* in_surface = k->program->data(k->in_surface);
    const uint8_t* out_surface = k->program->data(k->out_surface);
    if (k->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
      PackRows(static_cast<const uint16_t*>(src), li, in_surface);
    else
      PackRows(static_cast<const float*>(src), li, in_surface);
    std::string err;
    if (!k->program->Execute(&err)) return Fail(k->name + ": " + err);
    if (k->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
      UnpackRows(out_surface, lo, static_cast<uint16_t*>(dst));
    else
      UnpackRows(out_surface, lo, static_cast<float*>(dst));
    k->runs.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
};

// ---------------------------------------------------------------------------
// EP

class AneEpFactory;

struct AneEp : OrtEp {
  AneEpFactory* factory;
  DeviceInfo device;
  CompilerConfig cfg;
  const OrtLogger* logger;
  std::vector<std::shared_ptr<FusedKernel>> kernels;

  AneEp(AneEpFactory* f, const DeviceInfo& dev, CompilerConfig c, const OrtLogger* lg)
      : OrtEp{}, factory(f), device(dev), cfg(std::move(c)), logger(lg) {
    ort_version_supported = ORT_API_VERSION;
    GetName = GetNameImpl;
    GetCapability = GetCapabilityImpl;
    Compile = CompileImpl;
    ReleaseNodeComputeInfos = ReleaseNodeComputeInfosImpl;
  }

  static const char* ORT_API_CALL GetNameImpl(const OrtEp*) noexcept { return kEpName; }

  // Compile a candidate chain; on refusal split it into runs of layers that
  // the compiler accepts on their own and try those.
  void Plan(const std::vector<GraphLayer*>& chain, std::vector<std::vector<GraphLayer*>>* runs) {
    std::vector<ConvLayer> layers;
    for (auto* gl : chain) layers.push_back(gl->pc.layer);
    Package pkg;
    std::string msg;
    CompileStatus st = CompileChain(cfg, layers, &pkg, &msg);
    if (st == CompileStatus::kOk) {
      runs->push_back(chain);
      return;
    }
    Log("chain of %zu layers not compiled (%s)", chain.size(), msg.c_str());
    if (chain.size() == 1) return;
    std::vector<GraphLayer*> run;
    auto flush = [&] {
      if (run.size() == 1) {
        runs->push_back(run);
      } else if (run.size() > 1) {
        if (run.size() < chain.size()) {
          Plan(run, runs);
        } else {  // every layer passes alone but the chain does not: run them one by one
          for (auto* gl : run) runs->push_back({gl});
        }
      }
      run.clear();
    };
    for (auto* gl : chain) {
      Package single;
      std::string why;
      if (CompileChain(cfg, {gl->pc.layer}, &single, &why) == CompileStatus::kOk) {
        run.push_back(gl);
      } else {
        Log("layer %dx%d k%d s%d g%d %dx%d refused: %s", gl->pc.layer.cin, gl->pc.layer.cout,
            gl->pc.layer.kernel, gl->pc.layer.stride, gl->pc.layer.groups, gl->pc.layer.in_h,
            gl->pc.layer.in_w, why.c_str());
        flush();
      }
    }
    flush();
  }

  static OrtStatus* ORT_API_CALL GetCapabilityImpl(OrtEp* self_base, const OrtGraph* graph,
                                                   OrtEpGraphSupportInfo* info) noexcept {
    AneEp* self = static_cast<AneEp*>(self_base);
    size_t n = 0;
    RETURN_IF_STATUS(g_ort->Graph_GetNumNodes(graph, &n));
    std::vector<const OrtNode*> nodes(n);
    if (n) RETURN_IF_STATUS(g_ort->Graph_GetNodes(graph, nodes.data(), n));

    std::vector<std::unique_ptr<GraphLayer>> layers;
    std::vector<const OrtNode*> claimed;
    auto is_claimed = [&](const OrtNode* nd) {
      return std::find(claimed.begin(), claimed.end(), nd) != claimed.end();
    };
    for (const OrtNode* node : nodes) {
      std::string op;
      RETURN_IF_STATUS(OpType(node, &op));
      if (op != "Conv" || is_claimed(node)) continue;
      auto gl = std::make_unique<GraphLayer>();
      bool ok = false;
      std::string why;
      RETURN_IF_STATUS(GrowLayer(node, gl.get(), &ok, &why));
      if (!ok) {
        const char* name = nullptr;
        if (OrtStatus* st = g_ort->Node_GetName(node, &name)) g_ort->ReleaseStatus(st);
        Log("Conv %s left to the next EP: %s", name ? name : "?", why.c_str());
        continue;
      }
      claimed.insert(claimed.end(), gl->nodes.begin(), gl->nodes.end());
      layers.push_back(std::move(gl));
    }
    if (layers.empty()) return nullptr;

    // Link layer B after layer A when A's result feeds only B and is not a
    // graph output: such runs become one linked program.
    std::vector<int> next(layers.size(), -1), prev(layers.size(), -1);
    for (size_t a = 0; a < layers.size(); ++a) {
      bool is_out = false;
      RETURN_IF_STATUS(g_ort->ValueInfo_IsGraphOutput(layers[a]->pc.y, &is_out));
      if (is_out) continue;
      std::vector<const OrtNode*> cons;
      RETURN_IF_STATUS(Consumers(layers[a]->pc.y, &cons));
      if (cons.size() != 1) continue;
      for (size_t b = 0; b < layers.size(); ++b)
        if (layers[b]->nodes.front() == cons[0] && layers[b]->pc.type == layers[a]->pc.type &&
            ValueName(layers[b]->pc.x) == ValueName(layers[a]->pc.y)) {
          next[a] = int(b);
          prev[b] = int(a);
        }
    }

    std::vector<std::vector<GraphLayer*>> runs;
    for (size_t i = 0; i < layers.size(); ++i) {
      if (prev[i] != -1) continue;
      std::vector<GraphLayer*> chain;
      for (int j = int(i); j != -1; j = next[j]) chain.push_back(layers[j].get());
      self->Plan(chain, &runs);
    }

    OrtNodeFusionOptions fusion{};
    fusion.ort_version_supported = ORT_API_VERSION;
    fusion.drop_constant_initializers = true;
    size_t claimed_nodes = 0;
    for (const auto& run : runs) {
      std::vector<const OrtNode*> fused;
      for (auto* gl : run) fused.insert(fused.end(), gl->nodes.begin(), gl->nodes.end());
      RETURN_IF_STATUS(g_ep->EpGraphSupportInfo_AddNodesToFuse(info, fused.data(), fused.size(), &fusion));
      claimed_nodes += fused.size();
      Log("fused %zu layers (%zu nodes) into one ANE program", run.size(), fused.size());
    }
    Log("GetCapability: %zu of %zu nodes on the ANE in %zu programs", claimed_nodes, n, runs.size());
    return nullptr;
  }

  static OrtStatus* ORT_API_CALL CompileImpl(OrtEp* self_base, const OrtGraph** graphs, const OrtNode** fused,
                                             size_t count, OrtNodeComputeInfo** infos, OrtNode** ep_ctx) noexcept {
    AneEp* self = static_cast<AneEp*>(self_base);
    for (size_t i = 0; i < count; ++i) {
      infos[i] = nullptr;
      if (ep_ctx) ep_ctx[i] = nullptr;
    }
    for (size_t g = 0; g < count; ++g) {
      size_t n = 0;
      RETURN_IF_STATUS(g_ort->Graph_GetNumNodes(graphs[g], &n));
      std::vector<const OrtNode*> nodes(n);
      if (n) RETURN_IF_STATUS(g_ort->Graph_GetNodes(graphs[g], nodes.data(), n));

      // The subgraph holds exactly the nodes GetCapability fused, in order:
      // Conv [BatchNormalization] [Relu], repeated.
      std::vector<ParsedConv> chain;
      for (const OrtNode* node : nodes) {
        std::string op, why;
        RETURN_IF_STATUS(OpType(node, &op));
        if (op == "Conv") {
          chain.emplace_back();
          RETURN_IF_STATUS(ParseConv(node, &chain.back(), &why));
          if (!chain.back().x) return Fail("Compile: Conv rejected: " + why);
        } else if (op == "BatchNormalization" && !chain.empty()) {
          bool ok = false;
          RETURN_IF_STATUS(FoldBatchNorm(node, &chain.back(), &ok));
          if (!ok) return Fail("Compile: BatchNormalization not foldable");
        } else if (op == "Relu" && !chain.empty() && !chain.back().layer.relu) {
          std::vector<const OrtValueInfo*> outs;
          RETURN_IF_STATUS(NodeOutputs(node, &outs));
          chain.back().layer.relu = true;
          chain.back().y = outs[0];
        } else {
          return Fail("Compile: unexpected node " + op);
        }
      }
      if (chain.empty()) return Fail("Compile: empty subgraph");
      std::vector<ConvLayer> layers;
      for (auto& pc : chain) {
        Finalize(&pc);
        layers.push_back(pc.layer);
      }

      auto k = std::make_shared<FusedKernel>();
      const char* fname = nullptr;
      RETURN_IF_STATUS(g_ort->Node_GetName(fused[g], &fname));
      k->name = fname ? fname : "AppleANE_fused";
      k->type = chain.front().type;

      std::string msg;
      if (CompileChain(self->cfg, layers, &k->pkg, &msg) != CompileStatus::kOk)
        return Fail("Compile " + k->name + ": " + msg);
      k->program = Program::Load(self->device, k->pkg.hwx, &msg);
      if (!k->program) return Fail("Load " + k->name + " (" + k->pkg.dir + "): " + msg);
      bool have_in = false, have_out = false;
      for (uint32_t s = 0; s < k->program->surface_count(); ++s) {
        if (k->program->is_output(s)) {
          k->out_surface = s;
          have_out = true;
        } else if (!have_in) {
          k->in_surface = s;
          have_in = true;
        } else {
          return Fail(k->name + ": program has more than one input surface");
        }
      }
      if (!have_in || !have_out ||
          k->program->surface_size(k->in_surface) < k->pkg.input.plane * size_t(k->pkg.input.c) ||
          k->program->surface_size(k->out_surface) < k->pkg.output.plane * size_t(k->pkg.output.c))
        return Fail(k->name + ": loaded surfaces do not match the package layout");

      // Locate the activation among the fused node's inputs.
      std::vector<const OrtValueInfo*> fins;
      RETURN_IF_STATUS(NodeInputs(fused[g], &fins));
      const std::string xname = ValueName(chain.front().x);
      bool found = false;
      for (size_t i = 0; i < fins.size(); ++i)
        if (ValueName(fins[i]) == xname) {
          k->input_index = i;
          found = true;
        }
      if (!found) return Fail(k->name + ": activation input not found on the fused node");

      Log("compiled %s: %zu layers, %u tasks, in %dx%dx%d out %dx%dx%d, %s surfaces, cache %s",
          k->name.c_str(), layers.size(), k->pkg.tasks, k->pkg.input.c, k->pkg.input.h, k->pkg.input.w,
          k->pkg.output.c, k->pkg.output.h, k->pkg.output.w, k->program->mapped() ? "mapped" : "copied",
          k->pkg.key.substr(0, 16).c_str());
      self->kernels.push_back(k);
      infos[g] = new AneNodeComputeInfo(k);
    }
    return nullptr;
  }

  static void ORT_API_CALL ReleaseNodeComputeInfosImpl(OrtEp*, OrtNodeComputeInfo** infos, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) delete static_cast<AneNodeComputeInfo*>(infos[i]);
  }
};

class AneEpFactory : public OrtEpFactory {
 public:
  AneEpFactory() : OrtEpFactory{} {
    ort_version_supported = ORT_API_VERSION;
    GetName = GetNameImpl;
    GetVendor = GetVendorImpl;
    GetSupportedDevices = GetSupportedDevicesImpl;
    CreateEp = CreateEpImpl;
    ReleaseEp = ReleaseEpImpl;
    GetVendorId = GetVendorIdImpl;
    GetVersion = GetVersionImpl;
    CreateAllocator = CreateAllocatorImpl;
    ReleaseAllocator = ReleaseAllocatorImpl;
    CreateDataTransfer = CreateDataTransferImpl;
    IsStreamAware = IsStreamAwareImpl;
    CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;
  }
  ~AneEpFactory() {
    if (hw_device_) g_ep->ReleaseHardwareDevice(hw_device_);
  }

  DeviceInfo device;

 private:
  OrtHardwareDevice* hw_device_ = nullptr;

  static const char* ORT_API_CALL GetNameImpl(const OrtEpFactory*) noexcept { return kEpName; }
  static const char* ORT_API_CALL GetVendorImpl(const OrtEpFactory*) noexcept { return kEpVendor; }
  static uint32_t ORT_API_CALL GetVendorIdImpl(const OrtEpFactory*) noexcept { return kAppleVendorId; }
  static const char* ORT_API_CALL GetVersionImpl(const OrtEpFactory*) noexcept { return AURORA_ANE_EP_VERSION; }

  // ORT's own device discovery does not report the ANE accel node (it is not
  // a PCI device), so the factory probes it and describes it as an NPU.
  static OrtStatus* ORT_API_CALL GetSupportedDevicesImpl(OrtEpFactory* self_base, const OrtHardwareDevice* const*,
                                                         size_t, OrtEpDevice** ep_devices, size_t max,
                                                         size_t* num) noexcept {
    auto* self = static_cast<AneEpFactory*>(self_base);
    *num = 0;
    std::string why;
    if (!ProbeDevice(&self->device, &why)) {
      Log("no ANE device: %s", why.c_str());
      return nullptr;
    }
    const std::string target = CompilerTarget(self->device.chip);
    if (target.empty() || max < 1) {
      Log("ANE chip H%u has no compiler target", self->device.chip);
      return nullptr;
    }
    if (!self->hw_device_) {
      OrtKeyValuePairs* hw_meta = nullptr;
      g_ort->CreateKeyValuePairs(&hw_meta);
      g_ort->AddKeyValuePair(hw_meta, "device_path", self->device.path.c_str());
      g_ort->AddKeyValuePair(hw_meta, "chip_family", ("H" + std::to_string(self->device.chip)).c_str());
      g_ort->AddKeyValuePair(hw_meta, "abi_version", std::to_string(self->device.abi).c_str());
      OrtStatus* s = g_ep->CreateHardwareDevice(OrtHardwareDeviceType_NPU, kAppleVendorId, self->device.chip,
                                                "Apple", hw_meta, &self->hw_device_);
      g_ort->ReleaseKeyValuePairs(hw_meta);
      if (s) return s;
    }
    OrtKeyValuePairs* ep_meta = nullptr;
    g_ort->CreateKeyValuePairs(&ep_meta);
    g_ort->AddKeyValuePair(ep_meta, "compiler_target", target.c_str());
    g_ort->AddKeyValuePair(ep_meta, "device_path", self->device.path.c_str());
    OrtEpDevice* dev = nullptr;
    OrtStatus* s = g_ep->CreateEpDevice(self, self->hw_device_, ep_meta, nullptr, &dev);
    g_ort->ReleaseKeyValuePairs(ep_meta);
    if (s) return s;
    ep_devices[0] = dev;
    *num = 1;
    Log("device %s H%u ABI %u (accel minor %d)", self->device.path.c_str(), self->device.chip, self->device.abi,
        self->device.drm_minor);
    return nullptr;
  }

  static std::string SessionOption(const OrtSessionOptions* so, const char* key) {
    for (const std::string prefix : {"ep.appleane.", "ep.AppleANE."}) {
      const std::string full = prefix + key;
      int has = 0;
      OrtStatus* s = g_ort->HasSessionConfigEntry(so, full.c_str(), &has);
      if (s) {
        g_ort->ReleaseStatus(s);
        continue;
      }
      if (!has) continue;
      size_t size = 0;
      s = g_ort->GetSessionConfigEntry(so, full.c_str(), nullptr, &size);
      if (s) g_ort->ReleaseStatus(s);
      std::string v(size, '\0');
      s = g_ort->GetSessionConfigEntry(so, full.c_str(), v.data(), &size);
      if (s) {
        g_ort->ReleaseStatus(s);
        continue;
      }
      while (!v.empty() && v.back() == '\0') v.pop_back();
      return v;
    }
    return {};
  }

  static OrtStatus* ORT_API_CALL CreateEpImpl(OrtEpFactory* self_base, const OrtHardwareDevice* const*,
                                              const OrtKeyValuePairs* const*, size_t num_devices,
                                              const OrtSessionOptions* so, const OrtLogger* logger, OrtEp** ep) noexcept {
    auto* self = static_cast<AneEpFactory*>(self_base);
    *ep = nullptr;
    if (num_devices != 1) return Fail("AppleANE drives exactly one ANE device");
    CompilerConfig cfg;
    cfg.compiler = FindCompiler(SessionOption(so, "compiler"));
    if (cfg.compiler.empty())
      return Fail("mil-hwxc not found: set session option ep.appleane.compiler, $AURORA_ANE_MILHWXC or PATH");
    cfg.cache_dir = SessionOption(so, "cache_dir");
    if (cfg.cache_dir.empty()) cfg.cache_dir = DefaultCacheDir();
    if (cfg.cache_dir.empty()) return Fail("no cache directory: set ep.appleane.cache_dir");
    cfg.target = CompilerTarget(self->device.chip);
    Log("compiler %s target %s cache %s", cfg.compiler.c_str(), cfg.target.c_str(), cfg.cache_dir.c_str());
    *ep = new AneEp(self, self->device, cfg, logger);
    return nullptr;
  }

  static void ORT_API_CALL ReleaseEpImpl(OrtEpFactory*, OrtEp* ep) noexcept {
    auto* e = static_cast<AneEp*>(ep);
    for (const auto& k : e->kernels) Log("%s ran %llu times", k->name.c_str(), (unsigned long long)k->runs.load());
    delete e;
  }

  static OrtStatus* ORT_API_CALL CreateAllocatorImpl(OrtEpFactory*, const OrtMemoryInfo*, const OrtKeyValuePairs*,
                                                     OrtAllocator** allocator) noexcept {
    *allocator = nullptr;
    return nullptr;
  }
  static void ORT_API_CALL ReleaseAllocatorImpl(OrtEpFactory*, OrtAllocator*) noexcept {}
  static OrtStatus* ORT_API_CALL CreateDataTransferImpl(OrtEpFactory*, OrtDataTransferImpl** dt) noexcept {
    *dt = nullptr;
    return nullptr;
  }
  static bool ORT_API_CALL IsStreamAwareImpl(const OrtEpFactory*) noexcept { return false; }
  static OrtStatus* ORT_API_CALL CreateSyncStreamForDeviceImpl(OrtEpFactory*, const OrtMemoryDevice*,
                                                               const OrtKeyValuePairs*, OrtSyncStreamImpl** stream) noexcept {
    *stream = nullptr;
    return nullptr;
  }
};

}  // namespace
}  // namespace aurora_ane

extern "C" {

__attribute__((visibility("default"))) OrtStatus* CreateEpFactories(const char* /*registered_name*/,
                                                                    const OrtApiBase* api_base,
                                                                    const OrtLogger* /*default_logger*/,
                                                                    OrtEpFactory** factories, size_t max_factories,
                                                                    size_t* num_factories) {
  using namespace aurora_ane;
  *num_factories = 0;
  g_ort = api_base->GetApi(ORT_API_VERSION);
  if (!g_ort) return nullptr;  // older runtime: nothing to offer
  g_ep = g_ort->GetEpApi();
  if (max_factories < 1) return g_ort->CreateStatus(ORT_INVALID_ARGUMENT, "no room for the AppleANE factory");
  factories[0] = new AneEpFactory();
  *num_factories = 1;
  return nullptr;
}

__attribute__((visibility("default"))) OrtStatus* ReleaseEpFactory(OrtEpFactory* factory) {
  delete static_cast<aurora_ane::AneEpFactory*>(factory);
  return nullptr;
}

}  // extern "C"
