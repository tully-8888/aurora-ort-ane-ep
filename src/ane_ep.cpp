// SPDX-License-Identifier: MIT
//
// AppleANE: an ONNX Runtime plugin execution provider for the Apple Neural
// Engine accel node (ABI version 3). Static-shape Conv [+BatchNormalization]
// [+Relu] chains are compiled to one HWX program with mil-hwxc and run
// through DRM_IOCTL_ANE_H16_LOAD / DRM_IOCTL_ANE_H16_EXEC; every other node
// stays with the next execution provider.

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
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
constexpr double kHalfMax = 65504.0;
constexpr size_t kNoInput = SIZE_MAX;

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

OrtStatus* Fail(const OrtApi* ort, const std::string& msg) { return ort->CreateStatus(ORT_EP_FAIL, msg.c_str()); }

// Runs an ABI callback body; an exception (allocation failure) becomes an
// OrtStatus instead of crossing the noexcept boundary.
template <typename F>
OrtStatus* Guard(const OrtApi* ort, F&& body) noexcept {
  try {
    return body();
  } catch (const std::exception& e) {
    return ort->CreateStatus(ORT_EP_FAIL, e.what());
  } catch (...) {
    return ort->CreateStatus(ORT_EP_FAIL, "AppleANE: unknown exception");
  }
}

// Releases ORT-owned temporaries through the API table they came from.
struct OrtRelease {
  const OrtApi* ort;
  void operator()(OrtTensorTypeAndShapeInfo* p) const { ort->ReleaseTensorTypeAndShapeInfo(p); }
  void operator()(OrtKeyValuePairs* p) const { ort->ReleaseKeyValuePairs(p); }
  void operator()(OrtStatus* p) const { ort->ReleaseStatus(p); }
};
template <typename T>
using OrtOwned = std::unique_ptr<T, OrtRelease>;

bool IsFloatType(ONNXTensorElementDataType t) {
  return t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
}

bool Positive32(int64_t v) { return v > 0 && v <= INT_MAX; }

// ---------------------------------------------------------------------------
// Graph helpers, bound to the API table of the runtime that loaded the EP.

struct TensorDesc {
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::vector<int64_t> dims;
};

// A float or float16 tensor as floats, with its raw-bytes digest.
struct FloatTensor {
  std::vector<float> data;
  std::vector<int64_t> dims;
};

struct GraphApi {
  const OrtApi* ort;

  OrtStatus* DescribeValue(const OrtValueInfo* vi, TensorDesc* out, bool* ok) const {
    *ok = false;
    const OrtTypeInfo* ti = nullptr;
    RETURN_IF_STATUS(ort->GetValueInfoTypeInfo(vi, &ti));
    if (!ti) return nullptr;
    ONNXType onnx_type;
    RETURN_IF_STATUS(ort->GetOnnxTypeFromTypeInfo(ti, &onnx_type));
    if (onnx_type != ONNX_TYPE_TENSOR) return nullptr;
    const OrtTensorTypeAndShapeInfo* tsi = nullptr;
    RETURN_IF_STATUS(ort->CastTypeInfoToTensorInfo(ti, &tsi));
    if (!tsi) return nullptr;
    RETURN_IF_STATUS(ort->GetTensorElementType(tsi, &out->type));
    size_t n = 0;
    RETURN_IF_STATUS(ort->GetDimensionsCount(tsi, &n));
    out->dims.assign(n, 0);
    if (n) RETURN_IF_STATUS(ort->GetDimensions(tsi, out->dims.data(), n));
    *ok = true;
    return nullptr;
  }

  std::string ValueName(const OrtValueInfo* vi) const {
    const char* name = nullptr;
    if (!vi) return {};
    OrtOwned<OrtStatus> s(ort->GetValueInfoName(vi, &name), {ort});
    if (s) return {};
    return name ? name : "";
  }

  OrtStatus* NodeInputs(const OrtNode* node, std::vector<const OrtValueInfo*>* out) const {
    size_t n = 0;
    RETURN_IF_STATUS(ort->Node_GetNumInputs(node, &n));
    out->assign(n, nullptr);
    if (n) RETURN_IF_STATUS(ort->Node_GetInputs(node, out->data(), n));
    return nullptr;
  }

  OrtStatus* NodeOutputs(const OrtNode* node, std::vector<const OrtValueInfo*>* out) const {
    size_t n = 0;
    RETURN_IF_STATUS(ort->Node_GetNumOutputs(node, &n));
    out->assign(n, nullptr);
    if (n) RETURN_IF_STATUS(ort->Node_GetOutputs(node, out->data(), n));
    return nullptr;
  }

  OrtStatus* OpType(const OrtNode* node, std::string* op) const {
    const char* t = nullptr;
    const char* d = nullptr;
    RETURN_IF_STATUS(ort->Node_GetOperatorType(node, &t));
    RETURN_IF_STATUS(ort->Node_GetDomain(node, &d));
    const std::string domain = d ? d : "";
    *op = (domain.empty() || domain == "ai.onnx") ? std::string(t ? t : "") : domain + "::" + (t ? t : "");
    return nullptr;
  }

  // The execution provider a higher-priority EP already assigned the node
  // to, empty when the node is free.
  OrtStatus* AssignedEp(const OrtNode* node, std::string* ep) const {
    const char* name = nullptr;
    RETURN_IF_STATUS(ort->Node_GetEpName(node, &name));
    *ep = name ? name : "";
    return nullptr;
  }

  // A tensor value as floats (float or float16 storage); *ok is false for
  // any other element type.
  OrtStatus* ValueFloats(const OrtValue* value, FloatTensor* out, bool* ok) const {
    *ok = false;
    OrtTensorTypeAndShapeInfo* raw_tsi = nullptr;
    RETURN_IF_STATUS(ort->GetTensorTypeAndShape(value, &raw_tsi));
    OrtOwned<OrtTensorTypeAndShapeInfo> tsi(raw_tsi, {ort});
    ONNXTensorElementDataType type;
    size_t n = 0, count = 0;
    RETURN_IF_STATUS(ort->GetTensorElementType(tsi.get(), &type));
    RETURN_IF_STATUS(ort->GetDimensionsCount(tsi.get(), &n));
    out->dims.assign(n, 0);
    if (n) RETURN_IF_STATUS(ort->GetDimensions(tsi.get(), out->dims.data(), n));
    RETURN_IF_STATUS(ort->GetTensorShapeElementCount(tsi.get(), &count));
    const void* raw = nullptr;
    RETURN_IF_STATUS(ort->GetTensorData(value, &raw));
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      const float* f = static_cast<const float*>(raw);
      out->data.assign(f, f + count);
    } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      const uint16_t* hbits = static_cast<const uint16_t*>(raw);
      out->data.resize(count);
      for (size_t i = 0; i < count; ++i) out->data[i] = HalfToFloat(hbits[i]);
    } else {
      return nullptr;
    }
    *ok = true;
    return nullptr;
  }

  // SHA-256 of a float/float16 tensor's element type, shape and bytes, and
  // its data pointer.
  OrtStatus* ValueDigest(const OrtValue* value, std::string* digest, const void** data) const {
    OrtTensorTypeAndShapeInfo* raw_tsi = nullptr;
    RETURN_IF_STATUS(ort->GetTensorTypeAndShape(value, &raw_tsi));
    OrtOwned<OrtTensorTypeAndShapeInfo> tsi(raw_tsi, {ort});
    ONNXTensorElementDataType type;
    size_t n = 0, count = 0;
    RETURN_IF_STATUS(ort->GetTensorElementType(tsi.get(), &type));
    RETURN_IF_STATUS(ort->GetDimensionsCount(tsi.get(), &n));
    std::vector<int64_t> dims(n);
    if (n) RETURN_IF_STATUS(ort->GetDimensions(tsi.get(), dims.data(), n));
    RETURN_IF_STATUS(ort->GetTensorShapeElementCount(tsi.get(), &count));
    if (!IsFloatType(type)) return Fail(ort, "AppleANE: layer parameter is not a float tensor");
    RETURN_IF_STATUS(ort->GetTensorData(value, data));
    const size_t elem = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? 4 : 2;
    Sha256 h;
    const int32_t t = int32_t(type);
    h.Update(&t, sizeof(t));
    const uint64_t rank = n;
    h.Update(&rank, sizeof(rank));
    if (n) h.Update(dims.data(), n * sizeof(int64_t));
    if (count) h.Update(*data, count * elem);
    *digest = h.Hex();
    return nullptr;
  }

  // A constant initializer's value, or null.
  OrtStatus* ConstantValue(const OrtValueInfo* vi, const OrtValue** value) const {
    *value = nullptr;
    if (!vi) return nullptr;
    bool is_const = false;
    RETURN_IF_STATUS(ort->ValueInfo_IsConstantInitializer(vi, &is_const));
    if (!is_const) return nullptr;
    return ort->ValueInfo_GetInitializerValue(vi, value);
  }

  OrtStatus* ConstantFloats(const OrtValueInfo* vi, FloatTensor* out, bool* ok) const {
    *ok = false;
    const OrtValue* value = nullptr;
    RETURN_IF_STATUS(ConstantValue(vi, &value));
    if (!value) return nullptr;
    return ValueFloats(value, out, ok);
  }

  OrtStatus* AttrInts(const OrtNode* node, const char* name, std::vector<int64_t>* out, bool* present) const {
    *present = false;
    const OrtOpAttr* attr = nullptr;
    OrtOwned<OrtStatus> s(ort->Node_GetAttributeByName(node, name, &attr), {ort});
    if (s || !attr) return nullptr;  // ORT_NOT_FOUND: attribute not set
    size_t need = 0;
    OrtOwned<OrtStatus> probe(ort->ReadOpAttr(attr, ORT_OP_ATTR_INTS, nullptr, 0, &need), {ort});
    out->assign(need / sizeof(int64_t), 0);
    if (need) RETURN_IF_STATUS(ort->ReadOpAttr(attr, ORT_OP_ATTR_INTS, out->data(), need, &need));
    *present = true;
    return nullptr;
  }

  OrtStatus* AttrInt(const OrtNode* node, const char* name, int64_t def, int64_t* out) const {
    *out = def;
    const OrtOpAttr* attr = nullptr;
    OrtOwned<OrtStatus> s(ort->Node_GetAttributeByName(node, name, &attr), {ort});
    if (s || !attr) return nullptr;
    size_t got = 0;
    return ort->ReadOpAttr(attr, ORT_OP_ATTR_INT, out, sizeof(*out), &got);
  }

  OrtStatus* AttrFloat(const OrtNode* node, const char* name, float def, float* out) const {
    *out = def;
    const OrtOpAttr* attr = nullptr;
    OrtOwned<OrtStatus> s(ort->Node_GetAttributeByName(node, name, &attr), {ort});
    if (s || !attr) return nullptr;
    size_t got = 0;
    return ort->ReadOpAttr(attr, ORT_OP_ATTR_FLOAT, out, sizeof(*out), &got);
  }

  OrtStatus* AttrString(const OrtNode* node, const char* name, const std::string& def, std::string* out) const {
    *out = def;
    const OrtOpAttr* attr = nullptr;
    OrtOwned<OrtStatus> s(ort->Node_GetAttributeByName(node, name, &attr), {ort});
    if (s || !attr) return nullptr;
    size_t need = 0;
    OrtOwned<OrtStatus> probe(ort->ReadOpAttr(attr, ORT_OP_ATTR_STRING, nullptr, 0, &need), {ort});
    std::string buf(need, '\0');
    if (need) RETURN_IF_STATUS(ort->ReadOpAttr(attr, ORT_OP_ATTR_STRING, buf.data(), need, &need));
    while (!buf.empty() && buf.back() == '\0') buf.pop_back();
    *out = buf;
    return nullptr;
  }

  OrtStatus* Consumers(const OrtValueInfo* vi, std::vector<const OrtNode*>* out) const {
    size_t n = 0;
    RETURN_IF_STATUS(ort->ValueInfo_GetValueNumConsumers(vi, &n));
    out->assign(n, nullptr);
    std::vector<int64_t> idx(n);
    if (n) RETURN_IF_STATUS(ort->ValueInfo_GetValueConsumers(vi, out->data(), idx.data(), n));
    return nullptr;
  }
};

// ---------------------------------------------------------------------------
// Conv [+BN] [+Relu] layers

// The initializers a layer's parameters come from, so the program can be
// rebuilt from the tensors the session actually supplies.
struct LayerParams {
  const OrtValueInfo* w = nullptr;
  const OrtValueInfo* b = nullptr;           // optional
  const OrtValueInfo* bn[4] = {};            // scale, B, mean, var when BN is folded
  float eps = 1e-5f;
  bool has_bn = false;
};

struct ParsedConv {
  ConvLayer layer;
  std::vector<float> w, b;  // float, folded later
  std::vector<int64_t> wdims;
  LayerParams params;
  const OrtValueInfo* x = nullptr;
  const OrtValueInfo* y = nullptr;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
};

bool InHalfRange(const std::vector<float>& v) {
  for (float f : v)
    if (!std::isfinite(f) || std::fabs(double(f)) > kHalfMax) return false;
  return true;
}

// Checks conv weights and bias against the parsed geometry.
bool ConvParamsValid(const ParsedConv& pc, const std::vector<int64_t>& wdims, const FloatTensor* bias) {
  if (wdims != pc.wdims) return false;
  if (bias && (bias->dims.size() != 1 || bias->dims[0] != pc.layer.cout)) return false;
  return true;
}

// A finite value that fits fp16 and, unless it is zero, stays nonzero there.
bool FitsHalf(double v) {
  if (!std::isfinite(v) || std::fabs(v) > kHalfMax) return false;
  return v == 0 || (FloatToHalf(float(v)) & 0x7fff) != 0;
}

// The four BatchNormalization parameters are [C] vectors for C channels.
bool BnParamsValid(const FloatTensor p[4], int cout) {
  for (int i = 0; i < 4; ++i)
    if (p[i].dims.size() != 1 || p[i].dims[0] != cout || p[i].data.size() != size_t(cout)) return false;
  return true;
}

// Folds y = scale * (x - mean) / sqrt(var + eps) + shift into the conv. The
// conv is changed only when every denominator is positive and every folded
// coefficient fits fp16 without a nonzero one rounding to zero (which would
// erase its contribution); otherwise the BatchNormalization stays unfused.
bool ApplyBatchNorm(ParsedConv* pc, const FloatTensor p[4], float eps) {
  const int cout = pc->layer.cout;
  if (!BnParamsValid(p, cout)) return false;
  const size_t per = pc->w.size() / size_t(cout);
  std::vector<float> w(pc->w.size()), b(static_cast<size_t>(cout));
  for (int o = 0; o < cout; ++o) {
    const double denom = double(p[3].data[o]) + double(eps);
    if (!std::isfinite(denom) || !(denom > 0)) return false;
    const double scale = double(p[0].data[o]) / std::sqrt(denom);
    if (!std::isfinite(scale)) return false;
    for (size_t i = 0; i < per; ++i) {
      const double v = double(pc->w[o * per + i]) * scale;
      if (!FitsHalf(v)) return false;
      w[o * per + i] = float(v);
    }
    const double bias0 = pc->b.empty() ? 0.0 : double(pc->b[o]);
    const double v = (bias0 - double(p[2].data[o])) * scale + double(p[1].data[o]);
    if (!FitsHalf(v)) return false;
    b[o] = float(v);
  }
  pc->w.swap(w);
  pc->b.swap(b);
  return true;
}

// The engine pads SAME the TensorFlow way: total = max((out-1)*s + k - in, 0),
// begin = total / 2, end = total - begin, out = ceil(in / s).
OrtStatus* ParseConv(const GraphApi& g, const OrtNode* node, ParsedConv* pc, std::string* why) {
  std::vector<const OrtValueInfo*> ins, outs;
  RETURN_IF_STATUS(g.NodeInputs(node, &ins));
  RETURN_IF_STATUS(g.NodeOutputs(node, &outs));
  if (ins.size() < 2 || ins.size() > 3 || outs.size() != 1 || !ins[0] || !ins[1] || !outs[0]) {
    *why = "Conv arity";
    return nullptr;
  }
  TensorDesc xd, yd;
  bool ok = false;
  RETURN_IF_STATUS(g.DescribeValue(ins[0], &xd, &ok));
  if (!ok) return *why = "Conv input type unknown", nullptr;
  RETURN_IF_STATUS(g.DescribeValue(outs[0], &yd, &ok));
  if (!ok) return *why = "Conv output type unknown", nullptr;
  if (!IsFloatType(xd.type) || yd.type != xd.type) return *why = "Conv dtype not float/float16", nullptr;
  if (xd.dims.size() != 4 || yd.dims.size() != 4) return *why = "Conv not 2D", nullptr;
  for (int i = 0; i < 4; ++i)
    if (!Positive32(xd.dims[i]) || !Positive32(yd.dims[i])) return *why = "Conv shape not static", nullptr;
  if (xd.dims[0] != 1) return *why = "batch != 1", nullptr;

  bool is_init = false;
  RETURN_IF_STATUS(g.ort->ValueInfo_IsConstantInitializer(ins[0], &is_init));
  if (is_init) return *why = "Conv input is a constant", nullptr;

  FloatTensor wt, bt;
  RETURN_IF_STATUS(g.ConstantFloats(ins[1], &wt, &ok));
  if (!ok || wt.dims.size() != 4) return *why = "Conv weight not a constant float tensor", nullptr;
  for (int64_t d : wt.dims)
    if (!Positive32(d)) return *why = "Conv weight shape", nullptr;
  const bool has_bias = ins.size() == 3 && ins[2];
  if (has_bias) {
    RETURN_IF_STATUS(g.ConstantFloats(ins[2], &bt, &ok));
    if (!ok || bt.dims.size() != 1 || bt.dims[0] != wt.dims[0]) return *why = "Conv bias not constant", nullptr;
  }

  int64_t group = 1;
  RETURN_IF_STATUS(g.AttrInt(node, "group", 1, &group));
  std::vector<int64_t> strides{1, 1}, dil{1, 1}, pads{0, 0, 0, 0}, ks;
  bool present;
  RETURN_IF_STATUS(g.AttrInts(node, "strides", &strides, &present));
  if (!present) strides = {1, 1};
  RETURN_IF_STATUS(g.AttrInts(node, "dilations", &dil, &present));
  if (!present) dil = {1, 1};
  RETURN_IF_STATUS(g.AttrInts(node, "pads", &pads, &present));
  if (!present) pads = {0, 0, 0, 0};
  RETURN_IF_STATUS(g.AttrInts(node, "kernel_shape", &ks, &present));
  std::string auto_pad;
  RETURN_IF_STATUS(g.AttrString(node, "auto_pad", "NOTSET", &auto_pad));

  const int64_t cin = xd.dims[1], H = xd.dims[2], W = xd.dims[3];
  const int64_t cout = wt.dims[0], kh = wt.dims[2], kw = wt.dims[3];
  if (strides.size() != 2 || dil.size() != 2 || pads.size() != 4) return *why = "Conv attribute rank", nullptr;
  if (present && (ks.size() != 2 || ks[0] != kh || ks[1] != kw)) return *why = "kernel_shape mismatch", nullptr;
  if (kh != kw) return *why = "non-square kernel", nullptr;
  if (!Positive32(strides[0]) || strides[0] != strides[1]) return *why = "stride not positive and square", nullptr;
  if (dil[0] != 1 || dil[1] != 1) return *why = "dilation", nullptr;
  if (!Positive32(group) || cin % group || wt.dims[1] != cin / group) return *why = "group shape", nullptr;
  if (!(group == 1 || (group == cin && cout == cin))) return *why = "grouped (non-depthwise) conv", nullptr;
  if (yd.dims[1] != cout) return *why = "Conv output channels", nullptr;
  size_t wcount = 1;
  for (int64_t d : wt.dims)
    if (__builtin_mul_overflow(wcount, size_t(d), &wcount)) return *why = "Conv weight too large", nullptr;
  if (wcount != wt.data.size()) return *why = "Conv weight size", nullptr;
  if (!InHalfRange(wt.data) || (has_bias && !InHalfRange(bt.data)))
    return *why = "Conv parameters outside the fp16 range", nullptr;

  // All operands are positive and at most INT_MAX, so nothing below can
  // overflow int64: (out - 1) * s <= in - 1.
  const int64_t s = strides[0], k = kh;
  const int64_t in_hw[2] = {H, W};
  int64_t eff[4];
  for (int a = 0; a < 2; ++a) {
    const int64_t out = in_hw[a] / s + (in_hw[a] % s != 0);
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
  pc->w = std::move(wt.data);
  pc->b = std::move(bt.data);
  pc->wdims = wt.dims;
  pc->params.w = ins[1];
  pc->params.b = has_bias ? ins[2] : nullptr;
  pc->x = ins[0];
  pc->y = outs[0];
  pc->type = xd.type;
  return nullptr;
}

// Folds an inference-mode BatchNormalization that reads the conv's result.
OrtStatus* FoldBatchNorm(const GraphApi& g, const OrtNode* bn, ParsedConv* pc, bool* ok) {
  *ok = false;
  std::vector<const OrtValueInfo*> ins, outs;
  RETURN_IF_STATUS(g.NodeInputs(bn, &ins));
  RETURN_IF_STATUS(g.NodeOutputs(bn, &outs));
  if (ins.size() != 5 || !ins[0] || outs.empty() || !outs[0]) return nullptr;
  if (g.ValueName(ins[0]) != g.ValueName(pc->y)) return nullptr;
  for (size_t i = 1; i < outs.size(); ++i)
    if (outs[i] && !g.ValueName(outs[i]).empty()) return nullptr;  // training outputs
  int64_t training = 0, spatial = 1;
  RETURN_IF_STATUS(g.AttrInt(bn, "training_mode", 0, &training));
  if (training) return nullptr;
  RETURN_IF_STATUS(g.AttrInt(bn, "spatial", 1, &spatial));  // opset < 9
  if (spatial != 1) return nullptr;
  float eps = 1e-5f;
  RETURN_IF_STATUS(g.AttrFloat(bn, "epsilon", 1e-5f, &eps));
  FloatTensor p[4];
  for (int i = 0; i < 4; ++i) {
    bool c = false;
    RETURN_IF_STATUS(g.ConstantFloats(ins[1 + i], &p[i], &c));
    if (!c) return nullptr;
  }
  if (!ApplyBatchNorm(pc, p, eps)) return nullptr;
  pc->params.has_bn = true;
  pc->params.eps = eps;
  for (int i = 0; i < 4; ++i) pc->params.bn[i] = ins[1 + i];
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

// Starting at a free Conv, absorb a BatchNormalization and a Relu that are
// the sole consumers of the value before them and that no other execution
// provider has taken.
OrtStatus* GrowLayer(const GraphApi& g, const OrtNode* conv, GraphLayer* gl, bool* ok, std::string* why) {
  *ok = false;
  std::string ep;
  RETURN_IF_STATUS(g.AssignedEp(conv, &ep));
  if (!ep.empty()) return *why = "assigned to " + ep, nullptr;
  RETURN_IF_STATUS(ParseConv(g, conv, &gl->pc, why));
  if (!gl->pc.x) return nullptr;
  gl->nodes = {conv};
  for (const char* next : {"BatchNormalization", "Relu"}) {
    bool is_out = false;
    RETURN_IF_STATUS(g.ort->ValueInfo_IsGraphOutput(gl->pc.y, &is_out));
    if (is_out) break;
    std::vector<const OrtNode*> cons;
    RETURN_IF_STATUS(g.Consumers(gl->pc.y, &cons));
    if (cons.size() != 1 || !cons[0]) break;
    RETURN_IF_STATUS(g.AssignedEp(cons[0], &ep));
    if (!ep.empty()) break;
    std::string op;
    RETURN_IF_STATUS(g.OpType(cons[0], &op));
    if (op == "BatchNormalization" && std::strcmp(next, "BatchNormalization") == 0) {
      bool folded = false;
      RETURN_IF_STATUS(FoldBatchNorm(g, cons[0], &gl->pc, &folded));
      if (!folded) break;
      gl->nodes.push_back(cons[0]);
    } else if (op == "Relu" && std::strcmp(next, "Relu") == 0) {
      std::vector<const OrtValueInfo*> outs;
      RETURN_IF_STATUS(g.NodeOutputs(cons[0], &outs));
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

// One initializer the program was specialized from: the fused node input
// that carries the session's tensor, and the digest of the tensor the
// current program was built from.
struct KernelParam {
  std::string name;
  size_t input = kNoInput;
  std::string digest;
  const void* data = nullptr;  // data pointer last verified
  FloatTensor fallback;        // the graph tensor, kept only when there is no input
};

// How to rebuild one layer: its geometry and indices into the parameters.
struct LayerRecipe {
  ConvGeometry geometry;
  std::vector<int64_t> wdims;
  int w = -1, b = -1, bn[4] = {-1, -1, -1, -1};
  float eps = 1e-5f;
};

// One layer with the session's parameters in float32, unfused, for the CPU
// path a kernel takes when those parameters cannot run on the engine.
struct CpuLayer {
  ConvGeometry g;
  std::vector<float> w, b;    // b empty: no bias
  std::vector<float> bn[4];   // scale, B, mean, var; empty: no BatchNormalization
  float eps = 1e-5f;
};

struct FusedKernel {
  const OrtApi* ort = nullptr;
  std::string name;
  CompilerConfig cfg;
  DeviceInfo device;
  std::vector<LayerRecipe> recipe;
  std::vector<KernelParam> params;
  bool params_verified = false;
  Package pkg;
  std::unique_ptr<Program> program;  // loaded on the first engine run
  uint32_t in_surface = 0, out_surface = 0;
  bool cpu = false;                  // the session's parameters run on the CPU
  std::vector<CpuLayer> cpu_layers;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  size_t input_index = 0;
  std::mutex mu;
  std::atomic<uint64_t> runs{0};
};

// Loads k's package on the device, replacing any program k holds; the old
// one is unloaded first so a kernel never needs two program records.
OrtStatus* LoadProgram(FusedKernel* k) {
  k->program.reset();
  std::string msg;
  std::unique_ptr<Program> program = Program::Load(k->device, k->pkg.hwx, &msg);
  if (!program) return Fail(k->ort, "Load " + k->name + " (" + k->pkg.dir + "): " + msg);
  bool have_in = false, have_out = false;
  uint32_t in_surface = 0, out_surface = 0;
  for (uint32_t s = 0; s < program->surface_count(); ++s) {
    if (program->is_output(s)) {
      out_surface = s;
      have_out = true;
    } else if (!have_in) {
      in_surface = s;
      have_in = true;
    } else {
      return Fail(k->ort, k->name + ": program has more than one input surface");
    }
  }
  size_t in_end = 0, out_end = 0;
  if (!have_in || !have_out || !SurfaceExtent(k->pkg.input, &in_end) || !SurfaceExtent(k->pkg.output, &out_end) ||
      program->surface_size(in_surface) < in_end || program->surface_size(out_surface) < out_end)
    return Fail(k->ort, k->name + ": loaded surfaces do not match the package layout");
  k->program = std::move(program);
  k->in_surface = in_surface;
  k->out_surface = out_surface;
  Log("%s: loaded, %s surfaces, cache %s", k->name.c_str(), k->program->mapped() ? "mapped" : "copied",
      k->pkg.key.substr(0, 16).c_str());
  return nullptr;
}

// One unfused Conv [+BatchNormalization] [+Relu] in float32, NCHW, batch 1,
// padded SAME_UPPER like the engine layer it replaces.
void ConvOnCpu(const CpuLayer& L, const std::vector<float>& x, std::vector<float>* y) {
  const ConvGeometry& g = L.g;
  const int k = g.kernel, s = g.stride, cig = g.cin / g.groups, cog = g.cout / g.groups;
  const int top = std::max((g.out_h - 1) * s + k - g.in_h, 0) / 2;
  const int left = std::max((g.out_w - 1) * s + k - g.in_w, 0) / 2;
  const size_t in_plane = size_t(g.in_h) * g.in_w, out_plane = size_t(g.out_h) * g.out_w;
  y->assign(size_t(g.cout) * out_plane, 0.0f);
  for (int o = 0; o < g.cout; ++o) {
    float* yo = y->data() + size_t(o) * out_plane;
    const int first_in = (o / cog) * cig;
    for (int ci = 0; ci < cig; ++ci) {
      const float* xc = x.data() + size_t(first_in + ci) * in_plane;
      const float* wk = L.w.data() + (size_t(o) * cig + ci) * size_t(k) * k;
      for (int kh = 0; kh < k; ++kh)
        for (int kw = 0; kw < k; ++kw) {
          const float wv = wk[kh * k + kw];
          for (int oh = 0; oh < g.out_h; ++oh) {
            const int ih = oh * s + kh - top;
            if (ih < 0 || ih >= g.in_h) continue;
            const float* xr = xc + size_t(ih) * g.in_w;
            float* yr = yo + size_t(oh) * g.out_w;
            for (int ow = 0; ow < g.out_w; ++ow) {
              const int iw = ow * s + kw - left;
              if (iw >= 0 && iw < g.in_w) yr[ow] += wv * xr[iw];
            }
          }
        }
    }
    const float bias = L.b.empty() ? 0.0f : L.b[size_t(o)];
    const bool bn = !L.bn[0].empty();
    const float scale = bn ? L.bn[0][size_t(o)] / std::sqrt(L.bn[3][size_t(o)] + L.eps) : 1.0f;
    const float mean = bn ? L.bn[2][size_t(o)] : 0.0f, shift = bn ? L.bn[1][size_t(o)] : 0.0f;
    for (size_t i = 0; i < out_plane; ++i) {
      float v = yo[i] + bias;
      if (bn) v = (v - mean) * scale + shift;
      if (g.relu) v = std::max(v, 0.0f);
      yo[i] = v;
    }
  }
}

template <typename T>
void PackRows(const T* src, const SurfaceLayout& L, uint8_t* dst) {
  for (int c = 0; c < L.c; ++c)
    for (int h = 0; h < L.h; ++h) {
      const T* s = src + (size_t(c) * L.h + h) * L.w;
      uint16_t* d = reinterpret_cast<uint16_t*>(dst + size_t(c) * L.plane + size_t(h) * L.row);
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
      const uint16_t* s = reinterpret_cast<const uint16_t*>(src + size_t(c) * L.plane + size_t(h) * L.row);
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

  // A parameter tensor as floats: the session's input, or the graph copy.
  static OrtStatus* ParamFloats(FusedKernel* k, OrtKernelContext* ctx, int index, FloatTensor* out) {
    KernelParam& p = k->params[size_t(index)];
    if (p.input == kNoInput) {
      *out = p.fallback;
      return nullptr;
    }
    const OrtValue* v = nullptr;
    RETURN_IF_STATUS(k->ort->KernelContext_GetInput(ctx, p.input, &v));
    bool ok = false;
    RETURN_IF_STATUS(GraphApi{k->ort}.ValueFloats(v, out, &ok));
    if (!ok) return Fail(k->ort, k->name + ": parameter " + p.name + " is not a float tensor");
    return nullptr;
  }

  // Rebuilds the program from the parameter tensors the session supplies.
  // Parameters of the claimed shapes that the engine cannot take (outside
  // fp16, a fold that overflows or erases a coefficient, a compiler refusal)
  // switch the kernel to the float32 CPU path instead of failing the run.
  static OrtStatus* Respecialize(FusedKernel* k, OrtKernelContext* ctx) {
    std::vector<ConvLayer> layers;
    std::vector<CpuLayer> cpu;
    std::string reject;
    for (const LayerRecipe& r : k->recipe) {
      CpuLayer c;
      c.g = r.geometry;
      FloatTensor wt, bt, p[4];
      RETURN_IF_STATUS(ParamFloats(k, ctx, r.w, &wt));
      if (r.b >= 0) RETURN_IF_STATUS(ParamFloats(k, ctx, r.b, &bt));
      ParsedConv pc;
      static_cast<ConvGeometry&>(pc.layer) = r.geometry;
      pc.wdims = r.wdims;
      if (!ConvParamsValid(pc, wt.dims, r.b >= 0 ? &bt : nullptr))
        return Fail(k->ort, k->name + ": session Conv parameters do not fit the compiled layer");
      if (r.bn[0] >= 0) {
        for (int i = 0; i < 4; ++i) RETURN_IF_STATUS(ParamFloats(k, ctx, r.bn[i], &p[i]));
        if (!BnParamsValid(p, r.geometry.cout))
          return Fail(k->ort, k->name + ": session BatchNormalization parameters do not fit the compiled layer");
      }
      if (reject.empty()) {
        if (!InHalfRange(wt.data) || (r.b >= 0 && !InHalfRange(bt.data))) {
          reject = "Conv parameters outside the fp16 range";
        } else {
          pc.w = wt.data;
          pc.b = bt.data;
          if (r.bn[0] >= 0 && !ApplyBatchNorm(&pc, p, r.eps)) {
            reject = "BatchNormalization cannot be folded in fp16";
          } else {
            Finalize(&pc);
            layers.push_back(std::move(pc.layer));
          }
        }
      }
      c.w = std::move(wt.data);
      c.b = std::move(bt.data);
      if (r.bn[0] >= 0)
        for (int i = 0; i < 4; ++i) c.bn[i] = std::move(p[i].data);
      c.eps = r.eps;
      cpu.push_back(std::move(c));
    }
    if (reject.empty()) {
      Package pkg;
      std::string msg;
      switch (CompileChain(k->cfg, layers, &pkg, &msg)) {
        case CompileStatus::kOk: {
          k->program.reset();
          k->pkg = std::move(pkg);
          k->cpu = false;
          std::vector<CpuLayer>().swap(k->cpu_layers);
          Log("%s: rebuilt from the session's initializers (cache %s)", k->name.c_str(),
              k->pkg.key.substr(0, 16).c_str());
          return nullptr;
        }
        case CompileStatus::kRefused:
          reject = "compiler refused the program: " + msg;
          break;
        case CompileStatus::kError:
          return Fail(k->ort, "Compile " + k->name + ": " + msg);
      }
    }
    k->program.reset();
    k->cpu = true;
    k->cpu_layers = std::move(cpu);
    Log("%s: the session's initializers run on the CPU (%s)", k->name.c_str(), reject.c_str());
    return nullptr;
  }

  // Confirms the program matches the session's parameter tensors (which
  // OrtApi::AddInitializer can replace), rebuilding it when they differ.
  // After the first run only changed data pointers are hashed again.
  static OrtStatus* VerifyParams(FusedKernel* k, OrtKernelContext* ctx) {
    const GraphApi g{k->ort};
    bool changed = false;
    std::vector<std::pair<std::string, const void*>> seen(k->params.size());
    for (size_t i = 0; i < k->params.size(); ++i) {
      KernelParam& p = k->params[i];
      if (p.input == kNoInput) continue;
      const OrtValue* v = nullptr;
      RETURN_IF_STATUS(k->ort->KernelContext_GetInput(ctx, p.input, &v));
      const void* data = nullptr;
      RETURN_IF_STATUS(k->ort->GetTensorData(v, &data));
      if (k->params_verified && data == p.data) {
        seen[i] = {p.digest, data};
        continue;
      }
      std::string digest;
      RETURN_IF_STATUS(g.ValueDigest(v, &digest, &data));
      if (digest != p.digest) changed = true;
      seen[i] = {digest, data};
    }
    if (changed) RETURN_IF_STATUS(Respecialize(k, ctx));
    for (size_t i = 0; i < k->params.size(); ++i)
      if (k->params[i].input != kNoInput) {
        k->params[i].digest = seen[i].first;
        k->params[i].data = seen[i].second;
      }
    k->params_verified = true;
    return nullptr;
  }

  // Runs the chain on the CPU from the kernel's float32 layers.
  static void RunOnCpu(const FusedKernel* k, const void* src, void* dst) {
    const ConvGeometry& gi = k->cpu_layers.front().g;
    const size_t n = size_t(gi.cin) * gi.in_h * gi.in_w;
    std::vector<float> x(n), y;
    if (k->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      const uint16_t* h = static_cast<const uint16_t*>(src);
      for (size_t i = 0; i < n; ++i) x[i] = HalfToFloat(h[i]);
    } else {
      std::memcpy(x.data(), src, n * sizeof(float));
    }
    for (const CpuLayer& L : k->cpu_layers) {
      ConvOnCpu(L, x, &y);
      x.swap(y);
    }
    if (k->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      uint16_t* h = static_cast<uint16_t*>(dst);
      for (size_t i = 0; i < x.size(); ++i) h[i] = FloatToHalf(x[i]);
    } else {
      std::memcpy(dst, x.data(), x.size() * sizeof(float));
    }
  }

  static OrtStatus* ORT_API_CALL ComputeImpl(OrtNodeComputeInfo*, void* state, OrtKernelContext* ctx) noexcept {
    FusedKernel* k = static_cast<FusedKernel*>(state);
    const OrtApi* ort = k->ort;
    return Guard(ort, [&]() -> OrtStatus* {
      const OrtValue* in = nullptr;
      RETURN_IF_STATUS(ort->KernelContext_GetInput(ctx, k->input_index, &in));
      OrtTensorTypeAndShapeInfo* raw_tsi = nullptr;
      RETURN_IF_STATUS(ort->GetTensorTypeAndShape(in, &raw_tsi));
      OrtOwned<OrtTensorTypeAndShapeInfo> tsi(raw_tsi, {ort});
      ONNXTensorElementDataType type;
      size_t n = 0;
      RETURN_IF_STATUS(ort->GetTensorElementType(tsi.get(), &type));
      RETURN_IF_STATUS(ort->GetDimensionsCount(tsi.get(), &n));
      std::vector<int64_t> dims(n);
      if (n) RETURN_IF_STATUS(ort->GetDimensions(tsi.get(), dims.data(), n));
      if (type != k->type) return Fail(ort, k->name + ": input element type changed");

      std::lock_guard<std::mutex> lock(k->mu);
      RETURN_IF_STATUS(VerifyParams(k, ctx));
      const ConvGeometry& gi = k->recipe.front().geometry;
      const ConvGeometry& go = k->recipe.back().geometry;
      if (dims != std::vector<int64_t>{1, gi.cin, gi.in_h, gi.in_w}) return Fail(ort, k->name + ": input shape changed");
      const void* src = nullptr;
      RETURN_IF_STATUS(ort->GetTensorData(in, &src));
      const int64_t out_dims[4] = {1, go.cout, go.out_h, go.out_w};
      OrtValue* out = nullptr;
      RETURN_IF_STATUS(ort->KernelContext_GetOutput(ctx, 0, out_dims, 4, &out));
      void* dst = nullptr;
      RETURN_IF_STATUS(ort->GetTensorMutableData(out, &dst));
      if (k->cpu) {
        RunOnCpu(k, src, dst);
        k->runs.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      // The first engine run loads the program the parameters selected.
      if (!k->program) RETURN_IF_STATUS(LoadProgram(k));

      const SurfaceLayout& li = k->pkg.input;
      const SurfaceLayout& lo = k->pkg.output;
      uint8_t* in_surface = k->program->data(k->in_surface);
      const uint8_t* out_surface = k->program->data(k->out_surface);
      if (k->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        PackRows(static_cast<const uint16_t*>(src), li, in_surface);
      else
        PackRows(static_cast<const float*>(src), li, in_surface);
      std::string err;
      if (!k->program->Execute(&err)) return Fail(ort, k->name + ": " + err);
      if (k->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        UnpackRows(out_surface, lo, static_cast<uint16_t*>(dst));
      else
        UnpackRows(out_surface, lo, static_cast<float*>(dst));
      k->runs.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    });
  }
};

// ---------------------------------------------------------------------------
// EP

class AneEpFactory;

struct AneEp : OrtEp {
  const OrtApi* ort;
  const OrtEpApi* ep_api;
  AneEpFactory* factory;
  DeviceInfo device;
  CompilerConfig cfg;
  bool context_enable;
  const OrtLogger* logger;
  std::vector<std::shared_ptr<FusedKernel>> kernels;

  AneEp(const OrtApi* api, const OrtEpApi* epapi, AneEpFactory* f, const DeviceInfo& dev, CompilerConfig c,
        bool ctx_enable, const OrtLogger* lg)
      : OrtEp{}, ort(api), ep_api(epapi), factory(f), device(dev), cfg(std::move(c)), context_enable(ctx_enable),
        logger(lg) {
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
    return Guard(self->ort, [&] { return self->GetCapabilityBody(graph, info); });
  }

  OrtStatus* GetCapabilityBody(const OrtGraph* graph, OrtEpGraphSupportInfo* info) {
    const GraphApi g{ort};
    if (context_enable) {
      // EPContext nodes are not emitted yet; ORT rejects a compiled model
      // without them, so leave every node to the next provider.
      Log("ep.context_enable=1: EPContext generation is not supported, claiming no nodes");
      return nullptr;
    }
    size_t n = 0;
    RETURN_IF_STATUS(ort->Graph_GetNumNodes(graph, &n));
    std::vector<const OrtNode*> nodes(n);
    if (n) RETURN_IF_STATUS(ort->Graph_GetNodes(graph, nodes.data(), n));

    std::vector<std::unique_ptr<GraphLayer>> layers;
    std::vector<const OrtNode*> claimed;
    auto is_claimed = [&](const OrtNode* nd) {
      return std::find(claimed.begin(), claimed.end(), nd) != claimed.end();
    };
    for (const OrtNode* node : nodes) {
      std::string op;
      RETURN_IF_STATUS(g.OpType(node, &op));
      if (op != "Conv" || is_claimed(node)) continue;
      auto gl = std::make_unique<GraphLayer>();
      bool ok = false;
      std::string why;
      RETURN_IF_STATUS(GrowLayer(g, node, gl.get(), &ok, &why));
      if (!ok) {
        const char* name = nullptr;
        OrtOwned<OrtStatus> st(ort->Node_GetName(node, &name), {ort});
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
      RETURN_IF_STATUS(ort->ValueInfo_IsGraphOutput(layers[a]->pc.y, &is_out));
      if (is_out) continue;
      std::vector<const OrtNode*> cons;
      RETURN_IF_STATUS(g.Consumers(layers[a]->pc.y, &cons));
      if (cons.size() != 1) continue;
      for (size_t b = 0; b < layers.size(); ++b)
        if (layers[b]->nodes.front() == cons[0] && layers[b]->pc.type == layers[a]->pc.type &&
            g.ValueName(layers[b]->pc.x) == g.ValueName(layers[a]->pc.y)) {
          next[a] = int(b);
          prev[b] = int(a);
        }
    }

    std::vector<std::vector<GraphLayer*>> runs;
    for (size_t i = 0; i < layers.size(); ++i) {
      if (prev[i] != -1) continue;
      std::vector<GraphLayer*> chain;
      for (int j = int(i); j != -1; j = next[j]) chain.push_back(layers[j].get());
      Plan(chain, &runs);
    }

    // Initializers stay inputs of the fused node: the session may replace
    // them (OrtApi::AddInitializer), and Compute checks the program against
    // the tensors it actually receives.
    OrtNodeFusionOptions fusion{};
    fusion.ort_version_supported = ORT_API_VERSION;
    fusion.drop_constant_initializers = false;
    size_t claimed_nodes = 0;
    for (const auto& run : runs) {
      std::vector<const OrtNode*> fused;
      for (auto* gl : run) fused.insert(fused.end(), gl->nodes.begin(), gl->nodes.end());
      RETURN_IF_STATUS(ep_api->EpGraphSupportInfo_AddNodesToFuse(info, fused.data(), fused.size(), &fusion));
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
    OrtStatus* st = Guard(self->ort, [&]() -> OrtStatus* {
      for (size_t g = 0; g < count; ++g) RETURN_IF_STATUS(self->CompileOne(graphs[g], fused[g], &infos[g]));
      return nullptr;
    });
    if (st) {
      for (size_t i = 0; i < count; ++i) {
        delete static_cast<AneNodeComputeInfo*>(infos[i]);
        infos[i] = nullptr;
      }
    }
    return st;
  }

  // Registers the initializer behind vi as a kernel parameter, recording the
  // fused-node input that carries the session's tensor at run time.
  OrtStatus* AddParam(const GraphApi& g, FusedKernel* k, const std::vector<std::string>& fused_inputs,
                      const OrtValueInfo* vi, int* index) {
    const std::string name = g.ValueName(vi);
    for (size_t i = 0; i < k->params.size(); ++i)
      if (k->params[i].name == name) {
        *index = int(i);
        return nullptr;
      }
    KernelParam p;
    p.name = name;
    for (size_t i = 0; i < fused_inputs.size(); ++i)
      if (fused_inputs[i] == name) p.input = i;
    const OrtValue* value = nullptr;
    RETURN_IF_STATUS(g.ConstantValue(vi, &value));
    if (!value) return Fail(ort, k->name + ": parameter " + name + " is not a constant initializer");
    RETURN_IF_STATUS(g.ValueDigest(value, &p.digest, &p.data));
    p.data = nullptr;  // the graph's buffer; Compute verifies the session's
    if (p.input == kNoInput) {
      bool ok = false;
      RETURN_IF_STATUS(g.ValueFloats(value, &p.fallback, &ok));
      if (!ok) return Fail(ort, k->name + ": parameter " + name + " is not a float tensor");
      Log("%s: parameter %s is not a fused-node input; using the graph tensor", k->name.c_str(), name.c_str());
    }
    k->params.push_back(std::move(p));
    *index = int(k->params.size() - 1);
    return nullptr;
  }

  OrtStatus* CompileOne(const OrtGraph* graph, const OrtNode* fused, OrtNodeComputeInfo** info) {
    const GraphApi g{ort};
    size_t n = 0;
    RETURN_IF_STATUS(ort->Graph_GetNumNodes(graph, &n));
    std::vector<const OrtNode*> nodes(n);
    if (n) RETURN_IF_STATUS(ort->Graph_GetNodes(graph, nodes.data(), n));

    // The subgraph holds exactly the nodes GetCapability fused, in order:
    // Conv [BatchNormalization] [Relu], repeated.
    std::vector<ParsedConv> chain;
    for (const OrtNode* node : nodes) {
      std::string op, why;
      RETURN_IF_STATUS(g.OpType(node, &op));
      if (op == "Conv") {
        chain.emplace_back();
        RETURN_IF_STATUS(ParseConv(g, node, &chain.back(), &why));
        if (!chain.back().x) return Fail(ort, "Compile: Conv rejected: " + why);
      } else if (op == "BatchNormalization" && !chain.empty() && !chain.back().params.has_bn &&
                 !chain.back().layer.relu) {
        bool ok = false;
        RETURN_IF_STATUS(FoldBatchNorm(g, node, &chain.back(), &ok));
        if (!ok) return Fail(ort, "Compile: BatchNormalization not foldable");
      } else if (op == "Relu" && !chain.empty() && !chain.back().layer.relu) {
        std::vector<const OrtValueInfo*> ins, outs;
        RETURN_IF_STATUS(g.NodeInputs(node, &ins));
        RETURN_IF_STATUS(g.NodeOutputs(node, &outs));
        if (ins.size() != 1 || outs.size() != 1 || !outs[0] || g.ValueName(ins[0]) != g.ValueName(chain.back().y))
          return Fail(ort, "Compile: Relu does not follow its Conv");
        chain.back().layer.relu = true;
        chain.back().y = outs[0];
      } else {
        return Fail(ort, "Compile: unexpected node " + op);
      }
    }
    if (chain.empty()) return Fail(ort, "Compile: empty subgraph");
    std::vector<ConvLayer> layers;
    for (auto& pc : chain) {
      Finalize(&pc);
      layers.push_back(pc.layer);
    }

    auto k = std::make_shared<FusedKernel>();
    k->ort = ort;
    k->cfg = cfg;
    k->device = device;
    const char* fname = nullptr;
    RETURN_IF_STATUS(ort->Node_GetName(fused, &fname));
    k->name = fname ? fname : "AppleANE_fused";
    k->type = chain.front().type;

    // Locate the activation and the parameters among the fused node's inputs.
    std::vector<const OrtValueInfo*> fins;
    RETURN_IF_STATUS(g.NodeInputs(fused, &fins));
    std::vector<std::string> fnames;
    for (const OrtValueInfo* vi : fins) fnames.push_back(g.ValueName(vi));
    const std::string xname = g.ValueName(chain.front().x);
    bool found = false;
    for (size_t i = 0; i < fnames.size(); ++i)
      if (fnames[i] == xname) {
        k->input_index = i;
        found = true;
      }
    if (!found) return Fail(ort, k->name + ": activation input not found on the fused node");
    for (const ParsedConv& pc : chain) {
      LayerRecipe r;
      r.geometry = static_cast<const ConvGeometry&>(pc.layer);
      r.wdims = pc.wdims;
      RETURN_IF_STATUS(AddParam(g, k.get(), fnames, pc.params.w, &r.w));
      if (pc.params.b) RETURN_IF_STATUS(AddParam(g, k.get(), fnames, pc.params.b, &r.b));
      if (pc.params.has_bn) {
        for (int i = 0; i < 4; ++i) RETURN_IF_STATUS(AddParam(g, k.get(), fnames, pc.params.bn[i], &r.bn[i]));
        r.eps = pc.params.eps;
      }
      k->recipe.push_back(std::move(r));
    }

    // The device load waits for the first run, which may select a different
    // package when the session replaced initializers.
    std::string msg;
    if (CompileChain(k->cfg, layers, &k->pkg, &msg) != CompileStatus::kOk)
      return Fail(ort, "Compile " + k->name + ": " + msg);
    Log("compiled %s: %zu layers, %u tasks, in %dx%dx%d out %dx%dx%d, cache %s", k->name.c_str(), layers.size(),
        k->pkg.tasks, k->pkg.input.c, k->pkg.input.h, k->pkg.input.w, k->pkg.output.c, k->pkg.output.h,
        k->pkg.output.w, k->pkg.key.substr(0, 16).c_str());
    auto compute = std::make_unique<AneNodeComputeInfo>(k);
    kernels.push_back(k);
    *info = compute.release();
    return nullptr;
  }

  static void ORT_API_CALL ReleaseNodeComputeInfosImpl(OrtEp*, OrtNodeComputeInfo** infos, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) delete static_cast<AneNodeComputeInfo*>(infos[i]);
  }
};

class AneEpFactory : public OrtEpFactory {
 public:
  AneEpFactory(const OrtApi* api, const OrtEpApi* ep_api) : OrtEpFactory{}, ort_(api), ep_api_(ep_api) {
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
    if (hw_device_) ep_api_->ReleaseHardwareDevice(hw_device_);
  }

  DeviceInfo device;

 private:
  const OrtApi* ort_;
  const OrtEpApi* ep_api_;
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
    return Guard(self->ort_, [&] { return self->SupportedDevices(ep_devices, max, num); });
  }

  OrtStatus* SupportedDevices(OrtEpDevice** ep_devices, size_t max, size_t* num) {
    const OrtApi* ort = ort_;
    std::string why;
    if (!ProbeDevice(&device, &why)) {
      Log("no ANE device: %s", why.c_str());
      return nullptr;
    }
    const std::string target = CompilerTarget(device.chip);
    if (target.empty() || max < 1) {
      Log("ANE chip H%u is not supported", device.chip);
      return nullptr;
    }
    if (!hw_device_) {
      OrtKeyValuePairs* raw = nullptr;
      ort->CreateKeyValuePairs(&raw);
      OrtOwned<OrtKeyValuePairs> hw_meta(raw, {ort});
      ort->AddKeyValuePair(hw_meta.get(), "device_path", device.path.c_str());
      ort->AddKeyValuePair(hw_meta.get(), "chip_family", ("H" + std::to_string(device.chip)).c_str());
      ort->AddKeyValuePair(hw_meta.get(), "abi_version", std::to_string(device.abi).c_str());
      RETURN_IF_STATUS(ep_api_->CreateHardwareDevice(OrtHardwareDeviceType_NPU, kAppleVendorId, device.chip,
                                                     "Apple", hw_meta.get(), &hw_device_));
    }
    OrtKeyValuePairs* raw = nullptr;
    ort->CreateKeyValuePairs(&raw);
    OrtOwned<OrtKeyValuePairs> ep_meta(raw, {ort});
    ort->AddKeyValuePair(ep_meta.get(), "compiler_target", target.c_str());
    ort->AddKeyValuePair(ep_meta.get(), "device_path", device.path.c_str());
    OrtEpDevice* dev = nullptr;
    RETURN_IF_STATUS(ep_api_->CreateEpDevice(this, hw_device_, ep_meta.get(), nullptr, &dev));
    ep_devices[0] = dev;
    *num = 1;
    Log("device %s H%u ABI %u (accel minor %d)", device.path.c_str(), device.chip, device.abi, device.drm_minor);
    return nullptr;
  }

  // A session config entry, or empty.
  std::string ConfigEntry(const OrtSessionOptions* so, const std::string& key) const {
    int has = 0;
    if (OrtOwned<OrtStatus> s{ort_->HasSessionConfigEntry(so, key.c_str(), &has), {ort_}}; s || !has) return {};
    size_t size = 0;
    OrtOwned<OrtStatus> probe(ort_->GetSessionConfigEntry(so, key.c_str(), nullptr, &size), {ort_});
    std::string v(size, '\0');
    if (OrtOwned<OrtStatus> s{ort_->GetSessionConfigEntry(so, key.c_str(), v.data(), &size), {ort_}}; s) return {};
    while (!v.empty() && v.back() == '\0') v.pop_back();
    return v;
  }

  std::string SessionOption(const OrtSessionOptions* so, const char* key) const {
    for (const char* prefix : {"ep.appleane.", "ep.AppleANE."}) {
      std::string v = ConfigEntry(so, std::string(prefix) + key);
      if (!v.empty()) return v;
    }
    return {};
  }

  static OrtStatus* ORT_API_CALL CreateEpImpl(OrtEpFactory* self_base, const OrtHardwareDevice* const*,
                                              const OrtKeyValuePairs* const*, size_t num_devices,
                                              const OrtSessionOptions* so, const OrtLogger* logger, OrtEp** ep) noexcept {
    auto* self = static_cast<AneEpFactory*>(self_base);
    *ep = nullptr;
    return Guard(self->ort_, [&]() -> OrtStatus* {
      const OrtApi* ort = self->ort_;
      if (num_devices != 1) return Fail(ort, "AppleANE drives exactly one ANE device");
      // An EP that generates EPContext claims no nodes (GetCapability), so it
      // needs no compiler or cache and must not fail for want of them.
      const bool context_enable = self->ConfigEntry(so, "ep.context_enable") == "1";
      if (context_enable) {
        *ep = new AneEp(ort, self->ep_api_, self, self->device, CompilerConfig{}, true, logger);
        return nullptr;
      }
      CompilerConfig cfg;
      cfg.compiler = FindCompiler(self->SessionOption(so, "compiler"));
      if (cfg.compiler.empty())
        return Fail(ort, "mil-hwxc not found: set session option ep.appleane.compiler, $AURORA_ANE_MILHWXC or PATH");
      cfg.cache_dir = self->SessionOption(so, "cache_dir");
      if (cfg.cache_dir.empty()) cfg.cache_dir = DefaultCacheDir();
      if (cfg.cache_dir.empty()) return Fail(ort, "no cache directory: set ep.appleane.cache_dir");
      cfg.target = CompilerTarget(self->device.chip);
      if (cfg.target.empty()) return Fail(ort, "AppleANE: no supported ANE device");
      Log("compiler %s target %s cache %s", cfg.compiler.c_str(), cfg.target.c_str(), cfg.cache_dir.c_str());
      *ep = new AneEp(ort, self->ep_api_, self, self->device, std::move(cfg), false, logger);
      return nullptr;
    });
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
  const OrtApi* ort = api_base->GetApi(ORT_API_VERSION);
  if (!ort) return nullptr;  // older runtime: nothing to offer
  const OrtEpApi* ep_api = ort->GetEpApi();
  if (max_factories < 1) return ort->CreateStatus(ORT_INVALID_ARGUMENT, "no room for the AppleANE factory");
  return Guard(ort, [&]() -> OrtStatus* {
    factories[0] = new AneEpFactory(ort, ep_api);
    *num_factories = 1;
    return nullptr;
  });
}

__attribute__((visibility("default"))) OrtStatus* ReleaseEpFactory(OrtEpFactory* factory) {
  delete static_cast<aurora_ane::AneEpFactory*>(factory);
  return nullptr;
}

}  // extern "C"
