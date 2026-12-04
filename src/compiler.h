// SPDX-License-Identifier: MIT
// CoreML MIL emission, mil-hwxc invocation and the compiled-package cache.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct evp_md_ctx_st;

namespace aurora_ane {

// The shape of one convolution and its epilogue, without parameters.
struct ConvGeometry {
  int cin = 0, cout = 0, kernel = 0, stride = 1, groups = 1;
  int in_h = 0, in_w = 0, out_h = 0, out_w = 0;
  bool relu = false;
};

// One convolution with its folded epilogue, weights already in fp16 bits.
struct ConvLayer : ConvGeometry {
  std::vector<uint16_t> weight;  // [cout][cin/groups][k][k]
  std::vector<uint16_t> bias;    // [cout] or empty
};

// One fp16 surface: element (c, h, w) lives at c * plane + h * row + 2 * w.
struct SurfaceLayout {
  int c = 0, h = 0, w = 0;
  size_t plane = 0, row = 0, allocation = 0;
};

// One past the last byte that element (c-1, h-1, w-1) of the layout touches.
// False when a dimension is not positive, a stride is not fp16-aligned or
// too small for the dimension below it, or the arithmetic overflows.
bool SurfaceExtent(const SurfaceLayout& l, size_t* end);

struct Package {
  std::string key;  // sha256 of compiler identity, target, schedule, MIL, weights
  std::string dir;  // cache directory
  std::vector<uint8_t> hwx;
  SurfaceLayout input, output;
  uint32_t tasks = 0;
};

struct CompilerConfig {
  std::string compiler;   // mil-hwxc path
  std::string cache_dir;  // root, e.g. ~/.cache/aurora-ane-ep
  std::string target;     // H17
};

enum class CompileStatus { kOk, kRefused, kError };

// Resolve the mil-hwxc binary from an explicit option, $AURORA_ANE_MILHWXC,
// then $PATH. Returns an empty string when none is executable.
std::string FindCompiler(const std::string& option);
std::string DefaultCacheDir();

// Emit MIL for a straight conv chain, compile it (per-op for one layer,
// linked for two or more) and load the package, using the cache when the
// same compiler already handled the same program. kRefused carries the
// compiler's own diagnostic in *message.
CompileStatus CompileChain(const CompilerConfig& cfg, const std::vector<ConvLayer>& layers, Package* out,
                           std::string* message);

uint16_t FloatToHalf(float f);
float HalfToFloat(uint16_t h);

// Incremental SHA-256. Every OpenSSL failure throws std::runtime_error, so
// Hex() returns exactly 64 hex digits or does not return.
class Sha256 {
 public:
  Sha256();
  void Update(const void* p, size_t n);
  void Update(const std::string& s);  // length-prefixed
  std::string Hex();

 private:
  struct CtxFree {
    void operator()(evp_md_ctx_st* c) const;
  };
  std::unique_ptr<evp_md_ctx_st, CtxFree> ctx_;
};

}  // namespace aurora_ane
