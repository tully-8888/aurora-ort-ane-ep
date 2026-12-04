// SPDX-License-Identifier: MIT
// Apple Neural Engine accel node access (ABI version 3: H16_LOAD / H16_EXEC).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aurora_ane {

struct DeviceInfo {
  std::string path;       // /dev/accel/accelN
  uint32_t abi = 0;       // DRM_ANE_ABI_V3
  uint32_t chip = 0;      // DRM_ANE_CHIP_H16 / DRM_ANE_CHIP_H17
  int drm_major = 0;
  int drm_minor = 0;      // >= 1: surface mappings and in-place execution
};

// First accel node whose DRM driver is "ane" and whose GET_CAPS reports
// ABI version 3. Returns false and sets *why when there is none.
bool ProbeDevice(DeviceInfo* out, std::string* why);

// mil-hwxc --target name for an ANE chip family the provider drives (H17),
// empty otherwise.
std::string CompilerTarget(uint32_t chip);

// One __FVMLIB surface of an HWX and the tensor descriptor that names it.
struct HwxSurfaceInfo {
  uint32_t direction = 0;         // 1 input, 2 output
  uint32_t n = 0, c = 0, h = 0, w = 0;
  uint64_t batch = 0, plane = 0, row = 0;  // strides in bytes
  uint64_t element = 0;           // bytes per element
  uint64_t allocation = 0;        // segment size
};

// The four host-built H16_LOAD sections derived from one H16G/H17 HWX, and
// its surfaces in segment order.
struct HwxSections {
  std::vector<uint8_t> generic, operation, procedure, text_properties;
  std::vector<HwxSurfaceInfo> surfaces;
  uint32_t tasks = 0;
};
bool BuildSections(const std::vector<uint8_t>& hwx, HwxSections* out, std::string* err);

// One loaded program on its own file descriptor (H17 firmware accepts one
// program per file). Inputs and the output are reached through mmap'd
// surfaces when the driver offers them, else through copy buffers.
class Program {
 public:
  static std::unique_ptr<Program> Load(const DeviceInfo& dev, const std::vector<uint8_t>& hwx,
                                       std::string* err);
  ~Program();
  Program(const Program&) = delete;
  Program& operator=(const Program&) = delete;

  uint32_t surface_count() const { return static_cast<uint32_t>(surfaces_.size()); }
  size_t surface_size(uint32_t i) const { return surfaces_[i].size; }
  bool is_output(uint32_t i) const { return surfaces_[i].direction == 2; }
  bool mapped() const { return mapped_; }
  // Writable bytes of surface i (an input) and readable bytes (any surface).
  uint8_t* data(uint32_t i) { return surfaces_[i].ptr; }

  bool Execute(std::string* err);

 private:
  Program() = default;
  struct Surface {
    size_t size = 0;
    uint32_t direction = 0;  // 1 input, 2 output
    uint8_t* ptr = nullptr;
    size_t map_len = 0;      // nonzero when ptr is an mmap
    std::vector<uint8_t> copy;
  };
  int fd_ = -1;
  bool mapped_ = false;
  std::vector<Surface> surfaces_;
};

}  // namespace aurora_ane
