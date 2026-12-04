// SPDX-License-Identifier: MIT
//
// Accel node probing, H16_LOAD section building and execution.
//
// H16_LOAD (ABI version 3) takes the HWX plus four sections the host derives
// from it. The layouts used here are interface facts of the kernel/firmware
// contract (drivers/accel/ane, include/uapi/drm/ane_accel.h):
//
//  generic          0x208-byte header {u32 magic 1, u32 version 0x10, ...,
//                   u32 entry count at 0x204}, then one 0x30-byte entry per
//                   buffer: {u32 1, u32 buffer id, u32 type (0 in, 1 out)} at
//                   +0, u32 direction (1 in, 2 out) at +0x10, u64 size at +0x20,
//                   u32 0xffff at +0x28. The output is buffer 4, inputs are 5,
//                   6, ... in HWX segment order; a __DATA scratch segment is a
//                   last input-typed entry with the next id.
//  operation        u32 1, then a 0x40c-byte record whose u32 at +0x08 is the
//                   reference count and whose (u32 slot, u32 tag) pairs start
//                   at +0x0c. Each BAR slot the task stream names binds the
//                   buffer whose base the program descriptor holds for it, the
//                   kernel resource (1007) for __KERN_0, or nothing for a zero
//                   base.
//  procedure        fixed one-procedure form.
//  text properties  one segment spanning __TEXT,__text with the task count.

#include "ane_device.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <set>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "drm/ane_accel.h"

namespace aurora_ane {
namespace {

uint32_t rd32(const uint8_t* b, size_t o) {
  uint32_t v;
  std::memcpy(&v, b + o, 4);
  return v;
}
uint64_t rd64(const uint8_t* b, size_t o) {
  uint64_t v;
  std::memcpy(&v, b + o, 8);
  return v;
}
void wr32(std::vector<uint8_t>& b, size_t o, uint32_t v) { std::memcpy(b.data() + o, &v, 4); }
void wr64(std::vector<uint8_t>& b, size_t o, uint64_t v) { std::memcpy(b.data() + o, &v, 8); }

std::string cstr(const uint8_t* p, size_t max) {
  size_t n = 0;
  while (n < max && p[n]) ++n;
  return std::string(reinterpret_cast<const char*>(p), n);
}

int xioctl(int fd, unsigned long req, void* arg) {
  int r;
  do {
    r = ioctl(fd, req, arg);
  } while (r == -1 && (errno == EINTR || errno == EAGAIN));
  return r;
}

constexpr uint32_t kHwxMagic = 0xbeefface;
constexpr uint32_t kSubtypeH16 = 7;
constexpr uint32_t kSubtypeH17 = 9;
constexpr size_t kGenericHeader = 0x208;
constexpr size_t kGenericEntry = 0x30;
constexpr size_t kOperationRecord = 0x40c;
constexpr size_t kOperationRefsMax = (kOperationRecord - 0x0c) / 8;
constexpr uint32_t kFirstOutputId = 4;

// Register-image byte ranges that a task record may address.
constexpr struct {
  uint32_t lo, hi;
} kRegisterRanges[] = {{0x0000, 0x005c}, {0x4100, 0x41a4}, {0x44d0, 0x44d4},
                       {0x4500, 0x453c}, {0x4900, 0x4930}, {0x4d00, 0x4e44},
                       {0x5100, 0x5154}, {0x5500, 0x5620}, {0x5900, 0x5930}};

bool RegisterValid(uint32_t word) {
  uint32_t byte = word * 4;
  for (const auto& r : kRegisterRanges)
    if (byte >= r.lo && byte < r.hi) return true;
  return false;
}

struct HwxSurface {
  uint64_t vm = 0, allocation = 0;
  uint32_t direction = 0;
  std::string name;
  uint32_t id = 0;
};

}  // namespace

std::string CompilerTarget(uint32_t chip) {
  // H16 firmware accepts one program load per boot (H16_LOAD returns EBUSY
  // afterwards, even once the first file is closed), and every fused
  // partition and session needs its own load, so H16 is not offered.
  switch (chip) {
    case DRM_ANE_CHIP_H17: return "H17";
    default: return {};
  }
}

bool ProbeDevice(DeviceInfo* out, std::string* why) {
  std::vector<std::string> nodes;
  {
    const std::unique_ptr<DIR, int (*)(DIR*)> dir(opendir("/dev/accel"), closedir);
    if (!dir) {
      *why = "no /dev/accel directory";
      return false;
    }
    while (dirent* e = readdir(dir.get()))
      if (std::strncmp(e->d_name, "accel", 5) == 0) nodes.push_back(std::string("/dev/accel/") + e->d_name);
  }
  std::sort(nodes.begin(), nodes.end());
  std::string reasons;
  for (const auto& path : nodes) {
    int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
      reasons += path + ": " + std::strerror(errno) + "; ";
      continue;
    }
    char name[32] = {};
    drm_version ver{};
    ver.name = name;
    ver.name_len = sizeof(name) - 1;
    drm_ane_get_caps caps{};
    bool ok = xioctl(fd, DRM_IOCTL_VERSION, &ver) == 0 && std::strcmp(name, "ane") == 0 &&
              xioctl(fd, DRM_IOCTL_ANE_GET_CAPS, &caps) == 0 && caps.abi_version == DRM_ANE_ABI_V3;
    close(fd);
    if (!ok) {
      reasons += path + ": not an ABI v3 ane node; ";
      continue;
    }
    out->path = path;
    out->abi = caps.abi_version;
    out->chip = caps.chip_family;
    out->drm_major = ver.version_major;
    out->drm_minor = ver.version_minor;
    return true;
  }
  *why = reasons.empty() ? "no accel node" : reasons;
  return false;
}

bool BuildSections(const std::vector<uint8_t>& hwx_vec, HwxSections* out, std::string* err) {
  const uint8_t* hwx = hwx_vec.data();
  const size_t len = hwx_vec.size();
  if (len < 32 || rd32(hwx, 0) != kHwxMagic ||
      (rd32(hwx, 8) != kSubtypeH16 && rd32(hwx, 8) != kSubtypeH17)) {
    *err = "not an H16G or H17 HWX";
    return false;
  }
  const uint32_t subtype = rd32(hwx, 8);
  std::vector<HwxSurface> surfaces;
  bool have_text = false, have_kernel = false, have_scratch = false;
  uint64_t text_size = 0, text_off = 0, kernel_vm = 0, scratch_vm = 0, scratch_size = 0;
  size_t descriptor = 0, descriptor_size = 0;
  struct TensorInfo {
    HwxSurfaceInfo d;
    uint64_t span;
  };
  std::vector<std::pair<std::string, TensorInfo>> tensors;

  size_t pos = 32;
  const uint32_t ncmds = rd32(hwx, 16);
  for (uint32_t c = 0; c < ncmds; ++c) {
    if (pos + 8 > len) {
      *err = "truncated load command";
      return false;
    }
    const uint32_t cmd = rd32(hwx, pos), size = rd32(hwx, pos + 4);
    if (size < 8 || pos + size > len) {
      *err = "truncated load command";
      return false;
    }
    if (cmd == 0x19) {  // segment: 72-byte header, then 80-byte sections
      if (size < 72) {
        *err = "truncated segment command";
        return false;
      }
      const std::string segment = cstr(hwx + pos + 8, 16);
      const uint64_t vmsize = rd64(hwx, pos + 32);
      const uint64_t fileoff = rd64(hwx, pos + 40), filesize = rd64(hwx, pos + 48);
      if (fileoff > len || filesize > len - fileoff) {
        *err = "segment " + segment + " extends past the end of the HWX";
        return false;
      }
      const uint32_t prot = rd32(hwx, pos + 60);
      const uint32_t nsect = rd32(hwx, pos + 64);
      if (pos + 72 + 80ull * nsect > pos + size) {
        *err = "segment sections overrun the command";
        return false;
      }
      for (uint32_t i = 0; i < nsect; ++i) {
        const size_t at = pos + 72 + 80 * i;
        const std::string sect = cstr(hwx + at, 16);
        const uint64_t svm = rd64(hwx, at + 32), ssize = rd64(hwx, at + 40);
        const uint32_t soff = rd32(hwx, at + 48);
        if (segment == "__FVMLIB") {
          if (prot != 1 && prot != 2) {
            *err = "surface segment is neither input nor output";
            return false;
          }
          HwxSurface s;
          s.vm = svm;
          s.allocation = vmsize;
          s.direction = prot;
          surfaces.push_back(s);
        } else if (segment == "__TEXT" && sect == "__text") {
          have_text = true;
          text_size = ssize;
          text_off = soff;
        } else if (segment == "__KERN_0" && sect == "__kern_0") {
          have_kernel = true;
          kernel_vm = svm;
        } else if (segment == "__DATA" && sect == "__bss") {
          if (prot != 3) {
            *err = "scratch segment is not read/write";
            return false;
          }
          have_scratch = true;
          scratch_vm = svm;
          scratch_size = ssize;
        }
      }
    } else if (cmd == 4 && size >= 12 && rd32(hwx, pos + 8) == 4) {
      descriptor = pos;
      descriptor_size = size;
    } else if (cmd == 4 && size >= 0x80 && rd32(hwx, pos + 8) == 3) {
      const uint32_t name_off = rd32(hwx, pos + 0x7c);
      uint64_t span = 0;
      // n, c, h, w at 0x28..0x34; batch, plane and row strides at 0x50,
      // 0x58, 0x60; element bytes at 0x68.
      HwxSurfaceInfo d;
      d.direction = rd32(hwx, pos + 0x14);
      d.n = rd32(hwx, pos + 0x28);
      d.c = rd32(hwx, pos + 0x2c);
      d.h = rd32(hwx, pos + 0x30);
      d.w = rd32(hwx, pos + 0x34);
      d.batch = rd64(hwx, pos + 0x50);
      d.plane = rd64(hwx, pos + 0x58);
      d.row = rd64(hwx, pos + 0x60);
      d.element = rd64(hwx, pos + 0x68);
      if (name_off < size && !__builtin_mul_overflow(uint64_t(d.n), d.batch, &span)) {
        tensors.push_back({cstr(hwx + pos + name_off, size - name_off), {d, span}});
      }
    } else if (cmd == 0x40 && size > 24) {
      const uint64_t vm = rd64(hwx, pos + 16);
      const std::string name = cstr(hwx + pos + 24, size - 24);
      for (auto& s : surfaces)
        if (s.vm == vm) s.name = name;
    }
    pos += size;
  }
  if (!have_text || !descriptor || surfaces.size() < 2) {
    *err = "HWX lacks a task stream, program descriptor or surfaces";
    return false;
  }
  int outputs = 0;
  out->surfaces.clear();
  for (const auto& s : surfaces) {
    const TensorInfo* t = nullptr;
    for (const auto& kv : tensors)
      if (kv.first == s.name) t = &kv.second;
    if (!t || t->d.direction != s.direction || !t->span || t->span > s.allocation) {
      *err = "surface " + s.name + " has no matching tensor";
      return false;
    }
    outputs += s.direction == 2;
    HwxSurfaceInfo info = t->d;
    info.allocation = s.allocation;
    out->surfaces.push_back(info);
  }
  if (outputs != 1) {
    *err = "an H16 program has exactly one output";
    return false;
  }
  if (text_off > len || text_size > len - text_off || text_size < 16 || text_size % 4) {
    *err = "task stream outside the HWX";
    return false;
  }

  // Walk the task stream: count tasks, collect BAR slots the records name.
  const uint8_t* stream = hwx + text_off;
  const size_t slen = text_size;
  const uint32_t first = rd32(stream, 0);
  const bool prologue_ok = subtype == kSubtypeH16 ? first == 1 : (first == 0 || first == 1);
  for (size_t i = 4; i < 16; ++i)
    if (stream[i]) {
      *err = "task stream lacks the prologue of its target";
      return false;
    }
  if (!prologue_ok) {
    *err = "task stream lacks the prologue of its target";
    return false;
  }
  size_t p = 16;
  uint32_t tasks = 0;
  std::set<uint32_t> slots;
  while (p < slen) {
    const uint32_t words = (rd32(stream, p) >> 16) & 0x7ff;
    if (!words) {
      for (size_t i = p; i < p + 16 && i < slen; ++i)
        if (stream[i]) {
          *err = "nonzero padding in the task stream";
          return false;
        }
      p += 16;
      continue;
    }
    const size_t end = p + 4ull * words;
    if (p + 36 > slen) {
      *err = "task overruns the stream";
      return false;
    }
    const uint32_t header = (rd32(stream, p + 32) & 3) == 3 ? 10 : 9;
    if (words < header || end > slen) {
      *err = "task overruns the stream";
      return false;
    }
    size_t rec = p + 4ull * header;
    while (rec < end) {
      const uint32_t h = rd32(stream, rec);
      rec += 4;
      uint32_t count;
      if (h & (1u << 31)) {
        count = 1 + __builtin_popcount((h >> 15) & 0xffff);
      } else {
        count = ((h >> 15) & 0x3f) + 1;
        if (h & (1u << 29)) slots.insert((h >> 23) & 0x3f);
      }
      if (!RegisterValid(h & 0x7fff) || rec + 4ull * count > end) {
        *err = "task record outside the register image";
        return false;
      }
      rec += 4ull * count;
    }
    p = (end + 15) & ~size_t(15);
    ++tasks;
  }
  if (!tasks) {
    *err = "task stream has no task";
    return false;
  }

  // Buffer ids: output 4, inputs 5.. in segment order, scratch last.
  uint32_t next_input = kFirstOutputId + 1;
  for (auto& s : surfaces) s.id = s.direction == 2 ? kFirstOutputId : next_input++;
  struct Entry {
    uint32_t id, direction;
    uint64_t size;
  };
  std::vector<Entry> entries;
  for (const auto& s : surfaces) entries.push_back({s.id, s.direction, s.allocation});
  uint32_t scratch_id = 0;
  if (have_scratch) {
    scratch_id = next_input++;
    entries.push_back({scratch_id, 1, scratch_size});
  }

  out->generic.assign(kGenericHeader + kGenericEntry * entries.size(), 0);
  wr32(out->generic, 0, 1);
  wr32(out->generic, 4, 0x10);
  wr32(out->generic, 0x204, static_cast<uint32_t>(entries.size()));
  for (size_t k = 0; k < entries.size(); ++k) {
    const size_t e = kGenericHeader + kGenericEntry * k;
    wr32(out->generic, e, 1);
    wr32(out->generic, e + 4, entries[k].id);
    wr32(out->generic, e + 8, entries[k].direction - 1);
    wr32(out->generic, e + 0x10, entries[k].direction);
    wr64(out->generic, e + 0x20, entries[k].size);
    wr32(out->generic, e + 0x28, 0xffff);
  }

  std::vector<std::pair<uint32_t, uint32_t>> refs;
  for (uint32_t slot : slots) {
    const size_t at = 0x10ull * (slot + 1);
    if (at + 8 > descriptor_size) {
      *err = "BAR slot outside the program descriptor";
      return false;
    }
    const uint64_t base = rd64(hwx, descriptor + at);
    if (!base) continue;
    uint32_t tag = 0;
    for (const auto& s : surfaces)
      if (s.vm == base) {
        tag = s.id;
        break;
      }
    if (!tag && have_scratch && base == scratch_vm) tag = scratch_id;
    if (!tag && have_kernel && base == kernel_vm) tag = DRM_ANE_H16_RESOURCE_KERNEL;
    if (!tag) {
      *err = "BAR slot " + std::to_string(slot) + " names no surface, scratch or kernel";
      return false;
    }
    refs.push_back({slot, tag});
  }
  if (refs.empty() || refs.size() > kOperationRefsMax) {
    *err = "program binds no buffer through a BAR slot";
    return false;
  }
  out->operation.assign(4 + kOperationRecord, 0);
  wr32(out->operation, 0, 1);
  wr32(out->operation, 4 + 0x08, static_cast<uint32_t>(refs.size()));
  for (size_t j = 0; j < refs.size(); ++j) {
    wr32(out->operation, 4 + 0x0c + 8 * j, refs[j].first);
    wr32(out->operation, 4 + 0x10 + 8 * j, refs[j].second);
  }

  out->procedure.assign(0x38, 0);
  wr32(out->procedure, 0, 1);
  wr32(out->procedure, 4, 0);
  wr64(out->procedure, 8, 0x18);
  wr64(out->procedure, 0x10, 0x20);
  const uint32_t proc_words[8] = {1, 3, 0, 0, 1, 0, 0xffffffff, 4};
  for (int i = 0; i < 8; ++i) wr32(out->procedure, 0x18 + 4 * i, proc_words[i]);

  out->text_properties.assign(0x28, 0);
  wr32(out->text_properties, 0, 1);
  wr32(out->text_properties, 12, tasks);
  wr64(out->text_properties, 0x20, text_size);
  out->tasks = tasks;
  return true;
}

std::unique_ptr<Program> Program::Load(const DeviceInfo& dev, const std::vector<uint8_t>& hwx,
                                       std::string* err) {
  if (CompilerTarget(dev.chip).empty()) {
    *err = "ANE chip H" + std::to_string(dev.chip) + " is not supported";
    return nullptr;
  }
  HwxSections sec;
  if (!BuildSections(hwx, &sec, err)) return nullptr;

  std::unique_ptr<Program> prog(new Program());
  prog->fd_ = open(dev.path.c_str(), O_RDWR | O_CLOEXEC);
  if (prog->fd_ < 0) {
    *err = dev.path + ": " + std::strerror(errno);
    return nullptr;
  }
  drm_ane_h16_section table[DRM_ANE_H16_SECTIONS] = {
      {DRM_ANE_H16_SECTION_GENERIC, uint32_t(sec.generic.size()), uint64_t(uintptr_t(sec.generic.data()))},
      {DRM_ANE_H16_SECTION_OPERATION, uint32_t(sec.operation.size()), uint64_t(uintptr_t(sec.operation.data()))},
      {DRM_ANE_H16_SECTION_PROCEDURE, uint32_t(sec.procedure.size()), uint64_t(uintptr_t(sec.procedure.data()))},
      {DRM_ANE_H16_SECTION_TEXT_PROPERTIES, uint32_t(sec.text_properties.size()),
       uint64_t(uintptr_t(sec.text_properties.data()))},
  };
  drm_ane_h16_load load{};
  load.hwx_ptr = uint64_t(uintptr_t(hwx.data()));
  load.hwx_size = hwx.size();
  load.sections_ptr = uint64_t(uintptr_t(table));
  load.section_count = DRM_ANE_H16_SECTIONS;
  if (xioctl(prog->fd_, DRM_IOCTL_ANE_H16_LOAD, &load) != 0) {
    *err = std::string("DRM_IOCTL_ANE_H16_LOAD: ") + std::strerror(errno);
    return nullptr;
  }
  if (load.surface_count < 2 || load.surface_count > DRM_ANE_H16_SURFACES) {
    *err = "H16_LOAD reported " + std::to_string(load.surface_count) + " surfaces";
    return nullptr;
  }
  prog->mapped_ = dev.drm_minor >= 1;
  const long page = sysconf(_SC_PAGESIZE);
  // Reserved up front: push_back below never reallocates, so it cannot throw
  // between a successful mmap and the Surface that owns it.
  prog->surfaces_.reserve(load.surface_count);
  for (uint32_t i = 0; i < load.surface_count; ++i) {
    Surface s;
    s.size = load.surface_size[i];
    s.direction = load.surface_direction[i];
    if (prog->mapped_) {
      const size_t map_len = (s.size + page - 1) / page * page;
      const int prot = s.direction == 1 ? (PROT_READ | PROT_WRITE) : PROT_READ;
      void* p = mmap(nullptr, map_len, prot, MAP_SHARED, prog->fd_, DRM_ANE_H16_MMAP_OFFSET(i));
      if (p == MAP_FAILED) {
        // Older driver without surface mappings: use copy buffers throughout.
        for (auto& m : prog->surfaces_)
          if (m.map_len) {
            munmap(m.ptr, m.map_len);
            m.map_len = 0;
            m.copy.assign(m.size, 0);
            m.ptr = m.copy.data();
          }
        prog->mapped_ = false;
      } else {
        s.ptr = static_cast<uint8_t*>(p);
        s.map_len = map_len;
      }
    }
    if (!s.map_len) {
      s.copy.assign(s.size, 0);
      s.ptr = s.copy.data();
    }
    prog->surfaces_.push_back(std::move(s));
  }
  return prog;
}

Program::~Program() {
  for (auto& s : surfaces_)
    if (s.map_len) munmap(s.ptr, s.map_len);
  if (fd_ >= 0) close(fd_);
}

bool Program::Execute(std::string* err) {
  drm_ane_h16_exec ex{};
  ex.count = static_cast<uint32_t>(surfaces_.size());
  drm_ane_h16_buffer bufs[DRM_ANE_H16_SURFACES]{};
  if (mapped_) {
    ex.flags = DRM_ANE_H16_EXEC_IN_PLACE;
  } else {
    for (size_t i = 0; i < surfaces_.size(); ++i) {
      bufs[i].ptr = uint64_t(uintptr_t(surfaces_[i].ptr));
      bufs[i].size = surfaces_[i].size;
    }
    ex.buffers_ptr = uint64_t(uintptr_t(bufs));
  }
  if (xioctl(fd_, DRM_IOCTL_ANE_H16_EXEC, &ex) != 0) {
    *err = std::string("DRM_IOCTL_ANE_H16_EXEC: ") + std::strerror(errno);
    return false;
  }
  return true;
}

}  // namespace aurora_ane
