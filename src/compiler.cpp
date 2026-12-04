// SPDX-License-Identifier: MIT
#include "compiler.h"

#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <openssl/evp.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ane_device.h"
#include "json.h"

extern char** environ;

namespace fs = std::filesystem;

namespace aurora_ane {

void Sha256::CtxFree::operator()(evp_md_ctx_st* c) const { EVP_MD_CTX_free(c); }

Sha256::Sha256() : ctx_(EVP_MD_CTX_new()) {
  if (!ctx_) throw std::bad_alloc();
  if (EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) != 1) throw std::runtime_error("SHA-256 init failed");
}
void Sha256::Update(const void* p, size_t n) {
  if (EVP_DigestUpdate(ctx_.get(), p, n) != 1) throw std::runtime_error("SHA-256 update failed");
}
void Sha256::Update(const std::string& s) {
  uint64_t n = s.size();
  Update(&n, sizeof(n));
  Update(s.data(), s.size());
}
std::string Sha256::Hex() {
  unsigned char md[EVP_MAX_MD_SIZE];
  unsigned int n = 0;
  if (EVP_DigestFinal_ex(ctx_.get(), md, &n) != 1 || n != 32) throw std::runtime_error("SHA-256 final failed");
  static const char* digits = "0123456789abcdef";
  std::string out;
  for (unsigned i = 0; i < n; ++i) {
    out.push_back(digits[md[i] >> 4]);
    out.push_back(digits[md[i] & 15]);
  }
  return out;
}

bool SurfaceExtent(const SurfaceLayout& l, size_t* end) {
  if (l.c <= 0 || l.h <= 0 || l.w <= 0 || l.row % 2 || l.plane % 2) return false;
  size_t row_bytes, plane_min, at_c, at_h, last;
  if (__builtin_mul_overflow(size_t(l.w), size_t(2), &row_bytes) || l.row < row_bytes) return false;
  if (__builtin_mul_overflow(l.row, size_t(l.h), &plane_min) || l.plane < plane_min) return false;
  if (__builtin_mul_overflow(size_t(l.c - 1), l.plane, &at_c) ||
      __builtin_mul_overflow(size_t(l.h - 1), l.row, &at_h) || __builtin_add_overflow(at_c, at_h, &last) ||
      __builtin_add_overflow(last, row_bytes, &last))
    return false;
  *end = last;
  return true;
}

namespace {

constexpr const char* kCacheSchema = "aurora-ane-ep.package.v1";
// mil-hwxc exits 65 when it rejects the program; every other nonzero exit
// (usage, unreadable input, package write errors) or a signal says nothing
// permanent about the program and is not cached. Exit 65 is cached only for
// target-rule diagnostics (DeterministicRefusal), under a status marker that
// earlier, unqualified refusals lack, so those are rebuilt.
constexpr int kCompilerRefused = 65;
constexpr const char* kRefusedStatus = "refused 65 deterministic\n";
// Upper bound for manifest sizes and strides (2^53, as JSON readers expect).
constexpr uint64_t kJsonIntMax = uint64_t(1) << 53;

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  if (f.bad()) return false;
  *out = ss.str();
  return true;
}

bool WriteFile(const std::string& path, const void* data, size_t n) {
  const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return false;
  const char* p = static_cast<const char*>(data);
  while (n) {
    const ssize_t w = write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      close(fd);
      return false;
    }
    p += w;
    n -= size_t(w);
  }
  return close(fd) == 0;
}

class Fd {
 public:
  explicit Fd(int fd = -1) noexcept : fd_(fd) {}
  ~Fd() {
    if (fd_ >= 0) close(fd_);
  }
  Fd(Fd&& o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
  Fd& operator=(Fd&& o) noexcept {
    if (this != &o) {
      if (fd_ >= 0) close(fd_);
      fd_ = std::exchange(o.fd_, -1);
    }
    return *this;
  }
  int get() const { return fd_; }

 private:
  int fd_;
};

// The opened compiler executable and the SHA-256 of its bytes. The package
// is compiled by executing this descriptor, so the binary that runs is the
// one the cache key names, even if the path is replaced meanwhile.
struct CompilerFile {
  Fd fd;
  std::string sha;
};

// The compiler's digest is memoized per path and file identity (device,
// inode, size, modification and change times) and is computed from the
// opened file, so the stamp and the bytes belong together.
bool OpenCompiler(const std::string& path, CompilerFile* out) {
  static std::mutex mu;
  static std::map<std::string, std::pair<std::string, std::string>> memo;  // path -> (stamp, sha)
  Fd fd(open(path.c_str(), O_RDONLY | O_CLOEXEC));
  if (fd.get() < 0) return false;
  if (fd.get() < 3) {  // the child's file actions replace descriptors 0..2
    Fd high(fcntl(fd.get(), F_DUPFD_CLOEXEC, 3));
    if (high.get() < 0) return false;
    fd = std::move(high);
  }
  struct stat st{};
  if (fstat(fd.get(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  const std::string stamp = std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino) + ":" +
                            std::to_string(st.st_size) + ":" + std::to_string(st.st_mtim.tv_sec) + "." +
                            std::to_string(st.st_mtim.tv_nsec) + ":" + std::to_string(st.st_ctim.tv_sec) + "." +
                            std::to_string(st.st_ctim.tv_nsec);
  std::lock_guard<std::mutex> lock(mu);
  auto it = memo.find(path);
  if (it != memo.end() && it->second.first == stamp) {
    out->sha = it->second.second;
    out->fd = std::move(fd);
    return true;
  }
  Sha256 h;
  char buf[1 << 16];
  for (off_t at = 0;;) {
    const ssize_t r = pread(fd.get(), buf, sizeof(buf), at);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) return false;
    if (r == 0) break;
    h.Update(buf, size_t(r));
    at += r;
  }
  std::string sha = h.Hex();
  memo[path] = {stamp, sha};
  out->sha = std::move(sha);
  out->fd = std::move(fd);
  return true;
}

// The temporary build directory, removed on every exit until it is
// published under its final name.
class TempDir {
 public:
  explicit TempDir(std::string path) noexcept : path_(std::move(path)) {}
  ~TempDir() {
    if (path_.empty()) return;
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  const std::string& path() const { return path_; }
  void Disarm() { path_.clear(); }

 private:
  std::string path_;
};

// An exclusive lock on one cache key, held across lookup, compile and
// publish so concurrent sessions (threads or processes) never race on it.
class KeyLock {
 public:
  ~KeyLock() {
    if (fd_ >= 0) close(fd_);
  }
  bool Acquire(const std::string& path) {
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd_ < 0) return false;
    while (flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      close(fd_);
      fd_ = -1;
      return false;
    }
    return true;
  }

 private:
  int fd_ = -1;
};

// mil-hwxc reads constants from a BLOBFILE: a 64-byte file header, then per
// array a 64-byte chunk header {0xdeadbeef, 1, u64 length, u64 data offset}
// followed by the data, each chunk padded to 64 bytes. MIL names the chunk
// header offset.
struct Blob {
  std::vector<uint8_t> bytes;
  Blob() {
    bytes.assign(64, 0);
    uint32_t hdr[2] = {1, 2};
    std::memcpy(bytes.data(), hdr, sizeof(hdr));
  }
  uint64_t Add(const std::vector<uint16_t>& data) {
    const uint64_t meta = bytes.size();
    const uint64_t len = data.size() * 2;
    bytes.resize(meta + 64, 0);
    uint32_t a[2] = {0xdeadbeef, 1};
    uint64_t b[2] = {len, meta + 64};
    std::memcpy(bytes.data() + meta, a, 8);
    std::memcpy(bytes.data() + meta + 8, b, 16);
    const size_t at = bytes.size();
    bytes.resize(at + len);
    std::memcpy(bytes.data() + at, data.data(), len);
    bytes.resize((bytes.size() + 63) / 64 * 64, 0);
    return meta;
  }
};

std::string EmitMil(const std::vector<ConvLayer>& layers, Blob* blob) {
  std::ostringstream m;
  m.imbue(std::locale::classic());
  const ConvLayer& first = layers.front();
  m << "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
    << "  func main<ios18>(tensor<fp16, [1, " << first.cin << ", " << first.in_h << ", " << first.in_w
    << "]> x) {\n";
  std::string cur = "x";
  const std::string file = "BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(";
  for (size_t i = 0; i < layers.size(); ++i) {
    const ConvLayer& L = layers[i];
    const int cig = L.cin / L.groups;
    const uint64_t woff = blob->Add(L.weight);
    m << "    string pt" << i << " = const()[name = string(\"pt" << i << "\"), val = string(\"same\")];\n"
      << "    tensor<int32, [2]> st" << i << " = const()[name = string(\"st" << i
      << "\"), val = tensor<int32, [2]>([" << L.stride << ", " << L.stride << "])];\n"
      << "    tensor<int32, [4]> pd" << i << " = const()[name = string(\"pd" << i
      << "\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
      << "    tensor<int32, [2]> dl" << i << " = const()[name = string(\"dl" << i
      << "\"), val = tensor<int32, [2]>([1, 1])];\n"
      << "    int32 gp" << i << " = const()[name = string(\"gp" << i << "\"), val = int32(" << L.groups
      << ")];\n"
      << "    tensor<fp16, [" << L.cout << ", " << cig << ", " << L.kernel << ", " << L.kernel << "]> W" << i
      << " = const()[name = string(\"W" << i << "\"), val = tensor<fp16, [" << L.cout << ", " << cig << ", "
      << L.kernel << ", " << L.kernel << "]>(" << file << woff << ")))];\n";
    std::string bias_arg;
    if (!L.bias.empty()) {
      const uint64_t boff = blob->Add(L.bias);
      m << "    tensor<fp16, [" << L.cout << "]> B" << i << " = const()[name = string(\"B" << i
        << "\"), val = tensor<fp16, [" << L.cout << "]>(" << file << boff << ")))];\n";
      bias_arg = "bias = B" + std::to_string(i) + ", ";
    }
    const std::string shape =
        "[1, " + std::to_string(L.cout) + ", " + std::to_string(L.out_h) + ", " + std::to_string(L.out_w) + "]";
    m << "    tensor<fp16, " << shape << "> c" << i << " = conv(" << bias_arg << "dilations = dl" << i
      << ", groups = gp" << i << ", pad = pd" << i << ", pad_type = pt" << i << ", strides = st" << i
      << ", weight = W" << i << ", x = " << cur << ")[name = string(\"conv" << i << "\")];\n";
    cur = "c" + std::to_string(i);
    if (L.relu) {
      m << "    tensor<fp16, " << shape << "> r" << i << " = relu(x = " << cur << ")[name = string(\"relu" << i
        << "\")];\n";
      cur = "r" + std::to_string(i);
    }
  }
  m << "  } -> (" << cur << ");\n}\n";
  return m.str();
}

struct ExitStatus {
  bool exited = false;
  int code = -1;    // exit code when exited
  int signal = 0;   // terminating signal otherwise
};

// Runs the opened compiler file (through its /proc/self/fd link, which the
// child resolves in its own copy of the descriptor table before exec closes
// it), with argv[0] set to the configured path.
bool RunCompiler(const CompilerFile& exe, const std::string& compiler, const std::vector<std::string>& args,
                 const std::string& log, const std::string& tmpdir, ExitStatus* status, std::string* err) {
  const std::string exe_path = "/proc/self/fd/" + std::to_string(exe.fd.get());
  std::vector<char*> argv;
  argv.push_back(const_cast<char*>(compiler.c_str()));
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  std::vector<std::string> env_store;
  for (char** e = environ; e && *e; ++e)
    if (std::strncmp(*e, "TMPDIR=", 7) != 0) env_store.emplace_back(*e);
  env_store.push_back("TMPDIR=" + tmpdir);
  std::vector<char*> envp;
  for (auto& e : env_store) envp.push_back(e.data());
  envp.push_back(nullptr);

  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_addopen(&fa, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  posix_spawn_file_actions_adddup2(&fa, 1, 2);
  pid_t pid;
  int rc = posix_spawn(&pid, exe_path.c_str(), &fa, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&fa);
  if (rc != 0) {
    *err = "spawn " + compiler + ": " + std::strerror(rc);
    return false;
  }
  int ws = 0;
  while (waitpid(pid, &ws, 0) < 0) {
    if (errno != EINTR) {
      *err = std::string("waitpid: ") + std::strerror(errno);
      return false;
    }
  }
  status->exited = WIFEXITED(ws);
  status->code = status->exited ? WEXITSTATUS(ws) : -1;
  status->signal = WIFSIGNALED(ws) ? WTERMSIG(ws) : 0;
  return true;
}

// A JSON number written as a plain decimal integer in [lo, hi], converted
// from its source token, so no fraction, exponent or rounding gets through.
bool JsonInt(const Json& v, uint64_t lo, uint64_t hi, uint64_t* out) {
  if (v.kind != Json::Number || v.str.empty()) return false;
  const char* end = v.str.data() + v.str.size();
  uint64_t x = 0;
  const auto r = std::from_chars(v.str.data(), end, x);
  if (r.ec != std::errc() || r.ptr != end || x < lo || x > hi) return false;
  *out = x;
  return true;
}

// The one HWX surface of a direction matches the manifest layout: same
// dimensions and strides in its tensor descriptor, fp16 elements, and an
// allocation inside its segment.
bool DescriptorMatches(const HwxSections& sec, uint32_t direction, const SurfaceLayout& l) {
  const HwxSurfaceInfo* found = nullptr;
  for (const auto& s : sec.surfaces)
    if (s.direction == direction) {
      if (found) return false;
      found = &s;
    }
  return found && found->n == 1 && found->c == uint32_t(l.c) && found->h == uint32_t(l.h) &&
         found->w == uint32_t(l.w) && found->element == 2 && found->plane == l.plane && found->row == l.row &&
         l.allocation <= found->allocation;
}

// mil-hwxc prints each diagnostic as "line:col: severity [code]: message".
// A refusal is permanent only when it reports at least one error and every
// error names a target rule (shape or schedule envelope, unsupported
// operation). Model loading errors (ane.model.*, such as an unreadable weight
// blob) and any other error line are not.
bool DeterministicRefusal(const std::string& log) {
  static const char* const kTargetRules[] = {"h13.", "h14.", "h16g.", "h17.", "h18.", "parity."};
  std::istringstream ss(log);
  std::string line;
  int errors = 0;
  while (std::getline(ss, line)) {
    const size_t at = line.find(": error [");
    if (at == std::string::npos) {
      if (line.find("error") != std::string::npos) return false;
      continue;
    }
    const size_t begin = at + 9, end = line.find("]: ", begin);
    if (end == std::string::npos) return false;
    const std::string code = line.substr(begin, end - begin);
    bool known = false;
    for (const char* rule : kTargetRules)
      if (code.rfind(rule, 0) == 0) known = true;
    if (!known) return false;
    ++errors;
  }
  return errors > 0;
}

bool ReadLayout(const Json* t, SurfaceLayout* out) {
  if (!t || t->kind != Json::Object) return false;
  const Json* nchw = t->get("nchw");
  const Json* alloc = t->get("allocationBytes");
  if (!nchw || nchw->kind != Json::Array || nchw->arr.size() != 6 || !alloc) return false;
  uint64_t v[6], a = 0;
  const uint64_t hi[6] = {1, INT_MAX, INT_MAX, INT_MAX, kJsonIntMax, kJsonIntMax};
  for (int i = 0; i < 6; ++i)
    if (!JsonInt(nchw->arr[i], 1, hi[i], &v[i])) return false;
  if (!JsonInt(*alloc, 1, kJsonIntMax, &a)) return false;
  out->c = int(v[1]);
  out->h = int(v[2]);
  out->w = int(v[3]);
  out->plane = size_t(v[4]);
  out->row = size_t(v[5]);
  out->allocation = size_t(a);
  size_t end = 0;
  return SurfaceExtent(*out, &end) && end <= out->allocation;
}

bool LoadPackage(const std::string& dir, Package* out, std::string* err) {
  std::string text;
  if (!ReadFile(dir + "/out/manifest.json", &text)) {
    *err = "package has no manifest.json";
    return false;
  }
  Json m;
  if (!Json::Parse(text, &m, err)) return false;
  if (m.kind != Json::Object) {
    *err = "manifest is not an object";
    return false;
  }
  const Json* programs = m.get("programs");
  if (!programs || programs->kind != Json::Array || programs->arr.size() != 1) {
    *err = "package is not exactly one program";
    return false;
  }
  const Json& p = programs->arr[0];
  const Json* ins = p.get("inputs");
  const Json* outs = p.get("outputs");
  const Json* file = p.get("file");
  if (!ins || !outs || !file || ins->kind != Json::Array || outs->kind != Json::Array || ins->arr.size() != 1 ||
      outs->arr.size() != 1 ||
      !ReadLayout(&ins->arr[0], &out->input) || !ReadLayout(&outs->arr[0], &out->output)) {
    *err = "program is not one fp16 input and one fp16 output surface";
    return false;
  }
  for (const Json* t : {&ins->arr[0], &outs->arr[0]}) {
    const Json* dt = t->get("dtype");
    if (!dt || dt->str != "float16") {
      *err = "surface dtype is not float16";
      return false;
    }
  }
  if (const Json* td = m.get("taskDescriptors")) {
    uint64_t tasks = 0;
    if (!JsonInt(*td, 0, UINT32_MAX, &tasks)) {
      *err = "taskDescriptors is not a count";
      return false;
    }
    out->tasks = uint32_t(tasks);
  }
  const Json* bytes = p.get("bytes");
  uint64_t hwx_bytes = 0;
  if (!bytes || !JsonInt(*bytes, 1, kJsonIntMax, &hwx_bytes)) {
    *err = "program has no HWX size";
    return false;
  }
  std::string hwx;
  if (file->kind != Json::String || file->str.empty() || file->str.find('/') != std::string::npos ||
      !ReadFile(dir + "/out/" + file->str, &hwx)) {
    *err = "package HWX missing";
    return false;
  }
  if (hwx.size() != hwx_bytes) {
    *err = "package HWX is " + std::to_string(hwx.size()) + " bytes, the manifest says " + std::to_string(hwx_bytes);
    return false;
  }
  out->hwx.assign(hwx.begin(), hwx.end());
  // The HWX must parse into load sections, and its tensor descriptors must
  // describe the surfaces the manifest gives for packing and unpacking.
  HwxSections sec;
  std::string why;
  if (!BuildSections(out->hwx, &sec, &why)) {
    *err = "package HWX: " + why;
    return false;
  }
  if (sec.surfaces.size() != 2 || !DescriptorMatches(sec, 1, out->input) || !DescriptorMatches(sec, 2, out->output)) {
    *err = "manifest surface layout differs from the HWX tensor descriptors";
    return false;
  }
  out->dir = dir;
  return true;
}

bool MatchesChain(const Package& pkg, const std::vector<ConvLayer>& layers) {
  const ConvLayer& first = layers.front();
  const ConvLayer& last = layers.back();
  return pkg.input.c == first.cin && pkg.input.h == first.in_h && pkg.input.w == first.in_w &&
         pkg.output.c == last.cout && pkg.output.h == last.out_h && pkg.output.w == last.out_w;
}

enum class Entry { kMissing, kOk, kRefused, kInvalid };

// A published cache entry: a loadable package that matches the chain, or the
// compiler's own refusal. Anything else is invalid and gets rebuilt.
Entry ReadEntry(const std::string& dir, const std::vector<ConvLayer>& layers, Package* out, std::string* message) {
  struct stat st{};
  if (lstat(dir.c_str(), &st) != 0) return errno == ENOENT ? Entry::kMissing : Entry::kInvalid;
  if (!S_ISDIR(st.st_mode)) return Entry::kInvalid;
  std::string status;
  if (!ReadFile(dir + "/status", &status)) return Entry::kInvalid;
  if (status == "ok\n") {
    std::string err;
    return LoadPackage(dir, out, &err) && MatchesChain(*out, layers) ? Entry::kOk : Entry::kInvalid;
  }
  const std::string refused = kRefusedStatus;
  if (status.rfind(refused, 0) == 0) {
    *message = status.substr(refused.size());
    while (!message->empty() && (message->back() == '\n' || message->back() == ' ')) message->pop_back();
    return Entry::kRefused;
  }
  return Entry::kInvalid;
}

}  // namespace

uint16_t FloatToHalf(float f) {
  _Float16 h = static_cast<_Float16>(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

float HalfToFloat(uint16_t b) {
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return static_cast<float>(h);
}

std::string FindCompiler(const std::string& option) {
  auto ok = [](const std::string& p) { return !p.empty() && access(p.c_str(), X_OK) == 0; };
  if (!option.empty()) return ok(option) ? option : std::string();
  if (const char* env = std::getenv("AURORA_ANE_MILHWXC"); env && ok(env)) return env;
  if (const char* path = std::getenv("PATH")) {
    std::stringstream ss(path);
    std::string dir;
    while (std::getline(ss, dir, ':'))
      if (ok(dir + "/mil-hwxc")) return dir + "/mil-hwxc";
  }
  return {};
}

std::string DefaultCacheDir() {
  if (const char* x = std::getenv("AURORA_ANE_EP_CACHE"); x && *x) return x;
  if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return std::string(x) + "/aurora-ane-ep";
  if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.cache/aurora-ane-ep";
  return {};
}

CompileStatus CompileChain(const CompilerConfig& cfg, const std::vector<ConvLayer>& layers, Package* out,
                           std::string* message) {
  if (layers.empty()) {
    *message = "empty chain";
    return CompileStatus::kError;
  }
  const std::string schedule = layers.size() == 1 ? "per-op" : "linked";
  Blob blob;
  const std::string mil = EmitMil(layers, &blob);
  CompilerFile exe;
  if (!OpenCompiler(cfg.compiler, &exe)) {
    *message = "cannot read compiler " + cfg.compiler;
    return CompileStatus::kError;
  }
  Sha256 h;
  h.Update(std::string(kCacheSchema));
  h.Update(exe.sha);
  h.Update(cfg.target);
  h.Update(schedule);
  h.Update(mil);
  h.Update(blob.bytes.data(), blob.bytes.size());
  const std::string key = h.Hex();
  // Never let a short or empty key name a path inside (or as) the cache root.
  if (key.size() != 64 || key.find_first_not_of("0123456789abcdef") != std::string::npos) {
    *message = "cache key is not a SHA-256 digest";
    return CompileStatus::kError;
  }
  const std::string dir = cfg.cache_dir + "/" + key;

  std::error_code ec;
  fs::create_directories(cfg.cache_dir, ec);
  if (ec) {
    *message = "cannot create " + cfg.cache_dir + ": " + ec.message();
    return CompileStatus::kError;
  }
  KeyLock lock;
  if (!lock.Acquire(dir + ".lock")) {
    *message = "cannot lock " + dir + ".lock: " + std::strerror(errno);
    return CompileStatus::kError;
  }
  switch (ReadEntry(dir, layers, out, message)) {
    case Entry::kOk:
      out->key = key;
      return CompileStatus::kOk;
    case Entry::kRefused:
      return CompileStatus::kRefused;
    case Entry::kInvalid:
      fs::remove_all(dir, ec);
      if (ec) {
        *message = "cannot replace invalid cache entry " + dir + ": " + ec.message();
        return CompileStatus::kError;
      }
      break;
    case Entry::kMissing:
      break;
  }

  // Build in a private directory and publish it only with a final verdict.
  std::string tmpl = dir + ".tmp-XXXXXX";
  if (!mkdtemp(tmpl.data())) {
    *message = "cannot create a build directory in " + cfg.cache_dir + ": " + std::strerror(errno);
    return CompileStatus::kError;
  }
  TempDir build(std::move(tmpl));
  const std::string& tmp = build.path();
  auto fail = [&](const std::string& why) {
    *message = why;
    return CompileStatus::kError;
  };
  fs::create_directories(tmp + "/src/weights", ec);
  if (!ec) fs::create_directories(tmp + "/tmp", ec);
  if (ec || !WriteFile(tmp + "/src/model.mil", mil.data(), mil.size()) ||
      !WriteFile(tmp + "/src/weights/weight.bin", blob.bytes.data(), blob.bytes.size()))
    return fail("cannot write " + tmp);
  ExitStatus st;
  std::string err;
  if (!RunCompiler(exe, cfg.compiler,
                   {"--mil", tmp + "/src/model.mil", "--model-root", tmp + "/src", "--output", tmp + "/out",
                    "--target", cfg.target, "--format", "hwx", "--schedule", schedule},
                   tmp + "/compile.log", tmp + "/tmp", &st, &err))
    return fail(err);
  fs::remove_all(tmp + "/tmp", ec);
  std::string log;
  ReadFile(tmp + "/compile.log", &log);
  while (!log.empty() && (log.back() == '\n' || log.back() == ' ')) log.pop_back();
  if (!st.exited)
    return fail("mil-hwxc killed by signal " + std::to_string(st.signal) + (log.empty() ? "" : ": " + log));
  if (st.code == kCompilerRefused && !DeterministicRefusal(log))
    return fail("mil-hwxc refused the program for a reason that may not be permanent: " + log);
  if (st.code != 0 && st.code != kCompilerRefused)
    return fail("mil-hwxc exited " + std::to_string(st.code) + (log.empty() ? "" : ": " + log));
  if (st.code == 0) {
    if (!LoadPackage(tmp, out, &err)) return fail("mil-hwxc package: " + err);
    if (!MatchesChain(*out, layers)) return fail("mil-hwxc package surfaces do not match the chain shapes");
  }
  const std::string verdict = st.code == 0 ? std::string("ok\n") : kRefusedStatus + log + "\n";
  if (!WriteFile(tmp + "/status", verdict.data(), verdict.size())) return fail("cannot write " + tmp + "/status");
  if (std::rename(tmp.c_str(), dir.c_str()) != 0)
    return fail("cannot publish " + dir + ": " + std::strerror(errno));
  build.Disarm();
  if (st.code != 0) {
    *message = log;
    return CompileStatus::kRefused;
  }
  out->dir = dir;
  out->key = key;
  return CompileStatus::kOk;
}

}  // namespace aurora_ane
