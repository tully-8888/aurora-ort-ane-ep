// SPDX-License-Identifier: MIT
#include "compiler.h"

#include <cerrno>
#include <climits>
#include <cmath>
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
#include <openssl/evp.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "json.h"

extern char** environ;

namespace fs = std::filesystem;

namespace aurora_ane {

Sha256::Sha256() : ctx_(EVP_MD_CTX_new()) {
  if (!ctx_ || EVP_DigestInit_ex(static_cast<EVP_MD_CTX*>(ctx_), EVP_sha256(), nullptr) != 1) throw std::bad_alloc();
}
Sha256::~Sha256() { EVP_MD_CTX_free(static_cast<EVP_MD_CTX*>(ctx_)); }
void Sha256::Update(const void* p, size_t n) { EVP_DigestUpdate(static_cast<EVP_MD_CTX*>(ctx_), p, n); }
void Sha256::Update(const std::string& s) {
  uint64_t n = s.size();
  Update(&n, sizeof(n));
  Update(s.data(), s.size());
}
std::string Sha256::Hex() {
  unsigned char md[EVP_MAX_MD_SIZE];
  unsigned int n = 0;
  EVP_DigestFinal_ex(static_cast<EVP_MD_CTX*>(ctx_), md, &n);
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
// mil-hwxc exits 65 when it rejects the program itself; every other nonzero
// exit (usage, unreadable input, package write errors) or a signal says
// nothing permanent about the program and is not cached.
constexpr int kCompilerRefused = 65;
// Largest integer a JSON number (a double) holds exactly.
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

// The compiler binary's own SHA-256, so a rebuilt compiler never reuses a
// package that an older build produced. The digest is memoized per path and
// file identity (device, inode, size, modification and change times) and is
// computed from the opened file, so the stamp and the bytes belong together.
std::string CompilerIdentity(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, std::pair<std::string, std::string>> memo;  // path -> (stamp, sha)
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return {};
  struct stat st{};
  if (fstat(fd, &st) != 0) {
    close(fd);
    return {};
  }
  const std::string stamp = std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino) + ":" +
                            std::to_string(st.st_size) + ":" + std::to_string(st.st_mtim.tv_sec) + "." +
                            std::to_string(st.st_mtim.tv_nsec) + ":" + std::to_string(st.st_ctim.tv_sec) + "." +
                            std::to_string(st.st_ctim.tv_nsec);
  std::lock_guard<std::mutex> lock(mu);
  auto it = memo.find(path);
  if (it != memo.end() && it->second.first == stamp) {
    close(fd);
    return it->second.second;
  }
  Sha256 h;
  char buf[1 << 16];
  for (;;) {
    const ssize_t r = read(fd, buf, sizeof(buf));
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) {
      close(fd);
      return {};
    }
    if (r == 0) break;
    h.Update(buf, size_t(r));
  }
  close(fd);
  std::string sha = h.Hex();
  memo[path] = {stamp, sha};
  return sha;
}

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

bool RunCompiler(const std::string& compiler, const std::vector<std::string>& args, const std::string& log,
                 const std::string& tmpdir, ExitStatus* status, std::string* err) {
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
  int rc = posix_spawn(&pid, compiler.c_str(), &fa, nullptr, argv.data(), envp.data());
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

// A JSON number that is an integer in [lo, hi].
bool JsonInt(const Json& v, uint64_t lo, uint64_t hi, uint64_t* out) {
  if (v.kind != Json::Number || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < double(lo) ||
      v.num > double(hi))
    return false;
  *out = uint64_t(v.num);
  return *out >= lo && *out <= hi;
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
  std::string hwx;
  if (file->kind != Json::String || file->str.find('/') != std::string::npos ||
      !ReadFile(dir + "/out/" + file->str, &hwx)) {
    *err = "package HWX missing";
    return false;
  }
  out->hwx.assign(hwx.begin(), hwx.end());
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
  const std::string refused = "refused " + std::to_string(kCompilerRefused) + "\n";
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
  const std::string compiler_id = CompilerIdentity(cfg.compiler);
  if (compiler_id.empty()) {
    *message = "cannot read compiler " + cfg.compiler;
    return CompileStatus::kError;
  }
  Sha256 h;
  h.Update(std::string(kCacheSchema));
  h.Update(compiler_id);
  h.Update(cfg.target);
  h.Update(schedule);
  h.Update(mil);
  h.Update(blob.bytes.data(), blob.bytes.size());
  const std::string key = h.Hex();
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
  const std::string tmp = tmpl;
  auto fail = [&](const std::string& why) {
    std::error_code rm;
    fs::remove_all(tmp, rm);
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
  if (!RunCompiler(cfg.compiler,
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
  if (st.code != 0 && st.code != kCompilerRefused)
    return fail("mil-hwxc exited " + std::to_string(st.code) + (log.empty() ? "" : ": " + log));
  if (st.code == 0) {
    if (!LoadPackage(tmp, out, &err)) return fail("mil-hwxc package: " + err);
    if (!MatchesChain(*out, layers)) return fail("mil-hwxc package surfaces do not match the chain shapes");
  }
  const std::string verdict =
      st.code == 0 ? std::string("ok\n") : "refused " + std::to_string(kCompilerRefused) + "\n" + log + "\n";
  if (!WriteFile(tmp + "/status", verdict.data(), verdict.size())) return fail("cannot write " + tmp + "/status");
  if (std::rename(tmp.c_str(), dir.c_str()) != 0)
    return fail("cannot publish " + dir + ": " + std::strerror(errno));
  if (st.code != 0) {
    *message = log;
    return CompileStatus::kRefused;
  }
  out->dir = dir;
  out->key = key;
  return CompileStatus::kOk;
}

}  // namespace aurora_ane
