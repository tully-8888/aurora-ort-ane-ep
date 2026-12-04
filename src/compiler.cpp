// SPDX-License-Identifier: MIT
#include "compiler.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <map>
#include <openssl/evp.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "json.h"

extern char** environ;

namespace fs = std::filesystem;

namespace aurora_ane {
namespace {

constexpr const char* kCacheSchema = "aurora-ane-ep.package.v1";

class Sha256 {
 public:
  Sha256() : ctx_(EVP_MD_CTX_new()) { EVP_DigestInit_ex(ctx_, EVP_sha256(), nullptr); }
  ~Sha256() { EVP_MD_CTX_free(ctx_); }
  void Update(const void* p, size_t n) { EVP_DigestUpdate(ctx_, p, n); }
  void Update(const std::string& s) {
    uint64_t n = s.size();
    Update(&n, sizeof(n));
    Update(s.data(), s.size());
  }
  std::string Hex() {
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int n = 0;
    EVP_DigestFinal_ex(ctx_, md, &n);
    static const char* digits = "0123456789abcdef";
    std::string out;
    for (unsigned i = 0; i < n; ++i) {
      out.push_back(digits[md[i] >> 4]);
      out.push_back(digits[md[i] & 15]);
    }
    return out;
  }

 private:
  EVP_MD_CTX* ctx_;
};

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

bool WriteFile(const std::string& path, const void* data, size_t n) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
  return static_cast<bool>(f);
}

// The compiler binary's own SHA-256, so a rebuilt compiler never reuses a
// package that an older build produced.
std::string CompilerIdentity(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, std::pair<std::string, std::string>> memo;  // path -> (stamp, sha)
  struct stat st{};
  if (stat(path.c_str(), &st) != 0) return {};
  const std::string stamp = std::to_string(st.st_size) + ":" + std::to_string(st.st_mtim.tv_sec) + "." +
                            std::to_string(st.st_mtim.tv_nsec);
  std::lock_guard<std::mutex> lock(mu);
  auto it = memo.find(path);
  if (it != memo.end() && it->second.first == stamp) return it->second.second;
  std::string bytes;
  if (!ReadFile(path, &bytes)) return {};
  Sha256 h;
  h.Update(bytes.data(), bytes.size());
  std::string sha = h.Hex();
  memo[path] = {stamp, sha};
  return sha;
}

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

bool RunCompiler(const std::string& compiler, const std::vector<std::string>& args, const std::string& log,
                 const std::string& tmpdir, int* status, std::string* err) {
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
  *status = WIFEXITED(ws) ? WEXITSTATUS(ws) : 128 + (WIFSIGNALED(ws) ? WTERMSIG(ws) : 0);
  return true;
}

bool ReadLayout(const Json* t, SurfaceLayout* out) {
  if (!t || t->kind != Json::Object) return false;
  const Json* nchw = t->get("nchw");
  const Json* alloc = t->get("allocationBytes");
  if (!nchw || nchw->kind != Json::Array || nchw->arr.size() != 6 || !alloc) return false;
  if (nchw->arr[0].num != 1) return false;
  out->c = int(nchw->arr[1].num);
  out->h = int(nchw->arr[2].num);
  out->w = int(nchw->arr[3].num);
  out->plane = size_t(nchw->arr[4].num);
  out->row = size_t(nchw->arr[5].num);
  out->allocation = size_t(alloc->num);
  return out->row >= size_t(out->w) * 2 && out->plane >= out->row * size_t(out->h) &&
         out->allocation >= out->plane * size_t(out->c);
}

bool LoadPackage(const std::string& dir, Package* out, std::string* err) {
  std::string text;
  if (!ReadFile(dir + "/out/manifest.json", &text)) {
    *err = "package has no manifest.json";
    return false;
  }
  Json m;
  if (!Json::Parse(text, &m, err)) return false;
  const Json* programs = m.get("programs");
  if (!programs || programs->kind != Json::Array || programs->arr.size() != 1) {
    *err = "package is not exactly one program";
    return false;
  }
  const Json& p = programs->arr[0];
  const Json* ins = p.get("inputs");
  const Json* outs = p.get("outputs");
  const Json* file = p.get("file");
  if (!ins || !outs || !file || ins->arr.size() != 1 || outs->arr.size() != 1 ||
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
  if (const Json* td = m.get("taskDescriptors")) out->tasks = uint32_t(td->num);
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
  if (!fs::exists(dir + "/status", ec)) {
    fs::create_directories(cfg.cache_dir, ec);
    const std::string tmp = dir + ".tmp-" + std::to_string(getpid()) + "-" +
                            std::to_string(reinterpret_cast<uintptr_t>(&layers) & 0xffffff);
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp + "/src/weights", ec);
    fs::create_directories(tmp + "/tmp", ec);
    if (ec || !WriteFile(tmp + "/src/model.mil", mil.data(), mil.size()) ||
        !WriteFile(tmp + "/src/weights/weight.bin", blob.bytes.data(), blob.bytes.size())) {
      *message = "cannot write " + tmp;
      fs::remove_all(tmp, ec);
      return CompileStatus::kError;
    }
    int status = -1;
    std::string err;
    if (!RunCompiler(cfg.compiler,
                     {"--mil", tmp + "/src/model.mil", "--model-root", tmp + "/src", "--output", tmp + "/out",
                      "--target", cfg.target, "--format", "hwx", "--schedule", schedule},
                     tmp + "/compile.log", tmp + "/tmp", &status, &err)) {
      *message = err;
      fs::remove_all(tmp, ec);
      return CompileStatus::kError;
    }
    fs::remove_all(tmp + "/tmp", ec);
    std::string log;
    ReadFile(tmp + "/compile.log", &log);
    const std::string verdict = status == 0 ? "ok\n" : "refused " + std::to_string(status) + "\n" + log;
    WriteFile(tmp + "/status", verdict.data(), verdict.size());
    fs::rename(tmp, dir, ec);
    if (ec) fs::remove_all(tmp, ec);  // another process won the race
  }

  std::string status;
  if (!ReadFile(dir + "/status", &status)) {
    *message = "cache entry " + dir + " has no status";
    return CompileStatus::kError;
  }
  if (status.rfind("ok", 0) != 0) {
    const size_t nl = status.find('\n');
    *message = nl == std::string::npos ? status : status.substr(nl + 1);
    while (!message->empty() && (message->back() == '\n' || message->back() == ' ')) message->pop_back();
    return CompileStatus::kRefused;
  }
  std::string err;
  if (!LoadPackage(dir, out, &err)) {
    *message = dir + ": " + err;
    return CompileStatus::kError;
  }
  out->key = key;
  const ConvLayer& first = layers.front();
  const ConvLayer& last = layers.back();
  if (out->input.c != first.cin || out->input.h != first.in_h || out->input.w != first.in_w ||
      out->output.c != last.cout || out->output.h != last.out_h || out->output.w != last.out_w) {
    *message = dir + ": package surfaces do not match the chain shapes";
    return CompileStatus::kError;
  }
  return CompileStatus::kOk;
}

}  // namespace aurora_ane
