// SPDX-License-Identifier: MIT
#include "json.h"

#include <cstdlib>

namespace aurora_ane {
namespace {

struct Parser {
  const std::string& s;
  size_t p = 0;
  std::string err;

  void ws() {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
  }
  bool fail(const char* what) {
    if (err.empty()) err = std::string(what) + " at byte " + std::to_string(p);
    return false;
  }
  bool lit(const char* word) {
    size_t n = std::char_traits<char>::length(word);
    if (s.compare(p, n, word) != 0) return fail("bad literal");
    p += n;
    return true;
  }
  bool string(std::string* out) {
    if (p >= s.size() || s[p] != '"') return fail("expected string");
    ++p;
    while (p < s.size() && s[p] != '"') {
      char c = s[p++];
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (p >= s.size()) return fail("bad escape");
      char e = s[p++];
      switch (e) {
        case 'n': out->push_back('\n'); break;
        case 't': out->push_back('\t'); break;
        case 'r': out->push_back('\r'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'u': {
          if (p + 4 > s.size()) return fail("bad unicode escape");
          unsigned v = std::strtoul(s.substr(p, 4).c_str(), nullptr, 16);
          p += 4;
          if (v < 0x80) {
            out->push_back(char(v));
          } else if (v < 0x800) {
            out->push_back(char(0xc0 | (v >> 6)));
            out->push_back(char(0x80 | (v & 0x3f)));
          } else {
            out->push_back(char(0xe0 | (v >> 12)));
            out->push_back(char(0x80 | ((v >> 6) & 0x3f)));
            out->push_back(char(0x80 | (v & 0x3f)));
          }
          break;
        }
        default: out->push_back(e);
      }
    }
    if (p >= s.size()) return fail("unterminated string");
    ++p;
    return true;
  }
  bool value(Json* v, int depth) {
    if (depth > 64) return fail("nesting too deep");
    ws();
    if (p >= s.size()) return fail("unexpected end");
    char c = s[p];
    if (c == '{') {
      v->kind = Json::Object;
      ++p;
      ws();
      if (p < s.size() && s[p] == '}') return ++p, true;
      for (;;) {
        ws();
        std::string key;
        if (!string(&key)) return false;
        ws();
        if (p >= s.size() || s[p] != ':') return fail("expected ':'");
        ++p;
        if (!value(&v->obj[key], depth + 1)) return false;
        ws();
        if (p < s.size() && s[p] == ',') {
          ++p;
          continue;
        }
        if (p < s.size() && s[p] == '}') return ++p, true;
        return fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      v->kind = Json::Array;
      ++p;
      ws();
      if (p < s.size() && s[p] == ']') return ++p, true;
      for (;;) {
        v->arr.emplace_back();
        if (!value(&v->arr.back(), depth + 1)) return false;
        ws();
        if (p < s.size() && s[p] == ',') {
          ++p;
          continue;
        }
        if (p < s.size() && s[p] == ']') return ++p, true;
        return fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      v->kind = Json::String;
      return string(&v->str);
    }
    if (c == 't') return v->kind = Json::Bool, v->b = true, lit("true");
    if (c == 'f') return v->kind = Json::Bool, v->b = false, lit("false");
    if (c == 'n') return v->kind = Json::Null, lit("null");
    char* end = nullptr;
    v->num = std::strtod(s.c_str() + p, &end);
    if (end == s.c_str() + p) return fail("bad value");
    v->kind = Json::Number;
    p = end - s.c_str();
    return true;
  }
};

}  // namespace

bool Json::Parse(const std::string& text, Json* out, std::string* err) {
  Parser ps{text, 0, {}};
  if (!ps.value(out, 0)) {
    *err = ps.err;
    return false;
  }
  return true;
}

}  // namespace aurora_ane
