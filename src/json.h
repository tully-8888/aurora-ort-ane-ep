// SPDX-License-Identifier: MIT
// Minimal JSON reader for mil-hwxc package manifests.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace aurora_ane {

struct Json {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  bool b = false;
  double num = 0;
  std::string str;  // the string, or a number's exact source token
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  const Json* get(const std::string& key) const {
    auto it = obj.find(key);
    return kind == Object && it != obj.end() ? &it->second : nullptr;
  }
  static bool Parse(const std::string& text, Json* out, std::string* err);
};

}  // namespace aurora_ane
