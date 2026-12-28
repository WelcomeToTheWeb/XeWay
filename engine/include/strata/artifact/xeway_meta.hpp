// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// include/strata/artifact/xeway_meta.hpp - parser for the XeWay native pack's model.meta text file.
//
// tools/autoround_qwen4_native.py writes one key per line: `key type value`, where type is a scalar
// (string, u8/i8/u16/i16/u32/i32/u64/i64/f32/f64/bool) or array_<elem> with comma-separated values.  This parser is
// deliberately tiny and strict: a malformed line, duplicate key or trailing junk is refused rather than guessed.  It
// carries no JSON/Binary parser and does not read weights; the C++ native loader maps these keys into ModelSpec,
// ModelGeometry and PleConsts without constructing a GgufFile.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace strata::artifact {

struct XewayMeta {
    std::map<std::string, std::string> kind;
    std::map<std::string, std::string> raw;
    std::map<std::string, std::vector<std::string>> items;

    bool has(const std::string& key) const { return raw.count(key) != 0; }

    const std::string* find(const std::string& key) const {
        auto it = raw.find(key);
        return it == raw.end() ? nullptr : &it->second;
    }

    std::string str(const std::string& key, const std::string& dflt = "") const {
        const std::string* v = find(key);
        return v ? *v : dflt;
    }

    bool integer(const std::string& key, int64_t& out) const {
        auto it = raw.find(key);
        if (it == raw.end()) return false;
        const std::string& k = kind.at(key);
        if (k != "u8" && k != "i8" && k != "u16" && k != "i16" && k != "u32" && k != "i32" &&
            k != "u64" && k != "i64" && k != "bool")
            return false;
        const std::string& s = it->second;
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0' || errno != 0) return false;
        out = (int64_t) v;
        return true;
    }

    int64_t int_or(const std::string& key, int64_t dflt = 0) const {
        int64_t v = 0;
        return integer(key, v) ? v : dflt;
    }

    bool number(const std::string& key, double& out) const {
        auto it = raw.find(key);
        if (it == raw.end()) return false;
        const std::string& k = kind.at(key);
        if (k != "f32" && k != "f64" && k != "u32" && k != "i32" && k != "u64" && k != "i64") return false;
        const std::string& s = it->second;
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0' || errno != 0) return false;
        out = v;
        return true;
    }

    double num_or(const std::string& key, double dflt = 0.0) const {
        double v = 0.0;
        return number(key, v) ? v : dflt;
    }

    bool array(const std::string& key, std::vector<std::string>& out) const {
        auto it = items.find(key);
        if (it == items.end()) return false;
        const std::string& k = kind.at(key);
        if (k.rfind("array_", 0) != 0) return false;
        out = it->second;
        return true;
    }

    bool int_array(const std::string& key, std::vector<int64_t>& out) const {
        std::vector<std::string> v;
        if (!array(key, v)) return false;
        out.clear();
        for (const std::string& s : v) {
            char* end = nullptr;
            errno = 0;
            const long long x = std::strtoll(s.c_str(), &end, 10);
            if (end == s.c_str() || *end != '\0' || errno != 0) return false;
            out.push_back((int64_t) x);
        }
        return true;
    }
};

inline bool read_xeway_meta(const std::string& path, XewayMeta& out, std::string& err) {
    out = XewayMeta{};
    std::ifstream in(path);
    if (!in) { err = "cannot open " + path; return false; }
    static const char* kScalars[] = {"string", "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "f32", "f64", "bool"};
    auto scalar_ok = [&](const std::string& k) {
        for (const char* s : kScalars)
            if (k == s) return true;
        return false;
    };
    std::string line;
    size_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t p = 0;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p == line.size() || line[p] == '#') continue;
        std::istringstream ss(line.substr(p));
        std::string key, k;
        if (!(ss >> key >> k)) {
            err = path + ":" + std::to_string(lineno) + ": expected key type value";
            return false;
        }
        if (key[0] == '#' || key.find(' ') != std::string::npos) {
            err = path + ":" + std::to_string(lineno) + ": invalid key";
            return false;
        }
        if (out.kind.count(key)) {
            err = path + ":" + std::to_string(lineno) + ": duplicate key " + key;
            return false;
        }
        bool is_array = k.rfind("array_", 0) == 0;
        if (!is_array && !scalar_ok(k)) {
            err = path + ":" + std::to_string(lineno) + ": unknown type " + k;
            return false;
        }
        std::string rest;
        std::getline(ss, rest);
        size_t a = 0;
        while (a < rest.size() && (rest[a] == ' ' || rest[a] == '\t')) ++a;
        rest = rest.substr(a);
        if (k == "string") {
            out.kind[key] = k;
            out.raw[key] = rest;
            continue;
        }
        if (is_array) {
            std::string elem = k.substr(6);
            if (!scalar_ok(elem) || elem == "string") {
                err = path + ":" + std::to_string(lineno) + ": unsupported array element " + elem;
                return false;
            }
            out.kind[key] = k;
            out.raw[key] = rest;
            std::vector<std::string> vals;
            if (!rest.empty()) {
                size_t from = 0;
                for (;;) {
                    size_t c = rest.find(',', from);
                    vals.push_back(rest.substr(from, c == std::string::npos ? c : c - from));
                    if (c == std::string::npos) break;
                    from = c + 1;
                }
            }
            out.items[key] = std::move(vals);
            continue;
        }
        // scalar: no trailing tokens
        if (rest.empty() || rest.find_first_of(" \t") != std::string::npos) {
            err = path + ":" + std::to_string(lineno) + ": malformed scalar for " + key;
            return false;
        }
        out.kind[key] = k;
        out.raw[key] = rest;
    }
    return true;
}

}  // namespace strata::artifact
