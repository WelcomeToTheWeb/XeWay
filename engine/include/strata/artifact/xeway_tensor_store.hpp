// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// include/strata/artifact/xeway_tensor_store.hpp - read the GGUF-free native pack's tensors.bin + tensors.txt.
//
// tools/nemochonk_native.py writes canonical GGUF-order tensor payloads into tensors.bin and a text index:
//   # xeway native tensor index v1 ...
//   name type shape offset bytes
// with shape as comma-separated dimensions (dim 0 varies fastest).  This class maps tensors.bin read-only and
// exposes the same lookup/data surface the NemoChonk runner needs, with no GGUF metadata or shard parser.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/platform/mapped_file.hpp"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::artifact {

class NativeTensorStore {
public:
    explicit NativeTensorStore(const std::string& pack_dir)
        : dir_(pack_dir), file_(pack_dir + "/tensors.bin") {
        const std::string index_path = pack_dir + "/tensors.txt";
        std::ifstream in(index_path);
        if (!in) throw std::runtime_error("native pack: cannot open " + index_path);
        size_ = file_.size();
        std::string line;
        size_t lineno = 0;
        while (std::getline(in, line)) {
            ++lineno;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t p = 0;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            if (p == line.size() || line[p] == '#') continue;
            std::istringstream ss(line.substr(p));
            std::string name, type_s, shape_s;
            uint64_t offset = 0, nbytes = 0;
            if (!(ss >> name >> type_s >> shape_s >> offset >> nbytes) || (ss >> std::ws && !ss.eof()))
                throw std::runtime_error("native pack: malformed " + index_path + ":" + std::to_string(lineno));
            TensorInfo t;
            t.name = name;
            t.type = type_id(type_s, index_path, lineno);
            {
                std::istringstream sh(shape_s);
                std::string item;
                while (std::getline(sh, item, ',')) {
                    if (item.empty()) throw std::runtime_error("native pack: bad shape in " + index_path + ":" +
                                                              std::to_string(lineno));
                    char* end = nullptr;
                    const unsigned long long d = std::strtoull(item.c_str(), &end, 10);
                    if (end == item.c_str() || *end != '\0' || d == 0)
                        throw std::runtime_error("native pack: bad dimension in " + index_path + ":" +
                                                 std::to_string(lineno));
                    t.shape.push_back((uint64_t) d);
                }
            }
            if (t.shape.empty() || t.shape.size() > 4)
                throw std::runtime_error("native pack: bad tensor rank in " + index_path + ":" + std::to_string(lineno));
            const uint64_t want = tensor_payload_bytes(t);
            if (want == 0 || want != nbytes)
                throw std::runtime_error("native pack: " + name + " byte count " + std::to_string(nbytes) +
                                         " does not match its type/shape (" + std::to_string(want) + ")");
            if (offset > size_ || nbytes > size_ - offset)
                throw std::runtime_error("native pack: " + name + " lies outside tensors.bin");
            t.offset = offset;
            if (index_.count(name))
                throw std::runtime_error("native pack: duplicate tensor " + name);
            index_[name] = tensors_.size();
            tensors_.push_back(std::move(t));
        }
        if (tensors_.empty()) throw std::runtime_error("native pack: " + index_path + " lists no tensors");
    }

    NativeTensorStore(const NativeTensorStore&) = delete;
    NativeTensorStore& operator=(const NativeTensorStore&) = delete;

    const std::string& path() const { return dir_; }
    size_t size() const { return 1; }
    uint64_t file_size() const { return size_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard != nullptr) *shard = 0;
        return &tensors_[it->second];
    }

    bool in_bounds(const TensorInfo& t, size_t shard) const {
        if (shard != 0) return false;
        const uint64_t n = tensor_payload_bytes(t);
        return n != 0 && t.offset <= size_ && n <= size_ - t.offset;
    }

    const uint8_t* tensor_data(const TensorInfo& t) const {
        if (t.offset > size_) throw std::runtime_error("native pack: tensor offset outside file");
        return file_.data() + t.offset;
    }

    void drop_cache() const {
        if (size_ != 0) file_.drop_cache(0, size_);
    }

private:
    static int type_id(const std::string& s, const std::string& path, size_t lineno) {
        static const std::map<std::string, int> ids = {
            {"F32", 0}, {"F16", 1}, {"Q4_0", 2}, {"Q4_1", 3}, {"Q5_0", 6}, {"Q5_1", 7}, {"Q8_0", 8},
            {"Q2_K", 10}, {"Q3_K", 11}, {"Q4_K", 12}, {"Q5_K", 13}, {"Q6_K", 14}, {"IQ4_NL", 20},
            {"IQ4_XS", 23}, {"BF16", 30}, {"MXFP4", 39}, {"Q2_0", 42},
            {"AutoRound4", 0x58530006}, {"AutoRound8", 0x58530007},
            {"AutoRound3", 0x58530008}, {"AutoRound2", 0x58530009},
            {"AutoRoundG64Rot128", 0x5853000A},
            {"MXFP8Rows", (int) kNativeMxfp8Rows},
            {"Mxfp4", 0x58530005},
            {"MXFP4X4", 0x5853000C},
            {"Mxfp4X4", 0x5853000C},
        };
        const auto it = ids.find(s);
        if (it == ids.end())
            throw std::runtime_error("native pack: unknown tensor type '" + s + "' in " + path + ":" +
                                     std::to_string(lineno));
        return it->second;
    }

    std::string dir_;
    platform::MappedFile file_;
    uint64_t size_ = 0;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> index_;
};

}  // namespace strata::artifact
