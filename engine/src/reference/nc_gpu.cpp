// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/reference/nc_gpu.cpp - NemoChonk on the GPU (core/nemochonk.hpp) with nc_host's command line and dumps, so the
// two compare line by line (tools/xemaya/compare_nc.py):
//
//   nc_gpu MODEL.gguf IDS OUT.f32 [--dump] [--layers L] [--chunk T] [--cells N] [--split L1,.. --devices D0,D1,..]
//
// IDS: comma-separated token ids.  OUT.f32: the last position's logits (with every layer).  --chunk 1 runs the prompt
// a token at a time (the decode path: the states and the cache carried between calls).  --split / --devices: layers
// L1.. on the second GPU and so on (runtime ordinals; a GPU may repeat, to check the hand-over on one).  Without
// them the runtime's first GPU (ONEAPI_DEVICE_SELECTOR picks it; level_zero:2 is this machine's iGPU).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/nemochonk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool g_dump = false;

void print(const char* name, int64_t l, const std::vector<float>& v, int64_t width, int64_t rows) {
    double sum = 0;
    for (float f : v) sum += f;
    std::printf("dump %s-%lld = {%lld, %lld} sum = %.6f vals", name, (long long) l, (long long) width, (long long) rows, sum);
    for (int64_t r = 0; r < rows; ++r) {
        if (rows > 6 && r >= 3 && r < rows - 3) continue;
        for (int64_t c = 0; c < width; ++c)
            if (width <= 6 || c < 3 || c >= width - 3) std::printf(" %.4f", v[(size_t) (r * width + c)]);
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr, "usage: nc_gpu MODEL.gguf IDS OUT.f32 [--dump] [--layers L] [--chunk T] [--cells N] "
                                 "[--split L1,.. --devices D0,D1,..]\n");
            return 2;
        }
        strata::core::NemoChonk::Options opt;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--dump") g_dump = true;
            else if (a == "--layers" && i + 1 < argc) opt.layers = std::atoll(argv[++i]);
            else if (a == "--chunk" && i + 1 < argc) opt.chunk = std::atoll(argv[++i]);
            else if (a == "--cells" && i + 1 < argc) opt.cells = std::atoll(argv[++i]);
            else if ((a == "--split" || a == "--devices") && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string v;
                while (std::getline(ss, v, ','))
                    if (a == "--split") opt.split.push_back(std::atoll(v.c_str()));
                    else opt.devices.push_back(std::atoi(v.c_str()));
            }
            else throw std::runtime_error("unknown argument " + a);
        }
        const strata::GgufModel gm = strata::GgufModel::open(argv[1]);
        strata::ModelSpec s;
        std::string err;
        if (!strata::read_model_spec(gm.meta(), s, err)) throw std::runtime_error(err);
        std::vector<int32_t> ids;
        {
            std::ifstream f(argv[2]);
            std::stringstream ss;
            ss << f.rdbuf();
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (tok.find_first_of("0123456789") != std::string::npos) ids.push_back((int32_t) std::atol(tok.c_str()));
        }
        if (ids.empty()) throw std::runtime_error("no token ids");
        opt.cells = std::max<int64_t>(opt.cells, (int64_t) ids.size());
        strata::core::NemoChonk nc;
        auto t0 = std::chrono::steady_clock::now();
        if (!nc.load(gm, s, opt, err)) throw std::runtime_error(err);
        auto t1 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "nc_gpu: loaded in %.1f s, %.2f GiB on the GPU\n",
                     std::chrono::duration<double>(t1 - t0).count(), nc.device_bytes() / 1073741824.0);
        if (nc.host_bytes() != 0)
            std::fprintf(stderr, "nc_gpu: %.2f GiB of routed expert weights in host RAM (NC_SPILL)\n",
                         nc.host_bytes() / 1073741824.0);
        std::fprintf(stderr, "nc_gpu: device_bytes=%llu host_bytes=%llu\n",
                     (unsigned long long) nc.device_bytes(), (unsigned long long) nc.host_bytes());
        if (g_dump)
            nc.set_dump([](const char* name, int64_t l, const float* dev, int64_t width, int64_t rows) {
                std::vector<float> h((size_t) (width * rows));
                if (!strata::gpu::copy(h.data(), dev, h.size() * 4)) throw std::runtime_error("dump copy failed");
                print(name, l, h, width, rows);
            });
        std::vector<float> logits((size_t) nc.vocab());
        if (!nc.forward(ids.data(), (int64_t) ids.size(), logits.data(), err)) throw std::runtime_error(err);
        auto t2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "nc_gpu: %zu tokens in %.2f s\n", ids.size(), std::chrono::duration<double>(t2 - t1).count());
        if (opt.layers > 0 && opt.layers < s.n_layer) return 0;
        int64_t best = 0;
        for (int64_t i = 1; i < (int64_t) logits.size(); ++i)
            if (logits[(size_t) i] > logits[(size_t) best]) best = i;
        std::fprintf(stderr, "pos %zu: argmax %lld (%.4f)\n", ids.size() - 1, (long long) best, logits[(size_t) best]);
        std::ofstream out(argv[3], std::ios::binary);
        out.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize) (logits.size() * 4));
        return out ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_gpu: %s\n", e.what());
        return 1;
    }
}
