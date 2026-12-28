// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/hip_arena.cpp - AMD HIP coarse-grained host-memory arena, pruned for XeWay (Intel Arc only).
// The HIP allocator/probe was removed in Stage A vendor pruning; callers fall back to the coherent host USM path.
#include "strata/core/hip_arena.hpp"
#include "strata/core/gpu.hpp"

namespace strata::core::hip_arena {

const char* mode_name(int /*mode*/) { return "coherent"; }

bool active() { return false; }

int choose(size_t /*bytes*/) { return kCoherent; }

bool alloc(void** p, size_t bytes, int /*mode*/, int* taken) {
    if (p == nullptr) return false;
    if (taken != nullptr) *taken = kCoherent;
    *p = nullptr;
    return gpu::alloc_host(p, bytes);
}

void free_arena(void* p) {
    if (p != nullptr) gpu::free(p);
}

bool free_if_owned(const void* /*p*/) { return false; }

bool is_owned(const void* /*p*/) { return false; }

bool contains(const void* /*p*/, int* /*owner_device*/) { return false; }

}  // namespace strata::core::hip_arena
