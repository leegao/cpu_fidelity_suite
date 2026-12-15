#pragma once

#include "common.hpp"
#include "trampoline.hpp"
#include <string>
#include <vector>

namespace x86fid {

enum class CfgTopology : uint8_t {
    LINEAR = 0,
    TRIANGLE = 1,
    DIAMOND = 2,
    CHAIN = 3,
    LOOP = 4,
    LOOP_DIAMOND = 5
};

enum class IsaLevel : uint8_t {
    V2 = 2, // x86-64-v2 baseline (SSE2/SSSE3/SSE4.1/SSE4.2/POPCNT)
    V3 = 3  // x86-64-v3 (+ BMI1/BMI2/AVX/AVX2/FMA3 VEX instructions)
};

const char* topology_name(CfgTopology t);

struct BbRunOptions {
    uint64_t global_seed = 0xF3CA8601C0FFEE42ULL;
    uint32_t start_id = 0;
    uint32_t count = 1000;
    IsaLevel isa = IsaLevel::V2;
    bool verbose = false;
    bool dump_state = false;
};

struct BbResult {
    uint32_t id = 0;
    CfgTopology topology = CfgTopology::LINEAR;
    uint32_t block_count = 0;
    uint32_t insn_count = 0;
    uint32_t code_bytes = 0;
    uint64_t defined_flags_mask = 0;
    std::array<uint8_t, 32> digest{};
    std::vector<uint8_t> machine_code; // populated when verbose
    CpuState post_state{};             // populated when dump_state
};

// Deterministically builds, executes, and hashes a single basic-block sequence `bb_id`.
BbResult run_single_bb(uint32_t bb_id, uint64_t global_seed,
                       const Trampoline& tramp, void* exec_buf, size_t exec_buf_sz,
                       bool keep_code = false, bool keep_state = false,
                       IsaLevel isa = IsaLevel::V2);

// Executes arbitrary machine code bytes using the deterministic initial CpuState of `bb_id`.
// Used by tools/shrink_bb.py to delta-minimize failing basic blocks.
BbResult exec_raw_with_bb_init(uint32_t bb_id, uint64_t global_seed,
                               const std::vector<uint8_t>& raw_code, uint64_t fmask,
                               const Trampoline& tramp, void* exec_buf, size_t exec_buf_sz,
                               bool keep_state = false);

// Helper to format full CpuState for deep diffing
std::string format_cpu_state(const CpuState& st, uint64_t defined_flags_mask);

} // namespace x86fid
