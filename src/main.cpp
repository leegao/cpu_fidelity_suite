#include "common.hpp"
#include "platform.hpp"
#include "tasks.hpp"
#include "bb_gen.hpp"
#include "trampoline.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <iostream>
#include <iomanip>
#include <sstream>

namespace x86fid {

const std::vector<TaskDesc>& get_all_tasks() {
    static std::vector<TaskDesc> tasks;
    if (tasks.empty()) {
        tasks.reserve(100);
        register_tasks_int_bit(tasks);
        register_tasks_mem_fp(tasks);
        register_tasks_simd(tasks);
        register_tasks_sys_alg(tasks);
        register_tasks_ext(tasks);
    }
    return tasks;
}

} // namespace x86fid

using namespace x86fid;

struct CliConfig {
    bool run_tasks = true;
    bool run_bb = true;
    bool list_only = false;
    bool self_check = false;
    bool skip_faults = false;
    bool verbose = false;
    bool dump_state = false;
    IsaLevel isa = IsaLevel::V2;
    int task_min = 1;
    int task_max = 100;
    uint32_t bb_start = 0;
    uint32_t bb_count = 1000;
    uint64_t seed = 0xF3CA8601C0FFEE42ULL;
    std::string disable_isa;
    // Shrinker / raw execution mode
    bool exec_raw = false;
    uint32_t init_bb = 0;
    uint64_t fmask = 0;
    std::string exec_hex;
};

static void print_usage(const char* argv0) {
    std::printf(
        "x86-64 CPU Fidelity & Differential Translation Test Suite (v1.1)\n"
        "Usage: %s [options]\n"
        "  (no args)              Autorun all 100 representative tasks + 1,000 random basic blocks\n"
        "  --only-tasks           Run only the 100 representative tasks\n"
        "  --only-bb              Run only the 1,000 random basic-block sequences\n"
        "  --isa=v2 | --isa=v3    Random BB ISA tier (v2=default SSE4.2/POPCNT, v3=+BMI1/BMI2/AVX2/FMA3)\n"
        "  --disable-isa <csv>    Disable CPUID features for testing partial-ISA SKIPs (e.g. avx,avx2,bmi2)\n"
        "  --task <N>             Run a single task ID (1..100)\n"
        "  --task-range <A>-<B>   Run task IDs A through B\n"
        "  --bb <N>               Run a single basic-block sequence ID\n"
        "  --bb-range <A>-<B>     Run basic-block IDs A through B (inclusive)\n"
        "  --bb-count <N>         Number of basic-block sequences (default: 1000)\n"
        "  --seed <hex64>         Global PRNG seed (default: 0xF3CA8601C0FFEE42)\n"
        "  --skip-faults          Skip T069 (#DE) and T070 (#PF) fault-recovery tasks\n"
        "  --verbose              Print full SHA-256 hashes and emitted x86-64 machine code hex\n"
        "  --dump-state           Print full post-execution GPR/RFLAGS/MXCSR/XMM state for BBs\n"
        "  --exec-hex <hex>       Execute raw x86-64 hex bytes with --init-bb <N> state (for tools/shrink_bb.py)\n"
        "  --init-bb <N>          BB ID whose deterministic initial CpuState is loaded for --exec-hex\n"
        "  --fmask <hex>          RFLAGS mask for --exec-hex (default: 0x0)\n"
        "  --self-check           Verify determinism by running a sample twice and asserting identical hashes\n"
        "  --list                 List all 100 representative tasks and exit\n"
        "  --help                 Show this help message\n",
        argv0);
}

static bool parse_range(const char* s, int& lo, int& hi) {
    const char* dash = std::strchr(s, '-');
    if (!dash) return false;
    lo = std::atoi(s);
    hi = std::atoi(dash + 1);
    return lo <= hi;
}

static bool parse_hex_bytes(const std::string& hex, std::vector<uint8_t>& out) {
    if (hex.empty() || (hex.size() % 2) != 0) return false;
    out.clear();
    out.reserve(hex.size() / 2);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < hex.size(); i += 2) {
        int hi = nib(hex[i]), lo = nib(hex[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return true;
}

static bool parse_args(int argc, char** argv, CliConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--list") {
            cfg.list_only = true;
        } else if (a == "--only-tasks") {
            cfg.run_tasks = true; cfg.run_bb = false;
        } else if (a == "--only-bb") {
            cfg.run_tasks = false; cfg.run_bb = true;
        } else if (a == "--isa=v2") {
            cfg.isa = IsaLevel::V2;
        } else if (a == "--isa=v3") {
            cfg.isa = IsaLevel::V3;
        } else if (a == "--disable-isa" && i + 1 < argc) {
            cfg.disable_isa = argv[++i];
        } else if (a == "--skip-faults") {
            cfg.skip_faults = true;
        } else if (a == "--verbose" || a == "-v") {
            cfg.verbose = true;
        } else if (a == "--dump-state") {
            cfg.dump_state = true;
        } else if (a == "--self-check") {
            cfg.self_check = true;
        } else if (a == "--task" && i + 1 < argc) {
            cfg.run_tasks = true; cfg.run_bb = false;
            cfg.task_min = cfg.task_max = std::atoi(argv[++i]);
        } else if (a == "--task-range" && i + 1 < argc) {
            cfg.run_tasks = true; cfg.run_bb = false;
            if (!parse_range(argv[++i], cfg.task_min, cfg.task_max)) return false;
        } else if (a == "--bb" && i + 1 < argc) {
            cfg.run_tasks = false; cfg.run_bb = true;
            cfg.bb_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
            cfg.bb_count = 1;
        } else if (a == "--bb-range" && i + 1 < argc) {
            cfg.run_tasks = false; cfg.run_bb = true;
            int lo = 0, hi = 0;
            if (!parse_range(argv[++i], lo, hi) || lo < 0) return false;
            cfg.bb_start = static_cast<uint32_t>(lo);
            cfg.bb_count = static_cast<uint32_t>(hi - lo + 1);
        } else if (a == "--bb-count" && i + 1 < argc) {
            cfg.bb_count = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (a == "--seed" && i + 1 < argc) {
            cfg.seed = std::strtoull(argv[++i], nullptr, 0);
        } else if (a == "--exec-hex" && i + 1 < argc) {
            cfg.exec_raw = true;
            cfg.exec_hex = argv[++i];
        } else if (a == "--init-bb" && i + 1 < argc) {
            cfg.init_bb = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (a == "--fmask" && i + 1 < argc) {
            cfg.fmask = std::strtoull(argv[++i], nullptr, 0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    CliConfig cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 2;
    }

    if (!cfg.disable_isa.empty()) {
        disable_cpu_features_csv(cfg.disable_isa);
    }

    const auto& tasks = get_all_tasks();
    if (cfg.list_only) {
        std::printf("# Total representative tasks: %zu\n", tasks.size());
        for (const auto& t : tasks) {
            std::printf("T%03d  %-24s  [%-16s]  req=%-10s  %s\n",
                        t.id, t.name, t.category, t.isa_req, t.summary);
        }
        return 0;
    }

    // Raw hex execution mode for tools/shrink_bb.py
    if (cfg.exec_raw) {
        std::vector<uint8_t> raw;
        if (!parse_hex_bytes(cfg.exec_hex, raw)) {
            std::fprintf(stderr, "Invalid --exec-hex payload\n");
            return 2;
        }
        Trampoline tramp;
        size_t buf_sz = os_page_size() * 4;
        void* exec_buf = alloc_exec_mem(buf_sz, MemProt::READ_WRITE);
        BbResult r = exec_raw_with_bb_init(cfg.init_bb, cfg.seed, raw, cfg.fmask,
                                           tramp, exec_buf, buf_sz, cfg.dump_state);
        free_exec_mem(exec_buf, buf_sz);
        std::printf("EXEC BB%04u BYTES=%u FMASK=0x%04llx HASH=%s\n",
                    r.id, r.code_bytes, static_cast<unsigned long long>(r.defined_flags_mask),
                    Sha256::to_hex(r.digest, cfg.verbose ? 32 : 8).c_str());
        if (cfg.dump_state) {
            std::printf("%s", format_cpu_state(r.post_state, r.defined_flags_mask).c_str());
        }
        std::fflush(stdout);
        return 0;
    }

    const CpuFeatures& feat = get_cpu_features();
    std::printf("# SUITE=x86_fidelity_suite VERSION=1.1 ISA=%s\n",
                cfg.isa == IsaLevel::V3 ? "v3" : "v2");
    std::printf("# SEED=0x%016llx\n", static_cast<unsigned long long>(cfg.seed));
    std::printf("# CPU_VENDOR=%s CPU_BRAND=%s\n", feat.vendor, feat.brand);
    std::printf("# CPU_FEATURES=%s\n", format_cpu_features(feat).c_str());
#if defined(_WIN32)
    std::printf("# PLATFORM=windows-x86_64\n");
#else
    std::printf("# PLATFORM=linux-x86_64\n");
#endif
    std::fflush(stdout);

    if (cfg.self_check) {
        Trampoline tramp;
        size_t buf_sz = os_page_size() * 4;
        void* buf = alloc_exec_mem(buf_sz, MemProt::READ_WRITE);
        int mismatches = 0;
        for (int idx : {0, 1, 5, 10, 40, 60, 70, 99}) {
            auto r1 = tasks[idx].fn();
            auto r2 = tasks[idx].fn();
            if (r1.status != r2.status || r1.digest != r2.digest) {
                std::fprintf(stderr, "SELF_CHECK_FAIL task T%03d non-deterministic!\n", tasks[idx].id);
                ++mismatches;
            }
        }
        for (uint32_t bb : {0u, 1u, 17u, 123u, 499u, 999u}) {
            auto b1 = run_single_bb(bb, cfg.seed, tramp, buf, buf_sz, false, false, cfg.isa);
            auto b2 = run_single_bb(bb, cfg.seed, tramp, buf, buf_sz, false, false, cfg.isa);
            if (b1.digest != b2.digest) {
                std::fprintf(stderr, "SELF_CHECK_FAIL BB%04u non-deterministic!\n", bb);
                ++mismatches;
            }
        }
        free_exec_mem(buf, buf_sz);
        std::printf("SELF_CHECK=%s MISMATCHES=%d\n", mismatches == 0 ? "PASS" : "FAIL", mismatches);
        return mismatches == 0 ? 0 : 1;
    }

    Sha256 tasks_master, bb_master, combined_master;
    uint32_t tasks_ok = 0, tasks_skip = 0, tasks_fail = 0;
    size_t hash_bytes = cfg.verbose ? 32 : 8;

    // ------------------------------------------------------------------------
    // Part A: 100 Representative CPU Fidelity Tasks
    // ------------------------------------------------------------------------
    if (cfg.run_tasks) {
        for (const auto& t : tasks) {
            if (t.id < cfg.task_min || t.id > cfg.task_max) continue;
            TaskResult res;
            if (cfg.skip_faults && (t.id == 69 || t.id == 70)) {
                res = make_skip("skipped via --skip-faults");
            } else {
                res = t.fn();
            }

            if (res.status == Status::OK) {
                ++tasks_ok;
                tasks_master.update_val(t.id);
                tasks_master.update(res.digest.data(), res.digest.size());
                combined_master.update_val(t.id);
                combined_master.update(res.digest.data(), res.digest.size());
                std::printf("TASK T%03d %-24s OK   HASH=%s\n",
                            t.id, t.name, Sha256::to_hex(res.digest, hash_bytes).c_str());
            } else if (res.status == Status::SKIP) {
                ++tasks_skip;
                std::printf("TASK T%03d %-24s SKIP REASON=%s\n",
                            t.id, t.name, res.detail.c_str());
            } else {
                ++tasks_fail;
                std::printf("TASK T%03d %-24s FAIL REASON=%s\n",
                            t.id, t.name, res.detail.c_str());
            }
        }
        std::fflush(stdout);
    }

    // ------------------------------------------------------------------------
    // Part B: 1,000 Deterministically Randomly-Constructed REAL Basic Blocks
    // ------------------------------------------------------------------------
    uint32_t bb_done = 0;
    if (cfg.run_bb) {
        Trampoline tramp;
        size_t buf_sz = os_page_size() * 4;
        void* exec_buf = alloc_exec_mem(buf_sz, MemProt::READ_WRITE);
        if (!exec_buf) {
            std::fprintf(stderr, "FATAL: failed to allocate executable buffer\n");
            return 3;
        }
        for (uint32_t i = 0; i < cfg.bb_count; ++i) {
            uint32_t bb_id = cfg.bb_start + i;
            BbResult r = run_single_bb(bb_id, cfg.seed, tramp, exec_buf, buf_sz,
                                       cfg.verbose, cfg.dump_state, cfg.isa);
            ++bb_done;
            bb_master.update_val(r.id);
            bb_master.update(r.digest.data(), r.digest.size());
            combined_master.update_val(r.id);
            combined_master.update(r.digest.data(), r.digest.size());

            std::printf("BB   BB%04u %-12s B=%u I=%-3u BYTES=%-3u FMASK=0x%04llx HASH=%s\n",
                        r.id, topology_name(r.topology), r.block_count, r.insn_count,
                        r.code_bytes, static_cast<unsigned long long>(r.defined_flags_mask),
                        Sha256::to_hex(r.digest, hash_bytes).c_str());

            if (cfg.verbose && !r.machine_code.empty()) {
                std::printf("  CODE=");
                for (uint8_t b : r.machine_code) std::printf("%02x", b);
                std::printf("\n");
            }
            if (cfg.dump_state) {
                std::printf("%s", format_cpu_state(r.post_state, r.defined_flags_mask).c_str());
            }
        }
        free_exec_mem(exec_buf, buf_sz);
        std::fflush(stdout);
    }

    // ------------------------------------------------------------------------
    // Master Digests
    // ------------------------------------------------------------------------
    if (cfg.run_tasks) {
        std::printf("SUMMARY_TASKS OK=%u SKIP=%u FAIL=%u DIGEST=%s\n",
                    tasks_ok, tasks_skip, tasks_fail,
                    Sha256::to_hex(tasks_master.final(), 16).c_str());
    }
    if (cfg.run_bb) {
        std::printf("SUMMARY_BB    COUNT=%u DIGEST=%s\n",
                    bb_done, Sha256::to_hex(bb_master.final(), 16).c_str());
    }
    std::printf("SUMMARY_TOTAL DIGEST=%s\n",
                Sha256::to_hex(combined_master.final(), 16).c_str());
    std::fflush(stdout);
    return tasks_fail == 0 ? 0 : 1;
}
