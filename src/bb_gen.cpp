#include "bb_gen.hpp"
#include "x86_encoder.hpp"
#include "platform.hpp"

#include <cstring>
#include <cstdio>
#include <sstream>
#include <iomanip>

namespace x86fid {

const char* topology_name(CfgTopology t) {
    switch (t) {
        case CfgTopology::LINEAR:       return "LINEAR";
        case CfgTopology::TRIANGLE:     return "TRIANGLE";
        case CfgTopology::DIAMOND:      return "DIAMOND";
        case CfgTopology::CHAIN:        return "CHAIN";
        case CfgTopology::LOOP:         return "LOOP";
        case CfgTopology::LOOP_DIAMOND: return "LOOP_DIAMOND";
    }
    return "UNKNOWN";
}

// ============================================================================
// Register selection helpers (never clobber RSP=4, R15=15, or loop_reg)
// ============================================================================
static Reg pick_gpr(Rng& rng, Reg protected_reg = RSP) {
    static constexpr Reg kPool[] = {
        RAX, RCX, RDX, RBX, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14
    };
    for (;;) {
        Reg r = kPool[rng.range(static_cast<uint32_t>(sizeof(kPool) / sizeof(kPool[0])))];
        if (r != protected_reg) return r;
    }
}

static Xmm pick_xmm(Rng& rng) {
    return static_cast<Xmm>(rng.range(16));
}

// Pick a safe memory offset in [0, 256 - width]
static int32_t pick_mem_off(Rng& rng, uint32_t width) {
    uint32_t max_off = 256 - width;
    // Mix aligned and unaligned offsets
    if (rng.range(3) == 0) {
        return static_cast<int32_t>(rng.range(max_off + 1)); // unaligned!
    }
    uint32_t step = (width >= 16) ? 16 : (width >= 8 ? 8 : (width >= 4 ? 4 : 2));
    return static_cast<int32_t>((rng.range((max_off / step) + 1)) * step);
}

// Pick a condition code whose required flags are ALL currently defined
static Cond pick_defined_cond(Rng& rng, uint64_t def_flags) {
    Cond candidates[16];
    uint32_t n = 0;
    auto add_if = [&](Cond cc, uint64_t req) {
        if ((def_flags & req) == req) candidates[n++] = cc;
    };
    add_if(CC_O,  FLAG_OF);
    add_if(CC_NO, FLAG_OF);
    add_if(CC_B,  FLAG_CF);
    add_if(CC_AE, FLAG_CF);
    add_if(CC_E,  FLAG_ZF);
    add_if(CC_NE, FLAG_ZF);
    add_if(CC_BE, FLAG_CF | FLAG_ZF);
    add_if(CC_A,  FLAG_CF | FLAG_ZF);
    add_if(CC_S,  FLAG_SF);
    add_if(CC_NS, FLAG_SF);
    add_if(CC_P,  FLAG_PF);
    add_if(CC_NP, FLAG_PF);
    add_if(CC_L,  FLAG_SF | FLAG_OF);
    add_if(CC_GE, FLAG_SF | FLAG_OF);
    add_if(CC_LE, FLAG_ZF | FLAG_SF | FLAG_OF);
    add_if(CC_G,  FLAG_ZF | FLAG_SF | FLAG_OF);
    if (n == 0) return CC_E; // unreachable if we emit an ALU op first
    return candidates[rng.range(n)];
}

// ============================================================================
// Emit a single random real x86-64 instruction (x86-64-v2 baseline)
// ============================================================================

static void emit_v3_insn(X86Encoder& e, Rng& rng, Reg protected_reg, const CpuFeatures& feat) {
    uint32_t pick = rng.range(24);
    if (pick < 5 && feat.bmi1) {
        Reg d = pick_gpr(rng, protected_reg);
        Reg s1 = pick_gpr(rng, RSP);
        Reg s2 = pick_gpr(rng, RSP);
        if (pick == 0)      e.andn64(d, s1, s2);
        else if (pick == 1) e.blsi64(d, s1);
        else if (pick == 2) e.blsmsk64(d, s1);
        else if (pick == 3) e.blsr64(d, s1);
        else                e.tzcnt64(d, s1);
    } else if (pick < 12 && feat.bmi2) {
        Reg d = pick_gpr(rng, protected_reg);
        Reg s1 = pick_gpr(rng, RSP);
        Reg s2 = pick_gpr(rng, RSP);
        if (pick == 5)       e.shlx64(d, s1, s2);
        else if (pick == 6)  e.shrx64(d, s1, s2);
        else if (pick == 7)  e.sarx64(d, s1, s2);
        else if (pick == 8)  e.rorx64(d, s1, static_cast<uint8_t>(rng.range(64)));
        else if (pick == 9)  e.bzhi64(d, s1, s2);
        else if (pick == 10) e.pdep64(d, s1, s2);
        else                 e.pext64(d, s1, s2);
    } else if (pick < 20 && feat.avx2) {
        Xmm d = pick_xmm(rng), s1 = pick_xmm(rng), s2 = pick_xmm(rng);
        switch (pick) {
            case 12: e.vpaddd_128(d, s1, s2); break;
            case 13: e.vpsubd_128(d, s1, s2); break;
            case 14: e.vpxor_128(d, s1, s2); break;
            case 15: e.vpshufb_128(d, s1, s2); break;
            case 16: e.vpmulld_128(d, s1, s2); break;
            case 17: e.vpsllvd_128(d, s1, s2); break;
            case 18: e.vpsrlvd_128(d, s1, s2); break;
            default: e.vpsravd_128(d, s1, s2); break;
        }
    } else if (feat.fma) {
        Xmm d  = static_cast<Xmm>(8 + rng.range(4)); // FP32 finite lanes in XMM8..11
        Xmm s1 = static_cast<Xmm>(8 + rng.range(4));
        Xmm s2 = static_cast<Xmm>(8 + rng.range(4));
        if (pick == 20)      e.vfmadd213ps_128(d, s1, s2);
        else if (pick == 21) e.vfmsub213ps_128(d, s1, s2);
        else if (pick == 22) e.vfnmadd213ps_128(d, s1, s2);
        else {
            Xmm dd  = static_cast<Xmm>(12 + rng.range(4)); // FP64 finite lanes in XMM12..15
            Xmm ds1 = static_cast<Xmm>(12 + rng.range(4));
            Xmm ds2 = static_cast<Xmm>(12 + rng.range(4));
            e.vfmadd213pd_128(dd, ds1, ds2);
        }
    } else {
        // Fallback to standard ALU if host lacks the selected v3 extension
        e.alu64_rr(X86Encoder::ALU_ADD, pick_gpr(rng, protected_reg), pick_gpr(rng, RSP));
    }
}

static void emit_random_insn(X86Encoder& e, Rng& rng, Reg protected_reg, const CpuFeatures& feat, IsaLevel isa) {
    if (isa == IsaLevel::V3 && rng.range(100) < 30) {
        emit_v3_insn(e, rng, protected_reg, feat);
        return;
    }
    uint32_t cat = rng.range(100);

    if (cat < 28) {
        // Integer ALU reg-reg (64/32/16/8-bit)
        static constexpr X86Encoder::AluOp kOps[] = {
            X86Encoder::ALU_ADD, X86Encoder::ALU_SUB, X86Encoder::ALU_AND,
            X86Encoder::ALU_OR,  X86Encoder::ALU_XOR, X86Encoder::ALU_CMP,
            X86Encoder::ALU_ADC, X86Encoder::ALU_SBB
        };
        uint32_t op_idx = rng.range(8);
        // Only emit ADC/SBB if CF is defined
        if ((op_idx == 6 || op_idx == 7) && !(e.defined_flags & FLAG_CF)) {
            op_idx = rng.range(6);
        }
        auto op = kOps[op_idx];
        Reg d = pick_gpr(rng, protected_reg);
        Reg s = pick_gpr(rng, RSP);
        uint32_t w = rng.range(10);
        if (w < 4)      e.alu64_rr(op, d, s);
        else if (w < 7) e.alu32_rr(op, d, s);
        else if (w < 9) e.alu16_rr(op, d, s);
        else            e.alu8_rr(op, d, s);
    } else if (cat < 38) {
        // Integer ALU reg-imm, NEG, NOT, INC, DEC, TEST
        Reg d = pick_gpr(rng, protected_reg);
        uint32_t sub = rng.range(7);
        if (sub == 0) {
            int32_t imm = rng.range_signed(-2048, 2047);
            auto op = static_cast<X86Encoder::AluOp>(rng.range(6));
            if ((op == X86Encoder::ALU_ADC || op == X86Encoder::ALU_SBB) && !(e.defined_flags & FLAG_CF))
                op = X86Encoder::ALU_ADD;
            if (rng.range(2)) e.alu64_ri32(op, d, imm);
            else              e.alu32_ri32(op, d, imm);
        } else if (sub == 1) {
            if (rng.range(2)) e.neg64(d); else e.neg32(d);
        } else if (sub == 2) {
            if (rng.range(2)) e.not64(d); else e.not32(d);
        } else if (sub == 3) {
            if (rng.range(2)) e.inc64(d); else e.inc32(d);
        } else if (sub == 4) {
            if (rng.range(2)) e.dec64(d); else e.dec32(d);
        } else if (sub == 5) {
            Reg s = pick_gpr(rng, RSP);
            if (rng.range(2)) e.test64_rr(d, s); else e.test32_rr(d, s);
        } else {
            Reg s = pick_gpr(rng, RSP);
            if (rng.range(2)) e.imul64_rr(d, s);
            else              e.imul32_rri8(d, s, static_cast<int8_t>(rng.range_signed(-64, 63)));
        }
    } else if (cat < 50) {
        // Shifts, rotates, SHLD/SHRD, bit ops, BSWAP, POPCNT
        Reg d = pick_gpr(rng, protected_reg);
        uint32_t sub = rng.range(6);
        if (sub < 3) {
            static constexpr X86Encoder::ShiftOp kSh[] = {
                X86Encoder::SH_SHL, X86Encoder::SH_SHR, X86Encoder::SH_SAR,
                X86Encoder::SH_ROL, X86Encoder::SH_ROR
            };
            auto op = kSh[rng.range(5)];
            uint8_t cnt = static_cast<uint8_t>(rng.range(3) == 0 ? 1 : rng.range(64));
            if (rng.range(2)) e.shift64_imm(op, d, cnt);
            else              e.shift32_imm(op, d, cnt & 31);
        } else if (sub == 3) {
            Reg s = pick_gpr(rng, RSP);
            uint8_t cnt = static_cast<uint8_t>(rng.range(64));
            if (rng.range(2)) e.shld64_imm(d, s, cnt);
            else              e.shrd64_imm(d, s, cnt);
        } else if (sub == 4) {
            uint8_t ext = static_cast<uint8_t>(4 + rng.range(4)); // BT/BTS/BTR/BTC
            e.bt64_imm(ext, d, static_cast<uint8_t>(rng.range(64)));
        } else {
            uint32_t b = rng.range(3);
            if (b == 0 && feat.popcnt) {
                e.popcnt64(d, pick_gpr(rng, RSP));
            } else if (b == 1) {
                if (rng.range(2)) e.bswap64(d); else e.bswap32(d);
            } else {
                Reg s = pick_gpr(rng, RSP);
                uint32_t ext_kind = rng.range(5);
                if (ext_kind == 0)      e.movzx64_8(d, s);
                else if (ext_kind == 1) e.movzx64_16(d, s);
                else if (ext_kind == 2) e.movsx64_8(d, s);
                else if (ext_kind == 3) e.movsx64_16(d, s);
                else                    e.movsxd(d, s);
            }
        }
    } else if (cat < 60) {
        // CMOVcc, SETcc, LEA SIB, XCHG
        Reg d = pick_gpr(rng, protected_reg);
        uint32_t sub = rng.range(4);
        if (sub == 0 && e.defined_flags != 0) {
            Cond cc = pick_defined_cond(rng, e.defined_flags);
            Reg s = pick_gpr(rng, RSP);
            if (rng.range(2)) e.cmovcc64(cc, d, s);
            else              e.cmovcc32(cc, d, s);
        } else if (sub == 1 && e.defined_flags != 0) {
            Cond cc = pick_defined_cond(rng, e.defined_flags);
            e.setcc(cc, d);
        } else if (sub == 2) {
            Reg base = pick_gpr(rng, RSP);
            Reg idx  = pick_gpr(rng, RSP);
            uint8_t scale = static_cast<uint8_t>(rng.range(4));
            int32_t disp  = rng.range_signed(-256, 256);
            if (rng.range(2)) e.lea64_sib(d, base, idx, scale, disp);
            else              e.lea32_sib(d, base, idx, scale, disp);
        } else {
            Reg s = pick_gpr(rng, protected_reg);
            if (rng.range(2)) e.xchg64(d, s); else e.xchg32(d, s);
        }
    } else if (cat < 76) {
        // Scratchpad memory loads, stores, and read-modify-write via R15
        uint32_t sub = rng.range(6);
        if (sub < 2) {
            Reg d = pick_gpr(rng, protected_reg);
            uint32_t w = rng.range(4);
            if (w == 0)      e.mov64_load(d, R15, pick_mem_off(rng, 8));
            else if (w == 1) e.mov32_load(d, R15, pick_mem_off(rng, 4));
            else if (w == 2) e.mov16_load(d, R15, pick_mem_off(rng, 2));
            else             e.mov8_load(d, R15, pick_mem_off(rng, 1));
        } else if (sub < 4) {
            Reg s = pick_gpr(rng, RSP);
            uint32_t w = rng.range(4);
            if (w == 0)      e.mov64_store(R15, pick_mem_off(rng, 8), s);
            else if (w == 1) e.mov32_store(R15, pick_mem_off(rng, 4), s);
            else if (w == 2) e.mov16_store(R15, pick_mem_off(rng, 2), s);
            else             e.mov8_store(R15, pick_mem_off(rng, 1), s);
        } else if (sub == 4) {
            Reg s = pick_gpr(rng, RSP);
            static constexpr X86Encoder::AluOp kMemOps[] = {
                X86Encoder::ALU_ADD, X86Encoder::ALU_SUB, X86Encoder::ALU_XOR,
                X86Encoder::ALU_AND, X86Encoder::ALU_OR
            };
            auto op = kMemOps[rng.range(5)];
            if (rng.range(2)) e.alu64_mr(op, R15, pick_mem_off(rng, 8), s);
            else              e.alu32_mr(op, R15, pick_mem_off(rng, 4), s);
        } else {
            Xmm x = pick_xmm(rng);
            int32_t off = pick_mem_off(rng, 16);
            if (rng.range(2)) e.movdqu_load(x, R15, off);
            else              e.movdqu_store(R15, off, x);
        }
    } else {
        // SSE2 / SSSE3 / SSE4.1 SIMD instructions (integer + packed FP)
        Xmm d = pick_xmm(rng);
        Xmm s = pick_xmm(rng);
        uint32_t op = rng.range(26);
        switch (op) {
            case 0:  e.paddb(d, s); break;
            case 1:  e.paddw(d, s); break;
            case 2:  e.paddd(d, s); break;
            case 3:  e.paddq(d, s); break;
            case 4:  e.psubb(d, s); break;
            case 5:  e.psubw(d, s); break;
            case 6:  e.psubd(d, s); break;
            case 7:  e.psubq(d, s); break;
            case 8:  e.pmullw(d, s); break;
            case 9:  e.pmaddwd(d, s); break;
            case 10: e.pand(d, s); break;
            case 11: e.por(d, s); break;
            case 12: e.pxor(d, s); break;
            case 13: e.pcmpeqd(d, s); break;
            case 14: e.pcmpgtd(d, s); break;
            case 15: e.punpcklwd(d, s); break;
            case 16: e.pminsw(d, s); break;
            case 17: e.pmaxsw(d, s); break;
            case 18: e.pshufd(d, s, static_cast<uint8_t>(rng.range(256))); break;
            case 19: {
                uint8_t sh = static_cast<uint8_t>(rng.range(36)); // includes >=32 edge case!
                uint32_t k = rng.range(3);
                if (k == 0) e.pslld_imm(d, sh);
                else if (k == 1) e.psrld_imm(d, sh);
                else e.psrad_imm(d, sh);
                break;
            }
            case 20:
                if (feat.ssse3) e.pshufb(d, s);
                else e.pshufd(d, s, static_cast<uint8_t>(rng.range(256)));
                break;
            case 21:
                if (feat.ssse3) e.pabsd(d, s);
                else e.paddd(d, s);
                break;
            case 22:
                if (feat.sse41) e.pmulld(d, s);
                else e.pmullw(d, s);
                break;
            case 23: {
                // Packed FP32 (using finite lanes in XMM8..15 or general XMMs)
                Xmm fd = static_cast<Xmm>(8 + rng.range(8));
                Xmm fs = static_cast<Xmm>(8 + rng.range(8));
                uint32_t fk = rng.range(5);
                if (fk == 0) e.addps(fd, fs);
                else if (fk == 1) e.subps(fd, fs);
                else if (fk == 2) e.mulps(fd, fs);
                else if (fk == 3) e.minps(fd, fs);
                else e.maxps(fd, fs);
                break;
            }
            case 24: {
                Xmm fd = static_cast<Xmm>(8 + rng.range(8));
                Xmm fs = static_cast<Xmm>(8 + rng.range(8));
                uint32_t fk = rng.range(3);
                if (fk == 0) e.addpd(fd, fs);
                else if (fk == 1) e.subpd(fd, fs);
                else e.mulpd(fd, fs);
                break;
            }
            case 25: {
                if (rng.range(2)) {
                    e.movq_xmm_gpr(d, pick_gpr(rng, RSP));
                } else {
                    e.movq_gpr_xmm(pick_gpr(rng, protected_reg), s);
                }
                break;
            }
        }
    }
}

static uint32_t emit_basic_block(X86Encoder& e, Rng& rng, uint32_t min_insns, uint32_t max_insns,
                                 Reg protected_reg, const CpuFeatures& feat, IsaLevel isa) {
    uint32_t n = min_insns + rng.range(max_insns - min_insns + 1);
    for (uint32_t i = 0; i < n; ++i) {
        emit_random_insn(e, rng, protected_reg, feat, isa);
    }
    return n;
}

// Ensure at least one well-defined flag comparison before a branch
static void emit_branch_prep(X86Encoder& e, Rng& rng, Reg protected_reg) {
    Reg a = pick_gpr(rng, protected_reg);
    Reg b = pick_gpr(rng, RSP);
    if (rng.range(2)) e.alu64_rr(X86Encoder::ALU_CMP, a, b);
    else              e.test64_rr(a, b);
}

static void init_deterministic_state(CpuState& st, Rng& rng) {
    std::memset(&st, 0, sizeof(st));
    static constexpr uint64_t kEdgeVals[] = {
        0ULL, 1ULL, ~0ULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
        0x00000000FFFFFFFFULL, 0x000000007FFFFFFFULL, 0x0000000080000000ULL,
        0x0F0F0F0F0F0F0F0FULL, 0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL
    };
    for (int i = 0; i < 16; ++i) {
        if (i == RSP || i == R15) { st.gpr[i] = 0; continue; }
        if (rng.range(4) == 0) {
            st.gpr[i] = kEdgeVals[rng.range(static_cast<uint32_t>(sizeof(kEdgeVals)/sizeof(kEdgeVals[0])))];
        } else {
            st.gpr[i] = rng.next64();
        }
    }
    st.rflags = (rng.next64() & FLAGS_ARITH_ALL) | 0x202ULL;
    st.mxcsr = 0x1F80u; // default masked exceptions, round-to-nearest-even

    // XMM0..7: integer bit patterns; XMM8..15: clean finite floats/doubles + occasional -0.0
    for (int i = 0; i < 8; ++i) {
        uint64_t lo = rng.next64(), hi = rng.next64();
        std::memcpy(&st.xmm[i][0], &lo, 8);
        std::memcpy(&st.xmm[i][8], &hi, 8);
    }
    static constexpr float kFloats[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1.5f, -2.25f, 3.125f, -0.125f, 16.5f, -32.75f, 0.5f, 7.0f
    };
    for (int i = 8; i < 16; ++i) {
        if (i < 12) {
            float f[4];
            for (int lane = 0; lane < 4; ++lane) {
                f[lane] = kFloats[rng.range(static_cast<uint32_t>(sizeof(kFloats)/sizeof(kFloats[0])))];
            }
            std::memcpy(&st.xmm[i][0], f, 16);
        } else {
            double d[2];
            for (int lane = 0; lane < 2; ++lane) {
                d[lane] = static_cast<double>(kFloats[rng.range(static_cast<uint32_t>(sizeof(kFloats)/sizeof(kFloats[0])))]);
            }
            std::memcpy(&st.xmm[i][0], d, 16);
        }
    }

    for (size_t i = 0; i < sizeof(st.mem); i += 8) {
        uint64_t v = rng.next64();
        std::memcpy(&st.mem[i], &v, 8);
    }
}

BbResult run_single_bb(uint32_t bb_id, uint64_t global_seed,
                       const Trampoline& tramp, void* exec_buf, size_t exec_buf_sz,
                       bool keep_code, bool keep_state, IsaLevel isa) {
    // Per-BB independent deterministic seed (supports exact --bb N bisection!)
    SplitMix64 seeder(global_seed ^ (static_cast<uint64_t>(bb_id + 1) * 0x9E3779B97F4A7C15ULL));
    Rng rng(seeder.next());

    const CpuFeatures& feat = get_cpu_features();
    CpuState state{};
    init_deterministic_state(state, rng);

    // Select CFG topology
    uint32_t roll = rng.range(100);
    CfgTopology topo = CfgTopology::LINEAR;
    if (roll < 15)      topo = CfgTopology::LINEAR;
    else if (roll < 30) topo = CfgTopology::TRIANGLE;
    else if (roll < 55) topo = CfgTopology::DIAMOND;
    else if (roll < 70) topo = CfgTopology::CHAIN;
    else if (roll < 90) topo = CfgTopology::LOOP;
    else                topo = CfgTopology::LOOP_DIAMOND;

    X86Encoder e;
    uint32_t blocks = 0;
    uint32_t insns = 0;

    switch (topo) {
        case CfgTopology::LINEAR: {
            blocks = 1;
            insns += emit_basic_block(e, rng, 18, 36, RSP, feat, isa);
            break;
        }
        case CfgTopology::TRIANGLE: {
            Label l_merge;
            blocks = 3;
            insns += emit_basic_block(e, rng, 6, 12, RSP, feat, isa);
            emit_branch_prep(e, rng, RSP); insns++;
            Cond cc = pick_defined_cond(rng, e.defined_flags);
            uint64_t flags_at_branch = e.defined_flags;
            e.jcc(cc, l_merge); insns++;
            insns += emit_basic_block(e, rng, 6, 14, RSP, feat, isa);
            uint64_t flags_from_then = e.defined_flags;
            e.bind(l_merge);
            e.defined_flags = flags_at_branch & flags_from_then;
            insns += emit_basic_block(e, rng, 5, 10, RSP, feat, isa);
            break;
        }
        case CfgTopology::DIAMOND: {
            Label l_else, l_merge;
            blocks = 4;
            insns += emit_basic_block(e, rng, 5, 10, RSP, feat, isa);
            emit_branch_prep(e, rng, RSP); insns++;
            Cond cc = pick_defined_cond(rng, e.defined_flags);
            uint64_t flags_at_branch = e.defined_flags;
            e.jcc(cc, l_else); insns++;
            // Then branch
            insns += emit_basic_block(e, rng, 6, 12, RSP, feat, isa);
            uint64_t flags_then = e.defined_flags;
            e.jmp(l_merge); insns++;
            // Else branch
            e.bind(l_else);
            e.defined_flags = flags_at_branch;
            insns += emit_basic_block(e, rng, 6, 12, RSP, feat, isa);
            uint64_t flags_else = e.defined_flags;
            // Merge
            e.bind(l_merge);
            e.defined_flags = flags_then & flags_else;
            insns += emit_basic_block(e, rng, 4, 8, RSP, feat, isa);
            break;
        }
        case CfgTopology::CHAIN: {
            blocks = 5;
            Label l_end;
            uint64_t merged_flags = FLAGS_ARITH_ALL;
            for (int b = 0; b < 4; ++b) {
                insns += emit_basic_block(e, rng, 4, 8, RSP, feat, isa);
                emit_branch_prep(e, rng, RSP); insns++;
                Cond cc = pick_defined_cond(rng, e.defined_flags);
                Label l_next;
                uint64_t f_pre = e.defined_flags;
                e.jcc(cc, (b == 3) ? l_end : l_next); insns++;
                if (b == 3) merged_flags &= f_pre;
                insns += emit_basic_block(e, rng, 2, 5, RSP, feat, isa);
                if (b < 3) {
                    e.bind(l_next);
                    e.defined_flags &= f_pre;
                }
            }
            e.bind(l_end);
            e.defined_flags &= merged_flags;
            insns += emit_basic_block(e, rng, 3, 6, RSP, feat, isa);
            break;
        }
        case CfgTopology::LOOP: {
            Label l_head;
            blocks = 3;
            uint32_t iters = 2 + rng.range(7); // 2..8 iterations (strictly bounded)
            insns += emit_basic_block(e, rng, 3, 6, R14, feat, isa);
            e.mov32_imm32(R14, iters); insns++;
            e.bind(l_head);
            e.defined_flags = 0;
            insns += emit_basic_block(e, rng, 8, 16, R14, feat, isa);
            e.dec32(R14); insns++;
            e.jcc(CC_NE, l_head); insns++;
            // After loop exit, ZF=1, SF/PF/AF/OF defined by DEC32
            insns += emit_basic_block(e, rng, 3, 6, RSP, feat, isa);
            break;
        }
        case CfgTopology::LOOP_DIAMOND: {
            Label l_head, l_else, l_merge;
            blocks = 6;
            uint32_t iters = 2 + rng.range(5); // 2..6 iterations
            insns += emit_basic_block(e, rng, 3, 5, R14, feat, isa);
            e.mov32_imm32(R14, iters); insns++;
            e.bind(l_head);
            e.defined_flags = 0;
            insns += emit_basic_block(e, rng, 4, 7, R14, feat, isa);
            emit_branch_prep(e, rng, R14); insns++;
            Cond cc = pick_defined_cond(rng, e.defined_flags);
            uint64_t f_br = e.defined_flags;
            e.jcc(cc, l_else); insns++;
            insns += emit_basic_block(e, rng, 4, 8, R14, feat, isa);
            uint64_t f_then = e.defined_flags;
            e.jmp(l_merge); insns++;
            e.bind(l_else);
            e.defined_flags = f_br;
            insns += emit_basic_block(e, rng, 4, 8, R14, feat, isa);
            uint64_t f_else = e.defined_flags;
            e.bind(l_merge);
            e.defined_flags = f_then & f_else;
            insns += emit_basic_block(e, rng, 3, 5, R14, feat, isa);
            e.dec32(R14); insns++;
            e.jcc(CC_NE, l_head); insns++;
            insns += emit_basic_block(e, rng, 3, 6, RSP, feat, isa);
            break;
        }
    }

    e.ret();
    insns++;

    // Copy to executable buffer and run through trampoline
    assert(e.code.size() <= exec_buf_sz);
    protect_mem(exec_buf, exec_buf_sz, MemProt::READ_WRITE);
    std::memcpy(exec_buf, e.code.data(), e.code.size());
    protect_mem(exec_buf, exec_buf_sz, MemProt::READ_EXEC);
    flush_icache(exec_buf, e.code.size());

    tramp.execute(state, exec_buf);

    // Mask RFLAGS strictly to architecturally-defined flags at exit!
    uint64_t def_mask = e.defined_flags & FLAGS_ARITH_ALL;
    state.rflags &= def_mask;
    // Mask MXCSR to status flags (bits 0..5) + control bits (bits 6..15), clearing reserved bits
    state.mxcsr &= 0xFFFFu;
    state.gpr[RSP] = 0;
    state.gpr[R15] = 0;

    // Hash full canonical post-state
    Sha256 h;
    h.update(state.gpr, sizeof(state.gpr));
    h.update_val(state.rflags);
    h.update_val(state.mxcsr);
    h.update(state.xmm, sizeof(state.xmm));
    h.update(state.mem, sizeof(state.mem));

    BbResult res;
    res.id = bb_id;
    res.topology = topo;
    res.block_count = blocks;
    res.insn_count = insns;
    res.code_bytes = static_cast<uint32_t>(e.code.size());
    res.defined_flags_mask = def_mask;
    res.digest = h.final();
    if (keep_code) res.machine_code = std::move(e.code);
    if (keep_state) res.post_state = state;
    return res;
}


BbResult exec_raw_with_bb_init(uint32_t bb_id, uint64_t global_seed,
                               const std::vector<uint8_t>& raw_code, uint64_t fmask,
                               const Trampoline& tramp, void* exec_buf, size_t exec_buf_sz,
                               bool keep_state) {
    SplitMix64 seeder(global_seed ^ (static_cast<uint64_t>(bb_id + 1) * 0x9E3779B97F4A7C15ULL));
    Rng rng(seeder.next());
    CpuState state{};
    init_deterministic_state(state, rng);

    assert(raw_code.size() <= exec_buf_sz);
    protect_mem(exec_buf, exec_buf_sz, MemProt::READ_WRITE);
    std::memcpy(exec_buf, raw_code.data(), raw_code.size());
    protect_mem(exec_buf, exec_buf_sz, MemProt::READ_EXEC);
    flush_icache(exec_buf, raw_code.size());

    tramp.execute(state, exec_buf);

    uint64_t def_mask = fmask & FLAGS_ARITH_ALL;
    state.rflags &= def_mask;
    state.mxcsr &= 0xFFFFu;
    state.gpr[RSP] = 0;
    state.gpr[R15] = 0;

    Sha256 h;
    h.update(state.gpr, sizeof(state.gpr));
    h.update_val(state.rflags);
    h.update_val(state.mxcsr);
    h.update(state.xmm, sizeof(state.xmm));
    h.update(state.mem, sizeof(state.mem));

    BbResult res;
    res.id = bb_id;
    res.code_bytes = static_cast<uint32_t>(raw_code.size());
    res.defined_flags_mask = def_mask;
    res.digest = h.final();
    if (keep_state) res.post_state = state;
    return res;
}

std::string format_cpu_state(const CpuState& st, uint64_t defined_flags_mask) {
    static const char* kGprNames[16] = {
        "RAX","RCX","RDX","RBX","RSP","RBP","RSI","RDI",
        "R8 ","R9 ","R10","R11","R12","R13","R14","R15"
    };
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 16; i += 2) {
        oss << "  " << kGprNames[i]   << "=0x" << std::setw(16) << st.gpr[i]
            << "  " << kGprNames[i+1] << "=0x" << std::setw(16) << st.gpr[i+1] << "\n";
    }
    oss << "  RFLAGS=0x" << std::setw(4) << st.rflags
        << " (mask=0x" << std::setw(4) << defined_flags_mask << ")"
        << "  MXCSR=0x" << std::setw(4) << st.mxcsr << "\n";
    for (int i = 0; i < 16; ++i) {
        uint64_t lo = 0, hi = 0;
        std::memcpy(&lo, &st.xmm[i][0], 8);
        std::memcpy(&hi, &st.xmm[i][8], 8);
        oss << "  XMM" << std::dec << std::setw(2) << std::setfill(' ') << i
            << std::hex << std::setfill('0')
            << "=0x" << std::setw(16) << hi << "_" << std::setw(16) << lo << "\n";
    }
    oss << "  MEM_SHA256=" << Sha256::hash_hex(st.mem, sizeof(st.mem), 16) << "\n";
    return oss.str();
}

} // namespace x86fid
