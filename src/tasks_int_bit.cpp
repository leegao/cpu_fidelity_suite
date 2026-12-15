#include "tasks.hpp"
#include "task_helpers.hpp"
#include <immintrin.h>

namespace x86fid {

// ============================================================================
// Domain 1: Integer Arithmetic, Partial Registers & RFLAGS Fidelity (T001-T010)
// ============================================================================

// T001: 8/16/32/64-bit ADD/SUB full flag matrix (CF, PF, AF, ZF, SF, OF)
static TaskResult task_001_int_add_sub_flags() {
    Sha256 h;
    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, 0x0FULL, 0x10ULL, 0x7FULL, 0x80ULL, 0xFFULL,
        0x7FFFULL, 0x8000ULL, 0xFFFFULL,
        0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, ~0ULL
    };
    for (int width = 0; width < 4; ++width) {
        for (int is_sub = 0; is_sub < 2; ++is_sub) {
            X86Encoder e;
            auto op = is_sub ? X86Encoder::ALU_SUB : X86Encoder::ALU_ADD;
            if (width == 0)      e.alu8_rr(op, RAX, RCX);
            else if (width == 1) e.alu16_rr(op, RAX, RCX);
            else if (width == 2) e.alu32_rr(op, RAX, RCX);
            else                 e.alu64_rr(op, RAX, RCX);
            e.ret();
            for (uint64_t a : vals) {
                for (uint64_t b : vals) {
                    CpuState st = clean_state();
                    st.gpr[RAX] = a;
                    st.gpr[RCX] = b;
                    run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
                    h.update_val(st.gpr[RAX]);
                    h.update_val(st.rflags);
                }
            }
        }
    }
    return make_ok(h);
}

// T002: Multi-word 256-bit ADC/SBB carry/borrow chains
static TaskResult task_002_int_adc_sbb_256() {
    Sha256 h;
    X86Encoder e_adc, e_sbb;
    // Add [R8..R11] into [RAX..RBX] with initial CF
    e_adc.alu64_rr(X86Encoder::ALU_ADC, RAX, R8);
    e_adc.alu64_rr(X86Encoder::ALU_ADC, RCX, R9);
    e_adc.alu64_rr(X86Encoder::ALU_ADC, RDX, R10);
    e_adc.alu64_rr(X86Encoder::ALU_ADC, RBX, R11);
    e_adc.ret();

    e_sbb.alu64_rr(X86Encoder::ALU_SBB, RAX, R8);
    e_sbb.alu64_rr(X86Encoder::ALU_SBB, RCX, R9);
    e_sbb.alu64_rr(X86Encoder::ALU_SBB, RDX, R10);
    e_sbb.alu64_rr(X86Encoder::ALU_SBB, RBX, R11);
    e_sbb.ret();

    Rng rng(0x1002ULL);
    for (int i = 0; i < 64; ++i) {
        for (int cf = 0; cf < 2; ++cf) {
            CpuState st = clean_state();
            st.gpr[RAX] = (i % 4 == 0) ? ~0ULL : rng.next64();
            st.gpr[RCX] = (i % 4 == 1) ? ~0ULL : rng.next64();
            st.gpr[RDX] = (i % 4 == 2) ? 0ULL  : rng.next64();
            st.gpr[RBX] = rng.next64();
            st.gpr[R8]  = (i % 4 == 0) ? 1ULL  : rng.next64();
            st.gpr[R9]  = rng.next64();
            st.gpr[R10] = rng.next64();
            st.gpr[R11] = rng.next64();
            st.rflags = cf ? FLAG_CF : 0;

            CpuState st2 = st;
            run_code_snippet(e_adc.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.gpr[RAX]); h.update_val(st.gpr[RCX]);
            h.update_val(st.gpr[RDX]); h.update_val(st.gpr[RBX]);
            h.update_val(st.rflags);

            run_code_snippet(e_sbb.code, st2, FLAGS_ARITH_ALL);
            h.update_val(st2.gpr[RAX]); h.update_val(st2.gpr[RCX]);
            h.update_val(st2.gpr[RDX]); h.update_val(st2.gpr[RBX]);
            h.update_val(st2.rflags);
        }
    }
    return make_ok(h);
}

// T003: INC/DEC preserving CF while updating OF, SF, ZF, AF, PF
static TaskResult task_003_int_inc_dec_preserve_cf() {
    Sha256 h;
    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, 0x0FULL, 0x10ULL, 0x7FFFFFFFULL, 0x80000000ULL,
        0xFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, ~0ULL
    };
    X86Encoder e_inc64, e_dec64, e_inc32, e_dec32;
    e_inc64.inc64(RAX); e_inc64.ret();
    e_dec64.dec64(RAX); e_dec64.ret();
    e_inc32.inc32(RAX); e_inc32.ret();
    e_dec32.dec32(RAX); e_dec32.ret();

    const std::vector<uint8_t>* progs[4] = {&e_inc64.code, &e_dec64.code, &e_inc32.code, &e_dec32.code};
    for (auto* p : progs) {
        for (uint64_t v : vals) {
            for (int cf = 0; cf < 2; ++cf) {
                CpuState st = clean_state();
                st.gpr[RAX] = v;
                st.rflags = cf ? FLAG_CF : 0;
                run_code_snippet(*p, st, FLAGS_ARITH_ALL);
                h.update_val(st.gpr[RAX]);
                h.update_val(st.rflags);
            }
        }
    }
    return make_ok(h);
}

// T004: NEG edge cases (0, INT_MIN) and NOT preserving all flags
static TaskResult task_004_int_neg_not() {
    Sha256 h;
    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, ~0ULL, 0x0FULL, 0x10ULL, 0x80000000ULL,
        0x7FFFFFFFULL, 0x8000000000000000ULL, 0x7FFFFFFFFFFFFFFFULL
    };
    X86Encoder e_neg64, e_neg32, e_not64;
    e_neg64.neg64(RAX); e_neg64.ret();
    e_neg32.neg32(RAX); e_neg32.ret();
    e_not64.not64(RAX); e_not64.ret();

    for (uint64_t v : vals) {
        CpuState st = clean_state();
        st.gpr[RAX] = v;
        run_code_snippet(e_neg64.code, st, FLAGS_ARITH_ALL);
        h.update_val(st.gpr[RAX]); h.update_val(st.rflags);

        st = clean_state();
        st.gpr[RAX] = v;
        run_code_snippet(e_neg32.code, st, FLAGS_ARITH_ALL);
        h.update_val(st.gpr[RAX]); h.update_val(st.rflags);

        for (uint64_t fl : {uint64_t{0}, FLAGS_ARITH_ALL, FLAG_CF | FLAG_OF | FLAG_AF}) {
            st = clean_state();
            st.gpr[RAX] = v;
            st.rflags = fl;
            run_code_snippet(e_not64.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.gpr[RAX]); h.update_val(st.rflags);
        }
    }
    return make_ok(h);
}

// T005: Partial register writes (AL, AH, AX preserving upper bits; EAX zero-extending)
static TaskResult task_005_partial_reg_writes() {
    Sha256 h;
    X86Encoder e;
    // mov al, cl; mov ah, ch (0x88 0xEC); add ax, dx; add ebx, esi (zero-ext upper 32 of RBX!)
    e.mov8(RAX, RCX);
    e.db(0x88); e.db(0xEC); // mov ah, ch (no REX!)
    e.alu16_rr(X86Encoder::ALU_ADD, RAX, RDX);
    e.alu32_rr(X86Encoder::ALU_ADD, RBX, RSI);
    // Also test: mov dh, bl (0x88 0xDE) + add al, dh (0x00 0xF0)
    e.db(0x88); e.db(0xDE);
    e.db(0x00); e.db(0xF0);
    e.ret();

    Rng rng(0x1005ULL);
    for (int i = 0; i < 64; ++i) {
        CpuState st = clean_state();
        st.gpr[RAX] = rng.next64();
        st.gpr[RBX] = rng.next64() | 0xDEADBEEF00000000ULL;
        st.gpr[RCX] = rng.next64();
        st.gpr[RDX] = rng.next64();
        st.gpr[RSI] = rng.next64();
        run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
        h.update_val(st.gpr[RAX]);
        h.update_val(st.gpr[RBX]);
        h.update_val(st.gpr[RDX]);
        h.update_val(st.rflags);
    }
    return make_ok(h);
}

// T006: MUL/IMUL 8/16/32/64-bit widening & CF/OF overflow
static TaskResult task_006_mul_imul_widening() {
    Sha256 h;
    // 64-bit MUL RCX (48 F7 E1) and IMUL RCX (48 F7 E9), 32-bit MUL ECX (F7 E1), IMUL ECX (F7 E9)
    X86Encoder e_mul64, e_imul64, e_mul32, e_imul32;
    e_mul64.db(0x48); e_mul64.db(0xF7); e_mul64.db(0xE1); e_mul64.ret();
    e_imul64.db(0x48); e_imul64.db(0xF7); e_imul64.db(0xE9); e_imul64.ret();
    e_mul32.db(0xF7); e_mul32.db(0xE1); e_mul32.ret();
    e_imul32.db(0xF7); e_imul32.db(0xE9); e_imul32.ret();

    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, ~0ULL, 0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
        0x100000000ULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0x123456789ABCDEFULL
    };
    const std::vector<uint8_t>* progs[4] = {&e_mul64.code, &e_imul64.code, &e_mul32.code, &e_imul32.code};
    for (auto* p : progs) {
        for (uint64_t a : vals) {
            for (uint64_t b : vals) {
                CpuState st = clean_state();
                st.gpr[RAX] = a;
                st.gpr[RCX] = b;
                run_code_snippet(*p, st, FLAG_CF | FLAG_OF);
                h.update_val(st.gpr[RAX]);
                h.update_val(st.gpr[RDX]);
                h.update_val(st.rflags);
            }
        }
    }
    return make_ok(h);
}

// T007: DIV/IDIV 32/64-bit signed & unsigned quotient/remainder
static TaskResult task_007_div_idiv() {
    Sha256 h;
    // 64-bit IDIV RCX (48 F7 F9), DIV RCX (48 F7 F1), 32-bit IDIV ECX (F7 F9), DIV ECX (F7 F1)
    X86Encoder e_idiv64, e_div64, e_idiv32, e_div32;
    e_idiv64.db(0x48); e_idiv64.db(0x99); // CQO
    e_idiv64.db(0x48); e_idiv64.db(0xF7); e_idiv64.db(0xF9); e_idiv64.ret();
    e_div64.alu32_rr(X86Encoder::ALU_XOR, RDX, RDX);
    e_div64.db(0x48); e_div64.db(0xF7); e_div64.db(0xF1); e_div64.ret();
    e_idiv32.db(0x99); // CDQ
    e_idiv32.db(0xF7); e_idiv32.db(0xF9); e_idiv32.ret();
    e_div32.alu32_rr(X86Encoder::ALU_XOR, RDX, RDX);
    e_div32.db(0xF7); e_div32.db(0xF1); e_div32.ret();

    static constexpr int64_t dividends[] = {
        0, 1, -1, 7, -7, 1000003, -1000003, INT32_MAX, INT32_MIN,
        INT64_MAX, INT64_MIN + 1, 0x123456789ABCDEFLL, -0x123456789ABCDEFLL
    };
    static constexpr int64_t divisors[] = {
        1, -1, 2, -2, 3, -3, 7, -7, 255, -255, 65537, -65537, INT32_MAX
    };
    for (int64_t a : dividends) {
        for (int64_t b : divisors) {
            if (a == INT64_MIN && b == -1) continue;
            CpuState st = clean_state();
            st.gpr[RAX] = static_cast<uint64_t>(a);
            st.gpr[RCX] = static_cast<uint64_t>(b);
            run_code_snippet(e_idiv64.code, st, 0);
            h.update_val(st.gpr[RAX]); h.update_val(st.gpr[RDX]);

            st = clean_state();
            st.gpr[RAX] = static_cast<uint64_t>(a);
            st.gpr[RCX] = static_cast<uint64_t>(b) | 1ULL;
            run_code_snippet(e_div64.code, st, 0);
            h.update_val(st.gpr[RAX]); h.update_val(st.gpr[RDX]);

            int32_t a32 = static_cast<int32_t>(a);
            int32_t b32 = static_cast<int32_t>(b);
            if (b32 != 0 && !(a32 == INT32_MIN && b32 == -1)) {
                st = clean_state();
                st.gpr[RAX] = static_cast<uint32_t>(a32);
                st.gpr[RCX] = static_cast<uint32_t>(b32);
                run_code_snippet(e_idiv32.code, st, 0);
                h.update_val(st.gpr[RAX]); h.update_val(st.gpr[RDX]);

                st = clean_state();
                st.gpr[RAX] = static_cast<uint32_t>(a32);
                st.gpr[RCX] = static_cast<uint32_t>(b32);
                run_code_snippet(e_div32.code, st, 0);
                h.update_val(st.gpr[RAX]); h.update_val(st.gpr[RDX]);
            }
        }
    }
    return make_ok(h);
}

// T008: CMP/TEST flag parity (PF strictly low 8 bits!) & all 16 SETcc
static TaskResult task_008_cmp_test_setcc() {
    Sha256 h;
    X86Encoder e;
    e.alu64_rr(X86Encoder::ALU_CMP, RAX, RCX);
    for (int cc = 0; cc < 16; ++cc) {
        e.setcc(static_cast<Cond>(cc), RDX);
        e.mov8_store(R15, cc, RDX);
    }
    e.ret();

    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, 3ULL, 7ULL, 0x100ULL, 0x101ULL, 0xFFULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, ~0ULL
    };
    for (uint64_t a : vals) {
        for (uint64_t b : vals) {
            CpuState st = clean_state();
            st.gpr[RAX] = a;
            st.gpr[RCX] = b;
            run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
            h.update(st.mem, 16);
            h.update_val(st.rflags);
        }
    }
    return make_ok(h);
}

// T009: CMOVcc all 16 conditions + 32-bit CMOVcc unconditional upper-32 zero-ext!
static TaskResult task_009_cmovcc_zeroext() {
    Sha256 h;
    for (int cc = 0; cc < 16; ++cc) {
        X86Encoder e64, e32;
        e64.alu64_rr(X86Encoder::ALU_CMP, RAX, RCX);
        e64.cmovcc64(static_cast<Cond>(cc), RDX, RBX);
        e64.ret();

        e32.alu64_rr(X86Encoder::ALU_CMP, RAX, RCX);
        e32.cmovcc32(static_cast<Cond>(cc), RDX, RBX); // MUST zero upper 32 bits of RDX even if false!
        e32.ret();

        static constexpr uint64_t pairs[][2] = {
            {0, 0}, {1, 2}, {2, 1}, {0x8000000000000000ULL, 1}, {1, 0x8000000000000000ULL}, {~0ULL, 0}
        };
        for (auto& pr : pairs) {
            CpuState st = clean_state();
            st.gpr[RAX] = pr[0]; st.gpr[RCX] = pr[1];
            st.gpr[RDX] = 0xCAFEBABE11223344ULL;
            st.gpr[RBX] = 0xDEADBEEF55667788ULL;
            run_code_snippet(e64.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.gpr[RDX]);

            st = clean_state();
            st.gpr[RAX] = pr[0]; st.gpr[RCX] = pr[1];
            st.gpr[RDX] = 0xCAFEBABE11223344ULL;
            st.gpr[RBX] = 0xDEADBEEF55667788ULL;
            run_code_snippet(e32.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.gpr[RDX]);
        }
    }
    return make_ok(h);
}

// T010: CBW/CWDE/CDQE/CWD/CDQ/CQO, MOVSX/MOVZX/MOVSXD, BSWAP, XCHG
static TaskResult task_010_sign_zero_ext_bswap() {
    Sha256 h;
    X86Encoder e;
    e.db(0x66); e.db(0x98);             // CBW
    e.mov64_store(R15, 0, RAX);
    e.db(0x98);                         // CWDE
    e.mov64_store(R15, 8, RAX);
    e.db(0x48); e.db(0x98);             // CDQE
    e.mov64_store(R15, 16, RAX);
    e.db(0x48); e.db(0x99);             // CQO
    e.mov64_store(R15, 24, RDX);
    e.movzx64_8(R8, RCX);
    e.movzx64_16(R9, RCX);
    e.movsx64_8(R10, RCX);
    e.movsx64_16(R11, RCX);
    e.movsxd(R12, RCX);
    e.bswap64(R12);
    e.bswap32(R11);
    e.xchg32(R8, R9); // must zero upper 32 bits of both!
    e.ret();

    static constexpr uint64_t vals[] = {
        0ULL, 0x7FULL, 0x80ULL, 0x7FFFULL, 0x8000ULL,
        0x7FFFFFFFULL, 0x80000000ULL, 0xDEADBEEFCAFEBABEULL
    };
    for (uint64_t v : vals) {
        CpuState st = clean_state();
        st.gpr[RAX] = v;
        st.gpr[RCX] = v;
        run_code_snippet(e.code, st, 0);
        hash_cpu_state(h, st);
    }
    return make_ok(h);
}

// ============================================================================
// Domain 2: Bitwise, Shifts, Rotates & Bit Manipulation (T011-T020)
// ============================================================================

// T011: SHL/SHR/SAR count=0 (flags unchanged!), count=1 (OF defined), count masking
static TaskResult task_011_shifts_count_flags() {
    Sha256 h;
    static constexpr X86Encoder::ShiftOp ops[3] = {
        X86Encoder::SH_SHL, X86Encoder::SH_SHR, X86Encoder::SH_SAR
    };
    static constexpr uint8_t counts[] = {0, 1, 7, 31, 32, 33, 63, 64, 65};
    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, 0x80000000ULL, 0x40000000ULL,
        0x8000000000000000ULL, 0x4000000000000000ULL, 0xC000000000000001ULL, ~0ULL
    };
    for (auto op : ops) {
        for (uint8_t c : counts) {
            // Test variable CL shift (D3 /op for 32-bit, 48 D3 /op for 64-bit)
            X86Encoder e64, e32;
            e64.emit_rex(true, 0, 0, RAX); e64.db(0xD3); e64.emit_modrm_rr(op, RAX); e64.ret();
            e32.db(0xD3); e32.emit_modrm_rr(op, RAX); e32.ret();

            uint64_t mask64 = ((c & 63) == 0) ? FLAGS_ARITH_ALL
                            : (((c & 63) == 1) ? (FLAG_CF|FLAG_PF|FLAG_ZF|FLAG_SF|FLAG_OF)
                                               : (FLAG_CF|FLAG_PF|FLAG_ZF|FLAG_SF));
            uint64_t mask32 = ((c & 31) == 0) ? FLAGS_ARITH_ALL
                            : (((c & 31) == 1) ? (FLAG_CF|FLAG_PF|FLAG_ZF|FLAG_SF|FLAG_OF)
                                               : (FLAG_CF|FLAG_PF|FLAG_ZF|FLAG_SF));

            for (uint64_t v : vals) {
                CpuState st = clean_state();
                st.gpr[RAX] = v; st.gpr[RCX] = c; st.rflags = FLAG_CF | FLAG_OF | FLAG_AF;
                run_code_snippet(e64.code, st, mask64);
                h.update_val(st.gpr[RAX]); h.update_val(st.rflags);

                st = clean_state();
                st.gpr[RAX] = v; st.gpr[RCX] = c; st.rflags = FLAG_CF | FLAG_OF | FLAG_AF;
                run_code_snippet(e32.code, st, mask32);
                h.update_val(st.gpr[RAX]); h.update_val(st.rflags);
            }
        }
    }
    return make_ok(h);
}

// T012: ROL/ROR 8/16/32/64-bit including count=0, count=1 (CF/OF), wrap-around
static TaskResult task_012_rol_ror() {
    Sha256 h;
    static constexpr uint8_t counts[] = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64};
    static constexpr uint64_t vals[] = {0x8000000000000001ULL, 0xC000000000000000ULL, 0x123456789ABCDEF0ULL};
    for (int is_ror = 0; is_ror < 2; ++is_ror) {
        auto op = is_ror ? X86Encoder::SH_ROR : X86Encoder::SH_ROL;
        for (uint8_t c : counts) {
            X86Encoder e64, e32;
            e64.shift64_imm(op, RAX, c); e64.ret();
            e32.shift32_imm(op, RAX, c); e32.ret();
            uint64_t m64 = ((c & 63) == 0) ? FLAGS_ARITH_ALL : (((c & 63) == 1) ? (FLAG_CF|FLAG_OF) : FLAG_CF);
            uint64_t m32 = ((c & 31) == 0) ? FLAGS_ARITH_ALL : (((c & 31) == 1) ? (FLAG_CF|FLAG_OF) : FLAG_CF);
            for (uint64_t v : vals) {
                CpuState st = clean_state(); st.gpr[RAX] = v; st.rflags = FLAG_CF | FLAG_ZF;
                run_code_snippet(e64.code, st, m64);
                h.update_val(st.gpr[RAX]); h.update_val(st.rflags);

                st = clean_state(); st.gpr[RAX] = v; st.rflags = FLAG_CF | FLAG_ZF;
                run_code_snippet(e32.code, st, m32);
                h.update_val(st.gpr[RAX]); h.update_val(st.rflags);
            }
        }
    }
    return make_ok(h);
}

// T013: RCL/RCR rotate-through-carry (mod-9, mod-17, mod-33, mod-65 semantics!)
static TaskResult task_013_rcl_rcr() {
    Sha256 h;
    // D2 /2 = RCL r8, CL; D2 /3 = RCR r8, CL; 66 D3 /2 = RCL r16, CL; D3 /2 = RCL r32, CL; 48 D3 /2 = RCL r64, CL
    static constexpr uint8_t counts[] = {0, 1, 8, 9, 16, 17, 32, 33, 63};
    for (int width = 0; width < 4; ++width) {
        for (int is_rcr = 0; is_rcr < 2; ++is_rcr) {
            uint8_t ext = is_rcr ? 3 : 2;
            X86Encoder e;
            if (width == 0)      { e.db(0xD2); e.emit_modrm_rr(ext, RAX); }
            else if (width == 1) { e.db(0x66); e.db(0xD3); e.emit_modrm_rr(ext, RAX); }
            else if (width == 2) { e.db(0xD3); e.emit_modrm_rr(ext, RAX); }
            else                 { e.emit_rex(true, 0, 0, RAX); e.db(0xD3); e.emit_modrm_rr(ext, RAX); }
            e.ret();
            for (uint8_t c : counts) {
                for (int cf = 0; cf < 2; ++cf) {
                    CpuState st = clean_state();
                    st.gpr[RAX] = 0x9E3779B97F4A7C15ULL;
                    st.gpr[RCX] = c;
                    st.rflags = cf ? FLAG_CF : 0;
                    uint64_t fmask = (c == 1) ? (FLAG_CF | FLAG_OF) : FLAG_CF;
                    run_code_snippet(e.code, st, fmask);
                    h.update_val(st.gpr[RAX]);
                    h.update_val(st.rflags);
                }
            }
        }
    }
    return make_ok(h);
}

// T014: SHLD/SHRD 32/64-bit double-precision shifts
static TaskResult task_014_shld_shrd() {
    Sha256 h;
    static constexpr uint8_t counts[] = {0, 1, 5, 16, 31, 32, 63};
    for (uint8_t c : counts) {
        X86Encoder e_ld, e_rd;
        e_ld.shld64_imm(RAX, RCX, c); e_ld.ret();
        e_rd.shrd64_imm(RAX, RCX, c); e_rd.ret();
        uint64_t fmask = (c == 0) ? FLAGS_ARITH_ALL
                       : ((c == 1) ? (FLAG_CF|FLAG_PF|FLAG_ZF|FLAG_SF|FLAG_OF)
                                   : (FLAG_CF|FLAG_PF|FLAG_ZF|FLAG_SF));
        CpuState st = clean_state();
        st.gpr[RAX] = 0x8123456789ABCDEFULL;
        st.gpr[RCX] = 0xFEDCBA9876543210ULL;
        st.rflags = FLAG_CF | FLAG_OF;
        run_code_snippet(e_ld.code, st, fmask);
        h.update_val(st.gpr[RAX]); h.update_val(st.rflags);

        st = clean_state();
        st.gpr[RAX] = 0x8123456789ABCDEFULL;
        st.gpr[RCX] = 0xFEDCBA9876543210ULL;
        st.rflags = FLAG_CF | FLAG_OF;
        run_code_snippet(e_rd.code, st, fmask);
        h.update_val(st.gpr[RAX]); h.update_val(st.rflags);
    }
    return make_ok(h);
}

// T015: BT/BTS/BTR/BTC register & memory forms (including signed negative bit offsets!)
static TaskResult task_015_bt_mem_negative() {
    Sha256 h;
    // Memory BT/BTS/BTR/BTC [R15 + 64], RAX (49 0F A3/AB/B3/BB 47 40)
    static constexpr uint8_t opcodes[4] = {0xA3, 0xAB, 0xB3, 0xBB};
    static constexpr int64_t bit_offsets[] = {-129, -65, -64, -1, 0, 1, 63, 64, 127, 255};
    for (uint8_t op : opcodes) {
        X86Encoder e;
        e.emit_rex(true, RAX, 0, R15);
        e.db(0x0F); e.db(op);
        e.emit_modrm_mem(RAX, R15, 64);
        e.ret();
        for (int64_t boff : bit_offsets) {
            CpuState st = clean_state();
            for (int i = 0; i < 256; ++i) st.mem[i] = static_cast<uint8_t>((i * 37) ^ 0xA5);
            st.gpr[RAX] = static_cast<uint64_t>(boff);
            run_code_snippet(e.code, st, FLAG_CF);
            h.update_val(st.rflags);
            h.update(st.mem, 128);
        }
    }
    return make_ok(h);
}

// T016: BSF/BSR 16/32/64-bit
static TaskResult task_016_bsf_bsr() {
    Sha256 h;
    X86Encoder e_bsf64, e_bsr64, e_bsf32, e_bsr32;
    e_bsf64.emit_rex(true, RAX, 0, RCX); e_bsf64.db(0x0F); e_bsf64.db(0xBC); e_bsf64.emit_modrm_rr(RAX, RCX); e_bsf64.ret();
    e_bsr64.emit_rex(true, RAX, 0, RCX); e_bsr64.db(0x0F); e_bsr64.db(0xBD); e_bsr64.emit_modrm_rr(RAX, RCX); e_bsr64.ret();
    e_bsf32.db(0x0F); e_bsf32.db(0xBC); e_bsf32.emit_modrm_rr(RAX, RCX); e_bsf32.ret();
    e_bsr32.db(0x0F); e_bsr32.db(0xBD); e_bsr32.emit_modrm_rr(RAX, RCX); e_bsr32.ret();

    static constexpr uint64_t vals[] = {
        0ULL, 1ULL, 2ULL, 0x80000000ULL, 0x8000000000000000ULL,
        0x0000100000000000ULL, 0x0010000000100000ULL, ~0ULL
    };
    for (uint64_t v : vals) {
        for (const auto* p : {&e_bsf64.code, &e_bsr64.code, &e_bsf32.code, &e_bsr32.code}) {
            CpuState st = clean_state();
            st.gpr[RAX] = 0x1122334455667788ULL;
            st.gpr[RCX] = v;
            run_code_snippet(*p, st, FLAG_ZF);
            h.update_val(st.rflags);
            // Only hash destination when input is non-zero (dest is architecturally undefined when src==0)
            bool src_nz = (p == &e_bsf32.code || p == &e_bsr32.code) ? (static_cast<uint32_t>(v) != 0) : (v != 0);
            if (src_nz) h.update_val(st.gpr[RAX]);
        }
    }
    return make_ok(h);
}

// T017: POPCNT 16/32/64-bit
static TaskResult task_017_popcnt() {
    if (!get_cpu_features().popcnt) return make_skip("missing popcnt");
    Sha256 h;
    X86Encoder e64, e32;
    e64.popcnt64(RAX, RCX); e64.ret();
    e32.db(0xF3); e32.db(0x0F); e32.db(0xB8); e32.emit_modrm_rr(RAX, RCX); e32.ret();

    Rng rng(0x1017ULL);
    for (int i = 0; i < 64; ++i) {
        uint64_t v = (i == 0) ? 0ULL : ((i == 1) ? ~0ULL : rng.next64());
        CpuState st = clean_state(); st.gpr[RCX] = v;
        run_code_snippet(e64.code, st, FLAGS_ARITH_ALL);
        h.update_val(st.gpr[RAX]); h.update_val(st.rflags);

        st = clean_state(); st.gpr[RCX] = v;
        run_code_snippet(e32.code, st, FLAGS_ARITH_ALL);
        h.update_val(st.gpr[RAX]); h.update_val(st.rflags);
    }
    return make_ok(h);
}

// T018: LZCNT/TZCNT 32/64-bit including zero input (CF=1)
static TaskResult task_018_lzcnt_tzcnt() {
    const auto& f = get_cpu_features();
    if (!f.lzcnt || !f.bmi1) return make_skip("missing lzcnt/bmi1");
    Sha256 h;
    X86Encoder e_lz64, e_tz64, e_lz32, e_tz32;
    // LZCNT: F3 48 0F BD; TZCNT: F3 48 0F BC
    e_lz64.db(0xF3); e_lz64.emit_rex(true, RAX, 0, RCX); e_lz64.db(0x0F); e_lz64.db(0xBD); e_lz64.emit_modrm_rr(RAX, RCX); e_lz64.ret();
    e_tz64.db(0xF3); e_tz64.emit_rex(true, RAX, 0, RCX); e_tz64.db(0x0F); e_tz64.db(0xBC); e_tz64.emit_modrm_rr(RAX, RCX); e_tz64.ret();
    e_lz32.db(0xF3); e_lz32.db(0x0F); e_lz32.db(0xBD); e_lz32.emit_modrm_rr(RAX, RCX); e_lz32.ret();
    e_tz32.db(0xF3); e_tz32.db(0x0F); e_tz32.db(0xBC); e_tz32.emit_modrm_rr(RAX, RCX); e_tz32.ret();

    static constexpr uint64_t vals[] = {0ULL, 1ULL, 0x80000000ULL, 0x8000000000000000ULL, 0x0001000000001000ULL, ~0ULL};
    for (uint64_t v : vals) {
        for (const auto* p : {&e_lz64.code, &e_tz64.code, &e_lz32.code, &e_tz32.code}) {
            CpuState st = clean_state(); st.gpr[RCX] = v;
            run_code_snippet(*p, st, FLAG_CF | FLAG_ZF);
            h.update_val(st.gpr[RAX]); h.update_val(st.rflags);
        }
    }
    return make_ok(h);
}

// T019: LEA complex SIB addressing & flag preservation
static TaskResult task_019_lea_sib() {
    Sha256 h;
    X86Encoder e;
    e.lea64_sib(R8,  RAX, RCX, 0, -17);
    e.lea64_sib(R9,  RAX, RCX, 1, 127);
    e.lea64_sib(R10, RAX, RCX, 2, -100000);
    e.lea64_sib(R11, RAX, RCX, 3, 0x12345678);
    e.lea32_sib(R12, RAX, RCX, 3, -5); // 32-bit LEA zero-extends upper 32 bits!
    e.ret();

    Rng rng(0x1019ULL);
    for (int i = 0; i < 32; ++i) {
        CpuState st = clean_state();
        st.gpr[RAX] = rng.next64();
        st.gpr[RCX] = rng.next64();
        st.rflags = FLAG_CF | FLAG_OF | FLAG_ZF;
        run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
        h.update_val(st.gpr[R8]); h.update_val(st.gpr[R9]);
        h.update_val(st.gpr[R10]); h.update_val(st.gpr[R11]);
        h.update_val(st.gpr[R12]); h.update_val(st.rflags);
    }
    return make_ok(h);
}

// T020: MOVBE (endian-swapping load/store) & SSE4.2 CRC32
X86FID_TARGET("sse4.2")
static uint64_t run_crc32_workload(const uint8_t* buf, size_t n) {
    uint64_t crc64 = 0x123456789ABCDEF0ULL;
    uint32_t crc32 = 0xCAFEBABEu;
    for (size_t i = 0; i + 8 <= n; i += 8) {
        uint64_t v64; std::memcpy(&v64, buf + i, 8);
        crc64 = _mm_crc32_u64(crc64, v64);
    }
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t v32; std::memcpy(&v32, buf + i, 4);
        crc32 = _mm_crc32_u32(crc32, v32);
    }
    for (size_t i = 0; i < n; ++i) {
        crc32 = _mm_crc32_u8(crc32, buf[i]);
    }
    return crc64 ^ (static_cast<uint64_t>(crc32) << 17);
}

static TaskResult task_020_movbe_crc32() {
    const auto& f = get_cpu_features();
    if (!f.sse42) return make_skip("missing sse4.2");
    Sha256 h;
    uint8_t buf[256];
    Rng rng(0x1020ULL);
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = static_cast<uint8_t>(rng.next32());
    uint64_t c = run_crc32_workload(buf, sizeof(buf));
    h.update_val(c);

    if (f.movbe) {
        // MOVBE RAX, [R15 + 3] (49 0F 38 F0 47 03); MOVBE [R15 + 16], RAX (49 0F 38 F1 47 10)
        X86Encoder e;
        e.emit_rex(true, RAX, 0, R15); e.db(0x0F); e.db(0x38); e.db(0xF0); e.emit_modrm_mem(RAX, R15, 3);
        e.emit_rex(true, RAX, 0, R15); e.db(0x0F); e.db(0x38); e.db(0xF1); e.emit_modrm_mem(RAX, R15, 16);
        e.ret();
        CpuState st = clean_state();
        std::memcpy(st.mem, buf, sizeof(buf));
        run_code_snippet(e.code, st, 0);
        h.update_val(st.gpr[RAX]);
        h.update(st.mem, 32);
    }
    return make_ok(h);
}

void register_tasks_int_bit(std::vector<TaskDesc>& out) {
    out.push_back({1,  "int_add_sub_flags",    "Integer & Flags", "x86-64", "8/16/32/64-bit ADD/SUB full flag matrix (CF/PF/AF/ZF/SF/OF)", task_001_int_add_sub_flags});
    out.push_back({2,  "int_adc_sbb_256",      "Integer & Flags", "x86-64", "256-bit multi-word ADC/SBB carry & borrow chains", task_002_int_adc_sbb_256});
    out.push_back({3,  "int_inc_dec_cf",       "Integer & Flags", "x86-64", "INC/DEC preserving CF while updating OF/SF/ZF/AF/PF", task_003_int_inc_dec_preserve_cf});
    out.push_back({4,  "int_neg_not",          "Integer & Flags", "x86-64", "NEG edge cases (0, INT_MIN) and NOT flag preservation", task_004_int_neg_not});
    out.push_back({5,  "partial_reg_writes",   "Integer & Flags", "x86-64", "AL/AH/AX partial writes preserving upper bits vs EAX zero-ext", task_005_partial_reg_writes});
    out.push_back({6,  "mul_imul_widening",    "Integer & Flags", "x86-64", "32/64-bit MUL/IMUL widening and CF/OF overflow detection", task_006_mul_imul_widening});
    out.push_back({7,  "div_idiv",             "Integer & Flags", "x86-64", "32/64-bit signed & unsigned DIV/IDIV quotient and remainder", task_007_div_idiv});
    out.push_back({8,  "cmp_test_setcc",       "Integer & Flags", "x86-64", "CMP/TEST low-8-bit parity flag & all 16 SETcc conditions", task_008_cmp_test_setcc});
    out.push_back({9,  "cmovcc_zeroext",       "Integer & Flags", "x86-64", "CMOVcc all 16 conditions + 32-bit unconditional upper zero-ext", task_009_cmovcc_zeroext});
    out.push_back({10, "sign_zero_ext_bswap",  "Integer & Flags", "x86-64", "CBW/CWDE/CDQE/CQO, MOVSX/MOVZX/MOVSXD, BSWAP, XCHG", task_010_sign_zero_ext_bswap});
    out.push_back({11, "shifts_count_flags",   "Bitwise & Shifts","x86-64", "SHL/SHR/SAR count=0 flag preservation, count=1 OF, masking", task_011_shifts_count_flags});
    out.push_back({12, "rol_ror",              "Bitwise & Shifts","x86-64", "ROL/ROR 32/64-bit count=0/1/wrap-around and CF/OF", task_012_rol_ror});
    out.push_back({13, "rcl_rcr",              "Bitwise & Shifts","x86-64", "RCL/RCR rotate-through-carry mod-9/17/33/65 semantics", task_013_rcl_rcr});
    out.push_back({14, "shld_shrd",            "Bitwise & Shifts","x86-64", "SHLD/SHRD 64-bit double-precision shifts & flag semantics", task_014_shld_shrd});
    out.push_back({15, "bt_mem_negative",      "Bitwise & Shifts","x86-64", "BT/BTS/BTR/BTC memory operands with signed negative bit offsets", task_015_bt_mem_negative});
    out.push_back({16, "bsf_bsr",              "Bitwise & Shifts","x86-64", "BSF/BSR 32/64-bit bit scan & ZF semantics", task_016_bsf_bsr});
    out.push_back({17, "popcnt",               "Bitwise & Shifts","popcnt", "POPCNT 32/64-bit population count & full flag checks", task_017_popcnt});
    out.push_back({18, "lzcnt_tzcnt",          "Bitwise & Shifts","lzcnt+bmi1", "LZCNT/TZCNT 32/64-bit including zero input CF=1", task_018_lzcnt_tzcnt});
    out.push_back({19, "lea_sib",              "Bitwise & Shifts","x86-64", "LEA 32/64-bit complex SIB scaling/displacement & flag preservation", task_019_lea_sib});
    out.push_back({20, "movbe_crc32",          "Bitwise & Shifts","sse4.2", "SSE4.2 CRC32 Castagnoli & MOVBE endian-swapping load/store", task_020_movbe_crc32});
}

} // namespace x86fid
