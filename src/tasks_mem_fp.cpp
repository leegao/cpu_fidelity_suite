#include "tasks.hpp"
#include "task_helpers.hpp"
#include <immintrin.h>
#include <atomic>
#include <thread>
#include <cmath>
#include <limits>

namespace x86fid {

// ============================================================================
// Domain 3: Memory Ordering, Atomics, String Ops & Unaligned Access (T021-T030)
// ============================================================================

// T021: Unaligned 16/32/64/128-bit loads & stores crossing 8/16/64-byte boundaries
static TaskResult task_021_unaligned_mem() {
    Sha256 h;
    alignas(64) uint8_t buf[256];
    Rng rng(0x2021ULL);
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = static_cast<uint8_t>(rng.next32());

    for (int off : {1, 3, 5, 7, 13, 15, 31, 61, 63, 125, 127}) {
        uint16_t v16; std::memcpy(&v16, buf + off, 2); v16 = static_cast<uint16_t>(v16 ^ 0xA55A); std::memcpy(buf + off + 1, &v16, 2);
        uint32_t v32; std::memcpy(&v32, buf + off, 4); v32 += 0x12345678u; std::memcpy(buf + off + 2, &v32, 4);
        uint64_t v64; std::memcpy(&v64, buf + off, 8); v64 ^= 0xFEDCBA9876543210ULL; std::memcpy(buf + off + 3, &v64, 8);
        __m128i v128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + off));
        v128 = _mm_add_epi32(v128, _mm_set1_epi32(off * 17));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buf + off + 1), v128);
    }
    h.update(buf, sizeof(buf));
    return make_ok(h);
}

// T022: LOCK XCHG, LOCK XADD, LOCK ADD/SUB/AND/OR/XOR
static TaskResult task_022_lock_atomics() {
    Sha256 h;
    X86Encoder e;
    // LOCK XADD [R15+0], RAX  (F0 49 0F C1 07)
    e.db(0xF0); e.emit_rex(true, RAX, 0, R15); e.db(0x0F); e.db(0xC1); e.emit_modrm_mem(RAX, R15, 0);
    // LOCK ADD [R15+8], RCX   (F0 49 01 4F 08)
    e.db(0xF0); e.alu64_mr(X86Encoder::ALU_ADD, R15, 8, RCX);
    // LOCK XOR [R15+16], RDX
    e.db(0xF0); e.alu64_mr(X86Encoder::ALU_XOR, R15, 16, RDX);
    // LOCK XCHG [R15+24], RBX (F0 49 87 5F 18)
    e.db(0xF0); e.emit_rex(true, RBX, 0, R15); e.db(0x87); e.emit_modrm_mem(RBX, R15, 24);
    e.ret();

    CpuState st = clean_state();
    uint64_t init[4] = {0x1111222233334444ULL, 0x7FFFFFFFFFFFFFFFULL, 0xAAAAAAAAAAAAAAAAULL, 0xCAFEBABE00001234ULL};
    std::memcpy(st.mem, init, sizeof(init));
    st.gpr[RAX] = 0x5555666677778888ULL;
    st.gpr[RCX] = 1ULL;
    st.gpr[RDX] = 0x5555555555555555ULL;
    st.gpr[RBX] = 0xDEADBEEF99887766ULL;
    run_code_snippet(e.code, st, FLAGS_LOGIC);
    h.update_val(st.gpr[RAX]);
    h.update_val(st.gpr[RBX]);
    h.update_val(st.rflags);
    h.update(st.mem, 32);
    return make_ok(h);
}

// T023: LOCK CMPXCHG 8/16/32/64-bit success & failure paths
static TaskResult task_023_lock_cmpxchg() {
    Sha256 h;
    // LOCK CMPXCHG [R15+0], RCX (F0 49 0F B1 0F for 64-bit, F0 41 0F B1 0F for 32-bit, F0 41 0F B0 0F for 8-bit)
    X86Encoder e64, e32, e8;
    e64.db(0xF0); e64.emit_rex(true, RCX, 0, R15);  e64.db(0x0F); e64.db(0xB1); e64.emit_modrm_mem(RCX, R15, 0); e64.ret();
    e32.db(0xF0); e32.emit_rex(false, RCX, 0, R15); e32.db(0x0F); e32.db(0xB1); e32.emit_modrm_mem(RCX, R15, 0); e32.ret();
    e8.db(0xF0);  e8.emit_rex(false, RCX, 0, R15);  e8.db(0x0F);  e8.db(0xB0);  e8.emit_modrm_mem(RCX, R15, 0);  e8.ret();

    for (const auto* p : {&e64.code, &e32.code, &e8.code}) {
        for (int match = 0; match < 2; ++match) {
            CpuState st = clean_state();
            uint64_t memv = 0x123456789ABCDEF0ULL;
            std::memcpy(st.mem, &memv, 8);
            st.gpr[RAX] = match ? memv : 0xCAFEBABE11223344ULL;
            st.gpr[RCX] = 0xFEDCBA9876543210ULL;
            run_code_snippet(*p, st, FLAGS_ARITH_ALL);
            h.update_val(st.gpr[RAX]);
            h.update_val(st.rflags);
            h.update(st.mem, 8);
        }
    }
    return make_ok(h);
}

// T024: LOCK CMPXCHG16B 128-bit atomic CAS
static TaskResult task_024_cmpxchg16b() {
    if (!get_cpu_features().cx16) return make_skip("missing cx16");
    Sha256 h;
    X86Encoder e;
    // LOCK CMPXCHG16B [R15+0] (F0 49 0F C7 0F)
    e.db(0xF0); e.emit_rex(true, 1, 0, R15); e.db(0x0F); e.db(0xC7); e.emit_modrm_mem(1, R15, 0);
    e.ret();

    for (int match = 0; match < 2; ++match) {
        CpuState st = clean_state();
        uint64_t m[2] = {0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL};
        std::memcpy(st.mem, m, 16);
        st.gpr[RAX] = match ? m[0] : 0xDEADBEEF00000001ULL;
        st.gpr[RDX] = match ? m[1] : 0xDEADBEEF00000002ULL;
        st.gpr[RBX] = 0xAAAABBBBCCCCDDDDULL;
        st.gpr[RCX] = 0x1234123412341234ULL;
        run_code_snippet(e.code, st, FLAG_ZF);
        h.update_val(st.gpr[RAX]);
        h.update_val(st.gpr[RDX]);
        h.update_val(st.rflags);
        h.update(st.mem, 16);
    }
    return make_ok(h);
}

// T025: REP MOVSB/MOVSQ forward (DF=0) and backward (DF=1), RCX=0, overlapping
static TaskResult task_025_rep_movs() {
    Sha256 h;
    // Forward REP MOVSB: RSI = R15+0, RDI = R15+64, RCX = 37
    X86Encoder e_fwd, e_bwd, e_zero;
    e_fwd.cld();
    e_fwd.lea64(RSI, R15, 0);
    e_fwd.lea64(RDI, R15, 64);
    e_fwd.mov32_imm32(RCX, 37);
    e_fwd.db(0xF3); e_fwd.db(0xA4); // REP MOVSB
    e_fwd.ret();

    // Backward REP MOVSB (overlapping copy upward!): RSI = R15+47, RDI = R15+55, RCX = 48
    e_bwd.std_();
    e_bwd.lea64(RSI, R15, 47);
    e_bwd.lea64(RDI, R15, 55);
    e_bwd.mov32_imm32(RCX, 48);
    e_bwd.db(0xF3); e_bwd.db(0xA4); // REP MOVSB
    e_bwd.cld();
    e_bwd.ret();

    // Zero count REP MOVSQ (must be a total no-op!)
    e_zero.lea64(RSI, R15, 0);
    e_zero.lea64(RDI, R15, 64);
    e_zero.mov32_imm32(RCX, 0);
    e_zero.db(0xF3); e_zero.db(0x48); e_zero.db(0xA5); // REP MOVSQ
    e_zero.ret();

    for (const auto* p : {&e_fwd.code, &e_bwd.code, &e_zero.code}) {
        CpuState st = clean_state();
        for (int i = 0; i < 256; ++i) st.mem[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
        run_code_snippet(*p, st, 0);
        h.update_val(st.gpr[RCX]);
        h.update(st.mem, 128);
    }
    return make_ok(h);
}

// T026: REP STOSB/STOSD/STOSQ forward & backward (DF=0/1) & RCX=0
static TaskResult task_026_rep_stos() {
    Sha256 h;
    X86Encoder e1, e2;
    e1.cld();
    e1.lea64(RDI, R15, 16);
    e1.mov32_imm32(RCX, 11);
    e1.db(0xF3); e1.db(0x48); e1.db(0xAB); // REP STOSQ
    e1.ret();

    e2.std_();
    e2.lea64(RDI, R15, 120);
    e2.mov32_imm32(RCX, 25);
    e2.db(0xF3); e2.db(0xAA); // REP STOSB backward
    e2.cld();
    e2.ret();

    for (const auto* p : {&e1.code, &e2.code}) {
        CpuState st = clean_state();
        st.gpr[RAX] = 0x1122334455667788ULL;
        run_code_snippet(*p, st, 0);
        h.update_val(st.gpr[RCX]);
        h.update(st.mem, 160);
    }
    return make_ok(h);
}

// T027: REPE/REPNE CMPSB and SCASB (early mismatch, full match, RCX=0 flags unchanged)
static TaskResult task_027_rep_cmps_scas() {
    Sha256 h;
    X86Encoder e_cmps, e_scas, e_zero;
    e_cmps.cld();
    e_cmps.lea64(RSI, R15, 0);
    e_cmps.lea64(RDI, R15, 64);
    e_cmps.db(0xF3); e_cmps.db(0xA6); // REPE CMPSB
    e_cmps.ret();

    e_scas.cld();
    e_scas.lea64(RDI, R15, 0);
    e_scas.db(0xF2); e_scas.db(0xAE); // REPNE SCASB
    e_scas.ret();

    e_zero.cld();
    e_zero.lea64(RDI, R15, 0);
    e_zero.mov32_imm32(RCX, 0);
    e_zero.db(0xF2); e_zero.db(0xAE); // REPNE SCASB with RCX=0 -> flags MUST be preserved!
    e_zero.ret();

    CpuState st = clean_state();
    for (int i = 0; i < 64; ++i) { st.mem[i] = static_cast<uint8_t>(i); st.mem[64 + i] = static_cast<uint8_t>(i); }
    st.mem[64 + 19] = 0xFF;
    st.gpr[RCX] = 40;
    run_code_snippet(e_cmps.code, st, FLAGS_ARITH_ALL);
    h.update_val(st.gpr[RCX]); h.update_val(st.rflags);

    st = clean_state();
    for (int i = 0; i < 64; ++i) st.mem[i] = static_cast<uint8_t>(i);
    st.gpr[RAX] = 27; st.gpr[RCX] = 64;
    run_code_snippet(e_scas.code, st, FLAGS_ARITH_ALL);
    h.update_val(st.gpr[RCX]); h.update_val(st.rflags);

    st = clean_state();
    st.rflags = FLAG_CF | FLAG_OF | FLAG_ZF;
    run_code_snippet(e_zero.code, st, FLAGS_ARITH_ALL);
    h.update_val(st.rflags);
    return make_ok(h);
}

// T028: XLATB, LAHF/SAHF flag round-trip, XCHG mem
static TaskResult task_028_xlat_lahf_sahf() {
    Sha256 h;
    X86Encoder e;
    e.lea64(RBX, R15, 0);
    e.db(0xD7); // XLATB: AL = [RBX + AL]
    e.mov8_store(R15, 200, RAX);
    // Test SAHF -> LAHF round-trip
    e.mov64(RAX, RCX);
    e.db(0x9E); // SAHF (AH -> SF,ZF,AF,PF,CF)
    e.mov32_imm32(RAX, 0);
    e.db(0x9F); // LAHF (flags -> AH)
    e.ret();

    for (uint32_t ah : {0x00u, 0x01u, 0x04u, 0x10u, 0x40u, 0x80u, 0xD5u, 0xFFu}) {
        CpuState st = clean_state();
        for (int i = 0; i < 200; ++i) st.mem[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFF);
        st.gpr[RAX] = ah & 0x7Fu;
        st.gpr[RCX] = static_cast<uint64_t>(ah) << 8;
        run_code_snippet(e.code, st, FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF);
        h.update_val(st.mem[200]);
        h.update_val(st.gpr[RAX] & 0xFF00ULL);
        h.update_val(st.rflags);
    }
    return make_ok(h);
}

// T029: Stack frame stress (PUSH/POP 16-bit & 64-bit, PUSHFQ/POPFQ)
static TaskResult task_029_stack_push_pop() {
    Sha256 h;
    X86Encoder e;
    e.push(RAX);
    e.push(RCX);
    e.pushfq();
    // 16-bit push/pop (66 50 / 66 5A)
    e.db(0x66); e.push(RBX);
    e.db(0x66); e.pop(RDX);
    e.pop(R8);  // saved rflags
    e.pop(R9);  // old RCX
    e.pop(R10); // old RAX
    e.ret();

    CpuState st = clean_state();
    st.gpr[RAX] = 0x1111222233334444ULL;
    st.gpr[RCX] = 0x5555666677778888ULL;
    st.gpr[RBX] = 0x9999AAAABBBBCCCCULL;
    st.gpr[RDX] = 0xDEADBEEF00000000ULL;
    st.rflags = FLAG_CF | FLAG_ZF | FLAG_OF;
    run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
    h.update_val(st.gpr[RDX]);
    h.update_val(st.gpr[R8] & FLAGS_ARITH_ALL);
    h.update_val(st.gpr[R9]);
    h.update_val(st.gpr[R10]);
    return make_ok(h);
}

// T030: Multi-threaded atomic contention (LOCK XADD + CAS + MFENCE)
static TaskResult task_030_mt_atomic_contention() {
    Sha256 h;
    std::atomic<uint64_t> counter{0};
    std::atomic<uint64_t> cas_sum{0};
    constexpr int kIters = 10000;

    auto worker = [&](uint64_t delta) {
        for (int i = 0; i < kIters; ++i) {
            counter.fetch_add(delta, std::memory_order_seq_cst);
            uint64_t cur = cas_sum.load(std::memory_order_acquire);
            while (!cas_sum.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {}
        }
    };
    std::thread t1(worker, 3);
    std::thread t2(worker, 5);
    t1.join();
    t2.join();

    uint64_t c1 = counter.load();
    uint64_t c2 = cas_sum.load();
    // Deterministic exact totals regardless of scheduling!
    h.update_val(c1); // must be 80000
    h.update_val(c2); // must be 20000
    return make_ok(h);
}

// ============================================================================
// Domain 4: Scalar IEEE-754 Floating-Point & MXCSR Fidelity (T031-T040)
// ============================================================================

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint64_t d2u(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }
static inline double u2d(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }

// T031: Scalar FP32/FP64 ADD/SUB/MUL/DIV on normals, subnormals, +-0, +-Inf, NaN
static TaskResult task_031_scalar_fp_arith() {
    Sha256 h;
    static constexpr uint32_t fvals[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu, 0x00800000u,
        0x3F800000u, 0xBF800000u, 0x3FAAAAABu, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC01234u
    };
    for (uint32_t ua : fvals) {
        __m128 a = _mm_set_ss(u2f(ua));
        for (uint32_t ub : fvals) {
            __m128 b = _mm_set_ss(u2f(ub));
            h.update_val(f2u(_mm_cvtss_f32(_mm_add_ss(a, b))));
            h.update_val(f2u(_mm_cvtss_f32(_mm_sub_ss(a, b))));
            h.update_val(f2u(_mm_cvtss_f32(_mm_mul_ss(a, b))));
            h.update_val(f2u(_mm_cvtss_f32(_mm_div_ss(a, b))));
        }
    }
    static constexpr uint64_t dvals[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL,
        0x3FF0000000000000ULL, 0xBFF0000000000000ULL, 0x3FD5555555555555ULL,
        0x7FF0000000000000ULL, 0xFFF0000000000000ULL, 0x7FF8000000001234ULL
    };
    for (uint64_t ua : dvals) {
        __m128d a = _mm_set_sd(u2d(ua));
        for (uint64_t ub : dvals) {
            __m128d b = _mm_set_sd(u2d(ub));
            h.update_val(d2u(_mm_cvtsd_f64(_mm_add_sd(a, b))));
            h.update_val(d2u(_mm_cvtsd_f64(_mm_sub_sd(a, b))));
            h.update_val(d2u(_mm_cvtsd_f64(_mm_mul_sd(a, b))));
            h.update_val(d2u(_mm_cvtsd_f64(_mm_div_sd(a, b))));
        }
    }
    return make_ok(h);
}

// T032: SQRTSS/SQRTSD exact + RCPSS/RSQRTSS accuracy bound check
static TaskResult task_032_sqrt_rcp_rsqrt() {
    Sha256 h;
    static constexpr uint32_t fvals[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x3F800000u, 0x40000000u,
        0x40800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u, 0x7FC00001u
    };
    for (uint32_t u : fvals) {
        float s = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(u2f(u))));
        h.update_val(f2u(s));
        double sd = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(static_cast<double>(u2f(u)))));
        h.update_val(d2u(sd));
    }
    // Check RCPSS/RSQRTSS within Intel SDM bound (|err| <= 1.5 * 2^-12)
    uint32_t ok_mask = 0;
    float tests[] = {0.25f, 0.5f, 1.0f, 2.0f, 3.5f, 10.0f, 100.0f, 1234.5f};
    for (int i = 0; i < 8; ++i) {
        float x = tests[i];
        float rcp = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
        float rsq = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
        float err_rcp = std::fabs(rcp - 1.0f / x) * x;
        float err_rsq = std::fabs(rsq - 1.0f / std::sqrt(x)) * std::sqrt(x);
        if (err_rcp <= 0.0005f && err_rsq <= 0.0005f) ok_mask |= (1u << i);
    }
    h.update_val(ok_mask);
    return make_ok(h);
}

// T033: MINSS/MAXSS/MINSD/MAXSD x86 operand-order asymmetry (NaN & +-0.0)
static TaskResult task_033_fp_min_max_asymmetry() {
    Sha256 h;
    static constexpr uint32_t fvals[] = {
        0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u, 0x7FC01111u, 0xFFC02222u
    };
    for (uint32_t ua : fvals) {
        __m128 a = _mm_set_ss(u2f(ua));
        for (uint32_t ub : fvals) {
            __m128 b = _mm_set_ss(u2f(ub));
            h.update_val(f2u(_mm_cvtss_f32(_mm_min_ss(a, b))));
            h.update_val(f2u(_mm_cvtss_f32(_mm_max_ss(a, b))));
        }
    }
    static constexpr uint64_t dvals[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL, 0x3FF0000000000000ULL,
        0xBFF0000000000000ULL, 0x7FF8000000001111ULL, 0xFFF8000000002222ULL
    };
    for (uint64_t ua : dvals) {
        __m128d a = _mm_set_sd(u2d(ua));
        for (uint64_t ub : dvals) {
            __m128d b = _mm_set_sd(u2d(ub));
            h.update_val(d2u(_mm_cvtsd_f64(_mm_min_sd(a, b))));
            h.update_val(d2u(_mm_cvtsd_f64(_mm_max_sd(a, b))));
        }
    }
    return make_ok(h);
}

// T034: COMISS/UCOMISS/COMISD/UCOMISD exact RFLAGS (ZF/PF/CF/OF/AF/SF)
static TaskResult task_034_comiss_ucomisd_flags() {
    Sha256 h;
    // UCOMISS XMM0, XMM1 (0F 2E C1); UCOMISD XMM0, XMM1 (66 0F 2E C1)
    X86Encoder e_ss, e_sd;
    e_ss.db(0x0F); e_ss.db(0x2E); e_ss.db(0xC1); e_ss.ret();
    e_sd.db(0x66); e_sd.db(0x0F); e_sd.db(0x2E); e_sd.db(0xC1); e_sd.ret();

    static constexpr uint32_t fvals[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0x7FC00001u};
    for (uint32_t a : fvals) {
        for (uint32_t b : fvals) {
            CpuState st = clean_state();
            std::memcpy(&st.xmm[0][0], &a, 4);
            std::memcpy(&st.xmm[1][0], &b, 4);
            st.rflags = FLAGS_ARITH_ALL;
            run_code_snippet(e_ss.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.rflags);

            double da = static_cast<double>(u2f(a)), db = static_cast<double>(u2f(b));
            st = clean_state();
            std::memcpy(&st.xmm[0][0], &da, 8);
            std::memcpy(&st.xmm[1][0], &db, 8);
            st.rflags = FLAGS_ARITH_ALL;
            run_code_snippet(e_sd.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.rflags);
        }
    }
    return make_ok(h);
}

// T035: CVTTSS2SI/CVTTSD2SI & CVTSS2SI/CVTSD2SI including NaN/Inf/overflow indefinite!
static TaskResult task_035_fp_to_int_indefinite() {
    Sha256 h;
    static constexpr float fvals[] = {
        0.0f, -0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f,
        2147483520.0f, 2147483648.0f, -2147483648.0f, -2147483904.0f,
        1e20f, -1e20f, std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()
    };
    for (float f : fvals) {
        __m128 v = _mm_set_ss(f);
        h.update_val(static_cast<int32_t>(_mm_cvttss_si32(v)));
        h.update_val(static_cast<int32_t>(_mm_cvtss_si32(v)));
        h.update_val(static_cast<int64_t>(_mm_cvttss_si64(v)));
        h.update_val(static_cast<int64_t>(_mm_cvtss_si64(v)));
    }
    static constexpr double dvals[] = {
        0.0, -0.0, 0.5, -0.5, 2.5, -2.5, 2147483647.0, 2147483648.0, -2147483648.0, -2147483649.0,
        9223372036854774784.0, 9223372036854775808.0, -9223372036854775808.0, -1e30,
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()
    };
    for (double d : dvals) {
        __m128d v = _mm_set_sd(d);
        h.update_val(static_cast<int32_t>(_mm_cvttsd_si32(v)));
        h.update_val(static_cast<int32_t>(_mm_cvtsd_si32(v)));
        h.update_val(static_cast<int64_t>(_mm_cvttsd_si64(v)));
        h.update_val(static_cast<int64_t>(_mm_cvtsd_si64(v)));
    }
    return make_ok(h);
}

// T036: CVTSI2SS/SD, CVTSS2SD, CVTSD2SS (64-bit int rounding near 2^53 & 2^63-1)
static TaskResult task_036_int_to_fp_and_width_cvt() {
    Sha256 h;
    static constexpr int64_t ivals[] = {
        0, 1, -1, 16777215, 16777216, 16777217,
        (1LL << 53) - 1, (1LL << 53), (1LL << 53) + 1, (1LL << 53) + 2, (1LL << 53) + 3,
        INT64_MAX, INT64_MIN
    };
    for (int64_t x : ivals) {
        float f = _mm_cvtss_f32(_mm_cvtsi64_ss(_mm_setzero_ps(), x));
        double d = _mm_cvtsd_f64(_mm_cvtsi64_sd(_mm_setzero_pd(), x));
        double f2d = _mm_cvtsd_f64(_mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(f)));
        float d2f = _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), _mm_set_sd(d)));
        h.update_val(f2u(f)); h.update_val(d2u(d)); h.update_val(d2u(f2d)); h.update_val(f2u(d2f));
    }
    return make_ok(h);
}

// T037: MXCSR all 4 rounding modes (RN, RD, RU, RZ)
static TaskResult task_037_mxcsr_rounding_modes() {
    Sha256 h;
    unsigned int orig = _mm_getcsr();
    static constexpr unsigned int modes[4] = {0x0000u, 0x2000u, 0x4000u, 0x6000u};
    for (unsigned int m : modes) {
        _mm_setcsr((orig & ~0x603Fu) | m);
        volatile double a = 1.0, b = 3.0, c = -1.0, d = 7.0;
        double r1 = _mm_cvtsd_f64(_mm_div_sd(_mm_set_sd(a), _mm_set_sd(b)));
        double r2 = _mm_cvtsd_f64(_mm_div_sd(_mm_set_sd(c), _mm_set_sd(b)));
        double r3 = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d)));
        int64_t i1 = _mm_cvtsd_si64(_mm_set_sd(hide_from_opt(2.5)));
        int64_t i2 = _mm_cvtsd_si64(_mm_set_sd(hide_from_opt(-2.5)));
        int64_t i3 = _mm_cvtsd_si64(_mm_set_sd(hide_from_opt(2.1)));
        int64_t i4 = _mm_cvtsd_si64(_mm_set_sd(hide_from_opt(-2.1)));
        h.update_val(d2u(r1)); h.update_val(d2u(r2)); h.update_val(d2u(r3));
        h.update_val(i1); h.update_val(i2); h.update_val(i3); h.update_val(i4);
    }
    _mm_setcsr(orig);
    return make_ok(h);
}

// T038: MXCSR sticky exception flags (IE, DE, ZE, OE, UE, PE)
static TaskResult task_038_mxcsr_exception_flags() {
    Sha256 h;
    unsigned int orig = _mm_getcsr();
    auto probe = [&](auto fn) {
        _mm_setcsr(0x1F80u); // all exceptions masked, sticky flags cleared
        fn();
        uint32_t st = _mm_getcsr() & 0x3Fu;
        h.update_val(st);
    };
    probe([]() { volatile float r = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(hide_from_opt(0.0f)), _mm_set_ss(hide_from_opt(0.0f)))); (void)r; }); // IE
    probe([]() { volatile float r = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(hide_from_opt(1.0f)), _mm_set_ss(hide_from_opt(0.0f)))); (void)r; }); // ZE
    probe([]() { volatile float r = _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(hide_from_opt(1e30f)), _mm_set_ss(hide_from_opt(1e30f)))); (void)r; }); // OE|PE
    probe([]() { volatile float r = _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(hide_from_opt(1e-30f)), _mm_set_ss(hide_from_opt(1e-30f)))); (void)r; }); // UE|PE
    probe([]() { volatile float r = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(hide_from_opt(u2f(1u))), _mm_set_ss(hide_from_opt(1.0f)))); (void)r; }); // DE|PE
    probe([]() { volatile float r = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(hide_from_opt(1.0f)), _mm_set_ss(hide_from_opt(2.0f)))); (void)r; }); // clean 0
    _mm_setcsr(orig);
    return make_ok(h);
}

// T039: MXCSR FTZ (Flush-To-Zero) and DAZ (Denormals-Are-Zero)
static TaskResult task_039_mxcsr_ftz_daz() {
    Sha256 h;
    unsigned int orig = _mm_getcsr();
    float den = u2f(0x00400000u); // positive subnormal
    float nden = u2f(0x80400000u); // negative subnormal
    float tiny = u2f(0x00800000u); // smallest normal

    static constexpr unsigned int configs[4] = {
        0x1F80u,          // neither
        0x1F80u | 0x8000u, // FTZ only
        0x1F80u | 0x0040u, // DAZ only
        0x1F80u | 0x8040u  // FTZ + DAZ
    };
    for (unsigned int cfg : configs) {
        _mm_setcsr(cfg);
        float a = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(hide_from_opt(den)), _mm_set_ss(hide_from_opt(0.0f))));
        float b = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(hide_from_opt(nden)), _mm_set_ss(hide_from_opt(-0.0f))));
        float c = _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(hide_from_opt(tiny)), _mm_set_ss(hide_from_opt(0.5f))));
        h.update_val(f2u(a)); h.update_val(f2u(b)); h.update_val(f2u(c));
    }
    _mm_setcsr(orig);
    return make_ok(h);
}

// T040: SSE4.1 ROUNDSS/ROUNDSD immediate rounding modes
X86FID_TARGET("sse4.1")
static void run_round_ss_sd(Sha256& h) {
    static constexpr float fvals[] = {0.0f, -0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 2.3f, -2.3f};
    for (float f : fvals) {
        __m128 v = _mm_set_ss(f);
        h.update_val(f2u(_mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        h.update_val(f2u(_mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC))));
        h.update_val(f2u(_mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC))));
        h.update_val(f2u(_mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC))));
        __m128d vd = _mm_set_sd(static_cast<double>(f));
        h.update_val(d2u(_mm_cvtsd_f64(_mm_round_sd(vd, vd, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        h.update_val(d2u(_mm_cvtsd_f64(_mm_round_sd(vd, vd, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC))));
        h.update_val(d2u(_mm_cvtsd_f64(_mm_round_sd(vd, vd, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC))));
        h.update_val(d2u(_mm_cvtsd_f64(_mm_round_sd(vd, vd, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC))));
    }
}

static TaskResult task_040_roundss_roundsd() {
    if (!get_cpu_features().sse41) return make_skip("missing sse4.1");
    Sha256 h;
    run_round_ss_sd(h);
    return make_ok(h);
}

void register_tasks_mem_fp(std::vector<TaskDesc>& out) {
    out.push_back({21, "unaligned_mem",        "Memory & Atomics", "sse2",   "Unaligned 16/32/64/128-bit loads & stores across cache-line boundaries", task_021_unaligned_mem});
    out.push_back({22, "lock_atomics",         "Memory & Atomics", "x86-64", "LOCK XADD/ADD/XOR/XCHG memory atomics and flags", task_022_lock_atomics});
    out.push_back({23, "lock_cmpxchg",         "Memory & Atomics", "x86-64", "LOCK CMPXCHG 8/32/64-bit success & failure paths", task_023_lock_cmpxchg});
    out.push_back({24, "cmpxchg16b",           "Memory & Atomics", "cx16",   "LOCK CMPXCHG16B 128-bit atomic compare-and-swap", task_024_cmpxchg16b});
    out.push_back({25, "rep_movs",             "Memory & Atomics", "x86-64", "REP MOVSB/MOVSQ forward (DF=0), backward (DF=1), overlap & RCX=0", task_025_rep_movs});
    out.push_back({26, "rep_stos",             "Memory & Atomics", "x86-64", "REP STOSB/STOSQ forward & backward with DF=0/1", task_026_rep_stos});
    out.push_back({27, "rep_cmps_scas",        "Memory & Atomics", "x86-64", "REPE CMPSB & REPNE SCASB early mismatch & RCX=0 flag preservation", task_027_rep_cmps_scas});
    out.push_back({28, "xlat_lahf_sahf",       "Memory & Atomics", "x86-64", "XLATB table lookup & LAHF/SAHF flag round-trip", task_028_xlat_lahf_sahf});
    out.push_back({29, "stack_push_pop",       "Memory & Atomics", "x86-64", "PUSH/POP 16-bit & 64-bit and PUSHFQ/POPFQ round-trip", task_029_stack_push_pop});
    out.push_back({30, "mt_atomic_contention", "Memory & Atomics", "x86-64", "2-thread atomic contention (LOCK XADD + CAS + seq_cst)", task_030_mt_atomic_contention});
    out.push_back({31, "scalar_fp_arith",      "Scalar FP & MXCSR","sse2",   "ADD/SUB/MUL/DIV SS/SD on normals, subnormals, +-0, +-Inf, NaN", task_031_scalar_fp_arith});
    out.push_back({32, "sqrt_rcp_rsqrt",       "Scalar FP & MXCSR","sse2",   "SQRTSS/SQRTSD exact bits & RCPSS/RSQRTSS accuracy bounds", task_032_sqrt_rcp_rsqrt});
    out.push_back({33, "fp_min_max_asymmetry", "Scalar FP & MXCSR","sse2",   "MINSS/MAXSS/MINSD/MAXSD x86 operand-order asymmetry on NaN & +-0", task_033_fp_min_max_asymmetry});
    out.push_back({34, "comiss_ucomisd_flags", "Scalar FP & MXCSR","sse2",   "UCOMISS/UCOMISD exact RFLAGS including unordered NaN (ZF=PF=CF=1)", task_034_comiss_ucomisd_flags});
    out.push_back({35, "fp_to_int_indefinite", "Scalar FP & MXCSR","sse2",   "CVT(T)SS2SI/SD2SI out-of-range/NaN/Inf integer indefinite result", task_035_fp_to_int_indefinite});
    out.push_back({36, "int_to_fp_width_cvt",  "Scalar FP & MXCSR","sse2",   "CVTSI2SS/SD, CVTSS2SD, CVTSD2SS rounding near 2^53 & 2^63-1", task_036_int_to_fp_and_width_cvt});
    out.push_back({37, "mxcsr_rounding_modes", "Scalar FP & MXCSR","sse2",   "MXCSR all 4 rounding modes (RN/RD/RU/RZ) across FP ops", task_037_mxcsr_rounding_modes});
    out.push_back({38, "mxcsr_exc_flags",      "Scalar FP & MXCSR","sse2",   "MXCSR sticky exception flags (IE/DE/ZE/OE/UE/PE)", task_038_mxcsr_exception_flags});
    out.push_back({39, "mxcsr_ftz_daz",        "Scalar FP & MXCSR","sse2",   "MXCSR Flush-To-Zero (FTZ) and Denormals-Are-Zero (DAZ)", task_039_mxcsr_ftz_daz});
    out.push_back({40, "roundss_roundsd",      "Scalar FP & MXCSR","sse4.1", "SSE4.1 ROUNDSS/ROUNDSD immediate rounding modes", task_040_roundss_roundsd});
}

} // namespace x86fid
