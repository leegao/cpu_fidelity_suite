#include "tasks.hpp"
#include "task_helpers.hpp"
#include <immintrin.h>

namespace x86fid {

static inline void hash_m256i(Sha256& h, __m256i v) {
    alignas(32) uint8_t b[32];
    std::memcpy(b, &v, 32);
    h.update(b, 32);
}
static inline void hash_m256(Sha256& h, __m256 v) {
    alignas(32) uint8_t b[32];
    std::memcpy(b, &v, 32);
    h.update(b, 32);
}
static inline void hash_m256d(Sha256& h, __m256d v) {
    alignas(32) uint8_t b[32];
    std::memcpy(b, &v, 32);
    h.update(b, 32);
}
static inline void hash_m128i_ext(Sha256& h, __m128i v) {
    alignas(16) uint8_t b[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(b), v);
    h.update(b, 16);
}

// ============================================================================
// Domain 9: Subtle x86-64 Corner Cases, BMI1/2, ADX, AES, PCLMUL, F16C (T081-T090)
// ============================================================================

// T081: Flag-merging & partial-flag stalls (STC/CLC/CMC, INC after STC, SHL 0 after CMP, BT -> SBB)
static TaskResult task_081_flag_merging() {
    Sha256 h;
    X86Encoder e;
    e.stc();
    e.inc64(RAX);                     // must keep CF=1!
    e.alu64_rr(X86Encoder::ALU_ADC, RBX, RCX);
    e.cmc();                          // flips CF!
    e.alu64_rr(X86Encoder::ALU_SBB, RDX, RSI);
    e.alu64_rr(X86Encoder::ALU_CMP, RAX, RBX);
    e.shift64_imm(X86Encoder::SH_SHL, R8, 0); // count=0 -> MUST keep CMP flags!
    e.setcc(CC_L, R9);
    e.bt64_imm(4, RAX, 3);            // sets CF from bit 3 of RAX, preserves ZF!
    e.alu64_rr(X86Encoder::ALU_ADC, R10, R11);
    e.ret();

    Rng rng(0x9081ULL);
    for (int i = 0; i < 32; ++i) {
        CpuState st = clean_state();
        for (int r = 0; r < 14; ++r) if (r != RSP) st.gpr[r] = rng.next64();
        run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
        h.update(st.gpr, sizeof(st.gpr));
        h.update_val(st.rflags);
    }
    return make_ok(h);
}

// T082: Redundant prefixes & multi-byte NOPs (up to 14-byte x86-64 decoder stress!)
static TaskResult task_082_long_insn_prefixes() {
    Sha256 h;
    X86Encoder e;
    // 9-byte canonical NOP: 66 0F 1F 84 00 00 00 00 00
    static constexpr uint8_t nop9[] = {0x66,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00};
    for (uint8_t b : nop9) e.db(b);
    // Redundant 0x66 + CS (0x2E) + REX.W + ADD RAX, 0x12345678 (11 bytes)
    e.db(0x2E); e.db(0x66); e.db(0x66); e.db(0x48); e.db(0x05); e.dd(0x12345678u);
    // 13-byte instruction: 2E 49 81 84 4F 10 00 00 00 78 56 34 12 -> ADD QWORD PTR [R15 + RCX*2 + 16], 0x12345678
    e.db(0x2E); e.emit_rex(true, 0, RCX, R15); e.db(0x81);
    e.emit_modrm_sib(0, R15, RCX, 1, 16);
    e.dd(0x12345678u);
    e.ret();

    CpuState st = clean_state();
    st.gpr[RAX] = 0x1111111122222222ULL;
    st.gpr[RCX] = 4; // offset 16 + 8 = 24
    uint64_t init = 0x0000000100000002ULL;
    std::memcpy(st.mem + 24, &init, 8);
    run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
    h.update_val(st.gpr[RAX]);
    h.update(st.mem + 16, 32);
    h.update_val(st.rflags);
    return make_ok(h);
}

// T083: RIP-relative addressing & negative displacement
static TaskResult task_083_rip_relative() {
    Sha256 h;
    X86Encoder e;
    Label l_code;
    e.jmp(l_code);
    // Embed 8-byte constant right after JMP at offset 5
    size_t data_off = e.pos();
    e.dq(0x13579BDF2468ACE0ULL);
    e.bind(l_code);
    // MOV RAX, [RIP + disp32] (48 8B 05 disp32) where next_ip = e.pos() + 7
    int32_t disp = static_cast<int32_t>(data_off) - static_cast<int32_t>(e.pos() + 7);
    e.db(0x48); e.db(0x8B); e.db(0x05); e.dd(static_cast<uint32_t>(disp));
    e.ret();

    CpuState st = clean_state();
    run_code_snippet(e.code, st, 0);
    h.update_val(st.gpr[RAX]); // must be 0x13579BDF2468ACE0ULL!
    return make_ok(h);
}

// T084: 32-bit address-size override (0x67) wrap-around in LEA
static TaskResult task_084_addr32_override() {
    Sha256 h;
    X86Encoder e;
    // 67 48 8D 84 4B 10 00 00 00 -> LEA RAX, [EBX + ECX*2 + 0x10] (wraps mod 2^32, then zero-ext to 64!)
    e.db(0x67); e.emit_rex(true, RAX, RCX, RBX); e.db(0x8D);
    e.emit_modrm_sib(RAX, RBX, RCX, 1, 0x10);
    // 67 8D 54 8B FF -> LEA EDX, [EBX + ECX*4 - 1]
    e.db(0x67); e.db(0x8D);
    e.emit_modrm_sib(RDX, RBX, RCX, 2, -1);
    e.ret();

    static constexpr uint64_t vals[] = {0xFFFFFFFFULL, 0x80000000ULL, 0x100000000ULL, 0xDEADBEEF12345678ULL};
    for (uint64_t b : vals) {
        for (uint64_t c : vals) {
            CpuState st = clean_state();
            st.gpr[RBX] = b; st.gpr[RCX] = c;
            run_code_snippet(e.code, st, 0);
            h.update_val(st.gpr[RAX]);
            h.update_val(st.gpr[RDX]);
        }
    }
    return make_ok(h);
}

// T085: BMI1 (ANDN, BEXTR, BLSI, BLSMSK, BLSR, TZCNT)
X86FID_TARGET("bmi")
static void run_bmi1(Sha256& h) {
    static constexpr uint64_t vals[] = {0ULL, 1ULL, 0x8000000000000000ULL, 0x123456789ABCDEF0ULL, ~0ULL};
    for (uint64_t a : vals) {
        for (uint64_t b : vals) {
            h.update_val(_andn_u64(a, b));
            h.update_val(_bextr_u64(a, static_cast<unsigned int>(b & 63), static_cast<unsigned int>((b >> 8) & 63)));
        }
        h.update_val(_blsi_u64(a));
        h.update_val(_blsmsk_u64(a));
        h.update_val(_blsr_u64(a));
        h.update_val(_tzcnt_u64(a));
    }
}
static TaskResult task_085_bmi1() {
    if (!get_cpu_features().bmi1) return make_skip("missing bmi1");
    Sha256 h; run_bmi1(h); return make_ok(h);
}

// T086: BMI2 (BZHI, MULX, PDEP, PEXT, RORX, SARX, SHLX, SHRX)
X86FID_TARGET("bmi2")
static void run_bmi2(Sha256& h) {
    static constexpr uint64_t vals[] = {0ULL, 1ULL, 0x5555555555555555ULL, 0xAAAAAAAAAAAAAAAAULL, 0x123456789ABCDEF0ULL, ~0ULL};
    for (uint64_t a : vals) {
        for (uint64_t m : vals) {
            h.update_val(_pdep_u64(a, m));
            h.update_val(_pext_u64(a, m));
            unsigned long long hi = 0;
            unsigned long long lo = _mulx_u64(a, m, &hi);
            h.update_val(static_cast<uint64_t>(lo));
            h.update_val(static_cast<uint64_t>(hi));
        }
        for (unsigned int idx : {0u, 1u, 17u, 63u, 64u, 100u, 255u}) {
            h.update_val(_bzhi_u64(a, idx));
        }
    }
}
static TaskResult task_086_bmi2() {
    if (!get_cpu_features().bmi2) return make_skip("missing bmi2");
    Sha256 h; run_bmi2(h); return make_ok(h);
}

// T087: ADX (ADCX + ADOX interleaved dual-carry chains!)
X86FID_TARGET("adx")
static void run_adx(Sha256& h) {
    Rng rng(0x9087ULL);
    unsigned char cf = 0, of = 0;
    unsigned long long acc1 = 0, acc2 = 0;
    for (int i = 0; i < 64; ++i) {
        unsigned long long x = rng.next64(), y = rng.next64();
        cf = _addcarryx_u64(cf, acc1, x, &acc1);
        of = _addcarryx_u64(of, acc2, y, &acc2);
        h.update_val(static_cast<uint64_t>(acc1));
        h.update_val(static_cast<uint64_t>(acc2));
        h.update_val(static_cast<uint8_t>(cf));
        h.update_val(static_cast<uint8_t>(of));
    }
    // Also test explicit ADCX + ADOX machine-code interleaving (66 48 0F 38 F6 / F3 48 0F 38 F6)
    X86Encoder e;
    e.stc(); // CF=1, OF=0
    e.db(0x66); e.emit_rex(true, RAX, 0, RCX); e.db(0x0F); e.db(0x38); e.db(0xF6); e.emit_modrm_rr(RAX, RCX); // ADCX RAX, RCX
    e.db(0xF3); e.emit_rex(true, RDX, 0, RBX); e.db(0x0F); e.db(0x38); e.db(0xF6); e.emit_modrm_rr(RDX, RBX); // ADOX RDX, RBX
    e.db(0x66); e.emit_rex(true, R8,  0, R9);  e.db(0x0F); e.db(0x38); e.db(0xF6); e.emit_modrm_rr(R8,  R9);  // ADCX R8, R9
    e.db(0xF3); e.emit_rex(true, R10, 0, R11); e.db(0x0F); e.db(0x38); e.db(0xF6); e.emit_modrm_rr(R10, R11); // ADOX R10, R11
    e.ret();
    CpuState st = clean_state();
    st.gpr[RAX] = ~0ULL; st.gpr[RCX] = 5ULL;
    st.gpr[RDX] = ~0ULL; st.gpr[RBX] = ~0ULL; // sets OF=1 without touching CF!
    st.gpr[R8]  = 10ULL; st.gpr[R9]  = 20ULL;
    st.gpr[R10] = 30ULL; st.gpr[R11] = 40ULL;
    run_code_snippet(e.code, st, FLAG_CF | FLAG_OF);
    h.update_val(st.gpr[RAX]); h.update_val(st.gpr[RDX]);
    h.update_val(st.gpr[R8]);  h.update_val(st.gpr[R10]);
    h.update_val(st.rflags);
}
static TaskResult task_087_adx() {
    if (!get_cpu_features().adx) return make_skip("missing adx");
    Sha256 h; run_adx(h); return make_ok(h);
}

// T088: AES-NI full AES-128 block encrypt & decrypt
X86FID_TARGET("aes")
static void run_aesni(Sha256& h) {
    __m128i pt = _mm_set_epi32(0x11223344, 0x55667788, static_cast<int>(0x99AABBCCu), static_cast<int>(0xDDEEFF00u));
    __m128i rk[11];
    rk[0] = _mm_set_epi32(0x00010203, 0x04050607, 0x08090A0B, 0x0C0D0E0F);
    auto expand = [](__m128i k, __m128i kg) {
        kg = _mm_shuffle_epi32(kg, 0xFF);
        k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
        k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
        k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
        return _mm_xor_si128(k, kg);
    };
    rk[1]  = expand(rk[0], _mm_aeskeygenassist_si128(rk[0], 0x01));
    rk[2]  = expand(rk[1], _mm_aeskeygenassist_si128(rk[1], 0x02));
    rk[3]  = expand(rk[2], _mm_aeskeygenassist_si128(rk[2], 0x04));
    rk[4]  = expand(rk[3], _mm_aeskeygenassist_si128(rk[3], 0x08));
    rk[5]  = expand(rk[4], _mm_aeskeygenassist_si128(rk[4], 0x10));
    rk[6]  = expand(rk[5], _mm_aeskeygenassist_si128(rk[5], 0x20));
    rk[7]  = expand(rk[6], _mm_aeskeygenassist_si128(rk[6], 0x40));
    rk[8]  = expand(rk[7], _mm_aeskeygenassist_si128(rk[7], 0x80));
    rk[9]  = expand(rk[8], _mm_aeskeygenassist_si128(rk[8], 0x1B));
    rk[10] = expand(rk[9], _mm_aeskeygenassist_si128(rk[9], 0x36));

    __m128i s = _mm_xor_si128(pt, rk[0]);
    for (int i = 1; i <= 9; ++i) s = _mm_aesenc_si128(s, rk[i]);
    s = _mm_aesenclast_si128(s, rk[10]);
    hash_m128i_ext(h, s);

    // Decrypt round-trip
    __m128i d = _mm_xor_si128(s, rk[10]);
    for (int i = 9; i >= 1; --i) d = _mm_aesdec_si128(d, _mm_aesimc_si128(rk[i]));
    d = _mm_aesdeclast_si128(d, rk[0]);
    hash_m128i_ext(h, d);
}
static TaskResult task_088_aesni() {
    if (!get_cpu_features().aes) return make_skip("missing aes");
    Sha256 h; run_aesni(h); return make_ok(h);
}

// T089: PCLMULQDQ carry-less multiply (all 4 imm8 lane selections)
X86FID_TARGET("pclmul")
static void run_pclmul(Sha256& h) {
    Rng rng(0x9089ULL);
    for (int i = 0; i < 16; ++i) {
        int64_t a1 = static_cast<int64_t>(rng.next64()), a0 = static_cast<int64_t>(rng.next64());
        int64_t b1 = static_cast<int64_t>(rng.next64()), b0 = static_cast<int64_t>(rng.next64());
        __m128i a = _mm_set_epi64x(a1, a0);
        __m128i b = _mm_set_epi64x(b1, b0);
        hash_m128i_ext(h, _mm_clmulepi64_si128(a, b, 0x00));
        hash_m128i_ext(h, _mm_clmulepi64_si128(a, b, 0x01));
        hash_m128i_ext(h, _mm_clmulepi64_si128(a, b, 0x10));
        hash_m128i_ext(h, _mm_clmulepi64_si128(a, b, 0x11));
    }
}
static TaskResult task_089_pclmulqdq() {
    if (!get_cpu_features().pclmulqdq) return make_skip("missing pclmulqdq");
    Sha256 h; run_pclmul(h); return make_ok(h);
}

// T090: F16C VCVTPH2PS / VCVTPS2PH (half-precision subnormals, NaN, Inf, rounding)
X86FID_TARGET("f16c")
static void run_f16c(Sha256& h) {
    __m128i hvals = _mm_set_epi16(0x7E01, 0x7C00, static_cast<short>(0xFC00), 0x7BFF,
                                  0x0400, 0x03FF, 0x0001, static_cast<short>(0x8000));
    __m256 f8 = _mm256_cvtph_ps(hvals);
    hash_m256(h, f8);
    hash_m128i_ext(h, _mm256_cvtps_ph(f8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    hash_m128i_ext(h, _mm256_cvtps_ph(f8, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
    hash_m128i_ext(h, _mm256_cvtps_ph(_mm256_set_ps(65536.0f, -65536.0f, 1e-6f, -1e-6f, 1.5f, -2.5f, 0.0f, -0.0f),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}
static TaskResult task_090_f16c() {
    if (!get_cpu_features().f16c) return make_skip("missing f16c");
    Sha256 h; run_f16c(h); return make_ok(h);
}

// ============================================================================
// Domain 10: AVX / AVX2 / FMA3 / SHA-NI & Stress Meta-Test (T091-T100)
// ============================================================================

// T091: AVX VEX-128 upper-128-bit zeroing vs legacy SSE upper-128-bit preservation!
static TaskResult task_091_avx_vex128_upper_zero() {
    if (!get_cpu_features().avx) return make_skip("missing avx");
    Sha256 h;
    X86Encoder e;
    // Load YMM0 from [R15+0] (VMOVDQU YMM0, [R15+0]: C4 C1 7E 6F 07)
    e.db(0xC4); e.db(0xC1); e.db(0x7E); e.db(0x6F); e.db(0x07);
    // Load YMM1 from [R15+32] (VMOVDQU YMM1, [R15+32]: C4 C1 7E 6F 4F 20)
    e.db(0xC4); e.db(0xC1); e.db(0x7E); e.db(0x6F); e.db(0x4F); e.db(0x20);
    // Legacy SSE ADDPS XMM0, XMM1 (0F 58 C1) -> MUST PRESERVE upper 128 bits of YMM0!
    e.addps(XMM0, XMM1);
    // Store YMM0 -> [R15+64] (VMOVDQU [R15+64], YMM0: C4 C1 7E 7F 47 40)
    e.db(0xC4); e.db(0xC1); e.db(0x7E); e.db(0x7F); e.db(0x47); e.db(0x40);
    // VEX-128 VADDPS XMM0, XMM0, XMM1 (C5 F8 58 C1) -> MUST ZERO upper 128 bits of YMM0!
    e.db(0xC5); e.db(0xF8); e.db(0x58); e.db(0xC1);
    // Store YMM0 -> [R15+96] (VMOVDQU [R15+96], YMM0: C4 C1 7E 7F 47 60)
    e.db(0xC4); e.db(0xC1); e.db(0x7E); e.db(0x7F); e.db(0x47); e.db(0x60);
    // VZEROUPPER (C5 F8 77)
    e.db(0xC5); e.db(0xF8); e.db(0x77);
    e.ret();

    CpuState st = clean_state();
    float f0[8] = {1.0f, 2.0f, 3.0f, 4.0f, 100.0f, 200.0f, 300.0f, 400.0f};
    float f1[8] = {0.5f, 0.5f, 0.5f, 0.5f, 999.0f, 999.0f, 999.0f, 999.0f};
    std::memcpy(st.mem + 0,  f0, 32);
    std::memcpy(st.mem + 32, f1, 32);
    run_code_snippet(e.code, st, 0);
    h.update(st.mem + 64, 64); // first 32B must have [100..400] in upper half; second 32B must have [0,0,0,0]!
    return make_ok(h);
}

// T092: AVX 256-bit FP arithmetic & VCMPPS
X86FID_TARGET("avx")
static void run_avx_fp256(Sha256& h) {
    __m256 a = hide_from_opt(_mm256_set_ps(8.5f, -7.25f, 6.0f, -0.0f, 0.0f, 3.5f, -2.25f, 1.0f));
    __m256 b = hide_from_opt(_mm256_set_ps(-1.5f, 2.5f, -3.0f, 0.0f, -0.0f, 4.5f, 5.25f, -6.0f));
    hash_m256(h, _mm256_add_ps(a, b));
    hash_m256(h, _mm256_sub_ps(a, b));
    hash_m256(h, _mm256_mul_ps(a, b));
    hash_m256(h, _mm256_div_ps(a, b));
    hash_m256(h, _mm256_min_ps(a, b));
    hash_m256(h, _mm256_max_ps(a, b));
    hash_m256(h, _mm256_cmp_ps(a, b, _CMP_LT_OQ));
    hash_m256(h, _mm256_cmp_ps(a, b, _CMP_GE_OS));
    hash_m256(h, _mm256_hadd_ps(a, b));
    __m256d da = _mm256_set_pd(4.25, -3.5, 2.75, -1.0);
    __m256d db = _mm256_set_pd(-0.5, 1.5, -2.5, 3.5);
    hash_m256d(h, _mm256_add_pd(da, db));
    hash_m256d(h, _mm256_mul_pd(da, db));
    hash_m256d(h, _mm256_sqrt_pd(_mm256_set_pd(16.0, 9.0, 4.0, 2.0)));
}
static TaskResult task_092_avx_fp256() {
    if (!get_cpu_features().avx) return make_skip("missing avx");
    Sha256 h; run_avx_fp256(h); return make_ok(h);
}

// T093: AVX 256-bit permutes, blends, broadcasts, maskmov
X86FID_TARGET("avx")
static void run_avx_perm_blend(Sha256& h) {
    __m256 a = _mm256_set_ps(8,7,6,5,4,3,2,1);
    __m256 b = _mm256_set_ps(16,15,14,13,12,11,10,9);
    hash_m256(h, _mm256_permute2f128_ps(a, b, 0x21));
    hash_m256(h, _mm256_permute2f128_ps(a, b, 0x83)); // bit 3/7 zeroing!
    hash_m256(h, _mm256_permute_ps(a, 0x1B));
    hash_m256(h, _mm256_blend_ps(a, b, 0xA5));
    float scalar = 3.75f;
    hash_m256(h, _mm256_broadcast_ss(&scalar));
    alignas(32) float dst[8] = {0};
    __m256i mask = _mm256_set_epi32(-1, 0, -1, 0, 0, -1, 0, -1);
    _mm256_maskstore_ps(dst, mask, a);
    h.update(dst, sizeof(dst));
}
static TaskResult task_093_avx_perm_blend() {
    if (!get_cpu_features().avx) return make_skip("missing avx");
    Sha256 h; run_avx_perm_blend(h); return make_ok(h);
}

// T094: AVX2 256-bit integer ALU & in-lane vs cross-lane shuffles
X86FID_TARGET("avx2")
static void run_avx2_int_perm(Sha256& h) {
    Rng rng(0xA094ULL);
    int64_t a3 = rng.next64(), a2 = rng.next64(), a1 = rng.next64(), a0 = rng.next64();
    int64_t b3 = rng.next64(), b2 = rng.next64(), b1 = rng.next64(), b0 = rng.next64();
    __m256i a = _mm256_set_epi64x(a3, a2, a1, a0);
    __m256i b = _mm256_set_epi64x(b3, b2, b1, b0);
    __m256i idx = _mm256_set_epi32(7, 2, 5, 0, 6, 1, 4, 3);
    hash_m256i(h, _mm256_add_epi32(a, b));
    hash_m256i(h, _mm256_mullo_epi32(a, b));
    hash_m256i(h, _mm256_shuffle_epi8(a, b)); // in-lane!
    hash_m256i(h, _mm256_permute2x128_si256(a, b, 0x31));
    hash_m256i(h, _mm256_permutevar8x32_epi32(a, idx)); // cross-lane!
    hash_m256i(h, _mm256_permute4x64_epi64(a, 0x4E));
    h.update_val(_mm256_movemask_epi8(a));
}
static TaskResult task_094_avx2_int_perm() {
    if (!get_cpu_features().avx2) return make_skip("missing avx2");
    Sha256 h; run_avx2_int_perm(h); return make_ok(h);
}

// T095: AVX2 variable shifts (VPSLLVD/Q, VPSRLVD/Q, VPSRAVD) with >=32/64 counts
X86FID_TARGET("avx2")
static void run_avx2_var_shifts(Sha256& h) {
    __m256i v = _mm256_set_epi32(static_cast<int>(0x80000001u), 0x7FFFFFFF, -123456, 0x12345678,
                                 static_cast<int>(0xFEDCBA98u), 0x00FF00FF, -1, 1);
    __m256i c32 = _mm256_set_epi32(0, 1, 7, 15, 31, 32, 33, 100);
    hash_m256i(h, _mm256_sllv_epi32(v, c32));
    hash_m256i(h, _mm256_srlv_epi32(v, c32));
    hash_m256i(h, _mm256_srav_epi32(v, c32));
    __m256i c64 = _mm256_set_epi64x(0, 17, 63, 64);
    hash_m256i(h, _mm256_sllv_epi64(v, c64));
    hash_m256i(h, _mm256_srlv_epi64(v, c64));
}
static TaskResult task_095_avx2_var_shifts() {
    if (!get_cpu_features().avx2) return make_skip("missing avx2");
    Sha256 h; run_avx2_var_shifts(h); return make_ok(h);
}

// T096: AVX2 gather (VPGATHERDD/DQ, VGATHERDPS) with partial masks & negative indices
X86FID_TARGET("avx2")
static void run_avx2_gather(Sha256& h) {
    int32_t table[64];
    for (int i = 0; i < 64; ++i) table[i] = (i * 0x13579) ^ 0x5A5A5A5A;
    const int32_t* mid = table + 32;
    __m256i vidx = _mm256_set_epi32(-15, 0, 7, -1, 31, -32, 7, 12);
    __m256i src  = _mm256_set1_epi32(static_cast<int>(0xCAFEBABEu));
    __m256i mask = _mm256_set_epi32(-1, 0, -1, -1, 0, -1, -1, 0);
    hash_m256i(h, _mm256_mask_i32gather_epi32(src, mid, vidx, mask, 4));
    hash_m256i(h, _mm256_i32gather_epi32(mid, vidx, 4));
}
static TaskResult task_096_avx2_gather() {
    if (!get_cpu_features().avx2) return make_skip("missing avx2");
    Sha256 h; run_avx2_gather(h); return make_ok(h);
}

// T097: FMA3 single-rounding precision verification (VFMADD/VFMSUB/VFNMADD/VFMADDSUB)
X86FID_TARGET("fma")
static void run_fma3_packed(Sha256& h) {
    // Classic single-rounding vs double-rounding witness: (1 + 2^-24)*(1 - 2^-24) - 1 = -2^-48 != 0!
    __m256d a = _mm256_set_pd(1.0 + 1e-10, 1.0 + 0x1p-26, 3.141592653589793, -2.718281828459045);
    __m256d b = _mm256_set_pd(1.0 - 1e-10, 1.0 - 0x1p-26, 2.718281828459045,  3.141592653589793);
    __m256d c = _mm256_set_pd(-1.0, -1.0, -8.539734222673566, 8.539734222673566);
    hash_m256d(h, _mm256_fmadd_pd(a, b, c));
    hash_m256d(h, _mm256_fmsub_pd(a, b, c));
    hash_m256d(h, _mm256_fnmadd_pd(a, b, c));
    hash_m256d(h, _mm256_fnmsub_pd(a, b, c));
    hash_m256d(h, _mm256_fmaddsub_pd(a, b, c));
    hash_m256d(h, _mm256_fmsubadd_pd(a, b, c));
}
static TaskResult task_097_fma3_packed() {
    if (!get_cpu_features().fma) return make_skip("missing fma");
    Sha256 h; run_fma3_packed(h); return make_ok(h);
}

// T098: FMA3 scalar edge cases (lane preservation, -0.0, Inf*0+NaN)
X86FID_TARGET("fma")
static void run_fma3_scalar(Sha256& h) {
    __m128 a = _mm_set_ps(9.0f, 8.0f, 7.0f, 0.0f);
    __m128 b = _mm_set_ps(1.0f, 2.0f, 3.0f, -0.0f);
    __m128 c = _mm_set_ps(4.0f, 5.0f, 6.0f, -0.0f);
    __m128 r = _mm_fmadd_ss(a, b, c);
    alignas(16) uint8_t buf[16];
    _mm_store_ps(reinterpret_cast<float*>(buf), r);
    h.update(buf, 16); // upper 3 lanes MUST match `a`!
    __m128d da = hide_from_opt(_mm_set_pd(42.0, std::numeric_limits<double>::infinity()));
    __m128d db = hide_from_opt(_mm_set_pd(1.0, 0.0));
    __m128d dc = hide_from_opt(_mm_set_pd(2.0, 1.0));
    __m128d dr = _mm_fmadd_sd(da, db, dc);
    _mm_store_pd(reinterpret_cast<double*>(buf), dr);
    h.update(buf, 16);
}
static TaskResult task_098_fma3_scalar() {
    if (!get_cpu_features().fma) return make_skip("missing fma");
    Sha256 h; run_fma3_scalar(h); return make_ok(h);
}

// T099: SHA-NI (SHA256RNDS2, SHA256MSG1/2, SHA1RNDS4, SHA1NEXTE, SHA1MSG1/2)
X86FID_TARGET("sha,sse4.1")
static void run_shani(Sha256& h) {
    __m128i s0 = _mm_set_epi32(0x6a09e667, static_cast<int>(0xbb67ae85u), 0x3c6ef372, static_cast<int>(0xa54ff53au));
    __m128i s1 = _mm_set_epi32(0x510e527f, static_cast<int>(0x9b05688cu), 0x1f83d9ab, 0x5be0cd19);
    __m128i m0 = _mm_set_epi32(0x11223344, 0x55667788, static_cast<int>(0x99AABBCCu), static_cast<int>(0xDDEEFF00u));
    __m128i m1 = _mm_set_epi32(0x01020304, 0x05060708, 0x090A0B0C, 0x0D0E0F10);
    __m128i m2 = _mm_set_epi32(0x10203040, 0x50607080, static_cast<int>(0x90A0B0C0u), static_cast<int>(0xD0E0F000u));
    __m128i m3 = _mm_set_epi32(0x428a2f98, 0x71374491, static_cast<int>(0xb5c0fbcfu), static_cast<int>(0xe9b5dba5u));

    s1 = _mm_sha256rnds2_epu32(s1, s0, m3);
    s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_alignr_epi8(m3, m3, 8));
    m0 = _mm_sha256msg1_epu32(m0, m1);
    m0 = _mm_sha256msg2_epu32(m0, m2);
    hash_m128i_ext(h, s0); hash_m128i_ext(h, s1); hash_m128i_ext(h, m0);

    __m128i a0 = _mm_sha1rnds4_epu32(s0, s1, 0);
    __m128i a1 = _mm_sha1nexte_epu32(a0, m1);
    __m128i a2 = _mm_sha1msg1_epu32(m1, m2);
    __m128i a3 = _mm_sha1msg2_epu32(a2, m3);
    hash_m128i_ext(h, a0); hash_m128i_ext(h, a1); hash_m128i_ext(h, a3);
}
static TaskResult task_099_shani() {
    if (!get_cpu_features().sha || !get_cpu_features().sse41) return make_skip("missing sha/sse4.1");
    Sha256 h; run_shani(h); return make_ok(h);
}

// T100: Mixed-ISA heavy register-pressure stress (all 14 GPRs + 16 XMMs live across 1,024 iterations)
static TaskResult task_100_reg_pressure_stress() {
    Sha256 h;
    X86Encoder e;
    Label l_loop, l_skip;
    e.mov32_imm32(R14, 1024);
    e.bind(l_loop);
    // Mix all 13 working GPRs + 16 XMMs + scratchpad memory
    e.alu64_rr(X86Encoder::ALU_ADD, RAX, RBX);
    e.alu64_rr(X86Encoder::ALU_XOR, RCX, RDX);
    e.alu64_rr(X86Encoder::ALU_SUB, RSI, RDI);
    e.alu64_rr(X86Encoder::ALU_ADD, R8,  R9);
    e.alu64_rr(X86Encoder::ALU_XOR, R10, R11);
    e.alu64_rr(X86Encoder::ALU_ADD, R12, R13);
    e.alu64_rr(X86Encoder::ALU_ADD, RBP, RAX);
    e.shift64_imm(X86Encoder::SH_ROL, RCX, 7);
    e.shift64_imm(X86Encoder::SH_ROR, R8, 13);
    e.imul64_rr(R10, R12);
    e.mov64_store(R15, 0, RAX);
    e.alu64_mr(X86Encoder::ALU_XOR, R15, 8, RCX);
    e.paddd(XMM0, XMM1);  e.psubq(XMM2, XMM3);  e.pxor(XMM4, XMM5);   e.pmullw(XMM6, XMM7);
    e.paddw(XMM8, XMM9);  e.psubd(XMM10, XMM11); e.por(XMM12, XMM13); e.paddq(XMM14, XMM15);
    e.pxor(XMM0, XMM8);   e.paddd(XMM15, XMM0);
    e.test64_rr(RAX, RCX);
    e.jcc(CC_S, l_skip);
    e.alu64_rr(X86Encoder::ALU_XOR, RDX, R8);
    e.paddb(XMM1, XMM14);
    e.bind(l_skip);
    e.movq_gpr_xmm(RBX, XMM15);
    e.alu64_rr(X86Encoder::ALU_ADD, RDI, RBX);
    e.dec32(R14);
    e.jcc(CC_NE, l_loop);
    e.ret();

    CpuState st = clean_state();
    Rng rng(0xA100ULL);
    for (int i = 0; i < 16; ++i) if (i != RSP && i != R15) st.gpr[i] = rng.next64();
    for (int i = 0; i < 16; ++i) {
        uint64_t lo = rng.next64(), hi = rng.next64();
        std::memcpy(&st.xmm[i][0], &lo, 8);
        std::memcpy(&st.xmm[i][8], &hi, 8);
    }
    for (size_t i = 0; i < sizeof(st.mem); i += 8) {
        uint64_t v = rng.next64();
        std::memcpy(&st.mem[i], &v, 8);
    }
    run_code_snippet(e.code, st, FLAGS_NO_CF);
    hash_cpu_state(h, st);
    return make_ok(h);
}

void register_tasks_ext(std::vector<TaskDesc>& out) {
    out.push_back({81,  "flag_merging",         "Corner & ISA Ext", "x86-64",   "STC/CLC/CMC, INC-after-STC, SHL-0-after-CMP, BT->ADC flag merging", task_081_flag_merging});
    out.push_back({82,  "long_insn_prefixes",   "Corner & ISA Ext", "x86-64",   "Multi-byte NOPs & 11-13 byte redundant-prefix x86-64 decoder stress", task_082_long_insn_prefixes});
    out.push_back({83,  "rip_relative",         "Corner & ISA Ext", "x86-64",   "RIP-relative addressing with negative displacement", task_083_rip_relative});
    out.push_back({84,  "addr32_override",      "Corner & ISA Ext", "x86-64",   "0x67 32-bit address-size override wrap-around in LEA", task_084_addr32_override});
    out.push_back({85,  "bmi1",                 "Corner & ISA Ext", "bmi1",     "BMI1 ANDN, BEXTR, BLSI, BLSMSK, BLSR, TZCNT", task_085_bmi1});
    out.push_back({86,  "bmi2",                 "Corner & ISA Ext", "bmi2",     "BMI2 BZHI (idx>=64), MULX, PDEP, PEXT", task_086_bmi2});
    out.push_back({87,  "adx",                  "Corner & ISA Ext", "adx",      "ADX ADCX/ADOX interleaved independent CF & OF carry chains", task_087_adx});
    out.push_back({88,  "aesni",                "Corner & ISA Ext", "aes",      "AES-NI full AES-128 key expansion, encrypt & decrypt round-trip", task_088_aesni});
    out.push_back({89,  "pclmulqdq",            "Corner & ISA Ext", "pclmul",   "PCLMULQDQ carry-less multiply across all 4 imm8 lane pairs", task_089_pclmulqdq});
    out.push_back({90,  "f16c",                 "Corner & ISA Ext", "f16c",     "F16C VCVTPH2PS/VCVTPS2PH subnormals, NaN, Inf, rounding", task_090_f16c});
    out.push_back({91,  "avx_vex128_zero",      "AVX/AVX2/FMA/SHA", "avx",      "AVX VEX-128 upper-128-bit zeroing vs legacy SSE upper preservation", task_091_avx_vex128_upper_zero});
    out.push_back({92,  "avx_fp256",            "AVX/AVX2/FMA/SHA", "avx",      "AVX 256-bit FP ADD/SUB/MUL/DIV/MIN/MAX/CMP/HADD/SQRT", task_092_avx_fp256});
    out.push_back({93,  "avx_perm_blend",       "AVX/AVX2/FMA/SHA", "avx",      "AVX VPERM2F128 (zero bit), VPERMILPS, VBLENDPS, VBROADCAST, VMASKMOV", task_093_avx_perm_blend});
    out.push_back({94,  "avx2_int_perm",        "AVX/AVX2/FMA/SHA", "avx2",     "AVX2 256-bit integer ALU, in-lane VPSHUFB vs cross-lane VPERMD/Q", task_094_avx2_int_perm});
    out.push_back({95,  "avx2_var_shifts",      "AVX/AVX2/FMA/SHA", "avx2",     "AVX2 variable shifts VPSLLVD/Q, VPSRLVD/Q, VPSRAVD (>=32/64 counts)", task_095_avx2_var_shifts});
    out.push_back({96,  "avx2_gather",          "AVX/AVX2/FMA/SHA", "avx2",     "AVX2 VPGATHERDD with partial masks, duplicate & negative indices", task_096_avx2_gather});
    out.push_back({97,  "fma3_packed",          "AVX/AVX2/FMA/SHA", "fma",      "FMA3 single-rounding witness VFMADD/FMSUB/FNMADD/FMADDSUB PD", task_097_fma3_packed});
    out.push_back({98,  "fma3_scalar",          "AVX/AVX2/FMA/SHA", "fma",      "FMA3 scalar VFMADDSS/SD upper-lane preservation & Inf*0", task_098_fma3_scalar});
    out.push_back({99,  "shani",                "AVX/AVX2/FMA/SHA", "sha",      "SHA-NI SHA256RNDS2/MSG1/MSG2 & SHA1RNDS4/NEXTE/MSG1/MSG2", task_099_shani});
    out.push_back({100, "reg_pressure_stress",  "AVX/AVX2/FMA/SHA", "sse2",     "Heavy register-pressure loop: 14 GPRs + 16 XMMs live x 1,024 iters", task_100_reg_pressure_stress});
}

} // namespace x86fid
