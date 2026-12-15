#include "tasks.hpp"
#include "task_helpers.hpp"
#include <immintrin.h>

namespace x86fid {

static inline void hash_m128i(Sha256& h, __m128i v) {
    alignas(16) uint8_t b[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(b), v);
    h.update(b, 16);
}
static inline void hash_m128(Sha256& h, __m128 v) {
    alignas(16) uint8_t b[16];
    _mm_store_ps(reinterpret_cast<float*>(b), v);
    h.update(b, 16);
}
static inline void hash_m128d(Sha256& h, __m128d v) {
    alignas(16) uint8_t b[16];
    _mm_store_pd(reinterpret_cast<double*>(b), v);
    h.update(b, 16);
}

static __m128i rng_m128i(Rng& rng) {
    int64_t hi = static_cast<int64_t>(rng.next64());
    int64_t lo = static_cast<int64_t>(rng.next64());
    return _mm_set_epi64x(hi, lo);
}

// ============================================================================
// Domain 5: SSE / SSE2 Packed Integer & Floating-Point SIMD (T041-T050)
// ============================================================================

// T041: SSE2 packed integer add/sub + signed/unsigned saturating arithmetic
static TaskResult task_041_sse2_int_add_sub_sat() {
    Sha256 h;
    Rng rng(0x5041ULL);
    __m128i edges[] = {
        _mm_set1_epi8(0), _mm_set1_epi8(127), _mm_set1_epi8(-128), _mm_set1_epi8(-1),
        _mm_set1_epi16(32767), _mm_set1_epi16(-32768), rng_m128i(rng), rng_m128i(rng)
    };
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            __m128i a = edges[i], b = edges[j];
            hash_m128i(h, _mm_add_epi8(a, b));
            hash_m128i(h, _mm_add_epi16(a, b));
            hash_m128i(h, _mm_add_epi32(a, b));
            hash_m128i(h, _mm_add_epi64(a, b));
            hash_m128i(h, _mm_sub_epi8(a, b));
            hash_m128i(h, _mm_sub_epi16(a, b));
            hash_m128i(h, _mm_sub_epi32(a, b));
            hash_m128i(h, _mm_sub_epi64(a, b));
            hash_m128i(h, _mm_adds_epi8(a, b));
            hash_m128i(h, _mm_adds_epi16(a, b));
            hash_m128i(h, _mm_adds_epu8(a, b));
            hash_m128i(h, _mm_adds_epu16(a, b));
            hash_m128i(h, _mm_subs_epi8(a, b));
            hash_m128i(h, _mm_subs_epi16(a, b));
            hash_m128i(h, _mm_subs_epu8(a, b));
            hash_m128i(h, _mm_subs_epu16(a, b));
        }
    }
    return make_ok(h);
}

// T042: SSE2 packed multiply (PMULLW, PMULHW, PMULHUW, PMULUDQ, PMADDWD)
static TaskResult task_042_sse2_int_mul() {
    Sha256 h;
    Rng rng(0x5042ULL);
    for (int i = 0; i < 32; ++i) {
        __m128i a = (i == 0) ? _mm_set1_epi16(-32768) : rng_m128i(rng);
        __m128i b = (i == 0) ? _mm_set1_epi16(-32768) : rng_m128i(rng); // -32768*-32768 + -32768*-32768 = 0x80000000 wrap in PMADDWD!
        hash_m128i(h, _mm_mullo_epi16(a, b));
        hash_m128i(h, _mm_mulhi_epi16(a, b));
        hash_m128i(h, _mm_mulhi_epu16(a, b));
        hash_m128i(h, _mm_mul_epu32(a, b));
        hash_m128i(h, _mm_madd_epi16(a, b));
    }
    return make_ok(h);
}

// T043: SSE2 packed shifts including out-of-range counts (>= 16/32/64)
static TaskResult task_043_sse2_packed_shifts() {
    Sha256 h;
    Rng rng(0x5043ULL);
    __m128i v = _mm_set_epi32(static_cast<int>(0x80000001u), 0x7FFFFFFF, static_cast<int>(0xF0F0F0F0u), 0x0F0F0F0F);
    for (int cnt : {0, 1, 7, 15, 16, 17, 31, 32, 63, 64, 128}) {
        __m128i c = _mm_cvtsi32_si128(cnt);
        hash_m128i(h, _mm_sll_epi16(v, c));
        hash_m128i(h, _mm_srl_epi16(v, c));
        hash_m128i(h, _mm_sra_epi16(v, c));
        hash_m128i(h, _mm_sll_epi32(v, c));
        hash_m128i(h, _mm_srl_epi32(v, c));
        hash_m128i(h, _mm_sra_epi32(v, c));
        hash_m128i(h, _mm_sll_epi64(v, c));
        hash_m128i(h, _mm_srl_epi64(v, c));
        v = _mm_xor_si128(v, rng_m128i(rng));
    }
    // Byte shifts PSLLDQ/PSRLDQ
    hash_m128i(h, _mm_slli_si128(v, 0));
    hash_m128i(h, _mm_slli_si128(v, 5));
    hash_m128i(h, _mm_slli_si128(v, 15));
    hash_m128i(h, _mm_slli_si128(v, 16));
    hash_m128i(h, _mm_srli_si128(v, 3));
    hash_m128i(h, _mm_srli_si128(v, 16));
    return make_ok(h);
}

// T044: SSE2 packed cmp, min/max, avg, PSADBW
static TaskResult task_044_sse2_cmp_minmax_sad() {
    Sha256 h;
    Rng rng(0x5044ULL);
    for (int i = 0; i < 32; ++i) {
        __m128i a = rng_m128i(rng); __m128i b = rng_m128i(rng);
        hash_m128i(h, _mm_cmpeq_epi8(a, b));
        hash_m128i(h, _mm_cmpeq_epi16(a, b));
        hash_m128i(h, _mm_cmpeq_epi32(a, b));
        hash_m128i(h, _mm_cmpgt_epi8(a, b));
        hash_m128i(h, _mm_cmpgt_epi16(a, b));
        hash_m128i(h, _mm_cmpgt_epi32(a, b));
        hash_m128i(h, _mm_min_epu8(a, b));
        hash_m128i(h, _mm_max_epu8(a, b));
        hash_m128i(h, _mm_min_epi16(a, b));
        hash_m128i(h, _mm_max_epi16(a, b));
        hash_m128i(h, _mm_avg_epu8(a, b));
        hash_m128i(h, _mm_avg_epu16(a, b));
        hash_m128i(h, _mm_sad_epu8(a, b));
    }
    return make_ok(h);
}

// T045: SSE2 pack/unpack/shuffle/movemask
static TaskResult task_045_sse2_pack_shuffle() {
    Sha256 h;
    Rng rng(0x5045ULL);
    for (int i = 0; i < 24; ++i) {
        __m128i a = rng_m128i(rng); __m128i b = rng_m128i(rng);
        hash_m128i(h, _mm_packs_epi16(a, b));
        hash_m128i(h, _mm_packus_epi16(a, b));
        hash_m128i(h, _mm_packs_epi32(a, b));
        hash_m128i(h, _mm_unpacklo_epi8(a, b));
        hash_m128i(h, _mm_unpackhi_epi8(a, b));
        hash_m128i(h, _mm_unpacklo_epi16(a, b));
        hash_m128i(h, _mm_unpackhi_epi32(a, b));
        hash_m128i(h, _mm_unpacklo_epi64(a, b));
        hash_m128i(h, _mm_shuffle_epi32(a, 0x1B));
        hash_m128i(h, _mm_shufflelo_epi16(a, 0xB1));
        hash_m128i(h, _mm_shufflehi_epi16(b, 0x4E));
        h.update_val(_mm_movemask_epi8(a));
    }
    return make_ok(h);
}

// T046: SSE/SSE2 packed FP arithmetic & min/max
static TaskResult task_046_sse_packed_fp_arith() {
    Sha256 h;
    __m128 a = _mm_set_ps(1.5f, -0.0f, 0.0f, -3.25f);
    __m128 b = _mm_set_ps(-2.5f, 0.0f, -0.0f, 4.0f);
    __m128 nanv = _mm_castsi128_ps(_mm_set_epi32(0x7FC01234, 0x7F800000, 0xFF800000, 0x3F800000));
    for (int i = 0; i < 4; ++i) {
        __m128 x = hide_from_opt((i & 1) ? nanv : a);
        __m128 y = hide_from_opt((i & 2) ? nanv : b);
        hash_m128(h, _mm_add_ps(x, y));
        hash_m128(h, _mm_sub_ps(x, y));
        hash_m128(h, _mm_mul_ps(x, y));
        hash_m128(h, _mm_div_ps(x, y));
        hash_m128(h, _mm_sqrt_ps(x));
        hash_m128(h, _mm_min_ps(x, y));
        hash_m128(h, _mm_max_ps(x, y));
    }
    __m128d da = hide_from_opt(_mm_set_pd(-0.0, 2.25));
    __m128d db = hide_from_opt(_mm_set_pd(0.0, -4.5));
    hash_m128d(h, _mm_add_pd(da, db));
    hash_m128d(h, _mm_sub_pd(da, db));
    hash_m128d(h, _mm_mul_pd(da, db));
    hash_m128d(h, _mm_div_pd(da, db));
    hash_m128d(h, _mm_min_pd(da, db));
    hash_m128d(h, _mm_max_pd(da, db));
    hash_m128d(h, _mm_min_pd(db, da));
    hash_m128d(h, _mm_max_pd(db, da));
    return make_ok(h);
}

// T047: SSE/SSE2 packed FP comparisons (all 8 predicates) + MOVMSKPS/PD
static TaskResult task_047_sse_packed_fp_cmp() {
    Sha256 h;
    __m128 a = _mm_set_ps(1.0f, -0.0f, 3.0f, std::numeric_limits<float>::quiet_NaN());
    __m128 b = _mm_set_ps(2.0f,  0.0f, 1.0f, 1.0f);
    hash_m128(h, _mm_cmpeq_ps(a, b));
    hash_m128(h, _mm_cmplt_ps(a, b));
    hash_m128(h, _mm_cmple_ps(a, b));
    hash_m128(h, _mm_cmpunord_ps(a, b));
    hash_m128(h, _mm_cmpneq_ps(a, b));
    hash_m128(h, _mm_cmpnlt_ps(a, b));
    hash_m128(h, _mm_cmpnle_ps(a, b));
    hash_m128(h, _mm_cmpord_ps(a, b));
    h.update_val(_mm_movemask_ps(a));
    h.update_val(_mm_movemask_ps(_mm_cmpunord_ps(a, b)));

    __m128d da = _mm_set_pd(std::numeric_limits<double>::quiet_NaN(), -0.0);
    __m128d db = _mm_set_pd(1.0, 0.0);
    hash_m128d(h, _mm_cmpeq_pd(da, db));
    hash_m128d(h, _mm_cmpunord_pd(da, db));
    hash_m128d(h, _mm_cmpord_pd(da, db));
    h.update_val(_mm_movemask_pd(da));
    return make_ok(h);
}

// T048: SSE/SSE2 packed FP shuffles, unpacks, MOVHLPS/MOVLHPS
static TaskResult task_048_sse_fp_shuffles() {
    Sha256 h;
    __m128 a = _mm_set_ps(4.0f, 3.0f, 2.0f, 1.0f);
    __m128 b = _mm_set_ps(8.0f, 7.0f, 6.0f, 5.0f);
    hash_m128(h, _mm_shuffle_ps(a, b, 0xE4));
    hash_m128(h, _mm_shuffle_ps(a, b, 0x1B));
    hash_m128(h, _mm_shuffle_ps(a, b, 0x88));
    hash_m128(h, _mm_shuffle_ps(a, b, 0xDD));
    hash_m128(h, _mm_unpacklo_ps(a, b));
    hash_m128(h, _mm_unpackhi_ps(a, b));
    hash_m128(h, _mm_movehl_ps(a, b));
    hash_m128(h, _mm_movelh_ps(a, b));
    __m128d da = _mm_set_pd(2.0, 1.0), db = _mm_set_pd(4.0, 3.0);
    hash_m128d(h, _mm_shuffle_pd(da, db, 0));
    hash_m128d(h, _mm_shuffle_pd(da, db, 1));
    hash_m128d(h, _mm_shuffle_pd(da, db, 2));
    hash_m128d(h, _mm_shuffle_pd(da, db, 3));
    hash_m128d(h, _mm_move_sd(da, db));
    return make_ok(h);
}

// T049: SSE2 packed conversions including NaN/overflow indefinite
static TaskResult task_049_sse2_packed_cvt() {
    Sha256 h;
    __m128i iv = _mm_set_epi32(INT32_MIN, INT32_MAX, -123456, 789012);
    hash_m128(h, _mm_cvtepi32_ps(iv));
    hash_m128d(h, _mm_cvtepi32_pd(iv));

    __m128 fv = _mm_set_ps(std::numeric_limits<float>::quiet_NaN(), 1e15f, -2.5f, 2.5f);
    hash_m128i(h, _mm_cvtps_epi32(fv));
    hash_m128i(h, _mm_cvttps_epi32(fv));
    hash_m128d(h, _mm_cvtps_pd(fv));

    __m128d dv = _mm_set_pd(std::numeric_limits<double>::infinity(), -3.5);
    hash_m128i(h, _mm_cvtpd_epi32(dv));
    hash_m128i(h, _mm_cvttpd_epi32(dv));
    hash_m128(h, _mm_cvtpd_ps(dv));
    return make_ok(h);
}

// T050: SSE3 horizontal & duplicate ops
X86FID_TARGET("sse3")
static void run_sse3_ops(Sha256& h) {
    __m128 a = _mm_set_ps(4.5f, -3.25f, 2.5f, 1.125f);
    __m128 b = _mm_set_ps(-8.0f, 7.25f, -6.5f, 5.75f);
    hash_m128(h, _mm_hadd_ps(a, b));
    hash_m128(h, _mm_hsub_ps(a, b));
    hash_m128(h, _mm_addsub_ps(a, b));
    hash_m128(h, _mm_moveldup_ps(a));
    hash_m128(h, _mm_movehdup_ps(b));
    __m128d da = _mm_set_pd(3.5, -1.25), db = _mm_set_pd(-7.5, 4.75);
    hash_m128d(h, _mm_hadd_pd(da, db));
    hash_m128d(h, _mm_hsub_pd(da, db));
    hash_m128d(h, _mm_addsub_pd(da, db));
    hash_m128d(h, _mm_movedup_pd(da));
}

static TaskResult task_050_sse3_horiz_dup() {
    if (!get_cpu_features().sse3) return make_skip("missing sse3");
    Sha256 h;
    run_sse3_ops(h);
    return make_ok(h);
}

// ============================================================================
// Domain 6: SSSE3 & SSE4.1 / SSE4.2 (T051-T060)
// ============================================================================

// T051: SSSE3 PSHUFB (MSB bit 7 zeroes byte!) & PALIGNR
X86FID_TARGET("ssse3")
static void run_ssse3_pshufb_palignr(Sha256& h) {
    Rng rng(0x6051ULL);
    for (int i = 0; i < 16; ++i) {
        __m128i a = rng_m128i(rng); __m128i b = rng_m128i(rng);
        hash_m128i(h, _mm_shuffle_epi8(a, b));
        hash_m128i(h, _mm_alignr_epi8(a, b, 0));
        hash_m128i(h, _mm_alignr_epi8(a, b, 5));
        hash_m128i(h, _mm_alignr_epi8(a, b, 15));
        hash_m128i(h, _mm_alignr_epi8(a, b, 16));
        hash_m128i(h, _mm_alignr_epi8(a, b, 23));
        hash_m128i(h, _mm_alignr_epi8(a, b, 32));
    }
}
static TaskResult task_051_ssse3_pshufb_palignr() {
    if (!get_cpu_features().ssse3) return make_skip("missing ssse3");
    Sha256 h; run_ssse3_pshufb_palignr(h); return make_ok(h);
}

// T052: SSSE3 PHADDW/D, PHADDSW, PHSUBW/D, PHSUBSW
X86FID_TARGET("ssse3")
static void run_ssse3_hadd_hsub(Sha256& h) {
    Rng rng(0x6052ULL);
    for (int i = 0; i < 16; ++i) {
        __m128i a = (i == 0) ? _mm_set1_epi16(32767) : rng_m128i(rng);
        __m128i b = (i == 0) ? _mm_set1_epi16(-32768) : rng_m128i(rng);
        hash_m128i(h, _mm_hadd_epi16(a, b));
        hash_m128i(h, _mm_hadd_epi32(a, b));
        hash_m128i(h, _mm_hadds_epi16(a, b));
        hash_m128i(h, _mm_hsub_epi16(a, b));
        hash_m128i(h, _mm_hsub_epi32(a, b));
        hash_m128i(h, _mm_hsubs_epi16(a, b));
    }
}
static TaskResult task_052_ssse3_hadd_hsub() {
    if (!get_cpu_features().ssse3) return make_skip("missing ssse3");
    Sha256 h; run_ssse3_hadd_hsub(h); return make_ok(h);
}

// T053: SSSE3 PMADDUBSW & PMULHRSW
X86FID_TARGET("ssse3")
static void run_ssse3_maddubsw_mulhrsw(Sha256& h) {
    Rng rng(0x6053ULL);
    for (int i = 0; i < 24; ++i) {
        __m128i a = (i == 0) ? _mm_set1_epi8(-1) : rng_m128i(rng);
        __m128i b = (i == 0) ? _mm_set1_epi8(-128) : rng_m128i(rng);
        hash_m128i(h, _mm_maddubs_epi16(a, b));
        hash_m128i(h, _mm_mulhrs_epi16(a, b));
    }
}
static TaskResult task_053_ssse3_maddubsw_mulhrsw() {
    if (!get_cpu_features().ssse3) return make_skip("missing ssse3");
    Sha256 h; run_ssse3_maddubsw_mulhrsw(h); return make_ok(h);
}

// T054: SSSE3 PSIGNB/W/D & PABSB/W/D (including INT_MIN edge cases)
X86FID_TARGET("ssse3")
static void run_ssse3_sign_abs(Sha256& h) {
    Rng rng(0x6054ULL);
    __m128i a0 = _mm_set_epi32(INT32_MIN, 0, -1, 123456);
    __m128i b0 = _mm_set_epi32(-1, 0, INT32_MIN, 1);
    for (int i = 0; i < 16; ++i) {
        __m128i a = (i == 0) ? a0 : rng_m128i(rng);
        __m128i b = (i == 0) ? b0 : rng_m128i(rng);
        hash_m128i(h, _mm_sign_epi8(a, b));
        hash_m128i(h, _mm_sign_epi16(a, b));
        hash_m128i(h, _mm_sign_epi32(a, b));
        hash_m128i(h, _mm_abs_epi8(a));
        hash_m128i(h, _mm_abs_epi16(a));
        hash_m128i(h, _mm_abs_epi32(a));
    }
}
static TaskResult task_054_ssse3_sign_abs() {
    if (!get_cpu_features().ssse3) return make_skip("missing ssse3");
    Sha256 h; run_ssse3_sign_abs(h); return make_ok(h);
}

// T055: SSE4.1 blends (PBLENDW/PBLENDVB/BLENDPS/PD/VPS/VPD) & PTEST (ZF/CF)
X86FID_TARGET("sse4.1")
static void run_sse41_blend_ptest(Sha256& h) {
    Rng rng(0x6055ULL);
    for (int i = 0; i < 16; ++i) {
        __m128i a = rng_m128i(rng), b = rng_m128i(rng), m = rng_m128i(rng);
        hash_m128i(h, _mm_blend_epi16(a, b, 0xA5));
        hash_m128i(h, _mm_blendv_epi8(a, b, m));
        hash_m128(h, _mm_blend_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0x5));
        hash_m128(h, _mm_blendv_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), _mm_castsi128_ps(m)));
        hash_m128d(h, _mm_blendv_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b), _mm_castsi128_pd(m)));
        h.update_val(_mm_testz_si128(a, b));
        h.update_val(_mm_testc_si128(a, b));
        h.update_val(_mm_testnzc_si128(a, b));
    }
    // Exact zero / all-ones PTEST cases
    __m128i z = _mm_setzero_si128(), ones = _mm_set1_epi32(-1);
    h.update_val(_mm_testz_si128(z, ones));
    h.update_val(_mm_testc_si128(ones, ones));
    h.update_val(_mm_testc_si128(z, ones));
}
static TaskResult task_055_sse41_blend_ptest() {
    if (!get_cpu_features().sse41) return make_skip("missing sse4.1");
    Sha256 h; run_sse41_blend_ptest(h); return make_ok(h);
}

// T056: SSE4.1 PMINSB/PMAXSB/PMINUW/PMAXUW/PMINSD/PMAXSD/PMINUD/PMAXUD, PMULDQ, PMULLD, PCMPEQQ, PACKUSDW
X86FID_TARGET("sse4.1")
static void run_sse41_minmax_mul(Sha256& h) {
    Rng rng(0x6056ULL);
    for (int i = 0; i < 16; ++i) {
        __m128i a = rng_m128i(rng); __m128i b = rng_m128i(rng);
        hash_m128i(h, _mm_min_epi8(a, b));  hash_m128i(h, _mm_max_epi8(a, b));
        hash_m128i(h, _mm_min_epu16(a, b)); hash_m128i(h, _mm_max_epu16(a, b));
        hash_m128i(h, _mm_min_epi32(a, b)); hash_m128i(h, _mm_max_epi32(a, b));
        hash_m128i(h, _mm_min_epu32(a, b)); hash_m128i(h, _mm_max_epu32(a, b));
        hash_m128i(h, _mm_mul_epi32(a, b));
        hash_m128i(h, _mm_mullo_epi32(a, b));
        hash_m128i(h, _mm_cmpeq_epi64(a, b));
        hash_m128i(h, _mm_packus_epi32(a, b));
    }
}
static TaskResult task_056_sse41_minmax_mul() {
    if (!get_cpu_features().sse41) return make_skip("missing sse4.1");
    Sha256 h; run_sse41_minmax_mul(h); return make_ok(h);
}

// T057: SSE4.1 PMOVSX*/PMOVZX*, PINSR*/PEXTR*, INSERTPS/EXTRACTPS
X86FID_TARGET("sse4.1")
static void run_sse41_ext_ins(Sha256& h) {
    Rng rng(0x6057ULL);
    for (int i = 0; i < 16; ++i) {
        __m128i a = rng_m128i(rng);
        hash_m128i(h, _mm_cvtepi8_epi16(a));  hash_m128i(h, _mm_cvtepi8_epi32(a));  hash_m128i(h, _mm_cvtepi8_epi64(a));
        hash_m128i(h, _mm_cvtepi16_epi32(a)); hash_m128i(h, _mm_cvtepi16_epi64(a)); hash_m128i(h, _mm_cvtepi32_epi64(a));
        hash_m128i(h, _mm_cvtepu8_epi16(a));  hash_m128i(h, _mm_cvtepu8_epi32(a));  hash_m128i(h, _mm_cvtepu8_epi64(a));
        hash_m128i(h, _mm_cvtepu16_epi32(a)); hash_m128i(h, _mm_cvtepu16_epi64(a)); hash_m128i(h, _mm_cvtepu32_epi64(a));
        a = _mm_insert_epi8(a, 0xAB, 7);
        a = _mm_insert_epi32(a, static_cast<int>(0xDEADBEEFu), 2);
        a = _mm_insert_epi64(a, static_cast<int64_t>(0x1122334455667788ULL), 1);
        h.update_val(_mm_extract_epi8(a, 7));
        h.update_val(_mm_extract_epi32(a, 2));
        h.update_val(_mm_extract_epi64(a, 1));
        __m128 fa = _mm_set_ps(4.0f, 3.0f, 2.0f, 1.0f);
        __m128 fb = _mm_set_ps(8.0f, 7.0f, 6.0f, 5.0f);
        __m128 ins = _mm_insert_ps(fa, fb, 0x95); // select lane 2 of fb -> lane 1 of fa, zero lanes 0 & 2!
        hash_m128(h, ins);
        h.update_val(_mm_extract_ps(ins, 1));
    }
}
static TaskResult task_057_sse41_ext_ins() {
    if (!get_cpu_features().sse41) return make_skip("missing sse4.1");
    Sha256 h; run_sse41_ext_ins(h); return make_ok(h);
}

// T058: SSE4.1 DPPS/DPPD, MPSADBW, PHMINPOSUW, ROUNDPS/PD
X86FID_TARGET("sse4.1")
static void run_sse41_dp_mpsad_minpos(Sha256& h) {
    __m128 a = _mm_set_ps(4.5f, -3.25f, 2.5f, 1.5f);
    __m128 b = _mm_set_ps(-1.5f, 2.0f, -3.5f, 4.0f);
    hash_m128(h, _mm_dp_ps(a, b, 0xFF));
    hash_m128(h, _mm_dp_ps(a, b, 0x71));
    hash_m128(h, _mm_dp_ps(a, b, 0xD6));
    __m128d da = _mm_set_pd(3.25, -2.5), db = _mm_set_pd(-1.5, 4.0);
    hash_m128d(h, _mm_dp_pd(da, db, 0x33));
    hash_m128d(h, _mm_dp_pd(da, db, 0x31));

    Rng rng(0x6058ULL);
    for (int i = 0; i < 8; ++i) {
        __m128i x = rng_m128i(rng), y = rng_m128i(rng);
        hash_m128i(h, _mm_mpsadbw_epu8(x, y, 0x00));
        hash_m128i(h, _mm_mpsadbw_epu8(x, y, 0x05));
        hash_m128i(h, _mm_minpos_epu16(x));
    }
    hash_m128(h, _mm_round_ps(_mm_set_ps(-2.5f, 2.5f, -1.5f, 1.5f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    hash_m128d(h, _mm_round_pd(_mm_set_pd(-2.5, 2.5), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
}
static TaskResult task_058_sse41_dp_mpsad_minpos() {
    if (!get_cpu_features().sse41) return make_skip("missing sse4.1");
    Sha256 h; run_sse41_dp_mpsad_minpos(h); return make_ok(h);
}

// T059: SSE4.2 PCMPGTQ + PCMPISTRI / PCMPISTRM (implicit-length string compare!)
X86FID_TARGET("sse4.2")
static void run_sse42_pcmpistr(Sha256& h) {
    Rng rng(0x6059ULL);
    for (int i = 0; i < 16; ++i) {
        __m128i ca = rng_m128i(rng); __m128i cb = rng_m128i(rng);
        hash_m128i(h, _mm_cmpgt_epi64(ca, cb));
    }
    alignas(16) char s1[16] = "hello_world_123";
    alignas(16) char s2[16] = "world";
    alignas(16) char rng_chars[16] = "09azAZ\0\0\0\0\0\0\0\0\0";
    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1));
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2));
    __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rng_chars));

    // Equal any, ranges, equal each, equal ordered, polarity variants
    h.update_val(_mm_cmpistri(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY));
    h.update_val(_mm_cmpistri(r, a, _SIDD_UBYTE_OPS | _SIDD_CMP_RANGES | _SIDD_NEGATIVE_POLARITY));
    h.update_val(_mm_cmpistri(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_EACH));
    h.update_val(_mm_cmpistri(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
    h.update_val(_mm_cmpistrc(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
    h.update_val(_mm_cmpistrz(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
    h.update_val(_mm_cmpistrs(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
    h.update_val(_mm_cmpistro(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
    hash_m128i(h, _mm_cmpistrm(r, a, _SIDD_UBYTE_OPS | _SIDD_CMP_RANGES | _SIDD_UNIT_MASK));
    hash_m128i(h, _mm_cmpistrm(b, a, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED | _SIDD_BIT_MASK));
}
static TaskResult task_059_sse42_pcmpistr() {
    if (!get_cpu_features().sse42) return make_skip("missing sse4.2");
    Sha256 h; run_sse42_pcmpistr(h); return make_ok(h);
}

// T060: SSE4.2 PCMPESTRI / PCMPESTRM (explicit-length string compare + edge lengths!)
X86FID_TARGET("sse4.2")
static void run_sse42_pcmpestr(Sha256& h) {
    alignas(16) uint8_t a_bytes[16] = {'a','b','c','d','e','f','g','h','a','b','c','0','1','2','3','4'};
    alignas(16) uint8_t b_bytes[16] = {'c','d','e', 0, 'x','y','z','1','2','3','4','5','6','7','8','9'};
    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_bytes));
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bytes));

    static constexpr int lens[] = {0, 1, 3, 8, 16, 20, -3};
    for (int la : lens) {
        for (int lb : {0, 3, 16}) {
            h.update_val(_mm_cmpestri(b, lb, a, la, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
            h.update_val(_mm_cmpestrc(b, lb, a, la, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
            h.update_val(_mm_cmpestrz(b, lb, a, la, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
            h.update_val(_mm_cmpestrs(b, lb, a, la, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED));
            h.update_val(_mm_cmpestro(b, lb, a, la, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY));
            hash_m128i(h, _mm_cmpestrm(b, lb, a, la, _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_EACH | _SIDD_UNIT_MASK));
        }
    }
}
static TaskResult task_060_sse42_pcmpestr() {
    if (!get_cpu_features().sse42) return make_skip("missing sse4.2");
    Sha256 h; run_sse42_pcmpestr(h); return make_ok(h);
}

void register_tasks_simd(std::vector<TaskDesc>& out) {
    out.push_back({41, "sse2_int_add_sub_sat",   "SSE/SSE2 SIMD", "sse2",   "SSE2 packed integer add/sub & signed/unsigned saturating ops", task_041_sse2_int_add_sub_sat});
    out.push_back({42, "sse2_int_mul",           "SSE/SSE2 SIMD", "sse2",   "SSE2 PMULLW/PMULHW/PMULHUW/PMULUDQ/PMADDWD", task_042_sse2_int_mul});
    out.push_back({43, "sse2_packed_shifts",     "SSE/SSE2 SIMD", "sse2",   "SSE2 packed shifts including out-of-range counts & PSLLDQ/PSRLDQ", task_043_sse2_packed_shifts});
    out.push_back({44, "sse2_cmp_minmax_sad",    "SSE/SSE2 SIMD", "sse2",   "SSE2 PCMPEQ/PCMPGT, PMIN/PMAX, PAVG, PSADBW", task_044_sse2_cmp_minmax_sad});
    out.push_back({45, "sse2_pack_shuffle",      "SSE/SSE2 SIMD", "sse2",   "SSE2 PACKSS/US, PUNPCK, PSHUFD/LW/HW, PMOVMSKB", task_045_sse2_pack_shuffle});
    out.push_back({46, "sse_packed_fp_arith",    "SSE/SSE2 SIMD", "sse2",   "SSE/SSE2 packed FP ADD/SUB/MUL/DIV/SQRT/MIN/MAX with NaN & +-0", task_046_sse_packed_fp_arith});
    out.push_back({47, "sse_packed_fp_cmp",      "SSE/SSE2 SIMD", "sse2",   "SSE/SSE2 CMPPS/CMPPD all 8 predicates & MOVMSKPS/PD", task_047_sse_packed_fp_cmp});
    out.push_back({48, "sse_fp_shuffles",        "SSE/SSE2 SIMD", "sse2",   "SSE/SSE2 SHUFPS/PD, UNPCK, MOVHLPS/LHPS, MOVSD", task_048_sse_fp_shuffles});
    out.push_back({49, "sse2_packed_cvt",        "SSE/SSE2 SIMD", "sse2",   "SSE2 packed int<->float<->double conversions & indefinite", task_049_sse2_packed_cvt});
    out.push_back({50, "sse3_horiz_dup",         "SSE/SSE2 SIMD", "sse3",   "SSE3 HADD/HSUB/ADDSUB PS/PD and MOVSLDUP/SHDUP/DDUP", task_050_sse3_horiz_dup});
    out.push_back({51, "ssse3_pshufb_palignr",   "SSSE3/SSE4",    "ssse3",  "SSSE3 PSHUFB (MSB zeroing) & PALIGNR (imm8 >= 16/32)", task_051_ssse3_pshufb_palignr});
    out.push_back({52, "ssse3_hadd_hsub",        "SSSE3/SSE4",    "ssse3",  "SSSE3 PHADDW/D, PHADDSW, PHSUBW/D, PHSUBSW saturation", task_052_ssse3_hadd_hsub});
    out.push_back({53, "ssse3_maddubsw_mulhrsw", "SSSE3/SSE4",    "ssse3",  "SSSE3 PMADDUBSW & PMULHRSW fixed-point multiply-round", task_053_ssse3_maddubsw_mulhrsw});
    out.push_back({54, "ssse3_sign_abs",         "SSSE3/SSE4",    "ssse3",  "SSSE3 PSIGNB/W/D & PABSB/W/D including INT_MIN edge cases", task_054_ssse3_sign_abs});
    out.push_back({55, "sse41_blend_ptest",      "SSSE3/SSE4",    "sse4.1", "SSE4.1 PBLENDW/VB, BLENDPS/PD/VPS/VPD & PTEST ZF/CF", task_055_sse41_blend_ptest});
    out.push_back({56, "sse41_minmax_mul",       "SSSE3/SSE4",    "sse4.1", "SSE4.1 integer min/max, PMULDQ, PMULLD, PCMPEQQ, PACKUSDW", task_056_sse41_minmax_mul});
    out.push_back({57, "sse41_ext_ins",          "SSSE3/SSE4",    "sse4.1", "SSE4.1 PMOVSX/ZX, PINSR/PEXTR, INSERTPS/EXTRACTPS", task_057_sse41_ext_ins});
    out.push_back({58, "sse41_dp_mpsad_minpos",  "SSSE3/SSE4",    "sse4.1", "SSE4.1 DPPS/DPPD, MPSADBW, PHMINPOSUW, ROUNDPS/PD", task_058_sse41_dp_mpsad_minpos});
    out.push_back({59, "sse42_pcmpistr",         "SSSE3/SSE4",    "sse4.2", "SSE4.2 PCMPGTQ & PCMPISTRI/PCMPISTRM implicit-length strings", task_059_sse42_pcmpistr});
    out.push_back({60, "sse42_pcmpestr",         "SSSE3/SSE4",    "sse4.2", "SSE4.2 PCMPESTRI/PCMPESTRM explicit-length & negative-length clamps", task_060_sse42_pcmpestr});
}

} // namespace x86fid
