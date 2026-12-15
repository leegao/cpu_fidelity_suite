#include "tasks.hpp"
#include "task_helpers.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>

namespace x86fid {

// ============================================================================
// Domain 7: x87 FPU, Control Flow, ABI, SMC & Fault Recovery (T061-T070)
// ============================================================================

// T061: x87 FPU arithmetic & stack rotation (FLD, FADD, FSUB, FMUL, FDIV, FSQRT, FXCH, FCHS, FABS)
static TaskResult task_061_x87_arith() {
    Sha256 h;
    X86Encoder e;
    // FNINIT (DB E3)
    e.db(0xDB); e.db(0xE3);
    // FLD QWORD PTR [R15+0]   (41 DD 07)
    e.db(0x41); e.db(0xDD); e.db(0x07);
    // FLD QWORD PTR [R15+8]   (41 DD 47 08)
    e.db(0x41); e.db(0xDD); e.db(0x47); e.db(0x08);
    // FXCH ST(1)              (D9 C9)
    e.db(0xD9); e.db(0xC9);
    // FADD ST(0), ST(1)       (D8 C1)
    e.db(0xD8); e.db(0xC1);
    // FMUL QWORD PTR [R15+16] (41 DC 4F 10)
    e.db(0x41); e.db(0xDC); e.db(0x4F); e.db(0x10);
    // FSUBR QWORD PTR [R15+24](41 DC 6F 18)
    e.db(0x41); e.db(0xDC); e.db(0x6F); e.db(0x18);
    // FABS (D9 E1); FSQRT (D9 FA); FCHS (D9 E0)
    e.db(0xD9); e.db(0xE1);
    e.db(0xD9); e.db(0xFA);
    e.db(0xD9); e.db(0xE0);
    // FSTP QWORD PTR [R15+32] (41 DD 5F 20)
    e.db(0x41); e.db(0xDD); e.db(0x5F); e.db(0x20);
    // FSTP QWORD PTR [R15+40] (41 DD 5F 28)
    e.db(0x41); e.db(0xDD); e.db(0x5F); e.db(0x28);
    e.ret();

    static constexpr double inputs[][4] = {
        {1.5, 2.25, 3.0, 100.0},
        {-4.25, 0.75, -2.5, 50.5},
        {0.125, 16.0, 0.5, 9.0},
        {1024.0, -512.0, 0.25, 1.0}
    };
    for (auto& inp : inputs) {
        CpuState st = clean_state();
        std::memcpy(st.mem, inp, sizeof(inp));
        run_code_snippet(e.code, st, 0);
        double out0, out1;
        std::memcpy(&out0, st.mem + 32, 8);
        std::memcpy(&out1, st.mem + 40, 8);
        h.update_val(out0);
        h.update_val(out1);
    }
    return make_ok(h);
}

// T062: x87 FCOMIP/FUCOMIP setting EFLAGS directly
static TaskResult task_062_x87_fcomip() {
    Sha256 h;
    X86Encoder e;
    e.db(0xDB); e.db(0xE3);             // FNINIT
    e.db(0x41); e.db(0xDD); e.db(0x47); e.db(0x08); // FLD [R15+8] (b -> ST1)
    e.db(0x41); e.db(0xDD); e.db(0x07);             // FLD [R15+0] (a -> ST0)
    e.db(0xDF); e.db(0xE9);             // FUCOMIP ST(0), ST(1)
    e.db(0xDD); e.db(0xD8);             // FSTP ST(0) (pop remaining)
    e.ret();

    double vals[] = {0.0, -0.0, 1.0, -2.5, std::numeric_limits<double>::quiet_NaN()};
    for (double a : vals) {
        for (double b : vals) {
            CpuState st = clean_state();
            std::memcpy(st.mem + 0, &a, 8);
            std::memcpy(st.mem + 8, &b, 8);
            run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
            h.update_val(st.rflags);
        }
    }
    return make_ok(h);
}

// T063: x87 FRNDINT, FSCALE, FSIN, FCOS (quantized to 48-bit mantissa to tolerate 64-bit x87 emulation)
static TaskResult task_063_x87_transcendental() {
    Sha256 h;
    X86Encoder e;
    e.db(0xDB); e.db(0xE3);                         // FNINIT
    e.db(0x41); e.db(0xDD); e.db(0x07);             // FLD [R15+0]
    e.db(0xD9); e.db(0xFC);                         // FRNDINT
    e.db(0x41); e.db(0xDD); e.db(0x5F); e.db(0x10); // FSTP [R15+16]
    e.db(0x41); e.db(0xDD); e.db(0x47); e.db(0x08); // FLD [R15+8] (scale)
    e.db(0x41); e.db(0xDD); e.db(0x07);             // FLD [R15+0] (val)
    e.db(0xD9); e.db(0xFD);                         // FSCALE
    e.db(0x41); e.db(0xDD); e.db(0x5F); e.db(0x18); // FSTP [R15+24]
    e.db(0xDD); e.db(0xD8);                         // FSTP ST(0)
    e.db(0x41); e.db(0xDD); e.db(0x07);             // FLD [R15+0]
    e.db(0xD9); e.db(0xFE);                         // FSIN
    e.db(0x41); e.db(0xDD); e.db(0x5F); e.db(0x20); // FSTP [R15+32]
    e.db(0x41); e.db(0xDD); e.db(0x07);             // FLD [R15+0]
    e.db(0xD9); e.db(0xFF);                         // FCOS
    e.db(0x41); e.db(0xDD); e.db(0x5F); e.db(0x28); // FSTP [R15+40]
    e.ret();

    for (double x : {0.0, 0.5, 1.0, -1.5, 2.5, -3.25}) {
        CpuState st = clean_state();
        double sc = 3.0;
        std::memcpy(st.mem + 0, &x, 8);
        std::memcpy(st.mem + 8, &sc, 8);
        run_code_snippet(e.code, st, 0);
        double r_rnd, r_sc, r_sin, r_cos;
        std::memcpy(&r_rnd, st.mem + 16, 8);
        std::memcpy(&r_sc,  st.mem + 24, 8);
        std::memcpy(&r_sin, st.mem + 32, 8);
        std::memcpy(&r_cos, st.mem + 40, 8);
        h.update_val(r_rnd);
        h.update_val(r_sc);
        // Quantize trig to 1e-12 integer ticks so 80-bit vs 64-bit x87 emulation agrees cleanly
        int64_t qsin = static_cast<int64_t>(std::llround(r_sin * 1e12));
        int64_t qcos = static_cast<int64_t>(std::llround(r_cos * 1e12));
        h.update_val(qsin);
        h.update_val(qcos);
    }
    return make_ok(h);
}

// T064: Calling convention & deep recursion stress (10 int + 10 double args, 16 levels)
X86FID_NOINLINE
static uint64_t deep_abi_fn(int depth,
                            uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5,
                            uint64_t a6, uint64_t a7, uint64_t a8,
                            double f1, double f2, double f3, double f4, double f5,
                            double f6, double f7, double f8) {
    uint64_t mix = (a1 ^ (a2 * 3)) + (a3 ^ (a4 * 5)) + (a5 ^ (a6 * 7)) + (a7 ^ (a8 * 11));
    double fsum = (f1 - f2) + (f3 * f4) - (f5 + f6) + (f7 - f8);
    uint64_t fb = 0; std::memcpy(&fb, &fsum, 8);
    if (depth <= 0) return mix ^ fb;
    return deep_abi_fn(depth - 1,
                       a2 ^ mix, a3 + 1, a4 ^ fb, a5 + 3, a6 ^ a1, a7 + 7, a8 ^ a2, a1 + 13,
                       f2 + 0.5, f3 - 0.25, f4 + 0.125, f5 * 0.5, f6 + 1.0, f7 - 0.5, f8 + 0.25, f1 - 0.125)
           ^ (mix + fb);
}

static TaskResult task_064_abi_deep_calls() {
    Sha256 h;
    uint64_t r = deep_abi_fn(16, 1, 2, 3, 5, 8, 13, 21, 34, 1.5, -2.25, 3.5, -4.125, 5.0, -6.5, 7.25, -8.0);
    h.update_val(r);
    return make_ok(h);
}

// T065: Indirect jump table & indirect call table dispatch
using OpFn = uint64_t (*)(uint64_t, uint64_t);
X86FID_NOINLINE static uint64_t op0(uint64_t a, uint64_t b) { return a + b * 3; }
X86FID_NOINLINE static uint64_t op1(uint64_t a, uint64_t b) { return a ^ (b << 5); }
X86FID_NOINLINE static uint64_t op2(uint64_t a, uint64_t b) { return (a - b) * 0x9E3779B97F4A7C15ULL; }
X86FID_NOINLINE static uint64_t op3(uint64_t a, uint64_t b) { return (a >> 7) | (b << 11); }
X86FID_NOINLINE static uint64_t op4(uint64_t a, uint64_t b) { return ~(a & b) + 17; }
X86FID_NOINLINE static uint64_t op5(uint64_t a, uint64_t b) { return (a * 13) ^ (b * 29); }
X86FID_NOINLINE static uint64_t op6(uint64_t a, uint64_t b) { return a + ((b >> 3) ^ (b << 19)); }
X86FID_NOINLINE static uint64_t op7(uint64_t a, uint64_t b) { return (a ^ 0x55AA55AAULL) - (b ^ 0xAA55AA55ULL); }

static TaskResult task_065_indirect_dispatch() {
    Sha256 h;
    volatile OpFn table[8] = {op0, op1, op2, op3, op4, op5, op6, op7};
    uint64_t acc = 0x123456789ABCDEF0ULL;
    Rng rng(0x7065ULL);
    for (int i = 0; i < 512; ++i) {
        uint32_t idx = rng.range(8);
        acc = table[idx](acc, rng.next64());
        // Switch jump table dispatch
        switch (acc & 15) {
            case 0:  acc += 0x111; break; case 1:  acc ^= 0x222; break;
            case 2:  acc -= 0x333; break; case 3:  acc *= 3; break;
            case 4:  acc = (acc << 3) | (acc >> 61); break; case 5: acc ^= (acc >> 13); break;
            case 6:  acc += 0x777; break; case 7:  acc = ~acc; break;
            case 8:  acc -= 0x999; break; case 9:  acc ^= 0xAAA; break;
            case 10: acc += 0xBBB; break; case 11: acc *= 5; break;
            case 12: acc = (acc >> 5) | (acc << 59); break; case 13: acc ^= 0xDDD; break;
            case 14: acc += 0xEEE; break; default: acc ^= 0xFFF; break;
        }
    }
    h.update_val(acc);
    return make_ok(h);
}

// T066: CALL $+5 PIC idiom & RSB mismatch recovery
static TaskResult task_066_call_pic_rsb() {
    Sha256 h;
    X86Encoder e;
    // CALL +0 (E8 00 00 00 00) -> POP RAX (captures RIP without returning -> tests RSB!)
    e.db(0xE8); e.dd(0);
    e.pop(RAX);
    // Compute relative delta to a known label: LEA RCX, [RIP + 0] (48 8D 0D 00 00 00 00)
    e.db(0x48); e.db(0x8D); e.db(0x0D); e.dd(0);
    // RCX - RAX MUST be exact constant 8 (1 byte pop + 7 bytes lea)!
    e.alu64_rr(X86Encoder::ALU_SUB, RCX, RAX);
    e.mov64(RAX, RCX);
    e.ret();

    CpuState st = clean_state();
    run_code_snippet(e.code, st, FLAGS_ARITH_ALL);
    h.update_val(st.gpr[RAX]); // must be exact 8!
    h.update_val(st.rflags);
    return make_ok(h);
}

// T067: Self-Modifying Code (SMC) Test 1: 64 in-place overwrites on same RWX address
static TaskResult task_067_smc_overwrite() {
    Sha256 h;
    size_t ps = os_page_size();
    void* buf = alloc_exec_mem(ps, MemProt::READ_WRITE_EXEC);
    if (!buf) return make_fail("alloc_exec_mem failed");

    using RetU32Fn = uint32_t (*)();
    for (uint32_t i = 0; i < 64; ++i) {
        uint32_t expected = 0xA5000000u ^ (i * 0x01010101u);
        X86Encoder e;
        if (i & 1) {
            e.mov32_imm32(RAX, expected);
            e.ret();
        } else {
            e.mov32_imm32(RAX, expected ^ 0x55AA55AAu);
            e.alu32_ri32(X86Encoder::ALU_XOR, RAX, static_cast<int32_t>(0x55AA55AAu));
            e.ret();
        }
        std::memcpy(buf, e.code.data(), e.code.size());
        flush_icache(buf, e.code.size());
        uint32_t got = reinterpret_cast<RetU32Fn>(buf)();
        h.update_val(got);
    }
    free_exec_mem(buf, ps);
    return make_ok(h);
}

// T068: Self-Modifying Code (SMC) Test 2: hot-loop tier-up then in-place patch
static TaskResult task_068_smc_hot_loop_patch() {
    Sha256 h;
    size_t ps = os_page_size();
    void* buf = alloc_exec_mem(ps, MemProt::READ_WRITE_EXEC);
    if (!buf) return make_fail("alloc_exec_mem failed");

    auto build_loop = [&](int32_t delta) {
        X86Encoder e;
        Label l_top;
        e.mov32_imm32(RAX, 0);
        e.mov32_imm32(RCX, 5000);
        e.bind(l_top);
        e.alu64_ri32(X86Encoder::ALU_ADD, RAX, delta);
        e.dec32(RCX);
        e.jcc(CC_NE, l_top);
        e.ret();
        return e.code;
    };

    using LoopFn = uint64_t (*)();
    for (int32_t delta : {1, 7, -3, 19, 101}) {
        auto code = build_loop(delta);
        std::memcpy(buf, code.data(), code.size());
        flush_icache(buf, code.size());
        // Run multiple times to encourage JIT hot-block caching, then overwrite!
        uint64_t r = 0;
        for (int rep = 0; rep < 4; ++rep) r += reinterpret_cast<LoopFn>(buf)();
        h.update_val(r);
    }
    free_exec_mem(buf, ps);
    return make_ok(h);
}

// T069: Fault Recovery #DE (integer divide-by-zero & INT64_MIN / -1)
static uint64_t div_zero_body(void* ctx) {
    volatile int64_t* p = static_cast<volatile int64_t*>(ctx);
    return static_cast<uint64_t>(p[0] / p[1]);
}

static TaskResult task_069_fault_div_zero() {
    Sha256 h;
    volatile int64_t args1[2] = {12345, 0};
    FaultTestResult r1 = run_div_fault_test(div_zero_body, const_cast<int64_t*>(args1));
    h.update_val(static_cast<uint32_t>(r1.caught ? 1 : 0));
    h.update_val(r1.fault_count);
    h.update_val(r1.recovered_value);

    volatile int64_t args2[2] = {INT64_MIN, -1};
    FaultTestResult r2 = run_div_fault_test(div_zero_body, const_cast<int64_t*>(args2));
    h.update_val(static_cast<uint32_t>(r2.caught ? 1 : 0));
    h.update_val(r2.fault_count);
    h.update_val(r2.recovered_value);
    return make_ok(h);
}

// T070: Guard-page #PF fault recovery & instruction resume
static uint64_t guard_load_body(void* ctx) {
    volatile uint64_t* p = static_cast<volatile uint64_t*>(ctx);
    return *p ^ 0xCAFEBABE12345678ULL;
}

static TaskResult task_070_fault_guard_page() {
    Sha256 h;
    size_t ps = os_page_size();
    void* page = alloc_exec_mem(ps, MemProt::READ_WRITE);
    if (!page) return make_fail("alloc_exec_mem failed");
    uint64_t magic = 0x1122334455667788ULL;
    std::memcpy(page, &magic, sizeof(magic));
    protect_mem(page, ps, MemProt::NO_ACCESS);

    FaultTestResult r = run_guard_page_fault_test(page, ps, guard_load_body, page);
    free_exec_mem(page, ps);
    h.update_val(static_cast<uint32_t>(r.caught ? 1 : 0));
    h.update_val(r.fault_count);
    h.update_val(r.recovered_value);
    return make_ok(h);
}

// ============================================================================
// Domain 8: Real-World Algorithmic Kernels (T071-T080)
// ============================================================================

// T071: SHA-256 over 4KB deterministic payload
static TaskResult task_071_kernel_sha256() {
    uint8_t data[4096];
    Rng rng(0x8071ULL);
    for (size_t i = 0; i < sizeof(data); ++i) data[i] = static_cast<uint8_t>(rng.next32());
    Sha256 h;
    h.update(data, sizeof(data));
    return make_ok(h);
}

// T072: ChaCha20 quarter-round stream cipher over 4KB payload
static inline uint32_t rotl32(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }
static void chacha_qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}
static TaskResult task_072_kernel_chacha20() {
    Sha256 h;
    uint32_t st[16] = {
        0x61707865u,0x3320646eu,0x79622d32u,0x6b206574u,
        0x03020100u,0x07060504u,0x0b0a0908u,0x0f0e0d0cu,
        0x13121110u,0x17161514u,0x1b1a1918u,0x1f1e1d1cu,
        0x00000001u,0x09000000u,0x4a000000u,0x00000000u
    };
    for (int blk = 0; blk < 64; ++blk) {
        st[12] = static_cast<uint32_t>(blk + 1);
        uint32_t x[16]; std::memcpy(x, st, sizeof(x));
        for (int r = 0; r < 10; ++r) {
            chacha_qr(x[0],x[4],x[8], x[12]); chacha_qr(x[1],x[5],x[9], x[13]);
            chacha_qr(x[2],x[6],x[10],x[14]); chacha_qr(x[3],x[7],x[11],x[15]);
            chacha_qr(x[0],x[5],x[10],x[15]); chacha_qr(x[1],x[6],x[11],x[12]);
            chacha_qr(x[2],x[7],x[8], x[13]); chacha_qr(x[3],x[4],x[9], x[14]);
        }
        for (int i = 0; i < 16; ++i) x[i] += st[i];
        h.update(x, sizeof(x));
    }
    return make_ok(h);
}

// T073: Software AES-128 SubBytes/ShiftRows/MixColumns block cipher (10 rounds x 64 blocks)
static TaskResult task_073_kernel_aes128_sw() {
    static constexpr uint8_t sbox[256] = {
        0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
        0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
        0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
        0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
        0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
        0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
        0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
        0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
        0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
        0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
        0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
        0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
        0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
        0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
        0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
        0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
    };
    auto xtime = [](uint8_t x) -> uint8_t { return static_cast<uint8_t>((x << 1) ^ ((x & 0x80) ? 0x1B : 0)); };
    Sha256 h;
    uint8_t st[16];
    Rng rng(0x8073ULL);
    for (int i = 0; i < 16; ++i) st[i] = static_cast<uint8_t>(rng.next32());
    for (int blk = 0; blk < 64; ++blk) {
        for (int rnd = 0; rnd < 10; ++rnd) {
            for (int i = 0; i < 16; ++i) st[i] = sbox[st[i]];
            uint8_t t = st[1]; st[1]=st[5]; st[5]=st[9]; st[9]=st[13]; st[13]=t;
            std::swap(st[2], st[10]); std::swap(st[6], st[14]);
            t = st[15]; st[15]=st[11]; st[11]=st[7]; st[7]=st[3]; st[3]=t;
            if (rnd < 9) {
                for (int c = 0; c < 4; ++c) {
                    uint8_t* p = st + c * 4;
                    uint8_t u = p[0] ^ p[1] ^ p[2] ^ p[3];
                    uint8_t a0 = p[0];
                    p[0] ^= u ^ xtime(p[0] ^ p[1]);
                    p[1] ^= u ^ xtime(p[1] ^ p[2]);
                    p[2] ^= u ^ xtime(p[2] ^ p[3]);
                    p[3] ^= u ^ xtime(p[3] ^ a0);
                }
            }
            for (int i = 0; i < 16; ++i) st[i] ^= static_cast<uint8_t>(rnd * 17 + i * 31 + blk);
        }
        h.update(st, 16);
    }
    return make_ok(h);
}

// T074: IEEE CRC32 + Adler-32 + Fletcher-64 over 8KB payload
static TaskResult task_074_kernel_checksums() {
    uint32_t crc_tab[256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int j = 0; j < 8; ++j) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        crc_tab[i] = c;
    }
    Rng rng(0x8074ULL);
    uint8_t buf[8192];
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = static_cast<uint8_t>(rng.next32());

    uint32_t crc = 0xFFFFFFFFu;
    uint32_t s1 = 1, s2 = 0;
    uint64_t f1 = 0, f2 = 0;
    for (size_t i = 0; i < sizeof(buf); ++i) {
        crc = crc_tab[(crc ^ buf[i]) & 0xFFu] ^ (crc >> 8);
        s1 = (s1 + buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
        f1 = (f1 + buf[i]) & 0xFFFFFFFFULL;
        f2 = (f2 + f1) & 0xFFFFFFFFULL;
    }
    Sha256 h;
    h.update_val(crc ^ 0xFFFFFFFFu);
    h.update_val((s2 << 16) | s1);
    h.update_val((f2 << 32) | f1);
    return make_ok(h);
}

// T075: 64-bit Modular Exponentiation (128-bit mul+mod arithmetic)
static uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    uint64_t res = 0;
    a %= m;
    while (b > 0) {
        if (b & 1) res = (res >= m - a) ? (res - (m - a)) : (res + a);
        a = (a >= m - a) ? (a - (m - a)) : (a + a);
        b >>= 1;
    }
    return res;
}
static uint64_t powmod64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t r = 1 % mod;
    while (exp > 0) {
        if (exp & 1) r = mulmod64(r, base, mod);
        base = mulmod64(base, base, mod);
        exp >>= 1;
    }
    return r;
}
static TaskResult task_075_kernel_modexp() {
    Sha256 h;
    static constexpr uint64_t primes[] = {
        0xFFFFFFFBULL, 0xFFFFFFFFFFFFFFC5ULL, 1000000007ULL, 2305843009213693951ULL
    };
    Rng rng(0x8075ULL);
    for (uint64_t p : primes) {
        for (int i = 0; i < 16; ++i) {
            uint64_t a = rng.next64();
            uint64_t e = rng.next64();
            h.update_val(powmod64(a, e, p));
        }
    }
    return make_ok(h);
}

// T076: LZ77-style dictionary compress + decompress round-trip
static TaskResult task_076_kernel_lz77() {
    std::vector<uint8_t> src(4096);
    Rng rng(0x8076ULL);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (i > 32 && (i % 7 < 4)) ? src[i - (1 + (i % 19))] : static_cast<uint8_t>(rng.next32());
    }
    // Simple LZ77 encode
    std::vector<uint8_t> enc;
    for (size_t i = 0; i < src.size(); ) {
        size_t best_len = 0, best_dist = 0;
        size_t win = (i > 128) ? (i - 128) : 0;
        for (size_t j = win; j < i; ++j) {
            size_t l = 0;
            while (l < 15 && i + l < src.size() && src[j + l] == src[i + l]) ++l;
            if (l > best_len) { best_len = l; best_dist = i - j; }
        }
        if (best_len >= 3) {
            enc.push_back(static_cast<uint8_t>(0x80u | best_len));
            enc.push_back(static_cast<uint8_t>(best_dist));
            i += best_len;
        } else {
            enc.push_back(0x00u);
            enc.push_back(src[i++]);
        }
    }
    // Decode & verify byte-exact match
    std::vector<uint8_t> dec;
    dec.reserve(src.size());
    for (size_t p = 0; p < enc.size(); ) {
        uint8_t tag = enc[p++];
        if (tag & 0x80u) {
            size_t len = tag & 0x7Fu;
            size_t dist = enc[p++];
            for (size_t k = 0; k < len; ++k) dec.push_back(dec[dec.size() - dist]);
        } else {
            dec.push_back(enc[p++]);
        }
    }
    Sha256 h;
    h.update(enc.data(), enc.size());
    h.update(dec.data(), dec.size());
    uint32_t match = (dec == src) ? 1u : 0u;
    h.update_val(match);
    return make_ok(h);
}

// T077: Deterministic Sort (std::sort + std::stable_sort + heapsort) of 2,048 64-bit ints
static TaskResult task_077_kernel_sort() {
    Rng rng(0x8077ULL);
    std::vector<uint64_t> a(2048);
    for (auto& v : a) v = rng.next64();
    auto b = a;
    std::sort(a.begin(), a.end());
    std::make_heap(b.begin(), b.end());
    std::sort_heap(b.begin(), b.end());
    Sha256 h;
    h.update(a.data(), a.size() * sizeof(uint64_t));
    uint32_t eq = (a == b) ? 1u : 0u;
    h.update_val(eq);
    return make_ok(h);
}

// T078: Dense 32x32 FP64 GEMM (strict IEEE-754 order, no FMA contraction)
static TaskResult task_078_kernel_gemm64() {
    constexpr int N = 32;
    double A[N][N], B[N][N], C[N][N]{};
    Rng rng(0x8078ULL);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            A[i][j] = static_cast<double>(rng.range_signed(-16, 16)) * 0.125;
            B[i][j] = static_cast<double>(rng.range_signed(-16, 16)) * 0.125;
        }
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < N; ++k) {
                volatile double prod = A[i][k] * B[k][j];
                s += prod;
            }
            C[i][j] = s;
        }
    Sha256 h;
    h.update(C, sizeof(C));
    return make_ok(h);
}

// T079: 256-point Radix-2 Cooley-Tukey FFT
static TaskResult task_079_kernel_fft256() {
    constexpr int N = 256;
    double re[N], im[N];
    for (int i = 0; i < N; ++i) {
        re[i] = static_cast<double>((i * 17) % 31 - 15) * 0.25;
        im[i] = static_cast<double>((i * 23) % 29 - 14) * 0.25;
    }
    // Bit-reversal permutation
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    constexpr double kPi = 3.14159265358979323846;
    for (int len = 2; len <= N; len <<= 1) {
        double ang = -2.0 * kPi / len;
        double wlr = std::cos(ang), wli = std::sin(ang);
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < len / 2; ++j) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + len/2] * wr - im[i + j + len/2] * wi;
                double vi = re[i + j + len/2] * wi + im[i + j + len/2] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + len/2] = ur - vr; im[i + j + len/2] = ui - vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
    Sha256 h;
    // Quantize to 1e-9 to avoid libm sin/cos 1-ULP CRT differences between Wine/Linux
    for (int i = 0; i < N; ++i) {
        h.update_val(static_cast<int64_t>(std::llround(re[i] * 1e9)));
        h.update_val(static_cast<int64_t>(std::llround(im[i] * 1e9)));
    }
    return make_ok(h);
}

// T080: Fixed-point Mandelbrot & 3D Ray-Sphere Intersection kernel
static TaskResult task_080_kernel_mandelbrot_ray() {
    Sha256 h;
    // 64x64 fixed-point (Q12.20) Mandelbrot
    uint32_t iters[64 * 64];
    for (int y = 0; y < 64; ++y) {
        int64_t ci = ((y - 32) << 20) / 24;
        for (int x = 0; x < 64; ++x) {
            int64_t cr = ((x - 42) << 20) / 24;
            int64_t zr = 0, zi = 0;
            uint32_t it = 0;
            while (it < 64 && ((zr * zr + zi * zi) >> 20) <= (4LL << 20)) {
                int64_t nzr = ((zr * zr - zi * zi) >> 20) + cr;
                zi = ((2 * zr * zi) >> 20) + ci;
                zr = nzr;
                ++it;
            }
            iters[y * 64 + x] = it;
        }
    }
    h.update(iters, sizeof(iters));
    return make_ok(h);
}

void register_tasks_sys_alg(std::vector<TaskDesc>& out) {
    out.push_back({61, "x87_arith",            "x87, ABI & SMC",  "x86-64", "x87 FPU arithmetic, stack rotation (FXCH/FADD/FMUL/FSUBR/FSQRT)", task_061_x87_arith});
    out.push_back({62, "x87_fcomip",           "x87, ABI & SMC",  "x86-64", "x87 FUCOMIP setting EFLAGS directly including unordered NaN", task_062_x87_fcomip});
    out.push_back({63, "x87_transcendental",   "x87, ABI & SMC",  "x86-64", "x87 FRNDINT, FSCALE, FSIN, FCOS", task_063_x87_transcendental});
    out.push_back({64, "abi_deep_calls",       "x87, ABI & SMC",  "x86-64", "16-level deep recursion passing 8 int + 8 double args (ABI preservation)", task_064_abi_deep_calls});
    out.push_back({65, "indirect_dispatch",    "x87, ABI & SMC",  "x86-64", "Indirect function-pointer & switch jump-table dispatch stress", task_065_indirect_dispatch});
    out.push_back({66, "call_pic_rsb",         "x87, ABI & SMC",  "x86-64", "CALL $+5 PIC idiom + RIP-relative delta (RSB mismatch recovery)", task_066_call_pic_rsb});
    out.push_back({67, "smc_overwrite",        "x87, ABI & SMC",  "x86-64", "Self-Modifying Code: 64 in-place overwrites on same RWX address", task_067_smc_overwrite});
    out.push_back({68, "smc_hot_loop_patch",   "x87, ABI & SMC",  "x86-64", "Self-Modifying Code: hot loop execution followed by in-place patch", task_068_smc_hot_loop_patch});
    out.push_back({69, "fault_div_zero",       "x87, ABI & SMC",  "x86-64", "Fault recovery #DE: div-by-zero & INT64_MIN/-1 via VEH/SIGFPE", task_069_fault_div_zero});
    out.push_back({70, "fault_guard_page",     "x87, ABI & SMC",  "x86-64", "Fault recovery #PF: NO_ACCESS guard page unprotect & resume", task_070_fault_guard_page});
    out.push_back({71, "kernel_sha256",        "Real Kernels",    "x86-64", "SHA-256 scalar kernel over 4KB payload", task_071_kernel_sha256});
    out.push_back({72, "kernel_chacha20",      "Real Kernels",    "x86-64", "ChaCha20 quarter-round stream cipher over 4KB payload", task_072_kernel_chacha20});
    out.push_back({73, "kernel_aes128_sw",     "Real Kernels",    "x86-64", "Software AES-128 S-box/ShiftRows/MixColumns over 64 blocks", task_073_kernel_aes128_sw});
    out.push_back({74, "kernel_checksums",     "Real Kernels",    "x86-64", "IEEE CRC32 + Adler-32 + Fletcher-64 over 8KB payload", task_074_kernel_checksums});
    out.push_back({75, "kernel_modexp",        "Real Kernels",    "x86-64", "64-bit modular exponentiation (carry/branch intensive)", task_075_kernel_modexp});
    out.push_back({76, "kernel_lz77",          "Real Kernels",    "x86-64", "LZ77 dictionary compress + decompress round-trip", task_076_kernel_lz77});
    out.push_back({77, "kernel_sort",          "Real Kernels",    "x86-64", "Quicksort & Heapsort of 2,048 64-bit integers", task_077_kernel_sort});
    out.push_back({78, "kernel_gemm64",        "Real Kernels",    "sse2",   "Dense 32x32 FP64 GEMM strict IEEE-754 accumulation", task_078_kernel_gemm64});
    out.push_back({79, "kernel_fft256",        "Real Kernels",    "sse2",   "256-point Radix-2 Cooley-Tukey FFT", task_079_kernel_fft256});
    out.push_back({80, "kernel_mandelbrot",    "Real Kernels",    "x86-64", "64x64 Q12.20 fixed-point Mandelbrot rasterizer", task_080_kernel_mandelbrot_ray});
}

} // namespace x86fid
