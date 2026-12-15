#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
#include <array>
#include <limits>

namespace x86fid {

// ============================================================================
// Deterministic PRNG: SplitMix64 + Xoshiro256**
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

struct Rng {
    uint64_t s[4];

    explicit Rng(uint64_t seed) {
        SplitMix64 sm(seed);
        s[0] = sm.next();
        s[1] = sm.next();
        s[2] = sm.next();
        s[3] = sm.next();
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    uint32_t next32() { return static_cast<uint32_t>(next64()); }
    uint32_t range(uint32_t bound) { return bound ? static_cast<uint32_t>(next64() % bound) : 0; }
    int32_t range_signed(int32_t lo, int32_t hi) {
        return lo + static_cast<int32_t>(range(static_cast<uint32_t>(hi - lo + 1)));
    }
};

// ============================================================================
// Pure C++ SHA-256 (zero external dependencies)
// ============================================================================
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_len_ += len;
        while (len > 0) {
            size_t take = 64 - buf_len_;
            if (take > len) take = len;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    template <typename T>
    void update_val(const T& v) {
        update(&v, sizeof(T));
    }

    std::array<uint8_t, 32> final() {
        uint64_t bits = total_len_ * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>(bits >> (56 - i * 8));
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>(h_[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(h_[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(h_[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(h_[i]);
        }
        return out;
    }

    uint64_t final_u64() {
        auto d = final();
        uint64_t r = 0;
        for (int i = 0; i < 8; ++i) r = (r << 8) | d[i];
        return r;
    }

    static std::string to_hex(const std::array<uint8_t, 32>& d, size_t bytes = 32) {
        static const char* kHex = "0123456789abcdef";
        std::string s;
        s.reserve(bytes * 2);
        for (size_t i = 0; i < bytes; ++i) {
            s.push_back(kHex[d[i] >> 4]);
            s.push_back(kHex[d[i] & 0xF]);
        }
        return s;
    }

    static std::string hash_hex(const void* data, size_t len, size_t out_bytes = 8) {
        Sha256 h;
        h.update(data, len);
        return to_hex(h.final(), out_bytes);
    }

private:
    static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i*4]) << 24) | (uint32_t(block[i*4+1]) << 16) |
                   (uint32_t(block[i*4+2]) << 8) | uint32_t(block[i*4+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h_[0], b=h_[1], c=h_[2], d=h_[3], e=h_[4], f=h_[5], g=h_[6], h=h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0]+=a; h_[1]+=b; h_[2]+=c; h_[3]+=d;
        h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=h;
    }

    uint32_t h_[8]{};
    uint8_t buf_[64]{};
    uint64_t total_len_ = 0;
    size_t buf_len_ = 0;
};

// ============================================================================
// Architectural RFLAGS Bit Masks
// ============================================================================
constexpr uint64_t FLAG_CF = (1ULL << 0);
constexpr uint64_t FLAG_PF = (1ULL << 2);
constexpr uint64_t FLAG_AF = (1ULL << 4);
constexpr uint64_t FLAG_ZF = (1ULL << 6);
constexpr uint64_t FLAG_SF = (1ULL << 7);
constexpr uint64_t FLAG_DF = (1ULL << 10);
constexpr uint64_t FLAG_OF = (1ULL << 11);
constexpr uint64_t FLAGS_ARITH_ALL = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;
constexpr uint64_t FLAGS_NO_CF     = FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;
constexpr uint64_t FLAGS_LOGIC     = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF; // AF undefined on AND/OR/XOR/TEST

// ============================================================================
// Runtime CPUID Feature Flags
// ============================================================================
struct CpuFeatures {
    bool sse = false;
    bool sse2 = false;
    bool sse3 = false;
    bool ssse3 = false;
    bool sse41 = false;
    bool sse42 = false;
    bool popcnt = false;
    bool cx16 = false;
    bool movbe = false;
    bool pclmulqdq = false;
    bool aes = false;
    bool avx = false;
    bool f16c = false;
    bool fma = false;
    bool avx2 = false;
    bool bmi1 = false;
    bool bmi2 = false;
    bool adx = false;
    bool lzcnt = false;
    bool sha = false;
    char vendor[16]{};
    char brand[64]{};
};

const CpuFeatures& get_cpu_features();
void disable_cpu_features_csv(const std::string& csv);
std::string format_cpu_features(const CpuFeatures& f);

// ============================================================================
// Standardized Architectural State for JIT / Basic-Block Execution
// ============================================================================
struct alignas(64) CpuState {
    uint64_t gpr[16];                // offset 0x000 (128 bytes): RAX..R15
    uint64_t rflags;                 // offset 0x080 (8 bytes)
    uint32_t mxcsr;                  // offset 0x088 (4 bytes)
    uint32_t _pad0;                  // offset 0x08C (4 bytes)
    alignas(16) uint8_t xmm[16][16]; // offset 0x090 (256 bytes): XMM0..XMM15
    alignas(64) uint8_t mem[256];    // offset 0x190 -> aligned to 0x1C0 (256 bytes)
};

static_assert(offsetof(CpuState, gpr) == 0x000, "CpuState::gpr offset");
static_assert(offsetof(CpuState, rflags) == 0x080, "CpuState::rflags offset");
static_assert(offsetof(CpuState, mxcsr) == 0x088, "CpuState::mxcsr offset");
static_assert(offsetof(CpuState, xmm) == 0x090, "CpuState::xmm offset");
static_assert(offsetof(CpuState, mem) == 0x1C0, "CpuState::mem offset");

// ============================================================================
// Task Result
// ============================================================================
enum class Status {
    OK,
    SKIP,
    FAIL
};

struct TaskResult {
    Status status = Status::OK;
    std::array<uint8_t, 32> digest{};
    std::string detail; // reason on SKIP/FAIL, or optional verbose info
};

inline TaskResult make_ok(Sha256& h, std::string detail = "") {
    TaskResult r;
    r.status = Status::OK;
    r.digest = h.final();
    r.detail = std::move(detail);
    return r;
}

inline TaskResult make_skip(std::string reason) {
    TaskResult r;
    r.status = Status::SKIP;
    r.detail = std::move(reason);
    return r;
}

inline TaskResult make_fail(std::string reason) {
    TaskResult r;
    r.status = Status::FAIL;
    r.detail = std::move(reason);
    return r;
}

} // namespace x86fid
