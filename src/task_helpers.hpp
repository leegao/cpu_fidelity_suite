#pragma once

#include "common.hpp"
#include "platform.hpp"
#include "x86_encoder.hpp"
#include "trampoline.hpp"
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#  define X86FID_TARGET(feat) __attribute__((target(feat), noinline))
#  define X86FID_NOINLINE __attribute__((noinline))
#else
#  define X86FID_TARGET(feat) __declspec(noinline)
#  define X86FID_NOINLINE __declspec(noinline)
#endif

namespace x86fid {

inline const Trampoline& shared_trampoline() {
    static Trampoline t;
    return t;
}

inline void run_code_snippet(const std::vector<uint8_t>& code, CpuState& st,
                             uint64_t def_flags_mask = FLAGS_ARITH_ALL) {
    static void* buf = nullptr;
    static size_t buf_sz = 0;
    if (!buf) {
        buf_sz = os_page_size() * 4;
        buf = alloc_exec_mem(buf_sz, MemProt::READ_WRITE);
    }
    protect_mem(buf, buf_sz, MemProt::READ_WRITE);
    std::memcpy(buf, code.data(), code.size());
    protect_mem(buf, buf_sz, MemProt::READ_EXEC);
    flush_icache(buf, code.size());
    shared_trampoline().execute(st, buf);
    st.rflags &= def_flags_mask;
    st.mxcsr &= 0xFFFFu;
    st.gpr[RSP] = 0;
    st.gpr[R15] = 0;
}

inline void hash_cpu_state(Sha256& h, const CpuState& st) {
    h.update(st.gpr, sizeof(st.gpr));
    h.update_val(st.rflags);
    h.update_val(st.mxcsr);
    h.update(st.xmm, sizeof(st.xmm));
    h.update(st.mem, sizeof(st.mem));
}

template <typename T>
inline T hide_from_opt(T v) {
    volatile T tmp = v;
    return tmp;
}

inline CpuState clean_state() {
    CpuState st{};
    std::memset(&st, 0, sizeof(st));
    st.rflags = 0x202;
    st.mxcsr = 0x1F80;
    return st;
}

} // namespace x86fid
