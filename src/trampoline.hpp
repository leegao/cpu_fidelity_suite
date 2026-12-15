#pragma once

#include "common.hpp"
#include "platform.hpp"
#include "x86_encoder.hpp"
#include <cstring>

namespace x86fid {

// Runtime-emitted ABI-portable trampoline:
//   void run(CpuState* state, const void* code_ptr);
// Saves all host callee-saved GPRs & XMM6..15, loads CpuState, calls code_ptr,
// captures full post-execution GPRs, RFLAGS, MXCSR, XMM0..15, and restores host state.
class Trampoline {
public:
    using Fn = void (*)(CpuState* state, const void* code_ptr);

    Trampoline() {
        X86Encoder e;

        // 1. Save 8 GPRs (64 bytes). Entry RSP % 16 == 8 -> still % 16 == 8.
        e.push(RBX); e.push(RBP); e.push(RDI); e.push(RSI);
        e.push(R12); e.push(R13); e.push(R14); e.push(R15);

        // 2. Allocate 200-byte local frame -> RSP % 16 == 0!
        //    [RSP + 0x00] = CpuState* state
        //    [RSP + 0x08] = const void* code_ptr
        //    [RSP + 0x10] = saved host MXCSR
        //    [RSP + 0x20 .. 0xBF] = saved host XMM6..XMM15 (160 bytes, 16-byte aligned)
        e.alu64_ri32(X86Encoder::ALU_SUB, RSP, 200);

#if defined(_WIN32)
        // Win64 ABI: arg0 = RCX, arg1 = RDX
        e.mov64(RAX, RCX);
        e.mov64_store(RSP, 0x00, RAX);
        e.mov64_store(RSP, 0x08, RDX);
#else
        // SysV AMD64 ABI: arg0 = RDI, arg1 = RSI
        e.mov64(RAX, RDI);
        e.mov64_store(RSP, 0x00, RAX);
        e.mov64_store(RSP, 0x08, RSI);
#endif

        // Save host MXCSR and XMM6..XMM15
        e.stmxcsr(RSP, 0x10);
        for (int i = 0; i < 10; ++i) {
            e.movdqa_store(RSP, 0x20 + i * 16, static_cast<Xmm>(6 + i));
        }

        // Load guest MXCSR and XMM0..XMM15 from state (RAX)
        e.ldmxcsr(RAX, static_cast<int32_t>(offsetof(CpuState, mxcsr)));
        for (int i = 0; i < 16; ++i) {
            e.movdqu_load(static_cast<Xmm>(i), RAX,
                          static_cast<int32_t>(offsetof(CpuState, xmm) + i * 16));
        }

        // Load guest RFLAGS (sanitized to user-mode arithmetic flags + bit 1)
        e.mov64_load(RCX, RAX, static_cast<int32_t>(offsetof(CpuState, rflags)));
        e.alu64_ri32(X86Encoder::ALU_AND, RCX, static_cast<int32_t>(FLAGS_ARITH_ALL));
        e.alu64_ri32(X86Encoder::ALU_OR, RCX, 0x202);
        e.push(RCX);
        e.popfq();

        // R15 = &state->mem[0]
        e.lea64(R15, RAX, static_cast<int32_t>(offsetof(CpuState, mem)));

        // Load guest GPRs (all except RSP=4, R15=15, and RAX=0 loaded last)
        static constexpr Reg kLoadOrder[] = {
            RCX, RDX, RBX, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14
        };
        for (Reg r : kLoadOrder) {
            e.mov64_load(r, RAX, static_cast<int32_t>(r * 8));
        }
        e.mov64_load(RAX, RAX, 0);

        // Call target x86-64 code buffer!
        e.call_mem(RSP, 0x08);

        // Immediately preserve guest RFLAGS on stack before touching any flags
        e.pushfq(); // [RSP + 0x00] = guest RFLAGS, [RSP + 0x08] = CpuState* state

        // Recover CpuState* into R15
        e.mov64_load(R15, RSP, 0x08);

        // Store guest GPRs
        e.mov64_store(R15, 0, RAX);
        for (Reg r : kLoadOrder) {
            e.mov64_store(R15, static_cast<int32_t>(r * 8), r);
        }
        // Zero RSP & R15 slots so no host addresses leak into state hash
        e.mov64_mem_imm32(R15, RSP * 8, 0);
        e.mov64_mem_imm32(R15, R15 * 8, 0);

        // Pop captured RFLAGS and store
        e.pop(RAX);
        e.mov64_store(R15, static_cast<int32_t>(offsetof(CpuState, rflags)), RAX);

        // Store guest MXCSR & XMM0..XMM15
        e.stmxcsr(R15, static_cast<int32_t>(offsetof(CpuState, mxcsr)));
        for (int i = 0; i < 16; ++i) {
            e.movdqu_store(R15, static_cast<int32_t>(offsetof(CpuState, xmm) + i * 16),
                           static_cast<Xmm>(i));
        }

        // Restore host XMM6..XMM15 & MXCSR, ensure DF=0
        for (int i = 0; i < 10; ++i) {
            e.movdqa_load(static_cast<Xmm>(6 + i), RSP, 0x20 + i * 16);
        }
        e.ldmxcsr(RSP, 0x10);
        e.cld();

        // Epilogue
        e.alu64_ri32(X86Encoder::ALU_ADD, RSP, 200);
        e.pop(R15); e.pop(R14); e.pop(R13); e.pop(R12);
        e.pop(RSI); e.pop(RDI); e.pop(RBP); e.pop(RBX);
        e.ret();

        buf_size_ = os_page_size();
        buf_ = alloc_exec_mem(buf_size_, MemProt::READ_WRITE);
        std::memcpy(buf_, e.code.data(), e.code.size());
        protect_mem(buf_, buf_size_, MemProt::READ_EXEC);
        flush_icache(buf_, e.code.size());
        fn_ = reinterpret_cast<Fn>(buf_);
    }

    ~Trampoline() {
        free_exec_mem(buf_, buf_size_);
    }

    Trampoline(const Trampoline&) = delete;
    Trampoline& operator=(const Trampoline&) = delete;

    void execute(CpuState& state, const void* code_ptr) const {
        fn_(&state, code_ptr);
    }

private:
    void* buf_ = nullptr;
    size_t buf_size_ = 0;
    Fn fn_ = nullptr;
};

} // namespace x86fid
