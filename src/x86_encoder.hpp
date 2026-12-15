#pragma once

#include "common.hpp"
#include <vector>
#include <cstdint>
#include <cassert>

namespace x86fid {

enum Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15
};

enum Cond : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1, CC_B  = 0x2, CC_AE = 0x3,
    CC_E  = 0x4, CC_NE = 0x5, CC_BE = 0x6, CC_A  = 0x7,
    CC_S  = 0x8, CC_NS = 0x9, CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD, CC_LE = 0xE, CC_G  = 0xF
};

struct Label {
    int32_t offset = -1;
    struct Fixup {
        size_t patch_pos;
        size_t next_ip;
        bool is_rel8;
    };
    std::vector<Fixup> fixups;
};

class X86Encoder {
public:
    std::vector<uint8_t> code;
    uint64_t defined_flags = FLAGS_ARITH_ALL;

    void clear() {
        code.clear();
        defined_flags = FLAGS_ARITH_ALL;
    }

    size_t pos() const { return code.size(); }

    void db(uint8_t b) { code.push_back(b); }
    void dw(uint16_t v) {
        code.push_back(static_cast<uint8_t>(v & 0xFF));
        code.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    }
    void dd(uint32_t v) {
        for (int i = 0; i < 4; ++i) code.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
    }
    void dq(uint64_t v) {
        for (int i = 0; i < 8; ++i) code.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
    }

    void bind(Label& lbl) {
        lbl.offset = static_cast<int32_t>(code.size());
        for (const auto& f : lbl.fixups) {
            int32_t rel = lbl.offset - static_cast<int32_t>(f.next_ip);
            if (f.is_rel8) {
                assert(rel >= -128 && rel <= 127);
                code[f.patch_pos] = static_cast<uint8_t>(static_cast<int8_t>(rel));
            } else {
                uint32_t u = static_cast<uint32_t>(rel);
                for (int i = 0; i < 4; ++i)
                    code[f.patch_pos + i] = static_cast<uint8_t>((u >> (i * 8)) & 0xFF);
            }
        }
        lbl.fixups.clear();
    }

    // ========================================================================
    // Low-level REX / ModRM / SIB helpers
    // ========================================================================
    void emit_rex(bool w, uint8_t r, uint8_t x, uint8_t b, bool force = false) {
        uint8_t rex = 0x40
            | (w ? 0x08 : 0)
            | ((r & 8) ? 0x04 : 0)
            | ((x & 8) ? 0x02 : 0)
            | ((b & 8) ? 0x01 : 0);
        if (rex != 0x40 || force) db(rex);
    }

    void emit_modrm_rr(uint8_t reg, uint8_t rm) {
        db(static_cast<uint8_t>(0xC0 | ((reg & 7) << 3) | (rm & 7)));
    }

    // [base + disp]
    void emit_modrm_mem(uint8_t reg, Reg base, int32_t disp) {
        uint8_t r = reg & 7;
        uint8_t b = base & 7;
        if (disp == 0 && b != 5) {
            db(static_cast<uint8_t>((r << 3) | b));
            if (b == 4) db(0x24);
        } else if (disp >= -128 && disp <= 127) {
            db(static_cast<uint8_t>(0x40 | (r << 3) | b));
            if (b == 4) db(0x24);
            db(static_cast<uint8_t>(static_cast<int8_t>(disp)));
        } else {
            db(static_cast<uint8_t>(0x80 | (r << 3) | b));
            if (b == 4) db(0x24);
            dd(static_cast<uint32_t>(disp));
        }
    }

    // [base + index*(1<<scale) + disp]  (index != RSP)
    void emit_modrm_sib(uint8_t reg, Reg base, Reg index, uint8_t scale, int32_t disp) {
        assert(index != RSP);
        uint8_t r = reg & 7;
        uint8_t b = base & 7;
        uint8_t sib = static_cast<uint8_t>(((scale & 3) << 6) | ((index & 7) << 3) | b);
        if (disp == 0 && b != 5) {
            db(static_cast<uint8_t>((r << 3) | 4));
            db(sib);
        } else if (disp >= -128 && disp <= 127) {
            db(static_cast<uint8_t>(0x40 | (r << 3) | 4));
            db(sib);
            db(static_cast<uint8_t>(static_cast<int8_t>(disp)));
        } else {
            db(static_cast<uint8_t>(0x80 | (r << 3) | 4));
            db(sib);
            dd(static_cast<uint32_t>(disp));
        }
    }

    // ========================================================================
    // Basic Control Flow & Stack
    // ========================================================================
    void nop() { db(0x90); }
    void ret() { db(0xC3); }
    void cld() { db(0xFC); }
    void std_() { db(0xFD); }
    void stc() { db(0xF9); defined_flags |= FLAG_CF; }
    void clc() { db(0xF8); defined_flags |= FLAG_CF; }
    void cmc() { db(0xF5); }
    void pushfq() { db(0x9C); }
    void popfq() { db(0x9D); defined_flags = FLAGS_ARITH_ALL; }

    void push(Reg r) {
        if (r & 8) db(0x41);
        db(static_cast<uint8_t>(0x50 | (r & 7)));
    }
    void pop(Reg r) {
        if (r & 8) db(0x41);
        db(static_cast<uint8_t>(0x58 | (r & 7)));
    }

    void call_mem(Reg base, int32_t disp) {
        emit_rex(false, 0, 0, base);
        db(0xFF);
        emit_modrm_mem(2, base, disp);
    }

    void jmp(Label& lbl) {
        db(0xE9);
        size_t patch = code.size();
        dd(0);
        if (lbl.offset >= 0) {
            int32_t rel = lbl.offset - static_cast<int32_t>(code.size());
            uint32_t u = static_cast<uint32_t>(rel);
            for (int i = 0; i < 4; ++i) code[patch + i] = static_cast<uint8_t>((u >> (i * 8)) & 0xFF);
        } else {
            lbl.fixups.push_back({patch, code.size(), false});
        }
    }

    void jcc(Cond cc, Label& lbl) {
        db(0x0F);
        db(static_cast<uint8_t>(0x80 | (cc & 0xF)));
        size_t patch = code.size();
        dd(0);
        if (lbl.offset >= 0) {
            int32_t rel = lbl.offset - static_cast<int32_t>(code.size());
            uint32_t u = static_cast<uint32_t>(rel);
            for (int i = 0; i < 4; ++i) code[patch + i] = static_cast<uint8_t>((u >> (i * 8)) & 0xFF);
        } else {
            lbl.fixups.push_back({patch, code.size(), false});
        }
    }

    // ========================================================================
    // Data Movement (MOV, MOVZX, MOVSX, MOVSXD, LEA, XCHG, BSWAP, CMOVcc, SETcc)
    // ========================================================================
    void mov64(Reg dst, Reg src) { emit_rex(true, src, 0, dst); db(0x89); emit_modrm_rr(src, dst); }
    void mov32(Reg dst, Reg src) { emit_rex(false, src, 0, dst); db(0x89); emit_modrm_rr(src, dst); }
    void mov16(Reg dst, Reg src) { db(0x66); emit_rex(false, src, 0, dst); db(0x89); emit_modrm_rr(src, dst); }
    void mov8(Reg dst, Reg src) {
        bool need_rex = (dst >= 4 || src >= 4);
        emit_rex(false, src, 0, dst, need_rex);
        db(0x88);
        emit_modrm_rr(src, dst);
    }

    void mov64_imm64(Reg dst, uint64_t imm) {
        emit_rex(true, 0, 0, dst);
        db(static_cast<uint8_t>(0xB8 | (dst & 7)));
        dq(imm);
    }
    void mov32_imm32(Reg dst, uint32_t imm) {
        emit_rex(false, 0, 0, dst);
        db(static_cast<uint8_t>(0xB8 | (dst & 7)));
        dd(imm);
    }
    void mov64_mem_imm32(Reg base, int32_t disp, int32_t imm) {
        emit_rex(true, 0, 0, base);
        db(0xC7);
        emit_modrm_mem(0, base, disp);
        dd(static_cast<uint32_t>(imm));
    }
    void mov32_mem_imm32(Reg base, int32_t disp, uint32_t imm) {
        emit_rex(false, 0, 0, base);
        db(0xC7);
        emit_modrm_mem(0, base, disp);
        dd(imm);
    }

    void mov64_load(Reg dst, Reg base, int32_t disp) { emit_rex(true, dst, 0, base); db(0x8B); emit_modrm_mem(dst, base, disp); }
    void mov64_store(Reg base, int32_t disp, Reg src) { emit_rex(true, src, 0, base); db(0x89); emit_modrm_mem(src, base, disp); }
    void mov32_load(Reg dst, Reg base, int32_t disp) { emit_rex(false, dst, 0, base); db(0x8B); emit_modrm_mem(dst, base, disp); }
    void mov32_store(Reg base, int32_t disp, Reg src) { emit_rex(false, src, 0, base); db(0x89); emit_modrm_mem(src, base, disp); }
    void mov16_load(Reg dst, Reg base, int32_t disp) { db(0x66); emit_rex(false, dst, 0, base); db(0x8B); emit_modrm_mem(dst, base, disp); }
    void mov16_store(Reg base, int32_t disp, Reg src) { db(0x66); emit_rex(false, src, 0, base); db(0x89); emit_modrm_mem(src, base, disp); }
    void mov8_load(Reg dst, Reg base, int32_t disp) {
        emit_rex(false, dst, 0, base, dst >= 4);
        db(0x8A); emit_modrm_mem(dst, base, disp);
    }
    void mov8_store(Reg base, int32_t disp, Reg src) {
        emit_rex(false, src, 0, base, src >= 4);
        db(0x88); emit_modrm_mem(src, base, disp);
    }

    void movzx64_8(Reg dst, Reg src) { emit_rex(true, dst, 0, src); db(0x0F); db(0xB6); emit_modrm_rr(dst, src); }
    void movzx64_16(Reg dst, Reg src) { emit_rex(true, dst, 0, src); db(0x0F); db(0xB7); emit_modrm_rr(dst, src); }
    void movsx64_8(Reg dst, Reg src) { emit_rex(true, dst, 0, src); db(0x0F); db(0xBE); emit_modrm_rr(dst, src); }
    void movsx64_16(Reg dst, Reg src) { emit_rex(true, dst, 0, src); db(0x0F); db(0xBF); emit_modrm_rr(dst, src); }
    void movsxd(Reg dst, Reg src) { emit_rex(true, dst, 0, src); db(0x63); emit_modrm_rr(dst, src); }

    void lea64(Reg dst, Reg base, int32_t disp) {
        emit_rex(true, dst, 0, base); db(0x8D); emit_modrm_mem(dst, base, disp);
    }
    void lea64_sib(Reg dst, Reg base, Reg index, uint8_t scale, int32_t disp) {
        emit_rex(true, dst, index, base); db(0x8D); emit_modrm_sib(dst, base, index, scale, disp);
    }
    void lea32_sib(Reg dst, Reg base, Reg index, uint8_t scale, int32_t disp) {
        emit_rex(false, dst, index, base); db(0x8D); emit_modrm_sib(dst, base, index, scale, disp);
    }

    void xchg64(Reg a, Reg b) { emit_rex(true, a, 0, b); db(0x87); emit_modrm_rr(a, b); }
    void xchg32(Reg a, Reg b) { emit_rex(false, a, 0, b); db(0x87); emit_modrm_rr(a, b); }
    void bswap64(Reg r) { emit_rex(true, 0, 0, r); db(0x0F); db(static_cast<uint8_t>(0xC8 | (r & 7))); }
    void bswap32(Reg r) { emit_rex(false, 0, 0, r); db(0x0F); db(static_cast<uint8_t>(0xC8 | (r & 7))); }

    void cmovcc64(Cond cc, Reg dst, Reg src) {
        emit_rex(true, dst, 0, src); db(0x0F); db(static_cast<uint8_t>(0x40 | (cc & 0xF))); emit_modrm_rr(dst, src);
    }
    void cmovcc32(Cond cc, Reg dst, Reg src) {
        emit_rex(false, dst, 0, src); db(0x0F); db(static_cast<uint8_t>(0x40 | (cc & 0xF))); emit_modrm_rr(dst, src);
    }
    void setcc(Cond cc, Reg dst) {
        emit_rex(false, 0, 0, dst, dst >= 4);
        db(0x0F); db(static_cast<uint8_t>(0x90 | (cc & 0xF))); emit_modrm_rr(0, dst);
    }

    // ========================================================================
    // Integer ALU (ADD=0, OR=1, ADC=2, SBB=3, AND=4, SUB=5, XOR=6, CMP=7)
    // ========================================================================
    enum AluOp : uint8_t {
        ALU_ADD = 0, ALU_OR  = 1, ALU_ADC = 2, ALU_SBB = 3,
        ALU_AND = 4, ALU_SUB = 5, ALU_XOR = 6, ALU_CMP = 7
    };

    void update_alu_flags(AluOp op) {
        if (op == ALU_AND || op == ALU_OR || op == ALU_XOR) {
            defined_flags = FLAGS_LOGIC; // AF undefined
        } else {
            defined_flags = FLAGS_ARITH_ALL;
        }
    }

    void alu64_rr(AluOp op, Reg dst, Reg src) {
        emit_rex(true, src, 0, dst);
        db(static_cast<uint8_t>((op << 3) | 0x01));
        emit_modrm_rr(src, dst);
        update_alu_flags(op);
    }
    void alu32_rr(AluOp op, Reg dst, Reg src) {
        emit_rex(false, src, 0, dst);
        db(static_cast<uint8_t>((op << 3) | 0x01));
        emit_modrm_rr(src, dst);
        update_alu_flags(op);
    }
    void alu16_rr(AluOp op, Reg dst, Reg src) {
        db(0x66); emit_rex(false, src, 0, dst);
        db(static_cast<uint8_t>((op << 3) | 0x01));
        emit_modrm_rr(src, dst);
        update_alu_flags(op);
    }
    void alu8_rr(AluOp op, Reg dst, Reg src) {
        emit_rex(false, src, 0, dst, dst >= 4 || src >= 4);
        db(static_cast<uint8_t>((op << 3) | 0x00));
        emit_modrm_rr(src, dst);
        update_alu_flags(op);
    }

    void alu64_ri32(AluOp op, Reg dst, int32_t imm) {
        emit_rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) {
            db(0x83); emit_modrm_rr(op, dst); db(static_cast<uint8_t>(static_cast<int8_t>(imm)));
        } else {
            db(0x81); emit_modrm_rr(op, dst); dd(static_cast<uint32_t>(imm));
        }
        update_alu_flags(op);
    }
    void alu32_ri32(AluOp op, Reg dst, int32_t imm) {
        emit_rex(false, 0, 0, dst);
        if (imm >= -128 && imm <= 127) {
            db(0x83); emit_modrm_rr(op, dst); db(static_cast<uint8_t>(static_cast<int8_t>(imm)));
        } else {
            db(0x81); emit_modrm_rr(op, dst); dd(static_cast<uint32_t>(imm));
        }
        update_alu_flags(op);
    }

    void alu64_mr(AluOp op, Reg base, int32_t disp, Reg src) {
        emit_rex(true, src, 0, base);
        db(static_cast<uint8_t>((op << 3) | 0x01));
        emit_modrm_mem(src, base, disp);
        update_alu_flags(op);
    }
    void alu32_mr(AluOp op, Reg base, int32_t disp, Reg src) {
        emit_rex(false, src, 0, base);
        db(static_cast<uint8_t>((op << 3) | 0x01));
        emit_modrm_mem(src, base, disp);
        update_alu_flags(op);
    }

    void test64_rr(Reg a, Reg b) {
        emit_rex(true, b, 0, a); db(0x85); emit_modrm_rr(b, a);
        defined_flags = FLAGS_LOGIC;
    }
    void test32_rr(Reg a, Reg b) {
        emit_rex(false, b, 0, a); db(0x85); emit_modrm_rr(b, a);
        defined_flags = FLAGS_LOGIC;
    }

    void neg64(Reg r) { emit_rex(true, 0, 0, r); db(0xF7); emit_modrm_rr(3, r); defined_flags = FLAGS_ARITH_ALL; }
    void neg32(Reg r) { emit_rex(false, 0, 0, r); db(0xF7); emit_modrm_rr(3, r); defined_flags = FLAGS_ARITH_ALL; }
    void not64(Reg r) { emit_rex(true, 0, 0, r); db(0xF7); emit_modrm_rr(2, r); }
    void not32(Reg r) { emit_rex(false, 0, 0, r); db(0xF7); emit_modrm_rr(2, r); }

    void inc64(Reg r) { emit_rex(true, 0, 0, r); db(0xFF); emit_modrm_rr(0, r); defined_flags = (defined_flags & FLAG_CF) | FLAGS_NO_CF; }
    void dec64(Reg r) { emit_rex(true, 0, 0, r); db(0xFF); emit_modrm_rr(1, r); defined_flags = (defined_flags & FLAG_CF) | FLAGS_NO_CF; }
    void inc32(Reg r) { emit_rex(false, 0, 0, r); db(0xFF); emit_modrm_rr(0, r); defined_flags = (defined_flags & FLAG_CF) | FLAGS_NO_CF; }
    void dec32(Reg r) { emit_rex(false, 0, 0, r); db(0xFF); emit_modrm_rr(1, r); defined_flags = (defined_flags & FLAG_CF) | FLAGS_NO_CF; }

    void imul64_rr(Reg dst, Reg src) {
        emit_rex(true, dst, 0, src); db(0x0F); db(0xAF); emit_modrm_rr(dst, src);
        defined_flags = FLAG_CF | FLAG_OF;
    }
    void imul32_rri8(Reg dst, Reg src, int8_t imm) {
        emit_rex(false, dst, 0, src); db(0x6B); emit_modrm_rr(dst, src); db(static_cast<uint8_t>(imm));
        defined_flags = FLAG_CF | FLAG_OF;
    }

    // ========================================================================
    // Shifts, Rotates, SHLD/SHRD, Bit Ops, POPCNT
    // ========================================================================
    enum ShiftOp : uint8_t {
        SH_ROL = 0, SH_ROR = 1, SH_SHL = 4, SH_SHR = 5, SH_SAR = 7
    };

    void shift64_imm(ShiftOp op, Reg dst, uint8_t cnt) {
        emit_rex(true, 0, 0, dst);
        if (cnt == 1) { db(0xD1); emit_modrm_rr(op, dst); }
        else { db(0xC1); emit_modrm_rr(op, dst); db(cnt); }
        uint8_t eff = cnt & 63;
        if (eff == 0) return;
        if (op == SH_ROL || op == SH_ROR) {
            defined_flags |= FLAG_CF;
            if (eff == 1) defined_flags |= FLAG_OF;
            else defined_flags &= ~FLAG_OF;
        } else {
            defined_flags = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | (eff == 1 ? FLAG_OF : 0);
        }
    }

    void shift32_imm(ShiftOp op, Reg dst, uint8_t cnt) {
        emit_rex(false, 0, 0, dst);
        if (cnt == 1) { db(0xD1); emit_modrm_rr(op, dst); }
        else { db(0xC1); emit_modrm_rr(op, dst); db(cnt); }
        uint8_t eff = cnt & 31;
        if (eff == 0) return;
        if (op == SH_ROL || op == SH_ROR) {
            defined_flags |= FLAG_CF;
            if (eff == 1) defined_flags |= FLAG_OF;
            else defined_flags &= ~FLAG_OF;
        } else {
            defined_flags = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | (eff == 1 ? FLAG_OF : 0);
        }
    }

    void shld64_imm(Reg dst, Reg src, uint8_t cnt) {
        emit_rex(true, src, 0, dst); db(0x0F); db(0xA4); emit_modrm_rr(src, dst); db(cnt);
        uint8_t eff = cnt & 63;
        if (eff == 0) return;
        defined_flags = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | (eff == 1 ? FLAG_OF : 0);
    }
    void shrd64_imm(Reg dst, Reg src, uint8_t cnt) {
        emit_rex(true, src, 0, dst); db(0x0F); db(0xAC); emit_modrm_rr(src, dst); db(cnt);
        uint8_t eff = cnt & 63;
        if (eff == 0) return;
        defined_flags = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | (eff == 1 ? FLAG_OF : 0);
    }

    // BT/BTS/BTR/BTC reg, imm8 (ext: BT=4, BTS=5, BTR=6, BTC=7)
    void bt64_imm(uint8_t ext, Reg dst, uint8_t bit) {
        emit_rex(true, 0, 0, dst); db(0x0F); db(0xBA); emit_modrm_rr(ext, dst); db(bit);
        defined_flags = (defined_flags & FLAG_ZF) | FLAG_CF;
    }

    void popcnt64(Reg dst, Reg src) {
        db(0xF3); emit_rex(true, dst, 0, src); db(0x0F); db(0xB8); emit_modrm_rr(dst, src);
        defined_flags = FLAGS_ARITH_ALL;
    }

    // ========================================================================
    // MXCSR & SSE2 / SSSE3 / SSE4.1 SIMD Instructions
    // ========================================================================
    void stmxcsr(Reg base, int32_t disp) {
        emit_rex(false, 0, 0, base); db(0x0F); db(0xAE); emit_modrm_mem(3, base, disp);
    }
    void ldmxcsr(Reg base, int32_t disp) {
        emit_rex(false, 0, 0, base); db(0x0F); db(0xAE); emit_modrm_mem(2, base, disp);
    }

    void movdqu_load(Xmm dst, Reg base, int32_t disp) {
        db(0xF3); emit_rex(false, dst, 0, base); db(0x0F); db(0x6F); emit_modrm_mem(dst, base, disp);
    }
    void movdqu_store(Reg base, int32_t disp, Xmm src) {
        db(0xF3); emit_rex(false, src, 0, base); db(0x0F); db(0x7F); emit_modrm_mem(src, base, disp);
    }
    void movdqa_load(Xmm dst, Reg base, int32_t disp) {
        db(0x66); emit_rex(false, dst, 0, base); db(0x0F); db(0x6F); emit_modrm_mem(dst, base, disp);
    }
    void movdqa_store(Reg base, int32_t disp, Xmm src) {
        db(0x66); emit_rex(false, src, 0, base); db(0x0F); db(0x7F); emit_modrm_mem(src, base, disp);
    }

    void sse_66_0f(uint8_t op, Xmm dst, Xmm src) {
        db(0x66); emit_rex(false, dst, 0, src); db(0x0F); db(op); emit_modrm_rr(dst, src);
    }
    void sse_0f(uint8_t op, Xmm dst, Xmm src) {
        emit_rex(false, dst, 0, src); db(0x0F); db(op); emit_modrm_rr(dst, src);
    }
    void sse_66_0f38(uint8_t op, Xmm dst, Xmm src) {
        db(0x66); emit_rex(false, dst, 0, src); db(0x0F); db(0x38); db(op); emit_modrm_rr(dst, src);
    }

    void paddb(Xmm d, Xmm s) { sse_66_0f(0xFC, d, s); }
    void paddw(Xmm d, Xmm s) { sse_66_0f(0xFD, d, s); }
    void paddd(Xmm d, Xmm s) { sse_66_0f(0xFE, d, s); }
    void paddq(Xmm d, Xmm s) { sse_66_0f(0xD4, d, s); }
    void psubb(Xmm d, Xmm s) { sse_66_0f(0xF8, d, s); }
    void psubw(Xmm d, Xmm s) { sse_66_0f(0xF9, d, s); }
    void psubd(Xmm d, Xmm s) { sse_66_0f(0xFA, d, s); }
    void psubq(Xmm d, Xmm s) { sse_66_0f(0xFB, d, s); }
    void pmullw(Xmm d, Xmm s) { sse_66_0f(0xD5, d, s); }
    void pmaddwd(Xmm d, Xmm s) { sse_66_0f(0xF5, d, s); }
    void pand(Xmm d, Xmm s)  { sse_66_0f(0xDB, d, s); }
    void por(Xmm d, Xmm s)   { sse_66_0f(0xEB, d, s); }
    void pxor(Xmm d, Xmm s)  { sse_66_0f(0xEF, d, s); }
    void pcmpeqd(Xmm d, Xmm s) { sse_66_0f(0x76, d, s); }
    void pcmpgtd(Xmm d, Xmm s) { sse_66_0f(0x66, d, s); }
    void punpcklwd(Xmm d, Xmm s) { sse_66_0f(0x61, d, s); }
    void pminsw(Xmm d, Xmm s) { sse_66_0f(0xEA, d, s); }
    void pmaxsw(Xmm d, Xmm s) { sse_66_0f(0xEE, d, s); }

    void pshufd(Xmm d, Xmm s, uint8_t imm) { sse_66_0f(0x70, d, s); db(imm); }
    void pslld_imm(Xmm d, uint8_t imm) { db(0x66); emit_rex(false, 0, 0, d); db(0x0F); db(0x72); emit_modrm_rr(6, d); db(imm); }
    void psrld_imm(Xmm d, uint8_t imm) { db(0x66); emit_rex(false, 0, 0, d); db(0x0F); db(0x72); emit_modrm_rr(2, d); db(imm); }
    void psrad_imm(Xmm d, uint8_t imm) { db(0x66); emit_rex(false, 0, 0, d); db(0x0F); db(0x72); emit_modrm_rr(4, d); db(imm); }

    // SSSE3 / SSE4.1
    void pshufb(Xmm d, Xmm s) { sse_66_0f38(0x00, d, s); }
    void pabsd(Xmm d, Xmm s)  { sse_66_0f38(0x1E, d, s); }
    void pmulld(Xmm d, Xmm s) { sse_66_0f38(0x40, d, s); }

    // Packed FP
    void addps(Xmm d, Xmm s) { sse_0f(0x58, d, s); }
    void subps(Xmm d, Xmm s) { sse_0f(0x5C, d, s); }
    void mulps(Xmm d, Xmm s) { sse_0f(0x59, d, s); }
    void minps(Xmm d, Xmm s) { sse_0f(0x5D, d, s); }
    void maxps(Xmm d, Xmm s) { sse_0f(0x5F, d, s); }
    void addpd(Xmm d, Xmm s) { sse_66_0f(0x58, d, s); }
    void subpd(Xmm d, Xmm s) { sse_66_0f(0x5C, d, s); }
    void mulpd(Xmm d, Xmm s) { sse_66_0f(0x59, d, s); }
    void cvtdq2ps(Xmm d, Xmm s) { sse_0f(0x5B, d, s); }


    // ========================================================================
    // VEX 3-byte Prefix & x86-64-v3 (BMI1, BMI2, AVX2, FMA3) Instructions
    // ========================================================================
    // mmmmm: 1=0F, 2=0F38, 3=0F3A; pp: 0=none, 1=66, 2=F3, 3=F2
    void emit_vex3(uint8_t mmmmm, bool w, bool l, uint8_t pp,
                   uint8_t reg, uint8_t idx, uint8_t rm, uint8_t vvvv) {
        uint8_t b1 = static_cast<uint8_t>(
            ((reg & 8) ? 0 : 0x80) |
            ((idx & 8) ? 0 : 0x40) |
            ((rm  & 8) ? 0 : 0x20) |
            (mmmmm & 0x1F));
        uint8_t b2 = static_cast<uint8_t>(
            (w ? 0x80 : 0) |
            (((~vvvv) & 0xF) << 3) |
            (l ? 0x04 : 0) |
            (pp & 0x03));
        db(0xC4); db(b1); db(b2);
    }

    // BMI1: ANDN, BLSI, BLSMSK, BLSR, TZCNT
    void andn64(Reg dst, Reg src1, Reg src2) {
        emit_vex3(2, true, false, 0, dst, 0, src2, src1); db(0xF2); emit_modrm_rr(dst, src2);
        defined_flags = FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF; // PF/AF undefined
    }
    void blsi64(Reg dst, Reg src) {
        emit_vex3(2, true, false, 0, 3, 0, src, dst); db(0xF3); emit_modrm_rr(3, src);
        defined_flags = FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF;
    }
    void blsmsk64(Reg dst, Reg src) {
        emit_vex3(2, true, false, 0, 2, 0, src, dst); db(0xF3); emit_modrm_rr(2, src);
        defined_flags = FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF;
    }
    void blsr64(Reg dst, Reg src) {
        emit_vex3(2, true, false, 0, 1, 0, src, dst); db(0xF3); emit_modrm_rr(1, src);
        defined_flags = FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF;
    }
    void tzcnt64(Reg dst, Reg src) {
        db(0xF3); emit_rex(true, dst, 0, src); db(0x0F); db(0xBC); emit_modrm_rr(dst, src);
        defined_flags = FLAG_CF | FLAG_ZF;
    }

    // BMI2: SHLX, SHRX, SARX, RORX, BZHI, PDEP, PEXT (all flag-preserving except BZHI)
    void shlx64(Reg dst, Reg src, Reg cnt) {
        emit_vex3(2, true, false, 1, dst, 0, src, cnt); db(0xF7); emit_modrm_rr(dst, src);
    }
    void shrx64(Reg dst, Reg src, Reg cnt) {
        emit_vex3(2, true, false, 3, dst, 0, src, cnt); db(0xF7); emit_modrm_rr(dst, src);
    }
    void sarx64(Reg dst, Reg src, Reg cnt) {
        emit_vex3(2, true, false, 2, dst, 0, src, cnt); db(0xF7); emit_modrm_rr(dst, src);
    }
    void rorx64(Reg dst, Reg src, uint8_t imm) {
        emit_vex3(3, true, false, 3, dst, 0, src, 0); db(0xF0); emit_modrm_rr(dst, src); db(imm);
    }
    void bzhi64(Reg dst, Reg src, Reg idx) {
        emit_vex3(2, true, false, 0, dst, 0, src, idx); db(0xF5); emit_modrm_rr(dst, src);
        defined_flags = FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF;
    }
    void pdep64(Reg dst, Reg src, Reg mask) {
        emit_vex3(2, true, false, 3, dst, 0, mask, src); db(0xF5); emit_modrm_rr(dst, mask);
    }
    void pext64(Reg dst, Reg src, Reg mask) {
        emit_vex3(2, true, false, 2, dst, 0, mask, src); db(0xF5); emit_modrm_rr(dst, mask);
    }

    // VEX-128 AVX / AVX2 / FMA3 (non-destructive 3-operand, zeroes upper YMM)
    void vpaddd_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(1, false, false, 1, d, 0, s2, s1); db(0xFE); emit_modrm_rr(d, s2); }
    void vpsubd_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(1, false, false, 1, d, 0, s2, s1); db(0xFA); emit_modrm_rr(d, s2); }
    void vpxor_128(Xmm d, Xmm s1, Xmm s2)  { emit_vex3(1, false, false, 1, d, 0, s2, s1); db(0xEF); emit_modrm_rr(d, s2); }
    void vpshufb_128(Xmm d, Xmm s1, Xmm s2){ emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0x00); emit_modrm_rr(d, s2); }
    void vpmulld_128(Xmm d, Xmm s1, Xmm s2){ emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0x40); emit_modrm_rr(d, s2); }
    void vpsllvd_128(Xmm d, Xmm s1, Xmm s2){ emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0x47); emit_modrm_rr(d, s2); }
    void vpsrlvd_128(Xmm d, Xmm s1, Xmm s2){ emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0x45); emit_modrm_rr(d, s2); }
    void vpsravd_128(Xmm d, Xmm s1, Xmm s2){ emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0x46); emit_modrm_rr(d, s2); }
    void vaddps_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(1, false, false, 0, d, 0, s2, s1); db(0x58); emit_modrm_rr(d, s2); }
    void vmulps_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(1, false, false, 0, d, 0, s2, s1); db(0x59); emit_modrm_rr(d, s2); }
    void vfmadd213ps_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0xA8); emit_modrm_rr(d, s2); }
    void vfmsub213ps_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0xAA); emit_modrm_rr(d, s2); }
    void vfnmadd213ps_128(Xmm d, Xmm s1, Xmm s2){ emit_vex3(2, false, false, 1, d, 0, s2, s1); db(0xAC); emit_modrm_rr(d, s2); }
    void vfmadd213pd_128(Xmm d, Xmm s1, Xmm s2) { emit_vex3(2, true,  false, 1, d, 0, s2, s1); db(0xA8); emit_modrm_rr(d, s2); }

    // GPR <-> XMM
    void movq_xmm_gpr(Xmm d, Reg s) { db(0x66); emit_rex(true, d, 0, s); db(0x0F); db(0x6E); emit_modrm_rr(d, s); }
    void movq_gpr_xmm(Reg d, Xmm s) { db(0x66); emit_rex(true, s, 0, d); db(0x0F); db(0x7E); emit_modrm_rr(s, d); }
};

} // namespace x86fid
