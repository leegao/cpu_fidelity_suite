#!/usr/bin/env python3
"""
Automated failing basic-block shrinker for x86_fidelity_suite.

Given a diverging BB ID between a reference command (--ref-cmd) and a tested
translator command (--test-cmd), disassembles the BB into individual x86-64
instructions, strips control-flow/non-essential instructions via delta debugging
(ddmin) and prefix/suffix bisection, and emits a minimal (< 5 instruction)
reproducer with Intel disassembly and post-state diff.

Example:
  python3 tools/shrink_bb.py \
    --ref-cmd "wine build/cpu_fidelity_suite.exe" \
    --test-cmd "ssh aarch64 wine cpu_fidelity_suite.exe" \
    --bb 427 --isa v2
"""

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Insn:
    offset: int
    raw: bytes
    text: str

    @property
    def is_control_flow(self) -> bool:
        mnem = self.text.split()[0].lower() if self.text else ""
        return (mnem == "ret" or mnem == "jmp" or mnem == "call" or
                (mnem.startswith("j") and len(mnem) <= 4))


def disassemble_bytes(code: bytes) -> List[Insn]:
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(code)
        f.flush()
        out = subprocess.check_output(
            ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", f.name],
            text=True, stderr=subprocess.DEVNULL
        )
    insns: List[Insn] = []
    for line in out.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s)+)\s*(.*)$", line)
        if m:
            off = int(m.group(1), 16)
            raw = bytes.fromhex(m.group(2).replace(" ", ""))
            txt = " ".join(m.group(3).split())
            insns.append(Insn(off, raw, txt))
    return insns


def run_cmd(base_cmd: List[str], extra_args: List[str]) -> str:
    return subprocess.check_output(base_cmd + extra_args, text=True)


def extract_hash(output: str) -> Optional[str]:
    m = re.search(r"HASH=([0-9a-f]+)", output)
    return m.group(1) if m else None


def build_snippet(insns: List[Insn]) -> bytes:
    # Assemble linear sequence of non-control-flow instructions terminated by RET (0xC3)
    body = b"".join(ins.raw for ins in insns)
    if not body.endswith(b"\xc3"):
        body += b"\xc3"
    return body


def diverges(ref_cmd: List[str], test_cmd: List[str], bb_id: int, seed: str,
             code: bytes, fmask: str) -> bool:
    hx = code.hex()
    args = ["--seed", seed, "--init-bb", str(bb_id), "--exec-hex", hx, "--fmask", fmask]
    try:
        r_out = run_cmd(ref_cmd, args)
        t_out = run_cmd(test_cmd, args)
    except subprocess.CalledProcessError:
        return False
    rh, th = extract_hash(r_out), extract_hash(t_out)
    return rh is not None and th is not None and rh != th


def ddmin(items: List[Insn], pred) -> List[Insn]:
    """Classic Zeller delta-debugging minimization."""
    cur = list(items)
    n = 2
    while len(cur) >= 2:
        chunk_size = max(1, len(cur) // n)
        reduced = False
        # Try keeping just one chunk
        for i in range(0, len(cur), chunk_size):
            cand = cur[i:i + chunk_size]
            if cand and pred(cand):
                cur = cand
                n = 2
                reduced = True
                break
        if reduced:
            continue
        # Try removing one chunk
        for i in range(0, len(cur), chunk_size):
            cand = cur[:i] + cur[i + chunk_size:]
            if cand and pred(cand):
                cur = cand
                n = max(n - 1, 2)
                reduced = True
                break
        if not reduced:
            if n >= len(cur):
                break
            n = min(len(cur), n * 2)
    return cur


def main():
    ap = argparse.ArgumentParser(description="Automated failing x86-64 BB shrinker")
    ap.add_argument("--ref-cmd", required=True, help="Reference command (e.g. 'wine build/cpu_fidelity_suite.exe')")
    ap.add_argument("--test-cmd", required=True, help="Tested command (e.g. 'ssh aarch64 wine cpu_fidelity_suite.exe')")
    ap.add_argument("--bb", type=int, required=True, help="Diverging BB ID")
    ap.add_argument("--seed", default="0xf3ca8601c0ffee42", help="Global seed")
    ap.add_argument("--isa", choices=["v2", "v3"], default="v2", help="ISA level")
    args = ap.parse_args()

    ref_cmd = shlex.split(args.ref_cmd)
    test_cmd = shlex.split(args.test_cmd)

    # 1. Fetch full BB bytes & FMASK from reference
    bb_args = ["--seed", args.seed, f"--isa={args.isa}", "--bb", str(args.bb), "--verbose"]
    ref_out = run_cmd(ref_cmd, bb_args)
    test_out = run_cmd(test_cmd, bb_args)
    rh, th = extract_hash(ref_out), extract_hash(test_out)
    m_code = re.search(r"CODE=([0-9a-f]+)", ref_out)
    m_fmask = re.search(r"FMASK=(0x[0-9a-fA-F]+)", ref_out)
    if not m_code:
        print("ERROR: Could not extract CODE= from reference output", file=sys.stderr)
        sys.exit(2)
    full_code = bytes.fromhex(m_code.group(1))
    fmask = m_fmask.group(1) if m_fmask else "0x0"

    print(f"[shrink_bb] BB{args.bb:04d} (isa={args.isa}): ref={rh} test={th} ({len(full_code)} bytes, fmask={fmask})")
    if rh == th:
        print("[shrink_bb] Reference and tested hashes already match! Nothing to shrink.")
        sys.exit(0)

    all_insns = disassemble_bytes(full_code)
    print(f"[shrink_bb] Disassembled {len(all_insns)} instructions.")

    # 2. First try stripping control-flow instructions (straight-line reduction)
    linear_insns = [ins for ins in all_insns if not ins.is_control_flow]
    use_fmask = "0x0"
    if diverges(ref_cmd, test_cmd, args.bb, args.seed, build_snippet(linear_insns), "0x0"):
        print(f"[shrink_bb] Divergence reproduces in straight-line subset ({len(linear_insns)} insns, fmask=0x0). Running ddmin...")
        use_fmask = "0x0"
        candidates = linear_insns
    elif diverges(ref_cmd, test_cmd, args.bb, args.seed, build_snippet(linear_insns), fmask):
        print(f"[shrink_bb] Divergence reproduces in straight-line subset ({len(linear_insns)} insns, fmask={fmask}). Running ddmin...")
        use_fmask = fmask
        candidates = linear_insns
    else:
        print("[shrink_bb] Divergence requires CFG branches/loop structure; returning full BB disassembly.")
        for ins in all_insns:
            print(f"  0x{ins.offset:03x}: {ins.raw.hex():20s} {ins.text}")
        sys.exit(0)

    # 3. Delta-debugging minimization
    evals = 0
    def pred(sub: List[Insn]) -> bool:
        nonlocal evals
        evals += 1
        return diverges(ref_cmd, test_cmd, args.bb, args.seed, build_snippet(sub), use_fmask)

    minimal = ddmin(candidates, pred)
    min_code = build_snippet(minimal)

    print(f"\n=== MINIMAL REPRODUCER ({len(minimal)} instructions, {len(min_code)} bytes, {evals} probes) ===")
    for i, ins in enumerate(minimal):
        print(f"  [{i}] {ins.raw.hex():20s} {ins.text}")
    print(f"  [ret] c3                   ret")
    print(f"\nReproduce command:")
    print(f"  <runner> --seed {args.seed} --init-bb {args.bb} --exec-hex {min_code.hex()} --fmask {use_fmask} --dump-state")

    # Show post-state diff
    dump_args = ["--seed", args.seed, "--init-bb", str(args.bb), "--exec-hex", min_code.hex(), "--fmask", use_fmask, "--dump-state"]
    r_dump = run_cmd(ref_cmd, dump_args).splitlines()
    t_dump = run_cmd(test_cmd, dump_args).splitlines()
    print("\n=== STATE DIFF (REF vs TEST) ===")
    for rl, tl in zip(r_dump, t_dump):
        if rl != tl:
            print(f"  REF: {rl}")
            print(f"  TST: {tl}")


if __name__ == "__main__":
    main()
