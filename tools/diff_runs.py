#!/usr/bin/env python3
"""Differential comparison tool for x86_fidelity_suite runs (x86-64 ref vs aarch64/translated)."""

import sys
import re
from pathlib import Path


def parse_output(path: Path):
    meta = {}
    tasks = {}
    bbs = {}
    summaries = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# "):
            for tok in line[2:].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    meta[k] = v
            continue
        m_task = re.match(r"^TASK\s+(T\d+)\s+(\S+)\s+(OK|SKIP|FAIL)\s+(.*)$", line)
        if m_task:
            tid, name, status, rest = m_task.groups()
            tasks[tid] = (name, status, rest)
            continue
        m_bb = re.match(r"^BB\s+(BB\d+)\s+(\S+)\s+(.*)$", line)
        if m_bb:
            bid, topo, rest = m_bb.groups()
            bbs[bid] = (topo, rest)
            continue
        if line.startswith("SUMMARY_"):
            parts = line.split(None, 1)
            summaries[parts[0]] = parts[1] if len(parts) > 1 else ""
    return meta, tasks, bbs, summaries


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <ref_x86_64.txt> <tested_aarch64.txt>", file=sys.stderr)
        sys.exit(2)

    ref_p, tst_p = Path(sys.argv[1]), Path(sys.argv[2])
    ref_meta, ref_tasks, ref_bbs, ref_sum = parse_output(ref_p)
    tst_meta, tst_tasks, tst_bbs, tst_sum = parse_output(tst_p)

    print(f"Reference: {ref_p} (SEED={ref_meta.get('SEED', '?')}, PLATFORM={ref_meta.get('PLATFORM', '?')})")
    print(f"Tested:    {tst_p} (SEED={tst_meta.get('SEED', '?')}, PLATFORM={tst_meta.get('PLATFORM', '?')})")

    task_match = task_mismatch = task_skip_diff = 0
    task_diffs = []
    all_tids = sorted(set(ref_tasks.keys()) | set(tst_tasks.keys()))
    for tid in all_tids:
        r = ref_tasks.get(tid)
        t = tst_tasks.get(tid)
        if r == t:
            task_match += 1
        elif r and t and (r[1] == "SKIP" or t[1] == "SKIP"):
            task_skip_diff += 1
            task_diffs.append((tid, r, t, "SKIP_DIFF"))
        else:
            task_mismatch += 1
            task_diffs.append((tid, r, t, "MISMATCH"))

    bb_match = bb_mismatch = 0
    bb_diffs = []
    all_bids = sorted(set(ref_bbs.keys()) | set(tst_bbs.keys()))
    for bid in all_bids:
        r = ref_bbs.get(bid)
        t = tst_bbs.get(bid)
        if r == t:
            bb_match += 1
        else:
            bb_mismatch += 1
            bb_diffs.append((bid, r, t))

    print(f"\nTasks:        {task_match} matched, {task_mismatch} MISMATCHED, {task_skip_diff} skip-diffs (total {len(all_tids)})")
    print(f"Basic Blocks: {bb_match} matched, {bb_mismatch} MISMATCHED (total {len(all_bids)})")

    if task_diffs:
        print("\n--- Task Differences ---")
        for tid, r, t, kind in task_diffs:
            print(f"[{kind}] {tid}:")
            print(f"  REF: {r}")
            print(f"  TST: {t}")

    if bb_diffs:
        print(f"\n--- Basic Block Mismatches (showing first 25 of {len(bb_diffs)}) ---")
        for bid, r, t in bb_diffs[:25]:
            print(f"[MISMATCH] {bid}:")
            print(f"  REF: {r}")
            print(f"  TST: {t}")
        first_id = int(bb_diffs[0][0][2:])
        print(f"\nBisect tip: run on both containers with:")
        print(f"  cpu_fidelity_suite.exe --bb {first_id} --verbose --dump-state")

    ok = (task_mismatch == 0 and bb_mismatch == 0)
    print(f"\nVERDICT: {'PASS (BIT-EXACT)' if ok else 'FAIL (DIVERGENCES DETECTED)'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
