# SPDX-License-Identifier: Apache-2.0
"""Seat 1 (#125): Complete Track 1 Comparison Matrix (k=2,4,8,12,15 on 15/95/29 & 24/63/24 + M16).

Resumable: loads existing records from track1_complete.jsonl (and seeds k=15 15/95/29 from
k15_probe.jsonl) so every cell is exact, verified against FP64 M.npy, with peak RSS <= 255 MB.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from guard125 import WORK_DIR, peak_rss_bytes
from track1_l12_showdown import run_case


def load_done(path: Path) -> set[tuple]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["shape"], r["regime"], r["k_locks"], int(r["m16"]), int(r["freeze_1b"])))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["15", "24", "m16", "all"], default="all")
    args = ap.parse_args()

    out_log = WORK_DIR / "track1_complete.jsonl"
    done = load_done(out_log)
    k15_src = WORK_DIR / "k15_probe.jsonl"
    if k15_src.exists():
        for line in k15_src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["shape"], r["regime"], r["k_locks"], int(r["m16"]), int(r["freeze_1b"]))
            if key not in done:
                with open(out_log, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(r) + "\n")
                done.add(key)

    schedule = []
    if args.part in ("15", "all"):
        for k in (2, 4, 8, 12, 15):
            for reg, f1b in [
                ("baseline_114", False),
                ("block_tri", False),
                ("shared_cross", False),
                ("ortho_2axis", False),
                ("perbatch_gl11", True),
            ]:
                schedule.append(("15_95_29", reg, k, 0, f1b, 4))

    if args.part in ("m16", "all"):
        for k in (2, 8, 15):
            for reg, f1b in [
                ("baseline_114", False),
                ("shared_cross", False),
                ("ortho_2axis", False),
            ]:
                schedule.append(("15_95_29", reg, k, 1, f1b, 4))

    if args.part in ("24", "all"):
        for k in (2, 4, 8, 12, 15):
            for reg, f1b in [
                ("baseline_114", False),
                ("block_tri", False),
                ("shared_cross", False),
                ("ortho_2axis", False),
                ("perbatch_gl11", True),
            ]:
                schedule.append(("24_63_24_7b", reg, k, 0, f1b, 4))

    t0 = time.perf_counter()
    todo = [x for x in schedule if (x[0], x[1], x[2], x[3], int(x[4])) not in done]
    print(f"Track 1 ({args.part}): {len(done)} already done, {len(todo)} remaining.", flush=True)
    for idx, (shape, reg, k, m16, f1b, rounds) in enumerate(todo):
        print(f"--- [{idx+1}/{len(todo)}] {shape} {reg} k={k} m16={m16} f1b={f1b} ---", flush=True)
        run_case(shape, reg, k, m16=m16, freeze_1b=f1b, n_lift_rounds=rounds, log_path=out_log)
    print(f"Track 1 ({args.part}) finished in {time.perf_counter()-t0:.1f}s, peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
