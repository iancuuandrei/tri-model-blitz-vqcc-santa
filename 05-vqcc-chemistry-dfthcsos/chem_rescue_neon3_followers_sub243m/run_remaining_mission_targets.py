# SPDX-License-Identifier: Apache-2.0
"""Sequential CPU-only runner for all remaining mission near-miss targets + L15 surgical ablations:
  1) 11/127/35 H4full (intact, ~3,547 CCX)
  2) 11/127/37 H6_5xL12 (intact ~3,499 CCX + surgical B6,B8->L15_m16 ~3,553 CCX)
  3) 11/127/37 H12_9f_mix (intact ~3,507 CCX + surgical B10->L15_m16 ~3,534 CCX)
  4) 12/111/35 B1fit_12 (intact ~3,591 CCX -> 252.50M + surgical B12,B14->L15_m16 ~3,643 CCX -> 254.48M!)
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from core_neon3 import HERE, SRC144, CompactRaw, load_table, savejson
from surgical_revive import run_surgical


def pick_best_checkpoint(raw: CompactRaw, candidates: list[Path]) -> Path:
    best_p, best_s = None, 1e9
    for p in candidates:
        if not p.exists():
            continue
        q, w, o, e = load_table(p)
        m = raw.exact_metrics(q, w, o, e)
        sc = max(m["error_1"], m["error_2"])
        print(f"  [check] {p.parent.name}/{p.name}: e1={m['error_1']*1000:.4f} e2={m['error_2']*1000:.4f} lam={m['lambda_eff']:.4f}")
        if sc < best_s:
            best_s = sc
            best_p = p
    assert best_p is not None
    return best_p


def main():
    raw = CompactRaw()
    jobs = [
        (
            "12_111_35_B1fit_12_2xL15",
            [
                SRC144 / "extensions/12_111_35_B1fit_12_regrow/step1.npz",
                SRC144 / "extensions/12_111_35_B1fit_12_relax/step1.npz",
            ],
            SRC144 / "work/12_111_35/B1fit_12/config.json",
            "12:L15_m16,14:L15_m16", 8, 420.0,
        ),
        (
            "12_111_35_B1fit_12_intact",
            [
                SRC144 / "extensions/12_111_35_B1fit_12_regrow/step1.npz",
                SRC144 / "extensions/12_111_35_B1fit_12_relax/step1.npz",
            ],
            SRC144 / "work/12_111_35/B1fit_12/config.json",
            "none", 4, 210.0,
        ),
        (
            "11_127_35_H4full_intact",
            [SRC144 / "extensions/11_127_35_H4full_relax/step3.npz", SRC144 / "work/11_127_35/H4full/scale/scale3.npz"],
            SRC144 / "work/11_127_35/H4full/config.json",
            "none", 4, 210.0,
        ),
        (
            "11_127_37_H6_5xL12_B6B8L15",
            [
                SRC144 / "extensions/11_127_37_H6_5xL12_relax/step0.npz",
                SRC144 / "extensions/11_127_37_H6_5xL12_relax/step1.npz",
                SRC144 / "extensions/11_127_37_H6_5xL12_joint/step1.npz",
            ],
            SRC144 / "work/11_127_37/H6_5xL12/config.json",
            "6:L15_m16,8:L15_m16", 7, 360.0,
        ),
        (
            "11_127_37_H6_5xL12_intact",
            [
                SRC144 / "extensions/11_127_37_H6_5xL12_relax/step0.npz",
                SRC144 / "extensions/11_127_37_H6_5xL12_relax/step1.npz",
                SRC144 / "extensions/11_127_37_H6_5xL12_joint/step1.npz",
            ],
            SRC144 / "work/11_127_37/H6_5xL12/config.json",
            "none", 4, 210.0,
        ),
        (
            "11_127_37_H12_9f_mix_B10L15",
            [
                SRC144 / "extensions/11_127_37_H12_9f_mix_relax/step1.npz",
                SRC144 / "extensions/11_127_37_H12_9f_mix_regrow/step1.npz",
            ],
            SRC144 / "work/11_127_37/H12_9f_mix/config.json",
            "10:L15_m16", 6, 300.0,
        ),
        (
            "11_127_37_H12_9f_mix_intact",
            [
                SRC144 / "extensions/11_127_37_H12_9f_mix_relax/step1.npz",
                SRC144 / "extensions/11_127_37_H12_9f_mix_regrow/step1.npz",
            ],
            SRC144 / "work/11_127_37/H12_9f_mix/config.json",
            "none", 4, 210.0,
        ),
    ]

    all_res = {}
    for label, cands, cfg_p, rel, cyc, bud in jobs:
        print(f"\n==================== {label} ====================", flush=True)
        best_start = pick_best_checkpoint(raw, cands)
        out_d = HERE / f"runs/{label}"
        res = run_surgical(label, best_start, cfg_p, out_d, raw, relax_str=rel, cycles=cyc, budget_s=bud)
        all_res[label] = dict(
            relax=rel,
            source=str(best_start),
            before=res["before"],
            after=res["after"],
            elapsed_s=res["elapsed_s"],
            peak_rss_mb=res["peak_rss_mb"],
        )
        savejson(HERE / "remaining_targets_summary.json", all_res)
        gc.collect()
    print("\nALL REMAINING TARGETS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
