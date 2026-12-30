# SPDX-License-Identifier: Apache-2.0
"""Baseline verification + Near-Miss 4 (1-body shared-residue 20 vs 40 mod 2) exact CCX ROI audit."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from chem_core import (
    SRC_100,
    SRC_101,
    SRC_105,
    SRC_106,
    SRC_90,
    WS_ROOT,
    check_rss_cap,
    eval_angle_words,
    eval_metrics_from_u,
    load_table,
    mixed_rank_and_anf,
    peak_rss_bytes,
    score_from_ccx,
    spinfree_resources,
)


def run_d38_subproc(prev: np.ndarray, post: np.ndarray, carrier: bool, label: str, shots: int = 64) -> dict:
    tmp_npz = WS_ROOT / f"_tmp_d38_{label}.npz"
    tmp_json = WS_ROOT / f"_tmp_d38_{label}.json"
    np.savez(tmp_npz, prev=prev.astype(np.uint8), post=post.astype(np.uint8))
    proc = subprocess.run(
        [sys.executable, "-B", str(WS_ROOT / "compile_verify_batch.py"), "dynamic38", str(tmp_npz), str(tmp_json), "1" if carrier else "0", str(shots)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    tmp_npz.unlink(missing_ok=True)
    if proc.returncode == 0 and tmp_json.exists():
        res = json.loads(tmp_json.read_text())
        tmp_json.unlink(missing_ok=True)
        return res
    tmp_json.unlink(missing_ok=True)
    return {"error": f"rc={proc.returncode}", "stderr": proc.stderr[-400:]}


def run_baseline_checks() -> dict:
    print("=== BASELINE VERIFICATION (EXACT TILED FP64) ===", flush=True)
    out = {}

    physical_targets = [
        ("106_margin", SRC_106 / "exports/15_95_29_margin.npz"),
        ("106_compressed", SRC_106 / "exports/15_95_29_compressed.npz"),
        ("100_certified", SRC_100 / "release/submission.npz"),
        ("101_R10_L3", SRC_101 / "arms/R10_L3/result.npz"),
        ("101_best_R10_L3fit", SRC_101 / "best_submission.npz"),
        ("101_R10_B2relax", SRC_101 / "extensions/R10_B2relax/step2.npz"),
        ("90_control83", SRC_90 / "control83.npz"),
    ]
    for name, path in physical_targets:
        t = load_table(path, is_continuous_105=False)
        m = eval_angle_words(t["angle_words"], t["tree_edges"], t["W"], t["native_o"])
        m["shape"] = list(t["W"].shape)
        m["sha256"] = t["sha256"]
        m["resources"] = spinfree_resources(tuple(t["W"].shape), m["lambda_eff"])
        out[name] = m
        print(
            f"  {name:20s} shape={m['shape']} e1={m['e1_mHa']:.6f} e2={m['e2_mHa']:.6f} "
            f"lam_eff={m['lambda_eff']:.6f} green={m['all_green']}",
            flush=True,
        )

    cont_targets = [
        ("105_9_127_45", SRC_105 / "checkpoints/9_127_45.npz"),
        ("105_9_127_46", SRC_105 / "checkpoints/9_127_46.npz"),
        ("105_9_127_48", SRC_105 / "checkpoints/9_127_48.npz"),
        ("105_9_127_44", SRC_105 / "checkpoints/9_127_44.npz"),
    ]
    for name, path in cont_targets:
        t = load_table(path, is_continuous_105=True)
        m = eval_metrics_from_u(None, t["U"], t["W"], t["native_o"])
        m["shape"] = list(t["W"].shape)
        m["sha256"] = t["sha256"]
        m["resources"] = spinfree_resources(tuple(t["W"].shape), m["lambda_eff"])
        out[name] = m
        print(
            f"  {name:20s} shape={m['shape']} e_c={m['e2_mHa']:.6f} "
            f"lam_eff={m['lambda_eff']:.6f} T_nl={m['resources']['T_nl']} H16={m['resources']['H16']}",
            flush=True,
        )

    # Check mixed ranks of 15_95_29_margin across all 15 batches
    t106 = load_table(SRC_106 / "exports/15_95_29_margin.npz", is_continuous_105=False)
    batch_stats = []
    for k in range(15):
        st = mixed_rank_and_anf(t106["angle_words"], k)
        st["batch"] = k
        batch_stats.append(st)
    out["106_margin_batch_ranks"] = batch_stats
    print(f"  Peak RSS after baselines: {check_rss_cap():.1f} MB", flush=True)
    return out


def run_nm4_ccx_roi_audit() -> dict:
    """Exact real-compiler CCX ROI check for Near-Miss 4 (1-body 20 vs 40 mod 2 relations)."""
    print("\n=== NEAR-MISS 4: EXACT CCX/PASS ROI AUDIT (20 vs 40 mod 2) ===", flush=True)
    t106 = load_table(SRC_106 / "exports/15_95_29_margin.npz", is_continuous_105=False)
    q = t106["angle_words"].copy()
    A = len(q)

    # Test batch B14 (columns 70..74, prev=65..69) under 4 exact structural scenarios:
    #   S0: Original B14 (r_M8 = 30)
    #   S1: ONLY the 76 one-body rows obey mod 2 (delta LSB = 0 on rows 0..75, rows 76..1500 untouched)
    #   S2: ALL A=1501 rows obey mod 2 on B14 (delta LSB = 0 everywhere -> r_M8 = 25)
    #   S3: ALL A=1501 rows obey mod 4 on B14 (delta 2 LSBs = 0 everywhere -> r_M8 = 20)
    prev = q[:, 65:70].copy()
    post_orig = q[:, 70:75].copy()

    post_1body_only = post_orig.copy()
    post_1body_only[:76] = (post_1body_only[:76] & np.uint8(0xFE)) | (prev[:76] & np.uint8(1))

    post_all_mod2 = (post_orig & np.uint8(0xFE)) | (prev & np.uint8(1))
    post_all_mod4 = (post_orig & np.uint8(0xFC)) | (prev & np.uint8(3))

    scenarios = [
        ("orig_r30", prev, post_orig),
        ("1body_only_mod2", prev, post_1body_only),
        ("all_rows_mod2_r25", prev, post_all_mod2),
        ("all_rows_mod4_r20", prev, post_all_mod4),
    ]

    results = {}
    for label, pr, po in scenarios:
        rec = run_d38_subproc(pr, po, carrier=False, label=label, shots=64)
        results[label] = rec
        print(f"  {label:20s}: ccx={rec.get('ccx')} r_mix={rec.get('r_mix')} nq={rec.get('nq')} km={rec.get('kickmix_pass')} rss={rec.get('peak_rss_bytes',0)/1048576:.1f}MB", flush=True)

    # Also test 100_certified B1 (which HAS 5 real high-only carriers!)
    t100 = load_table(SRC_100 / "release/submission.npz", is_continuous_105=False)
    q100 = t100["angle_words"]
    pr100 = q100[:, 0:5].copy()
    po100 = q100[:, 5:10].copy()
    po100_1b = po100.copy()
    po100_1b[:76] = (po100_1b[:76] & np.uint8(0xFE)) | (pr100[:76] & np.uint8(1))
    po100_m2 = (po100 & np.uint8(0xFE)) | (pr100 & np.uint8(1))
    po100_m4 = (po100 & np.uint8(0xFC)) | (pr100 & np.uint8(3))
    res100 = {}
    for label, pr, po in [
        ("100_B1_orig_r30", pr100, po100),
        ("100_B1_1body_only_mod2", pr100, po100_1b),
        ("100_B1_all_mod2_r25", pr100, po100_m2),
        ("100_B1_all_mod4_r20", pr100, po100_m4),
    ]:
        rec = run_d38_subproc(pr, po, carrier=True, label=label, shots=64)
        res100[label] = rec
        print(f"  {label:26s}: ccx={rec.get('ccx')} r_mix={rec.get('r_mix')} nq={rec.get('nq')} km={rec.get('kickmix_pass')} rss={rec.get('peak_rss_bytes',0)/1048576:.1f}MB", flush=True)

    print(f"  Peak RSS after NM4 audit: {check_rss_cap():.1f} MB", flush=True)
    return {"A1501_106_B14": results, "A1473_100_B1": res100}


def main():
    t0 = time.perf_counter()
    baselines = run_baseline_checks()
    nm4 = run_nm4_ccx_roi_audit()
    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "baselines": baselines,
        "nm4_roi": nm4,
    }
    (WS_ROOT / "audit_baselines_nm4.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved audit_baselines_nm4.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
