# SPDX-License-Identifier: Apache-2.0
"""Assemble canonical results.json for V9-TITAN #117 from all verified experimental outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos")
M_FILE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_105_gpu_lm_shape_strike\M.npy")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_json(name: str) -> dict:
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def main() -> None:
    t1 = load_json("test1_results.json")
    t2a = load_json("test2_batch_9_127_48_11_127_37_15_95_29.json")
    t2b = load_json("test2_batch_13_127_32_15_127_29_16_127_28_18_95_25.json")
    t3 = load_json("test3_results.json")
    t3_1b = load_json("test3_1body_exact.json")
    t4_p1 = load_json("test4_part1_results.json")
    t4_d16 = load_json("test4_deep16_results.json")
    t4_aud = load_json("test4_audit_all_results.json")

    rss_entries = []
    max_rss = 0
    if (WORK / "rss.log").is_file():
        for line in (WORK / "rss.log").read_text(encoding="utf-8").splitlines():
            toks = line.split()
            if toks:
                b = int(toks[0])
                max_rss = max(max_rss, b)
                rss_entries.append({"peak_bytes": b, "cmd": " ".join(toks[1:])})

    # Clean up Test 3 (note: test3_results.json ran with #105 H2_I offset bug on 1-body;
    # exact verified 1-body results live in test3_1body_exact.json and test4_part1_results.json!)
    test3_tree_summary = {}
    for sh, info in t3["shapes"].items():
        test3_tree_summary[sh] = {
            "source_path": info["source_path"],
            "source_sha256": info["source_sha256"],
            "continuous_e2_mHa": info["continuous_e2_mHa"],
            "best_106_107_tree": info["best_106_107_tree"],
            "sa_tree_start": info["sa_tree_start"],
            "sa_tree_raw_loss": info["sa_tree_raw_loss"],
            "sa_loss_reduction_pct_vs_106_107": info["sa_loss_reduction_pct_vs_106_107"],
            "physics_comparison": info["physics_comparison"],
            "tree_losses": info["tree_losses"],
        }

    # Build concise summary table of all Test 2 + Test 4 grouped 6-bit physics results
    grouped_physics_summary = []
    for rec in t2a["records"] + t2b["records"]:
        fname = rec["npz_file"]
        aud = t4_aud["raw_fcidump_replay"].get(fname)
        grouped_physics_summary.append({
            "label": rec["label"],
            "shape": rec["shape"],
            "D": rec["shape"][0] * rec["shape"][1],
            "init": rec["init"],
            "tree": rec["tree"],
            "round_mHa": round(rec["round_mHa"], 6),
            "baseline_mHa": round(rec["baseline_mHa"], 6),
            "final_psd_mHa": round(rec["final_psd_mHa"], 6),
            "signed_grouped_mHa": round(rec["signed_grouped"]["signed_grouped_mHa"], 6),
            "signed_grouped_tight": aud.get("signed_grouped_tight") if aud else None,
            "two_supergroup_mHa": round(rec["span_bounds"]["two_supergroup_mHa"], 6),
            "one_group_span_mHa": round(rec["span_bounds"]["one_group_span_mHa"], 6),
            "raw_fcidump_e2_mHa": aud["raw_fcidump_e2_mHa"] if aud else None,
            "max_M_diff": aud["max_abs_diff_vs_M_npy"] if aud else None,
            "npz_file": fname,
            "npz_sha256": rec["npz_sha256"],
        })

    # Add deep convergence entries (+80 extra sweeps -> 108/110 total sweeps)
    for deep_rec in (t4_p1["deep_11_127_37"], t4_d16):
        fname = deep_rec["output_npz"]
        aud = t4_aud["raw_fcidump_replay"].get(fname)
        grouped_physics_summary.append({
            "label": deep_rec["label"] + "_deep110",
            "shape": deep_rec["shape"],
            "D": deep_rec["shape"][0] * deep_rec["shape"][1],
            "init": f"deep_+80_sweeps_from_{deep_rec['input_npz']}",
            "start_mHa": deep_rec["start_mHa"],
            "final_psd_mHa": deep_rec["final_psd_mHa"],
            "signed_grouped_mHa": round(deep_rec["signed_grouped"]["signed_grouped_mHa"], 6),
            "signed_grouped_tight": aud.get("signed_grouped_tight") if aud else None,
            "two_supergroup_mHa": round(deep_rec["span_bounds"]["two_supergroup_mHa"], 6),
            "one_group_span_mHa": round(deep_rec["span_bounds"]["one_group_span_mHa"], 6),
            "raw_fcidump_e2_mHa": aud["raw_fcidump_e2_mHa"] if aud else None,
            "max_M_diff": aud["max_abs_diff_vs_M_npy"] if aud else None,
            "trace": deep_rec["trace"],
            "npz_file": fname,
            "npz_sha256": deep_rec["output_sha256"],
        })

    pins = {
        "M_npy_sha256": sha256_file(M_FILE),
        "official_verify_py_sha256": sha256_file(VERIFIER_ROOT / "verify.py"),
        "official_circuits_py_sha256": sha256_file(VERIFIER_ROOT / "scoreinfra" / "circuits.py"),
        "official_costs_prepare_py_sha256": sha256_file(VERIFIER_ROOT / "scoreinfra" / "costs_prepare.py"),
        "official_dfthc_math_py_sha256": sha256_file(VERIFIER_ROOT / "scoreinfra" / "dfthc_math.py"),
        "official_reference_py_sha256": sha256_file(VERIFIER_ROOT / "scoreinfra" / "reference.py"),
        "fcidump_sha256": "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd",
        "fixed_shifts_sha256": "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87",
    }

    payload = {
        "mission": "V9-TITAN #117 — Forensic Repair of #113 & #107 brot=6 on B=127/B=95 + J=6 13-Loader Architecture & Exact Verifier Audit",
        "license": "Apache-2.0",
        "verdict": {
            "overall": "KILL (grouped brot=6 chemistry for GPU/submission escalation)",
            "compiler_subverdict": "VERIFIED BREAKTHROUGH (brot=6, J=6 13-loader 36-bit architecture is 100% verifier-legal and beats 244.3M SOTA uncoded on A<=1,501: 243.87M on 9/127/48, 243.93M on 15/95/29; however J=6 hits 2-AND cliff for A>=1,786)",
            "physics_subverdict": "HARD WALL CONFIRMED (KILL): B=127 substantially repairs #113's B<=63 blind spot (9/127/48: 109.44 mHa, 11/127/37: 87.68 mHa deep, 15/127/29: 84.19 mHa, 16/127/28: 74.89 mHa deep vs #113's 124.74 mHa), yet even D=2,032 (16/127/28, A=2,108) hits a hard grouped 6-bit asymptote at 74.89 mHa PSD (61.33 mHa signed floor), 3.74x above the 20 mHa gate.",
            "one_body_subverdict": "RAZOR-THIN / TREE-CONFLICTED: deep 90-wave SHL 6-bit 1-body passes 20 mHa ONLY on 11/127/37 ideal 7-bit h1_prime with #88 sixbit tree (19.8356 mHa) and FAILS on 2-body-optimized SA tree (20.7036 mHa), 9/127/48 (20.9634 mHa), and 15/95/29 (22.0736 mHa).",
            "global_brot_verifier_rule": "brot is strictly global across 1-body and 2-body in dfthcsos/scoreinfra/circuits.py (non-uniform 1-body/2-body precision is NOT permitted).",
        },
        "hardware_and_safety": {
            "cpu_only": True,
            "wsl_used": False,
            "kaggle_uploads": 0,
            "guarded_npz_touched": False,
            "peak_rss_bytes": max_rss,
            "peak_rss_mb": round(max_rss / 1e6, 2),
            "rss_cap_bytes": 300_000_000,
            "rss_log": rss_entries,
        },
        "pins": pins,
        "test1_verifier_and_loaders": {
            "verifier_audit": t1["verifier_audit"],
            "atlas_lam47": t1["atlas_lam47"],
            "synth_loaders_64shot": t1["synth_loaders_64shot"],
            "dense_projections_lam47": t1["dense_projections_lam47"],
        },
        "test2_and_test4_grouped_6bit_physics": grouped_physics_summary,
        "test3_tree_topology": test3_tree_summary,
        "test3_and_test4_one_body_6bit": {
            "standard_22wave_shl": t3_1b,
            "deep_90wave_shl": t4_p1["one_body_deep6"],
        },
        "raw_fcidump_replay_receipts": t4_aud["raw_fcidump_replay"],
    }

    out_path = WORK / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes), max_rss={max_rss/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
