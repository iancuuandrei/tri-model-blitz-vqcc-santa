# SPDX-License-Identifier: Apache-2.0
"""Assemble master results.json and clean handoff_a100/ package with SHA-256 manifest."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from guard126 import ROOT, peak_rss_bytes, save_json, sha256_file


def main() -> None:
    handoff = ROOT / "handoff_a100"
    handoff.mkdir(parents=True, exist_ok=True)

    # Copy winning clean-room T_phys trees ready to drop into A100 job_03 / job_04 topology.py!
    tree_exports = [
        ("T_phys_spectral_bal.npy", ROOT / "trees_phys" / "T_phys_spectral_bal.npy"),
        ("T_phys_pureK_log_bal.npy", ROOT / "trees_phys" / "T_phys_pureK_log_bal.npy"),
        ("T_phys_pureK_spectral_bal.npy", ROOT / "trees_phys" / "T_phys_pureK_spectral_bal.npy"),
        ("T_phys_pureK_eri_bal.npy", ROOT / "trees_phys" / "T_phys_pureK_eri_bal.npy"),
    ]
    npz_exports = [
        ("margin_rank20_122_h2i_snapped_sub19mHa.npz", ROOT / "exports_h2i" / "margin_rank20_122_deep_eq3914912_rot_dlam005.npz"),
        ("margin_106_h2i_snapped_dlam000.npz", ROOT / "exports_h2i" / "margin_106_deep_eq3914912_dlam000.npz"),
        ("margin_106_h2i_snapped_rot_dlam005.npz", ROOT / "exports_h2i" / "margin_106_deep_eq3914912_rot_dlam005.npz"),
        ("margin_106_h2i_snapped_dlam005_free_gap.npz", ROOT / "exports_h2i" / "margin_106_h2i_dlam005.npz"),
        ("champ_100_h2i_snapped_rot_dlam005.npz", ROOT / "exports_h2i" / "champ_100_eq3914912_rot_dlam005.npz"),
        ("compressed_106_h2i_snapped_dlam000.npz", ROOT / "exports_h2i" / "compressed_106_eq3914912_dlam000.npz"),
    ]

    manifest = {}
    for name, src in tree_exports + npz_exports:
        dst = handoff / name
        shutil.copyfile(src, dst)
        manifest[name] = dict(path=str(dst), sha256=sha256_file(dst), bytes=dst.stat().st_size)

    h2i_mod = handoff / "h2i_manifold_snap.py"
    manifest["h2i_manifold_snap.py"] = dict(path=str(h2i_mod), sha256=sha256_file(h2i_mod), bytes=h2i_mod.stat().st_size)

    exp1 = json.loads((ROOT / "exp1_phys_tree_results.json").read_text(encoding="utf-8"))
    exp1b = json.loads((ROOT / "exp1b_pureK_results.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROOT / "exp2_bitwidth_cap_results.json").read_text(encoding="utf-8"))
    exp3 = json.loads((ROOT / "exp3_h2i_results.json").read_text(encoding="utf-8"))
    exp3b = json.loads((ROOT / "exp3b_manifold_h2i_results.json").read_text(encoding="utf-8"))
    exp3c = json.loads((ROOT / "exp3c_deep_h2i_results.json").read_text(encoding="utf-8"))
    raw_replay = json.loads((ROOT / "raw_fcidump_replay.json").read_text(encoding="utf-8"))
    kickmix_64 = json.loads((ROOT / "official_kickmix_64shot_verification.json").read_text(encoding="utf-8"))

    peak_across_all = max(
        exp1["peak_rss_bytes"],
        exp1b["peak_rss_bytes"],
        exp2["peak_rss_bytes"],
        exp3["peak_rss_bytes"],
        exp3b["peak_rss_bytes"],
        exp3c["peak_rss_bytes"],
        raw_replay["peak_rss_bytes"],
        kickmix_64["peak_rss_bytes"],
        peak_rss_bytes(),
    )
    assert peak_across_all <= 260_000_000, f"Peak RSS exceeded 260 MB: {peak_across_all}"

    master = dict(
        seat="GRAND COUNCIL #5 · SEAT 2 (#126 · Neon Insane-Math Chemistry Specialist)",
        license="Apache-2.0",
        hardware_safety=dict(
            device="CPU_ONLY",
            cuda_visible_devices="",
            wsl_used=False,
            threads_per_blas_lib=1,
            hard_rss_cap_bytes=260_000_000,
            max_recorded_peak_rss_bytes=peak_across_all,
            max_recorded_peak_rss_MB=round(peak_across_all / 1e6, 2),
            per_script_peak_rss_MB=dict(
                exp1=round(exp1["peak_rss_bytes"] / 1e6, 2),
                exp1b=round(exp1b["peak_rss_bytes"] / 1e6, 2),
                exp2=round(exp2["peak_rss_bytes"] / 1e6, 2),
                exp3=round(exp3["peak_rss_bytes"] / 1e6, 2),
                exp3b=round(exp3b["peak_rss_bytes"] / 1e6, 2),
                exp3c=round(exp3c["peak_rss_bytes"] / 1e6, 2),
                raw_fcidump_replay=round(raw_replay["peak_rss_bytes"] / 1e6, 2),
                official_kickmix_64shot=round(kickmix_64["peak_rss_bytes"] / 1e6, 2),
            ),
        ),
        verdicts=dict(
            breakthrough_1_T_phys_spectral_tree="REVISE -> GO (as universal zero-overfit Givens tree seed for job_03/job_04; KILL as native rank-collapse mechanism)",
            breakthrough_2_bitwidth_capping="KILL (strict impossibility under 20 mHa for both unipolar and bi-polar global edge capping on FeMoCo)",
            breakthrough_3_h2i_manifold_snap="GO (immediate production drop-in: -0.65 to -0.98 mHa free e1 drop at Delta e2 == 0, verified 64-shot native Kickmix + raw FCIDUMP)",
        ),
        handoff_a100_manifest=manifest,
        breakthrough_1_summary=dict(
            continuous_e2_mHa=exp1["continuous_e2_mHa"],
            participation_ratios=exp1["participation_ratios"],
            graph_correlations=exp1["graph_correlations"],
            physical_clusters=exp1["physical_clusters"],
            exp1_all_trees_15_95_29=exp1["results_15_95_29"],
            exp1b_pureK_all_shapes=exp1b["results"],
        ),
        breakthrough_2_summary=exp2,
        breakthrough_3_summary=dict(
            exp3_initial=exp3,
            exp3b_manifold=exp3b,
            exp3c_deep=exp3c,
        ),
        raw_fcidump_replay=raw_replay,
        official_kickmix_64shot=kickmix_64,
    )
    save_json(ROOT / "results.json", master)
    print(f"Wrote results.json | max peak RSS across all scripts = {peak_across_all/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
