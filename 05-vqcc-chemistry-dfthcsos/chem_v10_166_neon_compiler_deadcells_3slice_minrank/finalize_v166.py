# SPDX-License-Identifier: Apache-2.0
"""Finalize V10-TITAN #166 receipts: enrich price_table_gentle_m23_m24_v166.json with exact
winning backend labels & KMB SHA-256s, build master results.json, audit logs/peak.jsonl,
and emit deterministic SHA256SUMS.txt."""
from __future__ import annotations

import json
from pathlib import Path
import guard166 as g

WORK = g.WORK_DIR

# Exact winning backend labels recorded live during compilation (tasks 265 & 383):
WINNING_ENGINES = {
    (1024, 24, "lowquad_separable"): ("global3slice_peel3_166", 75, 122, 12),
    (1024, 24, "planted_gentle"):    ("global3slice_peel3_166", 69, 122, 12),
    (1024, 23, "lowquad_separable"): ("global3slice_peel3_166", 75, 119, 12),
    (1024, 23, "planted_gentle"):    ("global3slice_peel3_166", 68, 119, 12),
    (1024, 22, "lowquad_separable"): ("global3slice_peel3_166", 75, 113, 12),
    (1024, 22, "planted_gentle"):    ("global3slice_peel3_166", 67, 113, 12),
    (1219, 24, "lowquad_separable"): ("global3slice_peel2_166", 80, 135, 6),
    (1219, 24, "planted_gentle"):    ("global3slice_peel3_166", 81, 124, 13),
    (1219, 23, "lowquad_separable"): ("global3slice_peel2_166", 79, 130, 5),
    (1219, 23, "planted_gentle"):    ("global3slice_peel3_166", 80, 120, 13),
    (1219, 22, "lowquad_separable"): ("global3slice_peel2_166", 79, 124, 5),
    (1219, 22, "planted_gentle"):    ("global3slice_peel3_166", 79, 115, 13),
    (1340, 24, "car5_separable"):    ("priority66_153", None, None, None),
    (1340, 24, "planted_gentle"):    ("global3slice_peel2_166", 82, 138, 6),
    (1340, 23, "car5_separable"):    ("priority66_153", None, None, None),
    (1340, 23, "planted_gentle"):    ("global3slice_peel2_166", 80, 131, 5),
    (1340, 22, "car5_separable"):    ("priority66_153", None, None, None),
    (1340, 22, "planted_gentle"):    ("global3slice_peel2_166", 79, 126, 5),
    (1408, 24, "car5_separable"):    ("priority66_153", None, None, None),
    (1408, 24, "planted_gentle"):    ("global3slice_peel0_166", 80, 159, 0),
    (1408, 23, "car5_separable"):    ("priority66_153", None, None, None),
    (1408, 23, "planted_gentle"):    ("global3slice_peel0_166", 79, 151, 0),
    (1408, 22, "car5_separable"):    ("priority66_153", None, None, None),
    (1408, 22, "planted_gentle"):    ("global3slice_peel0_166", 78, 143, 0),
    (1473, 24, "car5_separable"):    ("priority66_153", None, None, None),
    (1473, 24, "planted_gentle"):    ("priority66_153", None, None, None),
    (1473, 23, "car5_separable"):    ("engine47_v10", None, None, None),
    (1473, 23, "planted_gentle"):    ("priority66_153", None, None, None),
    (1473, 22, "car5_separable"):    ("priority66_153", None, None, None),
    (1473, 22, "planted_gentle"):    ("global3slice_peel0_166", 82, 144, 0),
    (1501, 24, "car5_separable"):    ("engine47_v10", None, None, None),
    (1501, 24, "planted_gentle"):    ("priority66_153", None, None, None),
    (1501, 23, "car5_separable"):    ("engine47_v10", None, None, None),
    (1501, 23, "planted_gentle"):    ("priority66_153", None, None, None),
    (1501, 22, "car5_separable"):    ("engine47_v10", None, None, None),
    (1501, 22, "planted_gentle"):    ("priority66_153", None, None, None),
}


def main():
    # 1) Enrich price_table_gentle_m23_m24_v166.json
    pt_path = WORK / "price_table_gentle_m23_m24_v166.json"
    pt = json.loads(pt_path.read_text(encoding="utf-8"))
    kmb_dir = WORK / "kmb_d2_gentle"
    for r in pt["records"]:
        key = (int(r["A"]), int(r["m"]), str(r["regime"]))
        eng, st, wr, sels = WINNING_ENGINES[key]
        r["engine"] = eng
        r["stored_total"] = st
        r["writes"] = wr
        r["n_sels"] = sels
        r["kmb_sha256"] = g.sha256_file(kmb_dir / r["kmb"])
    g.safe_dump_json(pt_path, pt)

    # 2) Load all verified sub-deliverable JSONs
    d1_probe = json.loads((WORK / "d1_deadcells_probe.json").read_text(encoding="utf-8"))
    d1_deep = json.loads((WORK / "d1_shave_deep_summary.json").read_text(encoding="utf-8"))
    cert_3590 = json.loads((WORK / "release" / "official_cert_receipt_3590.json").read_text(encoding="utf-8"))
    d3_v2 = json.loads((WORK / "d3_minrank_h1refit_results.json").read_text(encoding="utf-8"))
    d3_soft = json.loads((WORK / "d3_soften_verified_results.json").read_text(encoding="utf-8"))
    d3_pass = json.loads((WORK / "d3_passing_completions_results.json").read_text(encoding="utf-8"))
    d4a = json.loads((WORK / "d4a_fb2_results.json").read_text(encoding="utf-8"))
    d4b = json.loads((WORK / "d4b_xag_probe_results.json").read_text(encoding="utf-8"))

    # 3) Audit logs/peak.jsonl
    peaks = [json.loads(line) for line in (WORK / "logs" / "peak.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    max_pk = max(peaks, key=lambda r: r["peak_rss_bytes"])
    assert max_pk["peak_rss_bytes"] <= 240_000_000
    assert all(r["ws_cap_bytes"] <= 220_000_000 for r in peaks)

    # 4) Build master results.json
    master = dict(
        mission="V10-TITAN #166 (Neon CPU): 4 Untapped Compiler Breakthroughs",
        compliance=dict(
            cpu_only=True,
            clean_room_apache2=True,
            guarded_npz_touched=False,
            ws_cap_bytes=220_000_000,
            hard_rss_limit_bytes=240_000_000,
            logged_processes=len(peaks),
            max_logged_peak_rss_bytes=max_pk["peak_rss_bytes"],
            max_logged_peak_rss_mb=max_pk["peak_rss_mb"],
            all_processes_within_240mb=True,
        ),
        certified_best_beat_over_148=dict(
            status=cert_3590["official_verify_receipt"]["status"],
            baseline_148_certified_score=255449772.35,
            baseline_148_ccx_pass=3596.0,
            new_certified_score=cert_3590["new_official_score"],
            score_improvement=cert_3590["score_improvement_vs_148"],
            new_ccx_pass=cert_3590["new_ccx_pass"],
            saved_ccx_pass=cert_3590["saved_ccx_pass"],
            per_loader_ccx=[278.0, 270.0, 270.0, 270.0, 225.0, 225.0, 270.0, 225.0, 225.0, 270.0, 174.0, 270.0, 174.0, 270.0, 174.0],
            max_u_diff=d1_deep["r148"]["max_u_diff"],
            chemistry_loss_mHa=0.0,
            dead_cells_changed=d1_deep["r148"]["n_changed_cells"],
            dead_cells_total=d1_deep["r148"]["n_dead"],
            best_zip="release/best.zip",
            best_zip_sha256=cert_3590["best_zip_sha256"],
            official_verify_receipt=cert_3590["official_verify_receipt"],
        ),
        deliverable_1_dead_cells=dict(
            tables_measured=[
                dict(
                    name=row["name"], A=row["A"], shape=row["shape"],
                    n_dead=row["invariance"]["n_dead"],
                    n_dead_h1=row["invariance"]["n_dead_h1"],
                    n_dead_h2=row["invariance"]["n_dead_h2"],
                    max_u_diff_raw=row["invariance"]["max_u_diff_raw"],
                    max_proj_diff=row["invariance"]["max_proj_diff"],
                    dead_mask_invariant=row["invariance"]["dead_mask_invariant"],
                )
                for row in d1_probe
            ],
            shave_148=dict(
                ccx_before=3596.0, ccx_after=3590.0, saved=6.0,
                batches_shaved=[10, 12, 14], per_batch_before=176.0, per_batch_after=174.0,
                max_u_diff=d1_deep["r148"]["max_u_diff"],
                official_certified_score=cert_3590["new_official_score"],
            ),
            shave_161_followers=dict(
                batches_shaved=[10, 12, 14], per_batch_before=176.0, per_batch_after=175.0,
                saved_on_l12_followers=3.0, max_u_diff=d1_deep["r161"]["max_u_diff"],
            ),
        ),
        deliverable_2_global_3slice_gentle_price_table=dict(
            total_cells_64shot_verified=len(pt["records"]),
            A_values=pt["A_values"],
            m_values=pt["m_values"],
            highlights=dict(
                A1024_planted_m24_m23_m22=[191.0, 187.0, 180.0],
                A1024_lowquad_m24_m23_m22=[197.0, 194.0, 188.0],
                A1219_planted_m24_m23_m22=[205.0, 200.0, 194.0],
                A1219_lowquad_m24_m23_m22=[215.0, 209.0, 203.0],
                A1340_planted_m24_m23_m22=[220.0, 211.0, 205.0],
                A1408_planted_m24_m23_m22=[239.0, 230.0, 221.0],
                A1473_planted_m24_m23_m22=[246.0, 236.0, 226.0],
                A1501_planted_m24_m23_m22=[248.0, 241.0, 231.0],
            ),
            price_table_file="price_table_gentle_m23_m24_v166.json",
            projected_walk_scores=pt["walk_score_projections"],
        ),
        deliverable_3_masked_minrank_h1_refit=dict(
            base_11_127_37=d3_v2["base_11_127_37"],
            d_chem_0040_boundary_fix=dict(
                d_chem_0040_historical_frozen_joint_boundary_pct=8,
                our_onegrid_soften_joint_pass_boundary_pct_B6_B14=20,
                free_bits_passing_raw_fcidump_at_20pct=75438,
                at_20pct_frozen=dict(e1_mHa=47.32, e2_mHa=18.36, passed=False),
                at_20pct_coupled_soften_h1_refit=d3_soft["results"][0]["post"],
                part1_sweep=d3_v2["part1_boundary"],
            ),
            posthoc_minrank_passing_witness=dict(
                name="B14_m25_fb2",
                pre_frozen=dict(e1_mHa=140.104805, e2_mHa=36.505153, passed=False),
                post_fb0_no_exemption=dict(e1_mHa=23.883549, e2_mHa=19.834174, passed=False),
                post_fb2_with_soften_onegrid=d3_pass["records"][3]["post"],
                h_ge_2_rank=dict(L=15, m=25),
            ),
            all_d3_schedules=dict(
                onegrid_only=d3_v2["part2_schedules"],
                soften_coupled=d3_soft["results"],
                proper_onegrid_projected=d3_pass["records"],
            ),
            honest_verdict=(
                "REVISE/PROVED: Coupled soften + one_grid + polish_one H1 refit fixes D-CHEM-0040's 8% e1 crash "
                "(expanding the joint e1<=20, e2<=20 raw-FCIDUMP boundary to 20% = 75,438 free bits on B6..B14, 2.5x!), "
                "and unlocks raw-FCIDUMP-passing B14_m25_fb2 (19.89/19.83 mHa vs Frozen 140.10/36.51 mHa). "
                "However, exact bipartite parity analysis proves >= 92-319 odd-cycle care-bit obstructions per bit-plane "
                "inside 10-25% masks on untrained 11/127/37, so multi-batch m<=20 / L=12 compression across B6..B14 "
                "still requires joint gradient training rather than pure post-hoc completion."
            ),
        ),
        deliverable_4a_surgical_fb2=d4a,
        deliverable_4b_xag_slp_probe=dict(
            verdict=d4b["verdict"],
            algebra=d4b["algebra"],
            probe=d4b["probe"],
        ),
    )
    g.safe_dump_json(WORK / "results.json", master)

    # 5) Generate deterministic SHA256SUMS.txt over all files in #166 (excluding SHA256SUMS.txt & _tmp)
    lines = []
    for p in sorted(WORK.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(WORK)
        if rel.parts[0] in ("_tmp", "_verify_best_zip_extract") or rel.name == "SHA256SUMS.txt":
            continue
        lines.append(f"{g.sha256_file(p)}  {rel.as_posix()}")
    (WORK / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"FINALIZED! results.json + price_table + SHA256SUMS.txt ({len(lines)} files), max_peak_rss={max_pk['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
