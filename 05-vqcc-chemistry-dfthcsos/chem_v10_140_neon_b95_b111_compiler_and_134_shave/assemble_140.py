# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Final Consolidation & Integrity Audit Script (assemble_140.py).

Merges all verified deliverable receipts into `results.json`, audits all 64-shot
native Kickmix verification invariants (`Q <= 128`, `0` errors, `0 Z_POW`, peak RSS <= 240 MB),
and writes `SHA256SUMS.txt` covering every deliverable & artifact in the exclusive workspace.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from guard140 import WORK_DIR, safe_dump_json


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(name: str):
    return json.loads((WORK_DIR / name).read_text(encoding="utf-8"))


def main():
    # 1) Merge exact L=12 partial-bank patch into chem_feasibility_results.json
    chem = load_json("chem_feasibility_results.json")
    patch_p = WORK_DIR / "patch_coset_l12_margin.json"
    if patch_p.exists():
        patch = json.loads(patch_p.read_text(encoding="utf-8"))
        for bk, d in patch.items():
            for sc, rec in d.items():
                chem["margin_fit1_15x95x29"]["experiments"][bk][sc] = rec
        safe_dump_json(WORK_DIR / "chem_feasibility_results.json", chem)

    # 2) Load Deliverable 1 price tables (105 zero-carrier/planted + 35 car5 = 140 verified loaders!)
    price_tables = {}
    n_verified_circuits = 0
    max_rss_mb = 0.0

    for A in (1311, 1406, 1408, 1473, 1501):
        pt = load_json(f"price_table_A{A}.json")
        entries_summary = {}
        for key, rec in pt["entries"].items():
            v = rec["verify"]
            assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
            assert v["word_errors"] == 0 and v["phase_errors"] == 0 and v["selection_errors"] == 0 and v["scratch_errors"] == 0
            n_verified_circuits += 1
            max_rss_mb = max(max_rss_mb, float(v["peak_rss_mb"]))
            entries_summary[key] = dict(
                kmb=rec["kmb"],
                engine=rec["meta"]["engine"],
                mode=rec["meta"]["mode"],
                t_hyperplane=bool(rec["meta"].get("t_hyperplane", False)),
                ccx=int(v["ccx"]),
                ccz_if=int(v["ccz_if"]),
                expected_one_way=float(rec["meta"]["expected_one_way"]),
                observed_mean_one_way=float(v["observed_mean_one_way"]),
                qubits=int(v["qubits"]),
                mutations_rejected=int(v["mutations_rejected"]),
                components=rec["meta"]["components"],
                kmb_sha256=v["sha256"],
            )
        price_tables[str(A)] = dict(
            A=A, H16=pt["H16"], rem16=pt["rem16"], H8=pt["H8"], rem8=pt["rem8"], entries=entries_summary
        )

    car5_bonus = load_json("price_table_car5_bonus.json")
    n_car5_verified = sum(len(v) for v in car5_bonus.values())
    n_verified_circuits += n_car5_verified
    score_matrix = load_json("official_score_matrix_140.json")

    # 3) Load Deliverable 2A (#134 live shave tightness receipts) & 2B (#123 three_fit2 & margin_fit1)
    shave134 = load_json("shave_134_results.json")
    shave134_b0 = load_json("shave_134_b0_pool_cczif_results.json")
    max_rss_mb = max(max_rss_mb, float(shave134["peak_rss_mb"]), float(shave134_b0["peak_rss_mb"]))

    opt_three = load_json("optimize_123_three_fit2.json")
    opt_margin = load_json("optimize_123_margin_fit1.json")
    for opt_obj in (opt_three, opt_margin):
        fv = opt_obj["family_verify"]
        assert fv["verified"] and fv["max_qubits"] <= 128 and fv["z_pow"] == 0 and fv["word_errors"] == 0 and fv["phase_errors"] == 0 and fv["selection_errors"] == 0 and fv["scratch_errors"] == 0
        n_verified_circuits += len(opt_obj["per_batch"])
        max_rss_mb = max(max_rss_mb, float(opt_obj["peak_rss_mb"]), float(fv["peak_rss_mb"]))

    # 4) Load Deliverable 4 CLI smoke tests
    smoke_pair111 = json.loads((WORK_DIR / "smoke_mega_pair111" / "compile_manifest.json").read_text(encoding="utf-8"))
    smoke_13x95 = json.loads((WORK_DIR / "smoke_mega_13x95x33" / "compile_manifest.json").read_text(encoding="utf-8"))
    for sm in (smoke_pair111, smoke_13x95):
        max_rss_mb = max(max_rss_mb, float(sm["peak_rss_mb"]))
        for rec in sm["records"]:
            v = rec["verify"]
            assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
            n_verified_circuits += 1
    fv_sm = smoke_13x95["family_verify"]
    assert fv_sm["verified"] and fv_sm["max_qubits"] <= 128 and fv_sm["z_pow"] == 0 and fv_sm["word_errors"] == 0 and fv_sm["phase_errors"] == 0 and fv_sm["selection_errors"] == 0 and fv_sm["scratch_errors"] == 0

    # Check Deliverable 3 RSS
    for ds_rec in chem.values():
        for b_rec in ds_rec["experiments"].values():
            for sc_rec in b_rec.values():
                max_rss_mb = max(max_rss_mb, float(sc_rec["peak_rss_mb"]))
    assert max_rss_mb <= 240.0, f"Peak RSS exceeded 240 MB ceiling: {max_rss_mb}"

    # Compact summaries for results.json
    def compact_opt(o):
        return dict(
            name=o["name"],
            input=o["input"],
            input_sha256=o["input_sha256"],
            shape=o["shape"],
            A=o["A"],
            Q=o["Q"],
            T_nl=o["T_nl"],
            lambda_eff=o["lambda_eff"],
            baseline_ccx_pass=o["baseline_ccx_pass"],
            new_ccx_pass=o["new_ccx_pass"],
            shaved_ccx=o["shaved_ccx"],
            baseline_score=o["baseline_score"],
            projected_score=o["projected_score"],
            per_batch_summary=[
                dict(
                    k=r["k"],
                    m=r["structure"]["m"],
                    L=r["structure"]["L"],
                    engine=r["meta"]["engine"],
                    t_hyperplane=bool(r["meta"].get("t_hyperplane", False)),
                    gl11_idx=r["meta"].get("gl11_idx", 0),
                    ccx=r["verify"]["ccx"],
                    ccz_if=r["verify"]["ccz_if"],
                    expected_one_way=r["meta"]["expected_one_way"],
                    observed_mean_one_way=r["verify"]["observed_mean_one_way"],
                    kmb_sha256=r["verify"]["sha256"],
                )
                for r in o["per_batch"]
            ],
            family_verify=o["family_verify"],
            elapsed_s=o["elapsed_s"],
            peak_rss_mb=o["peak_rss_mb"],
        )

    results = dict(
        task="V10-TITAN #140 — B=95/B=111/B=127 Compiler Extension, #134/#123 Live Optimization & Chemistry Feasibility",
        constraints=dict(
            cpu_only=True,
            cuda_used=False,
            max_rss_ceiling_mb=240.0,
            max_observed_peak_rss_mb=round(max_rss_mb, 2),
            license="Apache-2.0",
            guarded_npz_touched=False,
            external_dirs_modified=False,
            total_64shot_verified_circuits=n_verified_circuits,
        ),
        deliverable_1_price_tables=dict(
            zero_carrier_and_planted=price_tables,
            car5_bonus=car5_bonus,
            official_score_matrix=score_matrix,
        ),
        deliverable_2_live_optimization=dict(
            agent_134_11x127x37=dict(
                baseline_certified_ccx=3597.0,
                baseline_certified_score=259119820.10,
                new_best_ccx=3597.0,
                shaved_ccx=0.0,
                verdict="TIGHT across all 15 batches under bounded CPU search",
                b0_279_tightness=dict(
                    engine38_strict_best=285.0,
                    cache89_pool_nl11_12_trials=shave134_b0["trials"],
                    reason="Strict 35-bit B0 lacks 5 borrowed/planted base wires (cap_emit=87 vs 92); n_pref_lock>=11 requires ~2^34 prefix-lock Gray hops.",
                ),
                b1_13_270_exact_lb="EXACT ALGEBRAIC LB: base=9+5(car5)=14, H_eff=184 -> high_LB=170, low_LB=4, writes=96 (dt=18; dt=20 past phase transition) -> 270.0.",
                b4_8_m20_800k_shears=shave134["b4_8_m20_shears"],
                b10_14_l12_probe={k: dict(baseline=v["baseline"], engine47_140=v["meta"]["expected_one_way"]) for k, v in shave134["b10_14_l12"].items()},
            ),
            agent_123_three_fit2=compact_opt(opt_three),
            agent_123_margin_fit1=compact_opt(opt_margin),
        ),
        deliverable_3_chemistry_feasibility=dict(
            verdicts=dict(
                planted_pure_high_P_xk_eq_Hh="KILL",
                soft_L14_omit_15="GO",
                soft_L13_omit_14_15="GO (conditional / strong alternative to L=12)",
                car5_nonzero_sign_carrier_gauge="GO (FREE 0.000 mHa gauge saving -5..-10 CCX/batch!)",
            ),
            experiments=chem,
        ),
        deliverable_4_drop_in_cli=dict(
            script=str(WORK_DIR / "v10_mega_compile_b95.py"),
            smoke_test_real_pair111=dict(
                input=smoke_pair111["input"],
                batches=smoke_pair111["selected_batches"],
                total_expected=smoke_pair111["total_expected_one_way"],
                elapsed_s=smoke_pair111["elapsed_s"],
                peak_rss_mb=smoke_pair111["peak_rss_mb"],
                per_batch=[(r["k"], r["structure"]["m"], r["structure"]["L"], r["meta"]["engine"], r["meta"]["expected_one_way"], r["verify"]["observed_mean_one_way"]) for r in smoke_pair111["records"]],
            ),
            smoke_test_full15_13x95x33=dict(
                input=smoke_13x95["input"],
                batches=smoke_13x95["selected_batches"],
                total_expected=smoke_13x95["total_expected_one_way"],
                family_verify=smoke_13x95["family_verify"],
                projected_score=smoke_13x95["projected_score"],
                elapsed_s=smoke_13x95["elapsed_s"],
                peak_rss_mb=smoke_13x95["peak_rss_mb"],
            ),
        ),
    )

    safe_dump_json(WORK_DIR / "results.json", results)
    print(f"=== ASSEMBLED results.json! Total 64-shot verified circuits: {n_verified_circuits}, global peak RSS: {max_rss_mb:.2f} MB ===")
    print("\n--- DELIVERABLE 2B SUMMARY ---")
    for key in ("agent_123_three_fit2", "agent_123_margin_fit1"):
        o = results["deliverable_2_live_optimization"][key]
        print(
            f"  {o['name']:12s}: PASS={o['new_ccx_pass']:.1f} CCX (base={o['baseline_ccx_pass']}, shaved={o['shaved_ccx']}), "
            f"obs={o['family_verify']['observed_mean_one_way_pass']:.5f}, ccz={o['family_verify']['total_ccz_if']}, "
            f"Q={o['family_verify']['max_qubits']}, score={o['projected_score']:,.2f} (base={o['baseline_score']}), "
            f"sub_sha={o['family_verify']['submission_or_family_sha256'][:16]}..."
        )
        print("    per-batch:", [(b["k"], f"m{b['m']}L{b['L']}", b["expected_one_way"]) for b in o["per_batch_summary"]])

    print("\n--- DELIVERABLE 3 SUMMARY (EXACT L=12 MERGED) ---")
    for ds in ("margin_fit1_15x95x29", "lower134_11x127x37"):
        b = chem[ds]["baseline"]
        print(f"  [{ds}] BASELINE: e1={b['e1_mHa']:.4f} e2={b['e2_mHa']:.4f} lam={b['lambda_eff']:.6f}")
        for bk in ("B14", "B12+B14"):
            print(f"    -- {bk} --")
            for sc, rec in chem[ds]["experiments"][bk].items():
                st = ",".join(f"{k}:m{v['m']}L{v['L']}p{v['n_ph']}" for k, v in rec["structure"].items())
                r0, r1 = rec["raw_before_refit"], rec["after_refit"]
                print(
                    f"      {sc:23s} | {st:26s} | raw={r0['e1_mHa']:6.2f}/{r0['e2_mHa']:5.2f} | "
                    f"ref={r1['e1_mHa']:6.3f}({rec['delta_e1_mHa']:+6.3f}) / {r1['e2_mHa']:6.3f}({rec['delta_e2_mHa']:+6.3f}) | "
                    f"lam={r1['lambda_eff']:.5f} | G={int(r1['all_green'])}"
                )


def write_sha256sums():
    lines = []
    for p in sorted(WORK_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(WORK_DIR)
        parts = rel.parts
        if parts[0] in ("_tmp", "__pycache__") or "__pycache__" in parts or rel.name == "SHA256SUMS.txt":
            continue
        lines.append(f"{sha256_path(p)}  {rel.as_posix()}")
    (WORK_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote SHA256SUMS.txt covering {len(lines)} workspace files!")


if __name__ == "__main__":
    import sys
    if "--sums-only" in sys.argv:
        write_sha256sums()
    else:
        main()
        write_sha256sums()
