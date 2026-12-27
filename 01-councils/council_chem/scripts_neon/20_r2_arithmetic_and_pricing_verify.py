"""Round 2 Script 20: Exact Official SpinFreeData_V1 Arithmetic Cross-Audit of ALL Round 2
Constructive Benchmarks, Width-Constrained ALSP Bounds, Dead-Zone Q10-DC / Q9-DC Designs,
and 3-Way Hybrid Scenarios (lam = 46.8621, 47.00, 47.50)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

SCRIPT_DIR = Path(__file__).resolve().parent
REF = 6_881_997_448.62
LAM_PUB = 46.862097009445804


def sf_score(R, B, C, brot, J, ccx, lam):
    m = SpinFreeData_V1(R, B, C, 76, 10, brot)
    op = m.outer_state_prep_qubit_cost()
    ip = m.inner_state_prep_qubit_cost()
    H = int(m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations())
    Q = int(op["persistent"] + ip["persistent"] + J * brot + max(op["temporary"], ip["temporary"]))
    s = lam * (H + 2 * ccx) * Q
    return H, Q, s / 1e6, REF / s


def main():
    d17 = json.load(open(SCRIPT_DIR / "17_r2_3plus6_breakthrough_and_cholesky_control.json"))
    d16 = json.load(open(SCRIPT_DIR / "16_r2_astra_J8_and_3way_hybrid_pricing.json"))
    d14 = json.load(open(SCRIPT_DIR / "14_r2_affine_quotient_zero_waste.json"))

    print("=== 1. EXACT OFFICIAL PRICING OF CONSTRUCTIVE ZERO-ERROR MDCP-EXACT (Script 17) ===")
    rows_c = []
    for x in d17["mdcp_3plus6_and_random_control"]:
        if x["random_table"]:
            continue
        J = x["J"]
        ccx = x["total_ccx_per_pass"]
        # Add +4 CCX exact conservative adjustment on J=8 if using 9x8 + 1x3 instead of 5x8 + 5x7
        ccx_strict = ccx + (4 if (J == 8 and x["H"] == 64 and x["L"] == 8) else 0)
        # Price on (13,127,32) and (14,127,30) and (26,127,16)
        H13, Q13, s47, r47 = sf_score(13, 127, 32, 7, J, ccx_strict, 47.0)
        _, _, s468, r468 = sf_score(13, 127, 32, 7, J, ccx_strict, LAM_PUB)
        _, _, s475, r475 = sf_score(13, 127, 32, 7, J, ccx_strict, 47.5)
        rows_c.append({
            "label": x["label"], "J": J, "w11": x["width_at_sa11"], "ccx_raw": ccx, "ccx_strict": ccx_strict,
            "H_13_32": H13, "Q_13_32": Q13,
            "M_lam4686": round(s468, 2), "M_lam4700": round(s47, 2), "M_lam4750": round(s475, 2),
            "ratio_4700": round(r47, 2),
        })
        print(f"  {x['label']:44s} J={J} w={x['width_at_sa11']:3d} ccx={ccx_strict:4d} Q={Q13} | 46.86:{s468:6.2f}M | 47.0:{s47:6.2f}M ({r47:.2f}x) | 47.5:{s475:6.2f}M")

    print("\n=== 2. EXACT 3-WAY HYBRID MILESTONE TABLE (lam=47.00 & 46.862) ===")
    scenarios = [
        ("Stage 1: Q10-DC (14,127,30 m1928) + J=7 MDCP-Exact (0-err, eps=0.10)", 14, 127, 30, 7, 7, 3070),
        ("Stage 1b: Q10-DC (13,127,32 m1856) + Neon#6-cal 4+6 (in-loop DC)", 13, 127, 32, 7, 7, 2250),
        ("Stage 2: Q10-DC (13,127,32 m1856) + J=8 Fixed-Cache 5+5 bound (eps=0.10)", 13, 127, 32, 7, 8, 1928),
        ("Stage 2b: Q10-DC (13,127,32 m1856) + J=5 ALSP 128q bound (eps=0.10)", 13, 127, 32, 7, 5, 1685),
        ("Stage 2c: Q10-DC (13,127,32 m1856) + J=5 ALSP 128q bound (eps=0.25)", 13, 127, 32, 7, 5, 1532),
        ("Stage 2d: Q10-DC (26,127,16 dead-zone) + J=5 ALSP 128q (eps=0.25)", 26, 127, 16, 7, 5, 1535),
        ("Stage 3a: Q9-DC (13,127,32 2-mask) + J=8 3+6 MDCP-Exact (eps=0.10)", 13, 127, 32, 7, 8, 1825),
        ("Stage 3b: Q9-DC (13,127,32 2-mask) + J=8 3+6 MDCP-Exact (eps=0.25)", 13, 127, 32, 7, 8, 1722),
        ("Stage 3c: Q9-DC (13,127,32 2-mask) + J=8 Fixed-Cache 4+5 bound (eps=0.25)", 13, 127, 32, 7, 8, 1096),
        ("Stage 3d: Q9-DC (13,127,32 2-mask) + J=5 ALSP 128q bound (eps=0.10)", 13, 127, 32, 7, 5, 1083),
        ("Stage 3e: Q9-DC (26,127,16 3-mask) + J=5 ALSP 128q bound (eps=0.10)", 26, 127, 16, 7, 5, 1083),
        ("Stage 3f: Q9-DC (13,127,32 2-mask) + J=5 ALSP 128q bound (eps=0.25)", 13, 127, 32, 7, 5, 1005),
    ]
    scen_out = []
    for name, R, B, C, b, J, ccx in scenarios:
        H, Q, s47, r47 = sf_score(R, B, C, b, J, ccx, 47.0)
        _, _, s468, r468 = sf_score(R, B, C, b, J, ccx, LAM_PUB)
        _, _, s475, r475 = sf_score(R, B, C, b, J, ccx, 47.5)
        scen_out.append({
            "name": name, "shape": [R, B, C], "J": J, "H": H, "Q": Q, "ccx": ccx,
            "M_4686": round(s468, 2), "M_4700": round(s47, 2), "M_4750": round(s475, 2), "ratio_47": round(r47, 2)
        })
        print(f"  {name:72s} | H={H} Q={Q} ccx={ccx:4d} | 46.86:{s468:6.2f}M | 47.0:{s47:6.2f}M ({r47:.2f}x) | 47.5:{s475:6.2f}M")

    # 3. Also check continuous e2 estimates for Q10-DC and Q9-DC shapes using Fable's 30% / 39% recovery!
    # Unshared e2 = kappa / (R * B^2), kappa_screen = 2.17e6, kappa_best = 1.90e6
    print("\n=== 3. CONTINUOUS e2 CAPACITY FORECAST FOR DEAD-ZONE Q10-DC & Q9-DC ===")
    for lbl, R, B, nd_tb, k_way in [
        ("Fable (13,127,32) Q10 mask 1856 (948 tb)", 13, 127, 948, 2),
        ("Neon (14,127,30) Q10 mask 1928 (948 tb, 0 coll)", 14, 127, 948, 2),
        ("Neon (26,127,16) Q10 dead-zone 2-mask (948 tb)", 26, 127, 948, 4),
        ("Neon (28,127,15) Q10 dead-zone 2-mask (948 tb)", 28, 127, 948, 4),
        ("Neon (13,127,32) Q9 dead-zone 2-mask (436 tb)", 13, 127, 436, 4),
        ("Neon (26,127,16) Q9 dead-zone 3-mask (436 tb)", 26, 127, 436, 8),
        ("Neon (28,127,15) Q9 dead-zone 3-mask (436 tb)", 28, 127, 436, 8),
    ]:
        # Unshared at nominal (R, B) vs unshared at same nd_tb = (nd_tb/B, B)
        rb2_nom = R * B * B
        rb2_eq_nd = nd_tb * B  # (nd_tb / B) * B^2
        rec = 0.30 if k_way == 2 else (0.39 if k_way <= 4 else 0.43)
        e_nom_scr = 2.17e6 / rb2_nom
        e_nd_scr = 2.17e6 / rb2_eq_nd
        e_est_scr = e_nd_scr - rec * (e_nd_scr - e_nom_scr)
        e_nom_bst = 1.90e6 / rb2_nom
        e_nd_bst = 1.90e6 / rb2_eq_nd
        e_est_bst = e_nd_bst - rec * (e_nd_bst - e_nom_bst)
        # If Polar-Quartimax shifts kappa by an additional 15-20% (conservative vs 1.38x on M24!)
        e_est_qm = 0.82 * e_est_bst
        print(f"  {lbl:50s} | screen:{e_est_scr:5.2f} | best:{e_est_bst:5.2f} | w/QM(-18%):{e_est_qm:5.2f} mHa")

    out_path = SCRIPT_DIR / "20_r2_audit_summary.json"
    out_path.write_text(json.dumps({"constructive": rows_c, "scenarios": scen_out}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
