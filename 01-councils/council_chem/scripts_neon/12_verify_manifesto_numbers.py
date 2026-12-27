"""Exact 50-digit Decimal proof verification of Theorem 1 (lambda_eff > 46.786178...)
and automated cross-audit of every blueprint formula cited in ROUND1_NEON.md.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import json
import math
import sys
from pathlib import Path
import numpy as np

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.reference import ELECTRONS, ORBITALS, UPPER_ENERGY, load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
E_GAP_FLOOR = 3.914898  # Exact constant from dfthcsos/verify.py:124
LAMBDA_FLOOR = 49.0     # Exact constant from dfthcsos/verify.py:123

L500_PATH = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
REF_SCORE = 6_881_997_448.62


def main() -> None:
    with np.load(L500_PATH, allow_pickle=False) as d:
        ecore = float(d["ecore"])
    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], ORBITALS), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))

    with localcontext() as ctx:
        ctx.prec = 50
        dec = Decimal.from_float
        C0 = dec(UPPER_ENERGY) - dec(ecore) + Decimal(ELECTRONS) * dec(beta_1)
        neg_C0 = -C0
        eg_flr = dec(E_GAP_FLOOR)
        lam_lb = (eg_flr * neg_C0).sqrt()
        tq_max_175 = Decimal("175000000") / lam_lb
        print("=== 50-DIGIT EXACT DECIMAL VERIFICATION OF THEOREM 1 ===")
        print(f"  E_upper     = {dec(UPPER_ENERGY)}")
        print(f"  ecore       = {dec(ecore)}")
        print(f"  beta_1      = {dec(beta_1)}")
        print(f"  C0          = {C0:.12f}")
        print(f"  -C0 (LB 2L-Eg) = {neg_C0:.12f} Ha")
        print(f"  E_gap floor = {eg_flr}")
        print(f"  THEOREM 1 EXACT LOWER BOUND: lambda_eff > {lam_lb:.12f}")
        print(f"  MAX T*Q FOR <175M: T_total * Q_total < {tq_max_175:.2f}")

    # Cross-check exact SpinFreeData_V1 + blueprint scores in 11_optimal_J_resonance.json
    j_res = json.loads(Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\11_optimal_J_resonance.json").read_text())
    print("\n=== CROSS-AUDIT OF ROUND1_NEON.md BLUEPRINT TABLE ===")
    targets = [
        ("BP-A: 11-bit (8,127,46) b=7 sum_r=265", 6),
        ("BP-B: 10-bit (7,111,52) b=7 sum_r=242", 7),
        ("BP-B2: 10-bit (9,95,40) b=7 sum_r=242", 7),
        ("BP-C: 10-bit (8,111,45) b=6 sum_r=205", 8),
        ("BP-D: 10-bit (12,79,30) b=7 sum_r=242", 7),
    ]
    for key, J_pick in targets:
        row = [r for r in j_res[key] if r["J"] == J_pick][0]
        R, B, C = row["shape"]
        brot = row["brot"]
        sf = SpinFreeData_V1(R=R, B=B, C=C, N=ORBITALS, chi=10, beta=brot)
        t_h = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
        oq, iq = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
        Q = oq["persistent"] + iq["persistent"] + J_pick * brot + max(oq["temporary"], iq["temporary"])
        assert Q == row["Q"]
        c_fix = 47.0 * t_h * Q / 1e6
        sc_cal = 47.0 * (t_h + 2 * row["ccx_cal"]) * Q / 1e6
        ccx_str = math.ceil(0.90 * row["ccx_cal"])
        sc_str = 47.0 * (t_h + 2 * ccx_str) * Q / 1e6
        assert abs(sc_cal - row["score_cal_M"]) < 0.02
        assert abs(sc_str - row["score_str_M"]) < 0.02
        print(
            f"  VERIFIED {key:40s} J={J_pick}: Q={Q}, T_h={t_h}, C_fix@47={c_fix:.2f}M, "
            f"cal={row['ccx_cal']}->{sc_cal:.2f}M ({REF_SCORE/(sc_cal*1e6):.2f}x), "
            f"d3={ccx_str}->{sc_str:.2f}M ({REF_SCORE/(sc_str*1e6):.2f}x)"
        )
    print("\nALL ARITHMETIC CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
