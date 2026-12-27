# SPDX-License-Identifier: Apache-2.0
"""Score model over (R, B, C, brot, J) with lambda_eff pinned near its universal floor.

Uses the official SpinFreeData_V1 cost model (read-only import) for the heuristic part.
ANGLES Toffolis are not determined by the shape alone; they are modelled from the
certified public full-XOR loaders (3,398 CCX/pass at A = 1,219 rows, J = 5, brot = 7,
15 circuits of 35 output bits) as  T_ang = 2 * K * c0 * (A/1219)^alpha * (J*brot/35)^beta,
with alpha in {0.5, 1.0} as optimistic/pessimistic row scaling (beta = 0.5).
"""
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "costs_prepare", RF.VERIFIERS / "dfthcsos" / "scoreinfra" / "costs_prepare.py")
cp = importlib.util.module_from_spec(spec)
sys.modules["costs_prepare"] = cp
spec.loader.exec_module(cp)

N = 76
LEFF_FLOOR = 46.78617959252637
LEFF_PUBLIC = 46.862097009445804
ANG_PASS_PUBLIC = 3398.0  # certified winner (chem_astra_break_251m_fullxor)
ROWS_PUBLIC = N + 9 * 127


def heuristic(R, B, C, brot):
    m = cp.SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    T = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
    return dict(T=T, outer=m.outer_state_prep(), inner=m.inner_state_prep(), givens=m.givens_rotations(),
                pers=oq["persistent"] + iq["persistent"], temp=max(oq["temporary"], iq["temporary"]),
                inner_temp=iq["temporary"], outer_temp=oq["temporary"])


def angles(R, B, J, brot, alpha, beta=0.5):
    A = N + R * B
    K = math.ceil(75 / J)
    per = (ANG_PASS_PUBLIC / 15) * (A / ROWS_PUBLIC) ** alpha * (J * brot / 35) ** beta
    sel = math.ceil(math.log2(A))
    return 2 * K * per, A, sel


def score(R, B, C, brot, J, alpha, leff=LEFF_PUBLIC, ang_temp=82):
    h = heuristic(R, B, C, brot)
    Ta, A, sel = angles(R, B, J, brot, alpha)
    T = h["T"] + Ta
    Q = h["pers"] + J * brot + max(h["temp"], ang_temp)
    return dict(R=R, B=B, C=C, brot=brot, J=J, rows=A, T_heur=h["T"], inner=h["inner"], T_ang=round(Ta),
                T=round(T), Q=Q, score=leff * T * Q)


if __name__ == "__main__":
    base = heuristic(9, 127, 45, 7)
    print("public (9,127,45,7):", base)
    ref_s = 46.862097009445804 * 13218 * 405
    print("public winner score check: %.0f" % ref_s)
    rows = []
    for R, B, C in itertools.product([6, 7, 8, 9, 10, 11, 12], [63, 79, 95, 111, 127, 143, 159], [30, 35, 40, 45, 50, 55, 60]):
        for alpha in (0.5, 1.0):
            s = score(R, B, C, 7, 5, alpha)
            s["alpha"] = alpha
            rows.append(s)
    out = RF.ROOT / "runs" / "a4_shapes.json"
    json.dump(rows, open(out, "w"), indent=0)
    # print a compact table for alpha = 0.75 midpoint (geometric of the two)
    print("\nR   B   C | rows  T_heur inner  T_ang(a=.5/1)  Q  | score(M) a=.5 / a=1   (lambda_eff = public 46.862)")
    for R, B, C in [(9, 127, 45), (9, 127, 40), (9, 111, 45), (9, 111, 40), (9, 95, 45), (8, 127, 45), (8, 127, 50),
                    (8, 111, 50), (10, 111, 40), (10, 95, 40), (9, 63, 45), (12, 63, 34), (8, 143, 44), (7, 127, 58),
                    (9, 79, 45), (6, 127, 60), (10, 127, 36), (11, 95, 33)]:
        a = score(R, B, C, 7, 5, 0.5)
        b = score(R, B, C, 7, 5, 1.0)
        print("%-3d %-3d %-3d| %5d %6d %5d  %5d/%5d   %3d | %7.2f / %7.2f" % (
            R, B, C, a["rows"], a["T_heur"], a["inner"], a["T_ang"], b["T_ang"], a["Q"], a["score"] / 1e6, b["score"] / 1e6))
    # brot / J variations for the public shape
    print("\nbrot J | T_heur  Q   score(M) a=0.5 (same lambda_eff)")
    for brot in (6, 7, 8):
        for J in (3, 4, 5, 6, 7):
            a = score(9, 127, 45, brot, J, 0.5)
            print("%4d %d | %6d %4d %8.2f" % (brot, J, a["T_heur"], a["Q"], a["score"] / 1e6))
