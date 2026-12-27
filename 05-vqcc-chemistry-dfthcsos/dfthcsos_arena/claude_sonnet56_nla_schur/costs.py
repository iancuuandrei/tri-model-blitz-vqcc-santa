"""Resource estimate per the official SpinFreeData_V1 model + a plain unary ANGLE_k QROM
(T_ANGLES = 2 K (A - 2) as in the baseline reference construction)."""
from __future__ import annotations

import math
import sys

from nla_common import *  # noqa: F401,F403

sys.path.insert(0, str(VERIFIERS))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402


def estimate(R, B, C, brot=7, lam_eff=49.2, qubit_cap=128):
    A = N + R * B
    n_sel = (A - 1).bit_length()
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    try:
        t_heur = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
        oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    except ValueError as ex:
        return None
    q_pers = oq["persistent"] + iq["persistent"]
    q_temp = max(oq["temporary"], iq["temporary"])
    best = None
    for J in range(1, 26):
        ang_temp = max(0, n_sel - 1)
        if n_sel + J * brot + ang_temp > qubit_cap:
            continue
        K = math.ceil(75 / J)
        t_ang = 2 * K * max(0, A - 2)
        T = t_ang + t_heur
        Q = q_pers + J * brot + max(q_temp, ang_temp)
        score = lam_eff * T * Q
        if best is None or score < best["score"]:
            best = dict(R=R, B=B, C=C, A=A, J=J, T_ang=t_ang, T_heur=t_heur, T=T, Q=Q, score=score,
                        speedup=3355599588.3 / score)
    return best


if __name__ == "__main__":
    shapes = [(65, 60, 60), (16, 24, 21), (10, 36, 34), (5, 76, 68), (1, 436, 300), (1, 576, 340), (1, 576, 480),
              (1, 640, 340), (2, 288, 180), (4, 144, 96), (8, 72, 48), (8, 90, 56), (16, 45, 24), (16, 56, 30),
              (16, 60, 24), (24, 36, 16), (32, 28, 16), (12, 76, 34), (8, 112, 56), (4, 180, 90), (4, 225, 100),
              (6, 150, 72), (2, 300, 180), (1, 948, 480)]
    for s in shapes:
        r = estimate(*s)
        if r is None:
            print(s, "infeasible cost model")
            continue
        print(f"{str(s):16s} A={r['A']:5d} RBC={s[0]*s[1]*s[2]:7d} J={r['J']:2d} T_ang={r['T_ang']:6d} T_heur={r['T_heur']:6d} "
              f"Q={r['Q']:4d} score={r['score']:.3e} unary speedup={r['speedup']:.2f}x")
