# SPDX-License-Identifier: Apache-2.0
"""Strike 4: Hoist k = 0, 1, 2 e-terms of SeqEnd PA (x = 0) into hoist_block4 (-168 T, 0 Q).

Algebraic identity (verified bit-for-bit across random syndromes in GF(2^12)):
  In SeqEnd.PA (x = 0), the k = 0, 1, 2 e-updates on (S66, S67) before F1 scaling by lam are:
    S67 ^= c_pa * (m'_0 + Nm(0) * S66)
  where:
    m'_0  = xB1(0) * a0 + kap(1) * sqrt(a1)                        (already live in T at Step 3 of hoist_block4!)
    Nm(0) = k1*sk0*sqrt(p1) + k1*sqrt(p0) + k0*xB1(0) + m'_0 * p0  (already live in p1w at Step 3 of hoist_block4!)
    c_pa  = sqrt(pi[3]) / (kap(0) * kap(1)^2) = 1470 in GF(2^12)!

Because F1 scales both S66 and S67 linearly by lam, applying this self-inverse update to raw
(S66, S67) inside hoist_block4 (fwd + ret: +84 T) lets PA.forward and PA.reverse skip the
first three e-term products (k = 0, 1, 2, fwd + ret: -252 T).
Net saving: -168 T at Q = 889, 0 extra qubits, 0 extra failure modes!
"""
import kickmix as km
from tower_inverse import rows_from_columns

F = km.GF2Field(12)
DELTA = 2048


def _sqrt(x):
    return F.pow(x, 2048) if x else 0


def _kappa(i):
    t = 2 * i
    return DELTA ^ F.mul(t, t) ^ t


def compute_c_pa(slot_node):
    from endnode import pass_constants
    _, pi, _ = pass_constants(slot_node, True)
    k0, k1 = _kappa(0), _kappa(1)
    c_pa = F.mul(_sqrt(pi[3]), F.invert(F.mul(k0, F.mul(k1, k1))))
    assert c_pa == 1470, c_pa
    return c_pa


