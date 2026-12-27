# SPDX-License-Identifier: Apache-2.0
"""Round 2, Question 1: independent phase-exact check of the #53 converter-leaf schedule (the best verified
service candidate at Q = 889).

Word-level model over GF(2^12) with explicit HMR bookkeeping: an HMR of a register holding w with outcome mask m
multiplies the phase by (-1)^<m, w>; a debt is settled when the same parity is applied again.  The model checks
the arithmetic identities and that every mask has a payer; kernel internals are taken at their ledger prices.

  s = (e + P)/d,  P = (q0 + q1)(c0 + c1),  d = 2055 (classical), two targets t0, t1 divided by s.

  stock    forward: e <- s in place (42), fresh reciprocal (57), two target products (84), restore e (42)   = 225
           return : 42 + 84 + 2 x 62 + 27 + 42                                                             = 319
  new      forward: s on a temporary (42), deferred reciprocal in place (64), two target products (84)      = 190
           return : s on a temporary (42), two target products (84), one affine quotient phase (76)        = 202

Run:  python -I -B s11_leaf_check.py [trials] [seed]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc
from fable_common import inv, mul

import random

D_CONST = 2055


def par(x):
    return bin(x).count("1") & 1


def inv0(x):
    return inv(x) if x else 0


def run(rng, force_zero=False):
    q0, q1, c0, c1, t0, t1 = (rng.randrange(4096) for _ in range(6))
    P = mul(q0 ^ q1, c0 ^ c1)
    dinv = inv(D_CONST)
    if force_zero:
        e = P                                   # s = 0: the singular input
    else:
        e = rng.randrange(4096)
        while e == P:
            e = rng.randrange(4096)
    masks = [rng.randrange(4096) for _ in range(8)]
    a, b0, b1, g, m0, m1, a2 = masks[:7]
    phase = 0
    T = dict(forward=0, ret=0)

    # ---------------- forward (e is never written)
    s = mul(dinv, e ^ P)
    T["forward"] += 42
    w = inv0(s)                                 # deferred reciprocal in place: old s measured with mask a
    T["forward"] += 64
    phase ^= par(a & s)                         # debt of the measured s ...
    phase ^= par(a & mul(dinv, e)) ^ par(a & mul(dinv, P))   # ... paid at once: Z on e, CZ network on (q, c)
    u0, u1 = mul(t0, w), mul(t1, w)             # two products into a reused temporary, old targets measured
    T["forward"] += 84
    debt_t = (b0, t0, b1, t1)                   # deferred: the old targets reappear on return
    debt_inv = (g, w)                           # reciprocal measured, mask attached to the leaf record

    # ---------------- (eight frames, rest of the converter, scan, ..., frames reversed) -- e, c untouched

    # ---------------- return
    s2 = mul(dinv, e ^ mul(q0 ^ q1, c0 ^ c1))
    T["ret"] += 42
    v0, v1 = mul(u0, s2), mul(u1, s2)           # restored targets on a temporary
    T["ret"] += 84
    phase ^= par(debt_t[0] & debt_t[1]) ^ par(debt_t[2] & debt_t[3])    # the forward debts as they were incurred
    phase ^= par(b0 & v0) ^ par(b1 & v1)        # paid by Z on the reappeared targets
    phase ^= par(m0 & u0) ^ par(m1 & u1)        # the quotient words are measured (masks m0, m1)
    phase ^= par(debt_inv[0] & debt_inv[1])     # pending reciprocal debt as incurred
    # one affine quotient phase with exponent <m0, v0/s> + <m1, v1/s> + <g, inv0(s)>
    si = inv0(s2)
    phase ^= par(m0 & mul(v0, si)) ^ par(m1 & mul(v1, si)) ^ par(g & si)
    T["ret"] += 76
    phase ^= par(a2 & s2)                       # s measured ...
    phase ^= par(a2 & mul(dinv, e)) ^ par(a2 & mul(dinv, P))            # ... and paid from e and P
    ok_value = (v0, v1) == (t0, t1)
    return ok_value, phase == 0, T


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    rng = random.Random(seed)
    bad_v = bad_p = 0
    for _ in range(trials):
        ok_v, ok_p, T = run(rng)
        bad_v += not ok_v
        bad_p += not ok_p
    assert bad_v == 0 and bad_p == 0
    print(f"== regular inputs (s != 0): {trials:,} random cases, value errors {bad_v}, phase errors {bad_p}")
    print(f"   new schedule: forward {T['forward']} T, return {T['ret']} T (static)")
    sing_v = sing_p = 0
    n_sing = 4096
    for _ in range(n_sing):
        ok_v, ok_p, _ = run(rng, force_zero=True)
        sing_v += not ok_v
        sing_p += not ok_p
    print(f"== singular input (s = 0): {n_sing} cases, value errors {sing_v}, phase errors {sing_p}")
    print("   s = 0 would mean a common factor of the two locator halves; it does not occur for distinct error positions,")
    print("   and the stock schedule loses the same data there.")
    print("\n== price check against the interim ledger (s7): leaf scalar pieces forward 183 + 42, return 334")
    stock_f, stock_r = 42 + 57 + 84 + 42, 42 + 84 + 2 * 62 + 27 + 42
    new_f, new_r = T["forward"], T["ret"]
    print(f"   stock forward {stock_f}, new {new_f}: saves {stock_f - new_f}")
    print(f"   stock return {stock_r} static (230 charged in the archived draws), new {new_r}: saves "
          f"{stock_r - new_r} static, 28 charged")
    print(f"   total: {stock_f - new_f + stock_r - new_r} static, 63 charged; width unchanged (entry 865, 12-bit temporary,")
    print("   largest nested helper request 12).")
    fc.finish(dict(trials=trials, value_errors=bad_v, phase_errors=bad_p, singular_value_errors=sing_v,
                   forward_T=new_f, return_T=new_r, static_saving=stock_f - new_f + stock_r - new_r),
              "s11_leaf_check.json")


if __name__ == "__main__":
    main()
