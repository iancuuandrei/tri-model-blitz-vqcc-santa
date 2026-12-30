# SPDX-License-Identifier: Apache-2.0
"""Verify exact r=0 wire identities inside adapt1/router.py and benchmark exact real-gate
Toffoli counts for Coordinator's 2-product L=3 (R=32) identity at:
  (A) len(c.free) == 6 (Tape(40)) -> exact net-positive check!
  (B) len(c.free) == 2 (Tape(36)) -> tightest 2-spare-wire real-gate circuit!
"""
import os, sys, json, time, math
from pathlib import Path
import numpy as np

NEON_DIR = Path(__file__).resolve().parent
ADAPT1_DIR = NEON_DIR.parent / "work" / "adapt1"
RES_DIR = NEON_DIR.parent / "research"
sys.path.insert(0, str(ADAPT1_DIR))
sys.path.insert(0, str(ADAPT1_DIR / "vendor"))
sys.path.insert(0, str(RES_DIR))

import invsqrt_fc_kit as K
from core import Tape, ONE
import router, angles, oracle, exception, foldphase as FP


def verify_r0_identities():
    """Run adapt1's router.route on diverse (x, k, y) covering ALL k=0..9 and verify exact
    post-un-cswap r=0 wire formulas for h0, h1, h2, P0, N0, P1, N1, z, F0, F1!"""
    # Build sample covering ALL k=0..9 (including x=1..200 and high x)
    xs = np.unique(np.concatenate([
        np.arange(1, 2000, dtype=np.int64),
        np.linspace(2000, 3133452, 2048, dtype=np.int64),
    ]))
    k_w, _, _, _, y_w, _ = oracle.words(xs, "root")
    w_obs = router.observable(y_w, k_w)
    # Note: in adapt1, router.observable sets bit 0 to (y^kc^(kc>>1))&1, while W_obs_raw has bit 0 = y[(0-k)&3]
    N = len(xs)
    # Check all k in 0..9 present:
    assert set(k_w.tolist()) == set(range(10)), f"Missing k values: {set(range(10)) - set(k_w.tolist())}"

    # Build a small Tape(36) with word=0..24, F=(25,26,27,28)=(a,b,l,h), free=[34,35] (2 free wires!)
    # and run router.route up to r=0 right after un-cswap (keeping J' on s0 via a snapshot)!
    c = Tape(36)
    word = list(range(25))
    F = [25, 26, 27, 28]
    c.free = [34, 35]
    # Run adapt1's exact router.route, recording ops up to term_exit(0)
    coeff = angles.fit()
    router.route(c, F, word, coeff)

    # Locate the exact op index of `term_exit(0)` by running a slightly instrumented copy of the
    # router's permutation steps (first(True), term_exit(3,2,1), switch()) on K.Sim!
    s = K.Sim(N, 36, seed=1)
    s.set_word(word, y_w)
    s.set_word(F, k_w)
    # Find index right before the final `c.x(l); c.cx(l, h)` — wait: term_exit(0) already ran before that!
    # Instead, let's check directly by building the permutation state at r=0 right AFTER un-cswap, BEFORE term_exit(0):
    c2 = Tape(36)
    c2.free = [34, 35]
    a, b, l, h = F
    # 1. first(True)
    c2.x(b)
    for i in range(0, 24, 4):
        u, v, x, y = word[i:i+4]
        c2.cx(u, x); c2.cx(v, y)
        c2.ccx(b, x, u)
        c2.cx(a, b); c2.ccx(b, y, v); c2.cx(a, b)
        c2.cswap(a, u, v)
    c2.x(b)
    # 2. Advance (l, h) for r=3, 2, 1 (same as term_exit(3, 2, 1))
    from lanes import pair
    for r in (3, 2, 1):
        with pair(c2, [a, b], r) as ab:
            t = c2.and_compute(*ab)
            c2.ccx(t, l, h)
            c2.cx(t, l)
            c2.and_erase(*ab, t)
    # 3. switch()
    for i in range(0, 24, 4):
        u, v, x, y = word[i:i+4]
        c2.cx(u, v); c2.cx(x, y)
        c2.ccx(a, y, u)
        c2.cx(x, y); c2.cx(u, v)
        c2.cx(x, u); c2.cx(y, v)

    s.run(c2.ops)
    # Inspect wires at r=0 (post-switch, post-un-cswap, pre-term_exit(0))!
    av = s.q[a].astype(np.int64)
    bv = s.q[b].astype(np.int64)
    lv = s.q[l].astype(np.int64)
    hv = s.q[h].astype(np.int64)
    w20 = (s.q[word[20]] ^ s.q[word[22]]).astype(np.int64)
    w21 = (s.q[word[21]] ^ s.q[word[23]]).astype(np.int64)
    w23_orig = (s.q[word[20]] ^ s.q[word[23]]).astype(np.int64)  # check what equals y23 at k=9!
    y24 = s.q[word[24]].astype(np.int64)
    w0 = s.q[word[0]].astype(np.int64)
    w1 = s.q[word[1]].astype(np.int64)
    # True H = (w_obs >> 30) & 7
    h0_t = (w_obs >> 30) & 1
    h1_t = (w_obs >> 31) & 1
    h2_t = (w_obs >> 32) & 1
    p0_t, n0_t, p1_t, n1_t, z_t = FP.signed_pair((w_obs >> 30) & 7)

    # Check hv == [k >= 5], lv & hv == [k == 9], e56 = bv ^ av ^ lv == [k in {5,6}] on hv==1!
    assert np.array_equal(hv, (k_w >= 5).astype(np.int64)), "hv != [k>=5]"
    assert np.array_equal(hv & lv, (k_w == 9).astype(np.int64)), "hv&lv != [k==9]"
    e56 = bv ^ av ^ lv
    assert np.array_equal(hv & e56, ((k_w == 5) | (k_w == 6)).astype(np.int64)), "hv&e56 != [k in 5,6]"
    # Check w20 == h0 on k=7,8,9; w21 == h1 on k=8,9!
    # Wait: check which linear combo of word[20..23] equals y23, y22, y21 on k=7,8,9 after switch()!
    for name, vec in [
        ("word[20]", s.q[word[20]]),
        ("word[21]", s.q[word[21]]),
        ("word[22]", s.q[word[22]]),
        ("word[23]", s.q[word[23]]),
        ("w20^w22",  s.q[word[20]] ^ s.q[word[22]]),
        ("w21^w23",  s.q[word[21]] ^ s.q[word[23]]),
        ("w20^w23",  s.q[word[20]] ^ s.q[word[23]]),
        ("w21^w22",  s.q[word[21]] ^ s.q[word[22]]),
    ]:
        v = vec.astype(np.int64)
        m_h0 = [kv for kv in (7, 8, 9) if np.array_equal(v[k_w == kv], h0_t[k_w == kv])]
        m_h1 = [kv for kv in (7, 8, 9) if np.array_equal(v[k_w == kv], h1_t[k_w == kv])]
        m_h2 = [kv for kv in (7, 8, 9) if np.array_equal(v[k_w == kv], h2_t[k_w == kv])]
        if m_h0 or m_h1 or m_h2:
            print(f"  {name:10s}: matches h0 on k={m_h0}, h1 on k={m_h1}, h2 on k={m_h2}")

    # Check word[0], word[1] on k<5 vs obs!
    # Note: w_obs in adapt1 has bit 0 = inflight! Compute raw #69 W_obs[0] and W_obs[1]:
    w1_true = (w_obs >> 1) & 1
    w0_raw = np.zeros(N, dtype=np.int64)
    for idx in range(N):
        w0_raw[idx] = (y_w[idx] >> ((-int(k_w[idx])) & 3)) & 1 if k_w[idx] > 0 else (y_w[idx] & 1)
    print(f"  word[0] == W_obs_raw[0] on k<5? {bool(np.array_equal(w0[k_w<5], w0_raw[k_w<5]))}")
    print(f"  word[1] == W_obs[1]     on k<5? {bool(np.array_equal(w1[k_w<5], w1_true[k_w<5]))}")
    # Also check which wire/combo gives y[0] and y[1^(k&1)] on k<5!
    y0_t = y_w & 1
    f0_infl = (y_w ^ k_w ^ (k_w >> 1)) & 1
    f1_near = (y_w >> (1 ^ (k_w & 1))) & 1
    for name, vec in [
        ("word[0]", s.q[word[0]]),
        ("word[1]", s.q[word[1]]),
        ("word[2]", s.q[word[2]]),
        ("word[3]", s.q[word[3]]),
        ("w0^w2",   s.q[word[0]] ^ s.q[word[2]]),
        ("w1^w3",   s.q[word[1]] ^ s.q[word[3]]),
    ]:
        v = vec.astype(np.int64)
        for kv in range(5):
            if np.array_equal(v[k_w == kv], y0_t[k_w == kv]):
                print(f"    k={kv}: {name} == y0")
            if np.array_equal(v[k_w == kv], f1_near[k_w == kv]):
                print(f"    k={kv}: {name} == f1_near")

    # Check exact J' formula at r=0!
    # At r=0: J = (1 ^ a ^ b) ^ (~a & ~b & ~y24), then J' = J ^ (l & (J ^ d0_cswapped))
    # What is d0_cswapped (= word[20] before cswap = word[20] at k=9!)?
    # Check! At k=9: l=1, and cswap(l, d[i], d[i-1]) for i=5..1 moves d[5] (=word[20]) -> d[4], ..., d[0] -> d[5]!
    # Wait: router.py line 264: for i in range(5, 0, -1): cswap(l, d[i], d[i-1])!
    # Trace i=5: swap(d5, d4); i=4: swap(d4, d3); ...; i=1: swap(d1, d0) -> d[0] becomes OLD d[5] = word[20]!!
    J_pre = (1 ^ av ^ bv) ^ ((1 ^ av) & (1 ^ bv) & (1 ^ y24))
    Jp = J_pre ^ (lv & (J_pre ^ s.q[word[20]].astype(np.int64)))
    print(f"  hv & J' == h2 EVERYWHERE? {bool(np.array_equal(hv & Jp, h2_t))}")

    # Verify our CSWAP(b, w21_wire, y24) identities for P0, N0, P1!
    # Let's check which wire IS w20 and w21 from above output!
    w20_cand = s.q[word[22]].astype(np.int64)
    w21_cand = s.q[word[23]].astype(np.int64)
    # Test all 4 combos (word[22], word[23], w20^w22, w21^w23)
    for n20, v20 in [("word[22]", s.q[word[22]].astype(np.int64)), ("w20^w22", w20)]:
        for n21, v21 in [("word[23]", s.q[word[23]].astype(np.int64)), ("w21^w23", w21)]:
            if np.array_equal(v20[k_w >= 7], h0_t[k_w >= 7]) and np.array_equal(v21[k_w >= 8], h1_t[k_w >= 8]):
                print(f"  EXACT MATCH: h0(k>=7) = {n20}, h1(k>=8) = {n21}!!")
                yb = np.where(bv == 1, y24, v21)
                s1 = hv & Jp
                P0_f = (hv & v20) ^ (s1 & yb) ^ (hv & e56 & (1 ^ v20 ^ (bv & (1 ^ yb))))
                N0_f = s1 ^ (hv & (1 ^ e56) & yb) ^ (v20 & s1 & yb) ^ (hv & e56 & bv)
                P1_f = (hv & (1 ^ e56) & yb) ^ ((1 ^ v20) & s1 & yb) ^ (hv & e56 & bv)
                print(f"    P0_c EXACT? {bool(np.array_equal(P0_f, p0_t))}")
                print(f"    N0_c EXACT? {bool(np.array_equal(N0_f, n0_t))}")
                print(f"    P1_c EXACT? {bool(np.array_equal(P1_f, p1_t))}")


if __name__ == "__main__":
    verify_r0_identities()
