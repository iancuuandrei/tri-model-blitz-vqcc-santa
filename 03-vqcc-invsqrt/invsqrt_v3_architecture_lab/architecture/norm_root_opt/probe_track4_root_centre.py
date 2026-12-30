# SPDX-License-Identifier: Apache-2.0
"""Track 4 Probe: Exact audit of NORM + ROOT + CENTRE at BOTH Q = 36 and Q = 35!
Checks:
  1. Exact per-step Toffoli counts and peak live qubits of st_root(m=7) and st_centre(m=7).
  2. Eliminating `cp` ancilla in st_root and st_centre (using `sig` and `~sig` directly -> saves -1 qubit!)
     plus direct top-bit CCX in ROOT j=0 (and CENTRE) -> peak live width <= 34/35 even WITH c.rare!
  3. Exact K.Sim verification of cp-free ROOT + CENTRE at Q = 35 (with c.rare AND without c.rare)!
  4. Check exact algebraic/carry structure of ROOT + CENTRE (bits 4..6 invariant, non-restoring centered root,
     and reverse-mode asymmetric uncompute possibilities).
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
SKIP = ARCH / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import K, Tape
import invsqrt_fc_arith as A
import root as root_mod
import norm_root as nr_mod

def add_gidney_nocp(c, sig, qsrc, tgt, direct_top=False):
    """Exact Gidney adder for src = [ONE, sig, ~sig, ~qsrc[1], ..., ~qsrc[-1], ONE, None...]
    WITHOUT allocating a separate `cp` copy of `sig`!! Saves 1 full ancilla qubit!
    Wait: at i=0: src[0]=ONE, cin=None -> c1 = tgt[0] (alias, 0 T).
          at i=1: src[1]=sig, c1=tgt[0] -> c2 = MAJ(sig, tgt[1], tgt[0]) (1 T).
          at i=2: src[2]=~sig (flip sig via X before/after!), c2 -> c3 = MAJ(~sig, tgt[2], c2) (1 T).
          at i>=3: src[i] is disjoint from sig!
    Wait: during reverse erase loop (i = n-1 down to 0):
          when i=2: _sum_into(~sig, c2, tgt[2]) and _maj_erase(sig, tgt[1], c1, c2) -> flip sig cleanly between i=2 and i=1!
          Wait: at i=3's erase: _maj_erase(src[2]=~sig, tgt[2], c2, c3) -> needs ~sig!
          At i=2's _sum_into: needs src[2]=~sig!
          At i=2's erase: _maj_erase(src[1]=sig, tgt[1], c1, c2) -> needs sig!
          At i=1's _sum_into: needs src[1]=sig!
    Let's trace! sig is ONLY flipped ONCE going up (between i=1 and i=2) and ONCE going down (between i=2's sum_into and i=2's maj_erase)!
    ZERO extra ancilla `cp`!
    """
    n = len(tgt)
    # Build src with sig at idx 1, sig (flagged inverted) at idx 2, qsrc[1:] (inverted by caller) at 3..
    src = [A.ONE, sig, sig] + list(qsrc[1:]) + [A.ONE]
    src = src + [None] * (n - len(src))
    assert len(src) == n
    # Flip qsrc[1:] (caller doesn't touch qsrc[0]=sig!)
    for w in qsrc[1:]:
        c.x(w)

    carries = [(None, "in")]
    upto = n - 1 - int(direct_top)
    for i in range(upto):
        if i == 2:
            c.x(sig)  # now wire `sig` holds ~sig for i=2!
        t, kind = A._maj_compute(c, src[i], tgt[i], carries[-1][0])
        carries.append((t, kind))
        if i == 2:
            c.x(sig)  # restore `sig` immediately!
    if direct_top:
        # src[-2] == ONE, src[-1] == None -> carry = OR(tgt[-2], carries[-1][0]) XORed into tgt[-1]!
        assert src[-2] == A.ONE and src[-1] is None
        b, d, z = tgt[-2], carries[-1][0], tgt[-1]
        c.cx(b, z)
        c.cx(d, z)
        c.ccx(b, d, z)
    for i in range(upto, -1, -1):
        if i == 2:
            c.x(sig)
        A._sum_into(c, src[i], carries[i][0], tgt[i])
        if i == 2:
            c.x(sig)
        if i >= 1:
            t, kind = carries[i]
            if i - 1 == 2:
                c.x(sig)
            A._maj_erase(c, src[i - 1], tgt[i - 1], carries[i - 1][0], t, kind)
            if i - 1 == 2:
                c.x(sig)

    for w in qsrc[1:]:
        c.x(w)

def st_root_nocp(c, X, m=7, direct_top_j0=False):
    sh = 2 * (10 - m)
    W = lambda p: X[p + sh]
    c.cx(W(2 * m), W(2 * m + 1))
    c.x(W(2 * m + 1))
    c.x(W(2 * m))
    for j in range(m - 1, -1, -1):
        tgt = [W(p) for p in range(2 * j, j + m + 3)]
        if j == m - 1:
            for t in tgt: c.x(t)
            A.add(c, [A.ONE, None, A.ONE], tgt)
            for t in tgt: c.x(t)
            continue
        sig = W(j + m + 3)
        qsrc = [W(j + m + 3 + k) for k in range(0, m - 1 - j)]
        A.frame(c, sig, tgt)
        add_gidney_nocp(c, sig, qsrc, tgt, direct_top=(direct_top_j0 and j == 0))
        A.frame(c, sig, tgt)

def st_centre_nocp(c, X, m=7, direct_top=True):
    lo = 2 * (9 - m)
    cw = X[22 - m]
    tgt = X[lo:22 - m]
    qs = [X[22 - m + t] for t in range(0, m)]
    A.frame(c, cw, tgt)
    add_gidney_nocp(c, cw, qs, tgt, direct_top=direct_top)
    A.frame(c, cw, tgt)
    for w in X[22 - m:22]:
        c.x(w)

def main():
    # 1. Measure baseline ROOT + CENTRE peak width & Toffoli cost at Q=36
    for label, Q, hold_extra in [("Q36_baseline_with_rare(27live)", 36, 5), ("Q35_with_rare(27live)", 35, 5), ("Q35_no_rare(26live)", 35, 4), ("Q34_no_rare(26live)", 34, 4)]:
        c_ref = Tape(36)
        X = list(range(22))
        _held = c_ref.alloc(hold_extra)  # simulate F[0..3] (+ c.rare)
        c_ref.tag("ROOT")
        p0 = len(c_ref.ops)
        root_mod.st_root(c_ref, X, 7)
        p1 = len(c_ref.ops)
        c_ref.tag("CENTRE")
        root_mod.st_centre(c_ref, X, 7)
        p2 = len(c_ref.ops)
        ref_rt = c_ref.toffolis_exp(c_ref.ops[p0:p1])
        ref_ct = c_ref.toffolis_exp(c_ref.ops[p1:p2])
        if label.startswith("Q36"):
            print(f"[Baseline] ROOT={ref_rt:.2f} T, CENTRE={ref_ct:.2f} T, peak_Q={c_ref.peak}")

        # Now test nocp + direct_top at width Q!
        c = Tape(Q)
        X = list(range(22))
        _h = c.alloc(hold_extra)
        c.tag("ROOT")
        q0 = len(c.ops)
        st_root_nocp(c, X, 7, direct_top_j0=(Q <= 35))
        q1 = len(c.ops)
        c.tag("CENTRE")
        st_centre_nocp(c, X, 7, direct_top=True)
        q2 = len(c.ops)
        rt = c.toffolis_exp(c.ops[q0:q1])
        ct = c.toffolis_exp(c.ops[q1:q2])
        # Also mirror (reverse!)
        rev_ops = c.rev(c.ops[q0:q2])
        rt_rev = c.toffolis_exp(c.rev(c.ops[q0:q1]))
        ct_rev = c.toffolis_exp(c.rev(c.ops[q1:q2]))
        print(f"[nocp {label:30s}] ROOT={rt:.2f}+{rt_rev:.2f}={rt+rt_rev:.2f} T, "
              f"CENTRE={ct:.2f}+{ct_rev:.2f}={ct+ct_rev:.2f} T, peak_Q={c.peak} (<= {Q}: {c.peak <= Q})")

        # Exact K.Sim comparison against baseline on 4096 random normalized n in [2^20, 2^22)!
        rng = np.random.default_rng(123)
        ns = np.concatenate([
            np.arange(1 << 20, (1 << 20) + 512, dtype=np.int64),
            np.arange((1 << 22) - 512, 1 << 22, dtype=np.int64),
            rng.integers(1 << 20, 1 << 22, size=3072, dtype=np.int64),
        ])
        s_ref = K.Sim(len(ns), 36, seed=7)
        s_ref.set_word(range(22), ns)
        s_ref.run(c_ref.ops)
        for seed in (11, 22, 33):
            s = K.Sim(len(ns), Q, seed=seed)
            s.set_word(range(22), ns)
            s.run(c.ops)
            assert np.array_equal(s.get_word(range(22)), s_ref.get_word(range(22))), "Forward data mismatch!"
            assert np.all(s.sign == 0), "Forward sign mismatch!"
            if not np.all(s.q[22:, :] == 0):
                dirty = [w for w in range(22, Q) if np.any(s.q[w, :] != 0)]
                raise AssertionError(f"Forward scratch dirty on wires {dirty}! peak={c.peak}")
            # Now run reverse!
            s.run(rev_ops)
            assert np.array_equal(s.get_word(range(22)), ns), "Reverse restore mismatch!"
            assert np.all(s.sign == 0), "Reverse sign mismatch!"
            assert np.all(s.q[22:, :] == 0), "Reverse scratch dirty!"
        print(f"    -> K.Sim 3-seed x 4096 FWD+REV PASS (0 bit, 0 scratch, 0 sign errs)!", flush=True)

    # 2. Check exact low-bit properties of ROOT + CENTRE (bits 4, 5, 6, 7)!
    print("\n=== Checking exact algebraic identities of ROOT+CENTRE outputs ===", flush=True)
    rng = np.random.default_rng(42)
    ns = rng.integers(1 << 20, 1 << 22, size=20000, dtype=np.int64)
    q = (np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int64)) >> 3
    # Fix any float rounding edge
    while np.any((8 * q) ** 2 > ns): q = np.where((8 * q) ** 2 > ns, q - 1, q)
    while np.any((8 * (q + 1)) ** 2 <= ns): q = np.where((8 * (q + 1)) ** 2 <= ns, q + 1, q)
    delta = ns - (8 * q + 4) ** 2
    d_u = delta & ((1 << 15) - 1)
    # Check bits 4, 5, 6 of delta vs n!
    n4 = (ns >> 4) & 1; n5 = (ns >> 5) & 1; n6 = (ns >> 6) & 1
    assert np.array_equal((d_u >> 4) & 1, n4 ^ 1)
    assert np.array_equal((d_u >> 5) & 1, n5 ^ (1 ^ n4))
    assert np.array_equal((d_u >> 6) & 1, n6 ^ ((1 ^ n4) & (1 ^ n5)))
    print("  VERIFIED: delta[4..6] depend ONLY on n[4..6] (0 dependence on q!):")
    print("    delta[4] = n[4] ^ 1")
    print("    delta[5] = n[5] ^ ~n[4]")
    print("    delta[6] = n[6] ^ (~n[4] & ~n[5])")
    # Check bit 7 of (8q+4)^2!
    sq = (8 * q + 4) ** 2
    assert np.all((sq & 0x7F) == 16)
    q0 = q & 1; q1 = (q >> 1) & 1
    assert np.array_equal((sq >> 7) & 1, q0 ^ q1)
    print("  VERIFIED: (8q+4)^2 mod 256 == 16 + 128*(q0 ^ q1)!!")
    # Check if j=0 and CENTRE can avoid 1 carry on bit 6?!
    # At entry of st_centre:
    #   r_0 = ns - (8*(q + cw))^2 where cw = [ns < (8*q + 8)^2]?? Let's check exact cw!
    c_r = Tape(36)
    X = list(range(22))
    c_r.tag("ROOT")
    root_mod.st_root(c_r, X, 7)
    sr = K.Sim(len(ns), 36, seed=1)
    sr.set_word(range(22), ns)
    sr.run(c_r.ops)
    r_nr = sr.get_word(range(6, 16)).astype(np.int64)  # W(0..9) = X[6..15]
    cw = sr.q[15, :].astype(np.int64)
    q_stored = sr.get_word(range(15, 22)).astype(np.int64) ^ 127
    # Wait: W(t + m + 2) for t=0..6 is W(9..15) = X[15..21]!
    assert np.array_equal(q_stored, q - 128)
    print(f"  WAIT A SECOND! cw = X[15] == ~q0! Check: {np.array_equal(cw, 1 ^ q0)}")
    # Wait: X[15] is BOTH r_nr's top sign bit AND ~q0!!
    # Check exact relation between r_nr and delta!
    # r_nr is 10-bit signed on X[6..15], representing (ns >> 6) - (q + cw)^2?? Let's check!
    r_nr_signed = np.where(r_nr >= 512, r_nr - 1024, r_nr)
    val_r0 = (r_nr_signed << 6) | (ns & 63)
    diff0 = val_r0 - (ns - (8 * (q + cw)) ** 2)
    print(f"  Check val_r0 == ns - (8*(q+cw))^2: all_zero={np.all(diff0 == 0)}, uniq={np.unique(diff0)[:5]}")
    # What is val_r0 - delta?
    # delta = ns - (8q+4)^2 = val_r0 + (8*(q+cw))^2 - (8q+4)^2
    #   if cw == 0: val_r0 - (64*q + 16)
    #   if cw == 1: val_r0 + (64*q + 48)
    d_check = np.where(cw == 0, val_r0 - (64 * q + 16), val_r0 + (64 * q + 48))
    assert np.array_equal(d_check, delta)
    print("  VERIFIED exact st_centre formula: delta = r0 + (64q+48 if cw else -(64q+16))")
    # CHECK: In st_root j=0, what was added?
    # Before j=0, after j=1, we had r_1 = ns - (8*(q_hi + cw1))^2 where q_hi = q & ~1!
    # Wait: (q_hi + 1)^2 = (q + cw)^2!! Wait:
    # q_hi = q & ~1 (even!).
    # If q0 == 0 (cw == 1): q + cw = q_hi + 1!
    # If q0 == 1 (cw == 0): q + cw = q_hi + 1!
    # WHOA!! STOP EVERYTHING!!
    # q + cw IS ALWAYS EQUAL TO (q & ~1) + 1 = q | 1!!
    assert np.array_equal(q + cw, (q | 1))
    print("  *** HOLY COW!! (q + cw) == (q | 1) ALWAYS!! ***")
    print("  That means r0 = ns - (8*(q|1))^2 ALWAYS (INDEPENDENT of q0!!),")
    print("  and q0 = [r0 >= 0] = ~r0_sign, and delta = r0 + (-1)^(q0) * (64*(q|1) - 16)!!")
    d_check2 = np.where(q0 == 1, r_nr_signed * 64 + (ns & 63) - (64 * (q | 1) + 16),
                                 r_nr_signed * 64 + (ns & 63) + (64 * (q | 1) - 16))
    # Wait: when q0 == 1: q = q|1, so delta = r0 - (64*(q|1) + 16)
    #       when q0 == 0: q = (q|1) - 1, so 64q + 48 = 64*(q|1) - 16!
    assert np.array_equal(d_check2, delta)
    print("  VERIFIED: delta = r0 - (64*(q|1) + 16) if q0==1 else r0 + (64*(q|1) - 16)!!")

if __name__ == "__main__":
    main()
