#!/usr/bin/env python3
"""Deep verification of DIV1 j=6,7 affine carry/wire-free identities, ROOT j=6 reachability,
and cross-row quadratic carry checks."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from build import make, simplify
from oracle import config
from prefix import solve
import front, bm, folded, scale


def packed(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8)), "little")


def make_sample():
    n = 3133452
    x = np.r_[
        np.arange(1, 513),
        np.linspace(513, n, 2048, dtype=np.int64),
        np.random.default_rng(123).integers(1, n + 1, 2048),
        [4 ** j + d for j in range(1, 11) for d in (-1, 0, 1)],
        [521286],
    ]
    return np.unique(x[(x >= 1) & (x <= n)])


def check_root_j6():
    """Check if ROOT j=6 (4-bit subtract 5 on X[18..21]) can be done with < 2 Toffolis on reachable states!"""
    # After NORM, (X[21], X[20]) != (0, 0).
    # In st_root: cx(20, 21); x(21); x(20) maps:
    # (x21, x20) in {(0,1),(1,0),(1,1)} -> {(0,0),(0,1),(1,0)} (so (x21,x20) != (1,1)).
    # Then j=6 flips tgt=[18,19,20,21], adds 5, flips back => subtracts 5 mod 16!
    print("=== ROOT j=6 (subtract 5 mod 16 on 12 reachable 4-bit inputs) ===")
    for val in range(12):  # 0..11 because (x21,x20) != (1,1)
        out = (val - 5) & 15
        # Notice bit 0: out0 = val0 ^ 1 (linear)
        # bit 1: out1 = val1 ^ (~val0) (linear!) -> WAIT: (val - 5): -5 = 11 = 1011!
        # bit 0: val0 ^ 1
        # carry0 (borrow0): ~val0 (when adding 11=1011: bit0=1, c1 = val0!)
        # bit 1: val1 ^ 1 ^ val0 (LINEAR! Wait: 0b1011 has bit1=1!)
        # Check! In root.py: tgt flipped -> ~val + 5 -> flipped:
        # ~((~val + 5) & 15) = (val - 5) & 15!
        # Wait: ~val = 15 - val, so ~val + 5 = 20 - val = 4 - val (mod 16), ~ = 15 - (4 - val) = val + 11 = val - 5 (mod 16)!
        # Let's check algebraic degree of each output bit of (val - 5) mod 16 on val in 0..11!
        pass
    vals = np.arange(12)
    outs = (vals - 5) & 15
    for b in range(4):
        y = (outs >> b) & 1
        # Check if affine in bits 0..3
        cols = [packed((vals >> i) & 1) for i in range(4)] + [packed(np.ones(12))]
        sol = solve(cols, packed(y))
        print(f"  out bit {b}: affine={sol is not None}, sol={sol}")
    # Bit 2 = val2 ^ (val0 | val1)? Wait: check degree of bits 2 and 3!
    # Bit 2: out2 = val2 ^ 0 ^ carry2, where carry2 = MAJ(1, val1, val0) = val0 | val1 -> degree 2 (1 AND)!
    # Bit 3: out3 = val3 ^ 1 ^ carry3, where carry3 = val2 & (val0 | val1) -> degree 3!
    # Wait: on val in 0..11, val3 & val2 == 0! Does that simplify bit 3?
    # Check if out3 ^ val3 is degree <= 2 on val in 0..11!
    y3 = ((outs ^ vals) >> 3) & 1
    b0, b1, b2, b3 = [(vals >> i) & 1 for i in range(4)]
    # Test all quadratic monomials
    qcols = [packed(np.ones(12))] + [packed(v) for v in (b0, b1, b2, b3)]
    qnames = ["1", "b0", "b1", "b2", "b3"]
    for i in range(4):
        for j in range(i + 1, 4):
            qcols.append(packed(((vals >> i) & 1) & ((vals >> j) & 1)))
            qnames.append(f"b{i}*b{j}")
    sol3 = solve(qcols, packed(y3))
    print(f"  out3 ^ val3 quadratic on 0..11? {sol3 is not None} -> {[qnames[k] for k in range(len(qnames)) if sol3 and (sol3>>k)&1]}")
    # Wait: out3 ^ val3 = 1 ^ (b2 & (b0 | b1)) = 1 ^ b2*b0 ^ b2*b1 ^ b2*b0*b1 -> degree 3 even on 0..11 (since b2=1, b3=0 has all 4 (b0,b1)!)
    # So bit 2 needs 1 AND (c2 = b0 | b1), bit 3 needs 1 CCX (b2 & c2) -> 2 Tof is exact minimum!


def check_div1_j6_j7_exact():
    """Verify the exact algebraic identities of DIV1 j=6 and j=7 pre-add target bits & carries,
    and also check whether c4 of j=7 has a quadratic formula at j=6!"""
    x = make_sample()
    ns = len(x)
    one = packed(np.ones(ns, dtype=bool))

    c = front.Tape(36)
    c.variant = "root"
    F, d, v = front.front_start(c)

    # Simulate up to end of front_start
    sim = K.Sim(ns, 36, seed=1)
    sim.set_word(range(22), x)
    sim.run(c.ops)
    pos = len(c.ops)

    # Manually trace DIV1 forward step by step, saving snapshots BEFORE j=5, j=6, j=7, j=8!
    snaps = {}
    orig_fwd = NW.fwd
    row_idx = [0]

    def hooked_fwd(circ, src, tgt, cin, *, reserved=None):
        if circ is c:
            if len(circ.ops) > pos:
                pass
            idx = row_idx[0]
            row_idx[0] += 1
            snaps[idx] = (len(circ.ops), list(tgt), list(src), cin, list(circ.free))
        return orig_fwd(circ, src, tgt, cin, reserved=reserved)

    NW.fwd = hooked_fwd
    try:
        D = front.div1(c, d, v)
    finally:
        NW.fwd = orig_fwd

    # Now replay c.ops stopping at each snap for j=1..13 (idx = 0..12)
    sim = K.Sim(ns, 36, seed=1)
    sim.set_word(range(22), x)
    cur = 0
    states = {}
    for idx in sorted(snaps):
        op_pos, tgt, src, cin, fr = snaps[idx]
        if op_pos > cur:
            sim.run(c.ops, cur, op_pos)
            cur = op_pos
        states[idx] = (sim.q.copy(), tgt, src, cin, fr)

    # idx=4 is j=5, idx=5 is j=6, idx=6 is j=7, idx=7 is j=8!
    for j_label, idx in [("j=5", 4), ("j=6", 5), ("j=7", 6), ("j=8", 7)]:
        q, tgt, src, cin, fr = states[idx]
        print(f"\n=== DIV1 {j_label} (idx={idx}) ===")
        print(f"  tgt={tgt}")
        print(f"  src={src}")
        print(f"  cin={cin}, free={fr}")
        # Verify exact carries c1, c2, c3, c4 in b-form!
        carry = q[cin].copy() if isinstance(cin, int) else np.full(ns, cin == "1", dtype=bool)
        for k in range(min(5, len(tgt))):
            a_val = q[src[k]] if isinstance(src[k], int) else np.full(ns, src[k] == "1", dtype=bool)
            b_val = q[tgt[k]]
            nxt = (a_val & b_val) | (a_val & carry) | (b_val & carry)
            s_val = a_val ^ b_val ^ carry
            # Test if b_val is affine in live wires excluding tgt[:k+1]
            live = sorted(set(range(36)) - set(fr))
            bws = [w for w in live if w not in tgt[:k + 1]]
            sol = solve([packed(q[w]) for w in bws] + [one], packed(b_val))
            taps = [bws[i] if i < len(bws) else "ONE" for i in range(len(bws) + 1) if (sol >> i) & 1] if sol is not None else None
            # Also check if b_val is affine in ALL live - {tgt[k]}
            bws2 = [w for w in live if w != tgt[k]]
            sol2 = solve([packed(q[w]) for w in bws2] + [one], packed(b_val))
            taps2 = [bws2[i] if i < len(bws2) else "ONE" for i in range(len(bws2) + 1) if (sol2 >> i) & 1] if sol2 is not None else None
            print(f"  k={k} (tgt={tgt[k]:2d}, src={str(src[k]):4s}): pre_aff_excl={taps}, pre_aff_all={taps2}")
            # Save c4 of j=7 for cross-row check!
            if idx == 6 and k == 3:
                c4_j7 = nxt.copy()
            carry = nxt

    # Check if c4_j7 is quadratic in the live wires right BEFORE j=6 (states[5]) or AFTER j=6 (states[6])!
    # Wait: at j=6 reverse, after c1 and c2 are live (or at states[5] with live carries of j=6):
    # First test in states[6] (post-j6 / pre-j7) with ONLY sig + r wires:
    q6, tgt6, src6, cin6, fr6 = states[6]
    # Check if c4_j7 is quadratic in (q8,q9,q10,q11,q12,q13,q14,q15,q16,q30)
    cand_ws = [8, 9, 10, 11, 12, 13, 14, 15, 30, 28]
    qcols = [one] + [packed(q6[w]) for w in cand_ws]
    qnames = ["1"] + [f"q{w}" for w in cand_ws]
    for i in range(len(cand_ws)):
        for j in range(i + 1, len(cand_ws)):
            qcols.append(packed(q6[cand_ws[i]] & q6[cand_ws[j]]))
            qnames.append(f"q{cand_ws[i]}*q{cand_ws[j]}")
    sol_c4 = solve(qcols, packed(c4_j7))
    print(f"\nc4(j=7) quadratic at pre-j7 in {cand_ws}? {sol_c4 is not None}")


if __name__ == "__main__":
    check_root_j6()
    check_div1_j6_j7_exact()
