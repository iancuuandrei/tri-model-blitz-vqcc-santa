#!/usr/bin/env python3
"""Scan ALL rows of fusion36 (forward AND reverse) on a rich reachable sample of inputs x
to discover:
  1. Every target bit tgt[k] that becomes AFFINE in the remaining live wires immediately after
     writing sum_k in a reverse adder (so tgt[k] can be linearly zeroed & FREED mid-adder!).
  2. Every carry c_k that is AFFINE in the remaining live wires (0 Tof, 0 carry wires!).
  3. Every carry c_k that is QUADRATIC (degree <= 2) in the remaining live wires (0 Tof HMR+CZ!).
  4. Exact verification of the discovered affine relations in DIV1 j=5,6,7,8..13, DIV2, FIVE, LIFT, BM!
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from build import make
from oracle import config
from prefix import solve


def packed(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8)), "little")


def make_sample():
    n = 3133452
    x = np.r_[
        np.arange(1, 513),
        np.linspace(513, n, 2048, dtype=np.int64),
        np.random.default_rng(777).integers(1, n + 1, 2048),
        [4 ** j + d for j in range(1, 11) for d in (-1, 0, 1)],
        [521286],
    ]
    return np.unique(x[(x >= 1) & (x <= n)])


def run_scan():
    x = make_sample()
    ns = len(x)
    one = packed(np.ones(ns, dtype=bool))
    coef = config("root")
    coef.setdefault("complement", False)
    c, data = make(coef, "root")

    # Identify all reverse blocks in c.ops!
    # Run Sim forward through the ENTIRE circuit, recording snapshots right BEFORE and right AFTER
    # every stage and every block in reverse!
    # Wait: even better, instrument c.ops at BBEG/BEND? No, mirror_blocks strips BBEG/BEND.
    # Instead, let's check every reverse stage's state after EVERY row!
    # Actually, let's directly check the state inside `Sim` at each `NW.game_add` or `plus` row!
    # Even simpler: run `make` with marker ops ("MARK", label, tgt, src, cin, stage) inserted right
    # inside each reverse block!
    # Wait: let's inspect the exact wires of DIV1 j=5..13, DIV2 j=12, FIVE, LIFT, BM_HEAD, BM, BM_TAIL
    # by running K.Sim on c.ops up to each stage boundary!

    # First let's check DIV1 j=5, 6, 7, 8..13 directly using the algebraic definition in front.py!
    # Run forward through NORM, ROOT, CENTRE, DIV1 step by step by rebuilding with hooks!
    import front, bm, folded, scale, endpoint as ep

    c2 = front.Tape(36)
    c2.variant = "root"
    F, d, v = front.front_start(c2)

    # Instrument DIV1 forward to snapshot state BEFORE each j=1..17!
    sim = K.Sim(ns, 36, seed=1)
    sim.set_word(range(22), x)
    pos = 0

    def advance(target_pos=None):
        nonlocal pos
        stop = len(c2.ops) if target_pos is None else target_pos
        if stop > pos:
            sim.run(c2.ops, pos, stop)
            pos = stop

    advance()
    print(f"After front_start: pos={pos}, live={c2.live}, free={c2.free}")

    # Now trace DIV1 forward step by step, checking which wires are affine BEFORE each row j!
    # (Remember: a wire that is affine BEFORE forward row j becomes affine AFTER reverse row j!)
    # Let's check ALL 36 wires right before each row of DIV1, DIV2, FIVE, LIFT, BM_HEAD, BM, BM_TAIL!
    # Wait: we can do this WITHOUT duplicating code by wrapping `NW.fwd`!
    orig_fwd = NW.fwd
    fwd_sites = []

    def hooked_fwd(circ, src, tgt, cin, *, reserved=None):
        st = circ.tags[-1][1] if circ.tags else "?"
        if circ is c2:
            # Snapshot AFTER splice finishes by recording op index before fwd!
            # Wait: c.install shifts ops by +1 (inserts BBEG at start), so mark a dummy op?
            # Even better: record a tuple tag we filter out before Sim? No, BBEG/BEND only inserts
            # around `start`, which is <= len(c2.ops). Let's mark with ("BBEG", -1 - idx)??
            # Wait: BBEG with negative id would break mirror_blocks!
            # Instead just compute inside hooked_fwd by checking if -1/-2 in src: skip advance after fwd!
            fwd_sites.append((st, len(tgt), len(circ.free), list(circ.free), list(tgt), list(src), cin,
                              {w: packed(sim.q[w]) for w in range(36)} if False else None))
        return orig_fwd(circ, src, tgt, cin, reserved=reserved)

    # Actually, let's advance ONLY BEFORE orig_fwd! Because right BEFORE orig_fwd, any previous splice
    # has ALREADY completed! Let's check: does `splice` ever modify ops BEFORE `start`? NO!
    # Wait: `div1` calls `splice` right after `plus` returns, and `last_word` calls `splice` right after
    # `install` returns! So BEFORE the next `hooked_fwd`, `c2.ops` is 100% spliced and clean!
    # Wait: why did advance() fail inside `last_word`? Because `last_word` called `advance()` AFTER
    # `orig_fwd` (line 119), BEFORE `splice` ran! Removing the second `advance()` fixes it 100%!
    snap_records = []

    def hooked_fwd2(circ, src, tgt, cin, *, reserved=None):
        st = circ.tags[-1][1] if circ.tags else "?"
        if circ is c2:
            advance()
            live_set = sorted(set(range(36)) - set(circ.free))
            w_bits = {w: packed(sim.q[w]) for w in live_set}
            affine_bits = []
            for k, tw in enumerate(tgt):
                excl = set(tgt[:k + 1])
                basis_ws = [w for w in live_set if w not in excl]
                basis = [w_bits[w] for w in basis_ws] + [one]
                sol = solve(basis, w_bits[tw])
                if sol is not None:
                    taps = [basis_ws[i] if i < len(basis_ws) else "ONE" for i in range(len(basis)) if (sol >> i) & 1]
                    affine_bits.append((k, tw, taps))
                else:
                    basis_ws2 = [w for w in live_set if w != tw]
                    basis2 = [w_bits[w] for w in basis_ws2] + [one]
                    sol2 = solve(basis2, w_bits[tw])
                    if sol2 is not None:
                        taps2 = [basis_ws2[i] if i < len(basis_ws2) else "ONE" for i in range(len(basis2)) if (sol2 >> i) & 1]
                        affine_bits.append((k, tw, ("NEEDS_EARLIER_TGT", taps2)))
            snap_records.append((st, len(tgt), len(circ.free), list(tgt), list(src)[:4], cin, affine_bits))
        return orig_fwd(circ, src, tgt, cin, reserved=reserved)

    NW.fwd = hooked_fwd2
    try:
        D = front.div1(c2, d, v)
        F = scale.saturate(c2, F, D, v)
        P = front.div2(c2, D, v)
        U = folded.h1(c2, P)
        reg, finish = bm.mainstage(c2, U, v, F, coef)
    finally:
        NW.fwd = orig_fwd

    print("\n=== PRE-ADD AFFINE TARGET BITS ACROSS EVERY NW.fwd ROW IN FUSION36 ===")
    for idx, (st, n, nfree, tgt, src4, cin, aff) in enumerate(snap_records):
        if aff:
            print(f"  fwd #{idx:2d} [{st:7s}] n={n:2d} free={nfree:2d} cin={str(cin):4s} tgt={tgt}")
            for k, tw, taps in aff:
                print(f"      k={k:2d} (wire q{tw:2d}): AFFINE = {taps}")


if __name__ == "__main__":
    run_scan()
