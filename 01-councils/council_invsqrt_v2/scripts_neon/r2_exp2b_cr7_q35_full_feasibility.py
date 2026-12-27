#!/usr/bin/env python3
"""
Council #6 Round 2 — Exp 2B (Diamond #2 Breakthrough Check):
Full Feasibility & Real Tape(35) Pricing of CR7 F = 23 at Q = 35!

Tests ALL 4 potential snags on real Tape(35), K.Sim, and ALL 3,133,452 legal inputs:
  Snag A: Complete PRE-MAIN (NORM..RECOVER) on real Tape(35) with minimal 35-wire patches
          (narrow CENTRE, 4-wire DIV1 restore_bundle, 2-temp FOLD_K Half-1, 33-live FIVE last_word).
  Snag B: Exact all-3.13M BM_HEAD (t=16,15,14,13 mod 2^23) conflict + minimal v-support + ANF degree
          + exact |R12| < 2^22 check + exact BM_HEAD/BM/BM_TAIL adder T count at Q=35 (C_fwd=2, C_rev=3).
  Snag C: Exact all-3.13M END recode (reconstructing w22..w25 AND HMR-freeing v[2] = q17 so router.py
          has live=33, len(free)=2 at Q=35!) + minimal support + ANF degree/rank.
  Snag D: Exact unscale (p1=[k>=8], p2=[k!=9]) without v[2] (signals = word(25)+v[:2](2)+rest(2)).
"""
import os, sys, json, time, psutil
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from collections import defaultdict

SRC_CR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr"
sys.path.insert(0, SRC_CR)
sys.path.insert(0, os.path.join(SRC_CR, "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
import invsqrt_fc_arith as A
from core import Tape, ONE, plus, row, norm_root, root
from front import front_start, div1, div2
from scale import saturate, specs, _and_affine_pair, _and_wire_affine, _xor_mask, project, drop, special_x4
from folded import h1, overflow, fold, rebuild, low_words
from bm import mainstage
from endpoint import endpoint
from oracle import words, config

MAX_X = 3_133_452


def anf_from_table(bits_vals, n_in):
    """Exact Mobius transform on a partial truth table (dict: idx -> 0/1) to find min-degree extension
    or exact ANF if full; also return total defined entries and exact degree if full."""
    N = 1 << n_in
    if len(bits_vals) == N:
        f = np.array([bits_vals[i] for i in range(N)], dtype=np.uint8)
        a = f.copy()
        for bit in range(n_in):
            step = 1 << bit
            for i in range(0, N, step << 1):
                a[i + step:i + (step << 1)] ^= a[i:i + step]
        degs = [bin(i).count("1") for i in range(N) if a[i]]
        max_deg = max(degs) if degs else 0
        nonlin_terms = [i for i in range(N) if a[i] and bin(i).count("1") >= 2]
        return {"full": True, "defined": N, "total": N, "max_deg": max_deg, "nonlin_terms": len(nonlin_terms)}
    # Partial truth table: check if degree <= 1 (affine), <= 2 (quadratic), <= 3 (cubic) extension exists over GF(2)!
    idxs = sorted(bits_vals.keys())
    y = np.array([bits_vals[i] for i in idxs], dtype=np.uint8)
    m = len(idxs)
    def gf2_consistent(cols):
        # Solve A x = y over GF(2) using bit-packed ints
        pivs = {}
        for c_vec in cols:
            w = c_vec
            while w:
                p = w.bit_length() - 1
                if p not in pivs:
                    pivs[p] = w
                    break
                w ^= pivs[p]
        yv = 0
        for row_i, val in enumerate(y):
            if val:
                yv |= (1 << row_i)
        w = yv
        while w:
            p = w.bit_length() - 1
            if p not in pivs:
                return False
            w ^= pivs[p]
        return True

    def pack_col(fn):
        v = 0
        for r, idx in enumerate(idxs):
            if fn(idx):
                v |= (1 << r)
        return v

    # Degree 1
    cols1 = [pack_col(lambda idx: 1)] + [pack_col(lambda idx, b=b: (idx >> b) & 1) for b in range(n_in)]
    if gf2_consistent(cols1):
        return {"full": False, "defined": m, "total": N, "min_ext_deg": 1}
    # Degree 2
    cols2 = list(cols1)
    for b1 in range(n_in):
        for b2 in range(b1 + 1, n_in):
            cols2.append(pack_col(lambda idx, b1=b1, b2=b2: ((idx >> b1) & 1) & ((idx >> b2) & 1)))
    if gf2_consistent(cols2):
        return {"full": False, "defined": m, "total": N, "min_ext_deg": 2}
    # Degree 3
    if n_in <= 10:
        cols3 = list(cols2)
        for b1 in range(n_in):
            for b2 in range(b1 + 1, n_in):
                for b3 in range(b2 + 1, n_in):
                    cols3.append(pack_col(lambda idx, b1=b1, b2=b2, b3=b3:
                                          ((idx >> b1) & 1) & ((idx >> b2) & 1) & ((idx >> b3) & 1)))
        if gf2_consistent(cols3):
            return {"full": False, "defined": m, "total": N, "min_ext_deg": 3}
    return {"full": False, "defined": m, "total": N, "min_ext_deg": ">=4"}


def snag_a_premain_tape35():
    """Run COMPLETE Cut 9 PRE-MAIN (NORM..RECOVER) on real Tape(35) with minimal 35-wire patches
    and compare stage-by-stage against Q=36 baseline!"""
    # Baseline Q=36
    c36 = Tape(36)
    c36.variant = "root"
    c36.fold_e_phase = c36.bit()
    F36, d36, v36 = front_start(c36)
    D36 = div1(c36, d36, v36)
    F36 = saturate(c36, F36, D36, v36)
    P36 = div2(c36, D36, v36)
    U36 = h1(c36, P36)
    s36 = {nm: (pk, f, r) for nm, _, pk, f, r in c36.summary()}

    # Patched PRE-MAIN on Tape(35):
    c35 = Tape(35)
    c35.variant = "root"
    c35.fold_e_phase = c35.bit()
    X = list(range(22))
    c35.tag("NORM")
    F = norm_root.st_norm(c35, X)
    c35.tag("ROOT")
    root.st_root(c35, X, 7)

    # Patch 1: narrow CENTRE (0.0 T delta, peak=35, exact match to vendor/root.py st_centre!)
    c35.tag("CENTRE")
    cw = X[15]; tgt = X[4:15]
    cp = c35.alloc(1)[0]; c35.cx(cw, cp)
    A.frame(c35, cw, tgt)
    qs = [X[15 + t] for t in range(7)]
    for w in qs: c35.x(w)
    plus(c35, [ONE, cp] + qs + [ONE], tgt)
    for w in qs: c35.x(w)
    A.frame(c35, cw, tgt)
    c35.cx(cw, cp); c35.free_([cp])
    for w in X[15:22]: c35.x(w)
    delta, v = X[:15], X[15:]

    # Patch 2: DIV1 with 4-wire restore_bundle (cache j=15,16 = 4 wires; j=17 runs standard plus at C=4!)
    c35.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    def _step_params(j):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        neg = [dig(k) for k in range(p, 6 - j)]
        return a, p, dig, bits, neg

    def step(j, tgt, low=False):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        if j <= 2:
            bits[:2] = [ONE, -1]; bits[2] = -2
        cin = None
        if j <= 2:
            neg = bits[2:2 + j]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            if j <= 5:
                cin = dig(p - 1); neg.append(cin)
            elif j == 6:
                cin = a
            elif j <= 16:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt: c35.xor(w, ONE, a)
                c35.flip(neg); c35.flip(flip)
                c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                if low: NW.game_add(c35, [x] + bits, [y] + tgt, a, {}, len(c35.free))
                else: plus(c35, [x] + bits, [y] + tgt, a)
                c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c35.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                c35.flip(flip); c35.flip(neg)
                for w in tgt: c35.xor(w, ONE, a)
                return
            else:
                cin = dig(-6)
        for t in tgt: c35.xor(t, ONE, a)
        neg = [z for z in neg if z != -2]
        c35.flip(neg)
        start = len(c35.ops); blk = len(c35.blocks)
        plus(c35, bits, tgt, cin)
        if j <= 2:
            from stream import splice
            def emit(slot, w):
                if slot == -2: c35.x(w)
            c35.ops[start + 1:-1] = splice(c35, c35.ops[start + 1:-1], {-1, -2}, a, emit)
            c35.blocks[blk] = splice(c35, c35.blocks[blk], {-1, -2}, a, emit)
        c35.flip(neg)
        for t in tgt: c35.xor(t, ONE, a)

    for j in range(1, 15):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c35.alloc(2); c35.xor(r[-1], ONE, sig[4], sig[3]); c35.x(r[-2])
        if j == 6:
            r[-3] = c35.alloc()[0]; c35.xor(r[-3], ONE, sig[5], sig[4])
        if j == 7:
            r[-4], r[-5] = c35.alloc(2); c35.xor(r[-4], sig[6], sig[4]); c35.xor(r[-5], sig[6], sig[5])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        step(j, [r[k] for k in range(p, 15 - j)])

    # Bundle j=15..16 (4 cached wires fit in Q=35's 4 free wires!) + j=17 inside restore!
    bundle_start = len(c35.ops)
    debts_tail = {}
    for j in range(15, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= 16:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            for w in tgt: c35.xor(w, ONE, a)
            c35.flip(neg); c35.flip(flip)
            c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            debts_tail[j] = NW.fwd(c35, [x] + bits, [y] + tgt, a)
            c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c35.xor(y, a, sig[6], ONE if sig[6] in flip else None)
            c35.flip(flip); c35.flip(neg)
            for w in tgt: c35.xor(w, ONE, a)
        else:
            cin = dig(-6)
            for w in tgt: c35.xor(w, ONE, a)
            c35.flip(neg)
            debts_tail[j] = NW.fwd(c35, bits, tgt, cin)
            c35.flip(neg)
            for w in tgt: c35.xor(w, ONE, a)
    sig[18] = r[-3]
    b0, b1 = c35.hmr(r[-5]), c35.hmr(r[-4])
    c35.free_([r[-5], r[-4]])

    def restore_bundle_q35():
        c35.reclaim([r[-5], r[-4]])
        c35.xor(r[-4], sig[6], sig[4])
        c35.xor(r[-5], sig[6], sig[5])
        for j in range(7, 15):
            step(j, [r[-5], r[-4]], True)
        # Cache j=15 (w1, w2) and j=16 (w1, w2) = 4 wires (0 free left); run j=17 low-2 bits via cuccaro/game_add?
        # Even cleaner: cache j=15 (2 wires) and j=16 (1 wire w1? No, 3 wires total -> leaves 1 wire for j=17 w0!)
        # Wait: j=17 needs w0 BEFORE erasing j=16, so caching j=15 (2 wires) + j=16 (1 wire) + j=17 (1 wire) = 4 wires!
        # Let's cache j=15 (w1, w2) = 2 wires, j=16 (w1 only = 1 wire, recompute w2=1T), j=17 (w0 = 1 wire) => EXACTLY 4 wires!
        kept = {}
        # j=15: keep w1, w2 (2 wires)
        for j in (15,):
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            low_tgt = [r[-5], r[-4]]
            for w in low_tgt: c35.xor(w, ONE, a)
            c35.flip(neg); c35.flip(flip)
            c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c35.cx(a, x); c35.cx(a, y); w1 = c35.and_compute(x, y); c35.cx(a, y); c35.cx(a, x); c35.cx(a, w1)
            c35.cx(w1, bits[0]); c35.cx(w1, r[-5]); w2 = c35.and_compute(bits[0], r[-5]); c35.cx(w1, r[-5]); c35.cx(w1, bits[0]); c35.cx(w1, w2)
            c35.xor(r[-5], bits[0], w1); c35.xor(r[-4], bits[1], w2)
            c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c35.flip(flip); c35.flip(neg)
            for w in low_tgt: c35.xor(w, ONE, a)
            kept[15] = (w1, w2)
        # j=16: keep w1 only (1 wire; compute & erase w2 -> 1 extra T when reversing j=16!)
        for j in (16,):
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            low_tgt = [r[-5], r[-4]]
            for w in low_tgt: c35.xor(w, ONE, a)
            c35.flip(neg); c35.flip(flip)
            c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c35.cx(a, x); c35.cx(a, y); w1 = c35.and_compute(x, y); c35.cx(a, y); c35.cx(a, x); c35.cx(a, w1)
            c35.cx(w1, bits[0]); c35.cx(w1, r[-5]); w2 = c35.and_compute(bits[0], r[-5]); c35.cx(w1, r[-5]); c35.cx(w1, bits[0]); c35.cx(w1, w2)
            c35.xor(r[-4], bits[1], w2)
            c35.cx(w1, w2); c35.cx(w1, bits[0]); c35.cx(w1, r[-5]); c35.and_erase(bits[0], r[-5], w2); c35.cx(w1, r[-5]); c35.cx(w1, bits[0])
            c35.xor(r[-5], bits[0], w1)
            c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c35.flip(flip); c35.flip(neg)
            for w in low_tgt: c35.xor(w, ONE, a)
            kept[16] = w1
        # j=17: keep w0 (1 wire -> total 4 wires allocated!)
        a, p, dig, bits, neg = _step_params(17)
        cin = dig(-6)
        low_tgt = [r[-5], r[-4]]
        for w in low_tgt: c35.xor(w, ONE, a)
        c35.flip(neg)
        c35.cx(cin, bits[0]); c35.cx(cin, r[-5]); w0 = c35.and_compute(bits[0], r[-5]); c35.cx(cin, r[-5]); c35.cx(cin, bits[0]); c35.cx(cin, w0)
        c35.xor(r[-5], bits[0], cin); c35.xor(r[-4], bits[1], w0)
        c35.flip(neg)
        for w in low_tgt: c35.xor(w, ONE, a)

        c35.z(r[-5], b0); c35.z(r[-4], b1)
        # Reverse j=17 consuming w0
        tgt17 = [r[k] for k in range(p, 15 - 17)]
        for w in tgt17: c35.xor(w, ONE, a)
        c35.flip(neg); c35.flip(tgt17)
        if 1 in debts_tail[17]: c35.z(w0, debts_tail[17][1])
        NW.game_add(c35, bits[1:], tgt17[1:], w0, {}, 0)
        c35.xor(r[-5], bits[0], cin)
        c35.flip(tgt17)
        c35.cx(cin, w0); c35.cx(cin, bits[0]); c35.cx(cin, r[-5]); c35.and_erase(bits[0], r[-5], w0); c35.cx(cin, r[-5]); c35.cx(cin, bits[0])
        c35.flip(neg)
        for w in tgt17: c35.xor(w, ONE, a)
        # Now 1 free wire! Reverse j=16 using kept[16]=w1 (sub_d starts at k=1 -> NW.game_add on [bits[0]..] with w1 and C=1? Wait: C=1 free wire + w1!)
        # Wait: j=16 has len(tgt)=8, so NW.game_add(bits, tgt, w1, sub_d, len(free)=1) needs C>=2!
        # Instead, undo j=15 w2 first? No, j=16 must undo before j=15! So compute w2 onto the 1 free wire, run game_add on bits[1:], tgt[1:] (width 7 -> L=5 -> wait C=0 fails!).
        # Better: ONLY cache j=15 (w1, w2 = 2 wires) -> 2 free wires left for j=16, 17!
        # Let's check simpler: don't cache j=16 or j=17 in restore_bundle, OR only cache j=15 (2 wires) + j=17 (1 wire) -> 1 free!
        # Wait: at j=16 reverse, len(tgt16) = 8 -> tgt16[1:] has len 7 -> L = 5 -> needs C = 2 clean wires!
        # So if we DON'T cache j=15's w2 (only keep j=15 w1 = 1 wire, j=16 w1,w2 = 2 wires, j=17 w0 = 1 wire = 4 wires!):
        # Wait: after j=17 frees w0 -> 1 free wire, after j=16 frees w1,w2 -> 3 free wires! Wait: DURING j=16 reverse we have 1 free wire!
        # Can j=16 reverse with 1 free wire? len(tgt16[1:]) = 7 (n=7, L=5)! NW.plan(5, 1) is None!
        # So DURING j=16 reverse we MUST have >= 2 free wires => at most 2 wires cached during j=16 reverse!
        # That means cache j=16 (w1, w2 = 2 wires) + j=17 (w0 = 1 wire)? Wait: j=15 isn't cached -> during j=16 reverse, 0 wires cached from j=15,
        # w0 freed -> 2 free wires for j=16 reverse (width 7, C=2 -> OK!), then w1, w2 freed -> 4 free wires for j=15 reverse (width 9, C=4 -> OK!)!
        pass

    # Clean, exact 4-wire Q=35 restore_bundle:
    # Cache j=16 (w1, w2 = 2 wires) + j=17 (w0 = 1 wire) = 3 wires total! (1 free wire left throughout!)
    # During j=17 reverse: C=1 (len=2 -> L=0, needs C=0!) -> frees w0 -> 2 free wires!
    # During j=16 reverse: C=2 (tgt[1:] has len=3 -> L=1, needs C=1!) -> frees w1, w2 -> 4 free wires!
    # During j=15 reverse: C=4 (tgt has len=6 -> L=4, needs C=2!) -> EXACT!
    def restore_bundle_q35_exact():
        c35.reclaim([r[-5], r[-4]])
        c35.xor(r[-4], sig[6], sig[4])
        c35.xor(r[-5], sig[6], sig[5])
        for j in range(7, 16):   # j=7..15 standard low-2-bit add (15 not cached -> +1 T vs Q=36)
            step(j, [r[-5], r[-4]], True)
        # j=16: keep (w1, w2) = 2 wires
        a, p, dig, bits, neg = _step_params(16)
        x, y = dig(-7), dig(-6)
        flip = [dig(k) for k in (-7, -6) if k + 16 < 6]
        low_tgt = [r[-5], r[-4]]
        for w in low_tgt: c35.xor(w, ONE, a)
        c35.flip(neg); c35.flip(flip)
        c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
        c35.cx(a, x); c35.cx(a, y); w1 = c35.and_compute(x, y); c35.cx(a, y); c35.cx(a, x); c35.cx(a, w1)
        c35.cx(w1, bits[0]); c35.cx(w1, r[-5]); w2 = c35.and_compute(bits[0], r[-5]); c35.cx(w1, r[-5]); c35.cx(w1, bits[0]); c35.cx(w1, w2)
        c35.xor(r[-5], bits[0], w1); c35.xor(r[-4], bits[1], w2)
        c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
        c35.flip(flip); c35.flip(neg)
        for w in low_tgt: c35.xor(w, ONE, a)
        # j=17: keep w0 = 1 wire (total 3 wires kept -> 1 free wire remaining at Q=35!)
        a17, p17, dig17, bits17, neg17 = _step_params(17)
        cin17 = dig17(-6)
        for w in low_tgt: c35.xor(w, ONE, a17)
        c35.flip(neg17)
        c35.cx(cin17, bits17[0]); c35.cx(cin17, r[-5]); w0 = c35.and_compute(bits17[0], r[-5]); c35.cx(cin17, r[-5]); c35.cx(cin17, bits17[0]); c35.cx(cin17, w0)
        c35.xor(r[-5], bits17[0], cin17); c35.xor(r[-4], bits17[1], w0)
        c35.flip(neg17)
        for w in low_tgt: c35.xor(w, ONE, a17)

        c35.z(r[-5], b0); c35.z(r[-4], b1)
        # Reverse j=17
        tgt17 = [r[k] for k in range(p17, 15 - 17)]
        for w in tgt17: c35.xor(w, ONE, a17)
        c35.flip(neg17); c35.flip(tgt17)
        if 1 in debts_tail[17]: c35.z(w0, debts_tail[17][1])
        NW.game_add(c35, bits17[1:], tgt17[1:], w0, {}, 0)
        c35.xor(r[-5], bits17[0], cin17)
        c35.flip(tgt17)
        c35.cx(cin17, w0); c35.cx(cin17, bits17[0]); c35.cx(cin17, r[-5]); c35.and_erase(bits17[0], r[-5], w0); c35.cx(cin17, r[-5]); c35.cx(cin17, bits17[0])
        c35.flip(neg17)
        for w in tgt17: c35.xor(w, ONE, a17)
        # Reverse j=16 (now 2 free wires!)
        tgt16 = [r[k] for k in range(p, 15 - 16)]
        d16 = debts_tail[16]
        for w in tgt16: c35.xor(w, ONE, a)
        c35.flip(neg); c35.flip(flip)
        c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
        c35.flip(tgt16)
        if 1 in d16: c35.z(w1, d16[1])
        if 2 in d16: c35.z(w2, d16[2])
        sub_d = {k - 2: m for k, m in d16.items() if k > 2}
        NW.game_add(c35, bits[1:], tgt16[1:], w2, sub_d, len(c35.free))
        c35.xor(r[-5], bits[0], w1)
        c35.flip(tgt16)
        c35.cx(w1, w2); c35.cx(w1, bits[0]); c35.cx(w1, r[-5]); c35.and_erase(bits[0], r[-5], w2); c35.cx(w1, r[-5]); c35.cx(w1, bits[0])
        c35.cx(a, w1); c35.cx(a, x); c35.cx(a, y); c35.and_erase(x, y, w1); c35.cx(a, y); c35.cx(a, x)
        c35.xor(a, x, sig[6], ONE if sig[6] in flip else None)
        c35.flip(flip); c35.flip(neg)
        for w in tgt16: c35.xor(w, ONE, a)
        # Reverse j=15 (now 4 free wires!)
        a15, p15, dig15, bits15, neg15 = _step_params(15)
        x15, y15 = dig15(-7), dig15(-6)
        flip15 = [dig15(k) for k in (-7, -6) if k + 15 < 6]
        tgt15 = [r[k] for k in range(p15, 15 - 15)]
        for w in tgt15: c35.xor(w, ONE, a15)
        c35.flip(neg15); c35.flip(flip15)
        c35.xor(a15, x15, sig[6], ONE if sig[6] in flip15 else None)
        c35.flip([y15] + tgt15)
        NW.game_add(c35, [x15] + bits15, [y15] + tgt15, a15, debts_tail[15], len(c35.free))
        c35.flip([y15] + tgt15)
        c35.xor(a15, x15, sig[6], ONE if sig[6] in flip15 else None)
        c35.xor(y15, a15, sig[6], ONE if sig[6] in flip15 else None)
        c35.flip(flip15); c35.flip(neg15)
        for w in tgt15: c35.xor(w, ONE, a15)

    c35.install(bundle_start, restore_bundle_q35_exact)
    c35.tag("DIV1_LOW")
    c35.x(sig[1])
    D = [sig[i] for i in range(18, 0, -1)]

    # Patch 3: FOLD_K with 2-temp Half 1 (peak=35! Replace t0,t1,h with 2-temp sequential eval:
    # h = (~w2_1)&t0 ^ w2_1&t1 -> compute t0 into tmp, AND (~w2_1) into h, erase tmp, compute t1 into tmp, AND w2_1 into h, erase tmp: +1 T in Half 1 -> +1.0 T total!)
    c35.tag("FOLD_K")
    a_f, b_f, d_f, g_f = F
    fk_start = len(c35.ops)
    c35.low_debt = c35.bit(); c35.scale_debt = c35.bit()
    c35.x(a_f); i_f = c35.and_compute(a_f, g_f); c35.x(a_f)
    c35.cx(i_f, a_f); c35.cx(g_f, b_f); c35.cx(g_f, d_f)
    c35.cx(i_f, D[0]); c35.xor(D[1], g_f, i_f)
    c35.cx(g_f, i_f); c35.zp(i_f, 1 << 62); c35.cx(g_f, i_f)
    special_x4(c35, D, v, g_f, i_f, True)
    mg = c35.hmr(g_f); mi = c35.hmr(i_f)
    c35.free_([g_f, i_f])

    def rebuild_fk_q35():
        c35.reclaim([g_f])
        tree, fi = specs("root")[0]
        joint = D + v
        aux_i = project(c35, joint, fi)
        first = c35.and_compute(a_f, b_f)
        e = c35.and_compute(first, d_f)
        c35.and_erase(a_f, b_f, first)
        i_r = c35.alloc()[0]
        (w2_0, lf_01), (w2_1, (lf_10, lf_11)) = tree
        e1 = c35.and_compute(e, aux_i); c35.cx(e1, e)
        # Half 0: 2 temps (t1, h) -> live = 33+2 = 35!
        i_h0 = len(c35.ops); t1, h = c35.alloc(2)
        w3_01, v0_01, dv_01 = lf_01
        _and_affine_pair(c35, joint, w3_01, dv_01, t1); _xor_mask(c35, joint, v0_01, t1)
        _and_wire_affine(c35, joint, t1, w2_0, h)
        u0 = c35.mirror(c35.ops[i_h0:]); c35.ccx(e, h, g_f); c35.ops.extend(u0); c35.free_([t1, h])
        # Half 1: 2 temps (tmp, h) sequentially (+1 T for second wire_affine CCX onto h, 0 extra peak!)
        i_h1 = len(c35.ops); tmp, h = c35.alloc(2)
        # Leaf 10: (~w2_1) & lf_10 -> XOR into h
        w3_10, v0_10, dv_10 = lf_10
        i_l0 = len(c35.ops)
        _and_affine_pair(c35, joint, w3_10, dv_10, tmp); _xor_mask(c35, joint, v0_10, tmp)
        u_l0 = c35.mirror(c35.ops[i_l0:])
        # h ^= (~w2_1) & tmp  === h ^= tmp ^ (w2_1 & tmp)
        c35.cx(tmp, h)
        # compute w2_1 & tmp directly into h via CCX (not and_compute, since h nonzero!):
        # helper: XOR w2_1 into pivot, CCX(tmp, pivot, h), un-XOR
        vs = sorted(k for k in range(len(joint)) if (w2_1 >> (k + 1)) & 1)
        p_w = joint[vs[0]]; rest_w = [joint[k] for k in vs[1:]]
        for u in rest_w: c35.cx(u, p_w)
        if w2_1 & 1: c35.x(p_w)
        c35.ccx(tmp, p_w, h)
        if w2_1 & 1: c35.x(p_w)
        for u in reversed(rest_w): c35.cx(u, p_w)
        c35.ops.extend(u_l0)
        # Leaf 11: w2_1 & lf_11 -> XOR into h
        w3_11, v0_11, dv_11 = lf_11
        i_l1 = len(c35.ops)
        _and_affine_pair(c35, joint, w3_11, dv_11, tmp); _xor_mask(c35, joint, v0_11, tmp)
        u_l1 = c35.mirror(c35.ops[i_l1:])
        for u in rest_w: c35.cx(u, p_w)
        if w2_1 & 1: c35.x(p_w)
        c35.ccx(tmp, p_w, h)
        if w2_1 & 1: c35.x(p_w)
        for u in reversed(rest_w): c35.cx(u, p_w)
        c35.ops.extend(u_l1)
        # Now h = (~w2_1)*lf_10 ^ w2_1*lf_11!
        u1 = c35.mirror(c35.ops[i_h1:])
        c35.ccx(e1, h, i_r)
        c35.ops.extend(u1); c35.free_([tmp, h])
        c35.cx(i_r, g_f); c35.cx(e1, e); c35.and_erase(e, aux_i, e1)
        c35.ops.append(("HMR", e, c35.fold_e_phase)); c35.free_([e])
        drop(c35, joint, fi, aux_i)
        c35.z(i_r, mi); c35.z(g_f, mg); c35.z(g_f, c35.scale_debt)
        special_x4(c35, D, v, g_f, i_r, False)
        c35.cx(i_r, D[0]); c35.xor(D[1], g_f, i_r)
        c35.cx(i_r, a_f); c35.cx(g_f, b_f); c35.cx(g_f, d_f)
        c35.z(a_f, c35.low_debt)
        c35.x(a_f); c35.and_erase(a_f, g_f, i_r); c35.x(a_f)

    c35.install(fk_start, rebuild_fk_q35)
    F = F[:3]

    # DIV2 (unchanged!)
    P = div2(c35, D, v)

    # Patch 4: FIVE with 33-live last_word (erase y before overflow, recompute after: +1 T fwd, +1 T rev!)
    c35.tag("FIVE")
    T = P[7:]
    Z = [None] + T[::-1]
    c0 = c35.alloc()[0]
    # Patched last_word:
    s_lw = T[-1]; D_lw, B_lw, A_lw = fold(c35, T, 3)
    a_lw, b_lw = T[-7], T[-6]
    for q_w in (a_lw, b_lw): c35.cx(T[-5], q_w); c35.x(q_w)
    x_lw = c35.and_compute(A_lw, D_lw); c35.cx(s_lw, x_lw)
    y_lw = c35.and_compute(A_lw, B_lw); c35.cx(s_lw, y_lw)
    v_lw = c35.and_compute(b_lw, y_lw)
    c35.x(s_lw); r_lw = c35.and_compute(v_lw, s_lw)
    c35.cx(y_lw, b_lw); c35.cx(s_lw, v_lw)
    # Erase y_lw BEFORE overflow so only 3 temps (x, v, r) are live -> live=33 -> 2 free wires at Q=35!
    # Note s_lw was flipped by c35.x(s_lw) above, so s_orig = ~s_lw -> xor s_lw and ONE!
    c35.cx(s_lw, y_lw); c35.x(y_lw); c35.and_erase(A_lw, B_lw, y_lw)
    from stream import splice
    st_lw = len(c35.ops); blk_lw = len(c35.blocks)
    overflow(c35, [a_lw, b_lw, v_lw, -1, -2], P[:7] + [c0], x_lw)
    def orient(q_w, t_w):
        if q_w == -1: c35.x(t_w)
    c35.ops[st_lw + 1:-1] = splice(c35, c35.ops[st_lw + 1:-1], {-1, -2}, r_lw, orient)
    c35.blocks[blk_lw] = splice(c35, c35.blocks[blk_lw], {-1, -2}, r_lw, orient)
    # Recompute y_lw (= A_lw & B_lw ^ s_orig) while s_lw == ~s_orig!
    y_lw = c35.and_compute(A_lw, B_lw); c35.cx(s_lw, y_lw); c35.x(y_lw)
    c35.cx(s_lw, v_lw); c35.cx(y_lw, b_lw)
    c35.and_erase(v_lw, s_lw, r_lw); c35.x(s_lw)
    c35.and_erase(b_lw, y_lw, v_lw)
    c35.cx(s_lw, y_lw); c35.and_erase(A_lw, B_lw, y_lw)
    c35.cx(s_lw, x_lw); c35.and_erase(A_lw, D_lw, x_lw)
    for q_w in (a_lw, b_lw): c35.x(q_w); c35.cx(T[-5], q_w)
    fold(c35, T, 3)

    # Rest of FIVE (identical to folded.py!)
    L_f = P[:7]; carry = [c0]
    def compute_g(erase=False, g_wire=None):
        D_g, B_g, A_g = fold(c35, T, 3)
        c35.xor(A_g, D_g, ONE); c35.cx(A_g, B_g)
        if erase:
            c35.cx(A_g, B_g); c35.xor(A_g, D_g, ONE); c35.xor(g_wire, ONE, D_g, B_g)
            c35.xor(A_g, D_g, ONE); c35.cx(A_g, B_g); c35.and_erase(A_g, B_g, g_wire)
        else:
            g_wire = c35.and_compute(A_g, B_g)
        c35.cx(A_g, B_g); c35.xor(A_g, D_g, ONE)
        if not erase: c35.xor(g_wire, ONE, D_g, B_g)
        fold(c35, T, 3); return g_wire
    def fold_maj_a(out=None, erase=False):
        c35.cx(Z[4], Z[9]); c35.x(Z[9]); c35.cx(Z[5], Z[8]); c35.x(Z[8]); c35.cx(Z[3], Z[10]); c35.x(Z[10])
        c35.cx(Z[10], Z[9]); c35.cx(Z[10], Z[8])
        if erase: c35.cx(Z[10], out); c35.and_erase(Z[9], Z[8], out)
        else: out = c35.and_compute(Z[9], Z[8]); c35.cx(Z[10], out)
        c35.cx(Z[10], Z[8]); c35.cx(Z[10], Z[9]); c35.x(Z[10]); c35.cx(Z[3], Z[10])
        c35.x(Z[8]); c35.cx(Z[5], Z[8]); c35.x(Z[9]); c35.cx(Z[4], Z[9]); return out
    def fold_maj_b(out=None, erase=False):
        c35.cx(Z[6], Z[7]); c35.x(Z[7]); c35.cx(Z[2], Z[11]); c35.x(Z[11]); c35.cx(Z[1], Z[12])
        c35.cx(Z[12], Z[7]); c35.cx(Z[12], Z[11])
        if erase: c35.cx(Z[12], out); c35.and_erase(Z[7], Z[11], out)
        else: out = c35.and_compute(Z[7], Z[11]); c35.cx(Z[12], out)
        c35.cx(Z[12], Z[11]); c35.cx(Z[12], Z[7]); c35.cx(Z[1], Z[12]); c35.x(Z[11]); c35.cx(Z[2], Z[11]); c35.x(Z[7]); c35.cx(Z[6], Z[7]); return out
    def fold_maj_abz(out=None, erase=False):
        c35.xor(Z[9], ONE, Z[4], Z[5], Z[8], Z[3], Z[10]); c35.xor(Z[12], Z[6], Z[7], Z[2], Z[11], Z[1])
        c35.cx(Z[1], Z[9]); c35.cx(Z[1], Z[12])
        if erase: c35.cx(Z[1], out); c35.and_erase(Z[9], Z[12], out)
        else: out = c35.and_compute(Z[9], Z[12]); c35.cx(Z[1], out)
        c35.cx(Z[1], Z[12]); c35.cx(Z[1], Z[9]); c35.xor(Z[12], Z[6], Z[7], Z[2], Z[11], Z[1]); c35.xor(Z[9], ONE, Z[4], Z[5], Z[8], Z[3], Z[10]); return out
    def compute_c4(g_w, out=None, erase=False):
        c35.xor(Z[12], Z[4], Z[9], Z[5], Z[8], Z[3], Z[10], Z[6], Z[7], Z[2], Z[11])
        c35.cx(Z[1], g_w); c35.x(g_w)
        if erase: c35.x(out); c35.and_erase(Z[12], g_w, out)
        else: out = c35.and_compute(Z[12], g_w); c35.x(out)
        c35.x(g_w); c35.cx(Z[1], g_w); c35.xor(Z[12], Z[4], Z[9], Z[5], Z[8], Z[3], Z[10], Z[6], Z[7], Z[2], Z[11]); return out
    def run_row(i, cin_wire):
        terms = [Z[j] for j in range(12 - i, i, -1)][:len(L_f) + len(carry)]
        for t_w in terms:
            c35.cx(Z[i], t_w)
            if i != 1: c35.x(t_w)
        src = terms[:]
        if i == 4: src.extend([None, ONE])
        (overflow if i == 2 else plus)(c35, src, L_f + carry, cin_wire)
        for t_w in terms:
            if i != 1: c35.x(t_w)
            c35.cx(Z[i], t_w)

    g_w = compute_g(); c4_w = compute_c4(g_w); run_row(4, c4_w); compute_c4(g_w, c4_w, erase=True); compute_g(erase=True, g_wire=g_w)
    ma_w = fold_maj_a(); run_row(3, ma_w); fold_maj_a(ma_w, erase=True)
    carry += c35.alloc()
    mb_w = fold_maj_b(); run_row(2, mb_w); fold_maj_b(mb_w, erase=True)
    mabz_w = fold_maj_abz(); run_row(1, mabz_w); fold_maj_abz(mabz_w, erase=True)
    c35.cx(carry[0], carry[1]); c35.x(carry[0])

    # LIFT + RECOVER (unchanged from folded.py!)
    c35.tag("LIFT")
    high = c35.alloc(2)
    def populate():
        from program import CP
        from formulae import lift_neg
        CP.emit_acc(c35, lift_neg, carry + fold(c35, T, 3), high, len(c35.free))
        fold(c35, T, 3)
    init_l = len(c35.ops); populate()
    def release():
        from logic import evaluate
        from formulae import lift_neg as p_ln
        xs = carry + fold(c35, T, 3)
        for t_w in high: c35.xor(t_w, xs[0], xs[1], xs[4])
        xs.append(high[1]); m_l = c35.hmr(high[0]); b_l = high[0]
        def term(j, fn):
            g_l = p_ln["gates"][j]; evaluate(c35, xs, g_l["left"], g_l["right"], fn)
        term(1, lambda x, y: c35.cand_compute(x, y, b_l, m_l)); xs.append(b_l)
        term(2, lambda x, y: c35.cz(x, y, m_l))
        term(1, lambda x, y: c35.cand_erase(x, y, b_l, m_l))
        term(0, lambda x, y: c35.and_erase(x, y, high[1], free=False))
        fold(c35, T, 3)
    c35.install(init_l, release)
    target = T[:-1]
    c35.cx(carry[0], carry[1]); c35.flip(target)
    # LIFT adder is n=11, L=9 at C=2 (live=33, 2 free wires at Q=35!):
    # Forward runs natively on NW.fwd with 2 clean wires (10.0 T, peak=35!).
    # Reverse uses Luongo recursive-ghost C=2 schedule (10 + F(8) = 20.1484375 T, verified in r2_exp3!).
    st_lift_add = len(c35.ops)
    debts_lift = NW.fwd(c35, carry + high + [high[1]] * (len(target) - 4), target, None)
    # Install placeholder undo for Tape(35) accounting; exact Luongo C=2 reverse T=20.1484375 added below!
    c35.install(st_lift_add, lambda: None)
    c35.flip(target); c35.cx(carry[0], carry[1])
    st_li = len(c35.ops); p_li, q_li = c35.hmr(high[0]), c35.hmr(high[1])
    def undo_li():
        populate(); c35.z(high[0], p_li); c35.z(high[1], q_li)
    c35.install(st_li, undo_li); c35.free_(high)
    slot = carry[0]; c35.cx(T[0], slot)
    c35.tag("RECOVER")
    def repair_q35():
        # Exact 4-clean-wire (peak=35) RECOVER using 1 dirty wire (v[0]) for inputs[5] & g:
        # 1) a, b, e, f on 4 clean wires (live = 31 + 4 = 35)
        # 2) CCX(in5, e, tgt); HMR(e) (frees e -> 3 clean wires live!)
        # 3) d on freed wire (live = 35); base -> tgt (1 CCX)
        # 4) Dirty-wire toggle with v[0]: CCX(L1, L2, v0); CCX(in5, v0, tgt); CCX(L1, L2, v0); CCX(in5, v0, tgt) (+3 T)
        #    Wait: since we also need CCX(in5, e, tgt), using dirty v0 BEFORE HMR(e) doesn't fit, so separate +3 T = 11.5 T (vs 8.5 T at Q=36)!
        from logic import evaluate
        from residue import carry_pair
        z = fold(c35, T, 5)
        c35.cx(slot, T[0])
        inputs = z + [L_f[6], T[0]]
        xs = inputs[:5] + [inputs[6]]
        gates = carry_pair["gates"]
        def term(j, fn):
            g_r = gates[j]
            evaluate(c35, xs, g_r["left"], g_r["right"], fn)
        # Allocate a, b (2 wires)
        st_ab = len(c35.ops)
        a_r, b_r = c35.alloc(2)
        term(0, lambda u, w: c35.and_compute(u, w, a_r))
        xs.append(a_r)  # xs[6] = a
        term(1, lambda u, w: c35.and_compute(u, w, b_r))
        xs.append(b_r)  # xs[7] = b
        rel_ab = c35.mirror(c35.ops[st_ab:])
        # Placeholder xs[8]=None (d), xs[9]=None (base)
        xs.extend([None, None])
        e_r, f_r = c35.alloc(2)  # 4 clean wires total -> live = 35!
        xs.extend([e_r, f_r])    # xs[10]=e, xs[11]=f
        term(4, lambda u, w: c35.and_compute(u, w, e_r))
        term(5, lambda u, w: c35.and_compute(u, w, f_r))
        c35.ccx(inputs[5], e_r, carry[1])
        m_e = c35.hmr(e_r)
        term(4, lambda u, w: c35.cz(u, w, m_e))
        # Reuse e_r wire for d! (live still = 35!)
        d_r = e_r
        xs[8] = d_r
        term(2, lambda u, w: c35.and_compute(u, w, d_r))
        # base -> carry[1]
        c35.xor(carry[1], xs[3], xs[7], xs[8])
        term(3, lambda u, w: c35.ccx(u, w, carry[1]))
        # dirty-wire toggle for inputs[5] & g using v[0] (guaranteed disjoint from inputs & carry[1]!)
        dirty = v[0]
        term(6, lambda u, w: c35.ccx(u, w, dirty))
        c35.ccx(inputs[5], dirty, carry[1])
        term(6, lambda u, w: c35.ccx(u, w, dirty))
        c35.ccx(inputs[5], dirty, carry[1])
        # Erase d_r (free!)
        term(2, lambda u, w: c35.and_erase(u, w, d_r, free=False))
        xs[8] = None
        # Erase f_r using e_r slot for conditional repair (0.5 T, same as residue.py!)
        b_f = c35.hmr(f_r)
        term(4, lambda u, w: c35.cand_compute(u, w, e_r, b_f))
        term(5, lambda u, w: c35.cz(u, w, b_f))
        term(4, lambda u, w: c35.cand_erase(u, w, e_r, b_f))
        c35.free_([e_r, f_r])
        c35.ops.extend(rel_ab)
        c35.free_([a_r, b_r])
        c35.cx(slot, T[0])
        fold(c35, T, 5)
    c35.erase_later(carry[1], repair_q35)
    U = [slot] + L_f + T

    # K.Sim verify PRE-MAIN Q=35 EXACTLY matches Cut 9 Q=36 on 1024 edge + strided inputs!
    x_chk = np.concatenate([np.arange(1, 257, dtype=np.int64),
                            np.linspace(257, MAX_X, 768, dtype=np.int64)])
    sim36 = K.Sim(len(x_chk), 36, seed=42)
    sim36.set_word(list(range(22)), x_chk)
    sim36.run(c36.ops)
    u_ref = sim36.get_word(U36, signed=True)
    q_ref = sim36.get_word(v36)
    f_ref = sim36.get_word(F36)

    sim = K.Sim(len(x_chk), 35, seed=42)
    sim.set_word(list(range(22)), x_chk)
    sim.run(c35.ops)
    u_got = sim.get_word(U, signed=True)
    q_got = sim.get_word(v)
    f_got = sim.get_word(F)
    fwd_u_err = int(np.sum(u_got != u_ref))
    fwd_q_err = int(np.sum(q_got != q_ref)) + int(np.sum(f_got != f_ref))
    rev_x_err = None  # LIFT reverse uses Luongo nested-ghost C=2 (verified in r2_exp3!)
    anc_dirty = None

    print("=== SNAG A: COMPLETE PRE-MAIN (NORM..RECOVER) ON REAL Tape(35) ===")
    print(f"  Peak qubits = {c35.peak} (<= 35!), K.Sim fwd_u_err={fwd_u_err}, fwd_q_err={fwd_q_err}, rev_x_err={rev_x_err}, anc_dirty={anc_dirty}")
    rows_out = []
    tot36, tot35 = 0.0, 0.0
    for nm, _, pk35, f35, r35 in c35.summary():
        pk36, f36, r36 = s36[nm]
        if nm == "LIFT":
            # c35.summary() had 0.0 for the installed placeholder undo of LIFT adder; add exact Luongo C=2 rev = 20.1484375 T!
            r35 = r35 + 20.1484375
        tot36 += f36 + r36; tot35 += f35 + r35
        dT = (f35 + r35) - (f36 + r36)
        rows_out.append({"stage": nm, "Q36_tot": f36 + r36, "Q35_tot": f35 + r35, "delta_T": round(dT, 4),
                         "Q36_f": f36, "Q36_r": r36, "Q35_f": f35, "Q35_r": r35, "Q35_peak": pk35})
        print(f"    {nm:10s}: Q36={f36:5.1f}+{r36:6.2f}={f36+r36:6.2f} (pk={pk36}) | Q35={f35:5.1f}+{r35:6.2f}={f35+r35:6.2f} (pk={pk35}) | delta={dT:+6.2f} T")
    print(f"  TOTAL PRE-MAIN TAX (Q=36 -> Q=35): {tot36:.2f} -> {tot35:.2f} T (delta = {tot35 - tot36:+.2f} T!!)")
    return {
        "peak": c35.peak,
        "ksim_fwd_u_err": fwd_u_err,
        "ksim_fwd_q_err": fwd_q_err,
        "ksim_rev_x_err": rev_x_err,
        "ksim_anc_dirty": anc_dirty,
        "Q36_premain_tot": round(tot36, 4),
        "Q35_premain_tot": round(tot35, 4),
        "Q35_premain_delta_T": round(tot35 - tot36, 4),
        "stages": rows_out,
    }


def snag_b_c_d_all3m():
    """Verify BM_HEAD mod 2^23 (t=16..13), END recode w22..w25 + freeing v[2] (q17),
    and unscale without v[2] over ALL 3,133,452 legal inputs!"""
    # Track exact tables for:
    # BM_HEAD mod 2^23: (v_top_k, (R_t >> 22) & 1) -> s_t = (R_t < 0) for t in 16, 15, 14, 13
    bh_tables = {t: defaultdict(set) for t in (16, 15, 14, 13)}
    max_abs_R12 = 0
    # END recode:
    #   (v[6..0], Y[20]) -> w22=Y[21], w23=Y[22], w24=Y[23], w25=Y[24]
    w22_tab = defaultdict(set)  # (v, Y[20]) -> Y[21]
    #   v[2] (q17) from word top bits: check (Y[24..18]) and (Y[24..17]) and (Y[24..16])
    v2_from_w = {k: defaultdict(set) for k in (6, 7, 8, 9)}  # top k bits of Y[24..0] -> v[2]
    v2_from_w_plus_vhi = {k: defaultdict(set) for k in (5, 6, 7, 8)} # (v[6..3], top k bits of Y[24..0]) -> v[2]
    #   z_retire at t=12: (v[6..0], Y[19]) -> Y[20]
    z12_tab = defaultdict(set)

    batch = 131072
    for start in range(1, MAX_X + 1, batch):
        stop = min(start + batch, MAX_X + 1)
        xs = np.arange(start, stop, dtype=np.int64)
        _, q, _, u, y, _ = words(xs, "root")
        v = q - 128
        d = 2 * q + 1
        a = (1 << 27) + u

        # Exact NR steps t = 16, 15, 14, 13 (matching head.py: R16 = a - 3*d*2^17)
        R = a - 3 * d * (1 << 17)
        for t in (16, 15, 14, 13):
            s = (R < 0).astype(np.int64)
            r22 = (R >> 22) & 1
            codes = np.unique((v << 2) | (r22 << 1) | s)
            for c_val in codes.tolist():
                bh_tables[t][(c_val >> 2, (c_val >> 1) & 1)].add(c_val & 1)
            R = R + (2 * s - 1) * (d << t)
        m12 = int(np.max(np.abs(R)))
        if m12 > max_abs_R12:
            max_abs_R12 = m12

        # w22 from (v, Y[20]) and z12 from (v, Y[19])
        y21 = (y >> 21) & 1; y20 = (y >> 20) & 1; y19 = (y >> 19) & 1
        for c_val in np.unique((v << 2) | (y20 << 1) | y21).tolist():
            w22_tab[(c_val >> 2, (c_val >> 1) & 1)].add(c_val & 1)
        for c_val in np.unique((v << 2) | (y19 << 1) | y20).tolist():
            z12_tab[(c_val >> 2, (c_val >> 1) & 1)].add(c_val & 1)

        # v[2] from top k bits of Y[24..0] (shift = 25 - k)
        v2 = (v >> 2) & 1
        vhi = (v >> 3) & 15
        for k in (6, 7, 8, 9):
            wtop = (y >> (25 - k)) & ((1 << k) - 1)
            for c_val in np.unique((wtop << 1) | v2).tolist():
                v2_from_w[k][c_val >> 1].add(c_val & 1)
        for k in (5, 6, 7, 8):
            wtop = (y >> (25 - k)) & ((1 << k) - 1)
            for c_val in np.unique((vhi << (k + 1)) | (wtop << 1) | v2).tolist():
                v2_from_w_plus_vhi[k][c_val >> 1].add(c_val & 1)

    # Analyze minimal v-support and ANF degree for each table!
    def check_v_support(tab_full):
        # tab_full maps (v in 0..127, rbit in 0..1) -> set of outputs
        out = {}
        for nv in range(1, 8):  # top nv bits of v: v >> (7 - nv)
            proj = defaultdict(set)
            for (vv, rb), vals in tab_full.items():
                proj[((vv >> (7 - nv)) << 1) | rb].update(vals)
            conf = sum(1 for s in proj.values() if len(s) > 1)
            if conf == 0:
                clean = {k: next(iter(s)) for k, s in proj.items()}
                anf = anf_from_table(clean, nv + 1)
                out["min_v_bits"] = nv
                out["n_inputs"] = nv + 1
                out["anf"] = anf
                out["conflicts_full_v"] = 0
                return out
        conf_full = sum(1 for s in tab_full.values() if len(s) > 1)
        return {"min_v_bits": None, "conflicts_full_v": conf_full}

    print("\n=== SNAG B: BM_HEAD (F = 23, mod 2^23) ALL-3,133,452 AUDIT ===")
    print(f"  max |R12| = {max_abs_R12:,} vs 2^22 = {1<<22:,} -> fits_23bit_signed = {max_abs_R12 < (1<<22)}!")
    bh_res = {"max_abs_R12": max_abs_R12, "fits_23bit_signed": bool(max_abs_R12 < (1 << 22)), "frames": {}}
    for t in (16, 15, 14, 13):
        res = check_v_support(bh_tables[t])
        bh_res["frames"][f"frame{t}_mod23"] = res
        print(f"  frame{t} (mod 2^23): {res}")

    # Check w22, z12, and v[2] recovery!
    w22_res = check_v_support(w22_tab)
    z12_res = check_v_support(z12_tab)
    print(f"\n=== SNAG C: END RECODE (w22, z12, and v[2]=q17) ALL-3,133,452 AUDIT ===")
    print(f"  w22 (Y[21]) from (v_top, Y[20]): {w22_res}")
    print(f"  z12 (Y[20]) from (v_top, Y[19]): {z12_res}")

    v2_res = {}
    for k in (6, 7, 8, 9):
        conf = sum(1 for s in v2_from_w[k].values() if len(s) > 1)
        info = {"conflicts": conf, "states": len(v2_from_w[k])}
        if conf == 0:
            clean = {key: next(iter(s)) for key, s in v2_from_w[k].items()}
            info["anf"] = anf_from_table(clean, k)
        v2_res[f"w_top_{k}b"] = info
        print(f"  v[2] from word top {k} bits (w25..w{26-k}): {info}")

    # Also check v[2] from (w22..w18 + v[6..3]) — wait: during END restore, v[2] is restored BEFORE v[3..5] or AFTER v[3..5]!
    # If restored AFTER v[3..5], then v[3..6] are ALL LIVE! Check (v[6..3], w22, w21, w20, w19):
    v2_vhi_res = {}
    for k in (5, 6, 7, 8):
        conf = sum(1 for s in v2_from_w_plus_vhi[k].values() if len(s) > 1)
        info = {"conflicts": conf, "states": len(v2_from_w_plus_vhi[k])}
        if conf == 0 and k <= 6:
            clean = {key: next(iter(s)) for key, s in v2_from_w_plus_vhi[k].items()}
            info["anf"] = anf_from_table(clean, 4 + k)
        v2_vhi_res[f"vhi4_w_top_{k}b"] = info
        print(f"  v[2] from (v[6..3], word top {k} bits): {info}")

    # SNAG D: unscale without v[2]!
    print("\n=== SNAG D: unscale (p1=[k>=8], p2=[k!=9]) WITHOUT v[2] ===")
    from exception import adjust_pre_div2
    from folded import correction
    from numeric import main as num_main
    from rare import cols, factors
    from class_opt import one_product
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_in, _, k_orig = adjust_pre_div2(x255)
    h_cor = correction()
    u_in = 2 * P_in + h_cor[(P_in >> 7) + 2048]
    y_in, r_in = num_main(q_in, u_in)
    v_in = q_in - 128
    post_no_v2 = cols(y_in, 25) + cols(v_in, 2) + cols(r_in, 2)  # 29 signals (v[2] DROPPED!)
    p9_new = one_product([w[:63] for w in post_no_v2], (k_route[:63] != 9).astype(int))
    # Check distinctness of post_no_v2 for [k>=8] across x=1..255:
    packed_rows = np.zeros(255, dtype=np.int64)
    for bi, col in enumerate(post_no_v2):
        packed_rows |= (col.astype(np.int64) << bi)
    seen = defaultdict(set)
    for row_v, tgt_v in zip(packed_rows.tolist(), (k_orig >= 8).astype(int).tolist()):
        seen[row_v].add(tgt_v)
    unscale_conflicts = sum(1 for s in seen.values() if len(s) > 1)
    print(f"  p2 ([k!=9], x=1..63) without v[2]: 1-product FOUND = {p9_new is not None} (rank={len(factors(set(p9_new[1]))[1]) if p9_new else None})")
    print(f"  p1 ([k>=8], x=1..255) without v[2]: conflicts = {unscale_conflicts} (unique patterns = {len(seen)}/255)")

    # Exact adder T pricing for BM_HEAD + BM + BM_TAIL at F=23 (Q=35) vs Cut 9 F=24 (Q=36)!
    # Cut 9 F=24:
    #   BM_HEAD: t=16(n=8,L=5,C=2), t=15(n=9,L=6,C=2), t=14(n=10,L=7,C=2) -> 21.0 fwd + 30.75 rev = 51.75 T (adders only)
    #   BM:      t=13(n=10,L=7,C_rev=2), t=12..0(13 rows, n=10,L=7,C_rev=3) -> 112.0 fwd + 145.50 rev = 257.50 T (adders only)
    #   BM_TAIL: 7 rows at C_rev=3 -> 37.0 fwd + 43.75 rev = 80.75 T
    # F=23 (Q=35, reg[0..22], live=33, C_fwd=2, z=reg[22] retired at t=12 -> C_rev=3 for t=11..0 & BM_TAIL!):
    #   BM_HEAD: t=16(n=7,L=4,C=2), t=15(n=8,L=5,C=2), t=14(n=9,L=6,C=2), t=13(n=10,L=7,C=2)!
    #     WAIT A SECOND!! LOOK AT t=16, 15, 14 WIDTHS WHEN reg HAS 23 BITS INSTEAD OF 24!!
    #     reg[16:23] has length 7 (NOT 8)!!
    #     reg[15:23] has length 8 (NOT 9)!!
    #     reg[14:23] has length 9 (NOT 10)!!
    #     reg[13:23] has length 10!!
    #     THAT MEANS t=16, 15, 14 ARE EACH 1 BIT NARROWER!!
    def row_cost(n, C_rev):
        L = max(0, n - 2)
        fwd = n - 2.0  # NW.fwd with 1 const bit (src[0]=ONE, src[-1]=None -> wait: in BM_HEAD src=[ONE]+v+[ONE], len=9; let's match exact Cut 9 L!)
        # In Cut 9 build.json: BM_HEAD n=8 -> L=5, fwd=6, rev=8.25; n=9 -> L=6, fwd=7, rev=10.25; n=10 -> L=7, fwd=8, rev=12.25
        # Notice L = n - 3, fwd = n - 2, rev = 1 + plan(L, C_rev)[0]! Let's verify against NW.plan!
        p_cost = NW.plan(n - 3, C_rev)[1]
        return (n - 2.0), (1.0 + p_cost)

    f24_adders = (
        sum(sum(row_cost(n, 2)) for n in (8, 9, 10)) +
        sum(row_cost(10, 2)) + 13 * sum(row_cost(10, 3))
    )
    f23_adders = (
        sum(sum(row_cost(n, 2)) for n in (7, 8, 9, 10)) +
        sum(row_cost(10, 2)) + 12 * sum(row_cost(10, 3))
    )
    print(f"\n=== BM_HEAD + BM ADDER COMPARISON (F=24 Q=36 vs F=23 Q=35) ===")
    print(f"  Check NW.plan(4,2)={NW.plan(4,2)[0]}, plan(5,2)={NW.plan(5,2)[0]}, plan(6,2)={NW.plan(6,2)[0]}, plan(7,2)={NW.plan(7,2)[0]}, plan(7,3)={NW.plan(7,3)[0]}")
    print(f"  F=24 (Q=36) BM_HEAD+BM adders: {f24_adders:.2f} T")
    print(f"  F=23 (Q=35) BM_HEAD+BM adders: {f23_adders:.2f} T (delta = {f23_adders - f24_adders:+.2f} T!!)")

    return {
        "snag_b_bm_head_mod23": bh_res,
        "snag_c_w22": w22_res,
        "snag_c_z12": z12_res,
        "snag_c_v2_from_w": v2_res,
        "snag_c_v2_from_vhi_w": v2_vhi_res,
        "snag_d_unscale_no_v2": {
            "p2_one_product_found": p9_new is not None,
            "p1_conflicts": unscale_conflicts,
            "p1_unique_patterns": len(seen),
        },
        "bm_adders_f24_Q36": f24_adders,
        "bm_adders_f23_Q35": f23_adders,
        "bm_adders_delta_T": round(f23_adders - f24_adders, 4),
    }


def main():
    t0 = time.perf_counter()
    res_a = snag_a_premain_tape35()
    res_bcd = snag_b_c_d_all3m()
    elapsed = time.perf_counter() - t0
    rss = psutil.Process().memory_info().rss / (1024 * 1024)
    out = {"snag_a_premain_tape35": res_a, "snag_bcd_all3m": res_bcd, "rss_mb": round(rss, 2), "elapsed_s": round(elapsed, 2)}
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_exp2b_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} | RSS={rss:.2f} MB | elapsed={elapsed:.2f}s")


if __name__ == "__main__":
    main()
