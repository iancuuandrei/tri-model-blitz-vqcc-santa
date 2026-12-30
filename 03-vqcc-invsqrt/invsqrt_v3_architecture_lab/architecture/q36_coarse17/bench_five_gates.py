# SPDX-License-Identifier: Apache-2.0
"""Benchmark exact Tape(36) Toffoli costs (fwd + rev) for FIVE + LIFT + RECOVER building blocks:
  1. Pure xag/lookup Split-Square FIVE for A=5b/6b/7b + B pairs (fr=0 and fr=1), C_entry=6 (30 live -> 6 free).
  2. Arithmetic 3*A^2 (MOD3_SANDWICH or bipolar) + small B pairs.
  3. Exact LIFT (unsigned 4-bit C in [0, 12] -> T[0..10]) and RECOVER (c1 from fold(T_new, k), L[6], c0).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
DIRECT = ARCH / "direct"
PAIRCOST = ARCH / "paircost"
for _p in (HERE, SKIP, SKIP / "vendor", DIRECT, PAIRCOST):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus
from h1 import fold
import screen_split_exact as sse


def anf_table(vals):
    v = list(int(x) for x in vals)
    n = (len(v)).bit_length() - 1
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, step << 1):
            for k in range(step):
                v[j + k + step] ^= v[j + k]
    return v


def groups(v):
    basis = {}
    for j, w in enumerate(v):
        while w:
            k = w.bit_length() - 1
            if k not in basis:
                basis[k] = [w, []]
            m, xs = basis[k]
            xs.append(j)
            w ^= m
    return list(basis.values())


def cost_partition(n, lo):
    return (1 << lo) - 1 - lo + max(0, n - lo - 1)


def fan_ccx(c, targets, a, b):
    """XOR (a & b) into every wire in targets using 1 CCX + CNOT fan."""
    if not targets:
        return
    t0 = targets[0]
    for w in targets[1:]:
        c.cx(t0, w)
    c.ccx(a, b, t0)
    for w in targets[1:]:
        c.cx(t0, w)


def xag_emit(c, x, y, vals, release=False, lo=None):
    """Clean standalone xag on skip/core.Tape (XOR lookup or HMR-release with 0-T CZ fan!)."""
    n = len(x)
    assert len(vals) == (1 << n)
    if lo is None:
        lo = max(k for k in range(1, n + 1) if cost_partition(n, k) <= len(c.free))
    assert 1 <= lo <= n and cost_partition(n, lo) <= len(c.free)
    ms = [c.hmr(w) for w in y] if release else None
    mask = (1 << len(y)) - 1
    vs = [v & mask for v in anf_table(vals)]
    ls = {1 << i: w for i, w in enumerate(x[:lo])}
    keep = []
    for k in range(1, 1 << lo):
        if k not in ls:
            b = k & -k
            a, z = ls[b], ls[k - b]
            ls[k] = c.and_compute(a, z)
            keep.append((a, z, ls[k]))
    low = [ls[i] for i in range(1, 1 << lo)]

    def linear(w, pat):
        for i, z in enumerate(y):
            if (pat >> i) & 1:
                if release:
                    if w is None:
                        c.neg(ms[i])
                    else:
                        c.z(w, ms[i])
                else:
                    c.xor(z, ONE if w is None else w)

    linear(None, vs[0])
    for i, w in enumerate(low):
        linear(w, vs[i + 1])

    def walk(k, s, t):
        base = k << lo
        linear(s, vs[base])
        for pat, ids in groups(vs[base + 1 : base + (1 << lo)]):
            a = low[ids[0]]
            for j in ids[1:]:
                c.cx(low[j], a)
            targets = [w for i, w in enumerate(ms if release else y) if (pat >> i) & 1]
            if release:
                for m in targets:
                    c.cz(s, a, m)
            else:
                fan_ccx(c, targets, s, a)
            for j in ids[1:]:
                c.cx(low[j], a)
        for i in range(t, n - lo):
            start = base + (1 << (i + lo))
            if not any(vs[start:]):
                continue
            u = c.and_compute(s, x[i + lo])
            walk(k + (1 << i), u, i + 1)
            c.and_erase(s, x[i + lo], u)

    for i, w in enumerate(x[lo:]):
        walk(1 << i, w, i + 1)
    for a, z, t in reversed(keep):
        c.and_erase(a, z, t)


def best_xag_cost(n_in, n_out, vals, n_free):
    """Measure exact forward compute + HMR-release cost of xag(n_in -> n_out) with n_free clean wires!
    Note: compute uses y_wires (allocated from n_free -> n_free - n_out scratch left for xag),
    and release HMRs y_wires FIRST (giving n_free scratch for xag release? Wait: y_wires can be freed AFTER HMR!).
    """
    best = None
    for lo_f in range(1, n_in + 1):
        if cost_partition(n_in, lo_f) > n_free - n_out:
            continue
        c = Tape(36)
        c.reclaim(range(22, 36 - n_free))  # exactly n_free free!
        xs = list(range(n_in))
        ys = c.alloc(n_out)
        i0 = len(c.ops)
        xag_emit(c, xs, ys, vals, release=False, lo=lo_f)
        tf = c.toffolis_exp(c.ops[i0:])
        # Now release via HMR (freeing ys FIRST -> n_free clean wires available for release!):
        # Actually HMR reads ys, so release frees ys right after HMR!
        i1 = len(c.ops)
        # Wait: in xag_emit(..., release=True), ms = [c.hmr(w) for w in y] runs at top,
        # so if we call c.free_(y) right after hmr inside a wrapper, ALL n_free wires are available!
        c.free_(ys)
        # Measure release cost with n_free wires:
        best_r = 1e9
        for lo_r in range(1, n_in + 1):
            if cost_partition(n_in, lo_r) > n_free:
                continue
            cr = Tape(36)
            cr.reclaim(range(22, 36 - n_free))
            # dummy ms
            xsr = list(range(n_in))
            ysr = list(range(n_in, n_in + n_out))
            xag_emit(cr, xsr, ysr, vals, release=True, lo=lo_r)
            tr = cr.toffolis_exp(cr.ops)
            if tr < best_r:
                best_r = tr
        if best is None or tf + best_r < best[0]:
            best = (tf + best_r, tf, best_r, lo_f)
    return best


def bench_add_with_xag_release(n_in, n_out, vals, tgt_len, n_free_entry, signed=False):
    """Exact Tape(36) cost of:
      alloc tmp(n_out) -> xag_compute(src -> tmp) -> plus(tmp, tgt) [optionally framed by sign]
      -> xag_release(tmp) + free(tmp) -> FULL fwd + rev!
    WAIT: in Tape, if forward does compute+add+release(HMR), then reverse does
    compute(for HMR Z/CZ? NO, reverse of HMR-release is ALLOC+xag_compute!!).
    So fwd = compute + add_fwd + release, rev = compute + add_rev + release!
    WAIT A SECOND! That means EACH pair pays compute + release TWICE (once fwd, once rev)
    UNLESS you uncompute via mirror instead of HMR!
    Compare:
      - HMR-release: (tf + tr) fwd + (tf + tr) rev = 2*(tf + tr)
      - Mirror uncompute: (2*tf) fwd + (2*tf) rev = 4*tf
    HMR-release beats mirror whenever tr < tf (ALWAYS true since fan uses 0-T CZ in release!)!
    AND EVEN BETTER: if `y` is allocated, computed via xag, added via `NW.fwd`, then `c.hmr(y)` + `xag_release`!
    WAIT: In `add_mod(tmp, tgt)` with `tmp` uncomputed by HMR-release:
      - Forward: xag_compute(tf) + NW.fwd(add_f) + xag_release(tr)
      - Reverse: xag_compute(tf) + NW.game_add(add_r) + xag_release(tr)
      Total = 2*(tf + tr) + (add_f + add_r)!
    """
    if n_free_entry - n_out < 2:
        return None
    r = best_xag_cost(n_in, n_out, vals, n_free_entry)
    if r is None:
        return None
    tot_x, tf, tr, lof = r
    # Measure NW.fwd + NW.game_add of n_out-bit src into tgt_len-bit tgt with (n_free_entry - n_out) free!
    c = Tape(36)
    c.tag("FIVE")
    c.reclaim(range(22, 36 - (n_free_entry - n_out)))
    src = list(range(n_out)) + [None] * max(0, tgt_len - n_out)
    tgt = list(range(n_out, n_out + tgt_len))
    plus(c, src, tgt, None)
    add_f = c.toffolis_exp(c.ops)
    add_r = c.toffolis_exp(c.rev(c.ops))
    return dict(
        xag_f=tf, xag_r=tr, add_f=add_f, add_r=add_r,
        total=2 * (tf + tr) + add_f + add_r,
        free_during_add=n_free_entry - n_out,
    )


def main():
    print("=== 1. EXACT xag(src -> tmp) + plus(tmp, tgt_9b) + xag_release COSTS (C_entry = 4..6) ===", flush=True)
    # Build sample tables for A=5b, 6b, 7b q0(A) mod 512, cubic(4b), and B-pair slopes!
    for a_bits in (5, 6, 7):
        stepA = 1 << (11 - a_bits)
        A = np.arange(1 << a_bits, dtype=np.int64)
        a_A = (A.astype(float) * stepA + 0.5 * stepA) / float(1 << 18)
        q0 = np.rint((2.0**26) * 0.375 * a_A * a_A).astype(np.int64) & 511
        # Test computing q0 in chunks of chunk_w bits (or full 9 bits if n_free allows)
        print(f"\n  q0(A={a_bits}b -> 9b mod 512):", flush=True)
        for n_free in (4, 5, 6):
            # Split 9 bits into chunks of size `cw` so n_free - cw >= cost_partition(a_bits, lo)!
            for chunks in [(4, 5), (3, 3, 3), (2, 2, 2, 3), (2, 3, 2, 2), (1,) * 9]:
                ok = True
                tot = 0.0
                pos = 0
                detail = []
                for cw in chunks:
                    sub_v = (q0 >> pos) & ((1 << cw) - 1)
                    if pos + cw == 9:
                        # Top chunk XORs directly into tgt[pos:] -> NO tmp wire needed if cw==1, or wait:
                        # If we just XOR into tgt[pos:] (when it's the top bit!), add is 0 T!
                        pass
                    if pos == 8 and cw == 1:
                        # Direct XOR into c1 (0 add cost, 0 tmp wire!)
                        # Actually fwd XOR + rev XOR = 2 * xag_f!
                        best_f = 1e9
                        for lo in range(1, a_bits + 1):
                            if cost_partition(a_bits, lo) <= n_free:
                                ct = Tape(36); ct.reclaim(range(22, 36 - n_free))
                                xag_emit(ct, list(range(a_bits)), [a_bits], sub_v, release=False, lo=lo)
                                tf = ct.toffolis_exp(ct.ops)
                                if tf < best_f: best_f = tf
                        if best_f >= 1e8:
                            ok = False; break
                        tot += 2 * best_f
                        detail.append(f"b8:{2*best_f:.1f}")
                    else:
                        res = bench_add_with_xag_release(a_bits, cw, sub_v, 9 - pos, n_free)
                        if res is None:
                            ok = False; break
                        tot += res["total"]
                        detail.append(f"b{pos}..{pos+cw-1}:{res['total']:.1f}")
                    pos += cw
                if ok:
                    print(f"    C={n_free} chunks={chunks}: TOTAL={tot:6.2f} T  ({', '.join(detail)})", flush=True)

    # Now test B-pair slopes!
    print("\n=== 2. EXACT B-PAIR COSTS (src=(A_top, d) -> k_out bits, added to 9-bit L+carry) ===", flush=True)
    # Pair examples:
    # A5_B6: p2=(A5+d -> 7b), p1=(A4+d -> 5b), p0=(A3+d -> 3b)
    # A6_B5: p1=(A5+d -> 6b), p0=(A4+d -> 4b), b0=(A3 -> 1b)
    # A7_B4: p1=(A4+d -> 4b), p0=(A3+d -> 2b)
    rng = np.random.default_rng(7)
    for label, n_in, n_out, max_val in [
        ("A7_B4 pair1 (5b -> 4b, max 9)", 5, 4, 9),
        ("A7_B4 pair0 (4b -> 2b, max 2)", 4, 2, 2),
        ("A7_B4 pair1 (4b -> 4b, max 9)", 4, 4, 9),
        ("A6_B4 pair1 (5b -> 5b, max 18)", 5, 5, 18),
        ("A6_B4 pair0 (4b -> 3b, max 5)", 4, 3, 5),
        ("A6_B5 pair1 (5b -> 5b, max 18)", 5, 5, 18),
        ("A6_B5 pair0 (4b -> 3b, max 5)", 4, 3, 5),
        ("A5_B6 pair2 (6b -> 6b, max 36)", 6, 6, 36),
        ("A5_B6 pair1 (5b -> 4b, max 9)", 5, 4, 9),
        ("A5_B6 pair0 (4b -> 2b, max 2)", 4, 2, 2),
        ("Cubic (4b -> 4b, max 10)", 4, 4, 10),
    ]:
        # Build realistic linear-in-A table: (3 - 2*d) * floor(k * A)
        idxs = np.arange(1 << n_in, dtype=np.int64)
        a_v = idxs >> 1
        d_v = idxs & 1
        vals = np.rint((a_v + 0.5) / (1 << (n_in - 1)) * max_val * (3 - 2 * d_v) / 3.0).astype(np.int64)
        for n_free in (4, 5):
            # Try 1-chunk or 2-chunk!
            best_p = None
            for chunks in [(n_out,), (n_out // 2, n_out - n_out // 2)] if n_out > 1 else [(1,)]:
                if 0 in chunks: continue
                ok = True; tot = 0.0; pos = 0
                for cw in chunks:
                    res = bench_add_with_xag_release(n_in, cw, (vals >> pos) & ((1 << cw) - 1), 9 - pos, n_free)
                    if res is None: ok = False; break
                    tot += res["total"]; pos += cw
                if ok and (best_p is None or tot < best_p[0]):
                    best_p = (tot, chunks)
            if best_p:
                print(f"  {label:32s} C={n_free}: TOTAL={best_p[0]:6.2f} T (chunks={best_p[1]})", flush=True)


if __name__ == "__main__":
    main()
