#!/usr/bin/env python3
"""Solve exact 3.5-T 29-bit (POST_Q1_29, POST_Q2_STUMP_29, p9_29) without q17
by exploiting the exact free nullspaces of Q1_o (on mask63 & ~A and mask63 & B)!"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from class_opt import one_product

x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29).astype(np.uint8)
one255 = (1 << 255) - 1
mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
pk29 = [int.from_bytes(np.packbits(X29[:, j], bitorder="little"), "little") for j in range(30)]

def ev255(m):
    r = 0
    while m:
        lsb = m & -m
        r ^= pk29[lsb.bit_length() - 1]
        m ^= lsb
    return r

def solve_ns(sub_mask, rhs_mask):
    b = {}
    nulls = []
    for j, col in enumerate(pk29):
        w = col & sub_mask
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in b:
                b[p] = (w, m)
                break
            a, bm = b[p]
            w ^= a
            m ^= bm
        else:
            nulls.append(m)
    z = rhs_mask & sub_mask
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in b:
            return None, []
        a, bm = b[p]
        z ^= a
        part ^= bm
    return part, nulls

def m29(m):
    assert not ((m >> 28) & 1)
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_o = tuple(m29(m) for m in scale.POST_Q1)
L0_bo = m29(scale.POST_Q2_STUMP[0])
l0bo_v = ev255(L0_bo)
L0_m, A_m, B_m = Q1_o
L0v, Av, Bv = ev255(L0_m), ev255(A_m), ev255(B_m)

_, n_l0 = solve_ns(mask63 & ~Av, 0)
_, n_a = solve_ns(mask63 & Bv, 0)
print(f"Valid free tweaks of Q1_o: dim(n_l0)={len(n_l0)} (on {(mask63&~Av).bit_count()} rows), dim(n_a)={len(n_a)} (on {(mask63&Bv).bit_count()} rows)!", flush=True)

# Also iterate tweaks! Once we change A -> na, mask63 & ~ev255(na) has a NEW nullspace for L0!
cands = {}
frontier = [Q1_o]
seen = {Q1_o}
for depth in range(3):
    nxt = []
    for l0m, am, bm in frontier:
        l0v, av, bv = ev255(l0m), ev255(am), ev255(bm)
        # Tweak L0 & B jointly on mask63 & ~av
        _, nl = solve_ns(mask63 & ~av, 0)
        for m1 in range(1 << min(len(nl), 5)):
            dl = 0
            for i, nv in enumerate(nl[:5]):
                if (m1 >> i) & 1: dl ^= nv
            nl0, nb = l0m ^ dl, bm ^ dl
            nl0v, nbv = ev255(nl0), ev255(nb)
            # Tweak A on mask63 & nbv
            _, na2 = solve_ns(mask63 & nbv, 0)
            for m2 in range(1 << min(len(na2), 5)):
                da = 0
                for i, nv in enumerate(na2[:5]):
                    if (m2 >> i) & 1: da ^= nv
                na = am ^ da
                q1v = nl0v ^ (ev255(na) & nbv)
                assert (q1v & mask63) == mask63
                surv = mask63 | (q1v & mask192)
                we = ((l0bo_v ^ mask63) & surv).bit_count()
                fp = (q1v & mask192).bit_count()
                key = (nl0, na, nb)
                if key not in seen:
                    seen.add(key)
                    cands[key] = (we, fp, surv)
                    if we <= 28 or fp <= 66:
                        nxt.append(key)
    nxt.sort(key=lambda k: (cands[k][0], cands[k][1]))
    frontier = nxt[:25]
    print(f"  depth={depth}: total={len(cands)}, top 10 (|err(L0_bo)|, fp)={[(cands[k][0], cands[k][1]) for k in sorted(cands, key=lambda k: (cands[k][0], cands[k][1]))[:10]]}", flush=True)

ordered = sorted(cands.items(), key=lambda kv: (kv[1][0], kv[1][1]))
rng = random.Random(2026)
found = None
for q1m, (we, fp, surv) in ordered[:50]:
    if we > 28:
        break
    err = (l0bo_v ^ mask63) & surv
    _, ns1 = solve_ns(err, 0)
    if not ns1:
        continue
    ns1_ev = [ev255(bv) & surv for bv in ns1]
    cands_w = []
    for _w in range(min(30, 1 << len(ns1))):
        v = 0
        w2v = surv
        for bv, bve in zip(ns1, ns1_ev):
            if rng.getrandbits(1):
                v ^= bv
                w2v ^= bve
        while True:
            bi, bw = -1, w2v.bit_count()
            for bi0, bve in enumerate(ns1_ev):
                nw = (w2v ^ bve).bit_count()
                if nw < bw:
                    bw, bi = nw, bi0
            if bi < 0:
                break
            v ^= ns1[bi]
            w2v ^= ns1_ev[bi]
        if v > 1:
            cands_w.append((w2v.bit_count(), v ^ 1, w2v))
    cands_w.sort()
    for cw1, w2c, w2v in cands_w[:4]:
        if cw1 > 75:
            continue
        w1_idx = [i for i in range(255) if (w2v >> i) & 1]
        wcols = [c & w2v for c in pk29]
        es = err & w2v
        for _t in range(100):
            sub2 = rng.sample(w1_idx, min(29, len(w1_idx)))
            sm2 = sum(1 << i for i in sub2)
            l0m = solve([c & sm2 for c in wcols], es & sm2)
            if l0m is None:
                continue
            e2 = (es ^ ev255(l0m)) & w2v
            while True:
                bj, bw = -1, e2.bit_count()
                for j in range(30):
                    nw = (e2 ^ wcols[j]).bit_count()
                    if nw < bw:
                        bw, bj = nw, j
                if bj < 0:
                    break
                l0m ^= 1 << bj
                e2 ^= wcols[bj]
            if e2.bit_count() > 19:
                continue
            _, ns2 = solve_ns(e2, 0)
            ns2_ev = [ev255(bv) & w2v for bv in ns2]
            for _u in range(30):
                u = 0
                la_v = w2v
                for bv, bve in zip(ns2, ns2_ev):
                    if rng.getrandbits(1):
                        u ^= bv
                        la_v ^= bve
                while True:
                    bi, bw = -1, la_v.bit_count()
                    for bi0, bve in enumerate(ns2_ev):
                        nw = (la_v ^ bve).bit_count()
                        if nw < bw:
                            bw, bi = nw, bi0
                    if bi < 0:
                        break
                    u ^= ns2[bi]
                    la_v ^= ns2_ev[bi]
                if u <= 1 or la_v.bit_count() > 33:
                    continue
                lb_m = solve([c & la_v for c in wcols], e2 & la_v)
                if lb_m is not None:
                    la_m = u ^ 1
                    a0, a1, a2 = w2c >> 1, la_m >> 1, lb_m >> 1
                    if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                        found = (q1m, (L0_bo, w2c, l0m, la_m, lb_m), fp, surv.bit_count(), we, cw1, e2.bit_count(), la_v.bit_count())
                        break
            if found:
                break
        if found:
            break
    if found:
        break

assert found is not None, "no hit"
q1m, st29, fp, M, we, cw1, we2, cla = found
q1c = scale._mask_eval(X29, q1m[0]) ^ (scale._mask_eval(X29, q1m[1]) & scale._mask_eval(X29, q1m[2]))
l0b, w2c, l0m, lam, lbm = st29
q2c = scale._mask_eval(X29, l0b) ^ (scale._mask_eval(X29, w2c) & (scale._mask_eval(X29, l0m) ^ (scale._mask_eval(X29, lam) & scale._mask_eval(X29, lbm))))
assert np.array_equal(q1c & q2c, (k_orig >= 8).astype(np.int64))
p9_29 = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
print(f"\nBOOM!! 3.5-T 29-BIT UNSCALE SOLVED!! fp={fp}, M={M}, |err|={we}, |W1|={cw1}, |e2|={we2}, |W1&La|={cla}")
print("  POST_Q1_29      =", q1m)
print("  POST_Q2_STUMP_29=", st29)
(OUT / "unscale_29.json").write_text(json.dumps(dict(mode="stump", POST_Q1_29=list(q1m), POST_Q2_STUMP_29=list(st29), p9_29=p9_29[1]), indent=2) + "\n")
print("100% VERIFIED & SAVED unscale_29.json!!")
