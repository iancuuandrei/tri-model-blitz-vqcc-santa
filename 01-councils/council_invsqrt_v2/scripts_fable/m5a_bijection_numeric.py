# SPDX-License-Identifier: Apache-2.0
"""M5(a): the in-place reciprocal-root bijection  n = T(v) + r,  v = round(C / sqrt n),
T(v) = round(C^2 / v^2),  C = Mb * 2^11,  for Mb in {64, 96, 128, 192}.  All 3,133,452 inputs.

A  ranges: v values, exact two's-complement width of r, cleared top bits, wrap check
B  truncation error by degree, twice:  (i) literal dossier form, leading term v/C with the integer r
   (ii) exact form with the anchor-rounding term eps_T(v) = T(v) - C^2/v^2 restored
C  exact uint64 verifier check of the best-case single word (c1 to b1 significant bits, exact
   quadratic + cubic, eps_T as a table), with the verifier's rotation price for a 32/33-rotation word
D  exact widths of the carry-free window accumulators for the linear product r * c1(v):
   rows = bits of c1int (fixed point, LSB 2^-53 turn), w-bit windows, signed accumulators
"""
import time
import numpy as np
import v2lib as L

t0 = time.time()
OUT = {}
F1 = 53                       # c1int = c1 * 2^53  (c1 = v^3 / (2 C^3) in [2^-34, 2^-31])
B1SIG = 17


def setup(Mb):
    C = Mb << 11
    vv = np.arange(0, 2 * Mb + 2, dtype=np.int64)
    T = np.zeros(len(vv), dtype=np.int64)
    T[1:] = np.round(float(C) ** 2 / vv[1:].astype(np.float64) ** 2).astype(np.int64)
    eps = np.zeros(len(vv))
    eps[1:] = T[1:] - float(C) ** 2 / vv[1:].astype(np.float64) ** 2
    c1 = np.zeros(len(vv))
    c1[1:] = vv[1:].astype(np.float64) ** 3 / (2 * float(C) ** 3)
    return C, T, eps, c1


def quant_sig(c, bits):
    e = np.floor(np.log2(np.maximum(c, 1e-300)))
    q = np.exp2(e - bits + 1)
    return np.round(c / q) * q


for Mb in (64, 96, 128, 192):
    C, T, eps, c1 = setup(Mb)
    c1int = np.round(quant_sig(c1, B1SIG) * 2.0 ** F1).astype(np.int64)
    c1int[0] = 0
    res = dict(C=C)
    vmin, vmax, rmin, rmax = 1 << 30, 0, 1 << 30, -(1 << 30)
    vseen = np.zeros(2 * Mb + 2, dtype=bool)
    tr_lit = np.zeros(4)
    tr_ex = np.zeros(4)
    chk = {b1: L.ExactCheck() for b1 in (15, 16, 17, 18)}
    chk_noeps = L.ExactCheck()
    chk_lsb = {lsb: L.ExactCheck() for lsb in (27, 28, 29)}
    # per-v r range (for the cleared-bit statement)
    rlo = np.full(2 * Mb + 2, 1 << 30, dtype=np.int64)
    rhi = np.full(2 * Mb + 2, -(1 << 30), dtype=np.int64)
    for lo, x, k, n in L.chunks():
        nf = n.astype(np.float64)
        v = np.round(C / np.sqrt(nf)).astype(np.int64)
        r = n - T[v]
        vseen[v] = True
        np.minimum.at(rlo, v, r)
        np.maximum.at(rhi, v, r)
        vf = v.astype(np.float64)
        a = float(C) ** 2 / vf ** 2
        for tag, rr, acc in (("lit", r.astype(np.float64), tr_lit), ("ex", r + eps[v], tr_ex)):
            u = rr / a
            s = np.zeros(len(x))
            p = np.ones(len(x))
            for j, cf in enumerate((1.0, -0.5, 0.375, -0.3125)):
                s += cf * p
                p *= u
                e = np.abs(L.rel_err_units(np.exp2(k.astype(float)) * (vf / C) * s, k, n)).max()
                acc[j] = max(acc[j], float(e))
        # exact integer words, units 2^-64 turn at k = 0
        lead = (v << np.int64(53)) // np.int64(Mb)                 # v / C * 2^64 = v * 2^53 / Mb
        u = (r + eps[v]) / a
        ho = (vf / C) * (0.375 * u * u - 0.3125 * u ** 3) * 2.0 ** 64
        epsterm = -(eps[v] * c1[v]) * 2.0 ** 64
        for b1 in chk:
            ci = np.round(quant_sig(c1, b1) * 2.0 ** F1).astype(np.int64)
            ti = lead - ((r * ci[v]) << np.int64(64 - F1)) + np.round(ho + epsterm).astype(np.int64)
            chk[b1].add(lo, ti.astype(np.uint64) << k.astype(np.uint64))
            if b1 == B1SIG:
                t2 = lead - ((r * ci[v]) << np.int64(64 - F1)) + np.round(ho).astype(np.int64)
                chk_noeps.add(lo, t2.astype(np.uint64) << k.astype(np.uint64))
                for lsb in chk_lsb:
                    t3 = ((ti + (1 << (lsb - 1))) >> np.int64(lsb)) << np.int64(lsb)
                    chk_lsb[lsb].add(lo, t3.astype(np.uint64) << k.astype(np.uint64))
    used = np.flatnonzero(vseen)
    rmin, rmax = int(rlo[used].min()), int(rhi[used].max())
    rbits = max(int(rmax).bit_length(), int(-rmin - 1).bit_length()) + 1
    res.update(v_min=int(used.min()), v_max=int(used.max()), v_values=int(len(used)),
               v_bits=int(np.ceil(np.log2(len(used)))), r_min=rmin, r_max=rmax,
               r_twos_complement_bits=rbits, cleared_top_bits=22 - rbits,
               wires_v_plus_r=int(np.ceil(np.log2(len(used)))) + rbits,
               wrap_free=bool(rmin >= -(1 << (rbits - 1)) and rmax < (1 << (rbits - 1))),
               log2_umax=round(float(np.log2(max(abs(rmin), rmax) / (1 << 22) * 1.0)), 3),
               max_abs_eps_T=round(float(np.abs(eps[used]).max()), 4),
               c1int_bits=int(c1int.max()).bit_length())
    res["trunc_literal_v_over_C_integer_r__deg0..3"] = [round(float(t), 4) for t in tr_lit]
    res["trunc_exact_anchor__deg0..3"] = [round(float(t), 4) for t in tr_ex]
    res["exact_uint64_best_case_by_c1_bits"] = {str(b): chk[b].result() for b in chk}
    res["exact_uint64_without_eps_table_c1_17b"] = chk_noeps.result()
    res["exact_uint64_single_word"] = {f"LSB 2^-{64 - l} ({64 - l - 3} rot)": chk_lsb[l].result(n_rot=64 - l - 3)
                                       for l in chk_lsb}
    OUT[f"Mb={Mb}"] = res
    print(Mb, {k_: v_ for k_, v_ in res.items() if not k_.startswith("exact")}, flush=True)
    for k_ in ("exact_uint64_best_case_by_c1_bits", "exact_uint64_without_eps_table_c1_17b",
               "exact_uint64_single_word"):
        print("   ", k_, res[k_], flush=True)

    # ---------------- D: carry-free window accumulators for P = r * c1int  (LSB 2^-53 turn)
    R = rbits
    acc = {}
    for w in (4, 5, 6, 8):
        nb = c1int.max().item().bit_length()
        nwin = -(-(R + nb) // w)
        mn = np.zeros(nwin, dtype=np.int64)
        mx = np.zeros(nwin, dtype=np.int64)
        for lo, x, k, n in L.chunks():
            v = np.round(C / np.sqrt(n.astype(np.float64))).astype(np.int64)
            r = n - T[v]
            ci = c1int[v]
            mag = r & ((1 << (R - 1)) - 1)
            sg = (r < 0).astype(np.int64)
            tot = np.zeros(len(x), dtype=np.int64)
            for b in range(nwin):
                A = np.zeros(len(x), dtype=np.int64)
                for j in range(nb):
                    cj = (ci >> j) & 1
                    sh = w * b - j                                   # slice of (mag << j) at window b
                    sl = (mag >> sh) if sh >= 0 else (mag << (-sh))
                    A += cj * (sl & ((1 << w) - 1))
                    p = R - 1 + j - w * b                            # sign bit position in the window
                    if 0 <= p < w:
                        A -= cj * (sg << p)
                mn[b] = min(mn[b], int(A.min()))
                mx[b] = max(mx[b], int(A.max()))
                tot += A << np.int64(w * b)
            assert (tot == r * ci).all()                             # the windows really sum to the product
        bits = [max(int(mx[b]).bit_length(), int(-mn[b] - 1).bit_length() if mn[b] < 0 else 0) + (1 if mn[b] < 0 else 0)
                for b in range(nwin)]
        acc[f"w={w}"] = dict(windows=nwin, c1_positions=nb, acc_bits=bits, rot_bits_total=int(sum(bits)),
                             carry_bits_max=int(max(bits)) - w)
        print("   windows", Mb, w, acc[f"w={w}"], flush=True)
    res["window_accumulators_linear_product"] = acc

OUT["seconds"] = round(time.time() - t0, 1)
L.dump("m5a_results.json", OUT)
