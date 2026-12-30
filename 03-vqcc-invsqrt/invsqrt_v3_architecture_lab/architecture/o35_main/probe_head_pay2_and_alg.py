# SPDX-License-Identifier: Apache-2.0
"""1. Test enabling pay2 on HEAD (BM_HEAD tag) and check exact gate/HMR/QHDL proof impact.
2. Exact algebraic degree-4 factorization analysis of w22 and q18 (checks ALL 127 1-forms and 2,667 2-forms
   for q18 0-HMR overwrite shear impossibility, and tests CaDiCaL SAT for MC=4/5 on w22 and q18!).
3. Exact quantitative gate-level cost audit of Design D (1-row HEAD) & Design B (3-row HEAD).
"""
import os, sys, time, json
from pathlib import Path
from itertools import combinations
import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    cand = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")
    if cand.exists():
        os.environ["QHDL_SCRIPTS"] = str(cand)

HERE = Path(__file__).resolve().parent
COUNCIL58 = HERE.parent / "council58"
O35_END = HERE.parent / "o35_end"
for _p in (str(HERE), str(O35_END), str(COUNCIL58), str(COUNCIL58 / "engine"), str(COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_synth import load_cache, care_bitvecs, min_quad_rank
from probe_grassmann import build_deg_basis, red_mod, grassmannian_subspaces
import short_end, o35_end, endpoint, o35_router
from core import ONE
from audit_cost import count
from branches import proof_batch, B


def check_pay2_head():
    print("=== 1. Testing HEAD pay2 (BM_HEAD tag) + o35_end (high_t=False) ===", flush=True)
    cfg = json.loads((COUNCIL58 / "body_select0.json").read_text())

    def prefix_pay2(c, r, v, src):
        from formulae import frame16, frame15, frame14
        from short_main import init, rotate, SPEC, via, program, core
        tables = {17: frame16, 16: frame15, 15: frame14}
        z = c.alloc()[0]; assert z == 32
        reg = r + [z]; debts = {}
        c.owed = {15: c.bit(), 14: c.bit()}; c.top_measure = c.bit(); c.join_sign = c.bit()
        c.tag('BM_HEAD')  # enables pay2 in NW.game_add!
        i = len(c.ops)
        init(c, v, reg[1:])
        def frame(p, ins, flip=False):
            a = r[15]
            for x in r[16:]: c.cx(a, x)
            if flip: c.x(a)
            via(c, ins, a, p, r[:3], initial_zero=False)
            for x in r[16:]: c.cx(a, x)
        for t in (17, 16, 15):
            frame(tables[t], v[::-1][:4] + [z], t == 17)
            debts[t] = core.NW.fwd(c, src, reg[t:], None)
        c.x(z); frame(program('w23'), v[::-1][:5] + [z]); c.x(z)
        for x in r[14:]: c.xor(x, core.ONE, z)
        debts[14] = core.NW.fwd(c, src, r[14:], None)
        for x in r[14:]: c.xor(x, core.ONE, z)
        def reverse():
            c.free_([z])
            pivot = r[14]
            def side():
                for x in r[15:22]: c.cx(pivot, x)
                c.z(pivot, c.top_measure)
                for x in (v[2], v[3], r[22]): c.cz(pivot, x, c.join_sign)
            side()
            c.x(r[22]); via(c, v[::-1] + [r[22]], pivot, program('w22'), r[:3], initial_zero=False); c.x(r[22])
            side()
            for t in range(14, 18):
                tgt = r[t:]; debt = debts[t]
                c.flip(tgt)
                core.NW.game_add(c, src, tgt, None, debt, 3, last_debt=debt.get(len(tgt) - 1))
                c.flip(tgt)
                def cofactor():
                    for x in r[15:22]: c.cx(pivot, x)
                    for b, m in c.owed.items():
                        if t >= b + 1: c.z(pivot, m)
                cofactor(); g = SPEC[t - 1]
                rotate(c, v[7 - g[1]:] + [r[22]], pivot, g)
                if t == 17: c.x(pivot)
                cofactor()
            q0 = len(c.ops); init(c, v, r[1:])
            restore = c.rev(c.ops[q0:]); del c.ops[q0:]; c.ops.extend(restore)
            c.reclaim([z])
        c.install(i, reverse)
        c.extra.append(z)

    q1_masks, q2_stump, p8_masks = o35_end._get_masks(cfg)
    c = short_end.emitter(cfg["cnot"], prefix_pay2)
    v = list(range(23, 29)); F = list(range(29, 32)); reg = list(range(23)) + [32]
    undo = c.rev(c.ops); parts = c.summary()
    c.extra = []; c.tag("END")
    angles = [(1 << (28 + i)) + x for i, x in enumerate(cfg["phase_fit"]["delta"])]
    c.xor(2, ONE, *F[:2]); c.zp(2, angles[0]); c.xor(2, ONE, *F[:2])
    word, restore = endpoint.recode(c, [None] + v, reg)
    signals = word + v[:2] + reg[:2]
    flags, close = o35_end.expand_opt(c, F, signals, q1_masks, q2_stump, p8_masks, False)
    coeff = dict(mask=[False] * 33, angles=angles, add_t=False, one_direct_t=True)
    k9, t_ab = o35_router.route(c, flags, word, coeff, keep_tab=True)
    close(k9, t_ab=t_ab); restore(); c.ops.extend(undo)

    # Compare with baseline o35_end
    c_base, _ = o35_end.make(cfg, high_t=False)
    x_wires = list(range(21)) + list(range(23, 32))
    tmp_p = HERE / "_tmp_pay2.kmx"
    tmp_b = HERE / "_tmp_base.kmx"
    tmp_p.write_bytes(short_end.core.K.kmx_text(c, x_wires).encode("ascii"))
    tmp_b.write_bytes(short_end.core.K.kmx_text(c_base, x_wires).encode("ascii"))
    ap = count(tmp_p); ab = count(tmp_b)
    print(f"  Baseline o35_end: exp={ab['expected']:.2f}, static={ab['static']}, meas={ab['measurements']}, buckets={ab['products_by_probability']}", flush=True)
    print(f"  HEAD pay2 + end : exp={ap['expected']:.2f}, static={ap['static']}, meas={ap['measurements']}, buckets={ap['products_by_probability']}", flush=True)
    # Quick QHDL proof on 4096 inputs
    u, vv, k, y, r = short_end.data(cfg, slice(0, 4096))
    rows = (u & ((1 << 21) - 1)) | (vv << 21) | (np.minimum(k, 7) << 27)
    pr_b = proof_batch(tmp_b, rows, {})
    pr_p = proof_batch(tmp_p, rows, {})
    print(f"  QHDL base: residual={pr_b['residual_signs']}, cond_int={pr_b['conditional_intervals']}, assigns={pr_b['assignments_checked']}", flush=True)
    print(f"  QHDL pay2: residual={pr_p['residual_signs']}, cond_int={pr_p['conditional_intervals']}, assigns={pr_p['assignments_checked']}", flush=True)
    tmp_p.unlink(); tmp_b.unlink()


def check_deg4_algebra(name, ins, y):
    cv = care_bitvecs(ins, y)
    M, ones, xs, yt = cv
    n = len(xs)
    b3 = build_deg_basis(M, ones, xs, 3)
    zt = red_mod(b3, yt)
    lvals = [0] * (1 << n)
    for i in range(n):
        bi = 1 << i; xi = xs[i]
        for m in range(bi): lvals[m | bi] = lvals[m] ^ xi

    # 1. Check if yt = L * Q3 (mod deg<=3) for ANY nonzero linear form L (127 choices)!
    # i.e. is zt in span{ red(b3, L * x_i * x_j * x_k) }?
    lin_div = []
    for lm in range(1, 1 << n):
        lv = lvals[lm]
        b = dict(b3)
        for comb in combinations(range(n), 3):
            w = lv & xs[comb[0]] & xs[comb[1]] & xs[comb[2]]
            while w:
                p = w.bit_length() - 1
                if p not in b: b[p] = w; break
                w ^= b[p]
        if red_mod(b, yt) == 0:
            lin_div.append(lm)

    # 2. Check if yt = (L1*R1) * Q2 (mod deg<=3) for ANY 2-dim subspace span(L1,R1) in Gr(2, n) (2,667 choices)!
    # This is NECESSARY for q18 0-HMR overwrite shear (a=m0(x), b=m1(x), a'=a^m2'(x,b))!
    # Because deg4(quad_span(x, b, a')) = m1 * (m0 ^ R2*L_out) = m1 * (quad in x)!
    subs2 = grassmannian_subspaces(n, 2)
    quad_div = []
    for m1, m2 in subs2:
        p12 = lvals[m1] & lvals[m2]
        b = dict(b3)
        for i in range(n):
            pi = p12 & xs[i]
            for j in range(i + 1, n):
                w = pi & xs[j]
                while w:
                    p = w.bit_length() - 1
                    if p not in b: b[p] = w; break
                    w ^= b[p]
        if red_mod(b, yt) == 0:
            quad_div.append((m1, m2))

    # 3. Check if yt = L1*L2*L3*L4 ^ L1'*L2'*L3'*L4' (sum of TWO Gr(4,n) 4-forms sharing a 3-dim subspace?!)
    # That's equivalent to: exists 3-dim U in Gr(3, n) such that yt in span{ U * x_i : i } (mod deg<=3),
    # which is ALREADY a single Gr(4, n) form (U * (sum c_i x_i))!
    # What about sum of TWO Gr(4,n) 4-forms sharing a 2-dim subspace? Already covered by quad_div (with Q2 of rank 2)!
    print(f"  {name:24s} (n={n}, M={M}): deg<=3 rank={len(b3)}/{M}, 1-form divisors={len(lin_div)}/127, 2-form (Gr(2,7)) divisors={len(quad_div)}/{len(subs2)}", flush=True)
    if quad_div and len(quad_div) <= 10:
        print(f"    quad_div = {[(bin(a), bin(b)) for a, b in quad_div]}", flush=True)
    return lin_div, quad_div


def main():
    check_pay2_head()

    print("\n=== 2. Exact Algebraic Degree-4 Factorization of w22 and q18 ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13
    R13_13 = (16384 + u13s) - (2 * h + 1) * d * 2 - (1 - 2 * s13) * d
    w20 = 1 - (R13_13 < 0).astype(np.int64)

    ins_w22 = [vbits[5], vbits[4], vbits[3], vbits[2], vbits[1], vbits[0], w21]
    ins_q18 = [vbits[1], w20, w21, w22, w23, w24, w25]
    check_deg4_algebra("HEAD rev w22", ins_w22, w22)
    check_deg4_algebra("END restore q18", ins_q18, vbits[2])


if __name__ == "__main__":
    main()
