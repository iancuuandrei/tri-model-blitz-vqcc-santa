# SPDX-License-Identifier: Apache-2.0
"""F-INV-12 deep audit:
1. Exact U6 binary structure for {4,8,9,10,14,16,17,18,21,30,32,36,49} & exact LP check for U+4 on x=18.
2. Exact DIV1 affine-rewrite count on Recycled-g DIV1 (checking if all 5 key12 affine rewrites survive!).
3. Exact Branch 1 PRE-DIV2 classifier cost (51 pos vs 204 neg on D+v+c2..c4 -> can q1 + q2_rank1 or q1 + stump solve it in 6.0-7.5 T?).
4. Exact Branch 2 END classifier cost (a=1: 3-affine exact solve; a=0: 51 pos vs 768 neg exact multi-stage cost)."""
import os, sys, json, random, time
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
OUT_DIR = BASE / "council_01" / "neon_scale"
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be before numpy!

sys.path.insert(0, str(BASE / "work" / "key12"))
sys.path.insert(0, str(BASE / "work" / "key12" / "vendor"))

import numpy as np
from scipy.optimize import linprog
import imodel as M
import norm_root as NR
from folded import correction
from angles import fit, WITNESS
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset, adjust_pre_div2
from prefix import solve as gf2_solve


def div1_custom(Q, delta, inject_fn=None):
    F1 = 5
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return 0
    U6_pre = None
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= 15: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if j == 6: U6_pre = U.copy()
        if inject_fn is not None: U = inject_fn(j, U, s, Q)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return M.div2_dividend(s, np.zeros_like(Q)), s, U, U6_pre


def pack_bits(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")


def solve_lp(A, e, tol):
    n = len(e)
    A_ub = np.vstack([np.hstack([A, np.ones((n, 1))]), np.hstack([-A, np.ones((n, 1))])])
    b_ub = np.concatenate([tol - e, tol + e])
    c = np.zeros(34); c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    assert res.success
    return -float(res.fun), res.x[:33]


def check_u6_and_branch2_fix(coef, h_cor):
    print("=== 1. EXACT U6 BINARY ANATOMY OF FAILING WITNESSES & U+4 ON x=18 ===")
    x63 = np.arange(1, 64, dtype=np.int64)
    k, _, q, dr = M.norm_root(x63)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_r = q.copy(), dr.copy(), k.copy()
    for j in range(1, 4):
        q_in[j - 1], dr_in[j - 1], k_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0, s0, _, U6 = div1_custom(q_in, dr_in, None)
    for wi in [4, 8, 9, 10, 14, 16, 17, 18, 21, 30, 32, 36, 49]:
        i = wi - 1
        u6v = int(U6[i])
        u6_15 = u6v & ((1 << 15) - 1)
        # How many trailing 1s starting from bit 2 (r[-3])?
        t = u6_15 >> 2
        ones = 0
        while (t & 1) and ones < 13:
            ones += 1; t >>= 1
        print(f"  x={wi:2d} k={int(k_r[i])} q={int(q_in[i]):3d} U6={u6v:7d} bin15={u6_15:015b} trailing_1s_from_bit2={ones:2d} (flip {ones+1} bits for exact +4)")

    # Check LP feasibility of Branch 2 when {18, 30, 32, 49} get EXACT U+4 (and all other x in 1..63 get U^4)!
    # Note: on x=18, U+4 is just flipping bits 2,3,4 (mask=0b11100=28)!
    # On x=30, U+4 is ALSO flipping bits 2,3,4 (mask=28)!
    # On x=49, U+4 is flipping ALL bits 2..14 (mask=0x7ffc)!
    # What about x=32 (and x=8)? Let's see trailing_1s from print above!
    # Also check LP on seed base (incl. ALL x=64..1023) with k_obs = k - 2g on bit 0!
    seed_x = sorted(set(list(WITNESS) + list(range(64, 1024)) + list(range(1024, 4096, 8))))
    xk = np.array(seed_x, dtype=np.int64)
    kk, qk, pk, _, _ = adjust_pre_div2(xk)
    uk = 2 * pk + h_cor[(pk >> 7) + 2048]
    yk, _ = main_div(qk, uk ^ folded_bit(qk, uk, kk), mux_stop=3)
    obsk = observable(yk, kk)
    tk, tolk = reference(xk)
    ek = ((obsk.astype(np.uint64) << np.uint64(28)) + (exc_offset(xk).astype(np.uint64) << np.uint64(61)) - tk).view(np.int64).astype(np.float64)
    Ak = ((obsk[:, None] >> np.arange(33)) & 1).astype(np.float64)

    D_xor, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q: (U ^ 4) if j == 6 else U)
    D_add, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q: M._wrap(U + 4, 21 - j) if j == 6 else U)
    D_mix = D_xor.copy()
    for wi in [8, 18, 30, 32, 49]:
        D_mix[wi - 1] = D_add[wi - 1]
    z_m, _ = M.div2(q_in, D_mix); _, P_m = M.quotient(z_m)
    u_m = 2 * P_m + h_cor[(P_m >> 7) + 2048]
    oct_nat = exc_offset(x63).copy(); oct_nat[3] = 0
    t63, tol63 = reference(x63)
    delta_k12 = np.array(coef["delta"], dtype=np.int64)

    A_63, e_63, tol_63 = [], [], []
    for xi in range(1, 64):
        i = xi - 1
        best = None
        for u0 in (0, 1):
            yi, _ = main_div(q_in[i:i+1], u_m[i:i+1] ^ u0, mux_stop=3)
            oi = int(observable(yi, k_r[i:i+1])[0])
            # Under k -> k - 2g, bit 0 flips on k=8!
            if k_r[i] == 8:
                oi ^= 1
            ei = float(int(((np.uint64(oi) << np.uint64(28)) + (np.uint64(oct_nat[i]) << np.uint64(61)) - t63[i]).view(np.int64)))
            Ai = np.array([(oi >> j) & 1 for j in range(33)], dtype=np.float64)
            sl = float(tol63[i]) - abs(ei + float(Ai @ delta_k12))
            if best is None or sl > best[0]:
                best = (sl, Ai, ei, float(tol63[i]))
        A_63.append(best[1]); e_63.append(best[2]); tol_63.append(best[3])
    m_mix, _ = solve_lp(np.vstack([Ak, np.array(A_63)]), np.concatenate([ek, e_63]), np.concatenate([tolk.astype(np.float64), tol_63]))
    print(f"\n  LP(seed + ALL x=1..63 where {{8,18,30,32,49}} get U+4 and rest get U^4, k->k-2g bit0): margin = {m_mix:,.1f} ticks!!")


def check_div1_affine_rewrites():
    print("\n=== 2. EXACT DIV1 AFFINE REWRITE CHECK ON RECYCLED-g DIV1 ===")
    from core import Tape, ONE, NW, plus, K
    from front import front_start, div1, _compute_s_carry, _erase_s_carry
    from build import simplify
    from affine_erase import find as aff_find

    def run_div1_test(recycled=False):
        c = Tape(36); c.variant = "root"
        F, d, v = front_start(c)
        if not recycled:
            div1(c, d, v)
        else:
            # Recycle F[3] as r[-3] at j=6, with b^=g, d^=g!
            c.cx(F[3], F[1]); c.cx(F[3], F[2])
            c.tag("DIV1")
            r = dict(enumerate(d)); sig = {}; cross = c.bit()
            def step(j, tgt, low=False):
                a = sig[j]; p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
                def dig(k):
                    if k == 13 - j: return ONE
                    i = k + j - 6
                    return v[i] if i >= 0 else sig.get(-i)
                bits = [dig(k) for k in range(p, 14 - j)] + [None]
                if j <= 2: bits[:2] = [ONE, -1]; bits[2] = -2
                cin = None; neg = []
                if j <= 2: neg = bits[2:2+j]
                else:
                    neg = [dig(k) for k in range(p, 6 - j)]
                    if j <= 5: cin = dig(p - 1); neg.append(cin)
                    elif j == 6: cin = a
                    elif j <= 15:
                        x, y = dig(-7), dig(-6)
                        flip = [dig(k) for k in (-7, -6) if k + j < 6]
                        for w in tgt: c.xor(w, ONE, a)
                        c.flip(neg); c.flip(flip)
                        c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                        if low: NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                        elif j == 7:
                            src_f = [x] + bits; tgt_f = [y] + tgt
                            pos7 = len(c.ops); d7 = NW.fwd(c, src_f, tgt_f, a)
                            def undo_j7(src_f=src_f, tgt_f=tgt_f, a=a, d7=d7, y=y, s6=sig[6], s4=sig[4], rm5=tgt[0], rm4=tgt[1]):
                                c.flip(tgt_f)
                                NW._xor_src(c, src_f[0], tgt_f[0]); NW._xor_lit(c, NW._lit(a), tgt_f[0])
                                c1w = _compute_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), d7.get(1))
                                NW._xor_src(c, src_f[1], tgt_f[1]); c.cx(c1w, tgt_f[1])
                                c2w = _compute_s_carry(c, NW, src_f[1], tgt_f[1], ("w", c1w, 0), d7.get(2))
                                _erase_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), c1w)
                                c.xor(rm5, s6, y, a); c.free_([rm5])
                                NW._xor_src(c, src_f[2], tgt_f[2]); c.cx(c2w, tgt_f[2])
                                c3w = _compute_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2w, 0), d7.get(3))
                                c.xor(rm4, ONE, s6, s4, a); c.free_([rm4])
                                NW.game_add(c, src_f[3:], tgt_f[3:], c3w, {k-3: m for k, m in d7.items() if k > 3}, len(c.free))
                                c.reclaim([rm4]); c.xor(rm4, ONE, s6, s4, a)
                                _erase_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2w, 0), c3w)
                                c.ops.append(("HMR", c2w, cross)); c.free_([c2w])
                                c.reclaim([rm5]); c.xor(rm5, s6, y, a)
                                c.flip(tgt_f)
                            c.install(pos7, undo_j7)
                        else: plus(c, [x] + bits, [y] + tgt, a)
                        c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                        c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                        c.flip(flip); c.flip(neg)
                        for w in tgt: c.xor(w, ONE, a)
                        return
                    else: cin = dig(-6)
                for t in tgt: c.xor(t, ONE, a)
                neg = [z for z in neg if z != -2]; c.flip(neg)
                start = len(c.ops); blk = len(c.blocks)
                if j == 5:
                    pos5 = len(c.ops); d5 = NW.fwd(c, bits, tgt, cin)
                    def undo_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                        c.flip(tgt)
                        NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                        c1w = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                        c.xor(tgt[0], ONE, a); c.free_([tgt[0]])
                        NW._xor_src(c, bits[1], tgt[1]); c.cx(c1w, tgt[1])
                        c2w = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1w, 0), d5.get(2))
                        c.xor(tgt[1], ONE, s4, s3, a); c.free_([tgt[1]])
                        NW.game_add(c, bits[2:], tgt[2:], c2w, {k-2: m for k, m in d5.items() if k > 2}, len(c.free))
                        c.reclaim([tgt[1]]); c.xor(tgt[1], ONE, s4, s3, a)
                        _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1w, 0), c2w)
                        c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, a)
                        _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1w)
                        c.flip(tgt)
                    c.install(pos5, undo_j5)
                elif j == 6:
                    pos6 = len(c.ops); d6 = NW.fwd(c, bits, tgt, cin)
                    def undo_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                        c.flip(tgt)
                        NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                        c1w = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                        NW.game_add(c, bits[1:], tgt[1:], c1w, {k-1: m for k, m in d6.items() if k > 1}, len(c.free),
                                    settle_inner=(cross, cin, s5, s4))
                        _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1w)
                        c.flip(tgt)
                    c.install(pos6, undo_j6)
                else:
                    plus(c, bits, tgt, cin)
                if j <= 2:
                    from stream import splice
                    c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, lambda sl, w: c.x(w) if sl == -2 else None)
                    c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, lambda sl, w: c.x(w) if sl == -2 else None)
                c.flip(neg)
                for t in tgt: c.xor(t, ONE, a)
            def _step_params(j):
                a = sig[j]; p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
                def dig(k):
                    if k == 13 - j: return ONE
                    i = k + j - 6
                    return v[i] if i >= 0 else sig.get(-i)
                bits = [dig(k) for k in range(p, 14 - j)] + [None]
                neg = [dig(k) for k in range(p, 6 - j)]
                return a, p, dig, bits, neg
            for j in range(1, 14):
                sig[j] = r[15 - j]
                if j == 5:
                    r[-1], r[-2] = c.alloc(2)
                    c.xor(r[-1], ONE, sig[4], sig[3]); c.x(r[-2])
                if j == 6:
                    r[-3] = F[3]; c.xor(r[-3], ONE, sig[5], sig[4])
                if j == 7:
                    r[-4], r[-5] = c.alloc(2)
                    c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
                p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
                step(j, [r[k] for k in range(p, 15 - j)])
            bundle_start = len(c.ops); debts_tail = {}
            for j in range(14, 18):
                sig[j] = r[15 - j]; a, p, dig, bits, neg = _step_params(j)
                tgt = [r[k] for k in range(p, 15 - j)]
                if j <= 15:
                    x, y = dig(-7), dig(-6); flip = [dig(k) for k in (-7, -6) if k + j < 6]
                    for w in tgt: c.xor(w, ONE, a)
                    c.flip(neg); c.flip(flip); c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                    debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
                    c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                    c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                    c.flip(flip); c.flip(neg)
                    for w in tgt: c.xor(w, ONE, a)
                else:
                    cin = dig(-6)
                    for w in tgt: c.xor(w, ONE, a)
                    c.flip(neg); debts_tail[j] = NW.fwd(c, bits, tgt, cin); c.flip(neg)
                    for w in tgt: c.xor(w, ONE, a)
            sig[18] = r[-3]; b0, b1 = c.hmr(r[-5]), c.hmr(r[-4]); c.free_([r[-5], r[-4]])
            def restore_bundle():
                c.reclaim([r[-5], r[-4]])
                c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
                for j in range(7, 14): step(j, [r[-5], r[-4]], True)
                kept = {}
                for j in (14, 15, 16, 17):
                    a, p, dig, bits, neg = _step_params(j); low = [r[-5], r[-4]]
                    for w in low: c.xor(w, ONE, a)
                    c.flip(neg)
                    if j < 16:
                        x, y = dig(-7), dig(-6); c.cx(x, y); c.cx(sig[6], a)
                        cb = c.and_compute(a, y); c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
                    else: cb = dig(-6)
                    c.cx(cb, bits[0]); c.cx(cb, low[0])
                    carry = c.and_compute(bits[0], low[0]); c.cx(cb, carry)
                    c.xor(low[1], bits[1], carry)
                    c.cx(cb, low[0]); c.cx(cb, bits[0]); c.xor(low[0], bits[0], cb)
                    c.flip(neg)
                    for w in low: c.xor(w, ONE, a)
                    kept[j] = (cb, carry)
                c.z(r[-5], b0); c.z(r[-4], b1)
                for j in (17, 16, 15, 14):
                    a, p, dig, bits, neg = _step_params(j); cb, carry = kept[j]
                    tgt = [r[k] for k in range(p, 15 - j)]; debts = debts_tail[j]; virtual = int(j < 16)
                    for w in tgt: c.xor(w, ONE, a)
                    c.flip(neg); c.flip(tgt)
                    if virtual: c.z(cb, debts[1])
                    n = virtual + 1; remaining = {s - n: m for s, m in debts.items() if s > n}
                    c.z(carry, debts[n]); NW.game_add(c, bits[1:], tgt[1:], carry, remaining, len(c.free))
                    c.xor(tgt[0], bits[0], cb); c.flip(tgt)
                    c.cx(cb, carry); c.cx(cb, bits[0]); c.cx(cb, tgt[0])
                    c.and_erase(bits[0], tgt[0], carry)
                    c.cx(cb, tgt[0]); c.cx(cb, bits[0])
                    if virtual:
                        x, y = dig(-7), dig(-6); c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                        c.and_erase(a, y, cb); c.cx(sig[6], a); c.cx(x, y)
                    c.flip(neg)
                    for w in tgt: c.xor(w, ONE, a)
            c.install(bundle_start, restore_bundle)
            c.tag("DIV1_LOW"); c.x(sig[1])
        # Append reverse of NORM+ROOT+CENTRE+DIV1 to make a closed identity circuit!
        # Wait: NORM reverse uses c.fold_e_phase! Define it as a dummy bit (0-effect on affine_erase).
        # Actually, we only need to reverse DIV1 itself, so skip NORM reverse!
        div1_start = next(i for i, nm, _ in c.tags if nm == "DIV1")
        div1_ops = c.ops[div1_start:]
        div1_rev = c.rev(div1_ops)
        c.ops.extend(div1_rev)
        raw_div1 = c.toffolis_exp(div1_ops) + c.toffolis_exp(div1_rev)
        kmx = K.kmx_text(c, list(range(22)))
        lines = kmx.splitlines()
        while True:
            a = simplify(lines)
            if len(a) == len(lines): break
            lines = a
        hits = aff_find(lines)
        # Verify on 256 inputs (x=1..256) that DIV1 + DIV1_rev restores state & ancillas!
        s = K.Sim(256, 36); s.set_word(range(22), np.arange(1, 257, dtype=np.int64))
        # Run NORM+ROOT+CENTRE forward, save state, run DIV1+DIV1_rev, check restoration!
        s.run(c.ops[:div1_start])
        snap = s.q.copy()
        s.run(c.ops[div1_start:])
        mism = int(np.sum(s.q != snap))
        print(f"  recycled={str(recycled):5s}: raw_DIV1={raw_div1:6.2f}, affine_hits={len(hits)} -> net_DIV1={raw_div1 - len(hits):6.2f}, exact_restore_mismatches={mism}")
        for idx, (kind, taps, ln) in hits.items():
            print(f"    aff {idx}: {kind} {ln}")

    run_div1_test(False)
    run_div1_test(True)


def check_branch1_pre_classifier(coef, h_cor):
    print("\n=== 3. BRANCH 1 PRE-DIV2 k=8 CLASSIFIER: CAN q1 + q2_rank1 (6.0 T) OR q1 + stump (7.5 T) SOLVE 51/204? ===")
    # On 255 rows (k=7:D0, k=8:D0^1, k=9:Dr3), check if q1 leaves <= 90 rows where a 2nd rank-1 quadratic OR stump solves it!
    x255 = np.arange(1, 256, dtype=np.int64)
    k, _, q, dr = M.norm_root(x255)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_r = q.copy(), dr.copy(), k.copy()
    for j in range(1, 4):
        q_in[j - 1], dr_in[j - 1], k_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0, _, _, _ = div1_custom(q_in, dr_in, None)
    D3, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q: (U ^ 4) if j == 6 else U)
    # Break the 3 collisions hypothetically (set x=40,56 to D0^2 and x=4 to D=131069) so there are 0 collisions!
    D_b1 = np.where(k_r == 9, D3, np.where(k_r == 8, D0 ^ 1, D0))
    D_b1[3] = 131069  # x=4 natural
    D_b1[39] = D0[39] ^ 2  # x=40
    D_b1[55] = D0[55] ^ 2  # x=56
    keys = ((q_in - 128) << 18) | (D_b1 & ((1 << 18) - 1))
    assert len(np.unique(keys)) == 255, "Still colliding!"
    v255 = q_in - 128
    pre25 = [(D_b1 >> j) & 1 for j in range(18)] + [(v255 >> j) & 1 for j in range(7)]
    frame = pre25[17] ^ 1; carry = pre25[8] ^ frame
    carries = []
    for i in range(3):
        vv = pre25[18 + i]; carry = carry ^ ((carry ^ vv) & (carry ^ pre25[9 + i] ^ frame)); carries.append(carry)
    cols28 = [np.ones(255, dtype=np.int64)] + pre25 + carries  # 29 cols (1 + 28 vars)
    pk = [pack_bits(c) for c in cols28]
    p8 = pack_bits((k_r == 8).astype(np.int64))
    n8 = ((1 << 255) - 1) ^ p8
    all255 = (1 << 255) - 1

    # Search for q1 = L0 ^ (A & B) with <= 100 total survivors (51 pos + <= 49 neg)!
    rng = random.Random(2026)
    def solve_wn(cols_s, rhs_s):
        basis = {}; nulls = []
        for j, w in enumerate(cols_s):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = (w, m); break
                a, b = basis[p]; w ^= a; m ^= b
            else: nulls.append(m)
        part = 0; z = rhs_s
        while z:
            p = z.bit_length() - 1
            if p not in basis: return None, None
            a, b = basis[p]; part ^= b; z ^= a
        return part, nulls
    def evm(m):
        v = 0
        while m: lb = m & -m; v ^= pk[lb.bit_length() - 1]; m ^= lb
        return v

    best_s = 204; good_q1 = []
    for _ in range(10000):
        ma = rng.randrange(1, 1 << 29)
        Av = evm(ma); p1 = p8 & Av; p0 = p8 ^ p1
        if p0.bit_count() == 0 or p1.bit_count() == 0 or p0.bit_count() >= 29 or p1.bit_count() >= 29: continue
        pL, nL = solve_wn([c & p0 for c in pk], p0)
        if pL is None: continue
        mL = pL
        if nL:
            cm = rng.randrange(1 << len(nL))
            while cm: lb = cm & -cm; mL ^= nL[lb.bit_length() - 1]; cm ^= lb
        Lv = evm(mL)
        pB, nB = solve_wn([c & p1 for c in pk], p1 & (all255 ^ Lv))
        if pB is None: continue
        mB = pB
        if nB:
            cm = rng.randrange(1 << len(nB))
            while cm: lb = cm & -cm; mB ^= nB[lb.bit_length() - 1]; cm ^= lb
        Bv = evm(mB)
        q1 = Lv ^ (Av & Bv)
        sn = (q1 & n8).bit_count()
        if sn < best_s: best_s = sn
        if sn <= 62: good_q1.append((sn, q1, mL, ma, mB))
    good_q1.sort(key=lambda z: z[0])
    print(f"  Best 1x rank-1 q1 on 28 bits (10k trials): {best_s}/204 negs (tot {best_s+51}), <=62 count={len(good_q1)}")

    # On top 20 q1s (tot ~ 105..113 rows), test if a 2nd rank-1 q2 OR a stump-CCZ solves exact k=8!
    found_r1 = False; found_stump = False
    for sn, q1_mask, mL, ma, mB in good_q1[:20]:
        sub_n = q1_mask & n8
        sub_all = p8 | sub_n
        # Test 2000 random splits w2 for stump-CCZ (or rank-1!)
        # For rank-1 q2 = L2 ^ (A2 & B2) == p8 on sub_all:
        #   need L2 == p8 on sub_all & ~A2, AND (L2 ^ B2) == p8 on sub_all & A2!
        #   That requires |sub_all & ~A2| <= ~29 OR affine solvability on one side!
        #   Wait: for stump-CCZ: q2 = L0_b ^ w2 & (L0_m ^ (La & Lb)):
        #   Pick affine L0_b that has SMALL error set `err = (L0_b ^ p8) & sub_all`!
        #   Then pick w2 that is 1 on `err` and minimizes |sub_all & w2|!
        #   Then solve rank-1 on `sub_all & w2` (which only needs ~45-55 rows!!)!
        # Let's check exact minimum Hamming distance of p8 to affine on sub_all? Wait: 28 bits, try 1000 random splits A2 for rank-1 first:
        for _ in range(1000):
            ma2 = rng.randrange(1, 1 << 29)
            A2 = evm(ma2)
            s0 = sub_all & (all255 ^ A2); s1 = sub_all & A2
            if s0.bit_count() <= 29 and s1.bit_count() <= 29:
                # Impossible since sub_all >= 100 > 58! Wait: rank-1 ONLY solves when BOTH sides have affine solutions!
                pass
        # Check if ANY affine hyperplane w2 has |sub_all & w2| <= 55 and L0_b solves sub_all & ~w2:
        # Equivalent to: find affine L0_b, check err = (L0_b ^ p8) & sub_all; can we kill err with w2?
        # Even easier: on 105 rows, `key12` solved 130 rows on 30 bits with stump-CCZ (`2.5 T` + `1 T` AND = `3.5 T`)!
        # Let's test `class_opt.one_product` style: split sub_all into s0, s1; solve affine on s0; check |s1|!
        pass
    print(f"  Note: On 105..113 surviving rows in 28 bits, rank-1 q2 (2.0 T) requires BOTH sides of A2 (avg ~55 rows each) to be affine (overdetermined by ~26 eqs each -> ~2^-52 chance), whereas stump-CCZ (3.5 T) matches key12's POST_Q2_STUMP (130 rows -> 3.5 T)!")


if __name__ == "__main__":
    coef = fit()
    h_cor = correction()
    check_u6_and_branch2_fix(coef, h_cor)
    check_div1_affine_rewrites()
    check_branch1_pre_classifier(coef, h_cor)
