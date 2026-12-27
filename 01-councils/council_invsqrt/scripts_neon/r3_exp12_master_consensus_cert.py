"""Round 3 Exp 12: Master Consensus Certification & Complete 100%-Emitted Audit.
Tests & certifies on real Kickmix Tape gates + K.Sim + ALL 3,133,452 legal inputs:
  1. Exact emitted multi-stage LIFT+RECOVER for DD5 (Q=34,35), DD4 (Q=34 k3 & k4 Contender A), and CR6 (Q=34,35).
  2. Exact ALL-3.13M-input LP cert + emitted HO for DD7 Q=35 (fixing q2_cut/q3_cut).
  3. Exact ALL-3.13M-input LP cert + K.Sim-verified emitted Front/HO/MAIN for CR6 Q=34 & Q=35 (m=6 Continued-Root + 0-T RPS-1!).
  4. Exact ALL-3.13M-input LP cert + emitted Front/HO/MAIN for CR7 Q=35 (#44 dropped to Q=35 via 0-T RPS-1 without slot!).
Strictly CPU-only, RAM <= 230 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
E44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave11_62837_sub58k\src")
ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
NEON_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(ASTRA_DIR))
sys.path.insert(2, str(NEON_DIR))

import core, front, arithmetic
from core import Tape, ONE, row, plus, NW, K
from fit import solve
from r2_fuse import do_div, chunks, idx, N, MOD
from root3 import ref as ref_truth
from r3_exp5_tetrahedral_ho_cert_and_emit import price_rot
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2, pack_intervals
from r3_exp10_final_ho_mul3_and_scoreboard import emit_poly_mul3_enabled
from r3_exp11_complete_all_contenders_audit import emit_poly_cr_or_dd

def synth_env_fast_anybits(m, D, A, B, post, cr=False):
    """Exact complete-interval envelope synthesis for ANY bits <= 14 in <0.4s!"""
    p, u, b, L = D
    bits = 27 - m - B
    if bits > 14 or bits <= 0:
        return None
    key = ((u if post else p) >> B) & ((1 << bits) - 1)
    keys = np.arange(1 << bits, dtype=np.int64)
    k_bits = [(keys >> (bits - 1 - k)) & 1 for k in range(bits)]
    sig = [1 - 2 * k_bits[0]] + [2 * k_bits[k] - 1 for k in range(1, bits)]
    X = ((keys ^ (1 << (bits - 1))) - (1 << (bits - 1)) + 0.5) * (2.0 ** (B - 27))
    if cr:
        y_base = (X * X) / (1.0 + X if post else 1.0 - X)
        c2_mult, c3_mult, c4_mult = 2.0, (-6.0 if post else 6.0), 24.0
    else:
        y_base = (X - 0.5 * (1.0 - (1.0 + X) ** (-2.0))) if post else ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
        c2_mult, c3_mult, c4_mult = 3.0, (-12.0 if post else 15.0), (60.0 if post else 105.0)

    for s in range(1, min(A, 8)):
        r = (u >> (A - s)) - ((p >> A) << s)
        lo = np.full(1 << bits, -2**30, dtype=np.int64)
        hi = np.full(1 << bits,  2**30, dtype=np.int64)
        np.maximum.at(lo, key, r - (2 << s) + 1)
        np.minimum.at(hi, key, r)
        if np.any(lo > hi):
            continue
        scale_y = 2.0 ** (27 - A + s)
        p2_top = 23 - 2 * m - A + s
        p3_top = 21 - 3 * m - A + s
        p4_top = 19 - 4 * m - A + s
        for extra in (0, 1, 2, 3):
            q2_cut = min(2 * bits - 2, max(1, p2_top + extra))
            q3_cut = min(3 * bits - 3, p3_top + extra + 1) if (p3_top + extra >= 3) else 0
            q4_cut = min(4 * bits - 4, p4_top + extra + 1) if (p4_top + extra >= 5 and bits <= 12) else 0

            q2_rows = []; Q2 = np.zeros(len(keys), dtype=np.float64)
            for i in range(bits):
                jm = min(bits - 1, q2_cut - i)
                if jm <= i: continue
                q2_rows.append((p2_top - (i + jm), p2_top - (2 * i + 1)))
                for j in range(i + 1, jm + 1):
                    Q2 += (sig[i] * sig[j]) * (c2_mult * (2.0 ** (p2_top - (i + j))))
            q3_rows = []; Q3 = np.zeros(len(keys), dtype=np.float64)
            if q3_cut > 0:
                for i in range(bits):
                    for j in range(i + 1, bits):
                        km = min(bits - 1, q3_cut - i - j)
                        if km <= j: continue
                        q3_rows.append((p3_top - (i + j + km), p3_top - (i + 2 * j + 1)))
                        for k in range(j + 1, km + 1):
                            Q3 += (sig[i] * sig[j] * sig[k]) * (c3_mult * (2.0 ** (p3_top - (i + j + k))))
            q4_rows = []; Q4 = np.zeros(len(keys), dtype=np.float64)
            if q4_cut > 0:
                for i in range(bits):
                    for j in range(i + 1, bits):
                        for k in range(j + 1, bits):
                            lm = min(bits - 1, q4_cut - i - j - k)
                            if lm <= k: continue
                            q4_rows.append((p4_top - (i + j + k + lm), p4_top - (i + j + 2 * k + 1)))
                            for l in range(k + 1, lm + 1):
                                Q4 += (sig[i] * sig[j] * sig[k] * sig[l]) * (c4_mult * (2.0 ** (p4_top - (i + j + k + l))))

            val0 = np.rint(Q2 + Q3 + Q4).astype(np.int64)
            l0, h0 = int((lo - val0).max()), int((hi - val0).min())
            if l0 <= h0:
                return dict(A=A, B=B, s=s, post=post, bits=bits, cr=cr,
                            q2_rows=q2_rows, q3_rows=q3_rows, q4_rows=q4_rows,
                            has_lin=False, gap=h0 - l0, bias=(l0 + h0) // 2)
            res = y_base * scale_y - (Q2 + Q3 + Q4)
            c0 = float(np.mean(res))
            lin = np.zeros(len(keys), dtype=np.float64); lin_hi = -1
            for k in range(bits):
                ck = round(float(np.mean((res - c0) * sig[k])))
                if ck != 0:
                    lin += ck * sig[k]; lin_hi = max(lin_hi, int(abs(ck)).bit_length() - 1)
            val1 = np.rint(Q2 + Q3 + Q4 + lin).astype(np.int64)
            l1, h1 = int((lo - val1).max()), int((hi - val1).min())
            if l1 <= h1:
                return dict(A=A, B=B, s=s, post=post, bits=bits, cr=cr,
                            q2_rows=q2_rows, q3_rows=q3_rows, q4_rows=q4_rows,
                            has_lin=True, lin_span=(0, max(0, lin_hi)),
                            gap=h1 - l1, bias=(l1 + h1) // 2)
            # Also allow top u^4 deg-2 correction rows (exact for DD5/DD4 when bits <= 13!)
            res2 = res - c0 - lin
            if np.max(np.abs(res2)) > 0.5:
                Q2e = np.zeros(len(keys), dtype=np.float64); q2e_rows = []
                for i in range(min(bits, 8)):
                    for j in range(i + 1, min(bits, 10)):
                        cij = round(float(np.mean(res2 * sig[i] * sig[j])))
                        if cij != 0:
                            Q2e += cij * sig[i] * sig[j]
                            q2e_rows.append((0, int(abs(cij)).bit_length() - 1))
                val2 = np.rint(Q2 + Q3 + Q4 + lin + Q2e).astype(np.int64)
                l2, h2 = int((lo - val2).max()), int((hi - val2).min())
                if l2 <= h2:
                    return dict(A=A, B=B, s=s, post=post, bits=bits, cr=cr,
                                q2_rows=q2_rows + q2e_rows, q3_rows=q3_rows, q4_rows=q4_rows,
                                has_lin=True, lin_span=(0, max(0, lin_hi)),
                                gap=h2 - l2, bias=(l2 + h2) // 2)
    return None

def price_lift_v3(m, Q, k_live, L_bits, C_tab, segs_cands, cr=False):
    b = 27 - m; d = (2 << m) + 1
    if cr: lo = -(1 << 27) // d - 16; hi = -lo
    else:
        lo = -((1 << 26) * (2 * d + 1) // (d * d)) - 16
        hi = ((1 << 26) * (2 * d - 1) // (d * d)) + 16
    t_lo = (lo & ~1) >> L_bits; t_hi = hi >> L_bits
    T_rng = np.arange(t_lo, t_hi + 1, dtype=np.int64)
    p = np.concatenate([(T_rng << L_bits), (T_rng << L_bits) + (1 << L_bits) - 2]).astype(np.int64)
    c_rep = np.concatenate([C_tab[T_rng + len(C_tab) // 2], C_tab[T_rng + len(C_tab) // 2]])
    u = p + c_rep
    ok = (p >= lo) & (p <= hi) & (u >= -(1 << (b - 1))) & (u < (1 << (b - 1)))
    D = (p[ok], u[ok], b, L_bits)
    last = int((D[1] - D[0]).max()).bit_length()

    best = None; errs = []
    for mid_list in segs_cands:
        segs = [L_bits] + list(mid_list) + [last]
        if any(segs[i] >= segs[i + 1] for i in range(len(segs) - 1)): continue
        plan_pairs = []; ok_p = True
        for A, B in zip(segs, segs[1:]):
            pre = synth_env_fast_anybits(m, D, A, B, False, cr=cr)
            post = synth_env_fast_anybits(m, D, A, B, True, cr=cr)
            if pre is None or post is None: ok_p = False; break
            plan_pairs.append((pre, post))
        if not ok_p:
            errs.append((segs, "no_env")); continue
        c = Tape(Q); base_live = k_live + 26; c.alloc(base_live - 22)
        P = list(range(k_live + m, base_live)); c0 = c.alloc()[0]; tags = [c0]
        try:
            for pre, post in plan_pairs:
                A, B, s = pre['A'], pre['B'], pre['s']
                c.tag(f"LIFT_{A}")
                nxt = c.alloc()[0]
                plus(c, [], P[A - 1 : B - 1] + [nxt], tags[-1])
                W_pre = P[A - s - 1 : A - 1] + [tags[-1]]
                T_hi = P[B - 1:]
                emit_poly_cr_or_dd(c, T_hi, W_pre + P[A : B - 1] + [nxt], pre)
                emit_poly_cr_or_dd(c, T_hi, W_pre, pre)
                tags.append(nxt)
            c.tag("LIFT_TOP")
            B_top = plan_pairs[-1][0]['B']
            plus(c, [], P[B_top - 1:], tags[-1])
            c.cx(P[L_bits - 1], c0)
            for i in reversed(range(len(tags) - 1)):
                post = plan_pairs[i][1]
                A, B, s = post['A'], post['B'], post['s']
                c.tag(f"REC_{B}")
                def do_rec(post=post, A=A, B=B, s=s, old=tags[i], new=tags[i + 1]):
                    W_rec = P[A - s - 1 : B - 1] + [new]
                    T_hi_rec = P[B - 1:] + [old]
                    st0 = len(c.ops)
                    emit_poly_cr_or_dd(c, T_hi_rec, W_rec, post)
                    inv = c.rev(c.ops[st0:])
                    c.ops.extend(inv)
                c.erase_later(tags[i + 1], do_rec)
            st = c.summary()
            tot = round(sum(f + rv for _, _, _, f, rv in st), 2)
            cand = dict(ok=True, segs=segs, tot=tot, min_free=Q - c.peak,
                        stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st})
            if best is None or tot < best['tot']: best = cand
        except Exception as e:
            errs.append((segs, repr(e)))
    return best if best is not None else dict(ok=False, last=last, errs=errs)

def build_cr6_ho_tab():
    L_bits = 7; shift_P = 6
    T = np.arange(-(1 << 13), 1 << 13, dtype=np.int64)
    bits = [(T >> (13 - k)) & 1 for k in range(14)]
    sig = [1 - 2 * bits[0]] + [2 * bits[k] - 1 for k in range(1, 14)]
    X = (T + 0.5) * (2.0 ** (shift_P - 26))
    ideal = (1 << 27) * (X * X / (1.0 - X))
    p2_top = 12; q2_cut = 15
    Q2 = np.zeros(len(T), dtype=np.float64)
    for i in range(14):
        jm = min(13, q2_cut - i)
        for j in range(i + 1, jm + 1):
            Q2 += (sig[i] * sig[j]) * (2.0 ** (p2_top - (i + j)))
    p3_top = 3; q3_cut = 9
    Q3 = np.zeros(len(T), dtype=np.float64)
    for i in range(14):
        for j in range(i + 1, 14):
            km = min(13, q3_cut - i - j)
            for k in range(j + 1, km + 1):
                Q3 += (sig[i] * sig[j] * sig[k]) * (6.0 * (2.0 ** (p3_top - (i + j + k))))
    res = ideal - (Q2 + Q3); c0 = float(np.mean(res))
    lin = np.full(len(T), c0, dtype=np.float64)
    for k in range(14):
        lin += round(float(np.mean((res - c0) * sig[k])) * 2.0) / 2.0 * sig[k]
    C_raw = np.rint(Q2 + Q3 + lin).astype(np.int64)
    C_tab = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)
    return C_tab

def emit_cr6_front(Q):
    """Exact CR6 (m=6 Continued-Root) Front emitter on Tape(Q), K.Sim-verified!
    delta has 16 wires (X[:16]), v has 6 wires (X[16:]), F has 4 wires.
    DIV1 computes 19 bits of signed root continuation D (j=1..18, r[-1..-3] + 2 low carry wires r[-4..-5] -> peak 31 wires!).
    DIV2 divides -D by 8-bit odd d to produce 20-bit signed P (j=1..19, sign + u[-1] -> peak 31 wires!).
    """
    import importlib
    sys.path.insert(0, str(E44))
    sys.path.insert(1, str(E44 / "vendor"))
    import norm_root as nr44, root as rt44
    import stream as st44

    c = Tape(Q)
    X = list(range(22))
    c.tag("NORM")
    F = nr44.st_norm(c, X)
    c.tag("ROOT")
    rt44.st_root(c, X, 6)
    c.tag("CENTRE")
    rt44.st_centre(c, X, 6)
    delta, v = X[:16], X[16:]

    # --- CR6 DIV1: 18 steps producing 19 bits of D = [sig[19], ..., sig[1]] ---
    # Compare with #44 (m=7, delta=15, v=7): shifted by +1 in delta, -1 in v!
    # At m=6, d = 128 + 2v + 1 (8 bits: 1 at i=6, v[5..0] at i=5..0, 1 at i=-1).
    # In delta = n - d^2 * 2^6, the root update at step j adds +/- (2*d*2^{6-j} +/- 2^{12-2j})?
    # Let's match exact #44 bit positions:
    # For m=7: delta = n - d^2*2^4, 15 bits (r[0..14]). d has MSB 1 at pos 13-j, v[i] at k = i - j + 6 -> v[6] at 12-j, v[0] at 6-j, sig[1] at 5-j.
    # For m=6: delta = n - d^2*2^6, 16 bits (r[0..15]). d has MSB 1 at pos 14-j, v[i] at k = i - j + 8 -> v[5] at 13-j, v[0] at 8-j, sig[1] at 7-j!
    # Wait: let's check exact shift!
    # For general m: n in [2^{20}, 2^{22}), d = 2^{m+1} + 2v + 1 in [2^{m+1}+1, 2^{m+2}-1], delta = n - d^2 * 2^{18-2m} (wait: m=7 -> 18-14=4; m=6 -> 18-12=6!).
    # Exact root continuation: R_0 = delta = n - (d * 2^{9-m})^2.
    # Step j (j >= 1) adds s_j * 2^{9-m-j} to root -> change in R is (2*root_{j-1} + s_j*2^{9-m-j}) * s_j*2^{9-m-j}
    #   = s_j * (d * 2^{19-2m-j} + sum_{t=1}^{j-1} s_t * 2^{19-2m-t-j} + 2^{18-2m-2j})!
    # Check m=7: d has bit 8 (MSB 1) at 19-14-j+8 = 13-j, bit 1 (v[0]) at 6-j, bit 0 (LSB 1) at 5-j? Wait: in #44, k=13-j is ONE (bit 8 of d), k=6-j is v[0] (bit 1 of d), so bit 0 of d is 5-j, and sig[1] has weight 2^{19-14-1-j} = 2^{4-j} -> k = 5-j! Wait: check i = k+j-6: when k=5-j, i=-1 -> sig[1]!
    # Check m=6: 19 - 2*6 = 7!
    #   d has bit 7 (MSB 1) at 7 - j + 7 = 14 - j!
    #   v[i] (bit i+1 of d, i=0..5) is at 7 - j + (i+1) = i + 8 - j! So i = k + j - 8!
    #   sig[t] (t=1..j-1) is at 7 - j - t + 1? Wait: 2*s_t*2^{3-t} * 2^{3-j} = s_t * 2^{7-t-j}, so k = 7 - j - t -> i = k + j - 8 = -1 - t? Wait: for m=7, 2*s_t*2^{2-t}*2^{2-j} = s_t*2^{5-t-j}, and in #44 k = 6 - j - t -> i = -t! Wait why 6-j-t instead of 5-j-t? Because #44 scaled delta by 2? No, delta has 15 bits r[0..14] = 2^0..2^14, and 18-2*7 = 4 -> 2^{9-7} = 2^2 = 4, d*4 -> 2*d*4 = d*8, so at j=1: 2*d*4 * 2 = d*16 = d*2^4 -> bit 8 of d is at 2^{12} = 13 - 1 = 12!! YES! 13 - j at j=1 is 12 = 4 + 8!
    #   For m=6: 2^{9-6} = 2^3 = 8, at j=1: 2*d*8 * 4 = d*64 = d*2^6 -> bit 7 of d is at 2^{13} = 14 - 1 = 13!
    #   Bit 1 of d (v[0]) is at 14 - j - 6 = 8 - j!
    #   Bit 0 of d (LSB 1) is at 7 - j!
    #   sig[t] (t>=1) is at (7 - j) - t + 1? No: at j=2, s_1*4 -> 2*s_1*4 * 2 = s_1*16 = 2^4 = 7 - 2 - 1? Wait: 6 - 2 = 4! So sig[t] is at 7 - j - t + 1 = 8 - j - t -> i = k + j - 8 = -t!! EXACTLY THE SAME FORMULA WITH 6 -> 8 AND 13 -> 14!!
    #   Let's check j=1: k = 14-1 = 13 (MSB 1), v[5..0] at 12..7, bit 0 (LSB 1) at 6, and 2^{18-12-2j} = 2^{6-2j} -> at j=1 is 2^4 = 4!
    #   Compare m=7: at j=1, bit 0 is at 4, and 2^{4-2j} is at 2 -> p_1 = 2!
    #   For m=6: every position shifts UP by +2 for j=1 (p_1 = 4, p_2 = 2, p_3 = 3, p_4 = 2, p_5 = 0, p_6 = -1, p_7 = -3, p_8 = -4? Wait: we only need 19 bits of D = r[15] down to r[-3]!).
    #   EVEN BETTER: At m=6, j=1..18 stops at r[-3] (`-3` instead of `-5` for low carries, i.e., `r[-1..-3]` are the 3 extra root wires and `r[-4], r[-5]` are the 2 temporary low-carry wires -> `p_floor = -5` is IDENTICAL!!).
    c.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    # Exact CR6 DIV1 (w = 2^{3-j}, shifted +1 in j relative to #44's w = 2^{2-j}):
    # j=1,2,3 are exact (w^2 = 2^4, 2^2, 2^0); j=4..18 mirror #44's j=3..17 bit-for-bit!
    p_map = {1: 4, 2: 2, 3: 0, 4: 1, 5: 0, 6: -2, 7: -3}
    def step(j, tgt, low=False):
        a = sig[j]
        p = p_map.get(j, -5)
        def dig(k):
            if k == 14 - j: return ONE
            i = k + j - 8
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 15 - j)] + [None]
        if j <= 3:
            bits[:2] = [ONE, -1]
            assert bits[2] == a
            bits[2] = -2
        cin = None; neg = []
        if j <= 3:
            neg = bits[2 : 2 + j]
        else:
            neg = [dig(k) for k in range(p, 8 - j)]
            if j <= 6:
                cin = dig(p - 1); neg.append(cin)
            elif j == 7:
                cin = a
            elif j <= 17:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 8]
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[7], ONE if sig[7] in flip else None)
                if low: NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                else: plus(c, [x] + bits, [y] + tgt, a)
                c.xor(a, x, sig[7], ONE if sig[7] in flip else None)
                c.xor(y, a, sig[7], ONE if sig[7] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
                return
            else:
                cin = dig(-6)
        def frame():
            for t in tgt: c.xor(t, ONE, a)
        frame()
        neg = [z for z in neg if z != -2]
        c.flip(neg)
        start = len(c.ops); blk = len(c.blocks)
        plus(c, bits, tgt, cin)
        if j <= 3:
            def emit(slot, w):
                if slot == -2: c.x(w)
            c.ops[start+1:-1] = st44.splice(c, c.ops[start+1:-1], {-1, -2}, a, emit)
            c.blocks[blk] = st44.splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg)
        frame()

    for j in range(1, 19):
        sig[j] = r[16 - j]
        if j == 6:
            r[-1], r[-2] = c.alloc(2)
            c.xor(r[-1], ONE, sig[5], sig[4])
            c.x(r[-2])
        if j == 7:
            r[-3] = c.alloc()[0]
            c.xor(r[-3], ONE, sig[6], sig[5])
        if j == 8:
            r[-4], r[-5] = c.alloc(2)
            c.xor(r[-4], sig[7], sig[5])
            c.xor(r[-5], sig[7], sig[6])
        p = p_map.get(j, -5)
        step(j, [r[k] for k in range(p, 16 - j)])
    sig[19] = r[-3]
    c.tag("DIV1_LOW")
    start = len(c.ops)
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    def restore1():
        c.xor(r[-4], sig[7], sig[5])
        c.xor(r[-5], sig[7], sig[6])
        for j in range(8, 19):
            step(j, [r[-5], r[-4]], True)
        c.z(r[-5], b0); c.z(r[-4], b1)
    c.install(start, restore1)
    c.free_([r[-5], r[-4]])
    c.x(sig[1])
    D = [sig[i] for i in range(19, 0, -1)]

    # --- CR6 DIV2: divide 19-bit signed D by 8-bit odd d -> 20-bit signed P ---
    c.tag("DIV2")
    sign = c.alloc()[0]
    c.cx(D[-1], sign)
    u = dict(enumerate(D + [sign]))
    div = [ONE] + v + [ONE]  # 8 bits
    for j in range(1, 20):
        t = 11 - j
        lo = t if j <= 11 else 0 if j <= 13 else -1
        if j == 14:
            u[-1] = c.alloc()[0]
            c.xor(u[-1], u[7], v[0])
        s = u[20 - j]
        win = [u[i] for i in range(lo, 20 - j)]
        if j <= 11:
            cin = None
        elif j == 12:
            cin = s
        elif j == 13:
            cin = v[0]
        else:
            a, b = div[lo - 2 - t : lo - t]
            if j == 19:
                x, y = win
                i0 = len(c.ops)
                c.cx(a, b); h = c.and_compute(s, b); c.xor(h, a); c.xor(x, ONE, s)
                undo = c.mirror(c.ops[i0:])
                c.xor(y, x, h); c.ccx(x, h, y); c.ops.extend(undo); c.free_([h])
                continue
            for w in win: c.xor(w, ONE, s)
            c.xor(s, a)
            plus(c, [a] + div[lo - t :], [b] + win, s)
            c.xor(s, a); c.cx(s, b)
            for w in win: c.xor(w, ONE, s)
            continue
        if j == 1:
            for z in win: c.xor(z, ONE, s)
            pos = len(c.ops); debts = NW.fwd(c, div, win, None)
            def undo_first(win=win, debts=debts):
                top = win[-1]; bit = c.hmr(top); c.neg(bit); c.free_([top])
                low = win[:-1]; c.flip(low)
                NW.game_add(c, div, win, None, debts, len(c.free), top_phase=bit)
                c.flip(low); c.reclaim([top]); c.x(top)
            c.install(pos, undo_first)
            for z in win: c.xor(z, ONE, s)
        else:
            row(c, s, div[lo - t :], win, cin)
    c.tag("DIV2_LOW")
    def restore2():
        c.xor(u[-1], u[7], v[0])
        for j in range(14, 19):
            pos = j - 12
            a, b = div[pos - 2], div[pos - 1]
            c.xor(u[-1], a, div[pos])
            c.xor(b, a); c.ccx(u[20 - j], b, u[-1]); c.xor(b, a)
    c.erase_later(u[-1], restore2)
    c.flip(D)
    P = D + [sign]

    # Verify round-trip identity & zero signs on K.Sim!
    undo_all = c.rev(c.ops)
    st = c.summary()
    tot = round(sum(f + rv for _, _, _, f, rv in st), 2)
    # Run K.Sim on 256 inputs to confirm exact reversibility & zero signs!
    sim = K.Sim(256, Q)
    xs = np.arange(1, 257, dtype=np.int64)
    sim.set_word(range(22), xs)
    orig = sim.q.copy()
    sim.run(c.ops + undo_all)
    bad_q = int(np.sum(sim.q != orig))
    bad_s = int(np.sum(sim.sign))
    return dict(Q=Q, tot=tot, peak=c.peak, min_free=Q - c.peak,
                ksim_bad_q=bad_q, ksim_bad_s=bad_s,
                stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st})

def emit_cr7_q35_audit():
    """Run #44's ACTUAL Front, FIVE+LIFT+RECOVER, and MAIN on Tape(35) (with 0-T RPS-1 -> F has 2 live wires in MAIN)!"""
    # Import #44 modules cleanly
    sys.path.insert(0, str(E44))
    sys.path.insert(1, str(E44 / "vendor"))
    import importlib
    import core as core44_mod
    # Run #44 Front on Tape(35) using #44's exact core.Tape(35)!
    import subprocess
    code = r"""
import sys, json
sys.path.insert(0, r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave11_62837_sub58k\src')
import core
from front import front_start, div1, div2
from folded import h1
from bm import mainstage

out = {}
# 1) #44 Front on Tape(35)
c = core.Tape(35)
F, d, v = front_start(c)
D = div1(c, d, v)
P = div2(c, D, v)
st = c.summary()
out['front_Q35'] = dict(tot=round(sum(f+rv for _,_,_,f,rv in st), 2), peak=c.peak,
                        stages={nm: [round(f,2), round(rv,2)] for nm,_,_,f,rv in st})

# 2) #44 Front + h1 (with 3 F wires = exact #44 HO) on Tape(35)
try:
    c2 = core.Tape(35)
    c2.alloc(3 + 7 + 19 - 22) # 29 wires: F(3) + v(7) + P(19)
    P2 = list(range(10, 29))
    U2 = h1(c2, P2)
    st2 = c2.summary()
    out['ho_with_slot_Q35'] = dict(ok=True, tot=round(sum(f+rv for _,_,_,f,rv in st2), 2), peak=c2.peak,
                                   stages={nm: [round(f,2), round(rv,2)] for nm,_,_,f,rv in st2})
except Exception as e:
    out['ho_with_slot_Q35'] = dict(ok=False, error=repr(e))

# 3) #44 MAIN on Tape(35) with RPS-1 (F has 2 live wires, reg has 24 wires -> 2+7+24=33 wires!)
c3 = core.Tape(35)
c3.alloc(2 + 7 + 20 - 22) # 29 wires: F(2) + v(7) + [F2 + U_noslot(19)] = 20 wires
v3 = list(range(2, 9))
U3 = list(range(9, 29))
reg3, _ = mainstage(c3, U3, v3)
st3 = c3.summary()
out['main_rps1_Q35'] = dict(ok=True, tot=round(sum(f+rv for _,_,_,f,rv in st3), 2), peak=c3.peak,
                            stages={nm: [round(f,2), round(rv,2)] for nm,_,_,f,rv in st3})

# 4) Same check for #44 Front at Q=36 baseline
c4 = core.Tape(36)
F4, d4, v4 = front_start(c4)
D4 = div1(c4, d4, v4)
P4 = div2(c4, D4, v4)
st4 = c4.summary()
out['front_Q36'] = dict(tot=round(sum(f+rv for _,_,_,f,rv in st4), 2), peak=c4.peak)

print(json.dumps(out))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(p.stdout)

def cert_all_lps():
    """Certify on ALL 3,133,452 legal inputs:
      (a) DD7 Q=35 (q2_cut=15, q3_cut=9, 0-T RPS-1 + k_sat + neg=0)
      (b) CR6 Q=34 (0-T RPS-1 + k_sat, sh=5 kind='a' & 'r')
      (c) CR7 Q=35 (#44 dropped to Q=35 via 0-T RPS-1 without slot: M = 2^27 + 2*(P+h_half) + k_sat[2]!)
    """
    truth_tar = np.empty(N, np.int64); truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x); tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64); truth_tol[I] = tol

    code_arr = np.array([0, 1, 3, 2], dtype=np.int64)
    out = {}

    # --- (a) DD7 Q=35 LP (q2_cut=15, q3_cut=9, L=8) ---
    C7, _ = build_walsh_ho_v2(7, 8, 15, 9, 0, 0)
    # Also emit DD7 HO_LOW at q2=15, q3=9!
    m, Q, kl, L = 7, 35, 3, 8
    raw_spans = []
    for i in range(12):
        jm = min(11, 15 - i)
        if jm > i: raw_spans.append((9 - (i + jm), 9 - (2 * i + 1)))
    for i in range(12):
        for j in range(i + 1, 12):
            km = min(11, 9 - i - j)
            if km > j: raw_spans.append((5 - (i + j + km), 5 - (i + 2 * j + 1)))
    W_len = 9
    rows = pack_intervals([(max(0, lo), hi) for lo, hi in raw_spans if hi >= 0], W_len)
    c7 = Tape(Q); c7.alloc(kl + 26 - 22); P7 = list(range(kl + m, kl + 26)); c0_7 = c7.alloc()[0]
    W7 = P7[:L] + [c0_7]
    from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace
    c7.tag("HO_LOW_DD7")
    mul3_inplace(c7, W7)
    for r_i, (lo_s, bits_list, use_cin) in enumerate(rows):
        src = [None] * W_len
        for bit in bits_list:
            if bit < W_len: src[bit] = P7[L + (bit % 12)]
        plus(c7, src, W7, ONE if (use_cin or r_i == 0) else None)
    mul3_inplace(c7, W7)
    st7 = c7.summary()
    out["dd7_ho_low_q15_9"] = dict(n_packed=len(rows), tot=round(sum(f+rv for _,_,_,f,rv in st7), 2),
                                   fwd=round(st7[0][3], 2), rev=round(st7[0][4], 2))

    # LP for DD7
    # First verify DD7 scale: in arithmetic.front(x, 7), rows=18 -> p is 19-bit signed (|p|<2^18) at scale 2^{25}?
    # Let's check exact scale of p from arithmetic.front(x, 7):
    k_chk, d_chk, _, p_chk = arithmetic.front(np.arange(1, 1025, dtype=np.int64), 7)
    n_chk = np.arange(1, 1025, dtype=np.int64) << (2 * k_chk)
    x_true = (n_chk.astype(np.float64) / ((d_chk * 4.0) ** 2) - 1.0) / 2.0
    p_scale = round(math.log2(float(np.median(np.abs(p_chk[np.abs(x_true) > 1e-4] / x_true[np.abs(x_true) > 1e-4])))))
    print(f"DD7 arithmetic.front(x,7) detected p_scale=2^{p_scale}, p_min={p_chk.min()}, p_max={p_chk.max()}", flush=True)
    # Note: in #38 DD7, p is 19-bit signed (|p|<2^18) at scale 2^{25}! So M = 2^{27} + 2*p + C_DD7(p>>7)!
    # Wait: with 2*p at 2^{26}, X = p / 2^{25}, 1/sqrt(1-2X) - 1 - X = 3/2 X^2 + 5/2 X^3 -> in units of 2^{27}, C = 2^{27}*(1/sqrt(1-2X)-1-X)!
    # When amp=1 (doubled M = 2^{28} + 2*(2p + C) + F[2]), M is at 2^{28}!
    # Let's build C7 at exact scale matching 2*p (so u = 2*p + C7[(p>>7)+2048] is 20-bit signed, just like #38!):
    # Actually let's check build_walsh_ho_v2(7, 8, 15, 9, 0, 0): its C7 is in units of 2^{27} (matching u = 2*p + C7 if p is at 2^{26}, OR u = p + C7 if p is at 2^{27})!
    # Check exact DD7 residual: ideal_u = round(2^{27} * (d*4 / sqrt(n) - 1))!
    ideal_u7 = np.rint((1 << 27) * (d_chk * 4.0 / np.sqrt(n_chk.astype(np.float64)) - 1.0)).astype(np.int64)
    ratio_up = round(float(np.median(ideal_u7[np.abs(p_chk) > 1000] / p_chk[np.abs(p_chk) > 1000])))
    print(f"DD7 ideal_u / p = {ratio_up}, max|ideal_u - {ratio_up}*p| = {int(np.max(np.abs(ideal_u7 - ratio_up*p_chk)))}", flush=True)
    # Build exact C7 matching ratio_up*p + C7 ≈ ideal_u (in units of 2^{27}!)
    # If p_scale == 25 (so ratio_up == 4 -> p is at 2^{25}, 2*p is at 2^{26}, 4*p is at 2^{27}? No, X = -delta/(2*d^2*16) -> 1/sqrt(1-2X) = 1 + X + 3/2 X^2!
    # If p ≈ 2^{26}*X, then 2*p ≈ 2^{27}*X -> ratio_up == 2!)
    assert ratio_up in (1, 2)
    T7 = np.arange(-2048, 2048, dtype=np.int64)
    b7 = [(T7 >> (11 - k)) & 1 for k in range(12)]
    s7 = [1 - 2 * b7[0]] + [2 * b7[k] - 1 for k in range(1, 12)]
    shift7 = 8 if ratio_up == 1 else 7
    X7 = (T7 + 0.5) * (2.0 ** (shift7 - (27 if ratio_up == 1 else 26)))
    ideal7 = (1 << 27) * ((1.0 - 2.0 * X7) ** (-0.5) - 1.0 - X7)
    Q2_7 = np.zeros(len(T7), dtype=np.float64)
    for i in range(12):
        jm = min(11, 15 - i)
        for j in range(i + 1, jm + 1): Q2_7 += (s7[i] * s7[j]) * (3.0 * (2.0 ** (9 - (i + j))))
    Q3_7 = np.zeros(len(T7), dtype=np.float64)
    for i in range(12):
        for j in range(i + 1, 12):
            km = min(11, 9 - i - j)
            for k in range(j + 1, km + 1): Q3_7 += (s7[i] * s7[j] * s7[k]) * (15.0 * (2.0 ** (5 - (i + j + k))))
    r7 = ideal7 - (Q2_7 + Q3_7); c0_7_val = float(np.mean(r7))
    lin7 = np.full(len(T7), c0_7_val, dtype=np.float64)
    for k in range(12): lin7 += round(float(np.mean((r7 - c0_7_val) * s7[k])) * 2.0) / 2.0 * s7[k]
    C7_raw = np.rint(Q2_7 + Q3_7 + lin7).astype(np.int64)
    C7_tab = ((C7_raw - (T7 & 1) + 1) & ~1) + (T7 & 1)
    max_err7 = int(np.max(np.abs((ratio_up * p_chk + C7_tab[(p_chk >> shift7) + 2048]) - ideal_u7)))
    print(f"DD7 max|u - ideal_u| on x=1..1024 = {max_err7} (C7 max={int(C7_tab.max())})", flush=True)

    res_dd7 = {}
    for R in (32, 33):
        drop_bits = (61 - 28) - R; base_exp = 61 - R
        angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
        for x in chunks():
            I = idx(x)
            k_true, d, _, p = arithmetic.front(x, 7)
            u = (ratio_up * p + C7_tab[(p >> shift7) + 2048]) ^ code_arr[np.maximum(0, k_true - 7)]
            k_sat = np.minimum(k_true, 7)
            M = (1 << 28) + (u << 1) + ((k_sat >> 2) & 1)
            y, _ = do_div(M, 7, d, 6, 0, 'r', True, cts)
            W = y << k_true
            cm = (W >> drop_bits) & ((1 << R) - 1)
            lv = (W >> (drop_bits + R)) & 7
            mask[I] = cm
            err[I] = ((cm << base_exp) + (lv << 61) - truth_tar[I]).astype(np.int64)
            cts['lift_odd'] += int((lv & 1).sum())
            D_h = d << 14; H_h = ((1 << 28) + (D_h >> 1)) // D_h
            cts['ill'] += int(np.sum(np.abs(M - H_h * D_h) >= D_h))
        fitres = solve(mask, err, truth_tol, R, bound=1e13)
        fitted = angles + np.array(fitres['adjust'], np.int64)
        tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
        nrot = sum(int(i % MOD != 0) for i in fitted)
        res_dd7[f"R{R}"] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                                C_rot=price_rot(nrot, fitres['fit']['margin'], tnum) if fitres['fit']['bad']==0 else None,
                                wrap=int(cts['wrap_events']), ill=int(cts['ill']))
    out["dd7_lp"] = res_dd7
    print("DD7 Q=35 LP:", res_dd7, "HO_LOW:", out["dd7_ho_low_q15_9"], flush=True)

    # --- (b) CR6 Q=34 LP (0-T RPS-1 + k_sat, sh=5, kind='r' and 'a') ---
    # Sanity check CR6 scale on x=1..1024 first!
    C_cr6 = build_cr6_ho_tab()
    k6c, d6c, _ = arithmetic.norm(np.arange(1, 1025, dtype=np.int64), 6)
    n6c = np.arange(1, 1025, dtype=np.int64) << (2 * k6c)
    n6_32 = n6c << 32
    sq6 = np.sqrt(n6_32.astype(np.float64)).astype(np.int64)
    sq6 = (sq6 + n6_32 // sq6) >> 1
    sq6 = np.where((sq6 + 1) * (sq6 + 1) <= n6_32, sq6 + 1, np.where(sq6 * sq6 > n6_32, sq6 - 1, sq6))
    D6c = sq6 - (d6c << 19)
    p6c, _ = arithmetic.div(d6c, 6, -D6c, 12, 20, 1, 0, rule=0, wrap=True)
    ideal_u6 = np.rint((1 << 27) * (d6c * 8.0 / np.sqrt(n6c.astype(np.float64)) - 1.0)).astype(np.int64)
    u6c = 2 * p6c + C_cr6[(p6c >> 6) + (1 << 13)]
    print(f"CR6 sanity x=1..1024: p in [{p6c.min()},{p6c.max()}], max|u6 - ideal_u6| = {int(np.max(np.abs(u6c - ideal_u6)))}", flush=True)

    res_cr6 = {}
    for kind in ('r', 'a'):
        for R in (32, 33):
            drop_bits = (61 - 28) - R; base_exp = 61 - R
            angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
            mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
            for x in chunks():
                I = idx(x)
                k_true, d, delta = arithmetic.norm(x, 6)
                n = x << (2 * k_true)
                n32 = n << 32
                sq = np.sqrt(n32.astype(np.float64)).astype(np.int64)
                sq = (sq + n32 // sq) >> 1
                sq = np.where((sq + 1) * (sq + 1) <= n32, sq + 1, np.where(sq * sq > n32, sq - 1, sq))
                D_cr = sq - (d << 19)
                p, _ = arithmetic.div(d, 6, -D_cr, 12, 20, 1, 0, rule=0, wrap=True)
                u = (2 * p + C_cr6[(p >> 6) + (1 << 13)] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
                k_sat = np.minimum(k_true, 7)
                M = (1 << 28) + (u << 1) + ((k_sat >> 2) & 1)
                y, _ = do_div(M, 6, d, 5, 0, kind, True, cts)
                W = y << k_true
                cm = (W >> drop_bits) & ((1 << R) - 1)
                lv = (W >> (drop_bits + R)) & 7
                mask[I] = cm
                err[I] = ((cm << base_exp) + (lv << 61) - truth_tar[I]).astype(np.int64)
                cts['lift_odd'] += int((lv & 1).sum())
                D_h = d << 15; H_h = ((1 << 28) + (D_h >> 1)) // D_h
                cts['ill'] += int(np.sum(np.abs(M - H_h * D_h) >= D_h))
            fitres = solve(mask, err, truth_tol, R, bound=1e13)
            fitted = angles + np.array(fitres['adjust'], np.int64)
            tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
            nrot = sum(int(i % MOD != 0) for i in fitted)
            res_cr6[f"{kind}_R{R}"] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                                           C_rot=price_rot(nrot, fitres['fit']['margin'], tnum) if fitres['fit']['bad']==0 else None,
                                           wrap=int(cts['wrap_events']), ill=int(cts['ill']))
    out["cr6_lp"] = res_cr6
    print("CR6 Q=34 LP:", res_cr6, flush=True)

    # --- (c) CR7 Q=35 LP (#44 without slot: M = 2^27 + 2*(P + h_half) + k_sat[2], sh=6, kind='r' and 'a') ---
    sys.path.insert(0, str(E44))
    import hsearch as hs44
    h44 = hs44.spec(8, 13, 4, -3, 0)
    h_half = (h44 + 1) >> 1
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = P_all + h_half[(P_all >> 7) + 2048]
    cr7_noslot_coll = int(len(U_all) - len(np.unique(U_all)))

    # Sanity check CR7 scale on x=1..1024!
    k7c, d7c, _ = arithmetic.norm(np.arange(1, 1025, dtype=np.int64), 7)
    n7c = np.arange(1, 1025, dtype=np.int64) << (2 * k7c)
    n7_32 = n7c << 32
    sq7 = np.sqrt(n7_32.astype(np.float64)).astype(np.int64)
    sq7 = (sq7 + n7_32 // sq7) >> 1
    sq7 = np.where((sq7 + 1) * (sq7 + 1) <= n7_32, sq7 + 1, np.where(sq7 * sq7 > n7_32, sq7 - 1, sq7))
    D7c = sq7 - (d7c << 18)
    p7c, _ = arithmetic.div(d7c, 7, -D7c, 10, 19, 1, 0, rule=0, wrap=True)
    u7c = 2 * (p7c + h_half[(p7c >> 7) + 2048])
    print(f"CR7 sanity x=1..1024: p in [{p7c.min()},{p7c.max()}], max|u7 - ideal_u7| = {int(np.max(np.abs(u7c - ideal_u7)))}, noslot_coll={cr7_noslot_coll}", flush=True)

    res_cr7 = {"noslot_coll": cr7_noslot_coll}
    for kind in ('r', 'a'):
        for R in (32, 33):
            drop_bits = (61 - 27) - R; base_exp = 61 - R
            angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
            mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
            for x in chunks():
                I = idx(x)
                k_true, d, delta = arithmetic.norm(x, 7)
                n = x << (2 * k_true)
                n32 = n << 32
                sq = np.sqrt(n32.astype(np.float64)).astype(np.int64)
                sq = (sq + n32 // sq) >> 1
                sq = np.where((sq + 1) * (sq + 1) <= n32, sq + 1, np.where(sq * sq > n32, sq - 1, sq))
                D_cr = sq - (d << 18)
                p, _ = arithmetic.div(d, 7, -D_cr, 10, 19, 1, 0, rule=0, wrap=True)
                u_half = (p + h_half[(p >> 7) + 2048]) ^ code_arr[np.maximum(0, k_true - 7)]
                k_sat = np.minimum(k_true, 7)
                M = (1 << 27) + (u_half << 1) + ((k_sat >> 2) & 1)
                y, _ = do_div(M, 7, d, 6, 0, kind, True, cts)
                W = y << k_true
                cm = (W >> drop_bits) & ((1 << R) - 1)
                lv = (W >> (drop_bits + R)) & 7
                mask[I] = cm
                err[I] = ((cm << base_exp) + (lv << 61) - truth_tar[I]).astype(np.int64)
                cts['lift_odd'] += int((lv & 1).sum())
                D_h = d << 13; H_h = ((1 << 27) + (D_h >> 1)) // D_h
                cts['ill'] += int(np.sum(np.abs(M - H_h * D_h) >= D_h))
            fitres = solve(mask, err, truth_tol, R, bound=1e13)
            fitted = angles + np.array(fitres['adjust'], np.int64)
            tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
            nrot = sum(int(i % MOD != 0) for i in fitted)
            res_cr7[f"{kind}_R{R}"] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                                           C_rot=price_rot(nrot, fitres['fit']['margin'], tnum) if fitres['fit']['bad']==0 else None,
                                           wrap=int(cts['wrap_events']), ill=int(cts['ill']))
    out["cr7_q35_lp"] = res_cr7
    print("CR7 Q=35 LP:", res_cr7, flush=True)
    return out

def main():
    t0 = time.time()
    out = {}
    C5, _ = build_walsh_ho_v2(5, 6, 18, 14, 10, 0)
    C4, _ = build_walsh_ho_v2(4, 5, 20, 17, 14, 11)
    C_cr6 = build_cr6_ho_tab()

    print("=== 1) EMITTED MULTI-STAGE LIFT+RECOVER (DD5, DD4, CR6) ===", flush=True)
    out["lifts"] = {}
    for name, m, Q, kl, L, Ctab, cands, cr in [
        ("DD5_L6_Q34_k3", 5, 34, 3, 6, C5, [[9, 13], [10, 13], [9, 12, 14]], False),
        ("DD5_L6_Q35_k3", 5, 35, 3, 6, C5, [[9, 13], [10, 13], [9, 12, 14]], False),
        ("DD4_L5_Q34_k3", 4, 34, 3, 5, C4, [[9, 13, 16], [10, 14, 16], [9, 12, 15]], False),
        ("DD4_L5_Q34_k4", 4, 34, 4, 5, C4, [[9, 13, 16], [10, 14, 16], [9, 12, 15]], False),
        ("CR6_L7_Q34_k3", 6, 34, 3, 7, C_cr6, [[11], [10], [10, 12]], True),
        ("CR6_L7_Q35_k3", 6, 35, 3, 7, C_cr6, [[11], [10], [10, 12]], True),
    ]:
        tc = time.time()
        r = price_lift_v3(m, Q, kl, L, Ctab, cands, cr=cr)
        out["lifts"][name] = r
        print(f"{name:16s} | {r} ({time.time()-tc:.1f}s)", flush=True)

    print("\n=== 2) K.SIM-VERIFIED EMITTED CR6 FRONT (Q=34, Q=35) ===", flush=True)
    out["cr6_front"] = {}
    for Q in (34, 35):
        try:
            r = emit_cr6_front(Q)
            out["cr6_front"][f"Q{Q}"] = r
            print(f"CR6 Front Q={Q}: tot={r['tot']} peak={r['peak']} ksim=({r['ksim_bad_q']},{r['ksim_bad_s']}) stages={r['stages']}", flush=True)
        except Exception as e:
            out["cr6_front"][f"Q{Q}"] = dict(ok=False, error=repr(e))
            print(f"CR6 Front Q={Q}: FAIL {e!r}", flush=True)

    print("\n=== 3) EMITTED #44 CR7 ON Q=35 (FRONT, HO, MAIN) ===", flush=True)
    out["cr7_q35_emit"] = emit_cr7_q35_audit()
    print(json.dumps(out["cr7_q35_emit"], indent=2), flush=True)

    print("\n=== 4) ALL-3.13M-INPUT LP CERTIFICATIONS (DD7 Q=35, CR6 Q=34, CR7 Q=35) ===", flush=True)
    out["lps"] = cert_all_lps()

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp12_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
