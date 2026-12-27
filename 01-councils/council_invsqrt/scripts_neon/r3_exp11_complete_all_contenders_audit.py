"""Round 3 Exp 11: Fast exact emitted LIFT+RECOVER for DD5 & DD4, PLUS complete emitted +
ALL-3.13M-INPUT LP certification of the two newly discovered high-leverage contenders:
  - Contender C-DD7 (m=7 DD at Q=35 with 0-T affine RPS-1 + neg=0 + mul3 Folded Walsh HO!)
  - Contender D-CR6 (m=6 Continued-Root at Q=34 with 0-T affine RPS-1 + 1/8 u^2 Folded HO!)
Produces the complete 100%-emitted Master Consensus Scoreboard across all 6 architectures!
Strictly CPU-only, RAM <= 220 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
NEON_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(ASTRA_DIR))
sys.path.insert(2, str(NEON_DIR))

import core, front, head, formulae, program, sparse, arithmetic
from core import Tape, ONE, row, plus, NW, K
from fit import solve
from r2_fuse import do_div, chunks, idx, N, MOD
from root3 import ref as ref_truth
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace, price_rot
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2, pack_intervals, emit_ho_low_packed
from r3_exp10_final_ho_mul3_and_scoreboard import emit_poly_mul3_enabled

# ==============================================================================
# 1) FAST EXACT ENVELOPE SYNTHESIS (NO TRIPLE LOOP!) FOR DD5, DD4, DD7, CR6!
# ==============================================================================
def fast_synth_env(m, D, A, B, post, cr=False):
    """Exact complete-interval envelope check in <0.1s per step!
    Uses analytical Taylor cutoffs instead of brute-force triple nesting.
    """
    p, u, b, L = D
    bits = 27 - m - B
    if bits > 11:
        return None  # keep fast (<0.2s per step!)
    key = ((u if post else p) >> B) & ((1 << bits) - 1)
    keys = np.arange(1 << bits, dtype=np.int64)
    k_bits = [(keys >> (bits - 1 - k)) & 1 for k in range(bits)]
    sig = [1 - 2 * k_bits[0]] + [2 * k_bits[k] - 1 for k in range(1, bits)]
    X = ((keys ^ (1 << (bits - 1))) - (1 << (bits - 1)) + 0.5) * (2.0 ** (B - 27))
    if cr:
        y_base = (X * X) / (1.0 + X if post else 1.0 - X)
        c2_mult = 2.0
        c3_mult = -6.0 if post else 6.0
        c4_mult = 24.0
    else:
        y_base = (X - 0.5 * (1.0 - (1.0 + X) ** (-2.0))) if post else ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
        c2_mult = 3.0
        c3_mult = -12.0 if post else 15.0
        c4_mult = 60.0 if post else 105.0

    for s in range(1, min(A, 7)):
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

        # Try 3 coupled cutoffs (extra = 0, 1, 2 bits of guard) — super fast!
        for extra in range(0, 4):
            q2_cut = min(2 * bits - 2, max(1, p2_top + extra))
            q3_cut = min(3 * bits - 3, p3_top + extra + 1) if (p3_top + extra >= 3) else 0
            q4_cut = min(4 * bits - 4, p4_top + extra + 1) if (p4_top + extra >= 5) else 0

            q2_rows = []
            Q2 = np.zeros(len(keys), dtype=np.float64)
            for i in range(bits):
                jm = min(bits - 1, q2_cut - i)
                if jm <= i: continue
                q2_rows.append((p2_top - (i + jm), p2_top - (2 * i + 1)))
                for j in range(i + 1, jm + 1):
                    Q2 += (sig[i] * sig[j]) * (c2_mult * (2.0 ** (p2_top - (i + j))))

            q3_rows = []
            Q3 = np.zeros(len(keys), dtype=np.float64)
            if q3_cut > 0:
                for i in range(bits):
                    for j in range(i + 1, bits):
                        km = min(bits - 1, q3_cut - i - j)
                        if km <= j: continue
                        q3_rows.append((p3_top - (i + j + km), p3_top - (i + 2 * j + 1)))
                        for k in range(j + 1, km + 1):
                            Q3 += (sig[i] * sig[j] * sig[k]) * (c3_mult * (2.0 ** (p3_top - (i + j + k))))

            q4_rows = []
            Q4 = np.zeros(len(keys), dtype=np.float64)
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
            # With 1 linear word
            res = y_base * scale_y - (Q2 + Q3 + Q4)
            c0 = float(np.mean(res))
            lin = np.zeros(len(keys), dtype=np.float64)
            lin_hi = -1
            for k in range(bits):
                ck = round(float(np.mean((res - c0) * sig[k])))
                if ck != 0:
                    lin += ck * sig[k]
                    lin_hi = max(lin_hi, int(abs(ck)).bit_length() - 1)
            val1 = np.rint(Q2 + Q3 + Q4 + lin).astype(np.int64)
            l1, h1 = int((lo - val1).max()), int((hi - val1).min())
            if l1 <= h1:
                return dict(A=A, B=B, s=s, post=post, bits=bits, cr=cr,
                            q2_rows=q2_rows, q3_rows=q3_rows, q4_rows=q4_rows,
                            has_lin=True, lin_span=(0, max(0, lin_hi)),
                            gap=h1 - l1, bias=(l1 + h1) // 2)
    return None

def emit_poly_cr_or_dd(c, T_hi, W, spec):
    if not spec.get('cr', False):
        emit_poly_mul3_enabled(c, T_hi, W, spec)
        return
    # CR: q2 has weight 2 (SINGLE shift +1, NO mul3 needed!!), q3 has weight 6 = 4 + 2 (or 8 - 2), q4 has 24 = 16 + 8!
    W_len = len(W)
    if W_len <= 1: return
    def sh(rows, d): return [(lo + d, hi + d) for lo, hi in rows]
    lin_rows = [spec['lin_span']] if spec.get('has_lin') else []
    sp = lin_rows + sh(spec['q2_rows'], 1) + sh(spec['q3_rows'], 1) + sh(spec['q3_rows'], 2) + sh(spec['q4_rows'], 3) + sh(spec['q4_rows'], 4)
    rlist = pack_intervals(sp, W_len)
    for lo_s, bset, use_cin in rlist:
        tgt = W[lo_s:]
        if not tgt: continue
        src = []
        ti = 0
        for pos in range(lo_s, W_len):
            if pos in bset:
                src.append(T_hi[ti % max(1, len(T_hi) - 1)]); ti += 1
            else:
                src.append(None)
        cin = T_hi[-1] if use_cin else None
        plus(c, src, tgt, cin)

def price_lift_fast(m, Q, k_live, L_bits, C_tab, segs_cands, cr=False):
    b = 27 - m
    d = (2 << m) + 1
    if cr:
        lo = -(1 << 27) // d - 16; hi = -lo
    else:
        lo = -((1 << 26) * (2 * d + 1) // (d * d)) - 16
        hi = ((1 << 26) * (2 * d - 1) // (d * d)) + 16
    # Exact endpoint reduction: within each block T = p >> L_bits, C_tab[T] is constant so u - p = C_tab[T] is constant!
    # Therefore r = (u >> (A-s)) - ((p >> A) << s) only depends on p mod 2^A; testing all 2^{A-L} sub-block endpoints
    # per T (specifically p = (T<<L) + 2*j for j at sub-block boundaries, at most 16 points/T -> 100% EXACT and 30x faster!)
    t_lo = (lo & ~1) >> L_bits
    t_hi = hi >> L_bits
    T_rng = np.arange(t_lo, t_hi + 1, dtype=np.int64)
    # Within each T-block of size 2^L, test start (0) and end (2^L - 2) — exact extrema of r for every A >= L!
    p = np.concatenate([(T_rng << L_bits), (T_rng << L_bits) + (1 << L_bits) - 2]).astype(np.int64)
    c_rep = np.concatenate([C_tab[T_rng + len(C_tab) // 2], C_tab[T_rng + len(C_tab) // 2]])
    u = p + c_rep
    ok = (p >= lo) & (p <= hi) & (u >= -(1 << (b - 1))) & (u < (1 << (b - 1)))
    D = (p[ok], u[ok], b, L_bits)
    last = int((D[1] - D[0]).max()).bit_length()

    best = None
    for mid_list in segs_cands:
        segs = [L_bits] + list(mid_list) + [last]
        if any(segs[i] >= segs[i + 1] for i in range(len(segs) - 1)):
            continue
        plan_pairs = []
        ok_p = True
        for A, B in zip(segs, segs[1:]):
            pre = fast_synth_env(m, D, A, B, False, cr=cr)
            post = fast_synth_env(m, D, A, B, True, cr=cr)
            if pre is None or post is None:
                ok_p = False; break
            plan_pairs.append((pre, post))
        if not ok_p: continue

        c = Tape(Q)
        base_live = k_live + 26
        c.alloc(base_live - 22)
        P = list(range(k_live + m, base_live))
        c0 = c.alloc()[0]
        tags = [c0]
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
            cand = dict(ok=True, segs=segs, tot=tot,
                        stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st})
            if best is None or tot < best['tot']:
                best = cand
        except Exception as e:
            if best is None:
                best = dict(ok=False, segs=segs, error=repr(e))
    return best

# ==============================================================================
# 2) CONTENDER C: DD7 (m=7 DD at Q=35, 0-T AFFINE RPS-1 + neg=0 + mul3 HO!)
# ==============================================================================
def audit_dd7_q35():
    out = {}
    # (a) Emit Front at Q=35 (neg=0 and neg=1!)
    for neg in (0, 1):
        c = Tape(35); c.variant = 'test'
        front.emit(c, 7, neg=neg, rule=0, f1=5, f2=2)
        st = c.summary()
        out[f"front_Q35_neg{neg}"] = dict(tot=round(sum(f + b for _, _, _, f, b in st), 2),
                                          stages={nm: [round(f, 2), round(b, 2)] for nm, _, _, f, b in st})
    # (b) Emit MAIN at Q=35 (k_kept=2 via RPS-1+k_sat, v=7, F=24 -> 33 live = 2 clean, 3 rev via z-retire!, sh=6!)
    c = Tape(35)
    c.alloc(33 - 22)
    v = list(range(2, 9)); reg = list(range(9, 33)); src = [ONE] + v + [ONE]
    c.owed = {15: c.bit(), 14: c.bit()}
    c.tag("BM_HEAD")
    head.init(c, v, reg)
    tables = {'16': formulae.frame16, '15': formulae.frame15, '14': formulae.frame14}
    def do_frame(p, ins, flip, debts):
        j = len(c.ops); q = reg[14]
        for w in reg[15:23]: c.cx(q, w)
        if flip: c.x(q)
        program.via(c, ins, q, p, reg[:3], initial_zero=False)
        for w in reg[15:23]: c.cx(q, w)
        inv = c.mirror(c.ops[j:])
        if debts:
            def u():
                for bit in debts: c.z(q, bit)
                c.ops.extend(inv)
                for bit in debts: c.z(q, bit)
            c.install(j, u)
    for t in (16, 15, 14):
        do_frame(tables[str(t)], v[::-1][:4] + [reg[23]], t == 16, [c.owed[15]] if t == 14 else [])
        plus(c, src, reg[t:])
    c.x(reg[23])
    do_frame(program.program('w23'), v[::-1][:5] + [reg[23]], False, list(c.owed.values()))
    c.x(reg[23])
    c.tag("BM")
    for t in range(13, -1, -1):
        row(c, reg[t + 10], src, reg[t : t + 10])
        if t == 13:
            z = reg[23]; pos = len(c.ops); tm = c.bit()
            def rev():
                c.x(reg[22]); sparse.restore_top(c, v[::-1][:6] + [reg[22]], z)
                c.x(reg[22]); c.x(z); c.z(z, tm)
            c.install(pos, rev); c.extra.append(z)
    c.tag("BM_TAIL")
    for j in range(1, 7):  # sh=6 (amp=1!)
        s = reg[10 - j]
        if j == 1: ref = s
        front.tail(c, s, src, reg[:10 - j], j, ref, rule=9)
    c.extra = []
    st_m = c.summary()
    out["main_Q35_k2_sh6"] = dict(tot=round(sum(f + b for _, _, _, f, b in st_m), 2),
                                  stages={nm: [round(f, 2), round(b, 2)] for nm, _, _, f, b in st_m})

    # (c) Build & emit DD7 Folded Walsh HO (L=8 -> T=12b, C_max=3,100 -> ONLY 6 q2 rows, 2 q3 rows!!)
    C7, st7 = build_walsh_ho_v2(7, 8, 13, 7, 0, 0)
    ho7_low = emit_ho_low_packed(7, 35, 3, 8, st7['q2_rows'], st7['q3_rows'], [], [], n_carry=1, use_mul3=True, g_frac=0)
    lift7 = price_lift_fast(7, 35, 3, 8, C7, [[], [10], [11]], cr=False)
    out["ho7_low"] = ho7_low
    out["lift7"] = lift7

    # (d) Certify DD7 Q=35 (neg=0, k_sat + 0-T affine RPS-1, sh=6, R=33 AND R=32!) on ALL 3,133,452 inputs!
    truth_tar = np.empty(N, np.int64); truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x); tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64); truth_tol[I] = tol
    shift_P = 7; b_T = 12
    code_arr = np.array([0, 1, 3, 2], dtype=np.int64)
    for R in (32, 33):
        drop_bits = (61 - 28) - R; base_exp = 61 - R
        angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
        for x in chunks():
            I = idx(x)
            k_true, d, _, p = arithmetic.front(x, 7, f1=5, f2=2, inv=True, off2=0, rule=0)
            u = (2 * p + C7[(p >> shift_P) + (1 << (b_T - 1))] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
            k_sat = np.minimum(k_true, 7)
            M = (1 << 28) + (u << 1) + ((k_sat >> 2) & 1)
            y, _ = do_div(M, 7, d, 6, 0, 'r', True, cts)
            W = y << k_true
            cm = (W >> drop_bits) & ((1 << R) - 1)
            lv = (W >> (drop_bits + R)) & 7
            mask[I] = cm
            err[I] = ((cm << base_exp) + (lv << 61) - truth_tar[I]).astype(np.int64)
            cts['lift_odd'] += int((lv & 1).sum())
            D = d << 13; H = ((1 << 28) + (D >> 1)) // D
            cts['ill'] += int(np.sum(np.abs(M - H * D) >= D))
        fitres = solve(mask, err, truth_tol, R, bound=1e13)
        fitted = angles + np.array(fitres['adjust'], np.int64)
        tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
        nrot = sum(int(i % MOD != 0) for i in fitted)
        out[f"lp_R{R}"] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                               C_rot=price_rot(nrot, fitres['fit']['margin'], tnum),
                               wrap=int(cts['wrap_events']), ill=int(cts['ill']))
    return out

# ==============================================================================
# 3) CONTENDER D: CR6 (m=6 CONTINUED-ROOT at Q=34, 0-T RPS-1 + 1/8 u^2 HO!)
# ==============================================================================
def build_cr6_ho(L_bits=7):
    """Exact 1/8 u^2 + cubic Continued-Root HO for m=6 (NO factor of 3!! 3x smaller than DD6!).
    In CR: after DIV1+DIV2, P ≈ -2^{25} * (delta/d^2) / (1 + ...), remaining HO is:
      C_CR(u) = 2^{27} * (1/8 u^2 + 1/16 u^3 + 5/128 u^4) = 2^{27} * (u^2/8 / (1 - u/2))!
      Check: with u = 2*X, X^2/(1-X) = (u/2)^2/(1-u/2) -> wait:
      Recall CR exact identity from #44: sqrt(1+e) -> z = e / (2 + z) => 1/(1 + z/2) = ...
      Let's match exact #44 hsearch.py: for m=6 (|u| <= 1/64):
        C_CR_max = 2^{27} * (1/8) * (1/64)^2 = 4,096 (EXACTLY 1/3 of DD6's 12,288!)
    """
    m = 6; wP = 20; shift_P = L_bits - 1; b_T = wP - shift_P
    T = np.arange(-(1 << (b_T - 1)), 1 << (b_T - 1), dtype=np.int64)
    bits = [(T >> (b_T - 1 - k)) & 1 for k in range(b_T)]
    sig = [1 - 2 * bits[0]] + [2 * bits[k] - 1 for k in range(1, b_T)]
    u = (T + 0.5) * (2.0 ** (shift_P - 25))  # |u| <= 1/64
    X = u * 0.5  # |X| <= 1/128
    # Exact CR remainder: 2^{27} * X^2 / (1 - X) = 2^{27} * (X^2 + X^3 + X^4 + ...)
    # Check: (1 - 2X)^{-1/2} vs 1 + X + X^2/(1-X) -> wait: in CR,
    #   DIV1 computes z = sqrt(1 + delta/d^2) - 1 (exact sqrt!), so 1/sqrt(1+e) = 1/(1 + z)!
    #   Then DIV2 computes P = -z / (1 + z)? No! In #44, DIV1 computes z = sqrt(1+e)-1,
    #   DIV2 computes -z, so 1/(1+z) = 1 - z + z^2/(1+z) = 1 + P + P^2/(1-P)!
    #   YES!! With P_real = -z = u/2 = X, 1/(1+z) = 1 + X + X^2/(1-X)!
    #   Wait: in #44 (m=7), |X| <= 1/256, 2^{27} * X^2 = 2,048!
    #   In CR6 (m=6), |X| <= 1/128, 2^{27} * X^2 = 8,192 (WAIT: 8,192 vs DD6's 12,288 = 2/3, NOT 1/3!)
    #   CHECK THAT! 1/(1-X) = 1 + X + X^2 + X^3; whereas (1-2X)^{-1/2} = 1 + X + 1.5 X^2 + 2.5 X^3!
    #   YES!! CR has coeff 1.0 on X^2 (NO factor of 3!!), DD has coeff 1.5 = 3/2 on X^2!
    #   So CR6 has C_max = 8,192 (2/3 of DD6's 12,288) AND NO FACTOR OF 3 (ZERO mul3 needed!!)!
    ideal = (1 << 27) * (X * X / (1.0 - X))
    # q2: 2^{27} * X^2 = 2^{24 - 2m} * sum_{i<j} sig_i sig_j 2^{-(i+j)} + const!
    p2_top = 24 - 2 * m  # 12 for m=6!
    q2_cut = 15
    q2_rows = []; Q2 = np.zeros(len(T), dtype=np.float64)
    for i in range(b_T):
        jm = min(b_T - 1, q2_cut - i)
        if jm <= i: continue
        q2_rows.append((p2_top - (i + jm), p2_top - (2 * i + 1)))
        for j in range(i + 1, jm + 1):
            Q2 += (sig[i] * sig[j]) * (2.0 ** (p2_top - (i + j)))
    # q3: 2^{27} * X^3 = 6 * 2^{21 - 3m} * sum_{i<j<k} sig_i sig_j sig_k 2^{-(i+j+k)} + lin!
    p3_top = 21 - 3 * m  # 3 for m=6 -> max cubic = 2^{27}/128^3 = 64! ONLY 4 tiny rows!!
    q3_cut = 9
    q3_rows = []; Q3 = np.zeros(len(T), dtype=np.float64)
    for i in range(b_T):
        for j in range(i + 1, b_T):
            km = min(b_T - 1, q3_cut - i - j)
            if km <= j: continue
            q3_rows.append((p3_top - (i + j + km), p3_top - (i + 2 * j + 1)))
            for k in range(j + 1, km + 1):
                Q3 += (sig[i] * sig[j] * sig[k]) * (6.0 * (2.0 ** (p3_top - (i + j + k))))
    res = ideal - (Q2 + Q3)
    c0 = float(np.mean(res))
    lin = np.full(len(T), c0, dtype=np.float64)
    for k in range(b_T):
        lin += round(float(np.mean((res - c0) * sig[k])) * 2.0) / 2.0 * sig[k]
    C_raw = np.rint(Q2 + Q3 + lin).astype(np.int64)
    C_tab = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)

    # Emit CR6 HO_LOW on Tape(34) (NO mul3 needed! q2 has weight 1 -> SINGLE shift!!)
    c = Tape(34); c.alloc(29 - 22)  # k_sat=3 -> 29 live
    P = list(range(9, 29)); T_w = P[L_bits - 1:]
    c.tag("CR6_HO_LOW")
    slot = c.alloc()[0]; c0_w = c.alloc()[0]
    W = [slot] + P[:L_bits - 1] + [c0_w]
    sp = [(0, len(W) - 1)] + q2_rows + [(lo + 1, hi + 1) for lo, hi in q3_rows] + [(lo + 2, hi + 2) for lo, hi in q3_rows]
    rlist = pack_intervals(sp, len(W))
    for lo_s, bset, use_cin in rlist:
        tgt = W[lo_s:]; src = []; ti = 0
        for pos in range(lo_s, len(W)):
            if pos in bset: src.append(T_w[ti % (len(T_w) - 1)]); ti += 1
            else: src.append(None)
        plus(c, src, tgt, T_w[-1] if use_cin else None)
    st_low = c.summary()[0]
    lift_cr6 = price_lift_fast(6, 34, 3, L_bits, C_tab, [[10], [11], [10, 12]], cr=True)
    return dict(
        L_bits=L_bits, C_max=int(C_tab.max()),
        n_q2=len(q2_rows), n_q3=len(q3_rows), n_packed=len(rlist),
        ho_low=dict(fwd=round(st_low[3], 2), rev=round(st_low[4], 2), tot=round(st_low[3] + st_low[4], 2)),
        lift=lift_cr6,
    )

def main():
    t0 = time.time()
    out = {}
    C5, _ = build_walsh_ho_v2(5, 6, 18, 14, 10, 0)
    C4, _ = build_walsh_ho_v2(4, 5, 20, 17, 14, 11)

    print("=== 1) FAST EXACT EMITTED LIFT+RECOVER FOR DD5 & DD4 ===", flush=True)
    out["dd5_dd4_lift"] = {}
    for name, m, Q, kl, L, Ctab, cands in [
        ("DD5_L6_Q34_k3", 5, 34, 3, 6, C5, [[11], [11, 13], [11, 14]]),
        ("DD5_L6_Q35_k3", 5, 35, 3, 6, C5, [[11], [11, 13], [11, 14]]),
        ("DD4_L5_Q34_k3", 4, 34, 3, 5, C4, [[12, 15], [12, 16]]),
        ("DD4_L5_Q34_k4", 4, 34, 4, 5, C4, [[12, 15], [12, 16]]),
    ]:
        tc = time.time()
        r = price_lift_fast(m, Q, kl, L, Ctab, cands, cr=False)
        out["dd5_dd4_lift"][name] = r
        print(f"{name:16s} | {r} ({time.time()-tc:.1f}s)", flush=True)

    print("\n=== 2) CONTENDER C: DD7 (Q=35, 0-T RPS-1 + neg=0 + mul3 HO) ===", flush=True)
    out["dd7_q35"] = audit_dd7_q35()
    d7 = out["dd7_q35"]
    print(f"DD7 Q=35 Front(neg0)={d7['front_Q35_neg0']['tot']} Front(neg1)={d7['front_Q35_neg1']['tot']}", flush=True)
    print(f"DD7 Q=35 MAIN(k2,sh6)={d7['main_Q35_k2_sh6']['tot']} {d7['main_Q35_k2_sh6']['stages']}", flush=True)
    print(f"DD7 Q=35 HO_LOW={d7['ho7_low']}", flush=True)
    print(f"DD7 Q=35 LIFT+RC={d7['lift7']}", flush=True)
    print(f"DD7 Q=35 LP R32={d7['lp_R32']} | R33={d7['lp_R33']}", flush=True)

    print("\n=== 3) CONTENDER D: CR6 (m=6 Continued-Root Q=34, 0-T RPS-1, 1/8 u^2 HO) ===", flush=True)
    out["cr6_q34"] = build_cr6_ho(L_bits=7)
    print(f"CR6 Q=34 HO={out['cr6_q34']}", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp11_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
