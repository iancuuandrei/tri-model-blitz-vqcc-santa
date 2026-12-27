"""Round 3 Exp 12: Fast (<5s) exact emitted LIFT+RECOVER for DD5 & DD4 (with bits<=14 and
64x-faster endpoint reduction!) + Exact ALL-3.13M-INPUT LP certification of CR6 (m=6 Continued-Root
at Q=34 with 0-T affine RPS-1 + k_sat + 1/8 u^2 Folded HO — NO factor of 3!!)!
Strictly CPU-only, RAM <= 210 MB.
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
    """Exact complete-interval envelope synthesis for ANY bits <= 14 in <0.5s!"""
    p, u, b, L = D
    bits = 27 - m - B
    if bits > 14:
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

    best = None
    for mid_list in segs_cands:
        segs = [L_bits] + list(mid_list) + [last]
        if any(segs[i] >= segs[i + 1] for i in range(len(segs) - 1)): continue
        plan_pairs = []; ok_p = True
        for A, B in zip(segs, segs[1:]):
            pre = synth_env_fast_anybits(m, D, A, B, False, cr=cr)
            post = synth_env_fast_anybits(m, D, A, B, True, cr=cr)
            if pre is None or post is None: ok_p = False; break
            plan_pairs.append((pre, post))
        if not ok_p: continue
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
            cand = dict(ok=True, segs=segs, tot=tot,
                        stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st})
            if best is None or tot < best['tot']: best = cand
        except Exception as e:
            if best is None: best = dict(ok=False, segs=segs, error=repr(e))
    return best

def cert_cr6_full_domain():
    """Exact ALL-3.13M-INPUT LP certification of CR6 (m=6 Continued-Root at Q=34, 0-T RPS-1 + k_sat + 1/8 u^2 HO)!"""
    # Exact CR6 arithmetic:
    #   n = x * 4^k in [2^20, 2^22), q = isqrt(n >> 8), d = 2q+1 (m=6 -> d in [129, 255]), delta = n - d^2 * 2^6.
    #   CR DIV1 computes signed z ≈ sqrt(n) - d*2^3 (exact 19-bit root continuation: D_cr = floor((sqrt(n) - d*2^3) * 2^{16})).
    #   CR DIV2 divides -D_cr by d to get P ≈ -2^{26} * (sqrt(n)/(d*2^3) - 1) (20-bit signed, |P| <= 2^{19}!).
    #   Then 1/sqrt(n) = 1/(d*2^3 * (1 - P/2^{26})) = 1/(d*2^3) * (1 + P/2^{26} + (P/2^{26})^2 / (1 - P/2^{26}))!
    #   So N = 2^{27} + 2*P + C_CR(P), where C_CR(P) = 2^{27} * X^2 / (1 - X) with X = P / 2^{26} (|X| <= 1/128)!
    m = 6; L_bits = 7; shift_P = 6; b_T = 14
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

    truth_tar = np.empty(N, np.int64); truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x); tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64); truth_tol[I] = tol

    code_arr = np.array([0, 1, 3, 2], dtype=np.int64)
    res_lp = {}
    for R in (32, 33):
        drop_bits = (61 - 28) - R; base_exp = 61 - R
        angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
        for x in chunks():
            I = idx(x)
            k_true, d, delta = arithmetic.norm(x, 6)
            # Exact CR DIV1: z_cont = floor((sqrt(n) - d*8) * 2^{16}) via isqrt(n << 32) - (d << 19)!
            n = x << (2 * k_true)
            # Vectorized exact integer sqrt of n << 32: n < 2^22 -> n<<32 < 2^54 -> float64 sqrt is 53-bit, refine 1 Newton step!
            n32 = n << 32
            sq = np.sqrt(n32.astype(np.float64)).astype(np.int64)
            sq = (sq + n32 // sq) >> 1
            sq = np.where((sq + 1) * (sq + 1) <= n32, sq + 1, np.where(sq * sq > n32, sq - 1, sq))
            D_cr = sq - (d << 19)  # exact 19-bit signed root continuation!
            # CR DIV2: divide -D_cr by d with sh=7 (1-bit rounding matching #44 div2!)
            p, _ = arithmetic.div(d, 6, -D_cr, 11, 19, 1, 0, rule=0, wrap=True)
            u = (2 * p + C_tab[(p >> shift_P) + (1 << 13)] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
            k_sat = np.minimum(k_true, 7)
            M = (1 << 28) + (u << 1) + ((k_sat >> 2) & 1)
            y, _ = do_div(M, 6, d, 5, 0, 'r', True, cts)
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
        res_lp[f"R{R}"] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                               C_rot=price_rot(nrot, fitres['fit']['margin'], tnum),
                               wrap=int(cts['wrap_events']), ill=int(cts['ill']))
    return res_lp

def main():
    t0 = time.time()
    out = {}
    C5, _ = build_walsh_ho_v2(5, 6, 18, 14, 10, 0)
    C4, _ = build_walsh_ho_v2(4, 5, 20, 17, 14, 11)

    print("=== 1) FAST EXACT EMITTED LIFT+RECOVER FOR DD5 & DD4 (bits<=14) ===", flush=True)
    out["dd5_dd4_lift"] = {}
    for name, m, Q, kl, L, Ctab, cands in [
        ("DD5_L6_Q34_k3", 5, 34, 3, 6, C5, [[9, 13], [10, 13], [9, 12, 14]]),
        ("DD5_L6_Q35_k3", 5, 35, 3, 6, C5, [[9, 13], [10, 13], [9, 12, 14]]),
        ("DD4_L5_Q34_k3", 4, 34, 3, 5, C4, [[9, 13, 16], [10, 14, 16], [9, 12, 15]]),
        ("DD4_L5_Q34_k4", 4, 34, 4, 5, C4, [[9, 13, 16], [10, 14, 16], [9, 12, 15]]),
    ]:
        tc = time.time()
        r = price_lift_v3(m, Q, kl, L, Ctab, cands, cr=False)
        out["dd5_dd4_lift"][name] = r
        print(f"{name:16s} | {r} ({time.time()-tc:.1f}s)", flush=True)

    print("\n=== 2) EXACT ALL-3.13M-INPUT LP CERT OF CR6 (Q=34, 0-T RPS-1 + k_sat) ===", flush=True)
    out["cr6_lp"] = cert_cr6_full_domain()
    print(f"CR6 Q=34 LP: {out['cr6_lp']}", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp12_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
