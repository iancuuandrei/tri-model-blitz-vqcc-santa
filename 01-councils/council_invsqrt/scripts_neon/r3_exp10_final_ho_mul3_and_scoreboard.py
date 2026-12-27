"""Round 3 Exp 10: FINAL OPTIMIZED FOLDED MULTI-STAGE LIFT+RECOVER (with mul3_inplace enabled + q4 for DD5/DD4!)
AND Complete 100%-Emitted Master Consensus Scoreboard comparing:
  - Contender A:  DD4 L2 RPS-2 (Q=34, Astra's #1 vote)
  - Contender A': DD4 Binary (Q=34, Folded BM_HEAD + Folded Walsh HO, zero 9/4 scaling!)
  - Contender B1: DD6 Binary RPS-1 + k_sat (Q=34, neg=0, 0-T affine RPS-1, #38 73.75-T BM_HEAD, Folded Walsh HO + mul3!)
  - Contender B2: DD5 Binary no-RPS + k_sat (Q=34, neg=0, 49.50-T BM_HEAD, Folded Walsh HO + mul3!)
  - Contender B3: DD6 Binary no-RPS + k_sat (Q=35, neg=0, #38 73.75-T BM_HEAD, Folded Walsh HO + mul3!)
Strictly CPU-only, RAM <= 180 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
NEON_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(ASTRA_DIR))
sys.path.insert(2, str(NEON_DIR))

import core
from core import Tape, ONE, plus, NW, K
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2, pack_intervals, emit_ho_low_packed

def synth_folded_env_v2(m, D, A, B, post):
    """Fast exact complete-interval envelope synthesis with q2 + q3 + q4 (for DD6, DD5, DD4!)."""
    p, u, b, L = D
    bits = 27 - m - B
    if bits > 13:
        return None  # keep fast (<0.5s per step)
    key = ((u if post else p) >> B) & ((1 << bits) - 1)
    keys = np.arange(1 << bits, dtype=np.int64)
    k_bits = [(keys >> (bits - 1 - k)) & 1 for k in range(bits)]
    sig = [1 - 2 * k_bits[0]] + [2 * k_bits[k] - 1 for k in range(1, bits)]
    X = ((keys ^ (1 << (bits - 1))) - (1 << (bits - 1)) + 0.5) * (2.0 ** (B - 27))
    if not post:
        y_base = (1.0 - 2.0 * X) ** (-0.5) - 1.0 - X
    else:
        y_base = X - 0.5 * (1.0 - (1.0 + X) ** (-2.0))

    for s in range(1, min(A, 9)):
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
        c3_mult = 15.0 if not post else -12.0
        c4_mult = 105.0 if not post else 60.0  # post: +2.5 * 24 = 60 = 3 * 20 (ALSO divisible by 3!!)

        # Precompute exact Q2, Q3, Q4 incrementally by cut depth
        for q2_cut in range(max(1, p2_top - 1), min(2 * bits, p2_top + 6)):
            q2_rows = []
            Q2 = np.zeros(len(keys), dtype=np.float64)
            for i in range(bits):
                jm = min(bits - 1, q2_cut - i)
                if jm <= i: continue
                q2_rows.append((p2_top - (i + jm), p2_top - (2 * i + 1)))
                for j in range(i + 1, jm + 1):
                    Q2 += (sig[i] * sig[j]) * (3.0 * (2.0 ** (p2_top - (i + j))))

            q3_cands = [0] + list(range(max(3, p3_top), min(3 * bits, p3_top + 5)))
            for q3_cut in q3_cands:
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

                q4_cands = [0] if p4_top < 3 else [0, p4_top + 1, p4_top + 3]
                for q4_cut in q4_cands:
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

                    # Check without linear first, then with 1 linear word!
                    val0 = np.rint(Q2 + Q3 + Q4).astype(np.int64)
                    l0, h0 = int((lo - val0).max()), int((hi - val0).min())
                    if l0 <= h0:
                        return dict(A=A, B=B, s=s, post=post, bits=bits,
                                    q2_rows=q2_rows, q3_rows=q3_rows, q4_rows=q4_rows,
                                    has_lin=False, gap=h0 - l0, bias=(l0 + h0) // 2)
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
                        return dict(A=A, B=B, s=s, post=post, bits=bits,
                                    q2_rows=q2_rows, q3_rows=q3_rows, q4_rows=q4_rows,
                                    has_lin=True, lin_span=(0, max(0, lin_hi)),
                                    gap=h1 - l1, bias=(l1 + h1) // 2)
    return None

def emit_poly_mul3_enabled(c, T_hi, W, spec):
    """Emit folded triangular+tetrahedral+quartic predictor into W, WITH mul3_inplace ALWAYS enabled
    when C >= 3 and it saves gates (emitting any linear word cleanly OUTSIDE the 3^{-1}...3 sandwich!).
    """
    W_len = len(W)
    C_in = len(c.free)
    if W_len <= 1: return
    q2_rows = spec['q2_rows']
    q3_rows = spec['q3_rows']
    q4_rows = spec.get('q4_rows', [])
    post = spec['post']
    lin_rows = [spec['lin_span']] if spec.get('has_lin') else []

    def sh(rows, d): return [(lo + d, hi + d) for lo, hi in rows]

    # Option A: Direct (no mul3)
    sp_dir = lin_rows + sh(q2_rows, 0) + sh(q2_rows, 1)
    if post:
        sp_dir += sh(q3_rows, 2) + sh(q3_rows, 4)
        sp_dir += sh(q4_rows, 2) + sh(q4_rows, 6)  # 60 = 64 - 4 (ONLY 2 shifts!)
    else:
        sp_dir += sh(q3_rows, 0) + sh(q3_rows, 4)
        sp_dir += sh(q4_rows, 0) + sh(q4_rows, 3) + sh(q4_rows, 5) + sh(q4_rows, 7)
    rows_dir = pack_intervals(sp_dir, W_len)

    # Option B: Inside 3^{-1}...3 sandwich (ALL of q2, q3, q4 are divisible by 3!! Linear added AFTER *3!)
    sp_m3 = sh(q2_rows, 0)
    if post:
        sp_m3 += sh(q3_rows, 2)                       # 12/3 = 4 (1 shift!)
        sp_m3 += sh(q4_rows, 2) + sh(q4_rows, 4)      # 60/3 = 20 = 16 + 4 (2 shifts!)
    else:
        sp_m3 += sh(q3_rows, 0) + sh(q3_rows, 2)      # 15/3 = 5 = 4 + 1
        sp_m3 += sh(q4_rows, 0) + sh(q4_rows, 1) + sh(q4_rows, 5)  # 105/3 = 35 = 32 + 2 + 1
    rows_m3 = pack_intervals(sp_m3, W_len)

    can_m3 = (C_in >= 3 and W_len >= 3 and NW.plan(W_len - 2, C_in)[0] is not None)
    # Estimate mul3 savings: 2 * mul3 costs ~4*(W_len-2); each saved W_len-bit row saves ~2.2*(W_len-1)!
    # So mul3 wins whenever (len(rows_dir) - len(rows_m3) - len(lin_rows)) >= 2!
    use_m3 = can_m3 and (len(rows_dir) - len(rows_m3) - len(lin_rows) >= 2)

    def emit_list(rlist):
        for lo_s, bset, use_cin in rlist:
            tgt = W[lo_s:]
            if not tgt: continue
            src = []
            ti = 0
            for pos in range(lo_s, W_len):
                if pos in bset:
                    src.append(T_hi[ti % max(1, len(T_hi) - 1)])
                    ti += 1
                else:
                    src.append(None)
            cin = T_hi[-1] if use_cin else None
            plus(c, src, tgt, cin)

    if use_m3:
        mul3_inplace(c, W)
        emit_list(rows_m3)
        mul3_inplace(c, W)
        if lin_rows:
            emit_list(pack_intervals(lin_rows, W_len))
    else:
        emit_list(rows_dir)

def price_lift_v2(m, Q, k_live, L_bits, C_tab, segs_cands):
    b = 27 - m
    d = (2 << m) + 1
    lo = -((1 << 26) * (2 * d + 1) // (d * d)) - 16
    hi = ((1 << 26) * (2 * d - 1) // (d * d)) + 16
    p = np.arange(lo & ~1, hi + 1, 2, dtype=np.int32)
    u = p + C_tab[(p >> L_bits) + len(C_tab) // 2].astype(np.int32)
    ok = (u >= -(1 << (b - 1))) & (u < (1 << (b - 1)))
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
            pre = synth_folded_env_v2(m, D, A, B, False)
            post = synth_folded_env_v2(m, D, A, B, True)
            if pre is None or post is None:
                ok_p = False; break
            plan_pairs.append((pre, post))
        if not ok_p:
            continue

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
                emit_poly_mul3_enabled(c, T_hi, W_pre + P[A : B - 1] + [nxt], pre)
                emit_poly_mul3_enabled(c, T_hi, W_pre, pre)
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
                    emit_poly_mul3_enabled(c, T_hi_rec, W_rec, post)
                    inv = c.rev(c.ops[st0:])
                    c.ops.extend(inv)
                c.erase_later(tags[i + 1], do_rec)
            st = c.summary()
            tot = round(sum(f + rv for _, _, _, f, rv in st), 2)
            cand = dict(
                ok=True, segs=segs, tot=tot,
                stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st},
                specs=[(pr['s'], len(pr['q2_rows']), len(pr['q3_rows']), len(pr['q4_rows']),
                        po['s'], len(po['q2_rows']), len(po['q3_rows']), len(po['q4_rows'])) for pr, po in plan_pairs],
            )
            if best is None or tot < best['tot']:
                best = cand
        except Exception as e:
            if best is None:
                best = dict(ok=False, segs=segs, error=repr(e))
    return best

def main():
    t0 = time.time()
    out = {}
    C6, st6 = build_walsh_ho_v2(6, 7, 16, 11, 7, 0)
    C5, st5 = build_walsh_ho_v2(5, 6, 18, 14, 10, 0)
    C4, st4 = build_walsh_ho_v2(4, 5, 20, 17, 14, 11)

    print("=== OPTIMIZED FOLDED MULTI-STAGE LIFT+RECOVER (mul3 ENABLED + q4!) ===", flush=True)
    for name, m, Q, kl, L, Ctab, cands in [
        ("DD6_L7_Q34_k3", 6, 34, 3, 7, C6, [[10], [11], [10, 12], [9, 12]]),
        ("DD6_L7_Q35_k3", 6, 35, 3, 7, C6, [[10], [11], [10, 12], [9, 12]]),
        ("DD5_L6_Q34_k3", 5, 34, 3, 6, C5, [[10], [11], [9, 12], [10, 13], [11, 13]]),
        ("DD5_L6_Q35_k3", 5, 35, 3, 6, C5, [[10], [11], [9, 12], [10, 13], [11, 13]]),
        ("DD4_L5_Q34_k3", 4, 34, 3, 5, C4, [[10, 14], [11, 14], [10, 13, 16], [11, 14, 16]]),
        ("DD4_L5_Q34_k4", 4, 34, 4, 5, C4, [[10, 14], [11, 14], [10, 13, 16], [11, 14, 16]]),
    ]:
        tc = time.time()
        r = price_lift_v2(m, Q, kl, L, Ctab, cands)
        out[name] = r
        print(f"{name:16s} | {r} ({time.time()-tc:.1f}s)", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp10_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
