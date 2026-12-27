"""Round 3 Exp 9: ACTUALLY SYNTHESIZE, VERIFY OVER COMPLETE ENVELOPE, AND EMIT ON #38's REAL Tape(34)/Tape(35)
the FOLDED TRIANGULAR MULTI-STAGE LIFT + RECOVER (replacing #38's 399.25-T unstructured Walsh lift.py!)
for DD6, DD5, AND DD4 (both k_live=3 and Contender A's k_live=4)!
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

def synth_folded_envelope(m, D, A, B, post):
    """Exact complete-interval envelope synthesis (identical soundness proof to #38 predict.py!)
    using FOLDED TRIANGULAR (u^2) + FOLDED TETRAHEDRAL (u^3) contiguous rows instead of
    #38's unstructured Walsh addpoly!
    Checks ALL reachable (p, u) pairs in D: lo[key] <= pred[key] <= hi[key] with ZERO exceptions!
    """
    p, u, b, L = D
    bits = 27 - m - B  # number of bits in high = (u if post else p) >> B
    key = ((u if post else p) >> B) & ((1 << bits) - 1)
    # Build two's-complement Walsh basis on `bits` bits (k=0 is sign bit MSB!)
    keys = np.arange(1 << bits, dtype=np.int64)
    k_bits = [(keys >> (bits - 1 - k)) & 1 for k in range(bits)]
    sig = [1 - 2 * k_bits[0]] + [2 * k_bits[k] - 1 for k in range(1, bits)]
    # Exact signed value X = ((keys signed) + 0.5) * 2^{B - 27} = 2^{-(m+1)} * sum_k sig[k] * 2^{-(k+1)}
    # Verify: X in [-2^{-(m+1)}, +2^{-(m+1)}] since u_orig = 2*X in [-2^{-m}, +2^{-m}]!
    X = ((keys ^ (1 << (bits - 1))) - (1 << (bits - 1)) + 0.5) * (2.0 ** (B - 27))
    if not post:
        y_base = (1.0 - 2.0 * X) ** (-0.5) - 1.0 - X  # = 1.5 X^2 + 2.5 X^3 + 35/8 X^4 + ...
    else:
        y_base = X - 0.5 * (1.0 - (1.0 + X) ** (-2.0))  # = 1.5 X^2 - 2.0 X^3 + 2.5 X^4 - ...
    # Note: y_base(X) = 1.5 X^2 + c3 X^3 + c4 X^4 with:
    #   X = 2^{-(m+1)} * S => X^2 = 2^{-2m-2} * (const + 2 * sum_{i<j} sig_i sig_j 2^{-(i+j+2)})
    #   1.5 X^2 * 2^{27 - A + s} = 3 * 2^{23 - 2m - A + s} * sum_{i<j} sig_i sig_j 2^{-(i+j)} + const!
    #   c3 * X^3 * 2^{27 - A + s}:
    #     pre:  c3 = +2.5 = 5/2  -> (5/2) * 6 * 2^{27-A+s-3m-6} = 15 * 2^{21 - 3m - A + s} * sum_{i<j<k} sig_i sig_j sig_k 2^{-(i+j+k)}
    #     post: c3 = -2.0 = -2   -> -2 * 6 * 2^{27-A+s-3m-6}    = -12 * 2^{21 - 3m - A + s} = -3 * 4 * ... (ALSO MULTIPLE OF 3!!)

    for s in range(1, min(A, 9)):
        r = (u >> (A - s)) - ((p >> A) << s)
        lo = np.full(1 << bits, -2**30, dtype=np.int64)
        hi = np.full(1 << bits,  2**30, dtype=np.int64)
        np.maximum.at(lo, key, r - (2 << s) + 1)
        np.minimum.at(hi, key, r)
        used = lo <= hi
        # Check if an exact envelope even exists for this s
        if np.any(lo > hi):
            continue
        # Note: unused keys have lo=-2^30, hi=+2^30, so only check on `used`!
        scale_y = 2.0 ** (27 - A + s)
        p2_top = 23 - 2 * m - A + s
        p3_top = 21 - 3 * m - A + s
        c3_mult = 15.0 if not post else -12.0  # pre: 3*5, post: -3*4 (BOTH divisible by 3!!)

        # Search smallest (q2_cut, q3_cut) that fits inside [lo, hi] on ALL used keys!
        found = None
        for q2_cut in range(max(1, p2_top - 2), min(2 * bits, p2_top + 6)):
            # Compute Q2
            q2_rows = []
            Q2 = np.zeros(len(keys), dtype=np.float64)
            for i in range(bits):
                jm = min(bits - 1, q2_cut - i)
                if jm <= i: continue
                q2_rows.append((p2_top - (i + jm), p2_top - (2 * i + 1)))
                for j in range(i + 1, jm + 1):
                    Q2 += (sig[i] * sig[j]) * (3.0 * (2.0 ** (p2_top - (i + j))))
            # Try q3_cut = 0 (no cubic!), then increasing q3_cut!
            for q3_cut in [0] + list(range(max(3, p3_top - 1), min(3 * bits, p3_top + 5))):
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
                # Linear term (only if needed!)
                val_no_lin = np.rint(Q2 + Q3).astype(np.int64)
                l0 = int((lo - val_no_lin).max())
                h0 = int((hi - val_no_lin).min())
                if l0 <= h0:
                    found = dict(A=A, B=B, s=s, post=post, bits=bits,
                                 q2_rows=q2_rows, q3_rows=q3_rows, has_lin=False,
                                 gap=h0 - l0, bias=(l0 + h0) // 2)
                    break
                # Try adding 1 linear word!
                res = y_base * scale_y - (Q2 + Q3)
                c0 = float(np.mean(res))
                lin = np.zeros(len(keys), dtype=np.float64)
                lin_lo, lin_hi = 999, -999
                for k in range(bits):
                    ck = round(float(np.mean((res - c0) * sig[k])))
                    if ck != 0:
                        lin += ck * sig[k]
                        # Approx bit span of ck
                        bl = int(abs(ck)).bit_length() - 1
                        lin_lo = min(lin_lo, 0); lin_hi = max(lin_hi, bl)
                val_lin = np.rint(Q2 + Q3 + lin).astype(np.int64)
                l1 = int((lo - val_lin).max())
                h1 = int((hi - val_lin).min())
                if l1 <= h1:
                    found = dict(A=A, B=B, s=s, post=post, bits=bits,
                                 q2_rows=q2_rows, q3_rows=q3_rows, has_lin=True,
                                 lin_span=(lin_lo, lin_hi),
                                 gap=h1 - l1, bias=(l1 + h1) // 2)
                    break
            if found is not None:
                return found
    return None

def emit_folded_poly_into_W(c, T_hi, W, spec, replay_only=False):
    """Emit the folded triangular+tetrahedral predictor `spec` into register `W` using T_hi!
    Note: inside step(A->B), `W` is added (width B-A+s+1) and then un-added on `W[:s+1]`.
    Uses our K.Sim-verified HMR mul3_inplace whenever C >= 3 and it saves Toffolis!
    If replay_only=True (for `recreate`), counts exact forward+reverse (actually `recreate` is
    reverse-only inside `erase_later`: runs forward + mirrored inverse with target-XORs deleted,
    which costs 2x the forward pass, or fwd + rev!).
    """
    W_len = len(W)
    C_in = len(c.free)
    if W_len <= 1:
        return
    q2_rows = spec['q2_rows']
    q3_rows = spec['q3_rows']
    post = spec['post']
    lin_rows = [spec['lin_span']] if spec.get('has_lin') else []

    def shift_sp(rows, sh):
        return [(lo + sh, hi + sh) for lo, hi in rows]

    # Decide mul3 vs direct (2+1):
    # Inside 3^{-1}...3:
    #   q2 has weight 1 (shift 0)
    #   q3 has weight 5 (shifts 0, +2) if pre, or weight 4 (shift +2, SINGLE SHIFT!!) if post!!
    # Direct (no mul3):
    #   q2 has weight 3 (shifts 0, +1)
    #   q3 has weight 15=16-1 (shifts 0, +4) if pre, or 12=16-4 (shifts +2, +4) if post!
    sp_direct = lin_rows + shift_sp(q2_rows, 0) + shift_sp(q2_rows, 1)
    if post: sp_direct += shift_sp(q3_rows, 2) + shift_sp(q3_rows, 4)
    else:    sp_direct += shift_sp(q3_rows, 0) + shift_sp(q3_rows, 4)
    rows_direct = pack_intervals(sp_direct, W_len)

    sp_m3 = lin_rows + shift_sp(q2_rows, 0)
    if post: sp_m3 += shift_sp(q3_rows, 2)
    else:    sp_m3 += shift_sp(q3_rows, 0) + shift_sp(q3_rows, 2)
    rows_m3 = pack_intervals(sp_m3, W_len)

    can_m3 = (C_in >= 3 and W_len >= 3 and NW.plan(W_len - 2, C_in)[0] is not None)
    # Pick mul3 ONLY if it actually saves rows (needs >= 3 rows saved to beat 2x mul3_inplace)!
    use_m3 = can_m3 and (len(rows_direct) - len(rows_m3) >= 3) and (not spec.get('has_lin'))
    use_rows = rows_m3 if use_m3 else rows_direct

    def emit_rows(rlist):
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
        emit_rows(use_rows)
        mul3_inplace(c, W)
    else:
        emit_rows(use_rows)

def price_folded_multistage_lift(m, Q, k_live, L_bits, C_tab, segs_candidates):
    """Synthesize & ACTUALLY EMIT complete Folded Multi-Stage LIFT + LIFT_TOP + RECOVER on Tape(Q)!"""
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
    for mid_list in segs_candidates:
        segs = [L_bits] + list(mid_list) + [last]
        if any(segs[i] >= segs[i + 1] for i in range(len(segs) - 1)):
            continue
        plan_pairs = []
        ok_plan = True
        for A, B in zip(segs, segs[1:]):
            pre = synth_folded_envelope(m, D, A, B, False)
            post = synth_folded_envelope(m, D, A, B, True)
            if pre is None or post is None:
                ok_plan = False; break
            plan_pairs.append((pre, post))
        if not ok_plan:
            continue

        # ACTUALLY EMIT on Tape(Q)!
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
                # Forward add into W_pre + P[A:B-1] + [nxt], then un-add on W_pre!
                emit_folded_poly_into_W(c, T_hi, W_pre + P[A : B - 1] + [nxt], pre)
                emit_folded_poly_into_W(c, T_hi, W_pre, pre)
                tags.append(nxt)
            c.tag("LIFT_TOP")
            B_top = plan_pairs[-1][0]['B']
            plus(c, [], P[B_top - 1:], tags[-1])
            c.cx(P[L_bits - 1], c0)
            for i in reversed(range(len(tags) - 1)):
                post = plan_pairs[i][1]
                A, B, s = post['A'], post['B'], post['s']
                c.tag(f"REC_{B}")
                # Inside erase_later: runs ONLY on reverse! Computes post into W_post, then mirrors it!
                def do_rec(post=post, A=A, B=B, s=s, old=tags[i], new=tags[i + 1]):
                    W_rec = P[A - s - 1 : B - 1] + [new]
                    T_hi_rec = P[B - 1:] + [old]
                    st0 = len(c.ops)
                    emit_folded_poly_into_W(c, T_hi_rec, W_rec, post)
                    inv = c.rev(c.ops[st0:])
                    c.ops.extend(inv)
                c.erase_later(tags[i + 1], do_rec)
            st = c.summary()
            tot = round(sum(f + rv for _, _, _, f, rv in st), 2)
            cand = dict(
                ok=True, segs=segs, tot=tot,
                stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st},
                specs=[(pr['s'], len(pr['q2_rows']), len(pr['q3_rows']),
                        po['s'], len(po['q2_rows']), len(po['q3_rows'])) for pr, po in plan_pairs],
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

    configs = [
        ("DD6_L7_Q34_k3", 6, 34, 3, 7, C6, [[10], [11], [9, 12], [10, 12]]),
        ("DD6_L7_Q35_k3", 6, 35, 3, 7, C6, [[10], [11], [9, 12], [10, 12]]),
        ("DD5_L6_Q34_k3", 5, 34, 3, 6, C5, [[10], [11], [9, 12], [10, 13], [9, 12, 14]]),
        ("DD5_L6_Q35_k3", 5, 35, 3, 6, C5, [[10], [11], [9, 12], [10, 13], [9, 12, 14]]),
        ("DD4_L5_Q34_k3", 4, 34, 3, 5, C4, [[9, 13], [9, 12, 15], [8, 11, 14], [10, 14]]),
        ("DD4_L5_Q34_k4", 4, 34, 4, 5, C4, [[9, 13], [9, 12, 15], [8, 11, 14], [10, 14]]),
    ]
    print("=== FOLDED TRIANGULAR MULTI-STAGE LIFT + RECOVER (ACTUAL Tape EMISSION!) ===", flush=True)
    for name, m, Q, kl, L, Ctab, cands in configs:
        tc = time.time()
        r = price_folded_multistage_lift(m, Q, kl, L, Ctab, cands)
        out[name] = r
        print(f"{name:16s} | {r} ({time.time()-tc:.1f}s)", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp9_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
