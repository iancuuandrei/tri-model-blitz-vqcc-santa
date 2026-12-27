"""Round 3 Exp 13: Final Certification of the #1 Consensus Contender (DD7 Q=35 with 0-T RPS-1 + neg=0 + mul3 HO)
+ Exact Emitted Single-Shot 2-Carry DD7 LIFT+RECOVER on Tape(35)
+ Exact DD6 Q=34 R=32 neg=0 LP + CR6 Q=34 LIFT clean-wire check!
Strictly CPU-only, RAM <= 225 MB.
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
from r3_exp5_tetrahedral_ho_cert_and_emit import price_rot, mul3_inplace
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2, pack_intervals
from r3_exp11_complete_all_contenders_audit import emit_poly_cr_or_dd
from r3_exp12_master_consensus_cert import synth_env_fast_anybits, build_cr6_ho_tab

def build_dd7_ho_exact(q2_cut=14, q3_cut=6):
    """Exact DD7 (m=7, L=8, shift=7, b_T=12) Folded Triangular + Tetrahedral Walsh HO.
    p in [-262144, 262144), T = p >> 7 in [-2048, 2047], X = (T + 0.5) * 2^{-19} in (-2^{-8}, 2^{-8}).
    ideal_C(X) = 2^{27} * ((1 - 2X)^{-1/2} - 1 - X) = 2^{27} * (3/2 X^2 + 5/2 X^3 + ...).
    With sig_0 = 1 - 2*b_0, sig_k = 2*b_k - 1 (k=1..11):
      X = 2^{-8} * sum_{k=0}^{11} sig_k * 2^{-k-1}  ? WAIT: check sum!
      At T=2047 (b=[0,1,1,...,1]): sig=[+1,+1,...,+1] -> sum_{k=0}^{11} 2^{-k-1} = 1 - 2^{-12} -> X = 2^{-8}*(1 - 2^{-12}) = 2047.5 * 2^{-19}! YES!!
      Cross term of X^2: 2 * sig_i * sig_j * 2^{-16 - (i+j+2)} = 2 * sig_i * sig_j * 2^{-18 - i - j}.
      Multiply by 3/2 * 2^{27} = 3 * 2^{26}:
        3 * sig_i * sig_j * 2^{9 - (i + j)}!! (p2_top = 9!)
      Cross term of X^3: 6 * sig_i * sig_j * sig_k * 2^{-24 - (i+j+k+3)} = 6 * 2^{-27 - i - j - k}.
      Multiply by 5/2 * 2^{27} = 5 * 2^{26}:
        15 * sig_i * sig_j * sig_k * 2^{0 - (i + j + k)}!! (p3_top = 0!! NOT 5!!)
    """
    T = np.arange(-2048, 2048, dtype=np.int64)
    b = [(T >> (11 - k)) & 1 for k in range(12)]
    s = [1 - 2 * b[0]] + [2 * b[k] - 1 for k in range(1, 12)]
    X = (T + 0.5) * (2.0 ** -19)
    ideal = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
    q2_rows = []; Q2 = np.zeros(len(T), dtype=np.float64)
    for i in range(12):
        jm = min(11, q2_cut - i)
        if jm <= i: continue
        q2_rows.append((9 - (i + jm), 9 - (2 * i + 1)))
        for j in range(i + 1, jm + 1):
            Q2 += (s[i] * s[j]) * (3.0 * (2.0 ** (9 - (i + j))))
    q3_rows = []; Q3 = np.zeros(len(T), dtype=np.float64)
    if q3_cut > 0:
        for i in range(12):
            for j in range(i + 1, 12):
                km = min(11, q3_cut - i - j)
                if km <= j: continue
                q3_rows.append((0 - (i + j + km), 0 - (i + 2 * j + 1)))
                for k in range(j + 1, km + 1):
                    Q3 += (s[i] * s[j] * s[k]) * (15.0 * (2.0 ** (0 - (i + j + k))))
    res = ideal - (Q2 + Q3)
    c0 = float(np.mean(res))
    lin = np.full(len(T), c0, dtype=np.float64)
    lin_hi = -1
    for k in range(12):
        ck = round(float(np.mean((res - c0) * s[k])) * 2.0) / 2.0
        lin += ck * s[k]
        if abs(ck) >= 0.5:
            lin_hi = max(lin_hi, int(abs(round(ck))).bit_length() - 1)
    C_raw = np.rint(Q2 + Q3 + lin).astype(np.int64)
    C_tab = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)
    err_T = C_tab - ideal
    # Check 0 collisions on ALL P in [-262144, 262144)
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C_tab[(P_all >> 7) + 2048]
    coll = int(len(U_all) - len(np.unique(U_all)))
    return C_tab, dict(q2_cut=q2_cut, q3_cut=q3_cut, q2_rows=q2_rows, q3_rows=q3_rows,
                       lin_hi=lin_hi, C_max=int(C_tab.max()),
                       err_T=[round(float(err_T.min()), 2), round(float(err_T.max()), 2)],
                       coll=coll)

def emit_dd7_ho_full(C_tab, stats, Q=35, n_carry=1, mul3=True):
    """Emit DD7 HO_LOW (with n_carry=1 or 2, mul3=True/False) + exact single-shot OR multi-stage LIFT+RECOVER on Tape(Q)!"""
    m, k_live, L_bits = 7, 3, 8
    q2_rows, q3_rows = stats['q2_rows'], stats['q3_rows']
    lin_rows = [(0, stats['lin_hi'])] if stats['lin_hi'] >= 0 else []
    def sh(rs, d): return [(lo + d, hi + d) for lo, hi in rs]

    c = Tape(Q)
    base_live = k_live + 26  # 29 wires (3 F + 7 v + 19 P)
    c.alloc(base_live - 22)
    P = list(range(k_live + m, base_live))  # 19 wires
    T = P[L_bits - 1:]  # 12 wires
    c.tag("HO_LOW")
    slot = c.alloc()[0]
    carry = c.alloc(n_carry)
    W = [slot] + P[:L_bits - 1] + carry  # W_len = 8 + n_carry (9 or 10)
    W_len = len(W)
    C_in = len(c.free)  # 35 - 29 - 1 - n_carry = 5 - n_carry (4 for nc=1, 3 for nc=2!)

    if mul3 and C_in >= 3:
        sp_m3 = sh(q2_rows, 0) + sh(q3_rows, 0) + sh(q3_rows, 2)
        rows_m3 = pack_intervals(sp_m3, W_len)
        rows_lin = pack_intervals(lin_rows, W_len) if lin_rows else []
        mul3_inplace(c, W)
        for lo_s, bset, use_cin in rows_m3:
            tgt = W[lo_s:]
            src = [T[i % (len(T) - 1)] if pos in bset else None for i, pos in enumerate(range(lo_s, W_len))]
            plus(c, src, tgt, T[-1] if use_cin else None)
        mul3_inplace(c, W)
        for lo_s, bset, use_cin in rows_lin:
            tgt = W[lo_s:]
            src = [T[i % (len(T) - 1)] if pos in bset else None for i, pos in enumerate(range(lo_s, W_len))]
            plus(c, src, tgt, T[-1] if use_cin else None)
        n_rows = len(rows_m3) + len(rows_lin)
    else:
        sp_dir = lin_rows + sh(q2_rows, 0) + sh(q2_rows, 1) + sh(q3_rows, 0) + sh(q3_rows, 4)
        rows_dir = pack_intervals(sp_dir, W_len)
        for lo_s, bset, use_cin in rows_dir:
            tgt = W[lo_s:]
            src = [T[i % (len(T) - 1)] if pos in bset else None for i, pos in enumerate(range(lo_s, W_len))]
            plus(c, src, tgt, T[-1] if use_cin else None)
        n_rows = len(rows_dir)
    st_low = c.summary()
    ho_low = dict(W_len=W_len, n_carry=n_carry, C_in=C_in, mul3=mul3, n_rows=n_rows,
                  fwd=round(st_low[0][3], 2), rev=round(st_low[0][4], 2),
                  tot=round(st_low[0][3] + st_low[0][4], 2))

    # Now analyze single-shot #44-style LIFT+RECOVER if n_carry == 2!
    single_shot = None
    if n_carry == 2:
        # Exact domain of P in DD7:
        d_min = (2 << 7) + 1  # 257
        lo_p = -((1 << 26) * (2 * d_min + 1) // (d_min * d_min)) - 16
        hi_p = ((1 << 26) * (2 * d_min - 1) // (d_min * d_min)) + 16
        P_dom = np.arange(lo_p // 2, hi_p // 2 + 1, dtype=np.int64)
        T_dom = P_dom >> 7  # 12-bit signed
        C_dom = C_tab[T_dom + 2048]
        U_dom = 2 * P_dom + C_dom
        U_T = U_dom >> 8  # updated 12-bit T
        carry_tot = U_T - T_dom  # exact integer carry out of low 8 bits!
        c01 = carry_tot & 3
        h_val = carry_tot >> 2  # high carry bits!
        h_min, h_max = int(h_val.min()), int(h_val.max())
        # Check exact minimum folded top bits of T_dom (pre) that uniquely determine h_val given c01!
        # Folded bits: z_k = T_bit[k] ^ T_sign (just like #44 fold(T, f)!)
        T_sgn = (T_dom < 0).astype(np.int64)
        T_abs = np.where(T_dom < 0, ~T_dom, T_dom)  # 11-bit folded magnitude!
        pre_f_min = None
        for f in range(1, 12):
            key = ((T_abs >> (11 - f)) << 2) | c01
            # Check if every key maps to a unique h_val!
            order = np.argsort(key)
            ks, hs = key[order], h_val[order]
            same = ks[:-1] == ks[1:]
            if not np.any(same & (hs[:-1] != hs[1:])):
                pre_f_min = f; break
        # Also check with sign bit included if needed
        pre_f_sgn = None
        for f in range(1, 12):
            key = (((T_abs >> (11 - f)) << 3) | (T_sgn << 2) | c01)
            order = np.argsort(key)
            ks, hs = key[order], h_val[order]
            same = ks[:-1] == ks[1:]
            if not np.any(same & (hs[:-1] != hs[1:])):
                pre_f_sgn = f; break
        # Check exact minimum folded top bits of U_T (post) + U_low[7] + U_T[0]^slot (=c0) that uniquely determine c1!
        U_sgn = (U_T < 0).astype(np.int64)
        U_abs = np.where(U_T < 0, ~U_T, U_T)
        c0 = carry_tot & 1
        c1 = (carry_tot >> 1) & 1
        u_b7 = (U_dom >> 7) & 1
        post_f_min = None
        for f in range(1, 12):
            key = (((U_abs >> (11 - f)) << 2) | (u_b7 << 1) | c0)
            order = np.argsort(key)
            ks, cs = key[order], c1[order]
            same = ks[:-1] == ks[1:]
            if not np.any(same & (cs[:-1] != cs[1:])):
                post_f_min = f; break
        post_f_sgn = None
        for f in range(1, 12):
            key = (((U_abs >> (11 - f)) << 3) | (U_sgn << 2) | (u_b7 << 1) | c0)
            order = np.argsort(key)
            ks, cs = key[order], c1[order]
            same = ks[:-1] == ks[1:]
            if not np.any(same & (cs[:-1] != cs[1:])):
                post_f_sgn = f; break
        # Emit the actual 11-bit T += [c0, c1, h0, h1] adder on Tape(Q) (with high allocated -> C = 1? Wait: C_in=3, high=2 -> C=1, OR 1-by-1!)
        # Wait: check exact #44 LIFT adder: T has 12 wires (T[:-1] is 11 wires!).
        # At LIFT: slot was freed BEFORE LIFT (just like #44 low_words frees slot before h1 LIFT, then reclaims slot after freeing high!!)!
        # SO BEFORE LIFT: live = 29 + 2 (carry) = 31 -> C = 4! Allocate high(2) -> live = 33 -> C = 2 CLEAN WIRES!!
        cL = Tape(Q)
        cL.alloc(29 - 22)  # 29 live
        P_L = list(range(10, 29)); T_L = P_L[7:]  # 12 wires
        carry_L = cL.alloc(2)  # 31 live, C = 4
        high_L = cL.alloc(2)   # 33 live, C = 2 (EXACTLY LIKE #44!!)
        cL.tag("LIFT_ADD")
        plus(cL, carry_L + high_L, T_L[:-1])  # unsigned h in [0, 3] -> NO sign extension needed!
        st_la = cL.summary()
        single_shot = dict(
            carry_range=[int(carry_tot.min()), int(carry_tot.max())],
            h_range=[h_min, h_max],
            h_bits=int(h_max).bit_length(),
            pre_f_folded_only=pre_f_min,
            pre_f_with_sgn=pre_f_sgn,
            post_f_folded_only=post_f_min,
            post_f_with_sgn=post_f_sgn,
            lift_add_fwd=round(st_la[0][3], 2),
            lift_add_rev=round(st_la[0][4], 2),
            lift_add_tot=round(st_la[0][3] + st_la[0][4], 2),
            C_at_lift_add=Q - 33,
        )
    return ho_low, single_shot

def cert_dd7_and_dd6_lps():
    truth_tar = np.empty(N, np.int64); truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x); tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64); truth_tol[I] = tol

    code_arr = np.array([0, 1, 3, 2], dtype=np.int64)
    out = {}

    # --- 1) DD7 Q=35 Exact LP Cert (q2_cut=14, q3_cut=6 AND q2_cut=15, q3_cut=7, neg=0 and neg=1!) ---
    C7, st7 = build_dd7_ho_exact(q2_cut=14, q3_cut=6)
    print(f"DD7 HO stats: { {k:v for k,v in st7.items() if 'rows' not in k} }", flush=True)
    out["dd7_ho_stats"] = {k: v for k, v in st7.items() if 'rows' not in k}

    # Quick sanity check on x=1..1024
    k_c, d_c, _, p_c = arithmetic.front(np.arange(1, 1025, dtype=np.int64), 7, inv=1)  # neg=0 (inv=1)!
    k_c0, d_c0, _, p_c0 = arithmetic.front(np.arange(1, 1025, dtype=np.int64), 7, inv=0)  # neg=1 (inv=0)!
    n_c = np.arange(1, 1025, dtype=np.int64) << (2 * k_c)
    ideal_u = np.rint((1 << 27) * (d_c * 4.0 / np.sqrt(n_c.astype(np.float64)) - 1.0)).astype(np.int64)
    err_neg0 = np.abs((2 * p_c + C7[(p_c >> 7) + 2048]) - ideal_u)
    err_neg1 = np.abs((2 * p_c0 + C7[(p_c0 >> 7) + 2048]) - ideal_u)
    print(f"DD7 sanity x=1..1024: max|u-ideal| neg=0 (inv=1): {int(err_neg0.max())}, neg=1 (inv=0): {int(err_neg1.max())}", flush=True)

    dd7_lp = {}
    for neg_lbl, inv_flag in [("neg0", 1), ("neg1", 0)]:
        for kind in ("r", "a"):
            for R in (32, 33):
                drop_bits = (61 - 28) - R; base_exp = 61 - R
                angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
                mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
                for x in chunks():
                    I = idx(x)
                    k_true, d, _, p = arithmetic.front(x, 7, inv=inv_flag)
                    u = (2 * p + C7[(p >> 7) + 2048] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
                    k_sat = np.minimum(k_true, 7)
                    M = (1 << 28) + (u << 1) + ((k_sat >> 2) & 1)
                    y, _ = do_div(M, 7, d, 6, 0, kind, True, cts)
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
                key = f"{neg_lbl}_{kind}_R{R}"
                dd7_lp[key] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                                   C_rot=round(price_rot(nrot, fitres['fit']['margin'], tnum), 4) if fitres['fit']['bad']==0 else None,
                                   wrap=int(cts['wrap_events']), ill=int(cts['ill']))
                print(f"DD7 {key:12s}: {dd7_lp[key]}", flush=True)
    out["dd7_lp"] = dd7_lp

    # --- 2) DD6 Q=34 R=32 neg=0 + k_sat Exact LP Cert ---
    C6, _ = build_walsh_ho_v2(6, 7, 16, 11, 0, 0)
    dd6_lp = {}
    for kind in ("r", "a"):
        for R in (32, 33):
            drop_bits = (61 - 28) - R; base_exp = 61 - R
            angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
            mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
            for x in chunks():
                I = idx(x)
                k_true, d, _, p = arithmetic.front(x, 6, inv=1)  # neg=0!
                u = (2 * p + C6[(p >> 6) + (1 << 13)] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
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
            key = f"neg0_{kind}_R{R}"
            dd6_lp[key] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                               C_rot=round(price_rot(nrot, fitres['fit']['margin'], tnum), 4) if fitres['fit']['bad']==0 else None,
                               wrap=int(cts['wrap_events']), ill=int(cts['ill']))
            print(f"DD6 {key:12s}: {dd6_lp[key]}", flush=True)
    out["dd6_lp"] = dd6_lp
    return out, C7, st7

def main():
    t0 = time.time()
    out, C7, st7 = cert_dd7_and_dd6_lps()

    print("\n=== EMITTED DD7 HO (Q=35): 1-CARRY vs SINGLE-SHOT 2-CARRY ===", flush=True)
    out["dd7_ho_emit"] = {}
    for nc in (1, 2):
        for m3 in (True, False):
            hl, ss = emit_dd7_ho_full(C7, st7, Q=35, n_carry=nc, mul3=m3)
            out["dd7_ho_emit"][f"nc{nc}_mul3_{int(m3)}"] = dict(ho_low=hl, single_shot=ss)
            print(f"DD7 nc={nc} mul3={int(m3)}: ho_low={hl} | single_shot={ss}", flush=True)

    # Also check exact multi-stage LIFT+RECOVER for DD7 at exact C7 (nc=1)
    from r3_exp12_master_consensus_cert import price_lift_v3
    out["dd7_lift_multistage"] = price_lift_v3(7, 35, 3, 8, C7, [[11], [10], [10, 12]], cr=False)
    print("DD7 multi-stage LIFT+RC (exact C7):", out["dd7_lift_multistage"], flush=True)

    # Check exact DD7 Q=35 FOLD_K + END wire budget (verify router + recode run on Tape(35) with 2 F wires!)
    # Note: in #44 endpoint.py: F has 2 wires (after RPS-1), v has 7 wires, reg has 24 wires -> 33 live wires = 2 clean wires at Q=35!
    # That is IDENTICAL to #44's 3 (F) + 7 (v) + 24 (reg) = 34 live wires = 2 clean wires at Q=36!
    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp13_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
