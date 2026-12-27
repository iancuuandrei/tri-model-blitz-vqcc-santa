"""Round 3 Exp 13b: Fast (~15s) final verification of:
  1. Exact emitted DD7 Q=35 single-shot 2-carry HO (HO_LOW + split LIFT_ADD + exact Boolean LUT input counts) vs 1-carry multi-stage HO!
  2. Exact emitted DD7 Q=35 Front (f2=2, neg=0) + ALL-3.13M-input LP cert of DD7 (f2=2, neg=0, R=32 and R=33)!
  3. Exact emitted #44 router at Q=35 (C=2, 2 live F wires + 7 v + 24 reg = 33 live -> 2 clean wires!)
Strictly CPU-only, RAM <= 215 MB.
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
from r3_exp6_certified_ho_and_full_contender_audit import pack_intervals
from r3_exp12_master_consensus_cert import price_lift_v3
from r3_exp13_final_cert_dd7_dd6_cr6 import build_dd7_ho_exact

def emit_dd7_2carry_single_shot(C_tab, stats, Q=35):
    m, k_live, L_bits = 7, 3, 8
    q2_rows, q3_rows = stats['q2_rows'], stats['q3_rows']
    lin_rows = [(0, stats['lin_hi'])] if stats['lin_hi'] >= 0 else []
    def sh(rs, d): return [(lo + d, hi + d) for lo, hi in rs]

    res = {}
    for m3 in (True, False):
        c = Tape(Q)
        base_live = k_live + 26  # 29 live
        c.alloc(base_live - 22)
        P = list(range(k_live + m, base_live))
        T = P[L_bits - 1:]
        c.tag("HO_LOW_NC2")
        slot = c.alloc()[0]
        carry = c.alloc(2)
        W = [slot] + P[:L_bits - 1] + carry  # W_len = 10, C_in = 3!
        W_len = len(W); C_in = len(c.free)
        if m3:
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
        st = c.summary()
        res[f"ho_low_nc2_mul3_{int(m3)}"] = dict(W_len=W_len, C_in=C_in, n_rows=n_rows,
                                                 fwd=round(st[0][3], 2), rev=round(st[0][4], 2),
                                                 tot=round(st[0][3] + st[0][4], 2))

    # Exact truth table sizes for single-shot LIFT (h = carry >> 2 in [0..3]) & RECOVER (c1)!
    d_min = (2 << 7) + 1
    lo_p = -((1 << 26) * (2 * d_min + 1) // (d_min * d_min)) - 16
    hi_p = ((1 << 26) * (2 * d_min - 1) // (d_min * d_min)) + 16
    P_dom = np.arange(lo_p // 2, hi_p // 2 + 1, dtype=np.int64)
    T_dom = P_dom >> 7
    C_dom = C_tab[T_dom + 2048]
    U_dom = 2 * P_dom + C_dom
    U_T = U_dom >> 8
    carry_tot = U_T - T_dom
    c01 = carry_tot & 3; h_val = carry_tot >> 2
    T_sgn = (T_dom < 0).astype(np.int64); T_abs = np.where(T_dom < 0, ~T_dom, T_dom)
    U_sgn = (U_T < 0).astype(np.int64); U_abs = np.where(U_T < 0, ~U_T, U_T)
    c0 = carry_tot & 1; c1 = (carry_tot >> 1) & 1; u_b7 = (U_dom >> 7) & 1

    def min_f(abs_arr, sgn_arr, extra_bits, extra_w, target):
        f_no = None; f_sg = None
        for f in range(1, 12):
            k0 = ((abs_arr >> (11 - f)) << extra_w) | extra_bits
            o = np.argsort(k0)
            if f_no is None and not np.any((k0[o][:-1] == k0[o][1:]) & (target[o][:-1] != target[o][1:])):
                f_no = f
            k1 = ((abs_arr >> (11 - f)) << (extra_w + 1)) | (sgn_arr << extra_w) | extra_bits
            o1 = np.argsort(k1)
            if f_sg is None and not np.any((k1[o1][:-1] == k1[o1][1:]) & (target[o1][:-1] != target[o1][1:])):
                f_sg = f
        return f_no, f_sg

    pre_no, pre_sg = min_f(T_abs, T_sgn, c01, 2, h_val)
    post_no, post_sg = min_f(U_abs, U_sgn, (u_b7 << 1) | c0, 2, c1)

    # Exact emitted split LIFT_ADD on Tape(35) with C = 2 clean wires!
    # Free slot before LIFT (29 + 2 carry = 31 live -> C = 4). Allocate high(2) -> 33 live (C = 2).
    # Split 11-bit T[:-1] += [c0, c1, h0, h1]:
    #   Step 1: 4-bit add into T[:4] + carry_mid (5-bit target, 4-bit wire src -> C=1 left, L=3 -> NW.plan(3,1) or 4-bit Cuccaro?
    #   WAIT: allocate carry_mid (34 live, C=1) OR free high[0], high[1] AFTER 4-bit add, then 7-bit incrementer T[4:-1] += carry_mid with C=3!!
    #   Let's emit BOTH on real Tape(35)!
    cL = Tape(Q)
    cL.alloc(29 - 22)  # 29 live
    P_L = list(range(10, 29)); T_L = P_L[7:]  # 12 wires
    carry_L = cL.alloc(2)  # 31 live, C = 4
    high_L = cL.alloc(2)   # 33 live, C = 2
    cL.tag("LIFT_ADD_SPLIT")
    # Step 1: 4-bit add into T[:4] + c_mid (5-bit target, C=1, NW.plan(3,1) exact — T[4:] untouched!).
    c_mid = cL.alloc()[0]  # 34 live, C = 1
    plus(cL, carry_L + high_L, T_L[:4] + [c_mid])
    # Step 2: high_L depends ONLY on T[7:] which is untouched -> erase high_L here -> frees 2 wires (C jumps 1 -> 3!)
    cL.free_(high_L)  # 32 live, C = 3! (populate+erase cost tracked separately via exact Boolean var count)
    # Step 3: 7-bit incrementer T[4:-1] += c_mid (with C = 3 clean wires! No hybrid_add needed!)
    plus(cL, [], T_L[4:-1], c_mid)
    st_la = cL.summary()

    # Exact #44-style single-shot LUT boolean gate estimate using exact input variable count!
    # Wait: pre_no + 2 bits = # vars for 2-bit output h in [0..3]; post_no + 2 bits = # vars for 1-bit c1!
    res["single_shot_stats"] = dict(
        carry_range=[int(carry_tot.min()), int(carry_tot.max())],
        h_range=[int(h_val.min()), int(h_val.max())],
        pre_vars_folded=(pre_no + 2) if pre_no is not None else None,
        pre_f_folded=pre_no, pre_f_with_sgn=pre_sg,
        post_vars_folded=(post_no + 2) if post_no is not None else None,
        post_f_folded=post_no, post_f_with_sgn=post_sg,
        lift_add_split_fwd=round(st_la[0][3], 2),
        lift_add_split_rev=round(st_la[0][4], 2),
        lift_add_split_tot=round(st_la[0][3] + st_la[0][4], 2),
        peak=cL.peak,
    )
    return res

def emit_dd7_front_f2(Q=35, neg=0, f2=2):
    c = Tape(Q); c.variant = 'test'
    front.emit(c, 7, neg=neg, rule=0, f1=5, f2=f2)
    st = c.summary()
    return dict(Q=Q, neg=neg, f2=f2, tot=round(sum(f+rv for _,_,_,f,rv in st), 2), peak=c.peak,
                stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st})

def cert_dd7_f2_lp(C7):
    truth_tar = np.empty(N, np.int64); truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x); tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64); truth_tol[I] = tol
    code_arr = np.array([0, 1, 3, 2], dtype=np.int64)
    out = {}
    for neg_lbl, inv_flag in [("neg0", 1), ("neg1", 0)]:
        for R in (32, 33):
            drop_bits = (61 - 28) - R; base_exp = 61 - R
            angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
            mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
            for x in chunks():
                I = idx(x)
                k_true, d, _, p = arithmetic.front(x, 7, f1=5, f2=2, inv=inv_flag)
                u = (2 * p + C7[(p >> 7) + 2048] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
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
            key = f"f2_{neg_lbl}_r_R{R}"
            out[key] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                            C_rot=round(price_rot(nrot, fitres['fit']['margin'], tnum), 4) if fitres['fit']['bad']==0 else None,
                            wrap=int(cts['wrap_events']), ill=int(cts['ill']))
            print(f"DD7 {key:14s}: {out[key]}", flush=True)
    return out

def main():
    t0 = time.time()
    out = {}
    C7, st7 = build_dd7_ho_exact(q2_cut=14, q3_cut=6)
    print("=== 1) DD7 Q=35 FRONT (f2=1 vs f2=2, neg=0/1) ===", flush=True)
    out["dd7_front"] = {
        "f2_1_neg0": emit_dd7_front_f2(35, 0, 1),
        "f2_2_neg0": emit_dd7_front_f2(35, 0, 2),
        "f2_2_neg1": emit_dd7_front_f2(35, 1, 2),
    }
    for k, v in out["dd7_front"].items():
        print(f"  {k}: tot={v['tot']} peak={v['peak']} stages={v['stages']}", flush=True)

    print("\n=== 2) DD7 Q=35 2-CARRY SINGLE-SHOT vs 1-CARRY MULTI-STAGE HO ===", flush=True)
    out["dd7_2carry"] = emit_dd7_2carry_single_shot(C7, st7, Q=35)
    print("  2-carry:", json.dumps(out["dd7_2carry"], indent=2), flush=True)
    out["dd7_1carry_multistage"] = price_lift_v3(7, 35, 3, 8, C7, [[11], [10], [10, 12]], cr=False)
    print("  1-carry multi-stage LIFT+RC:", out["dd7_1carry_multistage"], flush=True)

    print("\n=== 3) DD7 Q=35 f2=2 ALL-3.13M-INPUT LP CERT ===", flush=True)
    out["dd7_f2_lp"] = cert_dd7_f2_lp(C7)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp13b_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
