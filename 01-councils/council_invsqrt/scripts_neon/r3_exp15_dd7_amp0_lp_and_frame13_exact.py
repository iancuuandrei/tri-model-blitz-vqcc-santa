"""Round 3 Exp 15: Final 20-second exact verification of:
  1. ALL-3.13M-input LP cert of DD7 (amp=0, p=0, neg=0, f2=1 & f2=2) and DD6 (amp=0, p=0, neg=0, f2=2)
     using our exact mul3 Folded Walsh HO tables (C7 and C6)!
  2. Exact conflict & Boolean variable-count audit of the 1-extra-head-row F=23 shrink
     (t=13 on DD7 Q=35, t=14 on DD6 Q=34) so we know EXACTLY whether F=23 beats F=24!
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

import arithmetic
from fit import solve
from r2_fuse import do_div, chunks, idx, N, MOD
from root3 import ref as ref_truth
from r3_exp5_tetrahedral_ho_cert_and_emit import price_rot
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2
from r3_exp13_final_cert_dd7_dd6_cr6 import build_dd7_ho_exact

def run_lp_amp0(m, C_tab, shift_P, b_T, f2, inv_flag, truth_tar, truth_tol, R_list=(32, 33)):
    code_arr = np.array([0, 1, 3, 2], dtype=np.int64)
    res = {}
    for R in R_list:
        drop_bits = (61 - 28) - R; base_exp = 61 - R
        angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); cts = Counter()
        for x in chunks():
            I = idx(x)
            k_true, d, _, p = arithmetic.front(x, m, f1=5, f2=f2, inv=inv_flag)
            u = (2 * p + C_tab[(p >> shift_P) + (1 << (b_T - 1))] - 1) ^ code_arr[np.maximum(0, k_true - 7)]
            M = (1 << 27) + u
            y, _ = do_div(M, m, d, m, 0, 'r', True, cts)  # sh = m for amp=0!
            W = y << k_true
            cm = (W >> drop_bits) & ((1 << R) - 1)
            lv = (W >> (drop_bits + R)) & 7
            mask[I] = cm
            err[I] = ((cm << base_exp) + (lv << 61) - truth_tar[I]).astype(np.int64)
            cts['lift_odd'] += int((lv & 1).sum())
            D_h = d << (26 - 2 * m); H_h = ((1 << 27) + (D_h >> 1)) // D_h
            cts['ill'] += int(np.sum(np.abs(M - H_h * D_h) >= D_h))
        fitres = solve(mask, err, truth_tol, R, bound=1e13)
        fitted = angles + np.array(fitres['adjust'], np.int64)
        tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
        nrot = sum(int(i % MOD != 0) for i in fitted)
        res[f"R{R}"] = dict(bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
                            C_rot=round(price_rot(nrot, fitres['fit']['margin'], tnum), 4) if fitres['fit']['bad']==0 else None,
                            wrap=int(cts['wrap_events']), ill=int(cts['ill']))
    return res

def check_f23_head_audit(m, C_tab, shift_P, b_T, f2):
    """Exact conflict audit of folding 1 more head row (F: 24 -> 23) on ALL 3,133,452 legal inputs!
    In #38/#44 (F=24): BM starts at t = 13 + (7-m) = 20 - m.
      Top sign stored in reg[23] is sign of R_{20-m} (quotient bit q_{20-m}).
      Top quotient bit BEFORE BM is q_{21-m} (determined by v + reg[23], with 0 conflicts!).
    In F=23 (1 extra folded head row): BM starts at t = 19 - m!
      We need:
        (a) frame_{20-m}: determines q_{20-m} (the extra folded head row's direction!) from (v, reg[22])!
        (b) restore_top for z = reg[22] (= q_{19-m}) from (v, reg[21] = q_{18-m})!
      Check exact conflicts over ALL 3,133,452 legal inputs as a function of top k bits of v!
    """
    t_fold = 20 - m  # t=13 for m=7, t=14 for m=6
    # Collect unique (v, q_{t_fold+1}, q_{t_fold}, q_{t_fold-1}, q_{t_fold-2}) over all 3.13M inputs!
    # Wait: in non-restoring div of M = 2^27 + u by d:
    #   sign bit s_t at shift t (after subtracting odd-d multiples down to 2^{t+1}) is:
    #   q_exact = floor(M / d) -> in binary, the non-restoring sign after row t+1 equals bit t of floor(M / d) (up to 1-bit offset)!
    #   More precisely, R_t = M - ((2*h_t + 1) * d << t) where h_t = floor(M / (d << (t+1))), and sign s_t = (R_t < 0)!
    seen_frame = set()
    seen_zret = set()
    seen_q_top = set()
    for x in chunks():
        k_true, d, _, p = arithmetic.front(x, m, f1=5, f2=f2, inv=1)
        u = 2 * p + C_tab[(p >> shift_P) + (1 << (b_T - 1))] - 1
        M = (1 << 27) + u
        v = (d - (1 << (m + 1)) - 1) >> 1
        # Compute exact non-restoring signs s_{t} for t = t_fold+1, t_fold, t_fold-1, t_fold-2
        # At shift t: r_t = M - (2*(M // (d << (t+1))) + 1) * (d << t), s_t = (r_t < 0)
        def s_at(t):
            h = M // (d << (t + 1))
            r = M - ((2 * h + 1) * d << t)
            return (r < 0).astype(np.int64)
        s_prev = s_at(t_fold + 1)  # former reg[23] (t=14 for m=7, t=15 for m=6)
        s_fold = s_at(t_fold)      # NEW folded head bit (t=13 for m=7, t=14 for m=6)
        s_top  = s_at(t_fold - 1)  # NEW reg[22] = z to retire!
        s_next = s_at(t_fold - 2)  # NEW reg[21] (used to restore z!)
        # Pack keys:
        k1 = (v << 2) | (s_top << 1) | s_fold
        k2 = (v << 2) | (s_next << 1) | s_top
        k3 = (v << 3) | (s_top << 2) | (s_fold << 1) | s_prev
        seen_frame.update(np.unique(k1).tolist())
        seen_zret.update(np.unique(k2).tolist())
        seen_q_top.update(np.unique(k3).tolist())

    # Count conflicts: does (v_top_k, s_top) uniquely determine s_fold (frame_{t_fold})?
    arr1 = np.array(sorted(seen_frame), dtype=np.int64)
    v1 = arr1 >> 2; stop1 = (arr1 >> 1) & 1; sfold1 = arr1 & 1
    frame_confs = {}
    for kbits in range(4, m + 1):
        key = ((v1 >> (m - kbits)) << 1) | stop1
        d_map = {}
        conf = 0
        for kk, vv in zip(key.tolist(), sfold1.tolist()):
            if kk in d_map and d_map[kk] != vv: conf += 1
            else: d_map[kk] = vv
        frame_confs[f"v{kbits}+s_top"] = conf

    # Does (v_top_k, s_next) uniquely determine s_top (z-retirement of reg[22])?
    arr2 = np.array(sorted(seen_zret), dtype=np.int64)
    v2 = arr2 >> 2; snext2 = (arr2 >> 1) & 1; stop2 = arr2 & 1
    zret_confs = {}
    for kbits in range(4, m + 1):
        key = ((v2 >> (m - kbits)) << 1) | snext2
        d_map = {}
        conf = 0
        for kk, vv in zip(key.tolist(), stop2.tolist()):
            if kk in d_map and d_map[kk] != vv: conf += 1
            else: d_map[kk] = vv
        zret_confs[f"v{kbits}+s_next"] = conf

    # Also check: does (v, s_top) determine BOTH s_fold and s_prev (needed at END recode!)?
    arr3 = np.array(sorted(seen_q_top), dtype=np.int64)
    v3 = arr3 >> 3; stop3 = (arr3 >> 2) & 1; spair3 = arr3 & 3
    d_map = {}; end_conf = 0
    for kk, vv in zip(((v3 << 1) | stop3).tolist(), spair3.tolist()):
        if kk in d_map and d_map[kk] != vv: end_conf += 1
        else: d_map[kk] = vv

    return dict(m=m, t_fold=t_fold, frame_confs=frame_confs, zret_confs=zret_confs,
                end_recode_v_plus_stop_confs=end_conf, n_distinct_states=len(arr3))

def main():
    t0 = time.time()
    truth_tar = np.empty(N, np.int64); truth_tol = np.empty(N, np.int64)
    for x in chunks():
        I = idx(x); tar, tol = ref_truth(x)
        truth_tar[I] = tar.view(np.int64); truth_tol[I] = tol

    C7, _ = build_dd7_ho_exact(q2_cut=14, q3_cut=6)
    C6, _ = build_walsh_ho_v2(6, 7, 16, 11, 0, 0)

    out = {}
    print("=== 1) ALL-3.13M-INPUT LP CERT (amp=0, p=0, neg=0!) ===", flush=True)
    out["DD7_amp0_f2_1_neg0"] = run_lp_amp0(7, C7, 7, 12, 1, 1, truth_tar, truth_tol)
    print("  DD7_amp0_f2_1_neg0:", out["DD7_amp0_f2_1_neg0"], flush=True)
    out["DD7_amp0_f2_2_neg0"] = run_lp_amp0(7, C7, 7, 12, 2, 1, truth_tar, truth_tol)
    print("  DD7_amp0_f2_2_neg0:", out["DD7_amp0_f2_2_neg0"], flush=True)
    out["DD6_amp0_f2_2_neg0"] = run_lp_amp0(6, C6, 6, 14, 2, 1, truth_tar, truth_tol)
    print("  DD6_amp0_f2_2_neg0:", out["DD6_amp0_f2_2_neg0"], flush=True)

    print("\n=== 2) F=23 (1 EXTRA FOLDED HEAD ROW) CONFLICT AUDIT ===", flush=True)
    out["f23_DD7"] = check_f23_head_audit(7, C7, 7, 12, 1)
    print("  F=23 DD7:", out["f23_DD7"], flush=True)
    out["f23_DD6"] = check_f23_head_audit(6, C6, 6, 14, 2)
    print("  F=23 DD6:", out["f23_DD6"], flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp15_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
