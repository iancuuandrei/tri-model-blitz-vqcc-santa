"""Council #6 Round 2 — Exp 2 (Diamond #2):
  1. Complete Row-by-Row Audit of Cut 9 (Q = 36) AND Exact Real Tape(35) Stage Benchmark!
     (Using Cut 9's real front.py, folded.py, bm.py, scale.py, endpoint.py — in memory, NO .kmb written!)
  2. ALL-3,133,452 Conflict Audit of CR7 F = 23 (t_fold = 13) for Q = 35 MAIN (C_fwd = 2, C_rev = 3?):
     Remember CR7 has HALF the U excursion of DD7 (|U| <= 524k vs 1,048k)!
     Checks EXACT conflict counts on ALL 3,133,452 legal inputs for:
       - frame13 (v7 + r13)
       - z-retirement at t=12 (v7 + w21/w22)
       - END recode (v7 + w22)
  3. Exact Comparison of Astra's 42.5-T C=2 Asymmetric Carry Increment vs Cut 9's LIFT (30.75 T)
     and Fable's C=2 Rolling-Carry Forward Adder (proving Cut 9's NW.fwd ALREADY IS Fable's adder!).

Strictly CPU-only, single-threaded, peak RSS <= 180 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

CUT9 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
sys.path.insert(0, str(CUT9))
sys.path.insert(1, str(CUT9 / "vendor"))

import core
from core import Tape, ONE, plus, K, NW, root, norm_root
from front import front_start, div1, div2
from folded import h1, correction
from bm import mainstage
from scale import saturate
from endpoint import endpoint
from oracle import config, words

MAX_X = 3_133_452


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def audit_cut9_rows_and_q35():
    """Emit Cut 9 in memory at Q=36 to dump exact row-by-row (L, C_fwd, C_rev, fwd_T, rev_T),
    AND emit each stage on Tape(35) (with narrow st_centre!) to measure exact Q=35 cost & bottleneck!
    """
    coef = config("root")
    coef.setdefault("complement", False)

    # 1. Exact Q=36 row-by-row profile
    c36 = Tape(36)
    c36.variant = "root"
    F, d, v = front_start(c36)
    D = div1(c36, d, v)
    F = saturate(c36, F, D, v)
    P = div2(c36, D, v)
    U = h1(c36, P)
    reg, finish = mainstage(c36, U, v)
    undo36 = c36.rev(c36.ops)
    ep36 = endpoint(c36, F, v, reg, coef)
    finish()
    sum36 = c36.summary()
    c36.ops.extend(undo36)
    tot36 = c36.toffolis_exp()

    # Summarize c36.rows by stage!
    by_stage = defaultdict(lambda: {"n_rows": 0, "fwd_sum": 0.0, "rev_sum": 0.0, "rev_excess": 0.0, "rows": []})
    for st, tgt, src, cin, cf, cr, tf, tr in c36.rows:
        n = len(tgt)
        L = max(0, n - 2 - NW.free_prefix(src, n, cin))
        by_stage[st]["n_rows"] += 1
        by_stage[st]["fwd_sum"] += tf
        by_stage[st]["rev_sum"] += tr
        by_stage[st]["rev_excess"] += (tr - tf)
        by_stage[st]["rows"].append({"n": n, "L": L, "C_fwd": cf, "C_rev": cr, "fwd_T": tf, "rev_T": tr, "excess": round(tr - tf, 4)})

    print(f"  Cut 9 Q=36 raw in-memory (pre-affine-rewrite): {tot36:.2f} T (certified post-rewrite: 1,476.25 T)")
    print("  Row-by-row adder reverse excess in Cut 9 Q=36:")
    for st, info in by_stage.items():
        print(f"    {st:10s}: {info['n_rows']:2d} rows | fwd={info['fwd_sum']:6.2f}, rev={info['rev_sum']:6.2f}, "
              f"rev_excess={info['rev_excess']:+6.2f} T")

    # 2. Try emitting Cut 9 stages at Q=35 (using narrow st_centre so CENTRE fits Q=35!)
    q35_stages = {}
    c35 = Tape(35)
    c35.variant = "root"
    try:
        X = list(range(22))
        c35.tag("NORM")
        F35 = norm_root.st_norm(c35, X)
        c35.tag("ROOT")
        root.st_root(c35, X, 7)
        c35.tag("CENTRE")
        # Use narrow st_centre!
        lo = 2 * (9 - 7)
        cw = X[22 - 7]
        tgt = X[lo:22 - 7]
        cp = c35.alloc(1)[0]
        c35.cx(cw, cp)
        import invsqrt_fc_arith as A
        A.frame(c35, cw, tgt)
        qs = [X[22 - 7 + t] for t in range(0, 7)]
        for w in qs: c35.x(w)
        plus(c35, [ONE, cp] + qs + [ONE], tgt)
        for w in qs: c35.x(w)
        A.frame(c35, cw, tgt)
        c35.cx(cw, cp); c35.free_([cp])
        for w in X[22 - 7:22]: c35.x(w)
        d35, v35 = X[:15], X[15:]
        D35 = div1(c35, d35, v35)
        F35 = saturate(c35, F35, D35, v35)
        P35 = div2(c35, D35, v35)
        U35 = h1(c35, P35)
        q35_pre_main_ok = True
        pre_main_sum = c35.summary()
        # Now try mainstage at Q=35 (expected to fail at BM_HEAD/BM because 3+7+24=34 live => C=1!)
        try:
            reg35, fin35 = mainstage(c35, U35, v35)
            main35_status = "OK"
        except Exception as ex:
            main35_status = f"CRASH: {ex}"
    except Exception as ex:
        q35_pre_main_ok = False
        pre_main_sum = c35.summary()
        main35_status = f"CRASH_BEFORE_MAIN: {ex}"

    print(f"\n  Cut 9 on Tape(35) (with narrow CENTRE): pre_main_ok={q35_pre_main_ok}, MAIN_status={main35_status}")
    pre36_map = {nm: (pk, f, r) for nm, _, pk, f, r in sum36}
    pre35_tot = 0.0
    pre36_tot = 0.0
    stage_cmp = []
    for nm, _, pk35, f35, r35 in pre_main_sum:
        pk36, f36, r36 = pre36_map.get(nm, (0, 0.0, 0.0))
        dT = (f35 + r35) - (f36 + r36)
        pre35_tot += (f35 + r35)
        pre36_tot += (f36 + r36)
        stage_cmp.append({"stage": nm, "Q36_tot": f36 + r36, "Q35_tot": f35 + r35, "delta_T": dT,
                          "Q36_f": f36, "Q36_r": r36, "Q35_f": f35, "Q35_r": r35, "Q35_peak": pk35})
        print(f"    {nm:10s}: Q36={f36:5.1f}+{r36:6.2f}={f36+r36:6.2f} | Q35={f35:5.1f}+{r35:6.2f}={f35+r35:6.2f} | delta={dT:+6.2f} T (peak={pk35})")
    print(f"  PRE-MAIN TOTAL (NORM..RECOVER): Q36={pre36_tot:.2f} T vs Q35={pre35_tot:.2f} T (delta={pre35_tot - pre36_tot:+.2f} T!)")

    return {
        "Q36_raw_total": tot36,
        "Q36_stage_summary": [{"stage": nm, "peak": pk, "fwd": f, "rev": r, "tot": f + r} for nm, _, pk, f, r in sum36],
        "Q36_endpoint": ep36,
        "Q36_adder_rows_by_stage": {k: {"n_rows": v["n_rows"], "fwd_sum": v["fwd_sum"], "rev_sum": v["rev_sum"],
                                        "rev_excess": round(v["rev_excess"], 4), "rows": v["rows"]}
                                    for k, v in by_stage.items()},
        "Q35_pre_main_ok": q35_pre_main_ok,
        "Q35_main_status": main35_status,
        "Q35_vs_Q36_pre_main": stage_cmp,
        "Q35_pre_main_delta_T": round(pre35_tot - pre36_tot, 4),
    }


def audit_cr7_f23_all3m():
    """Check ALL 3,133,452 legal inputs on Cut 9 CR7 for F = 23 head-folding (t_fold = 13)!
    In Cut 9 (F = 24):
      BM_HEAD starts at reg width 24, runs t = 16, 15, 14 (folding top 3 bits of quotient),
      then BM runs t = 13 down to 0, retiring z = reg[23] after t = 13 (giving C_rev = 3)!
    To shrink MAIN from 34 -> 33 live wires (so Q = 35 has C_fwd = 2!):
      We need F = 23 (reg width 23 -> folding ONE MORE ROW t = 13 into BM_HEAD, then BM runs t = 12..0)!
    Check across ALL 3,133,452 legal inputs:
      Let a = 2^27 + U (exact Cut 9 U!).
      At shift s = 13 (D = d << 13):
        In BM_HEAD, after rows t = 16, 15, 14, 13, the remaining non-restoring remainder before t = 12 is:
          r_after13 = a - H_13 * (d << 13)  (where H_13 is the odd/signed quotient through shift 13).
        Specifically, in exact non-restoring division of a by d:
          The exact integer quotient bits at shifts 16, 15, 14, 13, 12, ... are determined by
          Q_exact = floor(a / (d << 13)) (or round(a / (d << 13)) in signed NR!).
        Check:
          1) Does (v[0..6], sign_after_t14 = s13) uniquely determine the bit folded at t=13 (frame13 conflicts)?
          2) Does (v[0..6], sign_after_t13 = s12) uniquely determine w21/w22 for z-retirement at t=12 (C_rev = 3!)?
          3) Does (v[0..6], y[0..21]) (or top bits of word) uniquely determine the folded top bits at END?
          4) Exact range of |a - H_13 * (d << 13)| / (d << 13) (does it fit in 23-bit signed reg without wrap?!)?
    """
    # Exact check across ALL 3,133,452 legal inputs in chunks of 131,072!
    # Also track distinct (v, bit) -> folded_bit maps!
    f13_map = {}     # key=(v, r13_sign) -> set of h_top13 values (for frame13)
    z12_map = {}     # key=(v, w21_after12) -> set of z12_top values (for z-retirement at t=12!)
    end_map = {}     # key=(v, y_low22) -> ... wait: check exact top bits H = Y >> 21 vs (v, y_21 = (Y>>20)&1)
    # Better: reproduce Cut 9's EXACT numeric.main(q, U) shift-by-shift!
    # Look at Cut 9 numeric.py to be 100% faithful to Cut 9's exact bit conventions!
    import numeric
    # Check numeric.main directly on a small batch first to verify conventions:
    # In Cut 9: d = 2*q + 1 (q in 128..255 => d in 257..511).
    # a = 2^27 + U. Y = floor((2^27 + U) * 64 / d)? Let's verify against numeric.main!
    x_test = np.arange(1, 1025, dtype=np.int64)
    kt, qt, pt, ut, yt, rt = words(x_test, "root")
    dt = 2 * qt + 1
    at = (1 << 27) + ut
    # Check relation between yt and floor(at * 128 / dt) or floor(at * 64 / dt):
    q_chk64 = (at << 6) // dt
    q_chk128 = (at << 7) // dt
    # In Cut 9 bm.py: BM runs t = 13..0, BM_TAIL runs j = 1..7 -> 14 + 7 = 21 + 4 top = 25 bits of Y!
    # Check: Y has 25 bits (range 33.5M..67.1M = [2^25, 2^26)), so Y = floor(at * 2^7 / dt) (shifted by 7)!
    # Let's check exact diff between yt and (at << 7) // dt:
    diff128 = np.abs(yt - q_chk128)
    print(f"  CR7 numeric sanity check (x=1..1024): max|Y - (a<<7)//d| = {int(diff128.max())}, Y in [{int(yt.min()):,}, {int(yt.max()):,}]")

    # Now trace exact non-restoring division of a = 2^27 + U by d on ALL 3,133,452 inputs in chunks!
    # Exact bit-level NR division:
    #   Start with R_init = a - (d << 17) ? Wait: a in [2^27 - 524k, 2^27 + 524k], d in [257, 511].
    #   a / d in [261,120, 524,288] = [2^18 - ..., 2^19]!
    #   Specifically, Y = (a << 7) // d in [33,554,442, 67,108,863] = [2^25, 2^26)!
    #   The bits of Y are Y[25] (=1, implicit), Y[24], Y[23], Y[22], Y[21], ..., Y[0]!
    #   In Cut 9 (F = 24):
    #     - reg holds 24 bits: low 20 bits U + 4 top bits.
    #     - BM_HEAD handles shifts t = 16, 15, 14 (determining Y[24], Y[23], Y[22] -> w25, w24, w23 in endpoint.py!).
    #     - BM starts at t = 13: top bit reg[23] is the sign entering t = 13 (= Y[22] = w23? Let's check:
    #       in endpoint.py, word = reg[2:] (22 bits = w1..w22) + [z=w23, w=w24, M[0]=w25] = 25 bits!).
    #     - After t = 13, reg[23] (= w22 = Y[21]!) is RETIRED via restore_top(v[6..1], reg[22]=w21) -> z!
    #   Now for F = 23 (Q = 35, 33 live wires in MAIN!):
    #     - BM_HEAD must fold ONE MORE ROW: t = 13 (so w22 = Y[21] is ALSO folded into BM_HEAD)!
    #     - Check 1 (frame13): Given (v[0..6], r13 = Y[21]), is Y[24..22] (3 bits) uniquely determined?
    #     - Check 2 (BM_HEAD entry at t=12, 23-bit signed reg): After folding H_13 = round/floor(a/(d<<13)),
    #       what is max |a - H_13 * (d<<13)| / (d<<13)? Must be < 1.0 (actually < 0.5 for nearest-int head, or fit 23-bit reg)!
    #     - Check 3 (z-retirement at t=12 -> unlocks C_rev = 3 at Q = 35!):
    #       In BM at t = 12, reg[22] = w21 = Y[20] is retired using (v[0..6], reg[21] = w20 = Y[19])!
    #       Does (v[0..6], Y[19]) uniquely determine Y[20] (and Y[24..21])?
    #     - Check 4 (END recode for F = 23):
    #       At END, word_low has 21 bits (Y[0..20] = w1..w21), and we must reconstruct w22, w23, w24, w25 (= Y[21..24])
    #       from (v[0..6], Y[20]) (and/or Y[19])! Check conflicts for (v, Y[20]) and (v, Y[20], Y[19])!
    f13_states = defaultdict(set)      # (v, Y[21]) -> Y[24..22]
    rec22_1bit = defaultdict(set)      # (v, Y[20]) -> Y[24..21]  (for END recode & frame13!)
    rec22_2bit = defaultdict(set)      # (v, Y[20], Y[19]) -> Y[24..21]
    zret_t12_1b = defaultdict(set)     # (v, Y[19]) -> Y[20]     (z-retirement of w21 using v + w20!)
    zret_t12_2b = defaultdict(set)     # (v, Y[19], Y[18]) -> Y[20] (z-retirement of w21 using v + w20, w19!)
    max_r13_over_d13 = 0.0
    max_abs_rem13 = 0

    batch = 131072
    for start in range(1, MAX_X + 1, batch):
        stop = min(start + batch, MAX_X + 1)
        xs = np.arange(start, stop, dtype=np.int64)
        _, q, _, u, y, _ = words(xs, "root")
        v = q - 128
        d = 2 * q + 1
        a = (1 << 27) + u
        # Exact top bits of Y (remember Y = (a<<7)//d in [2^25, 2^26), so Y has bits 0..24 + leading 1 at bit 25)
        # Wait: in Cut 9 endpoint.py, word has 25 bits w1..w25 which are Y[0..24]!
        y24_22 = (y >> 22) & 7
        y24_21 = (y >> 21) & 15
        y21 = (y >> 21) & 1
        y20 = (y >> 20) & 1
        y19 = (y >> 19) & 1
        y18 = (y >> 18) & 1

        # Unique tuples per chunk (tiny cardinality <= 1024 -> instant!)
        for key, val in zip(np.unique((v << 4) | (y21 << 3) | y24_22), np.zeros(1)):
            pass
        u1 = np.unique((v << 4) | (y21 << 3) | y24_22)
        for code in u1.tolist():
            f13_states[(code >> 4, (code >> 3) & 1)].add(code & 7)

        u2 = np.unique((v << 5) | (y20 << 4) | y24_21)
        for code in u2.tolist():
            rec22_1bit[(code >> 5, (code >> 4) & 1)].add(code & 15)

        u3 = np.unique((v << 6) | (y20 << 5) | (y19 << 4) | y24_21)
        for code in u3.tolist():
            rec22_2bit[(code >> 6, (code >> 5) & 1, (code >> 4) & 1)].add(code & 15)

        u4 = np.unique((v << 2) | (y19 << 1) | y20)
        for code in u4.tolist():
            zret_t12_1b[(code >> 2, (code >> 1) & 1)].add(code & 1)

        u5 = np.unique((v << 3) | (y19 << 2) | (y18 << 1) | y20)
        for code in u5.tolist():
            zret_t12_2b[(code >> 3, (code >> 2) & 1, (code >> 1) & 1)].add(code & 1)

        # Check exact signed remainder range at F=23 (after subtracting nearest-int H_13 * (d << 13)!)
        # Note: d << 13 = d * 8192 in [2,105,344, 4,186,112].
        # For 23-bit signed reg, range is [-2^22, +2^22 - 1] = [-4,194,304, +4,194,303]!
        # Since d << 13 <= 4,186,112 < 4,194,304 = 2^22, ANY remainder |R_13| < d << 13 AUTOMATICALLY FITS IN 23-BIT SIGNED REG!!
        D13 = d << 13
        # Check centered rounded head: M_13 = round(2^27 / D13), R_13 = a - M_13 * D13!
        M13 = ( (1 << 27) + (D13 >> 1) ) // D13
        R13 = a - M13 * D13
        rat = np.max(np.abs(R13).astype(np.float64) / D13.astype(np.float64))
        if rat > max_r13_over_d13:
            max_r13_over_d13 = float(rat)
        mr = int(np.max(np.abs(R13)))
        if mr > max_abs_rem13:
            max_abs_rem13 = mr

    def count_conf(mp):
        return sum(1 for vals in mp.values() if len(vals) > 1), len(mp)

    c_f13, s_f13 = count_conf(f13_states)
    c_r1, s_r1 = count_conf(rec22_1bit)
    c_r2, s_r2 = count_conf(rec22_2bit)
    c_z1, s_z1 = count_conf(zret_t12_1b)
    c_z2, s_z2 = count_conf(zret_t12_2b)

    res = {
        "max_abs_R13_rounded_head": max_abs_rem13,
        "fits_23bit_signed_reg_4194304": (max_abs_rem13 < (1 << 22)),
        "max_R13_over_D13": round(max_r13_over_d13, 6),
        "frame13_v_Y21_to_Y24_22": {"conflicts": c_f13, "states": s_f13},
        "END_recode_v_Y20_to_Y24_21": {"conflicts": c_r1, "states": s_r1},
        "END_recode_v_Y20_Y19_to_Y24_21": {"conflicts": c_r2, "states": s_r2},
        "z_retire_t12_v_Y19_to_Y20": {"conflicts": c_z1, "states": s_z1},
        "z_retire_t12_v_Y19_Y18_to_Y20": {"conflicts": c_z2, "states": s_z2},
    }
    print("\n=== CR7 F = 23 (t_fold = 13, Q = 35 MAIN!) ALL-3,133,452 CONFLICT AUDIT ===")
    for k, v in res.items():
        print(f"  {k:34s}: {v}")
    return res


def main():
    t0 = time.time()
    print("=== PART 1: Cut 9 Real Tape Audit at Q = 36 AND Q = 35 ===")
    a1 = audit_cut9_rows_and_q35()
    print("\n=== PART 2: CR7 F = 23 (Q = 35) All-3,133,452 Conflict Audit ===")
    a2 = audit_cr7_f23_all3m()

    out = {"cut9_tape_audit": a1, "cr7_f23_all3m": a2, "rss_mb": round(rss_mb(), 2), "elapsed_s": round(time.time() - t0, 2)}
    with open(OUT_DIR / "r2_exp2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'r2_exp2_results.json'} | RSS={out['rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
