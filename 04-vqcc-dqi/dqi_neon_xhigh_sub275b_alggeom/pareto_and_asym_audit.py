"""Exact Stage-by-Stage Cost, Return-Asymmetry (+20,342 T), Q-Pareto (Q=865..915),
and Clopper-Pearson Failure-Rate Audit for Google Quantum VQCC Task 2 (DQI [4095, 4025, 71]).

Reconciles exact #40 baseline (327,673 T at Q=889), Lavrentev V23 SOTA (304.332B at Q=900),
M28 ledger (313,517 T at Q=900), and quantifies EVERY single route toward < 295B / < 285B / < 275B!
"""
import json, math
from pathlib import Path


def cp_eps_plus(k, n=102400, log2_delta=-128.0):
    log_d = log2_delta * math.log(2.0)
    if k == 0:
        return -math.expm1(log_d / n)
    import numpy as np
    j = np.arange(k + 1, dtype=np.float64)
    log_comb = np.r_[0.0, np.cumsum(np.log(n - j[1:] + 1.0) - np.log(j[1:]))]
    def log_tail(p):
        terms = log_comb + j * math.log(p) + (n - j) * math.log1p(-p)
        m = float(terms.max())
        return m + math.log(float(np.exp(terms - m).sum()))
    lo = k / n if log_tail(k / n) >= log_d else 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi: break
        if log_tail(mid) > log_d: lo = mid
        else: hi = mid
    return hi


def R_eps(eps):
    return math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps))


def score_B(Q, T, k=0):
    return R_eps(cp_eps_plus(k)) * (Q ** 2) * T / 1e9


def main():
    R0 = R_eps(cp_eps_plus(0))
    R1 = R_eps(cp_eps_plus(1))
    R2 = R_eps(cp_eps_plus(2))
    print(f"=== 1. OFFICIAL VERIFIER SCORING CONSTANTS (N=102,400, delta=2^-128) ===")
    print(f"  k=0: eps_+={cp_eps_plus(0):.6e}, R(eps_+)={R0:.6f}")
    print(f"  k=1: eps_+={cp_eps_plus(1):.6e}, R(eps_+)={R1:.6f} (+{(R1/R0-1)*100:.3f}%)")
    print(f"  k=2: eps_+={cp_eps_plus(2):.6e}, R(eps_+)={R2:.6f} (+{(R2/R0-1)*100:.3f}%)")
    # Expected R for p_fail = 33 * 2^-24 (our proved exact failure rate!)
    lam = 102400 * 33 / (1 << 24)
    p0 = math.exp(-lam)
    p1 = lam * p0
    p2 = (lam ** 2 / 2) * p0
    p3 = max(0.0, 1.0 - p0 - p1 - p2)
    R3 = R_eps(cp_eps_plus(3))
    ER = p0 * R0 + p1 * R1 + p2 * R2 + p3 * R3
    tax_pct = (ER / R0 - 1.0) * 100
    tax_T = (ER / R0 - 1.0) * 327673
    print(f"  Exact #40 failure model: 33 sites x 2^-24 = {33/(1<<24):.6e} -> E[K/102.4k] = {lam:.4f}")
    print(f"  P(K=0)={p0:.3f}, P(K=1)={p1:.3f}, P(K=2)={p2:.4f} -> E[R]/R0 = {ER/R0:.6f} (+{tax_pct:.3f}% = +{tax_T:.0f} T equiv!)")
    print(f"  Compare guarding all 33 sites with 2-T norm detector + 48-T cswap (~52 T/site): +{33*52:,d} T (+1 Q = +737 T) = +{33*52+737:,d} T >> +{tax_T:.0f} T!")

    print(f"\n=== 2. #40 STAGE & RETURN-ASYMMETRY AUDIT (Q=889, T_static=327,673, Score_0={score_B(889, 327673):.3f}B) ===")
    stages = [
        ("S1 Extract",  55604, 60746, "carry2_rebuild (+198), extract_return 16x stream220/quotient (+4,944)"),
        ("S1 Terminal",  6347,  7747, "SeqEnd.reverse dependent/multi_qphase/ripple (+1,400)"),
        ("S2 Synthesis",27720, 36135, "33x npclose emit_closing (33*339=11,187) minus 66*42 (-2,772) = +8,415"),
        ("S3 Converter",41979, 47364, "final_cells reverse_pair (+4,224) + fwalk return L-divs/stream220 (+1,161)"),
        ("S4 Chien",    44031,     0, "Locked at ~44k by 11-AND NOR bound + Plotkin-Symplectic wall"),
    ]
    tot_fwd = sum(s[1] for s in stages)
    tot_ret = sum(s[2] for s in stages)
    tot_asym = sum(s[2] - s[1] for s in stages if s[2] > 0)
    for name, f, r, note in stages:
        diff = (r - f) if r else 0
        print(f"  {name:14s}: fwd={f:6,d}  ret={r:6,d}  total={f+r:7,d}  asym={diff:+6,d} | {note}")
    print(f"  TOTAL:          fwd={tot_fwd:6,d}  ret={tot_ret:6,d}  total={tot_fwd+tot_ret:7,d}  asym={tot_asym:+6,d}")

    print(f"\n=== 3. EXACT Q-PARETO & SUB-285B / SUB-275B REQUIREMENTS (ZERO-ERROR SCORE) ===")
    targets = [
        ("Public SOTA (Lavrentev V23)", 304.332),
        ("Sub-295B Milestone",          295.000),
        ("Sub-285B Target",             285.000),
        ("Sub-275B Stretch (89x+)",     275.000),
    ]
    for q in (889, 900, 912):
        eq_T_for_307 = 327673 * (889 / q) ** 2
        q_pen = 327673 - eq_T_for_307
        print(f"  At Q = {q} (Q^2 penalty vs 889 = {q_pen:+,.0f} T equiv):")
        for tname, tB in targets:
            req_T = tB * 1e9 / (R0 * q * q)
            delta = req_T - 327673
            print(f"    {tname:28s} ({tB:7.3f}B): requires T <= {req_T:7,.0f} (delta vs #40 = {delta:+8,.0f} T)")

    print(f"\n=== 4. EXACT ITEMIZED Q = 900 (+11 Q) GAIN BUDGET FOR #40 ARCHITECTURE ===")
    # At Q = 900 (+11 Q above 889, breakeven = -8,160 T):
    # What does +11 Q unlock on #40?
    q900_items = [
        ("hoist7 (P0..PA3, 6 pts, Q=900) + PA slots 3..5",    -1244, "Verified bit-exact in s1_hoist7_hoist9_exact.py"),
        ("134 narrow inv12 (64 -> 57 wide fresh57)",           -938, "134 calls x 7 T (106 narrow_deferred + 28 lift64)"),
        ("33 S2 npclose (wide inv12+phase 84 vs 114)",         -990, "33 synthesis_return slots x 30 T"),
        ("32 stream220 wide (no _selected_parity_ccz overhead)",-640, "~20 T x 32 sites"),
        ("14 phase77 inv6 (20 -> 17 via reduced17)",            -42, "14 calls x 3 T"),
        ("If inv6 = 15 ANDs discovered (185+ sites)",         -1050, "Conditional on cracking inv6 <= 15 (still open!)"),
        ("If M28-class S3 (-6,554 T) + S1 v74 (-4,596 T)",   -11150, "Measured gap between #40 and M28 ledger"),
    ]
    base_q900 = sum(x[1] for x in q900_items[:5])
    print(f"  Verified #40-native Q=900 unlocks (items 1..5): {base_q900:+,d} T (vs -8,160 T Q^2 breakeven -> net WORSE at Q=900 without S3/S1 rewrite!)")
    print(f"  With M28-class S1+S3 gap (-11,150 T) at Q=889:  T = {327673-11150:,d} => {score_B(889, 327673-11150):.3f}B (BEATS 304.332B by -6.3B!!)")
    print(f"  With M28-class S1+S3 gap (-11,150 T) at Q=900:  T = {327673-11150-3854:,d} => {score_B(900, 327673-11150-3854):.3f}B")

    # Sensitivity table: what breakthroughs are MATHEMATICALLY REQUIRED to reach < 285B / < 275B at Q=889!
    print(f"\n=== 5. MATHEMATICAL SENSITIVITY TABLE: WHAT IT TAKES TO REACH < 285B AND < 275B AT Q=889 ===")
    # Number of equivalent calls in #40:
    #   mul12 (42): ~3,500 calls total (147k T! S2=1254, S3 xform+border+centre=~700, S1 PA+PB+hoist=~500, norms+halves=~1000)
    #   Wronskian (62): 792 calls equiv (360 aligned x 2 + 26 jb186 x 3 = 798 calls! 49.5k T!)
    #   mul24 (99): ~650 calls (64.4k T!)
    #   inv6 (20): ~200 calls (4.0k T!)
    sens = [
        ("mul12: 42 -> 38 (-4 ANDs, requires non-GF(4) GF(2) breakthrough!)",  -14000),
        ("Wronskian (xy,xy^2): 62 -> 54 (-8 ANDs, 798 calls!)",                -6384),
        ("mul24: 99 -> 92 (-7 ANDs, 650 calls!)",                              -4550),
        ("inv6: 20 -> 15 in <=12 wires (-5 ANDs, 200 calls)",                  -1000),
        ("S3 Converter: eliminate reverse_pair asym + split/half-deg (-10k T)",-10000),
        ("S1 Extract: hoist6/7 + PA/PB hoisting + S1 return (-4k T)",          -4000),
    ]
    cum = 0
    for desc, dT in sens:
        cum += dT
        print(f"  {desc:68s}: {dT:+7,d} T  (cum={cum:+8,d} T -> {score_B(889, 327673+cum):.2f}B)")

    res = dict(
        baseline_40=dict(Q=889, T_static=327673, score_0_B=round(score_B(889, 327673, 0), 3),
                         score_5salt_B=308.223, exact_fail_sites=33, exact_fail_rate=33/(1<<24),
                         expected_clopper_pearson_tax_T=round(tax_T, 1)),
        public_sota_v23=dict(Q=900, score_B=304.332, equiv_T_at_889=round(304.332e9/(R0*889*889))),
        empirical_2M_census=dict(shots=2000000, s1_fails=5, s3_fails=2, total_fails=7, rate=7/2000000,
                                 sites={"S1_node3_inv2_low": 2, "S1_node8_inv2_low": 3, "S3_lvl0_C_zero": 1, "S3_lvl2_C_zero": 1},
                                 s3_leadA_zero=0, s3_leaf_B0_zero=0, s3_final_cells_zero=0),
        hoist_verified=dict(
            hoist5_base=dict(k=4, pts=4, degH=3, degC=2, net_gain_dir=1567, Q=888),
            hoist6_PB2=dict(k=5, pts=6, degH=5, degC=4, net_gain_dir=1913, delta_vs_40_2dir=-692, with_PA_bonus=-1028, Q_needed=900),
            hoist7_PA3=dict(k=6, pts=6, degH=5, degC=4, net_gain_dir=1770, delta_vs_40_2dir=-406, with_PA_bonus=-1244, Q_needed=900),
            hoist8_PB3=dict(k=7, pts=8, degH=7, degC=6, net_gain_dir=1735, delta_vs_40_2dir=-336, Q_needed=912),
        ),
        return_asymmetry_total_T=tot_asym,
        stages={s[0]: dict(fwd=s[1], ret=s[2], total=s[1]+s[2], asym=(s[2]-s[1] if s[2] else 0)) for s in stages},
    )
    Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom\pareto_audit.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
