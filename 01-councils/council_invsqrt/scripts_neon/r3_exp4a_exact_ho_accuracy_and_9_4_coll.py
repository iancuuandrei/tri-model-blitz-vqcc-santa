"""Round 3 Exp 4a: Find exact minimal-row Folded-Triangular HO formulas for DD6, DD5, DD4
that achieve bad=0, coll=0, wrap=0, ill=0 on ALL 3,133,452 inputs in the exact uint64 LP!
Diagnoses the exact error source of exp2b (dropped pairs vs R3 polynomial), tests:
  1) Exact folded triangular 3*M^2 (with optimal cut_lo + dropped-pair bias) + low-degree polynomial R3(T)
  2) DD6 (Q=34 RPS-1 & Q=35 no-RPS), DD5 (Q=34 no-RPS & RPS-1), DD4 (Q=34 Binary & Contender A L2 RPS-2)
  3) Exact collision check of Contender A (DD4 L2 RPS-2) as a function of L_bits (L=1..6)!
Strictly CPU-only, RAM <= 220 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(ASTRA_DIR))

from fit import solve, scatter
from r2_fuse import do_div, main_k, chunks, idx, load, N, BS, MOD, masks, nominals

def price_rot(nrot, margin, baseT=1):
    if margin <= 0:
        return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

def triangular_m2_exact(M, b_M, cut_lo):
    """Exact folded triangular M^2 retaining all pairs p + q >= cut_lo, plus exact mean compensation
    for dropped pairs (FREE constant + linear shift!).
    Returns (m2_approx_in_units_of_2^cut_lo, n_rows, row_widths, max_m2_err_in_orig_units).
    """
    S_max = 2 * b_M - 2 - cut_lo
    n_rows = max(0, (S_max + 1) // 2)
    acc = np.zeros_like(M, dtype=np.int64)
    lin_coeff = np.zeros(b_M, dtype=np.int64)
    row_widths = []
    for a in range(n_rows):
        p = b_M - 1 - a
        c_max = min(b_M - 1, S_max - a)
        row_widths.append(c_max - a)
        mp = (M >> p) & 1
        row_val = np.zeros_like(M, dtype=np.int64)
        for c in range(a + 1, c_max + 1):
            q = b_M - 1 - c
            mq = (M >> q) & 1
            sh = (p + q) - cut_lo
            lin_coeff[p] += 1 << sh
            lin_coeff[q] += 1 << sh
            row_val += (mp ^ mq) << sh
        acc -= row_val
    for p in range(b_M):
        if 2 * p >= cut_lo:
            lin_coeff[p] += 1 << (2 * p - cut_lo)
    for p in range(b_M):
        if lin_coeff[p]:
            acc += lin_coeff[p] * ((M >> p) & 1)
    # Linear M from (M + 0.5)^2 = M^2 + M + 0.25 -> M / 2^cut_lo
    if cut_lo >= 0:
        acc += (M >> cut_lo)
    else:
        acc += (M << (-cut_lo))
    # Exact dropped-tail compensation: for every dropped pair (p<q, p+q < cut_lo),
    # E[2*m_p*m_q * 2^{p+q}] = 0.5 * 2^{p+q}; even better, compute exact mean of
    # ((M+0.5)^2 - acc * 2^cut_lo) / 2^cut_lo!
    exact_val = (M.astype(np.float64) + 0.5) ** 2 / (2.0 ** cut_lo)
    diff = exact_val - acc
    comp = int(np.rint(0.5 * (diff.min() + diff.max())))
    acc += comp
    err_units = (acc - exact_val)  # in units of 2^cut_lo
    return acc, n_rows, row_widths, (float(err_units.min()), float(err_units.max()))

def r3_polynomial(T_all, M_all, b_M, shift_P, deg_mode):
    """Hardware-realizable R3(T) = 2^27 * ((1-u)^{-1/2} - 1 - 0.5u - 0.375 u^2)
    WITHOUT a 256-segment LUT!
    - 'dd6_cube4': M_top = M >> (b_M - 4) (4 bits), M_mid = (M >> (b_M - 7)) & 7 (3 bits):
        Use piecewise-linear on 16 unsigned segments (4 bits = 16 values, slope 5 bits!) OR
        exact algebraic 5/16 * u^3 using M_top^2 * M_7!
    - 'poly_exact_cube': exact R3(T) = round(2^27 * (5/16 u^3 + 35/128 u^4 + 63/256 u^5 + 231/1024 u^6))
        evaluated on top `cb` bits linearly interpolated with `db` bits, OR pure polynomial!
    """
    u_all = (T_all + 0.5) * (2.0 ** (shift_P - 25))
    R3_ideal = (1 << 27) * ((1.0 - u_all) ** (-0.5) - 1.0 - 0.5 * u_all - 0.375 * u_all * u_all)
    if deg_mode == "exact_T":
        return np.rint(R3_ideal).astype(np.int64), "exact_T"
    if deg_mode.startswith("pwl_"):
        # pwl_S_D: S unsigned magnitude bits (2^S segments x 2 signs) + D slope-delta bits!
        _, s_str, d_str = deg_mode.split("_")
        S, D = int(s_str), int(d_str)
        sgn = (T_all < 0).astype(np.int64)
        sh_s = b_M - S
        sh_d = b_M - S - D
        assert sh_d >= 0
        seg = M_all >> sh_s
        delta_i = (M_all >> sh_d) & ((1 << D) - 1)
        # Signed midpoint u_seg and signed delta_u
        M_mid = (seg << sh_s) + (1 << (sh_s - 1))
        T_mid = np.where(sgn == 1, ~M_mid, M_mid)
        u_mid = (T_mid + 0.5) * (2.0 ** (shift_P - 25))
        # Signed offset from midpoint
        du_int = (delta_i - (1 << (D - 1)) + 0.5) * (1 << sh_d)
        du = np.where(sgn == 1, -du_int, du_int) * (2.0 ** (shift_P - 25))
        f0 = (1 << 27) * ((1.0 - u_mid) ** (-0.5) - 1.0 - 0.5 * u_mid - 0.375 * u_mid * u_mid)
        fp = (1 << 27) * (0.5 * (1.0 - u_mid) ** (-1.5) - 0.5 - 0.75 * u_mid)
        R3 = np.rint(f0 + fp * du).astype(np.int64)
        err = R3 - R3_ideal
        return R3, f"pwl_{S}s_{D}d(err=[{err.min():.2f},{err.max():.2f}])"
    if deg_mode.startswith("lut_"):
        # lut_B: top B magnitude bits + sign = 2^{B+1} constant values (NO multiplier!)
        B = int(deg_mode.split("_")[1])
        sh_b = b_M - B
        sgn = (T_all < 0).astype(np.int64)
        M_mid = ((M_all >> sh_b) << sh_b) + (1 << (sh_b - 1))
        T_mid = np.where(sgn == 1, ~M_mid, M_mid)
        u_mid = (T_mid + 0.5) * (2.0 ** (shift_P - 25))
        R3 = np.rint((1 << 27) * ((1.0 - u_mid) ** (-0.5) - 1.0 - 0.5 * u_mid - 0.375 * u_mid * u_mid)).astype(np.int64)
        err = R3 - R3_ideal
        return R3, f"lut_{B}b(err=[{err.min():.2f},{err.max():.2f}])"
    raise ValueError(deg_mode)

def run_case(tag, L_bits, g_guard, r3_mode, ps=0, amp=0, R=32, sh_override=None, rule='r', bias=0, is_L2=False):
    m = int(tag[1])
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    b_M = b_T - 1
    T_all = np.arange(-(1 << (b_T - 1)), 1 << (b_T - 1), dtype=np.int64)
    M_all = np.where(T_all < 0, ~T_all, T_all)
    u_all = (T_all + 0.5) * (2.0 ** (shift_P - 25))
    ideal_C = (1 << 27) * ((1.0 - u_all) ** (-0.5) - 1.0 - 0.5 * u_all)

    shift_M2 = 28 - 2 * L_bits  # C_quad = 3 * (M+0.5)^2 / 2^{shift_M2}
    cut_lo = shift_M2 - g_guard
    acc_m2, n_rows, row_widths, m2_err = triangular_m2_exact(M_all, b_M, cut_lo)
    # 3 * acc_m2 >> g_guard
    if g_guard > 0:
        C_quad = (3 * acc_m2 + (1 << (g_guard - 1))) >> g_guard
    else:
        C_quad = (3 * acc_m2) << (-g_guard)
    R3, r3_info = r3_polynomial(T_all, M_all, b_M, shift_P, r3_mode)
    C_raw = C_quad + R3
    # Parity-Collision Theorem: force C_tab mod 2 == T & 1!
    C_tab = ((C_raw - (T_all & 1) + 1) & ~1) + (T_all & 1)
    # Check total error vs TRUE per-P ideal on T_all AND actual P!
    err_T = C_tab - ideal_C

    inp = load(tag)
    truths = load('truth')
    p_all = inp['p'].astype(np.int64)
    pg = np.arange(int(p_all.min()), int(p_all.max()) + 1, dtype=np.int64)
    ug = 2 * pg + C_tab[(pg >> shift_P) + (1 << (b_T - 1))]
    u_coll = len(ug) - len(np.unique(ug))
    m_coll = 0
    if is_L2:
        for r_fix in range(4):
            mg = (((((1 << 27) + ug) * 18 - 8 * r_fix + 16) // 32) << 2) + r_fix
            m_coll += len(mg) - len(np.unique(mg))
    del pg, ug

    u_all_x = 2 * p_all + C_tab[(p_all >> shift_P) + (1 << (b_T - 1))]
    # Compare against exact per-P ideal!
    u_ideal_x = inp['u'].astype(np.int64)
    diff_x = u_all_x - u_ideal_x
    diff_range = [int(diff_x.min()), int(diff_x.max())]
    # Center bias automatically if needed
    u_lim = 1 << (26 - m)
    u_over = int(np.sum((u_all_x + bias >= u_lim) | (u_all_x + bias < -u_lim)))

    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    cts = Counter()
    keys = []
    if is_L2:
        L = 2; R = 31; sh = 3; K = 9 << 25; s_head = 19
        angles = nominals(L, R)
    else:
        sh = sh_override if sh_override is not None else (m - amp)
        y_unit_shift = 28 + m - amp - sh
        drop_bits = (61 - y_unit_shift) - R
        base_exp = 61 - R
        angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
        K = 1 << (27 + amp)
        s_head = 26 - 2 * m + amp

    for x in chunks():
        I = idx(x); z = inp[I]; k = main_k(x, tag); d = z['d'].astype(np.int64)
        u = u_all_x[I] + bias
        if is_L2:
            r = (k >> 1) & 3
            M = (((((1 << 27) + u) * 18 - 8 * r + 16) // 32) << 2) + r
            y, _ = do_div(M, m, d, sh, 0, rule, True, cts)
            cm, lift, qt = masks(((y << k) + 1) >> 1, 0, 2, 31, np.zeros_like(x))
            err[I] = scatter(cm, angles) + (lift << 61) - truths[I, 0]
        else:
            if ps == 0:
                M = ((1 << 27) + u) << amp
            elif ps == 1 and amp == 1:
                r0 = (k >> 2) & 1
                M = (1 << 28) + (u << 1) + r0
            elif ps == 1 and amp == 0:
                r0 = (k >> 2) & 1
                M = (((1 << 27) + u - r0 + 1) & ~1) + r0
            else:
                raise ValueError((ps, amp))
            y, _ = do_div(M, m, d, sh, 0, rule, True, cts)
            W = y << k
            cm = (W >> drop_bits) & ((1 << R) - 1)
            lift = (W >> (drop_bits + R)) & 7
            err[I] = ((cm << base_exp) + (lift << 61) - truths[I, 0]).astype(np.int64)
        mask[I] = cm
        cts['lift_odd'] += int((lift & 1).sum())
        if x[0] == 1:
            kk = ((k // 8) << (3 - ps)) + (k & ((1 << (3 - ps)) - 1)) if ps else k
            for i in range(255): keys.append((int(d[i]), int(M[i]), int(kk[i])))
        D = d << s_head; H = (K + (D >> 1)) // D
        cts['illegal'] += int(np.sum(np.abs(M - H * D) >= D))

    cts['small_alias'] = len(keys) - len(set(keys))
    del p_all, u_all_x, u_ideal_x, diff_x, inp
    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    return dict(
        tag=tag, m=m, L_bits=L_bits, g_guard=g_guard, r3_info=r3_info,
        n_tri_rows=n_rows, row_widths=row_widths, sumW=int(sum(row_widths)),
        carry_max=int((C_tab.max() + (1 << L_bits) - 1) >> L_bits),
        err_T=[round(float(err_T.min()), 2), round(float(err_T.max()), 2)],
        diff_x=diff_range, u_coll=int(u_coll), m_coll=int(m_coll), u_over=u_over,
        ps=ps, amp=amp, R=R, sh=sh, s_head=s_head, F_head=s_head + m + 3,
        bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
        C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
        alias=int(cts['small_alias']),
    )

def main():
    t0 = time.time()
    cases = [
        # 1) DD6: Test g_guard=2,3,4 and lut_7 / pwl_3_3 / pwl_4_2!
        ("d6_L8_g3_pwl33_p1a1_R32", dict(tag="d6", L_bits=8, g_guard=3, r3_mode="pwl_3_3", ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_g3_pwl33_p1a1_R33", dict(tag="d6", L_bits=8, g_guard=3, r3_mode="pwl_3_3", ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_g3_lut7_p1a1_R32",  dict(tag="d6", L_bits=8, g_guard=3, r3_mode="lut_7",   ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_g2_pwl33_p1a1_R32", dict(tag="d6", L_bits=8, g_guard=2, r3_mode="pwl_3_3", ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_g3_pwl33_p1a1_R32", dict(tag="d6", L_bits=7, g_guard=3, r3_mode="pwl_3_3", ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_g3_pwl33_p0a0_R32", dict(tag="d6", L_bits=7, g_guard=3, r3_mode="pwl_3_3", ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),
        ("d6_L8_g3_pwl33_p0a0_R32", dict(tag="d6", L_bits=8, g_guard=3, r3_mode="pwl_3_3", ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),
        # 2) DD5: L=7 (15b T) and L=6 (16b T) with pwl_4_4 (16 segs!) and g_guard=3!
        ("d5_L7_g3_pwl44_p0a0_R32", dict(tag="d5", L_bits=7, g_guard=3, r3_mode="pwl_4_4", ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        ("d5_L7_g3_pwl44_p0a0_R33", dict(tag="d5", L_bits=7, g_guard=3, r3_mode="pwl_4_4", ps=0, amp=0, R=33, sh_override=5, rule='r', bias=-1)),
        ("d5_L7_g3_pwl44_p1a1_R32", dict(tag="d5", L_bits=7, g_guard=3, r3_mode="pwl_4_4", ps=1, amp=1, R=32, sh_override=4, rule='r', bias=-1)),
        ("d5_L6_g3_pwl44_p0a0_R32", dict(tag="d5", L_bits=6, g_guard=3, r3_mode="pwl_4_4", ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        ("d5_L7_g2_pwl44_p0a0_R32", dict(tag="d5", L_bits=7, g_guard=2, r3_mode="pwl_4_4", ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        # 3) DD4 Binary: L=6 and L=5 with pwl_5_5 (32 segs!) and g_guard=3!
        ("d4_L6_g3_pwl55_p0a0_R32", dict(tag="d4", L_bits=6, g_guard=3, r3_mode="pwl_5_5", ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
        ("d4_L6_g3_pwl55_p1a1_R32", dict(tag="d4", L_bits=6, g_guard=3, r3_mode="pwl_5_5", ps=1, amp=1, R=32, sh_override=3, rule='r', bias=0)),
        ("d4_L5_g3_pwl55_p0a0_R32", dict(tag="d4", L_bits=5, g_guard=3, r3_mode="pwl_5_5", ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
        # 4) Contender A (DD4 L2 RPS-2): test collision threshold L=2, 3, 4, 5!
        ("d4_L2p2_L5_g3_pwl55",     dict(tag="d4", L_bits=5, g_guard=3, r3_mode="pwl_5_5", ps=2, amp=1, is_L2=True)),
        ("d4_L2p2_L3_g3_pwl55",     dict(tag="d4", L_bits=3, g_guard=3, r3_mode="pwl_5_5", ps=2, amp=1, is_L2=True)),
        ("d4_L2p2_L2_g3_pwl55",     dict(tag="d4", L_bits=2, g_guard=3, r3_mode="pwl_5_5", ps=2, amp=1, is_L2=True)),
    ]
    out = {}
    for name, kw in cases:
        tc = time.time()
        st = run_case(**kw)
        st['secs'] = round(time.time() - tc, 1)
        out[name] = st
        print(f"{name:24s} | rows={st['n_tri_rows']} sumW={st['sumW']:2d} cmax={st['carry_max']:4d} "
              f"dx={str(st['diff_x']):10s} coll={st['u_coll']}/{st['m_coll']:6d} | "
              f"bad={st['bad']:4d} margin={st['margin']:11d} C_rot={str(round(st['C_rot'],2)) if st['C_rot'] else 'FAIL':>6s} | "
              f"w={st['wrap']} il={st['ill']} {st['secs']}s", flush=True)
    p = OUT_DIR / "r3_exp4a_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.1f}s peak={psutil.Process().memory_info().peak_wset/1e6:.1f}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
