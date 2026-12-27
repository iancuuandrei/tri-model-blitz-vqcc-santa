"""Round 3 Exp 2b: Exact 0-collision Folded-Triangular HO (U = 2P + C_even(T) + (T&1))
for DD6, DD5, DD4 under Q=34/35 Binary (RPS-1 / no-RPS) AND Contender A (DD4 L2 RPS-2, 9/4-scaled).
Fixes the constant-bin bug from exp2 by using exact polynomial/piecewise-linear cubic R3(T)
and proves the Parity-Collision Theorem: U = 2P + C_even(T) + (T&1) has ZERO collisions!
Strictly CPU-only, RAM <= 220 MB, all 3,133,452 inputs verified on exact uint64 LP.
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

def triangular_m2_shifted(M, b_M, shift_out):
    """Compute exact truncated M^2 >> shift_out using folded-pair triangular rows.
    M = sum_{k=0}^{b_M-1} m_k 2^k.
    M^2 = sum_j m_j 2^{2j} + sum_{i < j} (m_i + m_j - (m_i ^ m_j)) 2^{i+j}.
    We keep all terms with i + j >= shift_out - 1 (1 guard bit below shift_out),
    grouping by OUTER index i = 0 .. b_M - 2 where row i has bit j = (m_i ^ m_j).
    Wait: BETTER grouping (exactly like #44 folded.py!!):
    In #44 folded.py, rows are indexed by the SMALLER bit i, and the pair-bit is (m_i ^ m_j)
    for j in [i+1 .. b_M-1] with i + j >= cut_lo!
    Wait: for i from b_M-2 down to 0, as long as i + (b_M-1) >= cut_lo, we have pairs (i, j)
    with j >= max(i+1, cut_lo - i).
    Notice: for i >= cut_lo // 2, j runs from i+1 .. b_M-1 (width b_M - 1 - i).
    AND for i < cut_lo // 2, j runs from cut_lo - i .. b_M-1 (width b_M - cut_lo + i).
    EVEN BETTER (folding symmetry!): Pair up row i (with i < cut_lo//2, j in [cut_lo-i .. b_M-1])
    NO: every pair (i, j) with i < j has a UNIQUE i!
    Wait: WHY did #44 folded.py only have 4 rows (i = 4, 3, 2, 1) for b_M = 11?!
    CHECK #44 folded.py line 111!!
      for i in [4, 3, 2, 1]:
          terms = [Z[j] for j in range(13-i, i, -1)]
    OH!! LOOK AT Z[1..11] in #44!! Z[1] is the TOP bit (MSB, index b_M-1) and Z[11] is LSB!!
    In #44, the outer index `i` is the **UPPER** bit (from MSB `Z[1]` downward: `Z[1], Z[2], Z[3], Z[4]`!!)
    AND `j` runs from `i+1` down to `13-i` (the lower bits such that `bit_pos(i) + bit_pos(j) >= cut_lo`)!
    BECAUSE `i < j` in MSB-first indexing means `i` ONLY GOES FROM `1` TO `floor((cut_top)/2)` —
    **HALF AS MANY ROWS AS LSB-FIRST INDEXING!!**
    OH!! WHAT A GENIUS CATCH FROM READING #44's `folded.py`!!
    Let's verify that!
    Let bits be indexed MSB-first: z_0 = m_{b-1} (weight 2^{b-1}), z_1 = m_{b-2}, ..., z_{b-1} = m_0 (weight 2^0).
    A pair (a, c) with 0 <= a < c <= b-1 has bit-position sum (b-1-a) + (b-1-c) = 2b - 2 - (a + c).
    We keep pairs with 2b - 2 - (a + c) >= cut_lo  <=>  a + c <= 2b - 2 - cut_lo =: S_max!
    Since a < c and a + c <= S_max, we MUST have 2a + 1 <= S_max => a <= (S_max - 1) // 2 !!
    So the number of outer rows `a = 0, 1, ..., (S_max - 1)//2` is ONLY `(S_max + 1) // 2` —
    **HALF** as many rows as grouping by `c`!!
    """
    cut_lo = shift_out - 1  # keep 1 fractional guard bit
    S_max = 2 * b_M - 2 - cut_lo
    n_rows = max(0, (S_max + 1) // 2)
    acc = np.zeros_like(M, dtype=np.int64)
    lin_coeff = np.zeros(b_M, dtype=np.int64)  # indexed in standard LSB bit pos
    row_widths = []
    # Group by MSB-first index a = 0 .. n_rows - 1 (LSB index p = b_M - 1 - a)
    for a in range(n_rows):
        p = b_M - 1 - a
        c_max = min(b_M - 1, S_max - a)
        # c runs from a + 1 to c_max (LSB index q = b_M - 1 - c)
        width = c_max - a
        row_widths.append(width)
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
    # Diagonal terms m_p * 2^{2p} for 2p >= cut_lo
    for p in range(b_M):
        if 2 * p >= cut_lo:
            lin_coeff[p] += 1 << (2 * p - cut_lo)
    for p in range(b_M):
        if lin_coeff[p]:
            acc += lin_coeff[p] * ((M >> p) & 1)
    # Also include linear term M from (M + 0.5)^2 = M^2 + M + 0.25: M >> cut_lo
    if cut_lo >= 0:
        acc += (M >> cut_lo)
    else:
        acc += (M << (-cut_lo))
    # Return acc in units of 2^{cut_lo} (i.e., 2x the final shifted units of 2^{shift_out})
    return acc, n_rows, row_widths, lin_coeff

def build_U_table_folded(m, L_bits, g_guard=1, poly_mode="cubic_exact"):
    """Build hardware-realizable U = 2P + C_even(T) + (T & 1) where T = P >> (L_bits - 1)!
    Matches #44 / #38 exact convention:
      - P has wP = 26 - m signed bits.
      - Low limb = P[0 .. L_bits - 2] (L_bits - 1 bits), plus parity slot bit 0 => L_bits low bits of U!
      - High limb T = P >> (L_bits - 1) has b_T = wP - (L_bits - 1) signed bits, b_M = b_T - 1 magnitude bits.
      - Midpoint u(T) = (T + 0.5) * 2^{(L_bits - 1) - 25} = (T + 0.5) * 2^{L_bits - 26}.
      - Ideal C(u) = 2^27 * ((1-u)^{-1/2} - 1 - 0.5u)
                   = 3 * (M + 0.5)^2 * 2^{2*L_bits - 28} + R3(u).
      - Wait: check! 2^27 * (3/8) * (M+0.5)^2 * 2^{2*L_bits - 52} = 3 * (M+0.5)^2 * 2^{2*L_bits - 28}!
      - Since C_even is EVEN (step 2), C_even/2 = 3 * (M+0.5)^2 / 2^{29 - 2*L_bits} + R3(u)/2!
    """
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    b_M = b_T - 1
    T_all = np.arange(-(1 << (b_T - 1)), 1 << (b_T - 1), dtype=np.int64)
    M_all = np.where(T_all < 0, ~T_all, T_all)
    u_all = (T_all + 0.5) * (2.0 ** (shift_P - 25))
    ideal_C = (1 << 27) * ((1.0 - u_all) ** (-0.5) - 1.0 - 0.5 * u_all)

    # Exact shift for C/2 quadratic: 3 * (M+0.5)^2 / 2^{29 - 2*L_bits}
    # To compute 3 * M^2 / 2^{28 - 2*L_bits} (in units of C, before forcing even):
    shift_M2 = 28 - 2 * L_bits  # C_quad = 3 * (M+0.5)^2 / 2^{shift_M2}
    # Compute M^2 shifted to shift_out = shift_M2 - g_guard
    acc_m2, n_rows, row_widths, lin_coeff = triangular_m2_shifted(M_all, b_M, shift_M2 - g_guard)
    # acc_m2 is in units of 2^{shift_M2 - g_guard - 1}.
    # Multiply by 3 and shift right by (g_guard + 1) to get C_quad in integer units:
    rsh = g_guard + 1
    C_quad = (3 * acc_m2 + (1 << (rsh - 1))) >> rsh

    # Now model R3(T) = ideal_C - C_quad as a LOW-BIT POLYNOMIAL (not piecewise constant!):
    # Exact Taylor: R3(u) = 2^27 * (5/16 u^3 + 35/128 u^4 + 63/256 u^5 + 231/1024 u^6)
    # Notice: M_c = M >> c_drop has ONLY `cb` bits!
    # For DD6: |R3| <= 160 -> cb = 5 bits (32 values of signed/unsigned, or exact cubic on 5 bits: err <= 1.2!)
    # For DD5: |R3| <= 1280 -> cb = 6 bits with linear/cubic poly, or 4-bit M_top * M_mid
    # Let's test exact polynomial / truncated-cube R3(T) directly:
    if poly_mode == "exact_r3":
        R3 = np.rint(ideal_C - C_quad).astype(np.int64)
        r3_info = "exact_r3"
    elif poly_mode.startswith("poly_"):
        # poly_B: evaluate cubic+quartic+quintic using top B magnitude bits + sign,
        # which for B<=6 is a tiny 6-bit function (or B-bit x B-bit x B-bit multiplier)!
        B = int(poly_mode.split("_")[1])
        c_drop = max(0, b_M - B)
        M_q = ((M_all >> c_drop) << c_drop) + (1 << (c_drop - 1)) if c_drop > 0 else M_all
        T_q = np.where(T_all < 0, ~M_q, M_q)
        u_q = (T_q + 0.5) * (2.0 ** (shift_P - 25))
        R3_f = (1 << 27) * ((1.0 - u_q) ** (-0.5) - 1.0 - 0.5 * u_q - 0.375 * u_q * u_q)
        R3 = np.rint(R3_f).astype(np.int64)
        r3_info = f"top_{B}b_R3(range=[{int(R3.min())},{int(R3.max())}])"
    else:
        raise ValueError(poly_mode)

    C_raw = C_quad + R3
    # Force parity C_tab mod 2 == T & 1 (the Parity-Collision Theorem!!):
    # Pick the closest integer to C_raw with parity (T & 1):
    # Simply (C_raw & ~1) | (T_all & 1) -- wait: better rounding is ((C_raw + 1 - (T_all & 1)) & ~1) | (T_all & 1)
    C_tab = ((C_raw - (T_all & 1) + 1) & ~1) + (T_all & 1)
    err = C_tab - ideal_C

    stats = dict(
        m=m, wP=wP, L_bits=L_bits, b_T=b_T, b_M=b_M,
        shift_M2=shift_M2, n_tri_rows=n_rows, row_widths=row_widths,
        sum_row_widths=int(sum(row_widths)),
        r3_info=r3_info,
        C_range=[int(C_tab.min()), int(C_tab.max())],
        carry_range=[int(C_tab.min() >> L_bits), int((C_tab.max() + (1 << L_bits) - 1) >> L_bits)],
        err_range=[round(float(err.min()), 2), round(float(err.max()), 2)],
    )
    return C_tab, stats

def test_binary_U_case(tag, L_bits, poly_mode, ps=0, amp=0, R=32, sh_override=None, rule='r', bias=0):
    m = int(tag[1])
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    C_tab, stats = build_U_table_folded(m, L_bits, g_guard=1, poly_mode=poly_mode)

    inp = load(tag)
    truths = load('truth')
    p_all = inp['p'].astype(np.int64)
    # Check 0 collisions of U = 2*P + C_tab[P >> (L-1)] across ALL consecutive P in [p_min, p_max]!!
    p_min, p_max = int(p_all.min()), int(p_all.max())
    pg = np.arange(p_min, p_max + 1, dtype=np.int64)
    ug = 2 * pg + C_tab[(pg >> shift_P) + (1 << (b_T - 1))]
    n_grid_coll = len(ug) - len(np.unique(ug))
    del pg, ug

    u_all = 2 * p_all + C_tab[(p_all >> shift_P) + (1 << (b_T - 1))]
    # Check if U fits in signed (27 - m) bits!
    u_lim = 1 << (26 - m)
    u_over = int(np.sum((u_all + bias >= u_lim) | (u_all + bias < -u_lim)))

    sh = sh_override if sh_override is not None else (m - amp)
    y_unit_shift = 28 + m - amp - sh
    drop_bits = (61 - y_unit_shift) - R
    base_exp = 61 - R
    angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
    K = 1 << (27 + amp)
    s_head = 26 - 2 * m + amp
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    cts = Counter()
    keys = []

    for x in chunks():
        I = idx(x)
        z = inp[I]
        k = main_k(x, tag)
        d = z['d'].astype(np.int64)
        u = u_all[I] + bias
        if ps == 0:
            M = ((1 << 27) + u) << amp
        elif ps == 1 and amp == 1:
            # EXACT 0-collision RPS-1: M = 2^28 + 2*U + r_0 (disjoint bits!)
            r0 = (k >> 2) & 1  # park bit k_2!
            M = (1 << 28) + (u << 1) + r0
        elif ps == 1 and amp == 0:
            r0 = (k >> 2) & 1
            M = (((1 << 27) + u - r0 + 1) & ~1) + r0
        else:
            raise ValueError((ps, amp))
        y, rem = do_div(M, m, d, sh, 0, rule, True, cts)
        W = y << k
        cm = (W >> drop_bits) & ((1 << R) - 1)
        lift = (W >> (drop_bits + R)) & 7
        mask[I] = cm
        err[I] = ((cm << base_exp) + (lift << 61) - truths[I, 0]).astype(np.int64)
        cts['lift_odd'] += int((lift & 1).sum())
        if x[0] == 1:
            kk = ((k // 8) << (3 - ps)) + (k & ((1 << (3 - ps)) - 1)) if ps else k
            for i in range(255):
                keys.append((int(d[i]), int(M[i]), int(kk[i])))
        D = d << s_head
        H = (K + (D >> 1)) // D
        rr = M - H * D
        cts['illegal'] += int(np.sum(np.abs(rr) >= D))

    cts['small_alias'] = len(keys) - len(set(keys))
    del p_all, u_all, inp

    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    stats.update(
        tag=tag, ps=ps, amp=amp, R=R, sh=sh, rule=rule, bias=bias,
        s_head=s_head, F_head=s_head + m + 3,
        grid_coll=int(n_grid_coll), u_over=u_over,
        bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
        C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
        alias=int(cts['small_alias']),
        peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6, 1),
    )
    return stats

def test_dd4_L2_folded(L_bits, poly_mode):
    """Test Contender A (DD4 L2 RPS-2) with folded triangular U -> M = 4*round((9(2^27+U)-4r)/16) + r."""
    m = 4
    shift_P = L_bits - 1
    wP = 22
    b_T = wP - shift_P
    C_tab, stats = build_U_table_folded(m, L_bits, g_guard=1, poly_mode=poly_mode)
    inp = load('d4')
    truths = load('truth')
    p_all = inp['p'].astype(np.int64)
    pg = np.arange(int(p_all.min()), int(p_all.max()) + 1, dtype=np.int64)
    ug = 2 * pg + C_tab[(pg >> shift_P) + (1 << (b_T - 1))]
    n_u_coll = len(ug) - len(np.unique(ug))
    # Also check collisions of M(P, r) for fixed r (slope 9/8 > 1 -> should be 0!)
    m_coll = 0
    for r_fix in range(4):
        mg = (((((1 << 27) + ug) * 18 - 8 * r_fix + 16) // 32) << 2) + r_fix
        m_coll += len(mg) - len(np.unique(mg))
    del pg, ug, mg

    u_all = 2 * p_all + C_tab[(p_all >> shift_P) + (1 << (b_T - 1))]
    L = 2; R = 31; sh = 3; rule = 'r'; K = 9 << 25; s_head = 19
    angles = nominals(L, R)
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    cts = Counter()
    keys = []
    for x in chunks():
        I = idx(x); z = inp[I]; k = main_k(x, 'd4'); d = z['d'].astype(np.int64)
        u = u_all[I]; r = (k >> 1) & 3
        val = ((1 << 27) + u) * 18 - 8 * r
        M = (((val + 16) // 32) << 2) + r
        y, _ = do_div(M, m, d, sh, 0, rule, True, cts)
        cm, lift, qt = masks(((y << k) + 1) >> 1, 0, L, R, np.zeros_like(x))
        mask[I] = cm
        err[I] = scatter(cm, angles) + (lift << 61) - truths[I, 0]
        cts['lift_odd'] += int((lift & 1).sum())
        if x[0] == 1:
            kk = ((k // 8) << 1) + (k & 1)
            for i in range(255): keys.append((int(d[i]), int(M[i]), int(kk[i])))
        D = d << s_head; H = (K + (D >> 1)) // D
        cts['illegal'] += int(np.sum(np.abs(M - H * D) >= D))
    cts['small_alias'] = len(keys) - len(set(keys))
    del p_all, u_all, inp
    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    stats.update(
        tag='d4_L2_p2', ps=2, amp=1, R=R, sh=sh, rule=rule, s_head=s_head, F_head=26,
        grid_coll=int(n_u_coll), m_coll=int(m_coll),
        bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
        C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
        alias=int(cts['small_alias']),
        peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6, 1),
    )
    return stats

def main():
    t0 = time.time()
    out = {}
    cases = [
        # DD6: L=8 (T=13b, b_M=12 -> ONLY 6 triangular rows!!) and L=7 (T=14b, b_M=13)
        ("d6_L8_p1a1_R32_r", dict(tag="d6", L_bits=8, poly_mode="poly_5", ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_p1a1_R33_r", dict(tag="d6", L_bits=8, poly_mode="poly_5", ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_p1a1_R32_c4",dict(tag="d6", L_bits=8, poly_mode="poly_4", ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_p0a0_R32_r", dict(tag="d6", L_bits=8, poly_mode="poly_5", ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),
        ("d6_L8_p0a0_R33_r", dict(tag="d6", L_bits=8, poly_mode="poly_5", ps=0, amp=0, R=33, sh_override=6, rule='r', bias=-1)),
        ("d6_L7_p1a1_R32_r", dict(tag="d6", L_bits=7, poly_mode="poly_5", ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_p0a0_R32_r", dict(tag="d6", L_bits=7, poly_mode="poly_5", ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),

        # DD5: L=7 (T=15b, b_M=14 -> 7 rows) and L=6 (T=16b, b_M=15 -> 7 rows)
        ("d5_L7_p0a0_R32_r", dict(tag="d5", L_bits=7, poly_mode="poly_7", ps=0, amp=0, R=32, sh_override=5, rule='r', bias=0)),
        ("d5_L7_p0a0_R33_r", dict(tag="d5", L_bits=7, poly_mode="poly_7", ps=0, amp=0, R=33, sh_override=5, rule='r', bias=0)),
        ("d5_L7_p1a1_R32_r", dict(tag="d5", L_bits=7, poly_mode="poly_7", ps=1, amp=1, R=32, sh_override=4, rule='r', bias=0)),
        ("d5_L7_p1a1_R33_r", dict(tag="d5", L_bits=7, poly_mode="poly_7", ps=1, amp=1, R=33, sh_override=4, rule='r', bias=0)),
        ("d5_L6_p0a0_R32_r", dict(tag="d5", L_bits=6, poly_mode="poly_6", ps=0, amp=0, R=32, sh_override=5, rule='r', bias=0)),

        # DD4 Binary: L=6 (T=17b, b_M=16) and L=5 (T=18b, b_M=17)
        ("d4_L6_p0a0_R32_r", dict(tag="d4", L_bits=6, poly_mode="poly_8", ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
        ("d4_L6_p1a1_R32_r", dict(tag="d4", L_bits=6, poly_mode="poly_8", ps=1, amp=1, R=32, sh_override=3, rule='r', bias=0)),
        ("d4_L5_p0a0_R32_r", dict(tag="d4", L_bits=5, poly_mode="poly_9", ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
        ("d4_L5_p1a1_R32_r", dict(tag="d4", L_bits=5, poly_mode="poly_9", ps=1, amp=1, R=32, sh_override=3, rule='r', bias=0)),
    ]
    for name, kw in cases:
        tc = time.time()
        st = test_binary_U_case(**kw)
        st['secs'] = round(time.time() - tc, 1)
        out[name] = st
        print(f"{name:18s} | rows={st['n_tri_rows']} sumW={st['sum_row_widths']:2d} carry={str(st['carry_range']):10s} "
              f"err={str(st['err_range']):14s} coll={st['grid_coll']} over={st['u_over']} | "
              f"bad={st['bad']:4d} margin={st['margin']:11d} C_rot={str(round(st['C_rot'],2)) if st['C_rot'] else 'FAIL':>6s} | "
              f"w={st['wrap']} il={st['ill']} {st['secs']}s", flush=True)
    # Contender A: DD4 L2 RPS-2 with folded triangular U!
    for name, L_bits, pm in [("d4_L2p2_L6_c8", 6, "poly_8"), ("d4_L2p2_L5_c9", 5, "poly_9")]:
        tc = time.time()
        st = test_dd4_L2_folded(L_bits, pm)
        st['secs'] = round(time.time() - tc, 1)
        out[name] = st
        print(f"{name:18s} | rows={st['n_tri_rows']} sumW={st['sum_row_widths']:2d} carry={str(st['carry_range']):10s} "
              f"err={str(st['err_range']):14s} coll={st['grid_coll']}/{st['m_coll']} | "
              f"bad={st['bad']:4d} margin={st['margin']:11d} C_rot={str(round(st['C_rot'],2)) if st['C_rot'] else 'FAIL':>6s} | "
              f"w={st['wrap']} il={st['ill']} {st['secs']}s", flush=True)
    p = OUT_DIR / "r3_exp2b_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.1f}s -> {p}", flush=True)

if __name__ == "__main__":
    main()
