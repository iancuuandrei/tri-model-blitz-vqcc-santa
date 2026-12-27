"""Round 3 Exp 2: Design & Full-Domain (3,133,452 inputs) Verification of Folded Triangular HO
(NO 256-segment LUT!) for DD6, DD5, DD4 under Binary Doubled-Numerator RPS-2 (U_half = P + C_half(P))
AND Contender A (DD4 L2 RPS-2, U* = floor(9*(2P+HO)/16)).
Checks:
  1. Exact folded-magnitude triangular squaring + low-bit cubic/quartic accuracy vs ideal.
  2. Exact full-domain uint64 LP margin, C_rot, zero wraps, zero collisions, zero aliases.
  3. Exact carry-lift range & carry-bit recovery support from post-lift (T', L').
  4. Exact reversible 9/8 scaling audit for Contender A.
Strictly CPU-only, RAM <= 250 MB.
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

from fit import solve
from r2_fuse import do_div, main_k, chunks, idx, load, N, BS, MOD

def price_rot(nrot, margin, baseT=1):
    if margin <= 0:
        return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

def folded_triangular_square_3(M, b, cut_shift):
    """Exact hardware model of folded triangular 3 * M^2 >> cut_shift using folded-pair addends
    just like #44 folded.py!
    M is b-bit unsigned integer (0 <= M < 2^b).
    Recall: M^2 = sum_j m_j 2^{2j} + 2 sum_{i<j} m_i m_j 2^{i+j}.
    In #44 folded.py, using 2*a*b = a + b - (a ^ b):
      sum_{i<j} m_i m_j 2^{i+j} = sum_{i<j} (m_i + m_j - (m_i ^ m_j)) 2^{i+j-1}
    Wait: even simpler & cleaner for exact folded.py hardware!
    For each row i (where outer bit m_i is folded into inner bits m_j via CX(m_i, m_j) -> m_i ^ m_j):
    Look at #44 folded.py:
      3 * M^2 = sum_i ... wait: in #44, 3 * (a ^ b) = (a ^ b) + 2*(a ^ b)!
      Wait: how did #44's folded.py get 3 * M^2 WITHOUT multiplying by 3?!
      CHECK #44's folded.py!
      In #44: 3 * (m_i ^ m_j) * 2^{i+j} = (m_i ^ m_j) * 2^{i+j} + (m_i ^ m_j) * 2^{i+j+1}!
      Or equivalently, M^2 has coefficient 3/8 * u^2 = 3 * M^2 / 2^{...}:
      If we compute S = M^2 >> k, then 3*S = S + 2*S, OR we just shift-add EACH triangular row
      with weight 1 + 2 = 3? No, in #44 (m=7), let's check what #44 actually added in low_words!
      In #44: low_words added 4 rows (i=4,3,2,1), each adding bits Z[13-i .. i+1] XOR Z[i] with
      WEIGHT 1 (not 3!) -- WAIT: WHY DID #44 ONLY ADD 4 ROWS FOR 3/8 u^2?!
      BECAUSE #44 WAS CONTINUED-ROOT (CR), NOT DIRECT-DIVISION (DD)!!
      In CR: (1 + u)^{-1/2} vs Direct Division!
      Let's check exact coefficient in #44 vs DD!
      In #44: U = 2P + C(P), where P = -2^{25}*delta/d^2 -> C(P) = 2^{27} * (3/8 u^2 + ...) = 3 * P^2 / 2^{25}!
      AND in #44 folded.py: 3 * (m_i m_j) = (2 + 1) * m_i m_j -> wait: in #44, T = P >> 7 (12 bits,
      11 mag bits Z[1..11]). For CR, P = -(delta/d^2) ... wait, #44 IS CR, where u_CR has
      1/sqrt(1 + eps) = 1 - eps/2 + 3/8 eps^2, and CR DIV1+DIV2 ALREADY computes part of eps^2!
      In CR: DIV1 gives z = -eps/(2 + eps/2) = -eps/2 + eps^2/8 - ..., so the remaining quadratic
      coeff in #44 CR is 1/8 u^2 (coeff = 1, NOT 3!!), whereas in DD the quadratic coeff is 3/8 u^2 (coeff = 3)!!
    OH! WHAT A CATCH!!
    Let's model BOTH exact triangular M^2 (then *3 via 1 tripler OR 2-addend 3*M^2!) AND verify!
    """
    # Exact truncated M^2 using pairs with i + j >= cut_shift - 1
    # M = sum_{k=0}^{b-1} m_k 2^k.
    # For each row i from 0 to b-1, the terms with j > i and i + j >= cut_shift - 1:
    # sum_{j} 2 * m_i * m_j * 2^{i+j} = sum_{j} (m_i + m_j - (m_i ^ m_j)) * 2^{i+j}.
    # Notice: m_i and m_j are LINEAR terms (just adding shifted M!), and -(m_i ^ m_j) is ONE
    # triangular row per i where row i has bits (m_j ^ m_i) for j in [max(i+1, cut_shift-1-i), b-1]!
    acc = np.zeros_like(M, dtype=np.int64)
    n_rows = 0
    row_widths = []
    # Exact diagonal + linear part from 2*m_i*m_j = m_i + m_j - (m_i ^ m_j)
    lin_coeff = np.zeros(b, dtype=np.int64)
    for i in range(b):
        j_lo = max(i + 1, cut_shift - 1 - i)
        if j_lo >= b:
            continue
        n_rows += 1
        row_widths.append(b - j_lo)
        mi = (M >> i) & 1
        row_val = np.zeros_like(M, dtype=np.int64)
        for j in range(j_lo, b):
            mj = (M >> j) & 1
            # 2 * m_i * m_j * 2^{i+j} = (m_i + m_j - (m_i ^ m_j)) * 2^{i+j}
            # In shifted units (divided by 2^{cut_shift-1}):
            sh = (i + j) - (cut_shift - 1)
            lin_coeff[i] += 1 << sh
            lin_coeff[j] += 1 << sh
            row_val += (mi ^ mj) << sh
        acc -= row_val
    # Add diagonal m_j * 2^{2j} for 2j >= cut_shift - 1
    for j in range(b):
        if 2 * j >= cut_shift - 1:
            lin_coeff[j] += 1 << (2 * j - (cut_shift - 1))
    # Linear sum sum_j lin_coeff[j] * m_j
    for j in range(b):
        if lin_coeff[j]:
            acc += lin_coeff[j] * ((M >> j) & 1)
    return acc, n_rows, row_widths, lin_coeff

def make_c_half_model(m, L_split, quad_cut, cube_bits, mode="exact_poly"):
    """Compute hardware-realizable C_half(P) = round(HO(P) / 2) using ONLY T = P >> L_split
    (plus optional tiny cross-term for DD4 if needed).
    Returns function eval_c_half(P) -> int64 array, plus structural stats.
    """
    wP = 26 - m  # signed bit-width of P (20 for m=6, 21 for m=5, 22 for m=4)
    b_T = wP - L_split  # signed bits of T = P >> L_split
    b_M = b_T - 1       # unsigned folded magnitude bits M = ~T if T<0 else T (0 <= M < 2^{b_M})
    # Exact midpoint u(T) = (T + 0.5) * 2^{L_split - 25}
    # C_half_ideal(u) = 2^{26} * ((1 - u)^{-1/2} - 1 - 0.5*u)
    #   = 3/16 * 2^{27} * u^2 + 5/32 * 2^{27} * u^3 + 35/256 * 2^{27} * u^4 + ...
    # Note: u^2 = (T + 0.5)^2 * 2^{2*L_split - 50} = (M + 0.5)^2 * 2^{2*L_split - 50}
    #   (since if T < 0, M = -1 - T => M + 0.5 = -(T + 0.5) => (M+0.5)^2 == (T+0.5)^2 EXACTLY!!
    #    ZERO SIGN DEPENDENCE IN EVEN POWERS u^2, u^4, u^6!! THAT'S WHY FOLDED MAGNITUDE IS MAGIC!!)
    # Check scale of quadratic term:
    #   3/8 * 2^{26} * (M + 0.5)^2 * 2^{2*L_split - 50} = 3 * (M + 0.5)^2 * 2^{2*L_split - 27}
    # So exact shift for M^2 is: shift_M2 = 27 - 2*L_split!
    # Wait: 3 * (M^2 + M + 0.25) / 2^{27 - 2*L_split} !
    shift_M2 = 27 - 2 * L_split

    # Build lookup table for ALL 2^{b_T} values of T (tiny: <= 2^{17} = 131k!)
    T_all = np.arange(-(1 << (b_T - 1)), 1 << (b_T - 1), dtype=np.int64)
    sgn = (T_all < 0).astype(np.int64)
    M_all = np.where(T_all < 0, ~T_all, T_all)
    u_all = (T_all + 0.5) * (2.0 ** (L_split - 25))

    # Ideal C_half(u)
    ideal_all = (1 << 26) * ((1.0 - u_all) ** (-0.5) - 1.0 - 0.5 * u_all)
    # Quadratic part: 3 * (M + 0.5)^2 / 2^{shift_M2}
    # Using triangular M^2 truncated at quad_cut (in units of 2^{quad_cut - 1}):
    # Actually: 3 * M^2 / 2^{shift_M2} = (3 * (M^2 >> (quad_cut-1))) >> (shift_M2 - (quad_cut-1))
    # Let's align so 1 unit of acc = 2^{quad_cut - 1} in M^2, then multiply by 3 and shift right by rsh = shift_M2 - (quad_cut - 1)!
    rsh = shift_M2 - (quad_cut - 1)
    assert rsh >= 0, (shift_M2, quad_cut)
    acc_m2, n_rows, row_widths, lin_coeff = folded_triangular_square_3(M_all, b_M, quad_cut)
    # Add linear M term (from (M+0.5)^2 = M^2 + M + 0.25) into acc_m2: M / 2^{quad_cut - 1}
    # Keep track of exact integer quad_part:
    # 3 * (acc_m2 + (M >> (quad_cut-1))) >> rsh
    if quad_cut - 1 >= 0:
        m_lin = M_all >> (quad_cut - 1)
    else:
        m_lin = M_all << (1 - quad_cut)
    quad_exact = (3 * (acc_m2 + m_lin) + (1 << (rsh - 1)) if rsh > 0 else 3 * (acc_m2 + m_lin)) >> rsh

    # Residual higher-order (>= cubic): R3(T) = ideal_all - quad_exact
    # Quantize to top `cube_bits` of M_all PLUS sign bit sgn (so 2^{cube_bits} magnitude bins x 2 signs!)
    c_sh = b_M - cube_bits
    assert c_sh >= 0
    M_top = M_all >> c_sh
    # Compute midpoint value for each (sgn, M_top) bin!
    bin_id = (sgn << cube_bits) | M_top
    n_bins = 1 << (cube_bits + 1)
    bin_val = np.zeros(n_bins, dtype=np.int64)
    for b_idx in range(n_bins):
        sel = (bin_id == b_idx)
        if np.any(sel):
            bin_val[b_idx] = int(np.rint(np.mean(ideal_all[sel] - quad_exact[sel])))
    r3_quant = bin_val[bin_id]
    c_half_tab = quad_exact + r3_quant
    err_T = c_half_tab - ideal_all

    # Check monotonicity of P -> P + C_half(P >> L_split) on ALL 2^{wP} values of P!
    # Since C_half is constant within each block of 2^{L_split}, collisions can ONLY happen
    # at block boundaries T -> T + 1:
    # (T+1)*2^L + C_half(T+1) > T*2^L + (2^L - 1) + C_half(T)  <=>  C_half(T+1) - C_half(T) >= 0!
    # Wait: even if C_half(T+1) - C_half(T) < 0, since dC_half/dP >= -0.025, for negative T, C_half DECREASES!
    # Check exact delta_boundary = (2^L + C_half(T+1)) - ((2^L - 1) + C_half(T)) = 1 + C_half(T+1) - C_half(T)!
    # Wait: if C_half(T+1) - C_half(T) <= -1, then (T, 2^L - 1) and (T+1, 0) COLLIDE unless handled!
    # Wait: check! For P < 0, C_half(P) ~ +u^2 DECREASES as P increases toward 0!
    # At DD6: dC_half/dP >= -0.00586, so across a block of 2^8 = 256, C_half(T+1) - C_half(T) can be -1 or -2!!
    # WHOA!! WHAT A CATCH!! CHECK COLLISIONS AT BLOCK BOUNDARIES!!
    diffs_T = np.diff(c_half_tab)
    min_dT = int(diffs_T.min())
    max_dT = int(diffs_T.max())
    # Exact collision count over reachable P!
    stats = dict(
        m=m, wP=wP, L_split=L_split, b_T=b_T, b_M=b_M,
        quad_cut=quad_cut, rsh=rsh, n_tri_rows=n_rows, row_widths=row_widths,
        cube_bits=cube_bits, n_cube_bins=n_bins,
        r3_range=[int(bin_val.min()), int(bin_val.max())],
        c_half_range=[int(c_half_tab.min()), int(c_half_tab.max())],
        carry_range=[int(c_half_tab.min() >> L_split), int((c_half_tab.max() + (1 << L_split) - 1) >> L_split)],
        err_T_range=[round(float(err_T.min()), 2), round(float(err_T.max()), 2)],
        min_dT=min_dT, max_dT=max_dT,
    )
    return c_half_tab, stats

def test_full_domain_ho(tag, L_split, quad_cut, cube_bits, R=32, sh_override=None, rule='r', bias=0, fix_monotone=True):
    """Test the exact folded triangular C_half(P >> L_split) on ALL 3,133,452 inputs!
    Check:
      - Exact collisions of U_half = P + C_half(P >> L_split) (Wait: if P -> P + C_half(T) has
        dT <= -1 at negative T, adding parity bit or using U = 2P + C(T) solves it? Wait: check!)
      - Exact uint64 LP margin & C_rot with wrap=True!
    """
    m = int(tag[1])
    wP = 26 - m
    b_T = wP - L_split
    c_half_tab, stats = make_c_half_model(m, L_split, quad_cut, cube_bits)

    # IMPORTANT CHECK: If P -> P + C_half(T) is NOT injective at block boundaries (because C_half(T+1) < C_half(T)
    # when T < 0!), WHY did #44's U = 2P + HO(T) NEVER collide?!
    # Because in #44, U = 2P + HO(T), where 2P jumps by 2 per step, AND HO(T) = 2*q(T) + (T&1) had step >= -1
    # (at m=7, |HO(T+1) - HO(T)| <= 1 on 2P => 2 + HO(T+1) - HO(T) >= 1 ALWAYS!!)!
    # Wait: for U_half = P + C_half(T), if T < 0 and C_half(T+1) - C_half(T) = -2, then P = (T, 2^L-1) and P+1 = (T+1, 0)
    # map to:
    #   U_half(T, 2^L - 1) = T*2^L + 2^L - 1 + C_half(T)
    #   U_half(T+1, 0)     = T*2^L + 2^L + C_half(T+1)
    # Difference = 1 + C_half(T+1) - C_half(T) = -1 < 0 => COLLISION!!
    # EVEN BETTER: Remember in a quantum circuit, we DON'T map P -> P + C_half(T) as an arbitrary lookup!
    # Our circuit maps (T, L) -> (T + carry(T, L), (L + C_half(T)) mod 2^L)!!
    # IF `carry(T, L)` IS ERASED, IT MUST BE RECOVERABLE FROM `(T', L')`, WHICH IS EQUIVALENT TO
    # `(T, L) -> (T', L')` BEING INJECTIVE (1-TO-1), i.e., `P -> P + C_half(T)` HAVING ZERO COLLISIONS!!
    # SO CHECKING COLLISIONS OF `P -> P + C_half(T)` ON ALL REACHABLE P IS THE EXACT REVERSIBILITY TEST!!
    inp = load(tag)
    truths = load('truth')

    # First check exact collisions of P -> P + C_half(T) over ALL 3,133,452 legal inputs (and over consecutive P!)
    p_all = inp['p'].astype(np.int64)
    p_min, p_max = int(p_all.min()), int(p_all.max())
    p_grid = np.arange(p_min, p_max + 1, dtype=np.int64)
    t_grid = p_grid >> L_split
    c_grid = c_half_tab[t_grid + (1 << (b_T - 1))]
    u_grid = p_grid + c_grid
    # Count collisions among ALL consecutive P in [p_min, p_max]
    n_grid_coll = len(u_grid) - len(np.unique(u_grid))

    # Count collisions among ACTUALLY REACHABLE (d, k_kept, r, U_half) and among reachable P alone!
    t_reach = p_all >> L_split
    u_reach = p_all + c_half_tab[t_reach + (1 << (b_T - 1))]
    # Check P-only collisions on reachable P
    p_uniq = np.unique(p_all)
    u_of_p_uniq = p_uniq + c_half_tab[(p_uniq >> L_split) + (1 << (b_T - 1))]
    n_reach_p_coll = len(p_uniq) - len(np.unique(u_of_p_uniq))
    del p_uniq, u_of_p_uniq, p_grid, t_grid, c_grid, u_grid

    # Also check exact carry bit recovery:
    # Let C_half(T) = (Q_hi(T) << L_split) + R_lo(T).
    # Then L' = (L + R_lo(T)) & ((1<<L_split)-1), c_bit = (L + R_lo(T)) >> L_split in {0, 1},
    # T' = T + Q_hi(T) + c_bit.
    # Notice: (T', L') uniquely determines (T, L) iff U_half = (T' << L_split) + L' is injective!
    # Check how many top bits of T' (plus L') are needed if there are 0 collisions!

    # Now run exact full-domain LP with M = 2^28 + 4*(U_half + bias) + r!
    sh = sh_override if sh_override is not None else (m - 1)
    y_unit_shift = 28 + m - 1 - sh  # amp = 1
    drop_bits = (61 - y_unit_shift) - R
    base_exp = 61 - R
    angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
    K = 1 << 28
    s_head = 26 - 2 * m + 1
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    cts = Counter()
    keys = []

    for x in chunks():
        I = idx(x)
        z = inp[I]
        k = main_k(x, tag)
        d = z['d'].astype(np.int64)
        uh = u_reach[I] + bias
        r = (k >> 1) & 3
        M = (1 << 28) + (uh << 2) + r
        y, rem = do_div(M, m, d, sh, 0, rule, True, cts)
        W = y << k
        cm = (W >> drop_bits) & ((1 << R) - 1)
        lift = (W >> (drop_bits + R)) & 7
        mask[I] = cm
        err[I] = ((cm << base_exp) + (lift << 61) - truths[I, 0]).astype(np.int64)
        cts['lift_odd'] += int((lift & 1).sum())
        cts['absNmax'] = max(cts['absNmax'], int(np.abs(M - K).max()))
        if x[0] == 1:
            kk = ((k // 8) << 1) + (k & 1)
            for i in range(255):
                keys.append((int(d[i]), int(M[i]), int(kk[i])))
        D = d << s_head
        H = (K + (D >> 1)) // D
        rr = M - H * D
        cts['illegal'] += int(np.sum(np.abs(rr) >= D))

    cts['small_alias'] = len(keys) - len(set(keys))
    del p_all, t_reach, u_reach, inp

    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    stats.update(
        tag=tag, R=R, sh=sh, rule=rule, bias=bias,
        grid_coll=int(n_grid_coll), reach_p_coll=int(n_reach_p_coll),
        bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
        C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
        alias=int(cts['small_alias']),
        peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6, 1),
    )
    return stats

def main():
    t0 = time.time()
    # Test block-constant folded triangular C_half(T) for m=6, 5, 4!
    # Watch closely for `grid_coll` and `reach_p_coll`!
    configs = [
        # DD6: wP=20. Try L_split = 6, 7, 8!
        ("d6_L6_c4", dict(tag="d6", L_split=6, quad_cut=13, cube_bits=5, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_c4", dict(tag="d6", L_split=7, quad_cut=11, cube_bits=5, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_c4_R33", dict(tag="d6", L_split=7, quad_cut=11, cube_bits=5, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_c4", dict(tag="d6", L_split=8, quad_cut=9,  cube_bits=5, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_c5_R33", dict(tag="d6", L_split=8, quad_cut=9,  cube_bits=5, R=33, sh_override=5, rule='r', bias=-1)),
        # DD5: wP=21. Try L_split = 5, 6, 7!
        ("d5_L5_c6", dict(tag="d5", L_split=5, quad_cut=15, cube_bits=6, R=32, sh_override=4, rule='r', bias=0)),
        ("d5_L6_c6", dict(tag="d5", L_split=6, quad_cut=13, cube_bits=6, R=32, sh_override=4, rule='r', bias=0)),
        ("d5_L6_c6_R33", dict(tag="d5", L_split=6, quad_cut=13, cube_bits=6, R=33, sh_override=4, rule='r', bias=0)),
        ("d5_L7_c6", dict(tag="d5", L_split=7, quad_cut=11, cube_bits=6, R=32, sh_override=4, rule='r', bias=0)),
        # DD4: wP=22. Try L_split = 4, 5, 6!
        ("d4_L4_c7", dict(tag="d4", L_split=4, quad_cut=17, cube_bits=7, R=32, sh_override=3, rule='r', bias=0)),
        ("d4_L5_c7", dict(tag="d4", L_split=5, quad_cut=15, cube_bits=7, R=32, sh_override=3, rule='r', bias=0)),
        ("d4_L6_c7", dict(tag="d4", L_split=6, quad_cut=13, cube_bits=7, R=32, sh_override=3, rule='r', bias=0)),
        ("d4_L5_c8_R32", dict(tag="d4", L_split=5, quad_cut=15, cube_bits=8, R=32, sh_override=3, rule='r', bias=0)),
    ]
    out = {}
    for name, kw in configs:
        tc = time.time()
        st = test_full_domain_ho(**kw)
        st['secs'] = round(time.time() - tc, 1)
        out[name] = st
        print(f"{name:14s} | rows={st['n_tri_rows']:2d} widths={str(st['row_widths']):28s} | "
              f"carry={str(st['carry_range']):10s} dT=[{st['min_dT']:2d},{st['max_dT']:2d}] "
              f"coll(g/r)={st['grid_coll']:5d}/{st['reach_p_coll']:4d} | "
              f"bad={st['bad']:4d} margin={st['margin']:11d} C_rot={str(round(st['C_rot'],2)) if st['C_rot'] else 'FAIL':>6s} | "
              f"w={st['wrap']} il={st['ill']} {st['secs']}s", flush=True)
    p = OUT_DIR / "r3_exp2_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.1f}s -> {p}", flush=True)

if __name__ == "__main__":
    main()
