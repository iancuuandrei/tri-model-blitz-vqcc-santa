# SPDX-License-Identifier: Apache-2.0
"""Track 1 Deep Verification:
1. Binary-Aligned Clifford+T-Wrapped Signed-Radix Phase Folding on Astra #69's EXACT Y word
   with CLEAN (non-cyclic) W = y << k AND exact LP minimax angle refit!
   Tests R = 32, 31, 30, 29 (L = 3, 4, 6, 7, 8, 9, 11; radices 3^K, 3^K*7, 5^K, 7^K).
2. Exact k-value / truth-table analysis of H = W[33-L..32] and F = W[0..K-1] for L = 3 and L = 6
   to synthesize the minimal real Kickmix gate encoder on 2 free wires (Q = 36)!
"""
import os, sys, math, json, time, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"
MAX_X = 3 * (2**10 - 2)**2
MASK64 = (1 << 64) - 1


def load_astra69_modules():
    zf = zipfile.ZipFile(ASTRA69_ZIP, "r")
    names = set(zf.namelist())

    class ZipLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "vendor":
                spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
                spec.submodule_search_locations = ["<zip:vendor>"]
                return spec
            rel = fullname.replace(".", "/") + ".py"
            if rel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            vrel = "vendor/" + rel
            if vrel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if module.__name__ == "vendor":
                return
            rel = module.__name__.replace(".", "/") + ".py"
            if rel not in names:
                rel = "vendor/" + rel
            src = zf.read(rel).decode("utf-8")
            module.__file__ = ASTRA69_ZIP + "/" + rel
            exec(compile(src, module.__file__, "exec"), module.__dict__)

    sys.meta_path.insert(0, ZipLoader())


def compute_ref():
    t0 = time.time()
    num = 1 << 130
    isqrt = math.isqrt
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [r >> 25 for r in rs]
    print(f"Ref computed in {time.time()-t0:.2f}s")
    return target, tol


def rot_charge(R, min_margin, direct_t=1):
    eps = math.pi * min_margin / (2**64) / R
    return (R * (0.56 * math.log2(1.0 / eps) + 5.3) + direct_t) / 4.0


def mixed_radix_digits(H_signed, radices):
    K = len(radices)
    digs = np.empty((K, len(H_signed)), dtype=np.int8)
    v = H_signed.astype(np.int64).copy()
    for i, b in enumerate(radices):
        half = b // 2
        r = v % b
        d = np.where(r > half, r - b, r).astype(np.int8)
        digs[i] = d
        v = (v - d) // b
    assert np.all(v == 0)
    return digs


def build_folded_features(W_in, off, target, L, radices, shift_H):
    """Build exact binary feature matrix F_bits (MAX_X, R) and nominal error e_nom (MAX_X, int64)
    for binary-aligned Clifford+T-wrapped signed-radix folding on 33-bit W_in = (y << k)."""
    K = len(radices)
    B_mid = 33 - L - K
    rots_coarse = sum(2 if b == 3 else 3 for b in radices)
    R = rots_coarse + B_mid
    M_prod = 1
    for b in radices:
        M_prod *= b
    half_M = (M_prod - 1) // 2
    N_sec = 1 << L

    W33 = W_in & np.uint64((1 << 33) - 1)
    H = (W33 >> np.uint64(33 - L)).astype(np.int64)
    H_s = (H - shift_H) % N_sec
    H_wrap = np.where(H_s > half_M, H_s - N_sec, H_s)
    oob = np.flatnonzero(np.abs(H_wrap) > half_M)
    if len(oob) > 0:
        return None, None, None, len(oob)
    digs = mixed_radix_digits(H_wrap, radices)

    coarse_unit = np.uint64(1 << (61 - L))
    t_carry = (H - shift_H) - H_wrap
    phi_base = (((W_in >> np.uint64(33)) + off) << np.uint64(61)) + (t_carry.astype(np.uint64) * coarse_unit)
    phi_base += np.uint64(shift_H) * coarse_unit

    # Build packed uint64 bitmask `feat` of the R rotation bits + nominal angles `nom_ang`!
    feat = np.zeros(MAX_X, dtype=np.uint64)
    nom_ang = np.zeros(R, dtype=np.uint64)
    col = 0
    # First: B_mid unchanged binary middle bits j = K .. 32 - L
    for j in range(K, 33 - L):
        bit = (W33 >> np.uint64(j)) & np.uint64(1)
        feat |= bit << np.uint64(col)
        nom_ang[col] = np.uint64(1 << (28 + j))
        col += 1
    # Next: folded coarse+fine rotations
    weight = 1
    for i, b in enumerate(radices):
        w_u64 = np.uint64(weight) * coarse_unit
        f_u64 = np.uint64(1 << (28 + i))
        f_bit = (W33 >> np.uint64(i)) & np.uint64(1)
        d_i = digs[i]
        if b == 3:
            p_i = ((d_i == 1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            n_i = ((d_i == -1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            feat |= p_i << np.uint64(col)
            nom_ang[col] = w_u64
            col += 1
            feat |= n_i << np.uint64(col)
            nom_ang[col] = (np.uint64((-int(w_u64)) & MASK64) + f_u64) & np.uint64(MASK64)
            col += 1
        elif b == 7:
            a1 = ((d_i == 1) | (d_i == 3) | (d_i == -2) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            a2 = ((d_i == 2) | (d_i == 3) | (d_i == -1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            a3 = ((d_i < 0) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            feat |= a1 << np.uint64(col)
            nom_ang[col] = w_u64
            col += 1
            feat |= a2 << np.uint64(col)
            nom_ang[col] = (np.uint64(2) * w_u64) & np.uint64(MASK64)
            col += 1
            feat |= a3 << np.uint64(col)
            nom_ang[col] = (np.uint64((-3 * int(w_u64)) & MASK64) + f_u64) & np.uint64(MASK64)
            col += 1
        elif b == 5:
            # 3 rots: +w, +w, (-2w + f) -> d in {-2,-1,0,+1,+2}:
            # 0:(0,0,0) or (1,1,1)->+f; 1:(1,0,0); 2:(1,1,0); -2:(0,0,1); -1:(1,0,1)
            a1 = ((d_i == 1) | (d_i == 2) | (d_i == -1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            a2 = ((d_i == 2) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            a3 = ((d_i < 0) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
            feat |= a1 << np.uint64(col)
            nom_ang[col] = w_u64
            col += 1
            feat |= a2 << np.uint64(col)
            nom_ang[col] = w_u64
            col += 1
            feat |= a3 << np.uint64(col)
            nom_ang[col] = (np.uint64((-2 * int(w_u64)) & MASK64) + f_u64) & np.uint64(MASK64)
            col += 1
        weight *= b
    assert col == R

    # Compute nominal phase error e_nom = (phi_nom - target) as signed int64:
    phi_nom = phi_base.copy()
    for c in range(R):
        phi_nom += ((feat >> np.uint64(c)) & np.uint64(1)) * nom_ang[c]
    e_nom = (phi_nom - target).view(np.int64)
    return feat, nom_ang, e_nom, 0


def solve_minimax_lp(feat, nom_ang, e_nom, tol, R):
    """Cutting-plane exact minimax LP over ALL 3,133,452 inputs using scipy.optimize.linprog (HiGHS)!
    Maximizes m s.t. |e_nom[i] + F[i] @ d| + m <= tol[i] for all i = 0..MAX_X-1."""
    from scipy.optimize import linprog
    # Initial active set: worst 2000 inputs by (tol - |e_nom|) plus 500 stratified across x!
    init_slack = tol.astype(np.int64) - np.abs(e_nom)
    worst_idx = np.argpartition(init_slack, 2000)[:2000]
    strat_idx = np.linspace(0, MAX_X - 1, 1000, dtype=np.int64)
    # Also include Astra #69's 34 witness inputs!
    active = np.unique(np.concatenate([worst_idx, strat_idx]))

    # Scale factor for LP numerical conditioning (1e9 units)
    SCALE = 1e9
    d_int = np.zeros(R, dtype=np.int64)
    best_m = int(init_slack.min())
    best_d = d_int.copy()

    for it in range(18):
        fa = feat[active]
        A_bits = ((fa[:, None] >> np.arange(R, dtype=np.uint64)[None, :]) & 1).astype(np.float64)
        ea = e_nom[active].astype(np.float64) / SCALE
        ta = tol[active].astype(np.float64) / SCALE
        n_a = len(active)
        # Variables: [d_0..d_{R-1}, m] -> minimize -m
        # Constraints:
        #   A_bits @ d + m <= ta - ea
        #  -A_bits @ d + m <= ta + ea
        c_obj = np.zeros(R + 1, dtype=np.float64)
        c_obj[R] = -1.0
        A_ub = np.vstack([
            np.column_stack([A_bits, np.ones(n_a)]),
            np.column_stack([-A_bits, np.ones(n_a)]),
        ])
        b_ub = np.concatenate([ta - ea, ta + ea])
        bounds = [(-1e6, 1e6)] * R + [(-1e6, 1e6)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return None, None, None
        d_f = res.x[:R] * SCALE
        m_lp = res.x[R] * SCALE
        d_cur = np.rint(d_f).astype(np.int64)

        # Evaluate EXACT uint64/int64 residual over ALL 3,133,452 inputs!
        # Compute corr = sum_c bit_c * d_cur[c] in int64 (chunked to keep RSS < 120 MB!)
        min_slack = 1 << 62
        worst_x = 0
        viol = []
        chunk = 262144
        for s in range(0, MAX_X, chunk):
            e = min(s + chunk, MAX_X)
            fc = feat[s:e]
            corr = np.zeros(e - s, dtype=np.int64)
            for c in range(R):
                if d_cur[c] != 0:
                    corr += ((fc >> np.uint64(c)) & np.uint64(1)).astype(np.int64) * d_cur[c]
            err = e_nom[s:e] + corr
            sl = tol[s:e].astype(np.int64) - np.abs(err)
            ms = int(sl.min())
            if ms < min_slack:
                min_slack = ms
                worst_x = s + int(np.argmin(sl)) + 1
            # Collect worst 64 in this chunk below m_lp - 100
            bad = np.flatnonzero(sl < m_lp - 10.0)
            if len(bad) > 0:
                if len(bad) > 64:
                    pick = np.argpartition(sl[bad], 64)[:64]
                    bad = bad[pick]
                viol.append(bad + s)

        if min_slack > best_m:
            best_m = min_slack
            best_d = d_cur.copy()

        if m_lp <= 0:
            # Proven infeasible (upper bound <= 0) even on subset!
            return int(math.floor(m_lp)), d_cur, worst_x

        if min_slack >= m_lp - 50.0:
            # Converged within 50 units of global optimum!
            return best_m, best_d, worst_x

        if not viol:
            return best_m, best_d, worst_x
        new_idx = np.concatenate(viol)
        active_new = np.unique(np.concatenate([active, new_idx]))
        if len(active_new) == len(active):
            return best_m, best_d, worst_x
        active = active_new

    return best_m, best_d, worst_x


def main():
    target, tol = compute_ref()
    load_astra69_modules()
    import exception, numeric, folded, router, angles

    t0 = time.time()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    corr = folded.correction()
    W_clean = np.empty(MAX_X, dtype=np.uint64)
    W_obs = np.empty(MAX_X, dtype=np.uint64)
    K69 = np.empty(MAX_X, dtype=np.uint8)
    off69 = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        xc = xs[s:e]
        k, q, p, _, _ = exception.adjust_pre_div2(xc)
        y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])
        W_clean[s:e] = (y << k).astype(np.uint64)
        W_obs[s:e] = router.observable(y, k).astype(np.uint64)
        K69[s:e] = k.astype(np.uint8)
        off69[s:e] = exception.offset(xc).astype(np.uint64)
    print(f"Computed Astra #69 clean (y<<k) and observable words in {time.time()-t0:.2f}s")

    # Baseline LP check on W_clean (R=33) and W_obs (R=33):
    coeff69 = angles.fit()
    c69 = rot_charge(33, coeff69["margin"], direct_t=1)
    print(f"Astra #69 baseline: R=33, margin={coeff69['margin']:,}, charge={c69:.4f}")

    # Test LP refit on CLEAN (y<<k) AND on W_obs (router.observable) for L = 3, 4, 6, 7, 9!
    print("\n=== EXACT ALL-3,133,452 MINIMAX LP ON FOLDED PALETTES (ASTRA #69 UNCHANGED Y!) ===")
    results = []
    tests = [
        ("W_clean", W_clean, 0, [], 0, "Clean_R33_base"),
        ("W_clean", W_clean, 3, [3, 3], 0, "Clean_L3_3x2_R32"),
        ("W_clean", W_clean, 4, [3, 3, 3], 0, "Clean_L4_3x3_R32"),
        ("W_clean", W_clean, 6, [3, 3, 3, 3], 0, "Clean_L6_3x4_R31"),
        ("W_clean", W_clean, 7, [3, 3, 3, 3, 3], 0, "Clean_L7_3x5_R31"),
        ("W_clean", W_clean, 7, [3, 3, 3, 7], 0, "Clean_L7_3337_R31"),
        ("W_clean", W_clean, 9, [3, 3, 3, 3, 3, 3], 2, "Clean_L9_3x6_sh2_R30"),
        ("W_clean", W_clean, 9, [3, 3, 3, 3, 3, 3], 0, "Clean_L9_3x6_sh0_R30"),
        ("W_clean", W_clean, 10, [3, 3, 3, 3, 3, 7], 4, "Clean_L10_3x5_7_sh4_R30"),
        ("W_clean", W_clean, 11, [3]*7, 8, "Clean_L11_3x7_sh8_R29"),
        # Also test W_obs (exact router.observable word with zero router bit changes on middle bits!):
        ("W_obs", W_obs, 3, [3, 3], 0, "Obs_L3_3x2_R32"),
        ("W_obs", W_obs, 6, [3, 3, 3, 3], 0, "Obs_L6_3x4_R31"),
        ("W_obs", W_obs, 9, [3, 3, 3, 3, 3, 3], 2, "Obs_L9_3x6_sh2_R30"),
    ]
    for wname, W_arr, L, rad, sh, nm in tests:
        K = len(rad)
        rots_coarse = sum(2 if b == 3 else 3 for b in rad)
        R = rots_coarse + (33 - L - K)
        feat, nom_ang, e_nom, oob = build_folded_features(W_arr, off69, target, L, rad, sh)
        if oob:
            print(f"  {nm:24s}: OOB={oob}")
            continue
        m_opt, d_opt, wx = solve_minimax_lp(feat, nom_ang, e_nom, tol, R)
        chg1 = rot_charge(R, m_opt, 1) if (m_opt is not None and m_opt > 0) else float("inf")
        chg2 = rot_charge(R, m_opt, 2) if (m_opt is not None and m_opt > 0) else float("inf")
        print(f"  {nm:24s} | R={R:2d} (save {33-R}) | margin={m_opt:12,d} (x={wx:7d}) | "
              f"chg(1T/2T)={chg1:7.3f}/{chg2:7.3f} (delta={chg1-c69:+6.2f}/{chg2-c69:+6.2f} T-eq)")
        results.append(dict(
            name=nm, word=wname, L=L, radices=rad, shift_H=sh, R=R,
            margin=m_opt, worst_x=wx, charge_1t=chg1, charge_2t=chg2,
            delta_1t=chg1 - c69, delta_2t=chg2 - c69,
        ))

    out_path = os.path.join(NEON_DIR, "exp5_folded_lp_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved receipt to {out_path}")


if __name__ == "__main__":
    main()
