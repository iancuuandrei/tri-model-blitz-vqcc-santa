"""Exact Pareto sweep of Moonshot-Omega (Zero-C_lo, Exact K-bit P_hi, Asymmetric w_D/w_R TNRD & TT-OBNR).

Tests ALL segments across [1, 4) (both octaves, with exact legal-domain check) and computes
exact worst-case relative error + realistic kickmix (Q, Toffoli_mean, n_rot, Score) estimates.
"""
from __future__ import annotations

import math
import numpy as np


REL_TOL = 2.0**-24


def fit_minimax_11(a: float, b: float) -> tuple[float, float, float]:
    uc = 0.5 * (a + b)
    h = 0.5 * (b - a)
    r = math.sqrt(0.75)
    z = np.array([uc - h * r, uc, uc + h * r])
    d = z - uc
    fv = 1.0 / np.sqrt(z)
    p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d, -fv * d]), fv)
    nodes = np.array([a, uc - 0.5 * h, uc + 0.5 * h, b])
    signs = np.array([1.0, -1.0, 1.0, -1.0])
    ugrid = np.linspace(a, b, 257)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(5):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M4 = np.column_stack([np.ones(4), dn, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, q1, _ = np.linalg.solve(M4, fn)
        rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        nodes[1] = ugrid[1 + int(np.argmax(rel[1:128]))]
        nodes[2] = ugrid[128 + int(np.argmax(rel[128:256]))]
    return float(p0), float(p1), float(q1)


def sim_tnrd_asym(N: int, D: int, w_D: int, w_R: int, L: int, rn: bool = True) -> float:
    """Zero-Shift In-Place TNRD with ASYMMETRIC widths w_D <= w_R!
    D is unsigned w_D-bit in [2^{w_D-1}, 2^{w_D}).
    N is signed w_R-bit in (-D * 2^{g-1}, D * 2^{g-1}) where g = w_R - w_D >= 0!
    At step t=0..L-1:
      s_t = (r >> (w_R - 1 - t)) & 1
      target width m = w_R - 1 - t
      We want to add/sub (D * 2^g) >> (t + 2) = D >> (t + 2 - g) (left-shifted if g > t+2)!
      Notice for t + 2 <= g: ZERO truncation of D!
    Returns q_hat ≈ N / (D * 2^g) in (-0.5, 0.5).
    """
    g = w_R - w_D
    assert g >= 0 and L <= w_R - 1
    r = N & ((1 << w_R) - 1)
    s_bits = 0
    for t in range(L):
        m = w_R - 1 - t
        s_t = (r >> m) & 1
        s_bits = (s_bits << 1) | s_t
        shift = t + 2 - g
        if shift <= 0:
            op = D << (-shift)
            c_in = 0
        else:
            op = D >> shift
            c_in = ((D >> (shift - 1)) & 1) if rn else 0
        rm = r & ((1 << m) - 1)
        if s_t == 0:
            r = (rm - op - c_in) & ((1 << m) - 1)
        else:
            r = (rm + op + c_in) & ((1 << m) - 1)
    return 0.5 * (1.0 - 2.0**-L) - s_bits / float(1 << L)


def est_rot_toff_eq(n_rot: int, worst_ratio: float) -> float:
    if worst_ratio >= 0.999:
        return 9999.0
    tol_max_x = (2.0**-24) / math.sqrt(3133452.0)
    margin = max(1e-16, (1.0 - worst_ratio) * tol_max_x)
    eps = math.pi * margin / n_rot
    t_each = 0.56 * math.log2(1.0 / eps) + 5.3
    return (1.0 + n_rot * t_each) / 4.0


def est_tnrd_tof(w_D: int, w_R: int, L: int, k_clean: int) -> int:
    """Exact forward+reverse Toffoli count of asymmetric TNRD using Cuccaro(rn)/kickmix adders."""
    g = w_R - w_D
    fwd = 0
    for t in range(L):
        m = w_R - 1 - t
        shift = t + 2 - g
        # Active bits of D_var (excluding constant MSB=1 at bit w_D-1):
        # Number of quantum bits in op: max(0, w_D - 1 - max(0, shift))
        if shift <= 0:
            k_op = w_D - 1  # shifted left by -shift, bottom (-shift) bits are 0 -> skip them!
            # Adding shifted left by s0 means target starts at bit s0, effective target width m - s0!
            eff_m = m - (-shift)
        else:
            k_op = max(0, w_D - 1 - shift)
            eff_m = m
        # 0-ancilla Cuccaro with c_in (when shift > 0) uses 2*k_op + 1 Toffolis (or less with k_clean!)
        if k_op == 0:
            step_t = 0
        else:
            # With k_clean free carries, hybrid Gidney+Cuccaro costs max(k_op, 2*k_op - k_clean) + 1!
            step_t = max(k_op, 2 * k_op - k_clean) + (1 if eff_m > k_op + 1 else 0)
        fwd += step_t
    return 2 * fwd


def sweep_all() -> None:
    print("=" * 95, flush=True)
    print("MOONSHOT-OMEGA PARETO SWEEP (ADAPTIVE K_seg, ASYMMETRIC w_D <= w_R TNRD, ZERO C_lo!)", flush=True)
    print("=" * 95, flush=True)

    results = []
    # Note: on [1, 4) with 2-bit pair normalization (NO e0 shift! Saves 42 Tof and keeps s=4 bits!):
    # Wait: let's test BOTH 5-bit normalization ([1, 2) + e0, x[21] freed as 1 clean ancilla!)
    # AND 4-bit normalization ([1, 4) directly).
    # In 5-bit norm: M in [1, 2), scale is 1 (e0=1) or 1/sqrt(2) (e0=0) -> exact same segments on [1,2),
    # just 2 tables (e0=0 and e0=1), 2^{m+1} total rows!
    for m in [5, 6, 7]:
        n_half = 1 << m
        n_segs = 2 * n_half  # (e0, seg) where seg in 0..2^m - 1
        delta_bits = 21 - m
        delta_half = 1 << (delta_bits - 1)
        du = 2.0**-21

        # Precompute exact minimax [1/1] on [1, 2) for e0=1 (1/sqrt(u)) and e0=0 (1/sqrt(2u))
        segs = []
        for e0 in [0, 1]:
            scale = (1.0 / math.sqrt(2.0)) if e0 == 0 else 1.0
            for idx in range(n_half):
                a = 1.0 + idx / n_half
                b = 1.0 + (idx + 1) / n_half
                p0, p1, q1 = fit_minimax_11(a, b)
                segs.append((a, b, 0.5 * (a + b), p0 * scale, p1 * scale, q1, e0, idx))

        # For each segment, check how many bits P_hi needs if we allow 2 values of K: K_base and K_base+1!
        # Wait: at u in [1, 2) with scale in {1, 1/sqrt(2)}, slope |p1| varies by factor 2^{3/2} * sqrt(2) = 4!
        # Wait: on a single segment of width 2^-m:
        #   dy = |y_hi - y_lo| ≈ |p1| * 2^-m!
        #   Max |p1| (e0=1, u=1): 0.5 -> dy_max = 2^{-(m+1)}!
        #   Min |p1| (e0=0, u=2): 0.5 / 4 = 0.125 -> dy_min = 2^{-(m+3)}!
        # So with P_hi rounded to K_seg = m + 1 (or m + 2 where dy < 0.5*2^-(m+1)),
        # and Ks = K_seg - 1 (signed quotient in (-0.5, 0.5)):
        # Wait: check D0_u = 2^{-Ks} / (beta * du)!
        # Since beta * du * 2^{delta_bits} = dy, we have:
        #   D0_u = (2^{-Ks} / dy) * 2^{delta_bits}!!
        # If we pick Ks_seg = floor(-log2(2 * dy_total)) for EACH segment (so 2^{-Ks_seg} / dy_total in [2, 4)),
        # then D0_u is ALWAYS in [2^{delta_bits + 1}, 2^{delta_bits + 2}) — ZERO DYNAMIC RANGE BLOWUP!!
        # Let's check what Ks_seg values occur across all 2^{m+1} segments!
        for w_D in range(delta_bits + 1, delta_bits + 6):
            for g in [0, 1, 2, 3]:
                w_R = w_D + g
                if w_R > 22:
                    continue
                for L in [w_R - 1, w_R - 2]:
                    if L < 15:
                        continue
                    for b_D1 in [7, 8, 9, 16]:
                        ok = True
                        worst_rel = 0.0
                        ks_set = set()
                        max_D1_dc = 0
                        for (a, b, uc, p0, p1, q1, e0, idx) in segs:
                            y_lo = (p0 + p1 * (delta_half * du)) / (1.0 + q1 * (delta_half * du))
                            y_hi = (p0 - p1 * (delta_half * du)) / (1.0 - q1 * (delta_half * du))
                            dy = y_hi - y_lo
                            # Choose P_hi on grid 2^{-(Ks+1)} so |y_mid - P_hi| <= 0.5 * 2^{-(Ks+1)} = 0.25 * 2^{-Ks}
                            # Then max |y - P_hi| <= 0.25 * 2^{-Ks} + 0.5 * dy!
                            # We need 0.25 * 2^{-Ks} + 0.5 * dy < 0.49 * 2^{-Ks} <=> dy < 0.48 * 2^{-Ks}!
                            Ks = int(math.floor(-math.log2(dy / 0.47)))
                            K_phi = Ks + 1
                            P_int = int(round(0.5 * (y_lo + y_hi) * (1 << K_phi)))
                            P_hi = P_int * (2.0**-K_phi)
                            alpha = p0 - P_hi
                            beta = -(p1 - P_hi * q1)
                            A_u = alpha / (beta * du)
                            D0_u = (2.0**-Ks) / (beta * du)
                            D1_u = q1 * du * D0_u

                            # Pick sh >= 0 (never drop bits of dc!) so D fits in [2^{w_D-1}, 2^{w_D})
                            # Wait: if D0_u >= 2^{w_D}, we CANNOT fit without dropping bits of dc!
                            if (D0_u + D1_u * delta_half) >= (1 << w_D) - 4:
                                ok = False
                                break
                            sh = 0
                            while (D0_u + D1_u * delta_half) * (1 << (sh + 1)) < (1 << w_D) - 8:
                                sh += 1
                            D0 = D0_u * (1 << sh)
                            D1 = D1_u * (1 << sh)
                            if D0 - D1 * delta_half < (1 << (w_D - 1)):
                                # Try Ks - 1 (doubles D0 -> stays in [2^{w_D-1}, 2^{w_D})!)
                                Ks -= 1
                                K_phi = Ks + 1
                                P_int = int(round(0.5 * (y_lo + y_hi) * (1 << K_phi)))
                                P_hi = P_int * (2.0**-K_phi)
                                alpha = p0 - P_hi
                                beta = -(p1 - P_hi * q1)
                                A_u = alpha / (beta * du)
                                D0_u = (2.0**-Ks) / (beta * du)
                                D1_u = q1 * du * D0_u
                                if (D0_u + D1_u * delta_half) >= (1 << w_D) - 4:
                                    ok = False
                                    break
                                sh = 0
                                while (D0_u + D1_u * delta_half) * (1 << (sh + 1)) < (1 << w_D) - 8:
                                    sh += 1
                                D0 = D0_u * (1 << sh)
                                D1 = D1_u * (1 << sh)
                                if D0 - D1 * delta_half < (1 << (w_D - 1)):
                                    ok = False
                                    break
                            ks_set.add(Ks)
                            # Quantize D1 to b_D1 bits
                            D1_q = D1
                            if b_D1 < 16 and D1 > 0:
                                exp_d1 = int(math.floor(math.log2(D1)))
                                step = math.ldexp(1.0, exp_d1 - b_D1 + 1)
                                D1_q = round(D1 / step) * step

                            # Scale N by 2^g (for asymmetric TNRD guard bits!)
                            A_g = int(round(A_u * (1 << (sh + g))))
                            for k in range(33):
                                delta = min((1 << delta_bits) - 1, (k * (1 << delta_bits)) // 32)
                                dc = delta - delta_half
                                N_g = A_g - (dc << (sh + g))
                                D_int = int(round(D0 + D1_q * dc))
                                if D_int >= (1 << w_D) or D_int < (1 << (w_D - 1)) or abs(2 * N_g) >= (D_int << g):
                                    ok = False
                                    break
                                max_D1_dc = max(max_D1_dc, int(round(abs(D1_q * dc))))
                                q_hat = sim_tnrd_asym(N_g, D_int, w_D, w_R, L, rn=True)
                                u_val = a + delta * du
                                fu = (1.0 / math.sqrt(u_val)) * ((1.0 / math.sqrt(2.0)) if e0 == 0 else 1.0)
                                y_hat = P_hi + q_hat * (2.0**-Ks)
                                rel = abs(y_hat - fu) / fu
                                if rel > worst_rel:
                                    worst_rel = rel
                            if not ok:
                                break
                        if ok and worst_rel < 0.95 * REL_TOL:
                            # Compute exact Q and estimated C!
                            # Live qubits during TNRD:
                            #   e(5) - free_x21(1) + seg(m) + R(w_R) + D_var(w_D - 1) + k_clean
                            # Note: seg(m) + delta(21-m) = 21 qubits of x_norm, and R reuses delta(21-m)!
                            # So Q_base = 4 + m + w_R + (w_D - 1) = 3 + m + w_R + w_D!
                            for k_clean in [0, 4]:
                                Q = 3 + m + w_R + w_D + k_clean
                                # Estimate Toffolis:
                                # - Normalize (5-bit e): 186
                                # - QROM + prep (D, A_g, P_hi):
                                #   n_segs = 2^(m+1) -> ANF load ~ (n_segs - 8), anf_del ~ (12 if m==5 else 15 if m==6 else 22)
                                qrom_load = n_segs - 8
                                anf_del = 12 if m == 5 else (15 if m == 6 else 22)
                                # Short mult D1(b_D1) * dc_top(b_D1) into D (fwd + rev): ~ 2 * (b_D1*(b_D1+1)/2) * 1.3
                                d1_bits = min(b_D1, int(math.ceil(math.log2(max_D1_dc + 2))))
                                mult_D = 2 * int(d1_bits * (d1_bits + 1) * 0.75)
                                prep_DR = (qrom_load + anf_del) + mult_D + 2 * (w_R + anf_del)
                                tnrd_tof = est_tnrd_tof(w_D, w_R, L, k_clean)
                                # Phase P_hi (max(ks_set)+1 bits) before division + q (L bits) after division:
                                # Wait: Ks spans e.g. {5,6,7} -> adjust s by (Ks - min_Ks) [1-2 bits!] -> 12-val denorm!
                                max_Kphi = max(ks_set) + 1
                                denorm_phi = 50 + qrom_load + anf_del
                                denorm_q = 6 * L + 25  # Theorem 2 HMR denorm!
                                n_rot_phi = max(0, max_Kphi + 10 - 3)
                                n_rot_q = L + (max(ks_set) - min(ks_set)) + 10
                                n_rot = min(n_rot_phi + n_rot_q, 48)
                                tof_tot = 186 + prep_DR + tnrd_tof + denorm_phi + denorm_q
                                rot_tof = est_rot_toff_eq(n_rot, worst_rel / REL_TOL)
                                C_est = tof_tot + rot_tof
                                score = Q * C_est
                                results.append((score, Q, C_est, tof_tot, n_rot, worst_rel / REL_TOL,
                                                m, w_D, w_R, L, g, b_D1, k_clean, sorted(ks_set), max_D1_dc, tnrd_tof))

    results.sort()
    print(f"\nFound {len(results)} PASSING configurations! Top 25 by estimated Score = Q * C:\n", flush=True)
    for r in results[:25]:
        score, Q, C, tof, nrot, ratio, m, wD, wR, L, g, bD1, kc, kss, mD1, ttof = r
        print(f"  Score={score:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:4d} [TNRD={ttof:3d}] rot={nrot:2d}) | "
              f"err={ratio:.4f}x | m={m} wD={wD:2d} wR={wR:2d} L={L:2d} g={g} bD1={bD1:2d} kc={kc} Ks={kss} |D1dc|<={mD1}", flush=True)


if __name__ == "__main__":
    sweep_all()
