"""Low-RAM (<220 MB) FeMoCo76o113e spectral rank, Veronese secant / R-vs-B capacity,
SpinFreeData_V1 low-R cliff audit, and exact SOS / lambda_eff algebraic geometry check.
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import sys
from pathlib import Path

def peak_rss_mb() -> float:
    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / (1024 * 1024)

import numpy as np

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
from dfthcsos.scoreinfra.reference import (
    ELECTRONS,
    ORBITALS,
    PACKAGED_FCIDUMP,
    UPPER_ENERGY,
    load_fixed_shifts,
)

CACHE_PATH = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_packed_cache.npz")
OUT_JSON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\02_spectral_and_sos.json")


def pair_idx(i: int, j: int) -> int:
    hi, lo = (i, j) if i >= j else (j, i)
    return hi * (hi + 1) // 2 + lo


def build_or_load_packed_cache() -> dict[str, np.ndarray]:
    """Parse official FeMoCo76o113e.fcidump into packed (2926,2926) float32 WITHOUT allocating 76^4."""
    if CACHE_PATH.is_file():
        with np.load(CACHE_PATH, allow_pickle=False) as d:
            return {k: np.array(d[k]) for k in d.files}

    n = ORBITALS
    num_pairs = n * (n + 1) // 2
    oei = np.zeros((n, n), dtype=np.float64)
    h2_lower = np.zeros((num_pairs, num_pairs), dtype=np.float32)
    ecore = 0.0

    with PACKAGED_FCIDUMP.open("r", encoding="utf-8") as f:
        line = f.readline().strip()
        while not line.endswith("&END"):
            line = f.readline().strip()
        for line in f:
            toks = line.split()
            if not toks:
                continue
            val = float(toks[0])
            p = int(toks[1]) - 1
            q = int(toks[2]) - 1
            r = int(toks[3]) - 1
            s = int(toks[4]) - 1
            if r >= 0:
                ii = (p * (p + 1) >> 1) + q if p >= q else (q * (q + 1) >> 1) + p
                jj = (r * (r + 1) >> 1) + s if r >= s else (s * (s + 1) >> 1) + r
                h2_lower[ii, jj] = val
                h2_lower[jj, ii] = val
            elif p >= 0:
                oei[p, q] = val
                oei[q, p] = val
            else:
                ecore = val

    # Compute h1_thc = oei - 0.5 * sum_r (pr|rq) directly from packed h2_lower (float32 -> float64)
    # Match reference.py exactly: tei holds float32 values expanded to float64 before einsum!
    p_idx = np.empty((n, n), dtype=np.int64)
    for p in range(n):
        for q in range(n):
            p_idx[p, q] = pair_idx(p, q)
    # sum_r h2_lower[p_idx[p, r], p_idx[r, q]]
    exchange = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        pr = p_idx[:, r]
        rq = p_idx[r, :]
        exchange += h2_lower[np.ix_(pr, rq)].astype(np.float64)
    h1_thc = oei - 0.5 * exchange

    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], n), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))

    np.savez(
        CACHE_PATH,
        h2_lower=h2_lower,
        oei=oei,
        h1_thc=h1_thc,
        S=S,
        beta_1=np.array(beta_1, dtype=np.float64),
        ecore=np.array(ecore, dtype=np.float64),
    )
    return {
        "h2_lower": h2_lower, "oei": oei, "h1_thc": h1_thc,
        "S": S, "beta_1": np.array(beta_1), "ecore": np.array(ecore),
    }


def make_M_pack(h2_lower: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact weighted 2926x2926 symmetric target M_pack so ||Y^T Y - M_pack||_F == error_2."""
    n = ORBITALS
    rows, cols = np.tril_indices(n)
    mu = np.where(rows == cols, 1.0, math.sqrt(2.0))
    diag_pairs = np.array([pair_idx(i, i) for i in range(n)], dtype=np.int64)
    s_lower = S[rows, cols]

    M = h2_lower.astype(np.float64)
    # Add 0.5 * (S (x) I + I (x) S): M[pair(p,q), pair(r,r)] += 0.5 * S[p,q] and transpose
    M[:, diag_pairs] += 0.5 * s_lower[:, None]
    M[diag_pairs, :] += 0.5 * s_lower[None, :]
    M *= mu[:, None]
    M *= mu[None, :]
    return M, mu, rows, cols


def main() -> None:
    print("Building/loading packed FeMoCo cache...", flush=True)
    data = build_or_load_packed_cache()
    h2_lower = data["h2_lower"]
    h1_thc = data["h1_thc"]
    S = data["S"]
    beta_1 = float(data["beta_1"])
    ecore = float(data["ecore"])

    M_pack, mu, rows, cols = make_M_pack(h2_lower, S)
    del h2_lower
    gc.collect()

    frob_M = float(np.linalg.norm(M_pack))
    print(f"Loaded FeMoCo76o113e: ||M_pack||_F = {frob_M:.6f} Ha, ecore = {ecore:.6f}, beta_1 = {beta_1:.6f}")

    # 1. Exact eigendecomposition of M_pack (2926x2926)
    evals, evecs = np.linalg.eigh(M_pack)
    # Sort descending by eigenvalue
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    n_pos = int(np.sum(evals > 0))
    n_neg = int(np.sum(evals < 0))
    neg_frob = float(np.sqrt(np.sum(evals[evals < 0] ** 2)))
    print(f"M_pack spectrum: {n_pos} positive, {n_neg} negative, min_eval={evals[-1]:.6e}, max_eval={evals[0]:.6e}, neg_frob={neg_frob*1e3:.4f} mHa")

    # Exact PSD rank-K lower bound (Eckart-Young for sum_k x_k x_k^T!)
    # Note: because Y^T Y is PSD, the best rank-K PSD approximation keeps ONLY positive eigenvalues!
    pos_evals = np.maximum(evals, 0.0)
    psd_tails = {}
    print("\n=== EXACT ECKART-YOUNG PSD RANK-K LOWER BOUND ON e2 (mHa) ===")
    for K in [200, 250, 280, 285, 290, 295, 300, 320, 340, 360, 380, 405, 420, 450, 500]:
        rem = np.sum(pos_evals[K:] ** 2) + np.sum(evals[evals < 0] ** 2)
        err_mha = float(np.sqrt(rem) * 1e3)
        psd_tails[str(K)] = round(err_mha, 4)
        print(f"  Rank K={K:>3}: exact PSD floor e2 >= {err_mha:8.4f} mHa  (lambda_K = {pos_evals[K-1]:.6e})")

    # 2. Check NON-SYMMETRIC / ASYMMETRIC / SIGNED-WEIGHT bounds!
    # Wait: in dfthc_math.py, X^(rho c) = sum_b w_b u_b u_b^T is SYMMETRIC and H2 = sum_{rho,c} X (x) X is PSD!
    # Wait: CAN w_b be negative? YES! Each X^(rho c) is indefinite symmetric, so X (x) X is STILL PSD in (pq, rs)!
    # What is the EXACT spectral rank of each eigenvector V_k reshaped to 76x76?
    print("\n=== ORBITAL-SPACE MATRIX RANK & VERONESE STRUCTURE OF TOP EIGENVECTORS OF M_pack ===")
    eff_ranks = []
    for k in [0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 400]:
        v = evecs[:, k] / mu
        mat = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
        mat[rows, cols] = v
        mat[cols, rows] = v
        s = np.linalg.svd(mat, compute_uv=False)
        s_norm = s / np.linalg.norm(s)
        ipr = float(1.0 / np.sum(s_norm ** 4))
        r99 = int(np.searchsorted(np.cumsum(s_norm ** 2), 0.99) + 1)
        r999 = int(np.searchsorted(np.cumsum(s_norm ** 2), 0.999) + 1)
        eff_ranks.append({"k": k, "eval": float(evals[k]), "s_max": float(s[0]), "ipr_sv": round(ipr, 2), "r99": r99, "r999": r999})
        print(f"  eig {k:>3}: lam={evals[k]:9.5f}  sv_IPR={ipr:5.2f}  rank_99%={r99:>2}/76  rank_99.9%={r999:>2}/76")

    # 3. Direct Algebraic Geometry / THC Basis Test:
    # Build an optimal THC / pivoted-Cholesky / orbital-eigenvector pool of unit vectors u_b in R^76
    # and measure the EXACT linear-projection error ||M_pack - P_V M_pack P_V||_F for R=1 (single Veronese secant plane of dim B)!
    # How? If u_1..u_B are chosen, the subspace V = span{mu * pack(u_b u_b^T)} has dim <= B.
    # For ANY single group R=1 with basis size B and arbitrary C >= B, the EXACT minimum error_2 achievable
    # by that basis U is ||M_pack - P_V M_pack P_V||_F (for PSD M_pack, wait: exact best PSD in V is P_V M_pack^+ P_V)!
    print("\n=== VERONESE SECANT VARIETY CAPACITY: R=1 SINGLE-BASIS SUBSPACE ERROR vs B ===")
    # Generate candidate unit vectors from:
    # (a) eigenvectors of the top 300 M_pack eigenmatrices (76*300 = 22,800 natural orbital-pair directions!)
    # Use pivoted QR / greedy residual projection on the top-405 weighted eigenbasis L = evecs[:, :405] * sqrt(evals[:405])
    L405 = evecs[:, :405] * np.sqrt(pos_evals[:405])[None, :]  # (2926, 405), ~9.5 MB
    # Check baseline error of L405
    e2_405 = float(np.sqrt(np.sum(pos_evals[405:] ** 2) + np.sum(evals[evals < 0] ** 2)) * 1e3)
    print(f"  Target L405 baseline floor = {e2_405:.4f} mHa")

    # Build a rich candidate pool of 2,500 unit vectors in R^76 from top eigenmatrices of M_pack + random spherical
    rng = np.random.default_rng(42)
    cand_u = []
    # Standard basis e_i
    for i in range(ORBITALS):
        e = np.zeros(ORBITALS)
        e[i] = 1.0
        cand_u.append(e)
    # Eigenvectors of top 30 eigenmatrices of M_pack (30 * 76 = 2280 vectors)
    for k in range(30):
        v = evecs[:, k] / mu
        mat = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
        mat[rows, cols] = v
        mat[cols, rows] = v
        ev_m, vec_m = np.linalg.eigh(mat)
        # take top 50 by |eigenvalue|
        top_idx = np.argsort(np.abs(ev_m))[::-1][:50]
        for idx_m in top_idx:
            cand_u.append(vec_m[:, idx_m])
    # Plus eigenvectors of random linear combinations of top-100 M_pack eigenmatrices (probing full Veronese!)
    for _ in range(25):
        coeffs = rng.normal(size=100) * np.sqrt(pos_evals[:100])
        v = (evecs[:, :100] @ coeffs) / mu
        mat = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
        mat[rows, cols] = v
        mat[cols, rows] = v
        ev_m, vec_m = np.linalg.eigh(mat)
        top_idx = np.argsort(np.abs(ev_m))[::-1][:40]
        for idx_m in top_idx:
            cand_u.append(vec_m[:, idx_m])
    cand_U = np.array(cand_u, dtype=np.float64)  # (~2576, 76)
    cand_U /= np.linalg.norm(cand_U, axis=1, keepdims=True)
    # Pack u u^T -> (M_cand, 2926) in float32 (~30 MB, in-place BLAS sger -> < 2s!)
    from scipy.linalg.blas import sger
    R_cand = np.asfortranarray(((cand_U[:, rows] * cand_U[:, cols]) * mu[None, :]).astype(np.float32))
    L_rem = L405.astype(np.float32)
    print(f"  Candidate pool: {cand_U.shape[0]} Veronese points (R_cand float32 {R_cand.nbytes/1e6:.1f} MB)")

    r1_results = {}
    cap_frob2 = 0.0
    m_frob2 = frob_M ** 2
    checkpoints = [63, 76, 95, 105, 127, 135, 158, 189, 237, 255, 316, 400, 474, 600, 750, 948]
    max_B = max(checkpoints)
    Q_mat = np.zeros((2926, max_B), dtype=np.float64)  # 22 MB
    S_mat = R_cand @ L_rem  # ONE SGEMM! (N_cand x 405)
    rn2 = np.sum(R_cand ** 2, axis=1).astype(np.float64)
    for step in range(max_B):
        scores = np.sum(S_mat.astype(np.float64) ** 2, axis=1) / np.maximum(rn2, 1e-12)
        scores[rn2 < 1e-6] = -1.0
        best = int(np.argmax(scores))
        q = R_cand[best].astype(np.float64)
        # Re-orthogonalize against Q_mat[:, :step] in float64 for exactness
        if step > 0:
            coeff_re = Q_mat[:, :step].T @ q
            q = q - Q_mat[:, :step] @ coeff_re
        q /= np.linalg.norm(q)
        Q_mat[:, step] = q

        # Exact M_pack energy gain (float64)
        mq = M_pack @ q
        if step > 0:
            cross = Q_mat[:, :step].T @ mq
            cap_frob2 += 2.0 * float(np.dot(cross, cross)) + float(np.dot(q, mq)) ** 2
        else:
            cap_frob2 += float(np.dot(q, mq)) ** 2

        q32 = q.astype(np.float32)
        dots = R_cand @ q32  # (N_cand,)
        # In-place BLAS rank-1 update: R_cand -= outer(dots, q32)
        sger(-1.0, dots, q32, a=R_cand, overwrite_a=1)
        rn2 = np.maximum(rn2 - dots.astype(np.float64) ** 2, 0.0)
        qL = q32 @ L_rem  # (405,)
        L_rem -= np.outer(q32, qL)
        S_mat -= np.outer(dots, qL)

        b_cur = step + 1
        if b_cur in checkpoints:
            e2_cur = math.sqrt(max(m_frob2 - cap_frob2, 0.0)) * 1e3
            r1_results[str(b_cur)] = round(e2_cur, 4)
            print(f"  R=1 greedy Veronese B={b_cur:>3}: ||M - P_Q M P_Q||_F = {e2_cur:8.4f} mHa")

    del R_cand, S_mat, Q_mat, L_rem
    gc.collect()

    # 4. NOW CHECK LOW-R 10-BIT SHAPES IN SpinFreeData_V1 (R=1..15, A<=1024, RC~405)!
    print("\n=== LOW-R 10-BIT CLIFF SHAPES (A <= 1024, R*C ~ 405) IN SpinFreeData_V1 ===")
    low_r_shapes = [
        (1, 948, 405), (2, 474, 202), (3, 316, 135), (4, 237, 101),
        (5, 189, 81), (6, 158, 68), (7, 135, 58), (8, 118, 50),
        (9, 105, 45), (10, 94, 41), (12, 79, 34), (15, 63, 27),
        (6, 127, 68), (7, 127, 58), (8, 127, 50), (9, 127, 45),
    ]
    lam_ref = 46.862097
    low_r_rows = []
    for (R, B, C) in low_r_shapes:
        for brot in (7, 6):
            m = SpinFreeData_V1(R=R, B=B, C=C, N=ORBITALS, chi=10, beta=brot)
            t_out, t_in, t_giv = m.outer_state_prep(), m.inner_state_prep(), m.givens_rotations()
            oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
            J = 5
            A = ORBITALS + R * B
            sel = (A - 1).bit_length()
            q_tot = oq["persistent"] + iq["persistent"] + J * brot + max(oq["temporary"], iq["temporary"])
            t_heur = t_out + t_in + t_giv
            b2 = math.ceil(math.log2(B)) + 11
            k2 = m.find_qroam_size_to_minimize_global_temp_ancilla(b2)
            fix = lam_ref * t_heur * q_tot / 1e6
            ccx175 = 0.5 * (175e6 / (lam_ref * q_tot) - t_heur)
            low_r_rows.append({"R": R, "B": B, "C": C, "brot": brot, "A": A, "sel": sel, "k2": k2, "Q": q_tot, "T_heur": t_heur, "FixedM": round(fix, 2), "ccx175": round(ccx175, 1)})
            if brot == 7:
                print(f"  ({R:>2},{B:>3},{C:>3}) RC={R*C:>3} A={A:>4}({sel:>2}b) k2={k2} Q={q_tot:>3} T_heur={t_heur:>5} Fixed@46.86={fix:>6.2f}M ccx<175={ccx175:>7.1f}")

    # 5. EXACT SOS / lambda_eff ALGEBRAIC GEOMETRY AUDIT!
    print("\n=== EXACT SOS / lambda_eff ALGEBRAIC GEOMETRY AUDIT ON FeMoCo76o113e ===")
    # Evaluate exact baseline constants from official FCIDUMP + fixed shifts
    # Note: h1_base = H1_THC - (eta/2) S + beta_1 I
    h1_base = h1_thc - 0.5 * ELECTRONS * S + beta_1 * np.eye(ORBITALS)
    evals_h1_base = np.linalg.eigvalsh(h1_base)
    C0 = UPPER_ENERGY - ecore + ELECTRONS * beta_1
    print(f"  E_upper = {UPPER_ENERGY:.6f}, ecore = {ecore:.6f}, eta*beta_1 = {ELECTRONS * beta_1:.6f}")
    print(f"  Constant C0 = E_upper - ecore + eta*beta_1 = {C0:.6f} Ha")
    print(f"  h1_base (W=0): Tr={np.sum(evals_h1_base):.6f}, sum|lam|={np.sum(np.abs(evals_h1_base)):.6f}, "
          f"2*sum(lam<0)={2*np.sum(-evals_h1_base[evals_h1_base<0]):.6f}, 2*sum(lam>0)={2*np.sum(evals_h1_base[evals_h1_base>0]):.6f}")

    # Load sample_submission/dfthcsos/submission.npz to check exact baseline Lambda, E_SOS, E_gap, lambda_eff
    sample_npz = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\sample_submission\dfthcsos\submission.npz")
    with np.load(sample_npz, allow_pickle=False) as sd:
        u_s = np.array(sd["U"], dtype=np.float64)
        w_s = np.array(sd["W"], dtype=np.float64)
        h2i_s = np.array(sd["H2_I"], dtype=np.float64)
    W_s = h2i_s - np.sum(w_s, axis=1)
    # Reconstruct X for sample submission
    u_s = u_s / np.linalg.norm(u_s, axis=2, keepdims=True)
    # Build WX = sum_{rc} W_{rc} X_{rc} without allocating full (R,C,N,N)
    # W_eff_{rb} = sum_c W_{rc} w_{rbc}
    W_eff = np.einsum("rc,rbc->rb", W_s, w_s)
    WX_s = np.einsum("rb,rbp,rbq->pq", W_eff, u_s, u_s)
    h1_p_s = h1_base - WX_s
    ev_s = np.linalg.eigvalsh(h1_p_s)
    lam1_s = float(np.sum(np.abs(ev_s)))
    s_rc = np.sum(w_s, axis=1)
    a_rc = np.sum(np.abs(w_s), axis=1)
    lam2_s = float(0.25 * np.sum((np.abs(W_s + s_rc) + a_rc) ** 2))
    Lam_s = lam1_s + lam2_s
    e_sos_s = ecore - ELECTRONS * beta_1 - (lam1_s - float(np.sum(ev_s))) - 0.5 * float(np.sum(W_s ** 2))
    egap_s = UPPER_ENERGY - e_sos_s
    leff_s = math.sqrt(egap_s * (2.0 * Lam_s - egap_s))
    print(f"  Sample baseline (cont): Lambda1={lam1_s:.4f}, Lambda2={lam2_s:.4f}, Lambda={Lam_s:.4f}, "
          f"E_gap={egap_s:.6f}, 2*Lam-E_gap={2*Lam_s - egap_s:.4f}, lambda_eff={leff_s:.6f}")

    # Test EXACT algebraic behavior of lambda_eff(alpha) when scaling / adding a dummy shift W_0
    # Wait: test TWO distinct legal mechanisms:
    # Mechanism A: Exact lower bound on Lambda2 for ANY valid factorization of M_pack (nuclear norm / L1-L2 Cauchy-Schwarz!)
    # Mechanism B: What happens when we vary W_{rc} (which DOES NOT affect error_2 at all!)?
    # Check 2*Lambda - E_gap = 2*sum_{lam_j > 0} lam_j + 0.5 * sum_{rc} [ (|W + s| + a)^2 - W^2 ] - C0
    term_pos_eig = 2.0 * float(np.sum(ev_s[ev_s > 0]))
    term_w2 = 0.5 * float(np.sum((np.abs(W_s + s_rc) + a_rc) ** 2 - W_s ** 2))
    print(f"  EXACT identity check: 2*Lam - E_gap = {2*Lam_s - egap_s:.6f} vs "
          f"2*sum(lam>0)[{term_pos_eig:.6f}] + 0.5*sum[(|W+s|+a)^2 - W^2][{term_w2:.6f}] - C0[{C0:.6f}] = {term_pos_eig + term_w2 - C0:.6f}")

    # CHECK! What is the MINIMUM possible value of (|W+s|+a)^2 - W^2 over W in R?
    # Let's check for fixed (s, a) with a >= |s|:
    # Case s >= 0: if W <= -s, |W+s| = -W-s, so (-W-s+a)^2 - W^2 = 2(-W)(a-s) + (a-s)^2 >= (a-s)^2 + 2s(a-s) = a^2 - s^2!
    # Wait! At W = -s: (0 + a)^2 - s^2 = a^2 - s^2!
    # Wait! What if W in (-s, 0)? (s+W+a)^2 - W^2 = (a+s)^2 + 2(a+s)W, which DECREASES as W decreases to -s!
    # So the GLOBAL MINIMUM of (|W+s|+a)^2 - W^2 over ALL W in R is attained at W = -s, with value a^2 - s^2 >= 0!!
    # WAIT A SECOND!! CHECK THAT!!
    # For EVERY (r, c), min_{W in R} [ (|W+s|+a)^2 - W^2 ] = a^2 - s^2 >= 0 (attained at W = -s, i.e., w_B = W + s = 0)!!
    # AND AT W = -s (so w_B = 0):
    #   Lambda2 = 0.25 * sum a_{rc}^2  (4x SMALLER than w_B = s when all w_b >= 0!)
    #   WAIT A SECOND!! Check what W_s actually is in sample submission:
    #   In sample submission, what is min/max of W_s + s_rc?
    wB_s = W_s + s_rc
    print(f"  Sample baseline: ||W||_2^2={np.sum(W_s**2):.4f}, ||s||_2^2={np.sum(s_rc**2):.4f}, "
          f"||a||_2^2={np.sum(a_rc**2):.4f}, ||w_B||_2^2={np.sum(wB_s**2):.4f}, "
          f"0.25*sum(a^2)={0.25*np.sum(a_rc**2):.4f}, 0.5*sum(a^2-s^2)={0.5*np.sum(a_rc**2 - s_rc**2):.4f}")

    # WAIT A SECOND! What is the MINIMUM POSSIBLE Lambda_2 of ANY factorization of M_pack?!
    # Since X_{rc} = sum_b w_{rbc} u_b u_b^T, ||X_{rc}||_* (nuclear norm) <= sum_b |w_{rbc}| = a_{rc}!
    # And ||X_{rc}||_F <= ||X_{rc}||_* <= a_{rc}!
    # Wait: even sharper! For ANY symmetric X_{rc}:
    #   |Tr(X_{rc})| = |sum_b w_{rbc}| = |s_{rc}| <= ||X_{rc}||_* <= a_{rc}!
    # AND M_pack = sum_{rc} X_{rc} (x) X_{rc} implies:
    #   Tr(M_pack) = sum_{rc} ||X_{rc}||_F^2  (exact!)
    #   AND sum_{rc} a_{rc}^2 >= sum_{rc} ||X_{rc}||_*^2 >= sum_{rc} ||X_{rc}||_F^2 = Tr(M_pack)!!
    # WAIT: compute Tr(M_pack), nuclear-norm bound, AND the exact Cauchy-Schwarz bound on Lambda2!
    tr_M = float(np.trace(M_pack))
    # Even tighter: compute sum_k eval_k * ||V_k||_*^2? No, X_rc can be linear combos of V_k (orthogonal rotation!).
    # Wait: for ANY X_rc = sum_k Q_{rc, k} sqrt(eval_k) V_k:
    #   sum_{rc} ||X_{rc}||_F^2 = Tr(M_pack) = sum_k eval_k!
    #   And what is ||M_pack||_{1->inf} or sum_p (sum_q ...)?
    #   Let's compute Tr(M_pack) AND the trace-matrix T_{pq} = sum_r (pr|rq)? No, Tr_pair(M_pack) = sum_{p,q} M_{pq,pq} = Tr(M_pack)!
    #   Wait: also check the diagonal-trace contraction:
    #   sum_{rc} Tr(X_{rc})^2 = sum_{p,q} M_{pp, qq}!!
    diag_idx = np.array([pair_idx(i, i) for i in range(ORBITALS)], dtype=np.int64)
    M_diag_block = M_pack[np.ix_(diag_idx, diag_idx)]
    sum_trX_sq = float(np.sum(M_diag_block))  # = (1^T M_diag 1) = sum_{rc} (sum_p X_{rc,pp})^2 = sum_{rc} s_{rc}^2!!
    # WAIT A SECOND!! STOP EVERYTHING!!
    # sum_{rc} s_{rc}^2 = sum_{rc} (Tr(X_{rc}))^2 = sum_{p,q} (M_shifted)_{pp,qq} IS AN EXACT INVARIANT OF THE HAMILTONIAN!!
    # CHECK THAT IDENTITY ON sample_submission RIGHT NOW!!
    print(f"  EXACT INVARIANT CHECK:")
    print(f"    Tr(M_pack) = sum_rc ||X_rc||_F^2   = {tr_M:.6f}")
    print(f"    1^T M_diag 1 = sum_rc Tr(X_rc)^2   = {sum_trX_sq:.6f}  (sample sum s_rc^2 = {float(np.sum(s_rc**2)):.6f})")

    # Wait: by Cauchy-Schwarz on the rank-1 decomposition X_rc = sum_b w_b u_b u_b^T:
    #   a_rc = sum_b |w_b| >= ||X_rc||_* >= max(|Tr(X_rc)|, ||X_rc||_F)
    #   Even better: for ANY matrix X = X^+ - X^-, ||X||_* = Tr(X^+) + Tr(X^-), |Tr(X)| = |Tr(X^+) - Tr(X^-)|.
    #   What is sum_rc (|W_rc + s_rc| + a_rc)^2 / 4?
    #   At W = -s (if free), Lambda2 >= 0.25 * sum_rc a_rc^2 >= 0.25 * max(Tr(M_pack), sum_trX_sq)!
    #   At W = 0, Lambda2 = 0.25 * sum_rc (|s_rc| + a_rc)^2 >= sum_rc s_rc^2!
    #   HOLD ON! Look at sample_submission:
    #   sum_trX_sq = ~600? Let's see the printed value!
    #   AND what if W_rc is chosen to MINIMIZE lambda_eff subject to E_gap > 3.914898 and Lambda > 49.0?!
    #   Let's check BOTH:
    #   (1) Minimizing Lambda at E_gap = 3.914901 (the standard regime, E_gap << Lambda)
    #   (2) Checking if E_gap can EVER approach 2*Lambda (the SCORING_README warning!)
    #   From our exact identity:
    #     2*Lambda - E_gap = 2*sum(lam_j > 0) + 0.5*sum[(|W+s|+a)^2 - W^2] - C0
    #   Look at the sign of C0!! If C0 < 0, then since BOTH first terms are >= 0,
    #     2*Lambda - E_gap >= -C0 > 0 ALWAYS (IMPOSSIBLE to approach 0!!)!
    #   If C0 > 0, then 2*Lambda - E_gap CAN approach 0 IF 2*sum(lam_j>0) + 0.5*sum(a^2 - s^2) < C0!
    print(f"  CAN 2*Lambda - E_gap EVER APPROACH 0?")
    print(f"    C0 = {C0:.6f} Ha")
    print(f"    Lower bound on 0.5*sum[(|W+s|+a)^2 - W^2] = 0.5*sum(a^2 - s^2) >= 0")
    print(f"    Lower bound on 2*sum(lam_j > 0) >= 0")
    if C0 > 0:
        print(f"    WAIT! C0 > 0! Testing minimum achievable (2*Lambda - E_gap) on sample factorization...")
        # Test scaling W_s -> W_s - alpha * s_rc or W_s + alpha * X_direction
        for alpha in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0]:
            W_test = W_s + alpha * s_rc
            W_eff_t = np.einsum("rc,rbc->rb", W_test, w_s)
            WX_t = np.einsum("rb,rbp,rbq->pq", W_eff_t, u_s, u_s)
            ev_t = np.linalg.eigvalsh(h1_base - WX_t)
            l1 = float(np.sum(np.abs(ev_t)))
            l2 = float(0.25 * np.sum((np.abs(W_test + s_rc) + a_rc) ** 2))
            L = l1 + l2
            esos = ecore - ELECTRONS * beta_1 - (l1 - float(np.sum(ev_t))) - 0.5 * float(np.sum(W_test ** 2))
            eg = UPPER_ENERGY - esos
            rad = eg * (2.0 * L - eg)
            le = math.sqrt(rad) if (eg > 0 and rad > 0) else float("nan")
            print(f"    alpha={alpha:+4.1f}: Lam={L:8.3f} (L1={l1:7.3f}, L2={l2:7.3f}) E_gap={eg:9.4f} 2L-Eg={2*L-eg:9.4f} lam_eff={le:8.4f}")
    else:
        print(f"    C0 <= 0 -> 2*Lambda - E_gap >= {-C0:.6f} ALWAYS! Strictly impossible to collapse 2*Lambda - E_gap -> 0!")

    # Also test exact optimal Lambda_eff via optimizing W_rc on sample factorization (holding U, w fixed!)
    # Check what minimum lambda_eff is achievable by ONLY changing W_rc (with E_gap > 3.914898)
    # Note: for each (r, c), moving W_rc moves E_gap and Lambda smoothly!
    # Wait: what about the EXACT theoretical lower bound on Lambda2 for FeMoCo76o113e?
    # Compute the exact nuclear norm sum of the top-405 eigenmatrices of M_pack!
    nuc_sq_sum = 0.0
    for k in range(405):
        v = evecs[:, k] / mu
        mat = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
        mat[rows, cols] = v
        mat[cols, rows] = v
        sv = np.linalg.svd(mat, compute_uv=False)
        nuc_sq_sum += pos_evals[k] * float(np.sum(sv) ** 2)
    # Wait: that's for the eigenbasis itself (before O(405) rotation); what is the sum of ||X_rc||_*^2 in sample?
    print(f"\n  Spectral reference: sum_{{k<405}} eval_k * ||V_k||_*^2 = {nuc_sq_sum:.4f} (0.25x = {0.25*nuc_sq_sum:.4f})")
    print(f"  Hard Frob lower bound: 0.25 * Tr(M_pack) = {0.25*tr_M:.4f}, 0.25 * (1^T M_diag 1) = {0.25*sum_trX_sq:.4f}")
    print(f"  Compare sample Lambda2 = {lam2_s:.4f}, #48 Lambda = 290.27, guarded Lambda = ~282.3")

    peak_mb = peak_rss_mb()
    print(f"\nPeak OS Working Set RAM: {peak_mb:.1f} MB")

    summary = {
        "frob_M": frob_M,
        "n_pos": n_pos, "n_neg": n_neg, "neg_frob_mHa": round(neg_frob * 1e3, 4),
        "psd_tails_mHa": psd_tails,
        "eigenvector_ranks": eff_ranks,
        "r1_greedy_veronese_mHa": r1_results,
        "low_r_10bit_spinfree": low_r_rows,
        "sos_constants": {
            "C0": C0, "tr_M": tr_M, "sum_trX_sq": sum_trX_sq,
            "sample_Lambda": Lam_s, "sample_E_gap": egap_s, "sample_lambda_eff": leff_s,
            "eigenbasis_nuc_sq_sum": nuc_sq_sum,
        },
        "peak_ram_mb": round(peak_mb, 2),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
