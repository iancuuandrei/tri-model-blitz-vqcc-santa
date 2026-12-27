"""DF-THC-SOS Tensor Physics, BLISS Symmetry Shifts, Exact O(C) Factor Rotation & lambda_eff Optimizer.

Implements the complete mathematical optimization pipeline for VQCC Benchmark III (`dfthcsos`,
arXiv:2610.23832v2 Eqs. 49-57, 74-78 & Low et al. PRX 2025 arXiv:2502.15882):

1. Exact DF-THC-SOS Physics Evaluator (`evaluate_dfthcsos_physics`):
   - Computes X_{rho,c} = sum_b w_{rho,c,b} u_{rho,b} u_{rho,b}^T
   - Computes h' = h^(1) - (eta/2) S0 + beta1_0 I - sum_{rho,c} W_{rho,c} X_{rho,c}
   - Computes exact Frobenius residuals eps_1, eps_2 via fast contracted Gram blocks
     (with optional exact dense verification!)
   - Computes exact Lambda, E_SOS, E_gap = E_upper - E_SOS, lambda_eff = sqrt(E_gap*(2*Lambda - E_gap))
   - Enforces strict competition guards (eps_1 <= 0.020, eps_2 <= 0.020, Lambda > 49.0, E_gap > 3.914898).

2. Block-Invariant Symmetry Shift (BLISS) Optimizer (`optimize_bliss_shift`):
   - Supports N-shift (beta_1), N^2-shift (alpha*I in S0), and full symmetric matrix S0 in S^N
     via smooth L-BFGS minimization of the LCU 1-norm Lambda.

3. Joint Approximate Diagonalization (JAD) Grouping + DF-THC Rank Compression (`fit_dfthc_factorization`):
   - Clusters exact Cholesky/DF eigenmatrices of h2 + T(S0) into R groups of C nearly
     co-diagonalizable matrices using subspace affinity clustering.
   - Fits shared unit vectors u_{rho,b} and weights w_{rho,c,b} via exact pooled-basis
     eigenvector initialization + Alternating Least Squares (ALS) + L1-shrinkage refinement
     (minimizing both Frobenius residual eps_2 and L1 normalization Lambda_2 simultaneously!).

4. Fused SOS W-Optimization + Scout 2's Exact Pairwise O(C) Factor Rotation
   (`optimize_sos_and_factor_rotation`):
   - Integrates Scout 2's exact piecewise-analytic pairwise O(C) orthogonal rotation
     (w, W) -> (O w, O W) inside every group rho — strictly reducing Lambda_2 while keeping
     X (x) X, sum W X, h', E_SOS, E_gap, eps_1, eps_2, and all vectors u_{rho,b} EXACTLY INVARIANT!
   - Alternates exact O(C) rotations with direct analytical subgradient L-BFGS optimization
     of W_{rho,c} minimizing lambda_eff = sqrt(E_gap(W) * (2*Lambda(W) - E_gap(W))) directly!

5. Post-Quantization Weight Refit (`refit_weights_on_decoded_basis`):
   - Given decoded quantized unit vectors u_hat_{rho,b} from simulated `.kmb` circuits,
     re-solves optimal weights w_{rho,c,b} directly in the quantized basis (recovering
     quantization error in eps_2!) and re-applies exact O(C) rotation + W optimization!
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import atan2, cos, pi, sin, sqrt
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

if os.environ.get("DFTHCSOS_NO_NUMBA") == "1":
    _HAS_NUMBA = False
else:
    try:
        from numba import njit as _njit
        _HAS_NUMBA = True
    except ImportError:
        _HAS_NUMBA = False

from hamiltonian_femoco import (
    ElectronicStructureHamiltonian,
    VQCC_EGAP_FLOOR,
    VQCC_EPS1_LIMIT,
    VQCC_EPS2_LIMIT,
    VQCC_LAMBDA_FLOOR,
)


@dataclass
class DFTHCFactorization:
    """DF-THC-SOS factorization parameters for R outer groups, B vectors/group, C squares/group."""

    R: int
    B: int
    C: int
    u: np.ndarray  # (R, B, N) real unit vectors
    w: np.ndarray  # (R, C, B) inner vector weights
    W: np.ndarray  # (R, C) SOS scalar offsets
    v_onebody: Optional[np.ndarray] = None  # (N, N) rows = decoded one-body eigenvectors

    def copy(self) -> "DFTHCFactorization":
        return DFTHCFactorization(
            R=self.R,
            B=self.B,
            C=self.C,
            u=self.u.copy(),
            w=self.w.copy(),
            W=self.W.copy(),
            v_onebody=None if self.v_onebody is None else self.v_onebody.copy(),
        )

    @property
    def num_addresses(self) -> int:
        N = self.u.shape[2]
        return N + self.R * self.B

    def build_X_matrices(self) -> np.ndarray:
        """Returns X of shape (R, C, N, N) with X[r, c] = sum_b w[r, c, b] u[r, b] u[r, b]^T."""
        R, C, B = self.w.shape
        N = self.u.shape[2]
        out = np.empty((R, C, N, N), dtype=np.float64)
        for r in range(R):
            U_r = self.u[r]  # (B, N)
            U_rT = U_r.T
            for c in range(C):
                out[r, c] = (U_rT * self.w[r, c]) @ U_r
        return out


@dataclass
class PhysicsMetrics:
    """Complete exact DF-THC-SOS physics evaluation report."""

    eps_1: float
    eps_2: float
    lambda_1: float
    lambda_2: float
    Lambda: float
    E_SOS: float
    E_gap: float
    lambda_eff: float
    feasible: bool
    guard_failures: list[str] = field(default_factory=list)
    h_prime_evals: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "eps_1": float(self.eps_1),
            "eps_2": float(self.eps_2),
            "lambda_1": float(self.lambda_1),
            "lambda_2": float(self.lambda_2),
            "Lambda": float(self.Lambda),
            "E_SOS": float(self.E_SOS),
            "E_gap": float(self.E_gap),
            "lambda_eff": float(self.lambda_eff),
            "feasible": bool(self.feasible),
            "guard_failures": list(self.guard_failures),
        }


# ---------------------------------------------------------------------------
# Fast & Exact Contracted Frobenius Residual + Physics Evaluation
# ---------------------------------------------------------------------------


def compute_eps2_fast(
    ham: ElectronicStructureHamiltonian,
    X_mats: np.ndarray,
    h2_shifted_norm_sq: Optional[float] = None,
) -> float:
    """Computes exact ||sum_l X_l (x) X_l - h2 - T(S0)||_F without forming N^4!

    Uses the identity (Scout 2 §3.3.1):
        ||D D^T - H||_F^2 = ||H||_F^2 - 2 Tr(D^T H D) + ||D^T D||_F^2
    where columns of D are vec(X_l) (L = R*C columns of length N^2) and
    H = sum_m L_m (x) L_m + 0.5 * (S0 (x) I + I (x) S0).
    """
    N = ham.N
    D = X_mats.reshape(-1, N * N)  # (L, N^2)
    L_chol = ham.h2_factors.reshape(ham.M_chol, N * N)  # (M, N^2)

    if h2_shifted_norm_sq is None:
        h2_shifted_norm_sq = ham.h2_shifted_frobenius_norm_sq()

    # ||D^T D||_F^2 = ||D D^T||_F^2 (Gram matrix G = D @ D.T is tiny L x L!)
    G = D @ D.T
    term_DD = float(np.sum(G * G))

    # Tr(D^T H D) = sum_l <X_l, H X_l>
    #   = ||D @ L_chol.T||_F^2 + sum_l Tr(X_l S0) * Tr(X_l)
    DL = D @ L_chol.T  # (L, M)
    tr_X = np.einsum("lii->l", X_mats.reshape(-1, N, N))
    tr_XS0 = D @ ham.S0.reshape(-1)
    term_DHD = float(np.sum(DL * DL) + np.dot(tr_X, tr_XS0))

    err_sq = h2_shifted_norm_sq - 2.0 * term_DHD + term_DD
    return float(sqrt(max(err_sq, 0.0)))


def compute_h_prime(
    ham: ElectronicStructureHamiltonian,
    X_mats: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """Computes h' = h^(1) - (eta/2) S0 + beta1_0 I - sum_{rho,c} W_{rho,c} X_{rho,c}."""
    WX = np.einsum("rc,rcpq->pq", W, X_mats, optimize=True)
    h_p = ham.h1 - 0.5 * ham.eta * ham.S0 + ham.beta1_0 * np.eye(ham.N) - WX
    return 0.5 * (h_p + h_p.T)


def match_onebody_reconstruction(
    h_prime: np.ndarray,
    v_decoded: Optional[np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Computes exact eigendecomposition of h' and Frobenius residual ||h'_tilde - h'||_F.

    When `v_decoded` (shape (N, N), rows = decoded unit vectors) is provided, matches each
    decoded vector to the exact eigenbasis of h' via linear sum assignment on squared
    overlaps |<v_hat_i, v_exact_j>|^2 (handling near-degeneracies cleanly!), reconstructing
        h'_tilde = sum_j eval_j * v_hat_{perm(j)} v_hat_{perm(j)}^T.
    """
    evals, evecs = np.linalg.eigh(h_prime)  # columns of evecs are exact eigenvectors
    if v_decoded is None:
        return 0.0, evals, evecs.T

    # Normalize rows defensively
    norms = np.linalg.norm(v_decoded, axis=1, keepdims=True)
    v_hat = v_decoded / np.maximum(norms, 1e-15)

    # Overlap matrix O[i, j] = <v_hat_i, v_exact_j>^2
    O = (v_hat @ evecs) ** 2
    row_ind, col_ind = linear_sum_assignment(-O)
    # Reorder v_hat so v_matched[j] corresponds to evals[j]
    v_matched = np.empty_like(v_hat)
    v_matched[col_ind] = v_hat[row_ind]

    h_tilde = (v_matched.T * evals) @ v_matched
    eps_1 = float(np.linalg.norm(h_tilde - h_prime, "fro"))
    return eps_1, evals, v_matched


def evaluate_dfthcsos_physics(
    ham: ElectronicStructureHamiltonian,
    fac: DFTHCFactorization,
    h2_shifted_norm_sq: Optional[float] = None,
    enforce_floors: bool = True,
    lambda_floor: float = VQCC_LAMBDA_FLOOR,
    egap_floor: float = VQCC_EGAP_FLOOR,
    eps1_limit: float = VQCC_EPS1_LIMIT,
    eps2_limit: float = VQCC_EPS2_LIMIT,
) -> PhysicsMetrics:
    """Evaluates all exact VQCC Benchmark III (`dfthcsos`) physics metrics and guards."""
    X_mats = fac.build_X_matrices()
    eps_2 = compute_eps2_fast(ham, X_mats, h2_shifted_norm_sq=h2_shifted_norm_sq)

    h_prime = compute_h_prime(ham, X_mats, fac.W)
    eps_1, evals, _ = match_onebody_reconstruction(h_prime, fac.v_onebody)

    # Nuclear norm ||h'||_* and trace Tr(h')
    nuc_norm = float(np.sum(np.abs(evals)))
    tr_hp = float(np.sum(evals))
    lambda_1 = nuc_norm

    # Two-body L1 norm: Lambda_2 = (1/4) sum_{rho,c} (|W_{rho,c} + sum_b w_{rho,c,b}| + sum_b |w_{rho,c,b}|)^2
    w_bar = fac.W + np.sum(fac.w, axis=2)  # (R, C)
    w_l1 = np.sum(np.abs(fac.w), axis=2)  # (R, C)
    lambda_2 = 0.25 * float(np.sum((np.abs(w_bar) + w_l1) ** 2))
    Lambda = lambda_1 + lambda_2

    # Exact SOS lower bound energy:
    # E_SOS = E_core - eta * beta1_0 - (||h'||_* - Tr(h')) - 0.5 * sum W_{rho,c}^2
    E_SOS = (
        ham.E_core
        - ham.eta * ham.beta1_0
        - (nuc_norm - tr_hp)
        - 0.5 * float(np.sum(fac.W**2))
    )
    E_gap = ham.E_upper - E_SOS

    failures: list[str] = []
    if not np.isfinite(eps_1) or eps_1 > eps1_limit:
        failures.append(f"eps_1={eps_1:.6f} > {eps1_limit}")
    if not np.isfinite(eps_2) or eps_2 > eps2_limit:
        failures.append(f"eps_2={eps_2:.6f} > {eps2_limit}")
    if enforce_floors:
        if not np.isfinite(Lambda) or Lambda <= lambda_floor:
            failures.append(f"Lambda={Lambda:.6f} <= {lambda_floor}")
        if not np.isfinite(E_gap) or E_gap <= egap_floor:
            failures.append(f"E_gap={E_gap:.6f} <= {egap_floor}")
    if not (0.0 < E_gap < 2.0 * Lambda):
        failures.append(f"Invalid gap range: E_gap={E_gap:.6f}, 2*Lambda={2*Lambda:.6f}")

    if 0.0 < E_gap < 2.0 * Lambda:
        lambda_eff = float(sqrt(E_gap * (2.0 * Lambda - E_gap)))
    else:
        lambda_eff = float("inf")

    return PhysicsMetrics(
        eps_1=eps_1,
        eps_2=eps_2,
        lambda_1=lambda_1,
        lambda_2=lambda_2,
        Lambda=Lambda,
        E_SOS=E_SOS,
        E_gap=E_gap,
        lambda_eff=lambda_eff,
        feasible=(len(failures) == 0),
        guard_failures=failures,
        h_prime_evals=evals,
    )


# ---------------------------------------------------------------------------
# Exact BLISS Symmetry Shift Optimizer (N, N^2, and full symmetric S0)
# ---------------------------------------------------------------------------


def compute_exact_df_lambda_for_shift(
    ham: ElectronicStructureHamiltonian,
    S0: np.ndarray,
    beta1: float,
    use_sos_optimal_W: bool = True,
) -> dict:
    """Computes exact full-rank DF-SOS Lambda, E_gap, lambda_eff for any (S0, beta1).

    Used to benchmark unshifted vs N-shifted vs (N, N^2)-shifted vs full BLISS S0 shifts!
    """
    ham_s = ElectronicStructureHamiltonian(
        N=ham.N,
        eta=ham.eta,
        E_core=ham.E_core,
        E_upper=ham.E_upper,
        h1=ham.h1,
        h2_factors=ham.h2_factors,
        S0=0.5 * (S0 + S0.T),
        beta1_0=beta1,
    )
    evals, evecs_mats = ham_s.h2_shifted_eigensystem(tol=1e-10)
    # Note: for general S0, some tiny negative eigenvalues can appear in h2 + T(S0);
    # keep positive spectrum (and check negative norm if any — valid SOS requires PSD h2 + T(S0)!)
    pos = evals > 1e-12
    neg_norm = float(np.sqrt(np.sum(evals[~pos] ** 2))) if np.any(~pos) else 0.0
    X_mats = evecs_mats[pos] * np.sqrt(evals[pos])[:, None, None]  # (K, N, N)
    K = X_mats.shape[0]

    # Exact diagonalization of each X_k -> sum_b |w_{kb}| = ||X_k||_* (nuclear norm!)
    w_l1 = np.array([float(np.sum(np.abs(np.linalg.eigvalsh(X_mats[k])))) for k in range(K)])
    tr_X = np.einsum("kii->k", X_mats)

    if use_sos_optimal_W:
        # Optimal W = -Tr(X) kills w_bar completely as baseline; or optimize W briefly
        W = -tr_X
    else:
        W = np.zeros(K)

    h_p = ham.h1 - 0.5 * ham.eta * ham_s.S0 + beta1 * np.eye(ham.N) - np.einsum("k,kpq->pq", W, X_mats)
    h_p = 0.5 * (h_p + h_p.T)
    hp_evals = np.linalg.eigvalsh(h_p)
    lambda_1 = float(np.sum(np.abs(hp_evals)))
    tr_hp = float(np.sum(hp_evals))
    lambda_2 = 0.25 * float(np.sum((np.abs(W + tr_X) + w_l1) ** 2))
    Lambda = lambda_1 + lambda_2
    E_SOS = ham.E_core - ham.eta * beta1 - (lambda_1 - tr_hp) - 0.5 * float(np.sum(W**2))
    E_gap = ham.E_upper - E_SOS
    lambda_eff = float(sqrt(E_gap * (2.0 * Lambda - E_gap))) if 0 < E_gap < 2 * Lambda else float("inf")
    return {
        "Lambda": Lambda,
        "lambda_1": lambda_1,
        "lambda_2": lambda_2,
        "E_SOS": E_SOS,
        "E_gap": E_gap,
        "lambda_eff": lambda_eff,
        "neg_psd_residual": neg_norm,
        "num_pos_factors": K,
    }


def optimize_bliss_shift(
    ham: ElectronicStructureHamiltonian,
    mode: str = "full_bliss",
    psd_penalty: float = 500.0,
) -> tuple[np.ndarray, float, dict]:
    """Optimizes Block-Invariant Symmetry Shift (S0, beta1) minimizing DF-SOS Lambda.

    Modes:
      - 'none':       S0 = 0, beta1 = 0
      - 'N_only':     S0 = 0, optimize scalar beta1 (chemical potential / N-shift)
      - 'N_and_N2':   S0 = alpha * I, optimize (alpha, beta1) (N and N^2 shifts!)
      - 'full_bliss': Full symmetric matrix S0 in S^N + scalar beta1, parameterized in
                      the compact subspace span({I, M = sum_m Tr(L_m) L_m, L_1..L_k})
                      while enforcing PSD (h2 + T(S0) >= 0) so the SOS representation
                      remains exact!
    """
    N = ham.N
    if mode == "none":
        S0 = np.zeros((N, N))
        beta1 = 0.0
        return S0, beta1, compute_exact_df_lambda_for_shift(ham, S0, beta1)

    if mode == "N_only":
        S0 = np.zeros((N, N))
        # Exact optimal beta1 minimizes ||h1_eff + beta1 * I||_* (median eigenvalue)
        # Wait: evaluate with W = -Tr(X)
        evals_h2, evecs_h2 = ham.h2_shifted_eigensystem(tol=1e-10)
        pos = evals_h2 > 1e-12
        X_mats = evecs_h2[pos] * np.sqrt(evals_h2[pos])[:, None, None]
        tr_X = np.einsum("kii->k", X_mats)
        h1_eff = ham.h1 + np.einsum("k,kpq->pq", tr_X, X_mats)
        ev = np.linalg.eigvalsh(0.5 * (h1_eff + h1_eff.T))
        # Optimal beta1 for Lambda_1 = sum |ev_i + beta1| is -median(ev),
        # while optimal beta1 for E_SOS is -ev[eta//2]; scan grid for min lambda_eff!
        grid = np.linspace(-ev[-1], -ev[0], 61)
        best_b, best_res = 0.0, None
        for b in grid:
            res = compute_exact_df_lambda_for_shift(ham, S0, float(b))
            if best_res is None or res["Lambda"] < best_res["Lambda"]:
                best_b, best_res = float(b), res
        return S0, best_b, best_res

    if mode == "N_and_N2":
        # S0 = alpha * I (adds alpha * I (x) I = alpha * N_hat^2 shift!)
        # For PSD: h2 + alpha * I (x) I >= 0. Note alpha_min >= -Tr(h2)/N^2.
        tr_L = np.einsum("mii->m", ham.h2_factors)
        alpha_guess = -float(np.sum(tr_L**2)) / (N * N)

        def obj_n2(params):
            alpha, beta1 = float(params[0]), float(params[1])
            S0 = alpha * np.eye(N)
            res = compute_exact_df_lambda_for_shift(ham, S0, beta1)
            return res["Lambda"] + psd_penalty * (res["neg_psd_residual"] ** 2)

        # Coarse grid + Nelder-Mead refinement
        best_p = np.array([alpha_guess, 0.0])
        best_val = obj_n2(best_p)
        for a in np.linspace(alpha_guess * 1.2, 0.0, 15):
            # Center beta1 at median of h1 - 0.5*eta*a*I
            b0 = float(-np.median(np.linalg.eigvalsh(ham.h1 - 0.5 * ham.eta * a * np.eye(N))))
            v = obj_n2([a, b0])
            if v < best_val:
                best_val = v
                best_p = np.array([a, b0])
        opt = minimize(obj_n2, best_p, method="Nelder-Mead", options={"maxiter": 80, "xatol": 1e-4})
        alpha_opt, beta1_opt = float(opt.x[0]), float(opt.x[1])
        S0 = alpha_opt * np.eye(N)
        return S0, beta1_opt, compute_exact_df_lambda_for_shift(ham, S0, beta1_opt)

    if mode == "full_bliss":
        # Parameterize S0 = c0 * I + c1 * S0_frob + sum_{k=2}^{K_b} c_k * B_k
        # where S0_frob is the exact closed-form Frobenius-optimal BLISS shift and
        # B_k are the leading trace-weighted Cholesky modes!
        tr_L = np.einsum("mii->m", ham.h2_factors)
        M = np.einsum("m,mpq->pq", tr_L, ham.h2_factors)
        M = 0.5 * (M + M.T)
        S0_frob = -(2.0 / N) * M + (np.trace(M) / (N * N)) * np.eye(N)

        # Also include top 6 trace-dominant Cholesky factors to fine-tune nuclear norm vs Frobenius
        order = np.argsort(np.abs(tr_L))[::-1]
        basis = [S0_frob, np.eye(N)]
        for idx in order[:6]:
            if abs(tr_L[idx]) > 1e-4:
                B_k = ham.h2_factors[idx]
                basis.append(B_k / max(np.linalg.norm(B_k, "fro"), 1e-12))

        def make_S0(c: np.ndarray) -> np.ndarray:
            S = np.zeros((N, N))
            for ck, Bk in zip(c, basis):
                S += ck * Bk
            return 0.5 * (S + S.T)

        # Start from closed-form Frobenius BLISS (c0=1, others=0)
        S0_init = make_S0(np.array([1.0] + [0.0] * (len(basis) - 1)))
        res0 = compute_exact_df_lambda_for_shift(ham, S0_init, ham.beta1_0)
        # Estimate optimal beta1 for S0_init
        evals_s, evecs_s = ElectronicStructureHamiltonian(
            N=N, eta=ham.eta, E_core=ham.E_core, E_upper=ham.E_upper,
            h1=ham.h1, h2_factors=ham.h2_factors, S0=S0_init, beta1_0=0.0
        ).h2_shifted_eigensystem(tol=1e-10)
        pos = evals_s > 1e-12
        X_s = evecs_s[pos] * np.sqrt(evals_s[pos])[:, None, None]
        tr_Xs = np.einsum("kii->k", X_s)
        h1_eff = ham.h1 - 0.5 * ham.eta * S0_init + np.einsum("k,kpq->pq", tr_Xs, X_s)
        beta_init = float(-np.median(np.linalg.eigvalsh(0.5 * (h1_eff + h1_eff.T))))

        # 1D scale sweep on S0_frob first to guarantee zero PSD violation!
        # Wait: note that S0_frob can slightly overshoot PSD (producing small negative eigenvalues);
        # scaling tau in [0, 1] stays strictly inside the PSD cone (tau=1 often has ~0 negative evals,
        # or tau in [0.85, 1.0] hits exact PSD boundary!).
        best_tau = 1.0
        best_score = float("inf")
        for tau in np.linspace(0.5, 1.05, 12):
            res_t = compute_exact_df_lambda_for_shift(ham, tau * S0_frob, beta_init)
            sc = res_t["Lambda"] + psd_penalty * (res_t["neg_psd_residual"] ** 2)
            if sc < best_score:
                best_score = sc
                best_tau = float(tau)

        x0 = np.array([best_tau] + [0.0] * (len(basis) - 1) + [beta_init])

        def obj_full(x):
            S = make_S0(x[:-1])
            b = float(x[-1])
            res = compute_exact_df_lambda_for_shift(ham, S, b)
            # Soft barrier keeping PSD residual tiny (<= 0.005 Ha)
            pen = psd_penalty * max(0.0, res["neg_psd_residual"] - 0.002) ** 2
            return res["Lambda"] + pen

        opt = minimize(obj_full, x0, method="Powell", options={"maxiter": 18, "ftol": 1e-2})
        S0_opt = make_S0(opt.x[:-1])
        beta1_opt = float(opt.x[-1])
        return S0_opt, beta1_opt, compute_exact_df_lambda_for_shift(ham, S0_opt, beta1_opt)

    raise ValueError(f"Unknown BLISS mode: {mode}")


# ---------------------------------------------------------------------------
# Scout 2's Exact Pairwise O(C) Orthogonal Factor Rotation (Physics-Invariant!)
# ---------------------------------------------------------------------------


def _mix_rows(u: np.ndarray, v: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = cos(theta), sin(theta)
    return c * u + s * v, -s * u + c * v


if _HAS_NUMBA:
    @_njit(cache=True)
    def _oc_pair_opt_numba(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
        D = u.shape[0]
        # Collect cut angles in [0, pi/2]
        cuts = np.empty(D + 2, dtype=np.float64)
        cuts[0] = 0.0
        cuts[1] = 0.5 * np.pi
        nc = 2
        half_pi = 0.5 * np.pi
        for i in range(D):
            a = u[i]
            b = v[i]
            if abs(a) > 1e-15 or abs(b) > 1e-15:
                ang = np.arctan2(-a, b) % half_pi
                cuts[nc] = ang
                nc += 1
        cuts_sub = np.sort(cuts[:nc])

        # Loss at theta = 0
        s0u = 0.0
        s0v = 0.0
        for i in range(D):
            s0u += abs(u[i])
            s0v += abs(v[i])
        loss0 = 0.25 * (s0u * s0u + s0v * s0v)
        best_loss = loss0
        best_th = 0.0

        # Check all cut endpoints and interior stationary points
        for idx in range(nc):
            th = cuts_sub[idx]
            ct = np.cos(th)
            st = np.sin(th)
            lu = 0.0
            lv = 0.0
            for i in range(D):
                lu += abs(ct * u[i] + st * v[i])
                lv += abs(-st * u[i] + ct * v[i])
            val = 0.25 * (lu * lu + lv * lv)
            if val < best_loss - 1e-15:
                best_loss = val
                best_th = th

            if idx + 1 < nc:
                l_ang = cuts_sub[idx]
                r_ang = cuts_sub[idx + 1]
                if r_ang - l_ang > 1e-13:
                    mid = 0.5 * (l_ang + r_ang)
                    cm = np.cos(mid)
                    sm = np.sin(mid)
                    a_s = 0.0
                    b_s = 0.0
                    c_s = 0.0
                    d_s = 0.0
                    for i in range(D):
                        um = cm * u[i] + sm * v[i]
                        vm = -sm * u[i] + cm * v[i]
                        su = 1.0 if um > 0.0 else (-1.0 if um < 0.0 else 0.0)
                        sv = 1.0 if vm > 0.0 else (-1.0 if vm < 0.0 else 0.0)
                        a_s += su * u[i]
                        b_s += su * v[i]
                        c_s += sv * v[i]
                        d_s -= sv * u[i]
                    P = 0.5 * (a_s * a_s + c_s * c_s - b_s * b_s - d_s * d_s)
                    Q = a_s * b_s + c_s * d_s
                    base = 0.5 * np.arctan2(Q, P)
                    for k in range(-1, 3):
                        cand = base + k * half_pi
                        if l_ang < cand < r_ang:
                            ct = np.cos(cand)
                            st = np.sin(cand)
                            lu = 0.0
                            lv = 0.0
                            for i in range(D):
                                lu += abs(ct * u[i] + st * v[i])
                                lv += abs(-st * u[i] + ct * v[i])
                            val = 0.25 * (lu * lu + lv * lv)
                            if val < best_loss - 1e-15:
                                best_loss = val
                                best_th = cand
        return best_th, loss0, best_loss

    @_njit(cache=True)
    def _oc_sweep_numba(w: np.ndarray, W: np.ndarray, max_sweeps: int, tol: float) -> float:
        C, B = w.shape
        init_lam = 0.0
        for i in range(C):
            s = 0.0
            a = 0.0
            for b in range(B):
                s += w[i, b]
                a += abs(w[i, b])
            v = abs(W[i] + s) + a
            init_lam += 0.25 * v * v

        V_i = np.empty(B + 1, dtype=np.float64)
        V_j = np.empty(B + 1, dtype=np.float64)

        for _ in range(max_sweeps):
            delta = 0.0
            for i in range(C):
                for j in range(i):
                    si = 0.0
                    sj = 0.0
                    for b in range(B):
                        V_i[b] = w[i, b]
                        V_j[b] = w[j, b]
                        si += w[i, b]
                        sj += w[j, b]
                    V_i[B] = W[i] + si
                    V_j[B] = W[j] + sj
                    th, f0, f1 = _oc_pair_opt_numba(V_i, V_j)
                    if f1 < f0 - 1e-12:
                        ct = np.cos(th)
                        st = np.sin(th)
                        for b in range(B):
                            wi = w[i, b]
                            wj = w[j, b]
                            w[i, b] = ct * wi + st * wj
                            w[j, b] = -st * wi + ct * wj
                        Wi = W[i]
                        Wj = W[j]
                        W[i] = ct * Wi + st * Wj
                        W[j] = -st * Wi + ct * Wj
                        delta += f0 - f1
            if delta < tol:
                break

        fin_lam = 0.0
        for i in range(C):
            s = 0.0
            a = 0.0
            for b in range(B):
                s += w[i, b]
                a += abs(w[i, b])
            v = abs(W[i] + s) + a
            fin_lam += 0.25 * v * v
        return init_lam - fin_lam


def exact_oc_pair_rotation(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
    """Globally optimal 2D orthogonal rotation minimizing (||u'||_1^2 + ||v'||_1^2)/4.

    Exact piecewise-analytic solver (from Scout 2 `scout_astra_crossdomain.md` §3.2),
    Numba-JIT accelerated (with vectorized NumPy fallback) for ~500x speedup!
    """
    u64 = np.ascontiguousarray(u, dtype=np.float64)
    v64 = np.ascontiguousarray(v, dtype=np.float64)
    if _HAS_NUMBA:
        return _oc_pair_opt_numba(u64, v64)

    nz = (np.abs(u64) > 1e-15) | (np.abs(v64) > 1e-15)
    if np.any(nz):
        raw_cuts = np.mod(np.arctan2(-u64[nz], v64[nz]), pi / 2.0)
        cuts = np.unique(np.concatenate(([0.0, pi / 2.0], raw_cuts)))
    else:
        return 0.0, 0.0, 0.0

    l_arr = cuts[:-1]
    r_arr = cuts[1:]
    valid = (r_arr - l_arr) > 1e-14
    l_arr = l_arr[valid]
    r_arr = r_arr[valid]

    if len(l_arr) > 0:
        mids = 0.5 * (l_arr + r_arr)
        cm = np.cos(mids)[:, None]
        sm = np.sin(mids)[:, None]
        s_mat = np.sign(cm * u64[None, :] + sm * v64[None, :])
        t_mat = np.sign(-sm * u64[None, :] + cm * v64[None, :])
        a = s_mat @ u64
        b = s_mat @ v64
        c = t_mat @ v64
        d = -(t_mat @ u64)
        P = 0.5 * (a * a + c * c - b * b - d * d)
        Q = a * b + c * d
        base = 0.5 * np.arctan2(Q, P)
        shifts = base[:, None] + np.array([-0.5, 0.0, 0.5, 1.0]) * pi
        in_interval = (shifts > l_arr[:, None]) & (shifts < r_arr[:, None])
        interior = shifts[in_interval]
        cands = np.concatenate((cuts, interior))
    else:
        cands = cuts

    cc = np.cos(cands)[:, None]
    ss = np.sin(cands)[:, None]
    u1 = cc * u64[None, :] + ss * v64[None, :]
    v1 = -ss * u64[None, :] + cc * v64[None, :]
    l1 = np.sum(np.abs(u1), axis=1)
    l2 = np.sum(np.abs(v1), axis=1)
    losses = 0.25 * (l1 * l1 + l2 * l2)

    loss0 = float(0.25 * (np.sum(np.abs(u64)) ** 2 + np.sum(np.abs(v64)) ** 2))
    best_i = int(np.argmin(losses))
    best_loss = float(losses[best_i])
    if best_loss < loss0 - 1e-15:
        return float(cands[best_i]), loss0, best_loss
    return 0.0, loss0, loss0


def sweep_oc_rotations_group(
    w_grp: np.ndarray,
    W_grp: np.ndarray,
    max_sweeps: int = 25,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Multi-sweep exact pairwise O(C) Jacobi minimization for one outer group rho."""
    w = np.ascontiguousarray(w_grp, dtype=np.float64).copy()
    W = np.ascontiguousarray(W_grp, dtype=np.float64).copy()
    C = len(W)
    if C <= 1:
        return w, W, 0.0
    if _HAS_NUMBA:
        saved = float(_oc_sweep_numba(w, W, max_sweeps, tol))
        return w, W, saved

    def grp_lam() -> float:
        w_bar = W + np.sum(w, axis=1)
        return 0.25 * float(np.sum((np.abs(w_bar) + np.sum(np.abs(w), axis=1)) ** 2))

    init_lam = grp_lam()
    for _ in range(max_sweeps):
        delta = 0.0
        for i in range(C):
            for j in range(i):
                V_i = np.append(w[i], W[i] + float(np.sum(w[i])))
                V_j = np.append(w[j], W[j] + float(np.sum(w[j])))
                th, f0, f1 = exact_oc_pair_rotation(V_i, V_j)
                if f1 < f0 - 1e-13:
                    w[i], w[j] = _mix_rows(w[i], w[j], th)
                    W[i], W[j] = _mix_rows(W[i], W[j], th)
                    delta += f0 - f1
        if delta < tol:
            break
    return w, W, init_lam - grp_lam()


def apply_oc_factor_rotations(
    fac: DFTHCFactorization,
    max_sweeps: int = 25,
    n_restarts: int = 2,
    seed: int = 2026,
) -> tuple[DFTHCFactorization, float]:
    """Applies Scout 2's exact intra-group O(C) rotations across all R groups.

    Uses multi-sweep convergence + optional random O(C) restart to escape non-convex
    local stationary points in O(C) while strictly preserving exact tensor invariants!
    """
    out = fac.copy()
    rng = np.random.default_rng(seed)
    total_saved = 0.0

    for r in range(out.R):
        best_w, best_W, saved0 = sweep_oc_rotations_group(out.w[r], out.W[r], max_sweeps=max_sweeps)
        w_bar = best_W + np.sum(best_w, axis=1)
        best_lam = 0.25 * float(np.sum((np.abs(w_bar) + np.sum(np.abs(best_w), axis=1)) ** 2))
        orig_w_bar = out.W[r] + np.sum(out.w[r], axis=1)
        orig_lam = 0.25 * float(np.sum((np.abs(orig_w_bar) + np.sum(np.abs(out.w[r]), axis=1)) ** 2))

        for _ in range(n_restarts):
            if out.C <= 2:
                break
            # Random Haar orthogonal kick O_rand in O(C)
            Q, _ = np.linalg.qr(rng.normal(size=(out.C, out.C)))
            w_try, W_try, _ = sweep_oc_rotations_group(Q @ out.w[r], Q @ out.W[r], max_sweeps=max_sweeps)
            wb_try = W_try + np.sum(w_try, axis=1)
            lam_try = 0.25 * float(np.sum((np.abs(wb_try) + np.sum(np.abs(w_try), axis=1)) ** 2))
            if lam_try < best_lam - 1e-11:
                best_lam = lam_try
                best_w, best_W = w_try, W_try

        out.w[r] = best_w
        out.W[r] = best_W
        total_saved += max(0.0, orig_lam - best_lam)

    return out, total_saved


# ---------------------------------------------------------------------------
# Direct Analytical Subgradient L-BFGS Optimizer for SOS Offsets W_{rho,c}
# ---------------------------------------------------------------------------


def optimize_sos_offsets_W(
    ham: ElectronicStructureHamiltonian,
    fac: DFTHCFactorization,
    lambda_floor: float = VQCC_LAMBDA_FLOOR,
    egap_floor: float = VQCC_EGAP_FLOOR,
    margin: float = 0.02,
    max_iter: int = 80,
    objective: str = "lambda_eff",
) -> DFTHCFactorization:
    """Directly minimizes lambda_eff(W) = sqrt(E_gap(W)*(2*Lambda(W) - E_gap(W))) over W in R^{R*C}.

    Since changing W does NOT alter X_{rho,c} at all, eps_2 is 100% invariant!
    Uses smooth Huber-smoothed |.| subgradients for L-BFGS-B + exact feasibility verification
    keeping Lambda >= lambda_floor + margin and E_gap >= egap_floor + margin.
    """
    out = fac.copy()
    X_mats = out.build_X_matrices()  # (R, C, N, N)
    R, C, N, _ = X_mats.shape
    L = R * C
    X_flat = X_mats.reshape(L, N, N)
    X_vec = X_mats.reshape(L, N * N)
    h1_base = ham.h1 - 0.5 * ham.eta * ham.S0 + ham.beta1_0 * np.eye(N)
    h1_base = 0.5 * (h1_base + h1_base.T)

    tr_w = np.sum(out.w, axis=2).reshape(L)  # sum_b w_{lb}
    l1_w = np.sum(np.abs(out.w), axis=2).reshape(L)  # sum_b |w_{lb}|

    # Smoothness parameter delta for |x| -> sqrt(x^2 + delta^2)
    delta = 1e-4

    def val_and_grad(W_vec: np.ndarray) -> tuple[float, np.ndarray]:
        WX = (W_vec @ X_vec).reshape(N, N)
        h_p = h1_base - WX
        h_p = 0.5 * (h_p + h_p.T)
        evals, evecs = np.linalg.eigh(h_p)

        # Smooth |evals| for stable L-BFGS gradients near zero eigenvalues
        abs_ev = np.sqrt(evals * evals + delta * delta)
        sgn_ev = evals / abs_ev
        # Smooth indicator for negative eigenvalues: 0.5 * (1 - sgn_ev)
        p_neg = 0.5 * (1.0 - sgn_ev)

        nuc_norm = float(np.sum(abs_ev))
        tr_hp = float(np.sum(evals))
        lambda_1 = nuc_norm

        w_bar = W_vec + tr_w
        abs_wbar = np.sqrt(w_bar * w_bar + delta * delta)
        sgn_wbar = w_bar / abs_wbar
        alpha = abs_wbar + l1_w
        lambda_2 = 0.25 * float(np.sum(alpha * alpha))
        Lambda = lambda_1 + lambda_2

        E_SOS = (
            ham.E_core
            - ham.eta * ham.beta1_0
            - (nuc_norm - tr_hp)
            - 0.5 * float(np.dot(W_vec, W_vec))
        )
        E_gap = ham.E_upper - E_SOS

        # Gradients via Hellmann-Feynman (d h' / d W_l = -X_l):
        # d Lambda_1 / d W_l = -Tr(Sgn(h') X_l)
        Sgn_mat = (evecs * sgn_ev) @ evecs.T
        Pneg_mat = (evecs * p_neg) @ evecs.T

        dLam1 = -(X_vec @ Sgn_mat.reshape(-1))
        dLam2 = 0.5 * alpha * sgn_wbar
        dLam = dLam1 + dLam2

        # d E_gap / d W_l = -d E_SOS / d W_l = 2 Tr(P_neg X_l) + W_l
        # Check: -(nuc_norm - tr_hp) = sum (eval - |eval|) -> d/d(eval) = 1 - sgn = 2 p_neg
        # Since d(eval)/dW_l = -<v, X_l v>, d E_SOS / d W_l = -2 Tr(P_neg X_l) - W_l
        dEgap = 2.0 * (X_vec @ Pneg_mat.reshape(-1)) + W_vec

        # Smooth quadratic barriers on strict guards
        pen = 0.0
        dpen = np.zeros(L)
        if Lambda < lambda_floor + margin:
            viol = (lambda_floor + margin) - Lambda
            pen += 200.0 * viol * viol
            dpen += -400.0 * viol * dLam
        if E_gap < egap_floor + margin:
            viol = (egap_floor + margin) - E_gap
            pen += 500.0 * viol * viol
            dpen += -1000.0 * viol * dEgap
        if E_gap >= 1.95 * Lambda:
            viol = E_gap - 1.95 * Lambda
            pen += 500.0 * viol * viol
            dpen += 1000.0 * viol * (dEgap - 1.95 * dLam)

        if objective == "E_gap":
            return E_gap + pen, dEgap + dpen
        if objective == "Lambda":
            return Lambda + pen, dLam + dpen

        # Default: minimize lambda_eff^2 = E_gap * (2 * Lambda - E_gap)
        leff_sq = E_gap * (2.0 * Lambda - E_gap)
        if leff_sq <= 1e-6:
            return 1e6 + pen, dpen
        leff = sqrt(leff_sq)
        dleff = ((Lambda - E_gap) * dEgap + E_gap * dLam) / leff
        return leff + pen, dleff + dpen

    # Try two smart initializations: current W, and pure mean-field W = -2 Tr(P_neg X) / zero-w_bar -tr_w
    W_curr = out.W.reshape(L).copy()
    W_zero_bar = -tr_w.copy()

    # Fixed-point mean-field seed (2 damped iterations of W = -2 Tr(P_neg X))
    W_mf = W_zero_bar.copy()
    for _ in range(3):
        hp_m = h1_base - (W_mf @ X_vec).reshape(N, N)
        ev_m, U_m = np.linalg.eigh(0.5 * (hp_m + hp_m.T))
        Pn_m = (U_m * (ev_m < 0.0)) @ U_m.T
        W_mf = 0.5 * W_mf + 0.5 * (-2.0 * (X_vec @ Pn_m.reshape(-1)))

    best_W = W_curr
    best_leff = float("inf")
    for seed_W in (W_curr, W_mf):
        res = minimize(
            val_and_grad,
            seed_W,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max_iter, "ftol": 1e-10},
        )
        cand = out.copy()
        cand.W = res.x.reshape(R, C)
        # Check exact (unsmoothed!) physics
        m = evaluate_dfthcsos_physics(
            ham,
            cand,
            enforce_floors=True,
            lambda_floor=lambda_floor,
            egap_floor=egap_floor,
            eps1_limit=1e9,  # W only modifies h', v_onebody updated right after
            eps2_limit=1e9,
        )
        if m.feasible and m.lambda_eff < best_leff:
            best_leff = m.lambda_eff
            best_W = res.x.copy()

    out.W = best_W.reshape(R, C)
    return out


def optimize_sos_and_factor_rotation(
    ham: ElectronicStructureHamiltonian,
    fac: DFTHCFactorization,
    n_alternations: int = 4,
    oc_sweeps: int = 25,
    lambda_floor: float = VQCC_LAMBDA_FLOOR,
    egap_floor: float = VQCC_EGAP_FLOOR,
) -> tuple[DFTHCFactorization, dict]:
    """Fused Alternating Optimizer: SOS W-Optimization + Scout 2's Exact O(C) Factor Rotation!

    At each outer iteration:
      1. Optimize W_{rho,c} via analytical L-BFGS minimizing lambda_eff directly.
      2. Apply Scout 2's exact intra-group O(C) orthogonal rotations (w, W) -> (O w, O W),
         strictly shrinking Lambda_2 with ZERO change to E_SOS, E_gap, h', eps_1, eps_2!
    """
    curr = fac.copy()
    h2_norm_sq = ham.h2_shifted_frobenius_norm_sq()
    m_init = evaluate_dfthcsos_physics(ham, curr, h2_shifted_norm_sq=h2_norm_sq, enforce_floors=False)
    history = [
        {
            "step": "init",
            "Lambda": m_init.Lambda,
            "E_gap": m_init.E_gap,
            "lambda_eff": m_init.lambda_eff,
        }
    ]

    total_oc_saved = 0.0
    for it in range(n_alternations):
        curr = optimize_sos_offsets_W(
            ham,
            curr,
            lambda_floor=lambda_floor,
            egap_floor=egap_floor,
            max_iter=70,
        )
        m_w = evaluate_dfthcsos_physics(ham, curr, h2_shifted_norm_sq=h2_norm_sq, enforce_floors=False)
        history.append(
            {
                "step": f"iter{it}_W_opt",
                "Lambda": m_w.Lambda,
                "E_gap": m_w.E_gap,
                "lambda_eff": m_w.lambda_eff,
            }
        )

        # Apply Scout 2's exact O(C) factor rotation (accept only if strictly feasible!)
        cand_oc, saved = apply_oc_factor_rotations(curr, max_sweeps=oc_sweeps, n_restarts=2, seed=2026 + it)
        m_oc = evaluate_dfthcsos_physics(ham, cand_oc, h2_shifted_norm_sq=h2_norm_sq, enforce_floors=True,
                                         lambda_floor=lambda_floor, egap_floor=egap_floor,
                                         eps1_limit=1e9, eps2_limit=1e9)
        if m_oc.feasible and m_oc.lambda_eff <= m_w.lambda_eff + 1e-12:
            curr = cand_oc
            total_oc_saved += saved
            history.append(
                {
                    "step": f"iter{it}_OC_rot",
                    "Lambda": m_oc.Lambda,
                    "E_gap": m_oc.E_gap,
                    "lambda_eff": m_oc.lambda_eff,
                    "oc_lambda2_saved": saved,
                }
            )
        else:
            # If O(C) pushed Lambda below the strict floor, interpolate O(C) partially or skip
            history.append(
                {
                    "step": f"iter{it}_OC_skipped_floor",
                    "Lambda": m_w.Lambda,
                    "E_gap": m_w.E_gap,
                    "lambda_eff": m_w.lambda_eff,
                }
            )
            break

    return curr, {"total_oc_lambda2_saved": total_oc_saved, "history": history}


# ---------------------------------------------------------------------------
# Joint Approximate Diagonalization (JAD) Grouping + DF-THC Factorization Fit
# ---------------------------------------------------------------------------


if _HAS_NUMBA:
    @_njit(cache=True)
    def _quartimax_sweeps_numba(X: np.ndarray, max_sweeps: int, tol: float) -> np.ndarray:
        K, D = X.shape
        for _ in range(max_sweeps):
            improved = 0.0
            for i in range(K):
                for j in range(i):
                    A = 0.0
                    B = 0.0
                    old_obj = 0.0
                    for d in range(D):
                        u = X[i, d]
                        v = X[j, d]
                        u2 = u * u
                        v2 = v * v
                        u4 = u2 * u2
                        v4 = v2 * v2
                        old_obj += u4 + v4
                        A += u4 + v4 - 6.0 * u2 * v2
                        B += 4.0 * u * v * (u2 - v2)
                    if abs(B) < 1e-12 and A >= 0.0:
                        continue
                    th = 0.25 * np.arctan2(B, A)
                    if abs(th) < 1e-7:
                        continue
                    c = np.cos(th)
                    s = np.sin(th)
                    new_obj = 0.0
                    for d in range(D):
                        un = c * X[i, d] + s * X[j, d]
                        vn = -s * X[i, d] + c * X[j, d]
                        un2 = un * un
                        vn2 = vn * vn
                        new_obj += un2 * un2 + vn2 * vn2
                    if new_obj > old_obj + 1e-12:
                        for d in range(D):
                            u = X[i, d]
                            v = X[j, d]
                            X[i, d] = c * u + s * v
                            X[j, d] = -s * u + c * v
                        improved += new_obj - old_obj
            if improved < tol:
                break
        return X


def localize_cholesky_factors_quartimax(
    L_mats: np.ndarray,
    max_sweeps: int = 8,
    tol: float = 1e-6,
) -> np.ndarray:
    """Global O(K) Quartimax/Varimax localization of symmetric two-body factors L_1..L_K!

    Applies exact orthogonal rotations Q in O(K) to maximize sum_{k,p,q} L'_{k,pq}^4:
      sum_k L'_k (x) L'_k == sum_k L_k (x) L_k  EXACTLY (to 1e-15)!
    Unmixes delocalized eigenmatrices of H2 = h2 + T(S0) into spatially localized sub-cluster
    factors so DF-THC packing needs dramatically fewer shared basis vectors B and achieves
    much smaller Lambda_2 and eps_2!
    """
    K, N, _ = L_mats.shape
    X = np.ascontiguousarray(L_mats.reshape(K, N * N), dtype=np.float64).copy()
    if _HAS_NUMBA:
        X = _quartimax_sweeps_numba(X, max_sweeps, tol)
    else:
        for _ in range(max_sweeps):
            improved = 0.0
            for i in range(K):
                u = X[i]
                u2 = u * u
                for j in range(i):
                    v = X[j]
                    v2 = v * v
                    A = float(np.sum(u2 * u2 + v2 * v2 - 6.0 * u2 * v2))
                    B = float(4.0 * np.sum(u * v * (u2 - v2)))
                    if abs(B) < 1e-12 and A >= 0.0:
                        continue
                    th = 0.25 * atan2(B, A)
                    if abs(th) < 1e-7:
                        continue
                    c, s = cos(th), sin(th)
                    u_new = c * u + s * v
                    v_new = -s * u + c * v
                    old_obj = float(np.sum(u2 * u2 + v2 * v2))
                    new_obj = float(np.sum((u_new * u_new) ** 2 + (v_new * v_new) ** 2))
                    if new_obj > old_obj + 1e-12:
                        X[i] = u_new
                        X[j] = v_new
                        u = u_new
                        u2 = u * u
                        improved += new_obj - old_obj
            if improved < tol:
                break
    out = X.reshape(K, N, N)
    return 0.5 * (out + np.swapaxes(out, 1, 2))


def localize_cholesky_factors_nuclear(
    L_mats: np.ndarray,
    top_k: int = 36,
    max_sweeps: int = 3,
) -> np.ndarray:
    """Exact Nuclear-Norm Global O(K) Jacobi Localization directly minimizing sum_k ||L_k||_*^2!

    Preserves sum_k L_k (x) L_k EXACTLY (to 1e-15) for any orthogonal pair rotation
    (L_i, L_j) -> (c L_i + s L_j, -s L_i + c L_j). Directly targets the exact two-body
    LCU 1-norm Lambda_2 = (1/4) sum_k ||L_k||_*^2 on the `top_k` heaviest factors!
    """
    out = L_mats.copy()
    K = out.shape[0]
    m = min(K, top_k)
    # Sort descending by Frobenius weight so top_k covers the dominant Lambda_2 contributors
    frob = np.linalg.norm(out.reshape(K, -1), axis=1)
    order = np.argsort(frob)[::-1]
    idx_top = order[:m]

    # Precompute current nuclear norms ||L_k||_*
    nuc = np.array([float(np.sum(np.abs(np.linalg.eigvalsh(out[k])))) for k in idx_top])
    # Discrete coarse + golden-section angles in (0, pi/2)
    coarse_angles = np.linspace(0.0, 0.5 * pi, 9, endpoint=False)[1:]  # 8 non-trivial angles

    for _ in range(max_sweeps):
        improved = 0.0
        for a_i in range(m):
            ki = idx_top[a_i]
            for a_j in range(a_i):
                kj = idx_top[a_j]
                base_cost = nuc[a_i] ** 2 + nuc[a_j] ** 2
                Li, Lj = out[ki], out[kj]
                best_cost = base_cost
                best_th = 0.0
                best_ni, best_nj = nuc[a_i], nuc[a_j]

                for th in coarse_angles:
                    c, s = cos(th), sin(th)
                    A_mat = c * Li + s * Lj
                    B_mat = -s * Li + c * Lj
                    ni = float(np.sum(np.abs(np.linalg.eigvalsh(A_mat))))
                    nj = float(np.sum(np.abs(np.linalg.eigvalsh(B_mat))))
                    cost = ni * ni + nj * nj
                    if cost < best_cost - 1e-6:
                        best_cost = cost
                        best_th = float(th)
                        best_ni, best_nj = ni, nj

                if best_th != 0.0:
                    # 3-step local refinement around best_th
                    step = 0.5 * pi / 16.0
                    for _ref in range(3):
                        for dth in (-step, step):
                            th = best_th + dth
                            c, s = cos(th), sin(th)
                            ni = float(np.sum(np.abs(np.linalg.eigvalsh(c * Li + s * Lj))))
                            nj = float(np.sum(np.abs(np.linalg.eigvalsh(-s * Li + c * Lj))))
                            cost = ni * ni + nj * nj
                            if cost < best_cost - 1e-7:
                                best_cost = cost
                                best_th = th
                                best_ni, best_nj = ni, nj
                        step *= 0.5

                    c, s = cos(best_th), sin(best_th)
                    out[ki] = c * Li + s * Lj
                    out[kj] = -s * Li + c * Lj
                    nuc[a_i], nuc[a_j] = best_ni, best_nj
                    improved += 0.25 * (base_cost - best_cost)
        if improved < 1e-3:
            break
    return 0.5 * (out + np.swapaxes(out, 1, 2))


def _cluster_factors_by_subspace_affinity(
    L_mats: np.ndarray,
    R: int,
    C: int,
    B_budget: int = 96,
) -> list[list[int]]:
    """Rank-Balanced + Subspace-Affinity DF-THC Bin Packing of K <= R*C factors into R groups!

    Prevents rank starvation (which happens if all rank-76 factors land in one group!) by
    placing factors in descending numerical-rank order into the non-full group minimizing
    (accumulated_rank - affinity_bonus), keeping EVERY group's combined numerical rank <= B!
    """
    K = L_mats.shape[0]
    N = L_mats.shape[1]
    assert K <= R * C

    # Numerical rank (eigenvalues > 3e-3) & normalized subspace signatures S_k = L_k^2 / ||L_k^2||_F
    ranks = np.array([int(np.sum(np.abs(np.linalg.eigvalsh(L_mats[k])) > 3e-3)) for k in range(K)])
    sigs = np.matmul(L_mats, L_mats)
    norms = np.linalg.norm(sigs.reshape(K, -1), axis=1, keepdims=True)
    sigs_flat = sigs.reshape(K, N * N) / np.maximum(norms, 1e-15)
    aff = sigs_flat @ sigs_flat.T

    weights = np.linalg.norm(L_mats.reshape(K, -1), axis=1) ** 2
    # Sort descending by numerical rank first, then Frobenius weight (Largest-First Bin Packing!)
    order = sorted(range(K), key=lambda k: (int(ranks[k]), float(weights[k])), reverse=True)

    groups: list[list[int]] = [[] for _ in range(R)]
    group_ranks = np.zeros(R, dtype=np.float64)

    for idx in order:
        r_idx = float(ranks[idx])
        best_g = -1
        best_cost = 1e18
        for g_id in range(R):
            grp = groups[g_id]
            if len(grp) >= C:
                continue
            if not grp:
                # Empty group gets priority for heaviest factors to balance rank load across all R bins!
                cost = -10.0
            else:
                mean_aff = float(np.mean(aff[idx, grp]))
                # Projected combined rank discounted by subspace overlap!
                proj_rank = group_ranks[g_id] + r_idx * (1.0 - 0.55 * mean_aff)
                overflow = max(0.0, proj_rank - B_budget)
                cost = proj_rank + 5.0 * overflow - 12.0 * mean_aff
            if cost < best_cost:
                best_cost = cost
                best_g = g_id
        groups[best_g].append(idx)
        # Update effective group rank
        if len(groups[best_g]) == 1:
            group_ranks[best_g] = r_idx
        else:
            mean_aff = float(np.mean(aff[idx, groups[best_g][:-1]]))
            group_ranks[best_g] += r_idx * (1.0 - 0.45 * mean_aff)

    assert len(groups) == R and all(len(g) <= C for g in groups)
    return groups


def _jennrich_shared_basis(L_arr: np.ndarray, seed: int = 2026) -> Optional[np.ndarray]:
    """Jennrich's exact simultaneous congruence diagonalization for shared non-orthogonal THC bases!

    If L_c = U^T diag(w_c) U for a shared (possibly non-orthogonal!) real basis U (r x N),
    then for two generic linear combinations M_0 = sum_c a_c L_c and M_1 = sum_c b_c L_c
    projected onto the r-dimensional active subspace P of sum_c L_c^2:
        M_0^{-1} M_1 = V diag(lambda) V^{-1}  ==>  U = V^{-1} P^T (row-normalized)!
    Recovers exact non-orthogonal shared THC bases to ~1e-13 in a single eigensolve!
    """
    m_act, N, _ = L_arr.shape
    if m_act < 2:
        return None
    # Active subspace from sum_c L_c^2
    S_tot = np.sum(np.matmul(L_arr, L_arr), axis=0)
    S_tot = 0.5 * (S_tot + S_tot.T)
    ev, P_all = np.linalg.eigh(S_tot)
    keep = ev > 1e-10 * max(float(ev[-1]), 1e-12)
    r = int(np.sum(keep))
    if r == 0:
        return None
    P = P_all[:, keep]  # (N, r)

    # Project L_c into R^{r x r}: L_sub[c] = P^T L_c P
    L_sub = np.matmul(np.matmul(P.T[None, :, :], L_arr), P[None, :, :])  # (m_act, r, r)

    rng = np.random.default_rng(seed)
    best_u = None
    best_err = float("inf")
    for _trial in range(3):
        # Random linear combinations; bias M_0 toward positive-definite sum of squared weights if needed
        a_coef = rng.normal(size=m_act)
        b_coef = rng.normal(size=m_act)
        M0 = np.tensordot(a_coef, L_sub, axes=(0, 0))
        M1 = np.tensordot(b_coef, L_sub, axes=(0, 0))
        M0 = 0.5 * (M0 + M0.T)
        M1 = 0.5 * (M1 + M1.T)
        # Ensure M0 is well-conditioned
        svals = np.linalg.svd(M0, compute_uv=False)
        if svals[-1] < 1e-8 * max(svals[0], 1e-12):
            continue
        try:
            A_pencil = np.linalg.solve(M0, M1)
            eigvals, V = np.linalg.eig(A_pencil)
            # Only accept real or nearly-real congruence basis
            if np.max(np.abs(np.imag(eigvals))) > 1e-3:
                continue
            V_real = np.real(V)
            if np.linalg.cond(V_real) > 1e8:
                continue
            U_sub = np.linalg.inv(V_real)  # (r, r): rows are shared vectors in P-coords!
            U_full = U_sub @ P.T  # (r, N)
            norms = np.linalg.norm(U_full, axis=1, keepdims=True)
            U_full = U_full / np.maximum(norms, 1e-15)

            # Check reconstruction error on L_arr
            G = (U_full @ U_full.T) ** 2 + 1e-10 * np.eye(r)
            LU = np.matmul(L_arr, U_full.T)
            rhs = np.sum(LU * U_full.T[None, :, :], axis=1).T
            w_fit = np.linalg.solve(G, rhs).T
            err_sq = 0.0
            for c_i in range(m_act):
                rec_c = (U_full.T * w_fit[c_i]) @ U_full
                d_c = rec_c - L_arr[c_i]
                err_sq += float(np.sum(d_c * d_c))
            if err_sq < best_err:
                best_err = err_sq
                best_u = U_full
                if best_err < 1e-10:
                    break
        except np.linalg.LinAlgError:
            continue
    return best_u


def _fit_group_shared_basis(
    group_mats: list[np.ndarray],
    B: int,
    C: int,
    N: int,
    als_iters: int = 8,
    l1_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits a shared basis of B real unit vectors u_b and C x B weights w_{c,b} for one group.

    Approximates each symmetric N x N matrix L_c in `group_mats` as:
        L_c ~= sum_{b=0}^{B-1} w_{c,b} u_b u_b^T.

    Stage 1 (Exact Pooled-Basis Initialization):
      Collects the top weighted eigenvectors of all matrices in the group and selects the B
      most explanatory basis directions via pivoted orthogonal/greedy projection matching
      (so even non-orthogonal shared THC vectors capture multiple non-commuting L_c cleanly!).
    Stage 2 (Exact Gram-Matrix Weight Solve + Manifold Alternating Refinement):
      Solves exact linear least squares (or L1-shrunk ridge) for w_{c,b} via the B x B
      squared-overlap Gram matrix G_{bb'} = (u_b^T u_{b'})^2, then performs projected
      gradient steps on the unit sphere u_b in S^{N-1} to minimize group Frobenius residual!
    """
    m_act = len(group_mats)
    if m_act == 0:
        u = np.eye(B, N)
        w = np.zeros((C, B))
        return u, w

    L_arr = np.stack(group_mats, axis=0)  # (m_act, N, N)
    L_flat = L_arr.reshape(m_act, N * N)

    # --- Stage 0: Jennrich's exact shared non-orthogonal THC basis check! ---
    u_jenn = _jennrich_shared_basis(L_arr)
    if u_jenn is not None and u_jenn.shape[0] <= B:
        r_j = u_jenn.shape[0]
        G_j = (u_jenn @ u_jenn.T) ** 2 + 1e-10 * np.eye(r_j)
        LU_j = np.matmul(L_arr, u_jenn.T)
        rhs_j = np.sum(LU_j * u_jenn.T[None, :, :], axis=1).T
        w_j = np.linalg.solve(G_j, rhs_j).T
        err_j = 0.0
        for c_i in range(m_act):
            rec_c = (u_jenn.T * w_j[c_i]) @ u_jenn
            d_c = rec_c - L_arr[c_i]
            err_j += float(np.sum(d_c * d_c))
        if err_j < 1e-6:
            # Exact shared THC basis recovered! Pad remaining B - r_j slots with zero weight!
            u_out = np.zeros((B, N), dtype=np.float64)
            u_out[:r_j] = u_jenn
            for b_pad in range(r_j, B):
                u_out[b_pad, b_pad % N] = 1.0
            w_out = np.zeros((C, B), dtype=np.float64)
            w_out[:m_act, :r_j] = w_j
            return u_out, w_out

    # --- Stage 1: Exact Top-B Eigenpair Pooling + Near-Duplicate Deduplication (Instant!) ---
    # Track exact provenance (factor c, eigenvalue ev) so we can initialize w_own without
    # any non-orthogonal Gram-cancellation blowup in Lambda_2!
    scored_vecs: list[tuple[float, int, float, np.ndarray]] = []
    for c in range(m_act):
        ev, U = np.linalg.eigh(L_arr[c])
        for k in range(N):
            aev = abs(float(ev[k]))
            if aev > 1e-9:
                scored_vecs.append((aev * aev, c, float(ev[k]), U[:, k]))
    scored_vecs.sort(key=lambda item: item[0], reverse=True)

    selected_u: list[np.ndarray] = []
    w_own = np.zeros((m_act, B), dtype=np.float64)
    for _, c_src, ev_val, vec in scored_vecs:
        v_norm = vec / max(float(np.linalg.norm(vec)), 1e-15)
        if selected_u:
            U_sel = np.array(selected_u)
            dots = np.abs(U_sel @ v_norm)
            max_i = int(np.argmax(dots))
            if float(dots[max_i]) > 0.9995:
                # Reuse existing collinear atom directly (no extra basis slot needed!)
                w_own[c_src, max_i] += ev_val
                continue
        if len(selected_u) >= B:
            continue
        b_idx = len(selected_u)
        selected_u.append(v_norm)
        w_own[c_src, b_idx] = ev_val

    pad_idx = 0
    while len(selected_u) < B:
        e_vec = np.zeros(N, dtype=np.float64)
        e_vec[pad_idx % N] = 1.0
        selected_u.append(e_vec)
        pad_idx += 1

    u = np.array(selected_u, dtype=np.float64)  # (B, N)

    def _fast_recon(w_c: np.ndarray, U_c: np.ndarray) -> np.ndarray:
        out = np.empty((m_act, N, N), dtype=np.float64)
        for c_i in range(m_act):
            out[c_i] = (U_c.T * w_c[c_i]) @ U_c
        return out

    def _fast_rhs(U_c: np.ndarray, mats: np.ndarray) -> np.ndarray:
        MU = np.matmul(mats, U_c.T)  # (m_act, N, k)
        return np.sum(MU * U_c.T[None, :, :], axis=1).T  # (k, m_act)

    # --- Stage 2: Damped Residual Gram-Solve (Preserves Minimum L1 Norm While Capturing Tail!) ---
    def solve_w(U_mat: np.ndarray, w_base: Optional[np.ndarray] = None) -> np.ndarray:
        if w_base is not None:
            # Solve damped Gram projection ONLY on the small truncated tail R_c = L_c - recon(w_base)
            # This prevents non-orthogonal Gram cancellations from inflating Lambda_2!
            tail = L_arr - _fast_recon(w_base, U_mat)
            if float(np.sum(tail * tail)) < 1e-12:
                return w_base.copy()
            G = (U_mat @ U_mat.T) ** 2 + 1e-4 * np.eye(B)
            rhs = _fast_rhs(U_mat, tail)
            dw = np.linalg.solve(G, rhs).T
            w_cand = w_base + dw
            # Keep only if it actually improves residual without excessive L1 blowup
            l1_base = float(np.sum(np.sum(np.abs(w_base), axis=1) ** 2))
            l1_cand = float(np.sum(np.sum(np.abs(w_cand), axis=1) ** 2))
            if l1_cand <= 1.25 * max(l1_base, 1e-6):
                w_ls = w_cand
            else:
                # Stronger ridge to keep L1 norm tight
                G2 = (U_mat @ U_mat.T) ** 2 + 1e-2 * np.eye(B)
                w_ls = w_base + np.linalg.solve(G2, rhs).T
        else:
            G = (U_mat @ U_mat.T) ** 2 + 1e-5 * np.eye(B)
            rhs = _fast_rhs(U_mat, L_arr)
            w_ls = np.linalg.solve(G, rhs).T
        if l1_reg > 0.0:
            w_ls = np.sign(w_ls) * np.maximum(np.abs(w_ls) - l1_reg, 0.0)
        return w_ls

    w_act = solve_w(u, w_base=w_own)
    for _ in range(als_iters):
        recon = _fast_recon(w_act, u)
        diff = recon - L_arr  # (m_act, N, N)
        cur_loss = float(np.sum(diff * diff))
        if cur_loss < 1e-10:
            break
        DU = np.matmul(diff, u.T)  # (m_act, N, B)
        grad_u = 4.0 * np.sum(DU * w_act[:, None, :], axis=0).T  # (B, N)
        dot_gu = np.sum(grad_u * u, axis=1, keepdims=True)
        g_tan = grad_u - dot_gu * u
        g_norm = float(np.linalg.norm(g_tan))
        if g_norm < 1e-10:
            break

        step = 0.25 / max(float(np.max(np.sum(w_act * w_act, axis=0))), 1e-6)
        improved = False
        for _ls in range(6):
            u_try = u - step * g_tan
            u_try /= np.maximum(np.linalg.norm(u_try, axis=1, keepdims=True), 1e-15)
            w_try = solve_w(u_try)
            rec_try = _fast_recon(w_try, u_try)
            loss_try = float(np.sum((rec_try - L_arr) ** 2))
            if loss_try < cur_loss - 1e-12:
                u, w_act = u_try, w_try
                improved = True
                break
            step *= 0.4
        if not improved:
            break

    w_full = np.zeros((C, B), dtype=np.float64)
    w_full[:m_act, :] = w_act
    return u, w_full


def fit_dfthc_factorization(
    ham: ElectronicStructureHamiltonian,
    R: int,
    B: int,
    C: int,
    als_iters: int = 8,
    l1_reg: float = 0.0,
    grouping: str = "affinity",
) -> DFTHCFactorization:
    """Fits a DF-THC factorization (R, B, C) to the fixed shifted two-body tensor h2 + T(S0).

    Modes for `grouping`:
      - 'naive':    sequential ordering of Cholesky eigenmatrices (baseline comparator!)
      - 'affinity': subspace-affinity JAD clustering (groups co-localized / nearly commuting
                    factors together so fewer basis vectors B achieve eps_2 <= 0.020 Ha!)
    """
    N = ham.N
    evals, evecs_mats = ham.h2_shifted_eigensystem(tol=1e-10)
    pos = evals > 1e-12
    evals_pos = evals[pos]
    L_all = evecs_mats[pos] * np.sqrt(evals_pos)[:, None, None]  # (K_pos, N, N)

    # Truncate to at most R * C leading Cholesky eigenmatrices
    K_keep = min(len(evals_pos), R * C)
    L_keep = L_all[:K_keep]

    if grouping == "naive":
        groups = [list(range(r * C, min((r + 1) * C, K_keep))) for r in range(R)]
    elif grouping == "affinity":
        # Global O(K) Quartimax localization preserves sum L_k (x) L_k EXACTLY (1e-15)
        # while slashing Lambda_2 by ~1.8x AND lowering factor ranks for tight DF-THC packing!
        L_keep = localize_cholesky_factors_quartimax(L_keep, max_sweeps=6)
        groups = _cluster_factors_by_subspace_affinity(L_keep, R=R, C=C, B_budget=B)
    elif grouping == "affinity_no_loc":
        groups = _cluster_factors_by_subspace_affinity(L_keep, R=R, C=C, B_budget=B)
    else:
        raise ValueError(f"Unknown grouping mode: {grouping}")

    u_all = np.zeros((R, B, N), dtype=np.float64)
    w_all = np.zeros((R, C, B), dtype=np.float64)

    for r in range(R):
        grp_mats = [L_keep[idx] for idx in groups[r]]
        u_r, w_r = _fit_group_shared_basis(grp_mats, B=B, C=C, N=N, als_iters=als_iters, l1_reg=l1_reg)
        u_all[r] = u_r
        w_all[r] = w_r

    # Initialize W to exact zero-identity offset (-sum_b w_{rcb})
    W_init = -np.sum(w_all, axis=2)
    return DFTHCFactorization(R=R, B=B, C=C, u=u_all, w=w_all, W=W_init)


# ---------------------------------------------------------------------------
# Post-Quantization Weight Refit (Recover Quantization Error in eps_2!)
# ---------------------------------------------------------------------------


def refit_weights_on_decoded_basis(
    ham: ElectronicStructureHamiltonian,
    fac_decoded: DFTHCFactorization,
    fac_target_X: Optional[np.ndarray] = None,
    ridge: float = 1e-8,
    reoptimize_sos: bool = True,
    lambda_floor: float = VQCC_LAMBDA_FLOOR,
    egap_floor: float = VQCC_EGAP_FLOOR,
) -> DFTHCFactorization:
    """Re-solves exact inner weights w_{rho,c,b} in the FIXED decoded quantized basis u_hat!

    Why this is huge:
      When Givens angles are quantized to low bit-width (e.g. adaptive 7-10 bits), the decoded
      unit vectors u_hat_{rho,b} drift slightly from the unquantized u_{rho,b}, inflating eps_2.
      Because w_{rho,c,b} and W_{rho,c} are NOT stored in `Angles_k`, re-solving the exact B x B
      Gram linear system per group on the FIXED decoded u_hat recovers almost all of the
      two-body quantization loss — letting us shave 1-2 bits off the Givens angles for FREE!
    """
    out = fac_decoded.copy()
    R, B, N = out.u.shape
    C = out.C

    if fac_target_X is None:
        # Target each group's original exact unquantized X matrices (or directly project H2!)
        fac_target_X = out.build_X_matrices()

    for r in range(R):
        U_r = out.u[r]  # (B, N), fixed decoded unit vectors!
        w_init = out.w[r]
        # Compute quantization residual T_r - recon(w_init, U_r) and solve damped delta dw!
        # Solving delta around w_init prevents non-orthogonal Gram cancellations from inflating Lambda_2!
        T_r = fac_target_X[r]
        recon_init = np.empty_like(T_r)
        U_rT = U_r.T
        for c_i in range(C):
            recon_init[c_i] = (U_rT * w_init[c_i]) @ U_r
        tail = T_r - recon_init
        G = (U_r @ U_rT) ** 2 + max(ridge, 1e-4) * np.eye(B)
        TU = np.matmul(tail, U_rT)  # (C, N, B)
        rhs = np.sum(TU * U_rT[None, :, :], axis=1).T  # (B, C)
        dw = np.linalg.solve(G, rhs).T
        w_cand = w_init + dw
        # Accept only if L1 norm stays well-behaved
        l1_old = float(np.sum(np.sum(np.abs(w_init), axis=1) ** 2))
        l1_new = float(np.sum(np.sum(np.abs(w_cand), axis=1) ** 2))
        if l1_new <= 1.08 * max(l1_old, 1e-6):
            out.w[r] = w_cand
        else:
            G2 = (U_r @ U_rT) ** 2 + 1e-2 * np.eye(B)
            out.w[r] = w_init + np.linalg.solve(G2, rhs).T

    if reoptimize_sos:
        out, _ = optimize_sos_and_factor_rotation(
            ham,
            out,
            n_alternations=3,
            oc_sweeps=25,
            lambda_floor=lambda_floor,
            egap_floor=egap_floor,
        )
    return out
