"""Exact VQCC Benchmark II (dqi) Classical/Reversible Verifier & Resource Scorer.

Implements the official specification from arXiv:2610.23832v2 Section 3.2:
  - Dual Reed-Solomon code [4095, 4025, 71] over GF(2^12) = GF(2)[a]/(a^12+a^6+a^4+a+1) (0x1053)
  - Evaluation points alpha_j = alpha^j (j = 0..m-1), syndromes s_i = sum_j e_j alpha^((i+1)j)
  - Principal eigenvector weight distribution of the (l+1)x(l+1) tridiagonal matrix A (Eq. 11)
  - One-sided Clopper-Pearson UCB eps+ at confidence 1 - 2^-128 (Eq. 4)
  - Official score S = R(eps+) * Q^2 * T with R(eps) = ln(2) / (-ln(1/2 + 2*sqrt(eps))) (Eq. 12)
  - Direct C++20 SIMD kickmix.Simulator batch verifier checking ALL three VQCC criteria:
      (1) syndrome register restored bit-for-bit,
      (2) all workspace ancillas returned cleanly to |0>,
      (3) exact phase (-1)^{c . bin(e)}.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Sequence

import kickmix as km
import numpy as np

from tower_gf2_12 import EXP12, LOG12, MOD12, inv12, mul12

# Official Google Quantum AI Published Baseline (arXiv:2610.23832v2 Section 3.2.2)
GOOGLE_BASELINE_Q = 1893
GOOGLE_BASELINE_T = 5_725_461
GOOGLE_BASELINE_N_SHOTS = 102_400


def clopper_pearson_ucb(k: int, n_shots: int = GOOGLE_BASELINE_N_SHOTS, delta: float = 2.0**-128) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound eps+ at confidence 1 - delta.

    Solves sum_{j=0}^k C(N, j) (eps+)^j (1 - eps+)^{N-j} = delta.
    Uses exact closed form for k = 0 and scipy.special.betainccinv for k > 0 to avoid
    catastrophic cancellation near 1 - 2^-128.
    """
    if k < 0 or k > n_shots:
        raise ValueError(f"Invalid failure count k={k} for n_shots={n_shots}")
    if k == n_shots:
        return 1.0
    if k == 0:
        # (1 - eps+)^N = 2^-128 => eps+ = 1 - exp(-128*ln(2)/N) = -expm1(-128*ln(2)/N)
        return -math.expm1(math.log(delta) / n_shots)
    from scipy.special import betainccinv

    return float(betainccinv(k + 1, n_shots - k, delta))


def repetition_overhead_R(eps: float) -> float:
    """R(eps) = ln(2) / (-ln(1/2 + 2*sqrt(eps))), infinite if eps >= 1/16."""
    if eps >= 1.0 / 16.0:
        return math.inf
    if eps <= 0.0:
        return 1.0
    return math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(eps)))


@dataclass(frozen=True)
class DQIScoreReport:
    Q: int
    T: int
    k_fail: int
    n_shots: int
    eps_plus: float
    R_factor: float
    Q2T: int
    S_dqi: float
    google_S_dqi: float
    speedup_vs_google: float


def compute_dqi_score(
    Q: int,
    T: int,
    k_fail: int = 0,
    n_shots: int = GOOGLE_BASELINE_N_SHOTS,
) -> DQIScoreReport:
    """Compute exact official VQCC Benchmark II score S = R(eps+) * Q^2 * T."""
    eps_plus = clopper_pearson_ucb(k_fail, n_shots)
    R = repetition_overhead_R(eps_plus)
    q2t = Q * Q * T
    s_val = R * q2t

    g_eps = clopper_pearson_ucb(0, GOOGLE_BASELINE_N_SHOTS)
    g_R = repetition_overhead_R(g_eps)
    g_S = g_R * (GOOGLE_BASELINE_Q**2) * GOOGLE_BASELINE_T
    speedup = g_S / s_val if math.isfinite(s_val) and s_val > 0 else 0.0
    return DQIScoreReport(
        Q=Q,
        T=T,
        k_fail=k_fail,
        n_shots=n_shots,
        eps_plus=eps_plus,
        R_factor=R,
        Q2T=q2t,
        S_dqi=s_val,
        google_S_dqi=g_S,
        speedup_vs_google=speedup,
    )


def dqi_weight_distribution(
    m: int = 4095,
    r: int = 2016,
    q: int = 4096,
    l: int = 35,
) -> np.ndarray:
    """Exact DQI error-weight distribution Pr[wt(e) = w] = v_w^2 (arXiv:2610.23832v2 Eq. 11)."""
    A = np.zeros((l + 1, l + 1), dtype=np.float64)
    diag_scale = (q - 2 * r) / math.sqrt(r * (q - r))
    for w in range(l + 1):
        A[w, w] = w * diag_scale
        if w > 0:
            off = math.sqrt(w * (m - w + 1))
            A[w - 1, w] = off
            A[w, w - 1] = off
    _, vecs = np.linalg.eigh(A)
    v = vecs[:, -1]
    probs = v * v
    probs /= probs.sum()
    return probs


def compute_syndrome(errors: dict[int, int], n_synd: int = 70) -> list[int]:
    """Compute RS syndrome s_i = sum_j e_j * alpha^((i+1)*j) for i = 0..n_synd-1."""
    s = [0] * n_synd
    for pos, mag in errors.items():
        if mag == 0:
            continue
        x = EXP12[pos % 4095]
        cur = mul12(mag, x)
        for i in range(n_synd):
            s[i] ^= cur
            cur = mul12(cur, x)
    return s


def expected_phase_parity(errors: dict[int, int], mask_words: Sequence[int]) -> int:
    """Compute exact target phase parity c . bin(e) mod 2."""
    parity = 0
    for pos, mag in errors.items():
        parity ^= (mag & int(mask_words[pos])).bit_count() & 1
    return parity


def sample_dqi_batch(
    rng: np.random.Generator,
    batch_size: int,
    t_max: int = 35,
    m_pos: int = 4095,
    weights_probs: np.ndarray | None = None,
    fixed_weights: Sequence[int] | None = None,
    forced_errors: Sequence[dict[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a batch of (syndromes[n_synd, B], masks[m_pos, B], expected_phase[B]).

    Returns:
      synd_words: uint16 array of shape (2*t_max, batch_size)
      mask_words: uint16 array of shape (m_pos, batch_size)
      expect_phase: bool array of shape (batch_size,)
    """
    n_synd = 2 * t_max
    synd_words = np.zeros((n_synd, batch_size), dtype=np.uint16)
    mask_words = rng.integers(0, 4096, size=(m_pos, batch_size), dtype=np.uint16)
    expect_phase = np.zeros(batch_size, dtype=bool)

    if weights_probs is None and fixed_weights is None and forced_errors is None:
        if t_max == 35 and m_pos == 4095:
            weights_probs = dqi_weight_distribution(m=4095, r=2016, q=4096, l=35)
        else:
            # Uniform across 0..t_max for small-scale instances
            weights_probs = np.full(t_max + 1, 1.0 / (t_max + 1))

    for shot in range(batch_size):
        if forced_errors is not None:
            errs = forced_errors[shot]
        else:
            if fixed_weights is not None:
                w = int(fixed_weights[shot])
            else:
                w = int(rng.choice(t_max + 1, p=weights_probs))
            if w == 0:
                errs = {}
            else:
                positions = rng.choice(m_pos, size=w, replace=False)
                mags = rng.integers(1, 4096, size=w)
                errs = {int(p): int(v) for p, v in zip(positions, mags)}

        s = compute_syndrome(errs, n_synd=n_synd)
        synd_words[:, shot] = s
        par = 0
        for pos, mag in errs.items():
            par ^= (mag & int(mask_words[pos, shot])).bit_count() & 1
        expect_phase[shot] = bool(par)

    return synd_words, mask_words, expect_phase


def _words_to_bits(words_2d: np.ndarray) -> np.ndarray:
    """Convert uint16 array (W, B) -> bool array (12*W, B) in little-endian bit order."""
    W, B = words_2d.shape
    shifts = np.arange(12, dtype=np.uint16)[None, :, None]
    bits = ((words_2d[:, None, :] >> shifts) & 1).astype(bool)
    return bits.reshape(W * 12, B)


def verify_kickmix_dqi_circuit(
    circuit: km.Circuit,
    t_max: int = 35,
    m_pos: int = 4095,
    n_shots: int = 1024,
    batch_size: int = 256,
    seed: int = 20261225,
    fixed_weights: Sequence[int] | None = None,
    forced_errors: Sequence[dict[int, int]] | None = None,
    syndrome_reg_name: str = "syndrome",
    mask_reg_name: str = "record",
) -> dict:
    """Verify a compiled Kickmix DQI circuit using Google's C++20 SIMD kickmix.Simulator.

    Checks EVERY shot against all three VQCC verification criteria:
      1. Syndrome register unchanged (restored bit-for-bit)
      2. All workspace qubits cleanly returned to |0>
      3. Phase matches (-1)^{c . bin(e)}
    """
    n_synd_qubits = 2 * t_max * 12
    n_mask_bits = m_pos * 12
    reg_by_name = circuit.register_data
    if "S0" in reg_by_name and "E0" in reg_by_name:
        synd_qids = km.array([q for i in range(2 * t_max) for q in reg_by_name[f"S{i}"]])
        mask_bids = km.array([b for j in range(m_pos) for b in reg_by_name[f"E{j}"]])
    else:
        assert syndrome_reg_name in reg_by_name, f"Missing register '{syndrome_reg_name}'"
        assert mask_reg_name in reg_by_name, f"Missing register '{mask_reg_name}'"
        synd_qids = reg_by_name[syndrome_reg_name]
        mask_bids = reg_by_name[mask_reg_name]
    assert len(synd_qids) == n_synd_qubits, f"Expected {n_synd_qubits} syndrome qubits, got {len(synd_qids)}"
    assert len(mask_bids) == n_mask_bits, f"Expected {n_mask_bits} record bits, got {len(mask_bids)}"

    synd_set = set(list(synd_qids))
    ws_list = [km.q(i) for i in range(circuit.num_qubits) if km.q(i) not in synd_set]
    workspace_qids = km.array(ws_list) if ws_list else None

    rng = np.random.default_rng(seed)
    weights_probs = (
        dqi_weight_distribution(m=4095, r=2016, q=4096, l=35)
        if (t_max == 35 and m_pos == 4095 and fixed_weights is None and forced_errors is None)
        else None
    )

    total_fail = 0
    syndrome_fail = 0
    workspace_fail = 0
    phase_fail = 0
    done = 0

    while done < n_shots:
        b = min(batch_size, n_shots - done)
        fw_slice = fixed_weights[done : done + b] if fixed_weights is not None else None
        fe_slice = forced_errors[done : done + b] if forced_errors is not None else None
        synd_w, mask_w, expect_phase = sample_dqi_batch(
            rng, b, t_max=t_max, m_pos=m_pos,
            weights_probs=weights_probs,
            fixed_weights=fw_slice,
            forced_errors=fe_slice,
        )
        synd_bits = _words_to_bits(synd_w)
        mask_bits = _words_to_bits(mask_w)

        sim = km.Simulator(batch_size=b, seed=int(rng.integers(0, 2**31 - 1)))
        sim.use_same_registers_as(circuit)
        sim.clear_for_shot()
        sim.write_across_shots(synd_qids, synd_bits)
        sim.write_across_shots(mask_bids, mask_bits)
        sim.do(circuit)

        actual_synd = sim.read_across_shots(synd_qids)
        actual_ws = sim.read_across_shots(workspace_qids) if workspace_qids is not None else np.zeros((0, b), dtype=bool)
        actual_phase = sim.read_phase_flipped_across_shots()

        bad_synd = np.any(actual_synd != synd_bits, axis=0)
        bad_ws = np.any(actual_ws, axis=0) if workspace_qids is not None else np.zeros(b, dtype=bool)
        bad_phase = actual_phase != expect_phase
        bad_any = bad_synd | bad_ws | bad_phase

        syndrome_fail += int(np.sum(bad_synd))
        workspace_fail += int(np.sum(bad_ws))
        phase_fail += int(np.sum(bad_phase))
        total_fail += int(np.sum(bad_any))
        done += b

    stats = circuit.operation_statistics()
    Q = circuit.num_qubits
    T = int(stats.num_toffoli_like)
    score = compute_dqi_score(Q=Q, T=T, k_fail=total_fail, n_shots=n_shots)
    return {
        "Q": Q,
        "T": T,
        "num_bits": circuit.num_bits,
        "num_instructions": int(stats.num_instructions),
        "num_non_clifford": int(stats.num_non_clifford),
        "num_t_like": int(stats.num_t_like),
        "num_z_pow": int(stats.num_z_pow()),
        "n_shots": n_shots,
        "k_fail": total_fail,
        "syndrome_fail": syndrome_fail,
        "workspace_fail": workspace_fail,
        "phase_fail": phase_fail,
        "eps_plus": score.eps_plus,
        "R_factor": score.R_factor,
        "Q2T": score.Q2T,
        "S_dqi": score.S_dqi,
        "google_S_dqi": score.google_S_dqi,
        "speedup_vs_google": score.speedup_vs_google,
    }


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    g = compute_dqi_score(GOOGLE_BASELINE_Q, GOOGLE_BASELINE_T, k_fail=0, n_shots=102_400)
    print(f"Google Baseline: Q={g.Q}, T={g.T:,}, Q^2*T={g.Q2T:.4e}, eps+={g.eps_plus:.6e}, R={g.R_factor:.6f}, S={g.S_dqi:.4e}")
    p = dqi_weight_distribution()
    print(f"DQI weight dist: E[w]={sum(w*p[w] for w in range(36)):.4f}, P[w=35]={p[35]:.5f}")
