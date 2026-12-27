"""Bradley-Terry Maximum Likelihood Elo Engine, H2H Matrices & ShinkaEvolve UCB1 Bandit.

Implements:
1. Exact Minorization-Maximization (MM) Bradley-Terry MLE with Newman (2023)
   virtual-anchor prior regularization for finite, globally-unique ratings even
   on undefeated or partially disconnected comparison graphs.
2. Analytic Fisher-information / negative-Hessian standard errors -> 95% Elo CIs.
3. Both Raw (instance-weighted) and Arena-Balanced Elo ratings.
4. Full Head-to-Head Win/Draw/Loss matrix computation.
5. ShinkaEvolve UCB1 multi-armed bandit for Model & Cross-Domain Hypothesis selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Sequence

import numpy as np

from .archive import BanditEvent, MatchRecord

ELO_SCALE = 400.0 / math.log(10.0)  # ~173.71779276130073


@dataclass
class EloEntry:
    player: str
    elo: float
    ci_95: float
    strength: float
    wins: float
    draws: float
    losses: float
    games: float
    win_rate: float
    rank: int = 0


@dataclass
class BradleyTerryResult:
    entries: list[EloEntry]
    converged: bool
    iterations: int
    max_delta: float
    total_matches: int
    total_weighted_games: float
    prior_strength: float
    weighting_mode: str  # "raw" or "arena_balanced"

    def by_player(self) -> dict[str, EloEntry]:
        return {e.player: e for e in self.entries}


@dataclass
class HeadToHeadCell:
    player_a: str
    player_b: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    weighted_wins: float = 0.0
    weighted_games: float = 0.0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def win_rate(self) -> float:
        if self.games == 0:
            return 0.5
        return (self.wins + 0.5 * self.draws) / self.games


def _apply_arena_balancing(matches: Sequence[MatchRecord]) -> list[tuple[MatchRecord, float]]:
    """Reweight matches so high-count arenas don't drown out low-count arenas.

    Each arena's total match mass is normalized to `min(100.0, max(raw_mass * 5.0, 1.0))`
    so full benchmark arenas (VQCC, Santa) contribute equal mass (100.0 each) while
    provisional low-weight Wave-1 spec checks remain proportionally bounded until
    full hardware benchmarks land.
    """
    arena_mass: dict[str, float] = {}
    for m in matches:
        arena_mass[m.arena_id] = arena_mass.get(m.arena_id, 0.0) + max(m.weight, 0.0)
    if not arena_mass:
        return []
    out: list[tuple[MatchRecord, float]] = []
    for m in matches:
        mass = arena_mass[m.arena_id]
        target = min(100.0, max(mass * 5.0, 1.0))
        eff_w = (m.weight / mass) * target if mass > 0 else 0.0
        out.append((m, eff_w))
    return out


def compute_bradley_terry_elo(
    matches: Sequence[MatchRecord],
    *,
    base_elo: float = 1500.0,
    prior_strength: float = 0.25,
    arena_balanced: bool = False,
    exclude_players: Iterable[str] = (),
    max_iter: int = 2000,
    tol: float = 1e-10,
) -> BradleyTerryResult:
    """Compute Bradley-Terry MLE ratings (Newman 2023 MM fixed-point) + 95% Elo CIs."""
    excluded = set(exclude_players)
    filtered = [
        m for m in matches
        if m.player_a != m.player_b
        and m.player_a not in excluded
        and m.player_b not in excluded
        and m.weight > 0
    ]

    if not filtered:
        return BradleyTerryResult(
            entries=[],
            converged=True,
            iterations=0,
            max_delta=0.0,
            total_matches=0,
            total_weighted_games=0.0,
            prior_strength=prior_strength,
            weighting_mode="arena_balanced" if arena_balanced else "raw",
        )

    weighted_matches = (
        _apply_arena_balancing(filtered)
        if arena_balanced
        else [(m, float(m.weight)) for m in filtered]
    )

    players = sorted({m.player_a for m, _ in weighted_matches} | {m.player_b for m, _ in weighted_matches})
    idx_map = {p: i for i, p in enumerate(players)}
    k = len(players)

    W = np.zeros((k, k), dtype=np.float64)
    N = np.zeros((k, k), dtype=np.float64)
    raw_wins = np.zeros(k, dtype=np.float64)
    raw_draws = np.zeros(k, dtype=np.float64)
    raw_losses = np.zeros(k, dtype=np.float64)

    for m, w in weighted_matches:
        i = idx_map[m.player_a]
        j = idx_map[m.player_b]
        y = max(0.0, min(1.0, float(m.outcome)))
        W[i, j] += w * y
        W[j, i] += w * (1.0 - y)
        N[i, j] += w
        N[j, i] += w

        if y > 0.75:
            raw_wins[i] += 1.0
            raw_losses[j] += 1.0
        elif y < 0.25:
            raw_losses[i] += 1.0
            raw_wins[j] += 1.0
        else:
            raw_draws[i] += 1.0
            raw_draws[j] += 1.0

    # Newman (2023) exact MM iteration with logistic prior (virtual anchor at pi=1)
    pi = np.ones(k, dtype=np.float64)
    alpha = max(float(prior_strength), 1e-9)
    win_totals = W.sum(axis=1)

    converged = False
    max_delta = 0.0
    iters = 0
    for iters in range(1, max_iter + 1):
        # denom_i = 2*alpha / (pi_i + 1) + sum_{j != i} N_ij / (pi_i + pi_j)
        pair_sum = pi[:, None] + pi[None, :]
        np.fill_diagonal(pair_sum, 1.0)
        denom = (N / pair_sum).sum(axis=1) + (2.0 * alpha) / (pi + 1.0)
        new_pi = (alpha + win_totals) / np.maximum(denom, 1e-15)
        # Re-normalize geometric mean to 1 for numerical stability
        geo = math.exp(float(np.mean(np.log(np.maximum(new_pi, 1e-300)))))
        new_pi = new_pi / geo
        max_delta = float(np.max(np.abs(np.log(np.maximum(new_pi, 1e-300)) - np.log(np.maximum(pi, 1e-300)))))
        pi = new_pi
        if max_delta < tol:
            converged = True
            break

    theta = np.log(np.maximum(pi, 1e-300))
    theta -= float(np.mean(theta))

    # Observed Fisher information matrix H = -d^2 L / d theta^2 at MLE
    # For each pair (i,j): p_ij = pi_i / (pi_i + pi_j), contrib = N_ij * p_ij * (1 - p_ij)
    # Prior contrib on diagonal: 2 * alpha * p_i0 * (1 - p_i0) where p_i0 = pi_i / (pi_i + 1)
    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        p_anchor = pi[i] / (pi[i] + 1.0)
        diag = 2.0 * alpha * p_anchor * (1.0 - p_anchor)
        for j in range(k):
            if i == j or N[i, j] <= 0.0:
                continue
            p_ij = pi[i] / (pi[i] + pi[j])
            info = N[i, j] * p_ij * (1.0 - p_ij)
            diag += info
            H[i, j] = -info
        H[i, i] = diag

    # Project covariance onto the zero-sum centered subspace P = I - (1/k) 1 1^T
    # so the unidentifiable global mean-shift variance does not inflate player CIs.
    proj = np.eye(k, dtype=np.float64) - (1.0 / k) * np.ones((k, k), dtype=np.float64)
    cov = proj @ np.linalg.pinv(H) @ proj
    se_theta = np.sqrt(np.maximum(np.diag(cov), 0.0))

    entries: list[EloEntry] = []
    for i, player in enumerate(players):
        elo = base_elo + ELO_SCALE * float(theta[i])
        ci_95 = 1.96 * ELO_SCALE * float(se_theta[i])
        games = raw_wins[i] + raw_draws[i] + raw_losses[i]
        win_rate = (raw_wins[i] + 0.5 * raw_draws[i]) / games if games > 0 else 0.5
        entries.append(
            EloEntry(
                player=player,
                elo=round(elo, 2),
                ci_95=round(ci_95, 2),
                strength=round(float(pi[i]), 5),
                wins=float(raw_wins[i]),
                draws=float(raw_draws[i]),
                losses=float(raw_losses[i]),
                games=float(games),
                win_rate=round(win_rate, 4),
            )
        )

    entries.sort(key=lambda e: (-e.elo, e.player))
    for rank, e in enumerate(entries, start=1):
        e.rank = rank

    return BradleyTerryResult(
        entries=entries,
        converged=converged,
        iterations=iters,
        max_delta=max_delta,
        total_matches=len(filtered),
        total_weighted_games=round(float(N.sum() / 2.0), 2),
        prior_strength=prior_strength,
        weighting_mode="arena_balanced" if arena_balanced else "raw",
    )


def compute_head_to_head_matrix(
    matches: Sequence[MatchRecord],
    players: Sequence[str] | None = None,
) -> dict[str, dict[str, HeadToHeadCell]]:
    """Compute symmetric head-to-head W/D/L matrix across players."""
    all_players = list(players) if players is not None else sorted(
        {m.player_a for m in matches} | {m.player_b for m in matches}
    )
    matrix: dict[str, dict[str, HeadToHeadCell]] = {
        a: {b: HeadToHeadCell(player_a=a, player_b=b) for b in all_players}
        for a in all_players
    }
    for m in matches:
        if m.player_a not in matrix or m.player_b not in matrix or m.player_a == m.player_b:
            continue
        cell_ab = matrix[m.player_a][m.player_b]
        cell_ba = matrix[m.player_b][m.player_a]
        y = max(0.0, min(1.0, float(m.outcome)))
        w = max(0.0, float(m.weight))
        cell_ab.weighted_wins += w * y
        cell_ab.weighted_games += w
        cell_ba.weighted_wins += w * (1.0 - y)
        cell_ba.weighted_games += w
        if y > 0.75:
            cell_ab.wins += 1
            cell_ba.losses += 1
        elif y < 0.25:
            cell_ab.losses += 1
            cell_ba.wins += 1
        else:
            cell_ab.draws += 1
            cell_ba.draws += 1
    return matrix


# ==============================================================================
# ShinkaEvolve UCB1 Multi-Armed Bandit Engine
# ==============================================================================

@dataclass
class BanditArmStats:
    arm_name: str
    arm_type: str
    pulls: int
    mean_marginal_gain: float
    exploration_bonus: float
    ucb_score: float
    compute_share: float
    unexplored: bool = False
    best_gain: float = 0.0


class UCB1Bandit:
    """ShinkaEvolve UCB1 Bandit: mean_marginal_gain + c * sqrt(ln(N) / n_i)."""

    def __init__(self, exploration_c: float = 0.65, softmax_temp: float = 0.35) -> None:
        self.exploration_c = float(exploration_c)
        self.softmax_temp = float(softmax_temp)

    def evaluate(
        self,
        events: Sequence[BanditEvent],
        *,
        arm_type: str,
        candidate_arms: Sequence[str] = (),
    ) -> list[BanditArmStats]:
        filtered = [e for e in events if e.arm_type == arm_type]
        rewards_by_arm: dict[str, list[float]] = {arm: [] for arm in candidate_arms}
        for e in filtered:
            rewards_by_arm.setdefault(e.arm_name, []).append(float(e.reward))

        if not rewards_by_arm:
            return []

        total_n = max(sum(len(v) for v in rewards_by_arm.values()), 1)
        log_n = math.log(max(total_n, 2))

        raw_stats: list[BanditArmStats] = []
        max_finite_ucb = 0.0

        for arm_name, vals in sorted(rewards_by_arm.items()):
            n_i = len(vals)
            if n_i == 0:
                raw_stats.append(
                    BanditArmStats(
                        arm_name=arm_name,
                        arm_type=arm_type,
                        pulls=0,
                        mean_marginal_gain=0.0,
                        exploration_bonus=round(self.exploration_c * math.sqrt(log_n + 1.0), 4),
                        ucb_score=0.0,  # filled after finite max computed
                        compute_share=0.0,
                        unexplored=True,
                        best_gain=0.0,
                    )
                )
            else:
                mean_g = sum(vals) / n_i
                bonus = self.exploration_c * math.sqrt(log_n / n_i)
                ucb = mean_g + bonus
                max_finite_ucb = max(max_finite_ucb, ucb)
                raw_stats.append(
                    BanditArmStats(
                        arm_name=arm_name,
                        arm_type=arm_type,
                        pulls=n_i,
                        mean_marginal_gain=round(mean_g, 4),
                        exploration_bonus=round(bonus, 4),
                        ucb_score=round(ucb, 4),
                        compute_share=0.0,
                        unexplored=False,
                        best_gain=round(max(vals), 4),
                    )
                )

        # Give unexplored arms principled exploration priority above observed arms
        for st in raw_stats:
            if st.unexplored:
                st.ucb_score = round(max_finite_ucb + st.exploration_bonus, 4)

        # Softmax compute-budget recommendation
        scores = [st.ucb_score for st in raw_stats]
        m = max(scores)
        temp = max(self.softmax_temp, 1e-6)
        exps = [math.exp(max((s - m) / temp, -50.0)) for s in scores]
        denom = sum(exps) or 1.0
        for st, ex in zip(raw_stats, exps):
            st.compute_share = round(ex / denom, 4)

        raw_stats.sort(key=lambda s: (-s.ucb_score, -s.mean_marginal_gain, s.arm_name))
        return raw_stats

    def recommend_next_slot(
        self,
        events: Sequence[BanditEvent],
        *,
        model_arms: Sequence[str] = (),
        hypothesis_arms: Sequence[str] = (),
    ) -> dict[str, Any]:
        models = self.evaluate(events, arm_type="model", candidate_arms=model_arms)
        hyps = self.evaluate(events, arm_type="hypothesis_family", candidate_arms=hypothesis_arms)
        return {
            "recommended_model": models[0].arm_name if models else None,
            "recommended_hypothesis": hyps[0].arm_name if hyps else None,
            "model_arms": models,
            "hypothesis_arms": hyps,
        }
