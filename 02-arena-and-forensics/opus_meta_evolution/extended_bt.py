"""Extended Bradley-Terry: how much of a win is the model, the strategy or the crossing.

    P(i beats j) = sigmoid(strength_i - strength_j)
    strength_i   = model + domain + strategy + hybrid

A crossed candidate is scored as the average of its parents' models plus a `hybrid`
term, so uplift is measured over the average parent, not as a fifth model.

Three choices decide how the output may be read:

* Priors. The archive has far more components than distinct comparisons, so every
  component gets a Gaussian prior (sd in Elo). Each bootstrap resample also redraws
  the prior mean. Whatever the matches cannot settle then gets an interval as wide as
  the prior, where a plain bootstrap of a ridge fit would look falsely certain.
* Support. A linear program asks whether the matches alone bound a quantity from
  below, above, both or neither. Only bounded sides can make an effect significant.
* Clusters. Three solvers on one puzzle give three matches but only three scores, so
  matches that share evidence are resampled together.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog, minimize

from arena_io import (
    BASELINE_MODEL,
    FULL_BENCHMARK,
    HYBRID_ISLAND,
    ArenaState,
    CandidateRecord,
    MatchRecord,
    stratum_of,
)

ELO_PER_LOGIT = 400.0 / math.log(10.0)
FULL_MODEL = ("model", "hybrid", "domain", "strategy")
CORE_MODEL = ("model", "hybrid")
DOMAIN_MODEL = ("model", "hybrid", "domain")


@dataclass(frozen=True)
class Priors:
    """Prior standard deviations, in Elo."""

    model: float = 400.0
    hybrid: float = 400.0
    domain: float = 200.0
    strategy: float = 100.0


# ------------------------------------------------------------- Entrants and matches


@dataclass(frozen=True)
class Entrant:
    """One side of a match, described by what it is built from."""

    key: str
    label: str
    player: str
    arena_id: str
    ancestry: dict[str, float]  # share of each authoring model, summing to 1
    parents: tuple[str, ...]
    tags: frozenset[str]
    crossed: bool


def lineage(
    candidate: CandidateRecord,
    candidates: dict[str, CandidateRecord],
    seen: frozenset[str] = frozenset(),
) -> tuple[dict[str, float], bool]:
    """Authoring-model shares of a candidate, and whether it crosses two or more models.

    A candidate evolved from a published baseline is its author's own work. One whose
    ancestry reaches a second model is a cross, and is shared among its sources.
    """
    seen = seen | {candidate.candidate_id}
    parents = [candidates[p] for p in candidate.parent_ids if p in candidates and p not in seen]
    inherited: Counter[str] = Counter()
    for parent in parents:
        for model, share in lineage(parent, candidates, seen)[0].items():
            if model != BASELINE_MODEL:
                inherited[model] += share
    total = sum(inherited.values())
    shares = {model: share / total for model, share in inherited.items()} if total else {}
    if not shares or candidate.model_id == BASELINE_MODEL:
        return {candidate.model_id: 1.0}, False
    if candidate.island != HYBRID_ISLAND and candidate.model_id not in shares:
        # One model evolving another model's work. The hybrid island has no model of its own.
        shares = {model: share / 2 for model, share in shares.items()} | {candidate.model_id: 0.5}
    return shares, len(shares) > 1


@dataclass(frozen=True)
class MatchTable:
    entrants: dict[str, Entrant]
    matches: list[MatchRecord]
    sides: list[tuple[str, str]]
    outcome: np.ndarray
    weight: np.ndarray
    cluster: np.ndarray  # cluster index of each match
    cluster_stratum: list[tuple[str, bool]]  # (arena, is per-instance) of each cluster
    excluded_unverified: int

    @property
    def n_clusters(self) -> int:
        return len(self.cluster_stratum)

    def clusters_by_arena(self) -> dict[str, int]:
        return dict(Counter(arena for arena, _ in self.cluster_stratum))


def _entrant(match: MatchRecord, side: str, state: ArenaState) -> Entrant:
    player = getattr(match, f"player_{side}")
    record = state.candidates.get(getattr(match, f"candidate_{side}_id"))
    if record is None:  # adapters may log a match without saying which candidate played
        return Entrant(
            key=f"{match.arena_id}/{player}",
            label=player,
            player=player,
            arena_id=match.arena_id,
            ancestry={player: 1.0},
            parents=(),
            tags=frozenset(),
            crossed=False,
        )
    ancestry, crossed = lineage(record, state.candidates)
    return Entrant(
        key=record.candidate_id,
        label=record.name,
        player=player,
        arena_id=record.arena_id,
        ancestry=ancestry,
        parents=tuple(p for p in record.parent_ids if p in state.candidates),
        tags=frozenset(record.strategy_tags),
        crossed=crossed,
    )


def _evidence_unit(match: MatchRecord, state: ArenaState) -> str:
    """Matches with the same unit reuse the same evidence and must be resampled together.

    Per-instance matches share an instance. Benchmark-level matches between candidates
    from one sub-benchmark all replay that sub-benchmark's few results.
    """
    if match.match_type != "instance_h2h":
        a = state.candidates.get(match.candidate_a_id)
        b = state.candidates.get(match.candidate_b_id)
        if a and b and stratum_of(a) == stratum_of(b) != FULL_BENCHMARK:
            return stratum_of(a)
    return match.instance_id


def build_match_table(state: ArenaState, cluster_by_evidence: bool = True) -> MatchTable:
    """Every verified pairwise match, with entrants resolved and evidence clustered."""
    entrants: dict[str, Entrant] = {}
    matches, sides, clusters = [], [], []
    index: dict[tuple, int] = {}
    strata: list[tuple[str, bool]] = []
    excluded = 0
    for match in state.matches:
        records = [state.candidates.get(i) for i in (match.candidate_a_id, match.candidate_b_id)]
        if any(r is not None and not r.verified for r in records):
            excluded += 1
            continue
        a, b = _entrant(match, "a", state), _entrant(match, "b", state)
        if a.key == b.key or match.weight <= 0:
            continue
        entrants[a.key], entrants[b.key] = a, b
        unit = _evidence_unit(match, state) if cluster_by_evidence else match.match_id
        stratum = (match.arena_id, match.match_type == "instance_h2h")
        if (stratum, unit) not in index:
            index[stratum, unit] = len(strata)
            strata.append(stratum)
        matches.append(match)
        sides.append((a.key, b.key))
        clusters.append(index[stratum, unit])
    if not matches:
        raise ValueError("the archive has no verified matches to fit")
    return MatchTable(
        entrants=entrants,
        matches=matches,
        sides=sides,
        outcome=np.clip([m.outcome for m in matches], 0.0, 1.0),
        weight=np.array([m.weight for m in matches], dtype=float),
        cluster=np.array(clusters),
        cluster_stratum=strata,
        excluded_unverified=excluded,
    )


# --------------------------------------------------------------------------- Design


@dataclass(frozen=True)
class Component:
    kind: str  # "model", "hybrid", "domain" or "strategy"
    name: str
    prior_sd: float  # Elo


class Design:
    """Component features of every entrant, and the distinct comparisons they imply."""

    def __init__(
        self, table: MatchTable, blocks: Sequence[str] = FULL_MODEL, priors: Priors = Priors()
    ) -> None:
        self.table = table
        self.blocks = tuple(blocks)
        self.absorbed_tags: list[str] = []  # carried by crosses only: the hybrid term itself
        self.inert_tags: list[str] = []  # never differ between two opponents
        columns = self._columns(priors)
        self.components = [component for component, _ in columns]
        keys = list(table.entrants)
        features = np.array([[f.get(k, 0.0) for _, f in columns] for k in keys])
        self.features = dict(zip(keys, features))
        self.precision = np.array(
            [(ELO_PER_LOGIT / c.prior_sd) ** 2 for c in self.components]
        )

        # Collapse matches to distinct comparisons, folding "B vs A" onto "A vs B".
        signed = np.array([self.features[a] - self.features[b] for a, b in table.sides])
        first = np.array([row[np.flatnonzero(row)[0]] if row.any() else 1.0 for row in signed])
        self.flipped = first < 0
        signed[self.flipped] *= -1
        self.rows, self.row_of_match = np.unique(signed, axis=0, return_inverse=True)

    def _columns(self, priors: Priors) -> list[tuple[Component, dict[str, float]]]:
        entrants = self.table.entrants
        models = sorted(
            {m for e in entrants.values() for m in e.ancestry},
            key=lambda m: (m == BASELINE_MODEL, m),
        )
        arenas = sorted({e.arena_id for e in entrants.values()})
        columns = [
            (
                Component("model", model, priors.model),
                {k: e.ancestry.get(model, 0.0) for k, e in entrants.items()},
            )
            for model in models
        ]
        crossed = {k: 1.0 for k, e in entrants.items() if e.crossed}
        if "hybrid" in self.blocks and crossed:
            columns.append((Component("hybrid", "hybrid", priors.hybrid), crossed))
        if "domain" in self.blocks:
            for arena in arenas:
                for model in models:
                    shares = {
                        k: e.ancestry[model]
                        for k, e in entrants.items()
                        if e.arena_id == arena and model in e.ancestry
                    }
                    if shares:
                        name = f"{model} @ {arena}"
                        columns.append((Component("domain", name, priors.domain), shares))
        if "strategy" in self.blocks:
            columns += self._strategy_columns(priors, crossed)
        return columns

    def _strategy_columns(
        self, priors: Priors, crossed: dict[str, float]
    ) -> list[tuple[Component, dict[str, float]]]:
        """One column per set of tags that always travel together.

        Tags carried by exactly the same entrants cannot be told apart, so they share a
        column. Its prior is the sum of its members' priors, which leaves the fit
        unchanged compared with keeping them separate.
        """
        carriers: dict[frozenset[str], list[str]] = {}
        for tag in sorted({t for e in self.table.entrants.values() for t in e.tags}):
            holders = frozenset(k for k, e in self.table.entrants.items() if tag in e.tags)
            carriers.setdefault(holders, []).append(tag)
        columns = []
        for holders, tags in carriers.items():
            if crossed and holders == frozenset(crossed):
                self.absorbed_tags += tags
            elif all((a in holders) == (b in holders) for a, b in self.table.sides):
                self.inert_tags += tags
            else:
                sd = priors.strategy * math.sqrt(len(tags))
                component = Component("strategy", " + ".join(tags), sd)
                columns.append((component, dict.fromkeys(holders, 1.0)))
        return columns

    def games_and_wins(self, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Weighted games and wins, shape (clusters, distinct comparisons)."""
        table = self.table
        wins = np.where(self.flipped, 1.0 - outcome, outcome) * table.weight
        shape = (table.n_clusters, len(self.rows))
        games, won = np.zeros(shape), np.zeros(shape)
        np.add.at(games, (table.cluster, self.row_of_match), table.weight)
        np.add.at(won, (table.cluster, self.row_of_match), wins)
        return games, won

    def vector(self, kind: str, name: str) -> np.ndarray:
        found = [c.kind == kind and c.name == name for c in self.components]
        if sum(found) != 1:
            raise KeyError((kind, name))
        return np.array(found, dtype=float)


# -------------------------------------------------------------------------- Fitting


def _log_likelihood(eta: np.ndarray, games: np.ndarray, wins: np.ndarray) -> np.ndarray:
    return (wins * eta - games * np.logaddexp(0.0, eta)).sum(axis=-1)


def fit_newton(
    rows: np.ndarray,
    games: np.ndarray,
    wins: np.ndarray,
    precision: np.ndarray,
    prior_mean: np.ndarray | None = None,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> tuple[np.ndarray, int]:
    """Maximum a posteriori fits by Newton-Raphson, many at once.

    `games` and `wins` have shape (fits, comparisons). The objective is strictly
    concave and each step is halved until it improves, so every fit reaches its one
    optimum. Returns logits of shape (fits, components) and the iterations used.
    """
    prior_mean = np.zeros((len(games), rows.shape[1])) if prior_mean is None else prior_mean
    theta = prior_mean.copy()
    products = rows[:, :, None] * rows[:, None, :]

    def objective(t: np.ndarray) -> np.ndarray:
        penalty = 0.5 * ((t - prior_mean) ** 2) @ precision
        return _log_likelihood(t @ rows.T, games, wins) - penalty

    value = objective(theta)
    for iteration in range(1, max_iterations + 1):
        p = 1.0 / (1.0 + np.exp(-(theta @ rows.T)))
        gradient = (wins - games * p) @ rows - (theta - prior_mean) * precision
        information = np.tensordot(games * p * (1.0 - p), products, axes=1) + np.diag(precision)
        step = np.linalg.solve(information, gradient[..., None])[..., 0]
        decrement = (gradient * step).sum(axis=1)
        if decrement.max() < tolerance:
            return theta, iteration
        size = np.ones(len(theta))
        for _ in range(50):
            proposal = theta + size[:, None] * step
            proposed = objective(proposal)
            worse = proposed < value - 1e-12 * np.abs(value)
            if not worse.any():
                break
            size[worse] /= 2.0
        theta, value = proposal, proposed
    raise RuntimeError(f"Newton-Raphson did not converge in {max_iterations} iterations")


def fit_lbfgs(
    rows: np.ndarray, games: np.ndarray, wins: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """The same optimum by a first-order method. Used only to check `fit_newton`."""

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = rows @ theta
        p = 1.0 / (1.0 + np.exp(-eta))
        value = -_log_likelihood(eta, games, wins) + 0.5 * (theta**2) @ precision
        return float(value), -((wins - games * p) @ rows) + theta * precision

    options = {"maxiter": 20_000, "maxfun": 40_000, "ftol": 1e-16, "gtol": 1e-10}
    start = np.zeros(rows.shape[1])
    return minimize(loss, start, jac=True, method="L-BFGS-B", options=options).x


def bounded_sides(
    rows: np.ndarray, games: np.ndarray, wins: np.ndarray, contrast: np.ndarray
) -> tuple[bool, bool]:
    """Whether the matches alone bound `contrast` (from below, from above).

    A direction is free if following it never makes an observed result less likely: it
    must not lower a comparison that was always won, raise one always lost, or move one
    with mixed results. If a free direction changes the contrast, no amount of trust in
    the data limits it that way, and the reported size comes from the prior.
    """
    won, lost = wins >= games - 1e-12, wins <= 1e-12
    mixed = ~(won | lost)
    inequalities = np.vstack([-rows[won], rows[lost]])
    scale = max(np.abs(contrast).max(), 1e-12)

    def can_move(direction: float) -> bool:
        result = linprog(
            -direction * contrast / scale,
            A_ub=inequalities if len(inequalities) else None,
            b_ub=np.zeros(len(inequalities)) if len(inequalities) else None,
            A_eq=rows[mixed] if mixed.any() else None,
            b_eq=np.zeros(int(mixed.sum())) if mixed.any() else None,
            bounds=(-1.0, 1.0),
        )
        if not result.success:
            raise RuntimeError(f"support check failed: {result.message}")
        return -result.fun > 1e-7

    return not can_move(-1.0), not can_move(1.0)


# ------------------------------------------------------------------------ Inference


@dataclass(frozen=True)
class Contrast:
    name: str
    vector: np.ndarray


@dataclass(frozen=True)
class Estimate:
    name: str
    elo: float
    low: float  # 95% interval
    high: float
    p_value: float  # two-sided bootstrap
    bounded_below: bool
    bounded_above: bool

    @property
    def identified(self) -> bool:
        """The matches pin this down by themselves. Otherwise the prior sets its size."""
        return self.bounded_below and self.bounded_above

    @property
    def significant(self) -> bool:
        """The interval excludes zero, on a side the matches bound."""
        return (self.low > 0 and self.bounded_below) or (self.high < 0 and self.bounded_above)


@dataclass(frozen=True)
class Resamples:
    """Shared randomness, so paired quantities are compared resample by resample."""

    counts: np.ndarray  # (resamples, clusters): times each cluster was drawn
    seed: int

    @classmethod
    def draw(
        cls, table: MatchTable, n_boot: int, seed: int, copies: np.ndarray | None = None
    ) -> Resamples:
        """Redraw clusters within each stratum. `copies` weights them, to resample a resample."""
        rng = np.random.default_rng(seed)
        copies = np.ones(table.n_clusters) if copies is None else copies
        counts = np.zeros((n_boot, table.n_clusters))
        for stratum in sorted(set(table.cluster_stratum)):
            members = np.flatnonzero([s == stratum for s in table.cluster_stratum])
            share = copies[members] / copies[members].sum()
            counts[:, members] = rng.multinomial(len(members), share, size=n_boot)
        return cls(counts, seed)

    def prior_means(self, design: Design) -> np.ndarray:
        rng = np.random.default_rng([self.seed, 1])
        shape = (len(self.counts), len(design.precision))
        return rng.standard_normal(shape) / np.sqrt(design.precision)


@dataclass(frozen=True)
class Fit:
    design: Design
    games: np.ndarray  # (clusters, comparisons)
    wins: np.ndarray
    theta: np.ndarray  # logits
    iterations: int
    draws: np.ndarray  # (resamples, components), logits

    @classmethod
    def run(cls, design: Design, resamples: Resamples, outcome: np.ndarray | None = None) -> Fit:
        games, wins = design.games_and_wins(design.table.outcome if outcome is None else outcome)
        theta, iterations = fit_newton(
            design.rows, games.sum(0)[None], wins.sum(0)[None], design.precision
        )
        draws, _ = fit_newton(
            design.rows,
            resamples.counts @ games,
            resamples.counts @ wins,
            design.precision,
            resamples.prior_means(design),
        )
        return cls(design, games, wins, theta[0], iterations, draws)

    def elo(self, vector: np.ndarray) -> float:
        return float(ELO_PER_LOGIT * vector @ self.theta)

    def draws_elo(self, vector: np.ndarray) -> np.ndarray:
        return ELO_PER_LOGIT * self.draws @ vector

    def estimate(self, contrast: Contrast) -> Estimate:
        below, above = bounded_sides(
            self.design.rows, self.games.sum(0), self.wins.sum(0), contrast.vector
        )
        return summarize(
            contrast.name, self.elo(contrast.vector), self.draws_elo(contrast.vector), below, above
        )

    @property
    def log_loss(self) -> float:
        """Mean negative log-likelihood per game."""
        eta = self.design.rows @ self.theta
        return float(-_log_likelihood(eta, self.games.sum(0), self.wins.sum(0)) / self.games.sum())

    def optimizer_gap_elo(self) -> float:
        """Largest disagreement with an independent L-BFGS fit, over all comparisons."""
        other = fit_lbfgs(
            self.design.rows, self.games.sum(0), self.wins.sum(0), self.design.precision
        )
        return float(ELO_PER_LOGIT * np.abs(self.design.rows @ (self.theta - other)).max())


def summarize(name: str, elo: float, draws: np.ndarray, below: bool, above: bool) -> Estimate:
    low, high = np.percentile(draws, [2.5, 97.5])
    tail = min((draws <= 0).sum(), (draws >= 0).sum()) + 1
    return Estimate(
        name, elo, float(low), float(high), min(1.0, 2.0 * tail / (len(draws) + 1)), below, above
    )


def interval_coverage(
    state: ArenaState, replicates: int = 200, n_boot: int = 300, seed: int = 0, priors: Priors = Priors()
) -> float:
    """How often the nominal 95% uplift interval holds the truth, by nested bootstrap.

    Takes the archive's own estimate as the truth, resamples the evidence into new
    archives, and builds the interval from each of them. Too slow for every audit: the
    archive of 2026-12-25 took two minutes for 1,000 replicates, and gave 94.3%.
    """
    design = Design(build_match_table(state), FULL_MODEL, priors)
    games, wins = design.games_and_wins(design.table.outcome)
    uplift = _uplift_contrasts(design)[0].vector
    fit = fit_newton(design.rows, games.sum(0)[None], wins.sum(0)[None], design.precision)[0]
    truth = fit[0] @ uplift
    hits = 0
    for i, copies in enumerate(Resamples.draw(design.table, replicates, seed).counts, start=1):
        inner = Resamples.draw(design.table, n_boot, seed + i, copies)
        draws, _ = fit_newton(
            design.rows,
            inner.counts @ games,
            inner.counts @ wins,
            design.precision,
            inner.prior_means(design),
        )
        low, high = np.percentile(draws @ uplift, [2.5, 97.5])
        hits += low <= truth <= high
    return hits / replicates


def held_out_log_loss(design: Design, folds: int = 10, seed: int = 0) -> float:
    """Log loss per game on evidence clusters the fit never saw."""
    table = design.table
    games, wins = design.games_and_wins(table.outcome)
    fold = np.empty(table.n_clusters, dtype=int)
    rng = np.random.default_rng(seed)
    offset = 0
    for stratum in sorted(set(table.cluster_stratum)):  # spread each stratum over all folds
        members = np.flatnonzero([s == stratum for s in table.cluster_stratum])
        fold[rng.permutation(members)] = (np.arange(len(members)) + offset) % folds
        offset += len(members)
    held_out = (fold == np.arange(folds)[:, None]).astype(float)
    theta, _ = fit_newton(
        design.rows, (1.0 - held_out) @ games, (1.0 - held_out) @ wins, design.precision
    )
    return float(
        -_log_likelihood(theta @ design.rows.T, held_out @ games, held_out @ wins).sum()
        / games.sum()
    )


# ----------------------------------------------------------- What the crossing achieved


@dataclass(frozen=True)
class CrossingRecord:
    """A crossed candidate against its parents, on instances all of them solved."""

    key: str
    label: str
    arena_id: str
    better: int  # than the best parent on that instance
    equal: int
    worse: int
    parent_totals: dict[str, float]  # by parent candidate id
    better_than_parent: dict[str, int]  # instances won against each parent
    best_parent_per_instance: float  # total if it had only copied the better parent
    crossed_total: float
    improved_by_family: dict[str, tuple[int, int, float]]  # improved, instances, score gained

    @property
    def instances(self) -> int:
        return self.better + self.equal + self.worse

    @property
    def cannot_lose(self) -> bool:
        """It never trails its better parent, so positive uplift is guaranteed."""
        return self.worse == 0


def _scores(table: MatchTable) -> dict[tuple[str, str], dict[str, float]]:
    """Score of every entrant on every instance it was matched on."""
    scores: dict[tuple[str, str], dict[str, float]] = {}
    for match, (a, b) in zip(table.matches, table.sides):
        on_instance = scores.setdefault((match.arena_id, match.instance_id), {})
        for key, score in ((a, match.score_a), (b, match.score_b)):
            if score is not None:
                on_instance[key] = float(score)
    return scores


def _compare(ours: float, theirs: float, maximize: bool) -> float:
    if ours == theirs:
        return 0.5
    return float((ours > theirs) == maximize)


def crossing_records(state: ArenaState, table: MatchTable) -> list[CrossingRecord]:
    scores = _scores(table)
    families = {
        (m.arena_id, m.instance_id): str(m.metadata.get("family", "all")) for m in table.matches
    }
    records = []
    for key, entrant in table.entrants.items():
        if not entrant.crossed or not entrant.parents:
            continue
        maximize = state.arenas[entrant.arena_id].direction == "maximize"
        best_of = max if maximize else min
        tally: Counter[float] = Counter()
        parent_totals = dict.fromkeys(entrant.parents, 0.0)
        better_than = dict.fromkeys(entrant.parents, 0)
        best_total = crossed_total = 0.0
        by_family: dict[str, tuple[int, int, float]] = {}
        per_instance = {
            (m.arena_id, m.instance_id) for m in table.matches if m.match_type == "instance_h2h"
        }
        for where in sorted(per_instance):
            on_instance = scores[where]
            if where[0] != entrant.arena_id or key not in on_instance:
                continue
            if not all(p in on_instance for p in entrant.parents):
                continue
            best = best_of(on_instance[p] for p in entrant.parents)
            result = _compare(on_instance[key], best, maximize)
            tally[result] += 1
            best_total += best
            crossed_total += on_instance[key]
            for parent in entrant.parents:
                parent_totals[parent] += on_instance[parent]
                better_than[parent] += _compare(on_instance[key], on_instance[parent], maximize) == 1.0
            improved, seen, gained = by_family.get(families[where], (0, 0, 0.0))
            by_family[families[where]] = (
                improved + (result == 1.0),
                seen + 1,
                gained + abs(on_instance[key] - best) * (result == 1.0),
            )
        if tally:
            records.append(
                CrossingRecord(
                    key=key,
                    label=entrant.label,
                    arena_id=entrant.arena_id,
                    better=tally[1.0],
                    equal=tally[0.5],
                    worse=tally[0.0],
                    parent_totals=parent_totals,
                    better_than_parent=better_than,
                    best_parent_per_instance=best_total,
                    crossed_total=crossed_total,
                    improved_by_family=by_family,
                )
            )
    return records


def copied_parent_outcomes(state: ArenaState, table: MatchTable) -> np.ndarray:
    """Match outcomes if every crossed candidate had just copied its better parent.

    Refitting on these separates the uplift anyone gets by picking the better of two
    known answers from the uplift that needed a new one.
    """
    scores = _scores(table)
    outcome = table.outcome.copy()
    for i, (match, (a, b)) in enumerate(zip(table.matches, table.sides)):
        crossed_a, crossed_b = table.entrants[a].crossed, table.entrants[b].crossed
        if crossed_a == crossed_b or match.score_a is None or match.score_b is None:
            continue
        parents = table.entrants[a if crossed_a else b].parents
        on_instance = scores[match.arena_id, match.instance_id]
        if not parents or not all(p in on_instance for p in parents):
            continue
        maximize = state.arenas[match.arena_id].direction == "maximize"
        copied = (max if maximize else min)(on_instance[p] for p in parents)
        if crossed_a:
            outcome[i] = _compare(copied, match.score_b, maximize)
        else:
            outcome[i] = _compare(match.score_a, copied, maximize)
    return outcome


# ---------------------------------------------------------------------- Full analysis


@dataclass(frozen=True)
class SpecificationRow:
    name: str
    components: int
    distinct_directions: int  # rank: how many independent things the matches can teach
    log_loss: float
    held_out_log_loss: float
    hybrid_coefficient: float | None
    uplift: float | None


@dataclass(frozen=True)
class HeadToHead:
    arena_id: str
    a: str
    b: str
    wins: int
    draws: int
    losses: int


@dataclass
class Attribution:
    table: MatchTable
    n_boot: int
    seed: int
    priors: Priors
    uplift: Estimate | None  # crossed candidates over their average parent
    uplift_over: list[Estimate]  # over each parent
    copying: Estimate | None  # part explained by copying the better parent
    beyond_copying: Estimate | None
    hybrid_coefficient: Estimate | None  # uplift net of strategy tags
    models: list[Estimate]  # core model, pooled over arenas
    domains: dict[str, list[Estimate]]  # strength in each arena, tags left out
    strategies: list[Estimate]
    specifications: list[SpecificationRow]
    strategy_prior_sensitivity: list[tuple[float, float, float]]  # sd, coefficient, uplift
    match_level_interval: tuple[float, float] | None  # uplift CI if matches were independent
    crossings: list[CrossingRecord]
    head_to_head: list[HeadToHead]
    absorbed_tags: list[str]
    inert_tags: list[str]
    newton_iterations: int
    optimizer_gap_elo: float
    outcomes_disagreeing_with_scores: int


def _mean(vectors: Sequence[np.ndarray]) -> np.ndarray:
    return np.mean(np.array(vectors), axis=0)


def _uplift_contrasts(design: Design) -> tuple[Contrast, list[Contrast]] | None:
    """Crossed candidates over their average parent, and over each parent model."""
    entrants, features = design.table.entrants, design.features
    crosses = [
        (e, [p for p in e.parents if p in features])
        for e in entrants.values()
        if e.crossed and any(p in features for p in e.parents)
    ]
    if not crosses:
        return None
    average = _mean([features[e.key] - _mean([features[p] for p in ps]) for e, ps in crosses])
    by_parent: dict[str, list[np.ndarray]] = {}
    for entrant, parents in crosses:
        for p in parents:
            by_parent.setdefault(entrants[p].player, []).append(
                features[entrant.key] - features[p]
            )
    return (
        Contrast("vs average parent", average),
        [Contrast(f"vs {player}", _mean(v)) for player, v in sorted(by_parent.items())],
    )


def _domain_contrasts(design: Design, arena_id: str) -> list[Contrast]:
    """Each player's strength in one arena, against the mean of the individual models."""
    table = design.table
    total: dict[str, np.ndarray] = {}
    weight: Counter[str] = Counter()
    individual: set[str] = set()
    for match, sides, w in zip(table.matches, table.sides, table.weight):
        if match.arena_id != arena_id:
            continue
        for key in sides:
            entrant = table.entrants[key]
            total[entrant.player] = total.get(entrant.player, 0.0) + w * design.features[key]
            weight[entrant.player] += w
            if not entrant.crossed and entrant.player != BASELINE_MODEL:
                individual.add(entrant.player)
    strength = {player: total[player] / weight[player] for player in total}
    center = _mean([strength[p] for p in sorted(individual or strength)])
    return [Contrast(player, strength[player] - center) for player in sorted(strength)]


def _model_contrasts(design: Design) -> list[Contrast]:
    names = [c.name for c in design.components if c.kind == "model"]
    individual = [n for n in names if n != BASELINE_MODEL]
    center = _mean([design.vector("model", n) for n in individual])
    contrasts = [Contrast(n, design.vector("model", n) - center) for n in names]
    if any(c.kind == "hybrid" for c in design.components):
        contrasts.append(Contrast("hybrid", design.vector("hybrid", "hybrid")))
    return contrasts


def _specification_row(name: str, table: MatchTable, blocks, priors: Priors) -> SpecificationRow:
    design = Design(table, blocks, priors)
    games, wins = design.games_and_wins(table.outcome)
    theta = fit_newton(design.rows, games.sum(0)[None], wins.sum(0)[None], design.precision)[0][0]
    uplift = _uplift_contrasts(design)
    has_term = any(c.kind == "hybrid" for c in design.components)
    loss = -_log_likelihood(design.rows @ theta, games.sum(0), wins.sum(0)) / games.sum()
    return SpecificationRow(
        name=name,
        components=len(design.components),
        distinct_directions=int(np.linalg.matrix_rank(design.rows)),
        log_loss=float(loss),
        held_out_log_loss=held_out_log_loss(design),
        hybrid_coefficient=(
            float(ELO_PER_LOGIT * design.vector("hybrid", "hybrid") @ theta) if has_term else None
        ),
        uplift=float(ELO_PER_LOGIT * uplift[0].vector @ theta) if uplift else None,
    )


def _head_to_head(table: MatchTable) -> list[HeadToHead]:
    tally: dict[tuple[str, str, str], Counter[float]] = {}
    for match, (a, b), y in zip(table.matches, table.sides, table.outcome):
        pa, pb = table.entrants[a].player, table.entrants[b].player
        if pa > pb:
            pa, pb, y = pb, pa, 1.0 - y
        tally.setdefault((match.arena_id, pa, pb), Counter())[float(y)] += 1
    return [
        HeadToHead(arena, a, b, wins=t[1.0], draws=t[0.5], losses=t[0.0])
        for (arena, a, b), t in sorted(tally.items())
    ]


def attribute(
    state: ArenaState, n_boot: int = 1000, seed: int = 20261225, priors: Priors = Priors()
) -> Attribution:
    """Fit every specification and bootstrap every quantity the report needs."""
    table = build_match_table(state)
    resamples = Resamples.draw(table, n_boot, seed)
    design = Design(table, FULL_MODEL, priors)
    fit = Fit.run(design, resamples)
    core = Fit.run(Design(table, CORE_MODEL, priors), resamples)
    by_domain = Fit.run(Design(table, DOMAIN_MODEL, priors), resamples)

    uplift = copying = beyond = coefficient = match_level = None
    uplift_over: list[Estimate] = []
    contrasts = _uplift_contrasts(design)
    if contrasts:
        average, over_each = contrasts
        uplift = fit.estimate(average)
        uplift_over = [fit.estimate(c) for c in over_each]
        copied = Fit.run(design, resamples, copied_parent_outcomes(state, table))
        copying = copied.estimate(Contrast("copying the better parent", average.vector))
        beyond = summarize(
            "beyond copying",
            uplift.elo - copying.elo,
            fit.draws_elo(average.vector) - copied.draws_elo(average.vector),
            below=uplift.bounded_below and copying.bounded_above,
            above=uplift.bounded_above and copying.bounded_below,
        )
        coefficient = fit.estimate(
            Contrast("hybrid, net of strategy tags", design.vector("hybrid", "hybrid"))
        )
        loose = build_match_table(state, cluster_by_evidence=False)
        loose_design = Design(loose, FULL_MODEL, priors)
        loose_fit = Fit.run(loose_design, Resamples.draw(loose, n_boot, seed))
        naive = loose_fit.estimate(_uplift_contrasts(loose_design)[0])
        match_level = (naive.low, naive.high)

    disagreements = sum(
        m.score_a is not None
        and m.score_b is not None
        and _compare(m.score_a, m.score_b, state.arenas[m.arena_id].direction == "maximize") != y
        for m, y in zip(table.matches, table.outcome)
    )
    sensitivity = []
    if coefficient:
        for sd in (25.0, 50.0, 100.0, 200.0, 400.0):
            scaled = Priors(priors.model, priors.hybrid, priors.domain, sd)
            row = _specification_row("", table, FULL_MODEL, scaled)
            sensitivity.append((sd, row.hybrid_coefficient, row.uplift))

    return Attribution(
        table=table,
        n_boot=n_boot,
        seed=seed,
        priors=priors,
        uplift=uplift,
        uplift_over=uplift_over,
        copying=copying,
        beyond_copying=beyond,
        hybrid_coefficient=coefficient,
        models=[core.estimate(c) for c in _model_contrasts(core.design)],
        domains={
            arena: [by_domain.estimate(c) for c in _domain_contrasts(by_domain.design, arena)]
            for arena in sorted({m.arena_id for m in table.matches})
        },
        strategies=[
            fit.estimate(Contrast(c.name, design.vector("strategy", c.name)))
            for c in design.components
            if c.kind == "strategy"
        ],
        specifications=[
            _specification_row("models only", table, ("model",), priors),
            _specification_row("+ hybrid term", table, CORE_MODEL, priors),
            _specification_row("+ domain terms", table, DOMAIN_MODEL, priors),
            _specification_row("+ strategy terms", table, FULL_MODEL, priors),
        ],
        strategy_prior_sensitivity=sensitivity,
        match_level_interval=match_level,
        crossings=crossing_records(state, table),
        head_to_head=_head_to_head(table),
        absorbed_tags=design.absorbed_tags,
        inert_tags=design.inert_tags,
        newton_iterations=fit.iterations,
        optimizer_gap_elo=fit.optimizer_gap_elo(),
        outcomes_disagreeing_with_scores=int(disagreements),
    )
