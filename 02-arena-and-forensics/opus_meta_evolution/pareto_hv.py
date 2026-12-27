"""Exact 2D/3D Pareto hypervolume, marginal contributions and frontier gaps.

Geometry happens in *gain space*: each objective becomes "improvement over a
reference value", so bigger is always better and a point dominates the box from
the origin to its gains. A point that fails to beat the reference on any one
objective dominates nothing.

The sweeps only add, subtract, multiply and compare. They are exact for `int`
and `Fraction` gains, and accurate to rounding for floats.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from arena_io import (
    BASELINE_ISLAND,
    ArenaState,
    CandidateRecord,
    CodecSession,
    stratum_of,
    stratum_order,
)
from engine.map_elites import build_grid_for_arena

Gains = Sequence  # one number per objective

# ------------------------------------------------------------------- Geometry


def dominates(a: Gains, b: Gains) -> bool:
    """At least as good everywhere and better somewhere."""
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_front(gains: Sequence[Gains]) -> list[int]:
    """Indices of the points nothing dominates. Exact ties are all kept."""
    return [i for i, g in enumerate(gains) if not any(dominates(h, g) for h in gains)]


def _positive(gains: Sequence[Gains]) -> list[Gains]:
    return [g for g in gains if all(v > 0 for v in g)]


def hypervolume_2d(gains: Sequence[Gains]):
    """Area of the union of [0, x] x [0, y] boxes, sweeping x from high to low."""
    area = ceiling = 0
    for x, y in sorted(_positive(gains), key=lambda g: g[0], reverse=True):
        if y > ceiling:
            area += x * (y - ceiling)
            ceiling = y
    return area


def _add_to_staircase(xs: list, ys: list, x, y):
    """Insert (x, y) into a staircase (xs rising, ys falling); return the area it adds."""
    right = bisect_left(xs, x)
    height = ys[right] if right < len(xs) else 0  # tallest step reaching x or beyond
    if height >= y:
        return 0
    left = right
    while left > 0 and ys[left - 1] <= y:
        left -= 1
    added, edge = 0, xs[left - 1] if left > 0 else 0
    for i in range(left, right):
        added += (xs[i] - edge) * (y - ys[i])
        edge = xs[i]
    added += (x - edge) * (y - height)
    if right < len(xs) and xs[right] == x:
        right += 1
    xs[left:right], ys[left:right] = [x], [y]
    return added


def hypervolume_3d(gains: Sequence[Gains]):
    """Volume of the union of boxes, sweeping z from high to low.

    Between two z levels the cross-section is a 2D staircase that only grows, so
    its area is maintained incrementally.
    """
    volume = area = 0
    previous_z = None
    xs: list = []
    ys: list = []
    for x, y, z in sorted(_positive(gains), key=lambda g: g[2], reverse=True):
        if previous_z is not None:
            volume += area * (previous_z - z)
        previous_z = z
        area += _add_to_staircase(xs, ys, x, y)
    return volume if previous_z is None else volume + area * previous_z


def hypervolume(gains: Sequence[Gains]):
    """Exact dominated hypervolume in 1, 2 or 3 objectives."""
    if not gains:
        return 0
    dimensions = {len(g) for g in gains}
    if len(dimensions) != 1:
        raise ValueError(f"points disagree on the number of objectives: {sorted(dimensions)}")
    match dimensions.pop():
        case 1:
            return max((g[0] for g in _positive(gains)), default=0)
        case 2:
            return hypervolume_2d(gains)
        case 3:
            return hypervolume_3d(gains)
        case d:
            raise ValueError(f"exact hypervolume supports 1 to 3 objectives, got {d}")


def exclusive_contributions(gains: Sequence[Gains]) -> list:
    """Hypervolume that would disappear if this one point were removed."""
    total = hypervolume(gains)
    return [total - hypervolume([*gains[:i], *gains[i + 1 :]]) for i in range(len(gains))]


def shapley_contributions(gains: Sequence[Gains]) -> list:
    """Shapley value of each point in the game v(S) = hypervolume(S).

    Every bit of volume is worth the same to any coalition covering it, so Shapley
    splits it evenly among the points that cover it. Slicing space at the points'
    own coordinates makes that exact without visiting 2^n coalitions.
    """
    shares = [0] * len(gains)

    def split(covering: list[tuple[int, Gains]], axis: int, measure) -> None:
        if covering and axis == len(covering[0][1]):
            for index, _ in covering:
                shares[index] += measure / len(covering)
            return
        floor = 0
        for level in sorted({g[axis] for _, g in covering}):
            reaching = [(i, g) for i, g in covering if g[axis] >= level]
            split(reaching, axis + 1, measure * (level - floor))
            floor = level

    split([(i, g) for i, g in enumerate(gains) if all(v > 0 for v in g)], 0, 1)
    return shares


# ------------------------------------------------------------------- Frontiers


@dataclass(frozen=True)
class Objective:
    name: str
    maximize: bool
    reference: float
    label: str = ""

    def gain(self, value):
        return value - self.reference if self.maximize else self.reference - value

    def value(self, gain):
        return self.reference + gain if self.maximize else self.reference - gain


@dataclass(frozen=True)
class Point:
    key: str
    label: str
    group: str  # who made it: island or codec family
    evolved: bool  # False for published baselines
    values: tuple[float, ...]
    generation: int = 0


@dataclass(frozen=True)
class Gap:
    """Open space between two neighbours on a 2D frontier.

    `ceiling` is the most hypervolume one new point can add without beating either
    neighbour on that neighbour's own best axis. `target` is the midpoint between
    them, which adds a quarter of that.
    """

    left: str
    right: str
    ceiling: float
    target: tuple[float, ...]
    target_gain: float


@dataclass
class Frontier:
    name: str
    objectives: tuple[Objective, ...]
    points: list[Point]
    reference_rule: str
    hypervolume: float = field(init=False)
    reference_hypervolume: float = field(init=False)
    exclusive: list[float] = field(init=False)
    shapley: list[float] = field(init=False)
    front: list[int] = field(init=False)

    def __post_init__(self) -> None:
        gains = self.gains
        self.hypervolume = hypervolume(gains)
        self.reference_hypervolume = hypervolume(
            [g for g, p in zip(gains, self.points) if not p.evolved]
        )
        self.exclusive = exclusive_contributions(gains)
        self.shapley = shapley_contributions(gains)
        self.front = [i for i in pareto_front(gains) if all(v > 0 for v in gains[i])]
        self.front.sort(key=lambda i: gains[i][0])

    @property
    def gains(self) -> list[tuple[float, ...]]:
        return [
            tuple(o.gain(v) for o, v in zip(self.objectives, p.values)) for p in self.points
        ]

    @property
    def evolved_gain(self) -> float | None:
        """Hypervolume the arena's own candidates add to the published baselines.

        None if no baseline was measured here: there is then nothing to gain on.
        """
        if all(p.evolved for p in self.points):
            return None
        return self.hypervolume - self.reference_hypervolume

    @property
    def evolved_gain_fraction(self) -> float | None:
        if self.reference_hypervolume <= 0:
            return None
        return self.evolved_gain / self.reference_hypervolume

    def by_group(self, values: Sequence[float]) -> dict[str, float]:
        totals: dict[str, float] = {}
        for point, value in zip(self.points, values):
            totals[point.group] = totals.get(point.group, 0.0) + value
        return totals

    @property
    def gaps(self) -> list[Gap]:
        """Gaps between frontier neighbours, widest first. Only defined in 2D."""
        if len(self.objectives) != 2:
            return []
        gains = self.gains
        found = []
        for a, b in pairwise(self.front):
            (xa, ya), (xb, yb) = gains[a], gains[b]
            area = (xb - xa) * (ya - yb)
            if area <= 0:
                continue
            midpoint = ((xa + xb) / 2, (ya + yb) / 2)
            found.append(
                Gap(
                    left=self.points[a].label,
                    right=self.points[b].label,
                    ceiling=area,
                    target=tuple(o.value(g) for o, g in zip(self.objectives, midpoint)),
                    target_gain=area / 4,
                )
            )
        return sorted(found, key=lambda gap: gap.ceiling, reverse=True)

    def gain_from(self, values: Sequence[float]) -> float:
        """Hypervolume a hypothetical new point would add."""
        extra = tuple(o.gain(v) for o, v in zip(self.objectives, values))
        return hypervolume([*self.gains, extra]) - self.hypervolume


# -------------------------------------------------------------- Codec frontiers

RATIO = Objective("ratio", maximize=True, reference=1.0, label="Compression ratio")
DECODE = Objective("decode_mbps", maximize=True, reference=0.0, label="Decode (MB/s)")
ENCODE = Objective("encode_mbps", maximize=True, reference=0.0, label="Encode (MB/s)")
CODEC_REFERENCE_RULE = "no compression (1x) at zero speed"


@dataclass
class CodecFrontier:
    """A session's frontier on one corpus, with timing noise carried through."""

    session: CodecSession
    corpus: str
    frontier: Frontier
    gain_ci: tuple[float, float] | None  # 95%, hypervolume added by evolved codecs
    front_probability: dict[str, float]  # share of resamples each codec is on the frontier


def _resampled_decodes(runs: list, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap median decode speeds, shape (n_boot, runs).

    Codecs with the same number of rounds draw the same rounds, because every codec in
    a round shared the same machine load. Passes are redrawn independently.
    """
    shared = rng.random((n_boot, max(len(run.decode_rounds) for run in runs)))
    medians = np.empty((n_boot, len(runs)))
    for k, run in enumerate(runs):
        samples = np.array(run.decode_rounds)
        n_rounds, n_passes = samples.shape
        rounds = (shared[:, :n_rounds, None] * n_rounds).astype(int)
        passes = rng.integers(n_passes, size=(n_boot, n_rounds, n_passes))
        medians[:, k] = np.median(samples[rounds, passes].reshape(n_boot, -1), axis=1)
    return medians


def _sweep_fixed_x(x_gains: np.ndarray, y_gains: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`hypervolume_2d` for many draws of y at once; also which points are on each front.

    Only the y axis varies between draws, so one descending sort of x serves them all.
    Codecs sharing a bitstream tie on x exactly, so membership is decided per tie group.
    """
    order = np.argsort(-x_gains, kind="stable")
    x, y = np.maximum(x_gains[order], 0.0), y_gains[:, order]  # no gain in x covers nothing
    ceiling = np.maximum.accumulate(np.maximum(y, 0.0), axis=1)
    volumes = np.diff(ceiling, axis=1, prepend=0.0) @ x
    first = np.searchsorted(-x, -x, side="left")
    last = np.searchsorted(-x, -x, side="right") - 1
    above = np.where(first > 0, ceiling[:, first - 1], 0.0)
    on_front = np.empty(y.shape, dtype=bool)
    on_front[:, order] = (y >= ceiling[:, last]) & (y > above) & (x > 0)
    return volumes, on_front


def ratio_decode_frontier(session: CodecSession, corpus: str) -> Frontier:
    return Frontier(
        name=f"{session.title}: {corpus}",
        objectives=(RATIO, DECODE),
        points=[
            Point(r.name, r.name, r.family, r.evolved, (r.ratio, r.decode_mbps))
            for r in session.on(corpus)
        ],
        reference_rule=CODEC_REFERENCE_RULE,
    )


def codec_frontier(
    session: CodecSession, corpus: str, n_boot: int = 10_000, seed: int = 20261225
) -> CodecFrontier:
    runs = session.on(corpus)
    ratio_gains = np.array([RATIO.gain(r.ratio) for r in runs])
    decode_gains = DECODE.gain(_resampled_decodes(runs, n_boot, np.random.default_rng(seed)))
    volumes, on_front = _sweep_fixed_x(ratio_gains, decode_gains)
    gain_ci = None
    if corpus in session.raced:
        published = np.array([not r.evolved for r in runs])
        base, _ = _sweep_fixed_x(ratio_gains[published], decode_gains[:, published])
        low, high = np.percentile(volumes - base, [2.5, 97.5])
        gain_ci = (float(low), float(high))
    return CodecFrontier(
        session=session,
        corpus=corpus,
        frontier=ratio_decode_frontier(session, corpus),
        gain_ci=gain_ci,
        front_probability={r.name: float(p) for r, p in zip(runs, on_front.mean(axis=0))},
    )


def codec_frontier_3d(session: CodecSession, corpus: str) -> Frontier | None:
    """Ratio, decode and encode together. None unless every run timed its encodes."""
    runs = session.on(corpus)
    if any(r.encode_mbps is None for r in runs):
        return None
    return Frontier(
        name=f"{session.title}: {corpus} (with encode)",
        objectives=(RATIO, DECODE, ENCODE),
        points=[
            Point(r.name, r.name, r.family, r.evolved, (r.ratio, r.decode_mbps, r.encode_mbps))
            for r in runs
        ],
        reference_rule=CODEC_REFERENCE_RULE,
    )


def missing_references(session: CodecSession, direct: CodecSession, corpus: str) -> list[str]:
    """Published references with direct-call timings that never raced in this session."""
    here = {r.name for r in session.on(corpus)}
    return sorted(r.name for r in direct.on(corpus) if r.name not in here)


@dataclass(frozen=True)
class ConservativeGain:
    """Lower bound on an island's gain once references it never raced are added.

    The missing references are granted their direct-call speeds. That flatters them only
    if direct calls are the faster method, so there is no bound unless every reference
    timed in both sessions ran slower in the island's.
    """

    corpus: str
    added_references: tuple[str, ...]
    gain: float
    gain_fraction: float
    shared_controls: int  # references timed in both sessions


def conservative_gain(
    session: CodecSession, direct: CodecSession, corpus: str
) -> ConservativeGain | None:
    here = {r.name: r for r in session.on(corpus)}
    published = {r.name: r for r in direct.on(corpus)}
    shared = [name for name in published if name in here]
    missing = missing_references(session, direct, corpus)
    if corpus not in session.raced or not shared or not missing:
        return None
    if any(here[name].decode_mbps >= published[name].decode_mbps for name in shared):
        return None

    def gains(runs) -> list[tuple[float, float]]:
        return [(RATIO.gain(r.ratio), DECODE.gain(r.decode_mbps)) for r in runs]

    references = [r for r in here.values() if not r.evolved] + [published[n] for n in missing]
    base = hypervolume_2d(gains(references))
    gain = hypervolume_2d(gains([*references, *(r for r in here.values() if r.evolved)])) - base
    return ConservativeGain(
        corpus=corpus,
        added_references=tuple(missing),
        gain=gain,
        gain_fraction=gain / base,
        shared_controls=len(shared),
    )


def proven_gain(session: CodecSession, direct: CodecSession, corpus: str) -> float | None:
    """Relative gain over every published reference, raced in this session or not.

    None if unknown. Racing more references can only shrink a gain, so the gain over the
    raced ones alone is an upper limit, and a large one after racing few means little.
    """
    if not missing_references(session, direct, corpus):
        return ratio_decode_frontier(session, corpus).evolved_gain_fraction
    bound = conservative_gain(session, direct, corpus)
    return bound.gain_fraction if bound else None


def pooled_gain(session: CodecSession, direct: CodecSession, corpus: str) -> float:
    """Gain if this session's evolved codecs were scored against direct-call timings.

    This is the wrong comparison. It is computed to show what mixing protocols does.
    """
    references = [(RATIO.gain(r.ratio), DECODE.gain(r.decode_mbps)) for r in direct.on(corpus)]
    evolved = [
        (RATIO.gain(r.ratio), DECODE.gain(r.decode_mbps)) for r in session.on(corpus) if r.evolved
    ]
    return hypervolume_2d([*references, *evolved]) - hypervolume_2d(references)


def session_drift(sessions: Sequence[CodecSession]) -> dict[tuple[str, str], float]:
    """Fastest over slowest median decode of one binary, for each timed in several sessions."""
    speeds: dict[tuple[str, str, str], list[float]] = {}
    for session in sessions:
        for run in session.runs:
            speeds.setdefault((run.build, run.name, run.corpus), []).append(run.decode_mbps)
    return {(name, corpus): max(v) / min(v) for (_, name, corpus), v in speeds.items() if len(v) > 1}


# -------------------------------------------------------------- Arena frontiers

# Direction and natural floor of metrics the archive already uses. Anything else is
# inferred from how the metric moves the arena's own scalar objective.
KNOWN_MAXIMIZE = {
    "ratio": True,
    "decode_mbps": True,
    "qubit_bin": False,
    "toffoli_bin": False,
    "ops_per_target": False,
}
NATURAL_REFERENCE = {"ratio": 1.0, "decode_mbps": 0.0}


class AmbiguousObjective(ValueError):
    """The archive does not say which direction of a metric is better."""


def infer_directions(
    axes: Sequence[Sequence[float]], fitness: Sequence[float], maximize_fitness: bool
) -> list[bool]:
    """Read each axis's direction off the arena's scalar objective.

    Regresses log-fitness on the log axes. If raising an axis moves fitness the way
    the arena wants, more of it is better.
    """
    x = np.log1p(np.abs(np.array(axes, dtype=float))).T
    y = np.log1p(np.abs(np.array(fitness, dtype=float)))
    design = np.column_stack([np.ones(len(y)), x])
    if len(y) <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
        raise AmbiguousObjective("too few distinct candidates to infer directions")
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    variance = residual @ residual / (len(y) - design.shape[1])
    errors = np.sqrt(variance * np.diag(np.linalg.inv(design.T @ design)))
    if np.any(np.abs(coef[1:]) < 2 * errors[1:]):
        raise AmbiguousObjective("an axis does not clearly move the arena objective")
    return [bool((c > 0) == maximize_fitness) for c in coef[1:]]


def metric(candidate: CandidateRecord, name: str) -> float | None:
    value = candidate.descriptors.get(name, candidate.secondary_metrics.get(name))
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if is_number else None


def _reference(name: str, maximize: bool, candidates: list[CandidateRecord]) -> tuple[float, str]:
    if name in NATURAL_REFERENCE:
        return NATURAL_REFERENCE[name], "natural floor"
    baselines = [c for c in candidates if c.island == BASELINE_ISLAND]
    pool, rule = (baselines, "worst baseline") if baselines else (candidates, "worst observed")
    values = [metric(c, name) for c in pool]
    return (min(values) if maximize else max(values)), rule


def _stratum_frontier(
    name: str,
    axis_names: Sequence[str],
    labels: Sequence[str],
    directions: Sequence[bool],
    candidates: list[CandidateRecord],
) -> Frontier | None:
    measured = [c for c in candidates if all(metric(c, a) is not None for a in axis_names)]
    if len(measured) < 2:
        return None
    objectives, rules = [], set()
    for axis, label, maximize in zip(axis_names, labels, directions):
        reference, rule = _reference(axis, maximize, measured)
        objectives.append(Objective(axis, maximize, reference, label))
        rules.add(rule)
    return Frontier(
        name=name,
        objectives=tuple(objectives),
        points=[
            Point(
                key=c.candidate_id,
                label=c.name,
                group=c.island,
                evolved=c.island != BASELINE_ISLAND,
                values=tuple(metric(c, a) for a in axis_names),
                generation=c.generation,
            )
            for c in measured
        ],
        reference_rule=" / ".join(sorted(rules)),
    )


@dataclass
class ArenaFrontiers:
    arena_id: str
    strata: dict[str, Frontier]
    skipped: str = ""  # why the arena has no 2-objective frontier


def arena_axes(
    state: ArenaState, arena_id: str
) -> tuple[list[str], list[str], list[bool]]:
    """Names, labels and directions of the arena's two numeric descriptor axes."""
    arena = state.arenas[arena_id]
    config = build_grid_for_arena(arena_id, arena.direction).config
    axes = [a for a in (config.x_axis, config.y_axis) if a.kind == "numeric"]
    names, labels = [a.name for a in axes], [a.label for a in axes]
    if len(axes) < 2:
        raise AmbiguousObjective(f"{len(axes)} numeric objective, not 2")
    if all(n in KNOWN_MAXIMIZE for n in names):
        return names, labels, [KNOWN_MAXIMIZE[n] for n in names]
    pool = [c for c in state.candidates_in(arena_id) if all(metric(c, n) is not None for n in names)]
    return names, labels, infer_directions(
        [[metric(c, n) for c in pool] for n in names],
        [c.fitness for c in pool],
        arena.direction == "maximize",
    )


def arena_frontiers(state: ArenaState, arena_id: str) -> ArenaFrontiers:
    """Exact frontier for every sub-benchmark of an arena with two numeric axes."""
    candidates = state.candidates_in(arena_id)
    if not candidates:
        return ArenaFrontiers(arena_id, {}, skipped="no verified candidates")
    try:
        names, labels, directions = arena_axes(state, arena_id)
    except AmbiguousObjective as reason:
        return ArenaFrontiers(arena_id, {}, skipped=str(reason))
    strata = {}
    for stratum in sorted({stratum_of(c) for c in candidates}, key=stratum_order):
        members = [c for c in candidates if stratum_of(c) == stratum]
        frontier = _stratum_frontier(f"{arena_id}: {stratum}", names, labels, directions, members)
        if frontier is not None and frontier.hypervolume > 0:
            strata[stratum] = frontier
    skipped = "" if strata else "no sub-benchmark has two measured candidates"
    return ArenaFrontiers(arena_id, strata, skipped)


def hypervolume_by_generation(frontier: Frontier) -> list[tuple[int, float]]:
    """Cumulative hypervolume after each generation, baselines included from the start."""
    gains = frontier.gains
    generations = sorted({p.generation for p in frontier.points})
    return [
        (
            g,
            hypervolume(
                [
                    gain
                    for gain, p in zip(gains, frontier.points)
                    if p.generation <= g or not p.evolved
                ]
            ),
        )
        for g in generations
    ]
