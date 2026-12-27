"""Which islands have stalled, where hypervolume is still open, and what to move next.

Every recommendation says what its expected gain rests on:

    measured   the better result already exists and only has to be copied or recorded
    projected  a ratio measured on one sub-benchmark, carried over to another
    open       room on the frontier, with no evidence yet that it can be reached

They are ranked in that order, then by expected gain.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import TYPE_CHECKING, Any

from arena_io import (
    BASELINE_ISLAND,
    HYBRID_ISLAND,
    ArenaState,
    CandidateRecord,
    CodecSession,
    short_name,
    stratum_of,
    stratum_order,
    timed_alone,
)
from engine.map_elites import MAPElitesGrid, build_grid_for_arena
from extended_bt import CrossingRecord, Estimate
from pareto_hv import (
    NATURAL_REFERENCE,
    AmbiguousObjective,
    ArenaFrontiers,
    Frontier,
    Objective,
    arena_axes,
    arena_frontiers,
    hypervolume_by_generation,
    metric,
    missing_references,
    pooled_gain,
    proven_gain,
    ratio_decode_frontier,
)

if TYPE_CHECKING:
    from run_meta_audit import Audit

BASES = ("measured", "projected", "open")
MIN_TARGET_GAIN = 0.01  # ignore frontier gaps worth less than 1% more hypervolume


@dataclass(frozen=True)
class IslandStatus:
    """How one island is doing in one arena.

    absent      no verified candidate here, though the island is active elsewhere
    unmeasured  has candidates, but none with a measured value on every objective
    stagnant    produced nothing in the arena's latest generation
    leading     current, and holds the best result on some sub-benchmark
    trailing    current, but holds none
    """

    island: str
    status: str
    candidates: int = 0
    last_generation: int | None = None
    leads: tuple[str, ...] = ()
    leads_uncontested: tuple[str, ...] = ()  # led only because no other island tried
    behind_best: float | None = None  # typical objective ratio to the best, where it trails
    hypervolume_share: float | None = None  # mean Shapley share over sub-benchmarks
    cells_held: int = 0


@dataclass(frozen=True)
class OpenCell:
    """A MAP-Elites cell this sub-benchmark has not reached, and what entering it is worth."""

    x: str
    y: str
    entry: tuple[float, float]  # easiest point of the cell
    gain: float  # least hypervolume any candidate in the cell would add
    steps: int  # distance from the nearest cell on the current frontier


@dataclass
class ArenaReview:
    arena_id: str
    best_by_generation: list[tuple[int, float]]
    islands: list[IslandStatus]
    effective_islands: float | None  # 1 = one island holds every cell
    recipe_overlap: float | None  # mean Jaccard similarity of islands' strategy tags
    cells_held: int
    cells_total: int
    evicted_from_grid: list[dict[str, Any]]  # frontier members the shared grid dropped
    frontiers: ArenaFrontiers
    open_cells: dict[str, list[OpenCell]]


@dataclass
class Recommendation:
    action: str  # record, migrate, focus, split-grid, measure, target, start or seed
    arena_id: str
    what: str
    why: str
    basis: str
    gain: float | None = None  # relative improvement in `gain_of`, positive when better
    gain_of: str = ""
    sub_benchmark: str | None = None
    from_island: str | None = None
    to_island: str | None = None
    candidate_ids: list[str] = field(default_factory=list)
    target: dict[str, float] | None = None
    rank: int = 0


@dataclass
class Plan:
    arenas: list[ArenaReview]
    recommendations: list[Recommendation]

    def to_json(self) -> dict[str, Any]:
        return {
            "arenas": {
                review.arena_id: {
                    "best_by_generation": [
                        {"generation": g, "best_fitness": f} for g, f in review.best_by_generation
                    ],
                    "cells_held": review.cells_held,
                    "cells_total": review.cells_total,
                    "effective_islands": review.effective_islands,
                    "recipe_overlap": review.recipe_overlap,
                    "islands": [asdict(i) for i in review.islands],
                    "evicted_from_grid": review.evicted_from_grid,
                    "no_frontier_because": review.frontiers.skipped or None,
                    "frontiers": {
                        stratum: _frontier_json(frontier, review.open_cells.get(stratum, []))
                        for stratum, frontier in review.frontiers.strata.items()
                    },
                }
                for review in self.arenas
            },
            "recommendations": [asdict(r) for r in self.recommendations],
        }


def _frontier_json(frontier: Frontier, open_cells: Sequence[OpenCell]) -> dict[str, Any]:
    return {
        "objectives": [asdict(o) for o in frontier.objectives],
        "reference_rule": frontier.reference_rule,
        "hypervolume": frontier.hypervolume,
        "baseline_hypervolume": frontier.reference_hypervolume,
        "evolved_gain": frontier.evolved_gain,
        "front": [
            {
                "candidate_id": frontier.points[i].key,
                "name": frontier.points[i].label,
                "island": frontier.points[i].group,
                "values": frontier.points[i].values,
                "exclusive": frontier.exclusive[i],
                "shapley": frontier.shapley[i],
            }
            for i in frontier.front
        ],
        "gaps": [asdict(g) for g in frontier.gaps],
        "open_cells": [asdict(c) for c in open_cells],
    }


# ----------------------------------------------------------------- Reading the arenas


def recipe(candidate: CandidateRecord) -> frozenset[str]:
    """Strategy tags, minus any that only repeat which sub-benchmark this is."""
    key, _, value = stratum_of(candidate).partition("=")
    labels = {f"{key}{mark}{value}" for mark in ":_="}
    return frozenset(t for t in candidate.strategy_tags if t not in labels)


def best_of(candidates: Iterable[CandidateRecord], direction: str) -> CandidateRecord:
    pick = max if direction == "maximize" else min
    return pick(candidates, key=lambda c: c.fitness)


def _typical_ratio(pairs: Iterable[tuple[float, float]]) -> float | None:
    """Geometric mean of a / b over (a, b) pairs. Only positive pairs have a ratio."""
    logs = [math.log(a / b) for a, b in pairs if a > 0 and b > 0]
    return math.exp(sum(logs) / len(logs)) if logs else None


def _times_behind(pairs: Iterable[tuple[float, float]], direction: str) -> float | None:
    """Typical factor by which `ours` must improve to match `best`, over (ours, best) pairs."""
    ratio = _typical_ratio(pairs)
    return 1 / ratio if ratio and direction == "maximize" else ratio


def _objective_axes(state: ArenaState, arena_id: str) -> list[str]:
    try:
        return arena_axes(state, arena_id)[0]
    except AmbiguousObjective:
        return []


def is_measured(candidate: CandidateRecord, axes: Sequence[str]) -> bool:
    """Has a real value on every objective. A speed of zero is a placeholder, not a result."""
    values = [metric(candidate, axis) for axis in axes]
    return all(v is not None and v != NATURAL_REFERENCE.get(a) for a, v in zip(axes, values))


def _strata(candidates: Iterable[CandidateRecord]) -> dict[str, list[CandidateRecord]]:
    strata: dict[str, list[CandidateRecord]] = {}
    for candidate in sorted(candidates, key=lambda c: stratum_order(stratum_of(c))):
        strata.setdefault(stratum_of(candidate), []).append(candidate)
    return strata


def _island_status(
    state: ArenaState,
    arena_id: str,
    island: str,
    measured: dict[str, list[CandidateRecord]],
    frontiers: ArenaFrontiers,
    grid: MAPElitesGrid,
) -> IslandStatus:
    direction = state.arenas[arena_id].direction
    everyone = state.candidates_in(arena_id)
    own = [c for c in everyone if c.island == island]
    if not own:
        return IslandStatus(island, "absent")
    facts: dict[str, Any] = {
        "candidates": len(own),
        "last_generation": max(c.generation for c in own),
        "cells_held": sum(c.island == island for c in grid.cells.values()),
    }
    if not any(c.island == island for members in measured.values() for c in members):
        return IslandStatus(island, "unmeasured", **facts)

    leads, uncontested, behind = [], [], []
    for stratum, members in measured.items():
        ours = [c for c in members if c.island == island]
        if not ours:
            continue
        best = best_of(members, direction)
        if best.island == island:
            leads.append(stratum)
            if {c.island for c in members} <= {island, BASELINE_ISLAND}:
                uncontested.append(stratum)
        else:
            behind.append((best_of(ours, direction).fitness, best.fitness))
    shares = [
        f.by_group(f.shapley).get(island, 0.0) / f.hypervolume for f in frontiers.strata.values()
    ]
    if facts["last_generation"] < max(c.generation for c in everyone):
        status = "stagnant"
    else:
        status = "leading" if leads else "trailing"
    return IslandStatus(
        island,
        status,
        leads=tuple(leads),
        leads_uncontested=tuple(uncontested),
        behind_best=_times_behind(behind, direction),
        hypervolume_share=sum(shares) / len(shares) if shares else None,
        **facts,
    )


def _evicted_frontier_members(
    state: ArenaState, frontiers: ArenaFrontiers, grid: MAPElitesGrid
) -> list[dict[str, Any]]:
    """Pareto-optimal candidates that lost their MAP-Elites cell, and to what.

    The engine keeps one grid per arena, so a result on an easy sub-benchmark can
    evict the best result on a harder one.
    """
    elites = {c.candidate_id for c in grid.cells.values()}
    evicted = []
    for stratum, frontier in frontiers.strata.items():
        for i in frontier.front:
            point = frontier.points[i]
            if point.key in elites:
                continue
            holder = grid.cells[grid.cell_for(state.candidates[point.key])]
            evicted.append(
                {
                    "candidate_id": point.key,
                    "name": point.label,
                    "sub_benchmark": stratum,
                    "exclusive_hypervolume": frontier.exclusive[i],
                    "evicted_by": holder.name,
                    "evicted_by_sub_benchmark": stratum_of(holder),
                }
            )
    return evicted


def open_cells(
    state: ArenaState, frontier: Frontier, grid: MAPElitesGrid
) -> list[OpenCell]:
    """Cells without a candidate from this sub-benchmark whose easiest point adds volume."""
    axes = (grid.config.x_axis, grid.config.y_axis)
    if tuple(o.name for o in frontier.objectives) != tuple(a.name for a in axes):
        return []

    def easiest(axis, index: int, objective: Objective) -> float:
        edge = index - 1 if objective.maximize else index
        return float(axis.bins[edge]) if 0 <= edge < len(axis.bins) else objective.reference

    reached = {grid.cell_for(state.candidates[p.key]) for p in frontier.points}
    on_front = {grid.cell_for(state.candidates[frontier.points[i].key]) for i in frontier.front}
    cells = []
    for ix in range(axes[0].size):
        for iy in range(axes[1].size):
            if (ix, iy) in reached:
                continue
            entry = tuple(
                easiest(a, i, o) for a, i, o in zip(axes, (ix, iy), frontier.objectives)
            )
            gain = frontier.gain_from(entry)
            if gain > 0:
                steps = min(abs(ix - fx) + abs(iy - fy) for fx, fy in on_front)
                cells.append(
                    OpenCell(axes[0].labels[ix], axes[1].labels[iy], entry, gain, steps)
                )
    return sorted(cells, key=lambda c: (c.steps, -c.gain))


def _effective_islands(grid: MAPElitesGrid) -> float | None:
    """Inverse Simpson index of cells held by arena islands."""
    held = Counter(c.island for c in grid.cells.values() if c.island != BASELINE_ISLAND)
    total = sum(held.values())
    return total**2 / sum(n**2 for n in held.values()) if total else None


def _recipe_overlap(candidates: Iterable[CandidateRecord]) -> float | None:
    tags: dict[str, set[str]] = {}
    for c in candidates:
        if c.island != BASELINE_ISLAND:
            tags.setdefault(c.island, set()).update(recipe(c))
    islands = sorted(tags)
    pairs = [(a, b) for i, a in enumerate(islands) for b in islands[i + 1 :]]
    overlaps = [len(tags[a] & tags[b]) / len(tags[a] | tags[b]) for a, b in pairs if tags[a] | tags[b]]
    return sum(overlaps) / len(overlaps) if overlaps else None


def review_arena(state: ArenaState, arena_id: str) -> ArenaReview:
    direction = state.arenas[arena_id].direction
    candidates = state.candidates_in(arena_id)
    grid = build_grid_for_arena(arena_id, direction, candidates)
    frontiers = arena_frontiers(state, arena_id)
    axes = _objective_axes(state, arena_id)
    measured = _strata(c for c in candidates if is_measured(c, axes))
    active = sorted({c.island for c in state.candidates.values()} - {BASELINE_ISLAND})
    return ArenaReview(
        arena_id=arena_id,
        best_by_generation=[
            (g.generation, g.best_fitness)
            for g in sorted(state.generations, key=lambda g: g.generation)
            if g.arena_id == arena_id
        ],
        islands=[
            _island_status(state, arena_id, island, measured, frontiers, grid)
            for island in active
        ],
        effective_islands=_effective_islands(grid),
        recipe_overlap=_recipe_overlap(candidates),
        cells_held=grid.occupied_cells,
        cells_total=grid.total_cells,
        evicted_from_grid=_evicted_frontier_members(state, frontiers, grid),
        frontiers=frontiers,
        open_cells={s: open_cells(state, f, grid) for s, f in frontiers.strata.items()},
    )


# ------------------------------------------------------------------- Recommendations


def named(items: Iterable[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def return_crosses_to_parents(
    state: ArenaState, crossings: Sequence[CrossingRecord]
) -> list[Recommendation]:
    """A cross that never loses to a parent should replace what that parent's island holds."""
    found = []
    for cross in crossings:
        if not cross.cannot_lose:
            continue
        objective = state.arenas[cross.arena_id].objective_name
        source = state.candidates[cross.key]
        for parent_id, total in cross.parent_totals.items():
            parent = state.candidates[parent_id]
            better = cross.better_than_parent[parent_id]
            found.append(
                Recommendation(
                    action="migrate",
                    arena_id=cross.arena_id,
                    what=f"Restart {parent.island} from {cross.label}.",
                    why=(
                        f"It beats {parent.name} on {better} of {cross.instances} instances and "
                        f"never loses: {objective} {total:,.0f} to {cross.crossed_total:,.0f}."
                    ),
                    basis="measured",
                    gain=abs((total - cross.crossed_total) / total) if total else None,
                    gain_of=objective,
                    from_island=source.island,
                    to_island=parent.island,
                    candidate_ids=[cross.key, parent_id],
                )
            )
    return found


def focus_search(state: ArenaState, crossings: Sequence[CrossingRecord]) -> list[Recommendation]:
    """Put the next search budget on the instance families that still move."""
    found = []
    for cross in crossings:
        families = {k: v for k, v in cross.improved_by_family.items() if v[1] > 0}
        if len(families) < 2:
            continue
        rate = {name: improved / seen for name, (improved, seen, _) in families.items()}
        best = max(rate, key=rate.get)
        spent = sorted(name for name in rate if rate[name] == 0)
        if not spent:
            continue
        gained = sum(v[2] for v in families.values())
        found.append(
            Recommendation(
                action="focus",
                arena_id=cross.arena_id,
                what=f"Spend the next search on {best} instances and skip {named(spent)}.",
                why=(
                    f"{cross.label} beat both parents on {families[best][0]} of "
                    f"{families[best][1]} {best} instances, worth {families[best][2]:,.0f} of the "
                    f"{gained:,.0f} it gained beyond copying them. On {named(spent)} it never did."
                ),
                basis="measured",
                candidate_ids=[cross.key],
            )
        )
    return found


def carry_recipes_over(state: ArenaState, review: ArenaReview) -> list[Recommendation]:
    """Try each sub-benchmark's incumbent against a recipe that beat it elsewhere.

    If recipe R beat recipe I by some ratio where both were measured, and only I has
    been tried on this sub-benchmark, project R there with the same ratio.
    """
    arena = state.arenas[review.arena_id]
    axes = _objective_axes(state, review.arena_id)
    best: dict[tuple[str, frozenset[str]], CandidateRecord] = {}
    for stratum, members in _strata(state.candidates_in(review.arena_id)).items():
        usable = [c for c in members if c.island != BASELINE_ISLAND and is_measured(c, axes)]
        for r in dict.fromkeys(recipe(c) for c in usable):
            best[stratum, r] = best_of([c for c in usable if recipe(c) == r], arena.direction)

    found = []
    for stratum in sorted({s for s, _ in best}, key=stratum_order):
        incumbent = best_of([c for (s, _), c in best.items() if s == stratum], arena.direction)
        tried = {r for s, r in best if s == stratum}
        options = []
        for r in dict.fromkeys(r for _, r in best if r not in tried):
            shared = [s for s, tried_here in best if tried_here == r and (s, recipe(incumbent)) in best]
            if not shared:
                continue
            pairs = [(best[s, r], best[s, recipe(incumbent)]) for s in shared]
            advantage = _times_behind([(i.fitness, c.fitness) for c, i in pairs], arena.direction)
            if advantage is not None:
                options.append((advantage, pairs))
        if not options:
            continue
        advantage, pairs = max(options, key=lambda option: option[0])
        if advantage <= 1.0:
            continue
        source, beaten = pairs[0]
        where = named([stratum_of(c) for c, _ in pairs])
        gain = advantage - 1.0 if arena.direction == "maximize" else 1.0 - 1.0 / advantage
        gain_of, target = arena.objective_name, None
        frontier = review.frontiers.strata.get(stratum)
        changes = {a: _typical_ratio((metric(c, a), metric(i, a)) for c, i in pairs) for a in axes}
        if frontier and None not in changes.values():
            target = {axis: metric(incumbent, axis) * change for axis, change in changes.items()}
            gain = frontier.gain_from(tuple(target.values())) / frontier.hypervolume
            gain_of = "hypervolume"
        found.append(
            Recommendation(
                action="migrate",
                arena_id=review.arena_id,
                what=f"Build {source.name}'s recipe for {stratum}.",
                why=(
                    f"On {where} it improved {arena.objective_name} {advantage:.2f}x over "
                    f"{beaten.name}, whose recipe is the best tried on {stratum}."
                ),
                basis="projected",
                gain=gain,
                gain_of=gain_of,
                sub_benchmark=stratum,
                from_island=source.island,
                to_island=incumbent.island,
                candidate_ids=[source.candidate_id, incumbent.candidate_id],
                target=target,
            )
        )
    return found


def aim_at_gaps(review: ArenaReview) -> list[Recommendation]:
    """The widest frontier gap of each sub-benchmark, or its best neighbouring open cell."""
    found = []
    for stratum, frontier in review.frontiers.strata.items():
        x, y = frontier.objectives
        gaps = [g for g in frontier.gaps if g.target_gain >= MIN_TARGET_GAIN * frontier.hypervolume]
        cells = [c for c in review.open_cells.get(stratum, []) if c.steps == 1]
        if gaps:
            gap = gaps[0]
            target, gain = gap.target, gap.target_gain
            what = (
                f"On {stratum}, aim between {short_name(gap.left, stratum)} and "
                f"{short_name(gap.right, stratum)}: {x.label} {target[0]:,.4g}, {y.label} {target[1]:,.4g}."
            )
            why = f"This is the widest gap on the frontier. Filling all of it is worth {gap.ceiling:,.0f}."
        elif cells and cells[0].gain >= MIN_TARGET_GAIN * frontier.hypervolume:
            target, gain = cells[0].entry, cells[0].gain
            what = f"On {stratum}, enter the open cell {x.label} {cells[0].x}, {y.label} {cells[0].y}."
            why = "It borders the frontier, and any candidate inside it adds at least this much."
        else:
            continue
        found.append(
            Recommendation(
                action="target",
                arena_id=review.arena_id,
                what=what,
                why=why,
                basis="open",
                gain=gain / frontier.hypervolume,
                gain_of="hypervolume",
                sub_benchmark=stratum,
                target={x.name: target[0], y.name: target[1]},
            )
        )
    return found


def split_grids(reviews: Sequence[ArenaReview]) -> list[Recommendation]:
    found = []
    for review in reviews:
        across = [
            e for e in review.evicted_from_grid if e["evicted_by_sub_benchmark"] != e["sub_benchmark"]
        ]
        if not across:
            continue
        worst = max(
            across,
            key=lambda e: e["exclusive_hypervolume"]
            / review.frontiers.strata[e["sub_benchmark"]].hypervolume,
        )
        total = sum(len(f.front) for f in review.frontiers.strata.values())
        found.append(
            Recommendation(
                action="split-grid",
                arena_id=review.arena_id,
                what="Keep one MAP-Elites grid per sub-benchmark.",
                why=(
                    f"{len(across)} of {total} Pareto-optimal candidates lost their cell to a "
                    f"different sub-benchmark, so they can never migrate. {worst['name']} "
                    f"({worst['sub_benchmark']}) lost to {worst['evicted_by']}."
                ),
                basis="measured",
                candidate_ids=[e["candidate_id"] for e in across],
            )
        )
    return found


def start_islands(
    state: ArenaState, reviews: Sequence[ArenaReview], crossings: Sequence[CrossingRecord]
) -> list[Recommendation]:
    """Islands with nothing in an arena, where independent solvers have already paid off."""
    found = []
    for cross in crossings:
        review = next(r for r in reviews if r.arena_id == cross.arena_id)
        absent = [i.island for i in review.islands if i.status == "absent" and i.island != HYBRID_ISLAND]
        totals = sorted(
            cross.parent_totals.items(),
            key=lambda item: item[1],
            reverse=state.arenas[cross.arena_id].direction == "maximize",
        )
        if not absent or len(totals) < 2 or not totals[0][1]:
            continue
        (first, best_total), (last, last_total) = totals[0], totals[-1]
        saved = abs((best_total - cross.best_parent_per_instance) / best_total)
        found.append(
            Recommendation(
                action="start",
                arena_id=cross.arena_id,
                what=f"Give {named(absent)} a solver here and add it to the cross.",
                why=(
                    f"{state.candidates[last].name} is {abs((last_total - best_total) / best_total):.1%} "
                    f"worse overall than {state.candidates[first].name}, yet taking the better of "
                    f"the two per instance still improved the total by {saved:.1%}."
                ),
                basis="open",
                to_island=absent[0] if len(absent) == 1 else None,
                candidate_ids=[first, last],
            )
        )
    return found


def seed_arenas(state: ArenaState) -> list[Recommendation]:
    return [
        Recommendation(
            action="seed",
            arena_id=arena_id,
            what="Seed it with one verified candidate per island.",
            why=(
                f"The arena is empty. Baseline {spec.objective_name} is {spec.baseline_score:g}, "
                f"best known is {spec.sota_score:g}."
                if spec.baseline_score is not None and spec.sota_score is not None
                else "The arena is empty."
            ),
            basis="open",
        )
        for arena_id, spec in state.arenas.items()
        if not state.candidates_in(arena_id)
    ]


def _by_corpus(gains: dict[str, float]) -> str:
    return named([f"{gain:.1%} on {corpus}" for corpus, gain in gains.items()])


def timed_codecs(state: ArenaState, sessions: Sequence[CodecSession]) -> list[Recommendation]:
    """Proven gains that never reached the archive, and timings that are still missing."""
    axes = ["ratio", "decode_mbps"]
    arena_id = next((a for a in state.arenas if _objective_axes(state, a) == axes), None)
    if arena_id is None:
        return []
    candidates = state.candidates_in(arena_id)
    recorded = {
        (round(metric(c, "ratio"), 3), round(metric(c, "decode_mbps")))
        for c in candidates
        if is_measured(c, axes)
    }
    direct = next(s for s in sessions if s.key == "direct")
    published = {r.name for r in direct.runs}
    found, reasons = [], []
    for session in sessions:
        if not session.raced:
            continue
        evolved = session.evolved
        families = sorted({r.family for r in evolved})
        missing = {name for c in session.raced for name in missing_references(session, direct, c)}
        raced = published - missing
        if missing:
            have, rounds = "has" if len(families) == 1 else "have", min(len(r.decode_rounds) for r in evolved)
            few = 0 < len(raced) < len(missing)
            against = f"raced only {named(sorted(raced))}" if few else f"never raced {named(sorted(missing))}"
            reasons.append(
                f"{named(families)} {have} {rounds} timed run{'s' if rounds > 1 else ''} per level and {against}"
            )
        proven = {c: proven_gain(session, direct, c) or 0.0 for c in session.raced}
        in_archive = all((round(r.ratio, 3), round(r.decode_mbps)) in recorded for r in evolved)
        if in_archive or not any(proven.values()):
            continue
        measured = {c: ratio_decode_frontier(session, c).evolved_gain_fraction for c in session.raced}
        why = (
            f"The gain is {_by_corpus(measured)} over the {len(raced)} of {len(published)} references "
            "timed in the same session"
        )
        if missing:
            why += f", and at least {_by_corpus(proven)} over all of them"
        why += f". The archive has no speed for {named(families)}"
        if not any(pooled_gain(session, direct, c) for c in session.raced):
            why += ", and next to the direct-call timings there the gain would seem to be zero"
        found.append(
            Recommendation(
                action="record",
                arena_id=arena_id,
                what=f"Record the referee timings of {named(families)}, together with the timing protocol.",
                why=f"{why}.",
                basis="measured",
                gain=min(proven.values()),
                gain_of="hypervolume",
                from_island=session.key,
            )
        )
    if alone := timed_alone(sessions):
        reasons.append(f"No reference was timed beside {named(alone)}")
    timed = {s.key.partition(" (")[0] for s in sessions if s.evolved}
    untimed = [c for c in candidates if not is_measured(c, axes) and c.island not in timed]
    if untimed:
        have = "has" if len(untimed) == 1 else "have"
        reasons.append(f"{named([c.name for c in untimed])} {have} no timing at all")
    if reasons:
        found.append(
            Recommendation(
                action="measure",
                arena_id=arena_id,
                what="Race every codec in one session with all the references, at least 3 rounds.",
                why=f"{'. '.join(reasons)}.",
                basis="open",
                candidate_ids=[c.candidate_id for c in untimed],
            )
        )
    return found


def build_plan(
    state: ArenaState, sessions: Sequence[CodecSession], crossings: Sequence[CrossingRecord]
) -> Plan:
    reviews = [review_arena(state, arena_id) for arena_id in state.arenas]
    found = [
        *timed_codecs(state, sessions),
        *return_crosses_to_parents(state, crossings),
        *split_grids(reviews),
        *focus_search(state, crossings),
        *start_islands(state, reviews, crossings),
        *seed_arenas(state),
    ]
    for review in reviews:
        transfers = carry_recipes_over(state, review)
        covered = {t.sub_benchmark for t in transfers}
        found += transfers
        found += [t for t in aim_at_gaps(review) if t.sub_benchmark not in covered]
    found.sort(key=lambda r: (BASES.index(r.basis), r.gain is None, -(r.gain or 0.0)))
    for rank, recommendation in enumerate(found, start=1):
        recommendation.rank = rank
    return Plan(reviews, found)


# --------------------------------------------------------------------------- Report


def metric_change(recommendation: Recommendation, state: ArenaState) -> float:
    """Relative change of the named metric itself: negative where lower is better."""
    r, arena = recommendation, state.arenas[recommendation.arena_id]
    falls = r.gain_of == arena.objective_name and arena.direction == "minimize"
    return -r.gain if falls else r.gain


def _markdown_table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    numeric = {
        "#", "Elo", "95% interval", "Gain", "Before", "Now", "Raced", "Published", "With it",
        "Over those raced", "Over all, at least",
    }  # fmt: skip
    align = ["---:" if h in numeric else "---" for h in head]
    lines = [[cell.replace("|", "\\|") for cell in line] for line in (head, align, *rows)]
    return [f"| {' | '.join(line)} |" for line in lines] + [""]


def _elo_rows(where: str, estimates: Sequence[Estimate]) -> list[list[str]]:
    rows = []
    for e in estimates:
        low = f"{e.low:+.1f}" if e.bounded_below else "open"
        high = f"{e.high:+.1f}" if e.bounded_above else "open"
        rows.append([where, e.name, f"{e.elo:+.1f}", f"{low} to {high}"])
    return rows


def _crossing_report(audit: Audit) -> list[str]:
    a = audit.attribution
    lines = ["## What crossing is worth", ""]
    if a.uplift is None:
        return [*lines, "No crossed candidate has been matched against its parents yet.", ""]
    lines += [
        f"The crossed candidate scores **{a.uplift.elo:+.1f} Elo** above the average of its parents "
        f"(95% interval {a.uplift.low:+.1f} to {a.uplift.high:+.1f}), an expected score of "
        f"{1 / (1 + 10 ** (-a.uplift.elo / 400)):.0%}. It splits into:",
        "",
        f"- **{a.copying.elo:+.1f}** ({a.copying.low:+.1f} to {a.copying.high:+.1f}) from keeping the better "
        "parent's answer on each instance.",
        f"- **{a.beyond_copying.elo:+.1f}** ({a.beyond_copying.low:+.1f} to {a.beyond_copying.high:+.1f}) "
        "from answers better than both parents.",
        "",
    ]
    h = a.hybrid_coefficient
    if not h.identified:
        lines += [
            f"With strategy tags in the model, the hybrid coefficient alone is {h.elo:+.1f} "
            f"({h.low:+.1f} to {h.high:+.1f}) and the matches cannot settle it: each tag sits on too few "
            "candidates to separate it from them. The total above does not depend on that split.",
            "",
        ]
    rows = [r for e in a.uplift_over for r in _elo_rows("Crossed candidate", [e])]
    rows += _elo_rows("All arenas", [e for e in a.models if e.name != "hybrid"])
    for arena, estimates in a.domains.items():
        rows += _elo_rows(arena, estimates)
    return [
        *lines,
        "Models are measured against the mean of the individual models in the same rows. "
        "*Open* means the matches set no limit on that side.",
        "",
        *_markdown_table(["Scope", "Model", "Elo", "95% interval"], rows),
    ]


def _hypervolume_report(audit: Audit) -> list[str]:
    lines = ["## Hypervolume", ""]
    rows, mixed = [], []
    for result in audit.codec:
        if not result.gain_ci:
            continue
        frontier, base = result.frontier, result.frontier.reference_hypervolume
        proven = proven_gain(result.session, audit.direct, result.corpus)
        family = named(sorted({p.group for p in frontier.points if p.evolved}))
        low, high = (v / base for v in result.gain_ci)
        raced = sum(not p.evolved for p in frontier.points)
        rows.append(
            [
                f"{family}, {result.corpus}", f"{raced} of {len(audit.direct.on(result.corpus))}",
                f"{base:,.0f}", f"{frontier.hypervolume:,.0f}",
                f"{frontier.evolved_gain_fraction:+.1%}", f"{low:+.0%} to {high:+.0%}",
                "unknown" if proven is None else f"**{proven:+.1%}**",
            ]
        )  # fmt: skip
        mixed.append(pooled_gain(result.session, audit.direct, result.corpus))
    if rows:
        would_read = "every gain would read 0"
        if any(mixed):
            would_read = f"the gains would read {named([f'{v:,.0f}' for v in mixed])}"
        lines += [
            "Codecs: ratio above 1x times decode MB/s, against the published references that raced in the "
            "same session. Racing the others could only shrink the gain, so the last column grants them "
            "their direct-call speeds. It is unknown unless direct calls were the faster method for every "
            "reference timed both ways.",
            "",
            *_markdown_table(
                [
                    "Codec", "Raced", "Published", "With it", "Over those raced", "95% interval",
                    "Over all, at least",
                ],
                rows,
            ),
            f"Scored against the direct-call timings the archive holds, {would_read}. "
            "The two timing methods do not mix.",
            "",
        ]
    rows = []
    for review in audit.plan.arenas:
        for stratum, frontier in review.frontiers.strata.items():
            steps = hypervolume_by_generation(frontier)
            if len(steps) < 2:
                continue
            (_, before), (generation, now) = steps[-2:]
            gain = f"**{now / before - 1:+.1%}**" if before and now > before else "none"
            rows.append(
                [f"{review.arena_id}, {stratum}", str(generation), f"{before:,.0f}", f"{now:,.0f}", gain]
            )
    if rows:
        lines += [
            "Arenas, by latest generation:",
            "",
            *_markdown_table(["Sub-benchmark", "Generation", "Before", "Now", "Gain"], rows),
        ]
    return lines


def _stalled_report(plan: Plan) -> list[str]:
    lines = []
    for review in plan.arenas:
        for i in review.islands:
            if i.status != "stagnant":
                continue
            text = f"- **{i.island}** in {review.arena_id}: nothing new since generation {i.last_generation}"
            if i.behind_best:
                text += f", {i.behind_best:.2f}x behind where another island leads"
            if i.leads_uncontested:
                text += f". It is the only island on {named(i.leads_uncontested)}"
            lines.append(f"{text}.")
    return ["## Stalled islands", "", *lines, ""] if lines else []


def render_report(audit: Audit) -> str:
    plan = audit.plan
    lines = [
        "# Meta-evolution audit",
        "",
        f"{len(audit.state.candidates)} candidates and {len(audit.attribution.table.matches)} verified "
        f"matches from the arena archive (sha256 `{audit.state.sha256[:16]}`). Charts are in "
        "[the dashboard](pareto_frontier_dashboard.html). Raw numbers are in "
        "[meta_audit.json](meta_audit.json) and [migration_plan.json](migration_plan.json).",
        "",
        *_crossing_report(audit),
        *_hypervolume_report(audit),
        "## What to do next",
        "",
        "*Measured* gains already exist and only need copying. *Projected* ones carry over a ratio from "
        "another sub-benchmark. *Open* ones are room nobody has shown can be reached.",
        "",
        *_markdown_table(
            ["#", "Arena", "Do this", "Why", "Gain", "Basis"],
            [
                [
                    str(r.rank), r.arena_id, r.what, r.why,
                    f"{metric_change(r, audit.state):+.1%} {r.gain_of}" if r.gain is not None else "",
                    r.basis,
                ]
                for r in plan.recommendations
            ],
        ),
        *_stalled_report(plan),
        "## Limits",
        "",
        *(f"- {limit}" for limit in audit.limits),
        "",
        f"{audit.attribution.n_boot:,} bootstrap resamples, seed {audit.attribution.seed}. "
        "Regenerate with `python run_meta_audit.py`.",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"
