"""Hand-computed cases and small synthetic archives, then one audit of the live archive."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import hashlib
from html.parser import HTMLParser
import itertools
import json
import math
from pathlib import Path
import random
import re
from statistics import median

import numpy as np
import pytest

from arena_io import (
    BASELINE_ISLAND,
    BASELINE_MODEL,
    DEFAULT_DB,
    HYBRID_ISLAND,
    ArenaSpec,
    ArenaState,
    CandidateRecord,
    EvolutionaryArchive,
    GenerationSnapshot,
    MatchRecord,
    load_arena_state,
    load_codec_sessions,
    load_referee_sessions,
    timed_alone,
)
from engine.elo_bandit import compute_bradley_terry_elo
import extended_bt as bt
import migration_planner as planner
import pareto_hv as hv
import run_meta_audit

# ------------------------------------------------------------------------- Builders


def candidate(
    key, island="island_a", model="A", fitness=1.0, arena="toy", generation=1, **extra
) -> CandidateRecord:
    extra.setdefault("name", key)
    return CandidateRecord(
        candidate_id=key, arena_id=arena, island=island, model_id=model, fitness=fitness,
        generation=generation, **extra,
    )  # fmt: skip


def versus(a, b, outcome, instance="i0", copy=0, match_type="instance_h2h", **extra) -> MatchRecord:
    return MatchRecord(
        match_id=f"{a.candidate_id}/{b.candidate_id}/{instance}/{copy}",
        arena_id=a.arena_id, instance_id=instance, match_type=match_type, outcome=outcome,
        player_a=a.model_id, player_b=b.model_id,
        candidate_a_id=a.candidate_id, candidate_b_id=b.candidate_id, **extra,
    )  # fmt: skip


def archive(candidates, matches=(), empty_arenas=(), generations=()) -> ArenaState:
    arenas = {
        name: ArenaSpec(name, name, "test", "cost", "maximize" if name == "codec_avx512" else "minimize")
        for name in [*dict.fromkeys(c.arena_id for c in candidates), *empty_arenas]
    }
    return ArenaState(
        arenas, {c.candidate_id: c for c in candidates}, list(matches), [], list(generations),
        source="memory", sha256="0" * 64,
    )  # fmt: skip


def tournament(players, rows, copies=1, families=None) -> list[MatchRecord]:
    """Every pair of players on every instance. The lower score wins."""
    return [
        versus(
            a, b, 0.5 if x == y else float(x < y), f"i{i}", copy, score_a=x, score_b=y,
            metadata={"family": families[i % len(families)]} if families else {},
        )
        for i, row in enumerate(rows)
        for (a, x), (b, y) in itertools.combinations(zip(players, row), 2)
        for copy in range(copies)
    ]  # fmt: skip


A = candidate("a")
B = candidate("b", "island_b", "B")
CROSS = candidate("x", HYBRID_ISLAND, "Hybrid", generation=2, parent_ids=["a", "b"])
TRIO = (A, B, CROSS)


def crossing_rows(instances=120, improved=0.3) -> list[tuple[int, int, int]]:
    """Scores of A, B and a cross that keeps the better answer and sometimes improves it."""
    rng = random.Random(1)
    rows = []
    for _ in range(instances):
        a, b = rng.randint(50, 60), rng.randint(52, 62)
        rows.append((a, b, min(a, b) - (rng.random() < improved)))
    return rows


def crossing_archive(**options) -> ArenaState:
    return archive(TRIO, tournament(TRIO, crossing_rows(**options)))


def circuit(key, island, qubits, gates, n_p, generation=1, tags=()) -> CandidateRecord:
    """A candidate with two costs, on the sub-benchmark `n_p`."""
    return candidate(
        key, island, BASELINE_MODEL if island == BASELINE_ISLAND else island, qubits * gates,
        "vqcc_invsqrt", generation, strategy_tags=list(tags), secondary_metrics={"n_p": n_p},
        descriptors={"qubit_bin": float(qubits), "toffoli_bin": float(gates)},
    )  # fmt: skip


# ---------------------------------------------------------------------- Hypervolume

STAIRCASE = [(1, 3), (2, 2), (3, 1)]
CORNERS = [(2, 1, 1), (1, 2, 1), (1, 1, 2)]


@pytest.mark.parametrize(
    "gains, volume",
    [
        ([], 0),
        ([(3, 4)], 12),
        ([(2, 3, 4)], 24),
        (STAIRCASE, 6),
        (CORNERS, 4),
        ([(2, 3), (2, 1), (5, 1)], 9),  # shared edges
        ([(2, 2, 1), (1, 1, 3)], 6),
        ([(4, 4), (1, 1), (2, 3)], 16),  # nested: inner points add nothing
        ([(3, 3, 3), (1, 2, 3), (2, 2, 2)], 27),
        ([(2, 3), (2, 3)], 6),  # duplicates
        ([(0, 9), (9, 0), (-1, 5)], 0),  # no better than the reference on some axis
        ([(2, 3), (-4, 9)], 6),
    ],
)
def test_hypervolume_of_hand_computed_shapes(gains, volume):
    assert hv.hypervolume(gains) == volume


@pytest.mark.parametrize("axes", [1, 2, 3])
def test_hypervolume_equals_a_count_of_unit_cells(axes):
    rng = random.Random(axes)
    for _ in range(300):
        gains = [tuple(rng.randint(-1, 5) for _ in range(axes)) for _ in range(rng.randint(0, 7))]
        cells = sum(
            any(all(v > corner for v, corner in zip(g, cell)) for g in gains)
            for cell in itertools.product(range(5), repeat=axes)
        )
        assert hv.hypervolume(gains) == cells


def inclusion_exclusion(gains):
    """The textbook formula: exact, but with 2^n terms."""
    return sum(
        (-1) ** (size + 1) * math.prod(min(axis) for axis in zip(*subset))
        for size in range(1, len(gains) + 1)
        for subset in itertools.combinations(gains, size)
    )


@pytest.mark.parametrize("axes", [2, 3])
def test_hypervolume_is_exact_in_fractions_and_ignores_order(axes):
    rng = random.Random(axes)
    for _ in range(60):
        gains = [
            tuple(Fraction(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(axes))
            for _ in range(rng.randint(1, 6))
        ]
        assert hv.hypervolume(gains) == inclusion_exclusion(gains)
        assert hv.hypervolume(rng.sample(gains, len(gains))) == hv.hypervolume(gains)


@pytest.mark.parametrize("gains", [[(1, 1, 1, 1)], [(1, 2), (1, 2, 3)]])
def test_unsupported_shapes_are_refused(gains):
    with pytest.raises(ValueError):
        hv.hypervolume(gains)


@pytest.mark.parametrize(
    "gains, exclusive, shapley",
    [
        (STAIRCASE, [1, 1, 1], [11 / 6, 7 / 3, 11 / 6]),
        (CORNERS, [1, 1, 1], [4 / 3, 4 / 3, 4 / 3]),
        ([(2, 2), (1, 1)], [3, 0], [3.5, 0.5]),  # nested: the shared cell is split
        ([(2, 3), (2, 3)], [0, 0], [3, 3]),  # neither copy is missed alone
        ([(2, 2), (0, 9)], [4, 0], [4, 0]),
    ],
)
def test_marginal_contributions_by_hand(gains, exclusive, shapley):
    assert hv.exclusive_contributions(gains) == exclusive
    assert hv.shapley_contributions(gains) == pytest.approx(shapley)


@pytest.mark.parametrize("axes", [2, 3])
def test_shapley_matches_its_definition(axes):
    """The volume a point adds on arrival, averaged over every order of arrival."""
    rng = random.Random(axes)
    orders = list(itertools.permutations(range(4)))
    for _ in range(15):
        gains = [tuple(Fraction(rng.randint(0, 5)) for _ in range(axes)) for _ in range(4)]
        added = [Fraction(0)] * 4
        for order in orders:
            for position, i in enumerate(order):
                present = [gains[j] for j in order[:position]]
                added[i] += hv.hypervolume([*present, gains[i]]) - hv.hypervolume(present)
        shapley = hv.shapley_contributions(gains)
        assert shapley == [total / len(orders) for total in added]
        assert sum(shapley) == hv.hypervolume(gains)


def test_vectorised_sweep_matches_the_scalar_one():
    rng = np.random.default_rng(0)
    for _ in range(80):
        n = int(rng.integers(1, 8))
        x = rng.integers(-1, 4, n).astype(float)  # ties, and points no better than the reference
        y = rng.integers(0, 5, (20, n)).astype(float)
        volumes, on_front = hv._sweep_fixed_x(x, y)
        for draw in range(20):
            gains = list(zip(x, y[draw]))
            front = [i for i in hv.pareto_front(gains) if min(gains[i]) > 0]
            assert volumes[draw] == hv.hypervolume(gains)
            assert np.flatnonzero(on_front[draw]).tolist() == front


# ------------------------------------------------------------------------ Frontiers


def cost_frontier(**points) -> hv.Frontier:
    """Two costs, measured from 10 qubits and 100 gates. `base` is a published baseline."""
    return hv.Frontier(
        "toy",
        (hv.Objective("qubits", False, 10.0), hv.Objective("gates", False, 100.0)),
        [hv.Point(k, k, "island_a", k != "base", v) for k, v in points.items()],
        "test",
    )


def test_frontier_measures_what_was_added_to_the_baselines():
    frontier = cost_frontier(new=(5, 95), base=(8, 90), dominated=(9, 97))
    assert (frontier.reference_hypervolume, frontier.hypervolume) == (20, 35)
    assert (frontier.evolved_gain, frontier.evolved_gain_fraction) == (15, 0.75)
    assert [frontier.points[i].label for i in frontier.front] == ["base", "new"]
    assert cost_frontier(new=(5, 95)).evolved_gain is None  # nothing to gain on


def test_a_gap_says_where_to_aim_and_what_it_is_worth():
    frontier = cost_frontier(base=(8, 90), new=(5, 95))
    [gap] = frontier.gaps
    assert (gap.left, gap.right, gap.target) == ("base", "new", (6.5, 92.5))
    assert frontier.gain_from(gap.target) == gap.target_gain == 3.75
    assert frontier.gain_from((5, 90)) == gap.ceiling == 15  # as good as each neighbour at its best


def test_directions_are_read_off_the_arena_objective():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(1, 100, (2, 40))
    noise = rng.lognormal(0, 0.2, 40)
    assert hv.infer_directions([x, y], x * y * noise, maximize_fitness=False) == [False, False]
    assert hv.infer_directions([x, y], x / y * noise, maximize_fitness=True) == [True, False]
    with pytest.raises(hv.AmbiguousObjective):
        hv.infer_directions([x, y], x * noise, maximize_fitness=True)  # y does not matter
    with pytest.raises(hv.AmbiguousObjective):
        hv.infer_directions([x[:3], y[:3]], (x * y)[:3], maximize_fitness=True)


def test_an_arena_the_engine_does_not_know_still_gets_a_frontier():
    rng = random.Random(2)
    pool = [
        candidate(f"c{i}", fitness=x * y, descriptors={"x_desc": x, "y_desc": y})
        for i, (x, y) in enumerate((rng.uniform(1, 50), rng.uniform(1, 50)) for _ in range(20))
    ]
    [frontier] = hv.arena_frontiers(archive(pool), "toy").strata.values()
    assert [o.maximize for o in frontier.objectives] == [False, False]
    assert sum(frontier.shapley) == pytest.approx(frontier.hypervolume)


def test_an_arena_with_one_numeric_axis_says_why_it_has_no_frontier():
    pool = [candidate(k, arena="santa_2026", descriptors={"ops_per_target": 3.0}) for k in "ab"]
    result = hv.arena_frontiers(archive(pool), "santa_2026")
    assert result.strata == {} and "1 numeric objective" in result.skipped


# ---------------------------------------------------------------------- Codec files

ORIGINAL = 1_200_000
CORPORA = ("silesia", "holdout")


def digest(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def write_baselines(root: Path, codecs: dict[tuple[str, int], tuple[float, float]]) -> None:
    """`codecs` maps (family, level) to (ratio, decode MB/s)."""
    summary = [
        {
            "codec": family, "level": level, "corpus": corpus, "ratio": ratio,
            "original_bytes": ORIGINAL, "compressed_bytes": int(ORIGINAL / ratio),
            "encode_MB_s": {"median": 10.0 * level},
            "decode_MB_s": {"median": speed, "samples": [speed, speed]},
        }
        for (family, level), (ratio, speed) in codecs.items()
        for corpus in CORPORA
    ]  # fmt: skip
    versions = {family: {"adapter_sha256": digest(family)} for family, _ in codecs}
    metadata = {"decode_passes": 2, "rounds": 1, "cpu": 0, "versions": versions}
    (root / "bench").mkdir(parents=True)
    text = json.dumps({"metadata": metadata, "summary": summary})
    (root / "bench" / "baselines_zen5.json").write_text(text, encoding="utf-8")


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(report).encode())
    Path(f"{path}.sha256").write_text(f"{digest(path.read_bytes())}  {path.name}\n", encoding="utf-8")


def write_report(path: Path, binary: str, ratio: float, speeds: list[float], **extra) -> None:
    """A referee report with its digest sidecar."""
    row = {
        "original_bytes": ORIGINAL, "compressed_bytes": int(ORIGINAL / ratio), "ratio": ratio,
        "decode_MB_s": speeds, "median_MB_s": median(speeds),
    }  # fmt: skip
    report = {
        "referee_sha256": digest("referee"), "candidate_sha256": digest(binary),
        "candidate": f"/x/{binary}.so", "timing": "parent", "cpu": 0, "passes": len(speeds),
        "level": 1, "suite": "all", "pass": True, "summary": {c: row for c in CORPORA},
    }  # fmt: skip
    save_report(path, report | extra)


@pytest.fixture
def codec_project(tmp_path) -> Path:
    """Two references timed directly, one of them again beside an evolved codec."""
    root = tmp_path / "codec"
    write_baselines(root, {("ref", 1): (2.0, 400.0), ("ref", 9): (4.0, 20.0)})
    write_report(root / "arena/island_x/reference.json", "ref", 2.0, [100.0, 100.0])
    write_report(root / "arena/island_x/report.json", "nova", 3.0, [50.0, 50.0])
    return root


def test_codec_gain_is_measured_inside_one_session(codec_project):
    sessions, refused = load_codec_sessions(codec_project)
    direct, island = sessions
    assert refused == [] and island.raced == ["silesia", "holdout"] and direct.raced == []

    result = hv.codec_frontier(island, "silesia", n_boot=200)
    assert result.frontier.reference_hypervolume == 100  # one extra x at 100 MB/s
    assert result.frontier.evolved_gain == 50  # a second extra x at 50 MB/s
    assert result.gain_ci == (50, 50)  # no noise in these timings
    assert set(result.front_probability.values()) == {1.0}

    # The reference that never raced covers 1x to 3x at 20 MB/s.
    bound = hv.conservative_gain(island, direct, "silesia")
    assert bound.added_references == ("ref-9",)
    assert (bound.gain, bound.gain_fraction) == (30, pytest.approx(30 / 140))
    assert hv.proven_gain(island, direct, "silesia") == bound.gain_fraction
    assert hv.session_drift(sessions) == {("ref-1", corpus): 4.0 for corpus in CORPORA}


def test_no_bound_when_a_reference_ran_faster_in_the_session(codec_project):
    write_report(codec_project / "arena/island_x/reference.json", "ref", 2.0, [500.0, 500.0])
    direct, island = load_codec_sessions(codec_project)[0]
    assert hv.conservative_gain(island, direct, "silesia") is None
    assert hv.proven_gain(island, direct, "silesia") is None


def test_a_race_against_every_reference_proves_the_measured_gain(codec_project):
    write_report(codec_project / "arena/island_x/slow.json", "ref", 4.0, [10.0, 10.0], level=9)
    direct, island = load_codec_sessions(codec_project)[0]
    assert hv.missing_references(island, direct, "silesia") == []
    # The slow reference covers 1x to 4x at 10 MB/s: 120 in all, plus 40 more from 2x to 3x.
    assert hv.proven_gain(island, direct, "silesia") == pytest.approx(40 / 120)


def test_noisy_timings_widen_the_gain_interval(codec_project):
    speeds = [30.0, 45.0, 50.0, 55.0, 70.0]
    write_report(codec_project / "arena/island_x/report.json", "nova", 3.0, speeds, passes=2)
    _, island = load_codec_sessions(codec_project)[0]
    result = hv.codec_frontier(island, "silesia")
    low, high = result.gain_ci
    assert 30 <= low < result.frontier.evolved_gain == 50 < high <= 70


def test_encode_speed_adds_a_third_objective(codec_project):
    direct, island = load_codec_sessions(codec_project)[0]
    # ref-1 is 1 x 400 x 10 and ref-9 is 3 x 20 x 90. They share 1 x 20 x 10.
    assert hv.codec_frontier_3d(direct, "silesia").hypervolume == 4000 + 5400 - 200
    assert hv.codec_frontier_3d(island, "silesia") is None  # the referee does not time encodes


@pytest.mark.parametrize(
    "damage, reason",
    [
        (lambda p: p.write_bytes(p.read_bytes() + b" "), "does not match its digest sidecar"),
        (lambda p: Path(f"{p}.sha256").write_text(""), "does not match its digest sidecar"),
        (lambda p: Path(f"{p}.sha256").unlink(), "no digest sidecar"),
        (
            lambda p: write_report(p, "nova", 3.0, [50.0, 50.0], **{"pass": False}),
            "the referee recorded a failure",
        ),
        (
            lambda p: save_report(p, json.loads(p.read_text().replace('"ratio": 3.0', '"ratio": 3.1'))),
            "a ratio or median speed does not recompute",
        ),
        (
            lambda p: (p.parent / "summary.json").write_text(
                json.dumps({"codec": "Nova", "levels": {"1": {"report": p.name, "report_sha256": "0"}}})
            ),
            "does not match the digest in summary.json",
        ),
    ],
)
def test_reports_that_cannot_be_trusted_are_refused(codec_project, damage, reason):
    damage(codec_project / "arena/island_x/report.json")
    sessions, refused = load_codec_sessions(codec_project)
    assert refused == [f"island_x/report.json: {reason}"]
    assert not any(s.evolved for s in sessions)


def test_files_that_are_not_full_referee_reports_are_skipped(codec_project):
    island = codec_project / "arena/island_x"
    (island / "half_written.json").write_text('{"level": 1, "su')
    (island / "notes.json").write_text("[1, 2]")
    (island / "summary.json").write_text('{"levels": ["not", "the", "layout", "used", "here"]}')
    write_report(island / "smoke.json", "quick", 3.0, [9.0, 9.0], suite="smoke")
    sessions, refused = load_codec_sessions(codec_project)
    assert refused == [] and {r.family for r in sessions[1].evolved} == {"nova"}


def test_codecs_are_known_by_their_binary(codec_project):
    def declare(island: str, codec: str, binary: str) -> None:
        summary = {"codec": codec, "candidate_sha256": digest(binary), "levels": {}}
        (codec_project / f"arena/{island}/summary.json").write_text(json.dumps(summary))

    # A reference is still that reference under a new file name, whoever claims it.
    renamed = codec_project / "arena/island_y/report.json"
    write_report(renamed, "ref", 2.0, [90.0, 90.0], candidate="/x/breakthrough.so")
    declare("island_y", "Breakthrough", "ref")
    # An evolved codec keeps the name its own island gave it, wherever it is timed.
    declare("island_x", "Nova", "nova")
    write_report(codec_project / "arena/island_z/control.json", "nova", 3.0, [5.0, 5.0])
    _, x, y, z = load_codec_sessions(codec_project)[0]
    assert [(r.family, r.evolved) for r in y.on("silesia")] == [("ref", False)]
    assert {r.family for r in x.evolved} == {r.family for r in z.evolved} == {"Nova"}
    assert hv.session_drift([x, z])["Nova-1", "silesia"] == 10.0


def test_repeat_runs_add_rounds_and_other_protocols_split_off(codec_project):
    island = codec_project / "arena/island_x"
    write_report(island / "again.json", "nova", 3.0, [70.0, 70.0])
    write_report(island / "elsewhere.json", "nova", 3.0, [90.0, 90.0], cpu=8)
    write_report(island / "resized.json", "nova", 4.0, [50.0, 50.0])
    sessions, refused = load_referee_sessions(island, codec_project)
    main, other = sorted(sessions, key=lambda s: "CPU 8" in s.protocol)
    [nova] = [r for r in main.on("silesia") if r.evolved]
    assert nova.decode_rounds == ((70.0, 70.0), (50.0, 50.0)) and nova.decode_mbps == 60
    assert main.raced and not other.raced
    assert timed_alone([main, other]) == [] and timed_alone([other]) == ["nova"]
    assert refused == [
        "island_x/resized.json: an earlier run of the same binary compressed to another size"
    ]


# -------------------------------------------------------------------- Bradley-Terry

WIDE = bt.Priors(model=1e5, hybrid=1e5)


def point_estimate(design: bt.Design, vector: np.ndarray) -> float:
    games, wins = design.games_and_wins(design.table.outcome)
    theta, _ = bt.fit_newton(design.rows, games.sum(0)[None], wins.sum(0)[None], design.precision)
    return float(bt.ELO_PER_LOGIT * theta[0] @ vector)


def interval_width(design: bt.Design, vector: np.ndarray, n_boot: int = 400) -> float:
    fit = bt.Fit.run(design, bt.Resamples.draw(design.table, n_boot, seed=0))
    low, high = np.percentile(fit.draws_elo(vector), [2.5, 97.5])
    return high - low


def test_two_players_match_the_closed_form():
    matches = [versus(A, B, y, f"i{i}") for i, y in enumerate((1, 1, 1, 0))]
    design = bt.Design(bt.build_match_table(archive([A, B], matches)), ("model",), WIDE)
    lead = design.vector("model", "A") - design.vector("model", "B")
    assert point_estimate(design, lead) == pytest.approx(400 * math.log10(3), abs=1e-3)


def test_newton_and_lbfgs_find_the_same_optimum():
    rng = np.random.default_rng(3)
    rows = rng.integers(-1, 2, (30, 8)).astype(float)
    games = rng.integers(1, 20, 30).astype(float)
    wins = np.floor(games * rng.random(30))
    precision = np.full(8, 0.1)
    newton, _ = bt.fit_newton(rows, games[None], wins[None], precision)
    assert newton[0] == pytest.approx(bt.fit_lbfgs(rows, games, wins, precision), abs=1e-5)


def test_ratings_agree_with_the_engine():
    players = [candidate(k, f"island_{k}", k) for k in "PQRS"]
    rng = random.Random(4)
    matches = tournament(players, [[rng.randint(0, 9) for _ in players] for _ in range(60)])
    design = bt.Design(bt.build_match_table(archive(players, matches)), ("model",), WIDE)
    engine = compute_bradley_terry_elo(matches, prior_strength=1e-9).by_player()
    for p, q in itertools.combinations("PQRS", 2):
        ours = point_estimate(design, design.vector("model", p) - design.vector("model", q))
        assert ours == pytest.approx(engine[p].elo - engine[q].elo, abs=0.01)


def expected_score(lead: float) -> float:
    return 1 / (1 + 10 ** (-lead / 400))


STRENGTH = {"a": 40.0, "b": -40.0, "x": 150.0}


def test_recovers_the_strengths_behind_the_matches():
    matches = [
        versus(p, q, expected_score(STRENGTH[p.candidate_id] - STRENGTH[q.candidate_id]), f"i{i}")
        for i in range(20)
        for p, q in itertools.combinations(TRIO, 2)
    ]
    design = bt.Design(bt.build_match_table(archive(TRIO, matches)), bt.CORE_MODEL, WIDE)
    average, over_each = bt._uplift_contrasts(design)
    assert point_estimate(design, average.vector) == pytest.approx(150, abs=0.01)
    assert [c.name for c in over_each] == ["vs A", "vs B"]
    assert [point_estimate(design, c.vector) for c in over_each] == pytest.approx([110, 190], abs=0.01)


def test_intervals_hold_the_truth_about_95_percent_of_the_time():
    """200 archives simulated from known strengths."""
    pairs = list(itertools.combinations(TRIO, 2))
    matches = [versus(p, q, 1.0, f"i{i}") for i in range(120) for p, q in pairs]
    design = bt.Design(bt.build_match_table(archive(TRIO, matches)))
    chance = np.array(
        [expected_score(STRENGTH[p.candidate_id] - STRENGTH[q.candidate_id]) for p, q in pairs] * 120
    )
    uplift = bt._uplift_contrasts(design)[0].vector
    rng = np.random.default_rng(5)
    hits = 0
    for seed in range(200):
        outcome = (rng.random(len(chance)) < chance).astype(float)
        fit = bt.Fit.run(design, bt.Resamples.draw(design.table, 200, seed), outcome)
        low, high = np.percentile(fit.draws_elo(uplift), [2.5, 97.5])
        hits += low <= 150 <= high
    assert 0.90 <= hits / 200 <= 0.99


def test_resampling_a_resample_only_draws_what_it_holds():
    table = bt.build_match_table(crossing_archive(instances=6))
    copies = np.array([3, 0, 2, 0, 1, 0])
    counts = bt.Resamples.draw(table, 4000, 0, copies).counts
    assert (counts.sum(axis=1) == 6).all() and not counts[:, copies == 0].any()
    assert counts.mean(axis=0) == pytest.approx(copies, abs=0.1)


def test_nested_bootstrap_coverage_is_near_nominal():
    assert 0.88 <= bt.interval_coverage(crossing_archive(), replicates=100, n_boot=200) <= 0.99


BASE = candidate("base", BASELINE_ISLAND, BASELINE_MODEL, generation=0)


@pytest.mark.parametrize(
    "island, model, parents, shares, crossed",
    [
        ("island_a", "A", ["base"], {"A": 1.0}, False),  # improves a published baseline
        ("island_a", "A", ["a"], {"A": 1.0}, False),  # improves its own work
        ("island_a", "A", ["b"], {"A": 0.5, "B": 0.5}, True),  # improves a rival's
        (HYBRID_ISLAND, "Hybrid", ["a", "b"], {"A": 0.5, "B": 0.5}, True),
        (HYBRID_ISLAND, "Hybrid", ["a", "base"], {"A": 1.0}, False),  # only one solver in it
        (HYBRID_ISLAND, "Hybrid", ["x", "a"], {"A": 0.75, "B": 0.25}, True),  # a cross of a cross
        ("island_a", "A", ["lost", "child"], {"A": 1.0}, False),  # unknown parent, and itself
    ],
)
def test_lineage_credits_the_models_behind_a_candidate(island, model, parents, shares, crossed):
    child = candidate("child", island, model, parent_ids=parents)
    pool = {c.candidate_id: c for c in (BASE, *TRIO, child)}
    assert bt.lineage(child, pool) == (shares, crossed)


def test_tags_are_grouped_by_what_the_matches_can_tell_apart():
    players = [
        replace(A, strategy_tags=["search", "cache", "common"]),
        replace(B, strategy_tags=["common"]),
        replace(CROSS, strategy_tags=["common", "merge"]),
    ]
    state = archive(players, tournament(players, crossing_rows()))
    design = bt.Design(bt.build_match_table(state))
    assert [c.name for c in design.components if c.kind == "strategy"] == ["cache + search"]
    assert (design.absorbed_tags, design.inert_tags) == (["merge"], ["common"])


@pytest.mark.parametrize(
    "outcomes, bounded",
    [([1, 1, 1], (True, False)), ([0, 0], (False, True)), ([1, 0], (True, True)), ([0.5], (True, True))],
)
def test_matches_bound_a_lead_only_on_the_sides_they_can(outcomes, bounded):
    matches = [versus(A, B, y, f"i{i}") for i, y in enumerate(outcomes)]
    design = bt.Design(bt.build_match_table(archive([A, B], matches)), ("model",))
    games, wins = design.games_and_wins(design.table.outcome)
    lead = design.vector("model", "A") - design.vector("model", "B")
    assert bt.bounded_sides(design.rows, games.sum(0), wins.sum(0), lead) == bounded


def test_what_the_matches_cannot_settle_keeps_the_width_of_the_prior():
    c, d = (candidate(k, f"island_{k}", k.upper(), arena="other") for k in "cd")
    matches = [versus(p, q, i % 2, f"i{i}") for p, q in ((A, B), (c, d)) for i in range(200)]
    design = bt.Design(bt.build_match_table(archive([A, B, c, d], matches)), ("model",))
    met = design.vector("model", "A") - design.vector("model", "B")
    never_met = design.vector("model", "A") - design.vector("model", "C")
    games, wins = design.games_and_wins(design.table.outcome)
    assert bt.bounded_sides(design.rows, games.sum(0), wins.sum(0), never_met) == (False, False)
    assert interval_width(design, met) < 150
    # Between the arenas only the prior speaks: an sd of 400 Elo, so 2 x 1.96 x 400 wide.
    assert interval_width(design, never_met, n_boot=4000) == pytest.approx(1568, rel=0.1)


def test_an_effect_needs_support_from_the_matches_to_be_significant():
    estimate = bt.Estimate("e", 50.0, 10.0, 90.0, 0.01, bounded_below=False, bounded_above=True)
    assert not estimate.significant
    assert replace(estimate, bounded_below=True).significant


def test_replayed_evidence_does_not_narrow_the_interval():
    def width(copies: int, cluster_by_evidence: bool = True) -> float:
        state = archive(TRIO, tournament(TRIO, crossing_rows(), copies))
        design = bt.Design(bt.build_match_table(state, cluster_by_evidence))
        return interval_width(design, bt._uplift_contrasts(design)[0].vector)

    assert width(copies=8) == pytest.approx(width(copies=1), rel=0.1)
    assert width(copies=8, cluster_by_evidence=False) < 0.5 * width(copies=1)


def test_benchmark_matches_on_one_sub_benchmark_are_one_unit():
    pool = [circuit(f"{island}{n}", island, 100, 2000, n) for island in "ab" for n in (4, 6)]
    a4, a6, b4, b6 = pool
    matches = [
        versus(a4, b4, 1.0, "qubits", match_type="benchmark"),
        versus(a4, b4, 0.0, "gates", match_type="benchmark"),
        versus(a6, b6, 1.0, "qubits", match_type="benchmark"),
    ]
    assert bt.build_match_table(archive(pool, matches)).cluster.tolist() == [0, 0, 1]


def test_uplift_splits_into_copying_and_new_answers():
    copier = bt.attribute(crossing_archive(improved=0.0), n_boot=200)
    [record] = copier.crossings
    assert (record.better, record.worse) == (0, 0) and record.cannot_lose
    assert copier.uplift.elo == pytest.approx(copier.copying.elo)
    assert copier.beyond_copying.elo == pytest.approx(0, abs=1e-6)
    assert not copier.beyond_copying.significant

    improver = bt.attribute(crossing_archive(improved=0.3), n_boot=200)
    [record] = improver.crossings
    rows = crossing_rows(improved=0.3)
    assert record.better == sum(x < min(a, b) for a, b, x in rows) > 0
    assert record.crossed_total == sum(x for _, _, x in rows)
    assert record.best_parent_per_instance == sum(min(a, b) for a, b, _ in rows)
    assert improver.copying.elo + improver.beyond_copying.elo == pytest.approx(improver.uplift.elo)
    assert improver.beyond_copying.low > 0


def test_unverified_candidates_are_left_out():
    cheat = candidate("cheat", "island_c", "C", verified=False)
    table = bt.build_match_table(
        archive([A, B, cheat], [versus(A, B, 1.0), versus(cheat, A, 1.0, "i1")])
    )
    assert table.excluded_unverified == 1 and set(table.entrants) == {"a", "b"}


def flipped(match: MatchRecord) -> MatchRecord:
    return replace(
        match, outcome=1 - match.outcome, player_a=match.player_b, player_b=match.player_a,
        score_a=match.score_b, score_b=match.score_a,
        candidate_a_id=match.candidate_b_id, candidate_b_id=match.candidate_a_id,
    )  # fmt: skip


def test_results_depend_on_the_seed_but_not_on_who_is_listed_first():
    state = crossing_archive()
    first = bt.attribute(state, n_boot=200, seed=1)
    again = bt.attribute(state, n_boot=200, seed=1)
    mirrored = bt.attribute(replace(state, matches=[flipped(m) for m in state.matches]), 200, 1)
    reseeded = bt.attribute(state, n_boot=200, seed=2)
    assert first.uplift == again.uplift
    for mine, theirs in ((first.uplift, mirrored.uplift), (first.copying, mirrored.copying)):
        assert (mine.elo, mine.low, mine.high) == pytest.approx((theirs.elo, theirs.low, theirs.high))
    assert reseeded.uplift.elo == first.uplift.elo and reseeded.uplift.low != first.uplift.low


# -------------------------------------------------------------------------- Planner


def test_island_statuses():
    state = archive(
        [
            circuit("base4", BASELINE_ISLAND, 200, 6000, 4, generation=0),
            circuit("a4", "island_a", 100, 2000, 4, generation=2),
            circuit("b4", "island_b", 100, 3000, 4, generation=2),
            circuit("c4", "island_c", 150, 2000, 4, generation=1),
            candidate("d", "island_d", "D"),
        ]
    )
    islands = {i.island: i for i in planner.review_arena(state, "vqcc_invsqrt").islands}
    assert {name: i.status for name, i in islands.items()} == {
        "island_a": "leading", "island_b": "trailing", "island_c": "stagnant", "island_d": "absent",
    }  # fmt: skip
    assert islands["island_a"].leads == ("n_p=4",) and not islands["island_a"].leads_uncontested
    assert islands["island_b"].behind_best == pytest.approx(1.5)


def test_a_zero_speed_is_a_placeholder_not_a_result():
    spec = candidate("spec", arena="codec_avx512", descriptors={"ratio": 2.0, "decode_mbps": 0.0})
    [status] = planner.review_arena(archive([spec]), "codec_avx512").islands
    assert status.status == "unmeasured"


def test_a_recipe_is_projected_where_only_the_beaten_one_was_tried():
    state = archive(
        [
            circuit("base4", BASELINE_ISLAND, 200, 6000, 4, generation=0),
            circuit("base6", BASELINE_ISLAND, 200, 6000, 6, generation=0),
            circuit("old4", "island_a", 100, 2000, 4, tags=["old"]),
            circuit("new4", "island_b", 100, 1000, 4, tags=["new"]),
            circuit("old6", "island_a", 150, 4000, 6, tags=["old"]),
            circuit("new8", "island_b", 150, 4000, 8, tags=["new"]),  # the old recipe lost, so not here
        ]
    )
    [move] = planner.carry_recipes_over(state, planner.review_arena(state, "vqcc_invsqrt"))
    assert (move.basis, move.sub_benchmark) == ("projected", "n_p=6")
    assert (move.from_island, move.to_island) == ("island_b", "island_a")
    # Halving the gates won on n_p=4, so project half of 4,000 gates at the same 150 qubits.
    assert move.target == pytest.approx({"qubit_bin": 150, "toffoli_bin": 2000})
    assert move.gain == pytest.approx(1.0)  # 50 x 2,000 dominated before, 50 x 4,000 after


@pytest.mark.parametrize("direction, scores, gain", [("minimize", (4, 2, 8), 0.5), ("maximize", (2, 4, 8), 1.0)])
def test_without_a_frontier_a_recipe_is_projected_on_the_objective(direction, scores, gain):
    """The new recipe is twice as good on n_p=4, so expect twice as good on n_p=6."""
    old4, new4, old6 = (
        candidate(name, fitness=score, strategy_tags=[tag], secondary_metrics={"n_p": n_p})
        for name, tag, n_p, score in zip(("old4", "new4", "old6"), ("old", "new", "old"), (4, 4, 6), scores)
    )
    state = archive([old4, new4, old6])
    state.arenas["toy"].direction = direction
    [move] = planner.carry_recipes_over(state, planner.review_arena(state, "toy"))
    assert (move.sub_benchmark, move.gain, move.gain_of) == ("n_p=6", pytest.approx(gain), "cost")
    assert planner.metric_change(move, state) == pytest.approx(-gain if direction == "minimize" else gain)


def test_a_zero_cost_has_no_ratio_to_carry_over():
    assert planner._typical_ratio([(2, 1), (8, 1), (0, 5)]) == pytest.approx(4)
    assert planner._typical_ratio([(0, 5), (3, 0)]) is None


def test_a_grid_shared_by_sub_benchmarks_evicts_frontier_members():
    state = archive(
        [
            circuit("base4", BASELINE_ISLAND, 200, 6000, 4, generation=0),
            circuit("base6", BASELINE_ISLAND, 200, 6000, 6, generation=0),
            circuit("easy", "island_a", 100, 2000, 4),
            circuit("hard", "island_a", 110, 2500, 6),
        ]
    )
    review = planner.review_arena(state, "vqcc_invsqrt")
    [lost] = review.evicted_from_grid
    assert (lost["name"], lost["evicted_by"]) == ("hard", "easy")
    [advice] = planner.split_grids([review])
    assert advice.candidate_ids == ["hard"] and "1 of 2" in advice.why


def test_open_cells_are_valued_at_their_easiest_point():
    state = archive(
        [
            circuit("base4", BASELINE_ISLAND, 200, 6000, 4, generation=0),
            circuit("a4", "island_a", 100, 2000, 4),
        ]
    )
    cells = planner.review_arena(state, "vqcc_invsqrt").open_cells["n_p=4"]
    # Entering at 1,600 gates saves 400 more than a4, at the qubits of each cell's edge.
    assert [(c.x, c.y, c.entry, c.gain, c.steps) for c in cells] == [
        ("<=115 Q", "<=1.6k", (115, 1600), 85 * 400, 1),
        ("116-140 Q", "<=1.6k", (140, 1600), 60 * 400, 2),
        ("141-180 Q", "<=1.6k", (180, 1600), 20 * 400, 3),
    ]


def test_a_cross_that_never_loses_goes_back_to_its_parents():
    rows = [(10, 12, 9), (11, 9, 9)]
    state = archive(TRIO, tournament(TRIO, rows, families=["odd", "even"]))
    crossings = bt.crossing_records(state, bt.build_match_table(state))
    moves = planner.return_crosses_to_parents(state, crossings)
    assert {m.to_island: m.gain for m in moves} == {"island_a": 3 / 21, "island_b": 3 / 21}
    assert planner.metric_change(moves[0], state) == -3 / 21  # the cost falls
    [focus] = planner.focus_search(state, crossings)
    assert focus.what == "Spend the next search on odd instances and skip even."

    state = archive(TRIO, tournament(TRIO, [*rows, (5, 5, 6)]))
    losing = bt.crossing_records(state, bt.build_match_table(state))
    assert planner.return_crosses_to_parents(state, losing) == []


def test_only_raced_corpora_count_towards_a_codecs_gain(codec_project):
    path = codec_project / "arena/island_x/reference.json"
    report = json.loads(path.read_text())
    del report["summary"]["holdout"]
    save_report(path, report)
    sessions, _ = load_codec_sessions(codec_project)
    untimed = {"ratio": 3.0, "decode_mbps": 0.0}
    pool = [
        candidate("nova", "island_x", arena="codec_avx512", descriptors=untimed),
        candidate("ghost", "island_y", arena="codec_avx512", descriptors=untimed),
    ]
    record, measure = planner.timed_codecs(archive(pool), sessions)
    assert record.action == "record" and "50.0% on silesia" in record.why and "holdout" not in record.why
    assert record.gain == pytest.approx(30 / 140)  # what is left once ref-9 is added
    assert "never raced ref-9" in measure.why and "ghost has no timing" in measure.why
    assert hv.codec_frontier(sessions[1], "holdout", n_boot=200).gain_ci is None


def test_a_gain_the_missing_references_could_erase_is_not_recorded(codec_project):
    # At 15 MB/s it adds to ref-1, but ref-9 may cover it: 4x at 20 MB/s when called directly.
    write_report(codec_project / "arena/island_x/report.json", "nova", 3.0, [15.0, 15.0])
    sessions, _ = load_codec_sessions(codec_project)
    direct, island = sessions
    assert hv.codec_frontier(island, "silesia", n_boot=200).frontier.evolved_gain == 15
    assert hv.proven_gain(island, direct, "silesia") == 0
    spec = candidate("nova", "island_x", arena="codec_avx512", descriptors={"ratio": 3.0, "decode_mbps": 0.0})
    assert [r.action for r in planner.timed_codecs(archive([spec]), sessions)] == ["measure"]


# --------------------------------------------------------- Reading, writing, the CLI

HOSTILE = "<img src=x onerror=alert(1)> & \"q\" | 'p'"
SHORT_HOSTILE = "<i>new"  # fits beside its point, where the long one is left out


def full_archive() -> ArenaState:
    """A cross, two sub-benchmarks, a codec arena, an empty arena and an awkward name."""
    circuits = [
        circuit("base4", BASELINE_ISLAND, 200, 6000, 4, generation=0),
        circuit("base6", BASELINE_ISLAND, 200, 6000, 6, generation=0),
        replace(circuit("old4", "island_a", 100, 2000, 4, tags=["old"]), name=HOSTILE),
        replace(circuit("new4", "island_b", 120, 1000, 4, generation=2, tags=["new"]), name=SHORT_HOSTILE),
        circuit("old6", "island_a", 150, 4000, 6, tags=["old"]),
    ]
    codec = candidate(
        "nova", "island_x", "X", 3.0, "codec_avx512", descriptors={"ratio": 3.0, "decode_mbps": 0.0}
    )
    matches = [
        *tournament(TRIO, crossing_rows(), families=["odd", "even"]),
        *(versus(c, circuits[0], 1.0, f"n{i}", match_type="benchmark") for i, c in enumerate(circuits[2:4])),
    ]
    history = [GenerationSnapshot(f"g{g}", "vqcc_invsqrt", g, 1e5, "new4", "island_b") for g in (1, 2)]
    return archive([*TRIO, *circuits, codec], matches, ["autocorrelation_ineq"], history)


def save_archive(state: ArenaState, path: Path) -> Path:
    path.parent.mkdir(parents=True)
    with EvolutionaryArchive(path) as db:
        for spec in state.arenas.values():
            db.upsert_arena(spec)
        db.upsert_candidates_bulk(state.candidates.values())
        db.upsert_matches_bulk(state.matches)
        for snapshot in state.generations:
            db.upsert_generation_snapshot(snapshot)
    return path


def contents(directory: Path) -> dict[str, tuple[int, bytes]]:
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.iterdir()}


def test_loading_an_archive_leaves_no_trace(tmp_path):
    state = full_archive()
    path = save_archive(state, tmp_path / "arena" / "arena_state.db")
    before = contents(path.parent)
    loaded = load_arena_state(path)
    assert contents(path.parent) == before
    assert loaded.candidates.keys() == state.candidates.keys()
    assert len(loaded.matches) == len(state.matches)


class Page(HTMLParser):
    """Collects a page's tags and text, and fails if tags are closed out of order."""

    def __init__(self, source: str) -> None:
        super().__init__()
        self.open: list[str] = []
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.text = ""
        self.feed(source)
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag not in {"meta", "br"}:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text += data


def test_cli_writes_the_same_valid_files_every_time(tmp_path, codec_project, capsys):
    database = save_archive(full_archive(), tmp_path / "arena" / "arena_state.db")
    before = contents(database.parent)
    outputs = []
    for name in ("one", "two"):
        out = tmp_path / name
        arguments = ["--db", database, "--codecs", codec_project, "--out", out, "--resamples", 200]
        assert run_meta_audit.main([str(a) for a in arguments]) == 0
        outputs.append({p.name: p.read_text(encoding="utf-8") for p in out.iterdir()})
    assert outputs[0] == outputs[1]
    assert contents(database.parent) == before
    assert "vs average parent" in capsys.readouterr().out

    files = outputs[0]
    assert files.keys() == {
        "META_REPORT.md", "pareto_frontier_dashboard.html", "migration_plan.json", "meta_audit.json",
    }  # fmt: skip
    plan = json.loads(files["migration_plan.json"], parse_constant=pytest.fail)  # no NaN or Infinity
    audit = json.loads(files["meta_audit.json"], parse_constant=pytest.fail)
    assert audit["attribution"]["matches_used"] == len(full_archive().matches)

    # Stronger evidence first, then larger gains.
    ranked = plan["recommendations"]
    order = [(planner.BASES.index(r["basis"]), r["gain"] is None, -(r["gain"] or 0)) for r in ranked]
    assert order == sorted(order) and [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    assert {r["action"] for r in ranked} >= {"record", "migrate", "measure", "seed"}

    # The page loads nothing and treats names as text.
    page = Page(files["pareto_frontier_dashboard.html"])
    assert [tag for tag, _ in page.tags].count("script") == 1
    assert not any(tag in {"img", "link", "iframe"} for tag, _ in page.tags)
    assert not any({"src", "href"} & attributes.keys() for _, attributes in page.tags)
    assert "://" not in files["pareto_frontier_dashboard.html"]
    assert HOSTILE in page.text and SHORT_HOSTILE in page.text
    tips = [json.loads(attributes["data-tip"]) for _, attributes in page.tags if "data-tip" in attributes]
    assert any(tip["title"] == HOSTILE for tip in tips)

    # Every table row has as many cells as its header, even with a pipe in a name.
    for block in re.findall(r"(?:^\|.*\n)+", files["META_REPORT.md"], flags=re.MULTILINE):
        assert len({len(re.findall(r"(?<!\\)\|", line)) for line in block.splitlines()}) == 1


def test_an_archive_with_nothing_to_compare_still_reports(tmp_path, codec_project):
    """No cross, no codec arena, and no evolved codec timed."""
    for report in (codec_project / "arena/island_x").iterdir():
        report.unlink()
    state = archive([A, B], [versus(A, B, y, f"i{i}") for i, y in enumerate((1, 0, 1))])
    database = save_archive(state, tmp_path / "arena" / "arena_state.db")
    audit = run_meta_audit.run_audit(database, codec_project, n_boot=100)
    assert audit.attribution.uplift is None and audit.drift == {}
    written = run_meta_audit.write_outputs(audit, tmp_path / "out")
    assert "No crossed candidate" in written[0].read_text(encoding="utf-8")
    Page(written[1].read_text(encoding="utf-8"))


def test_a_number_json_cannot_hold_is_an_error_not_a_broken_file():
    with pytest.raises(ValueError):
        run_meta_audit._json({"elo": math.nan})


def test_cli_refuses_too_few_resamples():
    with pytest.raises(SystemExit):
        run_meta_audit.main(["--resamples", "10"])


@pytest.mark.skipif(not DEFAULT_DB.exists(), reason="the live archive is not on this machine")
def test_live_audit_is_self_consistent(tmp_path):
    audit = run_meta_audit.run_audit(n_boot=200)
    attribution = audit.attribution
    assert attribution.optimizer_gap_elo < 0.01
    assert len(attribution.table.matches) + attribution.table.excluded_unverified <= len(audit.state.matches)

    frontiers = [r.frontier for r in audit.codec]
    frontiers += [f for review in audit.plan.arenas for f in review.frontiers.strata.values()]
    assert frontiers
    for frontier in frontiers:
        total, slack = frontier.hypervolume, 1e-9 * frontier.hypervolume
        assert hv.hypervolume([frontier.gains[i] for i in frontier.front]) == pytest.approx(total)
        assert sum(frontier.shapley) == pytest.approx(total)
        for alone, shared in zip(frontier.exclusive, frontier.shapley):
            assert -slack <= alone <= shared + slack
    assert len(run_meta_audit.write_outputs(audit, tmp_path)) == 4
