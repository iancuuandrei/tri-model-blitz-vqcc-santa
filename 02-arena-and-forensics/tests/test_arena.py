"""Comprehensive test suite for the Tri-Model AlphaEvolve Agent Arena."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ARENA_ROOT = Path(__file__).resolve().parent.parent
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

from adapters import CodecArenaAdapter, SantaArenaAdapter, VQCCArenaAdapter
import arena_cli
from dashboard import generate_dashboard_html
from engine import (
    ArenaSpec,
    BanditEvent,
    CandidateRecord,
    EvolutionaryArchive,
    MatchRecord,
    NoveltyFilter,
    PromptSampler,
    UCB1Bandit,
    build_grid_for_arena,
    compute_bradley_terry_elo,
    compute_head_to_head_matrix,
)

BLITZ_ROOT = ARENA_ROOT.parent


# ------------------------------------------------------------------ Archive DB
def test_archive_sqlite_and_json_roundtrip(tmp_path: Path) -> None:
    db1 = tmp_path / "a1.db"
    snap = tmp_path / "snap.json"
    db2 = tmp_path / "a2.db"

    with EvolutionaryArchive(db1) as arc:
        arc.register_default_arenas()
        arenas = arc.list_arenas()
        arena_ids = {a.arena_id for a in arenas}
        assert {"codec_avx512", "vqcc_invsqrt", "santa_2026", "symplectic_integrator", "autocorrelation_ineq"} <= arena_ids

        # Custom pluggable arena
        arc.upsert_arena(
            ArenaSpec(
                arena_id="frontier_demo",
                title="Frontier Demo",
                domain="frontier_science",
                objective_name="score",
                direction="maximize",
            )
        )
        c1 = CandidateRecord(
            candidate_id="cand_1",
            arena_id="vqcc_invsqrt",
            name="v1",
            generation=0,
            island="island_astra",
            model_id="GPT 6.3 Astra",
            fitness=362000.0,
            descriptors={"qubit_bin": 158, "toffoli_bin": 2064},
            strategy_tags=["pebbling"],
        )
        c2 = CandidateRecord(
            candidate_id="cand_2",
            arena_id="vqcc_invsqrt",
            name="v2",
            generation=1,
            island="island_astra",
            model_id="GPT 6.3 Astra",
            parent_ids=["cand_1"],
            fitness=172413.0,
            descriptors={"qubit_bin": 108, "toffoli_bin": 1347},
            strategy_tags=["phase_feedback"],
        )
        arc.upsert_candidates_bulk([c1, c2])
        champ = arc.get_arena_champion("vqcc_invsqrt")
        assert champ is not None and champ.candidate_id == "cand_2"

        arc.export_json_snapshot(snap)
        assert snap.exists()

    with EvolutionaryArchive(db2) as arc2:
        counts = arc2.import_json_snapshot(snap)
        assert counts["candidates"] == 2
        restored = arc2.get_candidate("cand_2")
        assert restored is not None
        assert restored.parent_ids == ["cand_1"]
        assert restored.fitness == pytest.approx(172413.0)


# --------------------------------------------------- MAP-Elites & Novelty Gate
def test_map_elites_grid_and_migrant_sampling() -> None:
    c_opus = CandidateRecord(
        candidate_id="o1",
        arena_id="vqcc_invsqrt",
        name="opus_clz",
        generation=0,
        island="island_opus",
        model_id="Claude Opus 5.6",
        fitness=559042.8,
        descriptors={"qubit_bin": 124, "toffoli_bin": 4156},
    )
    c_astra_old = CandidateRecord(
        candidate_id="a1",
        arena_id="vqcc_invsqrt",
        name="astra_v1",
        generation=0,
        island="island_astra",
        model_id="GPT 6.3 Astra",
        fitness=184401.3,
        descriptors={"qubit_bin": 108, "toffoli_bin": 1458},
    )
    c_astra_new = CandidateRecord(
        candidate_id="a2",
        arena_id="vqcc_invsqrt",
        name="astra_fb",
        generation=1,
        island="island_astra",
        model_id="GPT 6.3 Astra",
        fitness=172413.3,
        descriptors={"qubit_bin": 108, "toffoli_bin": 1347},
    )

    grid = build_grid_for_arena("vqcc_invsqrt", "minimize")
    ok1, cell1, disp1 = grid.insert(c_opus)
    assert ok1 and disp1 is None
    ok2, cell2, disp2 = grid.insert(c_astra_old)
    assert ok2 and cell1 != cell2
    ok3, cell3, disp3 = grid.insert(c_astra_new)
    assert ok3 and cell3 == cell2 and disp3 == "a1"

    assert grid.occupied_cells == 2
    assert grid.global_champion().candidate_id == "a2"
    migrant = grid.sample_migrant(exclude_island="island_opus")
    assert migrant is not None and migrant.island == "island_astra"
    mat = grid.to_matrix()
    assert mat["occupied_cells"] == 2 and mat["total_cells"] == 25


def test_novelty_filter_detects_python_ast_clones_and_distinct_ideas() -> None:
    nf = NoveltyFilter(duplicate_threshold=0.08)
    code_a = "def solve(xs):\n    return sum(x * x + 1 for x in xs)\n"
    code_b = "def solve(ys):\n    return sum(y * y + 1 for y in ys)\n"  # structurally identical AST!
    code_c = (
        "def solve_dp(items, cap):\n"
        "    dp = [0] * (cap + 1)\n"
        "    for w, v in items:\n"
        "        for c in range(cap, w - 1, -1):\n"
        "            if dp[c - w] + v > dp[c]:\n"
        "                dp[c] = dp[c - w] + v\n"
        "    return dp[cap]\n"
    )

    c1 = CandidateRecord("c1", "santa_2026", "a", 0, "island_opus", "Claude Opus 5.6", 100.0, code_path="a.py")
    c2 = CandidateRecord("c2", "santa_2026", "b", 0, "island_opus", "Claude Opus 5.6", 99.0, code_path="b.py")
    c3 = CandidateRecord("c3", "santa_2026", "c", 0, "island_neon", "Gemini Neon", 95.0, code_path="c.py")

    nov1, dup1 = nf.score_and_register(c1, inline_code=code_a)
    nov2, dup2 = nf.score_and_register(c2, inline_code=code_b)
    nov3, dup3 = nf.score_and_register(c3, inline_code=code_c)

    assert nov1 == 1.0 and not dup1
    assert dup2 and nov2 < 0.08
    assert not dup3 and nov3 > 0.25


# --------------------------------------- Bradley-Terry MLE Elo & UCB1 Bandit
def test_bradley_terry_mle_ordering_and_h2h() -> None:
    matches = []
    # A beats B 8-2, B beats C 8-2, A beats C 9-1
    for i in range(10):
        matches.append(MatchRecord(f"ab{i}", "a1", f"p{i}", "instance_h2h", "A", "B", 1.0 if i < 8 else 0.0))
        matches.append(MatchRecord(f"bc{i}", "a1", f"p{i}", "instance_h2h", "B", "C", 1.0 if i < 8 else 0.0))
        matches.append(MatchRecord(f"ac{i}", "a1", f"p{i}", "instance_h2h", "A", "C", 1.0 if i < 9 else 0.0))

    bt = compute_bradley_terry_elo(matches, prior_strength=0.1)
    assert bt.converged
    order = [e.player for e in bt.entries]
    assert order == ["A", "B", "C"]
    # Mean Elo centered at 1500
    assert sum(e.elo for e in bt.entries) / 3.0 == pytest.approx(1500.0, abs=0.1)
    # 80% win probability corresponds to ~240 Elo gap (400 * log10(4) = 240.8)
    by_p = bt.by_player()
    assert 180.0 < (by_p["A"].elo - by_p["B"].elo) < 310.0

    h2h = compute_head_to_head_matrix(matches)
    assert h2h["A"]["B"].wins == 8 and h2h["A"]["B"].losses == 2


def test_ucb1_bandit_exploration_vs_exploitation() -> None:
    events = [
        BanditEvent("e1", "vqcc_invsqrt", 0, "model", "Astra", 0.90),
        BanditEvent("e2", "vqcc_invsqrt", 1, "model", "Astra", 0.85),
        BanditEvent("e3", "vqcc_invsqrt", 0, "model", "Opus", 0.65),
        BanditEvent("e4", "vqcc_invsqrt", 0, "model", "Opus", 0.60),
    ]
    bandit = UCB1Bandit(exploration_c=0.65)
    # Unexplored arm "Neon" should get top exploration priority
    stats = bandit.evaluate(events, arm_type="model", candidate_arms=["Astra", "Opus", "Neon"])
    assert stats[0].arm_name == "Neon" and stats[0].unexplored
    # Among explored arms, Astra beats Opus
    explored = [s for s in stats if not s.unexplored]
    assert explored[0].arm_name == "Astra"
    assert sum(s.compute_share for s in stats) == pytest.approx(1.0, abs=1e-3)


# --------------------------------------- Prompt Sampler (with mock scout card)
def test_prompt_sampler_injects_migrant_and_scout_cards(tmp_path: Path) -> None:
    db = tmp_path / "arena.db"
    research = tmp_path / "research"
    research.mkdir()
    (research / "scout_vqcc_test.md").write_text(
        "# VQCC Scout\n\n"
        "## Exotic Reversible Carry-Lookahead Uncomputation\n"
        "Use Draper-style logarithmic carry-lookahead combined with delayed phase kickback "
        "to cut Toffoli volume by 18% while holding Q_peak under 110 qubits.\n",
        encoding="utf-8",
    )

    with EvolutionaryArchive(db) as arc:
        arc.register_default_arenas()
        arc.upsert_candidates_bulk([
            CandidateRecord(
                "o1", "vqcc_invsqrt", "opus_clz", 0, "island_opus", "Claude Opus 5.6", 559042.8,
                descriptors={"qubit_bin": 124, "toffoli_bin": 4156},
                secondary_metrics={"Q_peak": 124, "N_Toffoli": 4156, "n_p": 10},
                strategy_tags=["clz_barrel_shifter"],
            ),
            CandidateRecord(
                "a1", "vqcc_invsqrt", "astra_fb", 1, "island_astra", "GPT 6.3 Astra", 172413.3,
                descriptors={"qubit_bin": 108, "toffoli_bin": 1347},
                secondary_metrics={"Q_peak": 108, "N_Toffoli": 1347, "n_p": 10},
                strategy_tags=["phase_feedback_uncompute"],
            ),
        ])
        sampler = PromptSampler(arc, tmp_path)
        briefs = sampler.sample_generation_briefs("vqcc_invsqrt", generation=2, write_files=True)
        assert len(briefs) == 3
        opus_brief = next(b for b in briefs if b.island == "island_opus")
        assert opus_brief.output_path.exists()
        assert opus_brief.migrant_champion_id == "a1"
        assert "Anti-Reward-Hacking" in opus_brief.markdown
        assert "Exotic Reversible Carry-Lookahead Uncomputation" in opus_brief.markdown


# ------------------------------------ Live End-to-End Integration on Real Data
@pytest.mark.skipif(not (BLITZ_ROOT / "03-santa-2026-elf-calc").exists(), reason="Real blitz workspace absent")
def test_live_adapters_sync_and_dashboard_end_to_end(tmp_path: Path) -> None:
    db = tmp_path / "live_test.db"
    snap = tmp_path / "live_snap.json"
    dash = tmp_path / "live_dashboard.html"

    rc = arena_cli.main([
        "--db", str(db),
        "--blitz-root", str(BLITZ_ROOT),
        "--snapshot", str(snap),
        "--dashboard", str(dash),
        "sync-all",
    ])
    assert rc == 0
    assert db.exists() and snap.exists() and dash.exists()

    with EvolutionaryArchive(db) as arc:
        santa_champ = arc.get_arena_champion("santa_2026", exclude_baselines=True)
        assert santa_champ is not None
        assert santa_champ.model_id == "Hybrid-CrossPollinated"
        assert santa_champ.fitness == pytest.approx(13577.0)

        vqcc_champ = arc.get_arena_champion("vqcc_invsqrt", exclude_baselines=True)
        assert vqcc_champ is not None
        assert vqcc_champ.model_id == "GPT 6.3 Astra"
        assert vqcc_champ.fitness < 175000.0

        # Must have 600 real 200-puzzle pairwise matches among Astra/Neon/Hybrid + 18 vs Baseline = 618
        santa_matches = arc.list_matches("santa_2026")
        assert len(santa_matches) >= 600

        # Codec must ingest Zen 5 baselines + all 3 Lean 4 verified specs
        codec_cands = arc.list_candidates("codec_avx512")
        lean_specs = [c for c in codec_cands if c.verification_stage == "formal_lean4"]
        assert len(lean_specs) == 3

        bt = compute_bradley_terry_elo(arc.list_matches(), arena_balanced=True)
        assert bt.converged and len(bt.entries) >= 4

    html_text = dash.read_text(encoding="utf-8")
    assert "Bradley-Terry MLE Elo Leaderboard" in html_text
    assert "ShinkaEvolve UCB1 Compute Bandit" in html_text
    assert "<svg" in html_text
    assert "13,577" in html_text
