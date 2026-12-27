"""Tri-Model AlphaEvolve Agent Arena — Command-Line Interface.

Commands:
  python arena_cli.py sync-all
      Sync all real verified results from 01 (Codec), 03 (Santa), and 04 (VQCC)
      into `arena_state.db` + `arena_snapshot.json`, recompute Bradley-Terry MLE
      Elo + ShinkaEvolve UCB1 Bandit + MAP-Elites grids, and render
      `dashboard/arena_dashboard.html`.

  python arena_cli.py sample-gen --arena <name> --gen <k>
      Emit cross-pollinated AlphaEvolve Gen-K mutation & crossover briefs
      (`prompts/gen_<k>_<arena>_<island>.md`) for Opus, Astra, and Neon.

  python arena_cli.py leaderboard [--arena <name>] [--raw]
      Print live Bradley-Terry Elo ratings, H2H summary, and UCB1 recommendations.

  python arena_cli.py status
      Show registered arenas, candidate counts, MAP-Elites coverage, and champions.

  python arena_cli.py dashboard
      Re-render `dashboard/arena_dashboard.html` from `arena_state.db`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

ARENA_ROOT = Path(__file__).resolve().parent
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

from adapters import CodecArenaAdapter, SantaArenaAdapter, VQCCArenaAdapter
from dashboard import generate_dashboard_html
from engine import (
    EvolutionaryArchive,
    PromptSampler,
    UCB1Bandit,
    build_grid_for_arena,
    compute_bradley_terry_elo,
)

DEFAULT_DB = ARENA_ROOT / "arena_state.db"
DEFAULT_SNAPSHOT = ARENA_ROOT / "arena_snapshot.json"
DEFAULT_DASHBOARD = ARENA_ROOT / "dashboard" / "arena_dashboard.html"
DEFAULT_BLITZ_ROOT = ARENA_ROOT.parent


def cmd_sync_all(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    blitz_root = Path(args.blitz_root)
    snapshot_path = Path(args.snapshot)
    dashboard_path = Path(args.dashboard)

    with EvolutionaryArchive(db_path) as archive:
        archive.register_default_arenas()

        adapters = [
            CodecArenaAdapter(blitz_root),
            SantaArenaAdapter(blitz_root),
            VQCCArenaAdapter(blitz_root),
        ]

        print("=== Tri-Model AlphaEvolve Arena — Syncing Real Verified Artifacts ===")
        for adapter in adapters:
            rep = adapter.sync(archive)
            champ_str = (
                f"{rep.champion_name} ({rep.champion_model}: {rep.champion_fitness:,.3f})"
                if rep.champion_name
                else "none"
            )
            print(
                f"  [{rep.arena_id:14s}] cands={rep.candidates_ingested:3d}  "
                f"matches={rep.matches_ingested:4d}  bandit={rep.bandit_events_ingested:3d}  "
                f"champion={champ_str}"
            )
            for note in rep.notes:
                print(f"      - {note}")

        archive.export_json_snapshot(snapshot_path)
        generate_dashboard_html(archive, dashboard_path)

        # Print Bradley-Terry MLE Elo & UCB1 Bandit summary
        matches = archive.list_matches()
        bt_bal = compute_bradley_terry_elo(matches, arena_balanced=True)
        bt_raw = compute_bradley_terry_elo(matches, arena_balanced=False)

        print("\n=== Global Bradley-Terry MLE Elo (Arena-Balanced) ===")
        for e in bt_bal.entries:
            print(
                f"  #{e.rank}  {e.player:24s}  Elo={e.elo:7.1f} (±{e.ci_95:5.1f})  "
                f"W-D-L={int(e.wins):3d}-{int(e.draws):3d}-{int(e.losses):3d}  WinRate={e.win_rate*100:5.1f}%"
            )

        print("\n=== Global Bradley-Terry MLE Elo (Raw Instance-Weighted) ===")
        for e in bt_raw.entries:
            print(
                f"  #{e.rank}  {e.player:24s}  Elo={e.elo:7.1f} (±{e.ci_95:5.1f})  "
                f"W-D-L={int(e.wins):3d}-{int(e.draws):3d}-{int(e.losses):3d}  WinRate={e.win_rate*100:5.1f}%"
            )

        bandit = UCB1Bandit()
        rec = bandit.recommend_next_slot(
            archive.list_bandit_events(),
            model_arms=["Claude Opus 5.6", "GPT 6.3 Astra", "Gemini Neon", "Hybrid-CrossPollinated"],
        )
        print("\n=== ShinkaEvolve UCB1 Bandit Next Compute Slot ===")
        print(f"  Recommended Model      : {rec['recommended_model']}")
        print(f"  Recommended Hypothesis : {rec['recommended_hypothesis']}")
        for arm in rec["model_arms"]:
            print(
                f"    ModelArm  {arm.arm_name:24s}  n={arm.pulls:2d}  "
                f"gain={arm.mean_marginal_gain:.3f}  bonus={arm.exploration_bonus:.3f}  "
                f"UCB={arm.ucb_score:.3f}  share={arm.compute_share*100:4.1f}%"
            )

        print(f"\nSnapshot  : {snapshot_path}")
        print(f"Dashboard : {dashboard_path}")
    return 0


def cmd_sample_gen(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    islands = [s.strip() for s in args.islands.split(",") if s.strip()]
    with EvolutionaryArchive(db_path) as archive:
        archive.register_default_arenas()
        sampler = PromptSampler(archive, ARENA_ROOT)
        briefs = sampler.sample_generation_briefs(
            arena_id=args.arena,
            generation=args.gen,
            islands=islands,
            write_files=True,
        )
        print(f"=== Generated {len(briefs)} AlphaEvolve Gen-{args.gen} Briefs for `{args.arena}` ===")
        for b in briefs:
            print(
                f"  [{b.island:13s}] parent={b.parent_champion_id or 'none':20s}  "
                f"migrant={b.migrant_champion_id or 'none':20s}  -> {b.output_path}"
            )
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    with EvolutionaryArchive(args.db) as archive:
        matches = archive.list_matches(arena_id=args.arena)
        bt = compute_bradley_terry_elo(matches, arena_balanced=not args.raw)
        mode = "Raw" if args.raw else "Arena-Balanced"
        scope = args.arena or "ALL ARENAS"
        print(f"=== Bradley-Terry MLE Leaderboard ({scope} · {mode}) ===")
        for e in bt.entries:
            print(
                f"  #{e.rank}  {e.player:24s}  Elo={e.elo:7.1f} (±{e.ci_95:5.1f})  "
                f"W-D-L={int(e.wins):3d}-{int(e.draws):3d}-{int(e.losses):3d}  WinRate={e.win_rate*100:5.1f}%"
            )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    with EvolutionaryArchive(args.db) as archive:
        counts = archive.summary_counts()
        print(f"=== Arena Archive Status ({args.db}) ===")
        print("  Counts:", counts)
        for arena in archive.list_arenas():
            cands = archive.list_candidates(arena_id=arena.arena_id, verified_only=True)
            champ = archive.get_arena_champion(arena.arena_id, exclude_baselines=True)
            grid = build_grid_for_arena(arena.arena_id, arena.direction, cands)
            champ_txt = f"{champ.name} ({champ.model_id}: {champ.fitness:,.3f})" if champ else "—"
            print(
                f"  [{arena.arena_id:21s}] cands={len(cands):3d}  "
                f"MAP-Elites={grid.occupied_cells:2d}/{grid.total_cells:2d} (QD={grid.qd_score:5.2f})  "
                f"champ={champ_txt}"
            )
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    with EvolutionaryArchive(args.db) as archive:
        out = generate_dashboard_html(archive, args.dashboard)
        print(f"Dashboard rendered -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tri-Model AlphaEvolve Agent Arena CLI")
    p.add_argument("--db", default=str(DEFAULT_DB), help="Path to SQLite arena_state.db")
    p.add_argument("--blitz-root", default=str(DEFAULT_BLITZ_ROOT), help="Path to D:\\tri-model-blitz")
    p.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT), help="Path to JSON snapshot output")
    p.add_argument("--dashboard", default=str(DEFAULT_DASHBOARD), help="Path to HTML dashboard output")

    sub = p.add_subparsers(dest="command", required=True)

    s_sync = sub.add_parser("sync-all", help="Ingest all verified arena results and render dashboard")
    s_sync.set_defaults(func=cmd_sync_all)

    s_gen = sub.add_parser("sample-gen", help="Generate cross-pollinated Gen-K briefs")
    s_gen.add_argument("--arena", required=True, help="Arena ID (e.g. vqcc_invsqrt, santa_2026, codec_avx512)")
    s_gen.add_argument("--gen", type=int, required=True, help="Generation number K")
    s_gen.add_argument(
        "--islands",
        default="island_opus,island_astra,island_neon",
        help="Comma-separated target islands",
    )
    s_gen.set_defaults(func=cmd_sample_gen)

    s_lb = sub.add_parser("leaderboard", help="Show Bradley-Terry Elo leaderboard")
    s_lb.add_argument("--arena", default=None, help="Filter to a single arena")
    s_lb.add_argument("--raw", action="store_true", help="Use raw instance-weighted Elo instead of arena-balanced")
    s_lb.set_defaults(func=cmd_leaderboard)

    s_st = sub.add_parser("status", help="Show archive and MAP-Elites status")
    s_st.set_defaults(func=cmd_status)

    s_db = sub.add_parser("dashboard", help="Render arena_dashboard.html from current DB")
    s_db.set_defaults(func=cmd_dashboard)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
