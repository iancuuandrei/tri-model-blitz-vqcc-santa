# Tri-Model AlphaEvolve Agent Arena (`00-alphaevolve-arena`)

Central evolutionary orchestration, zero-trust evaluation archive, MAP-Elites quality-diversity engine, Bradley-Terry MLE Elo leaderboard, and ShinkaEvolve UCB1 compute bandit for the Tri-Model Blitz (`Claude Opus 5.6` × `GPT 6.3 Astra` × `Gemini Neon` × `Hybrid-CrossPollinated`).

## Architecture

| Module | Role |
|---|---|
| `engine/archive.py` | SQLite (`arena_state.db`) + JSON snapshot (`arena_snapshot.json`) persistent evolutionary archive across concurrent arenas & islands (`island_opus`, `island_astra`, `island_neon`, `island_hybrid`) with SHA-256 provenance. |
| `engine/map_elites.py` | Configurable 2D MAP-Elites Behavioral Quality-Diversity grids (`ratio × decode_mbps`, `Q_peak × N_Toffoli`, `puzzle_family × ops_per_target`, plus Frontier Science grids) + ShinkaEvolve AST/structural `NoveltyFilter`. |
| `engine/elo_bandit.py` | Exact Newman (2023) Minorization-Maximization Bradley-Terry MLE Elo (base 1500 + Fisher 95% CIs, both Arena-Balanced and Raw modes), Head-to-Head W-D-L matrices, and ShinkaEvolve UCB1 multi-armed bandit (`mean_marginal_gain + c * sqrt(ln(N) / n_i)`). |
| `engine/prompt_sampler.py` | Reads MAP-Elites archive, island champions, rival island migrants, and `research/scout_*.md` (read-only) to emit structured Gen-K mutation & crossover briefs (`prompts/gen_<k>_<arena>_<island>.md`) enforcing read-only referee anti-reward-hacking rules. |
| `adapters/santa_adapter.py` | Live adapter for `03-santa-2026-elf-calc` ingesting Baseline (`197,022`), Astra (`13,906`), Neon (`14,872`), and Hybrid (`13,577`) with 600+ verified per-puzzle pairwise matches & 6-family MAP-Elites cells. |
| `adapters/vqcc_adapter.py` | Live adapter for `04-google-quantum-vqcc` ingesting Google Ref (`2,076,774`), Longoni SOTA (`1,819,124`), `tournament_3way_receipts.json`, `results/experiments.json`, and `astra_max_quantum` (`172,413` zero-trust / `172,978` priced). |
| `adapters/codec_adapter.py` | Live adapter for `01-codec-lean4-avx512` ingesting Zen 5 CPU-pinned baselines (`bench/baselines_zen5.json`), Wave 1 zero-sorry Lean 4 specs (`ZPK1`, `AS64`, `NeonZ5`), and auto-wired Wave 2 AVX-512 referee JSON ingestion. |
| `dashboard/generate_dashboard.py` | Generates self-contained, zero-server dark-editorial `dashboard/arena_dashboard.html` with interactive SVG ratchet curves, Pareto frontiers, MAP-Elites grids, Elo CIs, H2H matrix, and lineage cards. |
| `arena_cli.py` | Unified CLI for syncing real results, inspecting leaderboards, sampling Gen-K briefs, and rendering the HTML dashboard. |

## Usage

```powershell
cd D:\tri-model-blitz\00-alphaevolve-arena

# 1. Sync all verified Gen 0/1 results, compute Bradley-Terry Elo + UCB1, render HTML dashboard
python arena_cli.py sync-all

# 2. Sample cross-pollinated Gen-2 briefs for any arena
python arena_cli.py sample-gen --arena vqcc_invsqrt --gen 2
python arena_cli.py sample-gen --arena santa_2026 --gen 2
python arena_cli.py sample-gen --arena codec_avx512 --gen 2

# 3. Inspect live leaderboards or archive status
python arena_cli.py leaderboard
python arena_cli.py status

# 4. Run full test suite
pytest tests/test_arena.py
```
