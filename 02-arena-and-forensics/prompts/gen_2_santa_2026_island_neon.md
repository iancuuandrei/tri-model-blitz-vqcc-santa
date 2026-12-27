# AlphaEvolve Gen-2 Mutation & Crossover Brief — `santa_2026` / `island_neon`

- **Target Model / Island**: `Gemini Neon` (`island_neon`)
- **Arena**: Santa 2026 Elf Calculator (200 Puzzles) (`combinatorial_synthesis`)
- **Objective**: `total_ops` (**minimize**)
- **MAP-Elites Archive Status**: 2/30 cells (6.7% coverage, QD-score=1.47)
- **Generated (UTC)**: `2026-12-25T09:18:39.202258+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- **Candidate**: `santa_neon_beam_algebraic_dag` (id=`cbc93e4a789cb04c7e60`, gen=0)
- **Verified Fitness**: `14,872.0000` (`replay_verified`)
- **Artifact Path**: `D:\tri-model-blitz\03-santa-2026-elf-calc\results\submission_neon_on_200.csv`
- **SHA-256 Receipt**: `b178a0e0cdf1ab04...`
- **Strategy Tags**: `beam_dag_synthesis`, `division_shortcuts`, `algebraic_peephole`
- **Summary**: Algebraic DAG + division-shortcut beam solver across 200 puzzles (14,872 ops).

### Diagnosed Bottlenecks
- Current verified 200-puzzle total = `14,872` ops (Baseline = `197,022`).
- Top bottleneck families consuming the most ops: `random`: 5,356 ops, `shared`: 2,898 ops, `products`: 2,647 ops.

> **Global Arena Champion to Beat**: `santa_hybrid_astra_neon_lns_fused` by **Hybrid-CrossPollinated** (`13,577.0000`)

---

## 2. Rival Island Migrant Champion (Cross-Pollination)
- **Migrant Source**: `santa_hybrid_astra_neon_lns_fused` from **Hybrid-CrossPollinated** (`island_hybrid`, gen=1)
- **Verified Fitness**: `13,577.0000` | **Descriptors**: `{'ops_per_target': 3.982, 'puzzle_family': 'random'}`
- **Migrant Strategy Tags**: `cross_island_fusion`, `lns_peephole`, `multi_target_chain`, `beam_dag_synthesis`
- **Architectural Idea**: Cross-island fusion of Astra + Neon polished with LNS peephole (13,577 ops; winner attribution: {'import_astra': 119, 'import_neon': 33, 'lns_peephole': 48}).
- **Crossover Directive**: Extract the strongest mechanism from `santa_hybrid_astra_neon_lns_fused` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).

---

## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)
### Mechanism 1: 4.1 Local evidence, scope and headroom
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: I independently replayed the 200 rows of [the fused program file](D:/tri-model-blitz/03-santa-2026-elf-calc/results/submission_fused.csv) against [the generated fixture](D:/tri-model-blitz/03-santa-2026-elf-calc/data/synthetic_practice_200.csv). The [generator](D:/tri-model-blitz/03-santa-2026-elf-calc/crates/runner/src/bench.rs) and [local referee](D:/tri-model-blitz/03-santa-2026-elf-calc/crates/referee/src/lib.rs)
- **Tags**: `4_1_local_evidence_scope_and_headroom`

### Mechanism 2: 4.2 The measured solver and a small optimality certificate
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: For a fixed finite set $P$ of permissible output values, define the monotone closure $$ C_0=S,\qquad C_{k+1}=C_k\cup\{v\in P:\ \exists a,b\in C_k,\ v=a\circ b,\ \circ\ \mathrm{legal}\}. $$
- **Tags**: `4_2_the_measured_solver_and_a_small_opti`

---

## 4. Strict Anti-Reward-Hacking & Read-Only Referee Contract
- **Official Referee**: `Independent integer replay checking value_limit, register bounds, exact targets`
- **Read-Only Isolation**: NEVER edit the referee harness, ground-truth test inputs, sealed holdout corpora, or rival islands' directories.
- **Zero-Trust Verification**: Only outputs that pass independent cryptographic SHA-256 verification and replay are admitted to `arena_state.db`.
- **Anti-Duplicate Novelty Gate**: Submissions are scored by `NoveltyFilter` (AST/structural cosine novelty); trivial parameter tweaks with novelty < `0.08` are flagged as duplicates.
- **Arena Rule**: All 200 puzzles must pass independent replay with zero overflow or divide-by-zero.
- **Arena Rule**: Register index bounds and initial register state strictly enforced.

## 5. Deliverable Checklist
1. Produce a clean diff/artifact inside your island workspace with explicit `parent_ids` provenance.
2. Run the read-only verifier and save the JSON/CSV receipt.
3. Re-run `python arena_cli.py sync-all` to register Gen-2 into the MAP-Elites archive, recompute Bradley-Terry Elo, and refresh `dashboard/arena_dashboard.html`.
