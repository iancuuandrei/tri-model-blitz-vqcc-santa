# AlphaEvolve Gen-2 Mutation & Crossover Brief — `santa_2026` / `island_astra`

- **Target Model / Island**: `GPT 6.3 Astra` (`island_astra`)
- **Arena**: Santa 2026 Elf Calculator (200 Puzzles) (`combinatorial_synthesis`)
- **Objective**: `total_ops` (**minimize**)
- **MAP-Elites Archive Status**: 2/30 cells (6.7% coverage, QD-score=1.47)
- **Generated (UTC)**: `2026-12-25T09:18:39.201155+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- **Candidate**: `santa_astra_multi_target_lns` (id=`6153926f15e2552ac729`, gen=0)
- **Verified Fitness**: `13,906.0000` (`replay_verified`)
- **Artifact Path**: `D:\tri-model-blitz\03-santa-2026-elf-calc\results\submission.csv`
- **SHA-256 Receipt**: `48a7029993026973...`
- **Strategy Tags**: `multi_target_chain`, `lns_peephole`, `base_b_horner`, `register_reuse`
- **Summary**: Multi-target Rust solver combining base-B Horner, Olivos chains, and LNS peephole (13,906 ops).

### Diagnosed Bottlenecks
- Current verified 200-puzzle total = `13,906` ops (Baseline = `197,022`).
- Top bottleneck families consuming the most ops: `random`: 5,281 ops, `shared`: 2,355 ops, `products`: 2,103 ops.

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
### Mechanism 1: 3.3 Tensor contractions, quantization and loader compilation
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: 1. **Avoid a dense rebuild per move.** Flatten the two orbital indices into one. Put $D_\ell=\operatorname{vec}(X_\ell)$, let $D$ contain these columns, and write $H=h^{(2)}+T(S_0)$ in the same index ordering. For symmetric $H$, $$ \|DD^\top-H\|_F^2=\|H\|_F^2-2\operatorname{Tr}(D^\top H D)+\|D^\top D\|_F^2,\qquad \nabla_D=4[D(D^\top D)-HD]. $$
- **Tags**: `3_3_tensor_contractions_quantization_and`

### Mechanism 2: 4.1 Local evidence, scope and headroom
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: I independently replayed the 200 rows of [the fused program file](D:/tri-model-blitz/03-santa-2026-elf-calc/results/submission_fused.csv) against [the generated fixture](D:/tri-model-blitz/03-santa-2026-elf-calc/data/synthetic_practice_200.csv). The [generator](D:/tri-model-blitz/03-santa-2026-elf-calc/crates/runner/src/bench.rs) and [local referee](D:/tri-model-blitz/03-santa-2026-elf-calc/crates/referee/src/lib.rs)
- **Tags**: `4_1_local_evidence_scope_and_headroom`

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
