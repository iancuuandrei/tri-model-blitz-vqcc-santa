# AlphaEvolve Gen-2 Mutation & Crossover Brief — `santa_2026` / `island_opus`

- **Target Model / Island**: `Claude Opus 5.6` (`island_opus`)
- **Arena**: Santa 2026 Elf Calculator (200 Puzzles) (`combinatorial_synthesis`)
- **Objective**: `total_ops` (**minimize**)
- **MAP-Elites Archive Status**: 2/30 cells (6.7% coverage, QD-score=1.47)
- **Generated (UTC)**: `2026-12-25T09:18:39.199911+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- *No verified champion yet on this island. Build a verified Gen-K entry targeting an unoccupied MAP-Elites niche or beating the global champion.*

### Diagnosed Bottlenecks
- No verified parent on this island yet — establish a clean Gen-K baseline first.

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
### Mechanism 1: 2.2 Solver schedules and invariants
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: Let $S(z)=\sum_{i=0}^{69}s_i z^i$, $\sigma=\prod_{j:e_j\ne0}(1-X_jz)$ and $\Omega=\sigma S\bmod z^{70}$. For a correct nonzero syndrome $\deg\Omega<\deg\sigma\le35$. Since $S=\sum_j e_jX_j/(1-X_jz)\bmod z^{70}$, evaluation at a simple locator root gives $$ e_j=-\Omega(X_j^{-1})/\sigma'(X_j^{-1})=\Omega(X_j^{-1})/\sigma'(X_j^{-1}) $$ in characteristic two. Common nonzero scaling of $\sigma,\Omega$ cancels. Set the zer
- **Tags**: `2_2_solver_schedules_and_invariants`

### Mechanism 2: 3.3 Tensor contractions, quantization and loader compilation
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: 1. **Avoid a dense rebuild per move.** Flatten the two orbital indices into one. Put $D_\ell=\operatorname{vec}(X_\ell)$, let $D$ contain these columns, and write $H=h^{(2)}+T(S_0)$ in the same index ordering. For symmetric $H$, $$ \|DD^\top-H\|_F^2=\|H\|_F^2-2\operatorname{Tr}(D^\top H D)+\|D^\top D\|_F^2,\qquad \nabla_D=4[D(D^\top D)-HD]. $$
- **Tags**: `3_3_tensor_contractions_quantization_and`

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
