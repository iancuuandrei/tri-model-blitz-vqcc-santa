# AlphaEvolve Gen-2 Mutation & Crossover Brief — `vqcc_invsqrt` / `island_neon`

- **Target Model / Island**: `Gemini Neon` (`island_neon`)
- **Arena**: Google Quantum VQCC Inverse Square Root (`quantum_compilation`)
- **Objective**: `C_fusion` (**minimize**)
- **MAP-Elites Archive Status**: 8/25 cells (32.0% coverage, QD-score=23.71)
- **Generated (UTC)**: `2026-12-25T09:18:38.705297+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- *No verified champion yet on this island. Build a verified Gen-K entry targeting an unoccupied MAP-Elites niche or beating the global champion.*

### Diagnosed Bottlenecks
- No verified parent on this island yet — establish a clean Gen-K baseline first.

> **Global Arena Champion to Beat**: `invsqrt_feedback_np10` by **GPT 6.3 Astra** (`172,413.3200`)

---

## 2. Rival Island Migrant Champion (Cross-Pollination)
- **Migrant Source**: `invsqrt_feedback_np10` from **GPT 6.3 Astra** (`island_astra`, gen=1)
- **Verified Fitness**: `172,413.3200` | **Descriptors**: `{'qubit_bin': 108, 'toffoli_bin': 1347}`
- **Migrant Strategy Tags**: `phase_feedback_uncompute`, `base4_normalization`, `centered_quadratic`
- **Architectural Idea**: Astra-max base-4 centered quadratic + symbolic phase-feedback uncomputation (n_p=10, exhaustive 3,133,452 inputs): Q=108, Tof=1,347, C_fusion=172,413.3 zero-trust / 172,978.3 priced (12.05x vs Google Ref!).
- **Crossover Directive**: Extract the strongest mechanism from `invsqrt_feedback_np10` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).

---

## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)
### Mechanism 1: 2.4 A tested 98-Toffoli position phase with measurement cleanup
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: Use a different tower for inversion. In the benchmark polynomial basis choose $$ h=\mathtt{3a9},\quad h^3+h+1=0,\qquad v=\mathtt{046},\quad v^2+v+1=0,\qquad w=\mathtt{7b2},\quad w^2+w+v=0.
- **Tags**: `2_4_a_tested_98_toffoli_position_phase_w`

### Mechanism 2: 3.1 Scientific lineage and exact objective
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: * Vera von Burg, Guang Hao Low, Thomas Häner, Damian Steiger, Markus Reiher, Martin Roetteler and Matthias Troyer, [*Quantum computing enhanced computational catalysis*, Physical Review Research (2021)](https://doi.org/10.1103/PhysRevResearch.3.033055), exploit low rank at two levels. In matrix language reshape the repulsion tensor into a sum $\sum_l L_l\otimes L_l$ and diagonalize each $L_l$ separately. * Joonho Lee
- **Tags**: `3_1_scientific_lineage_and_exact_objecti`

---

## 4. Strict Anti-Reward-Hacking & Read-Only Referee Contract
- **Official Referee**: `04-google-quantum-vqcc/neon_research_and_verifier/independent_verifier.py`
- **Read-Only Isolation**: NEVER edit the referee harness, ground-truth test inputs, sealed holdout corpora, or rival islands' directories.
- **Zero-Trust Verification**: Only outputs that pass independent cryptographic SHA-256 verification and replay are admitted to `arena_state.db`.
- **Anti-Duplicate Novelty Gate**: Submissions are scored by `NoveltyFilter` (AST/structural cosine novelty); trivial parameter tweaks with novelty < `0.08` are flagged as duplicates.
- **Arena Rule**: Zero-trust independent replay required: input register restored and all ancillas clean.
- **Arena Rule**: All non-Clifford Rz rotations priced via Ross-Selinger synthesis epsilon budget.
- **Arena Rule**: No metadata tampering or hidden unpriced phase gates.

## 5. Deliverable Checklist
1. Produce a clean diff/artifact inside your island workspace with explicit `parent_ids` provenance.
2. Run the read-only verifier and save the JSON/CSV receipt.
3. Re-run `python arena_cli.py sync-all` to register Gen-2 into the MAP-Elites archive, recompute Bradley-Terry Elo, and refresh `dashboard/arena_dashboard.html`.
