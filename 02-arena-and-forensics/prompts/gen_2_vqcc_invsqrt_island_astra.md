# AlphaEvolve Gen-2 Mutation & Crossover Brief — `vqcc_invsqrt` / `island_astra`

- **Target Model / Island**: `GPT 6.3 Astra` (`island_astra`)
- **Arena**: Google Quantum VQCC Inverse Square Root (`quantum_compilation`)
- **Objective**: `C_fusion` (**minimize**)
- **MAP-Elites Archive Status**: 8/25 cells (32.0% coverage, QD-score=23.71)
- **Generated (UTC)**: `2026-12-25T09:18:38.704092+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- **Candidate**: `invsqrt_feedback_np10` (id=`eaf4733e7e6e73b5eeac`, gen=1)
- **Verified Fitness**: `172,413.3200` (`exhaustive_sim`)
- **Artifact Path**: `D:\tri-model-blitz\04-google-quantum-vqcc\competitors\astra_max_quantum\circuits\invsqrt_feedback.kmx`
- **SHA-256 Receipt**: `00916b85865fa4b5...`
- **Strategy Tags**: `phase_feedback_uncompute`, `base4_normalization`, `centered_quadratic`
- **Summary**: Astra-max base-4 centered quadratic + symbolic phase-feedback uncomputation (n_p=10, exhaustive 3,133,452 inputs): Q=108, Tof=1,347, C_fusion=172,413.3 zero-trust / 172,978.3 priced (12.05x vs Google Ref!).

### Diagnosed Bottlenecks
- Current verified C_fusion = `172,413.32` (lower is better; Google Ref = `2,076,774`).
- Spacetime breakdown: `Q_peak=108`, `N_Toffoli=1347`, `N_rot=35` -> reducing either `Q_peak` by 10% or `N_Toffoli` by 10% cuts C_fusion directly.
- Error budget utilization: `max_err / tol = 0.9058` (headroom available if < 0.85; tight margin if > 0.90).

---

## 2. Rival Island Migrant Champion (Cross-Pollination)
- **Migrant Source**: `opt_piecewise_linear_clz_np10` from **Claude Opus 5.6** (`island_opus`, gen=0)
- **Verified Fitness**: `559,042.7800` | **Descriptors**: `{'qubit_bin': 124, 'toffoli_bin': 4156}`
- **Migrant Strategy Tags**: `clz_barrel_shifter`, `piecewise_linear_qrom`, `offset_binary_kickback`
- **Architectural Idea**: Opus 5.6 Qualtran verified circuit `opt_piecewise_linear_clz_np10` (n_p=10): Q_peak=124, N_Toffoli=4156, C_fusion=559,042.8.
- **Crossover Directive**: Extract the strongest mechanism from `opt_piecewise_linear_clz_np10` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).

---

## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)
### Mechanism 1: 2.3 A tested 42-Toffoli multiplier
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: **Derivation for this dossier.** A polynomial basis makes the interface immediate. In a normal basis squaring is a rotation. In either basis, Frobenius, constant multiplication, and invertible basis changes are linear and can use CNOTs. An invertible linear change alone preserves tensor rank. Change the factorization of the product tensor. * The suggested tower $\mathbb F_2\to\mathbb F_4\to\mathbb F_{16}\to\mathbb F_
- **Tags**: `2_3_a_tested_42_toffoli_multiplier`

### Mechanism 2: 2.4 A tested 98-Toffoli position phase with measurement cleanup
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: Use a different tower for inversion. In the benchmark polynomial basis choose $$ h=\mathtt{3a9},\quad h^3+h+1=0,\qquad v=\mathtt{046},\quad v^2+v+1=0,\qquad w=\mathtt{7b2},\quad w^2+w+v=0.
- **Tags**: `2_4_a_tested_98_toffoli_position_phase_w`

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
