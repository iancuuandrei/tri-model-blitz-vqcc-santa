# AlphaEvolve Gen-2 Mutation & Crossover Brief — `vqcc_invsqrt` / `island_opus`

- **Target Model / Island**: `Claude Opus 5.6` (`island_opus`)
- **Arena**: Google Quantum VQCC Inverse Square Root (`quantum_compilation`)
- **Objective**: `C_fusion` (**minimize**)
- **MAP-Elites Archive Status**: 8/25 cells (32.0% coverage, QD-score=23.71)
- **Generated (UTC)**: `2026-12-25T09:18:38.701815+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- **Candidate**: `opt_piecewise_linear_clz_np10` (id=`6e937b83b1c07cb3500f`, gen=0)
- **Verified Fitness**: `559,042.7800` (`fiat_shamir_sim`)
- **Artifact Path**: `D:\tri-model-blitz\04-google-quantum-vqcc\results\circuits\opt_piecewise_linear_clz_np10.json`
- **SHA-256 Receipt**: `89a178992819b648...`
- **Strategy Tags**: `clz_barrel_shifter`, `piecewise_linear_qrom`, `offset_binary_kickback`
- **Summary**: Opus 5.6 Qualtran verified circuit `opt_piecewise_linear_clz_np10` (n_p=10): Q_peak=124, N_Toffoli=4156, C_fusion=559,042.8.

### Diagnosed Bottlenecks
- Current verified C_fusion = `559,042.78` (lower is better; Google Ref = `2,076,774`).
- Spacetime breakdown: `Q_peak=124`, `N_Toffoli=4156`, `N_rot=51` -> reducing either `Q_peak` by 10% or `N_Toffoli` by 10% cuts C_fusion directly.
- Error budget utilization: `max_err / tol = 0.4619` (headroom available if < 0.85; tight margin if > 0.90).

> **Global Arena Champion to Beat**: `invsqrt_feedback_np10` by **GPT 6.3 Astra** (`172,413.3200`)

---

## 2. Rival Island Migrant Champion (Cross-Pollination)
- **Migrant Source**: `v3_pebble_uncompute_np10` from **GPT 6.3 Astra** (`island_astra`, gen=0)
- **Verified Fitness**: `362,630.4300` | **Descriptors**: `{'qubit_bin': 158, 'toffoli_bin': 2064}`
- **Migrant Strategy Tags**: `reversible_pebbling`, `selectswap_qrom`
- **Architectural Idea**: Astra-xhigh verified circuit `v3_pebble_uncompute` (n_p=10): Q_peak=158, N_Toffoli=2064, C_fusion=362,630.4.
- **Crossover Directive**: Extract the strongest mechanism from `v3_pebble_uncompute_np10` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).

---

## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)
### Mechanism 1: 2.2 Solver schedules and invariants
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: Let $S(z)=\sum_{i=0}^{69}s_i z^i$, $\sigma=\prod_{j:e_j\ne0}(1-X_jz)$ and $\Omega=\sigma S\bmod z^{70}$. For a correct nonzero syndrome $\deg\Omega<\deg\sigma\le35$. Since $S=\sum_j e_jX_j/(1-X_jz)\bmod z^{70}$, evaluation at a simple locator root gives $$ e_j=-\Omega(X_j^{-1})/\sigma'(X_j^{-1})=\Omega(X_j^{-1})/\sigma'(X_j^{-1}) $$ in characteristic two. Common nonzero scaling of $\sigma,\Omega$ cancels. Set the zer
- **Tags**: `2_2_solver_schedules_and_invariants`

### Mechanism 2: 2.3 A tested 42-Toffoli multiplier
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: **Derivation for this dossier.** A polynomial basis makes the interface immediate. In a normal basis squaring is a rotation. In either basis, Frobenius, constant multiplication, and invertible basis changes are linear and can use CNOTs. An invertible linear change alone preserves tensor rank. Change the factorization of the product tensor. * The suggested tower $\mathbb F_2\to\mathbb F_4\to\mathbb F_{16}\to\mathbb F_
- **Tags**: `2_3_a_tested_42_toffoli_multiplier`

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
