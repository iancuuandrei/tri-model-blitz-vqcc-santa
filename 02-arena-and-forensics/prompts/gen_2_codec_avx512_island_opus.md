# AlphaEvolve Gen-2 Mutation & Crossover Brief — `codec_avx512` / `island_opus`

- **Target Model / Island**: `Claude Opus 5.6` (`island_opus`)
- **Arena**: Lean 4 Verified AVX-512 Lossless Codec (`systems_compression`)
- **Objective**: `pareto_score` (**maximize**)
- **MAP-Elites Archive Status**: 13/25 cells (52.0% coverage, QD-score=10.93)
- **Generated (UTC)**: `2026-12-25T09:18:39.659408+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- **Candidate**: `ZPK1_lean4_verified` (id=`476f9160ea9d4014ba0c`, gen=0)
- **Verified Fitness**: `2.4161` (`formal_lean4`)
- **Artifact Path**: `D:\tri-model-blitz\01-codec-lean4-avx512\lean\ZenPack\Audit.lean`
- **SHA-256 Receipt**: `b9b63ef679c863f6...`
- **Strategy Tags**: `lean4_zero_sorry`, `64lane_byte_rans`, `separated_fixed_stride_lz`, `avx512_vbmi`
- **Summary**: ZPK1 (ZenPack v1) Lean 4 verified (48 theorems, 32 golden + 2128 negative vectors, zero_sorry=True). 64-lane byte-renormalized rANS + separated fixed-stride LZ77 streams; 12 ZMM resident LUTs.

### Diagnosed Bottlenecks
- Current Pareto score = `2.416` (`ratio=2.4161`, `decode_MB/s=0.0`, stage=`formal_lean4`).
- Zen 5 target frontier to beat: `misa77 L3` (`2.35x @ 5,257 MB/s`), `misa77 L13` (`4.04x @ 1,582 MB/s`), `zstd L3` (`3.20x @ 594 MB/s`).

> **Global Arena Champion to Beat**: `NeonZ5_lean4_verified` by **Gemini Neon** (`4.4145`)

---

## 2. Rival Island Migrant Champion (Cross-Pollination)
- **Migrant Source**: `NeonZ5_lean4_verified` from **Gemini Neon** (`island_neon`, gen=0)
- **Verified Fitness**: `4.4145` | **Descriptors**: `{'decode_mbps': 0.0, 'ratio': 4.4145}`
- **Migrant Strategy Tags**: `lean4_zero_sorry`, `32lane_dual_zmm_rans`, `4column_soa_lz`, `vpermb_periodic_rle`
- **Architectural Idea**: NeonZ5 (Z5PK v1) Lean 4 verified (112 theorems, 12 golden + 0 negative vectors, zero_sorry=True). 32-way Dual-ZMM AVX-512 rANS + 4-column SOA LZ + VPERMB periodic RLE with zero-sorry proofs.
- **Crossover Directive**: Extract the strongest mechanism from `NeonZ5_lean4_verified` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).

---

## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)
### Mechanism 1: 2.2 Solver schedules and invariants
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: Let $S(z)=\sum_{i=0}^{69}s_i z^i$, $\sigma=\prod_{j:e_j\ne0}(1-X_jz)$ and $\Omega=\sigma S\bmod z^{70}$. For a correct nonzero syndrome $\deg\Omega<\deg\sigma\le35$. Since $S=\sum_j e_jX_j/(1-X_jz)\bmod z^{70}$, evaluation at a simple locator root gives $$ e_j=-\Omega(X_j^{-1})/\sigma'(X_j^{-1})=\Omega(X_j^{-1})/\sigma'(X_j^{-1}) $$ in characteristic two. Common nonzero scaling of $\sigma,\Omega$ cancels. Set the zer
- **Tags**: `2_2_solver_schedules_and_invariants`

### Mechanism 2: 3.2 A factor rotation that leaves the decoded physics fixed
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: **Derived proposal, with numerical unit tests.** Within one group $\rho$, form the $C\times B$ matrix $w$, the column $W$ and $V=[w\,|\,W+w\mathbf1]$. For any orthogonal $O\in\mathbb R^{C\times C}$ transform $(w,W)\mapsto(Ow,OW)$ with $u$ fixed. The $X$ list rotates by $O$. Therefore $$ \sum_c X'_c\otimes X'_c=\sum_c X_c\otimes X_c,\qquad \sum_c W'_c X'_c=\sum_c W_c X_c,\qquad \|W'\|^2=\|W\|^2 . $$
- **Tags**: `3_2_a_factor_rotation_that_leaves_the_de`

---

## 4. Strict Anti-Reward-Hacking & Read-Only Referee Contract
- **Official Referee**: `01-codec-lean4-avx512/bench/run_baselines.py (CPU-pinned Zen 5)`
- **Read-Only Isolation**: NEVER edit the referee harness, ground-truth test inputs, sealed holdout corpora, or rival islands' directories.
- **Zero-Trust Verification**: Only outputs that pass independent cryptographic SHA-256 verification and replay are admitted to `arena_state.db`.
- **Anti-Duplicate Novelty Gate**: Submissions are scored by `NoveltyFilter` (AST/structural cosine novelty); trivial parameter tweaks with novelty < `0.08` are flagged as duplicates.
- **Arena Rule**: No custom axioms, sorryAx, Lean.ofReduceBool, or Lean.trustCompiler.
- **Arena Rule**: Sealed holdout corpus is strictly read-only; no corpus-specific dictionary hardcoding.
- **Arena Rule**: Bit-exact SHA-256 roundtrip required on every file before timing counts.

## 5. Deliverable Checklist
1. Produce a clean diff/artifact inside your island workspace with explicit `parent_ids` provenance.
2. Run the read-only verifier and save the JSON/CSV receipt.
3. Re-run `python arena_cli.py sync-all` to register Gen-2 into the MAP-Elites archive, recompute Bradley-Terry Elo, and refresh `dashboard/arena_dashboard.html`.
