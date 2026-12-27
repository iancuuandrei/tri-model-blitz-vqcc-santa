# AlphaEvolve Gen-2 Mutation & Crossover Brief — `codec_avx512` / `island_astra`

- **Target Model / Island**: `GPT 6.3 Astra` (`island_astra`)
- **Arena**: Lean 4 Verified AVX-512 Lossless Codec (`systems_compression`)
- **Objective**: `pareto_score` (**maximize**)
- **MAP-Elites Archive Status**: 13/25 cells (52.0% coverage, QD-score=10.93)
- **Generated (UTC)**: `2026-12-25T09:18:39.660600+00:00`

---

## 1. Your Island Parent Champion & Bottlenecks
- **Candidate**: `AS64_lean4_verified` (id=`749e0210027f26188bf7`, gen=0)
- **Verified Fitness**: `3.5207` (`formal_lean4`)
- **Artifact Path**: `D:\tri-model-blitz\01-codec-lean4-avx512\competitors\astra_lean\Audit.lean`
- **SHA-256 Receipt**: `7b20595a36c79ab0...`
- **Strategy Tags**: `lean4_zero_sorry`, `six_plane_soa_lz`, `zmm_64_control_bytes`, `overlapping_match_proof`
- **Summary**: AS64 (Six-Plane LZ) Lean 4 verified (25 theorems, 19 golden + 0 negative vectors, zero_sorry=True). Six-plane LZ block format with 64-byte ZMM control vectors and split hi/lo distance planes.

### Diagnosed Bottlenecks
- Current Pareto score = `3.521` (`ratio=3.5207`, `decode_MB/s=0.0`, stage=`formal_lean4`).
- Zen 5 target frontier to beat: `misa77 L3` (`2.35x @ 5,257 MB/s`), `misa77 L13` (`4.04x @ 1,582 MB/s`), `zstd L3` (`3.20x @ 594 MB/s`).

> **Global Arena Champion to Beat**: `NeonZ5_lean4_verified` by **Gemini Neon** (`4.4145`)

---

## 2. Rival Island Migrant Champion (Cross-Pollination)
- **Migrant Source**: `ZPK1_lean4_verified` from **Claude Opus 5.6** (`island_opus`, gen=0)
- **Verified Fitness**: `2.4161` | **Descriptors**: `{'decode_mbps': 0.0, 'ratio': 2.4161}`
- **Migrant Strategy Tags**: `lean4_zero_sorry`, `64lane_byte_rans`, `separated_fixed_stride_lz`, `avx512_vbmi`
- **Architectural Idea**: ZPK1 (ZenPack v1) Lean 4 verified (48 theorems, 32 golden + 2128 negative vectors, zero_sorry=True). 64-lane byte-renormalized rANS + separated fixed-stride LZ77 streams; 12 ZMM resident LUTs.
- **Crossover Directive**: Extract the strongest mechanism from `ZPK1_lean4_verified` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).

---

## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)
### Mechanism 1: 3.2 A factor rotation that leaves the decoded physics fixed
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: **Derived proposal, with numerical unit tests.** Within one group $\rho$, form the $C\times B$ matrix $w$, the column $W$ and $V=[w\,|\,W+w\mathbf1]$. For any orthogonal $O\in\mathbb R^{C\times C}$ transform $(w,W)\mapsto(Ow,OW)$ with $u$ fixed. The $X$ list rotates by $O$. Therefore $$ \sum_c X'_c\otimes X'_c=\sum_c X_c\otimes X_c,\qquad \sum_c W'_c X'_c=\sum_c W_c X_c,\qquad \|W'\|^2=\|W\|^2 . $$
- **Tags**: `3_2_a_factor_rotation_that_leaves_the_de`

### Mechanism 2: 3.3 Tensor contractions, quantization and loader compilation
- **Origin**: `cross_domain_scout` (`D:\tri-model-blitz\00-alphaevolve-arena\research\scout_astra_crossdomain.md`)
- **Hypothesis**: 1. **Avoid a dense rebuild per move.** Flatten the two orbital indices into one. Put $D_\ell=\operatorname{vec}(X_\ell)$, let $D$ contain these columns, and write $H=h^{(2)}+T(S_0)$ in the same index ordering. For symmetric $H$, $$ \|DD^\top-H\|_F^2=\|H\|_F^2-2\operatorname{Tr}(D^\top H D)+\|D^\top D\|_F^2,\qquad \nabla_D=4[D(D^\top D)-HD]. $$
- **Tags**: `3_3_tensor_contractions_quantization_and`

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
