# Astra Chem 72 | FeMoCo transition co-training

**The chemistry passed. The 220M objective remains open.** Use [submission_lowccx_b63.npz](submission_lowccx_b63.npz) for the next compiler run, with its [linear fan maps](submission_lowccx_b63.fans.json), [exact constraints](submission_lowccx_b63.constraints.json), [official evaluator receipt](submission_lowccx_b63.official.json), [per-loader audit](submission_lowccx_b63.audit.json) and [schedule proxy](submission_lowccx_b63.schedule71.json). SHA-256 `505202ad0c207f62ec12221b5bda6e88a410fa024ade7989cb9551697b4cd82b`.

The best dual-layout table saves **260 CCX per pass (4.71%)** in the frozen #71 scheduling experiment. The estimated score goes from 309.773M to **300.274M**. That is a comparison within one compiler snapshot, not an official circuit score or a new overall record. No KMB was emitted. No circuit-level verification, salts or external submission were attempted.

## Full 76-orbital results

Every row below passed the unmodified official `evaluate_dfthc_angle_words` on all 1,840 addresses with the packaged FCIDUMP and fixed shifts. Both errors are strictly below 20 mHa, λ_eff≤46.935, Λ>49, E_gap>3.914898 and gap_in_domain is true. The decoded U arrays match the literal archives. See [releases.csv](releases.csv) for exact values, hashes, rank metrics and costs.

| Table | e₁ (mHa) | e₂ (mHa) | λ_eff | Raw / active rank | M8 mixed output sum | M10 mixed output sum |
|---|---:|---:|---:|---:|---:|---:|
| [B63 input](submission_b63.npz) | 19.890813 | 19.020459 | 46.929990 | 450 / 450 | 450 | 450 |
| [Rank426 input](submission_28_63_24_j5_rank426.npz) | 18.117687 | 19.797210 | 46.927631 | 432 / 426 | 448 | 449 |
| [Rank426 after local commutations and relock](submission_from426.npz) | 19.600015 | 19.883772 | 46.929766 | 432 / 426 | 444 | 447 |
| [28 affine checks](submission_pair28.npz) | 18.789747 | 19.893136 | 46.932136 | 428 / 422 | 422 | 431 |
| [28 checks plus global constraints](submission_rank419.npz) | 18.697222 | 19.980382 | 46.933398 | **428 / 419** | 422 | 431 |
| [32 bank-separable checks](submission_banks32.npz) | 19.600021 | 19.917105 | 46.931906 | 450 / 450 | **418** | 450 |
| [29 checks in both geometries](submission_lowccx_b63.npz) | 19.670140 | 19.994940 | 46.932844 | 426 / 421 | 421 | **421** |

The [independent CPU replay](replay/rebuild.json) regenerated the primary byte for byte from the B63 parent and packed official physics. The primary e₂ headroom is **0.00506018 mHa**. Preserve all weights, row labels, rotation order and dead cells. The 28-check backup provides 0.106864 mHa headroom. It saved 183 CCX/pass in the same scheduler. The 32-check table is the strongest M8 transition projection, but every saving disappears in the M10 layout. Its measured schedule costs 5,521 CCX/pass. The commuted and relocked rank426 branch costs 5,494. The global rank419 schedule ties the 28-check parent at 5,337. The rank419 table attains the lowest global active rank. Its extra three checks cross too many batches to reduce the adjacent transition dimensions. The full comparison includes 53 archived numerical trial states with 12 passes, including a parent replay and a permutation-only control. Rejected states and gate metrics are retained in [real_curve.csv](real_curve.csv). These are correlated search states from two related inputs.

### What the rank numbers mean

A 5-angle batch has 35 physical bits. The cosine gauge duplicates bit 5 in bit 6, leaving 30 payload bits. Active rank is the dimension after quotienting by the constant and eleven address bits. No duplicate address is dropped. For the sequential 753092 contract, each XOR loader can exchange the reachable endpoints by writing D_k = B_k XOR B_{k−1}, with B_{−1}=0. We use exactly these transitions. No additional dependence on an arbitrary incoming word or advantage from extra word controls is assumed.

**The 183 ceiling in #59 does not carry over.** The current shape has A=76+28×63=1,840=230×8, so the M8 mixed tensor after row and column centering has dimensions 229×7×30. Its high-mode ceiling is 210. The earlier 1,473-address table had 184 complete banks and one singleton, hence 183. The M10 geometry in #71 has 184×10 cells and high-mode ceiling 183. On these seven tables the high-mode M10 transitions remain full at 183. M8 high ranks attain seven times the mixed output dimension on each batch.

| Exact statistic at J=5 | B63 | Rank426 | Dual-layout 29 |
|---|---:|---:|---:|
| Sum of batch-local active ranks | 450 | 426 | 450 |
| Sum of incremental ranks given preceding word and affine address | 450 | 426 | 421 |
| Sum of affine-quotient XOR transition ranks | 450 | 448 | 421 |
| M8 high-mode rank sum on the raw batches | 3,150 | 2,982 | 3,150 |
| M8 high-mode rank sum on transitions | 3,150 | 3,136 | 2,947 |
| M8 minimum transition high-mode rank | 210 | 203 | 161 |
| Distance to separability, raw bits | 283,059 | 283,896 | 283,729 |
| Distance to separability, XOR transitions | 285,251 | 284,984 | 285,260 |
| Individually separable raw or transition planes | 0 | 0 | 0 |

All distances are minimum Hamming flips summed across 450 physical payload planes, each with 1,840 positions. For each plane enumerate the 128 low masks after pinning L₀=0. In each bank choose the high bit giving fewer discrepancies, then minimize over masks. This is exact for each plane independently. The improvement is in combinations of planes. Counting individually separable bits misses it.

For a fixed table, **H(B_k | B_{k−1},a)=0** at every k because the full address already determines B_k. A low empirical entropy without a full address can also reflect unique previous words. The audit therefore reports both entropies and the predictive linear dimension rank([1,a,B_{k−1},B_k])−rank([1,a,B_{k−1}]). That dimension counts additional Boolean columns for a linear predictor and is not by itself a circuit cost.

### What the compiler can use

All 29 constraints on the primary are affine parities of adjacent XORs. The masks lie in the dimension-five intersection of the M8 and M10 additive spaces with the linear address space. The exact bases and rank proof are in [V5_APEX.md](V5_APEX.md). The [fan file](submission_lowccx_b63.fans.json) gives retained output indices, fanout masks and pure-high and pure-low corrections. It reconstructs every selected word on all 55,200 forward/reverse address transitions per geometry. In particular, keep the canonical gauge and do not permute lanes independently between successive batches.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retained in M8 and M10 | 30 | 30 | 30 | 30 | 28 | 30 | 24 | 30 | 26 | 30 | 26 | 30 | 24 | 30 | 23 |
| M8 high rank | 210 | 210 | 210 | 210 | 196 | 210 | 168 | 210 | 182 | 210 | 182 | 210 | 168 | 210 | 161 |
| M10 scheduler writes | 126 | 126 | 126 | 126 | 117 | 126 | 100 | 126 | 109 | 126 | 109 | 126 | 100 | 126 | 96 |
| M10 proxy CCX | 368 | 369 | 368 | 368 | 350 | 369 | 313 | 368 | 331 | 369 | 331 | 368 | 313 | 369 | 306 |

### Cost accounting and the threshold

The official SpinFreeData_V1 model for (28,63,24), N=76, chi=10, beta=7 and J=5 gives Q=390 and T_without_loaders=410+3,525+1,950=5,885. Conditional score in millions is λ_eff × 390 × (5,885 + 2C) / 10⁶, where C is per pass. The primary would need **C≤3,067 for <220M** and **C≤2,384 for <195M**. At 2,800 and 3,200 the conditional scores are 210.219M and 224.862M respectively.

* **M10 scheduler.** [proxy71.py](proxy71.py) replays the pinned CPU schedule in [ref71](ref71), including all mixed products, pure corrections and high-column measurement witnesses. It charges every high computation, paired write, five low products, and an explicit 21-CCX address conversion per loader. The core is 5,205 on B63, 5,194 on rank426, 5,022 on the paired 28, and 4,945 on the primary. Including 315 for the selectors gives 5,520, 5,509, 5,337 and 5,260. The conversion computes a tail flag with three ANDs, clears one nonlinear bit, applies a controlled shear and six controlled swaps. Undoing the permutation and measuring the flag with phase correction costs ten more. We checked the bijection and its inverse on all 1,840 valid addresses. The comparator uses this same selector and snapshot everywhere. Later #71 tuning, another selector or other word controls may change those prices.
* **M8 span proxy.** [audit.py](audit.py) removes dependent mixed columns, factors each remaining high×low matrix over GF(2), pairs rank-one terms and explicitly reconstructs the table including the two pure corrections from every AND. The reported count sums paired writes and dimensions of required high and low functions modulo affine inputs. It assumes ideal synthesis of those pure spans. It decreases from 5,175 to 4,938 on the primary and 4,932 on banks32. Caching all M8 pure monomials would require 273 wires in this implementation. The span count is neither a physical 128-wire construction nor a lower bound for all compilers.
* **Constructive fallback.** M32 monomial caching uses 125 wires. The pure basis on 58 high labels uses 51 nonlinear monomials, and the 32 low labels use 26. The padded tail receives an additive completion. The exact ANF accounting proxy drops from 8,355 to 7,891. No optimizer should use this fallback as a performance forecast for #71.
* **Restricted obstruction.** For a pure-high/pure-low paired-write architecture without free nonlinear word controls, each mixed write provides at most two high factors. If the high-mode rank is r, at least ceil(r/2) writes are required. The high factors must span the mixed high columns modulo the nine free high affine functions. Four nonlinear low directions are needed in these full-low-mode cases. Summing these actual dimensions in [mixed_details.json](mixed_details.json) gives 4,785 on B63, 4,481 on the primary and 4,451 on banks32, even with no eviction. These are restrictions of this architecture. A compiler that mixes other computed signals or uses incoming word functions can fall outside this argument.

## Search and reproducibility

The C++ trellis solves signed-grid XOR syndromes over pairs of five-word batches. Curvature prices and an assignment problem choose the order inside each 63-row group, with W moved in the same permutation. Group updates hold the syndrome fixed. For an edit of one projected row by d, the change in Y is c dᵀ. With a=Yᵀc the change in its Gram is a dᵀ+d aᵀ+||c||² d dᵀ. We update the competing proposals after every selected edit and compare the predicted sum with a freshly computed FP64 residual. The one-body refit uses fresh eigenvectors, Hungarian matching, a new angle assignment, gap retraction and a null-space weight adjustment. The score is admitted only after the official evaluator reads the emitted array data.

The dual-layout 29 experiment started at e₂=23.363703 mHa and e₁=75.757352 mHa after projection. After 67 sweeps and 12,036 accepted grouped moves, the κ=.057 refit yielded e₂=20.114425. Weight refinement preserving the one-body matrix reached 19.994940. A subsequent re-lock also passed at e₂=19.984954 and λ_eff=46.934198, with the same M8 span cost. It remains in the numerical ledger without a separate M10 schedule. On rank426, exact commuting lane permutations raised the number of affine transition checks from two to five without changing the Hamiltonian. One more separable transition check survived the physical relock. Two forced **rank-360** experiments failed, at e₂=37.435403 and 37.389135 mHa, and neither improved the parent M8 proxy. This does not prove that rank 360 is infeasible.

The [reproduction guide](RUN.md) lists the commands and provenance. [V5_APEX.md](V5_APEX.md) contains the loss, host integration and limitations. The [reduced curves](m24/curve.csv) and [full-size ledger](real_curve.csv) retain failures. All official chemistry evaluations used the original checker with no patching. The CPU bootstrap pins one core per numerical process and sets BLAS, OpenMP and related numerical thread pools to one. At most two workers were scheduled together. Windows created additional runtime threads, so the OS thread count sometimes exceeded two. No computational pool was assigned additional cores. The hard Windows working-set limit kept observed peak official RSS at or below 416,006,144 bytes. No GPU runtime was imported or used. No file was written to another island.