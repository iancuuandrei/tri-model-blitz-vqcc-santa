<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 156 · FeMoCo76o113e · Bank-dithered angle locking

**REVISE.** The compiler works. The proposed independence and the lowest prices cannot both be assumed. No new chemistry-qualified suffix or competition score resulted. The best B14-only test still gave **89.689 / 27.282 mHa** after 400 W iterations on 11/127/37. Both errors must be at most 20. The next experiment worth running is a paired independent/shared test on **12/111/35**. Even the cheaper shared P11 projection is **236.902M**, conditional on the original effective lambda and a better dense loader than the generic compiler here. Sub-235M remains unproven.

| Evidence | Outcome |
|---|---|
| CERTIFIED | None. No new complete passing submission. |
| VERIFIED | Three original base passes and ten failed refits on the unmodified raw evaluator. Exact diagonal-model calculations on six inputs. CPU syntax, grid, replay and atomic file tests. Native Kickmix tests on 49 individual loaders and one complete 15-loader smoke family. |
| PROJECTED | Scores combining sampled prices with dense reference prices and unchanged lambda. No A100 training, Colab runtime, or remote sync was exercised. |

## Why the cheap transition needs two endpoints

Addresses are zero based. Bank h is address shifted right by four, including the 76 H1 addresses. Bank 4 therefore spans the final 12 H1 rows and first four H2 rows. Partial terminal banks use only occupied addresses. A word has seven bits. The carrier is b6 XOR b5 = C[h,j], fixed across all 15 batches for each of five lanes. A signed interior tick t in [-32,31] maps to q = (64 C + t) mod 128. A reverse traversal selects the exact sign of each subtree before quantization. This preserves projectors under the carrier gauge. Blindly flipping b6 in a general chart would alter the vector.

The Neon #4 source plants planes in bit-major order. With r = 30 − m, the exponent in lane j is floor((r+4−j)/5). A lane obeys q mod 2^p = H[h,k]. The dither has **16** possible values on the first m14 lane.

| m | Planted planes | Lane exponents p | Tick spacings | Invariant rank including car5 when shared |
|---|---:|---|---|---:|
| 20 | 10 | 2,2,2,2,2 | 4,4,4,4,4 | 15 |
| 16 | 14 | 3,3,3,3,2 | 8,8,8,8,4 | 19 |
| 14 | 16 | 4,3,3,3,3 | 16,8,8,8,8 | 21 |

Neon #4's strike_b_rescue_audit.py lines 635–684 explicitly copies the clamped planes to the previous endpoint. The #136 detector starts from the nullspace of the XOR of both endpoint bit matrices. It retains bank-only parities independent modulo the constant and seven high address bits. Independent H makes those LSB columns bank-only on either endpoint but generally changes them across the transition. On the six real-table controls below, **only five** free invariant directions survived.

- **Independent** chooses each H separately. No transition constraints other than car5 apply for L15. The first planted endpoint follows a full leader, so that boundary is priced dense. P7, P9 and P11 contain six, eight and ten internal transitions.
- **Shared** chooses one compatible residue lift per bank and lane across the suffix. The last batch of each tier also carries the next tier's additional bits. This prices the first internal transition of each new tier correctly. The first planted batch still follows an unrestricted predecessor.
- **P7_L12** uses P7 with the final three m16 transitions restricted. Set the delta ANF coefficients at 9, 11 and 13 to zero. Equivalently require equal endpoint XORs on each quartet j,j+1,j+8,j+9 for j in {0,2,4}. B11 has enough planted bits to make each constraint feasible. The last newly frozen quartet member can enforce the common syndrome. The implementation searches the cheapest eligible single pivot. This is a feasible correction, with no global optimality claim for the coupled L12 problem.

## VERIFIED · Schur and Bennett calculations

The local job04c winners are seven-bit tables. The apparent 11/127 continuous inputs in #149 reproduce the winner U to 3.34e−16 and W exactly. No matching original pre-lock snapshots were identified locally. [relax.py](relax.py) generated new unconstrained real-valued U,W from each winner using 160 single-thread CPU steps, normalizing the rows and checking the packed two-body residual. The continuous errors below belong to these local relaxations. They are H2 fits and carry no independent H1 feasibility claim.

For group rows u and weights W, set K = (u uᵀ) elementwise squared and g²ᵢ = [W (Wᵀ K W) Wᵀ]ᵢᵢ. For the edge tangent vᵢ set zⱼ = 2 (uᵢ·uⱼ)(vᵢ·uⱼ). The local conditional coefficient is

    hᵢ = 2 g²ᵢ [2 (‖vᵢ‖² ‖uᵢ‖² + (uᵢ·vᵢ)²) − zᵀ K⁻¹ z].
    Bfixed = 10⁶ (π/64)² Σ hᵢ dᵢ² / 12,  dᵢ = 2^pᵢ.

This is the group-wise weight-eliminated Gauss–Newton diagonal used by schur_fast. Cholesky solves use zero ridge. Bfixed is exact for the stated independent uniform quantization-noise model and has units mHa². It has no H dependence. Choosing H from the data changes that noise model.

For every planted bank and lane, enumerate all residues, minimize hᵢ(tᵢ−xᵢ)² over legal ticks, sum across rows and take the minimum over H. For shared grids, minimize over all compatible lifts. Independent minima also passed a separate exhaustive search over all 64 signed ticks in every bank-lane. Only H2 enters the Schur metric. For direct chemistry trials, the H1 prefix uses #150's nonnegative one-body trace weights. The native worker solves H2 first and conditions H1 on the shared boundary bank.

The table reports **fixed independent / optimized independent / optimized shared**, each divided by B7. The optimized columns use the full-prefix Bennett contribution plus the actual optimal suffix sum, converted to mHa². They are hybrid estimates. [Interactive comparison](comparison.html) displays the hybrid ratios. [results.json](results.json) also records pure finite-data sums, zero-residue costs, fixed shared B, permutations and plane ranks. The exact seven-bit finite-data baseline is zero, so it cannot serve as a ratio denominator.

| Source | e2 mHa | B7 mHa² | P7 | P9 | P11 |
|---|---:|---:|---|---|---|
| 11/127/37 seven-bit | 15.962 | 43,803.5 | 3.440 / 1.839 / 2.746 | 4.716 / 2.092 / 3.485 | 8.848 / 3.507 / 7.142 |
| 11/127/37 relaxed | 14.742 | 43,906.9 | 3.437 / 1.832 / 2.735 | 4.713 / 2.082 / 3.469 | 8.846 / 3.500 / 7.136 |
| 11/127/35 seven-bit | 17.201 | 43,044.8 | 3.505 / 1.756 / 2.587 | 4.863 / 2.048 / 3.454 | 9.317 / 3.475 / 6.408 |
| 11/127/35 relaxed | 15.794 | 43,248.6 | 3.496 / 1.748 / 2.578 | 4.848 / 2.038 / 3.440 | 9.282 / 3.456 / 6.376 |
| 12/111/35 seven-bit | 19.311 | 61,127.5 | 2.546 / 1.406 / 1.939 | 3.443 / 1.703 / 2.517 | 6.448 / 2.498 / 4.730 |
| 12/111/35 relaxed | 17.401 | 61,514.6 | 2.534 / 1.399 / 1.926 | 3.427 / 1.694 / 2.497 | 6.425 / 2.480 / 4.691 |

P7 uses 4×20 and 3×16, P9 uses 5×20 and 4×16, P11 uses 4×20, 4×16 and 3×14 in suffix order. On relaxed 11/127/37 P7 the independent suffix cost drops from 162,736.57 to 41,393.91 mHa² versus H=0. The estimated hybrid total is 80,425.30 mHa². Continuous snapshots derived from quantized states retain strong grid bias. The model omits correlated relaxation, higher orders and H1 matching. Its scale must not be added directly to a final raw chemistry error.

### Ordering ablation

For 11/127 the measurements use #150's actual carrier-packed files and trace_e2 permutations. The 20-edge and 25-edge trace DP reproduce the same suffix costs here. For 12/111 no #150 file existed, so the 20-edge DP used the seven-bit Schur sums and preserved the original projectors. For each node the DP combines child tables by prefix cardinality, allowing zero nodes, then schedules the selected downward-closed set first. The exact prefix optimum does not imply a globally optimal assignment of all mixed widths.

| Relaxed P11 fixed B / B7 | Original order | #150 e2 order | Schur DP |
|---|---:|---:|---:|
| 11/127/35 | 7.663 | 9.282 | 6.821 |
| 11/127/37 | 7.698 | 8.846 | 6.932 |
| 12/111/35 | 7.434 | unavailable | 6.425 |

The fixed-W Hessian and the Schur diagonal after W relaxation rank the tail differently. The default queue implements #150's full trace with residual terms and a 20-edge prefix. The optional Schur objective is an ablation. [compare_order.json](compare_order.json) gives all layouts. Independent host checks of three edges matched #150's fixed-W per-row Hessians within 2.45e−15 and the raw gradient within 3.78e−16. See [tests156.json](tests156.json).

## VERIFIED · Direct refit and raw replay

Raw FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The unmodified raw_check.run checks parser, evaluator, fixed shifts, costs and input hashes. The local packed fit is independently compared with that evaluator. Original e1 / e2 were 17.828345 / 17.201343, 16.914995 / 15.961994 and 18.420135 / 19.310567 mHa for 35, 37 and 12/111/35 respectively.

Direct independent m20 suffixes used the packed 11/127 charts, a whitened L-BFGS W refit of up to 80 iterations, then up to 18 offset iterations with rematching. Stored H2_I includes the W sums. Each B14 extension restarted from that fit with up to 320 additional W iterations and 48 offset iterations.

| Snapped suffix | 11/127/37 e1 / e2 mHa | 11/127/35 e1 / e2 mHa |
|---|---:|---:|
| B14 | 90.655413 / 27.484198 | 100.329906 / 29.593144 |
| B13–14 | 176.018962 / 46.531508 | 147.079213 / 38.821091 |
| B12–14 | 208.093739 / 53.823663 | 183.757395 / 46.818853 |
| B10–14 | 321.891195 / 80.986952 | 295.676176 / 76.356910 |
| B14 extended | 89.688971 / 27.282397 | 99.646420 / 29.385407 |

No fit passed. Both extended W solves exhausted the iteration budget. These trials rule out this direct recipe on the tested inputs. They do not prove infeasibility of joint native training. The 37 base's 145.215 mHa² of e2 headroom is insufficient even before considering the much larger H1 miss. [Raw receipts](chem/) and [evaluation log](logs/official.log) are retained.

## VERIFIED · Native Kickmix prices

[Price ledger](price_table_planted_v156.json) and [emitter](emit.py) bind each receipt to the exact endpoints and serialized circuit. Counts below are one-way CCX on deterministic shared fixtures. Each of the 20 required loaders has zero CCZ_IF, zero Z_POW, zero word, phase, scratch or selection errors, 11 rejected symbolic mutations, and 64 native shots per address per direction. Maximum Q is 124. Total shots per direction are 1,769,472. Extra A=1406 covers 14/95/31.

| A | L15 m20 | L15 m16 | L15 m14 | L12 m16 |
|---:|---:|---:|---:|---:|
| 1219 | 200 | 170 | 153 | 144 |
| 1311 | 205 | 175 | 159 | 149 |
| 1406 extra | 211 | 181 | 165 | 157 |
| 1408 | 211 | 181 | 165 | 157 |
| 1473 | 217 | 185 | 171 | 162 |
| 1501 | 219 | 187 | 173 | 164 |

The original Neon #4 B13/14-derived fixture separately reproduced **170** at 1473, byte-identical KMB SHA-256 `3fafba7ae286435d32804d9a58b0e2edc2fed93bd0cae994414e794ac6204977`. Its deterministic random counterpart cost 171. These are endpoint-specific prices. Independent P11 controls from the relaxed tables at B5, B9 and B13 measured **221 / 195 / 181** at 1408 and **230 / 203 / 191** at 1473 for m20 / m16 / m14. All six had exactly five invariant high controls. These model-projected word tables have verified circuits. Their chemistry has no pass receipt.

Across 49 individual tests the verifier rejected 540 mutations, with at least 11 each, 4,473,728 address shots per direction, Q ≤ 128 and zero errors. [Full family](family_c6f2a53cbd2eced2.json) independently recovered the 75-column smoke table with unmodified recover_words_from_circuits in four 16-shot passes. B0 cost 317 CCX plus one conditional CCZ, B1–B8 cost 293 each, B9–B11 cost 217 each, B12–B14 cost 162 each. Expected 3,798.5, observed 3,798.5027526731164. The boundary B8 remained dense. The generic #136 implementation is slower on dense leaders than the separate #143/#148 specialized compiler used for projections. All planted proofs are endpoint-trajectory contracts.

## PROJECTED · Score accounting

Use Q=405 and the unmodified raw resource estimates. For pass cost P, score in millions is (T_nl + 2P) Q λ_eff / 10⁶. Hold the original lambda fixed, assume #148's 278/270 or #143's 273/262 for B0/dense transitions, and charge the first planted batch as dense. Use the measured shared fixture prices, including 171 for m14 at 1473. For independent layouts use the real-table single-transition controls. These assumptions can fail on a new trained table.

| Shape | P7 shared | P9 shared | P11 shared | P7 L12 shared | P11 independent |
|---|---:|---:|---:|---:|---:|
| 11/127/35 | 257.509M | 252.257M | 242.972M | 254.883M | 249.479M |
| 11/127/37 | 261.028M | 255.779M | 246.500M | 258.403M | 253.003M |
| 12/111/35 | 251.064M | 246.039M | 236.902M | 248.323M | 242.003M |

For 11/127/35, shared P11 costs 278 + 4×270 + 3×217 + 4×185 + 3×171 = 3,262 under these assumptions. The 243.73M bound is 3,281.93. For 12/111/35, shared P11 costs 3,173 versus a 3,352.35 bound. Neither projection establishes a valid chemistry solution. The 243.73M comparison point is the supplied target.

## Job 04dd and reproduction

[Queue script](job_04dd_v10_a100_planted_purehigh_sub235m.py) SHA-256 `37c255688e1b660f9587f87c90c98d7ba1a8ebca36559a8f3fa398bc0491ecf0` matches the copy in the sibling overnight queue. All job-specific code is inline. Like 04db, production requires the provisioned Colab v9 bundle with its original modules, CUDA kernels, packed target, trees and raw verifier assets. No dependency on this research directory is needed for production.

- Nine shapes in the requested order, three workers by default, 04db/e/c/d/b warm scans plus local checkpoints, strict FP32 PCG with TF32 disabled, FP64 residuals. The continuous budget is separate from the locking ladders.
- Each layout starts from the same corrected state. Default independent ladder uses P7, P9, P11 and P7_L12. Use `--contract shared` for the low-price trajectory or `--contract both` to run both ladders. `--packing schur` changes the DP objective. The P7_L12 variant adds the three final ANF restrictions.
- 500 stages, or 540 for 9/127/48. The first 62% end at 15,000 frozen angles. At each stage refresh the Schur weights and raw derivative. Choose the grid dither on first use, then minimize g δ + h δ² over feasible floor and ceil. Relax free angles and weights via v9 Lock.solve with beta 5e−7 and eight StageLM polish points. The gradient is refreshed between stages. H1 is solved after H2 with protected planted columns and joint weight/offset refinement. No multiplicative error improvements from other experiments are assumed.
- Atomic state snapshots every 25 stages and at the endpoints. Matching local state fingerprints may resume. Output folder `V10_job04dd_planted_purehigh_sub235m`. Hidden trials are excluded from sync. Raw chemistry, gauge, rank, modulo, L12 and vector checks gate the byte-identical winner copy. The export receipt is written last. File replacement and SHA checks were exercised on two local directories. Mounted Drive semantics and A100 convergence remain untested.
- [CPU smoke](smoke/result.json) passed py_compile and `--smoke --cpu`. It ran eight layout/contract combinations on real 11/127/37 data, checked mutations, replaced a state file, and replayed the original and the final planted table before and after local sync with **0.0 mHa** maximum drift. The original passed and the planted stress table failed. The smoke uses a fixed CPU gradient and no LM. A separate 500-stage discrete test exercised the actual schedule and changed 6,462 choices through the residual correction.

Run these in the delivered directory with the existing sibling Apache chemistry sources and official Windows Kickmix installation. [Source hashes](results.json) include the upstream engine, verifier, native library, inputs and queue reference. The raw cache and fitting helpers adapt #150, and the continuous solver adapts #149. [License](LICENSE) and [notices](NOTICE) are included.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:RSS143='214000000'
python -B raw.py
python -B relax.py 11_127_37 11_127_35 12_111_35
python -B measure.py 11_127_37 11_127_35
python -B raw156.py
python -B deep156.py
python -B variance.py
python -B compare_order.py
python -B assemble.py
python -B job_04dd_v10_a100_planted_purehigh_sub235m.py --smoke --cpu
python -B tests156.py
python -B emit.py
python -B controls.py
python -B extra1406.py
python -B real_prices.py
python -B emit.py smoke/local/smoke_grid.npz
python -B ledger156.py
~~~

For a new winner use `python -B emit.py <absolute-path-to-candidate.npz>`. It compiles each actual endpoint pair, saves KMB and proofs, and performs official whole-family word recovery. Existing per-loader receipts are reused after hash verification. To regenerate all circuits from scratch use a fresh copy without proof files. The ledger summarizes the delivered fixtures.

Peak Windows Python working set **214,011,904 bytes** versus 240,000,000 allowed. [Process high-water counters](logs/peak.jsonl) cover the workers, including the syntax-check and smoke processes. CPU only, one BLAS/OpenMP thread, no torch import during host tests, no external process access, no WSL and no uploads.


