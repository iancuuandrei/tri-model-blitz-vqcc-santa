<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN 108 · Strict XOR nonlinear loader experiments

**The projected 15-loader families cost 2,883 and 3,231 CCX per pass.** They miss the supplied 200M budgets by 490 and 491. The lowest tested structured follower costs 153 CCX. The unconstrained rank-30 experiments missed both target counts. These are CPU measurements of angle loaders. No new chemistry fit, chemistry certification, upload or leaderboard score is claimed.

## What was measured

Every circuit has 11 selection bits, five seven-bit words and at most 82 additional qubits. All are strict XOR on arbitrary target words. None relies on a reachable carrier value. File names in [results.json](results.json) map to `circuits/<name>.kmb`. Each case records both integer Toffoli-like totals, the denominator per direction, expected count, observed mean, hash, resource details and test outcomes.

| Measured projected family | 15/95/29 | 24/63/24 |
|---|---:|---:|
| Addresses | 1,501 | 1,588 |
| Twelve leaders | 199 each | 228 each |
| B10, B12, B14 | 165 each | 165 each |
| Per pass | 2,883 | 3,231 |
| Forward + reverse | 5,766 | 6,462 |
| Max loader qubits | 115 | 123 |
| Complete original 75-word rows unchanged | 496 / 1,473 | 657 / 1,473 |
| First 76 one-body rows unchanged | 76 / 76 | 76 / 76 |
| Nonloader Toffolis | 5,751 | 5,462 |
| Total qubits | 405 | 390 |
| Walk Toffolis | 11,517 | 11,924 |
| Resource factor before effective λ | 4,664,385 | 4,650,360 |
| Hypothetical cost at λ = 46.86 | 218,573,081.10 | 217,915,869.60 |
| Hypothetical cost at λ = 46.95 | 218,992,875.75 | 218,334,402.00 |
| Effective λ required for <200M at measured gates | <42.87810719 | <43.00742308 |

The complete tables are [family_1501.npy](family_1501.npy) and [family_1588.npy](family_1588.npy). Each comes from projecting actual #100 transitions onto a substantially smaller function space. The final partial bank is extended by repeating row 1472 through 1487, then cycling from row 0. No assertion is made that the resulting two-body directions are accurate. Preserving the one-body rows alone does not preserve the one-body error after the two-body contribution changes. For 1,501 rows the leaders use six low monomials and a 65-dimensional high span. For 1,588 they use eight and 74. Extra products restore every omitted coefficient needed on the first 76 rows. Neighbouring word values are propagated through all 15 loaders. The follower logic preserves the certified table's *transition* up to its projection, so its original full output can still change if the preceding loader changed.

### Exact gap calculation

Let P count one pass, T denote the nonloader cost, Q the qubit cost and λ the effective normalization. The verifier's price is λ Q (T + 2P) when the other gates pass. The largest integer P strictly below 200M equals ceil((200000000/(λ Q) − T)/2) − 1. The qubit figure includes the shared scratch maximum from the local SpinFreeData_V1. Here heuristic workspace dominates even with 82 loader scratch qubits. The different C settings reuse only the loader resource model.

| Shape | Supplied limit | Limit at 46.86 | Limit at 46.95 | Excess over supplied | Excess at 46.95 |
|---|---:|---:|---:|---:|---:|
| 15/95/29 | 2,393 | 2,393 | 2,383 | 490 | 500 |
| 24/63/24 | 2,740 | 2,740 | 2,730 | 491 | 501 |
| 24/63/22 | 2,849 | 2,849 | 2,838 | 382 | 393 |
| 24/63/20 | 2,975 | 2,975 | 2,965 | 256 | 266 |

At 12 leaders and three 165-CCX followers, the supplied budgets require the leaders to average at most 158.167 and 187.083 respectively. At 1,501 even fifteen copies of a 165-cost primitive would exceed the stated ceiling by 82. The smaller 18/63/23 and 24/47/17 shapes have no matched family run here. For 24/47/17 the supplied 3,405 is one below the 3,406 obtained at exactly 46.86. Both values are retained.

## Structured co-design

| Isolated transition | A=1501 | A=1588 | Exact original transition rows | One-body locked |
|---|---:|---:|---:|---|
| B10 rank 16, ten modes, K=65, explicit exceptions | **153** | **153** | 918 | yes |
| B10 rank 16, twelve modes, K=69 | 165 | 165 | 1,128 | yes |
| B10 rank 16, twelve modes, K=79 | 175 | 175 | 1,278 | yes |
| B10 rank 16, twelve modes, K=82 | 178 | 178 | 1,323 | yes |
| B10/B12/B14 ten modes, unrestricted bank data | 172 | 178 | 1,289 | no |
| B10 twelve modes, extended with all original rows intact | 202 | 213 | 1,473 | yes |
| B1 rank 30, ten modes, K=79, explicit exceptions | 254 | 254 | 891 | yes |
| B1 rank 30, twelve modes, K=79 | 259 | 259 | 962 | no |
| B1 rank 30, twelve modes, K=82 | 262 | 262 | 995 | no |

These are separate verified alternatives. They cannot be substituted into a certified chain without checking the resulting angles. The 153 version uses 57 high products, 8 low products, 8 one-body exceptions and 80 paired writes. The 254 version uses 71 high, 11 low, 22 exceptions and 150 writes. The comparison separates fidelity from gate cost. No global optimum is asserted.

**Alternating completion.** [codesign.py](codesign.py) extracts the mixed output basis. Its inactive pure-high combinations are included in the live bank span S. Given low coefficients h_i projected onto S by interpolation on the first K banks, solve for an alternating Ω with Σ_{i<j} Ω_ij h_i h_j equal to the required high bias modulo S. A nonsingular completion factors into symmetric pairs of vectors. Their inverse basis supplies the paired low controls. Diagonal terms belong to S since h_i²=h_i. Reject combinations with low-only spill outside the allowed monomials. This keeps all pure-high anchors exact while avoiding extra output products for the bias.

**Streaming version.** [window.py](window.py) steers early high products into a span of forthcoming demands. At eviction, a dual vector kills the longest possible prefix of future requests while selecting a disposable direction. CX operations install its kernel on surviving wires. Quadratic elimination repairs the measured bit. Final cleanup grows a basis of measurable XOR combinations and measures them in reverse. A stalled basis can require a paid bridge. For ten modes, 16 active bits and unrestricted bank coefficients in the tested projections, 76 initial high products plus 10 or 16 refills, 6 low products and 80 writes give 172 or 178. The denser twelve-mode extension exceeds the target. All tests are constructions for the actual recorded inputs, with no universal bound implied.

## Mixed cache and conditional cubic repair

[mixed_cubic.py](mixed_cubic.py) builds six low products, 44 bank products, 24 merged products and eight point helpers at low 13, 14 and 15. Outside those points a merged product (X + δ_a)(Y + δ_b) equals XY. The C++ steering kernel solves for an AND whose difference from the requested high form is in the existing span. On the exceptional columns, helper reads and deviations propagate through the exact truth table. A paired parent P = UV contributes to one output basis direction, and a child X(Y + P) to another. The remaining ANF coefficients are compiled by a streaming tail.

| A and provenance | r=30 | r=25 | r=24 | r=20 | r=16 |
|---|---:|---:|---:|---:|---:|
| 1,219 synthetic | 343.502634 | 306.502634 | 298.502634 | 268.502634 | 238.502634 |
| 1,473 #100 B1 and lane projections | 429.501252 | 378.502503 | 369.501538 | 326.502891 | 282.502392 |
| 1,501 synthetic | 435.502228 | 383.502332 | 372.501489 | 330.502717 | 285.501260 |
| 1,588 synthetic | 457.501786 | 404.499916 | 384.500492 | 346.501505 | 303.502135 |

Numbers are per pass averaged over both directions, rounded for display. Exact observed means are (executed[0] + executed[1]) / (2 × shots_each) in the JSON. One conditional CCZ was executed on the actual random branches. For example, the 1,588 rank-30 run produced 92,993,643 / 203,264. When the parent is released early, the child's HMR needs the quadratic XY and the cubic XUV. A single conditional CCZ repairs the latter after reversible preparation of the controls. Retaining the parent instead gave exactly 343, 435 and 457 on the three synthetic rank-30 inputs. Early release frees a live slot temporarily but saved no total gates here. Identical seeds can give identical conditional counts across inputs.

The mixed ranks after the point perturbations reached five and nine. The tail still paid for many individual low coefficients. The current prefix uses the points only in a subset of writes and then drops the merged cache. It does not solve a global nonlinear point system. This reconstruction therefore does not match the cited 199–205 result. On the actual unmodified #100 B10 it gave 252.501750. On the actual 1,501-row a1_4 checkpoint B0, B1 and B10 each gave 435.502228. That checkpoint is an experimental table, not a certified chemistry result.

## Depth-three DAG

[dag82.py](dag82.py) tries triangular low-coordinate orders and scores the residual support after speculative chains of three ANDs. A dense change of output basis allows scratch nodes to feed multiple word bits via CX. Each node after the first reads earlier nodes, and cleanup reverses the chain by HMR and conditional Z/CZ. The nonlinear section is a set of bounded chains sharing the bank basis. This is a restricted synthesizer, not a search over all possible 82-node DAGs.

| A | r=30 | r=24 | r=20 | r=15 |
|---|---:|---:|---:|---:|
| 1,219 | 306 / 305 | 260 / 260 | 230 / 230 | 193 / 193 |
| 1,501 | 396 / 396 | 328 / 329 | 290 / 291 | 240 / 240 |
| 1,588 | 417 / 413 | 346 / 346 | 302 / 302 | 248 / 247 |

Entries give DAG / matched local bilinear 4|7. The local baseline is deliberately simple. It is not the independent #103 optimized 3|8 compiler. The unstructured rank-30 DAG missed 225 by 81 and 260 by 157. Its 30 nonlinear intermediates had ranks 2, 5 and 8 after removing pure-low and high effects, but each still committed just two independent low coefficients. The 195 remaining writes plus those 30 ANDs already reach 225 before the cache. The 1,588 example also paid 110 refills. This is evidence against this triangular fit, not a hardness lower bound. On unmodified #100 B10 the local bilinear and DAG costs were 200 and 206. The earlier #100 release remains stronger on that table.

## Verification and replay

[Native harness](native.py) uses the supplied Python 3.13 Kickmix extension. Each binary is round-tripped through the native KMB encoder, checked with the official register layout and state checker, and executed with counting enabled on all legal selectors × 64 shots in both directions. The independent Boolean proof uses 35 formal word variables, disallows them in nonlinear controls and proves the phase coefficient of every HMR bit vanishes. Mutation tests cover dropped gates, corrupted expected data, public measurement, illegal rotations, phase, scratch, selection and word errors. The same seed sequence is reused for comparable runs. [Integrated replay](validate_family.py) additionally calls the unmodified official recover_words_from_circuits in sixteen four-shot chunks per family, verifying all 75 columns and the reverse traversal. Chunking keeps memory bounded. These runs do not reproduce the private grading salt.

The 134 measured cases (132 distinct KMB hashes) passed 25,578,240 loader-shot executions in both directions combined and rejected all 1,505 mutations. There were zero word, selector, scratch or phase failures and zero Z_POW gates. Peak Windows working set of an individual benchmark process was 97,849,344 bytes. The two highest concurrent driver peaks sum to at most 193,630,208 bytes. The serial compiler process tree peaked at an observed 46,264,320 bytes. The full official replays peaked at 71,454,720 bytes. Each numerical library and each C++ kernel was single-threaded, with at most two benchmark processes active. Verification totals and reference hashes are in [results.json](results.json). The raw grid, structured, window, protected and family JSONL logs are retained. The #100 B1 sweep keeps the first r independent sign-paired bits. Only r=30 is the unchanged B1 transition. Other #100 batches and a1_4 B0/B1/B10 are also tested intact. The synthetic rows use NumPy default_rng with seed 10 A + r and the same sign-pair convention. All implementation files were written here from the algebra and public circuit interface. The supplied research notes informed the construction. No external netlists, reference solver binaries or submission archives were used.

### Reproduce on this Windows host

Start in a fresh copy of the source files in this directory hierarchy with no existing JSONL logs. The benchmark drivers resume completed rows from those logs. Keep the four local reference paths in native.py and bench.py accessible. Run serially with Python 3.13, NumPy, psutil and the installed MinGW g++.

```powershell
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:TEMP=$PWD.Path
$env:TMP=$PWD.Path
python -B build.py
python -B bench.py
python -B codesign.py
python -B window.py
python -B protected.py
python -B family.py
python -B validate_family.py
python -B summarize.py
```


