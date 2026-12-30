<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9 #115 · Width and three-point steering

**KILL for a chemistry-qualified score under 200M.** The lowest cost on the original tables with passing chemistry receipts was **259,558,845.674** at 1,219 addresses, J=5. The 1,588-address table failed its two-body gate. Bank reuse by itself did not reach 200M. Even the cheapest full-width shared pass cost 242,327,124.395 with the original normalization.

**GO for the restricted compiler experiment.** On both 68-bank synthetic tables the solver reached 199 CCX on all 15 J=5 transitions at 20 bits, and 196 on all 19 J=4 transitions. The longer J=4 pass costs more. A separate 16-bit, 68-bank J=5 fixture reached 174 CCX throughout. Its 1,588-address price of 195,627,141.988 assumes the original normalization. Neither the reduced words nor their aliases have a chemistry certificate. The independent [#114 feasibility study](../chem_v9_114_sub200m_manifold_feasibility/REPORT.md) also reported no passing shared-bank seed. Its optimized dictionaries differ from our test maps.

## Original 75-word tables

Each row sums the cheapest verified candidate per transition in this run. The score model uses the exact input-specific normalization from the prior raw chemistry receipt. Full precision, the ordered circuit paths, canonical submission hashes, and per-circuit KMB hashes are in [results.json](results.json). No new chemistry evaluation or official salt run was performed. Prices for 1,588 are diagnostic. The chemistry gate would reject that input.

| A | J | Loaders | Scratch budget | 3+8 alone | 4+7 used | CCX/pass | Q | Fixed T | Total T | Max pass below 200M | Model cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1219 | 5 | 15 | 82 | 3893 | 10 | 3627 | 405 | 6422 | 13676 | 2057 | 259,558,845.674 |
| 1219 | 4 | 19 | 89 | 4382 | 0 | 4382 | 398 | 6422 | 15186 | 2150 | 283,235,826.464 |
| 1219 | 3 | 25 | 96 | 5353 | 25 | 5031 | 391 | 6422 | 16484 | 2246 | 302,037,649.578 |
| 1501 | 5 | 15 | 82 | 4957 | 0 | 4957 | 405 | 5751 | 15665 | 2383 | 297,845,503.585 |
| 1501 | 4 | 19 | 89 | 5081 | 0 | 5081 | 398 | 5751 | 15913 | 2476 | 297,331,389.616 |
| 1501 | 3 | 25 | 96 | 5536 | 25 | 5476 | 391 | 5751 | 16703 | 2572 | 306,603,327.783 |
| 1588 | 5 | 15 | 82 | 5886 | 0 | 5886 | 390 | 5462 | 17234 | 2729 | 315,618,626.195 |
| 1588 | 4 | 19 | 89 | 5488 | 0 | 5488 | 383 | 5462 | 16438 | 2829 | 295,637,607.881 |
| 1588 | 3 | 25 | 96 | 5689 | 0 | 5689 | 376 | 5462 | 16840 | 2932 | 297,332,143.391 |
| 1840 | 5 | 15 | 82 | 7110 | 0 | 7110 | 390 | 5885 | 20105 | 2521 | 367,974,213.491 |
| 1840 | 4 | 19 | 89 | 7449 | 0 | 7449 | 383 | 5885 | 20783 | 2621 | 373,555,996.946 |
| 1840 | 3 | 25 | 96 | 7609 | 0 | 7609 | 376 | 5885 | 21103 | 2724 | 372,375,196.254 |

J=4 wins by 514,113.969 on the 1,501 table under this search budget. It also wins on the rejected 1,588 table. J=5 wins at 1,219 and 1,840. These are costs of particular emitted programs. The search did not establish optimality or isolate J from cover choice. In particular, the pre-existing 1,219 receipt used 3,448 CCX/pass, below this bounded rebuild.

For N=76, chi=10 and beta=7, the unmodified SpinFreeData_V1 gives fixed T as outer + inner + Givens. Total T is fixed T + twice the one-way CCX sum. Q is outer persistent + inner persistent + 7J + max(outer temporary, inner temporary, largest loader Q − 11 − 7J). State preparation dominates temporary space in all rows. At J=4 the final next batch has three new words and a zero fourth word. The fourth XOR field still contains the previous fourth word, which must be erased. The A=1,840 last transition has mixed rank 24.

### Receipts and table identity

| A | R/B/C | e1 mHa | e2 mHa | λ_eff | Prior gate | Source table |
|---:|---|---:|---:|---:|---|---|
| 1219 | 9/127/45 | 19.99999999 | 19.999993924 | 46.862097009445804 | PASS | [submission.npz](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_dualsubspace_sub3250/hybrid/submission.npz) |
| 1501 | 15/95/29 | 19.941793994 | 19.900879075 | 46.946760070658414 | PASS | [15_95_29_compressed.npz](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v9_106_gpu_v9_locking_strike/exports/15_95_29_compressed.npz) |
| 1588 | 24/63/24 | 19.908398416 | 22.663114606 | 46.95825279715382 | FAIL | [b2joint_3.npz](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v9_106_gpu_v9_locking_strike/checks/b2joint_3.npz) |
| 1840 | 28/63/24 | 12.805339737 | 19.009134384 | 46.92979976805648 | PASS | [submission_28_63_24_tight.npz](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_v4apex_rtx5050_allgreen/submission_28_63_24_tight.npz) |

The numerical artifacts are read-only inherited inputs. The 1,219 input is the hybrid table with its original numerical ancestry. We imported no external circuit, steering plan or factors for circuit synthesis. The compiler calls the designated #103 library and codec. The public design note was read for mathematical context.

## Three-point experiment

The new solver uses a restricted family of merged products. It solves their low masks together with the point reads. It does not search arbitrary pairs of high factors or reproduce the full 44+24+8 / MinRank construction. The requested 235, 199 and 175 targets at 1,219 remain open.

| A | J | Active bits | Off-point writes | Point helpers | Projected bits at 6, 7, 15 | Tail | Extra banks | CCX | Q |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1219 | 4 | 20 | 108 | 6 | [9, 9, 9] | 17 | 0 | 212 | 126 |
| 1219 | 4 | 24 | 126 | 6 | [10, 10, 10] | 21 | 0 | 234 | 126 |
| 1219 | 5 | 20 | 108 | 0 | [2, 2, 2] | 27 | 0 | 216 | 127 |
| 1219 | 5 | 24 | 126 | 0 | [3, 3, 3] | 32 | 0 | 239 | 127 |
| 1219 | 5 | 30 | 162 | 0 | [4, 4, 4] | 39 | 0 | 282 | 127 |
| 1501 | 4 | 24 | 126 | 6 | [10, 10, 10] | 21 | 188 | 423 | 127 |
| 1501 | 5 | 30 | 162 | 3 | [9, 9, 9] | 32 | 230 | 504 | 126 |
| 1588 | 4 | 24 | 126 | 6 | [10, 10, 10] | 21 | 194 | 429 | 127 |
| 1588 | 5 | 30 | 162 | 3 | [9, 9, 9] | 32 | 236 | 510 | 126 |

The 1,219 probes project the inherited first batch to the requested width and rebuild the sign bit. The unshared 1,501 and 1,588 probes use the actual first transition. Their bank counts exceed the available high cache. An exact second decoder handles overflow after the first cache is measured, accounting for the large extra-bank cost. The 3+8 engine is cheaper there.

### Joint equations and physical implementation

1. Build the low monomial basis and 32 bank-label indicators with 11 and 26 CCX. Isolate exceptional banks above 63. For each of the 32 pair labels i, form the product of its two-bank indicator Z_i and the XOR of address bit q9 with selected special-point indicators. Off the three points, this decodes the right bank. At point p it swaps the two members precisely when x_ip is set. XOR with Z_i gives the other member. The high basis therefore undergoes a permutation, preserving products and making all subsequent pure-high corrections exact.
2. On the other 12 nonreference coordinates, solve a grouped paired-plane cover through the #103 L≤15 kernel. Random invertible changes of output basis mix the fan-outs between groups. All three special systems share this cover. The solver ranks candidate covers by the cost including the residual point writes.
3. For each bank h and projected bit b, the linear equation is
   `sum_i s_ib (F_ih a_ic + G_ih b_ic) + c_bc + x_pair,p ΔD_hpb = D_hpb + D_h0b` over GF(2). Here c indexes a disjoint bank class, ΔD is the XOR between pair partners, and a,b are the two added point reads. Both partners share a swap variable. Each class contributes a constant per output, absorbing every binary cross product of its two read coefficients. The C++20 solver eliminates the rows jointly, rolls back a partially inconsistent output, and keeps the widest feasible prefix in the tested ordering. It accounts for pair coupling, so the bank equations are not independent.
4. Materialize class masks as point-controlled bank functions. Replay the exact products, subtract class constants, and cover each pair of outstanding outputs with three writes. A pure-high and pure-low CX layer closes the residual. Reverse HMR with conditional Z, CZ and NEG repairs cleans every cache product. All bits, padding, selections, phase and workspace are checked on emitted bytes.

The default uses 24 steerable products. The additional J=5 rank-limited tests allow all 32. For K=68 and 20 bits, 108 off-point pairs, four classes per point and 32 swaps give 4 × (216 + 14) + 32 = 952 variables for 68 × 14 = 952 equations per point. After retries, all three points close 14 bits. The remaining six cost nine writes. Total CCX is 73 cache + 108 off-point + 9 helpers + 9 tail = 199.

### Matched first-transition ablations

The control disables all low shifts and reruns the same search settings. Both arms are emitted and verified. Disabling steering can change how many class assignments are tried before stopping.

| A | J | Bits | K | Disabled | Enabled |
|---:|---:|---:|---:|---:|---:|
| 1219 | 4 | 20 | full | 213 | 212 |
| 1219 | 4 | 24 | full | 234 | 234 |
| 1219 | 5 | 30 | full | 284 | 282 |
| 1501 | 5 | 20 | 68 | 201 | 199 |
| 1501 | 5 | 30 | 68 | 259 | 259 |
| 1588 | 4 | 20 | 68 | 198 | 196 |
| 1588 | 5 | 16 | 68 | 175 | 174 |
| 1588 | 5 | 20 | 68 | 201 | 199 |

## Shared-bank passes

The fixture preserves the first K complete banks. For h ≥ K, set i = h mod 32. Select 64+i when i < K−64, otherwise h mod 64. Every physical address is still present, including the last partial bank. Each transition checks that its K master banks are distinct. The projection to r bits retains the first r of 6J data bits per batch and sign-extends bit 5. At full width the 1,501 and 1,588 base words already satisfy the sign condition. Lower ranks deliberately zero data bits, so these rows describe compiler capacity only. The 20-bit projections differ between J=4 and J=5.

| A | J | Bits | K | CCX/loader | CCX/pass | Q | Total T | Frozen-λ cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1501 | 5 | 30 | 68 | 259 | 3885 | 405 | 13521 | 257,080,692.881 |
| 1501 | 5 | 30 | 72 | 274 | 4110 | 405 | 13971 | 265,636,739.904 |
| 1501 | 5 | 30 | 74 | 276 | 4140 | 405 | 14031 | 266,777,546.173 |
| 1501 | 5 | 20 | 68 | 199 | 2985 | 405 | 11721 | 222,856,504.789 |
| 1501 | 5 | 16 | 68 | 174 | 2610 | 405 | 10971 | 208,596,426.418 |
| 1501 | 4 | 24 | 68 | 216–217 | 4105 | 398 | 13961 | 260,858,639.504 |
| 1501 | 4 | 24 | 72 | 224 | 4256 | 398 | 14263 | 266,501,452.277 |
| 1501 | 4 | 24 | 74 | 229 | 4351 | 398 | 14453 | 270,051,566.274 |
| 1501 | 4 | 20 | 68 | 196 | 3724 | 398 | 13199 | 246,620,813.897 |
| 1588 | 5 | 30 | 68 | 259 | 3885 | 390 | 13232 | 242,327,124.395 |
| 1588 | 5 | 30 | 72 | 274 | 4110 | 390 | 13682 | 250,568,297.761 |
| 1588 | 5 | 30 | 74 | 276 | 4140 | 390 | 13742 | 251,667,120.876 |
| 1588 | 5 | 20 | 68 | 199 | 2985 | 390 | 11432 | 209,362,430.931 |
| 1588 | 5 | 16 | 68 | 174 | 2610 | 390 | 10682 | 195,627,141.988 |
| 1588 | 4 | 24 | 68 | 216 | 4104 | 383 | 13670 | 245,855,097.927 |
| 1588 | 4 | 24 | 72 | 224 | 4256 | 383 | 13974 | 251,322,541.217 |
| 1588 | 4 | 24 | 74 | 229 | 4351 | 383 | 14164 | 254,739,693.273 |
| 1588 | 4 | 20 | 68 | 196 | 3724 | 383 | 12910 | 232,186,489.703 |

## Validation and reproduction

- 655 retained KMBs, 126,339,200 native shots in total, 64 per address per direction, chunk size 12 with a final chunk of four. 5,315 symbolic negative tests rejected. Zero observed errors, zero Z_POW, maximum Q=128. Counts come from unconditional CCX opcodes checked against native circuit statistics. The first five 1,501 J=4 runs also used simulator operation counting.
- Exhaustive symbolic forward and reverse checks cover every address and independent HMR outcomes. The separate sensitivity audit propagates the identity basis of the incoming word bits and checks that no nonlinear control, phase operand or measurement depends on them. Its final word matrix is the identity on all 655 circuits. Official register layout checks and canonical submission hashes use the unmodified circuits module.
- Two preliminary J=3, A=1,501 combo candidates changed selection q5 or q7. The local adapter now rejects terminal masks containing public wires. Rebuilt loaders 9 and 14 each passed at 220 CCX. Failed candidates were discarded. The J-dependent high limit is 128 − 11 − 7J − 6, replacing the upstream constant of 76 in memory. Only the four complete families that fit this limit were swept.
- Windows peak working set per worker reached 191,315,968 bytes in retained synthesis runs, 68,255,744 in the independent audit, and 222,527,488 including calibration. This is per-process telemetry. CPU only, one C++ thread per job, at most two concurrent workers. No GPU, WSL, Kaggle or external uploads.
- [replay.py](replay.py) re-emits any recorded case by path and demands byte identity before fresh native verification. Use one process per invocation. [audit115.py](audit115.py) rechecks hashes, static counts, arbitrary-word sensitivity and pricing. It uses stored native shot receipts. [results.json](results.json) contains the detailed records and read-only input hashes.
- [cover.cpp](cover.cpp) supplies the alternative 3+8 paired-plane kernel for the larger search batches. [steer.cpp](steer.cpp), [mixed.py](mixed.py) and [emit115.py](emit115.py) implement the point solver and emitter. The dynamic runs use capped cut budgets and several cover configurations, recorded by case in the replay driver. [combo115.py](combo115.py) adapts the 4+7 combo pass without changing upstream files. [campaign.py](campaign.py), [extra115.py](extra115.py), [refine.py](refine.py) and [ablate.py](ablate.py) generate the probes, full synthetic passes, outlier retries and controls.

Run from this directory in Windows PowerShell with Python 3.13, NumPy, psutil, MinGW-w64 and the designated native dependencies.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TMP = (Get-Location).Path
$env:TEMP = $env:TMP
g++ -std=c++20 -O2 -march=native -static -shared cover.cpp -o cover.dll
g++ -std=c++20 -O2 -march=native -static -shared steer.cpp -o steer.dll
python -B replay.py additional/1588_J5_r20_K68/angle_k_6.kmb
python -B replay.py combo/1501_J3/angle_k_9.kmb
python -B audit115.py
python -B report115.py
```
