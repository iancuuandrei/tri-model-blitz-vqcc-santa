<!-- # SPDX-License-Identifier: Apache-2.0 -->
# V9 forge · CPU qualification on FeMoCo76o113e

**The 70-relation one-body gate passed at eight bits on all three fixed two-body targets. It failed at seven bits on all three. No full-table pass was obtained.** The extra bit changes the loader and Givens cost. No score, circuit certification or GPU timing is inferred.

The saved NPZs and [receipt](receipt.json) include input and result provenance. Measurements used one CPU thread, an empty CUDA device list, no WSL and no uploads. Peak measured process working set was **447,008,768 bytes**. The official evaluator ran with a hard Windows working-set limit and a read-only mapping of the cached integrals. Working set includes resident mapped pages. It measures RSS, not commit size.

## Fixed two-body targets

All rows below come from the unmodified official evaluate_dfthc_vectors routine. Each trial decodes its own 76 integer one-body rows. The supplied two-body directions and weights stay fixed. The offset changes, so each trial rebuilds H1 prime and performs the verifier’s overlap assignment. k212 uses the corrected continuous directions. #100 and #60 use the physical seven-bit directions. Their respective e₂ values remain 12.759002, 19.996646 and 19.009134 mHa. This isolates one-body feasibility. An eight-bit trial does not establish a seven-bit loader result.

The 20 and 40 profiles use four and eight one-bit transitions. The 70 and 90 profiles use seven and nine two-bit transitions. Seventy therefore locks the last 40 columns, with five free two-bit residues per address. The sweep tries projection from the previous result and a fresh Hungarian start. Going from 40 to 70 here releases one earlier boundary. The nested LM schedule instead uses six one-bit boundaries and a final two-bit boundary at 40.

| Target | Bits | Relations | e₁ (mHa) | λ_eff | E_gap (Ha) | ‖Δoffset‖ | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| 100 | 7 | [0](one_100_7_0.npz) | 17.330112813955 | 46.949960021421 | 3.915610938730 | 0.050588 | pass |
| 100 | 7 | [20](one_100_7_20.npz) | 20.184802160393 | 46.949997423041 | 3.915610358508 | 0.048154 | miss |
| 100 | 7 | [40](one_100_7_40.npz) | 25.613343169512 | 46.949981013391 | 3.915517296151 | 0.065812 | miss |
| 100 | 7 | [70](one_100_7_70.npz) | 36.209427930442 | 46.949980526261 | 3.915529326830 | 0.067153 | miss |
| 100 | 7 | [90](one_100_7_90.npz) | 45.391252764484 | 46.949976986351 | 3.915537894434 | 0.070737 | miss |
| 100 | 8 | [0](one_100_8_0.npz) | 6.165901227288 | 46.949999238368 | 3.915554125462 | 0.047374 | pass |
| 100 | 8 | [20](one_100_8_20.npz) | 7.440199572268 | 46.949991458823 | 3.915540304697 | 0.045349 | pass |
| 100 | 8 | [40](one_100_8_40.npz) | 10.116803661428 | 46.949930919416 | 3.915510928131 | 0.061882 | pass |
| 100 | 8 | [70](one_100_8_70.npz) | 14.282114047717 | 46.949973987103 | 3.915517255613 | 0.064455 | pass |
| 100 | 8 | [90](one_100_8_90.npz) | 17.556544240157 | 46.949990145983 | 3.915492367974 | 0.062334 | pass |
| k212 | 7 | [0](one_k212_7_0.npz) | 20.731370480083 | 46.949949058506 | 3.919592757593 | 0.079202 | miss |
| k212 | 7 | [20](one_k212_7_20.npz) | 23.918742502183 | 46.949927109094 | 3.919626780844 | 0.084287 | miss |
| k212 | 7 | [40](one_k212_7_40.npz) | 29.870917784314 | 46.949896943924 | 3.919536613332 | 0.082383 | miss |
| k212 | 7 | [70](one_k212_7_70.npz) | 43.246435251358 | 46.949996598278 | 3.919662016437 | 0.084103 | miss |
| k212 | 7 | [90](one_k212_7_90.npz) | 51.994402352295 | 46.949922587343 | 3.919533266471 | 0.078780 | miss |
| k212 | 8 | [0](one_k212_8_0.npz) | 7.755323632319 | 46.928283516050 | 3.916134161955 | 0.042828 | pass |
| k212 | 8 | [20](one_k212_8_20.npz) | 8.903186607049 | 46.928853772749 | 3.916226175930 | 0.043930 | pass |
| k212 | 8 | [40](one_k212_8_40.npz) | 11.619651105123 | 46.932505026725 | 3.916829517955 | 0.054239 | pass |
| k212 | 8 | [70](one_k212_8_70.npz) | 16.032760525552 | 46.948687862223 | 3.919421751620 | 0.075879 | pass |
| k212 | 8 | [90](one_k212_8_90.npz) | 20.652678563480 | 46.949576964063 | 3.919508765823 | 0.082023 | miss |
| 60 | 7 | [0](one_60_7_0.npz) | 15.136294678587 | 46.947857837761 | 3.917801351618 | 0.093714 | pass |
| 60 | 7 | [20](one_60_7_20.npz) | 18.039751669223 | 46.949998490922 | 3.918089965362 | 0.092911 | pass |
| 60 | 7 | [40](one_60_7_40.npz) | 24.934762790420 | 46.949812224488 | 3.918197281873 | 0.093391 | miss |
| 60 | 7 | [70](one_60_7_70.npz) | 36.766941826809 | 46.949999097611 | 3.918141745533 | 0.089757 | miss |
| 60 | 7 | [90](one_60_7_90.npz) | 46.432208873225 | 46.949255055043 | 3.917997120519 | 0.094156 | miss |
| 60 | 8 | [0](one_60_8_0.npz) | 6.880541454569 | 46.937468848248 | 3.916161490393 | 0.068532 | pass |
| 60 | 8 | [20](one_60_8_20.npz) | 8.112268125521 | 46.938392262961 | 3.916323416306 | 0.068251 | pass |
| 60 | 8 | [40](one_60_8_40.npz) | 10.497820373686 | 46.942901378436 | 3.917068450519 | 0.078601 | pass |
| 60 | 8 | [70](one_60_8_70.npz) | 15.023658088327 | 46.949898829350 | 3.918202515346 | 0.100886 | pass |
| 60 | 8 | [90](one_60_8_90.npz) | 19.284200334959 | 46.948961841542 | 3.918059310006 | 0.089936 | pass |

Gate means e₁ ≤ 19.5 mHa and λ_eff < 47.0. Offset search used λ_eff < 46.95 and E_gap > 3.914898 Ha. The receipt stores full floating-point outputs. This is a feasible-point search, with no lower bound for seven bits.

## Joint negative control

These six full physical word tables use the same tree and carrier as their one-body rows. The two-body rows were rounded under the same 70 constraints, retaining the old weights and the fitted one-body offsets. The unmodified evaluate_dfthc_angle_words function rescored every row. All six violate both error gates. Rounding moves X and therefore changes H1 prime. Wave 2 needs a global angle and weight refit, followed by new offsets and fresh one-body matching.

| Target | Bits | e₁ (mHa) | e₂ (mHa) | λ_eff | E_gap (Ha) |
|---|---:|---:|---:|---:|---:|
| [100](joint_100_7_70.npz) | 7 | 1499.624453 | 294.799695 | 65.00345950 | 7.45877900 |
| [100](joint_100_8_70.npz) | 8 | 712.594542 | 165.972844 | 54.91423651 | 5.34304059 |
| [k212](joint_k212_7_70.npz) | 7 | 2329.723229 | 488.028385 | 78.53731512 | 10.83482436 |
| [k212](joint_k212_8_70.npz) | 8 | 1147.246726 | 253.126032 | 59.71639689 | 6.31417830 |
| [60](joint_60_7_70.npz) | 7 | 1750.853627 | 363.346382 | 69.46957878 | 8.50881101 |
| [60](joint_60_8_70.npz) | 8 | 814.545421 | 194.389347 | 55.91355116 | 5.54115929 |

## Schur and tensor checks

For a group let P have rows vec(uᵢuᵢᵀ), X = wᵀP and gᵢ = wᵢ X. A tangent q splits into its projection onto the rows of P and an orthogonal remainder. An unrestricted local weight change exactly cancels the projected component. The remaining symmetric Gram derivative is gᵢ⊗q⊥ + q⊥⊗gᵢ. Orthogonality gives 2‖gᵢ‖²‖q⊥‖². The fast kernel uses PPᵀ = (uuᵀ)² elementwise and q·pⱼ = 2(uᵢ·uⱼ)(duᵢ·uⱼ). This identity is for the local eliminated diagonal at zero ridge. A positive projector ridge is a stabilized surrogate.

The independent test assembles the full BC weight normal, fixes the copy-rotation nulls with a pivoted triangular gauge and solves each cross column by Cholesky. Timings exclude tangent generation. Peak working sets are process high-water marks as of each measurement.

| Group | Full normal | Angles | Max relative error | Fast seconds | Full seconds | Fast peak bytes | Full peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic | 32² | 64 | 1.50318795e-15 | 0.00117370 | 0.00092860 | 76013568 | 76374016 |
| k212 | 6096² | 9525 | 1.71844846e-12 | 0.04979740 | 38.63092180 | 89976832 | 416100352 |

PyTorch and NumPy agreed to 3.4919e-13 maximum relative error on k212 group 0. The real normal consumed 297,289,728 bytes and had 1128 fixed null coordinates.

Both synthetic StageLM steps were accepted with 79 frozen angles unchanged. The largest relative errors were 4.182801e-11 for the JVP, 7.142271e-09 for the directional objective derivative and 9.826522e-15 for the adjoint check. The cost fell from 0.0538655636 to 0.00829566325. Whitened updates in 2 groups reduced the residual norm from 0.128807323 to 0.127941914. A 16-orbital staged refinement and an 11-orbital complete quantizer smoke test also passed. CUDA execution remains untested.

## Carrier and suffix checks

The seven-bit chain audit counted **1,314,280 target bits with zero violations**. The sign code is the XOR of the top two bits. Five carrier bits are fixed for every 16-address bank including the bank crossing address 76. Inverse rotations propagate signs from child to parent before any modular projection. Each candidate lives in its exact half-open carrier interval. The tests reject mutations to the carrier, bit zero and bit one. All 32 carrier patterns and B = 63, 79, 95, 127 were exercised on synthetic rows. Four rows were checked against all 1,024 residue choices each.

Reverse leaf removal preserves parent precedence and sibling order. Lane trials rank all 120 permutations and evaluate up to three legal alternatives per block with exact residue reoptimization. The nearest legal residue is globally optimal per row and lane for fixed order, chart and diagonal weights. Tree order, permutation selection and nonlinear chemistry search remain heuristic. The mixed profile uses depths 1,1,1,2,2,2,2,3 across eight boundaries, including a shallow entry into the stronger suffix. A free prefix can still have an unconstrained incoming transition. No circuit cost saving is asserted.

| Tree | 70 tested bits | Masked XOR errors | Carrier errors | Weighted cost before → after | Mixed cost before → after |
|---|---:|---:|---:|---:|---:|
| [T212](chain_T212_70.npz) | 85330 | 0 | 0 | 28.68371 → 27.51908 | 27.20644 → 26.81595 |
| [100](chain_100_70.npz) | 103110 | 0 | 0 | 13.38027 → 9.79039 | 9.37911 → 8.26474 |
| [60](chain_60_70.npz) | 128800 | 0 | 0 | 17.50949 → 14.71058 | 14.25115 → 12.03571 |

The weighted costs use squared word units. These structural tests include one-body initializer rows and are separate from the annealed one-body trials.

## Wave 2 handoff

Use v9_quantizer.refine for the two-body phase. Supply shifted M in isometric lower-triangle coordinates, with off-diagonal entries scaled by √2 on each pair index. Use a float64 torch tensor on the selected device. Pass NumPy u, w, ordered edges and one five-bit carrier row per two-body address. The default 20 → 40 → 70 progression locks the chosen suffix, applies matrix-free LM with per-row copy blocks and trust damping, snaps the free prefix and refits weights. Use v9_quantizer.quantize when hbase, native offsets, the gap constant and carriers for all addresses are available. For native offsets use H2_I minus the sum of lowercase weights over bases. Recheck the budget after a weight change. Offset bending accepts only feasible improvements and may fail to restore an infeasible start. Use the official evaluator for acceptance. The 500 MB CPU cap was measured for the listed verification runs only.

The native one-body kernel uses exact fixed-assignment row changes with single and sampled paired stride moves, collective lane moves and geometric cooling. The official overlap assignment is recomputed at block boundaries. The portable NumPy fallback is intended for small checks. Build the native loop for production. The source files were written independently using the problem equations and the allowed verifier and fixture formats. No external optimizer source was imported.

## Reproduction on Windows

Run in this directory with NumPy, SciPy and psutil. The tensor test also needs PyTorch. The recorded CPU tensor run used Python 3.12 and torch 2.8.0+cpu. The other tests used Python 3.13. Use an interpreter with the corresponding dependencies for each step. The expensive commands run serially.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:TEMP = $env:TMP = (Get-Location).Path
g++ -std=c++17 -O3 -march=native -ffp-contract=fast -shared -static -s moves.cpp -o moves.dll
python -B explicit.py
python -B torch_checks.py
python -B chains.py
python -B sweep.py '100,k212,60' '7,8' '0,20,40,70,90' 195
python -B official_replay.py '100,k212,60' '7,8' '0,20,40,70,90'
python -B joint.py
python -B verify_forge.py
```

The final command checks the saved receipts and arrays, runs small independent tests and regenerates this report. On Linux the optional native loop can be built with g++ -std=c++17 -O3 -fPIC -shared moves.cpp -o moves.so. The Windows working-set guard and verification scripts are platform-specific.
