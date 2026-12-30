# Reproducing Door B, Astra 102

## Check the archived measurements

From this directory in PowerShell 7 run

~~~powershell
pwsh -NoProfile -File .\verify102.ps1
~~~

This CPU-only check compares the exact file set and SHA-256 manifest, reparses the original FCIDUMP, repeats the official vector and angle-word evaluations, checks the optimization ledgers and validates D-CHEM-0041 against the local Draft 2020-12 discovery schema. The final manifest comparison checks that replay left the package unchanged. Do not redirect verification output into the indexed directory.

## Environment and inputs

The supplied Windows environment uses Python 3.13.7, NumPy 2.5.5, SciPy and PyTorch 2.11.0+cu128. The interpreter path is in env94.ps1. System Python provides jsonschema. The GPU engine compiles CUDA numerical kernels in memory using PyTorch's NVRTC library. No circuit binary, remote service, WSL or additional training data is required.

Leave the official package at ../../data/official/verifiers/dfthcsos. The three input workspaces and chem_v4_council remain read-only siblings. The explicit state manifest hashes are in preflight102.py. That script also checks each state array, the two SHL grids and the refined edge array against the original SHA256SUMS files. The two 64-wave control grids are read by audit102.py. The independent replay uses reference.load_reference on the original packaged FCIDUMP. A verified local parse speeds up numerical optimization only.

| Source | SHA-256 |
|---|---|
| FCIDUMP | e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd |
| Official dfthc_math.py | ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8 |
| R9 212k | d85ed372825071a1aa604709436d24c124e611a0f348fd6469f55c0a89b4a270 |
| R9 SHL320 grid | f1e85a2b7dd843fe31866328e135981f99915d28e6990889b00140453e9ce7ec |
| R11 227k | 56e9ad9c70c07a7ada9a06c928d882d2e5ca65394975f9431f8c9a97c8a50823 |
| R11 227k reset | ae12b17362dd876398eaaada03b56ceff9950f3b34677f02883c33110d3adb6c |
| R11 joint0_1 | cc2b3222cff149f381699ee5c2395b902ff137e365c7cb2e22d5b5dae7ad8fbf |
| B95 30k | b8778722eb1c8dcf07cdda78863ce687cdf844661cee82257a37f1a09fa0e751 |
| Discovery schema | d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6 |

## Numerical regeneration

Preserve the indexed run. For regeneration use a clean source copy with the same relative sibling layout. Copy only the root Python and PowerShell sources, LICENSE, NOTICE files and this guide. Run the following in the clean copy.

~~~powershell
pwsh -NoProfile -File .\replay102.ps1
~~~

The replay script specifies every optimizer budget, upstream path and score invocation. It serializes independent CPU and GPU jobs for simplicity. The archived run allowed one isolated single-thread CPU worker alongside the GPU process. All CPU workers hide CUDA. BLAS, OpenMP, MKL and NumExpr are set to one thread. Working sets are hard limited to 884 MiB with accounting margin to 900. Device startup checks an idle RTX 5050, a named mutex and a 1,190 MiB PyTorch limit. Logged samples above 1,500 MiB stop the run. The idle guard waits if another process owns the device. It never signals or terminates any other process.

Do not re-execute a live optimizer in an existing output directory. A completed GPU run has a report, a clear event and an exited process. Driver versions and timing may change training results. The archived numerical receipts and raw replay are the reproducibility test. Timings, PIDs and file hashes of newly generated logs are run-specific.

## What the optimizers minimize

* A uses radians. The potential is proportional to sin²(64 θ). Equivalently, on the official chart x = θ/π it is sin²(π·64·x). L-BFGS updates all angles and W. The native uniform run uses a geometric ramp. The refined weighted run uses per-angle curvature. The native adaptive run recomputes a smooth threshold from stiffness and fractional distance at each stage. None masks a previously rounded angle out of the Jacobian.
* B uses a tanh forward schedule and eight exact-rounding stages. The backward pass uses the identity derivative of the shadow angles. Adam with a cosine step schedule alternates with three exact conditional W cycles. Only hard-forward endpoints enter the comparison.
* C allows ±1 and ±2 at all 75 positions of every row. Each pass ranks 300 single changes and 120 joint changes per row. The latter combine the best direction of each of 16 distinct promising positions. The three best singles and three best pairs receive an exact FP64 test. The CUDA version uses FP32 ranking. The independent CPU version uses a lower bound for ranking. Neither accepts a move from its ranking score. Passes stop at the specified budget or after at least three passes when a pass saves less than 0.002 mHa² from word changes. The separate exhaustive fixed-W pair audit is described below.
* D uses a quadratic pull to qΔ − z with Δ = π/64, projection q = round((θ + z)/Δ) and a relaxed unscaled dual update with factor 0.55. The diagonal penalty rises with stiffness and confidence. Every label can change at every projection. The independent, shorter CPU check differentiates the complete FP64 residual and verifies the derivative on a random direction.

All exact W refits in refit102.py solve the rank-C positive-semidefinite approximation of a whitened residual for one block at a time. If P is the packed projector matrix, H = (P Pᵀ)⁻¹ᐟ² P has orthonormal rows. Compress the target after subtracting the other blocks with H, retain its top C positive eigenpairs, undo the whitening and align by an orthogonal Procrustes rotation. Every cycle visits every block. The joint problem is nonconvex. The ledgers retain the last cycle gain, the cycle count and the difference from a full FP64 reconstruction. All final scores use the unmodified evaluator, a canonical signed range from −32 to 31 stored modulo 128, and 76 integer one-body rows. The scorer does not rescale W to improve the gap. A separate onecheck receipt changes only offsets and one-body words.

## Independent check of local moves

For one row let p = vec_sym(uuᵀ), z = p′ − p, Y be the stacked copy vectors, E = YᵀY − M, a = wY for the corresponding copy block and s = ‖w‖². Set b = a + sz/2. Then E′ − E = bzᵀ + zbᵀ. The exact squared-error change is

~~~text
4 bᵀ E z + 2 ‖b‖² ‖z‖² + 2 (bᵀz)².
~~~

The batch contains at most one row from each block. After an accepted change, all remaining costs include the exact cross terms with that change. The sum of accepted changes must agree with the fully reconstructed residual before the next W solve.

For the independent screen, replace zᵀEz by λ_min(E) ‖z‖² using an extra 1e-10 downward cushion on the computed eigenvalue. The coefficient is 2s ≥ 0. The remaining terms are evaluated from 76-dimensional quadratic forms. For ordered splits j < k, compute the vector after changing j and add the unit-input displacement of split k scaled by its new incoming amplitude. This also covers nested splits and zero-amplitude subtrees. Pairs are unordered in their two positions, with all 16 choices of the two tick increments. Samples use the official decoder. This FP64 screen describes a fixed state and fixed W only. It cannot rule out multirow or simultaneous weight changes.

## Gates

The 1 mHa transfer threshold uses the full-precision 22.273566493883 mHa SHL320 result. A new endpoint below 20 mHa on both error gates additionally requires follower and rank-reduction tests. The replay script stops for those promotion branches if a fresh numerical run crosses a threshold. A continuous or partial fit never counts as a submission.

For B95 the first trajectory starts from the original uncorrected 30k U and W. It restarts solver history once and continues with signed weights, γ = 0 and β = 10⁻⁵. Checkpoints at 45k, 60k, 75k, 90k and 100k do not feed evaluation-only gap retractions back into the optimizer. At 100k, above 12.30 mHa is a hard stop, at most 12.10 mHa passes, and the intervening range is inconclusive. The 175k extension is conditional on the pass and no sub-255M result from experiment 1. Its continuation command in the initialized environment is

~~~powershell
& .\slot102.ps1 -JobFile depth102.py -Params @('B95ext','B95/k100','75000')
~~~

Only a verified chemistry table and a separate symbolic proof could support a circuit projection. No official salt certification is claimed by this numerical experiment.
