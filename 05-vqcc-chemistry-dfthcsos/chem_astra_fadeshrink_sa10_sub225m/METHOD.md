# FeMoCo76o113e full-XOR experiment

**The verified score was 354,453,926.89.** The 243,995,920 reference, the 240M fallback objective and the 205M–235M goal were missed. The selected factorization has nine groups, 133 basis directions in each group and 48 copies. It uses eight-bit angles, five words per batch and fifteen loaders. The independent clean build uses only the official Hamiltonian and fixed shifts as numerical inputs.

Google's unmodified local verify.py accepted the submitted chemistry directory for three distinct salts. This measures the chemistry task alone. No Kaggle upload, live leaderboard measurement, organizer review or full portfolio evaluation took place. The [competition description](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/) treats reproducibility, licensing and documentation as separate prize requirements. I could not retrieve the text of [discussion 768065](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) directly. Prize eligibility remains unconfirmed.

## Certified measurements

| Quantity | Selected fresh build | Historical-checkpoint control |
|---|---:|---:|
| Shape | 9 × 133 × 48 | 9 × 127 × 48 |
| Bits per rotation | 8 | 8 |
| One-body error, mHa | 10.395421 | 12.026165 |
| Two-body error, mHa | 19.331996 | 19.700357 |
| Gap, Ha | 3.914901 | 3.914901 |
| Effective normalization | 47.020007 | 46.939978 |
| Address bits | 11 | 11 |
| Largest loader, qubits | 127 | 124 |
| Charged qubits | 428 | 697 |
| Heuristic Toffolis | 7,427 | 5,518 |
| Loader CCX per pass | 5,093 | 5,220 |
| Total Toffolis | 17,613 | 15,958 |
| Official score | 354,453,926.89 | 522,100,508.99 |
| Official salts accepted | 3 of 3 | 3 of 3 |
| Total verified shots | 244,416 | 234,048 |

Google's default is 64 shots for each valid address in each salt. The control has 1,219 addresses and the selected build has 1,273. This accounts for the different shot totals. Each official call loaded fresh circuits from disk, with no supplied seed, modified reference, altered sampling count or patched scoring function. The three salts were the empty string, fade-76-a-13fb and fade-76-b-719c. The verifier hash was 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d. The largest measured verifier-process RSS for the selected build was 956,476 KiB. Each serial WSL verification ran with a two-CPU affinity mask, thread limits of two and an address-space ceiling of 2,936,012 KiB.

The change in charged qubits has a specific cause. At eight bits, the rotation workspace holds 600 bits. With B = 127, a block exponent of five passes the workspace test. Increasing B above 128 changes the inner data width from 18 to 19. At B = 133 the test for exponent five becomes 12 + 31 × 19 = 601, which exceeds 600. The selected exponent falls to four. The extra rows also give the residual fit more directions. The choice of 133 was an additional experiment after the requested seven-bit candidates failed. I selected the smaller passing expansion over B = 137 on the basis of its lower heuristic count, smaller address table and lower measured normalization. I did not compile every numerical screen.

The score is λ_eff × Q × (T_heur + 2 C_angles). At the selected shape and normalization, a score below 243,995,920 would require at most 2,348 CCX per pass. The corresponding ceiling for 225M is 1,876. The measured 5,093 is the main remaining obstacle. The 1,217-CCX subtotal from the earlier five 3+8 loaders is specific to a different seven-bit, 1,219-row table. Transferring that subtotal to a newly trained table would misstate the cost. No previous plan, factorization or compiled loader is an input to the selected synthesis.

## What happened to the shrink targets

The initial checkpoint SHA-256 is 26ce96c6b2b51812c3225ad364d2b27dfa32f72ffc367518dff0c6c924763584. Recomputing the continuous residual in float64 from the raw reference gave 13.058997468849 mHa. Its available scripts describe earlier overparameterization, shrinkage, polishing and a 45-to-48-copy residual boost. The earlier initialization calls and stochastic state could not be tied to a byte-identical rebuild of that checkpoint. The control was kept separate. The independent run starts from pivoted Cholesky.

| R | B | C | Measured continuous two-body error, mHa |
|---:|---:|---:|---:|
| 9 | 105 | 48 | 23.834 |
| 8 | 118 | 54 | 25.737 |
| 8 | 111 | 54 | 29.494 |
| 7 | 127 | 62 | 27.134 |
| 15 | 63 | 26 | 43.739 |
| 15 | 63 | 27 | 42.954 |
| 15 | 63 | 28 | 42.120 |
| 15 | 63 | 29 | 41.691 |
| 15 | 63 | 30 | 42.078 |
| 12 | 79 | 36 | 35.644 |
| 10 | 94 | 43 | 30.480 |
| 9 | 111 | 48 | 20.743 |
| 9 | 127 | 45 | 14.437 |
| 9 | 127 | 46 | 13.946 |
| 9 | 127 | 47 | 13.507 |
| 9 | 127 | 48 | 13.059 |

The table gives the better measured 9 × 111 and 9 × 105 fits. The first direct fades gave 22.688 and 26.386 mHa respectively. The second schedule passed through 122 and 116 directions and applied a signed continuation at 111 and 105. For changed R, I reassigned complete Gram factors, truncated or split copies to match the requested count, retained ten extra projectors per group, projected by ridge regression, and then faded. The signed loss charges a smooth proxy for the extra L1 norm at κ = 6.6 × 10⁻⁶. Shapes still above 20 mHa in continuous two-body error were screened out before expensive rounding and offset fitting. The search did not establish infeasibility.

The initial one-body test held the two-body directions continuous and adjusted offsets. Six-bit coordinate polishing reached 58.307 mHa. Seven and eight bits reached 23.743 and 10.721 mHa. These observations depend on the fit, rotation tree and solver. The six-bit screen took about 171 seconds including the dual solve on the loaded host. It did not establish a universal floor. B = 31 was excluded.

| Fully quantized table | Bits | One-body error, mHa | Two-body error, mHa | λ_eff |
|---|---:|---:|---:|---:|
| Historical checkpoint, B = 127 | 7 | 25.725 | 29.952 | 47.0002 |
| Historical checkpoint, B = 127 | 8 | 12.026 | 19.700 | 46.9400 |
| Fresh, B = 127 | 7 | 25.803 | 31.765 | 47.0409 |
| Fresh, B = 127 | 8 | 10.518 | 20.744 | 46.9445 |
| Fresh, B = 127 | 9 | 5.414 | 16.609 | 46.9356 |
| Fresh, B = 133 | 8 | 10.395 | 19.332 | 47.0200 |
| Fresh, B = 137 | 8 | 10.098 | 18.593 | 47.0620 |

The separate seven-bit rank experiment forced multiples of four on the final 60 rotation columns and used the same grid on one-body rows. After gauge fixing, the first four deltas have rank at most 30 and the rest at most 20. The measured rank sum was 340 for C = 45, 46, 47 and 48. Their two-body errors were 55.504, 55.230, 55.589 and 54.221 mHa respectively. This particular code was too restrictive. Its one-body rows used direct rounding. Other codes remain untested. No rank-340 candidate qualified for the earlier solve143 route.

## Can weights alone rescue a fixed table?

For a fixed list of projector directions, let Q be an orthonormal basis spanning all packed projectors. Even if every copy is allowed to use every projector across all groups, its Gram matrix lies in the span of Q and has PSD rank at most RC. The minimum squared residual in this relaxation is

    ‖M‖²_F − sum of the squares of the largest RC positive eigenvalues of Qᵀ M Q.

In float64 this gives 20.803 mHa for the fresh seven-bit directions. For the 15 × 63 fits it gives 20.875–21.411 mHa across C = 26…30. The tested rank-340 tables at C = 45 and 48 have respective floors of 35.518 and 34.968 mHa. For these fixed directions, changing weights or offsets alone cannot recover the missing accuracy. The conclusion does not extend to different directions of the same shape. The historical seven-bit trial has a weaker 19.350 mHa bound by this test.

A second relaxation resolves that remaining ambiguity for the tested seven-bit tables. Split the nine groups into the first four and last five. Allow any real coefficient matrix within each half, removing the PSD and rank restrictions. Obtain orthonormal bases A and B of the two projector spans and rotate them by the SVD of AᵀB. In the resulting principal coordinates the matrix units aᵢaⱼᵀ and bᵢbⱼᵀ have overlap tᵢⱼ = σᵢσⱼ, with all other cross-pair overlaps zero. For L = AᵀMA and R = BᵀMB, the squared norm captured by this enlarged linear space is

    ‖L‖²_F + Σᵢⱼ (Rᵢⱼ − tᵢⱼ Lᵢⱼ)² / (1 − tᵢⱼ²).

Use zero for t outside the smaller block. Subtract this expression from ‖M‖²_F and take the square root. The resulting numerical lower bounds are **21.494 mHa on the rounded warm start** and **23.355 mHa on the independently rounded seven-bit table**. Both require changes to the directions themselves. These are float64 evaluations of the projection formula. No interval arithmetic was used.

## Reproducible numerical method

The official reader checks the FCIDUMP and fixed shift hashes. It rounds two-electron integrals to float32 before expanding the symmetries. All fits use an isometric symmetric-pair basis with off-diagonal entries weighted by √2. Its dimension is 2,926. For normalized vectors u, each row of P represents uuᵀ, X consists of the rows of wᵀP within each group, and the objective measures the Frobenius norm of XᵀX minus the shifted reference M. The shift adds (S ⊗ I + I ⊗ S)/2 to the target. Discarding all but the largest positive eigenvalues gives the relaxed PSD rank test. The first rank below 20 mHa is 290.

For the supplied fixed shifts, define D = E_core − E_upper − 113 β₁ = 559.1324731485038. Write o for the native identity offsets, a = |o + Σ w| + Σ |w| per copy, and H for the absorbed one-body matrix. The verifier equations imply

    2 Λ − gap = D + 2 sum(positive eigenvalues of H) + ½ sum(a² − o²) ≥ D.

The triangle inequality gives a ≥ |o|. With the strict lower gap threshold this yields λ_eff > √(3.914898 D) = 46.7861795925. I optimized resource costs and fit accuracy within that limit.

The independent GPU path uses seed 42 for pivoted-Cholesky initialization and seed 6841 for the deterministic Torch stages. It clusters factors by orbital profile, projects onto a positive cone and trains 9 × 186 × 56. Exact leave-one-out damage ranks removable projectors and copies. Five increasing penalties transfer weight before each removal. The successive shapes and float64 errors were 186 × 56 at 14.003 mHa, 155 × 52 at 17.083, 139 × 50 at 19.271 and 127 × 48 at 18.595. Two further 16,000-step GPU stages reduced the error to 15.343 and 14.292 mHa.

A balanced Givens tree is generated in code. The angular optimizer freezes coordinates in 48 stages using incoming amplitude, contracted Gram sensitivity and grid distance. Free angles and signed weights are refitted by preconditioned L-BFGS. A small density-directed correction to the fit target helps control the eventual SOS gap. All reported errors use the unmodified benchmark. Six new directions per group come from the whitened residual gradients, with the original 127 integer rows locked during this expansion.

A projected density solve supplies the initial identity offsets. In the exact column refit each w column is multiplied by √q and its offset divided by √q. Thus H is invariant, and a common factor in q enforces the requested gap analytically. Optimization over the relative column scales evaluates the exact quadratic two-body cost and the L1 charge. This is a restricted continuous refinement. It gives no global optimality certificate. The one-body solver alternates a fresh maximum-overlap eigenvalue assignment with integer coordinate sweeps. Finally a sign gauge fixes the high bit of each angle while preserving the row projector.

## Compiler and checks

The selected generator takes adjacent five-word XOR differences and splits each address into four low and seven high bits. There are 80 valid high banks. The algebraic normal form of each bit separates terms depending on just one side from the mixed terms. A product (y + B)(z + A) gives the two mixed contributions yA and zB. Its extra low-only and high-only terms are removed by linear fan-out. All arithmetic in this paragraph is over GF(2).

For groups of up to seven outputs the synthesis searches in the orthogonal complement of the mixed row space. It pairs two low features with the same fan-out and solves for their bank functions. Existing products can also cancel one or two directions in later groups. Streaming low monomials in six overlapping pairs limits simultaneous nonlinear low wires. Every multi-output product is computed in a clean temporary, fanned out, measured and phase-corrected. The grouped compiler was also checked on synthetic ten-bit address domains. No ten-bit table passed the chemical gates in this run.

The symbolic proof decodes the serialized KMBs, tracks each incoming word bit as an independent variable, and checks every valid address, clean scratch, restored selection and vanishing coefficients of all measurement phases. It rejects 16 mutations in each loader, including a removed phase correction and cancelling pairs of forbidden controls. A separate Python bridge reads back the KMBs with Kickmix. The independent C++ AVX-512 interpreter checks a nonzero incoming word pattern across both traversals. Both checks forbid controls on word wires and unsupported instructions. The selected family had zero word controls and zero Z_POW, 240 rejected mutations, and 38,190 address-by-loader checks in the C++ traversal. Addresses outside the contract are excluded.

The auxiliary warm-control wrapper encountered a shell error after writing its three passing receipts and ZIP because I changed the CPU-affinity line while that earlier wrapper was still open. I checked the final shell syntax, revalidated every receipt hash and regenerated the identical control archive. The selected clean run used the final script throughout.

## Rebuild and limits

I rebuilt the numerical input in a second directory that initially contained source only. All eleven intermediate and final hashes matched, including the reference, generated density, four shrink checkpoints, two polished fits, the two integer tables and submission.npz. The second synthesis reproduced all fifteen KMBs. All sixteen files and the complete chemistry ZIP were byte-identical. The ZIP SHA-256 is 550415f0a609efc6a20896dc54062ff6dad07c887f057008f45decbb85a18650.

The archive contains build instructions, source, hashes, numerical logs and the official receipts. It excludes trained inputs and compiled binaries. Supply the official benchmark package and matching software environment described in README.md. Reproducibility on another GPU model, driver, numerical library or compiler has not been tested.
