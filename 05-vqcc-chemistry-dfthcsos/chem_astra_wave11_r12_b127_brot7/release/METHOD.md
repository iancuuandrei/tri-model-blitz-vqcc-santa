# High-R seven-bit FeMoCo from raw integrals

The best sequential build scored **336,254,183.20092756**. The stricter arbitrary-word XOR build scored **338,949,059.63287646**. Both passed Google's unmodified local verifier on all three salts. Both beat the supplied #37 reference of 340,382,332.1451611. The #42 reference of 332,507,004.3423207 and the requested 290M, 275M and 265M targets remain ahead. No leaderboard submission or upload took place.

## Choose the contract before using a ZIP

- **full32.zip** is the strict submission. Each ANGLE circuit XORs the prescribed delta into any incoming 42-bit word value at all 1,727 valid addresses. There are no word controls, no Z_POW and no residual measurement phases.
- **best.zip** uses the high sign bits of incoming words as controls. Every circuit is proved for its exact forward and reverse transitions on the verifier's sequential chain. It fails the stronger arbitrary-word contract. For example, on zero input to ANGLE_1 outside the prescribed chain the independent reader found 1,343 addresses with an incorrect arbitrary-word result. Use full32.zip wherever the general XOR condition applies.
- The supplied host clarification motivated the sequential experiment. The local circuits.py documentation specifies general XOR, while its implementation exercises the sequential chain. The host discussion text could not be independently retrieved here. Local PASS establishes the tested verdict only.

Both builds use R = 13, B = 127, C = 32, brot = 7, J = 6 and 13 circuits. The final batch explicitly clears three padding words. The selector has 11 qubits. Peak loader width is 127. The heuristic is 337 outer preparation, 4,230 inner preparation and 1,950 Givens Toffolis. The total is 6,517 plus twice the per-pass CCX count. The official score multiplies that total by 412 and the effective normalization.

| File | Q | Heuristic | CCX/pass | Total Toffolis | λ_eff | Official score |
|---|---:|---:|---:|---:|---:|---:|
| full32.zip | 412 | 6,517 | 5,420 | 17,357 | 47.398276909190 | 338,949,059.63287646 |
| best.zip | 412 | 6,517 | 5,351 | 17,219 | 47.398276909190 | 336,254,183.20092756 |

The sequential result measured e₁ = 18.922370884495 mHa, e₂ = 19.988754747456 mHa, E_gap = 3.914901000000 Ha and Λ = 288.886373346347. The e₂ margin is only **0.011245253 mHa**. The gap margin is 0.000003000 Ha. These results are specific to the measured stack. The JSONs preserve the small floating-point differences between sign gauges.

At fixed chemistry and Q, a score below 290M requires at most 4,166 CCX per pass. The sequential build would need to save 1,185 more. The corresponding limits for 275M and 265M are 3,782 and 3,526. This calculation is an arithmetic budget for the selected shape, with no claim of a circuit lower bound.

## Cold sweep

The five 11–15 group experiments each began at the requested width from a fresh pivoted Cholesky solve using only the two hash-checked Google chemical files. The 12-group copy variants held the quantized projectors and absorbed direction fixed. No continuous-rank obstruction appeared, so the conditional nine-group backup was unnecessary. The chronologically first passing table was r14-31joint. Its SHA-256 is `d33742451603185a46f2ef530aae366c3f8918ba78945f0d96bc3acabc72b9d4`.

The table uses Google's WSL implementation of evaluate_dfthc_angle_words with actual integer one- and two-body words. The bank column lists the counts for groups of 8 and 16 addresses respectively. Chemical pass is separate from circuit verification.

| Trial | R × B × C | A | Banks 8 / 16 | e₁ mHa | e₂ mHa | λ_eff | Heuristic | Chemistry |
|---|---|---:|---:|---:|---:|---:|---:|---|
| r11-39joint | 11 × 127 × 39 | 1,473 | 185 / 93 | 18.912432 | 23.580003 | 47.652601 | 6,633 | Fail |
| r12-36jointc34 | 12 × 127 × 34 | 1,600 | 200 / 100 | 18.921111 | 23.722261 | 47.884176 | 6,447 | Fail |
| r12-36joint | 12 × 127 × 36 | 1,600 | 200 / 100 | 18.921111 | 21.605593 | 47.514206 | 6,658 | Fail |
| r12-36jointc37 | 12 × 127 × 37 | 1,600 | 200 / 100 | 18.921111 | 21.388449 | 47.716113 | 6,777 | Fail |
| r12-36jointc38 | 12 × 127 × 38 | 1,600 | 200 / 100 | 18.921111 | 21.251076 | 47.796584 | 6,882 | Fail |
| r13-33joint | 13 × 127 × 33 | 1,727 | 216 / 108 | 18.818349 | 19.654622 | 47.560911 | 6,633 | Pass |
| r14-31joint | 14 × 127 × 31 | 1,854 | 232 / 116 | 19.490640 | 18.617287 | 47.504614 | 6,676 | Pass |
| r14-31jointc30 | 14 × 127 × 30 | 1,854 | 232 / 116 | 19.490640 | 19.678127 | 47.792907 | 6,552 | Pass |
| r15-28joint | 15 × 127 × 28 | 1,981 | 248 / 124 | 19.683560 | 17.661813 | 47.489880 | 6,552 | Pass |
| p13joint | 13 × 127 × 33 | 1,727 | 216 / 108 | 30.350439 | 20.687611 | 47.855439 | 6,633 | Fail |
| p14joint | 14 × 127 × 31 | 1,854 | 232 / 116 | 29.608622 | 20.055746 | 47.874045 | 6,676 | Fail |
| d13c33joint | 13 × 127 × 33 | 1,727 | 216 / 108 | 19.380189 | 18.571952 | 47.749323 | 6,633 | Pass |
| d13c32joint | 13 × 127 × 32 | 1,727 | 216 / 108 | 18.922371 | 19.374730 | 47.872508 | 6,517 | Pass |
| d13c31joint | 13 × 127 × 31 | 1,727 | 216 / 108 | 18.860799 | 20.627774 | 47.980030 | 6,403 | Fail |

More groups improved seven-bit accuracy in this cold sweep. The extra addresses increased loader pressure. At 1,727 addresses the final 8-address bank has seven legal entries. The successful compiler covers the 216 bank indices by 72 triples. The 14- and 15-group shapes have 232 and 248 banks. A pilot 14-group five-word circuit required 394 CCX on the 3+8 split and 469 on the 4+7 split. On the 15-group shape the four-index interpolation pilot required 587 CCX for J = 5 and 692 for J = 6 on 3+8. The 4+7 pilots used 508 and 606 respectively. All four pilots were checked symbolically on loader zero. The supplementary pilot15.py in the evidence archive implements this four-index fallback. Run it from work with the extracted compiler directory on PYTHONPATH after the optional sweep. No full score was assigned to these pilots. The search did not establish global optimality.

## Numerical route

1. Google's hash-checked loaders construct the shifted Hamiltonian. Symmetric orbital pairs are packed into 2,926 coordinates with off-diagonal scale √2. If P contains packed rank-one projectors and Y stacks the group matrices WᵀP, the two-body objective uses the Frobenius norm of YᵀY − M.
2. Pivoted Cholesky, orbital-profile clustering, trace rotations and positive initialization feed a graph-captured preconditioned fit. Signed refits encourage orbital localization and penalize highly sensitive rows. The final 13-group continuation used a further 4,400 and 5,400 steps before tree construction. It measured 10.479657 mHa continuously. This value is not a chemical qualification.
3. The common ordered Givens tree prioritizes large incoming amplitudes. An amplitude- and sensitivity-weighted periodic penalty attracts all angles to multiples of π/64. A whole-row bottom-up beam, compensating word pairs and signed weight updates reached 18.548472 mHa on the 33-copy integer grid before one-body correction. Spectral truncation and polar alignment on the same projectors initialized 32 and 31 copies. Only the 32-copy reduction passed.
4. The C++ one-body optimizer uses integer coordinate sweeps with reassignment, interleaved with Gauss–Newton offset updates. A rank-one rescaling in the offset direction projects the SOS gap while preserving the absorbed matrix. A smoothed column L1 continuation followed by orthant-wise L-BFGS reduces normalization. One dependent coefficient per row is eliminated to hold the one-body matrix fixed. The continuation reached λ_eff = 47.4106084, then the orthant search reached 47.3982769.
5. The denser two-check coset trials p13 and p14 failed. In the unrestricted row fit, the C++ step was deterministic integer coordinate descent with seeded sweep orders. The final three checks are exact. A Hungarian assignment separately permutes the 76 one-body rows and the 127 rows inside each group. Each row moves with its coefficients. The low parity of the indicated batch delta is fixed to a low address bit XOR a bank-dependent bit. For zero-based loader indices 7, 10 and 12 the six-slot masks are respectively 47, 63 and 63, with bit zero denoting slot zero. The assignment moved 1,622 rows and used 799 edits under exactly zero incoming amplitudes. It changed no live least significant bit (LSB). Gauge propagation and further dead-cell completion preserved each vector up to sign with a maximum component change below 9 × 10⁻¹⁶.
6. The strict build folds the sign into equality of bits 5 and 6. The sequential build instead sets bit 6 to a fixed address function in all live batches, with sign changes propagated from daughters to the root. The first circuit generates the six labels from zero, the interior circuits use them directly and the final one retains only three through the padded transition. This saves 69 CCX per pass. The original address is restored before each circuit exits.

## Loader construction

Write a = 8h + l. Before decomposition a nonlinear shear XORs a nonzero three-bit mask into l when (h₀h₁) XOR (h₁h₂) is true. The shear restores selection after use. The single missing cell of the final bank is extended by the XOR of row 1,726 with rows 0 and 1. This preserves the three affine low checks. Rank counts in the per-loader records use this extension and the transformed grid. The separate gauge diagnostic uses zero padding and can differ on the partial bank.

After subtracting the first row and column of each bit's matrix, the mixed rank is 35 for the three checked deltas and 36 elsewhere. The adapted #42 dual-plane solver uses a Walsh search to obtain an independent paired low basis with shared output fans. It needs 113 pairs on each checked loader and 116 elsewhere. Each physical product realizes two mixed terms plus low-only and high-only terms corrected by linear fan-out.

For the high controls, split indices 0 through 191 into triples (i, i+64, i+128) and 192 through 215 into (192+i, 200+i, 208+i). Form the span of the triple indicators and their two position bits t₀,t₁ with the original high address bits. Its dimension is 76 including the constant. On the labels 00, 01 and 10, every truth vector can be written as (t₀ XOR u)(t₁ XOR v) XOR w, with u, v and w constant within each triple. For target values a,b,c choose u = a XOR c, v = a XOR b and w = a XOR uv. Thus one CCX suffices per demanded high function after setup. Measure each temporary and cancel its sign using a quadratic expression in still-live wires. The compiler constructs every span, fan and schedule from the freshly computed integer table.

The following counts are physical gate counts after serialization and symbolic checking. The first four 32-copy controls use the sign fold and dead-cell completion without row relabeling. Only the last two rows received full CLI certification for this final chemical model.

| Trial | J | Loaders | Mixed pairs | High CCX | Low CCX | Total/pass | Width | Mutations rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cmpj5l3 | 5 | 15 | 1,575 | 4,155 | 60 | 5,790 | 120 | 300 |
| cmpj5l4 | 5 | 15 | 3,105 | 3,075 | 165 | 6,345 | 128 | 300 |
| cmpj6l3 | 6 | 13 | 1,508 | 3,887 | 52 | 5,447 | 127 | 260 |
| cmpj6l4 | 6 | 13 | 3,198 | 3,427 | 143 | 6,768 | 128 | 260 |
| full32 | 6 | 13 | 1,499 | 3,869 | 52 | 5,420 | 127 | 260 |
| best | 6 | 13 | 1,499 | 3,800 | 52 | 5,351 | 127 | 260 |

The suffix l3 means the 3+8 split and l4 the 4+7 split. For the selected 3+8 split, moving from 36 to 35 independent outputs in three deltas saved 27 CCX per pass. The 69 additional savings in the sequential circuit come from six reusable functions in eleven interior loaders and three in the last loader. The 69-gate saving falls short of the proposed additional 200–400. The 1,499 paired terms account for 2,998 high-function products, leaving 802 high setup products in best.zip. The strict setup requires 871. The 52 low-algebra products are common to both.

## Verification and reproduction

An independent binary packet interpreter reads the exact ZIP members in addition to the compiler's proof. It simulates every contractual address in both directions. Each HMR has an independent phase coefficient. Since the data operations are unconditional and measurement bits only guard sign corrections, zero coefficients prove cancellation for every measurement outcome. The arbitrary-word test adds one independent symbol per word bit and prohibits all word controls. Both final builds rejected 20 corruptions per loader, or 260 each, including deletion of a consequential phase correction.

| Build | Salt | Result | Shots | Peak RSS KiB |
|---|---|---|---:|---:|
| full32 | Empty string | PASS | 110,528 | 964,696 |
| full32 | wave11-r12-A | PASS | 110,528 | 964,776 |
| full32 | wave11-r12-B | PASS | 110,528 | 965,220 |
| best | Empty string | PASS | 110,528 | 964,588 |
| best | wave11-r12-A | PASS | 110,528 | 964,912 |
| best | wave11-r12-B | PASS | 110,528 | 964,980 |

The unmodified verifier was run in the project WSL virtual environment. Its parser lacks a thread flag. The wrapper consumes `--threads 2`, restricts CPU affinity to 0 and 1, caps math libraries at two threads, and imposes a 3 GiB virtual memory limit. Each CLI invocation used the default 64 repeats per address, without seed override. The three seeds in the run receipts are distinct per series. The default sampling is separate from the exhaustive symbolic proof. All pinned files and submission members matched before and after each series.

| Input | SHA-256 |
|---|---|
| FeMoCo76o113e.fcidump | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| FeMoCo76o113e.fixed_shifts.npz | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| full32.zip | `f0d507c6816297db10fb5ab896f6e710c0c051c49fa29c65409816631e9efe01` |
| best.zip | `cc655c5c456b65a948130bf49bb13a4c4ad86204ac1b529f0dcb49c8fa8bec07` |
| source.zip | `9e92caac8473110140c410b7d92ec8de83ad9f9141032db34251301f590fbe25` |

The Apache-2.0 archive contains source, notices, build instructions and digests. The five prior code archive hashes are recorded in evidence.zip. No numerical artifact, circuit, external checkpoint or spaces.json was used as a start. The clean build ran from a fresh extraction of all 89 source members, without access through the build scripts to earlier numerical directories. It matched **45 of 45** tracked payload hashes, including both complete ZIPs, 26 KMB files, both final factor archives and both proof reports. The earlier failed or exploratory trials are outside that byte comparison. Windows used one BLAS thread and the RTX 5050 Laptop GPU. The largest logged allocator reservation in the five-shape sweep was 1,497,366,528 bytes. That counter excludes driver memory. The per-process PyTorch allocator fraction was at most 0.52.

Follow README.md in source.zip. To reproduce the four additional split controls after the default build, run the commands below from work using the same Python environment with OMP, MKL and OpenBLAS limited to one thread.

```powershell
& $python -B -u ..\compiler\loader.py owl32 cmpj5l3 5 3 fold
& $python -B -u ..\compiler\loader.py owl32 cmpj5l4 5 4 fold
& $python -B -u ..\compiler\loader.py owl32 cmpj6l3 6 3 fold
& $python -B -u ..\compiler\loader.py owl32 cmpj6l4 6 4 fold
```

The evidence archive includes raw CLI receipts and RSS logs, full precision WSL measurements, the cold trial payloads, serialized proof and compilation records, the independent reader and the fresh extraction comparison. The two locally verified ZIPs are shipped separately. See SHA256SUMS.txt for the release digests. After extracting evidence.zip, run check_release.py with the release directory as its only argument to validate the manifests, receipts, KMB hashes and clean replay comparison using the Python standard library. The independent packet script in packets/ uses NumPy. Its word-control count includes conditioned phase gates, while the compiler proof separately counts controls of data instructions.
