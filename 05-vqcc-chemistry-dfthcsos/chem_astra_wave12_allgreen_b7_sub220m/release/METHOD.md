# Wave 12 • Raw FeMoCo and nine-position ANGLE loaders

**Best local score 312,402,444.66.** The sequential submission and the strict XOR control each passed Google's unmodified verifier on three independent salts. The sequential result improves the supplied #45 score of 336,254,183.20 by 23,851,738.54, the #42 reference of 332,507,004.34 by 20,104,559.68 and #46's 316,501,090.19 by 4,098,645.53. The 260M, 245M, 243.73M, 215M and 205M targets remain open. No Kaggle submission or upload took place.

## What to use

| Artifact | Contract | J | Loaders | Maximum circuit width | Charged qubits | CCX/pass | Charged Toffolis | λ_eff | Local score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| best.zip | reachable | 5 | 15 | 128 | 405 | 4,859 | 16,235 | 47.512415208 | 312,402,444.66 |
| strict.zip | full XOR | 6 | 13 | 127 | 412 | 5,447 | 17,411 | 47.522037267 | 340,891,350.63 |

Both use R = 13, B = 127, C = 32, brot = 7 and 1,727 valid addresses. The charged Toffoli count includes 337 for outer preparation, 4,230 for inner preparation, 1,950 for Givens rotations and two traversals of every loader. The sequential version uses a final constrained normalization refinement. Strict uses its preceding coefficients, a different sign gauge, and zero word controls. Its last three slots are explicitly zero-padded. The strict result is more expensive than #45's 338.949M strict release.

| File | e₁ (mHa) | e₂ (mHa) | E_gap (Ha) | Λ | Highest ID | Mutations rejected |
|---|---:|---:|---:|---:|---:|---:|
| best.zip | 17.994908409 | 19.937000001 | 3.914901000000 | 290.269926204 | 409 | 300 |
| strict.zip | 17.994908398 | 19.938688214 | 3.914901000000 | 290.386714228 | 418 | 260 |

The margins are small. Best has 0.013 mHa headroom to the requested e₂ buffer of 19.95 and roughly one microhartree to the requested gap floor of 3.914900. The results are specific to the measured numerical stack.

The saved Tanuj Khattar comment in topic 753092 requires the specified forward and reverse transitions at every valid address. Best uses that contract. It fails the stronger general XOR condition. For example, an additional packet interpreter found 1,678 mismatched addresses when feeding zero to loader 1 outside the prescribed chain. The designated #768065 local export identifies the discussion and contains follow-ups. Its host post body was absent. The release includes the raw optimization, fitting and search code as well as deterministic parameter replay under the supplied interpretation. No prize eligibility determination or live leaderboard claim is made.

## Screening from raw inputs

Every cold trial began with the SHA-256 checked FCIDUMP and fixed shift file. There was no numerical warm start from another project, public factorization, compiler output or prior checkpoint. #45's Apache-2.0 training and compiler source was extracted into a new workspace. The sign and live-basis work also adapts #46's Apache-2.0 method. The source archive includes attribution and the license chain.

The real symmetric orbital pairs are packed in 2,926 coordinates with off-diagonal scale √2. Let P contain the packed rank-one projectors and Y stack the group matrices WᵀP. The two-body objective measures the Frobenius norm of YᵀY − M after the prescribed shift. Fresh pivoted Cholesky, spatial grouping, positive projection and 7,600 cone steps feed signed localized solves with 3,000, 3,300, 2,400, 4,400 and 5,400 steps. Only the following table's 12-group fit crossed the requested 12.5 mHa gate. These are continuous two-body measurements, before seven-bit quantization and full chemical testing.

| R | B | C | Addresses | Selector bits | Continuous e₂ (mHa) |
|---:|---:|---:|---:|---:|---:|
| 15 | 63 | 28 | 1021 | 10 | 35.305059 |
| 15 | 63 | 30 | 1021 | 10 | 33.781241 |
| 14 | 67 | 30 | 1014 | 10 | 33.535428 |
| 13 | 72 | 32 | 1012 | 10 | 32.024333 |
| 12 | 79 | 35 | 1024 | 10 | 28.862914 |
| 10 | 94 | 42 | 1016 | 10 | 24.177292 |
| 9 | 105 | 45 | 1021 | 10 | 22.254070 |
| 12 | 127 | 36 | 1600 | 11 | 11.429626 |
| 11 | 127 | 37 | 1473 | 11 | 13.161748 |
| 9 | 127 | 40 | 1219 | 11 | 17.786272 |
| 10 | 127 | 41 | 1346 | 11 | 13.790114 |
| 9 | 127 | 45 | 1219 | 11 | 15.211422 |

The best 10-bit fit already exceeded 20 mHa continuously. This screen establishes a result for the specified initialization and optimizer. It is not a capacity lower bound for other fits. The 13- and 15-group controls started from the same raw files in additional cold runs.

The 12-group grid with 96 × 209 annealing steps, a bottom-up beam and exact reassignment gave 18.749 / 20.162 mHa at C = 36. Fixed-absorption rank expansion reduced e₂ to 19.994 at C = 37 and 19.863 at C = 38. A seven-check 38-copy variant passed all three salts at 319,014,384.14, 4,780 CCX/pass, 407 charged qubits. Its receipts and alternate ZIP are in evidence.zip. The pilot used an earlier cover search limit and effort 10.

The longer 154 × 266 path at C = 36 reached 18.836 / 19.923 mHa. Removing another copy on these projectors produced 21.007 mHa. The six-check 36-copy table compiled to 4,748 CCX/pass. With its separately refitted λ_eff = 48.40331, the score formula gives 316.672M. That last value is calculated from a measured circuit count and a fit with the identical tree and angle words. It is not a full three-salt score.

## Quantization and row assignment

The 13-group control reached 10.479657 mHa continuously, 18.548472 on the 33-copy seven-bit beam and 18.922371 / 19.374730 after polar reduction to 32 copies and one-body correction. Its SHA-256 is `590c8b8ad92a801dfab994efb162e61dc06006dedf7ff2f6c172fd58954b6892`, identical to the expected hash in #45's source. Dropping to 31 copies produced 20.628 mHa.

The priority-ordered Givens tree is fit to these orbitals. Clearing the LSB of one column at a time and recomputing the two-body matrix gives a 440.31-fold ratio of maximum to minimum e₂ increase on the 13-group model, and 746.35-fold on the initial 12-group grid. The least sensitive 13-group column was 35. Even that change raised e₂ from 19.375 to 20.940 mHa. The evidence contains all 75 perturbations per model. The reported 280-fold gradient on a prior table was not assumed to transfer.

For the dense water-filling trials, each slot chooses a common residue over all batches by minimizing the incoming-amplitude-weighted error over the allowed residue classes. The periodic GPU loss uses these offsets and the corresponding grid widths. The bottom-up beam and compensating moves stay on the grid. The C++ one-body solver allows whole-chain bit flips as well as stride-preserving coordinate updates. All residues are checked again after the sweeps. The table shows the actual integer fits. The numbers of locked columns include the initial residue choices.

| R × B × C | J | LSB / second / third locked columns | Independent restrictions | e₁ (mHa) | e₂ (mHa) |
|---|---:|---|---:|---:|---:|
| 12 × 127 × 36 | 5 | 75 / 35 / 0 | 100 | 53.933306 | 36.283144 |
| 13 × 127 × 33 | 5 | 75 / 35 / 0 | 100 | 51.766752 | 36.423166 |
| 15 × 127 × 28 | 6 | 75 / 39 / 0 | 102 | 51.510397 | 29.667763 |
| 15 × 127 × 28 | 6 | 75 / 39 / 12 | 108 | 55.357437 | 32.529935 |

The 15-group control reached 9.897980 mHa continuously. The six least-sensitive trial columns in the first 15-group test occupied distinct slots. Its singleton rule removed those third-bit constraints. The separate 12-column run tests actual third-bit equality. To repeat that control after the trials workflow, set the same one-thread environment as in src/queue12.ps1 and run `& $python -B -u ..\src\water.py s15_127_28d1:w15third:6:75:39:12:86:175` from work.

The passing construction uses a lower-cost error allocation. On transitions 2, 4 and 6 it enforces one additive LSB check. On 8, 10, 12 and 14 it enforces two. A five-slot syndrome solver enumerates all 32 slot-flip masks. Each chosen flip is assigned to the cheaper of the matching parent and follower positions. The local costs include incoming amplitude, actual Y response, the absorbed shift coefficients and one-body eigenvalues. Alternating minimization chooses a bank label and a position label per check. A Hungarian solve independently permutes the 76 one-body rows and the 127 rows in every two-body group. W moves with the rows.

This moved 1,715 rows and changed 4,131 LSBs, of which 2,508 were live. The first-order derivative chose the direction of each signed edit. The measured errors after the matching were 20.466 / 19.672 mHa. A parity-preserving C++ sweep recovered e₁ = 17.995. Subsequent smoothed column L1 continuation, an orthant search and a final constrained fit gave the reported values. The last fit holds the eigenvalue assignment and gap within tolerance. An attempted retargeting of the over-budget ten-check 12-group fit did not converge. That unsuccessful run is recorded in jointX12.err and was excluded. The training scripts, seeds, trial records and fitted parameters are supplied.

## Nine-position selector

The first five-word circuit uses the adapted #42 paired planes and #45's 216-bank triple interpolation. The remaining fourteen circuits use a new nine-position layout. The full valid range fits in 192 groups of nine with one cell unused. In binary, the prefix through address 1,535 uses address bits 0, 6 and 7 as the low position. Bits 9 and 10 cannot both be set there. Above this prefix, their AND signals the ninth position. A free linear wire permutation, two XORs and three controlled swaps move the remaining eight bits into the bank register. The reverse sequence restores the address. Measuring the flag and applying its conditional CZ repair makes the selector cost seven CCX per traversal. The alternative 1,600-address layout uses 184 banks and a preloaded tail predicate.

In the 13-group model, a reverse traversal of the Givens chart sets the XOR of bits 5 and 6 in each slot to a chosen label. The first is a product of the first two low coordinates. The other four are deterministic dense bank functions from seed 7087. Daughter signs change the local angle orientation. The remaining root sign cancels from the projector. A sign edit in isolation would not have this guarantee. The code checks the full signed-vector reconstruction.

The five labels are genuinely invariant for every follower. The other eleven parity savings are additive across bank and position. Their mixed components vanish, but their raw values may change. The measured delta rank sum is 455 including the initial word writes. The mixed rank is 35 initially and 409 in total over all followers, or 444 altogether across the two layouts. The hoped-for 12–22 free invariant word controls per follower did not materialize. The mixed reductions are not counted as free high-degree controls.

For a fixed address partition, subtract the first row and column of each bit's matrix over GF(2). The solver chooses independent output fans and searches paired directions in the eight-dimensional low derivative space. The mixed part of (y + g)(z + h) is yh + zg. The pure terms are removed by linear corrections. A Walsh-scored dual search selects independent planes. The online high basis grows toward upcoming requests. When full, it exchanges a direction chosen to preserve future controls. Selected low monomials can acquire bank offsets, with exact compensation in subsequent controls and erasures. Source changes include eight-coordinate Walsh covers, a vectorized projected-rank prefilter, and terminal anchors built directly from permanent controls.

| First follower on the same fit | 3+8 | 4+7 | Nine-position pilot |
|---|---:|---:|---:|
| J = 5 | 381 | 385 | 326 |
| J = 6 | 413 | 468 | — |
| J = 7 | 472 | 555 | — |

These are single-loader measurements from comp13.json. Each was checked on both endpoints. The nine-position pilot used search effort 10. The selected full build used effort 14 and took 324 CCX on that follower. A pilot is not extrapolated to a verified cost.

| Best circuit components | CCX/pass |
|---|---:|
| Initial loader | 410 |
| Follower paired writes | 1,514 |
| High basis initialization | 1,092 |
| New high functions during streaming | 1,648 |
| Additional terminal anchors | 55 |
| Low products | 42 |
| Reversible tail mapping | 98 |
| Total | 4,859 |

The 15 serialized counts are 410, 324, 315, 324, 316, 324, 316, 324, 309, 324, 308, 323, 310, 323 and 309.

### Why this path stops above 245M

At the selected shape and normalization a score under 245M permits 3,107 CCX/pass. The earlier normalization of 47.52204 allowed 3,106. The final refinement increased the budget by one gate. For the actual nine-position extension, every follower's mixed matrix has rank 191 over the 192 banks. A paired output product adds at most two such directions, so there must be at least 96 paired writes. The span of the constant, bank bits and four bank gauges has dimension 13. The span after including the required directions has dimension 192. Creating these controls needs at least 179 additional high products when control preparation and output writes are distinct. Thus the fourteen followers alone require at least 14 × (96 + 179) = 3,850 CCX, even if the first loader, low functions and address mapping were free. This bound applies to the measured table, its padding and this separated architecture. It excludes no alternative table, joint control/output gate scheme, or general circuit family. The rank report is independently reproducible with compiler/rank_report.py.

## Certification and replay

The WSL wrapper accepts `--threads 2` and runs the unmodified official verifier, whose CLI exposes no thread switch. It uses CPUs 0 and 1, sets library limits to two, restricts virtual memory to 3 GiB and uses 64 repetitions per address. The salts generate three distinct seeds per artifact. Pinned file and member hashes matched before and after the runs.

| Artifact | Salt | Result | Shots | Peak RSS (KiB) |
|---|---|---|---:|---:|
| best.zip | empty | PASS | 110,528 | 997,672 |
| best.zip | wave12-nine-A | PASS | 110,528 | 997,992 |
| best.zip | wave12-nine-B | PASS | 110,528 | 997,804 |
| strict.zip | empty | PASS | 110,528 | 964,992 |
| strict.zip | wave12-nine-A | PASS | 110,528 | 965,504 |
| strict.zip | wave12-nine-B | PASS | 110,528 | 965,232 |

An independent interpreter in the evidence archive reads the two final ZIPs without importing any generator or trainer module. It found zero address discrepancies and zero residual phase coefficients on the specified states. The sequential build uses 3,261 HMR operations per pass, and the strict build uses 5,447. Its extra out-of-chain check is reported separately.

The serialized packet reader verifies register layout and operation IDs, then propagates bitsets over all 1,727 valid addresses. Each HMR introduces its own independent phase coefficient. Only phase corrections depend on measurement bits, and every coefficient vanishes. The proof checks restored selection, clean scratch, output words and both reachable directions. The strict check represents each arbitrary incoming word bit by an independent symbol and forbids word controls. Both reject twenty mutations per loader, including a removed phase correction. Neither uses Z_POW. The largest IDs are well below 699,050. All submission.npz members are finite little-endian float64 except for little-endian int64 tree_edges. The saved angle words and brot are checked for exact integer values before compilation.

The source ZIP contains the two structured parameter sets, the training and compilation sources, licenses and notices, and a digest manifest. It contains no gate files, executable, DLL or precomputed synthesis schedule. A separate clean extraction regenerated both submissions directly from the saved numerical inputs. All 28 KMB files, both parameter archives, both submission ZIPs, both compilation records and both proof reports matched byte for byte. The two prior coefficient stages independently reproduced every one of the sequential KMBs because the table remained fixed. The GPU screen ran on the RTX 5050 Laptop GPU. Another Python process used the GPU during part of the additional training, so these runs should not be used as exclusive GPU timings.

| File | SHA-256 |
|---|---|
| FeMoCo76o113e.fcidump | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| FeMoCo76o113e.fixed_shifts.npz | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| Google verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| best.zip | `422cfefda9ac4508dd58d0e74cafad37c9db1c597bcfee4b0aae1fa9537c28e5` |
| strict.zip | `9697f3cca3f90b8eb577bc5898e2bb2a7350d2220aedbfbdf418326c10ce3a40` |
| source.zip | `2b01b48516682df2f9d336a69a923daf13c58be67a69db4fff8313931d1ca67c` |

Follow README.md in source.zip. The external SHA256SUMS.txt also covers this report and the evidence archive. The evidence includes WSL receipts, measured trial logs, search details, full-precision values, the gate counts and the clean replay reports. All scores here are local. No submission was sent to Kaggle.

