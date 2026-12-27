# FeMoCo76o113e six-word full-XOR submission

**Google's unmodified local verifier returned 340,382,332.1451611 on each of three salts.** The delivered eight-bit model uses 9 groups, 129 directions per group, 46 copies and an 11-bit selector. It improves on the supplied 354,453,926.88811404 reference by 14,071,594.74295294, or 3.97%. The 270M, 255M and sub-243M objectives were missed. The requested 10-bit and seven-bit models failed chemical accuracy. No upload or live leaderboard evaluation took place.

## Certified result

| Quantity | First banked eight-bit model | Released eight-bit model |
|---|---:|---:|
| R × B × C | 9 × 129 × 48 | 9 × 129 × 46 |
| Addresses / selection bits | 1,237 / 11 | 1,237 / 11 |
| One-body error in mHa | 18.228342296 | 18.228342296 |
| Two-body error in mHa | 18.884680715 | 19.925558388 |
| SOS gap in Ha | 3.914901 | 3.914901 |
| Effective normalization | 46.901650931 | 47.038225122 |
| Heuristic Toffolis | 7,419 | 7,243 |
| CCX per loader pass | 4,693 | 4,677 |
| Charged qubits | 436 | 436 |
| Toffolis, both passes included | 16,805 | 16,597 |
| Score | 343,647,458.3384235 | 340,382,332.1451611 |

The released normalization Λ is 284.543730796249. The score is λ_eff × 436 × (7,243 + 2 × 4,677). At the same normalization and heuristic cost, sub-270M would require at most 2,961 CCX per pass. The two-body margin is only 0.074442 mHa. This release has been checked on the documented machine. Portability of that margin and bitwise reproducibility on other stacks are untested.

| Salt | Result | Shots | Peak verifier RSS in KiB |
|---|---|---:|---:|
| Empty string | PASS | 79,168 | 971,756 |
| wave10-chem-A | PASS | 79,168 | 971,564 |
| wave10-chem-B | PASS | 79,168 | 971,068 |

All 237,504 shots used Google's default 64 repeats per address. The simulator seeds were derived from the submission digest and different salts. No seed override was supplied. The submission digest is `8a5fc69f1af1ee56ad717f745484f0316179359e68928ce9c1c2d7e4c1bc406d`. The ZIP SHA-256 is `066a12ceaf09189168f58ec28d539eb7924651292a1fa2222dd1f40c44033529`. Each verification used the original project WSL Python and verify.py with SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`. Its argument parser has no worker or thread option. The shell launcher takes `--threads 2`, restricts affinity to CPUs 0 and 1, sets library limits of two threads and imposes a 3 GiB virtual memory limit. Each CLI call ran serially. All official inputs and submission members matched their hashes before and after the runs.

## Numerical construction

The only external chemical data were the packaged FCIDUMP and mandatory fixed shifts. Their respective SHA-256 values are `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` and `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87`. Official loaders check both. The source distribution contains no numerical checkpoint, synthesized gate file, lookup plan, cached space or factorization. The older project notices give historical attribution. None of their numerical controls were loaded.

In an isometric symmetric-pair basis, each row of P represents the orbital projector uuᵀ. Off-diagonal pairs carry a factor of √2. Stack the rows of WᵀP over groups to form Y. Training minimizes the squared Frobenius residual of YᵀY against the shifted 2,926 by 2,926 target M. A pivoted Cholesky expansion, orbital-profile clustering, within-group rotations and a positive projection initialize the wider model. The nine-group continuation goes through 186 × 56, 155 × 52, 139 × 50, 133 × 48 and 129 × 48. Angular training then releases the coefficient signs. The continuous unadjusted error was 12.918775 mHa and the gap-adjusted continuous control measured 13.647447 mHa. Exact continuous one-body eigenvectors were used only for continuous controls.

The ordered binary rotation tree uses a weighted merge cost and prioritizes currently available splits by incoming RMS amplitude. The root and final split measured 1.000 and 0.141461. The forward and reverse chart propagations differentiate the projectors directly. A small straight-through term, a grid attraction penalty and a projected L-BFGS solve are used during a 59-step locking schedule. Both the uncommitted angles and signed weights move. All final words are integers.

The global LSB chain increased the unadjusted two-body error to 26.848 mHa in a short 133-direction screen. The passing code instead imposes three parity checks per batch on the six lowest bits, using binary masks 101010, 110011 and 111100. Within each row, each admissible codeword is scored using angular displacement times incoming amplitude, with already committed coordinates held fixed. The same code constrains the one-body assignment and coordinate updates. A reverse pass chooses a consistent sign for every subtree and clears the high bit, preserving each projector. A second gauge forced bit 6 to equal bit 7 exactly. On the released directions it changed 58,642 words, preserved every LSB, and changed decoded vectors by at most 7.78 × 10⁻¹⁶ up to sign. Its separately proved schedule used 4,680 CCX per pass. Only the cheaper zero-high-bit schedule was admitted for the final three-salt run. Both gauges have mixed rank 39 in each of 13 deltas, or 507 in total. Of 1,241 zero-parent cells in the selected table, 1,212 changed to simplify adjacent deltas. No live cell changed in that step.

The first passing table was banked before the seven-bit experiment. To reduce the copy count, keep the within-group absorbed direction W o fixed, where o is the physical offset. In the QR basis of Pᵀ, remove the rank-one component along the offset and approximate the remaining positive matrix by rank C − 1. Each block update retains the leading positive eigenspace of the current projected residual. Orthogonal alignment reduces the negative mass. The last fit parameterizes weight changes in the complement of the offset and prices the exact L1 normalization with a smooth absolute value. This preserves the one-body matrix and the offset norm. The 46-copy refit trades a higher λ_eff and part of the error margin for 176 fewer heuristic Toffolis. All 75 integer columns are unchanged from the 48-copy build.

## Loader synthesis and proof

Each circuit applies the XOR of the current six-word batch and its predecessor. The first predecessor is zero. In the last batch, slots 3 through 5 must undo the previous words to produce the required zero padding. We include all 48 target bits in the last proof.

On the selected 3+8 split, subtract the zero row and column of each bit's address table to separate pure high and low functions. The 39 independent mixed outputs yield 273 low-output coordinates. A Walsh search over the dual selects paired low directions with a common output fan. Each of the 126 pairs contributes two mixed terms through (y + g)(z + f) over GF(2). The residual pure terms yz and gf are handled by linear fan-out.

The high table has 155 banks. The scheduler uses four nonlinear low functions, a clean product temporary, and up to 64 additional high wires. It synthesizes the first bank subspace from linear and quadratic functions, changes its basis using CNOTs, and releases a pivot using HMR with a quadratic phase repair. A second prefix trial starts at 50 directions with 40 requested bank vectors. Both schedules are derived from the local table. The smaller CCX count is selected independently per loader. The 13 counts in order are 360, 360, 360, 360, 359, 360, 361, 359, 359, 360, 360, 360 and 359.

The checker parses the serialized KMB streams. It represents the 1,237 address values as a bitset and each incoming word bit as an independent Boolean symbol. It prohibits data and phase controls on word wires, verifies restored selection and zero scratch, and verifies that the output equals each original symbol XOR its requested delta. It checks every one of the 4,677 independent measurement phase coefficients for zero. All 13 loaders use at most 128 qubits, zero word controls and zero Z_POW. The checker rejected 20 corruptions per loader, 260 in total, including cancelling forbidden controls and a removed consequential phase correction. These statements apply to all valid addresses. The unused address range is outside the task contract.

## What limited the requested shapes

SpinFreeData_V1 confirmed A = 1,021, k2 = 4, Q = 435 and T_heur = 7,177 at (7,135,58), eight bits, J = 6. The neighboring (7,134,58), (7,135,59) and (6,158,68) all have ten selection bits, k2 = 4 and Q = 435. Their heuristic costs are 7,175, 7,246 and 7,650. See shapes.json. The equality of aggregate copy counts does not fix the quality of the within-group projector spans.

| Diagnostic table | e1 in mHa | e2 in mHa | λ_eff |
|---|---:|---:|---:|
| 7 × 135 × 58, signed continuous control | <0.000001 | 19.504582 | 48.432725 |
| Same dimensions, full eight-bit grid | 12.949611 | 24.873181 | 47.460145 |
| Same dimensions, water level 8.35 | 32.404138 | 41.327343 | 47.451667 |
| Same dimensions, water level 8.0, equal top bits | 49.220012 | 50.164716 | 47.546026 |
| 7 × 135 × 66, full eight-bit grid | 12.549649 | 22.277782 | 46.941670 |
| 9 × 127 × 45, continuous control | <0.000001 | 14.941473 | 46.902326 |
| Same dimensions, seven-bit absolute merge and integer search | 18.862407 | 25.278091 | 47.177004 |
| Same dimensions, seven-bit relative merge and offset retuning | 19.859984 | 24.709323 | 47.906558 |

The 383-rank ten-bit table achieved the requested rank range. Its two selector implementations used 3,364 CCX per pass at 4+6 and 3,421 at 3+7. Even at an assumed λ_eff of 46.90, sub-270M would require at most 3,028 CCX at this shape. At rank 422 the corresponding measured counts were 3,588 and 3,734. The four families passed all 13 full-XOR proofs and 260 negative checks each. They have no qualifying chemical score. The work did not reproduce the dossier's projected costs or accuracy.

At seven bits the original cost model gives Q = 412 and T_heur = 6,422. The search used a soft amplitude-dependent 5–7 bit schedule, projector sensitivity regularization, and then joint signed-weight and angle updates. The hard STE pass used integer forward angles for all coordinates with the identity gradient through rounding. The relative-merge pass tested 120 updates and accepted 10, covering 548 angle edits. A separate integer search screened single and paired edits, tested their exact rank-two residual changes including interactions, refit weights, and measured the assignment, gap and effective normalization at each outer step. Final evaluation used the original evaluate_dfthc_angle_words function. Both seven-bit errors had to be below 20 mHa before compilation. No seven-bit chart passed, so there is no seven-bit loader archive, verifier score or claim against the 243,996,000 reference.

A numerical relaxation allows arbitrary real symmetric copy coefficients within each fixed projector span, removing the PSD and copy-rank restrictions. For orthonormal block bases Vᵣ, the forward operator is A(X) = Σ Vᵣ Xᵣ Vᵣᵀ. With residual E, the minimum squared error is bounded below by ‖E‖² − ‖A*(E)‖²/δ when δ lower-bounds the smallest eigenvalue of the concatenated basis Gram matrix. The implementation uses half the estimated eigenvalue and reports the normal-equation defect. The measured intervals in mHa are 22.80270867–22.80270870 on the full-grid 58-copy table, 20.91702917–20.91702922 on the 66-copy table and 22.33527784–22.33528002 on the lower-error seven-bit table. These are floating-point diagnostics on those specific words and group assignments. They cannot exclude other fitted directions.

## Rebuild and evidence

The Apache-2.0 source includes LICENSE, NOTICE, upstream credits, SPDX identifiers and a PowerShell command in README.md. The complete46.py driver reproduces the release. A separate extraction regenerated the reference, density, training products, first 48-copy submission and every loader before the 46-copy extension finished. The extension used that independent extraction and four additional source scripts. Its 17 comparisons and the initial 27 comparisons all matched, including every member and both complete ZIPs. The final source package contains those exact build files. Supplemental diagnostic programs and instructions were added separately. The clean replay was staged. The optional experiments were not all replayed.

PyTorch allocator limits were set per process, with each at or below 29% of the adapter and the main simultaneous fits budgeted below 45% in aggregate. The largest logged allocator reservation in the selected training path was 1,170,210,816 bytes. GPU allocator values exclude driver and unrelated process memory. The evidence includes GNU time peak RSS, original CLI outputs and salts, pre/post digests, optimization logs, numerical readbacks, symbolic and mutation results, and reproducibility manifests.

An early exploratory parity run failed its internal consistency assertion because ordinary rounding was applied after projection. The code was corrected and the affected output discarded. One later exploratory four-check run ended before writing a table. Its completed replacement reached 20.331280 mHa before gap correction. None of those partial runs was used as an input to the released submission. Competition eligibility and leaderboard placement have not been independently determined.
