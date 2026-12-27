# Building the FeMoCo submission

The generator is original Apache-2.0 code. It reads the supplied competition sample as the initialization for the real FeMoCo optimization. It uses the official FCIDUMP reader, fixed shifts, scoring arithmetic and kickmix writer from the provided archive. No model weights, additional chemistry datasets or external services are required. The sample and competition runtime remain external to the generator license. Prize eligibility is a decision for the organizer.

## Reproducing the numerical work

The saved fits came from Windows Python 3.13.7 with NumPy 2.4.4 and SciPy 1.18.1, with one BLAS thread. Start in this directory and run each command in its own PowerShell process. The fit commands replace their named checkpoints. Use a fresh copy of the island at the same directory depth for a separate experiment.

```powershell
pwsh -NoProfile -File train.ps1 data
pwsh -NoProfile -File train.ps1 pair
pwsh -NoProfile -File train.ps1 quartet
pwsh -NoProfile -File train.ps1 compact
pwsh -NoProfile -File train.ps1 audit
pwsh -NoProfile -File train.ps1 measure
```

The same scripts can be run in WSL using `bash island.sh reference_data.py`, `bash island.sh search.py`, `bash island.sh champion.py` and `bash island.sh champion.py --compact`. Different linear algebra libraries can change ties, signs, assignments and final hashes. To reproduce the recorded binaries directly use the saved checkpoints. The input archive is never overwritten.

## Compiling and scoring

In WSL, from this directory, the launcher selects the supplied Python 3.13 virtual environment and disables bytecode writes. Each build requires an empty destination. These commands create separate copies and score the actual files with the original verifier at default settings. Use the designs listed as verified in README.md.

```bash
bash island.sh build.py pair --out replay_pair
bash island.sh score replay_pair replay_pair.json
bash island.sh build.py quartet --out replay_quad
bash island.sh score replay_quad replay_quad.json
bash island.sh build.py compact --out replay_compact
bash island.sh score replay_compact replay_compact.json
bash island.sh score ../../data/official/sample_submission/dfthcsos replay_sample.json
```

The official CLI receives only the run directory. Each directory contains one six-array NPZ and all consecutively numbered KMB files. For receipt regeneration the recorded paths are `baseline.json`, `verified.json`, `verified_quad.json` and, when present, `verified_compact.json`. Use `pwsh -NoProfile -File train.ps1 receipts` to validate the results and regenerate the JSON. The simulator is a Linux extension.

## Numerical optimization

1. **Packed chemistry.** Each symmetric orbital pair is stored once. Multiplying off-diagonals by √2 makes the packed Euclidean metric equal to the full Frobenius metric. The checked reference tensor is shifted by (S ⊗ I + I ⊗ S)/2. The reference loader supplies the prescribed float32 integrals and the shift is rounded through the official helper. Neither shift changes during the search.
2. **Rank selection.** For a group with unit orbital rows U, let P contain the packed outer products and let X = wᵀP. The eigenvectors of wᵀ(PPᵀ)w rank the copies by their contribution in the physical projector metric. A threshold and a maximum count give group-dependent initial ranks. An orthogonal Procrustes fit aligns them with the sparse sample coefficients. The stored arrays are rectangular. The initial ranks describe the projection before refinement and do not claim a final numerical rank for every group.
3. **Leaf sensitivity.** With p the selected projector, deleting a leaf changes the pair matrix by p yᵀ + y pᵀ. Here y is the weighted combination of projectors from the corresponding row of w wᵀ with half its diagonal contribution subtracted. This gives an exact single-deletion norm. The angular weight uses the norm of the full row combination. We checked simultaneous cutoffs against the whole reference tensor. The selected design retains 65 groups of 60 leaves. The lowest observed error for uniform B=59 in the direct cutoff test was already 62.25 mHa. Removing the lightest group gave 28.51 mHa. Zeroing individual rows does not reduce the official address count.
4. **Quantized factor refit.** For D = XᵀX − V, the gradient of ‖D‖²/4 in one group is P D Xᵀ. Regularized left and right Gram inverses precondition the direction. A weighted soft threshold shrinks coefficients. A quartic line search evaluates the complete residual for X + α ΔX using the linear and quadratic changes in its Gram matrix. This corrects the actual decoded vectors, with no sampling of integrals.
5. **Normalization.** Apply Cayley steps on the orthogonal group followed by Jacobi searches over coefficient zero crossings. Rotate the shifted identity column with w. This preserves the Gram tensor, the one-body contraction and the offset norm during each rotation. Then tune the identity offsets by a smooth L-BFGS objective and evaluate the exact nonsmooth score. A small global scale change targets a gap near 3.9158 while checking both the residual and strict floor. The verifier still uses the supplied fixed S and beta_1.
6. **One-body reconstruction.** Rebuild the one-body operator from the quantized two-body coordinates. Match its eigenvectors to the available modular angle slots by a minimum-cost assignment and check the reconstructed operator by absolute-overlap assignment. All final claims use the angles actually recovered by the official verifier.

## From angles to reversible circuits

A Givens split is eliminated from the leaves upwards. Its angle can be reduced modulo π by sending the sign to the parent. A sign reaching the root cancels in the rank-one projector. Consequently every physical 12-bit word in the quartet design has a zero high bit. This still leaves the full 12-bit angular resolution.

The high two address bits select one of four 1,024-row faces. A reversible complement of the ten low bits on face 3 aligns the unused addresses with the one-body range. Permutations preserve each 60-row group and move its coefficients with its leaves. A matching step uses the cost of jointly rounding the low bits. At each tree edge the compiler enumerates 16 candidate residues and minimizes angular distortion weighted by both incoming amplitude and leaf sensitivity. Relative to the base face, the other three faces share 2, 2 and 4 low bits respectively. The physical registers stay at 12 bits. The four-address constraints are asserted before synthesis.

The Gray-code tour visits all low addresses. The cost of an edge is the Hamming distance between tuples of the differential words. Local swaps optimize the complete cycle, subject to all group boundaries. Tour length is a diagnostic, with no direct charge in the score. Only zero incoming amplitude on the quantized grid permits a free angle. Filling those coordinates from the base face preserves the modular restrictions. The generator checks exact equality of the canonical decoded vectors before and after completion.

For each three-word batch the low table g is loaded into the dirty public target. Three clean derivative banks hold the differences from g. They need 3 × (9 + 9 + 7) = 75 wires. The compiler shares positive-polarity Reed–Muller monomials across all outputs and the derivative banks. With 12 selection wires and 36 word wires this leaves five temporary wires. Traversing the largest next axis first lets the last child release its parent immediately. A released parent leaves a measured phase polynomial, repaired alongside the measured derivative banks. Each monomial factors across two disjoint five-bit groups. Keep the low half-products and walk the other half depth first, applying classically conditioned NEG, Z and CZ corrections. The selection transformation is reversed before returning.

The quartet accounting per circuit is 1,013 nonlinear monomials, 75 derivative applications, 52 half-products, three branch predicates and two address reflections. All 1,145 Toffoli-like gates are unconditional. A direct ladder with recomputation took 1,191 gates on the same fit. The verifier charges each circuit twice. The pair control instead folds only the top bit and uses five words per batch.

The independent checker represents all 4,096 addresses by bitsets, propagates formal arbitrary target bits through the linear gates, and rejects any nonlinear control that depends on a dirty word. Each HMR phase coefficient must vanish independently before its classical bit is reused or the circuit ends. All targets are compared with the required XOR on the 3,976 valid addresses. All addresses are checked for clean workspace, phase and selection. This checks the emitted text. The official simulator separately reloads the actual KMB files with 64 shots per address, forward and reverse.

## Scope of the result

The search is a finite collection of physically checked fits and circuit designs. It establishes no global optimum. Two eight-face bit allocations that fit the workspace exceeded 64 mHa before refitting. Ordinary 11-bit rounding gave 25.04 mHa. The successful quartet design derives most of its gate improvement from coordinated modular rounding and sharing lookups across four addresses. Free angles alone were scarce in the original dense data. The Frobenius limits apply to the reconstructed coefficients. The benchmark score does not certify an end-to-end molecular energy error or wall-clock quantum execution speed.
