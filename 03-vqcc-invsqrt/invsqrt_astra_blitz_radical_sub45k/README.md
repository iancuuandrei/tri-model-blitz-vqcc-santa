# Inverse square root experiment · n_p = 10

**Admission failed on cost.** The best tested circuit scored **88,874.2481** on one vqk shot for every legal input, with zero failed shots. The requested cutoff was 55,000. The supplied V30 benchmark is about 58,597.6. I found no evidence for a podium score or for a lower bound on the competition as a whole.

The standalone research circuit is invsqrt.kmb, released with LICENSE and NOTICE. It implements a new midpoint-reflection recurrence with one division. Its SHA-256 is b64bd5333a7f5b16899a594abcd416df4a65f06cde1c55549909e8e833d81ef6. No submission was uploaded. No candidate met the cost condition for the three official 64-shot salt runs, so zero of those runs were performed.

## Findings

| Approach | Q | Expected Toffolis including undo | Arbitrary rotations | Result |
|---|---:|---:|---:|---|
| A · explicit affine leading phase and 18 residual updates | 123 | 2,413 | 2,081 | 2,245,991 modeled, all x pass |
| B · midpoint reflection, 25 root decisions | 51 | 1,511 | 33 | 88,874.2481 measured, all x pass |
| C · streamed dyadic secants, p = 10 | 30 | 385,893 | 74,687 | 30,552,661 modeled, all x pass |
| D · 27 arbitrary positions on B | 51 | 1,511 | 27 | Infeasible even with refitted weights |

Only B was packed and tested end to end. A uses a fixed integer Walsh expansion, then fits the residual angles. C uses integer per-block coefficients and a HiGHS bound on the worst block. D admits a two-row infeasibility certificate. The results describe these constructions, not optima over their families. I tested the rotation option of D, without building a separate radix-four machine. The selected B uses the midpoint of a bin of n, so it differs from the proposed m = 8 or 9 Taylor truncation around a coarse square root.

The useful new identity is B²/n = 2B − n + (n−B)²/n. A bitwise reflection and a three-term staircase supply the radicand. The root output and its four leftover bits together form the dividend. The approach eliminates a division stage but incurs a 12-wire stored denominator alongside the long root. This is the main width obstacle.

### Selected gate budget

| Stage | Forward | Expected undo | Sum |
|---|---:|---:|---:|
| Normalize | 77 | 65.5 | 142.5 |
| Reflect and correct | 22 | 26.5 | 48.5 |
| Root | 216 | 248 | 464 |
| Divide | 283 | 347 | 630 |
| Shift | 97 | 97 | 194 |
| Emit and locally clean | 32 | 0 | 32 |
| Total | 727 | 784 | 1,511 |

The rotation charge is 231.64731 Toffoli equivalents. The analytic expectation is 88,875.0128. A single exhaustive vqk pass measured 1,510.985006 Toffolis per shot because some gates execute only on a particular measurement result. The static maximum is 1,621. The circuit has 21,092 operations, 33 arbitrary rotations, one T and two Clifford positions.

**Restricted cost obstruction.** Keep these specific ripple rows, require a matching reverse carry traversal, and keep the 29-bit field, 12-bit denominator, four exponent flags and explicit leading dividend wire live together. Even with no extra carry scratch and all normalization, reflection, routing and additional undo work priced at zero, Q is at least 46. The root and division alone require 2(216 + 283) products under that restriction. With 33 rotations and one T, even the most generous possible margin of tol(max x) gives a score above 56,045. Changing the live representation or the row family invalidates the bound.

### Other constraints

- A direct affine parity phase on the coarse root and exponent, required to be independently accurate, needs at least 471 paid controls for m = 7 or 730 for m = 8. At Q = 22 the corresponding rotation-only floors exceed 74,683 and 117,173. Nonlinear controls and joint compensation fall outside that proof.
- For D, x = 3,133,451 and 3,133,452 have the same retained controls. Their target distance is 1,662,858,372 units of 2⁻⁶⁴ turns. Their combined tolerances are 1,242,276,681 units. The best common margin is at most −210,290,845.5. This excludes the tested truncation, including an arbitrary refit of the retained controls.
- The 24-decision reflection code failed its fixed-control LP. The 25- and 26-decision alternatives had positive integer margins after fitting. The first 53-qubit reflection build cost 99,285.4726 and the best 26-decision 51-qubit build measured 89,077.1330. The final choice was based on expected cost before salt sampling.

## Verification and reproduction

1. selected_vqk.json records the two-thread exhaustive check, one shot per x. Maximum error was 0.9989025325 of tolerance at x = 111. The smallest absolute margin was 114,532,828 units at x = 509.
2. selected_proof.json records the independent branch proof over all x, 1,298 measurement variables and 74 conditional replay blocks. Every scratch wire, input bit and measurement coefficient passed. SHA-256 of both the arithmetic control words and the instruction-decoded words was 90349937c5b5104821dac373938a70729bcd8ea7973f944fb2c8fdc983d1169a.
3. qhdl.json compares the selected circuit to a different factorization of its controlled cyclic shifts. Both the zero and randomized runs matched on every x. The 396 changed operations are unconditional. There were no changed conditional targets. This comparison checks routing. The separate proof handles arbitrary measurement branches.
4. METHOD.md contains the equations, circuit semantics, restricted bounds and the scope of each claim. The JSON files preserve angle fits, counts, proof receipts and comparisons.

From the designated Windows directory, run `./reproduce.ps1` in PowerShell with g++ and the specified native Python environment. The quick path reuses the saved angles, rebuilds the binary and rechecks the control words before running vqk and qhdl. Use `./reproduce.ps1 -Refit` for the additional native arithmetic and LP experiments. The verification script uses the supplied relative paths to the WSL Python environment, Kickmix, vqk and qhdl. It caps virtual memory below 3 GiB and uses two vqk threads. `python audit.py` after a full run cross-checks the receipts and writes the research archive. The archive is for reproduction and is not a Kaggle submission bundle.
