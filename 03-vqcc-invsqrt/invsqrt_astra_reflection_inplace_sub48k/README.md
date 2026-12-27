# VQCC inverse square root, n_p = 10

**The score target was missed.** The lowest-cost verified reflection build here uses 47 qubits and 1,322.5 expected Toffolis. Its two-thread vqk score was 72,975.2996 on 3,133,452 shots, one per input. The supplied 51-qubit predecessor measured 88,874.2481 on that screen. Neither reaches 58,597. The 35- and 36-qubit realizations demonstrate in-place feasibility at very high gate counts. A separate 67-qubit circuit meets the Toffoli objective alone. No upload was made.

| Artifact | Q | Expected Toffolis | Paid rotations | vqk score | Failed shots |
|---|---:|---:|---:|---:|---:|
| invsqrt.kmb | 47 | 1,322.5 | 33 | 72,975.2996 | 0 |
| front46.kmb | 46 | 1,357.5 | 33 | 73,032.1348 | 0 |
| front48.kmb | 48 | 1,293 | 33 | 73,111.8066 | 0 |
| lowtof.kmb | 67 | 1,149.5 | 33 | 93,379.7162 | 0 |
| q36.kmb | 36 | 1,525,125.5 | 33 | 54,912,803.7675 | 0 |
| q35.kmb | 35 | 2,264,303.5 | 33 | 79,258,678.1151 | 0 |

The 35-, 36-, 46-, 47- and 48-qubit circuits produce the same 36 control signals on every legal input, with a worst error of 0.9980866508 of tolerance at x = 216. The minimum integer margin of 143,142,035 units occurs at x = 304,162. The direct T and rotation charge together cost 230.16111936 Toffoli equivalents. Each signal word was also computed directly from the arithmetic and the compressed transfer. All of those 25,067,616-byte streams have SHA-256 298617e16d529173e32c7f41ea8eee028085b99834eb8d8b3cd20155900ad045.

The separate Toffoli experiment uses a different word and angle fit. It has a 17,348,404-unit margin and a 244.227045-equivalent phase charge. Its width more than offsets the savings in gate count. See [lowtof.json](lowtof.json).

## Completed official checks

The unmodified Google verifier passed the same 47-qubit binary on three independent salts. The [official summary](official/summary.json) records **601,622,784 shots** and a mean score of **72975.063576**, 14378.063576 points above the 58,597 threshold. The measured mean was 1322.499808 Toffolis including undo. The binary SHA-256 is `75fb3c28ccb69e954201d45cb260d5568ae5e10c2b514510a66313695afef0e5`.

| Receipt | Salt | Shots | Score |
|---|---|---:|---:|
| [PASS](official/pass0.json) | `reflect-aperture-18b5f75e29d7` | 200,540,928 | 72975.0626684 |
| [PASS](official/pass1.json) | `reflect-azimuth-7361bd6204c3` | 200,540,928 | 72975.0473647 |
| [PASS](official/pass2.json) | `reflect-arc-886fb5ac3900` | 200,540,928 | 72975.0806935 |

Each completed run used two workers, 64 shots per x and the same salt-independent binary. Earlier WSL attempts at the third salt ended without a receipt. The final attempt ran all 200,540,928 shots from the start. Only completed receipts contribute to the mean and shot count.

[The source replay](source-replay.json) reproduced all six text and binary circuits byte for byte. After that replay the documentation, audit and reproduction wrappers were updated to include the final receipts and the supplemental center proof. The circuit generators, fit data and emitted circuits are unchanged. The research archive contains the receipts. The source archive contains the code needed to regenerate them.

## What changed

- The earlier generator already reflected n and took the root in place. It spent only two products approximating the correction. Its long-lived cost came from carrying the midpoint, the root or division data, and the normalization flags through the same arithmetic.
- A six-bit fraction, a signed 1/64 offset, a four-level magnitude staircase scaled by the top bits of n and one division guard wire reduce precision overhead. Temporary deletion and algebraic recovery of three high midpoint bits make room for carries. The inverse division reuses two quotient wires. Twenty-seven of the 61 controlled exchanges in the routing network keep a product for measured cleanup.
- The 36-wire version uses two low address bits to recover the entire midpoint from eleven root bits. Nine leading quotient decisions can be omitted. The resulting signed division state fits in 19 bits, next to twelve midpoint bits and four scale bits. Its one free wire suffices for the next update. Two reversible transformations implement the changes of coordinates. Their explicit basis swaps cost 1,177,440 Toffolis across both directions.
- Two or four coarse centers do not give the requested small residual on the entire normalization interval. The error intervals for the tested 10–12-bit truncations are disjoint on explicit pairs of inputs. Integer rounding of the exact radicand loses injectivity in those coarse bins. These facts apply to the stated approximations and do not rule out a different circuit.

[The exact cover proof](METHOD.md#exact-center-limits-on-the-discrete-benchmark) gives optimal radii of 1/3 and 1/5 for two and four centers on the proposed grid. It includes eight-input witnesses for three restricted truncation models. The [rational certificates](centers_exact.json) are independent of the sampled search and LP fits.

## Read the evidence

[METHOD.md](METHOD.md) gives the arithmetic, liveness, gate ledger, proof method and restrictions on the claims. [prototype.json](prototype.json) traces the predecessor. [invsqrt.json](invsqrt.json) and [wires.json](wires.json) trace the 47-qubit circuit. [q36.json](q36.json) gives the 36-wire assignments and per-block prices. [frontier.json](frontier.json) records the verified 46-, 47- and 48-qubit variants.

[vqk.json](vqk.json) and [q36_vqk.json](q36_vqk.json) are the fast screens for the 47- and 36-wire versions. [proof.json](proof.json) and [q36_proof.json](q36_proof.json) are independent sign proofs. [qhdl.json](qhdl.json) covers the 47-qubit circuit and its alternative exchange factorization. The qhdl comparison is sampled. Every listed circuit passed a separate exhaustive sign proof. [q35_proof.json](q35_proof.json) and [q35_vqk.json](q35_vqk.json) cover the narrowest circuit.

The original Google verifier is used on the frozen 47-qubit file. [audit.json](audit.json) counts only completed, hash-matched PASS receipts. One full salt contains 200,540,928 shots. Three total 601,622,784. A partial set is never counted as a three-salt certificate. Only the 47-wire file is used for official verification.

## Reproduction

The generator and analysis are Apache-2.0. See LICENSE and NOTICE. No previously compiled circuit is an input to the build. Extract source.zip into its own empty directory under the same VQCC project's sota_strike folder. The Windows path expects PowerShell 7, native g++ with C++20 and the supplied native Python environment. The compiler model, screens and HiGHS fits run on Windows. Set -Python to change the interpreter path.

    pwsh -NoProfile -File .\reproduce.ps1 -NativeOnly
    pwsh -NoProfile -File .\reproduce.ps1
    pwsh -NoProfile -File .\reproduce.ps1 -Official

The first command builds all six binaries, verifies the gate-level phase coefficients for all inputs and compares the corresponding control streams. The second also runs the external WSL tools. The third adds the three original-verifier checks, in sequence, with two workers each. The two-thread 35- and 36-wire vqk runs can take several minutes. The official verifier can take considerably longer. Completed official receipts are checked and reused only for the same binary and salts.

The optional -Refit switch reruns the sampled grid, truth-table synthesis and native angle fits. Fresh numerical fits go under refitted. Saved angles keep the byte build independent of numerical solver versions. The aggregate research archive adds evidence and the six binaries. The original Kickmix extension, Google judge, vqk and qhdl are external dependencies. No external service or API is used by these scripts.
