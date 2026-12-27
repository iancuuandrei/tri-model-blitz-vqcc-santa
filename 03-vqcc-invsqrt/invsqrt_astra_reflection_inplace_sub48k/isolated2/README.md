# VQCC inverse square root, n_p = 10

**The score target was missed.** The lowest-cost verified reflection build here uses 47 qubits and 1,322.5 expected Toffolis. Its two-thread vqk score was 72,975.2996 on 3,133,452 shots, one per input. The supplied 51-qubit predecessor measured 88,874.2481 on that screen. Neither reaches 58,597. The 36-qubit realization is a separate proof of feasibility with a very high gate count. No upload was made.

| Artifact | Q | Expected Toffolis | Paid rotations | vqk score | Failed shots |
|---|---:|---:|---:|---:|---:|
| invsqrt.kmb | 47 | 1,322.5 | 33 | 72,975.2996 | 0 |
| q36.kmb | 36 | 1,525,125.5 | 33 | 54,912,803.7675 | 0 |

Both gatesets produce the same 36 control signals on every legal input, with a worst error of 0.9980866508 of tolerance at x = 216. The minimum integer margin of 143,142,035 units occurs at x = 304,162. The direct T and rotation charge together cost 230.16111936 Toffoli equivalents. Each signal word was also computed directly from the arithmetic and the compressed transfer. All four 25,067,616-byte streams have SHA-256 298617e16d529173e32c7f41ea8eee028085b99834eb8d8b3cd20155900ad045.

## What changed

- The earlier generator already reflected n and took the root in place. It spent only two products approximating the correction. Its long-lived cost came from carrying the midpoint, the root or division data, and the normalization flags through the same arithmetic.
- A six-bit fraction, a signed 1/64 offset, a four-level correction and one division guard wire reduce precision overhead. Temporary deletion and algebraic recovery of three high midpoint bits make room for carries. The inverse division reuses two quotient wires. Twenty-seven of the 61 controlled exchanges in the routing network keep a product for measured cleanup.
- The 36-wire version uses two low address bits to recover the entire midpoint from eleven root bits. Nine leading quotient decisions can be omitted. The resulting signed division state fits in 19 bits, next to twelve midpoint bits and four scale bits. Its one free wire suffices for the next update. Two reversible transformations implement the changes of coordinates. Their explicit basis swaps cost 1,177,440 Toffolis across both directions.
- Two or four coarse centers do not give the requested small residual on the entire normalization interval. The error intervals for the tested 10–12-bit truncations are disjoint on explicit pairs of inputs. Integer rounding of the exact radicand loses injectivity in those coarse bins. These facts apply to the stated approximations and do not rule out a different circuit.

## Read the evidence

[METHOD.md](METHOD.md) gives the arithmetic, liveness, gate ledger, proof method and restrictions on the claims. [prototype.json](prototype.json) traces the predecessor. [invsqrt.json](invsqrt.json) and [wires.json](wires.json) trace the 47-qubit circuit. [q36.json](q36.json) gives the 36-wire assignments and per-block prices. [frontier.json](frontier.json) records the verified 46-, 47- and 48-qubit variants.

[vqk.json](vqk.json) and [q36_vqk.json](q36_vqk.json) are the two fast screens. [proof.json](proof.json) and [q36_proof.json](q36_proof.json) are independent sign proofs. [qhdl.json](qhdl.json) covers the 47-qubit circuit and its alternative exchange factorization. The qhdl comparison is sampled. The separate exhaustive sign proofs cover all measurement outcomes on both gate sequences.

The original Google verifier is used on the frozen 47-qubit file. [audit.json](audit.json) counts only completed, hash-matched PASS receipts. One full salt contains 200,540,928 shots. Three total 601,622,784. A partial set is never counted as a three-salt certificate. The 36-wire file has no official run.

## Reproduction

The generator and analysis are Apache-2.0. See LICENSE and NOTICE. No previously compiled circuit is an input to the build. Extract source.zip into its own empty directory under the same VQCC project's sota_strike folder. The Windows path expects PowerShell 7, native g++ with C++20 and the supplied native Python environment. The compiler model, screens and HiGHS fits run on Windows. Set -Python to change the interpreter path.

    pwsh -NoProfile -File .\reproduce.ps1 -NativeOnly
    pwsh -NoProfile -File .\reproduce.ps1
    pwsh -NoProfile -File .\reproduce.ps1 -Official

The first command builds both binaries, verifies the gate-level phase coefficients for all inputs and compares the four control streams. The second also runs the external WSL tools. The third adds the three original-verifier checks, in sequence, with two workers each. The two-thread q36 vqk run can take several minutes. The official verifier can take considerably longer. Completed official receipts are checked and reused only for the same binary and salts.

The optional -Refit switch reruns the sampled grid, truth-table synthesis and native angle fits. Fresh numerical fits go under refitted. Saved angles keep the byte build independent of numerical solver versions. The aggregate research archive adds evidence and the two binaries. The original Kickmix extension, Google judge, vqk and qhdl are external dependencies. No external service or API is used by these scripts.
