# DQI Wave 10 at 889 qubits

The selected circuit averaged **308.761546807 billion** in three unmodified Google verifier runs, 0.297574971 billion below the supplied 309.059121778 billion champion. Its default draw scored **307.888997495 billion**. The official mean is 4.429546807 billion above the supplied 304.332 billion public reference and 13.761546807 billion above the 295 billion goal. The 292 and 280 billion stretch goals remain open. No leaderboard access or upload was performed. The speedup is 79.1532× against the dossier's 24,439.463583673 billion baseline.

The circuit has 327,918 static Toffoli-like gates, 67,780,395 operations and a measured peak of 889 qubits. Mean charged gates fell from 328,270.090921 to 327,027.269085, a saving of **1,242.821836 per shot**. Even with a zero-error draw at that mean, the score would be 307.889032160 billion. At zero errors, the 304.332 and 295 billion milestones need approximately 3,778.14 and 13,690.21 further charged gates saved per shot.

## Verification

| Implementation | Salt | Shots | Value or scratch errors | Phase errors | Charged mean | Score in billions |
|---|---|---:|---:|---:|---:|---:|
| Google | default | 102,400 | 0 | 0 | 327,027.232266 | 307.888997495 |
| Google | wave10-dqi-A | 102,400 | 0 | 0 | 327,027.196455 | 307.888963781 |
| Google | wave10-dqi-B | 102,400 | 2 | 0 | 327,027.378535 | 310.506679145 |
| **Google mean** | 3 draws | **307,200** | **2** | **0** | **327,027.269085** | **308.761546807** |
| Native | default | 102,400 | 0 | 0 | 327,027.232266 | 307.888997495 |
| Native | wave10-dqi-A | 102,400 | 0 | 0 | 327,027.196455 | 307.888963781 |
| Native | wave10-dqi-B | 102,400 | 2 | 0 | 327,027.378535 | 310.506679145 |
| Native | wave10-dqi-C | 102,400 | 0 | 0 | 327,027.022207 | 307.888799730 |
| Native | wave10-dqi-D | 102,400 | 0 | 0 | 327,027.124863 | 307.888896378 |
| **Native mean** | 5 draws | **512,000** | **2** | **0** | **327,027.190865** | **308.412467306** |

All three Google receipts returned PASS. The first three engine receipts agree with Google on counts, errors, score and the circuit hash. An independent 72-digit binomial-tail calculation and gate recount reproduced every score within one score unit. These draws overlap. There were 512,000 distinct benchmark shots for this circuit. The score is the arithmetic mean of per-draw scores. Each draw uses its own 102,400-shot Clopper–Pearson bound, so the score penalty is never calculated by pooling the samples. A value error includes changed syndrome bits or nonzero scratch. Phase is checked on value-correct shots only.

The native tests ran on the Windows AVX-512 engine with two threads. The official runs used the supplied WSL Python and the original verify function with max_workers=2. The systemd scope was bound to two CPUs, with a 3,520 MiB hard memory limit and swap disabled. Its peak was 2,751,733,760 bytes. Large C++ allocations used the inherited process-local file backing. The Google verifier and Kickmix module were hash-checked. The independent fixed-weight smoke test passed 4,608 additional cases. The three Google runs used the empty salt followed by wave10-dqi-A and wave10-dqi-B. The original Google verify function ran under /mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python.

## Charged gates by stage

| Stage | Champion | Selected | Saved | Selected static | Peak Q |
|---|---:|---:|---:|---:|---:|
| Extract | 56,249.000 | 55,648.000 | 601.000 | 55,648 | 889 |
| Terminal | 6,420.000 | 6,355.000 | 65.000 | 6,355 | 889 |
| Synthesis | 27,720.000 | 27,720.000 | 0.000 | 27,720 | 889 |
| Converter | 42,006.000 | 42,002.000 | 4.000 | 42,002 | 889 |
| Chien | 44,021.793 | 43,993.784 | 28.008 | 44,031 | 889 |
| Converter return | 47,223.200 | 47,221.231 | 1.968 | 47,404 | 889 |
| Synthesis return | 36,165.941 | 36,165.934 | 0.007 | 36,168 | 889 |
| Terminal return | 7,472.878 | 7,366.998 | 105.880 | 7,757 | 889 |
| Extract return | 60,991.280 | 60,554.322 | 436.959 | 60,833 | 889 |
| Total | 328,270.091 | 327,027.269 | 1,242.822 | 327,918 | 889 |

Positive savings mean fewer gates. Each column uses the relevant official draw set, so negligible differences on unchanged code reflect different random samples. The classical guard replay computes conditional charges. The Chien line is the checked residual of the simulator's shot totals. See the stage CSV files for all individual draws and unrounded values.

## What changed

* The new four-step extraction expands the derivative through A₂ and interpolates a cubic at four points. The second carry can be erased before a reciprocal and recovered with four extension products. The block peaks at 888 qubits, including the 24 carry wires and a 24-wire allocation. The node-one and node-two carry erasures precede the second reciprocal, extending the wide extraction calls through node two. The independent direct-recurrence check covered 4,096 cases, 14 nodes and three measurement seeds.
* The search found a **17-AND GF(64) inverse**. The implementation uses six norm products, three GF(8) inverse gates, and eight mixed products. All 64 inputs and all 4,096 inputs of the 57-gate 12-bit lift passed on three simulator seeds. All 16,777,216 pairs of 12-bit halves passed the standalone 24-bit reciprocal round trip. All 24 midpoint bits and the clean scratch were checked. Measurement outcomes were sampled.
* The 17-gate circuit uses 13 additional wires including its six-bit output. The selected schedule fits it at eleven sites. The narrower synthesis and quotient calls retain their existing implementation. The 33 synthesis closings and 32 streamed quotient phases remain intact. The wide inverse tests are linked to the release by source and function hashes in stage_limits.json. Both terminal division paths passed an extra 16,777,216 cases each. Each quotient position saw all 16,773,120 numerator and nonzero denominator pairs and the defined all-zero division case. The test varied the neighbor and used sampled measurement tapes. It does not enumerate all four-word inputs.
* The terminal holds the pivot, shares zero tests and keeps both class flags across the reciprocal. A narrower ripple ladder frees one wire. Its zero predicate passed all 16,777,216 inputs.
* The tower order gives 265 relations on the full nonzero field. The oracle omits 69 mask pivots. Moving the gauge, subspace polynomials and butterfly offsets together gives **255** closures on the actual 4,026 tested points versus 227 before. The earlier merged Hermite frame and label randomization were already present. The converter saved only about six charged gates per shot from the new wide inverse.

The release extends the reversible random cyclic shift from eight to twelve bits. This covers all 4,095 shifts, one with two representatives. It leaves the population law unchanged on uniform error positions and cannot guarantee fewer errors on a new sample. The eight-bit and twelve-bit versions both had two errors on the five draws. They fall on separate draws in the former and the same draw in the latter. The per-draw confidence penalty is nonlinear. This explains the score difference between them. Their static gate counts are identical. The comparison used the same salt names but different digest-derived inputs. The relabeling proof verified the linear maps for all 24 signed generator steps and 16,773,120 cyclic position round trips across the 4,096 branches.

## All five-draw screens

| Change | Static gates | Charged mean | Value errors | Phase errors | Mean score in billions |
|---|---:|---:|---:|---:|---:|
| Tower scan, first carry and F8 | 328,967 | 328,138.0555 | 1 | 0 | 309.218578725 |
| 17-AND inverse and retained flags | 328,911 | 328,082.1516 | 0 | 0 | 308.882180970 |
| Four-step interpolation | 328,116 | 327,225.1748 | 3 | 0 | 308.924284274 |
| Factored carry, 8 shift bits | 327,918 | 327,027.1510 | 2 | 0 | 308.454530587 |
| **Factored carry, 12 shift bits** | 327,918 | 327,027.1909 | 2 | 0 | 308.412467306 |

All full builds are listed. Each circuit hash produces a different set of test inputs. Additional diagnostic replays used the same failed batches across schedules. The inherited champion also failed the six examples collected from the initial carry and four-step experiments. The twelve-bit release passed five of those six examples. Its two failed examples had error weights 27 and 32. The supplied champion passed both in the matched replay. All eight replays were selected after observing errors. They establish that the schedules can fail on different inputs and give no estimate of the population failure rate. The 308.882181 billion build had the best error-free native screen and remains an engine-only fallback. Only the two best five-draw scores went to final Google verification. The twelve-bit build was selected by its lower averages on both implementations under the allowed small-error rule. Its wave10-dqi-B draw individually scored worse than the original mean.

## Limits of the other approaches

The six-point schedule streamed two interpolation values at a time because PB₂ was still live. The implementation fit at 888 qubits and passed the independent recurrence check. Including both carry operations, it cost 6,558 gates versus 2,778 in the corresponding four-step block test. Moving B₂ out of the remaining recurrence would save only 1,018 per traversal at the 14 locations, plus 42 in the terminal. The test prices this scheduling choice only. A simultaneous six-value layout remains open.

The local overwrite of PB₂ by two fixed scalar samples has a specific obstruction. In the five-half-step expression the coefficient of x₂(PB₂,z) is (q₀ + p A)(q₁ + B C) + q₁ p C. For every pair of the six scalar interpolation points, the evidence gives nonzero head values making both coefficients vanish, with both earlier unit factors nonzero. The two samples then contain no PB₂ information. This rules out that overwrite when no other live word yet depends on PB₂. A coupled layout that stores PB₂ information elsewhere could evade the obstruction.

The 17-AND inverse is optimal within the tested fixed final layer. There are six independent target coordinates modulo the 15 fixed signals. Seven new products would permit at most one independent residual direction. Across 178,940,587 binary planes, the zero-residue class gave rank zero and no single nonzero class gave more than three independent within-class differences. The eight-product witness therefore attains the minimum in that family. The 48 exported product choices were checked by subset dynamic programming over all 1,935,360 implied orders. Even without retaining the original input, their minimum peak linear state has dimension 15, exceeding the 12 wires available to the six-helper in-place calls. The implementation uses 11 wide invocations and retains 175 deferred and 14 child-preserving calls at 21 gates each. The result leaves other factorizations and recomputation schedules open.

The direct one-sided inverse Bezout prototype uses an extended Euclidean cofactor and a 33-entry Hankel sequence. It verified 2,046 right-hand sides from 1,023 nonsingular degree-17 cases. One singular case was excluded. Its typical schedule uses 1,098 scalar products, already 46,116 gates at 42 each before charging inverses, cleanup, borders and Hermite cells. This implementation was not integrated.

Two deterministic C++ walks tried 9.5 million iterations per target, including mixed forms and temporary rank increases. The first ran 3.5 million iterations with up to three extra gates and the second ran six million with up to five. The best complete kernels remained at 62 for (xy, xy²) and 42 for xy. Both were checked on all 16,777,216 inputs. A mixed cross-rank without the pure quadratic corrections does not supply a valid circuit. These searches give no unrestricted optimality proof.

The emitted code has 360 aligned half steps across the two directions. Each uses two paired kernels plus a 42-gate multiplier. Each gate removed from the paired kernel would therefore remove 720 raw gates if the same embedding and width hold. The six-point and four-step optimizations change the number of such sites, so projections from other schedules cannot be added directly. Even an otherwise unchanged 46-gate paired kernel would project to about 297.04 billion at zero errors. The evidence includes the assumptions and unrounded projections separately from the verified scores.

## Reproduction

Extract source.zip to an empty directory and follow its README. The isolated run verified every archived input, generated the decoder from source and compared its complete resource ledger and all binary bytes. The release includes the Apache-2.0 license, notices, provenance and SPDX identifiers. The source archive contains no compiled competition circuits. The optional experiments are in research/wave10. The receipt archive contains the per-draw reports, screen history, resource ledgers, isolated comparison, call counts and kernel evidence.

| Artifact | SHA-256 |
|---|---|
| Circuit (600,056,658 bytes) | `164f700eac81b46da8ef1086d3b179b616059a2e7f166a0b2dc814e94e2c19bf` |
| Source archive | `bbdf6669480f3d0598711ab3cb34d77efe8c9527bd897b15bd84229e283ca53d` |
| Official verifier | `f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65` |
| Official module | `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` |
