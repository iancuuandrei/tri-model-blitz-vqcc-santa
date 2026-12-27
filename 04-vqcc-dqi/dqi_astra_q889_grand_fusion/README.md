# Local DQI verification for RS(4095, 4025)

The selected [decoder](dqi.kmb) scored **313,315,245,505.472** on the unmodified [Google default verification](receipts/measured/official-0.json). It beat 317.51B by 4.194754B. It missed 304.51B by 8.805246B and missed 290B. This is a local result. No leaderboard submission was made.

| Measurement | Result |
|---|---:|
| Q | 889 |
| Executed mean T | 332790.77329101565 |
| Static Toffoli-like gates | 333,424 |
| Repetition multiplier | 1.1912604648115832 |
| Upper failure bound at δ = 2⁻¹²⁸ | 0.0008660587301657926 |
| Value failures, including dirty ancillas | 0 / 102,400 |
| Phase failures | 0 / 102,400 |
| Resource ratio vs archived [sample receipt](receipts/reference.archived.json) | 78.002790909× |

SHA-256 `5b53c3b04bfb035ae08fbf52ed40dd2128c322f84ccc1f7c7e11c72b9bdc7bac`

The [verifier identity](receipts/measured/verifier-run-0.json) records the exact Google Python file and Kickmix extension. Google checked all syndrome and ancilla qubits and the phase. The resource ratio divides 24,439,463,583,672.93 by the measured score. It does not measure CPU time or a Kaggle competition score.

## Sensitivity to the draw

Each Rust prescreen used 102,400 shots. The Google and Rust default runs cover the same shots. The independent total therefore counts the default once.

| Draw | Value failures | Phase failures | Mean T | Score in billions |
|---|---:|---:|---:|---:|
| Default | 0 | 0 | 332790.773291016 | 313.315245505 |
| fusion-proof-A | 0 | 0 | 332790.656767578 | 313.315135801 |
| fusion-proof-B | 0 | 0 | 332790.642294922 | 313.315122176 |

The [three-draw mean](receipts/measured/sweep.json) was 313.315167827B, with 0 observed failures in 307,200 shots (0.000000000%). The observed score range was 313.315122176B to 313.315245505B. These estimates are based on three draws. Exceptional pivot and low-weight cases remain possible.

## Selection

| Source variant | Default failures | Default cost in billions | Three-draw mean in billions |
|---|---:|---:|---:|
| fusion59 | 0 | 313.316126735 | 313.795814738 |
| measured | 0 | 313.315245505 | 313.315167827 |

Both variants retain 52 products, remove four more shared products, and specialize two converter calls to 59 gates. The measured variant also moves a terminal HMR and replaces one CCX by a conditioned CZ. The [selection record](selection.json) requires zero default failures, then prefers a lower three-draw mean. Only the winning file is copied to the root. The [Apache-2.0 source kit](source.zip) generates both variants. A fresh extraction passed the pre-emission checks and a post-compiler fixture. The extraction test stopped at the native launcher, so it did not confirm a second full build.

The [width study](widths.csv) gives a minimum at 889 for these schedules. The 895-qubit circuit cut 690 static gates against the 889-qubit control. Its [short check](receipts/wide/smoke.json) had 0 failures in 4,096 shots. At 895 the width penalty requires 4,447.1 fewer mean gates at fixed R. Other budgets have planner estimates only. No global optimum is asserted.

The 59-gate reciprocal uses 24 helpers, 19 HMR measurements and 99 CZ operations. The 61-gate version uses 18 helpers, 15 HMR measurements and 90 CZ operations. Only the raw correction bits avoid measurements.

At Q = 889 and zero failures, beating 304.51B would require fewer than 323,438.1979 gates per shot, a further reduction greater than 9,352.5754. The [method and rebuild notes](METHOD.md) describe all substitutions and exclusions, including the 948-qubit six-point interpolation schedule and the restricted trace products. The [evidence archive](evidence.zip) collects test receipts and source digests.
