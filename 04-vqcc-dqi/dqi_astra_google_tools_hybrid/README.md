# DQI local verification

The selected member is [dqi.kmb](dqi.kmb), SHA-256 `5cfa785fdfe86aefbd1ea0d0b4310b8e3ea6dfedd7120559998bc906c7e68ff8`. The [official receipt](receipts/hybrid/official-0.json) used the standard 102,400 shots. It measured **313.777579B** at **889 qubits** with mean **333,281.8451 Toffoli-like gates**, 0 value failures and 0 phase failures. The repetition multiplier was 1.191260464812. The archived Google sample scored 24,439.463584B, giving a 77.888× resource ratio. No Kaggle score is claimed.

The strict 317.51B gate passed. The 304.51B and 250B gates were missed. At this width, 304.51B requires a zero-error mean under 323,438.1979, a remaining reduction of more than 9,843.6473 gates per shot.

## Verification by artifact and salt

Each row represents 102,400 shots. A matching Rust run and official run use the same shots for that artifact and salt, so those rows must not be added as independent trials. Each file determines its own random draw. The Rust engine checks two sampled batches against the competition sampler on the first draw. The official verifier and Kickmix are byte-checked against the host hashes. The selection prefers a zero-failure default-salt official run and then minimizes its measured cost.

| Member | Verifier | Salt | Value errors | Phase errors | Mean T | Score in billions |
|---|---|---|---:|---:|---:|---:|
| hybrid | official | Default | 0 | 0 | 333,281.845 | 313.777579 |
| hybrid | official | hybrid-proof-A | 0 | 0 | 333,281.954 | 313.777681 |
| hybrid | official | hybrid-proof-B | 0 | 0 | 333,281.962 | 313.777689 |
| hybrid | engine | Default | 0 | 0 | 333,281.845 | 313.777579 |
| hybrid | engine | hybrid-proof-A | 0 | 0 | 333,281.954 | 313.777681 |
| hybrid | engine | hybrid-proof-B | 0 | 0 | 333,281.962 | 313.777689 |
| early | official | Default | 1 | 0 | 333,226.097 | 315.165920 |
| early | engine | Default | 1 | 0 | 333,226.097 | 315.165920 |
| early | engine | hybrid-proof-A | 0 | 0 | 333,226.072 | 313.725069 |
| early | engine | hybrid-proof-B | 0 | 0 | 333,225.985 | 313.724988 |

- The unmodified official verifier found 0 failures across 307,200 shots on hybrid. Its three-salt mean score was 313.777650B. The pooled one-sided 95% Clopper–Pearson upper bound is 9.752 failures per million under independent sampling. This descriptive interval ignores selection and is separate from the competition penalty.
- The hybrid Rust sweep observed 0 failures in 307,200 shots. The three-draw mean was 313.777650B.
- The early Rust sweep observed 1 failure in 307,200 shots. The three-draw mean was 314.205326B.

Three draws cannot establish universal correctness or a private-salt expectation. This family retains the upstream approximate treatment of rare degenerate cases. Generator variations affect the artifact hash, so small differences across independent draws require caution.

The early variant moved the change of coordinates from node 7 to node 6, saving 28 gates in each direction. Its 333,672 static gates are 12 below the published m4 count. Both post-passes checked that the entire section from the terminal input through its return was byte-identical across the two source builds before applying the same edits. See the [transfer receipt](early/post_0_8/post.json).

The [fixed-input comparison](receipts/paired-1/rank.json) measured an early-minus-hybrid difference of -56.000 T across 32 paired batches. The engine found 0 disagreements. The upstream precondition verdict was `UNDERPOWERED`. The run used one anchor draw and 256 shots per batch. The generic schedule string in the upstream report refers to the 48-draw default.

On a separate [replay of the early default input](receipts/cross-draw.json), the Rust engine used the same 102,400 shots on both circuits. Both circuits failed the value check at zero-based shot index 11,900. There were no phase failures. This establishes that the selected circuit can fail outside its three official draws. The mean gate difference was -56.0000. This diagnostic deliberately fixes the input and carries no official score.

## Selected circuit by stage

Source peak is the maximum live allocation the native builder reported in that stage. QHDL peak comes from the reset-separated intervals on the final circuit, allowing register gaps. Conditional T counts gates carrying a classical guard or lying below a condition block. Those gates are included in static T. Mean charges come from 102,400 shots replayed through Kickmix at the stage boundaries. Total static T is 333,728 over 57,986,724 instructions.

| Stage | Entry | Source peak | QHDL peak | Exit | Static T | Conditional T | Mean T |
|---|---:|---:|---:|---:|---:|---:|---:|
| registers | 0 | 840 | 840 | 840 | 0 | 0 | 0.0000 |
| mask projection | 840 | 840 | 840 | 840 | 0 | 0 | 0.0000 |
| geometry | 840 | 864 | 841 | 864 | 0 | 0 | 0.0000 |
| extract | 864 | 889 | 889 | 865 | 56,563 | 0 | 56,563.0000 |
| terminal | 865 | 889 | 889 | 865 | 6,596 | 0 | 6,596.0000 |
| synthesis | 865 | 889 | 889 | 865 | 27,720 | 0 | 27,720.0000 |
| converter | 865 | 889 | 889 | 865 | 43,422 | 0 | 43,422.0000 |
| chien | 865 | 875 | 875 | 865 | 44,286 | 44,286 | 44,242.5281 |
| converter return | 865 | 889 | 889 | 865 | 48,822 | 2,718 | 48,821.8239 |
| synthesis return | 865 | 889 | 889 | 865 | 36,168 | 132 | 36,165.9440 |
| terminal return | 865 | 889 | 889 | 865 | 8,014 | 448 | 7,706.8113 |
| extract return | 865 | 889 | 889 | 840 | 62,137 | 3,390 | 62,043.7379 |
| mask restore | 840 | 840 | 840 | 840 | 0 | 0 | 0.0000 |

The 17-coefficient coupled border costs 1,218 gates per direction. The two applications saved 420 before cleanup. Replacing the two recovered m4 kernels cost 464 extra gates in the first member. The retained-products pass removed 52 gates and the AND merge removed four. All four measure-out sites identified by QHDL had already been handled by the retained-products pass. Its measure-first scan found no additional unguarded savings inside the stages.

Relative to the published m4 333,684 static gates, this artifact has a net change of +44. The archived m4 draw had three value errors. At zero failures and the archived m4 mean T, the same formula gives 313.736312B. The [archived controls](receipts/archived_controls.json) are separate from the live runs. The lower observed cost relative to that draw comes from the failure penalty. It does not show lower expected cost.

## Width and score

The [planner sweep](hybrid/post_0_8/sweep.csv) evaluates 52 distinct budgets on the hybrid member with zero through 51 extra wires. The minimum prior to gate merging is 889 qubits and 333,732 static gates. Increasing to 890 saved 92 more gates, too few to offset the quadratic width charge. QHDL's reset-aware interval analysis also reaches a lower bound of 889 for the raw schedule. Budgets 885 through 888 remain infeasible for this allocation. No proof covers other schedules. The [interactive chart](resources.html) plots the static cost and the [gate limits](gate_limits.csv) use the exact official repetition factor for fixed failure counts.

The [alternate sweep](early/post_0_8/sweep.csv) also minimized the planned static cost at 889 qubits, with 333,676 gates before merging. The [hybrid forecast](receipts/hybrid/predicted.csv) and [early forecast](receipts/early/predicted.csv) use dqi_fast_rank with the three observed failure counts for each member. They hold conditional charges and merge savings fixed. With these assumptions, the [integer bound](receipts/hybrid/width-proof.json) shows that the cost increases at each of the 51 width increments, even if all conditional gates are free. Only Q = 889 was simulated.

At this width, retaining even all 3,888 remaining duplicate pairs for free would yield 310.117112B on the selected draw. This estimate ignores feasibility and possible overlap with merge savings.

At zero failures, 900² × 315,398 × R gives 304.334146B. For 930² × 210,045 × R the score is 216.413811B. Neither point is a compiled member in this run.

## Reproduction and credits

The [method](METHOD.md) explains the circuit, tests and scope. The [source archive](source.zip) contains the generator snapshot with upstream attribution and no compiled circuit. The [rebuild guide](REBUILD.md) lists the host inputs and Linux commands. Use a fresh extraction. The [evidence archive](evidence.zip) contains the verification receipts, resource ledgers and recorded measurements. The [SHA-256 manifest](SHA256SUMS.txt) covers the selected circuit, source and individual result files.

Syed Asad Ali is the original builder. See [NOTICE](NOTICE), [source pins](provenance.json) and [the upstream acknowledgements](notices/m4.CREDITS.md). All new source is Apache-2.0. Upstream identifies a CC BY 4.0 mathematical seed behind its rank-62 witness. Neither recovered v13 table is shipped in this source kit. No official verifier was edited and no circuit was uploaded.
