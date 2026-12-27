# DQI width, extraction and root search

**No improved circuit qualified.** The most informative result is where the 889th wire is needed. All 27,720 forward synthesis gates occur with 889 wires live under the reset-interval definition. The 33 polynomial steps need 24 helper wires in the present separate-control implementation. The full Chien search peaks at 875. Cutting storage in that search alone cannot lower the global peak.

The new single-place decoder works at the level of field elements. It is too expensive to lower as written. No candidate KMB, new official verification, five-salt certificate or submission was produced. Source and evidence here cover the experiments and the read-only diagnosis of two existing local builds.

## Results worth acting on

* At the default clean error penalty, **879 qubits** is the first width below 304.332B if the gate count stays fixed. At 878 only 1,178.54 extra charged gates fit, about 107 per released qubit. The often quoted 745 is the local break-even price against the original score. It does not preserve the harder target.
* Holding the same 330,220.9681 gates at 865 qubits would yield **294.336B**. Reaching 285B there requires another 10,474.38 gates of savings. At 860 the gap is 6,745.59. Width alone at this gate count first clears 285B at 851.
* Matching just the two reported M28 stage counts for extraction and conversion would project **294.904B** at 889. A hypothetical complete removal of the local return premium projects **292.306B**. Those changes overlap. I did not add their savings.
* The direct 4,096-point additive FFT agreed with 131,072 scalar evaluations. Exhaustive two-parameter classical mask selection saved **28.27** charged gates on average against a nested one-parameter control in 128 trials. The 36,000 target needs a change to the phase calculation itself.
* The repeated-quadratic prototype decoded **576/576** cases, checked every field position and restored the 35 input words in another 1,024 unrestricted trials. The 16 tests at each weight deliberately include the rare weights. They are separate from Google's distribution. The test includes a working fix for the zero-head padding failure and a modular Forney calculation using exponentiation.

## Existing circuit measurements

[Google's evaluation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation) prices this task at R × Q² × mean Toffoli-like gates. The 102,400-shot zero-failure multiplier is 1.1912604648115832. All costs marked B are billions of these units.

| Local source build | SHA-256 | Instructions | Q | Static gates | Gates at 889 |
|---|---|---:|---:|---:|---:|
| Wave 2 | 8f4c802824a7fbb83a2e37cb880c28451377cc7014df7dd49e0125e1233d1991 | 70,005,881 | 889 | 331,662 | 82,788 |
| Wave 3 v1 | 2ce1b507b6514e9b48a4c727b4fc7963f193e63e089a3f1e10592933016699ba | 66,961,995 | 889 | 330,936 | 83,708 |

The archived Wave 3 Google default draw passed with no errors and a cost of 310.895830B. Its three archived Kickmix draws averaged 311.776963B with two value errors in the third draw. The default draw overlaps the Google draw. The three engine draws have 307,200 distinct shots in total. I used the archived receipts and replayed the classical conditions on Windows. The replay has no quantum value or phase simulation. It exactly reconciles the default gate-shot totals, using the Chien residual of 4,116,281,050 CCX and 411,628,105 CCZ. No WSL jobs were started here.

| Stage | Forward charged | Return charged | Return premium | Static gates above 880, both directions |
|---|---:|---:|---:|---:|
| Extraction | 56,407 | 61,485.115 | 5,078.115 | 62,044 |
| Terminal | 6,546 | 7,650.863 | 1,104.863 | 1,327 |
| Synthesis | 27,720 | 36,165.929 | 8,445.929 | 37,456 |
| Conversion | 42,456 | 47,572.199 | 5,116.199 | 48,133 |
| Chien | 44,217.863 | — | — | 0 |

The exact excess on this draw is 19,745.105244. The static excess is 20,392. The difference comes from conditional execution. In synthesis the prefix uses r+2 scalar multiplications per step. The return uses r plus a quadratic quotient. The measured 33 quotients together cost 11,217.929, after subtracting 594 × 42 scalar products. The extra cost is 11,217.929 − 66 × 42. A classical record of a Hadamard measurement only supplies a mask for a phase correction. It does not supply the missing quantum head needed as a control.

## Width evidence

| Static gate count | Above 865 | Above 875 | Above 880 | At 889 |
|---|---:|---:|---:|---:|
| Wave 2 | 260,783 | 180,992 | 145,587 | 82,788 |
| Wave 3 | 260,640 | 180,200 | 148,960 | 83,708 |

The table counts width during an operation. Directly touching a high physical index is a different question. For example, 28,182 Chien gates touch q880 or higher on Wave 3, but none needs 881 live wires. The separate physical-operand counts, gate IDs and interval masks are in the evidence files below.

* [stage_cost.csv](stage_cost.csv) gives every tagged Wave 3 stage, operation indices and thresholds. [charged.json](charged.json) gives the default charge in each stage.
* [wave3_live.csv](wave3_live.csv) and [wave2_live.csv](wave2_live.csv) give every constant-live interval. Intervals are zero-based, end-exclusive. Each hexadecimal bit i denotes q(840+i). The 840 syndrome wires are held throughout. A helper is counted from its first reference to an unconditional HMR or R inclusive, or through its last reference at end of circuit. A guarded reset does not clear a lifetime for all lanes. This exact interval census is conservative about mathematical zeros inside a lifetime.
* [wave3_gates.csv](wave3_gates.csv) and [wave2_gates.csv](wave2_gates.csv) locate every charged instruction with its three quantum operands and guard status. Opcodes 48, 49 and 50 mean CCZ, CCX and CSWAP. The touch tables include Clifford operations and measurements. q865 is the first index outside a budget of 865. The source allocator peak and interval peak can differ on unreferenced allocations.
* [untagged.json](untagged.json) identifies the Wave 2 scan uniquely by 4,026 groups of ten conditioned CCX followed by a conditioned CCZ. Its first and last charged instructions are 36,537,478 and 41,829,051. The only uninterrupted peak-width CCX run exceeding 4,999 gates contains exactly 27,720 gates, from instruction 26,258,687 through 31,058,439. That matches the synthesis shape. Wave 2 has no stage tags, so finer source boundaries are not asserted for that file.
* [METHOD.md](METHOD.md) gives the width argument, new decoder, arithmetic searches, bounds and their scope. [SOURCES.md](SOURCES.md) identifies the five source revisions and external comparison evidence. [results.json](results.json) has the score budgets and comparisons.

## Reproduction on Windows

Run PowerShell 7 from this folder or from a new extraction of source.zip. The script assumes MinGW g++ with C++20 and the arena Windows Python with NumPy and python-sat. Use the Python parameter to select an equivalent environment. Assertions must stay enabled.

~~~powershell
.\reproduce.ps1
~~~

This builds and tests the independent arithmetic models, the field and width certificates and the mask search. A fresh extraction needs no circuit files for those experiments. If the evidence CSVs are in this directory it also reconstructs the aggregated tables. To reproduce the read-only profiles from the original local files, keep the same sibling directory layout, install Rust, and use the following command.

~~~powershell
.\reproduce.ps1 -ProfileBaselines
~~~

The optional profile expects the two sibling circuit paths in profile.py plus the Wave 3 resource ledger and official default receipt in audit_cost.py. The engine RNG used for the counter and the two QHDL readers are included as source, with notices. The optional profile path never compiles a submission from a netlist. The archives exclude KMB, KMX, compiled executables, simulator libraries and the temporary control programs. The research source archive is not a submission source bundle.