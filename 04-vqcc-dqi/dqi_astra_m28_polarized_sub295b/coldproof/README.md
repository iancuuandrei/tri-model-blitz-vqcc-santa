# VQCC Benchmark II at 889 qubits

A source-built Reed–Solomon phase oracle for the 4,095-position DQI benchmark.

| Resource | Value |
|---|---:|
| Peak qubits | 889 |
| Static Toffoli-like gates | 329,929 |
| Stream operations | 66,851,953 |
| Static gates removed from V2 | 636 |
| SHA-256 | 57067af57251a87fc0b8d9fc03d846c52957050cfbffe5c56bf0e360553389b9 |

Run the native build in REBUILD.md to compile from the included source. The build needs no Kaggle files or WSL. The independent verification step uses the competition installation.

The final circuit comes from stack/local/merged.kmb in a fresh build. The static counts for extraction including the terminal, synthesis, conversion and Chien are 131,949, 63,888, 89,806 and 44,286. The changes removed 231 from the first group and 405 from the third. The targets of 122,000 and 82,500 remain open.

Use REBUILD.md for the commands and METHOD.md for the exact gate accounting, coordinate changes, comparison limits and unsuccessful transfers. SOURCES.json pins the reviewed source material. The Apache 2.0 license and upstream notices are included. The archive is a decoder source release. It contains no competition submission, credential, precompiled circuit or leaderboard upload code.

The complete draws, error counts, cost and rebuild evidence are kept separately. A static Toffoli count alone cannot establish the score. Exceptional projective pivots and tail classes can cause failures. The same circuit and salt in the two verifiers denote the same shots.

