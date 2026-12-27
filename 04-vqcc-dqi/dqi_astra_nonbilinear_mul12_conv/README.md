# DQI benchmark II at 889 qubits

**The 304.332B and 300B targets remain unmet.** The paired border reduces the three-draw score from 310.478963391B to 310.394135602B. It saves 90 static Toffolis. All other static stage counts are unchanged. Nothing was uploaded.

The final dqi.kmb has 66,860,092 operations, 330,475 static Toffolis and 329,688.088574 mean charged Toffolis. Its independently regenerated copy has the same SHA-256 digest, b8f18d1a7b9247cafe3a6f90808fcd7e037ceafd2aae5f83a380d621e6e07cbb. The full original baseline also rebuilt with its expected digest, 40d85f50b6e698d89e53ce8e4f9f5f16c10e8b88fa5b1d75995bdf4c0d31ad47.

All three serial Google draws passed with two workers, zero value errors and zero phase errors in 307,200 shots. The highest recorded verification cgroup peak was 2.774 GiB. Every official score and nonlinear gate count matches the corresponding native Rust result. WSL stopped after writing draw 0. Its group peak survives, but its process timing report is unavailable. The remaining draws were run in separate capped sessions.

The Windows Rust engine passed 307,200 shots with no value or phase errors. Native kmbsim additionally passed 307,200 full-draw shots and a separate 256-shot smoke check per draw. These tests are separate uses of the same three input distributions and must not be added as independent statistical evidence. There is no claim of correctness for every syndrome of the inherited decoder.

| Draw | Salt | Mean T | Score in billions | Google |
|---:|---|---:|---:|---|
| 0 | empty | 329688.038632813 | 310.394088583 | PASS |
| 1 | fusion-proof-A | 329688.104248047 | 310.394150358 | PASS |
| 2 | fusion-proof-B | 329688.122841797 | 310.394167864 | PASS |

## What changed

The mixed CRT multiplier has 25 cross ANDs and 17 unary ANDs on each argument. For two scalars times 17 words its cost is 1,173 CCX with no auxiliary wire or phase cleanup. The previous kernel took 1,218 per traversal. Full normal forms prove the dirty-register circuit and adjoint on all 636 wires. Native long division checks all 16,777,216 field input pairs. The 42-AND standalone multiplier remains in use.

The two converter stages together now charge 89,938.176374 T, compared with 90,028.207100 before. The converter target of 78,000 is still 11,938.176 away. At the observed zero-error factor, beating 304.332B requires a further reduction greater than 6,438.955 mean T and beating 300B requires more than 11,040.230.

| Stage | Before static | After static | Before mean | After mean | Change in mean |
|---|---:|---:|---:|---:|---:|
| extract | 56207 | 56207 | 56207.000000 | 56207.000000 | +0.000000 |
| terminal | 6546 | 6546 | 6546.000000 | 6546.000000 | +0.000000 |
| synthesis | 27720 | 27720 | 27720.000000 | 27720.000000 | +0.000000 |
| converter | 42456 | 42411 | 42456.000000 | 42411.000000 | -45.000000 |
| chien | 44286 | 44286 | 44217.834375 | 44217.842038 | +0.007663 |
| converter_return | 47755 | 47710 | 47572.207100 | 47527.176374 | -45.030726 |
| synthesis_return | 36168 | 36168 | 36165.928346 | 36165.936823 | +0.008477 |
| terminal_return | 8019 | 8019 | 7639.886686 | 7639.876882 | -0.009805 |
| extract_return | 61408 | 61408 | 61253.332712 | 61253.256458 | -0.076253 |

The small changes outside the border come from the circuit-hash-dependent sampling and HMR streams. The three baseline Rust receipts are used for matched stage accounting. Only the reference default Google receipt is required as a baseline cross-check.

## Evidence and bounds

* CONVERTER.md, charges70.csv, charges67.csv and stage-delta.csv give the mathematical operations and their physical gate counts on each draw. The raw entry trace is in stack/events.json or evidence/events.json in the source archive.
* PROOFS.md proves 17 ANDs are optimal for each of the two chosen unary maps in one nonlinear layer. General polarized rank lies between 22 and 25. The exact GF64 restriction and lift rule out rank 24 in both tested Frobenius families, including binary rank-two blocks with no GF4-linearity requirement.
* The 41-AND mixed, 41-AND depth-two, 24- and 22-term polarized, and 83-AND paired queries ended UNKNOWN under conflict budgets. No general exclusion follows. No new standalone 41-AND multiplier was found. All 23 completions in the two restricted orbit searches failed a separate check on the full multiplication tensor. The lift solver recovered all 514 planted positive controls.
* The first official attempt used an unnecessarily restrictive virtual-address limit and the next attempt reached the cgroup memory ceiling. Failed attempts carry no admission weight. The final bounded runner uses disk-backed allocator pages with the original verifier and Kickmix binaries.
* REBUILD-NATIVE.md documents the dependencies, clean build, native tests and official verification. The local source archive contains the implementation and proof scripts, with no compiled circuit as input.
