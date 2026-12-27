# DQI results

**3/3 official PASS.** The same compiled circuit earned a three-draw mean of **311.131455 billion**, with one value or scratch error and no phase-only errors on 307,200 shots. The unrestricted 32,891-AND construction answers the multiplicative complexity question. The qualified hardware schedule saved 196.026 charged gates in the scan on the default masks. It missed the 870-qubit and 285-billion targets.

| Salt | Shots | Value / phase errors | Charged T | Score in billions |
|---|---:|---:|---:|---:|
| [Default](receipts/verify/official-0.json) | 102,400 | 0 / 0 | 329,966.1120 | 310.655889 |
| [dqi_draw_1](receipts/verify/official-1.json) | 102,400 | 1 / 0 | 329,966.0439 | 312.082556 |
| [dqi_draw_2](receipts/verify/official-2.json) | 102,400 | 0 / 0 | 329,966.1452 | 310.655920 |

The [aggregate](results.json) averages the three official prices including the error penalty. The first draw improves on the supplied 310.895830 billion default receipt. The three-draw mean is higher than that single-draw reference. The samples differ by file hash. A finite sample does not rule out more failures.

The [paired replay](receipts/paired.json) used the candidate's dqi_draw_1 seed for both files. Kickmix-engine matched the official result exactly for the candidate. Both it and the supplied 310.896 billion reference failed the same single lane, batch 372, offset 22, and neither had a phase-only failure. The parent charged 330,221.09538 against the candidate's 329,966.04387. This is a same-input saving of **255.05151** per shot. It establishes that the failure also occurs on the reference. It does not identify a specific internal pivot or prove equivalence for all other inputs.

### Shared zero tests

The explicit unrestricted-width circuit takes **32,891 ANDs** for all 4,095 zero indicators, a saving of 12,154 over 45,045. Every bit is reconstructible from the two input forms per row, sample counts, binary filters and binary recurrences in [the circuit descriptor](receipts/optimized_xor_circuit.json). [The algebraic proof](PROOF.md) is valid on every degree-at-most-35 polynomial. C++ checked the row relations, binary coefficients, 4,096 possible coordinate vectors and 262,080 complete indicator values. The sample counts are 3,774, 3,014, 2,264, 1,637, 1,096 and 631.

The current realization stores 12,416 sampled quadratic bits. It has no official DQI score. The lower bound of 11 ANDs per point holds for a standalone vector of at most 36 arbitrary evaluations. A different first-layer restriction extends to 1,156 points. Neither restriction prevents the global construction.

### Full reversible decoder

The [decoder](dqi.kmb) uses a narrower trace-cube construction. Fourteen overlapping accumulators provide 227 verified dependencies across 4,026 cells. The static scan costs **44,059**, down from 44,286. The actual saving against the same masks is 227 minus five times the number of zero masks at touched positions. The first reciprocal uses the delayed-carry path from Wave 2.

The final [resource ledger](dqi.resources.json) gives **889 qubits**, **330,712 static Toffoli-like gates** and 64,278,081 operations. The exact [comparator pass](receipts/compact.json) removed 3,288,600 classical operations. Nine stages, including the scan, peak at 889. The [width calculation](receipts/width.json) is specific to the current allocation. Even before allocating parity accumulators the unmodified ten-wire scan ladder needs 875 qubits. At 870 qubits a zero-error draw would require fewer than 316,081.9 charged gates.

The [cell test](receipts/cell_first.log) passed 16,384 cases and the [Kickmix-engine prescreen](receipts/verify/smoke.json) passed 4,096 shots with zero value and phase errors. The [stage replay](receipts/counts/charged.json) exactly reconciles the default draw, including 44,021.77094 charged gates for the scan. The equally masked independent scan would have charged 44,217.79721. All three full draws use the same SHA-256 digest, 75c74183a6cc2bc7ba7c0db7831a63ccb5c17b5a95d8d409155f4d231d703f47.

The [official run](receipts/verify/verifier-run-0-1-2.json) used two workers, unmodified hash-checked Google and Kickmix files, and an external jemalloc backing store that compresses cold anonymous memory using Zstandard. The allocation helper shares the same CPU set and cgroup. The [recorded peak](receipts/official.log) over the complete process tree was 2,908,934,144 bytes, with no swap. An [independent memory test](receipts/memory_test.log) exercised data restoration and allocation growth. Earlier runs without the compressed memory backend or with a tighter trial limit stopped at memory pressure and produced no official receipts. Their outputs are excluded. The code used for timing, input sampling, phase handling, counting and scoring was unchanged.

### Field arithmetic

The GF(64) polarized cross-rank is exactly **10** by a binary code obstruction and a matching five-place GF(4) lift. The verified upper bounds for GF(2¹²), GF(2²⁴) and the Wronskian are 25, 55 and 50. The 12- and 24-bit convolution, Hankel and Toeplitz bounds are 28 and 68. These counts exclude pure corrections. No cheaper complete Wronskian or inverse was certified. The unrestricted 58- and 170-AND inverse searches were inconclusive. The [local five-product leaf](receipts/joint_leaf.json) is minimal only in its stated model. See [field certificates](receipts/fields.json), [structured products](receipts/convolution.json) and [bounded searches](receipts/direct_sat.json).

### Reproduction

The [source archive](source.zip) includes the SAT code, native checkers and pinned compiler sources. Extraction and repacking reproduced every ZIP byte, as recorded in [the archive check](receipts/repack.json). The [extracted inputs](receipts/input_replay.json) matched all 553 compiler files after normalization of the absolute extraction path. All 18 freshly generated jet circuits and the interface metadata matched exactly. Replaying all [native compiler passes](receipts/native_replay.json) from the original fresh raw emission reproduced the full 574,733,688-byte KMB with the same SHA-256 digest.

An independent repeat of the entire WSL emission remains unverified. It reached the terminal return, then the shared WSL distribution stopped. Further attempts, including a separate transient user service, stopped with Wsl/Service/E_UNEXPECTED or lost the session before a new raw circuit was written. The [first interruption log](release/receipts/build.log) and [retry log](clean/receipts/build.log) are retained. The successful official draws preceded these rebuild attempts. No Kaggle upload was made.
