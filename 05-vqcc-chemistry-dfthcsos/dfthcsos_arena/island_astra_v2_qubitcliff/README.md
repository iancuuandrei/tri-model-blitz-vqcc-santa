# FeMoCo76o113e · DFTHC-SOS

**Official local PASS — 1,989,491,998.998, 1.68666× over the Google sample.** The 15× to 40× goal was not reached. The winning shape is 65 × 60 × 24 with ten-bit angles and three words per batch. This lowers the previous local score by 6.237%.

[Submission directory](submission_cliff/) · [Portable ZIP](dfthcsos_cliff.zip) · [Official receipt](verified24.json) · [Full results](results_qubitcliff.json) · [Methods and replay](METHODS.md)

The original verifier read the packaged 128,128,348-byte FCIDUMP and fixed shifts. Both runs use the default 64 shots at each of 3,976 addresses, forward and reverse. No entry was uploaded.

| Design | ANGLES T | Total T | Total Q | Two-body mHa | Score | Relative to sample |
|---|---:|---:|---:|---:|---:|---:|
| Google sample, documented | 79,480 | 93,237 | 730 | 18.63957 | 3,355,599,588.316 | 1.00000× |
| Previous local compact run | 57,250 | 66,330 | 667 | 19.74565 | 2,121,827,350.616 | 1.58147× |
| [C = 26](verified.json) | 55,850 | 64,018 | 661 | 19.86390 | 2,029,842,085.496 | 1.65313× |
| [C = 24](verified24.json) | 54,900 | 62,755 | 661 | 19.96348 | 1,989,491,998.998 | 1.68666× |

The winning one-body error is 13.053797 mHa and the two-body error is 19.963476 mHa. This leaves 0.036524 mHa under the two-body limit. Λ is 295.719419929, the gap is 3.915250000 Ha, and λ_eff is 47.961460937. All 25 ANGLE circuits fit 128 qubits and use zero Z_POW instructions. The total includes 543 temporary inner PREPARE qubits.

## What changed

The winning refit retains the original orbital-row count. Cyclic PSD block updates and integer-grid refinement reduce the required number of copy columns. The compiler deals with the 994 occupied groups of four adjacent addresses. It uses a single product of the low controls and recycles five lookup products in a full-rank quadratic phase correction. All phase coefficients, arbitrary input word bits and the full selector domain were checked separately from the simulator.

## Search limits

The [cost sweep](sweep.json) enumerated 515,132 triples under the requested product and rank bounds. The estimated best direct unary score under the 8,192 cap assumes accurate factors and λ_eff = 48. Its 14 × 21 × 22 fit missed the accuracy target. The rank-296 spectral tail of 17.940 mHa permits arbitrary symmetric matrices. DFTHC requires all copies of a group to share B rank-one orbital projectors. These extra constraints matter.

The best compact trial measured 85.660 mHa before angle rounding. The required limit is 20 mHa. The search did not establish that all compact fits are impossible. [Necessary rank tests](rank_bounds.json) do rule out some individual shapes. The results below are full float64 tensor errors on the cached target, with no official score assigned.

| R × B × C | R B C | L-BFGS iterations | Unrounded two-body mHa |
|---|---:|---:|---:|
| 36 × 12 × 9 | 3,888 | 135 | 1795.331 |
| 38 × 13 × 8 | 3,952 | 135 | 1295.054 |
| 14 × 21 × 22 | 6,468 | 135 | 1453.896 |
| 18 × 24 × 18 | 7,776 | 135 | 721.490 |
| 20 × 20 × 20 | 8,000 | 135 | 1051.576 |
| 20 × 24 × 17 | 8,160 | 315 | 497.565 |
| 24 × 20 × 17 | 8,160 | 135 | 797.092 |
| 32 × 16 × 16 | 8,192 | 135 | 1005.589 |
| 40 × 40 × 10 | 16,000 | 495 | 85.660 |
| 32 × 32 × 16 | 16,384 | 135 | 230.493 |

## Verification

Run the following command from this directory in WSL. It uses the project interpreter and calls the original verifier on the files in the submission directory.

```bash
bash run.sh score submission_cliff replay_verified.json
```

[Eight regression tests](tests/test_cliff.py) passed. The [test log](tests.log) includes numerical derivative checks, the official cost model comparison, the sign gauge and a negative test for a missing phase correction.

* Canonical submission SHA-256 `62e0686cabc100f95ea0f69dfc0239ae07b271f8d21bc14f36d47ac9af9dd528`
* ZIP SHA-256 `1691de16472c50583e39683aeffb1a2b80f8612a8fa3e02b3e3157bcdaafb713`

The archive contains only `dfthcsos/submission.npz` and 25 consecutively numbered binary circuits. The finalizer reopens each archived member and checks its SHA-256 against the verified directory. See [Apache-2.0](LICENSE) and [input provenance](METHODS.md#provenance-and-scope).
