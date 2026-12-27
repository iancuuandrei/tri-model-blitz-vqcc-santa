# Astra #69 · Q36 inverse square root

**Native WSL vqk passed all 3,133,452 legal inputs with zero failures.** The score was **61,050.717592**, an improvement of **283.798596** points over the independently rerun Grand-Fusion #56. Both runs used one shot per input, the empty salt and two CPU threads. The three official 64-shot salts were conditional on a native score below 60,900. The result missed that threshold by 150.717592 points, so no official certification is claimed or attempted.

| Measurement | #56 rerun | #69 |
|---|---:|---:|
| Native score | 61,334.516187 | **61,050.717592** |
| Analytical score | 61,334.690072 | **61,050.636595** |
| Expected Toffoli-like gates | 1,469.00 | **1,459.75** |
| Arbitrary rotations | 33 | 33 |
| Rotation equivalents | 234.491391 | 235.851017 |
| Direct T gates | 1 | 1 |
| Minimum margin in units of 2⁻⁶⁴ turn | 71,998,893 | 58,713,142 |
| Measurements | 1,263 | 1,198 |
| Native reaction depth | 1,356 | 1,320 |
| Instructions | 21,759 | 21,292 |

The arithmetic gain was 9.25 expected products. The angle change cost 1.359626 equivalents, leaving **7.890374 net**. The highest error/tolerance ratio was 0.999301714 at x = 171. The independent all-domain integer scan found the minimum absolute slack at x = 940,782. These two criteria have different extrema.

## Stage results

| Stage | #56 | Forward | Reverse | #69 | Saving |
|---|---:|---:|---:|---:|---:|
| DIV2 including LOW | 243.50 | 122 | 121.50 | 243.50 | 0 |
| FIVE | 95.50 | 44 | 45 | 89 | 6.50 |
| LIFT | 30 | 13 | 16.75 | 29.75 | 0.25 |
| RECOVER | 8 | 0 | 8 | 8 | 0 |
| **HO** | **133.50** | **57** | **69.75** | **126.75** | **6.75** |
| BM_HEAD | 83.375 | 39 | 44.375 | 83.375 | 0 |
| BM | 263.875 | 112 | 151.875 | 263.875 | 0 |
| BM_TAIL | 80.75 | 36 | 42.25 | 78.25 | 2.50 |
| **MAIN** | **428** | **187** | **238.50** | **425.50** | **2.50** |

MAIN is still 28.5 above the target of 397. HO is 11.75 above 115. The winning circuit retains 26 MAIN positions, including the two jointly initialized fixed directions. DIV2 receives a cubic repair at equal expected price. No additional cross-stage carry sharing with DIV2 or lower-cost radix-4 implementation was found.

## How to fuse

1. **Apply exact-word.patch to #56 first.** This includes only folded.py and vendor/invsqrt_fc_narrow.py. It preserves the numerical word and all endpoint masks. The separate build passed 3,133,452 inputs and the all-outcome sign proof at **61,091.655950 native**, **61,091.690072 analytical**, with the original 71,998,893 margin. It saves 243 analytical points and is the independent part to use with a changed endpoint.
2. **Apply tail5.patch together with its calibration** to get the full result. The four files are bm.py, numeric.py, angles.py, and scale.py. Only the two POST masks change in scale.py. The phase word changed on 25 of the first 255 inputs and the low two residue bits changed on 70. This requires re-solving the post predicates if another endpoint basis is used. The rank remains 1 and 3. No pre-DIV2 code, ROOT, NORM, CENTRE, DIV1 or router logic changed. The incremental analytical gain is about 41.05 points. Both patches were applied to a fresh #56 extraction and reproduced the winning KMB, both KMX streams and stage ledger byte for byte.
3. **The MAIN boundary was checked directly on both circuits.** At every input, the three flags occupy q22, q23, q25, the divisor occupies q15 through q21, and the 20-bit U occupies q31, q30, q28, q24, q0 through q14 and q29, least significant first. All six remaining wires are zero. The same six indices are available in a different allocator order. The logical boundary digest is 8ec695f3493b51a07267ae24c3cc9323c53b33ab0eaa5c3c95a1f789287520e6. No build against another active lane was performed.

## Implemented changes

**Merged addition in FIVE.** The first word only updates five low positions and writes its carry h into the future overflow slot. The next row receives 32(1−h) + 64h in place of its original constant 32. The difference is precisely 32h. Comparing the old and new bit-six sum shows that the merged carry entering that column is the XOR of h and the two separate carries. A Z on h and one Z at each old carry pay the same measurement outcome. The inverse can therefore use the original two full additions. This saves two forward products.

**Shared overflow outcomes.** The overflow starting at zero is an XOR of the incoming top carries and any top source digits. Measure it once when the last contributing row is reversed. Pass the common outcome to every contributing row as a phase on the top carry, adding the source-digit phase when present. The wire is clean for carry checkpoints in each row. This saves 4.5 reverse products across FIVE.

**LIFT.** The upper correction word is valid on both sides of the lift. The measured low high-digit phase is deferred until the carry-three repair. That branch already rebuilds the digit. A separate internal product is needed only if the digit outcome is set and the carry-three outcome is clear, saving 0.25 in expectation.

**Cubic repair.** If the first carry is c XOR xy, the next sum-form carry differs from c XOR (a XOR c)(a XOR sum) by xy(1 XOR a XOR sum). One guarded CCZ suffices for the correction. The emitter retains a placement when needed to cancel another pending repair. The scoped stages contain 70 static cubic sites, including the 12 already present at the four partial banks. Using the cubic in place of a single conditional AND with measurement erasure reduces measurements at equal expected product cost. The 20.78125 two-clean increment applies to a different word shape.

**MAIN tail.** Step five now takes the first discarded divisor bit directly, the same rounding rule as step six. It removes one virtual low position and saves 1 forward and 1.5 reverse products. The exact minimax face is recovered from 34 input coordinates in angles.py. The rational margin is 5573503864213187 / 94927704 before angle rounding.

## Search limits and negative results

All 30 fixed suffixes for shortening to 25, 24, 23 or 22 positions were fit separately. Each LP uses the #56 observation rule and fixed octant offsets. The best rounded minimum margins for the four lengths were −2,228,222,537, −34,595,840,731, −165,816,062,793 and −334,545,976,914 units respectively. Each exact rational upper bound is also negative. Changing the retained digit functions or wrap model could change this result.

Dropping the lowest rotation gave an exact negative upper bound of −2578457207531 / 161361 units for the winner and −44904968611252 / 3022583 for #56. Dropping another low column in tail step six gave a feasible 13,578,654-unit margin on the original arithmetic, but raised rotations to 245.61 equivalents. The affine tail sweep ranked 536,640 configurations with a heuristic context filter and passed 21 to LP screening. The cubic and DIV2 approximations tested did not improve the complete price. Negative early LP screens and wraps are recorded separately from all-domain results.

For two adjacent full rows the merged correction is signed d or 3d according to whether the signs differ or match. This identity was checked on 524,288 freely assigned local inputs with no mismatch. In a separated implementation, computing the second sign by a ripple comparator costs 8, the final odd addition costs 8 and the controlled difference has rank 7 even with 3d available. The resulting 23 exceeds 16 for two ordinary forward rows. The full nine-bit selected operand also exceeds the two clean forward wires. This comparison only prices that decomposition. A measurement bit cannot serve as the input-dependent sign of an unmeasured quantum register.

## Verification and files

* **invsqrt.kmb** is 194,741 bytes. SHA-256 is 3db3a5bf67c3f1a8175aa5d166d1b7a99094ce58692cdd56df58cdd5049a8357.
* **source.zip** contains the standalone Apache-2.0 build and checkers. Its SHA-256 is 211a613ea03649362c346cc0e017be4b931abb236a6c1d8d84b42a6ca457a438. Follow README.md after extraction. Windows CPython 3.13.7 and WSL CPython 3.13.13, both using NumPy 2.5.5, rebuilt identical KMB, KMX, parent KMX and stage ledger. The official Kickmix binary-format round trip also matched.
* **evidence.zip** contains paired native receipts, audit56.json and audit69.json under experiments, exact rational dual witnesses and integer scans, boundary checks, branch proofs, source-only research programs and build logs. All six affine reductions were individually proved. The independent phase simulation found no observable, phase or carry mismatch. The sign checker covered 1,198 measurements, 54 controlled intervals and 162 local assignments with no residual sign, the input restored and all scratch zero. The additional qhdl activation check ran in 12 disjoint batches and reported zero changed conditioned targets. It is only a sampled-outcome check.
* **RESULTS.json** records the exact prices, shortfall, hashes and receipts. The CPU runs disabled CUDA. Native verification used two threads and a 960 MiB address-space limit. The largest observed search working set was 393,092 KiB. No submission was uploaded.