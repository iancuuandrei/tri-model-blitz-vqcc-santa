# FeMoCo76o113e rank planting and full-XOR verification

The 235M goal and the 243.996M comparison were missed. The nine-bit raw control passed the unmodified local verifier at **703,683,518.878**. Both seven-bit circuit studies passed the XOR checks and failed chemistry. Neither has a valid contest score. This is a local experiment. Nothing was submitted to Kaggle and prize eligibility has not been established.

## Accepted raw control

The independent 9 × 127 × 48 fit starts with Google's checked FCIDUMP and fixed shifts. The positive initialization, fade schedule and residual expansion are in positive.py and positive_train.py. The replay uses the full pipeline in source.zip. Its SHA-256 is `99e77a8442cb41b2e7d4ffc4029b7c5ea821da815b357bbaf009afe954241217`.

| Quantity | Measured value |
|---|---:|
| e1 / e2 | 5.456539 / 18.825380 mHa |
| λ effective / Λ | 46.950734194 / 283.485705611 |
| Gap | 3.915010000 Ha, in domain |
| Loader CCX per pass | 7,766 |
| Heuristic Toffolis / total Toffolis | 5,818 / 21,350 |
| Total qubits / widest loader | 702 / 128 |
| Independent verifier seeds / total shots | 3 / 234,048 |
| Peak verifier RSS per process | 932.10 MiB |
| Byte-identical files after full ZIP replay | 16 of 16 |
| Linux archive byte match | True |

The archive replay started in an empty directory extracted from source.zip. All eight continuous stage files, the final NPZ and all fifteen KMBs matched. The ZIP initially differed when packaged by native Windows Python. Packaging the same members with the original Linux Python implementation reproduced the entire original archive byte for byte. Its SHA-256 is `97dab2c6ab9342920ab495fe6f97af954dcf4e505ad35aba8029b9b7f2daf380`.

The first archive run generated every file before the post-build proof stopped on a Python import error for rank. The module was present and hash-identical. Running `bash compile.sh raw_b9` again from the extraction under WSL reproduced the compilation report, symbolic proof and AVX-512 proof byte for byte. The replay logs preserve both attempts.

All three receipts have identical scores, resources, metrics and canonical hash `464278d1b798a23543d8c14fa21d51a720d26953e9734439e1fb0ea1c695a69f`. The per-run seeds, wall times and memory are in raw_b9.receipt.json. Calls ran serially with CPU affinity and numerical library thread caps of two. This verifier has no --threads option. A 2,936,012 KiB virtual memory limit and a 160 MiB private mount constrained the official run. Each measurement used 1,219 addresses × 64 shots. The smaller 9 × 111 × 48 shape would have 1,075 addresses and 206,400 shots over three salts.

The independent continuous 9 × 127 × 48 training run gave 15.886111 mHa. A fresh deterministic initial fit and the archive replay can be compared in replay.json. A ten-bit numerical control gave e1 = 2.788 and e2 = 16.814 mHa. Only the nine-bit control received an official score.

## Why the assumed margin disappeared

The supplied boost checkpoint contains only V, W and err2. It lacks integer words, the one-body rows and H2_I. λ effective is undefined until offsets are supplied. The nearby fade_shrink_gpu.py, fade_shrink_turbo.py, polish_9_127_45.py and boost_c48_gpu.py describe a plausible training chain. The source loader depends on caches. No original invocation or bit-identical replay of that supplied checkpoint was established. Its SHA-256 is `26ce96c6b2b51812c3225ad364d2b27dfa32f72ffc367518dff0c6c924763584`.

The two-body target reconstructed from the official files differed from the local cache by at most 1.39e-17 per entry. Direct evaluation reproduced 13.058997469 mHa. A fresh offset fit gave λ effective = 47.925144. Scaling each group along its offset direction reduced λ effective to 46.899690435 at e2 = 13.502519 mHa, with absorbed matrix drift 3.58e-14 Ha. These numbers refer to continuous vectors. Nearest seven-bit rounding on our balanced tree gave e2 = 369.340 mHa. The relaxed floor for this rounded table is 156.834 mHa.

### Matched seven-bit measurements

All entries are two-body errors in mHa. Each row uses the same fitted seed for its three compression levels. The smaller shapes were cut using exact single-removal costs and jointly relaxed. They are local fits. The two floor columns hold the respective integer words fixed.

| R, B, C | Continuous | Progressive grid | Grid floor | r=410 | r=385 | r=330 | r=330 floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9, 127, 48 | 13.059 | 36.334 | 23.551 | 50.382 | 95.697 | 169.174 | 122.403 |
| 9, 127, 47 | 13.551 | 37.354 | 24.232 | 53.276 | 90.246 | 158.247 | 115.002 |
| 9, 127, 46 | 14.061 | 36.592 | 23.656 | 52.751 | 93.149 | 163.487 | 119.037 |
| 9, 127, 45 | 14.656 | 37.567 | 24.039 | 52.599 | 97.948 | 165.187 | 120.330 |
| 9, 111, 48 | 24.033 | 47.027 | 32.099 | 62.813 | 108.843 | 184.048 | 140.793 |

A deeper solve froze the angle constraints while fitting the other angles and weights. Its unconstrained control had e2 = 34.644 mHa and a fixed-word floor of 22.709 mHa. Planting 120 relations within the solve gave 56.731 mHa. Another 18 accepted sweeps with coupled ±1 and ±2 steps and two coefficient refits retained rank sum 330 at **e2 = 53.777 mHa**, e1 = 166.806 mHa and λ effective = 47.54435. On the independent raw run, joint training and descent at rank sum 330 gave e1 = 227.855 mHa and e2 = 61.862 mHa.

The per-lane dynamic program allows a move only when both endpoint XOR changes agree on each protected bit. The terminal checks recompute the mixed rank directly from the 15 decoded delta tables after removing pure four-bit and seven-bit address functions. Signed subtree orientation makes bit 6 identical to bit 5, up to a physically irrelevant row sign. The implementation uses this general gauge in place of the two historical slot corrections, which were specific to a different tree and address order.

The fixed-word refit uses G = PPᵀ to apply the quartic loss on the nine coefficient blocks, avoiding reconstruction of the entire 2,926 × 2,926 residual inside each iteration. On the final rank-330 words, a float64 test gave an absolute directional derivative discrepancy of 4.02e-14 and a loss-change discrepancy of 5.08e-19 against full reconstruction. The independent random scaling test changed the absorbed matrix by 4.23e-14 Ha.

### Fixed-word lower bounds

Let P contain the symmetrically packed projectors of the decoded two-body rows, with off-diagonal entries multiplied by sqrt(2). Let Q span the columns of Pᵀ. Each admissible factor row is in this space, so XᵀX is supported on it from both sides. Allowing every symmetric core, even an indefinite core with unrestricted cross-group couplings, gives the orthogonal projection QQᵀ M QQᵀ. The Frobenius norm of the discarded component lower-bounds the residual for every possible coefficient refit. Pivoted QR and explicit float64 subtraction give **37.548 mHa** for the final rank-330 words. This calculation only applies to that fixed table. It places no global lower bound on other trees, rotations or training basins.

The proposed equality o X = v₀ also requires v₀ to lie in the same span. For the final table the component of v₀ orthogonal to that span has norm 71.283 mHa. Exact reanchoring is therefore unavailable even with freely chosen two-body weights. The drift of the fitted solution was 147.347 mHa. This drift and the verifier's assigned-eigenvector one-body residual are distinct. The small drift reported for the scaling operation measures only its additional change after the words have already changed.

## Circuit diagnostics

| Artifact | Mixed rank sum | CCX/pass | Widest loader | e2 in mHa | Status |
|---|---:|---:|---:|---:|---|
| boost_127_48_p2 | 330 | 3279 | 128 | 169.174 | XOR only |
| tail_stress | 289 | 3042 | 128 | 301.344 | XOR only |
| raw_b9 | 600 | 7766 | 128 | 18.825 | Official PASS |

For the first two diagnostics, loaders 0 and 1 cost 243 each using solve143. The others use a locally generated 4+7 paired-plane cover. The second case preserves the first two blocks and checks that fact before sharing their locally generated synthesis. The calibrated 4+7 variant using external spaces and every external text plan or netlist are excluded. The nine-bit control uses local two-window 4+7 synthesis with fast_meet. There was no holes_mega search on these tables. The seven-bit solver kept all dead words fixed. Rank sums alone do not measure installed gates.

Each family was read back from its KMBs and tested with formal incoming word symbols, independent HMR signs, 240 rejected mutations, zero word controls and zero Z_POW. The AVX-512 checker covered all contractual addresses in both directions. The 3,279-CCX circuit and the lower-error joint fit are different numerical tables. The joint fit has no claimed circuit cost.

## Files

* raw_b9.zip contains the 16 chemistry files. The raw source and instructions are in source.zip and REBUILD.md.
* research.zip contains the comparison code and evidence. Its optional seven-bit experiment requires the original boost checkpoint supplied in the workspace.
* RESULTS.json contains the measurements, bounds and receipts. replay.json compares the two installations file by file.
* official-inputs.json records the checked Google inputs and verifier implementation. No benchmark or competition files were altered.
