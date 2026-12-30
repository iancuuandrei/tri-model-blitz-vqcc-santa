# V10-TITAN 144 · FeMoCo76o113e

**VERIFIED 255,563,837.89** on 11_127_35_H1_final at 3599 Toffoli equivalents per pass. The difference is -3,555,982.21 against #134 and +11,833,837.89 against the supplied public target.

At fixed λ eff, T_nl and qubit count, the remaining targets require the following reductions in whole CCX per pass.

| Target | Maximum CCX | Further reduction |
|---|---:|---:|
| Below 255M | 3,584 | 15 |
| Below 250M | 3,452 | 147 |
| Below 243.73M | 3,287 | 312 |

The [winning ZIP](best.zip) contains 19 files. Its submission.npz matches [lower.npz](lower.npz) byte for byte. The winning B0 costs 281 CCX, two above its estimate. All other H1 loaders met their individual cost targets. The sub-255M target was missed by 563,837.89.

ZIP SHA-256 `f5c98b0cb62e4e810e6972c8a3e8162f3d5f2fc86f17cb2951f51377938d19a5`

The #134 baseline is **CERTIFIED** at 259,119,820.10 and 3,597 CCX. The supplied public target is 243,730,000. A lower score wins. No WSL certification or upload was performed here.

## Inputs and sign gauge

| Shape | Source | e1 mHa | e2 mHa | λ eff | A | H16 | T_nl | Max vector discrepancy up to sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 11_127_35 | job04c_winners (selected) | 17.828345358 | 17.201343303 | 46.983299590 | 1473 | 93 | 6245 | 8.88e-16 |
| 11_127_37 | job04c_winners (selected) | 16.914995418 | 15.961994260 | 46.952189856 | 1473 | 93 | 6439 | 8.33e-16 |
| 12_111_35 | job04c_winners  | 18.420134605 | 19.310566692 | 46.998536989 | 1408 | 88 | 6100 | 8.05e-16 |
| 12_111_35 | job04d_winners (selected) | 16.695005631 | 19.290220479 | 46.997460871 | 1408 | 88 | 6100 | 8.05e-16 |

The orientation recurrence installs the five #98 high-bank sign masks. Each transformed vector was checked against the source vector up to a row sign. The selection used the lower measured two-body error.

## Portfolio

18 of 18 arms completed. 2 passed the search gates and 2 passed the full Windows verification.

| Shape | Arm | e1 mHa | e2 mHa | λ eff | CCX/pass | Score | Δ #134 | Δ public | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 11_127_35 | [H1](work/11_127_35/H1/scale/scale2.npz) | 19.992571450 | 19.973208314 | 46.940550617 | 3599 | 255,563,837.89 | -3,555,982.21 | +11,833,837.89 | VERIFIED |
| 11_127_35 | [H4full](work/11_127_35/H4full/scale/scale3.npz) | 19.981428720 | 20.822328235 | 47.029443521 | ~3548 | — | — | — | CHEMISTRY MISS |
| 11_127_35 | [H2B3](work/11_127_35/H2B3/scale/scale3.npz) | 19.995641969 | 20.489152337 | 47.055396426 | ~3562 | — | — | — | CHEMISTRY MISS |
| 11_127_35 | [H3](extensions/11_127_35_H3_regrow/step1.npz) | 21.361218074 | 21.559731203 | 47.104608527 | ~3553 | — | — | — | CHEMISTRY MISS |
| 11_127_35 | [H6_5xL12](extensions/11_127_35_H6_5xL12_relax/step1.npz) | 21.748010836 | 23.295676715 | 47.036198195 | ~3499 | — | — | — | CHEMISTRY MISS |
| 11_127_35 | [H1_m18](work/11_127_35/H1_m18/scale/scale3.npz) | 19.988328324 | 20.492576090 | 46.999916358 | ~3557 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H4full](work/11_127_37/H4full/scale/scale2.npz) | 19.995194433 | 19.969556604 | 46.933764126 | 3559.5 | 257,712,845.01 | -1,406,975.09 | +13,982,845.01 | VERIFIED |
| 11_127_37 | [H6_5xL12](extensions/11_127_37_H6_5xL12_relax/step0.npz) | 20.669222237 | 21.689404968 | 46.940976209 | ~3499 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H7_6xL12](extensions/11_127_37_H7_6xL12_relax/step1.npz) | 26.139753891 | 26.918446470 | 47.095459194 | ~3405 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H8_7xL12](extensions/11_127_37_H8_7xL12_relax/step1.npz) | 26.297322361 | 29.697172636 | 47.258189999 | ~3401 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H10_5xL12_local](extensions/11_127_37_H10_5xL12_local_relax/step1.npz) | 26.890277779 | 32.030589688 | 47.285086961 | ~3361 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H11_6xL12_local](extensions/11_127_37_H11_6xL12_local_relax/step1.npz) | 27.979666587 | 31.398695888 | 47.244000992 | ~3357 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H12_9f_mix](extensions/11_127_37_H12_9f_mix_relax/step1.npz) | 21.149799788 | 22.494986292 | 47.016850746 | ~3507 | — | — | — | CHEMISTRY MISS |
| 11_127_37 | [H13_mega](extensions/11_127_37_H13_mega_relax/step1.npz) | 28.007256165 | 33.475721675 | 47.257324145 | ~3341 | — | — | — | CHEMISTRY MISS |
| 12_111_35 | [B1fit_12](extensions/12_111_35_B1fit_12_regrow/step1.npz) | 19.409693468 | 22.244359349 | 47.134469391 | ~3586 | — | — | — | CHEMISTRY MISS |
| 12_111_35 | [H1_12](extensions/12_111_35_H1_12_relax/step1.npz) | 19.776537232 | 25.733573326 | 47.085970941 | ~3492 | — | — | — | CHEMISTRY MISS |
| 12_111_35 | [H4full_12](extensions/12_111_35_H4full_12_relax/step1.npz) | 20.571927312 | 26.598673981 | 47.106277817 | ~3439 | — | — | — | CHEMISTRY MISS |
| 12_111_35 | [H7_6xL12_12](extensions/12_111_35_H7_6xL12_12_relax/step1.npz) | 27.147130803 | 33.969002372 | 47.238937077 | ~3292 | — | — | — | CHEMISTRY MISS |

[Independent raw-FCIDUMP replay](receipts/arm_replay.json) reproduced all 18 pass or fail decisions. The largest absolute deviation in either error was 4.79e-13 mHa. The two compiled tables show the official Windows metrics. The others show numerical replay metrics.

A tilde marks PROJECTED costs. For verified circuits, the CCX/pass column includes any conditional CCZ cost. Failed chemistry has no valid score. The estimate uses 405 × λ eff × (T_nl + 2 × CCX per pass). For 1,473 rows the nominal costs are 279 at B0, 270 per dense leader, 235/225/215 per m22/m20/m18 transition, 176 per L12 and 132 per local transition. For 1,408 rows the estimates use 270, 262, 221 and 168 for B0, dense, m20 and L12. Each estimate is conditional on successful compilation.

## 11_127_35_H1_final · VERIFIED

The first H1 compilation verified at 255,829,990.81 with 3606 CCX. Additional dense-loader seeds reduced the cost by 7 CCX on the identical angle table. The selected family passed a fresh native replay, mutation checks and official verification.

Native Kickmix checked both directions with 64 shots per address, maximum 128 loader qubits, zero Z_POW and zero word, selection, phase or scratch errors. Symbolic checks rejected 165 mutations. Native checks rejected all 30 terminal faults. Fresh raw FCIDUMP replay and unmodified Windows dfthcsos.verify passed. [Raw metrics](receipts/11_127_35_H1_final.raw.json) · [Native faults](receipts/11_127_35_H1_final.native.json) · [Official result](receipts/11_127_35_H1_final.official.json) · [Compiler manifest](compiled/11_127_35_H1_final/compile_manifest.json)

| Loader | Engine | CCX | CCZ_IF | Q | Mutations rejected |
|---|---|---:|---:|---:|---:|
| B0 | cache89_143 | 281 | 0 | 128 | 11 |
| B1 | cache89_143 | 270 | 0 | 128 | 11 |
| B2 | cache89_143 | 270 | 0 | 128 | 11 |
| B3 | cache89_143 | 270 | 0 | 128 | 11 |
| B4 | priority66_143 | 225 | 0 | 128 | 11 |
| B5 | priority66_143 | 225 | 0 | 128 | 11 |
| B6 | cache89_143 | 270 | 0 | 128 | 11 |
| B7 | priority66_143 | 225 | 0 | 128 | 11 |
| B8 | priority66_143 | 225 | 0 | 128 | 11 |
| B9 | cache89_143 | 270 | 0 | 128 | 11 |
| B10 | priority66_143 | 176 | 0 | 128 | 11 |
| B11 | cache89_143 | 270 | 0 | 128 | 11 |
| B12 | priority66_143 | 176 | 0 | 128 | 11 |
| B13 | cache89_143 | 270 | 0 | 128 | 11 |
| B14 | priority66_143 | 176 | 0 | 128 | 11 |

## 11_127_37_H4full · VERIFIED

B0 uses one conditional CCZ. Its expected one-way cost was 3559.5. The Windows verifier measured 3559.500408393 in the default-salt run. The score uses that measured value.

Native Kickmix checked both directions with 64 shots per address, maximum 128 loader qubits, zero Z_POW and zero word, selection, phase or scratch errors. Symbolic checks rejected 166 mutations. Native checks rejected all 30 terminal faults. Fresh raw FCIDUMP replay and unmodified Windows dfthcsos.verify passed. [Raw metrics](receipts/11_127_37_H4full.raw.json) · [Native faults](receipts/11_127_37_H4full.native.json) · [Official result](receipts/11_127_37_H4full.official.json) · [Compiler manifest](compiled/11_127_37_H4full/compile_manifest.json)

| Loader | Engine | CCX | CCZ_IF | Q | Mutations rejected |
|---|---|---:|---:|---:|---:|
| B0 | cache89_143 | 280 | 1 | 128 | 12 |
| B1 | cache89_143 | 271 | 0 | 128 | 11 |
| B2 | cache89_143 | 271 | 0 | 128 | 11 |
| B3 | priority66_143 | 225 | 0 | 128 | 11 |
| B4 | priority66_143 | 225 | 0 | 128 | 11 |
| B5 | cache89_143 | 271 | 0 | 128 | 11 |
| B6 | priority66_143 | 225 | 0 | 128 | 11 |
| B7 | cache89_143 | 273 | 0 | 128 | 11 |
| B8 | priority66_143 | 176 | 0 | 128 | 11 |
| B9 | cache89_143 | 272 | 0 | 128 | 11 |
| B10 | priority66_143 | 176 | 0 | 128 | 11 |
| B11 | cache89_143 | 271 | 0 | 128 | 11 |
| B12 | priority66_143 | 176 | 0 | 128 | 11 |
| B13 | cache89_143 | 271 | 0 | 128 | 11 |
| B14 | priority66_143 | 176 | 0 | 128 | 11 |

## Chemistry limits

The closest failed table by worst error was 11_127_35_H2B3 at 20.489152 mHa. For the layouts projected at 3,420 CCX or fewer, the smallest final maximum error was 26.918446 mHa on 11_127_37_H7_6xL12. All of those arms exceeded the 21.5 mHa threshold for a final fixed-word polish.

## Method and limits

Each arm uses imp8 placement, six assignment cycles with quad7, and up to 39 discrete sweeps. The fixed-assignment and recovery stages stop early on success or large misses. Arms whose recovery input exceeded 22.5 mHa of two-body error received shorter restoration runs. The two successful layouts also received independent regrow98 checks. H1 ran the native price and coset routines with CUDA matrix and trellis operations. H4full on the 35-copy base and the start of H2B3 used CUDA coset searches tested against coset93.dll. When unrelated GPU use appeared, the device guard stopped the search after saving coupled0 for H2B3. That arm resumed on CPU and the remaining work ran on CPU. The CPU fallback uses the same native parity search with a separately checked five-word minimum-cost routine. Equal-price choices can differ. The solver searches a finite set of layouts and gives no global optimality guarantee.

H13 uses m18 on 1 and 2, L12 on 4, 6, 8, 10 and 12, and local on 14. This avoids duplicating H7. The JSON ledger retains selected hashes, nominal costs, full-precision metrics and stage data.

## Resource receipts

Peak Windows working sets were 1,069,555,712 bytes for the GPU worker, 1,069,555,712 bytes per CPU search process and 233,848,832 bytes for CPU replay, compilation and verification. PyTorch peaked at 351.11 MiB allocated and 546.00 MiB reserved. During our GPU runs device-wide samples peaked at 3503 MiB used with a minimum of 4408 MiB free. This total includes other activity. The GPU still showed 2,854 MiB used after our last worker exited. The first compilation gate recorded 0 MiB at 12:37:43 local time. The final native and Windows checks passed before the controller recorded 586 MiB of unrelated activity at 13:11:05 and stopped on its device check. No GPU worker from this search ran during Track 4. The exit monitor records the subsequent readings in [exit_samples144.csv](exit_samples144.csv). Device-wide samples can miss transient peaks.

Last nvidia-smi receipt `final device receipt,2026/12/29 13:12:24.490, NVIDIA GeForce RTX 5050 Laptop GPU, 0, 7910`
