# Astra GPU Scout 91 · FeMoCo76o113e

**No shape reached 13 mHa.** The lowest gap-corrected continuous error was **14.73991352 mHa** at **15/95/29**, 1.73991352 mHa above admission. A new CPU process reparsed the official FCIDUMP and reproduced every metric of this state exactly.

7 independent cold fits produced 26 verified measurements. The Stage 2 gate stayed closed. There is no seven-bit table, M16 test, loader synthesis, symbolic CCX count, certification or upload from this run.

[Interactive trajectories](comparison.html) · [Trial ledger](trials.csv) · [Raw replay](independent_best.json) · [Reproduction](REPRODUCE.md)

## Verified continuous atlas

Error columns are in mHa. Each step column gives corrected continuous error. Raw is the endpoint before offset correction and rotation. The last column is the difference from the 13 mHa gate.

| R/B/C | RC | 5k | 10k | 15k | 30k | Raw | λ_eff | Above gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [87/16/5](runs/87_16_5/s15000/cpu.json) | 435 | 128.148302 | 126.835491 | 126.209785 | — | 125.112961 | 46.977768408 | +113.209785 |
| [60/16/8](runs/60_16_8/s15000/cpu.json) | 480 | 190.906232 | 189.687777 | 189.121593 | — | 185.578049 | 46.973169492 | +176.121593 |
| [22/63/30](runs/22_63_30/s30000/cpu.json) | 660 | 20.690842 | 19.328035 | 18.496331 | 17.014865 | 17.009466 | 46.922707137 | +4.014865 |
| [22/63/26](runs/22_63_26/s30000/cpu.json) | 572 | 21.008548 | 19.702988 | 18.947215 | 17.837277 | 17.831610 | 46.920633621 | +4.837277 |
| [28/47/28](runs/28_47_28/s30000/cpu.json) | 784 | 26.048718 | 24.492150 | 23.741544 | 22.671077 | 22.665833 | 46.923662111 | +9.671077 |
| [14/95/31](runs/14_95_31/s30000/cpu.json) | 434 | 18.873216 | 17.523620 | 16.887550 | 15.861138 | 15.852604 | 46.920013916 | +2.861138 |
| [15/95/29](runs/15_95_29/s30000/cpu.json) | 435 | 17.411716 | 16.153365 | 15.575705 | 14.739914 | 14.732843 | 46.919923972 | +1.739914 |

The evaluator used continuous vectors with exact one-body eigenvectors. Its e₁ is a reconstruction check. The ledger records e₁, e₂, Λ and the gap for every checkpoint, as well as hashes and process identity.

### What the screen resolves

- **The closest shape was still improving.** 15/95/29 gained 0.835792 mHa from 15k to 30k. Correcting its gap changed e_c by +0.007070 mHa. A single cold trajectory cannot establish the asymptotic minimum.
- **Copy count had a measurable cost at fixed R and B.** Raising C from 26 to 30 at 22/63 lowered endpoint error by 0.822412 mHa and added 387 non-loader Toffolis. Both used 92 banks and 390 qubits.
- **RC alone gave the wrong ordering.** 28/47/28 had RC = 784 and finished at 22.671077 mHa. The two B = 95 shapes had RC = 434 and 435 and reached 15.861138 and 14.739914 mHa, respectively.

### B = 16 early stops

- 87/16/5 stopped at 15k. Its error remained above 35 mHa and fell by 0.625706 mHa since 10k.
- 60/16/8 stopped at 15k. Its error remained above 35 mHa and fell by 0.566184 mHa since 10k.

### Conditional fits

| Extra shape | Trigger in mHa | Observed | Decision |
|---|---|---:|---|
| 93/15/5 | Either B=16 endpoint < 18 | 126.209785 | Skipped |
| 22/63/24 | 22/63/26 ≤ 13 | 17.837277 | Skipped |
| 24/63/26 | 12.5 ≤ 22/63/30 ≤ 14.5 | 17.014865 | Skipped |
| 30/47/24 | 28/47/28 ≤ 14.5 | 22.671077 | Skipped |

## Verified preparation costs and projected scores

Q and T_nl come from SpinFreeData_V1 with five seven-bit words, χ = 10 and a loader width up to 128. For each endpoint, b243 and b200 are the largest integer CCX counts per pass strictly under the respective million-point targets at the measured continuous λ_eff.

The score columns assume a successful future table. Scaled uses 3,817 × H16 / 93 CCX per pass, unrounded. Margin is b243 less the ceiling of that estimate. These calculations cannot establish physical feasibility or predict actual compiler evictions.

| R/B/C | A | H16 | Q | T_nl | b243 | b200 | Scaled CCX | Margin | Scaled score (M) | Score at 3,817 (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 87/16/5 | 1468 | 92 | 354 | 3711 | 5450 | 4157 | 3775.96 | +1674 | 187.304 | 188.669 |
| 60/16/8 | 1036 | 65 | 355 | 3838 | 5367 | 4077 | 2667.80 | +2699 | 152.974 | 191.301 |
| 22/63/30 | 1462 | 92 | 390 | 5831 | 3723 | 2549 | 3775.96 | -53 | 244.905 | 246.408 |
| 22/63/26 | 1462 | 92 | 390 | 5444 | 3917 | 2742 | 3775.96 | +141 | 237.813 | 239.315 |
| 28/47/28 | 1392 | 87 | 390 | 5530 | 3874 | 2699 | 3570.74 | +303 | 231.891 | 240.904 |
| 14/95/31 | 1406 | 88 | 405 | 5744 | 3521 | 2390 | 3611.78 | -91 | 246.418 | 254.217 |
| 15/95/29 | 1501 | 94 | 405 | 5751 | 3518 | 2386 | 3858.04 | -341 | 255.909 | 254.349 |

Among the shapes projected to fit below 243M, **22/63/26** came closest to the chemistry gate. Its corrected error still exceeded the gate by **4.837277 mHa**. Its +141 CCX/pass margin is conditional on the bank model and unchanged normalization.

## Evidence and limits

- Best state [15/95/29](runs/15_95_29/s30000/corrected/state.json) with SHA-256 `5896eb445c0c657dd1bf402f54b5bdbd5b2edf08b9c1370f40f3c281a0359140`. The independent replay measured gap 3.914912000000 Ha, Λ 283.123324546 and λ_eff 46.919923972.
- A second [raw audit](raw_audit.json) replayed every corrected state in one independent CPU process. All 26 full metric dictionaries matched exactly. Peak RSS was 889.7 MiB.
- All 26 CPU readers ran with CUDA hidden and no Torch. The largest checkpoint worker used 906.1 MiB RSS. The raw replay used 874.4 MiB.
- The serial GPU jobs peaked at 1034 MiB of sampled device memory and 846 MiB of reserved Torch memory. Their peak host working set was 1160.0 MiB. [Sampling log](gpu_samples.csv) and [exit reading](gpu_final.csv) show zero between shapes and on exit.
- The solver uses disjoint orbital rows, seed 42, 600 PSD projection steps, 7,600 positive warmup steps and a Cartesian signed solve with zero flatness penalty. This screen compares finite trajectories. It does not isolate B from simultaneous changes to R and C.

[Machine-readable results](RESULTS.json) · [Discovery](discovery.json) · [Checksums](SHA256SUMS.txt)
