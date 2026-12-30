# FeMoCo76o113e · DF-THC-SOS · V10 #157

**VERIFIED Windows pass · 269,108,010.808125.** The dense 15/95/29 table was the only chemistry pass among 19 complete tables. It scored 13,755,871.914989 above #149. Lower is better, so no release ZIP was produced.

CERTIFIED reference #148 is 255,449,772.35 as supplied. VERIFIED reference #149 is 255,352,138.893136 from its existing Windows receipt. The PROJECTED goals were 250,000,000 and 243,730,000.

## VERIFIED dense family

All 106,875 two-body angles were locked on the RTX. The 7-bit dense table gave e₁ 18.698724536 and e₂ 19.799746135 mHa under independent raw replay. The unmodified Windows verifier accepted the 15-loader directory with λ effective 47.075042453, 405 walk qubits and 14,115.0 walk Toffolis. All 15 loaders passed the independent bidirectional 64-shot checks with zero errors and zero Z_POW, rejected at least 11 mutations each and stayed within 128 qubits. The full-family replay also rejected 30 native faults. Family SHA-256 is `9ad8177d80b91d82070908507a779a7c1f2fb37e864933896ee75a266c944ec9`.

The measured #143 cache89 family costs 4,182.0 CCX per pass. The PROJECTED break-even price at this exact lambda and qubit count is 3,821.245 CCX per pass. The H1 compression and refit rows below missed the chemistry cutoff. The one-body recovery, offset retraction and joint W polish used the CPU after the GPU lock.

See [dense table](checks/dense15.npz), [Windows receipt](receipts/diagnostic_dense15.windows.json), [native checks](receipts/diagnostic_dense15.native.json), [raw replay](receipts/angle_dense15.json) and [loader costs](receipts/diagnostic_dense15.compiled.json).

## VERIFIED chemistry

The VERIFIED label applies to every value in this section. The reference package hashes are pinned in [official.json](official.json). The FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. [raw.py](raw.py) reparses the reference and calls the unmodified angle-word evaluator for complete tables. The required limits are both errors at most 20 mHa, E_gap above 3.914898, Lambda above 49, and a valid gap domain.

| VERIFIED table | e₁ mHa | e₂ mHa | E_gap | Lambda | λ effective |
|---|---:|---:|---:|---:|---:|
| [dense15](receipts/angle_dense15.json) | 18.698725 | 19.799746 | 3.914912000 | 284.985481 | 47.075042 |
| [hybrid_dense15](receipts/angle_hybrid_dense15.json) | 19.520763 | 25.462130 | 3.914912000 | 287.113937 | 47.251720 |
| [cpu_dense15](receipts/angle_cpu_dense15.json) | 13.307059 | 27.102054 | 3.914912000 | 291.304408 | 47.597644 |
| [H1-refit](receipts/angle_H1-refit.json) | 41.667969 | 30.081410 | 3.914912000 | 292.150317 | 47.667169 |
| [P7_m16_12](receipts/angle_P7_m16_12.json) | 52.642722 | 45.513202 | 3.914912000 | 291.241869 | 47.592500 |
| [H1-cpu_dense15](receipts/angle_H1-cpu_dense15.json) | 56.192823 | 30.039098 | 3.914912000 | 293.309039 | 47.762241 |
| [H1-hybrid_dense15](receipts/angle_H1-hybrid_dense15.json) | 56.778697 | 28.696130 | 3.914912000 | 288.951951 | 47.403759 |
| [H1-dense15](receipts/angle_H1-dense15.json) | 57.560938 | 23.899447 | 3.914912000 | 287.062097 | 47.247425 |
| [P9_mix_37](receipts/angle_P9_mix_37.json) | 64.006188 | 49.332798 | 3.914912000 | 296.354506 | 48.011218 |
| [H1-rematch](receipts/angle_H1-rematch.json) | 72.997225 | 56.014323 | 3.914912000 | 295.986548 | 47.981205 |
| [cpu_P7_m16_12](receipts/angle_cpu_P7_m16_12.json) | 54.197565 | 74.166256 | 3.914912000 | 306.242272 | 48.810824 |
| [cpu_P9_mix_37](receipts/angle_cpu_P9_mix_37.json) | 71.638142 | 76.192481 | 3.914912000 | 317.827453 | 49.731343 |
| [cpu_P7_m16_35](receipts/angle_cpu_P7_m16_35.json) | 67.929088 | 81.959630 | 3.914912000 | 320.933187 | 49.975232 |
| [shared7_37](receipts/angle_shared7_37.json) | 84.585033 | 58.457570 | 3.914912000 | 304.265511 | 48.652018 |
| [cpu_P9_mix_35](receipts/angle_cpu_P9_mix_35.json) | 60.590357 | 86.032492 | 3.914912000 | 321.003245 | 49.980720 |
| [P7_m16_35](receipts/angle_P7_m16_35.json) | 77.547778 | 89.534162 | 3.914912000 | 308.352177 | 48.979759 |
| [P9_mix_35](receipts/angle_P9_mix_35.json) | 79.392517 | 93.199121 | 3.914912000 | 306.233082 | 48.810087 |
| [cpu_P11_sota_35](receipts/angle_cpu_P11_sota_35.json) | 98.577413 | 102.662829 | 3.914912000 | 335.379924 | 51.094415 |
| [P11_sota_35](receipts/angle_P11_sota_35.json) | 107.988969 | 108.543811 | 3.914912000 | 311.689734 | 49.245804 |

The cpu_ rows are shorter controls using FP32 increments, FP64 residual checks and no StageLM. The hybrid_dense15 row starts from a copy of the GPU checkpoint at stage 103, with 213 angles fixed, and completes locking in 44 CPU stages. The H1 rows apply bank98 compression to the corresponding dense tables. The H1 screen raised the hybrid errors from 19.521 and 25.462 mHa to 56.779 and 28.696 mHa. These CPU and hybrid results cannot establish end-to-end GPU performance. Each completed grid was checked over all addresses, including the bank shared between the one-body and two-body rows. The reported fits are finite searches. None of the failures proves an architecture impossible.

### VERIFIED continuous inputs and GPU push

| VERIFIED checkpoint | e₂ mHa | λ effective |
|---|---:|---:|
| [11_127_35](receipts/continuous_11_127_35.json) | 11.629350771 | 46.964332690 |
| [11_127_37](receipts/continuous_11_127_37.json) | 10.526600404 | 46.942606438 |
| [12_111_35](receipts/continuous_12_111_35.json) | 12.608567296 | 46.993010149 |
| [15_95_29_high](receipts/continuous_15_95_29_high.json) | 12.242964350 | 47.554240805 |
| [CPU15](receipts/continuous_CPU15.json) | 12.394460750 | 46.994519878 |

Continuous replay uses ideal one-body eigenvectors with the unmodified vector evaluator. These measurements do not certify a discrete loader. The 15/95/29 deep pass ran for 790.146 seconds of numerical work, saving the lower two-body error at the expense of higher effective lambda. It missed the PROJECTED target of 11.6 mHa.

## VERIFIED full diagnostic family

A real P7_m16_35 family ran through the #143 cache89 compiler for B0 through B8 and the Neon #4 planted emitter for B9 through B14. Its 15 loaders consumed **3,671 CCX per pass**, or 7,342 bidirectionally. The entry cost fell from 293 to 272 using the leader compiler. All loaders stayed within 128 qubits, used zero Z_POW, rejected at least 11 mutations each and passed the bidirectional 64-shot test. A second full-family recovery reproduced every word, and 30 native selection and phase faults were rejected. The unmodified Windows verifier then rejected the family at e₁ 77.5478 and e₂ 89.5342 mHa. This failed diagnostic ran from a directory. No archive was created.

See [compiler receipt](receipts/diagnostic_P7.compiled.json), [native checks](receipts/diagnostic_P7.native.json) and [Windows rejection](receipts/diagnostic_P7.windows.json).

## VERIFIED compiler finding

A planted control must already exist on the incoming word and survive the XOR transition. With an independent dither for each batch, the low bits can change even when both endpoints are bank-constant. On entry from a full-width predecessor the mixed part can still have rank 30. To use the cheaper emitter on the first marked transition, constrain the predecessor as well, or explicitly account for that entry cost.

Each row below is a VERIFIED isolated loader on 1,473 addresses. The three matched cases keep the same carrier and source word data. The entry case has an unrestricted predecessor. The independent case uses different bank residues at both endpoints. The shared case uses identical residues. All used 64 native shots per address per direction, rejected at least 11 mutations, used at most 128 qubits, and recorded zero word, phase, scratch, selection and Z_POW errors.

| VERIFIED fixture | Entry CCX | Independent CCX | Shared CCX | Shared controls including car5 |
|---|---:|---:|---:|---:|
| m=20 | [293](probe/m20_entry.json) | [230](probe/m20_independent.json) | [217](probe/m20_shared.json) | 15 |
| m=16 | [293](probe/m16_entry.json) | [203](probe/m16_independent.json) | [185](probe/m16_shared.json) | 19 |
| m=14 | [293](probe/m14_entry.json) | [190](probe/m14_independent.json) | [170](probe/m14_shared.json) | 21 |

| VERIFIED fitted transition | CCX | Q | Preserved high controls |
|---|---:|---:|---:|
| [actual_cpu_P11_sota_35_b12](probe/actual_cpu_P11_sota_35_b12.json) | 203 | 128 | 5 |
| [actual_cpu_P11_sota_35_b14](probe/actual_cpu_P11_sota_35_b14.json) | 191 | 128 | 5 |
| [actual_cpu_P7_m16_35_b8](probe/actual_cpu_P7_m16_35_b8.json) | 293 | 128 | 5 |
| [actual_cpu_P7_m16_35_b9](probe/actual_cpu_P7_m16_35_b9.json) | 203 | 128 | 5 |
| [actual_cpu_P9_mix_35_b7](probe/actual_cpu_P9_mix_35_b7.json) | 230 | 128 | 5 |
| [actual_cpu_P9_mix_35_b9](probe/actual_cpu_P9_mix_35_b9.json) | 230 | 128 | 5 |
| [actual_P11_sota_35_b12](probe/actual_P11_sota_35_b12.json) | 203 | 128 | 5 |
| [actual_P11_sota_35_b14](probe/actual_P11_sota_35_b14.json) | 191 | 128 | 5 |
| [actual_P7_m16_35_b10](probe/actual_P7_m16_35_b10.json) | 203 | 128 | 5 |
| [actual_P7_m16_35_b11](probe/actual_P7_m16_35_b11.json) | 203 | 128 | 5 |
| [actual_P7_m16_35_b12](probe/actual_P7_m16_35_b12.json) | 203 | 128 | 5 |
| [actual_P7_m16_35_b13](probe/actual_P7_m16_35_b13.json) | 203 | 128 | 5 |
| [actual_P7_m16_35_b14](probe/actual_P7_m16_35_b14.json) | 203 | 128 | 5 |
| [actual_P7_m16_35_b8](probe/actual_P7_m16_35_b8.json) | 293 | 128 | 5 |
| [actual_P7_m16_35_b9](probe/actual_P7_m16_35_b9.json) | 203 | 128 | 5 |
| [actual_P9_mix_35_b7](probe/actual_P9_mix_35_b7.json) | 230 | 128 | 5 |
| [actual_P9_mix_35_b9](probe/actual_P9_mix_35_b9.json) | 230 | 128 | 5 |
| [actual_shared7_37_b8](probe/actual_shared7_37_b8.json) | 185 | 118 | 19 |

## PROJECTED resource arithmetic

All values in this section are PROJECTED, assuming λ effective 46.93, Q 405, fixed Toffoli cost 6,245, B0 cost 278 and full leaders priced at 270 CCX. The entry uses the assumed leader price, and later transitions credit only the low planes available on both endpoints. Pair prices substitute for whole families. This is a conditional sensitivity calculation. Actual loader prices can vary. See [projections.json](projections.json).

| PROJECTED schedule | Brief CCX | Independent CCX | Independent score | Shared CCX | Shared score |
|---|---:|---:|---:|---:|---:|
| P7_m16_35 | 3463 | 3656 | 257,673,154.05 | 3548 | 253,567,717.65 |
| P9_mix_35 | 3389 | 3603 | 255,658,449.15 | 3474 | 250,754,733.45 |
| P11_sota_35 | 3206 | 3470 | 250,602,680.25 | 3306 | 244,368,499.05 |

## VERIFIED implementation and resource limits

The GPU solve uses strict FP32 normal products with TITAN_TF32=0 and both PyTorch TF32 flags disabled. The inherited solver retains FP64 angular coordinates, residual anchors and trust checks. The lock beta is 5e-7. The main ladder orders by Schur stiffness. Adaptive arms weight stiffness by the squared grid stride. Both compare floor and ceil using the current residual gradient and local quadratic cost. Each milestone refreshes legal residues for free banks. Frozen residues stay fixed. The shared arm also constrains B7 so that all seven marked transitions can preserve the same controls.

An initial implementation padded 12 rows while indexing from address 76. The frozen-residue assertion stopped that exploratory run, which is excluded from all results. The corrected implementation pads 76 rows. [Exhaustive tests](checks/grid_exhaustive.json) matched the scalar minimum in 1,050 cases and checked frozen residues. [Additional tests](checks/grid_tests.json) checked signed gauge conversion and the periodic-guide gradient.

VERIFIED completed GPU locks (7) — P7_m16_35, P9_mix_35, P11_sota_35, P9_mix_37, P7_m16_12, shared7_37, dense15.

VERIFIED peak worker RSS was 870,027,264 bytes. PyTorch peaks were 669,148,160 allocated and 805,306,368 reserved bytes. The highest exclusive device sample was 947 MiB. The highest combined device sample was 2,607 MiB during an external allocation. This exceeds the whole-device threshold if interpreted across all processes. A process-specific driver peak was unavailable. Driver readings are sampled, while PyTorch reports allocator high-water marks. See [GPU samples](logs/gpu.jsonl) and [availability history](logs/availability.log).

VERIFIED [post-worker GPU reading](logs/post_gpu.csv) was 0 MiB. The later reporting-time NVIDIA reading was 0 MiB. No worker remains on the device. The entire device was idle.

The GPU worker checkpointed on foreign GPU use and resumed only after the device returned to zero. No external process was signalled. Full details are in [results.json](results.json), including measured peak memory, progress, source hashes and independent receipts.

### VERIFIED lock progress

| GPU run | Stages | Fixed angles | Relaxation steps | Accepted StageLM steps | Alternate roundings |
|---|---:|---:|---:|---:|---:|
| P7_m16_35 | 210/210 | 104,775 | 19,017 | 39 | 7,036 |
| P9_mix_35 | 144/144 | 104,775 | 10,363 | 34 | 7,057 |
| P11_sota_35 | 144/144 | 104,775 | 10,353 | 33 | 5,710 |
| P9_mix_37 | 160/160 | 104,775 | 12,100 | 34 | 4,518 |
| P7_m16_12 | 144/144 | 99,900 | 10,387 | 35 | 4,123 |
| dense15 | 322/322 | 106,875 | 41,430 | 38 | 6,726 |
| shared7_37 | 144/144 | 104,775 | 10,387 | 33 | 4,903 |

## Reproduction

Use a clean copy of this directory for new runs. The supplied controls and local continuations have already been replayed. [hybrid.ps1](hybrid.ps1) records the fallback path used during external device contention. [env.ps1](env.ps1) selects Windows Python and the read-only Google verifier. Continuous seeds were downloaded with read-only rclone copy from the supplied job04c folders. The source labels, shapes and file hashes are in [inputs/starts.json](inputs/starts.json). The packed trees come from #150, the 12/111/35 tree comes from the local job04c winner, and the 15/95/29 seed is #149 CPU15. All added code is Apache-2.0. No submission or remote write occurred.

The following Windows commands use the saved checkpoints. Run only on an idle RTX. The queue skips completed locks. Launch host.ps1 separately during training or after all locks have finished. The CPU bank screen uses the completed dense table. Replay uses a fresh process after the GPU and host fit workers exit.

~~~powershell
. .\env.ps1
& $py -B exhaustive.py
python -B unit.py
python -B probe.py
python -B prices.py
python -B actual_cpu.py
& $py -B -u deep.py
.\queue.ps1
.\host.ps1
.\bank.ps1
.\replay.ps1
python -B diagnostic.py
python -B full_diagnostic.py
python -B windows.py
python -B refine.py
python -B densecompile.py (0..14)
python -B full_dense.py
python -B windows_dense.py
.\replay.ps1
python -B report.py
python -B hashes.py
~~~
