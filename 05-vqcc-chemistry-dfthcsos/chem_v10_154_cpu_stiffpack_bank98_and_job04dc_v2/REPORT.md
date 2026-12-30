<!-- SPDX-License-Identifier: Apache-2.0 -->
# TITAN 154 · FeMoCo76o113e

**No new qualifying table. Keep #148 at 255,449,772.35.** H2B3 reached 19.955055088 / 21.754155142 mHa. Its two-body error exceeded the limit by 1.754155142 mHa. Both errors must be at most 20 mHa on the same table. Across seven requested arms and four follow-up runs, none of 104 full-size strike checkpoints passed. The two uncompressed inputs passed.

- **CERTIFIED** — No new circuit score or submission archive. The threshold is the supplied incumbent.
- **VERIFIED** — The commuting permutation preserved every vector bit. All stage measurements used the unmodified raw evaluator. A separate Windows process reloaded the reference and replayed the selected records. This is a chemistry and software verification only.
- **PROJECTED** — CCX/pass figures use unit prices from other words. Chemistry misses have no valid score. The trigger for 15-loader compilation, Kickmix, native faults and full Windows submission verification never fired.
- **Resource exception** — The first additional full-size Linux smoke exceeded 240 MB. See the [failure log](prior/smoke.log), [time record](prior/linux_smoke_time.txt) and corrected rerun below.

## Commuting layout

| C at R=11, B=127 | Original tail | Packed tail | Reduction | Max vector diff | Car5 e1 mHa | Car5 e2 mHa |
|---:|---:|---:|---:|---:|---:|---:|
| 35 | 245.961927294113 | 201.998390739008 | 17.874122649% | 0.0 | 17.828345358 | 17.201343303 |
| 37 | 239.535115675633 | 205.149960587857 | 14.354953757% | 0.0 | 16.914995418 | 15.961994260 |

The objective sums independent two-body angle curvatures in Ha²/rad² over the last 50 edges. Each split depends on the last event on its parent wire. Subtree dynamic programming selects the maximum-weight dependency-closed 25-edge prefix. Both original and permuted arrays are evaluated from the same raw reference, then the lower-tail ordering is retained, with the original winning ties. Placement can reorder edges within each side of the cut. The mass in the first 25 stays fixed.

All 75 fresh trace values agreed with #150 to within 2.85e-14 for each shape. The two permutations matched #150 exactly. Both raw errors changed by **0.000000 mHa**. The subsequent Car5 conversion has a separate whole-vector sign freedom. The maximum absolute deviation of the corresponding absolute dot product from one was below 9e-16. [Full replay](replay.json) and [input provenance](results.json) retain the distinction.

The reduction applies to the uncompressed tree. These arms also edit angles inside the first 25, and each bank repair couples rows. The trace reduction does not bound the post-compression error.

## Full-size CPU strike

The table shows the selected checkpoint for each requested arm, including the paired repair trials. Selection uses the queue's score key. For misses it minimizes excess e2 plus 1.4 times excess e1, then e2. All rows missed. Peak RSS refers to the displayed worker.

| C | Arm | Run / stage | e1 mHa | e2 mHa | PROJECTED CCX/pass | Peak RSS bytes |
|---:|---|---|---:|---:|---:|---:|
| 35 | [H1_L14](paired/H1_L14/record.json) | paired / basis147 | 20.289978406 | 26.853401951 | 3,572 | 210,010,112 |
| 35 | [H1_L13](paired/H1_L13/record.json) | paired / fixed147_1 | 25.478902021 | 34.989988312 | 3,528 | 210,014,208 |
| 35 | [H2B3](strike/H2B3/record.json) | strike / basis147 | 19.955055088 | 21.754155142 | 3,551 | 210,014,208 |
| 35 | [H4full](strike/H4full/record.json) | strike / basis147 | 20.360859996 | 25.460155363 | 3,502 | 210,006,016 |
| 35 | [H1_softlead_m24](strike/H1_softlead_m24/record.json) | strike / fixed147_1 | 26.792150414 | 48.248542502 | 3,532 | 210,006,016 |
| 37 | [H4full_L13](paired/H4full_L13/record.json) | paired / fixed147_1 | 36.242371314 | 52.036501503 | 3,434 | 210,006,016 |
| 37 | [H6_5xL12](strike/H6_5xL12/record.json) | strike / fixed147_1 | 27.669236293 | 31.539202778 | 3,408 | 210,010,112 |

The Windows workers used the supplied stiff-packed Car5 archives and seven #144 DLLs with the #151 signatures. They ran full matching, bank98, up to 12 initial regrow98 row sweeps, a one-body rematch, a coupled fit, up to two joint passes and fixed-word #147 polish. The polish checks the Cayley Gram residual below 1e-11 and keeps the words fixed. It ran 100 rotation iterations per smoothing level at most and up to 135 fit iterations per penalty. It stops after two penalties for distant misses. Four additional joint cycles on H2B3 did not improve the selected table. These bounded trials do not exclude better fits.

The paired repair uses equal syndrome-kernel shifts on two rows in the same XOR check. It then fits a common shift at each lane. This preserves the parity constraints. The second runs start from the original projection and use the enhanced repair before regrowth and during rematch. The final job includes the enhancement. Values are e1 / e2 in mHa.

| Arm | First run | With paired repair |
|---|---:|---:|
| H1_L14 | 38.31174 / 37.19275 | 20.28998 / 26.85340 |
| H1_L13 | 34.61376 / 56.53939 | 25.47890 / 34.98999 |
| H4full_L13 | 62.45903 / 98.15823 | 36.24237 / 52.03650 |

[Independent replay](audit.json) used the packaged FCIDUMP with SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. Each saved NPZ was read back before the original evaluation. The independent pass checks record hashes and the final constraint layout at every stage, then calls `evaluate_dfthc_angle_words` and `passes_accuracy` for every selected table.

## Queue handoff

The [v2 job](job_04dc_v10_a100_bank98_mega_sub240m_v2.py) uses a separate run folder and retains the original queue sources, beginning with both 04da2 and the two 04db aliases followed by 04e. It embeds the C++ kernels and the prices. Existing engine and official inputs remain external. The cloud path was not run. No queue write, upload, GPU call or modification to the overnight source occurred.

- v2 SHA-256 is `9ffddd1791ba6dc0ef1e34854cd8d5df13a75452302c0a267bf22bb171baa0ed`.
- Original queue SHA-256 remains `724f736f7441f474947e97ed52c90421eb2e88f21a37717c88719f830afdc79a`.
- The [pricing and layout tests](layout.json) cover every original arm and the three additions. H1 retains its seven followers. Its soft variants constrain B6, B9, B11 and B13 to six or eight bank-XOR-row planes each. The single-plane solve enumerates all low patterns modulo complement. Two-plane fits alternate conditional solves. A four-state path solve coordinates neighboring island shifts. This is exact conditional on the fitted tags. It has no joint optimality guarantee.
- At A=1473, B0 costs 278 in the #148 reference and the dense unit costs 270. The m24 and m22 units cost 254 and 239. H1 therefore projects at 3,596, m24 at 3,532 and m22 at 3,472. H4full_L13 saves 68 versus H4full.
- The #151 definitions govern the other totals. H2B3 has five m20 and three L12 followers, H4full has four of each, H4full_L13 has four L13_m20 and four L12_m16, and H6 has four m20 plus five L12. Those counts yield 3,551 / 3,502 / 3,434 / 3,408. Several estimates in the brief used different counts or ranks.
- The merged #153 table was absent at handoff. No partial shard is treated as an exact price. Missing sizes use the nearest A and the H16 ratio. The m18 estimate interpolates m16 and m20. Rebuilding with [forge154.py](forge154.py) reads the merged table if available. [results.json](results.json) records the source hashes, all units and reference projections.

## Validation and peak RSS

[Linux build](linux/build.json) passed Python byte compilation, `g++ -O3 -shared -fPIC -std=c++17`, dynamic binding and independent [symbol inspection](linux/symbols.txt) for eight exports. [Reduced shape tests](shapes.json) covered B=79, 87, 95, 111 and 127 with truncated inputs. Binary offsets matched exhaustive minima at five address counts, including incomplete banks. A noncommuting permutation and deliberate shared-plane corruptions were rejected. These reduced fixtures test algebra only.

The initial optional end-to-end WSL smoke retained all destination-gauge price arrays and reached **321,581,056 bytes**, exceeding the limit by 81,581,056. Its final guard rejected the run. The first Windows math host enforced a 210,000,000-byte working-set setting and checked its peak on replies, but the failed driver did not persist its exact final value. The revised one-pass smoke accumulates one gauge at a time and discards its price array. The [rerun](smoke_results.json) used a 188,000,000-byte Linux scope and a working-set-limited Windows math host. It exercised the real 11/127/35 m24 arm, all small layouts, all terminal bank lengths and recovery from a torn local checkpoint. All six compressed stage files matched the initial attempt byte for byte. The software test passed and the compressed chemistry missed. The smoke executable hash was `9ffddd1791ba6dc0ef1e34854cd8d5df13a75452302c0a267bf22bb171baa0ed`.

| Process | Peak RSS bytes |
|---|---:|
| windows worker max | 210,014,208 |
| linux py compile | 27,787,264 |
| linux build driver | 93,138,944 |
| linux smoke driver | 129,802,240 |
| windows smoke host | 210,006,016 |
| linux build compiler | 145,244,160 |
| linux smoke compiler | 145,907,712 |

Windows uses GetProcessMemoryInfo on the current process. The [worker log](rss.jsonl) records individual peaks. Linux uses getrusage and GNU time. The 400 MB allowance applies to g++ only. All full-size Windows strike workers stayed below 240 MB. The failed smoke means the complete session cannot be called memory compliant.

## Reproduction

Run in this directory with CUDA_VISIBLE_DEVICES empty, COUPLED_GPU zero and OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS each set to one. All software in this handoff is Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [NOTICE150](NOTICE150).

1. Run `python -B forge154.py --check` against the pinned source and same pricing snapshot. Run `python -B replay154.py`, `python -B shapes154.py` and `python -B layout154.py` on Windows.
2. On Ubuntu WSL run `python3 -m py_compile job_04dc_v10_a100_bank98_mega_sub240m_v2.py`, then `python3 -B build154.py --cpu`. For the full local smoke use `systemd-run --user --scope -p MemoryMax=188000000 -- python3 -B -u job_04dc_v10_a100_bank98_mega_sub240m_v2.py --smoke --cpu --out "$PWD/smoke_streamed" --shapes 11_127_35 --arms H1_softlead_m24`. Use a fresh output directory to avoid resuming a prior generation.
3. The original L13/L14 trials predate the paired repair. They are retained under `strike/`. To reproduce the final method directly run `python -B strike154.py ARM` in a fresh copy for each arm listed above. The paired follow-ups use `python -B paired154.py ARM` on the retained first projections. The H2B3 extension uses `python -B extra154.py H2B3`.
4. Run `python -B audit154.py` for fresh selected-table replay. [SHA256SUMS.txt](SHA256SUMS.txt) covers the artifacts other than itself.


