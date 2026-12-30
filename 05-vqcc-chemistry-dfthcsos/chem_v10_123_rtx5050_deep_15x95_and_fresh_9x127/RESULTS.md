<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo 7-bit search · #123

**6 new strict passes.** Lowest strict two-body error 19.270926252 mHa (margin_fit1). The largest strict profile has 3 transitions of rank ≤20. A single strict table has at most 1 transition meeting both the rank and L12 requirements.
## Completion and limits

The long CUDA lock reached stage 401 of 1,144. The state at [runs/D15.npz](runs/D15.npz) has SHA-256 `2c626061849092b81c0875b2b0cb5022a3969fcb3c61ee30b7c00d1ab62f4d14`. Only fully locked endpoints are eligible for the raw angle-word table.
Completed long CUDA cold fits: 0/2. Started CUDA L12 trials: 0. The two CPU cold trials each used 800 local Adam iterations, 240 positive L-BFGS iterations, 70 signed iterations at C=49, a groupwise Gram truncation to C=45, two 70-step signed phases and two pairs of projected LM steps with 6 and 8 CG iterations. These short trials do not measure the potential of the full CUDA budget.
The new strict passes from margin_fit, three_fit and pair111_fit preserve input tree and follower structures. They measure changes to coefficients, offsets and eligible one-body angles. The three-follower starting table is from #111. The extra pair control starts from its mixed 20/16 table, SHA-256 `73300d2370edfc62fb30b8b94d20f4675c339a415df42b6a7c6613affe5f6c0f`.

**Incomplete because of external GPU use.** Stage 401 fixed 711 of 106,875 angles. The partial optimizer read 14.320211906 mHa with continuous angles still present. No new fully locked tree resulted from that run. Repeated GPU use by other jobs is recorded in [external.csv](external.csv). The worker exited on overlap and never managed external PIDs.

The last system reading was 5386 MiB in use with compute PIDs 29252. A zero device baseline is unconfirmed. See [release.json](release.json).

All CPU and GPU solver workers use a single BLAS thread. The front-end launcher and the virtual environment shim are separate processes. The simultaneous GPU and CPU workers had a conservative sum of recorded peaks of 802,177,024 bytes (643,833,856 plus 158,343,168). The raw replay ran separately. The memory ceiling on GPU jobs was enforced by a PyTorch allocator fraction and process monitoring. The external-only intervals are excluded from the worker-related device sample peak.

The 80-minute device wait ended with the lock paused. No worker remains scheduled. During external-only intervals the device reading is attributable to other work. Re-enter with `.\resume123.ps1` from this directory when idle. That path resumes the lock, runs the long C+4 fits and CUDA follower search, then repeats the checks. The unexecuted sections were syntax checked only.

The two short cold fits and the warm fit missed the 13 mHa / 46.98 gate. No 9/127/45 seven-bit file is reported.

The historical #106 margin and #111 three-follower inputs are byte-identical to their imported controls. Any improvement in the corresponding fit rows is measured on the same input word structure. Each endpoint was independently replayed, and the 24 original evaluations were rerun as one clean batch after fixing an incremental index omission.


No loader was compiled or scored. The 197 and 211 CCX values were observations on modified #112 fixtures. The measured #112 dense leaders ranged from 289 to 300. New tables require their own compilation. No Kaggle, WSL or external GPU management was used.

## Raw FCIDUMP replay of 7-bit words

The independent CPU process parsed the pinned raw FCIDUMP, kept its arrays read-only, and called the unmodified evaluate_dfthc_angle_words separately for every endpoint. The broad gate uses both errors ≤20 mHa and λ_eff <47. The strict gate uses ≤19.96 mHa and ≤46.95. All exports passed the official gap checks and have 75/75 zero carriers. The two imports are controls.

| Export | e₁ (mHa) | e₂ (mHa) | λ_eff | Strict | M16 below 30 |
|---|---:|---:|---:|---|---|
| [margin_fit0](exports/margin_fit0.npz) | 18.908652180 | 19.258657465 | 46.952489419 | no | dense |
| [margin_fit1](exports/margin_fit1.npz) | 19.079476080 | 19.270926252 | 46.941785655 | yes | dense |
| [margin_fit2](exports/margin_fit2.npz) | 19.338775695 | 19.280749734 | 46.936189454 | yes | dense |
| [margin_import](exports/margin_import.npz) | 19.879315479 | 19.256475664 | 46.957474303 | no | dense |
| [pair111_fit0](exports/pair111_fit0.npz) | 19.681979451 | 19.898533725 | 46.943909438 | yes | B12=20, B14=16 L12 |
| [pair111_fit1](exports/pair111_fit1.npz) | 19.681503189 | 19.905261374 | 46.938710797 | yes | B12=20, B14=16 L12 |
| [three_fit0](exports/three_fit0.npz) | 19.830401134 | 19.769198154 | 46.952387290 | no | B10=20, B12=20, B14=18 |
| [three_fit1](exports/three_fit1.npz) | 19.729870453 | 19.780392323 | 46.941551024 | yes | B10=20, B12=20, B14=18 |
| [three_fit2](exports/three_fit2.npz) | 19.752172774 | 19.789875373 | 46.935893878 | yes | B10=20, B12=20, B14=18 |
| [three_import](exports/three_import.npz) | 19.203807062 | 19.797839185 | 46.937134810 | yes | B10=20, B12=20, B14=18 |

## Continuous checkpoints

These use evaluate_dfthc_vectors and exact one-body eigenvectors. They cannot be treated as snapped tables. The lock trigger requires e_c ≤13.0 mHa and λ_eff <46.98.

| Run | Shape | e_c (mHa) | λ_eff |
|---|---|---:|---:|
| cpu123001 / cpu123001_LM | 9/127/45 | 99.373751684 | 48.519620109 |
| cpu123002 / cpu123002_LM | 9/127/45 | 95.177372532 | 48.714070014 |
| warm9 / warm9_polish | 9/127/45 | 13.727549453 | 46.955348377 |
| checkpoints / repair45 | 9/127/45 | 13.821322073 | 46.991677884 |
| checkpoints / deep_15_95_29_finish | 15/95/29 | 12.475784722 | 46.969757582 |

## Exact omission trials

This table takes the smallest measured e₂ per requested size and implementation. Every listed edge was checked at all observable low ANF coefficients 9, 11 and 13. For A = 1501 there are 281 observable checks per edge. A reduced rank alone receives no L12 credit.

| Trial | F | e₁ (mHa) | e₂ (mHa) | λ_eff | M16 |
|---|---:|---:|---:|---:|---|
| cpuF01_all20_12401_fit2 | 1 | 19.739458 | 20.922251 | 46.933067 | B14=20 L12 |
| cpuF02_mix_12402_fit0 | 2 | 34.617025 | 28.264502 | 47.349820 | B12=20 L12, B14=16 L12 |
| cpuF05_mix_12405_fit0 | 5 | 95.266308 | 88.741635 | 50.198993 | B6=20 L12, B8=20 L12, B10=20 L12, B12=20 L12, B14=16 L12 |
| cpuF06_mix_12406_fit0 | 6 | 143.175020 | 139.154723 | 51.479351 | B4=20 L12, B6=20 L12, B8=20 L12, B10=20 L12, B12=20 L12, B14=16 L12 |
| cpuF07_mix_12407_fit0 | 7 | 227.225265 | 224.440038 | 53.141575 | B2=20 L12, B4=20 L12, B6=20 L12, B8=20 L12, B10=20 L12, B12=20 L12, B14=16 L12 |
| cpuF08_mix_12408_fit0 | 8 | 371.035195 | 497.213242 | 56.229733 | B2=20 L12, B3=20 L12, B5=20 L12, B6=20 L12, B8=20 L12, B10=20 L12, B12=20 L12, B14=16 L12 |
| cpuF09_mix_12409_fit0 | 9 | 476.857478 | 668.918485 | 58.581820 | B2=20 L12, B3=20 L12, B5=20 L12, B6=20 L12, B8=20 L12, B9=20 L12, B10=20 L12, B12=20 L12, B14=16 L12 |
| cpuF10_mix_12410_fit0 | 10 | 603.088003 | 824.147504 | 59.937548 | B2=20 L12, B3=20 L12, B4=20 L12, B6=20 L12, B7=20 L12, B8=20 L12, B9=20 L12, B10=20 L12, B12=20 L12, B14=16 L12 |
| cpuF11_mix_12411_fit0 | 11 | 646.596954 | 897.490069 | 60.861378 | B2=20 L12, B3=20 L12, B4=20 L12, B5=20 L12, B7=20 L12, B8=20 L12, B9=20 L12, B10=20 L12, B11=20 L12, B12=20 L12, B14=16 L12 |

## Search and reproducibility

The new topology compared the #106 tree with local rotations and leaf exchanges. It tested 5516 splits and changed 25. The last recorded D15 stage is 401/1144. The #98 schedule uses exact Schur refreshes, signed L-BFGS and projected LM, with #113 StageLM at major milestones and fine4 packet rounding on the final free set.

The CPU projection uses lane labels, signed costs, a free common quartet parity on chains, and exact conditional PSD updates. The CUDA solver uses label elimination over the five lanes, disjoint or chained batches, two-row conditional trellises and masked relaxation. The experiment is a finite search. These misses establish no impossibility bound.

The 9/127/49 initializations use two distinct Gram-preserving rotations of the pivot decomposition. This ensures diversity even where #105 does not need its randomized fallback. The optimizer uses the read-only #105 matrix with mmap mode r. Its SHA-256 is `2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e`. The raw FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.

Worker peak RSS was 713,039,872 bytes. The device-wide peak sampled during GPU launches was 2,415 MiB including external overlap. PyTorch peak reserved memory was 958,398,464 bytes and peak allocation was 669,377,024 bytes. The last device reading was 5386 MiB with 1 compute PIDs. Device-wide sampling is periodic. The allocator peaks are internal counters.

The warm run initially paused because the monitor counted the virtual environment child as a separate user. It resumed at the saved continuation state. A later external CUDA process caused a checkpoint at D15 stage 320. The monitor records device-wide use in [hardware.csv](hardware.csv). No external process was stopped.

The [independent handoff check](handoff_check.json) reconstructed 450,300 address/batch/split combinations and verified 2,638,758 parity equations. [Loader decomposition](loader_handoff.json) · [Results and complete ranks](results.json) · [Raw endpoint records](raw_replay.json) · [Continuous replay](continuous_replay.json).

Run the following from this directory in a native PowerShell session to verify the retained data. Use a fresh copy without generated runs for retraining. The solver uses wall-clock stage budgets, so reruns can vary. See [training commands](train.ps1).

```powershell
.\verify.ps1 -Fresh
```

## Export SHA-256 digests

- margin_fit0.npz `9b535665cce6f02ee9384dba60441810fb997f290d0b128b753ae8aa85687970`
- margin_fit1.npz `6508e78e5dae83f2bacbb5c30a8830c453655a1947a424eeb78a799eb370bdfc`
- margin_fit2.npz `122c01b4c1273e120aa875c357dcf1a3241befa7bc82c1409b95a4c2de8446fd`
- margin_import.npz `7cc996d40002f09a73468bf49609409c58b189c94b40ec643f9059f5100278ae`
- pair111_fit0.npz `dfce2269238d919d5243f7aa47ed0bbc2ef31776845ff3012fbddfbb033d79b0`
- pair111_fit1.npz `ad53cad234c7edf261c2b6cd153a8e960f4910cea07705864dd7c38d8f9ee225`
- three_fit0.npz `d8ff45d2c33675314c3467dc38d9eab8da81b0e9e69855a0b477aa6dd4b4b327`
- three_fit1.npz `092e530daf5c9d8188734da3211988cd8e2ad185766feab239bf2be9eea478ce`
- three_fit2.npz `f7ca996e4ac756f5a331352c29c38e558720a862d525d48b85cb3d8b9e4f129b`
- three_import.npz `bcb4886eb49dfc02598baa98b6f0e7af38f62342694351403b0167bd2e894791`
