# TITAN 151 · FeMoCo76o113e · job 04dc

**Linux build and CPU integration smoke passed.** The two real 04c sources passed official chemistry before and after the short fixed-word polish. The reduced three-follower searches missed the chemistry gate on both shapes. No A100 execution, live Drive operation, circuit compilation or score certification was performed. No upload was made.

The drop-in is `job_04dc_v10_a100_bank98_mega_sub240m.py`. Both local copies have SHA-256 `220f515d632b085b2023da84483dbdd0981e5b9041d60dbd3b75f0ef56c885f7`. The existing V9 engine, Python packages, official evaluator and molecular inputs used by 04db are required. No extra queue file is needed. The script embeds all seven C++ source units, exposes eight functions and builds one Linux shared library.

## Coordinator command

Run this one PowerShell command only when ready to enqueue.

```powershell
rclone copyto --immutable "D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_a100_overnight\job_04dc_v10_a100_bank98_mega_sub240m.py" "gdrive:vqcc_chem_colab_v9_sub200m/queue/job_04dc_v10_a100_bank98_mega_sub240m.py"
```

The default invocation is `python3 -u job_04dc_v10_a100_bank98_mega_sub240m.py`. The script accepts `--backup /content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300`. It locates the installed engine at `/content/titan_7bbe6381f300/colab_v9_sub200m` or accepts `--engine`. It recognizes the two different 04db folder names ending in `sub243m_push` and `sub243m` plus 04e, 04d, 04c and 04b. It scans the base filenames used by these jobs on both Drive and the engine's local runs. Older jobs do not always store the precision used for training. All candidates are re-evaluated in FP64 with the official raw FCIDUMP and fixed shifts. Only actual seven-bit arrays, shapes and fixed shifts qualify.

Three concurrent shape subprocesses are the default. Each first disables TF32 before engine initialization and checks again after V9 startup. The local tests set `CUDA_VISIBLE_DEVICES=""` and OMP, MKL and OpenBLAS thread counts to one. They did not import torch. The two TF32 backend assignments and initialization order were checked statically. CUDA execution and the GPU-only near-miss relock remain untested.

## Chemistry replay

| Shape | Max sign-adjusted vector difference | Source e1 mHa | Source e2 mHa | Source λ_eff | Best fixed λ_eff | Fixed e1 mHa | Fixed e2 mHa |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11_127_35 | 8.327e-16 | 17.828345358 | 17.201343303 | 46.98329959 | 46.92285038 | 17.82861150 | 17.20726484 |
| 12_111_35 | 8.049e-16 | 18.420134605 | 19.310566692 | 46.99853699 | 46.94838974 | 18.42005100 | 19.32816638 |

The CPU path independently decoded and contracted the Hamiltonian and compared both errors against the unmodified `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words` on the same serialized W and H2_I. Maximum discrepancy over the 18 stage checkpoints was 0.000e+00 mHa. The tolerance was strictly below 1e-12 mHa. The raw FCIDUMP SHA-256 was `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. All eight address-size tests and every final-bank length from 1 to 16 passed. Exact hashes and replay results are in `smoke_results.json` and the stage receipts.

| Reduced arm | Bank rows proposed | Rows accepted | Best H0 stage | e1 mHa | e2 mHa | Chemistry |
|---|---:|---:|---|---:|---:|---|
| 11_127_35 | 1388 | 173 | fixed147_0 | 26.0734341 | 20.7752579 | miss |
| 12_111_35 | 1310 | 195 | fixed147_0 | 26.6262336 | 23.4165112 | miss |

Each H0 trial used all real addresses, all three L12 pairs, shortened placement and coset lists, one bank refresh, three discrete sweeps, a one-body rebuild, a coupled fit and the shortened #147 polish. Both trials enforced m16 on all three followers. The smoke also polished the passing base separately. Its fixed-word candidate is a baseline without followers. A successful smoke only confirms the tested software path. For the smoke, WSL executes the Linux code, ctypes kernels and constrained search. A Windows Python process with a hard working-set ceiling evaluates the large FP64 tensors, derivatives and coefficient refits. Its only transport is local files and pipes. Colab uses the in-process backend.

## Portfolio and persistence

- H0 has three L12 pairs. H1 uses four m20 followers and three L12 pairs. H1_L14 and H1_L13 impose the full-bank or even/odd XOR checks on those four m20 followers.
- H2B3 uses five m20 and three L12 followers. H4full has four m20 and four L12. H5_m18 uses four m18 and four L12. H6 uses a shared five-node chain for four m20 followers and five disjoint L12 pairs. These counts follow the requested portfolio. Several old #144 labels used fewer followers or a mixed first rank.
- A separate 91-row fixture exercised the production matching and label updates for all eight layouts, with a final incomplete bank. See `validation.json`. This test checks algebraic constraints, with no molecular score attached. SciPy warns that the one-thread setting is passed through to HiGHS.
- Every stage writes `candidate.npz` atomically, then a hash-bearing `metrics.json`. Both are mirrored immediately and checked by hash. Each path includes a source hash, a script hash, an execution mode, an arm and a stage below `V10_job04dc_bank98_mega_sub240m`. Check `passes` inside the metrics before selecting a candidate. The smoke reconstructed all 18 checkpoints from a local Drive replica, including repair of a deliberately torn local NPZ for each shape. Cloud FUSE behavior has not been measured.
- A second discovery test used the real 04d and 04c versions of 12_111_35. It chose 04d at 19.290220479 mHa over 04c at 19.310566692 mHa. It deduplicated a copy, rejected a torn archive and a six-bit input, and exercised the short 04db folder alias. The smoke itself used the two requested 04c files. Shape selection prefers a passing candidate with the lowest e2. When none passes, a candidate with 20 < e2 ≤ 21 gets a quick fit, V9 relock and fixed-word recovery. A failed rescue is recorded and excluded.

## Ranking projections

These are H1 planning estimates at λ_eff = 46.94. Actual queue order uses each selected base's measured λ_eff. The nine #143 reference rows reproduced the reference Q, fixed Toffoli count, CCX/pass and projected score. A values without a table entry use the nearest A scaled by H16. The m18 arm interpolates between m16 and m20. Actual loader cost needs circuit verification. The supplied 243.73M target is not guaranteed by the H1 layout.

| Shape | A | H16 | Q | Fixed T | CCX/pass | Projected M | Units |
|---|---:|---:|---:|---:|---:|---:|---|
| 13_95_33 | 1311 | 82 | 405 | 5711 | 3375.00 | 236.892 | table |
| 14_95_29 | 1406 | 88 | 405 | 5554 | 3504.00 | 238.812 | table |
| 14_95_30 | 1406 | 88 | 405 | 5648 | 3504.00 | 240.599 | table |
| 14_95_31 | 1406 | 88 | 405 | 5744 | 3504.00 | 242.424 | table |
| 12_107_34 | 1360 | 85 | 405 | 5999 | 3384.55 | 242.730 | H16-scaled from A=1406 |
| 12_111_33 | 1408 | 88 | 405 | 5913 | 3498.00 | 245.409 | table |
| 11_111_39 | 1297 | 82 | 405 | 6172 | 3375.00 | 245.656 | H16-scaled from A=1311 |
| 15_95_27 | 1501 | 94 | 405 | 5548 | 3735.00 | 247.481 | table |
| 12_111_35 | 1408 | 88 | 405 | 6100 | 3498.00 | 248.964 | table |
| 15_95_29 | 1501 | 94 | 405 | 5751 | 3735.00 | 251.340 | table |
| 11_127_33 | 1473 | 93 | 405 | 6051 | 3599.50 | 251.892 | table |
| 11_127_35 | 1473 | 93 | 405 | 6245 | 3599.50 | 255.580 | table |

## Reproduction and resource limits

Run from the forge directory in Ubuntu WSL with access to the local V9 package, the official verifier and Windows Python via interop.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TITAN_TF32=0
python3 -m py_compile job_04dc_v10_a100_bank98_mega_sub240m.py
/usr/bin/time -v python3 -B -u job_04dc_v10_a100_bank98_mega_sub240m.py --smoke --cpu --shapes 11_127_35,12_111_35
python3 -B validate151.py --cpu
```

The discovery fixture runs with `python -B check_discovery151.py --cpu` in Windows PowerShell. The compiler was g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0. The command used `g++ -O3 -shared -fPIC -std=c++17`. The shared object loaded and all kernel symbols resolved. The build, smoke, full matching fixture and discovery test returned zero.

| Process | Peak RSS bytes | Limit bytes |
|---|---:|---:|
| Linux compilation child maximum | 145,702,912 | 400,000,000 |
| Linux CPU smoke driver | 123,834,368 | 240,000,000 |
| Windows math host | 210,014,208 | 240,000,000 |
| Linux production matching fixture | 146,849,792 | 240,000,000 |
| Windows discovery fixture | 210,006,016 | 240,000,000 |

Linux peaks use `getrusage`. The enclosing `time -v` also includes the compiler. Windows uses `GetProcessMemoryInfo` peak working set and `SetProcessWorkingSetSizeEx` on the current process only. See `smoke.log`, `validation.log` and `discovery_test.log`. The job source and ported kernels are Apache-2.0. Original source credits accompany the handoff in `NOTICE` and `LICENSE`.
