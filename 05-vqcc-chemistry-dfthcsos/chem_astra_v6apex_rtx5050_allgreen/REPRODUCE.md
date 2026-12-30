# Reproducing V6-APEX

Use native Windows PowerShell, the GPU environment below and MinGW g++ with AVX-512 support. Extract the source archive into a fresh child of the competition's sota_strike directory. The relative official package must be available as ../../data/official/verifiers/dfthcsos. Only the packaged FCIDUMP and fixed shifts supply numerical inputs. The source archive contains no model or trained grid.

## Local environment and release checks

For verification only, extract the verified tables beside the sources and run the first two blocks. Use a fresh directory, since running a check creates process logs and new aggregate receipts. The Windows host needs to support nested job objects. Each CPU helper limits its memory commitment to 1,430,000,000 bytes and its working set to 330 MiB. The native build has a 420,000,000-byte per-process commitment ceiling.

~~~powershell
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = $PWD.Path
$env:TMP = $PWD.Path
$env:TEMP = $PWD.Path
$env:CUDA_CACHE_PATH = Join-Path $PWD.Path 'cuda_cache'
$env:TORCH_HOME = $PWD.Path
$env:TORCHINDUCTOR_CACHE_DIR = $PWD.Path
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -B -u build.py
~~~

~~~powershell
& $py -B -u variants.py check
& $py -B -u physical_verify.py
~~~

One independent CPU interpreter verifies every fixed-shift value, integer field type, reconstructed orbital and SHA-256. It calls the pinned official evaluate_dfthc_angle_words function. The second audit runs this function on the exact words after planting the #61 controls and compares the six scalar metrics.

## Regenerating from the raw inputs

Use only the first block above for setup in a source-only extraction on a free RTX 5050. The GPU driver and PyTorch 2.11.0+cu128 supplied NVRTC during this run. TF32 was disabled. The recorded interpreter was Python 3.13.7 with NumPy 2.5.5 and SciPy 1.18.1.

The following commands give the accepted branches and the main diagnostics in serial replay order. During the measured run some CPU jobs overlapped independent GPU stages. Each GPU process checks the device, holds a mutex, and limits the allocator to 2,688 MiB. The supervisor samples total device memory and waits for zero between jobs. Check each command's exit status before continuing. BLAS or device differences may alter the optimizer's path and the names of retained candidates. Use the resulting stage reports to select the corresponding grids. A second full training replay was not performed.

The A, B, C and D lineages are independent cold starts. Aq and As use the 64-wave and first 320-wave versions of A. The final A release uses the two-pass focused grid.

~~~powershell
& $py -B -u sweep.py
& $py -B -u orientation.py
& $py -B -u test_chain.py
& $py -B -u serial.py A/continuous B/continuous C/continuous D/continuous
& $py -B -u audit_vectors.py A B C D
& $py -B -u serial.py A/probe/both/refined B/probe/native/both C/probe/native D/probe/native/both
& $py -B -u endgame.py A --stage probe --suffix _q64
& $py -B -u cotrain.py Aq 4/690/6/0/6/2/6 6/690/6/0/6/2/6 8/690/6/0/6/2/4 10/690/6/0/6/2/4 12/690/6/0/6/2/4
& $py -B -u restore.py Aq p4k6s690v0/early/28/1
& $py -B -u serial.py A/lock/probe/best/2 A/focus/focus/lock
& $py -B -u endgame.py A --stage lock --suffix _shl
& $py -B -u endgame.py A --stage focus
& $py -B -u cotrain.py As 4/690/6/0/7/2/16 6/690/6/0/7/2/18 8/690/6/0/8/2/22 10/690/6/0/9/2/26 12/696/6/0/10/2/30 11/690/6/0/10/2/30
& $py -B -u restore.py As p6k6s690v0/pre/5 p8k6s690v0/pre/5
& $py -B -u offset_fit.py As rp8k6s690v0pre fresh1 shift8b
& $py -B -u fine.py As p10k6s690v0/pre10/15/5
& $py -B -u parallel_fit.py As pre10 s0x0 axis10
& $py -B -u serial.py As/joint4/p4k6s690v0/100 As/joint6/p6k6s690v0/125 As/joint8/p8k6s690v0/150 As/joint10/p10k6s690v0/175 As/joint12/p12k6s696v0/200 As/joint11/p11k6s690v0/200
~~~

### Focused 11/127/42 grid

~~~powershell
& $py -B -u cotrain.py A 11/690/6/0/10/3/45 12/696/6/0/10/3/48 12/690/6/0/10/3/48 10/690/6/0/10/3/32 12/693/6/0/10/2/35
& $py -B -u serial.py A/joint11/p11k6s690v0/180 A/joint12/p12k6s696v0/240/wide
& $py -B -u push.py A p11k6s690v0/f11/12/4
& $py -B -u coupled.py A f11 ax0x1 jointFit11
& $py -B -u duo.py tune A jointFit11 joint0 strict11
& $py -B -u duo.py A p12k6s696v0/f12deep/38/5/3
& $py -B -u joint_moves.py A f12deep opt0x0 two12 4 22
& $py -B -u surface.py A f12deep opt0x0 sweep12 5 19
& $py -B -u trim.py A sweep12 c2x1 p12k6s696v0 trim12
& $py -B -u strict12.py A sweep12 c4x1 strict12
& $py -B -u cotrain.py A 12/714/6/0/10/3/45/240 12/717/6/0/10/3/45/180 12/705/6/0/10/3/45/120
& $py -B -u cotrain.py A 13/696/6/0/10/2/40 14/696/6/0/10/2/36
~~~

### Lower-cost control and audits

~~~powershell
& $py -B -u serial.py D/lock/probe/native/2 D/focus/focus/lock
& $py -B -u endgame.py D --stage focus
& $py -B -u cotrain.py D 9/690/6/0/10/2/40 8/690/6/0/8/2/36
& $py -B -u cotrain.py D 10/690/6/0/10/3/48 11/696/6/0/10/3/45
& $py -B -u duo.py D p9k6s690v0/fit9/8/3/0
& $py -B -u duo.py D p10k6s690v0/fit10/14/4/0
& $py -B -u duo.py D p11k6s696v0/fit11/24/4/0
& $py -B -u surface.py D fit10 opt0x0 sweep10 5 18
& $py -B -u surface.py D fit11 opt0x0 sweep11 4 17
& $py -B -u schedule.py submission_11_127_42_f11_strict11.npz submission_11_127_42_f12_trim12.npz submission_11_127_42_f12_strict12.npz
& $py -B -u schedule.py submission_11_127_37_f10_sweep10.npz
& $py -B -u compact.py submission_11_127_42_f12_trim12.npz 1
& $py -B -u compact.py submission_11_127_42_f12_strict12.npz 2
& $py -B -u compact.py submission_11_127_37_f09_fit9.npz 1
& $py -B -u compact.py submission_11_127_37_f10_sweep10.npz 1
& $py -B -u ordinary_extra.py submission_11_127_37_f10_sweep10.npz
& $py -B -u diagnose_widths.py
& $py -B -u variants.py
& $py -B -u physical_verify.py
& $py -B -u report_data.py
& $py -B -u chart.py
~~~

The first GPU launch inherited its supervisor's CPU memory ceiling, exited before initialization, and contributed no numerical state. Both processes were gone and a 0 MiB reading was confirmed before the corrected launch. The source archive contains the final code. The run directory retains that failed launch and the stage input hashes. Separate diagnostics include synthetic tests, a quadratic proxy and deliberately coarse first-phase integer projections. They do not feed a released state.

## Using the parity constraints

For an archive, apply schedule.plant_sign_gauge(angle_words, tree_edges, 5, gauge) with the five integers from its constraints file. The integers exceed 64 bits and must be preserved exactly. Each constraint mask P maps the low six bits of each of ten words to a syndrome. The mask is identical on the two halves. XOR accumulation must return G[address // 16] XOR L[address % 16]. The first 76 rows cover one-body directions, then each block of B rows belongs to its own two-body group. The order array records the initial permutation. A fresh one-body eigenbasis may be fitted later. The stored integer rows are already ordered.

The initial batch has five additional control bits in the physical M16 ledger. Every subsequent transition cancels those five bits. The fan maps reconstruct the 30 payload bits from retained mixed columns, the high term and the low term. The control functions reproduce the remaining five physical bits. The rank audit operates directly on all 35 bits and only legal addresses, including the final singleton. A different gauge, seed, tree, column order or row order needs new validation. Keep the encoded words on zero-amplitude branches.
