# Reproducing V5-APEX

Use native Windows PowerShell, the specified Python environment and an empty directory directly under the same competition's sota_strike folder. Extract source.zip there. Never replay over a completed run. Stage directories and log files use exclusive creation. The official raw files and evaluator must be present in ../../data/official/verifiers/dfthcsos. No previously trained matrices are required. The CPU evaluator and cost model are imported unmodified, with bytecode writes disabled.

The recorded environment was Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128, an RTX 5050 Laptop GPU on device 0, and MinGW g++ 13.2.0 on an AVX-512 CPU. Source is Apache-2.0. The official competition package is a separate dependency. Review LICENSE, NOTICE and notices/ for attribution. Replaying a different GPU or BLAS may change optimization paths and hashes. The digest manifest refers to the measured run.

## Cold runs and chemistry

~~~powershell
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
& .\build.ps1
& $py -B -u selftest.py
& $py -B -u serial.py R14/continuous R11/continuous R13/continuous R22/continuous
& $py -B -u serial.py R14/probe R11/probe R11B/continuous R11B/probe
& $py -B -u audit_vectors.py R14 R11 R13 R22 R11B
& $py -B -u stage2.py R11B R14 R11
~~~

The supervisor waits for each GPU worker to exit and for a zero device reading. A Windows mutex serializes V5 workers. Torch's allocator is limited to 2,688 MiB and TF32 is disabled. Readbacks run as a separate interpreter with CUDA hidden. The original measurements staggered some CPU checks and counting work during unrelated GPU optimization. Serial replay is simpler. The first R14 worker used an earlier CLI with an additional unused branch. Its cold routine and numerical kernels are unchanged. Stage events contain the local source digests at launch. Diagnostics, reporting and later stages were developed while earlier jobs were running.

Every cold start loads the pinned FCIDUMP and fixed shifts, then runs pivoted Cholesky, spatial grouping, PSD Procrustes, 600 positive projection steps, 7,600 positive-cone steps and five signed solves. The signed solves use 11,000 / 12,500 / 10,500 / 11,500 / 10,000 steps with gamma 8.0319e-6 / 2.4096e-6 / 4e-7 / 4e-8 / 0. No continuation of the zero-gamma interval was used. Continuous arrays are separately hashed NPY states. The CPU continuous audit sets offsets to zero for the raw e2 readback, since offsets do not enter that error. It uses the actual retracted weights and offsets for corrected e2, gap and normalization.

The paired 64-wave probes cross a balanced cluster tree or a skewed tree with either 2,000 steps at gamma 4e-7 or eight 250-step blocks with a frozen tangent to the concave tree cost. The tangent differentiates the carrier through W and U. The skewed tree minimizes a dynamic program over contiguous intervals of the cluster leaf order, with a quarter-length minimum child and a 35% grid-distance weight. An integer readback selects the lowest e2. All three winning states use the skewed tree and tangent. The two primary finalists run 320 waves and a 260-wave continuation from wave 160. R11B runs a second complete pass before that continuation. CPU recovery uses the better hard grid, fresh one-body matching, offset correction and fixed-gap optimization.

## Concentrated followers

~~~powershell
& $py -B -u screen_books.py R11B 7400 7418 7437 7461
& $py -B -u screen_books.py R11B 8100 8101 8102 8103 8104 8105
& $py -B -u book_fit.py R11B 2/8102 4/8105 3/8105 1/7461
& $py -B -u book_fit.py R11B 2/9112 2/9114 3/9112 2/9115/7 1/9112/8
& $py -B -u rematch.py R11B fit3r6s9112 fit4r6s8105 fit2r6s9114 fit2r7s9115
& $py -B -u book_fit.py R11B 3/10110 4/10110 3/10112 4/10113 3/10115
& $py -B -u diagnostics.py rematchfit2r6s9114 rematchfit2r7s9115 rematchfit3r6s9112 rematchfit4r6s8105 fit1r8s9112 fit2r6s8102 fit3r6s8105
& $py -B -u book_recover.py R11B rematchfit2r6s9114/f2r6 rematchfit2r7s9115/f2r7 rematchfit3r6s9112/f3r6 rematchfit4r6s8105/f4r6 fit1r8s9112/f1r8
& $py -B -u serial.py R11B/follow3/f3r6/160 R11B/follow4/f4r6/160 R11B/follow2/f2r7/160
foreach ($stage in 'follow3','follow4','follow2') { & $py -B -u repair.py R11B $stage }
& $py -B -u serial.py R11B/followDeep3/f3r6/deep
~~~

The first screen originally used the filename R11B_book_screen.csv. The current script includes the first seed in both screen filenames. These approximate screens use a blocked gradient contraction. The retained fits recompute the full FP64 residual. Small numerical differences or ties in the assignment can change the diagnostic score. The CPU diagnostic contains no publication step.

Each paired support comprises the ten indices ending at batch k, with identical syndrome masks on the two sets of five words. A full-radius signed trellis prices the 64 choices per word under a local diagonal model. G and L are optimized alternately on blocks of 16 including the partial final block. Hungarian matching moves only the 76 one-body addresses among themselves and the B directions within each group, moving W with its row. The subsequent search tests exact changes to the projector residual. The 9xxx seeds place protected pairs on terminal rotations. The 10xxx trials use complementary three-bit spans. The masks, labels and permutation in each constraints JSON refer to the canonical input archive with the matching hash. Mixing another grid, changing the tree, or clearing zero-amplitude words can invalidate the checks.

## Counting and final readback

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
Get-ChildItem -File 'submission_*.npz' | ForEach-Object { & $py -B -u schedule.py $_.FullName }
& $py -B -u schedule.py runs/R14/endgame/candidates/null2/candidate.npz runs/R11/endgame/candidates/null2/candidate.npz runs/R11B/f3r6/candidates/augmented3/candidate.npz
& $py -B -u schedule.py runs/R11B/repairfollow3/candidates/augmented3/candidate.npz runs/R11B/repairfollow4/candidates/augmented3/candidate.npz
& $py -B -u audit.py
& $py -B -u schedule.py runs/R11B/repairfollow2/candidates/weight2/candidate.npz
& $py -B -u additional_refit.py
& $py -B -u records.py
& $py -B -u verify_tables.py
& $py -B -u visual.py
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding utf8NoBOM gpu_final.csv
~~~

The first five internal count-only inputs are diagnostics. The additional weight2 run carries a second one-body solution of the GPU continuation. The promotion script checks its existing strict receipt and reopens the release through an independent CPU subprocess. It appends this readback to the ledger. The release builder includes all distinct strict weight and offset refits, with a pointer to the matching grid in strict_variants.csv. The additional refit script runs once, after the primary readback and only when the weight2 archive meets the strict gate. When replaying a different numerical trajectory, use the actual best paths named in its reports. schedule.py plants deterministic high sign functions, checks vector equivalence, counts paired writes and high steering, and replays the truth vectors and measurement witnesses. It emits no circuit. paired.py handles the structured 16-row subspace without materializing a large beam. The active widths are recomputed independently for both 8- and 16-row banks. The count-only schedule uses 1,500 suffix orderings, target reductions 18/16/14 on ordinary batches, no dead-bank packing, and one native search thread. Three-plus-eight counts are exact for the schedule found by this adaptation. They are conditional estimates for an eventual compiler.

Once a clean replay is complete, running release.py with no argument creates the source and verified-table archives and the file manifest. Existing archives are protected from replacement. The verifier checks the final audit, the archive CRCs, each archived file against its original and the on-disk manifest. Before running any new audit in the measured directory use the command below. Rechecking chemistry creates a new process log and new aggregate receipts.

~~~powershell
& $py -B -u release.py check
~~~
