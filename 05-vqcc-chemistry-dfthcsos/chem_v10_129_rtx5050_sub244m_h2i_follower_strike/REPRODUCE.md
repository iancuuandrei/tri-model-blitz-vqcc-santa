<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing the FeMoCo #129 results

Use a native Windows CPython 3.13 environment with NumPy, SciPy and psutil, the original project directory structure, the packaged dfthcsos verifier, fixed shifts, FCIDUMP and Windows Kickmix runtime. No network service is needed. The 19-file ZIP holds 15 KMBs, the factorization, the tree and the Apache license and notices.

## Check the winner without training

From this directory, the following commands validate the inventory and the archive before a fresh unmodified official 64-shot evaluation. The independent chemistry-only check can also write a new receipt. Run the manifest test first because new receipts change the inventory.

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE=$env:PYTHONUTF8='1'
$env:TMP=$env:TEMP=$env:TMPDIR=$env:PYTHONPATH=$PWD.Path
$env:CUDA_VISIBLE_DEVICES=''
$env:RSS126='250000000'
python -B manifest129.py
python -B recheck.py
python -B verify_raw_fcidump.py receipts/replay_new.json compiled_best/submission.npz
~~~

The hash list excludes itself. The verifier derives the submission digest from the circuits, NPZ and tree. The ZIP file, submission and NPZ therefore have three different SHA-256 values.

## Research lineage

* The main run used the Windows GPU virtual environment identified in #123. Its torch allocator was limited to min(0.27, 2200 MiB / device bytes). The device guard only consults free memory, backing off for 30 seconds up to 20 minutes below 2400 MiB. The CPU helpers and worker use explicit hard working-set limits. Do not run optimized Python with assertions disabled.
* The pinned #106 matrix is opened as a read-only memory map. The context and input pins are local copies. Run snap.py for the small initial correction. The winning lineage is the #100 release, start, fixed, fixed2 and lower. The larger one-body snap head is a side experiment. The most useful search files are waves.py, project129.py, tight129.py, track2.py, rescue.py, reduce129.py and maximize.py. The independent replays never use the packed matrix.
* The original Python queue entries are archived under runs. For a new search use a fresh copy of the source and dependencies in an isolated run directory with empty exports, runs, receipts and queue folders. The worker consumes numbered queue scripts once in sorted order. Use entries 003 through 013 from runs, followed by the empty stop marker. Entries 001 and 002 were superseded during startup. The final source runs the corrected subspace-preserving L10 path from entry 006. The raw event log also retains the earlier discarded rank check. The initial CPU and GPU guards are already adapted in these source files. The bootstrap extraction in prepare129.py was a one-time porting step.
* With the original environment variables above, use the CUDA virtual environment to run worker.py waves after snap.py. Set CUDA_VISIBLE_DEVICES to 0 and CUDA_CACHE_DISABLE to 1, and direct TORCH_HOME, TORCHINDUCTOR_CACHE_DIR, CUDA_CACHE_PATH and TRITON_CACHE_DIR to the new run directory. Queue entries 008 and 009 are the two sequential seven-lock runs. The resulting 7-bit endpoints are sufficient to reprice without repeating GPU search. Numerical paths can vary across hardware and libraries.
* compile129.py takes export stems. In a clean output copy, run it first for start and then for head, fixed, fixed2, lower and m14. It compares #124 strict J=5 programs with eligible Apache alternatives, reuses compiled bytes only for matching deltas and sign gauges, and runs audit129.py independently for each family. B10, B12 and B14 of the winner come from #125. strict129.py emits a separate all-strict J=5 family on the winning angle words. native_mutations.py tests additional faults on the winning family.
* native129.py takes one or more compiled export stems and uses the unmodified evaluate_circuits at 64 shots per address under salt 129-native. The other full-circuit audit splits 64 shots over four distinct 16-shot salts. recheck.py validates the final ZIP members and uses a fresh 64-shot salt, 129-package. These are native Windows results. No WSL certification is included.
* bundle.py checks the raw receipts, complete loader audits, 7-bit words, hashes, resource totals and score before building the ZIP. report129.py renders RESULTS.md. The JSON includes every raw record, loader costs and the optimizer event stream. Search checkpoints under runs may fail chemistry. Only promoted checkpoints are stored under exports.
