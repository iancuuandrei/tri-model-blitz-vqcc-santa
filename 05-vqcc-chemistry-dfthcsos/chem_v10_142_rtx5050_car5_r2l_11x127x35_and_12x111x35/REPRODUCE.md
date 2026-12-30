<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing experiment 142

The numerical inputs are the two job04c winners in `inputs`. Their source digests appear in the paired metrics JSON files. The original FeMoCo76o113e FCIDUMP and fixed shifts come from the packaged Windows verifier. The official files are read in place. The numerical search uses the #139 packed surrogate M and context checked by Chemistry against inputs.json. It reads no other candidate archives. The scoring stages use the packaged integrals and fixed shifts directly.

The original #139 numerical modules, local native libraries and notices retain Apache-2.0 provenance. The v10_mega_compile_b95 CLI, engine38, engine47, guard and price tables are from #140. The compiler imports its read-only sibling dependencies and native Kickmix through guard140. The 1,473-row cache89 racer under legacy134 is from the #134 source package, paired with the leader DLL used by #140. prepare142.py extracts the A100 job_04d projectors and the #140 detector’s unchanged linear algebra functions. The local trellis adaptation races four seeds and reuses the predecessor price buffer in 32-row chunks. It records the actual seeds.

## Numerical run

Use an empty output tree for a fresh reproduction. The supplied tree contains completed evidence. Preserve it and run in a separate copy with the same relative sibling paths if repeating the experiment. Windows PowerShell, the Python environment in env.ps1, the RTX 5050 and the local sibling data are required. The worker limits its working set before loading torch. It requires the device to be idle, monitors NVML v2, and sets a 2,380 MiB PyTorch allocator ceiling. CUDA cache and Python bytecode writes are disabled. The older v1 NVML counter included driver-reserved bytes, so an initial preflight stopped before the search. All completed device measurements use the v2 fields.

The unmodified launch script sets the current directory and temporary files to this workspace. The first three B14 trials on 11/127/35 used the full 320 iteration settings before a clean stop at a wave boundary. The original variants are retained under inputs with pilot_ and resumed_ prefixes. The current campaign entry point makes that same stop explicit in pilot mode. The worker caches all 10 initial projections, then returns after the third first-wave fit. The original pilot used a halt file for this boundary. The second launch skips complete waves by their receipts. Keep one GPU worker at a time and confirm driver use is zero between runs.

~~~powershell
. .\env.ps1
& $py -B prepare142.py
& $py -B raw142.py inputs\11_127_35.npz inputs\12_111_35.npz
.\launch.ps1 pilot
# Confirm that the pilot driver receipt shows an idle device before resuming.
.\launch.ps1 resume
~~~

stage1.py runs the two serial branches, stage2.py uses longer prefix relaxation and new legal edge placement, and stage3.py refines coefficients at unchanged loader constraints. Each branch is time bounded. The exact attempted wave sequence is recorded in runs/events.jsonl. Elapsed-time decisions can vary on a different host. The last stage writes the stop marker. The read-only reference code outside the workspace is not patched.

## Verification from saved numerical tables

Use finalize142.ps1 only with the device idle. It hides CUDA, selects the best passing table for each shape and any additional screen below the reference, and runs the raw replay, compiler, native fault tests and official Windows verifier. It skips already complete receipts. To repeat verification independently, use a fresh copy without the generated compiled directories or verification receipts. All numerical processes use one thread. Raw replay and initial compilation used a 220,000,000-byte working-set setting. Windows reported 244,391,936 peak bytes during the first full-family attempt, under the user limit but above the inherited 240,000,000-byte assertion. The final runs applied 155,000,000 bytes after imports using rss142.py. Both families repeated the full verification. Peak process RSS is recorded in bytes. No WSL run or submission is part of this verification.

~~~powershell
. .\env.ps1
.\finalize142.ps1
python -B report142.py
~~~

compile142.py calls v10_mega_compile_b95.main with three GL(11,2) shears, 64 shots, the physical NPZ and standalone tree. It retains any cheaper, symbolically valid cache89 challenger for the compatible 1,473-address dense loaders. faults142.py adapts #139's last-address fault tests to conditional gates. official142.py runs unmodified dfthcsos.verify.verify with the empty salt and checks resource arithmetic and all raw metrics. It only bundles a submission for a verified improvement over #134. All projections are heuristic until the complete circuits pass the independent checks.



The CPU run also used prefetch142.py and earlypool142.py to evaluate groups of batch searches with the same CLI arguments in parallel. Duplicate searches can occur when the main verifier reaches a loader already being evaluated. The workers use separate directories and publish cache entries with no replacement. The 15-loader invocation checks both table and KMB digests on reuse and repeats all loader and family tests. Cached searches are optional for reproduction. legacy_b0.py additionally tests #134 cache89 with three compatible quadratic pools. Run it before report142.py, then run pin142.py last to regenerate and check SHA256SUMS.txt. The manifest excludes itself and process-private temporary directories.


After the initial report, audit142.py reopens the fitted waves and checks source hashes, frozen columns, carrier masks, observed ranks, mask counts, and selection of the cheapest passing projected layout. Run report142.py again to include this receipt in results.json, then chart142.py and pin142.py. The consolidated peak RSS includes the first interrupted compiler check. The verified scores in RESULTS.md use the actual default-salt simulation rather than the idealized expected cost in the CLI output.
