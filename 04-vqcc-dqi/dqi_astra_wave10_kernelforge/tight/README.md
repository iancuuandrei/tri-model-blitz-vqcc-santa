# DQI phase oracle at 889 qubits

This source builds one circuit for the 4,095-position, 70-syndrome, 12-bit DQI instance. The emitted dqi.kmb has 66,912,448 operations and 329,161 static three-qubit gates. Its SHA-256 is a4e66a40593f28358b72355bb88f637a55c1f1be30f55889a0bdf96d56f3601a. Expected bytes and structural counts are recorded in expected.json. Execution costs depend on the draw. KERNELS.md describes the GF(64) changes. METHOD.md gives the proof, the search limitations and the accounting convention.

## Clean build

Extract into an empty directory on a drive available to WSL. Use PowerShell 7 and 64-bit Windows Python 3.13 with NumPy and python-sat 1.9.dev27. The default build compiles the bundled native Kickmix source with setuptools, pybind11 2.13.6 and MSVC 2022. For an existing installation, pass -Km with the directory containing the matching Kickmix extension. Set $data to the external Google competition data directory. It must contain kickmix/kickmix.so and verifiers/dqi/verify_submission_dqi.py. These two files are hash checked. The competition files are external runtime dependencies. No other workspace, input circuit, downloaded solution, or network step is needed.

~~~powershell
.\build.ps1 -Official $data -Python $python
~~~

For a build using an existing native module, run the following in a fresh extraction.

~~~powershell
.\build.ps1 -Official $data -Python $python -Km $km
~~~

The qualified Linux builder path uses the official Kickmix extension instead of compiling the Windows extension. Set $linuxPython to the WSL executable in the competition Python 3.13 environment. It needs NumPy and the competition's Kickmix module. Use a user systemd instance with cgroup v2. Both CPU IDs must be available to WSL.

~~~powershell
.\build.ps1 -Official $data -Python $python -LinuxBuilder -WslPython $linuxPython -CPUs '0,2'
~~~

The build runs the SAT and arithmetic witness checks, verifies the trace planner, generates the circuit from field and decoder source, applies the terminal and converter passes, compacts the classical comparators, and checks the final digest. The source manifest covers files shipped in the archive. Emission writes transient files into this working directory. Allow 10 GiB of free space. Every build mode uses the included sources. The only required source archive inside vendor is hash pinned and extracted by provision.py.

## Reproduce the searches

Run search.ps1 in the build tree with MinGW g++ supporting C++20. It checks all 11,811 candidate 8-dimensional spaces containing the original 5-dimensional FFT block, performs the bounded order search, reconstructs the six-row unrestricted circuit, and computes the one-through-six row span tables. The order search is deterministic with the tested compiler. It can take several minutes. Only the exact final plan in trace_plan.py is needed to emit gates. The C++ analyses are independently reproducible.

~~~powershell
.\search.ps1
& $python -B costs.py
~~~

The SAT and flip-graph solver used for the arithmetic witnesses is sat_prove_polarized_gf16_r5.py. The independent fixed-coefficient check is coefficient_replay.py. Optional historical field searches in search and search/blitz retain the upstream attribution. Run those from their own directories, with an empty results directory where required. They have no role in selecting test shots.

## Validation

The original Windows simulator source is included as kmbsim.cpp. Its sampled input adapter takes the official verifier directory as a parameter. Only the smoke test uses this adapter. Full qualification uses kickmix-engine 0.6.0 and the unmodified Google Python verifier with the original Linux extension. Use MinGW g++, WSL2 Ubuntu, Python 3.13, NumPy and the engine installed in the WSL environment. Keep at least 16 GiB free in the working directory for the temporary, file-backed operation arrays.

~~~powershell
.\certify.ps1 -Official $data -Python $python -WslPython $linuxPython -CPUs '0,2'
~~~

The native smoke test is separate. Five 102,400-shot engine draws precede three 102,400-shot Google draws. Each runs with two threads or workers. The common salts are the default, wave10-kf-A and wave10-kf-B. The extra engine salts are wave10-kf-C and wave10-kf-D. Common draws are counted once. A failed shot is retained in the receipts. No script submits to any service.

The Google scope has a 3,520 MiB memory maximum, a 2,624 MiB high watermark and no swap. Linux circuit emission and the engine use a 1,840 MiB maximum. Google execution needs a clean five-draw engine report below 309,052,677,000 for this digest. The Google process uses paged_new.cpp for C++ allocations of 512 MiB or more. The helper maps a file under the build directory and removes its name once mapped and never examines the application data. Inputs are hash checked after transport. The helper changes no verifier source, circuit, random draw, iteration count or score rule. The engine runs separately with its normal allocator.

## Optional per-stage audit

The portable guard audit uses rustc. It replays the simulator's classical mask draws outside the scan. The remaining CCX, CCZ and CSWAP totals in each simulator receipt determine the exact scan cost. This diagnostic cannot establish value or phase correctness.

~~~powershell
rustc.exe --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o tmp\guard_replay.exe guard_replay.rs
& $python -B account.py compile dqi.kmb receipts/counts
& $python -B project_guards.py
& $python -B tally.py
~~~

Results are stored in receipts under the first 16 digest characters. LICENSE, NOTICE and notices record source and dependency attribution. The integration uses Apache License 2.0. Original attributions and applicable third-party notices are retained.
