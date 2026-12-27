# Rebuilding the paired-border candidate

Use PowerShell 7 from an empty sibling experiment directory under the same project's sota_strike folder. Extract source.zip there. Long paths must be enabled. The source archive includes the new kernels, their full checks, native search and simulator sources, the inherited Apache-licensed compiler adaptations, credits and numerical receipts for the reference. No KMB file is an input to the clean build.

Run the following commands in order.

~~~powershell
.\fresh.ps1
.\replay.ps1 -Search -Official
~~~

The first command prepares the compiler from the two pinned source archives, applies the inherited Wave 3 configuration, instruments the converter, generates the small Hermite macros and emits a new whole circuit. Windows then does the ordinary jet and terminal lowering, checks the intermediate SHA-256, binds both generated border macros by every wire and opcode, and emits the final circuit. The target digest is enforced. The second command replays algebraic checks, optionally repeats the bounded searches, runs both native simulation paths and, when requested, runs the unmodified official verifier. It also reproduces the stage charges. A fresh extraction is needed for repeating the full build because the upstream source generator edits staging files once. The replacement macro can be replayed independently with the following command after the first build.

~~~powershell
$py=(Resolve-Path '..\..\..\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe').Path
& $py -Bu lower_pair.py .\stack\local\out.kmb .\replay.kmb
Get-FileHash .\replay.kmb -Algorithm SHA256
~~~

## Environment

The same local project layout as the supplied baseline is used. External dependencies are read from their existing locations. No downloaded leader netlist, exported competition circuit, or public binary edit list is used.

* Native Windows Python 3.13, NumPy and PySAT with CaDiCaL 1.9.5 in the existing win_gpu_venv. Use the existing MinGW g++ with C++20 and AVX-512, Rust MSVC, its cached Cargo packages, and Windows build tools for the native Rust extension.
* Under the project, data/official supplies Google Kickmix and the competition verifier. The generator and verification scripts pin their SHA-256 values. The Ubuntu WSL project environment .venv must have Python 3.13, NumPy and the official module as in the reference. These external binaries are not redistributed.
* Under the sibling 00-alphaevolve-arena/research/sota_repos, the same source trees are needed for acceleratorer-vqcc (qv2_m4 kit), manwithacat-voodoo (v12 source ZIP), google-vqcc-compilers, manwithacat-tools and manwithacat-kickmix-engine 0.6.0. The stable input digests are recorded in prepare.py and source-inputs.json. Their local notices are preserved. The compiler source archive hashes are 49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763 and 5aa1727788f0d7911bc1b7ff73095d009b11bd6381aa719bcfc73a87e13dfbc5.
* The compiler emits through the official Linux Kickmix builder. Search, SAT, exhaustive product checks, native KMB simulation and the Rust engine run on Windows. The Google verifier uses the original Python function with max_workers=2, passed by the wrapper's --threads 2. Salt order is the empty string, fusion-proof-A, fusion-proof-B. Each draw uses 400 batches of 256.
* The WSL user systemd memory controller and system jemalloc 5 are needed for the capped verification path. The Python process and its workers share a 2,944 MiB cgroup. The memory policy uses the public jemalloc extent interface to back large allocations by unnamed, zero-filled O_TMPFILE pages on Ubuntu's D:-resident ext4 volume. There is no named circuit or result outside the working directory. Generic heap allocation is the only purpose of spill.c. It has no reference to the verifier, simulator, circuit format, inputs, outputs, or scores. The D: location of the Ubuntu distribution is checked by the PowerShell driver. The official files are unmodified and hash-checked. A separate preflight is available via WSL bash scope.sh bash depthcheck.sh.
* The kmbsim diagnostics use independent HMR masks. Their sign and value checks are independent of the Rust engine. Their sampled mean T may differ slightly. The stage counter uses the engine's exact outcome stream, confirms the nonlinear operation totals, and derives the Chien residual with its fixed 10-to-1 CCX/CCZ ratio.

## Files

* tensor.py, mixed.json and pair67.py implement the 25+17+17 factorization and its batched emission. test_pair67.py checks the dirty-wire ANFs in both directions. test_coupled_direct.py and all_pairs.cpp replay the field and companion-product checks.
* lower_pair.py matches a complete 636-wire macro in each traversal and rewrites just the six affected packets. The unaltered HMR and reset streams allow the same control program to replay both circuits with their respective seeds.
* meter_ops.py and profile.py expose the compiler trace and the final chronological nonlinear-gate ledgers. stage_delta.py now derives two separate guard programs from the regenerated reference and candidate files. It checks every stage's guard program for exact agreement, then replays each against its own three seeds. charges70.csv and charges67.csv include the three integer gate-shot counts and mean T for each operation.
* orbit_seeds.py, restrict64.cpp, lift64.py and verify_lifts.py test binary rank-two blocks in the two simultaneous Frobenius families. The 23 possible completions of the three upper or off-diagonal blocks are tested against the full multiplication table on a field basis.
* bound.py, distance.py, orbit_cover.cpp and orbit.py provide the independent finite exclusions, linear-code argument and per-frame substitution tests. avx.cpp, walk.py, direct_sat.py and depth2.py are the bounded searches. Bounded UNKNOWN results confer no lower bound.
* All output receipts use the full SHA-256 digest. The reference stage charges are based on the three supplied Rust engine receipts, and the original default Google receipt is also included for comparison.

## Recorded verification

The archive stores receipts in evidence/receipts. A local replay writes its own files in receipts. The completed original draw 0 was retained after WSL interrupted the first multi-draw invocation. Its per-process time report did not finish, and its measured cgroup peak is available. After the host reboot the two remaining draws ran serially, each in a fresh cgroup with its own time and memory measurements. The original official JSON files are unchanged. The separate official-index.json records their digests.

The files under first-cgroup, interrupted and pre-reboot are diagnostic history. They supply no shots to the reported score. The allocator was used to keep the large reaction-depth arrays within the resident-memory budget. The maximum measured group usage across the successful draws was 2,978,217,984 bytes.
