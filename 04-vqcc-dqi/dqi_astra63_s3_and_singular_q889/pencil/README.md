# DQI 63 Pencil at 889 qubits

This standalone source emits one variant, Full, with the exact dynamic Chien controller from build 55, shared two-payload interpolation and direct cross-level basis transitions, shared interpolation across 14 extraction nodes and two new public chart schedules. The archive retains all inherited notices. It includes the source used by the compiler and no circuit binary. See expected.json for the expected output and CHANGES63.md for the changed arithmetic and limits.

## Build and verify

Extract to a fresh Windows directory on a drive mounted by WSL2. Use PowerShell 7, Windows Python 3.13 with NumPy and python-sat including CaDiCaL 195, rustc with edition 2021 support, WSL2 user systemd with cgroup v2, and a WSL Python with NumPy. The optional verification also uses the Linux kickmix-engine 0.6.0 package, g++ and file-backed virtual memory. Supply two available logical CPU IDs. Leave at least 8 GiB of working disk space on the build volume and room for transient file-backed C++ allocations on the WSL filesystem. The Data directory must have the official kickmix/kickmix.so and verifiers/dqi/verify_submission_dqi.py. Both are SHA-256 checked before compilation and verification.

~~~powershell
$build = @{
    Data = 'D:\vqcc\data\official'
    WslPython = '/mnt/d/vqcc/.venv/bin/python'
    Python = 'D:\env\Scripts\python.exe'
    CPUs = '0,1'
}
.\rebuild.ps1 @build
~~~

Add -Verify to the build command to run the five native draws, historical replay and three Google CLI draws. Use a new empty extraction for each rebuild. The standard path emits dqi.kmb, checks its complete SHA-256 and validates the stage ledger and register contract before removing intermediate binary programs. The manifest covers every source file except the manifest itself. inputs.py checks the inputs recursively, including the nested vendor archive. The build compares against expected.json only when selecting the build variant and checking the output. The DQI arithmetic and lowering never use a prior circuit or a verifier sample.

The unit suite includes intentionally incorrect negative controls. Positive assertions independently check the hybrid zero test on the entire 24-bit input domain, the physical hoist order, the quotient and routing, and the dynamic controller. The final compiler and verification logs are separate from these component tests.

The native Windows job limit is 1,450 MiB. The build records the raw call census in stack/calls.json, lowerings in stack/lowering.json, cached-product certificates in receipts/cache11, and postpass reconciliation in receipts/accounting. The optional verification records one JSON per draw keyed by the circuit digest, then reconciles the three shared salts and stage costs. Both paths use default, council5-55-A and council5-55-B. The native engine also uses council5-55-C and council5-55-D. The overlapping draws are the same inputs for a fixed digest. Comparisons across variants concern different hash-seeded inputs.

The Google CLI runs unchanged in a two-CPU scope with --max-workers 2, 3 GiB maximum and no swap. As in the baseline, the verifier process tree uses a replaceable C++ allocation shim for unusually large arrays. The backing store is an unnamed disk file on WSL, automatically discarded when unmapped. No verifier logic, simulator logic, batch sizes or scoring functions are replaced. The build and native engine each use a 1,536 MiB WSL scope. No GPU or upload step is involved.

The historical tests use fourteen earlier 256-shot batches. Five include the #55 failures. Four extra batches were included for fresh failures on earlier #63 candidates. replay11.py checks the exact syndrome and classical mask hashes, phases and weights recorded in cases63.json. Only this diagnostic and the separate sampler read cases63.json. The circuit builder never reads it. See receipts/replay-*.json for the exact failed lane sets and wrong wire indices. Cases are diagnostic only. This decoder retains unguarded pivots and cannot be assumed correct on every deliberately constructed input.

For the word-level diagnostics, run sample63.py using the same scope.sh environment as the engine, then run isolation63.py with Windows Python. This produces the crossed experiment in receipts/isolation63.json. Run panels63.py to compare the two and four level factorizations with the independent one-level recurrence. Projections are model counts only. Consult the receipts accompanying the binary for measured results. All qualification scripts use the original default draw and fixed council5-55-A through D strings.
