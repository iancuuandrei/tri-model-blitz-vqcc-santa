# DQI S1 candidate 66 at 889 qubits

This Apache-2.0 source package applies the S1 changes to #55-Clean. It contains no circuit or verifier output. The original expected.json is retained as a **parent** record. No candidate binary digest is known. The build compares a fresh digest to its independent local resource ledger and checks the raw stage totals, including 55,213 T for extraction and 59,987 T on return. A full rebuild and Google qualification were outside the emission threshold for this candidate.

For a fusion build, merge the arithmetic changes separately from the candidate-specific resource totals. The seven implementation files are s1_dual.py, hoist5.py, lift64.py, return_pass.py, stack/code/component.py, stack/code/confluent_ext.py and stack/fixed_input/runs/20261119T020200Z-return-payments/carry_flip.py. Retain the #55 node-16 forward substitution before applying prefix_source. The patch also updates the standalone build checks, accounting and manifest. Recompute the manifest and the combined stage checks after merging any other change. No savings from different kernels, lowering runs or node orders are presumed additive.

For the bounded source audit, run the sibling audit kit with Python 3.13 and NumPy. Its CPU-only interpreter evaluates the S1 source calls directly. No external verifier, submission, large circuit or GPU is involved. The following parent instructions describe the much larger emission environment. Its verifier configuration exceeds the 2.5 GiB limit for this task and was not used. Neither the parent score nor its postpass placements certify this candidate.

## Historical parent instructions for Council 5 build 55

The selected circuit is **#55-Clean**, Q = 889. This archive builds both candidates from arithmetic source, including the original Apache-2.0 notices, the complete checked vendor source, and the modified compiler. It contains no binary circuit. See expected.json for the selected variant and per-variant output digests and sizes. The external evidence archive contains the per-draw and historical replay results. Sampled verification does not prove correctness on every input.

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

Add -Verify to the build command to run the five native draws, historical replay and three Google CLI draws. Use -Variant Clean or -Variant Full to build a specific variant, in a different empty extraction each time. The standard path emits dqi.kmb, checks its complete SHA-256 and validates the stage ledger and register contract before removing intermediate binary programs. The manifest covers every source file except the manifest itself. inputs.py checks the inputs recursively, including the nested vendor archive. The build compares against expected.json only when selecting the build variant and checking the output. The DQI arithmetic and lowering never use a prior circuit or a verifier sample.

The unit suite includes intentionally incorrect negative controls. Positive assertions independently check the hybrid zero test on the entire 24-bit input domain, the physical hoist order, the quotient and routing, and the dynamic controller. The final compiler and verification logs are separate from these component tests.

The build records the raw call census in stack/calls.json, lowerings in stack/lowering.json, cached-product certificates in receipts/cache11, and postpass reconciliation in receipts/accounting. The optional verification records one JSON per draw keyed by the circuit digest, then reconciles the three shared salts and stage costs. Both paths use default, council5-55-A and council5-55-B. The native engine also uses council5-55-C and council5-55-D. The overlapping draws are the same inputs for a fixed digest. Comparisons across variants concern different hash-seeded inputs.

The Google CLI runs unchanged in a two-CPU scope with --max-workers 2, 3 GiB maximum and no swap. As in the baseline, the verifier process tree uses a replaceable C++ allocation shim for unusually large arrays. The backing store is an unnamed disk file on WSL, automatically discarded when unmapped. No verifier logic, simulator logic, batch sizes or scoring functions are replaced. The build and native engine each use a 1,536 MiB WSL scope. No GPU or upload step is involved.

Historical tests are separate from the sampled qualification. replay11.py regenerates six earlier 256-shot batches from the original circuit digests, salts and batch indices. In particular it checks the original wave10-kf-B batch 249 lane 211 and asserts its sampled weight is 31. See receipts/replay-*.json for the exact failed lane sets and wrong wire indices. Cases are diagnostic only. This decoder retains unguarded pivots and cannot be assumed correct on every deliberately constructed input.
