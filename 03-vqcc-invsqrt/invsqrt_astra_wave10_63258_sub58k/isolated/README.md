# Four-lane inverse square root at 36 qubits

This is an offline source build for the Google Quantum VQCC inverse square root task with n_p = 10 and seven variable divisor bits. The two-thread, one-shot-per-input vqk score was 63,258.66869964. It improves the #26 reference at 64,330.43 and remains above the 62,965.17 target. See METHOD.md for the ledger, proof boundaries and experimental limitations.

Extract the archive into a fresh directory on D: and run these commands from its root using CPython and NumPy.

    python -B rebuild.py manifest
    python -B verify_logic.py
    python -B build.py --folder output
    python -B ledger.py output
    python -B rebuild.py

The last command checks the exact KMB and both text streams. No build step needs a compiler, reference circuit, downloaded tables, network, SAT solver, SciPy or random measurement transcripts. The optional search tools use SciPy and MinGW. All Boolean witnesses are source expressions. Angles are derived using rational arithmetic on freshly computed inputs.

The PowerShell helper reproduce.ps1 uses the supplied native environment. The -Verify option also runs the external unmodified Kickmix reader, vqk with two threads, the independent qhdl checks, the branch proof and exact phase comparison. The -Refit option re-discovers the active calibration rows by numerical separation. It requires SciPy and g++.

For the optional serial verifier, produce an independent rebuild as above, put the absolute WSL path of its output directory in VQCC_REBUILD, and set VQCC_BASE to the project root. Then run the project's .venv/bin/python -B certify.py in WSL from a tree that has passed the -Verify checks. This invokes the official program with --max-workers 2, two-CPU affinity, 64 shots per x, a memory limit and three salts. The official program does not define a --threads option. Receipts stay in output/official. Verify each receipt's circuit digest before comparing results.

Licensed under Apache-2.0. See LICENSE, NOTICE and LICENSES for the inherited generator lineage. No upload step is included.
