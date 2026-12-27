# Reproducing the two architectural probes

Use CPython 3.13, NumPy 2 and SciPy on CPU. Keep OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS at 1. Create receipts alongside the four source folders and tmp inside each compiler folder. The numerical separation experiments use one solver thread. Every invocation below runs inside the named directory.

## Complete circuits

The main release is the compact 36-qubit version. Run the following in src.

    python -I -B rebuild.py

The diagnostic four-bit exponent variant uses no FOLD_K and no scale classifiers. Its final Boolean synthesis uses finite differences on borrowed lines. Run the following in direct.

    python -B build.py --folder lean
    python -B ledger.py lean

The complete six-bit DD compiler uses signed digit scheduling, a deferred thermometer phase and earlier endpoint digit retirement. The supported variant in this archive is 6. Run the following in dd.

    python -B build.py --variant 6 --folder balanced
    python -B ledger.py balanced

For each circuit, set QHDL_SCRIPTS to the external directory with qhdl_bitsim.py and set VQCC_BASE in WSL as described in src/README.md. Substitute the corresponding folder name for OUT in the following commands. Use the same two available CPU numbers when invoking the WSL checker.

    python -B proof_rewrites.py OUT
    python -B branches.py OUT/invsqrt.kmx
    python -B domain.py OUT
    taskset -c 10,12 bash check.sh OUT

Use the extra argument all to run the sampled QHDL parent/child check for src/output. Only the compact variant uses the extra root-specific verify_logic, edges and audit_cost checks. All three builds include complete arithmetic, binary encoding and structural phase checks. No external circuit is a build input.

## Component and arithmetic probes

In research run the following.

    python -B dd_probe.py
    python -B carry.py
    python -B dd_word.py

The first script compares ideal and finite division windows, signs, carry keys and MAIN rounding. The second emits and checks the 9-bit plus 2-bit carry gate program, and tests the split on the 56-pair arithmetic. The third checks a constructive but prohibitively expensive reversible LOW and recovery schedule by exact permutation replay and complete primitive truth tables. The binary in the dd experiment uses the smaller parity-polynomial route. To test the carry gates with native Kickmix, use the competition Linux interpreter with PYTHONPATH set to the external data/official/kickmix folder and run native.py. No stored truth table is required.

In src run the following. The last three commands use Windows g++ and a local scratch DLL.

    python -B workspace_probe.py
    g++.exe -std=c++17 -O3 -march=native -static -shared coarse.cpp -o tmp/screen.dll
    python -B coarse.py
    python -B parity_sweep.py

The C++ reference experiments compute arithmetic words for search. They have no role in the released build. The search cache is generated inside tmp. The HiGHS scores of rejected candidates are floating-point separation bounds only. The accepted compact version fits its production angles by exact rational elimination.

## Audit the supplied evidence

Extract evidence.zip alongside this archive with the same rooted directory structure. Keep source.zip in the root. Run python -B verify57.py to validate the input counts, stage sums, hashes, proof receipts and promotion gate, and to recreate verification.json. The script accepts the intentionally removed experimental binaries and verifies them against the recorded digests when rebuilt. Retain the compact binary under src/output for the rebuild comparison.

All programs use the Apache-2.0 source lineages named in the respective NOTICE and LICENSES files. The DD6 split and two-clean recursive carry test follow the local Council 6 Astra arithmetic and carry work. The supplied Neon counts use L as the number of internal carries, which differs from the width of H in the carry test.
