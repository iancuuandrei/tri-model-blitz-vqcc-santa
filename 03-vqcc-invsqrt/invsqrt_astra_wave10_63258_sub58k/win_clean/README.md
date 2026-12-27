# Continued-root inverse square root, wave 10

This Apache-2.0 package builds the n_p = 10 phase circuit from arithmetic and Boolean formulas. It uses 36 qubits, a seven-bit variable divisor, a 24-bit MAIN field and 33 arbitrary rotations. The exact product expectation is 1,510. The full-domain one-shot vqk score was 62,837.783396784. See METHOD.md for the ledger and limits. The release evidence contains the separate official receipts.

## Offline build

Extract into an empty directory and run from that directory with CPython 3.13 and NumPy 2.5.5 or a compatible environment.

    python -B rebuild.py manifest
    python -B verify_logic.py
    python -B build.py --folder output
    python -B ledger.py output
    python -B rebuild.py

The last command checks the manifest, KMB, KMX, unoptimized parent KMX and stage ledger. Use an empty output directory for a new build. Binary encoding uses only the emitted text. The core build needs no reference circuit, external tables, network, SAT solver, compiler or measurement samples.

## Optional replication

On the project machine, reproduce.ps1 accepts -Python and -Base to select the interpreter and VQCC root. The -Refit flag compiles the integer separation routine with g++ and rediscovers the 34 input constraints using SciPy HiGHS. The optional synth_difference.py uses python-sat with CaDiCaL 1.9.5 to search for the selected carry difference. Its Boolean equations are already present in residue.py.

Use -Verify to run the installed external checks. The WSL script check.sh expects the official Kickmix library, vqk and QHDL scripts under the project and its sibling arena. The Windows checks use the same arena's QHDL scripts and NumPy. They check all affine substitutions, every measured sign coefficient, exact phase masks, state restoration, carry recovery and independent product accounting.

To repeat all official runs manually, first rebuild into a second empty directory and complete the local checks. In WSL set VQCC_BASE to the project root and VQCC_REBUILD to the absolute path to the second output directory. Run the project's .venv/bin/python -B certify.py in the verified tree. It checks hashes and invokes the unmodified verifier with two workers, 64 shots per input and three serial salts. It reuses existing successful receipts if they are present. No upload step is included.

See LICENSE, NOTICE and LICENSES for provenance and prior notices.
