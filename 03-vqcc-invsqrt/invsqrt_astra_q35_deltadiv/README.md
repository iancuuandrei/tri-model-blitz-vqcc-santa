# VQCC inverse square root at 35 and 34 qubits

Both m=6 and m=5 use a centered root, delta/d DIV1 with carry reuse, DIV2, a reversible implicit correction, 24-bit MAIN with three variable leading decisions folded, and 33 fitted rotations. These circuits implement the requested widths and numerical precision. They miss the two requested score thresholds. Treat the two external score references as supplied targets.

## Rebuild

From WSL Ubuntu in this folder, run the commands below. The default installation is /mnt/d/tri-model-blitz/04-google-quantum-vqcc. Set VQCC_BASE to change it. The generator needs the local Python environment with NumPy and the competition's unmodified kickmix module, which is checked by SHA-256. No access to compiled competitor circuits is necessary.

    source env.sh
    python -B generator.py --folder fresh
    sha256sum fresh/m6/invsqrt.kmb fresh/m5/invsqrt.kmb

The expected source-built digests are

    066c5777563fe910c9a033b63a906881723ac670f76b46ecd84c225021356830  fresh/m6/invsqrt.kmb
    9ea7a6819a9b027b30dfa116710d7a974573d6dafeb731bf41ed7624d9eeee85  fresh/m5/invsqrt.kmb

For a complete fresh run in an empty source extraction, use

    bash reproduce.sh --refit --audit --official

This pins at most three CPUs. The optional switches run the full numerical search, qhdl analyses including a separate experimental rewrite, and official verification. The local qhdl and register allocator repositories are resolved from S in env.sh. The angle search also needs SciPy. Run python -B projection.py to compare the original floating-point projection on every input. A plain source build uses the frozen integer corrections under angles/. The generated output and rebuild directories have identical KMX and KMB contents. The upstream competition runtime and verifier are kept outside the package.

## Evidence

- output/m6 and output/m5 each contain parent.kmx, invsqrt.kmx, invsqrt.kmb, build.json, validate_12.json, measurement_proof.json, alloutcome.json, audit/ and official/. The compiler first emits the entire parent from source. The local optimization cancels commuting gate pairs and recompiles the text.
- The model search used 33, 32, and 31 non-Clifford rotations. At m=6 the respective integer margins are 160,330,057, 42,537,736 and −201,593,625 units of 2^−64 turns. The 33-rotation synthesis charge is 229.1553 compared with 230.5881 at 32. At m=5 only 33 passed, with a margin of 51,643,588. Each build also has one T gate.
- The qhdl all-outcome tool is an activating-sample comparison against the pre-cancellation parent. branches.py separately checks the measurement phase identities on every input using qhdl BitSim. See METHOD.md for the argument and its circuit grammar.
- The qhdl measure-out experiments are isolated in polish/ and polish_text/. They are derived only from locally generated source circuits. Their hashes are different from the primary builds. Do not mix their counts with the official receipts.
- Official certificates use three independent named salts and 64 shots per input. The batch size is 5,376, an exact divisor of 200,540,928. The output structure stores the complete verifier JSON, command arguments, elapsed time, engine and verifier digests. summary.py checks the digests, shot counts, measurements and pricing before aggregating. Only a complete set of three successful runs is reported as certified.

The official runs below output/ refer to the optimized source build before the separate measure-out experiment. Replaying that experiment from the generated text yields SHA-256 9b0ba69399865e7fc385d398fff6ad000cd380656d268a54da16bc9fe37c7da0 at m=6 and f29854825fed64ab34cf5f9d5d87f19a8fdd18aa9ae9c7fbfc2e862e8db38548 at m=5. The qhdl window scans look at up to two Toffolis within 12 operations with at most eight input variables. The flagged reductions are local algebraic suggestions. Both the placement and the measurement phases would need checking before combining them.

No uploads or submissions are part of this package. See NOTICE, LICENSE and LICENSES for provenance.
