# InvSqrt at n_p = 10

**Local official three-salt mean of 62,965.17147** across 601,622,784 verified shots. All runs used the unmodified competition verifier and Kickmix binary on the same generated KMB. The mean beat the 62,994 cutoff by 28.83 points and missed 58,597.44 by 4,367.73. No leaderboard submission was made.

| Salt | Matched control | Optimized | Optimized shots |
|---|---:|---:|---:|
| Default | 62,993.52246 | 62,965.14184 | 200,540,928 |
| 1 | 62,993.56852 | 62,965.16737 | 200,540,928 |
| astra-2026-12-25 | 62,993.51438 | 62,965.20520 | 200,540,928 |
| **Mean** | **62,993.53512** | **62,965.17147** | |

The measured saving is 28.36 points. The verifier derives a new measurement seed from each binary's digest and the salt, so the two circuits do not use identical random bits. The optimized circuit's worst relative use of tolerance was 0.9986575034 at x = 1,157.

The SHA-256 of the certified KMB is `acc44a886394ba289d5e333551f458a53f42348a195d284d63db58b408b3aed7`.

The best circuit is [best/output/invsqrt.kmb](best/output/invsqrt.kmb). It uses **39 qubits**, 33 fine rotations and one direct T gate. The generator raises the worst-case phase margin by **11.54%** and lowers the rotation synthesis charge to **237.865949 Toffoli equivalents**. The direct T adds 0.25. It saves 28.38 score points at equal dynamic counts. The Q35/Q34 and 58,597.44 goals remain open.

The [angle proof](ANGLE_PROOF.md) certifies the optimal integer margin of 43,395,661 for the existing rotation inputs, even with an arbitrary constant offset. All 33 fine rotations are necessary within that basis. The new emitter realizes the optimal offset by complementing each fine-rotation input, reversing the sign of the T on its complemented input, and adding a single S on a known one.

The [matched control](output/invsqrt.kmb) uses the V155 angles and the same arithmetic optimizations. A four-CZ correction for a measured carry and cancellation of commuting gates remove 3,826 instructions. The optimized phase implementation adds 71, giving 20,853 instructions versus the original 24,608. This is a net reduction of 15.26%.

The source is an Apache-2.0 derivative of the Quantum 2026 V155 generator. The build starts from the original Python, shell and parameter sources. It consumes no precompiled competition circuit. See [NOTICE](NOTICE), [LICENSE](LICENSE) and [upstream credits](build/v155/LICENSES/CREDITS.md). The portable source archive excludes the organizers' runtime and verifier. Those files are supplied by the local competition installation and checked by hash.

[Findings](FINDINGS.md) contains the stage map, price of the attempted width reductions, angle-search results and phase identity. [Build metadata](best/output/build.json) identifies the optimized binary. The [optimized verifier results](best/output/official/summary.json) and [control results](output/official/summary.json) are separate. A complete three-salt result has 601,622,784 verified shots per binary.

## Verify existing files

From this directory, the dependency-free integrity test checks the generated circuit digest, the carry identity and the saved evidence. The full mode requires all three completed official reports.

```bash
python3 -B check_build.py --full
python3 -B verify_math.py
```

The second command requires NumPy and independently recomputes the mathematical evidence. The optional --compare flag to check_build.py runs the Google compiler's cached incremental-adder planner on widths 6 through 11. Its CCX costs describe that primitive only.

## Build from source

Use Linux or WSL with the competition's original Python 3.13 environment. The measured build used NumPy 2.5.5. SciPy with HiGHS is needed for the separate LP study. Paths in the upstream shell pipeline must be free of spaces. Run within the assigned directory. The scripts default to the existing tri-model-blitz directory layout and respect these overrides.

| Variable | Meaning |
|---|---|
| VQCC_PYTHON | Python 3.13 executable with NumPy |
| VQCC_OFFICIAL | Directory containing kickmix/kickmix.so and verifiers/invsqrt |
| VQCC_REFS | Directory containing manwithacat-tools, google-vqcc-compilers and jakedamico-vqcc |
| KICKMIX_SRC | Unchanged Qualtran/kickmix source directory for building vqk |
| VQK | Existing local vqk executable if skipping build_kit.sh |

Run the following commands in order. The second command accepts a fresh directory name. A full rebuild can take tens of minutes before the three official runs.

```bash
bash build_kit.sh
bash reproduce.sh reproduction
```

The script pins the build to at most three CPUs, rebuilds the parent, checks its pinned hash, performs the lowering and applies the fitted angles. It runs vqk, qhdl fdiff --whole and qhdl_alloutcome on the optimized circuit, then invokes Google's unmodified verifier three times at 64 shots per x. It never submits to Kaggle. If verification is interrupted after a completed salt, rerun only the verification step with the same workspace.

```bash
taskset -c 0-2 ../../.venv/bin/python -B certify.py --workspace reproduction/best
```

To build only the circuit, run the generator with the Python 3.13 interpreter and a fresh directory. The upstream release digest is checked before any of the new passes execute.

```bash
../../.venv/bin/python -B build.py --workspace another_build
```

The live research directory also retains the original hash-checked build under build/v155. The optional --reuse-source-build switch is intended only for that local cache.

## Reproduce the angle study

The release already contains the signed integer angle table. The following independent checks work with the included files, the qhdl scripts and NumPy. They validate the recorded rational weights without calling a solver.

```bash
python3 -B angle_certificate.py
python3 -B unwrap.py
python3 -B bias_proof.py
python3 -B verify_math.py
```

To re-run the search, work in a separate extraction of the release so new solver output cannot overwrite the certified tables. Use SciPy with HiGHS and set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. Run angle_certificate.py --build, unwrap.py --build, bias_proof.py --build, orientation.py and integer_polish.py in order. The exact calibration is pinned for the generated binary. Different HiGHS builds can choose different optima. Every changed table requires a fresh build and verifier run.

The exploratory width scripts use the extracted upstream tree. After a fresh reproduction build, set V155_SOURCE to the absolute path of reproduction/unpack/isr_source. The stage study uses the 39-wire intermediate captured before later generator passes. The source and raw reports describe both failed and accepted trials.

## Read the evidence

* [Source-build receipt](build/v155/isr_build_log.json) records the generated parent's hash and the upstream member checks.
* [Stage ledger](analysis/stage_ledger.json) and [QHDL pressure intervals](analysis/width39/levels.json) refer to the early 39-wire step in the same source pipeline.
* [Angle fit](analysis/carry5280/lp.json) covers all 3,133,452 legal inputs with exact integer validation after rounding.
* [Whole-circuit comparison](best/analysis/fdiff.json) and [targeted outcome check](best/analysis/alloutcome.json) compare the optimized text against the V155 parent equipped with the same new phases.
* [Local kit run](best/analysis/vqk-reduced.json) covers each input once. Use the official JSON runs for certification and scoring.
* [Independent proof check](analysis/independent_proof.json) verifies the new phase against the exact target and the rational upper bounds.

No external simulator, patched runtime, competition verifier or locally compiled test executable is included in the release ZIP.
