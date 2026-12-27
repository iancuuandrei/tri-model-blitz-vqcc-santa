# Reproducing the arithmetic work

All paths in these instructions are relative to the assigned workspace. Use PowerShell 7, Python 3.13 with NumPy, SciPy and python-sat, and a C++20 g++ with AVX-512 and BMI2. The recorded native compiler is MinGW g++ 13.2.0. Searches are single-threaded. The two-worker full-circuit verification is separate.

Run the following offline from the workspace. The script writes fresh diagnostic receipts. Keep a copy of the archived evidence if comparing campaigns.

~~~powershell
.\kernels\reproduce.ps1
.\kernels\reproduce.ps1 -Search
~~~

The optional -Kickmix switch also regenerates the pair circuits and executes the inverse and quotient tests. Put the parent-compatible native Kickmix extension on PYTHONPATH. The script uses the prepared folded directory. If starting with just the released source archive, extract it as folded and run its provision.py against the two external Google data dependencies first. The external dependencies are used for their source-build integrity checks. The kernel tests use the native extension, with no verifier invocation. The main source archive has its own independent build script.

## Reading the files

- verified contains the 17, 19 and 20-Toffoli GF(64) schedules, their tests, a 13-work-qubit GF(4096) reciprocal, the serialized circuits and attribution. Execute the test modules in the complete folded source environment. The copies here document the exact implementations. The six-bit standalone circuits preserve q0 through q5 and write q6 through q11. Their extra initial copy is Clifford. The deferred form overwrites its input, with entry phase paid against the caller's parent. In the parent tests q0 through q11 are the two halves and q12 through q17 are the reciprocal norm. In lift64.kmx q0 through q11 are preserved and q12 through q23 are the answer.
- The files for the 78-gate phase are a historical comparison. The production phase has 77 gates. The scalar and paired product registers are x, y and a dirty XOR accumulator. All are little-endian. The high output of the paired circuit is xy². The polynomial modulus is 0x1053. The tested implementation uses neither helper wires nor measurements.
- norms.cpp, prefix.cpp and derive20.cpp use packed truth tables. The first classifies the norm spans. The second tests enlarged control spaces. The third reconstructs the six mixed products and verifies the transformed scaling identity over every x and independent w. local_pair.py tests the GL(2,4) changes of chart and the cut-rank precondition. plan.py records the initial seven-helper layout. The selected six-helper implementation has an independent physical replay in replay.cpp.
- flip.cpp walks both ordinary and alternating tensors. It checks all tensor coefficients every 16,384 proposals and after each run. extra_seeds.py supplies independently constructed jet, Karatsuba and elliptic seeds. seeds.py derives the other numerical seeds from the supplied local dqi_astra_bilinear_rank seed directory and the champion's arithmetic witnesses. All numerical inputs are included here. Basis twists preserve rank and are not counted as evidence of independent lower bounds.
- span.py, one_more.py, cosets.cpp and pair_extension.py check the structural obstructions in PROOFS.md. local_wr.cpp and local_polar.py with local_flat.cpp prove the minimum for the twelve-term block. bounds.py checks integer code-distance certificates. pair_sat.py and sat_inverse.py invoke the native CaDiCaL solver. An UNKNOWN line has no exclusion value.
- paired_replay.py is a native engine diagnostic using fixed historical failing batches. Its first argument selects a documented historical draw, then each path is simulated on exactly those inputs and measurement seeds. It never writes a circuit or changes the seeds used for scoring.

- narrow.cpp with triads.inc and last9.cpp implement the two-coordinate obstruction. The two tables of rank checks have 200 and 107 rows. See PROOFS.md for the other 18,572 eliminations. Run with -Search to reproduce them.
- layout17.py explores the exact Boolean live spaces and searches for phase-correct complements. repack17.py checks 48 alternate selections exported by the parent inv_export.cpp. The successful 17-wire schedule is reconstructed independently by the production module reduced17.py. In the free-standing fresh17r test, q0 through q5 are preserved and q6 through q11 return the answer.

- cubic.cpp exhausts the adjugate-product spans for the GF(4) cubic tower and tests the first possible norm product at all 1,120 optima. The degree checks of cubic_degree.py use the algebraic normal form of Boolean truth tables.
- phase.cpp verifies the two-target quotient-phase witness. Fix a denominator and represent each quantum wire as an affine function of the two numerator words, and each classical bit as a linear combination of the 24 masks and 61 HMR outcomes. The program checks this invariant at runtime and verifies the entire 25 by 85 relative phase coefficient matrix against multiplication by the reciprocal. It repeats this for all 4,096 denominators, including zero.

## Provenance

The coordinate witness in gf64_layout.json comes from Agniv Banerjee (SomeJoint). The local GF(4) paired identity and the parent DQI compiler are credited in the supplied notices. The starting rank-62 paired witness was adapted by the m4 contributors from the GF(8) table of Bartoli, Zini and Zullo, arXiv 2201.08242v1, Table 1, under CC BY 4.0. The polynomial-basis seed pool includes earlier local CRT, elliptic and Toom interpolation results. The new implementation uses their numerical factors after checking every basis equation. The original source archive and attribution are preserved in the decoder distribution. The new kernel and analysis code is Apache-2.0.