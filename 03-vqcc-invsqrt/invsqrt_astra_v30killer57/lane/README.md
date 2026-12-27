# Lane 1 (END + MAIN Deep Surgery) continued-root inverse square root (Q = 36)

This 100% Apache-2.0 source builds a 36-qubit Kickmix phase oracle for n_p = 10. Rebased onto the certified Wave 12 / Sub-52k Breaker ([Neon #4], 61,604.69) baseline, it keeps seven variable root digits, a 24-wire MAIN accumulator, and the exact 3 F + 7 v + 20 U interface into MAIN for clean fusion with Lane 2. Stacking four new clean-room cuts in END and FOLD_K (r=0 5 l-CSWAP + fused (g=6,8), factored POST_Q1(rank=1) & POST_Q2(rank=3), r=1 fused (g=6,7), and asymmetric PRE_FI + 6-T dual rank-1 stump in FOLD_K), the emitted program uses 1,471.75 expected product gates (1,556 static), 33 arbitrary rotations (234.4914 T-eq), and two direct T gates (0.50 T-eq), for an analytical score of 61,442.6901 (-162.00 pts vs [Neon #4], -1,071.00 pts vs Wave 11 #44) and exhaustive 3,133,452-input vqk score 61,442.5928 (0 failures). See METHOD.md for complete stage deltas, fusion interface, and exact lower-bound closures.

## Offline build

Extract into an empty directory with CPython 3.13 and NumPy 2.5.5 or a compatible environment. Run in that directory.

    python -B rebuild.py manifest
    python -B verify_logic.py
    python -B build.py --folder output
    python -B ledger.py output
    python -B edges.py
    python -B rebuild.py

The final command checks the package manifest and the exact binary, text, unoptimized parent and stage ledger digests. The process uses formulas and small search witnesses, including input indices for the rational phase solve. It needs no reference circuit, binary table, network connection or precomputed rotation angles.

## Repeating the checks

On the project machine, reproduce.ps1 accepts -Python and -Base for the interpreter and benchmark root. The optional -Refit compiles screen.cpp with g++ and rediscovers the tight LP constraints using SciPy HiGHS. It tests both a free phase intercept and the physically used fixed intercept. It also reproduces the projection search.

The -Verify flag additionally uses the installed WSL Kickmix reader, vqk and QHDL checkers under the benchmark project and sibling arena. The Python sign and mask checks use the arena's QHDL scripts on Windows. The full-domain vqk check and sampled parent-child comparison run through check.sh. The sign proof, state and phase comparison, affine proof and stream census are separate checks. Run with an empty output folder.

After the local checks, repeat the offline build in a second empty directory. In WSL set VQCC_BASE to the benchmark root and VQCC_REBUILD to the absolute path of the second output directory. Set VQCC_CPUS to two available logical CPU numbers separated by a comma if the default 10,12 is unsuitable. Run bash official.sh in the first verified source directory. The script runs the pinned Google verifier with two workers, 64 shots per input and three serial salts. It validates compatible existing receipts. No upload step is included.

## Repeating the experiments

The small experiments barrel.py, accumulator.py, benchcuts.py, pebble11.py, signsearch.py, pairsearch.py, prefixwidth.py and newproj.py each run with Python and NumPy. The last three decoder and width tests regenerate their own legal inputs. The optional synth_difference.py uses python-sat. The build already includes the Boolean formula it searches for.

For the full-domain variant screens on Windows, set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1, point TEMP and TMP into a local tmp folder, and run the following in the extracted source directory with SciPy, NumPy and g++ available.

    g++.exe -std=c++17 -O3 -march=native -static -shared screen.cpp -o tmp/screen.dll
    g++.exe -std=c++17 -O3 -march=native -static -shared explore.cpp -o tmp/explore.dll
    python -B find_support.py
    python -B explore.py
    python -B ablate.py
    python -B parking.py
    python -B parking.py --double-D
    g++.exe -std=c++17 -O3 -march=native -static twowire.cpp -o tmp/twowire.exe
    python -B signcare.py | tmp/twowire.exe

The exploratory screens test alternatives to the parent arithmetic. find_support.py checks the emitted Wave 11 basis. A negative separation bound on a subset rejects the corresponding full LP. The remaining experimental results are specific to the tested families. See LICENSE, NOTICE and LICENSES for provenance and prior notices.
