# Building the inverse-square-root circuits

All paths below are relative to the extracted package. The main entry point is [src/regenerate.py](src/regenerate.py). It builds both widths from the integer problem, and never opens a compiled circuit. Work files are created in the extracted directory.

Use native Windows Python 3.13 with the versions in [requirements.txt](requirements.txt) and g++ 13.2 on PATH. The CXX environment variable can specify the compiler. Run this from the extracted root.

```powershell
python -B src/regenerate.py
```

The program compiles the interval search, fits the sparse top correction with one CP-SAT worker, obtains the target and tolerance with integer square roots, solves the angle LP, checks the exceptional scale classes and emits both KMX files. The two searches have independent witnesses in [src/curve.py](src/curve.py) and [src/angles.json](src/angles.json). The cold path checks the coefficient vector and will generate the angle file if absent. For a faster repeat using the witnesses, run the following.

```powershell
python -B src/build.py output
python -B src/build.py q35 --q35
```

KMX is a supported text submission format. The local verification script also serializes it as KMB using the original Google runtime. This step requires WSL and the competition folder paths in [verify.sh](verify.sh). It does no circuit search. The default vqk screen uses two threads. The full command runs the original two-worker verifier under three sequential salts.

```powershell
wsl.exe -e bash verify.sh output full
wsl.exe -e bash verify.sh q35
```

Optional independent checks use the scripts folder of manwithacat-tools at revision c2d4c3fa921de70157108fb6097aef6d26327ed3. Set QHDL_SCRIPTS to that folder. The first command is a local equivalence screen. The second follows each measurement sign coefficient under the emitted grammar. The third computes rank witnesses for fixed arithmetic boundaries.

```powershell
python -B src/check_outcomes.py output
python -B src/branches.py output/invsqrt.kmx
python -B src/witness.py
```

The additional model probes and searches under src are for reproducing experiments. [src/dense.py](src/dense.py) is an arithmetic-only check of the denser pair expansion. [src/opt_offset.py](src/opt_offset.py) explores an alternative CP-SAT objective. The C++ range and LP files in work are intermediate products. Rebuilding does not require the prior work directory, a competition notebook, a public netlist or any third-party precomputed tables.

The release is limited to Benchmark I. No Kaggle notebook, other benchmark submissions or assertion of prize eligibility is included.
