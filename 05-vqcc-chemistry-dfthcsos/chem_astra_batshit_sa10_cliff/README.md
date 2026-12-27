# FeMoCo76o113e ten-bit selection study

This is a chemistry-only project. The training code reads the official FCIDUMP and fixed shift. It does not read a previously trained factorization, a competitor circuit, a cached plan or a numerical attachment from this archive. There is no upload step. The selected family is named tenrun in the receipts and best.zip for delivery. The best directory is its unpacked chemistry folder. The earlier 12-bit comparison is under control12.

## Rebuild the selected table

Use an empty directory for each run. Extract the source archive into a directory under the VQCC project's sota_strike folder. If it is elsewhere, set DFTHCSOS to the native Windows path of the official verifiers/dfthcsos directory. The trusted hashes of the integrals, shifts and scorer are in inputs.json. Python 3.13.7, NumPy, SciPy and PyTorch 2.11.0+cu128 were used with an RTX 5050 Laptop GPU on Windows. The invoked Python environment and installed versions are recorded in environment.json.

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $python -u -B selected.py
```

This command regenerates the packed reference, trains the factors, reconstructs the measured Givens chart, calibrates the gap, applies the selected refinement and evaluates the official angle-word routine. The input files are verified again by the official parser. The gate receipt is bound to the resulting NPZ by SHA-256. A changed CUDA, BLAS or eigensolver implementation can move a nonconvex run into a different solution. Compare the printed digest with the measured receipt and treat any changed output as a new candidate.

For a faster circuit-only replay, copy the optional files in checkpoint into the current directory and leave their names unchanged. This bypasses training and uses this experiment's own table. The submission archive is not used as input.

## Build and verify in Ubuntu on WSL

Use a Python environment containing NumPy and SciPy and the official Linux kickmix module, together with g++, taskset, util-linux and GNU time. The verifier path is resolved from PROJECT. The local default is two directories above the extracted code. VQ_PYTHON defaults to the project virtual environment. Set FE76_CPUS to two allowed logical CPUs if 10 and 11 are unavailable.

```bash
export PROJECT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export VQ_PYTHON="$PROJECT/.venv/bin/python"
export FE76_CPUS=10,11
bash regenerate.sh rebuilt
```

The runner uses a private, process-scoped mount under the work directory for byte-checked copies of the packaged scorer and data. A system with unprivileged user namespaces disabled will need the same official files on its local filesystem and a direct call to the identical verifier. No credential is needed. The official verify function has no threads argument. The shell confines each process to two logical CPUs, sets a 2.8 GiB virtual memory limit and gives numerical libraries one thread.

The selected table uses three distinct nonempty salts checked serially with 76, 76 and 77 shots per address, without overriding the seed. This yields 234,496 shots, the smallest attainable total at or above the historical shot target for 1,024 addresses. The proof checker reloads each emitted KMB before the official simulation. After a successful build, run the consistency check with the same Python environment.

```bash
bash ws.sh check_release.py rebuilt "$(python3 -c 'import json; print(json.load(open("selection.json"))["npz"])')"
```

## Other experiments

The optional research scripts produce additional results outside the selected build. Run retrain.py first for the base and rounding experiments, then research.py for the shape grid, the five highlighted shapes, the leading shapes after necessary physical filters and the wider baselines. The CLI grid.py OLD_GRID.csv.gz repeats the optional comparison with the historical grid. The historical file is unnecessary for generation. The original matrix grid is stored in the work folder and can be regenerated with bounds.py, witness.py, grid.py and ranked.py. Each block contains a 22-row int32 array called charges, and one vector called lower_mHa. The first four rows are R, B, C and s(A). Each successive six-row group gives To, Ti, Po, Pi, Do, Di at precisions 6, 7 and 8. The lower bound in a block combines ordinary and reshuffled ranks. The separate trace witness is included when ranked.py writes top.json. The script grid.one(R,B,C,brot,J) calls the official preparation model directly for an individual shape.

All proof statements apply to the emitted loader family. A sampled verifier pass alone cannot prove full XOR semantics. No leaderboard position or prize eligibility follows from local verification.




