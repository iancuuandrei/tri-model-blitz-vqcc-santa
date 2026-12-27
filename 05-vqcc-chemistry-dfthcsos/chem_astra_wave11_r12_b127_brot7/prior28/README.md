# Table-only FeMoCo full-XOR synthesis

Use a fresh extraction on native Windows x64, CPython 3.13, NumPy 2.5.5 and MinGW g++ 13.2 on PATH. The search uses AVX-512 on the tested AMD CPU. The .so filenames in the Windows build are the names expected by ctypes. Keep assertions enabled.

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $python -B bounded.py compiler.py rebuild
& $python -B compiler.py compare .. hybrid
```

The first command synthesizes every basis and fan from guarded.npz, emits 16 files, verifies each serialized circuit for all valid addresses and independent incoming words, and runs all mutations. The optional second command only compares completed artifacts with the receipt in the parent folder. Rebuild uses fresh, single-use working directories. The Windows job limits each process to 2 GiB and logs peak commit.

For another numerical instance with angle_words of shape (1219,75) in 0 through 127 and tree_edges of shape (75,2), run the command below after the native build. It preserves all NPZ arrays. The implementation uses 15 five-word deltas. A compatible coded profile also supports --opt to change the sign gauge and dead cells. The general fallback handles arbitrary integer tables at a potentially higher cost. Raw FCIDUMP integrals alone require upstream fitting and quantization first. The inherited fixture tests the table interface without a chemistry claim.

```powershell
& $python -B bounded.py compiler.py compile fixture.npz fixture_check
```

The official verifier is an external, unmodified prerequisite. The WSL script uses the Google files beneath PROJECT/data/official after checking all manifest hashes. It runs three salts one at a time on CPUs 0 and 1 with one BLAS/OpenMP thread and checks a peak RSS below 1.2 GiB. Set PROJECT to the Linux path of the competition directory if necessary.

```powershell
wsl.exe -d Ubuntu -- bash verify.sh hybrid
& $python -B archive.py hybrid official
```

The saved rank and split experiments can be repeated after the native build. The 3+8 lift recreates its own edited numerical table and is a single-loader study. A valid full submission also has to rebuild both adjacent loaders on that table.

```powershell
& $python -B native.py dual38 wide38
& $python -B split56.py hybrid\submission.npz split56
& $python -B probe38.py hybrid\submission.npz probes 3
& $python -B defect.py hybrid\submission.npz defects 1500
& $python -B lift38.py hybrid\submission.npz demo11 11 3 1 2
& $python -B lift38.py hybrid\submission.npz demo7 7 2 1 2
```

No network service, external basis, plan, netlist, CUDA device or solver result is needed for synthesis. The inherited numerical files and their provenance are described in NOTICE and NOTICE.upstream.
## Coupled pass

The optional coded-table branch tries a second synthesis after the first complete result. It locks batches 0 through 10, generates three independent high checks for batch 11 from its own dead cells, covers their residue with one extra pair, and schedules pure and mixed forms on the same live wires. The right-hand chain through batch 14 is synthesized again and charged. The improved pass is used only if its total price is lower. The mutation interpreter shares the original prefix when testing an appended operation. Removing a phase correction replays the circuit. The independent non-memoized checker remains available as verify_all.py.
