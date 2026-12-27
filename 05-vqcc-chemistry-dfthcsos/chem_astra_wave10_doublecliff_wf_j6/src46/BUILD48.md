# FeMoCo76o113e full-XOR rebuild

The default path builds the certified eight-bit fallback with 9 groups, 129 directions, 48 copies and 6 words per loader. It uses only the official Hamiltonian and symmetry shifts as numerical inputs. Unpack into a new empty directory. The hash list in expected.json is used only after generation.

Run on the original Windows machine in PowerShell.

```powershell
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS='D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python -B -u rebuild.py
if ($LASTEXITCODE) {throw 'Build failed'}
wsl.exe -d Ubuntu -- bash official.sh --threads 2 h3strict
if ($LASTEXITCODE) {throw 'Verification failed'}
```

The Python driver also accepts individual stages named inputs, continuous, rounded, compile, proof and compare in that order. The expected output is h3strict.zip. Each intermediate is generated locally. The comparison covers all fourteen submission members, the archive and twelve intermediate files. The final shell command invokes the original verifier using the project WSL environment, with CPU affinity 0 and 1, two library threads and a 3 GiB virtual memory limit. The wrapper accepts the thread switch because Google's CLI has no such argument.

The local toolchain uses Windows CPython 3.13, NumPy, SciPy, PyTorch 2.11.0+cu128, an RTX 5050 Laptop GPU and x64 MinGW g++ with AVX-512. Use the same hardware and software for byte comparisons. The launcher limits PyTorch memory, makes CUDA computations deterministic and runs training stages serially. A Windows native access violation triggers a bounded rerun of that stage using only data from the same extraction. A CUDA allocation failure stops that execution.

To reproduce the separate ten-bit diagnostic from the raw setup, run the following in a fresh extraction. These tables are for experiments only. The compiler takes a locally generated table whose chemical quality is checked separately.

```powershell
& $python -B -u rebuild.py inputs
& $python -B -u native.py
& $python -B -u cold.py seven
& $python -B -u water.py sevenend1:seven8:8:absolute:full:test:1.6e-6 sevenend1:sevenwf:8:absolute:wf8.35:test:2.5e-6
& $python -B -u finish.py seven8 sevenwf
& $python -B -u compile.py sevenwf ten46 4
& $python -B -u prove.py ten46
& $python -B -u compile.py sevenwf ten37 3
& $python -B -u prove.py ten37
```

Use the same single-thread BLAS settings, CUBLAS_WORKSPACE_CONFIG and local temporary directories as in rebuild.py for individually invoked programs. The source includes the cold alternatives for research. The release includes no trained input, compiler plan, executable, proprietary simulation code or table of basis vectors.
