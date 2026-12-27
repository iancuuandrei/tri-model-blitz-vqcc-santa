# FeMoCo76o113e chemistry generator

This directory contains the Apache-2.0 generator for the chemistry component. Run it in a writable, empty extraction of source.zip. The selected local recipe reads the two official Hamiltonian inputs and the packaged reference code. It takes no precomputed factors, rotation trees, angle tables, plans or circuit binaries as inputs. The official files are supplied by the [competition](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data) under their own terms. Their hashes appear in official-inputs.json. METHOD.md explains the measurements and the failed searches.

## Native numerical build

Use an RTX 5050 Laptop GPU with the tested Windows driver 596.49, Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128 and x86-64 MinGW GCC 13.2.0. Use the same libraries and CPU architecture for a byte comparison. The CUDA workspace and CPU thread settings are set inside rebuild.ps1. The entry point was tested with PowerShell 7.7.1. From the extracted source directory, run the following command and supply the two paths on your machine.

~~~powershell
.\rebuild.ps1 -Python 'D:\path\to\win_gpu_venv\Scripts\python.exe' -Verifier 'D:\path\to\data\official\verifiers\dfthcsos'
~~~

If g++.exe is outside PATH, pass its absolute path through -Compiler. The default build runs both phases. To split work over two clean Python sessions, use -Part seed followed by -Part polish in the same directory. The first generates reference.npz, density.npy and the entire positive-cone shrink sequence. The second runs the polish, quantization, six added directions per group, fitted offsets and one-body rotations. It writes best/submission.npz and trained.json and checks each stage against expected.json. A hash failure should be investigated as a reproducibility difference. The generator never reads expected.json to construct any numbers.

## Linux synthesis and verification

Use WSL Ubuntu on an AVX-512F CPU with a C++20 compiler and unprivileged user and mount namespaces enabled. The measured Linux environment used Python 3.13.13, NumPy 2.3.5, SciPy 1.18.1, zlib 1.3.1 and GCC 15.2.0. The official Linux Kickmix binary must match the packaged verifier. Run these commands from the same directory as the Windows build.

~~~bash
export PROJECT=/mnt/d/path/to/04-google-quantum-vqcc
export VQ_PYTHON=/path/to/linux/venv/bin/python
bash admit.sh best
"$VQ_PYTHON" -B repack.py best
~~~

PROJECT contains data/official/verifiers/dfthcsos and data/official/kickmix/kickmix.so. The verification script checks byte equality after staging the official files in its own 160 MiB temporary mount. It runs with a two-CPU affinity mask, thread limits of two and an address-space limit below 3 GiB. Keep Python assertions enabled. The unmodified verify function receives only the submission directory and salt. Each salt gets its own serial process with the default 64 shots per address. The CLI supplied in this release has no --threads argument.

The Linux stage emits fifteen KMB files, symbolically checks arbitrary input words, rejects sixteen mutations per loader, compiles the AVX-512 checker and traverses the actual loaders in both orders. It also writes the receipts and deterministic best.zip. For a build and proofs alone, use bash admit.sh best build. For the official checks on an already proved build, use bash admit.sh best verify. The separate repack.py check compares every generated member and the complete ZIP with the expected SHA-256 values.

## Scope of the evidence

The expected hashes apply only to the independently trained candidate. The control and shape screens under evidence use the local checkpoint with the hash recorded in RESULTS.json. The control checkpoint's exact training history was unavailable. It is excluded from the build. Optional screen.py, scan.py, rankfit.py and the standalone main in shrink.py describe the warm-start diagnostics and require that checkpoint for a separate experiment. They are never called during the build. The verify receipts are local results. No competition submission is sent.
