# Sequential ANGLE compiler for guarded

Start in a fresh extraction on the tested Windows x64 environment, with CPU
support for AVX-512, native MinGW-w64 g++ 13.2.0, Python 3.13.7, NumPy 2.4.4
and SciPy 1.18.1. The reference package is read from the project directory
D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos.
DF_VERIFY may point to the same official package in another location.
Keep Python assertions enabled. Launch from PowerShell.

    python -B -u bounded.py rebuild.py

The process tree has an aggregate 2 GiB commit cap. No GPU is required.
The only numerical seed is guarded.npz (aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8). Every weight
update, decomposition, product, phase correction and output byte is
regenerated. The expected digests are checks only. The output is best.zip
(aae492b8c64a1c6dd86802f799bd9a0320e44cb96c3ed3d7d931c3adac65f50f). Optimizer trajectories are platform dependent.
The digest checks intentionally stop on numerical or toolchain drift.

The official replay runs in WSL Ubuntu on the supplied project layout.

    wsl.exe -d Ubuntu -- bash certify.sh --threads 2 best

The launcher pins two CPUs and library thread limits, caps virtual memory
at 3 GiB, verifies the official manifest, compares submitted bytes with
the proofs and runs three salts using default shot counts. Google's CLI
does not itself expose a thread flag. The original CLI is used unchanged.
Consult the accompanying METHOD.md and evidence.zip for measured results.
