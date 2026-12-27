# Three-factor Full-XOR compiler, target B

The numerical input is the original guarded.npz control from #28. Its numerical ancestry is external. The four/seven and three/eight solvers, sign gauge, serializers and proof interpreters adapt #28. No externally calibrated subspace or circuit is used.

The only numerical input is guarded.npz with SHA-256 aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8.
The compiler keeps the numerical weights, tree, address order and batch size fixed.
All plans are generated locally. The expected digest manifest is read only after synthesis.
Use a fresh extraction on Windows x64 with CPython 3.13.7, NumPy 2.4.4 and MinGW-w64
GCC 13.2.0 in PATH, on a machine with AVX-512 and VPOPCNTDQ. Keep assertions active.

    python -B -u bounded.py rebuild.py

The output is release.zip. The driver checks every member, the entire archive
and the symbolic proofs. The Windows job limits total committed memory to 2 GiB.
The native code is single threaded. No GPU is needed. The official replay is
separate and uses the project's original WSL verifier and .venv, with a 3 GiB
address-space ceiling. The shell consumes the thread option because Google's
argument parser provides no worker-count option.

    wsl.exe -d Ubuntu -- bash certify.sh --threads 2 release

The working tree must be visible to WSL. Run from the extracted source directory.
Use the provided version of the challenge data and verifier identified by official.sha256.
Two optional diagnostics can run after a complete build.

    python -B readback.py release.zip readback.json
    python -B dimensions.py

The readback independently evaluates KMB packets on every valid address. The dimension test
uses original-coordinate complete rows, irrespective of internal address changes.
No online service is used. See the accompanying METHOD.md and evidence.zip for results.
