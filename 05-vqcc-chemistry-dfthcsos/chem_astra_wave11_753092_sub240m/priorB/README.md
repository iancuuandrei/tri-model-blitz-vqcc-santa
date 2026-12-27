# Three-factor Full-XOR compiler, target A

The numerical input is submission.npz from the local #37 certified archive, renamed input.npz. Its raw FCIDUMP provenance comes from #37. No upstream circuit or training run is required. The dual generator, bank solver, codec and proof derive from #37. The five-bit algebra and restricted initial solver also adapt #28 subalgebra.cc and narrow.cc.

The only numerical input is input.npz with SHA-256 64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec.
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
