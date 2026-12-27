# VQCC inverse square root, n_p = 10

The best complete build in this directory uses 36 qubits and scores **68,838.58** on the all-input vqk screen. The requested 58,597.44 and 54,500 thresholds were missed. Neither new circuit has an official three-salt score. No submission was uploaded.

| Circuit | vqk score | Measured mean Toffolis | Rotations | Verified shots | Failed shots |
|---|---:|---:|---:|---:|---:|
| Regenerated parent | 73,194.87 | 1,797.5088 | 33 | 3,133,452 | 0 |
| Continued root | 68,838.58 | 1,676.5009 | 33 | 3,133,452 | 0 |
| Telescoping delta division | 77,117.56 | 1,903.9999 | 33 | 3,133,452 | 0 |

All three screens used vqk with two threads and one shot per x. The 73,194.58 figure in the brief is the parent's earlier three-salt mean. The like-for-like screen improvement is 4,356.29 points or about 5.95%. [METHOD.md](METHOD.md) describes the cost changes, correction formulas, numerical experiments and proof scope.

## Generate the circuits offline

Use Python 3.13 with NumPy. No stored submission file is read. Both builds use the frozen Boolean programs and integer angles in this source tree. Run these commands in the extracted source directory.

    python -B build.py --variant root --folder output
    python -B build.py --variant delta --folder delta_output

Each build checks 25,000 examples and writes parent.kmx, invsqrt.kmx and build.json. The two KMX files are the raw parent and the simplified output from the same arithmetic emitter. The .kmb format requires the official Kickmix binary module. The benchmark runtime, verifier, Python packages and qhdl tools are external test dependencies.

## Binary generation and validation

The tested setup uses Windows PowerShell 7, win_gpu_venv for native Python, and WSL for Kickmix and vqk. With the local competition directory at D:\tri-model-blitz\04-google-quantum-vqcc and the companion 00-alphaevolve-arena in the same parent directory, run the following from the source extraction.

    pwsh -NoProfile -File .\reproduce.ps1

The wrapper accepts -Python and -Base for other installations. It checks the source manifest, runs both generators, converts the KMX with the official Kickmix module, checks binary round trips, runs vqk and qhdl_alloutcome, checks phase repairs and all x, verifies [expected.sha256](expected.sha256) and checks the [fixed-basis angle proof](ANGLE_PROOF.md). WSL validation processes use a 3 GiB virtual address limit. The wrapper leaves the host's WSL settings untouched.

The optional -Official switch runs the unmodified competition verifier for the preferred circuit with three fresh salt labels, two workers, 64 shots per x and 5,376 shots per batch. Only completed, digest-matching receipts count. The optional switch is supplied for reproducibility. It was not invoked for these above-threshold builds.

## Reproduce the searches

Use a separate source extraction when changing files. The deterministic byte rebuild uses the frozen solutions. Solvers may return different equivalent programs or angles in another environment.

* decisions.py, carry_synth.py, early.py and wrap_synth.py generate prefix, carry and endpoint formulas. The SAT tools require python-sat with CaDiCaL. resynth.py checks all six imported sign and divisor programs against their arithmetic truth rows. Its --search option takes program names such as w23 and writes alternative SAT witnesses under tmp. rank_search.py explores quadratic class encodings.
* The scheduled addition code and generators for the carry games are under vendor/. The included product DAGs are coefficient lists for XOR and AND expressions. The build evaluates formulas, with no external circuit lookup.
* angles.py and tune.py reproduce the main angle search with SciPy and HiGHS. The optional observation-based solver rotation_lp.py uses qhdl_bitsim. Set T to the local manwithacat-tools directory if needed. certificate.py --build computes fresh rational witnesses.
* In the Windows environment, create tmp if needed and run `g++.exe -std=c++17 -O3 -march=native -static -shared screen.cpp -o tmp\screen.dll`. Run `python -B affine.py 511` to fit the packed variant. Its first accepted design uses the configuration stored in analysis/packed.json. Run `python -B ablate.py` for the tested deletions and lane shifts. The -Refit switch calls these steps. searchfit.py contains a portable Python implementation for numerical experiments.
* The source-only archive excludes all circuits, native binaries, reference caches and receipts. The evidence archive adds the generated files, exact digests, raw checks and isolated rebuild record. [NOTICE](NOTICE) and LICENSES retain the upstream attributions under Apache-2.0.
