# Reproducing the decoder

The source archive contains both source trees in their relative locations. Extract it into an empty working directory with long paths enabled. The generator and its notice are under 04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap. Start PowerShell 7 there.

Use native Windows Python 3.13 and NumPy for preparation and IR planning. WSL2 requires the project's .venv under 04-google-quantum-vqcc, with Python 3.13, NumPy and kickmix-engine 0.6.0. Supply the official competition distribution in data/official under the same project, including its Python packages, native kickmix/kickmix.so and verifiers/dqi/verify_submission_dqi.py. No official binary is redistributed. Both external digests are checked at preparation and verification. Use a WSL mount with executable Linux binaries. The process is pinned to at most three CPUs. The WSL virtual-memory ceiling is 10.5 GiB per process. Forked workers share the read-only circuit. The experiments run sequentially.

Run `./rebuild.ps1` for arithmetic testing, source emission, the three-salt Rust prescreen, unchanged Google verification and stage accounting. With `./rebuild.ps1 -WithControls`, run the first-generation 889-qubit build and 900-qubit cache ablation as well. The latter requires a native MinGW g++ with C++20. The complete files are large. The first 900-qubit control has a 4,096-shot smoke check. The combined 900-qubit ablation runs a three-salt Rust prescreen, three official draws and independent stage accounting. All paths are local. Nothing is submitted.

The final circuit is stack/local/first.kmb. All input IR to the optimizer is generated locally during this build. The scripts do not accept a competition netlist as an input. Every macro is generated in both versions, matched by its full gate operands and associated with one physical word map. The optimizer rejects an unexpected number of matches.

The historical numerical comparison and negative tests of optional mathematical witnesses are separate. gap.py expects the original local control receipts and parent accounting. tensor_check.py and jet_bound.cpp read the local Arena rank-forge text witnesses. None is needed by the generator. To replay the width calculation use a C++20 build with -O2 and redirect the original 216-term hexadecimal witness to its standard input.


## Independent Windows counter check

With controls built, a Windows Rust installation can also run the small counter replay. Compile guard_replay.rs with rustc --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o tmp/guard_replay.exe. Run python -B portable_profile.py to compare all 889-qubit stages to the native diagnostic and recompute the 900-qubit charge profile. It uses kickmix-engine's bundled RNG implementation. This diagnostic never tests or substitutes for the circuit or its verifier.
