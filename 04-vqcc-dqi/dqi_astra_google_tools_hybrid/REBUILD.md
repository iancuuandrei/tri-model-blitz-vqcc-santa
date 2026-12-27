# Rebuild the DQI hybrid

Extract `source.zip` into a fresh root on Linux x86-64. Keep the two sibling directories from the zip together. The generator lives at `04-google-quantum-vqcc/sota_strike/dqi_astra_google_tools_hybrid`. All commands below run from that directory. The script refuses to reuse a completed member's output directory.

## Inputs

* Place an unchanged copy of the competition host files under `../../data/official`. The two required binaries or scripts are `kickmix/kickmix.so` and `verifiers/dqi/verify_submission_dqi.py`. Their SHA-256 digests are recorded in `provenance.json`. Supply the original verifier package layout. No benchmark submission is required.
* Provide a Python 3.13 environment at `../../.venv`. The verification environment used NumPy 2.5.5, cirq-core 1.8.0, SciPy 1.18.1, SymPy 1.14.0, NetworkX 3.7 and Matplotlib 3.11.2. The simulator comes from the pinned release hash in `get_engine.py`. That script can use pre-downloaded copies of the Linux wheel and upstream SHA256SUMS.txt under `engine`.
* Allow several gigabytes each for build memory and the working files. The two full KMBs are about 492 MB each before intermediate copies. The native optimizer also builds temporary text views, which can be discarded after the sweep.

## Commands

```bash
source ./env.sh
python -B get_engine.py
bash ./rebuild.sh
```

The first command defines the project paths and sets single-threaded BLAS. The second downloads and checks the upstream wheel if needed. The last runs the remainder offline. It builds both members from pinned Python source, tests the 42-term and coupled update kernels, invokes QHDL, prescreens three salts for each member and imports the unchanged official verifier. It also checks the hybrid circuit at the stage boundaries with 400 batches and runs the two separate paired diagnostics. No network upload is part of the build. Only the local `get_engine.py` step needs network access when the release files are absent.

`report.py` chooses an official default-salt result, writes `dqi.kmb` and generates the report. The verification receipts, source bundle, evidence archive and checksums remain alongside it. The receipt timestamps, absolute paths and zip metadata depend on the host. Compare the circuit SHA-256 and the numerical fields for reproducibility. `provenance.py` is the snapshot builder for the original Git clones. The reconstruction uses the bundled pin file directly.

Each member applies a different aligned-chart threshold. In the recorded build, hybrid started at 7 and early at 6. The release checker intentionally asserts the measurements and identities of this experiment, including 889 qubits and the three error-free hybrid runs. A changed experiment should be reported in a separate directory and evaluated on its own merits.
