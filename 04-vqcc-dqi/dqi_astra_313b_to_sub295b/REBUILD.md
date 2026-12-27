# Rebuild and verify

Extract source.zip to a fresh directory, keeping the sibling directories together. The working directory inside the extraction is `04-google-quantum-vqcc/sota_strike/dqi_astra_313b_to_sub295b`. The archive contains the Python builder, field witnesses, C++ scan, lowering rules, runtime checks, licenses and selected historical data. No precompiled circuit, extension, generated edit script or verifier is included.

On Linux x86-64 supply a Python 3.13 environment under `04-google-quantum-vqcc/.venv`. The run used NumPy, the kickmix-engine 0.6.0 package and a C++17 compiler. Supply the original competition host distribution in `04-google-quantum-vqcc/data/official`, including kickmix/kickmix.so, verifiers/dqi/verify_submission_dqi.py and the original package structure. In the generator directory run

    bash rebuild.sh --compile-only

or, for the complete compilation, arithmetic checks, six resident-engine draws, historical replay, three official draws, repeated-input tests and report, run

    bash rebuild.sh

To reuse a virtual environment stored elsewhere, set DQI_VENV to its absolute Linux directory. The shell sets numerical libraries to one thread, caps process affinity at three CPUs and sets a 10 GiB soft address-space limit. The benchmark workers share the loaded circuit. The scripts keep temporary files inside the generator directory. A fresh copy is required because the upstream source adapter specializes the generated Python modules in place.

## Identity and implementation

The expected final SHA-256 is `cdc30ab7e47925db90437e71b0705589b3328ee0709efa940d22f1f35c693b3f`. The native builder emits 332,919 gates. The two retention passes, the merge rule and the adjacent measurement rule produce 332,861 static gates. The first run used Windows Python for extraction and lowering and WSL2 for native Kickmix and simulation. The same source supports Linux lowering by compiling scan.cpp into scan.so. On Windows the corresponding binary command is

    g++.exe -std=c++17 -O3 -march=native -shared -static -o scan.dll scan.cpp

The building blocks are independent of every archived input draw. prepare.py verifies both source archives before unpacking. bootstrap.py wires the native phase operations, then fusion/run.py constructs the complete circuit. lower_exact.py accepts that generated member and schedules its own edits. measure.py checks the unique adjacent identity and writes dqi.kmb. The verification code byte-checks the original host library and verifier and calls the standard benchmark specification without overriding its seeds. The separate paired replay intentionally supplies the earlier member’s sampling seed and has no score.

The additional audit.py, domains.py and trace_inputs.py are optional diagnostics for the original arena workspace. They look for external comparison artifacts in the sibling Hybrid, GF(2) rank forge and Opus directories. Those artifacts are not needed to rebuild or score the new circuit. Evidence for those one-time diagnostics is in evidence.zip. The orbits.py repeated-input tests consume the six regression fixtures included in the source kit.

## Included evidence

The full rebuild runs `python -B singular.py` after the repeated-input checks. It reconstructs the three locator polynomials and the first singular converter residue from the staged state data.

The resource ledger covers the circuit and every source stage. The input-domain checks and QHDL outputs document which proposed substitutions were safe. The gate-edit files in the separate evidence archive are the output of the optimizer and are never consumed to build a member. The local verification receipts are JSON files. Timestamps, absolute paths and zip metadata can vary on other hosts. Use the circuit digest for output identity.
