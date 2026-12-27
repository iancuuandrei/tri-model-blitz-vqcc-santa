# DQI Wave 11 source build

The target is the 889-qubit circuit in expected.json. The build starts from the arithmetic source and regenerates the Kickmix program. No circuit is an input. Run in a new extraction on a Windows drive mounted by WSL2. Use PowerShell 7 with long paths, CPython 3.13 with NumPy and python-sat with CaDiCaL 195, rustc supporting edition 2021, and WSL2 with user systemd enabled. The WSL Python needs NumPy and the official Google Kickmix module. Use a short path and two WSL CPU IDs available on the host.

~~~powershell
.\rebuild.ps1 -Data D:\vqcc\data\official -Python D:\env\Scripts\python.exe -WslPython /mnt/d/vqcc/.venv/bin/python -CPUs '0,1'
~~~

The external Data directory must contain kickmix/kickmix.so and verifiers/dqi/verify_submission_dqi.py. Both files are checked against fixed SHA-256 digests. The build checks every source digest, including a recursive check for circuit inputs in the vendor archive. It runs arithmetic checks, emits the full program, applies the inherited lowering and then certifies repeated products on the generated program. It checks the resulting digest and counts. Only the final dqi.kmb is needed for use. Test logs may include intentionally broken negative controls.

## Changes

The node schedule minimizes a weighted XOR count for the repeated basis changes, with a fixed three-node prefix, the same polynomial modulus and split endpoint constraints. No draws or failure fixtures are inputs. The seven nonterminal flags in the guarded part of the extraction chain are measured immediately after their swaps. Their original phase corrections still run when each predicate is reconstructed on return. This exposes one additional qubit to each of fourteen reciprocal calls. The transformed-place variant of the existing reciprocal then saves one Toffoli per call.

The Rust scanner proposes repeated products and checks for free scratch. The Python pass verifies the last reset, no intervening host access and equal controls by exact symbolic propagation from the first product. The fanout before and after the first CCX leaves its product on a clean cache wire. The second use becomes a CNOT. Measurement erases the cached value and a classically conditioned CZ on the revalidated pair pays its phase. No auxiliary qubits are added. Five intervals pass. See receipts/cache11 and receipts/accounting after a rebuild.

The six-qubit reciprocal now uses six extra qubits at 19 Toffolis. This replaces the 20-Toffoli body in all 185 calls in the narrow path, including the 42 transformed places and the 14 phase calls with a live child. Historical counter and test names are retained for comparisons. The transformed inverse has cost 63, the quotient phase with a live child has cost 76 and the large streamed phase has cost 218. See kernel19.py for the circuit, narrow19.py for the derivation, and test_narrow19.py and test_fused19.py for the arithmetic and phase checks.

## Verification

Add -Verify to run the five 102,400-shot engine draws and, if their mean is below 308,189,000,000, three 102,400-shot official CLI draws. Verification requires kickmix-engine 0.6.0 and g++. The engine salts are the empty string and wave11-dqi-A through wave11-dqi-D. The first three salts are shared with the Google verifier. A separate requirement of zero observed errors is checked in the results report. The verifier runs with --max-workers 2 and a 3520 MiB limit, with file-backed large allocations in its temporary directory. The source and native module of the verifier remain unchanged. The per-salt receipts, including any errors, are keyed by circuit digest.

replay11.py is an optional post-build check of six historic batches. It is never imported during generation. The original controller sources, upstream notices and the historical notes in METHOD.md and KERNELS.md are retained. The current build is specified by expected.json. The release includes no submission or upload operation.
