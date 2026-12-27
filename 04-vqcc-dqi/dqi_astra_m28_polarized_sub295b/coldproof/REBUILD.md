# Build and verify the DQI circuit

## Build from a fresh extraction

Use Windows with long paths enabled, PowerShell 7, CPython 3.13.7, the packages in requirements.txt, Visual Studio 2022 Build Tools with its C++ workload and a Windows SDK. The search replay also needs g++ on PATH. It was tested with MinGW g++ 13.2.0. The optional gate accounting replay needs rustc.

Run the following from the archive root in the prepared environment. Replace the Python path with the path to your Python 3.13 interpreter.

~~~powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
.\rebuild.ps1 -Native -ReplaySearch -Python $python
~~~

The native build requires no competition files, sibling checkout, prior circuit, network access or WSL. It compiles the bundled Google Kickmix C++ sources, constructs the field tables and controller, emits the full intermediate circuit and generates the optimizer edits from that local circuit. The final output is stack/local/merged.kmb. The script checks its digest against EXPECTED.sha256. It records the source bindings in stack/native_runtime.json and the final member in stack/lowering.json. An already compiled copy of the bundled Kickmix sources can be selected with -NativeDir. Its directory must include the sources for the manifest check.

All archive members are UTF-8. vendor_hashes.json and native_hashes.json pin the input sources. The native adapter checks the staged sources, records historical v4, v6 and v7 component manifests, selects the normalized arithmetic providers and runs the provider assertions. Those historical manifests describe earlier Linux work. A Windows build makes no claim to have tested the historical Linux binaries. The older Linux build path, selected by omitting -Native, still needs the two official files on the same volume for its input manifest and hard links.

## Search and field tests

-ReplaySearch reruns the GF(16) and GF(4) SAT searches and the outer-product flip graph, checks the resulting tables against witness.json, replays the multi-output SAT experiments and executes the original C++ m4 minor search. The published m4 constraint instance and solver are in vendor/jet. The 19-gate inverse uses Agniv Banerjee's attributed Boolean layout as a fixed input. inverse19.py constructs the field coordinates and verifies all 64 inputs. No original search program for that published constant is claimed. A timeout in any secondary SAT attempt is recorded as unknown.

The native build also checks the terminal predicates, polynomial handoffs, GF(4) rectangular products on nonzero targets, Hermite rewrites and the fixed GF(16) correction spaces. The full search replay is optional when using the packaged witnesses. Use a fresh extraction for a new build.

## Independent competition verification

The independent checks need WSL2 Ubuntu, a systemd user session with cgroup v2 and the original competition distribution. Set the project path to a directory containing .venv/bin/python with NumPy and kickmix-engine 0.6.0, data/official/kickmix/kickmix.so and the unaltered competition files under data/official/verifiers. The two official file hashes are checked before any simulation. The verification wrapper uses the standard allocator. Leave at least 2 GiB of VM swap available for reaction-depth accounting, in addition to the RAM limit.

~~~powershell
$project = 'D:\tri-model-blitz\04-google-quantum-vqcc'
.\qualify.ps1 -Project $project -Mode sweep
.\qualify.ps1 -Project $project -Mode official
& $python -B report_runs.py
& $python -B charge_audit.py
~~~

The wrappers limit each WSL job and its children to 3,456 MiB RAM, two CPUs and a 200% CPU quota. The --threads 2 argument becomes threads=2 for the engine and max_workers=2 for the unchanged Google verify function. The Google CLI calls that argument --max-workers. The default, fusion-proof-A and fusion-proof-B draws have 102,400 inputs each. The engine adds polarized-D and polarized-E. The first three draws overlap across implementations. The five distinct draws contain 512,000 shots.

An interrupted Google run may be continued with -Draws 0,1,2 or any subset. The wrapper preserves completed matching results. report_runs.py checks the circuit identity, shot counts, errors and scores across the two implementations. charge_audit.py recovers the conditional gate charges for the same draws. These analysis routines have no role in acceptance.

## Native error diagnostics

After the engine run, the optional stage replay reads only the flagged batches. It checks every final lane against the engine results. Use the same native directory as for emission.

~~~powershell
$env:PYTHONPATH = Join-Path $PWD 'tmp/native_src'
& $python -B stage_trace.py --project $project
~~~

verify_windows.py is a separate diagnostic for machines without a working WSL service. It calls the unchanged competition Python verifier with a locally compiled extension. Its outputs stay in receipts/windows. Windows has no fork, so the verifier selects its serial path even with a two-worker ceiling. Only the WSL receipts under receipts/full enter report_runs.py. No upload operation is included.
