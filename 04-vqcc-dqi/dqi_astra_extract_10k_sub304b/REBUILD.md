# Rebuild the 889-qubit DQI extractor

Unpack source.zip into a fresh directory on a drive accessible through WSL. Long paths must be enabled. Use PowerShell 7, Windows Python 3.13 with NumPy, and the benchmark project's WSL virtual environment with NumPy, Python 3.13, kickmix-engine 0.6.0 and the unmodified competition distribution. The project parameter identifies the directory containing .venv and data/official. It is read only. The build hashes the Google verifier and its native Kickmix extension. Neither dependency ships in this archive. WSL must have the user systemd instance active for the memory cap.

Run the following command at the extraction root.

~~~powershell
.\replay.ps1 -Project 'D:\tri-model-blitz\04-google-quantum-vqcc'
~~~

The output is dqi.kmb at the extraction root. Compare its SHA-256 with the evidence package. The build uses the two included source trees and creates every gate from source. The directory named dqi_astra_q900_17k_gap is the preserved relative layout of the compiler sources inside this archive. The scripts do not look for any installed version of the parent circuit. The compiler's only gate-level inputs to later passes are locally generated raw IR and the nine macros generated in this run.

For certification add -Verify to the same command in another fresh extraction. Each full draw uses 102400 shots. The Rust executable and Google's verifier run sequentially with three workers maximum, a hard 7600 MiB shared cgroup RAM limit and a 256 MiB swap limit. Their salts are the default empty string, fusion-proof-A and fusion-proof-B. A separate -Diagnostics switch adds the field tests, exact witness-span search and wire scan. It requires a native C++20 MinGW compiler. Combining both switches also needs native rustc for a per-gate cross-check. The additional tests write to the compiler's receipts folder. No submission takes place.

All included changes are under Apache License 2.0. See NOTICE and notices for credits and separately attributed mathematical inputs. The official verifier checks phase only when the syndrome and scratch wires are correct. A zero-error empirical result does not establish a proof for all syndromes.
