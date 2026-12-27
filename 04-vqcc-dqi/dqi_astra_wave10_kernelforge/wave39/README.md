# Rebuilding the 889-qubit DQI oracle

Use a fresh extraction in an empty directory on D with Windows long paths enabled. The native build requires PowerShell 7, CPython 3.13, NumPy, python-sat with CaDiCaL 195 and the Windows Kickmix builder. Supply the official competition distribution for the two upstream integrity checks. The member expected.json pins the complete output bytes. No input circuit, downloaded solution, gate edit list, parent checkout, Linux build step or external search result is required.

~~~powershell
.\rebuild.ps1 -Python D:\env\Scripts\python.exe -Km D:\modules -Data D:\vqcc\data\official
~~~

The module directory should contain the importable Windows Kickmix extension. The optional native engine sweep also needs the kickmix_engine package and extension version 0.6.0. Bundled source for these dependencies lives in dependencies. A prebuilt matching installation may be used. To build Kickmix use MSVC 2022 and pybind11 2.13.6 in the Python environment, then run python setup.py build_ext --inplace from the included kickmix directory. To build the engine use Rust with the MSVC toolchain and maturin, then install the wheel built by maturin build --release --locked from the included engine directory. Use one Cargo build job on small machines. The engine is only a validation dependency. The archive includes the benchmark-specific compiler, the pinned upstream DQI source archive and the local C++ smoke simulator. The original Google verifier and Google Linux module stay external and are checked by SHA-256. The builder is validated by the complete circuit hash.

Each Python process runs under a Windows Job Object limited to 2,460 MiB. The build replays the arithmetic witnesses and tests the compiled 17-gate inverse and the ripple flag. Negative controls in the streamed-phase tests are expected to fail. Each freshly generated intermediate stays in the extraction. The compiler constructs its local macros from source and checks all operand bindings before lowering. The final output is dqi.kmb, accompanied by dqi.resources.json. The file hash must match expected.json.

## Verification

Add -Screen to run the Windows C++ smoke test and five serial 102,400-shot native engine draws with two threads. This requires a C++20 MinGW compiler. Add -Official -WslPython /mnt/d/vqcc/.venv/bin/python -CPUs '0,1' to run three unmodified Google draws in WSL using two workers. Use two distinct CPU indices available in Ubuntu. Passing both switches also runs the stage accounting with the Rust toolchain. The following commands can also be run after rebuilding if the two native modules are already installed.

~~~powershell
$python='D:\env\Scripts\python.exe'
$data='D:\vqcc\data\official'
g++.exe -std=c++20 -O3 -march=native -static -o tmp\kmbsim.exe kmbsim.cpp
.\screen.ps1 -Python $python -Km D:\modules -Data $data -Sim "$PWD\tmp\kmbsim.exe"
& $python -uB qualify.py --official $data --wsl-python /mnt/d/vqcc/.venv/bin/python --threads 2 --cpus 0,1 --action official
.\breakdown.ps1 -Python $python -Tally
~~~

WSL needs systemd user scopes, Linux g++, ext4 support for anonymous file-backed allocations at /var/tmp with 16 GiB of free space and an official Python environment. The original file-backed allocator maps large C++ allocations into unnamed files in that directory. The cap is 3,520 MiB with no swap and a 2,624 MiB high watermark. Only official validation uses the allocator. The terminal checks the circuit hash before running the verifier. Its verify function receives max_workers=2 for the standard 102,400 shots. Salts are the empty string followed by wave10-dqi-A and wave10-dqi-B. The Windows engine adds wave10-dqi-C and wave10-dqi-D. Matching circuit hashes and salts replay the same inputs. Receipts under receipts are keyed by the first 16 digest characters and store the complete digest. A clean sample cannot rule out every zero-pivot or tail exception.

## Provenance

The root SAT and flip-graph solver regenerates equivalent witnesses. The separate coefficient replay recovers the production orientations and checks the arithmetic. The mixed border is regenerated in tensor.py and its full binary polynomial is verified forward and backward in test_pair67.py. The optional C++ and SAT studies in research use their original orientation and are independent of the production build. See NOTICE, notices and LICENSE for attribution. There is no upload command.



## Wave 10 verification

The required inputs are the Windows Python environment and modules described above and the original competition data. Start with the rebuild command at the top. On completion the script compares the result to expected.json. The included test17.py checks 64 and 4096 inverse inputs, the two division paths, and all 2^24 values of the narrow zero predicate. The isolated final archive includes neither compiled benchmark circuits nor earlier gate edits. The upstream binary library and verifier hashes are checked during provisioning.

The optional solver replay runs after rebuilding. In the source root, execute the following command using PowerShell 7.4 or newer and a native C++20 compiler with CPU intrinsics enabled. It writes its output under tmp and receipts.

~~~powershell
./research/wave10/replay.ps1 -Python D:/env/Scripts/python.exe -Km D:/modules
~~~

The mixed inverse search visits every pair of independent forms up to changes of basis in a 15-dimensional signal space. It uses about 1.5 GB. The export selects one successful triple of cosets and emits all matching products. The cut program enumerates the corresponding choices and verifies their truth tables. The separate random walk is bounded and deterministic. The short-Hankel implementation is a classical comparison. The midpoint simulator augments only the included standalone test tool, with no change to Google code. The optional experiments do not supply a circuit input. See METHOD.md for the arithmetic scope.
