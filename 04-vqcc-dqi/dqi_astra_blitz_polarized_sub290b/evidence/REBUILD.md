# Rebuild the polarized DQI decoder

This package builds the bounded-distance Reed–Solomon phase oracle for the 70-register, 12-bit DQI instance. The top-level build emits dqi.kmb. It generates every gate locally. No previously compiled circuit, verifier output, gate-stream patch or parent checkout is needed as an input.

## Build environment

Use a fresh extraction with Windows long paths enabled, PowerShell 7, Windows Python 3.13 with NumPy and Ubuntu on WSL2. The Windows directory must be mounted in WSL. A systemd user instance and cgroup v2 enforce hard memory ceilings. The project parameter identifies an external dependency installation with the following layout.

    .venv/bin/python
    data/official/kickmix/kickmix.so
    data/official/verifiers/dqi/verify_submission_dqi.py

Supply the competition distribution including its Python packages, and the Linux Python 3.13 environment with NumPy and kickmix-engine 0.6.0. The official files are deliberately external. The compiler and verification harness check their digests. The directory named 00-alphaevolve-arena in this archive contains the required source dependencies. The build does not use a copy of that directory at the external project location.

Run from the extraction root. In these commands $project is the absolute Windows path to the host dependency installation.

~~~powershell
.\build.ps1 -Project $project
(Get-FileHash -LiteralPath .\dqi.kmb -Algorithm SHA256).Hash
~~~

Compare the lowercase hash to expected.sha256. For certification, run the following in that same extraction after building.

~~~powershell
.\build.ps1 -Project $project -VerifyOnly
~~~

Alternatively use -Verify on the initial build. The receipts directory lives under 04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap. Each verification phase has an independent exit code and cgroup memory report. The verification harness writes new receipt files only. Use a fresh extraction to repeat the run. The empty salt and fusion-proof-A through fusion-proof-D were selected before sampling. The first three are also passed to the official Python verifier. It uses the official 102,400-shot distribution and at most two workers. The engine is run on a 4,096-shot smoke test followed by five full draws at two threads. The smoke test and overlapping salts must not be added to the independent sample count. A nonzero value or phase error is retained in the evidence. There is no upload step.

## Restarting verification

The final wrapper runs each Google salt in a separate process with a 3,072 MiB RAM ceiling. The unmodified native extension temporarily expands the circuit into a large operation list for reaction depth. Without a file-backed allocator, allow about 2.5 GiB of available Linux swap in addition to the RAM limit. Insufficient system swap can lead to a cgroup OOM kill even when the VM has free RAM. The build and engine can run under 1,792 MiB each. Use this command with the already built circuit to retry missing official draws in place. It keeps matching saved receipts and selects only the requested salts.

~~~powershell
.\build.ps1 -Project $project -GoogleOnly -Draws 1,2
~~~

For an existing build, -CheckOnly reads its resource metadata and verifies the exported SHA-256 without running the samplers again.

## Verification when WSL swap is scarce

The optional -AnonymousStorage switch requires Linux g++ and at least 4 GiB of free space on the ext4 volume containing /var/tmp. It builds anon_storage.cc and sets LD_PRELOAD only on the Google verification processes. This standard C++ new/delete replacement stores allocations of 3 GiB or larger in anonymous, zero-link ext4 objects. It closes the file descriptor immediately after mapping. Unmapping the buffer releases the storage. The library refuses to fork with a live mapped allocation. No system-wide settings, Python verifier functions, native Kickmix code, random seeds or scoring rules are changed. This switch is unnecessary for building the circuit or running the Rust engine.

~~~powershell
.\build.ps1 -Project $project -Verify -AnonymousStorage
~~~

The included anoncheck.py is an optional diagnostic. It compares reaction depth against an existing default-salt official receipt and checks both unmodified dependency hashes. The main verification command works without a prior receipt.

## Algebra and search

The standard build uses pinned numerical witnesses. To regenerate the new mixed GF(16) factors and run the algebra experiments, pass -Search on a fresh build. The optional experiments need MinGW g++ with C++20 and a native Windows Python with python-sat 1.9.dev27 including Cadical195. Use -SolverPython to point at that executable. Keep the same solver version to replay its choice among equivalent witnesses.

~~~powershell
.\build.ps1 -Project $project -Search -SolverPython $solver
~~~

All scripts for the new searches are included under research. The complete factor enumeration, SAT inputs constructed in code, numerical witnesses, correction checks, negative searches and fixed-space certificates are included. The optional LP search uses SciPy only to propose inequalities and can be repeated with python -B lp_bounds.py --search from that directory. It did not raise any of the reported integer lower bounds. Regenerating these reports can change run statistics and file checksums. The circuit hash is the reproducibility criterion. METHOD.md explains which results are exact, which depend on a specified matrix space and where the unrestricted minimum remains open.

The original decoder and other dependencies retain their copyright and attribution notices. The new implementation and experiments use Apache License 2.0. See LICENSE, NOTICE and the notices directory in the compiler source. Eligibility for any prize is determined by the organizer.
