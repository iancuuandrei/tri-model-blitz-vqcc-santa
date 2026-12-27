# DQI trace scan and field-product experiments

This is a source rebuild of the supplied 889-qubit decoder with a new streaming scan and the shared Wave 2 wide first reciprocal. It also contains a separate unrestricted-width Boolean construction for all 4,095 indicators. See PROOF.md for the identities, exact resource models, caveats and lower bounds.

The unrestricted-width 32,891-AND design is described by receipts/optimized_xor_circuit.json after the research step. It uses 12,416 sampled GF(4) norms. The smaller-memory decoder implements 227 trace-cube checks at 889 qubits. Its static scan is 44,059 gates, with mask-dependent charged cost.

## Reproduce the research

Use PowerShell 7, native Windows Python 3.13, NumPy, MinGW g++ with C++20 and python-sat with CaDiCaL 1.9.5. The research run used python-sat 1.9.dev27 from win_gpu_venv. Run from a fresh extraction with long paths enabled.

    ./pipeline.ps1 -Step Research -SatPython 'D:\path\to\win_gpu_venv\Scripts\python.exe'

This builds both C++ checks and runs every active PySAT search, the field lifts, the 12- and 24-bit polynomial and structured matrix tests, and the narrow scan check. The separate SAT script inherited from Neon is retained for provenance. Its output is not an input. All emitted formulas and search receipts appear in receipts/. The unrestricted circuit descriptor contains XOR recurrences and shifts, and does not contain a Kickmix gate stream.

## Rebuild and verify the decoder

Supply the original competition distribution with data/official/kickmix/kickmix.so and data/official/verifiers/dqi/verify_submission_dqi.py, and the WSL Python 3.13 environment in .venv under the same project directory. Install kickmix-engine 0.6.0 and NumPy in that environment. Keep the official files unchanged. The wrapper verifies both hashes. On Windows set DQI_PROJECT to the absolute Windows project directory if the source extraction is outside its tree. The PowerShell driver translates that setting for WSL. WSL must have the user systemd instance and cgroup v2 memory controller enabled.

    ./pipeline.ps1 -Step All

To rebuild without running the full verifier, run these steps in order.

    ./pipeline.ps1 -Step Prepare
    ./pipeline.ps1 -Step Emit
    ./pipeline.ps1 -Step Finish -ExpectedSha (Get-Content -Raw expected.json | ConvertFrom-Json).sha256

The raw builder rewrites its own generated working sources. Start with a new extraction for each build. The output is dqi.kmb, with dqi.resources.json and stage measurements in stack/. The generator uses the upstream sources bundled in vendor/. It never takes a compiled third-party circuit as an input. Only the local fresh output goes through the jet substitution and terminal optimizations. No competition credentials or upload command are used.

    ./pipeline.ps1 -Step Verify

Verification first checks the endpoint cell, runs 4,096 kickmix-engine shots, then calls the unchanged Google verifier on the fixed file with the default salt, dqi_draw_1 and dqi_draw_2. Each full draw uses 102,400 shots. The verifier's max_workers parameter is set to two, equivalent to --max-workers 2 on its CLI. The engine takes threads=2. A 3,552 MiB cgroup memory limit covers each WSL process tree including children. The script runs them sequentially. The wrapper records each scope's memory peak. Any failed shots remain in their corresponding receipts. One full draw, an engine result and a source hash have different meanings. Only actual Google receipts qualify official draws.

The large vector allocated by Kickmix for reaction depth exceeds the RAM budget. The official process uses the system jemalloc 5.3 allocator with a lossless compressed memory provider for allocations of at least 1 GiB. See compressed.c and compressed.sh. These require the Linux C compiler, x86-64 SSE4.2, /usr/lib/x86_64-linux-gnu/libjemalloc.so.2, libzstd.so.1 and Linux support for user-mode paging of the allocator's own anonymous memory. Cold blocks are compressed by Zstandard and checked on restoration. A paging service thread shares the same two CPUs as the verifier. Neither the allocator nor its memory tests read verifier internals or make simulation decisions. The separate engine prescreen uses the regular allocator. Google and Kickmix file hashes are checked at runtime. On machines with ample RAM one can run the exact same official verifier without the compressed memory provider.

To exercise the allocator independently, run the following in WSL under the extracted project directory. It verifies overlapping allocations, deterministic high-entropy bytes, zero initialization, partial changes, enlargement and reverse reads.

    mkdir -p tmp
    cc -O2 memory_test.c -o tmp/memory_test
    EXTENT_MIN_BYTES=33554432 bash limit.sh bash compressed.sh tmp/memory_test

The diagnostic account.py uses a separate classical dependency replay after verification to recover the scan charge from the native operation ledger. It changes no verifier output or sampling decision. Full-precision scores depend on the circuit hash and on each draw's failures. The inherited decoder has exceptional pivot and low-weight cases. A finite sample does not certify all syndromes.

## Files and attribution

The new work is in trace_plan.py, trace_scan.py, test_trace_scan.py, integrate.py, spectral.cpp, field_search.py, check_terms.cpp, direct_sat.py, joint_leaf.py and convolution.py. The packaging and verification changes are in bundle.py, local_paths.py, pipeline.ps1, limit.sh, env.sh, validate.py and account.py. Source resolution in prepare.py, instrumentation.py, post.py and source_cache.py supports a local vendor tree. The remaining decoder code descends from the supplied Neon and Grand Fusion work. The upstream v12 source archive, m4 kit, basis witnesses and notices are preserved. See LICENSE, NOTICE and notices/.

Run python -B bundle.py in an extracted source root to recreate the deterministic archive. source_manifest.json lists individual SHA-256 digests. Zip bytes depend on the Python/zlib implementation. The expected circuit digest in expected.json is a verification target and is never read by the arithmetic generator. Keep the source package separate from the decoder output and proof receipts.
