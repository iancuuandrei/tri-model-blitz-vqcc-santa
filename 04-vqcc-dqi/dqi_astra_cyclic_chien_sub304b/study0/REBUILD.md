# Rebuild and validation

The generator contains the specialized V2 source, its pinned v12 source archive, the modified phase and terminal code, mathematical certificates, the local lowering tools and their attributions. There is no input circuit. The dependencies are native Windows Python 3.13 with NumPy and python-sat, PowerShell 7, and WSL2 with user systemd, a C++17 compiler and Python 3.13 with NumPy and kickmix-engine 0.6.0. The official Google data directory must supply the original Linux Kickmix extension and the DQI verifier. Those files are external verification dependencies, checked by SHA-256. The included generator uses the Kickmix builder for emission.

Extract the archive into a short empty directory on a drive mounted in WSL. Run the following in PowerShell, replacing the three paths with local installations. CPU indices must be distinct and available in WSL.

```powershell
.\rebuild.ps1 -Python D:\env\Scripts\python.exe -Official D:\vqcc\data\official -WslPython /mnt/d/vqcc/.venv/bin/python -CPUs '0,1' -Verify
```

Omit `-Verify` to do the full source rebuild, phase microtests and SHA-256 comparison only. The output path is recorded in `stack/lowering.json`. All intermediate gates, jet macros and compiler edits are generated in this working tree. A build may use several gigabytes on disk. For WSL use an ordinary filesystem at /var/tmp with at least 16 GiB free and support for unnamed temporary files.

The independent CaDiCaL and flip-graph search in `sat_prove_polarized_gf16_r5.py` reproduces the ranks and checks its own witnesses. Its representatives can differ from the emitter's. `coefficient_replay.py` independently recovers the exact coefficients for the oriented GF(16) planes, the GF(4) outer-product input forms, the rank-62 paired product and the GF(64) Boolean layout. It uses the inherited choices of input forms, gates and coordinate conventions. This is a fixed-basis reconstruction, not a claim to have recreated every upstream optimization search. Historical search sources for the paired product are in the embedded return-payments run directory. The GF(64) layout is credited in NOTICE.

The scripts invoke the unchanged verifier's Python entry point with the benchmark instance, 102,400 shots per draw, default batch size and confidence settings, and max_workers=2. The wrapper and Rust engine use --threads 2. Validation runs serially. The first three salts are shared across implementations to permit an exact cross-check. The two extra engine salts extend the sample. Receipts include the circuit hash and salt, errors, score, elapsed time, worker count and dependency digests. Completed receipts are immutable, and a repeated validation resumes missing draws.

`scope.sh` uses a Linux cgroup with memory.max of 3,520 MiB, a 2,624 MiB high watermark and no swap for the scoped process. The official Kickmix reaction-depth calculation materializes an expanding C++ operation array. Its working set can exceed this RAM budget. `paged_new.cpp` supplies ordinary replacement C++ new and delete for this process, using unnamed file-backed mappings for requests of 512 MiB or more. It does not inspect application data. The helper is built locally and loaded only by the official validation process. It changes no verifier or Kickmix file, input, seed, scoring function, gate, shot count or simulator result. The engine is run in a separate Python process with its normal allocator. Logs record the cgroup high-water mark, memory events and large allocations. The Windows driver streams the binary into a private WSL temporary directory and compares its hash before use.

`audit_calls.py` reconciles source paths with the binary. The optional `account.py compile` diagnostic emits a time-ordered classical dependency projection of conditional charges. Only verification of the full circuit counts as a correctness result. No script submits to Kaggle.

## Windows-only emission cross-check

For the optional independent build, use a Windows Kickmix module compiled from Qualtran revision f559b12af459e7e97e6c6c382434431c03b903c9 with MSVC 2022 and pybind11 2.13.6 for Python 3.13. The command below uses the directory that contains the compiled module. This module is used only for the independent rebuild and fixed-weight functional test. Official verification uses the supplied Google Linux binary.

```powershell
.\build_native.ps1 -Python D:\env\Scripts\python.exe -Km D:\km -Data D:\vqcc\data\official
```

The Windows adapter serializes relative ZIP-member paths with forward slashes so that the original source manifests can be checked on Windows. The import of the Unix resource module in the unused timing diagnostic is local to that function. No manifest checks are disabled.

To run the optional guard accounting, work inside the extraction after the draws finish. Use the same native Python environment as for the build.

```powershell
rustc.exe --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o tmp\guard_replay.exe guard_replay.rs
python -B account.py compile stack/local/merged.kmb receipts/counts
python -B project_guards.py
python -B tally.py
```

The first projection has no scan charge. The report attributes the verified shot-operation residual to the scan only after confirming its 10-to-1 CCX/CCZ pattern and zero CSWAP contribution. Neither diagnostic alters the circuit or supplies a correctness result.
