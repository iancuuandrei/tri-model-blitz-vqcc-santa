# Santa 2026 solver, Astra B

The canonical scored file is `submission_official_astra_b.csv`. The practice file is `submission_practice_astra_b.csv`. Both have a companion `.scores.csv` with the instruction count, count of missing targets at entry, measured peak register use, final winning method, and an optimality flag. The method records the final pass only. A row labeled seed may have been produced in an earlier run of this solver.

## Verify the delivered files

Run these commands from this directory in PowerShell.

```powershell
.\replay.ps1 -CheckOnly
```

This invokes the supplied referee separately on both files. The independent Python replay checks exact arithmetic, initialized register reads, the value and register limits, initial and explicit target coverage, official order against the sample, and per-puzzle regressions against the frozen warm start. It writes the score, operation counts, family breakdown, and SHA-256 digests to `results.json`.

## Rebuild and replay

```powershell
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target'
$env:RUSTFLAGS = '-C target-cpu=native'
cargo test --offline
cargo build --offline --release
.\replay.ps1 -Rebuild
```

The solver uses Rust's standard library and 16 worker threads. Release builds use fat LTO and a single code generation unit. The native executable is built for this host. Rebuild on another CPU. The snapshots in `v1-src`, `v2-src`, and `v3-src` preserve earlier search behavior. The current source is in `src`. The replay script writes new files into a timestamped subdirectory. Omit `-Rebuild` to run the included executables. The complete sequence starts from the supplied fused file copied to `seed.csv` for the scored set. Practice starts from scratch. No scored family labels are inferred for reporting.

For a separate improvement run from the final file, use a distinct output name.

```powershell
.\astra-official-b.exe --input ..\..\data\official\puzzles.csv --warm submission_official_astra_b.csv --out candidate.csv --threads 16 --rounds 0 --opt 2 --width 10 --seed 51517 --cap 44
..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission candidate.csv
```

## Search and evidence limits

- Tiny instances use canonical value sets with forward and reverse BFS frontiers. An independent IDA* charges for auxiliary values above the missing-target lower bound. Eagerly collecting reachable goals is safe while all relevant values fit. Both algorithms must agree. On larger small instances the IDA* probe is limited to one extra operation.
- The general solver builds a shared basis and searches backward over exact divisors, signed remainders, constant shifts, square and product expressions, and affine combinations. It caches the one-operation closure and a bounded two-operation closure. A balanced-radix pass ranks bases over the whole target set, reuses numeric prefixes and chooses helpers by marginal coverage.
- The factor pass estimates shared factors of perturbed products from nearby squares and triples, ranks them by integer remainders, and tests both orders. All candidate instructions and final target matches use integer arithmetic.
- The optimizer cuts private dependency cones, mines a second program for replacement subgraphs, reuses surviving values, and solves minimum hitting sets over up to 44 optional parents when each retained equation can use one optional operand. The hitting set is exact for this restricted neighborhood. The entire large-puzzle search is heuristic.
- The compiler eliminates dead and duplicate expressions, tries several topological orderings, and reuses registers on their final read. Linear scan is optimal for the fixed order. The schedule search supplies no global proof of minimum register count.
- The comparison scores in the report are the supplied reference figures. The CSV files were verified locally. No upload was performed.
