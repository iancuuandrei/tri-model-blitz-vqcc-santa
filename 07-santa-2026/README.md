# Elf Calculator

Native Windows Rust solver for [Kaggle Santa 2026](https://www.kaggle.com/competitions/santa-2026/overview/evaluation). The checked-in benchmark uses invented puzzles. Keep synthetic, practice and scored results separate.

## Solve the official set

Use PowerShell from `D:\tri-model-blitz\03-santa-2026-elf-calc` with native stable Rust 1.90+ and the MSVC linker installed. Drop the scored file at `data\puzzles.csv` and run

```powershell
.\scripts\run_kaggle_official.ps1 -TimeBudget 600
```

For `data\practice_puzzles.csv`, run

```powershell
.\scripts\run_kaggle_official.ps1 -Practice -TimeBudget 120
```

To download first, enter the competition, accept its rules and configure the Kaggle CLI. Then run

```powershell
.\scripts\run_kaggle_official.ps1 -Download -TimeBudget 600
```

The optional download uses `kaggle competitions download -c santa-2026 -p <staging-directory>` under the project target directory and copies only missing data files. The script checks the exact 1,000 scored or 200 practice IDs, builds the locked release, runs 16 Rayon workers by default, then independently verifies the CSV against the registry. It leaves local files in `results\official\scored\` or `results\official\practice\`. Only the scored `submission.csv` is intended for Kaggle. There is no upload step. Use `-Threads`, `-DataDirectory` and `-ResultsDirectory` to override defaults.

Running the same command again resumes the registry. To merge programs from other teams or models, provide full two-column submissions for the same input IDs. For example, with both local files available, use

```powershell
.\scripts\run_kaggle_official.ps1 -TimeBudget 900 -ImportCsv @('opus=competitors\opus.csv','neon=competitors\neon.csv')
```

The runner validates each imported file in full before updating the registry. Each per-puzzle winner can then be shortened further by LNS. Avoid concurrent writers to a shared output. The registry uses an exclusive OS lock, and the empty lock file can remain after exit.

## Reproduce the synthetic run

These commands use a separate results directory to preserve the measured files. Choose a fresh directory for each cold comparison. The clock stops at candidate boundaries, so a timed run can vary across machines and loads.

```powershell
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'target'
$env:TEMP = Join-Path $env:CARGO_TARGET_DIR 'tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
cargo build --release --workspace --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
$exe = '.\target\release\elf-calc.exe'
$csv = 'data\synthetic_practice_200.csv'
$run = 'results\repeat-' + [guid]::NewGuid().ToString('N')
& $exe checksum
& $exe generate-bench
& $exe solve --input $csv --output "$run\baseline.csv" --registry "$run\baseline-db.json" --time-budget 0 --threads 16
& $exe verify --input $csv --submission "$run\baseline.csv"
& $exe solve --input $csv --output "$run\submission.csv" --registry "$run\db.json" --time-budget 60 --threads 16
& $exe verify --input $csv --submission "$run\submission.csv" --registry "$run\db.json"
& $exe checksum "$run\submission.csv"
```

The `checksum` subcommand hashes its own executable if no path is supplied. Add `--expect <hex>` for a failing exit status on mismatch. The release profile uses fat LTO, a single codegen unit and `target-cpu=native`. Rebuild before moving to a CPU with different features.

## Rules and trust boundary

The [competition data description on Kaggle](https://www.kaggle.com/code/kindasomethin/santa-2026-exact-portfolio-frontier-124906/input?scriptVersionId=380429922) confirms that starting values cover targets immediately. The referee records initial values, then the one destination changed at each instruction. This is equivalent to checking all registers after every step. Coverage survives overwrites. Add `--writes-only` to **both** solve and verify for an experimental explicit-write rule, using a distinct registry.

- The referee accepts the exact five-column puzzle header, plus the official practice variant with `family,design_tier,lower_bound` appended. It checks bounds, sorted distinct targets, initial registers, unique IDs and practice lower bounds. The CLI works with arbitrary input ID sets. The official wrapper additionally checks their names and counts.
- The strict submission format is UTF-8 CSV with `id,program` in that order. Every input ID must appear exactly once. The reader checks CSV quoting, raw decoded field length, JSON tuples, initialized operands, exact division, positive subtraction, all destination values and target coverage. It counts and checks trailing instructions too. Multiplication and addition use u128 intermediates. Each cell has a 131,072-byte ceiling before JSON parsing and a 4,096-instruction ceiling.
- The referee has no search dependency. A failed verification has a nonzero exit code. The writer validates all programs, re-reads serialized bytes, publishes via a same-directory rename, then checks the on-disk SHA-256. Plain `verify` does no writes and needs only the supplied CSV pair. A matching `.report.json` sidecar adds advisory solver attribution. With `--registry`, the CLI also replays each saved winner and checks exact program equality. Scored input has no official family column and is reported as unlabelled.
- Registry version, exact input SHA-256 and coverage mode must match on resume. Each entry stores its program, best length, solver and strictly decreasing history of solver, length and round. Equal lengths retain the incumbent. Only verified improvements are admitted. Checkpoints follow initialization, the first pass, approximately two-second intervals at round boundaries and completion. Interruptions can lose the current unsaved round. Use a new path when replacing the input or changing coverage.
- The time budget applies to improvement search. Input parsing, initialization, imports, final serialization and verification are additional. A zero budget with a new registry gives the binary baseline unless it exceeds the cap. The runner then tries a shared chain or an imported solution. If any ID remains unresolved it stops before publishing a submission.

## Search engines

| Engine | Method |
|---|---|
| `constructive_binary` | Bootstrap 1 with exact self-division when needed. Stream monotone binary prefixes in two registers. If this exceeds the cap, retry with five-bit windows, a table through 32 and one accumulator. |
| `multi_target_chain` | Mine repeated differences and GCDs, share mixed-radix and signed-digit helpers, exploit squares and small rational affine relations, then close reachable targets. Vary target order and helper libraries across rounds. |
| `bidir_beam` | Intersect bounded forward chains with inverse arithmetic frontiers, including squares and doubles. Two parallel restarts use the existing pool. Larger instances can reuse a matched prefix in radix construction. Beam pruning gives no global optimality certificate. |
| `lns_peephole` | Lift register writes into SSA, merge equal values, remove dead nodes, destroy a region and reconnect its live outputs with short meet-in-the-middle repairs. An annealing walk can cross plateaus while its published best stays monotone. |

The DAG scheduler tries two dependency traversals and creation order. It frees last-use operands after reads and allocates from a 48-bit free mask. If no attempted ordering fits, the candidate is unavailable and the existing solution remains intact.

The two-register construction costs at most one bootstrap plus 118 instructions per missing target up to 10^18. The five-bit fallback costs at most 32 setup instructions plus 22 per target, which fits any 184 missing targets. Arbitrarily large target sets cannot have an unconditional guarantee. For example, 4,097 initially missing targets require at least 4,097 writes.

## Measured synthetic result

On a Ryzen 9 9955HX with 16 Rayon workers, Rust 1.94.1 MSVC, two fresh registries, no imports, and seed 20261225, the score fell **197,022 → 13,906**. All 200 rows improved, saving 183,116 instructions (92.94%). The baseline took 0.160 s. The optimized run took 60.095 s including 60.034 s of search. These are local wall times with no CPU affinity pinning. This is a synthetic measurement only.

| Synthetic family | Puzzles | Binary | Optimized |
|---|---:|---:|---:|
| Large independent integers | 34 | 30,147 | 5,281 |
| Sorted sequences | 34 | 38,343 | 1,707 |
| Semiprimes and smooth numbers | 33 | 23,502 | 2,103 |
| Powers and geometric sequences | 33 | 25,004 | 720 |
| Tight value limits | 33 | 10,821 | 1,740 |
| Shared large sets | 33 | 69,205 | 2,355 |

Final strict improvements came from LNS on 148 rows, multi-target chains on 37 and bidirectional search on 15. Binary retained zero rows. The optimized run checked 46,538 proposals, with zero rejections and 10 attempts that produced no candidate. Attribution identifies the last improving stage, so LNS often builds on another search engine.

See [paired scores](results/paired_scores.csv), [build](results/build.log), [tests](results/tests.log), [search trace](results/solve.log), [verification](results/verify.log), [registry cross-check](results/cross-check.log) and [independent replay](results/independent-replay.log). The PowerShell drop-in path was tested with mock full-size ID sets. No authenticated download or official leaderboard score was tested.

## Wave 2

- **Opus 5.6** can compete on independent large values by selecting a shared radix and residue dictionary with a register-pressure-aware cost model. Measure helper cost and net savings across all targets.
- **Neon** can compete on short chains by adding an exact iterative-deepening search with a canonical register-state key and remaining-target lower bounds. Use tiny cases to certify optima and larger cases to supply short LNS repairs.

For a fair comparison, use the same CSV digest, fresh independent registries and equal worker and time budgets. Verify each file separately before importing it. Report both standalone scores and the marginal improvement after merging.
