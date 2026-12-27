# Santa 2026 · Arithmetic program search

**165,552 operations on 1,000 scored puzzles.** The supplied verifier replayed all 26,902 targets under initial-and-write coverage, with a lower bound of 26,898. The output improved 900 puzzles, tied 100 and regressed none against the supplied 184,315-operation checkpoint, saving **18,763 operations (10.18%)**. It missed 130,000 by 35,552, 123,790 by 41,762 and 118,811 by 46,741.

| Artifact | SHA-256 |
|---|---|
| `submission_alien_neural_hij.csv` | `a10f7ff5ad021308c7a1cd37cfd2f236aa097058247047e59816abff8f76923d` |
| Scored input | `b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428` |
| Read-only checkpoint | `7e3b8e15b052453b1af0de8a346bd96cf8bbbdd73a54a494424694a2aac7afda` |

## Final breakdown

| Proxy group | Rows | Targets | Lower bound | Checkpoint | Final | Saved |
|---|---:|---:|---:|---:|---:|---:|
| dag_wide20+ | 497 | 14,938 | 14,938 | 94,658 | 83,757 | 10,901 |
| dag_mid10-19 | 174 | 4,493 | 4,493 | 24,349 | 21,577 | 2,772 |
| dag_narrow | 71 | 617 | 617 | 2,335 | 2,286 | 49 |
| indep_60b | 130 | 3,900 | 3,900 | 40,671 | 37,759 | 2,912 |
| indep_50b | 89 | 2,544 | 2,544 | 20,069 | 18,055 | 2,014 |
| indep_40b | 39 | 410 | 406 | 2,233 | 2,118 | 115 |
| **Total** | **1,000** | **26,902** | **26,898** | **184,315** | **165,552** | **18,763** |

The scored input has no family column. The six groups are proxies inferred using the checkpoint solver's rule. For limits above 512, a maximum start of at least 50 and a target bit-length span of at most eight select the independent branch. Limit bit length above 50 maps to 60b, above 40 to 50b, and the rest to 40b. Other puzzles use the target bit-length span cutoffs 20 and 10. To reproduce the six requested row counts, the 40b group also includes the 16 tiny puzzles with a limit of 512 or less. They contributed 57 operations both before and after. The labels do not establish how the puzzles were generated.

## Verified optimization trail

| Stage | Operations |
|---|---:|
| Supplied checkpoint | 184,315 |
| Short expression repair, then internal-node repair | 178,490 → 177,204 |
| First model sweep | 173,576 |
| Second fit and two sweeps | 170,616 |
| Full one-step bank and sorted joins | 169,019 |
| Per-puzzle merge of the study arms | 168,821 |
| Log scoring with adaptive memory disabled, then cleanup | 167,400 → 166,813 |
| Merge of the follow-up arms | 166,809 |
| Arithmetic probe with log ranking, then cleanup | 166,147 → 166,051 |
| Four adaptive sweeps with the mixed value model | 165,623 |
| Final short-tree repair | **165,552** |

All stages use the supplied checkpoint or its descendants. No other competitors' submissions were imported. The last adaptive run attempted 55,661 searches with 878 accepted jumps and 343 accepted hub repairs. It shortened 245 rows by 428 operations. A later simplification saved another 71. These cumulative changes include earlier stages, so individual mechanism effects are evaluated separately below.

## Feature timing

On `scored_0001`, a 64-value bank produced 5,683 one-step and 604,992 two-step values. Eleven passes over 20,000 residuals per pass gave a median of **429.20 ns uncached** and **16.32 ns for an explicitly prewarmed 256-key working set**. The first uncached measurement in a separate run was 2,366.65 ns. The sub-80 ns target was missed for arbitrary residuals. In the full arm of the paired study, 101,309 of 1,037,570 feature requests hit the cache (9.76%). The benchmark times feature extraction without the preceding collision-table lookup or model dot product. The warm timing is a cache-hit measurement only.

## Paired study

Training excluded every fifth scored row by zero-based index. Each arm started from the same 200 programs in `warm.csv`, totaling 33,578 operations. The 800 untouched programs in each study CSV match the common checkpoint byte-for-byte at instruction level. Each complete CSV was replayed by the supplied verifier. The study fixed seed 591, bank cap 52, four sweeps, width four, scan stride six and a budget of 16 individual goals per sweep. Multi-source runs can also attempt joint repairs. Work limits were matched by configuration, so wall time and attempted patches can differ.

| One change from the full engine | Control ops | Full engine ops | Saved by full | Full wins / ties / losses |
|---|---:|---:|---:|---:|
| Use `0.154 log2(r)` for value ranking | 32,173 | 32,252 | −79 | 43 / 88 / 69 |
| Disable adaptive memory and jumps | 32,222 | 32,252 | −30 | 39 / 124 / 37 |
| Use single-source repairs and direct allocation | 32,489 | 32,252 | +237 | 80 / 92 / 28 |

**Only the joint multi-source and allocator intervention improved the aggregate in this study.** It also changes the number of anchor attempts, so its effect cannot be assigned solely to Belády eviction. The trained value estimator and adaptive memory both lost to their controls. The data do not establish learned-value superiority. The primary comparison holds the other settings fixed and uses the same multiplier for initial beam pruning in both value arms.

An exploratory follow-up reused those 200 rows with a different seed (9751), two rounds, bank cap 54, width four, scan stride six, 18 goals and memory disabled. Plain log scoring used 32,425 ops. Adding a one-step arithmetic probe reduced that to 32,376. The same probe with a 20% learned contribution used 32,385. This motivated the log-plus-probe refinement. These are exploratory numbers on the same fixtures.

## Reproduction

Run PowerShell 7 from this folder on the supplied Windows machine. The Rust project is standalone, uses only the standard library, and builds offline with the installed stable MSVC toolchain. The parent Cargo configuration selects the native CPU. The scripts keep build outputs, Cargo home and temporary files here.

```powershell
.\reproduce.ps1
```

A fresh run rebuilds the intermediate files here. `-Resume` reuses existing stage outputs and is intended for an unchanged input, source and configuration. Use `train.ps1` for both fits and the initial optimization stages, `study.ps1` for the four paired arms, `followup.ps1` for the extra probe comparison and `certify.ps1` to regenerate the scores and receipts from the CSVs. The solver caps its worker pool at six. Calls to the verifier are read-only.

```powershell
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target'
$env:CARGO_HOME = Join-Path $PWD '.cargo'
$env:TEMP = Join-Path $PWD 'tmp'
$env:TMP = $env:TEMP
cargo test --release --locked --offline -- --test-threads=1
& ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission .\submission_alien_neural_hij.csv
```

## Implementation and limits

- **Program lifting and repair.** `src/data.rs` checks register reads and writes, positive subtraction, bounded multiplication, exact division and coverage at the start and after each write. `src/dag.rs` merges repeated integer values, prunes dead code and marks descendants and exclusive ancestors that cannot be used in a repair. `src/repair.rs` enumerates short replacement trees. The local CSV reader targets the supplied file formats. The independent verifier is authoritative.
- **Learned values.** `src/learn.rs` fits a 21-coordinate ridge spline by normal equations. It uses bit length, hinge terms, popcount, NAF weight, trailing zeros, the remaining factor after stripping 2, 3, 5, 7 and 11, distances to powers and the sorted arithmetic dictionaries, modular proximity, bank size and cross-target support. Modulus one is excluded to avoid an identically zero feature. Labels count distinct observed ancestors outside the bank, tightened by short dictionary witnesses and parent costs. These are observed costs with a cap of 16, without a shortest-program guarantee. Practice examples come from 200 independently verified window programs with a 0.12 weight factor. The other 800 puzzles come from the scored working set. Model one fit 190,127 node examples from practice and the initial repairs. Model two fit 182,930 from practice and the first learned sweep, including 52,610 discounted Bellman updates. `model1.txt` and `model2.txt` store the coefficients and fit counts.
- **Backward search.** `src/dict.rs` retains one compact witness per distinct reachable value at distance zero, one or two for each selected bank. The second layer includes a one-step result reused as both operands. Its size depends on the bank, bounds and duplicates. A separate one-step index spans the available SSA values. `src/beam.rs` tries signed offsets, factors, exact divisions, nearest products, modular joins and Euclidean rational reductions of the form `d*T = a*q ± c`. It checks both intermediate limits. Pruning, finite width and a single dictionary witness can discard valid alternatives.
- **Joint search.** `src/hyper.rs` expands target and helper sources into a shared reverse table, including differences, quotients, one-operation bridges and continued-fraction hubs. Support bonuses grow quadratically up to five goals. A joint patch pays for a common anchor once. The wider pass excludes self-dependent collisions before ranking. Individual deep beam continuations are evaluated separately against this common context.
- **Scheduling.** The allocator tries original order and four Sethi–Ullman-style dependency traversals. Targets are pinned until their final read. Coverage survives overwriting. Under pressure it compares a furthest-next-use policy with a policy that counts distinct missing ancestors for each possible rematerialization. Needed starts are protected because there is no reload instruction. Belády applies to uniform-cost fixed traces. The weighted policy and order search are heuristics, with no global optimality guarantee for arithmetic DAGs. A patch that cannot fit under the register or cost cap is discarded.
- **Adaptive search.** `src/lns.rs` tracks Zobrist fingerprints, helper frequencies and previously tried roots per puzzle. Single and grouped cuts remove up to five goal cones. The adaptive variant attempts jumps after two stagnant sweeps or every third sweep, allowing up to two extra instructions internally while keeping the published best monotone. All changes to the final programs are replayed. The study metrics distinguish proposed anchors, accepted hub repairs and actual jumps.

## Evidence

`results_alien_neural_hij.json` includes the input digest, verifier digest, stage scores, search counters, per-group comparisons and timing. `per_puzzle.csv` gives all 1,000 row lengths. Blank study columns identify rows outside the test split. `verify_submission.log` and `submission_alien_neural_hij.sha256` contain the verification receipt and digest. No external leaderboard submission was made.
