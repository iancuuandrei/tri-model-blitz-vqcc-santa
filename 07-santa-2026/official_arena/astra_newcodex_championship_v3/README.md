# Championship v3

**149,623 operations across 1,000 scored puzzles.** The supplied verifier accepted [the submission](submission_championship_v3.csv) with initial-and-write coverage. An independent Python replay found zero invalid rows. The score covers 26,902 targets in 48 registers per puzzle, including four targets present at entry. The missing-target lower bound is 26,898.

The original 153,964-operation checkpoint improved by **4,341 operations (2.82%)**. Of 1,000 rows, 745 improved, 255 tied and 0 regressed. The combined per-row minimum across the warm start and every frozen donor is 151,806. Search saved **2,183 further operations on 527 rows** against that stronger baseline.

The requested 20,000-operation reduction and all score targets remain unmet. Reaching a score strictly below 132,000 would take 17,624 further savings. The gaps to 130,000, 123,790 and 118,811 are 19,623, 25,833 and 30,812. These are local results. No submission was uploaded.

[Verifier output](verify_championship_v3.log) · [Machine-readable results and hashes](results_championship_v3.json) · [All 1,000 row comparisons](per_puzzle.csv) · [Test output](tests.log)

## Profile and scheduling

The scored data has no family column. [The profiler](ledger.py) reuses the read-only structure and inference functions in the neighboring Astra A project. On labeled practice inputs the rules and neighbor vote, excluding each row itself from neighbor selection, agree on 193 of 200 labels. All seven mismatches involve Shared and Multiplicative. The rules were developed using practice data, so this check does not measure held-out accuracy. Labels below are estimates.

| Inferred family | Rows | Targets | Warm | Final | Saved | Final per target |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 242 | 6,809 | 52,878 | 51,984 | 894 | 7.635 |
| Mixed | 251 | 6,621 | 43,433 | 42,416 | 1,017 | 6.406 |
| Multiplicative | 214 | 5,953 | 22,699 | 22,464 | 235 | 3.774 |
| Shared | 277 | 7,474 | 34,897 | 32,702 | 2,195 | 4.375 |
| Tiny | 16 | 45 | 57 | 57 | 0 | 1.267 |
| **Total** | **1,000** | **26,902** | **153,964** | **149,623** | **4,341** | **5.562** |

[Warm row profile](profile.csv) · [Warm groups](profile_groups.csv) · [Final groups](final_groups.csv) · [Exact write-width histogram](operation_widths.csv) · [Queue](queue.txt)

The group band is the largest target bit length rounded up to a multiple of ten. The histogram separately counts each write at its actual result width, split by ID, inferred family, operator and first target hit versus helper. The 153,964 warm writes comprise 52,105 additions, 41,186 subtractions, 56,699 multiplications and 3,974 exact divisions. There were 26,898 first missing-target hits and 127,066 other writes.

The queue uses descending positive excess over 4.4 operations per target, computed as five times the warm count less 22 times the target count. All six-thread optimization passes search only the 661 rows with positive excess. Independent and Mixed account for about 92% of positive excess. Profiling, fitting, donor comparison and verification include all 1,000 puzzles. Each search TSV records per-row wall time, so overlapping worker times are not CPU measurements. Donor merges can improve rows outside the queue.

## Optimization trace

Every checkpoint is a complete CSV. Each saving below is incremental against the preceding incumbent. The measurements combine multiple changes and do not estimate an isolated causal effect for any one heuristic.

| Checkpoint | Operations | Saved | Rows improved |
|---|---:|---:|---:|
| Original warm start | 153,964 | 0 | 0 |
| [donor_min](donor_min.csv) | 153,534 | 430 | 188 |
| [initial](initial.csv) | 153,422 | 112 | 81 |
| [pilot](pilot.csv) | 152,856 | 566 | 280 |
| [round1](round1.csv) | 152,578 | 278 | 170 |
| [refreshed](refreshed.csv) | 151,468 | 1,110 | 370 |
| [extracted](extracted.csv) | 151,345 | 123 | 79 |
| [round2](round2.csv) | 151,160 | 185 | 137 |
| [wide](wide.csv) | 150,874 | 286 | 202 |
| [deep](deep.csv) | 150,839 | 35 | 31 |
| [annealed](annealed.csv) | 150,719 | 120 | 91 |
| [bridge](bridge.csv) | 150,646 | 73 | 57 |
| [refreshed2](refreshed2.csv) | 150,643 | 3 | 2 |
| [swap](swap.csv) | 150,410 | 233 | 166 |
| [refine](refine.csv) | 150,394 | 16 | 14 |
| [swap2](swap2.csv) | 150,231 | 163 | 121 |
| [bridge2](bridge2.csv) | 150,213 | 18 | 17 |
| [deep2](deep2.csv) | 150,185 | 28 | 27 |
| [archived](archived.csv) | 150,185 | 0 | 0 |
| [cross](cross.csv) | 150,177 | 8 | 7 |
| [triples](triples.csv) | 150,003 | 174 | 113 |
| [wider](wider.csv) | 149,861 | 142 | 119 |
| [polish](polish.csv) | 149,702 | 159 | 110 |
| [restart](restart.csv) | 149,630 | 72 | 54 |
| [exchange](exchange.csv) | 149,623 | 7 | 7 |
| [finish](finish.csv) | 149,623 | 0 | 0 |

The MITM donor was being updated by another solver. The live file verified at 153,534 when first frozen. Later verified copies scored 151,886 and 151,806. A separate 168,762-operation archive supplied more varied anchors. All snapshots are in the local donors directory. The warm file, inputs, other projects and parent verifier were read-only throughout.

## What runs

- [Data and register DAG](src/dag.rs) lift register writes into integer value classes, remove dead computations and reject cycles. Direct schedules use last-use allocation. When pressure exceeds 48 registers, the solver tries permutations of target order, then farthest-next-use and recomputation-cost-aware eviction. Belady's fixed-trace unit-cost result does not guarantee an optimal variable-cost schedule here. Every emitted program is replayed.
- [The sorted dictionary](src/dict.rs) records arithmetic witnesses for the starting bank, all one-step values and each legal second step from a first-step result and a bank value or itself. Round 1 reached a median per-row peak of 766,799 entries and a maximum of 910,992. 635 of 661 peaks were in the 500k to 1M range. Smaller banks and duplicate values can yield fewer distinct entries. The full DAG one-step index supplements this bank.
- [The reverse beam](src/beam.rs) probes products, signed remainders, shifts, squares and exact division at each level where legal. A two-dimensional Gauss reduction finds small integer pairs for d*T minus a*q. The solver enforces both numerator and product limits and replays integer witnesses. Bounds, width and candidate selection make the search heuristic.
- [The ridge model](src/learn.rs) fits the number of distinct ancestors up to the supplied bank in the observed compacted DAG. Labels exclude bank values and charge shared ancestors once. They are realized costs, with no global shortest-path claim. The first fit used 100,637 examples from the original warm programs. The second used 96,696 from Round 1. Features include signed-digit weight, smooth residual, log distance to the binary-searched two-step dictionary, modular proximity, and shared target support. A log prior and an arithmetic probe temper the fitted estimate.
- [The multi-target frontier](src/hyper.rs) indexes residuals across all current goals. [The local search](src/lns.rs) jointly repairs two to six roots, explores internal cuts and uses tabu memory with bounded uphill steps. Donor intermediates carry dependency masks and explicit construction costs. Round 1 attempted 60,191 searches, accepted 594 jumps and 267 improving joint repairs. Only better complete programs leave the search.
- [Arithmetic equivalences](src/egraph.rs) include all legal binary productions within a finite set of values, common-factor and exact-division rewrites, and cross-donor proofs. Bit-parallel closure exactly tests individual helper omissions in that set. Subset extraction uses branch-and-bound with a 128-probe cap per call. [Bridge search](src/bridge.rs) introduces new reversible equations. [The local walk](src/walk.rs) crosses equal-cost rewrites to release shared dependencies. None of these bounded passes proves global minimum size.
- [The integer-cost radix beam](src/radix.rs) scans one-step multipliers across the entire surviving DAG at the root and buckets descendants by spent operations. Its direct-mapped small-result cache can lose entries on collisions. It compares full keys before use. [Short repairs](src/repair.rs) separately test two- and three-instruction trees.

The Rust code adapts the adjacent Astra Alien solver's data, dictionary, learner, scheduler, beam, frontier and repair modules. It adds a six-worker driver, extended division search, donor witnesses, exact realized-cost training, pressure-guided scheduling, finite-set extraction, bridge search, the packed radix pass and the adaptive short walk. These build on the approaches in Astra A, Astra B and Neon. The final crate has no third-party dependencies.

## Verify or continue

Use PowerShell from this directory. The environment script puts Cargo output, package home and temporary files here. Python requires only the standard library. The project expects the supplied directory layout two levels above this folder.

~~~powershell
. .\environment.ps1
& $ver verify --input $p --submission .\submission_championship_v3.csv
python -B certify.py
cargo test --release --locked --offline -- --test-threads=1
cargo build --release --locked --offline
~~~

[Certification](certify.py) verifies the donor snapshots, checks monotonicity at each stage, independently replays the final CSV and invokes the supplied referee before and after publication. It refuses to overwrite a better row. [The exact recipe](replay.py) stores each revision, seed, width and pass setting. Historical Windows binaries are specific to this CPU and are retained for byte-level replay. A full rebuild with the latest code uses the latest algorithms for earlier stages as well, so scores can change. Choose a fresh prefix for every replay.

~~~powershell
. .\environment.ps1
python -B ledger.py
python -B replay.py --prefix exact
python -B replay.py --prefix current --current
~~~

To resume directly from the delivered best, use an unused output name. The driver validates every row of the input, compares the frozen originals, and checkpoints complete CSVs as it improves them. It keeps the published answer intact.

~~~powershell
. .\environment.ps1
& $exe --mode triples --threads 6 --start submission_championship_v3.csv --name continuation --seed 8440093 --width 8 --rounds 20
& $ver verify --input $p --submission .\continuation.csv
~~~

Final checkpoint **finish**. Submission SHA-256 `1a581b8ace8c5917298aa6445465508cd995a6a64f0803246045c321d17dbf41`.
