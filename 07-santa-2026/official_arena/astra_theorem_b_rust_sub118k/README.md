# Santa 2026 Elf Calculator · Theorem B

**145,560 operations on 1,000 scored puzzles.** The supplied verifier returned exit code 0 with initial-and-write coverage. An independent Python VM checked all 26,902 targets and every instruction. The original 151,889 operations fell by 6,329 (4.17%). Across all rows, 821 improved, 179 tied, and none regressed.

The first per-puzzle minimum across the requested warm start and three frozen local submissions was **149,582**. Those extra inputs account for 2,307 operations saved. Search after fusion saved another **4,022**. This is a local score. Nothing was uploaded. The supplied milestones remain unmet. Scores strictly below 140,000, 130,000, 123,790 and 118,811 would require another 5,561, 15,561, 21,771 and 26,750 operations saved, respectively.

[Final CSV](submission_theorem_b_rust.csv) · [Results and hashes](results_theorem_b_rust.json) · [All 1,000 comparisons](per_puzzle.csv) · [Verifier output](verify_final.log) · [Tests](tests.log)

Submission SHA-256 is `a725a497e7d4eb4089053046c9ee1fc98a17b67013077a3a036331aa5122e30c`.

## Category audit

| Inferred category | Puzzles | Targets | Warm | Fused | Final | Saved vs warm | Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| dag_big | 255 | 7,664 | 34,668 | 33,837 | 31,148 | 3,520 | 241 |
| dag_med | 269 | 5,834 | 21,645 | 21,548 | 20,647 | 998 | 198 |
| mixed | 218 | 6,550 | 42,898 | 42,166 | 41,793 | 1,105 | 190 |
| indep | 242 | 6,809 | 52,621 | 51,974 | 51,915 | 706 | 192 |
| tiny | 16 | 45 | 57 | 57 | 57 | 0 | 0 |
| Total | 1,000 | 26,902 | 151,889 | 149,582 | 145,560 | 6,329 | 821 |

The scored input has no official family labels. The category function follows the supplied scanner. Tiny has at most five targets with maximum width at most ten bits. Independent has a largest starting value above 40 and all targets at least one tenth of the maximum. Mixed has at least 20 targets and a modal decimal length of at least 11 shared by at least 12 targets. Remaining rows split at a maximum target width of 45 bits. The counts and warm totals reproduce all five groups in the supplied report.

## Replay

Run PowerShell 7 from this folder on the supplied checkout with native Rust 1.94.1, the cached Cargo dependencies, the MSVC linker and Python 3. The parent Cargo configuration uses the native CPU. The crate is a separate workspace. The script sets the requested D-drive Cargo target, keeps temporary files here and runs 12 Rayon workers. No other solver directory is needed at runtime besides the original warm CSV. Frozen additional inputs are in this directory.

~~~powershell
Set-Location -LiteralPath 'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\astra_theorem_b_rust_sub118k'
$env:CARGO_TARGET_DIR = 'D:\tri-model-blitz\03-santa-2026-elf-calc\target_thm_b'
$env:TMP = $env:TEMP = (Get-Location).Path
& ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission .\submission_theorem_b_rust.csv
.\reproduce.ps1 -VerifyOnly
~~~

For a full deterministic rebuild and search, run the following command. It regenerates intermediate CSVs and TSVs under their original names. The publisher checks for per-row regressions before replacing the final CSV. The exact ordered seed, width, filter and round settings are in [reproduce.ps1](reproduce.ps1). Timings vary with machine load.

~~~powershell
.\reproduce.ps1
~~~

The supplied binary accepts `--input`. Its help rejects `--puzzles`. Both [certify.py](certify.py) and the PowerShell runner use the supported command. Each checkpoint is a complete submission. The audit checks the original puzzle, warm and verifier hashes, checks all donor CSVs and checkpoints with the unmodified executable, reconciles each stage ledger, and separately replays the final CSV with Python integer arithmetic. The independent replay measured a maximum of 318 instructions, highest register index 47 and largest decoded program field of 4,597 bytes. It checks initialized reads, positive subtraction, exact division, per-puzzle bounds, ID uniqueness and coverage including overwritten targets.

## Search trace

| Checkpoint | Rows processed | Score | Saved in stage | Rows improved |
|---|---:|---:|---:|---:|
| fused | 1,000 | 149,582 | 2,307 | 555 |
| warm_lns | 1,000 | 149,381 | 201 | 130 |
| structured | 524 | 147,706 | 1,675 | 163 |
| living | 460 | 147,578 | 128 | 28 |
| hybrid | 742 | 147,046 | 532 | 184 |
| boundary | 1,000 | 146,679 | 367 | 215 |
| repair | 1,000 | 146,498 | 181 | 82 |
| polish | 1,000 | 146,344 | 154 | 122 |
| recut | 742 | 146,170 | 174 | 100 |
| reorder | 1,000 | 145,966 | 204 | 139 |
| recross | 1,000 | 145,855 | 111 | 94 |
| ancestors | 1,000 | 145,793 | 62 | 49 |
| wider | 742 | 145,728 | 65 | 31 |
| renewed | 1,000 | 145,659 | 69 | 41 |
| finish | 1,000 | 145,560 | 99 | 77 |

Each saving is incremental against the previous complete submission. The numbers combine interacting passes. They do not measure each technique in isolation.

- [Recovery](src/theorem.rs) examines continued fractions with denominator up to 300 and a strict 0.0005 test, reduces connected scales, and estimates a hub from a high-scale member. GCD and continued-fraction pairs, nearby squares and product triangles seed the basis. Two quotient sweeps expand it. Cross-product seeds allow a start without a square. The solver tries square-divisor GCD scaling, deduplication, pruning, coordinate adjustments within five integers, and an alternative consolidation pass.
- [Structured construction](src/build.rs) builds shared multipliers and basis values, also tries nonsquare and prime hubs, and searches both orders of factor splits. Signed live offsets and one-instruction values compete with rounded remainders. Intermediate operations have to fit the row limit. The hybrid pass cuts several old targets and reuses values independent of the cut. The small-value pass rebuilds the constants required at a boundary set by each size threshold.
- [Living pool](src/beam.rs) and [arithmetic witnesses](src/pool.rs) keep up to 44 selected operands for the reverse cost layers. Each new bank is drawn from surviving values and new computations. A mixed solve first compacts the structured prefix. Independent construction starts at the input registers. A warm dependency slice can also supply a target. The final scheduler accounts for any rematerializations. [Factor search](src/factor.rs) uses trial division and standard bounded-integer primality and Pollard rho routines on legal signed shifts of the target and the nearest available preceding gap. It probes concrete 14–22 bit divisors for one- and two-operation recipes. There is no trailing-division beam, static two-chunk table, lattice stage or all-pairs target tree.
- The first living pass visited 218 mixed and 242 independent rows. It evaluated 1,568,437 legal shifted integers including unshifted roots and saw 1,026,983 admissible divisor witnesses. It reached 44 bank entries on 459 rows. Its complete-program savings were 125 on mixed and 3 on independent. Divisor hits are candidate counts and may repeat. These measurements do not support extrapolating the proposal's 111,308 score.
- [DAG repair](src/lns.rs) cuts single and paired cones, tries shared precursors and uses the backward beam for missing roots. [Ancestor pricing](src/paid.rs) tracks private ancestor sets through bit masks to avoid charging shared work twice. [Allocation](src/dag.rs) tries last-use schedules, several target orders, and pressure-driven reordering. On overflow the allocator tries fixed-order farthest-next-use eviction among eligible registers and a separate cost-weighted variant with recursive rematerialization. Belády's unit-cost rule does not imply a globally optimal schedule with unequal rebuild costs. The search is bounded. An inferred match alone never constitutes coverage.

## Provenance

The three verified local snapshots are Championship v3 (149,623), ACD lattice v3 (152,620) and Neon MITM v5 (151,709). The last was captured from the then-complete live Neon file. The copies are pinned by SHA-256 in the Rust driver and recorded in the JSON. The solver adapts the adjacent Championship v3 value representation, allocator, pressure regression test, short repairs, equivalence graph, bridge and tabu walk. The small-integer factor routines come from the neighboring ACD lattice v3 implementation. The recovery and perturbation logic were developed from the supplied Theorem Lab B report and Python programs. The search driver, rolling pool, shift beam, group reconstruction, additional repair neighborhoods and independent audit are included here.

## Twenty largest improvements

| ID | Category | Warm | Final | Saved |
|---|---|---:|---:|---:|
| scored_0416 | dag_big | 185 | 130 | 55 |
| scored_0214 | dag_big | 181 | 129 | 52 |
| scored_0361 | dag_big | 177 | 132 | 45 |
| scored_0995 | dag_big | 165 | 122 | 43 |
| scored_0007 | dag_big | 178 | 137 | 41 |
| scored_0304 | dag_big | 168 | 129 | 39 |
| scored_0477 | dag_big | 175 | 137 | 38 |
| scored_0274 | dag_big | 181 | 144 | 37 |
| scored_0693 | dag_big | 167 | 130 | 37 |
| scored_0715 | dag_big | 169 | 132 | 37 |
| scored_0246 | dag_big | 148 | 112 | 36 |
| scored_0599 | dag_big | 157 | 121 | 36 |
| scored_0714 | dag_big | 183 | 149 | 34 |
| scored_0869 | dag_med | 139 | 105 | 34 |
| scored_0987 | dag_big | 152 | 118 | 34 |
| scored_0499 | dag_big | 147 | 114 | 33 |
| scored_0886 | dag_big | 158 | 125 | 33 |
| scored_0185 | dag_big | 171 | 139 | 32 |
| scored_0394 | dag_big | 152 | 120 | 32 |
| scored_0925 | dag_big | 163 | 131 | 32 |
