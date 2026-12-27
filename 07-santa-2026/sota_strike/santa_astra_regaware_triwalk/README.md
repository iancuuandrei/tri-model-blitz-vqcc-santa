# Register-aware triwalk

The accepted file is `submission_reg_triwalk.csv`. The local official verifier scored **123,780** on all 1,000 puzzles. It is eight instructions shorter than the pinned 123,788 file. The 300-operation stretch goal and the sub-122,500 goal remain open.

## What changed

- All eight instruction savings come from seven programs in the separate local `yeshenyue-santa/data/best_verified.csv` snapshot. Its full score is 123,790. The second snapshot has the same puzzle SHA-256. The seven imported programs were also rescheduled and re-emitted by the new solver.
- Another 281 programs kept their original length and received better schedules. Of these, 234 use a lower peak number of registers. No program grew. The remaining 712 programs match the original instructions.
- The register-aware search alone contributed zero additional **verified** instruction reductions. Unpacked value graphs do not qualify. The score gain cannot be attributed to the pressure penalty.
- No Kaggle upload was made. Source files are read-only inputs. The official replay, all outputs, build products, and local candidate records are in this directory.

| Full official set | Original | Selected |
|---|---:|---:|
| Instructions | 123,788 | 123,780 |
| Programs reaching 48 live values | 248 | 49 |
| Pre-instruction steps with 48 live values | 3,783 | 337 |
| Instructions requiring all 48 write slots | 4,177 | 372 |
| Programs of at least 200 original instructions reaching 48 live values | 112 / 120 | 48 / 120 |

`verification.txt` contains the official receipt. `improvements.csv` lists the seven shorter rows. `allocation_audit.csv` is the complete per-row audit from replay of the selected programs. `summary.json` contains aggregate results and search counts. `alternate_seeds.csv` records the source digest and per-row changes. The independent Python replay verifies every allocation, operand, positive value, exact division, value limit, target and instruction count.

## Search

The priority score is the instruction count above the target-count lower bound, plus 0.25 times the number of steps with 48 live values and 0.08 times the steps with at least 47 live values. `profile.csv` fixes the original ranking. The first 250 contain 207 programs reaching 48 live values. A second 250-program cohort covers all 248 live-at-48 cases and the next two highest priority cases. For the 120 programs with at least 200 instructions, 112 reach 48 live values and their median duration there is 22 steps in the supplied baseline.

`reg_triwalk.cpp` uses the arithmetic hypergraph in the unmodified goodpjw2008 triwalk engine in `../../../00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/triwalk/triwalk.cpp`. Its source is distributed under Apache 2.0. See `LICENSE` and the upstream `NOTICE.md`. The slow-cooling gcg.cpp implementation and the locally archived “20 Dead Ends, Measured” write-up were reviewed for design context. The new walk, schedule search, proof checks and packaging live here.

A proposal inserts arithmetic helpers, blocks one or more old nodes, rebuilds dependencies without them, removes unreachable or unnecessary computations and scores the resulting schedule as one transaction. Inverse recipes include exact division in both orientations. Failed recursive repairs can fall back to forward closure, which provides an acyclic certificate. Retaining a candidate requires the operation to be correct and the operands to have been computed already. Rejected edits restore the original graph and order.

For cooling fraction f the energy uses the following parameters.

```text
E = instructions + (0.07 + 3.9 f^4) max(0, peak - 48)
    + (0.002 + 0.009 f) count(demand >= 48)
    + (0.008 + 0.16 f^2) sum(max(0, demand - 48))
T = 0.46 (0.055 / 0.46)^f
```

The search allows accepted peaks of 49 and 50. It attempts repair and retains the best feasible physical program when a hot trajectory cannot cool back to 48. A value's final read may share its slot with the result. A sink still needs a write slot even when never read again. For a fixed schedule the live interval calculation gives the exact register requirement. Allocation overwrites only values with no future use, corresponding to infinite next use in Belady's rule. No implicit spilling is allowed.

`cuts.hpp` minimizes the number of live producers across a directed cut with fixed prefix, suffix and optional pins. Each producer has a unit-capacity edge to a gate with unbounded edges to all users. Reverse precedence edges guarantee an executed ideal. Subset dynamic programming gives the optimal peak for small contiguous windows and a second pass resolves ties by excess demand and saturation. `ideal.hpp` adds exact topological feasibility for fixed recipes with a state budget. An exhausted budget reports unknown. These results do not prove a global optimum over recipes and orderings. The energy uses the best peak found for the candidate.

## Measurements and limitations

- `first.log` is the initial 250-puzzle campaign with 3,214,934 probes, 56,471 accepted changes, and 6,979 accepted at 49 or 50. `final.log` repeats the ranked group on the later implementation. `refined.log` covers 177 alternative rows including the seven shorter seeds. `wall.csv` and `hard.csv` record the two scheduling passes.
- `control.log` and `released.log` compare the same 250 IDs with the same seed and 0.41 process CPU seconds per puzzle, using the original orders and the first pass of repacking respectively. Of the eligible proposals, 26,137 / 31,446 and 22,341 / 25,487 were accepted. At 49 or 50 registers the accepted counts were 2,956 and 1,358. Neither arm saved an instruction. Proposal counts differ with elapsed CPU time and trace paths. These observations cannot establish a throughput gain.
- `tests.log` records 252 small feasibility comparisons and an input-wide legality and emission check. The single duplicated value is 16,003 in scored_0051. Merging its two writes gives 258 operations and seven excess register-steps. With those fixed recipes, keeping the first 49 operations fixed permits no 48-register completion. The broader cases in `exact51.log` hit the state cap. A paired substitution gives a 257-operation arithmetic graph whose tested order needs 51 registers. The control search also produced a distinct 254-operation graph for scored_0258 that exceeded the cap. Neither of those artifacts was emitted.
- `priority.log`, `broad.log`, `forks.log` and `joins.log` record exploratory multi-root searches. They predate the final fallback and expanded eviction checks. `union_report.csv` covers 113 distinct local value unions, of which 25 searches exhausted the restricted domain and 88 reached the node budget. No shorter graph resulted there. Exploratory raw files, early smoke logs and intermediate tests are retained as diagnostics. Only complete .win and .schedule blocks enter assembly.
- These are local results against the supplied data. No claim is made about a live leaderboard.

## Reproduce the verified file

From this directory on Windows, Python 3.11 or newer and the supplied native verifier suffice. The frozen winning blocks are already present.

```powershell
python -B assemble.py
python -B stats.py
& ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission .\submission_reg_triwalk.csv
```

`assemble.py` rejects a non-improving total. It validates the candidate before replacing the output, verifies the persisted file again, and checks that the original SHA-256 has not changed. To regenerate the alternative input bank and ranked P blocks on Windows, run `python -B seeds.py` and `python -B portfolio.py profile`. The former independently verifies the second archive before use.

## Run the search from WSL2

Run in this directory. The programs are single threaded. The example runs them sequentially. `build.sh` uses C++20 with -O3 and -march=native and keeps temporary files here.

```bash
export TMPDIR="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for prog in reg_triwalk selftest wall hybrid exact; do bash build.sh "$prog" || exit 1; done
./selftest <top1000.pfmt
./reg_triwalk replay 817331 0.21 250 1 800 <top320.pfmt 2>replay.log
./hybrid alternate_all.pfmt repacked_yeshenyue 28 0.32 <top1000.pfmt >refined.csv 2>refined.log
./wall wall 6 <top1000.pfmt >wall.csv
python3 -B reseed.py
./reg_triwalk released 183481 0.41 250 1 800 <released250.pfmt 2>released.log
./reg_triwalk control 183481 0.41 250 1 800 <control250.pfmt 2>control.log
./exact exact51 200000 90 <repeat.pfmt >exact51.log
```

The walk accepts an output prefix, seed, CPU seconds per puzzle, puzzle count, cooling cycles and scheduling iterations. Time-bounded searches vary by hardware and load. For the second pressure pass, assemble on Windows, run `python -B hard.py`, then in WSL2 run `./wall hard 72 <hard.pfmt >hard.csv` and reassemble on Windows. The original measurements come from the retained logs and frozen program blocks. Re-running the more recent search code can change individual trajectories.
