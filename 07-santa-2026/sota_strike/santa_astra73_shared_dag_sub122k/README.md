# Astra Santa 73

C++20 CPU search for the 1,000 scored Santa Elf Calculator instances. The new source is licensed under Apache-2.0. The official data, external verifier, research labels and supplied solution programs retain their own provenance. All input artifacts outside this directory are read-only.

## Build and reproduce

From this directory in PowerShell, with MinGW g++ and Python 3 available, run

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
.\build.ps1
python -B reproduce.py
```

The runner uses the accepted-stage ledgers to select puzzle IDs and seeds. It re-solves those rows starting with the corresponding supplied seed and checks the byte hash of every accepted stage. No improved program is loaded as a donor. The outputs in `reproduction/` are separate from the delivered submissions. `report.py` checks both full submissions and recomputes the audit from the retained stage files. `summary.py` renders the Markdown summary. The full audit requires the sibling Fable dossier for its independent Python replay.

## Full search

One process uses a single search thread. The compiler builds one translation unit at a time. The ordinary solver command is

```powershell
$p = '..\..\data\official\puzzles.csv'
.\synth.exe $p A0.csv my-frontier.csv 0 2 88 0 1000 1
.\synth.exe $p B0.csv my-clean.csv 0 11 911 0 1000 1
..\..\target\release\elf-calc.exe verify --input $p --submission my-clean.csv
```

The positional arguments following the output path are rounds, mode, seed, first rank, exclusive end rank and order. Order 1 takes the dossier's 242 ranked IDs first, then all remaining IDs in scored order. Order 0 uses numeric ID order and order 2 uses descending program length. Randomness is re-seeded independently by puzzle ID. Only a strictly shorter row can replace its input. The parser is scoped to the supplied 1,000 scored IDs, 48 registers and programs below the fixed 384-vertex workspace limit. Feed it verified seeds.

| Mode | Search |
|---|---|
| 0 | Cut a value, propagate all lost descendants, restore by reversible equations or one new shared value. Positive rounds allow equal-cost internal walks. |
| 1, 2 | Beam search on unions of 2–6 target cones and on groups of immediate readers. Mode 2 enables three-operation reconstruction at more internal cuts. |
| 8 | Pressure search on the merged value DAG, useful for repeated numerical writes. |
| 9 | Incremental substitutions with a mutable pair table, updating just the changed row and column. Rounds count attempted edits. |
| 10 | Join independent repair signatures and test their joint consequences on two- and three-vertex cuts. |
| 11 | Also accept a partner that has no useful solo substitution. |
| 12 | Find a common hub with its construction temporarily suspended. Three deleted vertices must share a valid two-step construction. |
| 13 | Delete four values. Reconstruct a common hub via a chain or fork, with at least two restored readers. |
| 14, 15 | Cache the three-operation routes per hub. Mode 15 orders hubs by bit width, uses at most 18 constructed hub dictionaries per row and samples dense removal lists down to 16. |

## Implementation notes

* `dag.hpp` lifts physical instructions into value definitions. It enforces positive arithmetic, exact division and the per-puzzle bound, using wide multiplication. Reverse scheduling tracks the precise outstanding readers. The final forward allocation releases slots only on the last read and reserves a real slot even for a result that dies immediately.
* `closure.hpp`, `joint.hpp`, `extended.inc`, `latent.inc`, `quartet.inc` and `cached.inc` implement reversible equation closure and the shared-helper search. A single cut invalidates the dependent cones. Restoring a node requires an already available derivation. The final graph is traced again from all targets to remove dead work. Each candidate is subject to physical scheduling before admission.
* `forest.hpp` uses target reachability masks to delete whole cones, then combines alternative root expressions. Each partially restored forest carries an exact union of reused old ancestors and distinct newly computed values. Beam width 26 and per-root shortlist 128 limit the search. Repeated helper values are materialized only once.
* `walk.hpp` and `pressure.hpp` explore equal-cost alternatives. `sift.inc` searches legal order changes across the exact live cut. `pack.hpp` and `packing.cpp` are an optional bounded forward or backward search over fixed subranges. The register checks are exact for a proposed schedule. Failure to find a schedule or an improvement is not an impossibility proof.
* `profile.py` reports private cones by value and size. `family.json` and `priority_independent.csv` are copies of the diagnostic labels and ranking supplied for this task. The solver uses only the ordered IDs from the ranking. The scored data has no official family labels.

The optional packing diagnostic can be run with

```powershell
g++ -O3 -std=c++20 -Wall -Wextra packing.cpp -o packing.exe
.\packing.exe $p A0.csv newpack.csv 51 300000 92 144
```

This command writes a CSV only if the fixed graph can be scheduled in fewer instructions.

## Search history and verification

The retained TSV ledgers store the starting and ending length by ID for each pass. The reproducible winning sequence is B0 → B1 → B6 → B7 → B10 → B13 → B14 → B17. B2 and B3 were identical to B1, B12 matched B10 and B18 matched B17. Early exploratory versions evolved during the run. The current build was checked by reconstructing the accepted stages separately, using the final sources. Every resulting stage hash matched.

| Ledger prefix | Starting rows | Rounds | Mode | Seed | Rank range |
|---|---|---:|---:|---:|---|
| A1, B1 | A0, B0 | 0 | 0 | 73 | all |
| B2 | B1 | 6 | 0 | 81 | all |
| A3, B3 | A0, B2 | 0 | 2 | 88 | all |
| A4, B4 | A0, B3 | 0 | 2 | 73 | A rank 21, B ranks 0–114 |
| A5 | A0 | 5000 | 8 | 930 | rank 21 |
| A6 | A0 | 5100 | 9 | 1389 | all |
| B6 | B3 | 4300 | 9 | 785 | all |
| B7 | B6 | 25700 | 9 | 44109 | all |
| A10, B10 | A0, B7 | 0 | 10 | 7299 | all |
| A11 | A0 | 0 | 2 | 72 | rank 21 |
| A12, B12 | A0, B10 | 0 | 11 | 911 | all |
| A13, B13 | A0, B10 | 0 | 12 | 185 | all |
| B14 | B13 | 0 | 11 | 83721 | all |
| A15 | A0 | 0 | 13 | 842 | all |
| B16 | B14 | 0 | 14 | 36729 | stopped after ranks 0–20 |
| B17 | B14 | 0 | 15 | 37123 | all |
| A18 | A0 | 9 | 12 | 604953 | all |
| B18 | B17 | 4 | 12 | 604953 | all |

Ranks in this table and the CLI are zero-based. The human-facing priority numbers in the reports are one-based. The published B result came from B17. The last combined search was a tie on both tracks.

Run the additional checks and rebuild the reports with

~~~powershell
g++ -O2 -std=c++20 -Wall -Wextra tests.cpp -o tests.exe
.\tests.exe
python -B report.py
python -B summary.py
~~~

The source and results bundle includes the measured stage inputs and outputs required by the report. Place it in a directory under the same competition root's `sota_strike` directory to resolve the official input, Fable referee and seed hash checks. The solver and the publication files have no network dependency.
