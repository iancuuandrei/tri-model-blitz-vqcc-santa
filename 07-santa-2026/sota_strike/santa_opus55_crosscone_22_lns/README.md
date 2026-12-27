# Santa 2026: multi-root cross-cone rebuild campaign (opus55)

`submission_crosscone_22.csv` scores **123,778**. `elf-calc.exe verify` accepts all 1,000 rows with 0 errors, and `tools/elf.py` gives the same total with 0 bad rows. That is 10 instructions below the 123,788 baseline, so the hard gate (strictly below 123,788) is met. The target of 300 to 1,500 fewer instructions was not reached.

```
VERIFIED puzzles=1000 score=123778 coverage=InitialAndWrites
input_sha256=b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428
submission_sha256=9f8bc3a5e904cd11d9376c00a76a5cc019f5e679a4e47f3763b4d2660558c2f0
```

Nothing was uploaded to Kaggle. `zikuanqi-santa/submission.csv` was never modified.

## Where the 10 instructions came from

All 10 come from programs already on disk. `tools/audit_all.py` replays 192 `id,program` CSVs found under `D:\tri-model-blitz`. It also replays the 1,000 programs embedded in the public notebook *Santa 2026 · Triwalk Live Annealing · LB 123,788* (`kaggle_public_sota/...triwalk-live-annealing...json`). It keeps the shortest valid program for each puzzle.

| Puzzle | zikuanqi | Now | Source of the shorter program |
|---|---:|---:|---|
| scored_0224 | 166 | 164 | yeshenyue lineage, also present in the notebook |
| scored_0093 | 96 | 95 | same |
| scored_0258 | 255 | 254 | same |
| scored_0265 | 173 | 172 | same |
| scored_0379 | 103 | 102 | same |
| scored_0625 | 86 | 85 | same |
| scored_0787 | 89 | 88 | same |
| scored_0508 | 174 | 173 | notebook only |
| scored_0648 | 89 | 88 | notebook only; goodpjw2008's newest find, the same program as the gap-guided notebook patch |

Eight of these nine are whole new lineages: 35 to 64 of each program's values differ. scored_0258 is a local rewrite (8 values out, 7 in).

`data/headroom.csv` is the per-puzzle headroom map. It lists the lower bound, lengths for zikuanqi, yeshenyue and the best source, slack, peak live registers, and the number of distinct near-equal programs. 275 puzzles sit at the 48-register wall, and 139 have more than one distinct program within one instruction of the best.

### Optional file that adds a sibling's result

`out/submission_crosscone_22_plus_sibling.csv` scores **123,777** (verified). It adds one row found by the sibling agent `santa_astra_gpu_sniper`: scored_0179 goes 186 → 185 through a GPU (2,2) split. That gain is theirs, so I kept it out of the main file.

## Engine: `src/xcone.cpp`

C++20, built with `g++ -O3 -march=native` in WSL2 Ubuntu (`tools/build.sh`). It searches over value sets. A state is the set of computed values; it must be closed under exact +, −, ×, ÷ within `value_limit` (positive subtraction, exact division) and contain every target.

- **k-root rebuild, k = 1 to 3.** Pick a root set R: a single value, the consumers of one helper, or siblings that share an operand. Peel the joint exclusive cone X of R on a random support DAG. Compute the base A, the closure of the starting values without R ∪ X. Then search for helper sets H with |H| < |X| (strict) or |H| = |X| (plateau).
- **Search shapes.**
  - Direct derivation.
  - One-step chain (`r = x∘b`, with x one op from A).
  - (1,1) split.
  - Two-step chain (Horner-2).
  - Sampled (2,1)/(3,1) split.
  - Cross-cone shared helpers: one helper at depth 1 or 2 feeding two or three roots, found by intersecting inverse-image sets.
  - Chained roots: a rebuilt root feeds the next one; every root order is tried.
- **Level-1 cache.** For each state, all one-op results of the full set are stored with up to two recipes. Removing a cone only re-checks recipes; the table is never rebuilt per attempt.
- **Search order.** Systematic sweeps over every root set, accepting the first strict gain. On top of that: plateau moves with a tabu list, add-and-prune kicks, and new random supports.
- **Scheduling (48 registers).**
  - The main scheduler keeps the previous valid program's order and places new helpers just before their first consumer. Recipes are chosen when a value is scheduled.
  - Fallbacks: a greedy list scheduler with order and recipe annealing, then a forward beam with widths 64 to 2,048.
  - Every accepted state has a valid program, and every emitted program is replayed by the exact referee.
- **Other modes.** A union-of-lineages start (best of many randomized prunes), a no-register-limit mode, and a scheduler test mode.

## Campaigns (≤ 3 engine processes at any time)

`tools/campaign.py` runs the jobs. It replays every returned program, admits only strict gains, and checks the full CSV with `elf-calc.exe`. When WSL dies under a job, it retries; WSL restarted once at about 19:57 and killed the running jobs. I also built the Apache-2.0 public engines from the zikuanqi `vendor/` sources without modifying them: triwalk, hyperwalk and fleongg's slow-cooling `anneal`.

| Campaign | Engine time | Result |
|---|---:|---|
| 9 fresh-lineage puzzles: slow-cooling 300–420 s, triwalk ×2 configurations at 180 s, xcone 120 s (about 40 runs) | about 2.1 core-h | 0 gains |
| Strict multi-root sweep of **all 1,000 puzzles**: all shapes, 3 s each, about 2,000 root sets per sweep | about 0.9 core-h | 0 gains, 0 unschedulable strict candidates |
| Plateau-walk exploration of 30 mid-size puzzles, 40 s each | 0.3 core-h | 0 gains |
| 12 largest at-wall puzzles in no-register mode, 20 s each | 0.07 core-h | 0 value-set gains even with the register limit ignored |
| Union of two lineages on scored_0093, 0625 and 0787 | — | greedy pruning of the union lands 6 to 8 instructions above the best lineage |
| Polishing the sibling's new scored_0179 (185) with triwalk for 200 s and xcone for 150 s | 0.1 core-h | 0 gains |

## What was learned

- The 123,788 frontier is locally optimal under the moves above. Rebuilding one to three roots with up to three or four helpers, including shared helpers across cones, gave no strict gain on any of the 1,000 puzzles. The public notebook *20 Dead Ends, Measured* reports the same about single-root moves. Under the same moves the value sets do not shrink even without the register limit, so the 48-register wall is not what hides gains from these moves.
- Gains come from new lineages, not edits. Eight of the nine merged improvements replaced 35 to 64 values.
- **scored_0051** is the only frontier program that computes a value twice (259 instructions, 258 distinct values). The 258-value set cannot be scheduled in 48 registers, here or in the sibling `regaware` run (peak 49).
- My first scheduler could not re-schedule the frontier's own value sets on the largest at-wall puzzles: list+anneal 0/12, beam 3/12. Starting from the previous program's order (the template) is what made at-wall moves schedulable at all.

## Layout and reproduction

- `submission_crosscone_22.csv`: deliverable (123,778). `logs/verify_final.txt`: verifier output.
- `data/merged_min.csv`, `data/headroom.csv`, `data/alt_pool.csv`: audit outputs. `data/min_zik_yes.csv` and `data/min_with_local.csv` are leftovers from an earlier interrupted start; the second is incomplete.
- `src/xcone.cpp`, `tools/build.sh` (`all` also builds the vendor engines), `tools/campaign.py` with `plans/*.json`, `tools/audit_all.py`, `tools/elf.py` (exact referee), `tools/pfmt.py`.
- `logs/jobs.log`: every engine job, its time and its gain. `logs/gains.csv` does not exist, because no job produced a gain.

```powershell
python -I tools\audit_all.py                      # rebuild data\merged_min.csv (123,778) and the headroom map
wsl -d Ubuntu -- bash /mnt/d/.../santa_opus55_crosscone_22_lns/tools/build.sh all
python -I tools\campaign.py --plan plans\sweep_all.json --workers 3
& ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission .\submission_crosscone_22.csv
```
