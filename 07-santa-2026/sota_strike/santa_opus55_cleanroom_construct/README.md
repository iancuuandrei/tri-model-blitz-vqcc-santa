# Santa 2026 clean-room construct run (opus55)

`submission_cleanroom_opus55.csv` scores **136,122** on the official verifier (1,000/1,000 rows, 0 errors). That is
**2,808 instructions below the 138,930 clean-room seed**, with 602 rows shorter and none longer. The hard gate
(strictly below 138,930) is met. The stretch targets were not reached: < 132,000 needs 4,123 more instructions,
< 126,000 needs 10,123, and < 123,788 needs 12,335.

```
VERIFIED puzzles=1000 score=136122 coverage=InitialAndWrites input_sha256=b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428 submission_sha256=ee6b400ff57d8f2852e6d4019904df788a6ab745008a03054d9bc0fa7aa4c589
family=unlabelled puzzles=1000 score=136122 lower_bound=26898
```

- Canonical SHA-256 audit: **0 matches**, same-id and any-id, against both `zikuanqi-santa/submission.csv` (1,000 rows)
  and `yeshenyue-santa/data/best_verified.csv` (1,000 rows). See [certify.json](certify.json) and
  [logs/final_sha256.csv](logs/final_sha256.csv).
- Rows that **strictly beat** the public numeric length: **0** against zikuanqi (123,788), 0 against the best
  public length per row (123,778). 75 rows tie zikuanqi; the rest are longer.
- Nothing was uploaded to Kaggle. No public CSV row was copied.

## Clean-room rules as implemented

- The only programs that ever enter the pool are the clean seed
  (`santa_astra_cleanroom_grandmaster/submission_cleanroom_astra.csv`, SHA-256 `d34dfaa6...72e5cb`, copied to
  [seed/seed_138930.csv](seed/seed_138930.csv)), programs built by our own constructor from `puzzles.csv`, and engine
  output started from those programs.
- Public files are opened for two purposes only. One is an exclusion set of canonical hashes (`data/public_hashes.txt`):
  [tools/pool.py](tools/pool.py) refuses any candidate whose canonical SHA-256 equals any public program of any id. The
  other is the numeric length table (`santa_opus55_crosscone_22_lns/data/headroom.csv`, lengths only) used to rank puzzles
  by gap. No engine is ever given a public file. The vendored value-set library (fleongg's `gcg.cpp`, Apache-2.0) is
  compiled in unmodified; its file readers are never called (checked: it reads only paths passed to it).
- At most 3 engine threads at any time. Every admission is replayed by the exact referee
  ([tools/elf.py](tools/elf.py)), strictly shorter than the incumbent, and logged in
  [pool/admissions.csv](pool/admissions.csv) with its canonical hash.

## What was built

| Component | File | What it does |
|---|---|---|
| Cooling engine | [src/cool.cpp](src/cool.cpp) | Our job loop around the vendored grand-canonical annealer: several short cooling cycles, each restarting from the best valid set; Sched2 placement; then the rematerialising scheduler; optional register-repair walk; value-set jobs (`V`). Native Windows build in `binw/` (immune to WSL restarts). |
| Register rematerialisation | [src/remat.h](src/remat.h) | Schedules a value set into 48 registers while allowing a value to be **computed again** (recompute-1-to-save-N): when the register file is full, a live value whose next use is far away is dropped and recomputed just before that use from a recipe whose operands stay live anyway (Belady-style choice, operands pinned). Orders come from Sched2's best overflowing order, our template order, list orders, or an emitter-objective anneal. |
| xcone + remat | [src/xcone.cpp](src/xcone.cpp) | The previous run's multi-root cross-cone engine, now falling back to rematerialisation when a rebuilt set two or more below the best fails to schedule. |
| From-scratch constructor | [src/construct.cpp](src/construct.cpp) | Builds a program from the starting values alone: a shared middle-layer backbone, then each target from the live registers by exact depth-3 meet-in-the-middle search (exact division included), else a shrink step `t = a*q ± r` / `t = q*a` that removes the most bits per instruction and builds `q` recursively. Randomised restarts; LRU register eviction. |
| Drivers | [tools/epoch.py](tools/epoch.py), [tools/campaign.py](tools/campaign.py) | Epochs of one engine over a selection (gap order, length and register-peak filters, exclusion of already-processed rows), at most 3 workers, admission under a file lock. |
| Experiments | [tools/split.py](tools/split.py), [tools/split2.py](tools/split2.py) | Two-phase and half-puzzle decompositions for wall puzzles (negative result, below). |
| Certification | [tools/certify.py](tools/certify.py) | Verifier, referee replay, canonical SHA-256 audit, strict-beat counts, value-set similarity. |

## Results

Admissions by source, as marginal savings in admission order (each later admission improves on the earlier one):

| Source | Admissions | Instructions saved | Puzzles |
|---|---:|---:|---:|
| `t0` (probe: vendor gcg main, 120 s) | 3 | 4 | 3 |
| `rtest` (probe: cool smoke tests) | 2 | 3 | 1 |
| `rtest3` (probe: first remat win) | 1 | 2 | 1 |
| `c1` (cool 3 s, 1 cycle, top 720 by gap) | 326 | 630 | 278 |
| `fresh` (first constructor + cooling test) | 2 | 16 | 2 |
| `h2h` (head-to-head seed vs fresh, 12 puzzles) | 13 | 49 | 12 |
| `x01` (xcone + remat, 12 largest) | 1 | 1 | 1 |
| `c2` (cool 25 s x 5 cycles, wall puzzles) | 5 | 13 | 5 |
| `wrep1` (cool + register repair walk (test)) | 1 | 1 | 1 |
| `w1` (cool 3 s passes, wall puzzles) | 15 | 21 | 15 |
| `c3` (fresh 30 s (small) + cool 25 s (large non-wall)) | 70 | 336 | 70 |
| `fw1` (fresh + 60 s, mid wall puzzles (test)) | 4 | 19 | 4 |
| `c4` (cool 25 s, large non-wall (native)) | 54 | 232 | 54 |
| `c6` (cool 25 s, large non-wall, 2nd pass) | 37 | 142 | 37 |
| `c7` (fresh + 60 s, lengths 130-199) | 2 | 5 | 2 |
| `w2` (cool 3 s passes, wall puzzles) | 51 | 78 | 51 |
| `c8` (cool 25 s / fresh 30 s / fresh + 60 s mix) | 98 | 375 | 97 |
| `w3` (cool 6 s x 3 cold cycles, wall puzzles) | 171 | 325 | 171 |
| `c9` (fresh 30 s, small non-wall puzzles) | 110 | 400 | 110 |
| `w4` (cool 6 s x 3 cold cycles, wall puzzles, 2nd pass) | 87 | 156 | 87 |
| total | 1053 | 2808 | 602 |

Epochs by engine (worker-hours are wall time x workers on a machine shared with other agents at 100% CPU):

| Engine | Epochs | Puzzle jobs | Worker-hours | Saved at admission | Saved per worker-hour |
|---|---:|---:|---:|---:|---:|
| gcg | 1 | 300 | 0.13 | 0 | 0 |
| cool | 15 | 2440 | 4.88 | 1899 | 389 |
| fresh | 7 | 318 | 2.96 | 878 | 297 |
| xcone | 1 | 12 | 0.10 | 1 | 10 |
| tri | 1 | 4 | 0.02 | 0 | 0 |
| fresh120 | 2 | 18 | 0.24 | 0 | 0 |
| fresh60 | 1 | 45 | 0.31 | 5 | 16 |

By seed length:

| Seed length | Puzzles | Seed | Now | Saved | Improved rows | At 48-reg wall now | Public (zikuanqi) | Gap left |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-59 | 136 | 3666 | 3616 | 50 | 14 | 0 | 3496 | 120 |
| 60-99 | 126 | 11218 | 10844 | 374 | 87 | 0 | 10465 | 379 |
| 100-129 | 288 | 32448 | 31849 | 599 | 116 | 0 | 30516 | 1333 |
| 130-199 | 235 | 39764 | 38625 | 1139 | 211 | 120 | 34595 | 4030 |
| 200-249 | 146 | 32698 | 32140 | 558 | 138 | 146 | 28304 | 3836 |
| 250-400 | 69 | 19136 | 19048 | 88 | 36 | 69 | 16412 | 2636 |

### Fresh lineages beat seed cooling on small and mid-size puzzles

The constructor's own programs are 15-50% longer than the seed. After 30 s of cooling, though, they beat the same cooling
applied to the seed on most puzzles up to about 110 instructions. In a 12-puzzle head-to-head with identical cooling the
fresh lineage won 4 of the 6 puzzles of length ≤ 110 (scored_0220 106 vs 107, scored_0423 83 vs 85, scored_0943 83 vs 85,
scored_0930 77 vs 80; it lost scored_0178 103 vs 100 and scored_0924 106 vs 105). The seed won all 3 completed puzzles of
length ≥ 130 (scored_0876 201 vs 228, scored_0838 138 vs 148, scored_0477 128 vs 181); the constructor did not finish 3 more
within its budget. With 60 s of cooling, fresh lineages also beat our
incumbent on 4 of 6 wall puzzles of length 159-168 (scored_0408 168→162, scored_0049 163→157, scored_0161 163→157,
scored_0294 161→160). For lengths 185-200 the win rate fell to 2 of 7. On the largest wall puzzles (≥ 200) the one
completed 120 s job produced no placeable program at all (scored_0744: cooled sets of 335 values from a 419-instruction
fresh start, none fit 48 registers), so that branch was stopped.

### Rematerialisation

13 final programs compute some value more than once (32 recomputed instructions in total); in each of them the rematerialising scheduler turned a value set that does not fit 48 registers into a program shorter than the incumbent. Across all cooling jobs, 74 of 2192 jobs logged at least one improvement that needed recomputed values.

The first success was scored_0369: the annealer found a 254-value set that no single-computation schedule fits into 48
registers (Sched2's best order peaks at 51 live values). Recomputing 13, 7030 and 2061 once each gave a valid
257-instruction program, below the 259 incumbent. Diagnostics on dumped unplaceable sets show the limit: sets that peak at
49-51 registers need 1-3 recomputations, while the typical compact sets of the largest wall puzzles peak at 57-59 and
would need 13 or more, more than the instructions they save.

### Where the remaining gap is

About two thirds of the gap to the public frontier sits in puzzles whose programs are at the 48-register wall. On those
a hot cooling (shi 4) routinely finds value sets 3-7 values smaller than the incumbent that no scheduler places in 48
registers (for example scored_0941: 254 values vs a 261 incumbent; scored_0051: 301 vs 305), so long hot runs gain almost
nothing there. Short, cold cycles that restart from the incumbent stay near placeable sets and do pay. Measured:

| Treatment (wall puzzles) | Result |
|---|---|
| cool 25 s x 5 cycles (31 jobs) | 13 instructions saved in total |
| cool + library register-repair walk, 3 s per cycle (5 puzzles) | 1 saved |
| triwalk with its feasibility checks, 20 s (4 puzzles) | 0 |
| xcone + remat, 30 s (12 largest) | 1 saved |
| fresh lineage + 120 s cooling | no placeable program |
| two-phase stitch (phase A sliced from our program, phase B constructed on A's register file) | valid but longer: scored_0369 135 + 151 = 286 vs 255 |
| half-puzzle cooling + union | halves compress (159→130, 194→169) but share too many helpers; union of 291 values cooled to 260 vs 255 |
| short 3 s passes, one cycle, shi 1-2 (w1, w2) | about 0.3 instructions per puzzle per pass |
| 6 s passes, 3 low-temperature cycles, shi 1.5, slo 0.015 (w3, w4) | first pass (w3) 325 instructions on 171 of 330 wall puzzles, about 1 per puzzle; second pass (w4, stopped at 281 puzzles) 156 on 87 (best treatment found) |

### Similarity to the public programs (analysis only)

The value sets of our programs share on average 0.275 of their values with the zikuanqi program of the same puzzle
(Jaccard; 0.226 for puzzles of length ≥ 100). The seed already had 0.264, with 139 rows above 0.5; now 151 rows are above
0.5. The 602 rows this run changed share 41% of their values with the seed, and their similarity to the public programs
moved from 0.162 to 0.179. 21 rows have a value-set Jaccard above 0.9. 19 of them are tiny seed rows left unchanged
(length 2-31, where the optimum is essentially forced). The other 2 came from the from-scratch constructor plus cooling,
which saw only the puzzle: scored_0021 (36) and scored_0395 (79). Both reached exactly the public length with nearly the
same value set, but their canonical programs differ. That is independent convergence to the optimum on small puzzles.
No engine ever saw a public program.

## Reproduce

```powershell
python -I tools\certify.py            # rebuild submission_cleanroom_opus55.csv from pool\best.csv, verify, audit
python -I tools\summary.py size       # tables above
# rebuild native engines (MSYS2 ucrt64 g++):
#   g++ -std=c++20 -O3 -march=native -pthread -w -static -I<zikuanqi vendor>/slow_cooling -Isrc -o binw/cool.exe src/cool.cpp
#   g++ -std=c++20 -O3 -march=native -pthread -w -static -Isrc -o binw/construct.exe src/construct.cpp
python -I tools\campaign.py --name cX --workers 3 --plan runs\plan_c8.json --hours 1 --seed0 12345
```

Search is time-limited and the machine was shared, so reruns give different candidates; the pool and ledger reproduce the
CSV exactly.
