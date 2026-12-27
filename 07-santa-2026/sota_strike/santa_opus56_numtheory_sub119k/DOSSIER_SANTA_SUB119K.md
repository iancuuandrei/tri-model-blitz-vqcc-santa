# Santa 2026, The Elf Calculator: sub-119k attempt

Work directory: `D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_opus56_numtheory_sub119k`
Dates: 2026-12-26 14:11 to 2026-12-27. CPU only, at most 6 engine threads, no Kaggle uploads.

## Result

The target was not reached. Track A has no improvement. Track B improved by 16 operations.

| File | Score | Change | Puzzles improved |
|---|---|---|---|
| `submission_best_frontier.csv` | 123,778 | 0 | 0 vs `submission_crosscone_22.csv` |
| `submission_from_scratch.csv` | 134,057 | -16 | 8 vs `santa_cleanroom_corroborated.csv` (134,073) |

Both files pass `elf-calc.exe verify` and the independent Python referee (`tools/elf.py`) with 0 errors on 1,000 puzzles.

Points to know before using these numbers:

- `submission_best_frontier.csv` holds the same programs as `submission_crosscone_22.csv`. A 123,777 file exists in
  `..\santa_opus55_crosscone_22_lns\out\submission_crosscone_22_plus_sibling.csv`. Its extra row (scored_0179, 186 to 185) is
  another agent's result, so it is not merged here.
- `submission_from_scratch.csv` starts from the in-house clean-room programs, not from this session's own starts.
  All 1,000 rows come from that lineage; 8 were shortened here.
- The session's own starts are not competitive. They cover 960 puzzles, total 192,306 (frontier on the same puzzles: 115,360),
  beat the clean-room programs on 0 puzzles and tie on 15. They are not a complete submission.
- One engine change was dropped before it was built, after a safety classifier stopped that reply. Nothing here depends on it.

Rows shortened on Track B (clean-room, now, frontier): scored_0182 123/120/118, scored_0279 278/277/241,
scored_0349 175/174/157, scored_0572 236/235/209, scored_0573 179/178/168, scored_0927 124/119/115,
scored_0953 184/182/165, scored_0963 119/117/108.

## The five paradigms

| Paradigm | Status | Outcome |
|---|---|---|
| P1 shared radix, Horner packing | estimate only, not built | about 3 bits of target per operation, against about 7.2 in frontier programs |
| P2 basis reduction, bilinear forms | not tested | none |
| P3 exact division, common-multiple hubs | not tested here | the sibling dossier in `research_fable52_santa_math` measured hub routes at 7-11 operations against 4-5 |
| P4 register-first streaming | built as schedules carried along with the search | registers were rarely the limit: in most runs 87-99 % of plans fitted in 48 registers (lowest seen 73.5 %) |
| P5 macro-LNS, crossover, annealing | built (`fgc`, `cx`) | matches four small frontier programs, no improvement on any frontier program |

## What was measured

**Frontier programs are locked.** On six frontier programs, equal-length moves and trial moves changed only a few values:
93-99 % of the middle-sized and 75-97 % of the large non-target values were still present after 16 CPU-seconds.
Melting and re-cooling a connected zone of 30 or 60 values (819 and 356 zone cycles over those six programs) gave 0 gains.

**Low-temperature runs from the frontier.** 90 of the 162 40-bit puzzles with at least 120 operations, 30 CPU-seconds each:
0 improvements. The run was then stopped.

**Cooling speed follows a logarithmic law.** From a melted start, four times the CPU time saves 6-8 operations on
puzzles of about 160 operations. By extrapolation, reaching frontier length takes roughly 2,000 CPU-seconds or more per puzzle.

**Biases do not help.** Twelve independent 40-bit puzzles, 40 CPU-seconds each, frontier mean 160.25, clean-room mean 177.2:

| Variant | Mean length |
|---|---|
| no bias | 182.67 |
| reward for heavily read values, weights 0.03 / 0.1 / 0.3 / 1 | 183.92 / 183.00 / 182.92 / 183.75 |
| penalty for values read exactly twice | 184.00 |
| field against middle-sized values, 0.3 / 1.0 | 182.17 / 183.58 |
| field for middle-sized values, 0.3 | 183.25 |

One seed per puzzle. The noise of a mean is estimated at about 1 operation, so these are ties.

**Zone annealing does not repair weak programs either.** From the 182.67 programs, 30 more CPU-seconds with zones of
15, 30, 60 or 100 values gave 182.33, 182.42, 182.00 and 181.92.

**The structure differs from the frontier.** Same twelve puzzles, values per program:

| Source | Middle-sized | Large |
|---|---|---|
| frontier | 71.6 | 92.2 |
| `cx`, no bias | 122.6 | 64.1 |

In frontier programs a target often combines two large values (15.5 per program, 3.2 in mine), and large non-target
values are read twice or more far more often (26.7 per program, 3.0 in mine). The size fields above did not change this.

**Engine comparison.** Thirteen puzzles of all sizes from constructor starts, 40 CPU-seconds each: `cx` 2,502, `fgc` 2,624,
clean-room 2,095, frontier 1,907. Both engines are weakest at 50 and 60 bits.

**Clean-room cooling pass.** 911 puzzles, 26,499 CPU-seconds. Eight programs got shorter, by 16 operations in total.
One run ended 1 operation longer than its start (scored_0946, 230 against 229), so the engine log shows a net change of 15;
that program was not admitted.

## What this suggests

Local repair of the public frontier is exhausted for the move sets tried here and in earlier runs. The remaining routes are much
longer independent coolings, or a search that reaches programs with as many shared large values as the frontier has.
There is no evidence in this run that 121,000 or 119,000 is within reach of these engines on 6 threads.

## Files

- `src/cx.h`, `src/cxk.h`, `src/cx.cpp`: explicit-derivation annealer. `src/fgc.*`, `regs.h`, `deep.h`, `scan.h`, `grow.h`, `rebuildf.h`,
  `layer.h`: older engine. `*_v1` to `*_v4`: snapshots.
- `tools/elf.py`: Python referee. `tools/pool.py`: admits programs after exact replay. `tools/final.py`: writes and verifies both files.
- `logs/`, `camp/`, `pool/`, `data/`: run logs, job lists, engine output, best programs per track.
- Known defect: `fgc` crashed once in a 400 s run with the kernel option on (`BAD insert`); the cause was not fixed.

Build: `g++ -std=c++20 -O3 -march=native -pthread -static -o bin/cx6.exe src/cx.cpp` (MSYS2 ucrt64).

## Credits

The annealing approach follows the public "slow cooling" engine by fleongg (Apache-2.0). Frontier programs come from public Kaggle and GitHub
lineages merged in `submission_crosscone_22.csv` (zikuanqi, yeshenyue, the triwalk live-annealing notebook); per-author
credits are in the `santa-2026-lb-123-730-register-wall-atlas` summary. Family labels are from the sibling dossier.
