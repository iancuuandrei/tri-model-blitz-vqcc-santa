# Santa 2026 · Wave 2

**135,969 verified operations across 1,000 puzzles.** The official verifier accepted the entire file. The result saves 2,961 operations on 847 rows from the pinned 138,930 seed. No row regressed. The 123,788-operation numeric comparison gives 0 shorter rows, 133 equal and 867 longer, with 12,181 operations remaining.

[Submission](submission_cleanroom_wave2.csv) · [Official verification](verify_final.log) · [Canonical audit](final_audit.json) · [Replay](lineage.json) · [All results](results.csv) · [Top 25](top25.csv)

Submission SHA-256 `b6632c45eb3682d6a1009545317f016f1ceddc7bf7aa46c9bb81dbdd87b26a04`

Seed SHA-256 `d34dfaa6b69310fde2075e113aa453978261cbf9d1d8ba908f339b4d7d72e5cb`

Local results only. There was no Kaggle submission.

| Strict score target | Further operations to save |
| ---: | ---: |
| < 132,000 | 3,970 |
| < 130,000 | 5,970 |
| < 128,000 | 7,970 |
| < 125,000 | 10,970 |

## Search and evidence

The [initial ranking](rank.csv) subtracts each numeric reference length from the pinned seed length and sorts by descending gap, breaking ties by puzzle ID. The 200 highest gaps among rows starting at 150 operations or more total 6,968. These 200 rows account for 943 verified savings. With the new seed, all rows starting at 150 or more account for 11,585 of the original 15,142-operation gap. The historical 11,846 used the earlier 142,558 seed to define membership.

All 200 priority puzzles had at least one 60-second cooling run. Two eight-puzzle queues used the unmodified `gcg` binary with `anneal.cfg` and `reheat.cfg`. Three puzzles used hyperwalk and three used triwalk with the geometric presets. The remaining 178 used the same GC transition code with geometric cooling, with a separate copy for sampled DAGs. Min-cut chooses combinations of seed and trial derivations. The program then rejects cycles, prunes dead work and attempts a register schedule. Shorter follow-up searches include constrained sections and a trial that can recompute values to free registers.

Of the 17,376.1 accounted search seconds, 15,256.3 (87.8%) concerned the 200 priority puzzles. This is a timing estimate. Stock GC and SNIPER use their 60 s requests, custom walks include CPU and inspection, CUDA uses elapsed per case, dual and rebuild use elapsed printed by engines. Excludes untimed scheduler fallback, reversing, verification, orchestration, compilation and setup. See [timings](timing.csv), [walk diagnostics](walks.csv) and [stock annealer results](stock_cooling.csv).

The 178 long walks produced the following outcomes before merging competing candidates. A raw saving is a reduction in a sampled value set, which may exceed 48 registers. A feasible saving is a shorter executable program. Crossover can also find a smaller solution than any individual sampled set.

| Program length at start of walk | Walks | Sampled raw savings | Feasible savings |
| --- | ---: | ---: | ---: |
| Below 240 | 108 | 537 | 456 |
| At least 240 | 70 | 260 | 48 |

Every improved final row was an input to, or the verified result of, a complete pass through dual, rebuild, CUDA and width-128 reverse beam. The 52 batches covered 1168 row visits, including repeat visits after further changes. The RTX 5050 inspected 7,674 eligible cuts. Of these, 3,606 received a five-step search including the (2,2) split. Programs without a qualifying cut have zero CUDA probes. [The six scalar checks](checkgpu.log) passed. The reverse beam had a forward fallback. Only shorter programs were admitted.

## Row provenance

[Reference isolation](audit.py) checks the two pinned source files in a separate process. The public numeric table used for sorting was verified against zikuanqi. The public reference programs never enter a search queue. The audit parses each JSON instruction list and serializes it compactly in UTF-8, excluding the ID and preserving instruction order, register numbers and operand order. It compares all 1,000 final SHA-256 digests with all digests from each reference. Same-ID and any-ID matches are zero for each. Exact matching cannot detect algebraic rewrites or register renaming, or independently establish how historical seeds were produced.

The [sibling screening record](screening.csv) covers file versions from all scans. Eligible clean-room files were independently verified before any strict wins were archived. The 123,779 forensic snapshot with hash prefix `5343949b` had 992 matches against zikuanqi and 823 against yeshenyue. It was excluded entirely. A different file later appeared at that path. The replacement, with hash prefix `54bf739e`, was screened independently. Each archived donor is pinned by file hash. Trust in upstream histories is limited to the designated seed and the approved clean-room siblings. Existing algorithms and local binaries were reused as requested.

Each of 1,950 [strict admissions](admissions.csv) carries a digest and its predecessor. 131 [checkpoints](checkpoints.csv) passed the official verifier before publication. [Lineage replay](lineage.json) checked 6,273 input blocks in 335 batches. It retrieved each accepted candidate from its artifact, replayed it and reconstructed the submission byte for byte. [Reproduced verification](verify_reproduced.log) independently checked the result again.

| Source | Admissions | Distinct rows | Marginal savings | Final rows |
| --- | ---: | ---: | ---: | ---: |
| broad | 198 | 123 | 231 | 38 |
| broad000r | 7 | 7 | 8 | 7 |
| broad000rr | 6 | 2 | 10 | 1 |
| broad030r | 7 | 6 | 9 | 2 |
| broad030rr | 5 | 3 | 5 | 1 |
| broad060r | 8 | 5 | 8 | 2 |
| broad060rr | 7 | 3 | 8 | 1 |
| extra | 26 | 19 | 30 | 19 |
| focus | 7 | 7 | 7 | 5 |
| horizon | 376 | 107 | 476 | 56 |
| pioneer | 24 | 3 | 27 | 3 |
| polish | 42 | 40 | 45 | 24 |
| rescuefinal | 4 | 4 | 5 | 4 |
| rescuepilot | 6 | 5 | 6 | 4 |
| santa_neon_cleanroom_grandmaster | 7 | 4 | 10 | 2 |
| santa_neon_egraph_steiner | 530 | 496 | 1190 | 398 |
| santa_neon_forensic_pt_lll | 398 | 336 | 558 | 213 |
| santa_neon_new_lineage_hub | 9 | 9 | 24 | 8 |
| side | 245 | 189 | 264 | 40 |
| warm | 6 | 5 | 6 | 0 |
| window | 27 | 24 | 29 | 19 |
| windowpilot | 5 | 5 | 5 | 0 |

These contributions depend on admission order. A single puzzle may improve more than once. [The per-row table](results.csv) records the source responsible for each final program.

## By seed length

| From | To | Rows | Seed | Final | Saved | Initial gap | Final gap | Improved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 99 | 262 | 14884 | 14419 | 465 | 923 | 458 | 178 |
| 100 | 149 | 332 | 38549 | 37591 | 958 | 2634 | 1676 | 301 |
| 150 | 199 | 191 | 33663 | 32893 | 770 | 4467 | 3697 | 178 |
| 200 | 249 | 146 | 32698 | 32080 | 618 | 4394 | 3776 | 134 |
| 250 | 399 | 69 | 19136 | 18986 | 150 | 2724 | 2574 | 56 |

## Largest reductions

| Puzzle | Seed | Final | Saved | Numeric reference | Remaining |
| --- | ---: | ---: | ---: | ---: | ---: |
| scored_0156 | 138 | 111 | 27 | 108 | 3 |
| scored_0369 | 260 | 236 | 24 | 196 | 40 |
| scored_0182 | 160 | 140 | 20 | 118 | 22 |
| scored_0802 | 195 | 176 | 19 | 156 | 20 |
| scored_0174 | 136 | 117 | 19 | 115 | 2 |
| scored_0671 | 206 | 188 | 18 | 165 | 23 |
| scored_0397 | 206 | 190 | 16 | 168 | 22 |
| scored_0386 | 210 | 196 | 14 | 169 | 27 |
| scored_0314 | 200 | 186 | 14 | 165 | 21 |
| scored_0504 | 196 | 182 | 14 | 162 | 20 |
| scored_0606 | 172 | 159 | 13 | 143 | 16 |
| scored_0048 | 155 | 142 | 13 | 127 | 15 |
| scored_0525 | 113 | 100 | 13 | 98 | 2 |
| scored_0410 | 201 | 189 | 12 | 168 | 21 |
| scored_0090 | 193 | 181 | 12 | 161 | 20 |
| scored_0927 | 140 | 128 | 12 | 115 | 13 |
| scored_0857 | 229 | 218 | 11 | 190 | 28 |
| scored_0283 | 234 | 223 | 11 | 200 | 23 |
| scored_0317 | 194 | 183 | 11 | 165 | 18 |
| scored_0114 | 184 | 173 | 11 | 156 | 17 |
| scored_0408 | 169 | 158 | 11 | 141 | 17 |
| scored_0010 | 194 | 183 | 11 | 167 | 16 |
| scored_0772 | 129 | 118 | 11 | 104 | 14 |
| scored_0291 | 171 | 160 | 11 | 148 | 12 |
| scored_0807 | 135 | 124 | 11 | 112 | 12 |

## Recheck locally

From the Wave 2 folder in PowerShell, run `python -B finalize.py` with assertions enabled to reproduce the reports, independent ledger replay and both official verifications. No search runs during the recheck. The verifier and the pinned seed, puzzles, reference files and Wave 1 numeric table must still be present. The search is time-limited and a new run may produce different programs. [Search notes](search.md) identify each executable and command family.
