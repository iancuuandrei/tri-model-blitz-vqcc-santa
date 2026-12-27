# Santa 2026 clean-room search

**138,930 verified operations across 1,000 puzzles, zero errors.** This saves 3,628 operations on 794 rows from the pinned 142,558 seed, with 206 seed rows retained unchanged and no regressions. The initial 18,770-operation gap fell to 15,142. The count against the 123,788 numeric benchmark is **0 shorter, 66 equal, 934 longer**.

The requested score gates remain open. No Kaggle upload was attempted. This is a local verifier result.

| Strict threshold | Additional savings required |
| ---: | ---: |
| < 128,000 | 10,931 |
| < 123,788 | 15,143 |
| < 121,000 | 17,931 |
| < 120,000 | 18,931 |

## Verification and provenance

- [Final CSV](submission_cleanroom_astra.csv) with SHA-256 `d34dfaa6b69310fde2075e113aa453978261cbf9d1d8ba908f339b4d7d72e5cb`.
- [Verifier output](verify_final.log) and [input hashes](result.json). The supplied verifier checked all 26,902 targets with initial-and-write coverage. Highest register index was 47.
- [Initial gaps](gap.csv), [all final lengths](submission_cleanroom_astra_lengths.csv), [strict wins](strict_wins.csv), [size groups](per_size.csv) and [the improvement ledger](submission_cleanroom_astra_admissions.csv).
- [Canonical SHA-256 audit](final_audit.json) and [final program digests](final_sha256.csv). Parsing each program as JSON and re-encoding it without whitespace preserves instruction order, operand order and register indices. The checker compares each digest with all 1,000 digests in each reference. Both comparisons returned zero cross-ID and same-ID matches. [Trivial matches](final_trivial.csv) and [other matches](final_matches.csv) are empty apart from their headers.
- [Lineage manifest](lineage.json) and [input and candidate replay](trace_check.json). The replay checked 2,533 candidate records and 10,396 job or case blocks. Each retained row was traced to an admitted local search output or the designated seed. The seed's history before this run is trusted as supplied. Exact non-overlap alone cannot establish provenance or external competition compliance.

## Search results

The two puzzle-only constructors produced 256 independently replayed starting programs across the largest 128 initial gaps. Neither the raw constructors nor their first cooling runs displaced a seed winner. Improvements came from searches descended from the trusted seed. The code used the public rows only for the numeric priority table and exact-match audits.

Windowed cooling and partial rewrites ran 1,303 trials on 220 large puzzles. Whole edits saved 44 operations within that branch and partial edits saved 14. The global beam found 34 feasible schedules in 151 attempts. After accounting for overlaps, the branch contributed 40 additional operations to the merged score.

The two RTX 5050 passes processed 90 distinct puzzle IDs and 4,094 eligible subgraphs, including 2,550 five-step searches. The scheduler used width-128 reverse and forward beam fallback. The six [GPU arithmetic tests](wsl_gpu.log) agreed with the scalar reference. The shorter-register restart pass on 75 large programs found 96 raw savings but only 13 executable savings before merging. Rows with seed length at least 150 still account for 11,846 of 15,142 remaining operations.

| Stage in admission order | Strict admissions | Additional operations saved | Rows retained |
| --- | ---: | ---: | ---: |
| `press` | 19 | 24 | 2 |
| `wins` | 15 | 20 | 12 |
| `cool` | 433 | 1,025 | 73 |
| `tri` | 22 | 24 | 12 |
| `fresh` | 0 | 0 | 0 |
| `cold` | 0 | 0 | 0 |
| `cpu1` | 2 | 2 | 2 |
| `tight` | 7 | 13 | 0 |
| `hot` | 347 | 703 | 119 |
| `bridges` | 242 | 452 | 115 |
| `mid` | 156 | 360 | 37 |
| `cuda2` | 18 | 27 | 17 |
| `epoch1_0` | 71 | 141 | 37 |
| `epoch1_1` | 81 | 153 | 50 |
| `epoch1_2` | 88 | 158 | 45 |
| `epoch2_0` | 73 | 122 | 49 |
| `epoch2_1` | 70 | 131 | 48 |
| `release` | 1 | 1 | 0 |
| `project` | 35 | 40 | 34 |
| `epoch3_0` | 50 | 76 | 50 |
| `epoch3_1` | 48 | 83 | 48 |
| `epoch3_2` | 44 | 73 | 44 |

These are marginal savings in the exact recorded merge order. The ledger may contain more than one improving program for a puzzle. A final row has a single retained source. Time-limited search is heuristic.

## Reproduction

Run `python -B certify.py` followed by `python -B trace_check.py` from this folder to rebuild the final file from the pinned artifacts. Run `python -B summary.py` to refresh this report. [Search recipe](search_recipe.md) records the inputs, engines and bounded three-worker continuation. Stored candidates reproduce the CSV exactly. The search timers can yield different candidates on a new run.
