# Santa 2026 Elf Calculator · ACD lattice v3

The supplied verifier accepted all 1,000 scored puzzles at **152,620 instructions**. Compared with the 153,964-instruction warm start, the final CSV saves **1,344** (0.873%). It shortens 462 programs and retains the original on the other 538. The requested sub-120,000 threshold remains 32,621 instructions away.

The largest improvement was `scored_0437`, which fell from 171 to 152 instructions. This is a local score. No submission was uploaded to Kaggle.

## Files and verification

- [Submission](submission_acd_lattice_v3.csv) with the exact `id,program` header
- [Machine-readable report](results_acd_lattice_v3.json) with all 1,000 program lengths, method results, winners, search counts, family estimates and SHA-256 digests
- [Final verifier log](verify.log) and [warm-start verifier log](verify_warm.log)
- [Independent PowerShell interpreter](replay.ps1), [replay log](replay.log) and [accounting log](audit.log)
- [Reproduction script](run.ps1), [independent accounting checks](audit.ps1) and [Rust entry point](src/main.rs)

| File | SHA-256 |
| --- | --- |
| Submission | `902bf0da773eeb3c54f34ec24ae84bbcececf61280f8f1e73d7bbc5a270ebe35` |
| Scored puzzles | `b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428` |
| Warm start | `d5074cf9dcead5202f679079965363e22817447d012dc577a18b56b9a6303431` |
| Practice puzzles | `a87e4e0ad263f31af1a9e51459117212b03404339c5940be3aa6afd1596ff6d9` |
| Verifier | `1140c8fa89dc041455168d517a69c7fd0650d2c92c284365dde8acfa0ce8ac23` |

The writer round-trips the CSV through the project referee and compares every decoded program with the selected program. It runs the supplied read-only CLI on the candidate and the published CSV. The audit independently counts instructions, compares IDs and unchanged ties with the warm CSV, recomputes attribution and family totals, checks all five digests and runs the CLI again. The referee library and executable share the same rules implementation. A separate PowerShell interpreter also ran every instruction using decimal registers, tracked initial and written values, checked positivity, limits and exact division, and covered all 26,902 targets with zero errors. It counted 51,635 additions, 40,979 subtractions, 56,081 multiplications and 3,925 divisions.

## Results by method

Each of W1 through W5 starts with the same warm graph. A win is a strictly shorter verified program. Different methods can win on the same row. The assigned columns use a single winner per improved row in W1 through W5 then integrated order. A tie with the warm program keeps the original. All methods share value numbering, slicing, scheduling and verification. These counts measure complete branches, so an individual win does not prove which internal heuristic caused it.

| Branch | Score capped by warm | Wins vs warm | Saved vs warm | Assigned rows | Assigned savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1_shared | 153,867 | 55 | 97 | 3 | 3 |
| W2_bank | 153,731 | 174 | 233 | 41 | 49 |
| W3_tree | 153,890 | 62 | 74 | 8 | 8 |
| W4_cover | 153,800 | 122 | 164 | 22 | 29 |
| W5_local | 152,975 | 397 | 989 | 248 | 646 |
| integrated | 152,862 | 399 | 1,102 | 140 | 609 |

The integrated branch combines compatible edits, re-runs local search where the graph changes, and considers the joint radix model on the leading verified program. It is a dependent pass. The last joint search retained 30,730 candidate target recipes and saved 69 additional instructions across 60 rows after register allocation.

## Family estimates

The scored input has no family column. The verifier reports a single unlabelled population. A 96-tree classifier trained on the supplied 200 practice puzzles correctly classified 193 of 200 in deterministic five-fold cross-validation. Each held-out fold uses the row index modulo five. The practice result does not establish accuracy on the scored set. The classifier uses arithmetic and distribution features from the puzzle only. It never uses the warm length, the chosen program or a leaderboard score. The estimates are for reporting only.

| Estimated family | Rows | Warm | Final | Improved | Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| independent | 248 | 53,076 | 52,868 | 123 | 208 |
| mixed | 236 | 42,849 | 42,514 | 130 | 335 |
| multiplicative | 198 | 20,508 | 20,449 | 42 | 59 |
| shared | 301 | 37,453 | 36,711 | 167 | 742 |
| tiny | 17 | 78 | 78 | 0 | 0 |

## Search and limits

1. **Shared products** in [shared.rs](src/shared.rs) use exact BigInt LLL on 17,737 ranked triples, pairwise continued fractions, difference GCDs and nearby squares. Product triangles suggest common factors. Every suggested identity needs an actual legal program. These are candidate intermediates. The hidden generator graph is unknown.
2. **Register bank** in [bank.rs](src/bank.rs) chooses up to 44 already constructible constants, favoring distinct products and differences. It tries coordinate swaps on compact target ranges. There were 24,178,978 integer Gauss reductions. On rows with at least five targets and a maximum at most ten times the minimum, a residue index also enumerates the feasible denominator and signed-correction combinations for the selected zero- and one-operation alphabet. Other ranges use reduced vectors and bounded quotient/remainder repairs. The register bank is a search dictionary. The allocator can release or rebuild its entries.
3. **Target conversions** in [relations.rs](src/relations.rs) price legal affine and exact-division conversions. Chu–Liu/Edmonds finds a minimum directed tree for the retained graph with 25,014 candidate non-root arcs across the set. Shared uses, cycles in the underlying recipes and register pressure can change actual costs. The final choice uses replayed length.
4. **Factor pool and shared radices** in [factor.rs](src/factor.rs) and [cover.rs](src/cover.rs) cover 10,769,454 integers in the ±200 windows, clipped to each legal range. A sieve, Miller–Rabin and Brent’s Pollard rho split the constants. The reader multiplies factors back before use. Divisor pairs, prime powers, existing multiples and short shifts supply candidates. A native Rust branch-and-bound solver prices shared helpers once over at most 18 retained Boolean variables per cover. Its upper bound gives undecided helpers away for free. The cover optimum applies to this finite cost model. Candidate generation is bounded. The implementation uses no external CP-SAT engine.
5. **Program refinement** in [dag.rs](src/dag.rs), [local.rs](src/local.rs) and [rewrite.rs](src/rewrite.rs) slices and rewrites arithmetic graphs, searches alternative derivations, merges shared intermediates and schedules values into 48 registers. The allocator uses Belády’s farthest-next-use rule for eligible victims on a fixed order and attempts recursive rematerialization. It tries multiple orders and rejects infeasible or longer results. Variable recomputation costs and ordering choices preclude a global optimality claim.

## Reproduce on this Windows checkout

Run these commands from this arena in PowerShell. The runner assumes the existing Rust 1.94.1 MSVC toolchain under `D:\Caches\Rust`, the supplied repository two levels above the arena, and the original scored and warm SHA-256 digests. It keeps Cargo home, build products, factor caches and temporary files inside the arena. The local Cargo cache can be seeded from the existing D: registry by [cache.ps1](cache.ps1).

```powershell
.\run.ps1
```

The runner uses locked offline release builds, 6 Rayon threads and 5 local search rounds. The recorded full solve took 237.52 seconds with precomputed factor windows. The initial window pass took 46.40 seconds separately. A cold run generates missing windows during search. Wall time varies with system load.

For read-only checks of the published files, run the accounting audit, independent replay and supplied verifier.

```powershell
.\audit.ps1
.\replay.ps1
..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission .\submission_acd_lattice_v3.csv
```

The release tests exercise exact triple relations, determinant preservation, Gauss basis invariants, continued fractions, directed trees against subset dynamic programming, cover optimization against exhaustive enumeration, bounded factorization, cycle rejection, pressure scheduling, strict length caps and helper removal.

