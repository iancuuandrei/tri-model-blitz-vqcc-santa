# Santa 2026 clean-room factor-pool search

The combined submission scored **137,987** on the supplied verifier. It saved 705 instructions relative to the 138,692 clean-room seed. The 130,000, 125,000, 124,000 and 120,000 goals remain unmet. Nothing was submitted to Kaggle.

| Verified submission | Programs | Score | Shorter than public length | Equal length |
|---|---:|---:|---:|---:|
| [Selected rows](submission_latent_bilinear_cleanroom.csv) | 1,000 | 137,987 | 0 | 100 |
| [Only fresh programs](from_scratch_latent.csv) | 1,000 | 158,861 | 0 | 77 |

The public length comparison uses the 123,788 reference, puzzle by puzzle. Each of the 221 fresh programs with at least one surviving selected product route was checked against its corresponding public length. **0 beat that length** and 5 tied. A route counts only if the final program contains the exact multiplication and any subsequent shift, scaling and correction required to produce the target. An independently discovered equivalent route can go uncounted.

[Selected verifier log](submission_latent_bilinear_cleanroom.verify.log) and [fresh verifier log](from_scratch_latent.verify.log) both cover 1,000 puzzles with zero verifier failures. The selected CSV has SHA-256 `8085a1d13c2d6fbb4f932a7a5009d92dfa0368680dc60e3a679ad6dcf731eda6`.

## What changed the score

| Phase | Total |
|---|---:|
| First clean-room seed | 138,692 |
| Other clean-room seed | 138,825 |
| Per-puzzle minimum of those seeds | 138,639 |
| Two value-set walks from the minimum | 138,597 |
| Best warm result including joint rewrites | 138,047 |
| Fresh synthesis before polishing | 179,430 |
| Fresh programs after the first walks and annealing | 173,014 |
| Same fresh programs after reverse scheduling | 160,898 |
| Best independently constructed set | 158,861 |
| Final per-puzzle selection | 137,987 |

366 final rows improved on the first clean-room seed. 63 selected rows came from independent synthesis, including 49 with exact surviving product routes. These fresh rows saved 60 instructions relative to the best warm result. A further 937 rows retained the supplied clean-room programs or their optimized descendants. The full lineage is in [provenance.csv](provenance.csv).

## Testing the structural hypothesis

There are 26,902 official target entries. Four occur in the initial registers, leaving 26,898 required writes. For each puzzle, offsets include zero, integers 1 through 32 and every positive value through 4,096 reachable in at most two operations from the initial registers. Both signs were tested when the candidate product fit the puzzle limit. Inputs too small for even a pair were skipped.

The C++ scan tested 6,756,447 eligible values. It enumerated 18,253,385 unordered pair and 35,512,606 unordered triple witnesses with individual bit lengths in [12, 26]. An [independent streaming check](edge_verification.json) validated the arithmetic, bounds and legal offsets of all 53,765,991 witnesses. The table counts targets with at least one match.

| Test | All | Initial program at least 150 instructions | Shorter initial program |
|---|---:|---:|---:|
| Any 12–26-bit pair | 19,649 | 9,236 | 10,413 |
| Any 15–22-bit pair | 11,593 | 5,220 | 6,373 |
| 15–22-bit pair with both factors reused | 3,309 | 833 | 2,476 |
| 12–26-bit pair with both factors reused | 8,214 | 1,798 | 6,416 |
| Perturbed multiple including multiplier one | 11,922 | 1,920 | 10,002 |

Reuse means that each factor also participates in some candidate pair for another target in the same puzzle. This permissive test still does not establish that the pairs are economical to synthesize together. The reported 14,109 narrow hits were not reproduced with the specified offset dictionary. The perturbed-multiple test uses a smaller target of at least 1,000 and the nearest integer quotient up to 65,536. Both shifts and residuals are bounded by 4,096. Requiring a quotient of at least two leaves 10,901 hits. Tightening the residual to 32 leaves 7,763.

The initial per-puzzle minimum already used 801 of the selected product routes. The final submission used 812. The 406 initially long programs account for 11,122 of the 14,199 instructions separating this result from the public length sum.

## Method and evidence limits

- [scan.cpp](scan.cpp) uses the supplied clean-room arithmetic helpers and enumerates bounded divisors. [cover.hpp](cover.hpp) also detects product triangles, squares, perturbed multiples and common exact-division hubs. The proposed routes include 966 pairs, 33 triples, 3681 target-to-target arcs, 926 shifted product hubs and 0 exact-division hubs. The cost model uses heuristic fixed charges, greedy repricing and multiple restarts. Orienting parent arcs from smaller to larger targets prevents cycles. There is no global optimality certificate.
- [recover.cpp](recover.cpp) generated 373 nonempty helper sets. The supplied `gcg` reduced their combined construction cost from 5,755 to 4,891. [synth.cpp](synth.cpp) emits covered targets and uses arithmetic chains for uncovered targets. [repack.cpp](repack.cpp) reverses the order of demand and recomputes cheap values when 48 registers are full.
- All 1,000 fresh programs were presented to the supplied `hyperwalk`, `triwalk` and `gcg` binaries. The last of these hit its per-process time limit on 221 long rows. [bounded.cpp](bounded.cpp) reran the installed GCG engine with a time-limited final schedule and `reheat.cfg` on all 1,000. Only verified shorter outputs entered the running minimum. [splice.cpp](splice.cpp) tests rewrites sharing a helper among several calculations.
- [oracle.py](oracle.py) reads public solutions only to compute compact-JSON SHA-256 digests and the first reference's numeric lengths. Optimizers receive no public programs. [audit.json](audit.json) records zero canonical matches for both submissions across all IDs against zikuanqi and both local yeshenyue snapshots. Hash equality detects exact canonical duplicates. It cannot establish independent authorship on its own.
- The under-50% test is relative to each supplied clean-room seed. It compares sets of arithmetic instructions expressed as values with commutative inputs normalized, and separately compares helper values excluding initial values and targets. 957 fresh programs passed both Jaccard tests against both seeds. Only passing rows could enter the final selection through the fresh branch. Public instruction overlap was not measured, in keeping with the length-only boundary.

## Reproduction

Use this directory in WSL2 for `python3 -B run.py search`. The search requires the supplied neighboring project, the installed engines and C++20 with `-O3 -march=native`. It regenerates the outputs in place. Save the retained CSVs first if you need their exact bytes. Wall-clock searches can vary by machine load. Each stage uses at most three CPU workers. No GPU or network is required.

To recheck the retained winners from this directory in Windows PowerShell, run `python -B run.py audit`. This repeats the numeric and hash audit, reconstructs the selection, runs the supplied Windows verifier on both files and checks [the resulting records](checks.json). The pinned clean-room support code in `arithmetic.inc` and `chains.inc` came from the supplied forensic solver. [arithmetic.py](arithmetic.py) documents the extraction.

[Per-puzzle scan counts](all.stats.csv), [cover assignments](decisions.txt) and [per-puzzle costs](cover.csv) are retained for further search.
