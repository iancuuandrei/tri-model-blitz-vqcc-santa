# DQI return-pass results

The 889-qubit circuit has 329,927 static Toffolis. It passed 3/3 official draws and averaged **309.867822 billion**. The official sample comprises 307,200 shots with 0 value or scratch errors and 0 additional phase errors. This is 78.8706× the archived sample performance, using the locally recorded reference cost of 24,439,463,583,672.93. The 304.332 and 298 billion targets were missed.

Compared with the byte-rebuilt V2 parent, the reduction is 638 static gates and 649.130 mean charged gates per shot. Cost improved by 0.611141 billion (0.1968%). The new circuit has 69,476,928 operations, an increase of 2,533,266, mainly from classical control. The cost metric does not measure total wall-clock time.

## Draws

| Implementation | Salt | Shots | Value | Phase only | Mean charged gates | Cost in billions |
|---|---|---:|---:|---:|---:|---:|
| official | default | 102,400 | 0 | 0 | 329,129.017930 | 309.867783 |
| official | return-889-A | 102,400 | 0 | 0 | 329,129.075439 | 309.867837 |
| official | return-889-B | 102,400 | 0 | 0 | 329,129.085293 | 309.867846 |
| engine | default | 102,400 | 0 | 0 | 329,129.017930 | 309.867783 |
| engine | return-889-A | 102,400 | 0 | 0 | 329,129.075439 | 309.867837 |
| engine | return-889-B | 102,400 | 0 | 0 | 329,129.085293 | 309.867846 |
| engine | return-889-C | 102,400 | 0 | 0 | 329,129.545020 | 309.868279 |
| engine | return-889-D | 102,400 | 0 | 0 | 329,129.125459 | 309.867884 |

The first three engine draws use the same samples as the official draws. They agree on errors, counts, reaction depth and score. The engine includes two additional salts. Its 512,000 shots had 0 value or scratch errors and 0 additional phase errors. There are 512,000 distinct competition-style shots across both runs. The verifier derives samples from the circuit hash and salt, so the parent and candidate are not paired by shot. The parent comparison uses the three existing engine receipts for its independently reproduced hash. Both means use separate 102,400-shot prices.

The independent Windows smoke test used 256 shots per support weight from 18 through 35 and observed 0 value or scratch and 0 phase-only errors. The isolated 220-gate phase had zero errors in 61,440 positive checks. Omitting a correction intentionally produced 1,008 phase failures in 12,288 negative checks. Those are tests of a deliberately broken component. Rare exceptional inputs remain possible.

## Four return stages

| Stage | Forward | Parent return | New return | Mean saved | New premium |
|---|---:|---:|---:|---:|---:|
| synthesis | 27,720 | 36,165.928 | 36,165.936 | -0.008 | 8,445.936 |
| converter | 42,456 | 47,572.207 | 47,268.205 | 304.002 | 4,812.205 |
| extract | 56,207 | 61,253.333 | 60,949.195 | 304.138 | 4,742.195 |
| terminal | 6,546 | 7,639.887 | 7,598.886 | 41.000 | 1,052.886 |

The parent premium is 19,702.355 and the new premium is 19,053.222 charged gates. The 19,745 figure refers to a different generation of the decoder. The new implementation saves 19 gates on each of 32 norm and quotient phase services, plus 30 net static gates in the terminal return. Synthesis remains the largest premium. Each of its 33 measured head pairs still requires the 340-gate division. The two target costs require another 5,879.9 and 12,605.5 mean gates respectively at zero errors and the same width.

## Reproduction and limits

The archive contains the specialized source, pinned upstream v12 source, postpasses, exact coefficient reconstruction, SAT solver script, build scripts, proofs and notices. No compiled circuit is loaded as input. The original oriented input forms and the GF(64) Boolean layout are inherited mathematical certificates. The rank search can produce different, equally valid representatives. The coefficient check reconstructs the exact coefficients for the chosen input bases. This release covers DQI alone. It does not establish a prize ruling or leaderboard position.

The Windows and Linux emissions agree byte for byte before and after the postpasses. A fresh extraction of source.zip produced all 615,319,783 bytes identically. SHA-256 is `79257b0965dfdd41816ab893a134e7addacbcb70c4848a6e0990bbd76c720189`. The official verifier and its Linux Kickmix binary were separately hash-checked. The official process used a generic file-backed C++ allocator to limit resident memory during reaction-depth calculation. No verifier source or scoring code changed. Both validation runs used two workers, serially, inside a cgroup capped at 3,520 MiB with swap disabled. Recorded memory peaks in bytes are {"official": 2751819776, "engine": 1285472256}.

See [the arithmetic audit](METHOD.md), [the path ledger](charge_paths.csv), [the synthesis inventory](synthesis_slots.csv), [the quotient inventory](quotient_sites.csv), [the stage comparison](return_comparison.csv), [the draw results](results.json) and [the build instructions](REBUILD.md). No upload was made.
