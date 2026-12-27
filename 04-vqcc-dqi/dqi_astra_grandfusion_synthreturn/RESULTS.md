# 889-qubit DQI verification

Google verified all three draws. The mean score was **309.059121778 billion** at 328,270.090921 charged gates per shot. There were no value, scratch or phase failures across 307,200 shots. The five-draw engine screen was also clean on 512,000 shots. No upload was made.

The result is 0.808700209 billion below #18 and 1.308590013 billion below Blitz’s three-draw mean. It remains **4.727121778 billion above** the supplied 304.332 billion target. At 889 qubits and the same zero-error confidence factor, a score below that target requires a mean below 323,249.133485 gates. The remaining gap is 5,020.957436 gates per shot.

## Comparison on three official draws

| Circuit | Static gates | Charged mean | Default score (B) | Mean score (B) | Value errors | Phase errors |
|---|---:|---:|---:|---:|---:|---:|
| #18 | 329,927 | 329,129.059554 | 309.867782799 | 309.867821987 | 0 | 0 |
| Blitz #1 | 329,995 | 329,156.123301 | 309.893219755 | 310.367711791 | 1 | 0 |
| Merged with shared border | 329,264 | 328,465.952646 | 309.243366762 | 309.243521315 | 0 | 0 |
| Merged with border and trace scan | 329,037 | 328,270.090921 | 309.059129323 | 309.059121778 | 0 | 0 |

The two parent scores and stage counts come from the supplied local receipts. Blitz’s 309.893220 billion is its default draw. Its second draw had one value error. Each score uses its own 102,400-shot confidence adjustment. Different circuit hashes give different samples, so these are comparisons of independent draws. The published target is the number supplied in the brief. I did not check a live leaderboard.

## Mean charged gates by stage

| Stage | #18 | Blitz #1 | Merged | Final | Saved vs #18 | Saved vs Blitz |
|---|---:|---:|---:|---:|---:|---:|---:|
| Extraction | 56,207.000000 | 56,228.000000 | 56,249.000000 | 56,249.000000 | -42.000000 | -21.000000 |
| Terminal | 6,546.000000 | 6,420.000000 | 6,420.000000 | 6,420.000000 | 126.000000 | 0.000000 |
| Synthesis | 27,720.000000 | 27,720.000000 | 27,720.000000 | 27,720.000000 | 0.000000 | 0.000000 |
| Converter | 42,456.000000 | 42,051.000000 | 42,006.000000 | 42,006.000000 | 450.000000 | 45.000000 |
| Chien scan | 44,217.837240 | 44,217.829147 | 44,217.852565 | 44,021.792539 | 196.044701 | 196.036608 |
| Converter return | 47,268.204941 | 47,572.205016 | 47,223.180566 | 47,223.199756 | 45.005186 | 349.005260 |
| Synthesis return | 36,165.936315 | 36,165.937383 | 36,165.926706 | 36,165.940638 | -0.004323 | -0.003255 |
| Terminal return | 7,598.886387 | 7,523.874785 | 7,472.848249 | 7,472.877799 | 126.008587 | 50.996986 |
| Extraction return | 60,949.194671 | 61,257.276969 | 60,991.144561 | 60,991.280189 | -42.085518 | 265.996781 |
| Total | 329,129.059554 | 329,156.123301 | 328,465.952646 | 328,270.090921 | 858.968633 | 886.032380 |

Positive savings mean fewer charged gates. The CSV files retain full precision and the separate static counts. Each total was checked against the simulator. The Rust replay follows the classical guard stream. The scan is the remaining operation count after checking its CCX and CCZ identity.

The level-zero converter saved 405 gates after the jet compiler pass. Moving three terminal products into the existing hoist saved 126 per terminal direction at the expense of one 42-gate product per extraction direction. The net terminal saving was 168. A shared converter border saved another 45 per direction, bringing the first build to 663 fewer static gates than #18. The final scan closed 227 trace relations with 14 spare accumulators. Inactive masks reduce its mean gain to about 196. No savings are attributed to synthesis.

## What happened at the 33 heads

The native snapshot run read 33 divisions on each of 4,608 fixed-weight shots. All 152,064 restored heads matched the extension-field quotient. Merely paying the phase and retaining the product would give the wrong head 119,296 times. Of 119,296 nonzero cases, only 29 were correctable by multiplying by a nonzero base-field scalar. Of 57,344 adjacent same-root pairs with both pivots nonzero, none were equal and only 17 were base-field multiples. These observations rule out a direct substitution on the traced data. They do not exclude other projective algorithms.

In isolated testing, the 86-gate 12-bit phase was correct across 16,384 checks. The 220-gate extension-field phase gave zero phase errors and 24,570 wrong values across 24,576 round trips. The retained-child alternative was correct for 24,576 checks at 339 static gates but required 27 spare wires, giving 892 total qubits. The deployed 340-gate method used 24 helpers. Its 11,220 static restoration gates replace 66 point products, leaving 8,448 extra static gates on return. See METHOD.md for the algebra and the two restricted searches.

## Limit of optimizing the existing blocks separately

The 33 services currently average 339.937595 gates each. Holding all other charges fixed, each would need to average under 187.787370 to beat the target. The five independent full-domain multiplication and norm blocks plus the inverse require at least 206 gates even with free cleanup under the assumptions in SERVICE_BOUND.md. That leaves at least 601.017 gates to save elsewhere under those assumptions. This is a restricted mathematical bound. It does not rule out a different recurrence, nonlinear sharing across blocks or other circuit designs.

## Final draw receipts

| Verifier | Salt | Shots | Value or scratch | Phase only | Charged gates | Score | Status |
|---|---|---:|---:|---:|---:|---:|---|
| official | default | 102400 | 0 | 0 | 328270.0989355469 | 309059129323.14215 | PASS |
| official | grandfusion-889-A | 102400 | 0 | 0 | 328270.0316894531 | 309059066012.4134 | PASS |
| official | grandfusion-889-B | 102400 | 0 | 0 | 328270.1421386719 | 309059169997.94086 | PASS |
| engine | default | 102400 | 0 | 0 | 328270.0989355469 | 309059129323.14215 | PASS |
| engine | grandfusion-889-A | 102400 | 0 | 0 | 328270.0316894531 | 309059066012.4134 | PASS |
| engine | grandfusion-889-B | 102400 | 0 | 0 | 328270.1421386719 | 309059169997.94086 | PASS |
| engine | grandfusion-889-C | 102400 | 0 | 0 | 328270.10846679687 | 309059138296.60583 | PASS |
| engine | grandfusion-889-D | 102400 | 0 | 0 | 328269.9643847656 | 309059002646.5199 | PASS |

The first three engine draws match all official outcome fields exactly, apart from elapsed time. The five-draw engine mean is 328,270.069123 gates and 309.059101255 billion. The two implementations share the first 307,200 shots. The total is 512,000 distinct competition-style shots for this circuit. Smoke and component tests are separate. The verifier checks the phase only on shots with correct register and scratch values. Exceptional pivots and tail inputs remain possible.

## Reproduction and resource checks

The final circuit contains 66,560,776 operations at a peak of 889 qubits. The isolated Windows rebuild matched all 589,070,491 bytes and the complete resource ledger. All archive input hashes were checked. The package contains source and numerical witnesses, with zero compiled input circuits. The README in the source archive describes the required platform tools and official benchmark distribution.

The largest recorded native Windows Job Object memory charge was 1,953,202,176 bytes. The two-worker official WSL scope peaked at 2,751,733,760 bytes. It used the original file-backed allocator, zero swap and a 3,520 MiB limit. The largest observed process working-set peak in the native scan rebuilds was 2,461,732,864 bytes. These per-job measurements exclude unrelated processes and other WSL workloads. There is no aggregate whole-machine peak claim.

Circuit SHA-256 `2c100925857547f03ff5bc9bc37154b342597a3d6f2e62558ad653728464f2fa`

Source ZIP SHA-256 `1aaea5c82ac2955a0eb9cdfbc6e5d633e5740c3f650e9acc5dd95092c107b51d`

The evidence archive includes both candidates’ receipts and component experiments, the isolated rebuild comparisons, the source call ledger and the parent measurements used here. Both separately rebuildable candidates are under release. SHA256SUMS.txt lists the principal artifacts.
