<!-- SPDX-License-Identifier: Apache-2.0 -->
# R38 window selection

The standalone implementation is in `choose.cpp`. It reads only the terms, their count, the requested width and the seed. It stores no previous windows. All positions are zero-based. With the same seed and parent, a shorter request returns the corresponding prefix.

## What the selector does

1. Index exact factor equalities. Look for an immediately mergeable pair or the identity
   $a b c + a d e + f b (c+e) = a(b+d)e + (a+f)b(c+e)$, with juxtaposition denoting tensor product. For overlapping equality edges without a direct hit, try at most 20 directed flips on a scratch copy. Retain the indices touched before and after the flip.
2. Keep any such support first. Extend it in shuffled order, preferring independent factors on the axis with the largest occupied bit count. The latter is a cheap heuristic for available dimension. Independence can keep the true flattening rank close to the window size.
3. Otherwise, occasionally start with a four- to seven-term binary dependency from a shuffled basis. At each step eliminate a pivot from every candidate on each axis. A zero remainder lies in the span. Equal nonzero remainders on different original words mean their XOR lies in the span. The pair lookup compares the full remainders. Collisions can evict an opportunity. Some selections deliberately introduce an outside term before a component is exhausted.

The search for support is bounded and may miss reductions. It never certifies impossibility. Solver acceptance and map verification remain with the caller.

## VERIFIED on the frozen panel

Reproduce in PowerShell from the dimension_38 directory with the frozen common corpus and its sibling R37 present.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=Join-Path $PWD 'choose'
python -I -B guard.py choose/test.py
~~~

[Raw evidence](evidence.txt) includes hashes, build settings and sampled peak RSS. The [test](test.cpp) uses key 38217 with the common panel weights. It checks all 4,627 parents against their respective reference maps, including 127 seed or lift entries and 4,500 pool samples. There are 2,431 distinct parent multisets. The 4,525 contract cases cover every legal width at every n from 10 through 192, including dense collisions, zeros and high bits. A further 240 planted cases check support placement.

For each matched selection the independent test tries a merge after zero, one or two directed flips. It verifies the first witness by exact local and full-parent map equality. Counts are lower bounds for the windows that can shorten. Distinctness uses sorted multisets of actual factor triples, retaining multiplicity and dropping order. It does not quotient by basis changes.

| Measurement | R37 | R38 |
|---|---:|---:|
| Selections | 28,635 | 28,635 |
| Distinct windows | 28,601 | 27,101 |
| Full windows passing R37 dimension filter | 2,729 | 13,149 |
| Any prefix of width at least ten passing that filter | 7,951 | 21,029 |
| Verified shorter windows | 1,131 | 3,019 |
| Shortenable ten-term prefixes of those windows | 920 | 3,019 |
| Distinct touched supports of verified rewrites | 283 | 328 |
| Distinct source parents with a verified rewrite | 219 | 252 |
| Distinct resulting shorter parent multisets | 240 | 267 |
| Other distinct connected windows | 375 | 1,406 |
| Lift windows spanning multiple input groups | 3,882 | 3,723 |
| Mean selector time in one run, microseconds | 133.8 | 9.32032 |

The 3,019 R38 witnesses comprise 1,265 direct merges, 1,710 one-flip merges and 44 two-flip merges. They were all in pool states above the family minimum. No seed or lift shortened and no family minimum improved. Repeated support with different surrounding terms explains why the window count exceeds the distinct support count.

The dimension filter is the sum of the two smaller factor ranks at most 13. A connected window here has no witness from this check, maximum flattening rank below its width, every term participating in dependencies on at least two axes, and one connected component under all factor dependencies. This is a structural measure of exploration. Lift groups use support in the lower half, upper half or both halves of the first factor. R38 trades some overall variety and lift mixing for more connected windows and verified rewrites. Timing covers selection alone on one guarded CPU, with validation outside the timed interval.

## PROJECTED

The higher count of distinct connected windows may help search beyond isolated blocks. The test establishes no global rank improvement, circuit saving or end-to-end speedup.
