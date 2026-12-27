# Astra Santa 73 — measured results

Both full submissions passed the unmodified local elf-calc verifier and the Fable Python replay, each with 1,000 puzzles and zero errors. Neither score target nor the borrowing target was reached. No Kaggle submission was made.

| Track | Supplied | Final | Saved | Improved rows | Regressions | Goal | Above goal |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 123,778 | 123,778 | 0 | 0 | 0 | 122,500 | 1,278 |
| B | 134,057 | 134,048 | 9 | 9 | 0 | 129,000 | 5,048 |

The delivered frontier file is the original seed, byte for byte. It remains 48 operations above the 123,730 comparison supplied in the brief. The supplied comparison is not a live leaderboard measurement.

The C++ solver was written for this task. Each track was optimized from its own supplied submission, and B received no A programs. The ranking selects puzzle IDs only. The provenance of the earlier B seed was supplied in the brief and was not independently reconstructed.

## Changed puzzles

| Track | ID | Dossier family | Priority | Before | After | Saved | Readers per shared value | Stage |
|---|---|---|---:|---:|---:|---:|---:|---|
| B | scored_0087 | independent | 24 | 260 | 259 | 1 | 1.5926 → 1.6250 | B17 |
| B | scored_0182 | shared | — | 120 | 119 | 1 | 2.0698 → 2.0000 | B7 |
| B | scored_0466 | mixed | — | 182 | 181 | 1 | 1.5067 → 1.4933 | B7 |
| B | scored_0573 | mixed | — | 178 | 177 | 1 | 1.6615 → 1.6769 | B6 |
| B | scored_0682 | independent | 82 | 289 | 288 | 1 | 1.9770 → 2.0233 | B14 |
| B | scored_0796 | independent | 118 | 231 | 230 | 1 | 1.6941 → 1.6706 | B10 |
| B | scored_0895 | multiplicative | — | 114 | 113 | 1 | 1.4906 → 1.4444 | B13 |
| B | scored_0953 | independent | 197 | 182 | 181 | 1 | 1.5946 → 1.5946 | B1 |
| B | scored_0974 | independent | 121 | 241 | 240 | 1 | 1.6310 → 1.6310 | B7 |

On B, scored_0796 provides a concrete joint improvement. Removing 3,643, 18,227 and 202,867 allowed the program to substitute 340 and 2,788. The new value 340 supplies 3,589 and 16,769. The latter also unlocks 16,770 and 16,771. The other helper, 2,788, serves both 15,430 and 18,218. The full row went from 231 to 230 operations.

The four-value B17 move on scored_0087 created the shared intermediate 135,394,402 in three operations. It removed 5,163,152, 6,038,396,000, 6,043,559,152 and 140,685,762,820,053. The following identities show how the three new instructions feed both branches. The final three lines replace existing definitions at unchanged cost.

~~~text
735174          = 7426 × 99
946814          = 735174 + 211640
135394402       = 946814 × 143
172931047       = 135394402 + 37536645
6043680067      = 5870749020 + 172931047
140685589889006 = 140685725283408 − 135394402
~~~

## Highest-priority puzzles

| Rank | ID | A operations | B operations | A private nodes | B private nodes | A / B peak slots |
|---:|---|---:|---:|---:|---:|---:|
| 1 | scored_0031 | 232 | 259 | 100 | 119 | 48 / 48 |
| 2 | scored_0183 | 264 | 296 | 118 | 166 | 48 / 48 |
| 3 | scored_0844 | 240 | 275 | 104 | 113 | 48 / 48 |

These are seed measurements. On scored_0183 both programs fill all 48 slots. B spends 48 extra operations in private cones and 16 fewer elsewhere, for a net cost of 32. Its 195 direct shared reads over 101 boundary values give 1.931 readers per value, above A’s 147 over 94, or 1.564. A higher ratio can coexist with longer private expressions.

## Borrowing

For each target, trace its first definition backwards through intermediates which are read once and are not targets themselves. Count every non-start boundary value once per reading target. R is the number of distinct such values, summed separately per puzzle. Readers per R is the pooled read count divided by R. Borrowed reads per target subtracts R from reads and divides by the number of targets requiring computation. The 2.0 goal refers to readers per R.

| Cohort | Puzzles | A readers/R | B readers/R | A borrowed/target | B borrowed/target |
|---|---:|---|---|---|---|
| all | 1000 | 1.588179 → 1.588179 | 1.628646 → 1.628620 | 1.093241 → 1.093241 | 1.229199 → 1.229125 |
| independent | 241 | 1.507604 → 1.507604 | 1.570319 → 1.570552 | 1.227239 → 1.227239 | 1.490513 → 1.490955 |
| independent_20b | 7 | 1.507576 → 1.507576 | 1.503597 → 1.503597 | 0.690722 → 0.690722 | 0.721649 → 0.721649 |
| independent_30b | 12 | 1.427083 → 1.427083 | 1.405660 → 1.405660 | 0.754601 → 0.754601 | 0.791411 → 0.791411 |
| independent_40b | 88 | 1.433955 → 1.433955 | 1.458848 → 1.458848 | 0.905840 → 0.905840 | 1.032181 → 1.032181 |
| independent_50b | 74 | 1.530308 → 1.530308 | 1.561664 → 1.561338 | 1.341704 → 1.341704 | 1.543946 → 1.543049 |
| independent_60b | 60 | 1.562671 → 1.562671 | 1.705435 → 1.706597 | 1.608259 → 1.608259 | 2.172991 → 2.175781 |
| priority_large_215 | 215 | 1.508284 → 1.508284 | 1.575263 → 1.575506 | 1.246202 → 1.246202 | 1.525116 → 1.525581 |
| mixed | 251 | 1.531209 → 1.531209 | 1.576655 → 1.576655 | 1.106024 → 1.106024 | 1.288835 → 1.288835 |
| shared | 247 | 1.751839 → 1.751839 | 1.784703 → 1.784422 | 1.129142 → 1.129142 | 1.185500 → 1.185075 |
| multiplicative | 234 | 1.622981 → 1.622981 | 1.638903 → 1.638641 | 0.918514 → 0.918514 | 0.966297 → 0.965998 |
| tiny | 27 | 1.482993 → 1.482993 | 1.568493 → 1.568493 | 0.522059 → 0.522059 | 0.610294 → 0.610294 |

The dossier’s 1.43 is specific to the 30- and 40-bit frontier groups. In the independent family, B had higher readers per R and used more instructions than A. This comparison does not establish a causal effect. Moving the private-cone boundary can also change the denominator. The 241 family-labelled independent puzzles differ from the 242 priority rows by scored_0635. The 215 large rows use the dossier reference length above 120.

## What was searched

Every scored puzzle was searched on each track. The original seed of each track passed the official check before search. A topological schedule is accepted only with legal last-use slot reuse, positive results, exact division, the per-puzzle limit and complete target coverage. The set of tested replacements and the scheduling search are bounded. The absence of a shorter program found by a pass does not certify local or global optimality.

* A3 examined 77,753 multi-root bundles and generated 11,229,505 expression entries. Its net gain was 0. The beam is capped at 26 states, with up to 128 retained options per root. Each candidate counts reused helpers and original ancestors by set union.
* B3 examined 78,700 multi-root bundles and generated 16,090,770 expression entries. Its net gain was 0. The beam is capped at 26 states, with up to 128 retained options per root. Each candidate counts reused helpers and original ancestors by set union.
* A13 tested 137,202 candidate hub groups across 1,000 rows with a net gain of 0. Each suspended hub had to be reconstructed before output.
* B13 tested 427,952 candidate hub groups across 1,000 rows with a net gain of 1. Each suspended hub had to be reconstructed before output.
* A15 tested 23,479 candidate hub groups across 1,000 rows with a net gain of 0. Each suspended hub had to be reconstructed before output.
* B17 tested 12,860 candidate hub groups across 1,000 rows with a net gain of 1. Each suspended hub had to be reconstructed before output.
* The final A18 and B18 passes added neutral substitutions to the virtual-hub search. Both completed all 1,000 puzzles with no further gain.
* On frontier scored_0051, the duplicate value 16,003 occurs at zero-based steps 17 and 129. Merging it in the supplied order requires 49 slots at seven writes. The pressure walk and bounded forward and reverse order searches did not find a legal 258-operation program. The duplicate remains in the output.
* B16 was stopped by its own PID after 21 completed rows with no gain. B17 prioritizes smaller hub values, caps the number of hub dictionaries per row and scans the complete set. The optional fixed-order packing diagnostic originally failed on a compiler-dependent state copy and was rerun after switching the state input to a reference.

Each solver is single-threaded, with at most two search processes active. GPU access was disabled. Observed solver peak working sets were below 40 MB in the sampled passes. This was process sampling, not continuous aggregate process accounting.

## Reproduction and audit trail

The admitted-row replay regenerated each accepted checkpoint and both final SHA-256 digests from the corresponding original seed. See [reproduce.log](reproduce.log). Arithmetic, physical slot allocation, fixed-DAG scheduling and the mutable pair index passed the checks in [tests.log](tests.log).

Build and replay commands are in [README.md](README.md). [gains.csv](gains.csv) holds all 1,000 paired rows. [RESULTS.json](RESULTS.json) contains the per-puzzle counts, stages, verification commands, exact transcripts, digests and raw measurement counters. Each ledger counts candidate events, including overlapping or repeated cuts. Counts are not proofs of distinct solutions.

* input_sha256 `b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428`
* verifier_sha256 `1140c8fa89dc041455168d517a69c7fd0650d2c92c284365dde8acfa0ce8ac23`
* python_referee_sha256 `d722f7698d2f523d871562e212728ddf2ab22c3524e64a7b2fc73ed9e8e6e624`
* A seed `9f8bc3a5e904cd11d9376c00a76a5cc019f5e679a4e47f3763b4d2660558c2f0`
* A output `9f8bc3a5e904cd11d9376c00a76a5cc019f5e679a4e47f3763b4d2660558c2f0`
* B seed `fc6de3552ab91e02f6b3c01e20c49ddae19202e2687795f0d81e3d92ad732cae`
* B output `ea09d81eb6da4f7ab72121eccd38beef8f3d1601cff6427d507b0b994d39da54`

## Exact final verification output

### Track A

~~~text
VERIFIED puzzles=1000 score=123778 coverage=InitialAndWrites input_sha256=b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428 submission_sha256=9f8bc3a5e904cd11d9376c00a76a5cc019f5e679a4e47f3763b4d2660558c2f0
family=unlabelled puzzles=1000 score=123778 lower_bound=26898
~~~

Python referee replayed 1,000 puzzles with 0 errors and a score of 123,778.

### Track B

~~~text
VERIFIED puzzles=1000 score=134048 coverage=InitialAndWrites input_sha256=b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428 submission_sha256=ea09d81eb6da4f7ab72121eccd38beef8f3d1601cff6427d507b0b994d39da54
family=unlabelled puzzles=1000 score=134048 lower_bound=26898
~~~

Python referee replayed 1,000 puzzles with 0 errors and a score of 134,048.

<details><summary>All 1,000 paired puzzle lengths and gains</summary>

| ID | A before | A after | A gain | B before | B after | B gain |
|---|---:|---:|---:|---:|---:|---:|
| scored_0001 | 213 | 213 | 0 | 240 | 240 | 0 |
| scored_0002 | 227 | 227 | 0 | 260 | 260 | 0 |
| scored_0003 | 180 | 180 | 0 | 204 | 204 | 0 |
| scored_0004 | 199 | 199 | 0 | 217 | 217 | 0 |
| scored_0005 | 46 | 46 | 0 | 48 | 48 | 0 |
| scored_0006 | 107 | 107 | 0 | 107 | 107 | 0 |
| scored_0007 | 127 | 127 | 0 | 131 | 131 | 0 |
| scored_0008 | 102 | 102 | 0 | 103 | 103 | 0 |
| scored_0009 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0010 | 167 | 167 | 0 | 182 | 182 | 0 |
| scored_0011 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0012 | 164 | 164 | 0 | 177 | 177 | 0 |
| scored_0013 | 162 | 162 | 0 | 178 | 178 | 0 |
| scored_0014 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0015 | 205 | 205 | 0 | 235 | 235 | 0 |
| scored_0016 | 120 | 120 | 0 | 121 | 121 | 0 |
| scored_0017 | 105 | 105 | 0 | 116 | 116 | 0 |
| scored_0018 | 108 | 108 | 0 | 108 | 108 | 0 |
| scored_0019 | 22 | 22 | 0 | 22 | 22 | 0 |
| scored_0020 | 228 | 228 | 0 | 262 | 262 | 0 |
| scored_0021 | 36 | 36 | 0 | 36 | 36 | 0 |
| scored_0022 | 100 | 100 | 0 | 102 | 102 | 0 |
| scored_0023 | 146 | 146 | 0 | 165 | 165 | 0 |
| scored_0024 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0025 | 114 | 114 | 0 | 114 | 114 | 0 |
| scored_0026 | 164 | 164 | 0 | 183 | 183 | 0 |
| scored_0027 | 99 | 99 | 0 | 100 | 100 | 0 |
| scored_0028 | 116 | 116 | 0 | 117 | 117 | 0 |
| scored_0029 | 34 | 34 | 0 | 35 | 35 | 0 |
| scored_0030 | 173 | 173 | 0 | 193 | 193 | 0 |
| scored_0031 | 232 | 232 | 0 | 259 | 259 | 0 |
| scored_0032 | 97 | 97 | 0 | 99 | 99 | 0 |
| scored_0033 | 197 | 197 | 0 | 219 | 219 | 0 |
| scored_0034 | 156 | 156 | 0 | 172 | 172 | 0 |
| scored_0035 | 98 | 98 | 0 | 100 | 100 | 0 |
| scored_0036 | 214 | 214 | 0 | 243 | 243 | 0 |
| scored_0037 | 182 | 182 | 0 | 201 | 201 | 0 |
| scored_0038 | 131 | 131 | 0 | 147 | 147 | 0 |
| scored_0039 | 101 | 101 | 0 | 108 | 108 | 0 |
| scored_0040 | 158 | 158 | 0 | 179 | 179 | 0 |
| scored_0041 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0042 | 154 | 154 | 0 | 169 | 169 | 0 |
| scored_0043 | 200 | 200 | 0 | 220 | 220 | 0 |
| scored_0044 | 71 | 71 | 0 | 72 | 72 | 0 |
| scored_0045 | 144 | 144 | 0 | 158 | 158 | 0 |
| scored_0046 | 27 | 27 | 0 | 27 | 27 | 0 |
| scored_0047 | 157 | 157 | 0 | 174 | 174 | 0 |
| scored_0048 | 127 | 127 | 0 | 138 | 138 | 0 |
| scored_0049 | 137 | 137 | 0 | 155 | 155 | 0 |
| scored_0050 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0051 | 259 | 259 | 0 | 302 | 302 | 0 |
| scored_0052 | 97 | 97 | 0 | 101 | 101 | 0 |
| scored_0053 | 107 | 107 | 0 | 107 | 107 | 0 |
| scored_0054 | 168 | 168 | 0 | 191 | 191 | 0 |
| scored_0055 | 69 | 69 | 0 | 76 | 76 | 0 |
| scored_0056 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0057 | 200 | 200 | 0 | 224 | 224 | 0 |
| scored_0058 | 246 | 246 | 0 | 292 | 292 | 0 |
| scored_0059 | 122 | 122 | 0 | 134 | 134 | 0 |
| scored_0060 | 238 | 238 | 0 | 267 | 267 | 0 |
| scored_0061 | 4 | 4 | 0 | 4 | 4 | 0 |
| scored_0062 | 133 | 133 | 0 | 144 | 144 | 0 |
| scored_0063 | 100 | 100 | 0 | 101 | 101 | 0 |
| scored_0064 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0065 | 34 | 34 | 0 | 34 | 34 | 0 |
| scored_0066 | 36 | 36 | 0 | 36 | 36 | 0 |
| scored_0067 | 246 | 246 | 0 | 282 | 282 | 0 |
| scored_0068 | 114 | 114 | 0 | 116 | 116 | 0 |
| scored_0069 | 259 | 259 | 0 | 298 | 298 | 0 |
| scored_0070 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0071 | 100 | 100 | 0 | 108 | 108 | 0 |
| scored_0072 | 99 | 99 | 0 | 99 | 99 | 0 |
| scored_0073 | 107 | 107 | 0 | 111 | 111 | 0 |
| scored_0074 | 194 | 194 | 0 | 220 | 220 | 0 |
| scored_0075 | 240 | 240 | 0 | 276 | 276 | 0 |
| scored_0076 | 128 | 128 | 0 | 140 | 140 | 0 |
| scored_0077 | 95 | 95 | 0 | 98 | 98 | 0 |
| scored_0078 | 98 | 98 | 0 | 101 | 101 | 0 |
| scored_0079 | 127 | 127 | 0 | 129 | 129 | 0 |
| scored_0080 | 135 | 135 | 0 | 147 | 147 | 0 |
| scored_0081 | 109 | 109 | 0 | 118 | 118 | 0 |
| scored_0082 | 92 | 92 | 0 | 92 | 92 | 0 |
| scored_0083 | 160 | 160 | 0 | 176 | 176 | 0 |
| scored_0084 | 37 | 37 | 0 | 38 | 38 | 0 |
| scored_0085 | 84 | 84 | 0 | 86 | 86 | 0 |
| scored_0086 | 95 | 95 | 0 | 96 | 96 | 0 |
| scored_0087 | 229 | 229 | 0 | 260 | 259 | 1 |
| scored_0088 | 189 | 189 | 0 | 213 | 213 | 0 |
| scored_0089 | 103 | 103 | 0 | 108 | 108 | 0 |
| scored_0090 | 161 | 161 | 0 | 177 | 177 | 0 |
| scored_0091 | 23 | 23 | 0 | 23 | 23 | 0 |
| scored_0092 | 33 | 33 | 0 | 34 | 34 | 0 |
| scored_0093 | 95 | 95 | 0 | 99 | 99 | 0 |
| scored_0094 | 233 | 233 | 0 | 267 | 267 | 0 |
| scored_0095 | 31 | 31 | 0 | 31 | 31 | 0 |
| scored_0096 | 160 | 160 | 0 | 179 | 179 | 0 |
| scored_0097 | 86 | 86 | 0 | 88 | 88 | 0 |
| scored_0098 | 172 | 172 | 0 | 188 | 188 | 0 |
| scored_0099 | 118 | 118 | 0 | 119 | 119 | 0 |
| scored_0100 | 116 | 116 | 0 | 117 | 117 | 0 |
| scored_0101 | 108 | 108 | 0 | 119 | 119 | 0 |
| scored_0102 | 112 | 112 | 0 | 113 | 113 | 0 |
| scored_0103 | 38 | 38 | 0 | 38 | 38 | 0 |
| scored_0104 | 215 | 215 | 0 | 240 | 240 | 0 |
| scored_0105 | 136 | 136 | 0 | 149 | 149 | 0 |
| scored_0106 | 202 | 202 | 0 | 222 | 222 | 0 |
| scored_0107 | 229 | 229 | 0 | 258 | 258 | 0 |
| scored_0108 | 171 | 171 | 0 | 184 | 184 | 0 |
| scored_0109 | 108 | 108 | 0 | 108 | 108 | 0 |
| scored_0110 | 151 | 151 | 0 | 172 | 172 | 0 |
| scored_0111 | 185 | 185 | 0 | 202 | 202 | 0 |
| scored_0112 | 200 | 200 | 0 | 217 | 217 | 0 |
| scored_0113 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0114 | 156 | 156 | 0 | 173 | 173 | 0 |
| scored_0115 | 195 | 195 | 0 | 215 | 215 | 0 |
| scored_0116 | 79 | 79 | 0 | 81 | 81 | 0 |
| scored_0117 | 174 | 174 | 0 | 192 | 192 | 0 |
| scored_0118 | 95 | 95 | 0 | 102 | 102 | 0 |
| scored_0119 | 192 | 192 | 0 | 214 | 214 | 0 |
| scored_0120 | 173 | 173 | 0 | 195 | 195 | 0 |
| scored_0121 | 42 | 42 | 0 | 43 | 43 | 0 |
| scored_0122 | 147 | 147 | 0 | 163 | 163 | 0 |
| scored_0123 | 202 | 202 | 0 | 227 | 227 | 0 |
| scored_0124 | 24 | 24 | 0 | 25 | 25 | 0 |
| scored_0125 | 95 | 95 | 0 | 95 | 95 | 0 |
| scored_0126 | 4 | 4 | 0 | 4 | 4 | 0 |
| scored_0127 | 95 | 95 | 0 | 96 | 96 | 0 |
| scored_0128 | 98 | 98 | 0 | 98 | 98 | 0 |
| scored_0129 | 252 | 252 | 0 | 291 | 291 | 0 |
| scored_0130 | 22 | 22 | 0 | 22 | 22 | 0 |
| scored_0131 | 87 | 87 | 0 | 90 | 90 | 0 |
| scored_0132 | 91 | 91 | 0 | 94 | 94 | 0 |
| scored_0133 | 197 | 197 | 0 | 214 | 214 | 0 |
| scored_0134 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0135 | 84 | 84 | 0 | 86 | 86 | 0 |
| scored_0136 | 95 | 95 | 0 | 96 | 96 | 0 |
| scored_0137 | 48 | 48 | 0 | 49 | 49 | 0 |
| scored_0138 | 86 | 86 | 0 | 90 | 90 | 0 |
| scored_0139 | 163 | 163 | 0 | 184 | 184 | 0 |
| scored_0140 | 146 | 146 | 0 | 155 | 155 | 0 |
| scored_0141 | 113 | 113 | 0 | 118 | 118 | 0 |
| scored_0142 | 105 | 105 | 0 | 114 | 114 | 0 |
| scored_0143 | 112 | 112 | 0 | 113 | 113 | 0 |
| scored_0144 | 103 | 103 | 0 | 109 | 109 | 0 |
| scored_0145 | 207 | 207 | 0 | 224 | 224 | 0 |
| scored_0146 | 244 | 244 | 0 | 273 | 273 | 0 |
| scored_0147 | 87 | 87 | 0 | 87 | 87 | 0 |
| scored_0148 | 154 | 154 | 0 | 171 | 171 | 0 |
| scored_0149 | 16 | 16 | 0 | 16 | 16 | 0 |
| scored_0150 | 153 | 153 | 0 | 169 | 169 | 0 |
| scored_0151 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0152 | 103 | 103 | 0 | 104 | 104 | 0 |
| scored_0153 | 91 | 91 | 0 | 93 | 93 | 0 |
| scored_0154 | 140 | 140 | 0 | 163 | 163 | 0 |
| scored_0155 | 209 | 209 | 0 | 233 | 233 | 0 |
| scored_0156 | 108 | 108 | 0 | 109 | 109 | 0 |
| scored_0157 | 139 | 139 | 0 | 155 | 155 | 0 |
| scored_0158 | 136 | 136 | 0 | 146 | 146 | 0 |
| scored_0159 | 200 | 200 | 0 | 219 | 219 | 0 |
| scored_0160 | 166 | 166 | 0 | 189 | 189 | 0 |
| scored_0161 | 139 | 139 | 0 | 155 | 155 | 0 |
| scored_0162 | 131 | 131 | 0 | 133 | 133 | 0 |
| scored_0163 | 233 | 233 | 0 | 267 | 267 | 0 |
| scored_0164 | 106 | 106 | 0 | 113 | 113 | 0 |
| scored_0165 | 226 | 226 | 0 | 253 | 253 | 0 |
| scored_0166 | 194 | 194 | 0 | 216 | 216 | 0 |
| scored_0167 | 229 | 229 | 0 | 273 | 273 | 0 |
| scored_0168 | 253 | 253 | 0 | 289 | 289 | 0 |
| scored_0169 | 92 | 92 | 0 | 93 | 93 | 0 |
| scored_0170 | 199 | 199 | 0 | 222 | 222 | 0 |
| scored_0171 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0172 | 145 | 145 | 0 | 156 | 156 | 0 |
| scored_0173 | 166 | 166 | 0 | 186 | 186 | 0 |
| scored_0174 | 115 | 115 | 0 | 116 | 116 | 0 |
| scored_0175 | 89 | 89 | 0 | 90 | 90 | 0 |
| scored_0176 | 96 | 96 | 0 | 98 | 98 | 0 |
| scored_0177 | 103 | 103 | 0 | 104 | 104 | 0 |
| scored_0178 | 96 | 96 | 0 | 100 | 100 | 0 |
| scored_0179 | 186 | 186 | 0 | 215 | 215 | 0 |
| scored_0180 | 77 | 77 | 0 | 77 | 77 | 0 |
| scored_0181 | 29 | 29 | 0 | 29 | 29 | 0 |
| scored_0182 | 118 | 118 | 0 | 120 | 119 | 1 |
| scored_0183 | 264 | 264 | 0 | 296 | 296 | 0 |
| scored_0184 | 110 | 110 | 0 | 111 | 111 | 0 |
| scored_0185 | 124 | 124 | 0 | 126 | 126 | 0 |
| scored_0186 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0187 | 85 | 85 | 0 | 86 | 86 | 0 |
| scored_0188 | 87 | 87 | 0 | 90 | 90 | 0 |
| scored_0189 | 111 | 111 | 0 | 111 | 111 | 0 |
| scored_0190 | 106 | 106 | 0 | 108 | 108 | 0 |
| scored_0191 | 100 | 100 | 0 | 100 | 100 | 0 |
| scored_0192 | 111 | 111 | 0 | 112 | 112 | 0 |
| scored_0193 | 111 | 111 | 0 | 121 | 121 | 0 |
| scored_0194 | 140 | 140 | 0 | 155 | 155 | 0 |
| scored_0195 | 105 | 105 | 0 | 118 | 118 | 0 |
| scored_0196 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0197 | 104 | 104 | 0 | 108 | 108 | 0 |
| scored_0198 | 190 | 190 | 0 | 210 | 210 | 0 |
| scored_0199 | 88 | 88 | 0 | 91 | 91 | 0 |
| scored_0200 | 98 | 98 | 0 | 98 | 98 | 0 |
| scored_0201 | 132 | 132 | 0 | 143 | 143 | 0 |
| scored_0202 | 107 | 107 | 0 | 109 | 109 | 0 |
| scored_0203 | 187 | 187 | 0 | 214 | 214 | 0 |
| scored_0204 | 188 | 188 | 0 | 208 | 208 | 0 |
| scored_0205 | 117 | 117 | 0 | 127 | 127 | 0 |
| scored_0206 | 138 | 138 | 0 | 154 | 154 | 0 |
| scored_0207 | 209 | 209 | 0 | 235 | 235 | 0 |
| scored_0208 | 201 | 201 | 0 | 220 | 220 | 0 |
| scored_0209 | 209 | 209 | 0 | 233 | 233 | 0 |
| scored_0210 | 82 | 82 | 0 | 84 | 84 | 0 |
| scored_0211 | 37 | 37 | 0 | 37 | 37 | 0 |
| scored_0212 | 19 | 19 | 0 | 19 | 19 | 0 |
| scored_0213 | 94 | 94 | 0 | 95 | 95 | 0 |
| scored_0214 | 123 | 123 | 0 | 123 | 123 | 0 |
| scored_0215 | 149 | 149 | 0 | 165 | 165 | 0 |
| scored_0216 | 109 | 109 | 0 | 110 | 110 | 0 |
| scored_0217 | 203 | 203 | 0 | 226 | 226 | 0 |
| scored_0218 | 260 | 260 | 0 | 304 | 304 | 0 |
| scored_0219 | 106 | 106 | 0 | 108 | 108 | 0 |
| scored_0220 | 99 | 99 | 0 | 106 | 106 | 0 |
| scored_0221 | 34 | 34 | 0 | 34 | 34 | 0 |
| scored_0222 | 32 | 32 | 0 | 32 | 32 | 0 |
| scored_0223 | 183 | 183 | 0 | 200 | 200 | 0 |
| scored_0224 | 164 | 164 | 0 | 185 | 185 | 0 |
| scored_0225 | 97 | 97 | 0 | 105 | 105 | 0 |
| scored_0226 | 107 | 107 | 0 | 115 | 115 | 0 |
| scored_0227 | 109 | 109 | 0 | 111 | 111 | 0 |
| scored_0228 | 100 | 100 | 0 | 100 | 100 | 0 |
| scored_0229 | 131 | 131 | 0 | 143 | 143 | 0 |
| scored_0230 | 197 | 197 | 0 | 221 | 221 | 0 |
| scored_0231 | 163 | 163 | 0 | 179 | 179 | 0 |
| scored_0232 | 149 | 149 | 0 | 164 | 164 | 0 |
| scored_0233 | 32 | 32 | 0 | 32 | 32 | 0 |
| scored_0234 | 168 | 168 | 0 | 185 | 185 | 0 |
| scored_0235 | 183 | 183 | 0 | 202 | 202 | 0 |
| scored_0236 | 100 | 100 | 0 | 107 | 107 | 0 |
| scored_0237 | 29 | 29 | 0 | 29 | 29 | 0 |
| scored_0238 | 128 | 128 | 0 | 138 | 138 | 0 |
| scored_0239 | 160 | 160 | 0 | 179 | 179 | 0 |
| scored_0240 | 100 | 100 | 0 | 103 | 103 | 0 |
| scored_0241 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0242 | 145 | 145 | 0 | 159 | 159 | 0 |
| scored_0243 | 102 | 102 | 0 | 109 | 109 | 0 |
| scored_0244 | 168 | 168 | 0 | 186 | 186 | 0 |
| scored_0245 | 101 | 101 | 0 | 105 | 105 | 0 |
| scored_0246 | 108 | 108 | 0 | 108 | 108 | 0 |
| scored_0247 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0248 | 160 | 160 | 0 | 180 | 180 | 0 |
| scored_0249 | 238 | 238 | 0 | 274 | 274 | 0 |
| scored_0250 | 20 | 20 | 0 | 20 | 20 | 0 |
| scored_0251 | 188 | 188 | 0 | 211 | 211 | 0 |
| scored_0252 | 61 | 61 | 0 | 69 | 69 | 0 |
| scored_0253 | 70 | 70 | 0 | 73 | 73 | 0 |
| scored_0254 | 194 | 194 | 0 | 218 | 218 | 0 |
| scored_0255 | 255 | 255 | 0 | 296 | 296 | 0 |
| scored_0256 | 77 | 77 | 0 | 79 | 79 | 0 |
| scored_0257 | 165 | 165 | 0 | 196 | 196 | 0 |
| scored_0258 | 254 | 254 | 0 | 291 | 291 | 0 |
| scored_0259 | 98 | 98 | 0 | 100 | 100 | 0 |
| scored_0260 | 81 | 81 | 0 | 81 | 81 | 0 |
| scored_0261 | 158 | 158 | 0 | 174 | 174 | 0 |
| scored_0262 | 190 | 190 | 0 | 211 | 211 | 0 |
| scored_0263 | 203 | 203 | 0 | 232 | 232 | 0 |
| scored_0264 | 190 | 190 | 0 | 207 | 207 | 0 |
| scored_0265 | 172 | 172 | 0 | 193 | 193 | 0 |
| scored_0266 | 99 | 99 | 0 | 100 | 100 | 0 |
| scored_0267 | 103 | 103 | 0 | 104 | 104 | 0 |
| scored_0268 | 178 | 178 | 0 | 200 | 200 | 0 |
| scored_0269 | 256 | 256 | 0 | 300 | 300 | 0 |
| scored_0270 | 105 | 105 | 0 | 106 | 106 | 0 |
| scored_0271 | 37 | 37 | 0 | 37 | 37 | 0 |
| scored_0272 | 21 | 21 | 0 | 22 | 22 | 0 |
| scored_0273 | 165 | 165 | 0 | 186 | 186 | 0 |
| scored_0274 | 128 | 128 | 0 | 131 | 131 | 0 |
| scored_0275 | 133 | 133 | 0 | 145 | 145 | 0 |
| scored_0276 | 65 | 65 | 0 | 71 | 71 | 0 |
| scored_0277 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0278 | 74 | 74 | 0 | 75 | 75 | 0 |
| scored_0279 | 241 | 241 | 0 | 277 | 277 | 0 |
| scored_0280 | 109 | 109 | 0 | 110 | 110 | 0 |
| scored_0281 | 164 | 164 | 0 | 185 | 185 | 0 |
| scored_0282 | 41 | 41 | 0 | 42 | 42 | 0 |
| scored_0283 | 200 | 200 | 0 | 222 | 222 | 0 |
| scored_0284 | 115 | 115 | 0 | 115 | 115 | 0 |
| scored_0285 | 196 | 196 | 0 | 218 | 218 | 0 |
| scored_0286 | 108 | 108 | 0 | 109 | 109 | 0 |
| scored_0287 | 171 | 171 | 0 | 183 | 183 | 0 |
| scored_0288 | 116 | 116 | 0 | 117 | 117 | 0 |
| scored_0289 | 18 | 18 | 0 | 18 | 18 | 0 |
| scored_0290 | 130 | 130 | 0 | 144 | 144 | 0 |
| scored_0291 | 148 | 148 | 0 | 160 | 160 | 0 |
| scored_0292 | 46 | 46 | 0 | 49 | 49 | 0 |
| scored_0293 | 174 | 174 | 0 | 189 | 189 | 0 |
| scored_0294 | 135 | 135 | 0 | 151 | 151 | 0 |
| scored_0295 | 105 | 105 | 0 | 106 | 106 | 0 |
| scored_0296 | 37 | 37 | 0 | 38 | 38 | 0 |
| scored_0297 | 109 | 109 | 0 | 116 | 116 | 0 |
| scored_0298 | 88 | 88 | 0 | 94 | 94 | 0 |
| scored_0299 | 86 | 86 | 0 | 94 | 94 | 0 |
| scored_0300 | 37 | 37 | 0 | 37 | 37 | 0 |
| scored_0301 | 4 | 4 | 0 | 4 | 4 | 0 |
| scored_0302 | 115 | 115 | 0 | 115 | 115 | 0 |
| scored_0303 | 189 | 189 | 0 | 210 | 210 | 0 |
| scored_0304 | 119 | 119 | 0 | 120 | 120 | 0 |
| scored_0305 | 117 | 117 | 0 | 118 | 118 | 0 |
| scored_0306 | 243 | 243 | 0 | 277 | 277 | 0 |
| scored_0307 | 94 | 94 | 0 | 95 | 95 | 0 |
| scored_0308 | 29 | 29 | 0 | 29 | 29 | 0 |
| scored_0309 | 108 | 108 | 0 | 110 | 110 | 0 |
| scored_0310 | 103 | 103 | 0 | 105 | 105 | 0 |
| scored_0311 | 96 | 96 | 0 | 99 | 99 | 0 |
| scored_0312 | 232 | 232 | 0 | 263 | 263 | 0 |
| scored_0313 | 159 | 159 | 0 | 175 | 175 | 0 |
| scored_0314 | 165 | 165 | 0 | 185 | 185 | 0 |
| scored_0315 | 208 | 208 | 0 | 239 | 239 | 0 |
| scored_0316 | 99 | 99 | 0 | 103 | 103 | 0 |
| scored_0317 | 165 | 165 | 0 | 181 | 181 | 0 |
| scored_0318 | 164 | 164 | 0 | 181 | 181 | 0 |
| scored_0319 | 195 | 195 | 0 | 219 | 219 | 0 |
| scored_0320 | 27 | 27 | 0 | 27 | 27 | 0 |
| scored_0321 | 256 | 256 | 0 | 292 | 292 | 0 |
| scored_0322 | 161 | 161 | 0 | 182 | 182 | 0 |
| scored_0323 | 115 | 115 | 0 | 115 | 115 | 0 |
| scored_0324 | 152 | 152 | 0 | 167 | 167 | 0 |
| scored_0325 | 100 | 100 | 0 | 101 | 101 | 0 |
| scored_0326 | 120 | 120 | 0 | 122 | 122 | 0 |
| scored_0327 | 109 | 109 | 0 | 110 | 110 | 0 |
| scored_0328 | 195 | 195 | 0 | 223 | 223 | 0 |
| scored_0329 | 109 | 109 | 0 | 114 | 114 | 0 |
| scored_0330 | 117 | 117 | 0 | 118 | 118 | 0 |
| scored_0331 | 230 | 230 | 0 | 268 | 268 | 0 |
| scored_0332 | 125 | 125 | 0 | 144 | 144 | 0 |
| scored_0333 | 200 | 200 | 0 | 224 | 224 | 0 |
| scored_0334 | 199 | 199 | 0 | 237 | 237 | 0 |
| scored_0335 | 171 | 171 | 0 | 185 | 185 | 0 |
| scored_0336 | 136 | 136 | 0 | 149 | 149 | 0 |
| scored_0337 | 106 | 106 | 0 | 116 | 116 | 0 |
| scored_0338 | 164 | 164 | 0 | 181 | 181 | 0 |
| scored_0339 | 82 | 82 | 0 | 84 | 84 | 0 |
| scored_0340 | 95 | 95 | 0 | 96 | 96 | 0 |
| scored_0341 | 111 | 111 | 0 | 120 | 120 | 0 |
| scored_0342 | 190 | 190 | 0 | 216 | 216 | 0 |
| scored_0343 | 98 | 98 | 0 | 100 | 100 | 0 |
| scored_0344 | 148 | 148 | 0 | 159 | 159 | 0 |
| scored_0345 | 184 | 184 | 0 | 202 | 202 | 0 |
| scored_0346 | 158 | 158 | 0 | 170 | 170 | 0 |
| scored_0347 | 94 | 94 | 0 | 95 | 95 | 0 |
| scored_0348 | 3 | 3 | 0 | 3 | 3 | 0 |
| scored_0349 | 157 | 157 | 0 | 174 | 174 | 0 |
| scored_0350 | 48 | 48 | 0 | 54 | 54 | 0 |
| scored_0351 | 140 | 140 | 0 | 151 | 151 | 0 |
| scored_0352 | 208 | 208 | 0 | 234 | 234 | 0 |
| scored_0353 | 134 | 134 | 0 | 144 | 144 | 0 |
| scored_0354 | 114 | 114 | 0 | 115 | 115 | 0 |
| scored_0355 | 103 | 103 | 0 | 103 | 103 | 0 |
| scored_0356 | 76 | 76 | 0 | 77 | 77 | 0 |
| scored_0357 | 211 | 211 | 0 | 235 | 235 | 0 |
| scored_0358 | 114 | 114 | 0 | 116 | 116 | 0 |
| scored_0359 | 101 | 101 | 0 | 105 | 105 | 0 |
| scored_0360 | 113 | 113 | 0 | 119 | 119 | 0 |
| scored_0361 | 125 | 125 | 0 | 125 | 125 | 0 |
| scored_0362 | 95 | 95 | 0 | 95 | 95 | 0 |
| scored_0363 | 136 | 136 | 0 | 150 | 150 | 0 |
| scored_0364 | 115 | 115 | 0 | 116 | 116 | 0 |
| scored_0365 | 4 | 4 | 0 | 4 | 4 | 0 |
| scored_0366 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0367 | 105 | 105 | 0 | 114 | 114 | 0 |
| scored_0368 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0369 | 196 | 196 | 0 | 234 | 234 | 0 |
| scored_0370 | 248 | 248 | 0 | 285 | 285 | 0 |
| scored_0371 | 108 | 108 | 0 | 109 | 109 | 0 |
| scored_0372 | 100 | 100 | 0 | 107 | 107 | 0 |
| scored_0373 | 190 | 190 | 0 | 218 | 218 | 0 |
| scored_0374 | 191 | 191 | 0 | 207 | 207 | 0 |
| scored_0375 | 188 | 188 | 0 | 213 | 213 | 0 |
| scored_0376 | 23 | 23 | 0 | 24 | 24 | 0 |
| scored_0377 | 80 | 80 | 0 | 81 | 81 | 0 |
| scored_0378 | 76 | 76 | 0 | 81 | 81 | 0 |
| scored_0379 | 102 | 102 | 0 | 110 | 110 | 0 |
| scored_0380 | 138 | 138 | 0 | 150 | 150 | 0 |
| scored_0381 | 188 | 188 | 0 | 210 | 210 | 0 |
| scored_0382 | 129 | 129 | 0 | 141 | 141 | 0 |
| scored_0383 | 121 | 121 | 0 | 123 | 123 | 0 |
| scored_0384 | 131 | 131 | 0 | 143 | 143 | 0 |
| scored_0385 | 109 | 109 | 0 | 110 | 110 | 0 |
| scored_0386 | 169 | 169 | 0 | 195 | 195 | 0 |
| scored_0387 | 23 | 23 | 0 | 23 | 23 | 0 |
| scored_0388 | 18 | 18 | 0 | 18 | 18 | 0 |
| scored_0389 | 162 | 162 | 0 | 176 | 176 | 0 |
| scored_0390 | 89 | 89 | 0 | 90 | 90 | 0 |
| scored_0391 | 179 | 179 | 0 | 200 | 200 | 0 |
| scored_0392 | 93 | 93 | 0 | 94 | 94 | 0 |
| scored_0393 | 23 | 23 | 0 | 23 | 23 | 0 |
| scored_0394 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0395 | 79 | 79 | 0 | 79 | 79 | 0 |
| scored_0396 | 33 | 33 | 0 | 34 | 34 | 0 |
| scored_0397 | 168 | 168 | 0 | 190 | 190 | 0 |
| scored_0398 | 194 | 194 | 0 | 216 | 216 | 0 |
| scored_0399 | 21 | 21 | 0 | 21 | 21 | 0 |
| scored_0400 | 207 | 207 | 0 | 230 | 230 | 0 |
| scored_0401 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0402 | 82 | 82 | 0 | 84 | 84 | 0 |
| scored_0403 | 203 | 203 | 0 | 225 | 225 | 0 |
| scored_0404 | 94 | 94 | 0 | 98 | 98 | 0 |
| scored_0405 | 256 | 256 | 0 | 294 | 294 | 0 |
| scored_0406 | 111 | 111 | 0 | 111 | 111 | 0 |
| scored_0407 | 143 | 143 | 0 | 158 | 158 | 0 |
| scored_0408 | 141 | 141 | 0 | 158 | 158 | 0 |
| scored_0409 | 21 | 21 | 0 | 21 | 21 | 0 |
| scored_0410 | 168 | 168 | 0 | 188 | 188 | 0 |
| scored_0411 | 163 | 163 | 0 | 178 | 178 | 0 |
| scored_0412 | 162 | 162 | 0 | 181 | 181 | 0 |
| scored_0413 | 139 | 139 | 0 | 152 | 152 | 0 |
| scored_0414 | 103 | 103 | 0 | 103 | 103 | 0 |
| scored_0415 | 140 | 140 | 0 | 155 | 155 | 0 |
| scored_0416 | 122 | 122 | 0 | 123 | 123 | 0 |
| scored_0417 | 159 | 159 | 0 | 174 | 174 | 0 |
| scored_0418 | 107 | 107 | 0 | 117 | 117 | 0 |
| scored_0419 | 22 | 22 | 0 | 23 | 23 | 0 |
| scored_0420 | 118 | 118 | 0 | 120 | 120 | 0 |
| scored_0421 | 109 | 109 | 0 | 109 | 109 | 0 |
| scored_0422 | 154 | 154 | 0 | 167 | 167 | 0 |
| scored_0423 | 82 | 82 | 0 | 83 | 83 | 0 |
| scored_0424 | 192 | 192 | 0 | 212 | 212 | 0 |
| scored_0425 | 22 | 22 | 0 | 22 | 22 | 0 |
| scored_0426 | 127 | 127 | 0 | 139 | 139 | 0 |
| scored_0427 | 113 | 113 | 0 | 115 | 115 | 0 |
| scored_0428 | 186 | 186 | 0 | 206 | 206 | 0 |
| scored_0429 | 101 | 101 | 0 | 104 | 104 | 0 |
| scored_0430 | 80 | 80 | 0 | 81 | 81 | 0 |
| scored_0431 | 75 | 75 | 0 | 77 | 77 | 0 |
| scored_0432 | 106 | 106 | 0 | 107 | 107 | 0 |
| scored_0433 | 115 | 115 | 0 | 126 | 126 | 0 |
| scored_0434 | 95 | 95 | 0 | 105 | 105 | 0 |
| scored_0435 | 115 | 115 | 0 | 117 | 117 | 0 |
| scored_0436 | 105 | 105 | 0 | 105 | 105 | 0 |
| scored_0437 | 121 | 121 | 0 | 121 | 121 | 0 |
| scored_0438 | 170 | 170 | 0 | 187 | 187 | 0 |
| scored_0439 | 113 | 113 | 0 | 113 | 113 | 0 |
| scored_0440 | 165 | 165 | 0 | 187 | 187 | 0 |
| scored_0441 | 157 | 157 | 0 | 172 | 172 | 0 |
| scored_0442 | 158 | 158 | 0 | 181 | 181 | 0 |
| scored_0443 | 27 | 27 | 0 | 27 | 27 | 0 |
| scored_0444 | 226 | 226 | 0 | 254 | 254 | 0 |
| scored_0445 | 214 | 214 | 0 | 243 | 243 | 0 |
| scored_0446 | 229 | 229 | 0 | 262 | 262 | 0 |
| scored_0447 | 206 | 206 | 0 | 229 | 229 | 0 |
| scored_0448 | 191 | 191 | 0 | 215 | 215 | 0 |
| scored_0449 | 84 | 84 | 0 | 87 | 87 | 0 |
| scored_0450 | 256 | 256 | 0 | 293 | 293 | 0 |
| scored_0451 | 103 | 103 | 0 | 111 | 111 | 0 |
| scored_0452 | 190 | 190 | 0 | 213 | 213 | 0 |
| scored_0453 | 106 | 106 | 0 | 106 | 106 | 0 |
| scored_0454 | 194 | 194 | 0 | 214 | 214 | 0 |
| scored_0455 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0456 | 102 | 102 | 0 | 104 | 104 | 0 |
| scored_0457 | 109 | 109 | 0 | 110 | 110 | 0 |
| scored_0458 | 133 | 133 | 0 | 149 | 149 | 0 |
| scored_0459 | 78 | 78 | 0 | 79 | 79 | 0 |
| scored_0460 | 151 | 151 | 0 | 165 | 165 | 0 |
| scored_0461 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0462 | 104 | 104 | 0 | 111 | 111 | 0 |
| scored_0463 | 94 | 94 | 0 | 98 | 98 | 0 |
| scored_0464 | 71 | 71 | 0 | 72 | 72 | 0 |
| scored_0465 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0466 | 168 | 168 | 0 | 182 | 181 | 1 |
| scored_0467 | 85 | 85 | 0 | 87 | 87 | 0 |
| scored_0468 | 140 | 140 | 0 | 151 | 151 | 0 |
| scored_0469 | 78 | 78 | 0 | 81 | 81 | 0 |
| scored_0470 | 237 | 237 | 0 | 276 | 276 | 0 |
| scored_0471 | 89 | 89 | 0 | 91 | 91 | 0 |
| scored_0472 | 21 | 21 | 0 | 21 | 21 | 0 |
| scored_0473 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0474 | 79 | 79 | 0 | 80 | 80 | 0 |
| scored_0475 | 173 | 173 | 0 | 190 | 190 | 0 |
| scored_0476 | 187 | 187 | 0 | 206 | 206 | 0 |
| scored_0477 | 125 | 125 | 0 | 126 | 126 | 0 |
| scored_0478 | 74 | 74 | 0 | 81 | 81 | 0 |
| scored_0479 | 104 | 104 | 0 | 107 | 107 | 0 |
| scored_0480 | 129 | 129 | 0 | 146 | 146 | 0 |
| scored_0481 | 172 | 172 | 0 | 185 | 185 | 0 |
| scored_0482 | 167 | 167 | 0 | 185 | 185 | 0 |
| scored_0483 | 156 | 156 | 0 | 171 | 171 | 0 |
| scored_0484 | 114 | 114 | 0 | 114 | 114 | 0 |
| scored_0485 | 2 | 2 | 0 | 2 | 2 | 0 |
| scored_0486 | 95 | 95 | 0 | 97 | 97 | 0 |
| scored_0487 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0488 | 121 | 121 | 0 | 128 | 128 | 0 |
| scored_0489 | 130 | 130 | 0 | 143 | 143 | 0 |
| scored_0490 | 4 | 4 | 0 | 4 | 4 | 0 |
| scored_0491 | 165 | 165 | 0 | 192 | 192 | 0 |
| scored_0492 | 31 | 31 | 0 | 32 | 32 | 0 |
| scored_0493 | 208 | 208 | 0 | 228 | 228 | 0 |
| scored_0494 | 195 | 195 | 0 | 215 | 215 | 0 |
| scored_0495 | 94 | 94 | 0 | 94 | 94 | 0 |
| scored_0496 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0497 | 158 | 158 | 0 | 177 | 177 | 0 |
| scored_0498 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0499 | 109 | 109 | 0 | 109 | 109 | 0 |
| scored_0500 | 75 | 75 | 0 | 76 | 76 | 0 |
| scored_0501 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0502 | 149 | 149 | 0 | 167 | 167 | 0 |
| scored_0503 | 76 | 76 | 0 | 78 | 78 | 0 |
| scored_0504 | 162 | 162 | 0 | 178 | 178 | 0 |
| scored_0505 | 102 | 102 | 0 | 103 | 103 | 0 |
| scored_0506 | 103 | 103 | 0 | 106 | 106 | 0 |
| scored_0507 | 152 | 152 | 0 | 172 | 172 | 0 |
| scored_0508 | 173 | 173 | 0 | 195 | 195 | 0 |
| scored_0509 | 114 | 114 | 0 | 116 | 116 | 0 |
| scored_0510 | 81 | 81 | 0 | 84 | 84 | 0 |
| scored_0511 | 227 | 227 | 0 | 258 | 258 | 0 |
| scored_0512 | 117 | 117 | 0 | 120 | 120 | 0 |
| scored_0513 | 130 | 130 | 0 | 147 | 147 | 0 |
| scored_0514 | 199 | 199 | 0 | 218 | 218 | 0 |
| scored_0515 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0516 | 137 | 137 | 0 | 156 | 156 | 0 |
| scored_0517 | 128 | 128 | 0 | 129 | 129 | 0 |
| scored_0518 | 173 | 173 | 0 | 201 | 201 | 0 |
| scored_0519 | 81 | 81 | 0 | 82 | 82 | 0 |
| scored_0520 | 160 | 160 | 0 | 175 | 175 | 0 |
| scored_0521 | 110 | 110 | 0 | 110 | 110 | 0 |
| scored_0522 | 80 | 80 | 0 | 82 | 82 | 0 |
| scored_0523 | 101 | 101 | 0 | 104 | 104 | 0 |
| scored_0524 | 106 | 106 | 0 | 106 | 106 | 0 |
| scored_0525 | 98 | 98 | 0 | 100 | 100 | 0 |
| scored_0526 | 196 | 196 | 0 | 222 | 222 | 0 |
| scored_0527 | 192 | 192 | 0 | 208 | 208 | 0 |
| scored_0528 | 120 | 120 | 0 | 133 | 133 | 0 |
| scored_0529 | 113 | 113 | 0 | 115 | 115 | 0 |
| scored_0530 | 146 | 146 | 0 | 156 | 156 | 0 |
| scored_0531 | 172 | 172 | 0 | 186 | 186 | 0 |
| scored_0532 | 72 | 72 | 0 | 72 | 72 | 0 |
| scored_0533 | 102 | 102 | 0 | 109 | 109 | 0 |
| scored_0534 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0535 | 106 | 106 | 0 | 109 | 109 | 0 |
| scored_0536 | 228 | 228 | 0 | 258 | 258 | 0 |
| scored_0537 | 2 | 2 | 0 | 2 | 2 | 0 |
| scored_0538 | 159 | 159 | 0 | 168 | 168 | 0 |
| scored_0539 | 83 | 83 | 0 | 86 | 86 | 0 |
| scored_0540 | 154 | 154 | 0 | 173 | 173 | 0 |
| scored_0541 | 48 | 48 | 0 | 50 | 50 | 0 |
| scored_0542 | 96 | 96 | 0 | 99 | 99 | 0 |
| scored_0543 | 89 | 89 | 0 | 94 | 94 | 0 |
| scored_0544 | 160 | 160 | 0 | 177 | 177 | 0 |
| scored_0545 | 99 | 99 | 0 | 102 | 102 | 0 |
| scored_0546 | 133 | 133 | 0 | 146 | 146 | 0 |
| scored_0547 | 97 | 97 | 0 | 100 | 100 | 0 |
| scored_0548 | 33 | 33 | 0 | 33 | 33 | 0 |
| scored_0549 | 99 | 99 | 0 | 106 | 106 | 0 |
| scored_0550 | 87 | 87 | 0 | 87 | 87 | 0 |
| scored_0551 | 161 | 161 | 0 | 179 | 179 | 0 |
| scored_0552 | 205 | 205 | 0 | 225 | 225 | 0 |
| scored_0553 | 123 | 123 | 0 | 124 | 124 | 0 |
| scored_0554 | 95 | 95 | 0 | 96 | 96 | 0 |
| scored_0555 | 103 | 103 | 0 | 103 | 103 | 0 |
| scored_0556 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0557 | 101 | 101 | 0 | 101 | 101 | 0 |
| scored_0558 | 104 | 104 | 0 | 109 | 109 | 0 |
| scored_0559 | 31 | 31 | 0 | 31 | 31 | 0 |
| scored_0560 | 31 | 31 | 0 | 31 | 31 | 0 |
| scored_0561 | 88 | 88 | 0 | 91 | 91 | 0 |
| scored_0562 | 82 | 82 | 0 | 83 | 83 | 0 |
| scored_0563 | 95 | 95 | 0 | 102 | 102 | 0 |
| scored_0564 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0565 | 199 | 199 | 0 | 225 | 225 | 0 |
| scored_0566 | 21 | 21 | 0 | 21 | 21 | 0 |
| scored_0567 | 95 | 95 | 0 | 95 | 95 | 0 |
| scored_0568 | 101 | 101 | 0 | 101 | 101 | 0 |
| scored_0569 | 110 | 110 | 0 | 110 | 110 | 0 |
| scored_0570 | 77 | 77 | 0 | 78 | 78 | 0 |
| scored_0571 | 169 | 169 | 0 | 184 | 184 | 0 |
| scored_0572 | 209 | 209 | 0 | 235 | 235 | 0 |
| scored_0573 | 168 | 168 | 0 | 178 | 177 | 1 |
| scored_0574 | 92 | 92 | 0 | 97 | 97 | 0 |
| scored_0575 | 100 | 100 | 0 | 102 | 102 | 0 |
| scored_0576 | 150 | 150 | 0 | 163 | 163 | 0 |
| scored_0577 | 115 | 115 | 0 | 116 | 116 | 0 |
| scored_0578 | 96 | 96 | 0 | 97 | 97 | 0 |
| scored_0579 | 156 | 156 | 0 | 170 | 170 | 0 |
| scored_0580 | 203 | 203 | 0 | 236 | 236 | 0 |
| scored_0581 | 236 | 236 | 0 | 264 | 264 | 0 |
| scored_0582 | 152 | 152 | 0 | 179 | 179 | 0 |
| scored_0583 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0584 | 41 | 41 | 0 | 41 | 41 | 0 |
| scored_0585 | 166 | 166 | 0 | 183 | 183 | 0 |
| scored_0586 | 77 | 77 | 0 | 78 | 78 | 0 |
| scored_0587 | 137 | 137 | 0 | 147 | 147 | 0 |
| scored_0588 | 123 | 123 | 0 | 134 | 134 | 0 |
| scored_0589 | 77 | 77 | 0 | 80 | 80 | 0 |
| scored_0590 | 106 | 106 | 0 | 107 | 107 | 0 |
| scored_0591 | 110 | 110 | 0 | 119 | 119 | 0 |
| scored_0592 | 182 | 182 | 0 | 208 | 208 | 0 |
| scored_0593 | 216 | 216 | 0 | 248 | 248 | 0 |
| scored_0594 | 196 | 196 | 0 | 241 | 241 | 0 |
| scored_0595 | 93 | 93 | 0 | 93 | 93 | 0 |
| scored_0596 | 92 | 92 | 0 | 92 | 92 | 0 |
| scored_0597 | 3 | 3 | 0 | 3 | 3 | 0 |
| scored_0598 | 74 | 74 | 0 | 75 | 75 | 0 |
| scored_0599 | 115 | 115 | 0 | 117 | 117 | 0 |
| scored_0600 | 3 | 3 | 0 | 3 | 3 | 0 |
| scored_0601 | 106 | 106 | 0 | 115 | 115 | 0 |
| scored_0602 | 91 | 91 | 0 | 92 | 92 | 0 |
| scored_0603 | 115 | 115 | 0 | 115 | 115 | 0 |
| scored_0604 | 103 | 103 | 0 | 104 | 104 | 0 |
| scored_0605 | 144 | 144 | 0 | 161 | 161 | 0 |
| scored_0606 | 143 | 143 | 0 | 154 | 154 | 0 |
| scored_0607 | 102 | 102 | 0 | 104 | 104 | 0 |
| scored_0608 | 133 | 133 | 0 | 150 | 150 | 0 |
| scored_0609 | 133 | 133 | 0 | 148 | 148 | 0 |
| scored_0610 | 249 | 249 | 0 | 287 | 287 | 0 |
| scored_0611 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0612 | 242 | 242 | 0 | 282 | 282 | 0 |
| scored_0613 | 89 | 89 | 0 | 90 | 90 | 0 |
| scored_0614 | 19 | 19 | 0 | 19 | 19 | 0 |
| scored_0615 | 100 | 100 | 0 | 106 | 106 | 0 |
| scored_0616 | 111 | 111 | 0 | 112 | 112 | 0 |
| scored_0617 | 90 | 90 | 0 | 91 | 91 | 0 |
| scored_0618 | 95 | 95 | 0 | 98 | 98 | 0 |
| scored_0619 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0620 | 31 | 31 | 0 | 31 | 31 | 0 |
| scored_0621 | 158 | 158 | 0 | 170 | 170 | 0 |
| scored_0622 | 151 | 151 | 0 | 169 | 169 | 0 |
| scored_0623 | 71 | 71 | 0 | 71 | 71 | 0 |
| scored_0624 | 98 | 98 | 0 | 101 | 101 | 0 |
| scored_0625 | 85 | 85 | 0 | 87 | 87 | 0 |
| scored_0626 | 147 | 147 | 0 | 162 | 162 | 0 |
| scored_0627 | 107 | 107 | 0 | 107 | 107 | 0 |
| scored_0628 | 194 | 194 | 0 | 215 | 215 | 0 |
| scored_0629 | 136 | 136 | 0 | 152 | 152 | 0 |
| scored_0630 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0631 | 102 | 102 | 0 | 103 | 103 | 0 |
| scored_0632 | 169 | 169 | 0 | 181 | 181 | 0 |
| scored_0633 | 152 | 152 | 0 | 172 | 172 | 0 |
| scored_0634 | 155 | 155 | 0 | 172 | 172 | 0 |
| scored_0635 | 32 | 32 | 0 | 32 | 32 | 0 |
| scored_0636 | 234 | 234 | 0 | 268 | 268 | 0 |
| scored_0637 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0638 | 247 | 247 | 0 | 286 | 286 | 0 |
| scored_0639 | 98 | 98 | 0 | 99 | 99 | 0 |
| scored_0640 | 184 | 184 | 0 | 215 | 215 | 0 |
| scored_0641 | 102 | 102 | 0 | 109 | 109 | 0 |
| scored_0642 | 107 | 107 | 0 | 114 | 114 | 0 |
| scored_0643 | 120 | 120 | 0 | 120 | 120 | 0 |
| scored_0644 | 128 | 128 | 0 | 141 | 141 | 0 |
| scored_0645 | 165 | 165 | 0 | 192 | 192 | 0 |
| scored_0646 | 121 | 121 | 0 | 122 | 122 | 0 |
| scored_0647 | 194 | 194 | 0 | 215 | 215 | 0 |
| scored_0648 | 88 | 88 | 0 | 90 | 90 | 0 |
| scored_0649 | 105 | 105 | 0 | 106 | 106 | 0 |
| scored_0650 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0651 | 119 | 119 | 0 | 121 | 121 | 0 |
| scored_0652 | 87 | 87 | 0 | 90 | 90 | 0 |
| scored_0653 | 128 | 128 | 0 | 128 | 128 | 0 |
| scored_0654 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0655 | 239 | 239 | 0 | 278 | 278 | 0 |
| scored_0656 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0657 | 87 | 87 | 0 | 89 | 89 | 0 |
| scored_0658 | 157 | 157 | 0 | 171 | 171 | 0 |
| scored_0659 | 78 | 78 | 0 | 78 | 78 | 0 |
| scored_0660 | 158 | 158 | 0 | 175 | 175 | 0 |
| scored_0661 | 209 | 209 | 0 | 239 | 239 | 0 |
| scored_0662 | 151 | 151 | 0 | 165 | 165 | 0 |
| scored_0663 | 162 | 162 | 0 | 179 | 179 | 0 |
| scored_0664 | 197 | 197 | 0 | 217 | 217 | 0 |
| scored_0665 | 84 | 84 | 0 | 85 | 85 | 0 |
| scored_0666 | 136 | 136 | 0 | 149 | 149 | 0 |
| scored_0667 | 116 | 116 | 0 | 118 | 118 | 0 |
| scored_0668 | 98 | 98 | 0 | 99 | 99 | 0 |
| scored_0669 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0670 | 160 | 160 | 0 | 182 | 182 | 0 |
| scored_0671 | 165 | 165 | 0 | 188 | 188 | 0 |
| scored_0672 | 48 | 48 | 0 | 53 | 53 | 0 |
| scored_0673 | 150 | 150 | 0 | 164 | 164 | 0 |
| scored_0674 | 101 | 101 | 0 | 102 | 102 | 0 |
| scored_0675 | 112 | 112 | 0 | 114 | 114 | 0 |
| scored_0676 | 6 | 6 | 0 | 6 | 6 | 0 |
| scored_0677 | 209 | 209 | 0 | 237 | 237 | 0 |
| scored_0678 | 150 | 150 | 0 | 165 | 165 | 0 |
| scored_0679 | 101 | 101 | 0 | 110 | 110 | 0 |
| scored_0680 | 175 | 175 | 0 | 194 | 194 | 0 |
| scored_0681 | 177 | 177 | 0 | 199 | 199 | 0 |
| scored_0682 | 245 | 245 | 0 | 289 | 288 | 1 |
| scored_0683 | 116 | 116 | 0 | 117 | 117 | 0 |
| scored_0684 | 93 | 93 | 0 | 94 | 94 | 0 |
| scored_0685 | 164 | 164 | 0 | 175 | 175 | 0 |
| scored_0686 | 85 | 85 | 0 | 87 | 87 | 0 |
| scored_0687 | 211 | 211 | 0 | 238 | 238 | 0 |
| scored_0688 | 147 | 147 | 0 | 159 | 159 | 0 |
| scored_0689 | 168 | 168 | 0 | 186 | 186 | 0 |
| scored_0690 | 245 | 245 | 0 | 290 | 290 | 0 |
| scored_0691 | 118 | 118 | 0 | 132 | 132 | 0 |
| scored_0692 | 185 | 185 | 0 | 199 | 199 | 0 |
| scored_0693 | 117 | 117 | 0 | 117 | 117 | 0 |
| scored_0694 | 138 | 138 | 0 | 150 | 150 | 0 |
| scored_0695 | 100 | 100 | 0 | 101 | 101 | 0 |
| scored_0696 | 71 | 71 | 0 | 72 | 72 | 0 |
| scored_0697 | 93 | 93 | 0 | 93 | 93 | 0 |
| scored_0698 | 200 | 200 | 0 | 236 | 236 | 0 |
| scored_0699 | 112 | 112 | 0 | 114 | 114 | 0 |
| scored_0700 | 155 | 155 | 0 | 172 | 172 | 0 |
| scored_0701 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0702 | 197 | 197 | 0 | 217 | 217 | 0 |
| scored_0703 | 157 | 157 | 0 | 170 | 170 | 0 |
| scored_0704 | 107 | 107 | 0 | 115 | 115 | 0 |
| scored_0705 | 106 | 106 | 0 | 107 | 107 | 0 |
| scored_0706 | 162 | 162 | 0 | 185 | 185 | 0 |
| scored_0707 | 79 | 79 | 0 | 80 | 80 | 0 |
| scored_0708 | 134 | 134 | 0 | 150 | 150 | 0 |
| scored_0709 | 99 | 99 | 0 | 99 | 99 | 0 |
| scored_0710 | 99 | 99 | 0 | 102 | 102 | 0 |
| scored_0711 | 20 | 20 | 0 | 21 | 21 | 0 |
| scored_0712 | 164 | 164 | 0 | 185 | 185 | 0 |
| scored_0713 | 90 | 90 | 0 | 94 | 94 | 0 |
| scored_0714 | 135 | 135 | 0 | 135 | 135 | 0 |
| scored_0715 | 116 | 116 | 0 | 117 | 117 | 0 |
| scored_0716 | 104 | 104 | 0 | 113 | 113 | 0 |
| scored_0717 | 105 | 105 | 0 | 110 | 110 | 0 |
| scored_0718 | 108 | 108 | 0 | 108 | 108 | 0 |
| scored_0719 | 235 | 235 | 0 | 270 | 270 | 0 |
| scored_0720 | 29 | 29 | 0 | 29 | 29 | 0 |
| scored_0721 | 4 | 4 | 0 | 4 | 4 | 0 |
| scored_0722 | 114 | 114 | 0 | 114 | 114 | 0 |
| scored_0723 | 86 | 86 | 0 | 89 | 89 | 0 |
| scored_0724 | 151 | 151 | 0 | 164 | 164 | 0 |
| scored_0725 | 190 | 190 | 0 | 211 | 211 | 0 |
| scored_0726 | 134 | 134 | 0 | 145 | 145 | 0 |
| scored_0727 | 72 | 72 | 0 | 73 | 73 | 0 |
| scored_0728 | 237 | 237 | 0 | 269 | 269 | 0 |
| scored_0729 | 256 | 256 | 0 | 304 | 304 | 0 |
| scored_0730 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0731 | 119 | 119 | 0 | 122 | 122 | 0 |
| scored_0732 | 106 | 106 | 0 | 109 | 109 | 0 |
| scored_0733 | 85 | 85 | 0 | 97 | 97 | 0 |
| scored_0734 | 128 | 128 | 0 | 140 | 140 | 0 |
| scored_0735 | 97 | 97 | 0 | 98 | 98 | 0 |
| scored_0736 | 108 | 108 | 0 | 109 | 109 | 0 |
| scored_0737 | 99 | 99 | 0 | 108 | 108 | 0 |
| scored_0738 | 96 | 96 | 0 | 97 | 97 | 0 |
| scored_0739 | 134 | 134 | 0 | 146 | 146 | 0 |
| scored_0740 | 112 | 112 | 0 | 119 | 119 | 0 |
| scored_0741 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0742 | 165 | 165 | 0 | 185 | 185 | 0 |
| scored_0743 | 93 | 93 | 0 | 96 | 96 | 0 |
| scored_0744 | 257 | 257 | 0 | 305 | 305 | 0 |
| scored_0745 | 163 | 163 | 0 | 184 | 184 | 0 |
| scored_0746 | 112 | 112 | 0 | 112 | 112 | 0 |
| scored_0747 | 136 | 136 | 0 | 147 | 147 | 0 |
| scored_0748 | 212 | 212 | 0 | 237 | 237 | 0 |
| scored_0749 | 81 | 81 | 0 | 82 | 82 | 0 |
| scored_0750 | 99 | 99 | 0 | 100 | 100 | 0 |
| scored_0751 | 186 | 186 | 0 | 203 | 203 | 0 |
| scored_0752 | 87 | 87 | 0 | 90 | 90 | 0 |
| scored_0753 | 83 | 83 | 0 | 85 | 85 | 0 |
| scored_0754 | 156 | 156 | 0 | 172 | 172 | 0 |
| scored_0755 | 91 | 91 | 0 | 91 | 91 | 0 |
| scored_0756 | 135 | 135 | 0 | 148 | 148 | 0 |
| scored_0757 | 116 | 116 | 0 | 129 | 129 | 0 |
| scored_0758 | 95 | 95 | 0 | 106 | 106 | 0 |
| scored_0759 | 165 | 165 | 0 | 182 | 182 | 0 |
| scored_0760 | 96 | 96 | 0 | 103 | 103 | 0 |
| scored_0761 | 87 | 87 | 0 | 90 | 90 | 0 |
| scored_0762 | 248 | 248 | 0 | 287 | 287 | 0 |
| scored_0763 | 83 | 83 | 0 | 94 | 94 | 0 |
| scored_0764 | 179 | 179 | 0 | 200 | 200 | 0 |
| scored_0765 | 169 | 169 | 0 | 189 | 189 | 0 |
| scored_0766 | 195 | 195 | 0 | 216 | 216 | 0 |
| scored_0767 | 99 | 99 | 0 | 101 | 101 | 0 |
| scored_0768 | 92 | 92 | 0 | 92 | 92 | 0 |
| scored_0769 | 94 | 94 | 0 | 95 | 95 | 0 |
| scored_0770 | 109 | 109 | 0 | 110 | 110 | 0 |
| scored_0771 | 241 | 241 | 0 | 271 | 271 | 0 |
| scored_0772 | 104 | 104 | 0 | 110 | 110 | 0 |
| scored_0773 | 38 | 38 | 0 | 40 | 40 | 0 |
| scored_0774 | 256 | 256 | 0 | 300 | 300 | 0 |
| scored_0775 | 111 | 111 | 0 | 112 | 112 | 0 |
| scored_0776 | 205 | 205 | 0 | 234 | 234 | 0 |
| scored_0777 | 34 | 34 | 0 | 34 | 34 | 0 |
| scored_0778 | 109 | 109 | 0 | 115 | 115 | 0 |
| scored_0779 | 111 | 111 | 0 | 111 | 111 | 0 |
| scored_0780 | 243 | 243 | 0 | 278 | 278 | 0 |
| scored_0781 | 224 | 224 | 0 | 262 | 262 | 0 |
| scored_0782 | 137 | 137 | 0 | 151 | 151 | 0 |
| scored_0783 | 100 | 100 | 0 | 107 | 107 | 0 |
| scored_0784 | 208 | 208 | 0 | 234 | 234 | 0 |
| scored_0785 | 94 | 94 | 0 | 100 | 100 | 0 |
| scored_0786 | 225 | 225 | 0 | 259 | 259 | 0 |
| scored_0787 | 88 | 88 | 0 | 96 | 96 | 0 |
| scored_0788 | 200 | 200 | 0 | 223 | 223 | 0 |
| scored_0789 | 117 | 117 | 0 | 118 | 118 | 0 |
| scored_0790 | 192 | 192 | 0 | 214 | 214 | 0 |
| scored_0791 | 117 | 117 | 0 | 120 | 120 | 0 |
| scored_0792 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0793 | 185 | 185 | 0 | 216 | 216 | 0 |
| scored_0794 | 114 | 114 | 0 | 115 | 115 | 0 |
| scored_0795 | 167 | 167 | 0 | 185 | 185 | 0 |
| scored_0796 | 204 | 204 | 0 | 231 | 230 | 1 |
| scored_0797 | 69 | 69 | 0 | 74 | 74 | 0 |
| scored_0798 | 2 | 2 | 0 | 2 | 2 | 0 |
| scored_0799 | 215 | 215 | 0 | 244 | 244 | 0 |
| scored_0800 | 70 | 70 | 0 | 70 | 70 | 0 |
| scored_0801 | 90 | 90 | 0 | 93 | 93 | 0 |
| scored_0802 | 156 | 156 | 0 | 176 | 176 | 0 |
| scored_0803 | 111 | 111 | 0 | 115 | 115 | 0 |
| scored_0804 | 100 | 100 | 0 | 105 | 105 | 0 |
| scored_0805 | 108 | 108 | 0 | 109 | 109 | 0 |
| scored_0806 | 81 | 81 | 0 | 85 | 85 | 0 |
| scored_0807 | 112 | 112 | 0 | 113 | 113 | 0 |
| scored_0808 | 230 | 230 | 0 | 261 | 261 | 0 |
| scored_0809 | 107 | 107 | 0 | 107 | 107 | 0 |
| scored_0810 | 29 | 29 | 0 | 29 | 29 | 0 |
| scored_0811 | 78 | 78 | 0 | 80 | 80 | 0 |
| scored_0812 | 92 | 92 | 0 | 97 | 97 | 0 |
| scored_0813 | 203 | 203 | 0 | 234 | 234 | 0 |
| scored_0814 | 116 | 116 | 0 | 118 | 118 | 0 |
| scored_0815 | 182 | 182 | 0 | 212 | 212 | 0 |
| scored_0816 | 94 | 94 | 0 | 96 | 96 | 0 |
| scored_0817 | 148 | 148 | 0 | 171 | 171 | 0 |
| scored_0818 | 21 | 21 | 0 | 21 | 21 | 0 |
| scored_0819 | 195 | 195 | 0 | 218 | 218 | 0 |
| scored_0820 | 193 | 193 | 0 | 213 | 213 | 0 |
| scored_0821 | 88 | 88 | 0 | 92 | 92 | 0 |
| scored_0822 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0823 | 121 | 121 | 0 | 122 | 122 | 0 |
| scored_0824 | 114 | 114 | 0 | 120 | 120 | 0 |
| scored_0825 | 107 | 107 | 0 | 116 | 116 | 0 |
| scored_0826 | 184 | 184 | 0 | 192 | 192 | 0 |
| scored_0827 | 165 | 165 | 0 | 179 | 179 | 0 |
| scored_0828 | 31 | 31 | 0 | 31 | 31 | 0 |
| scored_0829 | 156 | 156 | 0 | 173 | 173 | 0 |
| scored_0830 | 91 | 91 | 0 | 92 | 92 | 0 |
| scored_0831 | 83 | 83 | 0 | 86 | 86 | 0 |
| scored_0832 | 167 | 167 | 0 | 180 | 180 | 0 |
| scored_0833 | 105 | 105 | 0 | 114 | 114 | 0 |
| scored_0834 | 200 | 200 | 0 | 222 | 222 | 0 |
| scored_0835 | 98 | 98 | 0 | 101 | 101 | 0 |
| scored_0836 | 171 | 171 | 0 | 186 | 186 | 0 |
| scored_0837 | 209 | 209 | 0 | 235 | 235 | 0 |
| scored_0838 | 128 | 128 | 0 | 135 | 135 | 0 |
| scored_0839 | 157 | 157 | 0 | 175 | 175 | 0 |
| scored_0840 | 213 | 213 | 0 | 234 | 234 | 0 |
| scored_0841 | 114 | 114 | 0 | 114 | 114 | 0 |
| scored_0842 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0843 | 132 | 132 | 0 | 143 | 143 | 0 |
| scored_0844 | 240 | 240 | 0 | 275 | 275 | 0 |
| scored_0845 | 201 | 201 | 0 | 221 | 221 | 0 |
| scored_0846 | 87 | 87 | 0 | 90 | 90 | 0 |
| scored_0847 | 160 | 160 | 0 | 176 | 176 | 0 |
| scored_0848 | 232 | 232 | 0 | 268 | 268 | 0 |
| scored_0849 | 174 | 174 | 0 | 200 | 200 | 0 |
| scored_0850 | 163 | 163 | 0 | 178 | 178 | 0 |
| scored_0851 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0852 | 115 | 115 | 0 | 116 | 116 | 0 |
| scored_0853 | 163 | 163 | 0 | 183 | 183 | 0 |
| scored_0854 | 149 | 149 | 0 | 162 | 162 | 0 |
| scored_0855 | 61 | 61 | 0 | 62 | 62 | 0 |
| scored_0856 | 202 | 202 | 0 | 225 | 225 | 0 |
| scored_0857 | 190 | 190 | 0 | 215 | 215 | 0 |
| scored_0858 | 32 | 32 | 0 | 32 | 32 | 0 |
| scored_0859 | 205 | 205 | 0 | 223 | 223 | 0 |
| scored_0860 | 127 | 127 | 0 | 140 | 140 | 0 |
| scored_0861 | 143 | 143 | 0 | 155 | 155 | 0 |
| scored_0862 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0863 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0864 | 166 | 166 | 0 | 175 | 175 | 0 |
| scored_0865 | 217 | 217 | 0 | 245 | 245 | 0 |
| scored_0866 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0867 | 82 | 82 | 0 | 89 | 89 | 0 |
| scored_0868 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0869 | 100 | 100 | 0 | 102 | 102 | 0 |
| scored_0870 | 184 | 184 | 0 | 211 | 211 | 0 |
| scored_0871 | 99 | 99 | 0 | 104 | 104 | 0 |
| scored_0872 | 97 | 97 | 0 | 100 | 100 | 0 |
| scored_0873 | 34 | 34 | 0 | 34 | 34 | 0 |
| scored_0874 | 27 | 27 | 0 | 27 | 27 | 0 |
| scored_0875 | 150 | 150 | 0 | 166 | 166 | 0 |
| scored_0876 | 183 | 183 | 0 | 200 | 200 | 0 |
| scored_0877 | 49 | 49 | 0 | 51 | 51 | 0 |
| scored_0878 | 137 | 137 | 0 | 150 | 150 | 0 |
| scored_0879 | 95 | 95 | 0 | 98 | 98 | 0 |
| scored_0880 | 32 | 32 | 0 | 33 | 33 | 0 |
| scored_0881 | 78 | 78 | 0 | 80 | 80 | 0 |
| scored_0882 | 23 | 23 | 0 | 23 | 23 | 0 |
| scored_0883 | 7 | 7 | 0 | 7 | 7 | 0 |
| scored_0884 | 96 | 96 | 0 | 98 | 98 | 0 |
| scored_0885 | 143 | 143 | 0 | 162 | 162 | 0 |
| scored_0886 | 116 | 116 | 0 | 119 | 119 | 0 |
| scored_0887 | 3 | 3 | 0 | 3 | 3 | 0 |
| scored_0888 | 111 | 111 | 0 | 115 | 115 | 0 |
| scored_0889 | 97 | 97 | 0 | 102 | 102 | 0 |
| scored_0890 | 80 | 80 | 0 | 83 | 83 | 0 |
| scored_0891 | 99 | 99 | 0 | 104 | 104 | 0 |
| scored_0892 | 16 | 16 | 0 | 16 | 16 | 0 |
| scored_0893 | 110 | 110 | 0 | 111 | 111 | 0 |
| scored_0894 | 105 | 105 | 0 | 105 | 105 | 0 |
| scored_0895 | 106 | 106 | 0 | 114 | 113 | 1 |
| scored_0896 | 127 | 127 | 0 | 129 | 129 | 0 |
| scored_0897 | 33 | 33 | 0 | 33 | 33 | 0 |
| scored_0898 | 73 | 73 | 0 | 77 | 77 | 0 |
| scored_0899 | 193 | 193 | 0 | 217 | 217 | 0 |
| scored_0900 | 145 | 145 | 0 | 161 | 161 | 0 |
| scored_0901 | 17 | 17 | 0 | 17 | 17 | 0 |
| scored_0902 | 199 | 199 | 0 | 225 | 225 | 0 |
| scored_0903 | 139 | 139 | 0 | 152 | 152 | 0 |
| scored_0904 | 106 | 106 | 0 | 106 | 106 | 0 |
| scored_0905 | 215 | 215 | 0 | 243 | 243 | 0 |
| scored_0906 | 193 | 193 | 0 | 211 | 211 | 0 |
| scored_0907 | 103 | 103 | 0 | 109 | 109 | 0 |
| scored_0908 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0909 | 111 | 111 | 0 | 111 | 111 | 0 |
| scored_0910 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0911 | 74 | 74 | 0 | 78 | 78 | 0 |
| scored_0912 | 196 | 196 | 0 | 217 | 217 | 0 |
| scored_0913 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0914 | 35 | 35 | 0 | 36 | 36 | 0 |
| scored_0915 | 169 | 169 | 0 | 189 | 189 | 0 |
| scored_0916 | 208 | 208 | 0 | 234 | 234 | 0 |
| scored_0917 | 192 | 192 | 0 | 216 | 216 | 0 |
| scored_0918 | 198 | 198 | 0 | 222 | 222 | 0 |
| scored_0919 | 117 | 117 | 0 | 118 | 118 | 0 |
| scored_0920 | 129 | 129 | 0 | 141 | 141 | 0 |
| scored_0921 | 153 | 153 | 0 | 171 | 171 | 0 |
| scored_0922 | 21 | 21 | 0 | 21 | 21 | 0 |
| scored_0923 | 135 | 135 | 0 | 136 | 136 | 0 |
| scored_0924 | 101 | 101 | 0 | 105 | 105 | 0 |
| scored_0925 | 113 | 113 | 0 | 114 | 114 | 0 |
| scored_0926 | 20 | 20 | 0 | 20 | 20 | 0 |
| scored_0927 | 115 | 115 | 0 | 119 | 119 | 0 |
| scored_0928 | 28 | 28 | 0 | 29 | 29 | 0 |
| scored_0929 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0930 | 76 | 76 | 0 | 77 | 77 | 0 |
| scored_0931 | 2 | 2 | 0 | 2 | 2 | 0 |
| scored_0932 | 199 | 199 | 0 | 214 | 214 | 0 |
| scored_0933 | 110 | 110 | 0 | 112 | 112 | 0 |
| scored_0934 | 130 | 130 | 0 | 138 | 138 | 0 |
| scored_0935 | 153 | 153 | 0 | 168 | 168 | 0 |
| scored_0936 | 135 | 135 | 0 | 147 | 147 | 0 |
| scored_0937 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0938 | 99 | 99 | 0 | 101 | 101 | 0 |
| scored_0939 | 205 | 205 | 0 | 225 | 225 | 0 |
| scored_0940 | 111 | 111 | 0 | 114 | 114 | 0 |
| scored_0941 | 214 | 214 | 0 | 236 | 236 | 0 |
| scored_0942 | 108 | 108 | 0 | 109 | 109 | 0 |
| scored_0943 | 81 | 81 | 0 | 83 | 83 | 0 |
| scored_0944 | 189 | 189 | 0 | 216 | 216 | 0 |
| scored_0945 | 28 | 28 | 0 | 28 | 28 | 0 |
| scored_0946 | 200 | 200 | 0 | 229 | 229 | 0 |
| scored_0947 | 83 | 83 | 0 | 84 | 84 | 0 |
| scored_0948 | 113 | 113 | 0 | 120 | 120 | 0 |
| scored_0949 | 78 | 78 | 0 | 79 | 79 | 0 |
| scored_0950 | 107 | 107 | 0 | 108 | 108 | 0 |
| scored_0951 | 81 | 81 | 0 | 83 | 83 | 0 |
| scored_0952 | 200 | 200 | 0 | 225 | 225 | 0 |
| scored_0953 | 165 | 165 | 0 | 182 | 181 | 1 |
| scored_0954 | 70 | 70 | 0 | 72 | 72 | 0 |
| scored_0955 | 77 | 77 | 0 | 78 | 78 | 0 |
| scored_0956 | 209 | 209 | 0 | 237 | 237 | 0 |
| scored_0957 | 26 | 26 | 0 | 26 | 26 | 0 |
| scored_0958 | 24 | 24 | 0 | 24 | 24 | 0 |
| scored_0959 | 215 | 215 | 0 | 246 | 246 | 0 |
| scored_0960 | 107 | 107 | 0 | 115 | 115 | 0 |
| scored_0961 | 101 | 101 | 0 | 101 | 101 | 0 |
| scored_0962 | 30 | 30 | 0 | 30 | 30 | 0 |
| scored_0963 | 108 | 108 | 0 | 117 | 117 | 0 |
| scored_0964 | 184 | 184 | 0 | 208 | 208 | 0 |
| scored_0965 | 176 | 176 | 0 | 188 | 188 | 0 |
| scored_0966 | 78 | 78 | 0 | 78 | 78 | 0 |
| scored_0967 | 95 | 95 | 0 | 101 | 101 | 0 |
| scored_0968 | 148 | 148 | 0 | 165 | 165 | 0 |
| scored_0969 | 136 | 136 | 0 | 150 | 150 | 0 |
| scored_0970 | 215 | 215 | 0 | 244 | 244 | 0 |
| scored_0971 | 17 | 17 | 0 | 17 | 17 | 0 |
| scored_0972 | 107 | 107 | 0 | 117 | 117 | 0 |
| scored_0973 | 95 | 95 | 0 | 99 | 99 | 0 |
| scored_0974 | 213 | 213 | 0 | 241 | 240 | 1 |
| scored_0975 | 102 | 102 | 0 | 103 | 103 | 0 |
| scored_0976 | 95 | 95 | 0 | 95 | 95 | 0 |
| scored_0977 | 152 | 152 | 0 | 164 | 164 | 0 |
| scored_0978 | 93 | 93 | 0 | 96 | 96 | 0 |
| scored_0979 | 155 | 155 | 0 | 184 | 184 | 0 |
| scored_0980 | 115 | 115 | 0 | 120 | 120 | 0 |
| scored_0981 | 25 | 25 | 0 | 25 | 25 | 0 |
| scored_0982 | 252 | 252 | 0 | 295 | 295 | 0 |
| scored_0983 | 114 | 114 | 0 | 115 | 115 | 0 |
| scored_0984 | 113 | 113 | 0 | 116 | 116 | 0 |
| scored_0985 | 106 | 106 | 0 | 106 | 106 | 0 |
| scored_0986 | 159 | 159 | 0 | 173 | 173 | 0 |
| scored_0987 | 104 | 104 | 0 | 104 | 104 | 0 |
| scored_0988 | 110 | 110 | 0 | 110 | 110 | 0 |
| scored_0989 | 74 | 74 | 0 | 84 | 84 | 0 |
| scored_0990 | 161 | 161 | 0 | 179 | 179 | 0 |
| scored_0991 | 154 | 154 | 0 | 173 | 173 | 0 |
| scored_0992 | 239 | 239 | 0 | 282 | 282 | 0 |
| scored_0993 | 191 | 191 | 0 | 210 | 210 | 0 |
| scored_0994 | 117 | 117 | 0 | 117 | 117 | 0 |
| scored_0995 | 115 | 115 | 0 | 115 | 115 | 0 |
| scored_0996 | 104 | 104 | 0 | 105 | 105 | 0 |
| scored_0997 | 102 | 102 | 0 | 104 | 104 | 0 |
| scored_0998 | 174 | 174 | 0 | 191 | 191 | 0 |
| scored_0999 | 95 | 95 | 0 | 96 | 96 | 0 |
| scored_1000 | 218 | 218 | 0 | 242 | 242 | 0 |

</details>
