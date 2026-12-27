# FeMoCo76o113e three-factor Full-XOR compiler

Two new local submissions passed the original Google verifier on three salts each. The physical circuits use nonlinear intermediates across the address partition. The results improve both self-contained references. They miss the 3,800 target on A and the 3,398 and 3,217 targets on B. No upload or live ranking took place.

| Fixed numerical input | Reference CCX/pass | New CCX/pass | Saved | Loader width | Charged qubits | Charged Toffolis | Verified score |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, #37 raw-derived (9,129,46), b=8, J=6 | 4,677 | 4,485 | 192 | 128 | 436 | 16,213 | 332507004.3423207 |
| B, guarded (9,127,45), b=7, J=5 | 3,448 | 3,445 | 3 | 128 | 405 | 13,312 | 252650435.33284572 |

The A input is exactly the numerical member of #37 best.zip. No circuit from that archive was an input. Its FCIDUMP provenance is inherited from #37. This run starts at the supplied integer table and did not retrain the chemistry. The guarded control has the external numerical ancestry described in its NOTICE. It has no independent raw-only claim. The guarded compiler was regenerated from guarded.npz, including a byte-identical local reproduction of the 3,448 baseline before the new changes. Neither compiler reads a calibration file, stored basis or external gate plan. The only search hints in the winning code are deterministic scalar search parameters and seeds.

## What depth means here

The compiler splits the address into three groups of bits. It computes small label functions, builds mixed functions of two groups and uses them as controls in products with the third group. The compiled instruction sequences include cascaded ANDs, live basis changes, fan-out and adaptive measurement corrections. Their physical Toffoli depth exceeds three. There is no claim of a three-time-step implementation, an unrestricted synthesis optimum, or a proof that any competitor used a particular mechanism.

A fixed-split paired product (y(l) XOR g(h)) AND (z(l) XOR f(h)) has mixed matrix yf XOR zg after subtraction of the row and column through zero. Its rank is at most two. The pure terms yz and gf must still be paid for or recovered by linear fan-out. For a common output fan s, the two feature columns are y tensor s and z tensor s. On A the compiler searches the entire 39-output quotient at once. It uses a Walsh search to add dual constraints while retaining paired feature columns, chooses an independent paired basis and solves all high factors on the complete and padded rows. This gives 126 pairs spanning 252 of the 273 feature coordinates. Pure residuals are solved against actual live values at their creation times.

The dimension calculation giving d=6 describes a generic intersection for one restricted 4+7 construction. It does not bound the number of targets of a circuit gate. Nor does an information count for a generic family prove a lower bound for either fixed numerical table. In particular the 3,310 and 2,380 estimates do not certify scores or guaranteed resources on guarded.

## Nonlinear change of the address controls

For a=8h+l define S(h) = h0 h1 XOR h2 h3 on the low four bits of h. The low address supplied to the output products is l' = l XOR m S(h) for a nonzero three-bit mask m. The transform is its own inverse. S vanishes at both partial banks, 154 on A and 152 on B. There is no permutation of the submitted numerical rows. The compiler solves the delta at the inverse-transformed index, generates the forward change before forming the low cache and restores the original address after clearing that cache. The entry and exit solve for the same quadratic function in two different available high bases. Both changes use only X and CX. Earlier high products can be measured long before the exit.

In original address coordinates the low function becomes y(l) XOR [S(h) AND (y(l) XOR y(l XOR m))]. This makes the rank-two argument inapplicable to an individual physical product in the original coordinates. The internal transformed representation still uses paired planes. To check the distinction, readback.py decodes v2 packets directly, evaluates each CCX control product and computes its mixed rank on complete rows of the original grid. The width of the scratch pool and the full-XOR proof use all contractual addresses, including the partial row.

| Final archive | Mixed rank 3 | Rank 4 | Rank 5 | Rank above two with direct word fan | HMR outcomes |
|---|---:|---:|---:|---:|---:|
| A | 235 | 891 | 454 | 1,580 | 4,485 |
| B | 29 | 101 | 52 | 182 | 3,395 |

The corresponding before-shear runs counted zero products above rank two. The largest direct fans measured from the packet streams reached 33 and 28 distinct word bits, respectively. Raw wire fan counts include cache corrections, so they differ from the quotient solver fan counts. The guarded implementation uses this change on loaders 1 and 5, where both schedules cost 243. No guarded gate saving is attributed to that tie. A uses the transform in every loader. The separate 4+7 quotient solver on B remains staged. It updates earlier product fans across later outputs and does not solve a globally optimal unrestricted tensor decomposition.

## Why a static pool of 20 to 30 directions fails

Consider labels A, B and C in order from high to low. Write a=2^c h+l and use only h for which all C values are valid. Let U contain the constant and every function of A alone or B alone. Suppose the only additional controls available to the last layer are M shared functions of (A,B). Each output is a linear combination of these values, pure C functions and pair products of linear combinations from those spaces. When two C slices are XORed, all products of two (A,B)-only factors cancel. Every difference must lie in U plus the M-dimensional pool. If D stacks these differences over every low label and every output bit, then M is at least rank([U,D]) minus rank(U). Omitting the partial row only weakens this test. It applies to this fixed pool model. Streaming, larger dictionaries, or changing the control partition can evade its storage premise.

These are exact GF(2) ranks on the released tables. Every loader within each target had the same required dimension for each listed split. The last columns give the number of wires left for intermediates after fully allocating the three textbook label caches and one fan wire. Inactive label pruning or overlapping allocations can change those capacity figures.

| A+B+C label sizes | A minimum M | B minimum M | A spare | B spare |
|---|---:|---:|---:|---:|
| 3+4+4 | 57 | 56 | 42 | 55 |
| 4+3+4 | 60 | 59 | 42 | 55 |
| 4+4+3 | 129 | 127 | 42 | 55 |
| 5+3+3 | 127 | 126 | 34 | 47 |
| 3+3+5 | 26 | 26 | 34 | 47 |
| 2+4+5 | 20 | 20 | 30 | 43 |

For example, A has 77 full rows at c=4. The 3+4 label algebra has dimension 20 including the constant and the observed differences have rank 77. A 30-wire pool cannot account for the missing 57 directions. The two five-bit-low splits survive the dimension test. That test supplies no upper bound on the number of output pairs they require.

## Target A measurements

The #37 compiler and its report give the baseline breakdown. The 13 loaders actually use 1,638 output pairs and 52 nonlinear low wires over the pass, leaving 2,987 high products, including replacements. A model charging a fixed 141 high products misses this replacement cost.

| Experiment | CCX/pass | Scope |
|---|---:|---|
| #37 reference | 4,677 | Supplied prior score |
| Straight three-label 3+4+4 streaming | 5,538 | All 13 circuits serialized and symbolically checked |
| Restricted 5+3+3 start with single-product terminal anchors | 4,522 | All 13 symbolic proofs |
| Revised terminal tower, unsheared | 4,502 | Three local verifier passes |
| Selected nonlinear schedule | 4,485 | Three local verifier passes and clean rebuild |

The measured 3+4+4 schedule spent 12 high label products, 54 directed creations and 91 further high creations in every loader. Eleven low products and 258 output pairs bring the cost to 426. This is a result for the implemented scheduling policy. No lower bound of 426 is implied.

The selected schedule needs exactly 345 CCX in each loader. The name 5+3+3 here lists the five-bit algebra first. Its physical bit order from most to least significant is 3+5+3. The preceding dimension table instead uses literal high-to-low order throughout. Start with the algebra of the lowest five bits of h plus its three outer bits. Inside (u+x)(v+y), x and y belong to the five-bit algebra, so xy vanishes modulo that full algebra. The remaining equation is linear in x and y. Preserve the shear, six initial cuts and their controls, then remove seven scaffold directions. The narrowed solve also tests xy on the removed checks. This leaves 19 scaffold products. Steer into the first 64 required high factors, using linear changes followed by measurement when a pivot can be retired. Each extra demanded high direction is formed by one AND modulo the current span. The low cache occupies four wires and fan-out uses one. The live high space includes eight address bits and the virtual constant, so its steady-state dimension is 73. The initial schedule has 83 high creations, the remaining ordered demand stream requires 126 additional ones, and the final erasure tower needs six. The final accounting is 19 + 64 + 126 + 6 + 4 + 126 = 345.

The final 17-gate improvement relative to 4,502 combines different seeds, seven-direction narrowing, the transformed controls and a search over terminal anchor sets. It is not a one-variable causal estimate. The sign-fold and two dead-cell trials preserved mixed rank 507 and 1,638 pairs. They changed 58,642, 1,154 and 51 words respectively. They were dictionary tests only. All 1,241 zero-parent cells were included in the mask. No change to #37 numerical data was admitted.

## Target B measurements

The sign-only transformation changes 10,336 words and is already present in the 3,448 reference. Relative to that gauge, the selected table changes 1,911 of 2,315 zero-parent cells, with no live edits. All other arrays and the zero-parent support are identical. The largest decoded component change up to a row sign is 5.83e-16. The first chemical error is only about 1.04e-11 Ha below the official limit. Portability to an untested numerical stack is unknown.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #28 | 243 | 243 | 226 | 220 | 227 | 243 | 227 | 243 | 224 | 221 | 222 | 242 | 225 | 221 | 221 |
| Selected | 243 | 243 | 225 | 220 | 227 | 243 | 227 | 242 | 224 | 221 | 221 | 242 | 225 | 221 | 221 |

Disabling dead-cell changes while keeping the sign gauge and nonlinear addressing gave 3,495 CCX. The ten staged loaders then used 2,280 and the five ordinary 3+8 loaders used 1,215. That control passed all 15 symbolic checks and rejected 240 mutations. It was ineligible for official verification. The measured 50-gate difference includes the refits enabled by editable cells, with 48 gates in the staged solver and two in the sparse lifts. The comparison used four trials of the triangular solver without holes. It does not isolate a marginal value for each edit or an optimum without edits. The script fixed_words.py and logs are in the comparison directory of the guarded evidence. To reproduce it, copy that script beside rebuild.py after building and run python -B bounded.py fixed_words.py.

The ten four-bit-low loaders split the bank bits into 3 and 4. In the high parity hyperplane, the two small label bases supply seven nonlinear directions in total. The next layer adds 47 or 49 independent products of their linear combinations, then 14 or 12 more from the expanded span. This still costs 68 high products. The full cache costs 79 including the low algebra. The output solve uses 1,442 paired terms, of which 928 reach more than six physical targets. A final-stage solver can impose either high checks in the annihilator of previous columns or low contractions in the projected column space. On loader 2 the stages use 38, 38, 36 and 34 terms. Loader 10 benefitted from the changed dead-cell initialization and a fresh fit using the earlier solver. The 4+7 subtotal is 2,232.

The remaining five loaders cost 1,213. Three use 143 high products, four low products and 96 pairs each. In the other two, one dependency among the 194 columns of 97 pairs lets a bankwise binary toggle repair high-only parity. With the toggle q, a product changes by q(d1 b XOR d2 a XOR d1 d2), so all checks are linear in q. Both lifts solved 124 constraints. Each uses 141 scheduled high products, four low and 97 pairs. Counting only the 140 new high directions would undercharge the schedule.

For k=7, each word uses a sparse low position as its reference. The high checks are chosen in the complement of the five-bit algebra, the two fixed bits per word and uneditable differences. For a low slice with p<3 editable banks, assign the remaining 3-p checks to annihilate both its edit columns and the four target differences. Draw the three check vectors in those restricted spaces and verify the image rank and the full edit solve. The accepted trial made 71 edits and dropped mixed bank rank from 151 to 148. Its neighbor was solved again at 224. Repeating the older frozen-word lift on k=11 changed 80 cells and retained 242. The right chain closed at 225, 221 and 221.

The sparse screen on loaders 0 and 1 left no free checks in this restricted construction. Loader 5 with its own dead cells had only seven free directions before the sparse restrictions. A separate bounded trial using both adjacent masks found no lift. The screen does not prove that other completions or algebra choices are impossible. The 3,445 result remains 47 above the supplied calibrated reference and 228 above 3,217. No conclusion about a competitor's internal circuit follows from a matching score.

## Admission

For each serialized KMB, the circuit checkers use address truth tables and independent incoming word symbols. Word wires may only be data targets. Every HMR on scratch introduces an independent sign coefficient equal to the removed function. Conditional NEG, Z and CZ toggle that coefficient. A product erased immediately uses its two still-live controls. Retired basis directions instead use exact decompositions in the span of current constants, singles and pairs. The final tower is erased in reverse order. Thus an intermediate serving as a control can be measured without a second CCX only when its explicit phase equation has a solution. All coefficients are zero on every contractual address. Every selection bit is restored, scratch is zero and each word equals its input XOR the required delta. A includes the final three padded slots. Unspecified addresses are outside the claim.

The independent byte-level readback in each source reproduces this identity and the rank histograms. The negative harnesses reject 260 cases on A and 240 on B. These include two cancelling word-controlled gates and deletion of a consequential phase correction in every loader. No word controls or Z_POW occur.

The unmodified verifier SHA-256 is 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d. Its CLI lacks a thread flag. The included WSL launcher consumes --threads 2, sets process affinity to CPUs 0 and 1, caps numerical libraries at two threads, disables CUDA and sets a 3 GiB virtual memory limit. Each family used three independent default-size runs with different salts and no seed overrides. The verifier inputs and submission members have matching pre/post manifests. The JSON, standard error, GNU time records and derived seeds are in each evidence.zip.

| Target | Salt | Verified shots | Peak RSS in KiB | Score |
|---|---|---:|---:|---:|
| A | Empty string | 79,168 | 959,724 | 332507004.3423207 |
| A | tensor-2026-x | 79,168 | 960,776 | 332507004.3423207 |
| A | tensor-2026-y | 79,168 | 959,248 | 332507004.3423207 |
| B | Empty string | 78,016 | 952,044 | 252650435.33284572 |
| B | tensor-2026-x | 78,016 | 952,408 | 252650435.33284572 |
| B | tensor-2026-y | 78,016 | 951,628 | 252650435.33284572 |

Fresh Windows extractions of the final source archives independently synthesized all members and reproduced both entire ZIPs. The release drivers use Python 3.13.7, NumPy 2.4.4 and native MinGW-w64 GCC 13.2.0 with AVX-512. The 2 GiB Windows job caps cover the clean compiler process trees. No GPU or online leaderboard service was used. Reproduction commands, Apache-2.0 LICENSE, notices and SPDX headers accompany the source. Historical origin notices apply to their own distributions. The competition's data retain their own terms.

### A identity

- Numerical input SHA-256 64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec
- Source SHA-256 6f2b2525e0707ebf83321ad3f722bf011830e7e560190032e7f6faced508a33d
- Submission ZIP SHA-256 2f3ffd60a72b5e978be9f46beb5fea6f9556a72072ef18b6f95e63a8cdf6ae3f
- Verifier submission digest d46b757b291d363b802f427cabbd59158c164911987725dd258b66457a70c131
- Clean build peak job commit 253,534,208 bytes
- One-body error 0.018228342295836766 Ha
- Two-body error 0.01992555838768578 Ha

### B identity

- Numerical input SHA-256 aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8
- Source SHA-256 c278601df41b29ed152a12d8f23739edf49f03aae1dee185dd63f5aca18c3dc1
- Submission ZIP SHA-256 e4697480a0cfb4ee704b0249d0192c16b9af05c8cf1bf7e4408914f210ab0602
- Verifier submission digest 8b015e0de1d425b7cdda92dd40c5ed96caf91dc5a13781083eebf79b636bdad7
- Clean build peak job commit 254,087,168 bytes
- One-body error 0.01999999998960053 Ha
- Two-body error 0.019999993924078974 Ha
