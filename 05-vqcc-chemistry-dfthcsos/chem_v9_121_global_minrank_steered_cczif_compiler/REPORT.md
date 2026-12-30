<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9 #121 · FeMoCo angle loader compiler

**No chemistry-qualified result under 200M.** The unchanged #100 table improved from 3,603 to **3,602 CCX/pass**, a projected **259,394,854.350293**. The cleanest new compiler gain was on the rejected 1,588-address table, where a dense loader fell from 345 to **320**. The 10-bit synthetic dense tests reached **240** at both sizes. All three are still too expensive.

[Candidate ZIP](candidate121.zip) · [Unpacked family](release) · [Machine-readable results and receipts](results.json) · [Rebuild check](rebuild.json)

## Scope of verification

**VERIFIED circuit** means the emitted bytes passed the unmodified Windows Kickmix path in `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` at every legal address, forward and reverse, including register layout, repetition consistency, clean work qubits and zero observed phase error. Four distinct salts each ran 16 shots per address per direction, totaling 64. One 64-repeat allocation hit the private commit guard during input recovery. No guard was lifted. Every retained circuit was also checked symbolically with independent HMR outcomes, plus fault injections. Isolated cases use the official zero-to-delta convention. Nonzero original pairs additionally ran directly on both actual boundaries at 64 shots per address per direction. The two full-table comparisons use the actual 15-batch sequences throughout.

**VERIFIED table** below means an unchanged table with an earlier passing chemistry receipt. **PROJECTED score** uses previous chemistry metrics or an explicitly frozen λ. No fresh FCIDUMP evaluation, WSL certification, external submission, or Kaggle action was performed in this run.

| A | Input and comparison | Before | Best here | Chemistry evidence |
|---:|---|---:|---:|---|
| 1,016 | Synthetic dense, dynamic 3+7 before and after tuning | 246 | 240 | None |
| 1,021 | Synthetic dense, same comparison | 246 | 240 | None |
| 1,219 | #115 unchanged full pass | 3,627 | **3,598** | Prior PASS, words recovered from #115 |
| 1,219 | #115 sign-projected B0, matched input | 282 | 256 | Changed words |
| 1,473 | #100 unchanged full pass | 3,603 | **3,602** | Previous 3/3 PASS on original |
| 1,501 | #106 compressed B1 | 289 | **288.5 expected** | Prior PASS |
| 1,588 | #106 diagnostic B1 | 345 | **320** | FAIL, two-body error 22.663115 mHa |

Only rows labeled full pass are 15-loader totals. The mixed-cache construction is a bounded search. Neither 190 per dense loader nor the requested 215 average on the hybrid was reached. The public implementation and its alleged attribution were not consulted or independently established.

## Unchanged families

| Family | Per-loader CCX in order B0 through B14 | Pass | Model score |
|---|---|---:|---:|
| #115 | 262 261 235 229 235 261 235 262 235 229 229 261 235 229 229 | 3,627 | 259,558,845.673978 |
| [Hybrid 1219](hybrid1219/audit.json) | 256 256 235 229 235 256 235 256 235 229 229 254 235 229 229 | **3,598** | **258,458,055.015226** |
| #100 | 281 270 270 270 225 225 270 225 225 270 178 270 177 270 177 | 3,603 | 259,432,880.422909 |
| [Release](release/audit.json) | 281 270 270 270 225 225 270 225 225 270 177 270 177 270 177 | **3,602** | **259,394,854.350293** |

* Hybrid uses five new dense loaders and ten unchanged #115 followers. It averages 239.867. The distance to 3,225 is 373 gates. Its fixed part is 6,422 with Q = 405 and λ = 46.862097009445804. This beats the assigned #115 baseline. Earlier internal history reports a better compiler for that table. No family from that earlier source was used or reverified.
* The #100 candidate changes B10 only. All other KMBs, submission.npz and tree_edges.npy match the original byte for byte. The angle word SHA-256 is `b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd`. The gain is 38,026.072616 points. λ = 46.94576866177339, Q = 405, fixed = 6,439 and total = 13,643. Strictly below 250M needs at most 3,354, below 244M needs 3,197 and below 200M needs 2,040. Gaps are **248, 405 and 1,562**. The 3,195 planning number is conservative for this exact λ.
* Canonical candidate digest `95380bd399476d6be4f05f407427a7ce147cca72a98a4f93dc7bb654167d50f6`. ZIP SHA-256 `0645826155c44c2d9549bac7c9e19bac77d6c42161176bb67a68320e9f850990`. The archive contains 19 root entries and excludes audit files. It is ready for separate certification.

## Solver and failure analysis

1. **Arbitrary mixed cache.** [mixed.py](mixed.py) constructs a triangular decoder. Each new wire is the AND of two independent XOR forms over all live high wires, each shifted by an arbitrary subset of the special low points. Older steered wires may feed either side. The entire high basis must gain rank simultaneously off-point and on every selected slice. These maps need not preserve multiplication or be bank swaps. Actual truth columns propagate through every nonlinear operation and the final affine corrections. The resulting conditional phase repairs run in reverse dependency order.
2. **Coupled cover.** [grouped.py](grouped.py) changes the output basis by invertible transvections, chooses a grouped paired-plane basis and projects the next block through the span of every earlier product. [minrank.cpp](minrank.cpp) computes the exact quotient rank and returns witnesses for reusing old products through their output masks. A pair with fanout s and low masks y,z consumes two independent tensors y⊗s and z⊗s. The solve includes the two pure spill terms. The solver tries low projections and output bases, with greedy selection rather than a proof of minimum rank.
3. **Joint point solve.** In class C, low changes α and β in a write give αG(h) + βF(h) + αβ. Subtract the class representative to eliminate the quadratic constant. For each tested output direction u the remaining equations have coefficients u·s times the two physical high controls. The C++ elimination commits a direction only if every class remains consistent, rolling back failures. Arbitrary output directions can enter after a rejected pivot. Class broadcasts restore the constants. Exact residual column factorization closes every remaining point. A full projected rank leaves no tail. Helpers are physically charged. Sampled decoder choices, selected points and class assignments are recorded. The solver does not enumerate every possible network.
4. **Why #115 missed.** Its 282 probe has sign-projected words, 80 cache gates, 162 off-point products and 39 tail writes. Three points projected only four directions each. Two-bank swaps are a small family of transformations. On the unchanged B0 our 69-shift, three-point version used 11 low, 69 mixed, 2 helpers, 164 writes and 70 residual gates, totaling 316. Of 69 products, 54 shifted both inputs. With only two helper slots, the final correction dominates. A one-point trial and its pure-cache control both used 306. The literal 44 pure + 24 merged + 8 helper experiment used a **1,216-row sign-projected crop** with five borrowed sign wires. Both arms cost 299 including sign restoration. That experiment cannot be priced as the 1,219 table. The precise 44+24+8 arrangement with 11 separate low products would require 87 scratch slots versus 82 normally available. The crop and borrowing are explicit.
5. **Large-bank fallback.** The simultaneous high decoder requires its high basis to fit. On 94 or 100 banks this condition fails. [stream.py](stream.py) instead uses a 3+8 moving high subspace, solves arbitrary high-product cuts for batches of pending writes and selects initial phase anchors in the intersection with the later suffix. It uses a two-product fallback when a single-product cut is missed. This avoids a separate spill decoder. A single full steered 4+7 decoder spanning these larger tables remains unsolved. The #112 1,501 B1 used 188 high, 4 low and 97 writes. The 1,588 B1 staged fallback used 79 initial high, 54 refills, 11 low and 201 writes. Here the 320 solution has 211 high, 99 writes, 4 low, 4 inverse sign products and 2 terminal products. Eight high steps needed a second AND. The savings arise from a changed schedule and split as well as borrowing.
6. **#100 B10.** [exact.py](exact.py) searches physical flags of low polynomial products with complementary shears in both directions. The first flag has three nonlinear wires and the second grows from three to five. Both flattened 6×16 blocks fit 90 columns, each covered by 45 paired writes. Candidate planes whose pure low spill leaves the available polynomial span are excluded. The selected parameters are m = 13, g = 6 and shifts (48,29). A solved terminal functional handles address 1,472. Costs are 79 high, 8 low and 90 writes. Five invariant sign gauges of the original words provide independent high controls. At B1 the original carrier circuit costs 270 versus 290 for the tested arbitrary-word compiler. The 20-gate gap includes schedule differences.

## Followers and carrier scope

| Table | Rank | Strict XOR | Borrowed signs | Matched #112 omitted-mask fixture |
|---|---:|---:|---:|---:|
| 1,501 #106 compressed B14 | 20 | 254 | 249 | 211 |
| 1,501 #111 F02 one20 B14 | 16 | 196 | 196 | 197 on a different projected pair |
| 1,588 synthetic | 20 | 280 | 274 | 224 |
| 1,588 synthetic | 16 | 231 | 230 | 213 |

The #111 row uses its own passing chemistry receipt and already omits masks 9, 11 and 13. It cannot replace a batch on #106. The #112 omitted fixtures are separately verified changed words. Width alone is insufficient to quote a price. The 5+5+5, sparse 6+6 and 7+8 schedules are recorded per case.

For sign-extended words, CX from bit 5 to bit 6 exposes zero on the reachable boundaries. Four such wires store low products in the dense 1,588 winner. Five store high quadratic products in the staged followers. Each is returned by a coherent inverse CCX before reversing the CX bracket. No public wire is measured. The #100 sign gauges are instead nonzero known high functions. All carrier claims are limited to the legal adjacent words and their reversal. Strict XOR circuits additionally pass the formal 35-variable test for arbitrary initial words.

## Conditional phase experiment

[evict.py](evict.py) uses the same flags and paired cover in the three arms. It computes w = xy, forms t = wz and immediately releases w by HMR plus the conditional CZ on x,y. On a later HMR outcome b for t, the phase is (−1)^(bxyz). A single CCZ conditioned on b cancels it for either outcome. Thus the logical action is exact for every branch. The charge is 0.5 in expectation, not exactly 0.5 in a finite sample. Using a conditioned CCX to recreate w, applying CZ and reversing that CCX would cost two conditioned products, or 1 in expectation. Omitting either correction does not implement the same coherent operation.

| Actual B1 | Hold w | Recompute w | CCZ expected | Official sample / pass | Expected saving vs hold / redo |
|---:|---:|---:|---:|---:|---:|
| 1,473 | 323 | 322 | 321.5 | 321.500212152 | 1.5 / 0.5 |
| 1,501 | 327 | 326 | 325.5 | 325.498105430 | 1.5 / 0.5 |
| 1,588 | 348 | 347 | 346.5 | 346.499758934 | 1.5 / 0.5 |

The extra slot avoids two refills in each paired test. These are controlled ablations. The faster 3+8 schedules have different costs. [bridge.py](bridge.py) also searches the span of terminal quadratic corrections plus one cubic monomial. When a relation exists, a single conditional CCZ can replace an otherwise necessary bridge. On 1,501 it replaced one gate in a 289-gate circuit. The measured mean was **288.501379289**. A separate 1,588 bridge trial measured 322.498656919 and lost to 320. Salts, executed totals and independent direct-pair observations are in [results.json](results.json).

## Ten selection bits

The deterministic #108 synthetic convention uses seed 10A+r and sign-extends 6 data bits per word. No passing chemistry table was assumed. The 4+6 physical split has 64 high banks, six high address bits and the constant. Its 57 mixed cache products, 11 low products and 15 helpers fit the 83 available ancillas. At three special points the six classes per point closed every projected output, giving zero tail. The dynamic 3+7 split still wins at the two larger widths.

| A | Rank | Initial dynamic | Tuned dynamic if run | All-wire mixed | Selected | 15× projection |
|---:|---:|---:|---:|---:|---:|---:|
| 1,016 | 30 | 246 | 240 | 251 | 240 | 3,600 |
| 1,016 | 24 | 211 | 208 | 215 | 208 | 3,120 |
| 1,016 | 20 | 193 | — | 189 | 189 | 2,835 |
| 1,016 | 16 | 179 | — | 167 | 167 | 2,505 |
| 1,021 | 30 | 246 | 240 | 251 | 240 | 3,600 |
| 1,021 | 24 | 211 | 208 | 215 | 208 | 3,120 |
| 1,021 | 20 | 194 | — | 188 | 188 | 2,820 |
| 1,021 | 16 | 180 | — | 167 | 167 | 2,505 |

**PROJECTED** with λ = 46.95 and one measured price repeated 15 times. These are arithmetic scenarios, with no 75-column fit or chemistry certification. The 195M pass ceilings are 3,026, 3,020 and 2,770 respectively.

| R/B/C | Fixed T | Q | Dense 30 | 24 | 20 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| 20/47/26 | 4,625 | 389 | 215,966,478.75 | 198,433,470.75 | 188,023,247.25 | 175,969,304.25 |
| 15/63/28 | 4,719 | 386 | 216,004,461.30 | 198,606,669.30 | 187,733,049.30 | 176,315,748.30 |
| 15/63/34 | 5,164 | 388 | 225,230,042.40 | 207,742,106.40 | 196,812,146.40 | 185,335,688.40 |

## Required profiles below 200M

For pass price P the exact model is λQ(T_fixed+2P). For unconditional gates the maximum integer pass is ceil((200M/(λQ)−T_fixed)/2)−1. For fractional means use the strict inequality before rounding. With L dense leaders at 320, the remaining 15−L followers must sum to at most the integer ceiling minus 320L. The table gives the largest **uniform integer follower** price for each L. The 320 price was measured at A = 1,588 only. The other shapes use it for sensitivity.

| Shape and λ assumption | T_fixed | Q | Pass ceiling | 0 leaders | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24/63/24 diagnostic, 46.9582527972 | 5,462 | 390 | 2,729 | 181 | 172 | 160 | 147 | 131 |
| 24/63/24, 46.95 | 5,462 | 390 | 2,730 | 182 | 172 | 160 | 147 | 131 |
| 24/63/20, 46.95 | 5,020 | 389 | 2,965 | 197 | 188 | 178 | 167 | 153 |
| 32/47/20, 46.95 | 5,040 | 389 | 2,955 | 197 | 188 | 178 | 166 | 152 |
| 18/63/28, 46.95 | 5,135 | 389 | 2,907 | 193 | 184 | 174 | 162 | 147 |

For the supplied planning ceiling of 2,734, one 320 leader leaves 2,414 across 14 followers, or 172.429 on average. Reaching that ceiling below 200M requires λ < 46.918619654. The measured 1,588 diagnostic λ allows only 2,729. Even 15 copies of the 213 omitted fixture cost 3,195. No mixture of these measured 1,588 options works at the stated normalizations. The installed SpinFreeData_V1 gives 5,040 for 32/47/20, with A = 1,580. Full profiles for 0–14 leaders are in the ledger.

## Provenance and reproduction

62 cases, 118 circuit occurrences, 94 distinct KMB hashes, 20,133,632 official circuit-shot executions and another 4,471,424 direct transition executions. 1,067 symbolic mutations were rejected. Maximum Q was 128. No observed word, selection, scratch or phase error and zero Z_POW. All 118 entries regenerated byte for byte, including the 14 unchanged KMBs in the release. The official salts count covers *both* directions for each address. These runs cannot establish a global optimum.

All new sources are Apache-2.0. Inputs were limited to the assigned internal Apache sources and tables, native Kickmix and the official verifier. The 1,219 words came solely from the #115 KMBs. Their numerical ancestry is inherited, so an independent cold-start chemistry claim is unwarranted. The SHA-256 of those 75 recovered columns as contiguous uint8 is `0341adafda4135bf3da7fa7e190d36e30ba7b4d74e874524c72945ab2ddce391`. The #115 sign-projection hash also matches. No external netlist, plan, competitor archive or competitor code was opened. See [NOTICE](NOTICE).

Native Windows x64 only. [guard.py](guard.py) sets the single-threaded numerical environment before imports, restricts process/job private commit to 260/275 million bytes and sets the worker's hard maximum working set to 282,000,000 bytes. Peak recorded simulation working set was **161,005,568 bytes**. The separate compiler build sampled a maximum summed process-tree peak of **167,559,168 bytes** with job peak commit 136,814,592. These are working-set measurements for this work, not host-wide RAM totals. Numerical work used a single thread per worker.

Run from this directory on the assigned machine. Keep #100, #103, #108, #112, #115, the #106 and #111 inputs, the official verifier and the native simulator in their original sibling paths. [results.json](results.json) records dependency hashes. The release builder reads the original #100 table and preserves the 14 unchanged loaders. The replay driver regenerates selected programs from their saved parameters and compares exact bytes, without relying on search logs. The last simulation command is slower and rewrites the local audit receipts.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:TEMP = $env:TMP = (Get-Location).Path
python -B build.py
python -B base.py 8
python -B replay.py release --simulate
python -B replay.py all
python -B replay.py all --simulate
python -B ledger.py
~~~

The 8-shot step only seeds the recovered input fixture. Its independent 64-shot checks are in original115 and hybrid1219. The byte replay uses the same native compiler toolchain and local Apache dependencies. For the release alone, run the build, release replay and ledger steps. The candidate archive is under the assigned directory.


