# FeMoCo76o113e full-XOR compiler

The best admitted build uses **3,454 CCX per pass**. It saves 43 against the unchanged-table control and 12 against the supplied 3,466-CCX self-contained reference. It remains 56 above the 3,398-CCX externally calibrated record, and needs another 255 to reach 3,199. It misses both requested score thresholds. No upload was made. External scores are comparison values supplied with this assignment. No global optimum or current leaderboard rank is claimed.

## Results and admission

| Result | Unchanged table | Symmetry optimized |
|---|---:|---:|
| 3+8 | 1,217 | 1,215 |
| 4+7 | 2,280 | 2,239 |
| CCX per pass | 3,497 | 3,454 |
| Total Toffolis | 13,416 | 13,330 |
| Loader qubits | 128 | 128 |
| Total scored qubits | 405 | 405 |
| Independent HMR phase coefficients | 3,443 | 3,398 |
| Mutation rejections | 240/240 | 240/240 |
| Error 1 in mHa | 19.999999989600673 | 19.999999989600455 |
| Error 2 in mHa | 19.999993924079116 | 19.999993924079116 |
| Score | 254,624,266.85888356 | 252,992,060.0200446 |

Both builds preserve the measured Lambda of 282.43169232694913 Ha, the gap of 3.9148980495810974 Ha and lambda_eff of 46.862097009445804. With these values the score is 405 × lambda_eff × (6422 + 2C), with C the per-pass count. The one-body margin is only about 1.04 × 10⁻¹¹ Ha. The gap clears its floor by about 4.96 × 10⁻⁸ Ha. Numerical portability beyond the tested stack is unverified.

Each CLI run passed 78,016 shots, for 234,048 per family and 468,096 total. The independent salts are recorded in the invocation logs. The Google CLI omits the salt from its JSON, so files for a given family have identical contents.

| Salt | Original score | Optimized score | Original peak KiB | Optimized peak KiB |
|---|---:|---:|---:|---:|
| gl11-a-5b7cd58f | 254624266.85888356 | 252992060.0200446 | 958,792 | 960,432 |
| gl11-b-e1e2c36a | 254624266.85888356 | 252992060.0200446 | 954,856 | 960,128 |
| gl11-c-8e044773 | 254624266.85888356 | 252992060.0200446 | 959,320 | 959,912 |

| k | Split | Original | Optimized | Saved | Boost fixture |
|---:|---|---:|---:|---:|---:|
| 0 | 3+8 | 245 | 243 | 2 | 274 |
| 1 | 3+8 | 243 | 243 | 0 | 272 |
| 2 | 4+7 | 229 | 227 | 2 | 271 |
| 3 | 4+7 | 227 | 221 | 6 | 272 |
| 4 | 4+7 | 229 | 227 | 2 | 271 |
| 5 | 3+8 | 243 | 243 | 0 | 273 |
| 6 | 4+7 | 229 | 227 | 2 | 271 |
| 7 | 3+8 | 243 | 243 | 0 | 272 |
| 8 | 4+7 | 229 | 226 | 3 | 272 |
| 9 | 4+7 | 227 | 221 | 6 | 273 |
| 10 | 4+7 | 227 | 222 | 5 | 271 |
| 11 | 3+8 | 243 | 243 | 0 | 271 |
| 12 | 4+7 | 229 | 226 | 3 | 272 |
| 13 | 4+7 | 227 | 221 | 6 | 274 |
| 14 | 4+7 | 227 | 221 | 6 | 271 |
| **Total** | | **3,497** | **3,454** | **43** | **4,080** |

The split column describes the scored controls. The boost fixture uses generic 4+7 on all 15. Its maximum width is 127.

## Numerical inputs

The input guarded.npz has SHA-256 `aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8`. The two specified inherited directories and wave6_strict have identical bytes. The local provenance record attributes the numerical seed to Ertuğrul Özer v15 via James Barlow's dataset. The local guard adjusted W and H2_I and re-decoded U. See NOTICE and provenance.json.upstream. No independent FCIDUMP-only recipe for these exact arrays was established. The compiler source is self-contained with respect to synthesis and starts from numerical inputs. There is no claim of independent ancestry for this control or of contest eligibility.

The locally supplied boost_9_127_48_pos.npz has SHA-256 `26ce96c6b2b51812c3225ad364d2b27dfa32f72ffc367518dff0c6c924763584`. It contains V, W and err2. The independent fixture reader recomputed the two-body Frobenius residual from the unmodified FCIDUMP and fixed shift as 0.013058997468849313 Ha versus the stored 0.013058997468849323. No training was rerun. The checkpoint lacks angle words, a tree and fitted offsets. For this test fixture.py assumes zero net offset, uses the corresponding one-body eigenvectors, builds a balanced tree and rounds the signed Givens chart to seven bits. The post-rounding residual is 0.3423374126633296 Ha and fails chemistry. The same compiler entry point built and proved all 15 loaders on the 1,219 distinct rows. This tests compiler generality for the specified shape only. Keep raw_check.zip out of submissions.

## Synthesis

For loader k the target is the XOR of consecutive five-word batches, with a zero predecessor for k=0. The output is a linear fan of product bits, low and high functions and constants. In GF(2), a product (y(l) + g(h))(z(l) + f(h)) contributes the mixed matrix yf + zg. The remaining yz and gf terms are pure low and high functions. The compiler accounts for them explicitly in the cache span or its parity check. Multi-bit fans use a clean product wire and HMR with a conditional CZ.

**4+7.** There are 76 complete 16-address banks and three cells in the last bank. Subtract the separable row and column through zero. The mixed table has 15 low and 75 high coordinates per independent output. Elimination of the mixed output columns leaves five loaders with 24 directions and five with 23. The 11 nonlinear low monomials and 68 generated high products cost 79 CCX. A parity selected from the data extends the last bank while protecting the two non-reference cells and the pure outputs. The Walsh search finds paired low vectors with a common output fan. Their high coefficients are solved linearly. Matrix equality, pure terms and parity are all rechecked.

**Conditional rank reduction.** The unchanged branch uses a fixed-table Walsh search with no edits. The optimized branch also uses a sequential quotient solver in triangular.py. If the preceding residual high vectors span S, the next chosen combination only has to vanish modulo S. The number of constraints per added dependency drops from 75 to 75 − dim S. The variables are the coefficients of earlier products and changes at legal dead cells. Common low annihilators are kept as full constraints. A second low direction can be imposed on just a subset of columns. A new plane cover must solve the entire lifted matrix and the bank parity before acceptance. Four of five 23-direction loaders reach 38 + 38 + 36 + 30 products, with the remaining one at 31 in the last group. Two of five 24-direction loaders reach 35 instead of 36 in the last group. These are bounded searches. The 41-CCX 4+7 improvement combines a stronger solver and dead-cell freedom, so it cannot be assigned solely to the dead cells.

**3+8.** The source includes the table-only Walsh, parity, prefix and scheduling algorithms from the prior self-contained project. The 151 non-reference complete bank rows in a 210-dimensional low/output space are covered by 96 independent pairs. Complete the two observed differences of bank 152, then solve the missing pure high parity. The scheduler creates 143 high products over time and four low monomials with at most 81 live product wires and a reserved fan wire. Conditional phase corrections after cache changes are obtained by solving over the linear and quadratic span of the remaining live wires. The two initial sign products cost two extra gates before the gauge. Each run regenerates all covers and instructions. No external subspaces, plans or circuit files are read.

## Attributing the gains

| Ablation | Exact result |
|---|---|
| Identity addresses and original row order, with gauge and optimized fitting | 3,454 CCX |
| GL search enabled, original row order | 3,454 CCX |
| Identity addresses and reordered whole banks | 3,454 CCX |
| GL search and reordered whole banks | 3,454 CCX |
| Bit-6 gauge on k=0 | 245 to 243 CCX |
| Separate 1+6+4 comparator with 829 addresses fixed to zero | 8,005 CCX |
| Same comparator with those entries free | 7,125 CCX |
| Same free comparator with the best nonidentity top-bit shear per loader | 7,125 CCX |

The selected GL gain is **zero**. Every selected L_k is the identity. The row permutation gain is **zero**. The four search arms had the same 2,239 subtotal. For each row ordering, enabling the GL candidates returned byte-identical internal 4+7 plans and factor data, so the corresponding 3+8 build is identical. The two distinct orders were independently serialized and symbolically checked. The optimized archive uses whole-bank reordering to exercise the exact permutation path. Extra CNOTs break ties against a rotated solution.

The 880-CCX don't-care saving applies only to the matched hierarchical comparator in ablation.py. Its lower 1,024 entries are a 64 by 16 table. The other slice is the XOR derivative across the high bit. Its observed part is twelve complete rows plus three cells. Fit the last two non-reference coordinates into the row span, fill unobserved mixed rows by zero and solve the paired matrices over the two monomial banks. The high-bit derivative uses one accumulator with an exact conditional ANF phase correction. Both arms were emitted, deserialized and proved, including all 2,048 addresses for the zero-fixed arm. The faster Walsh builds already exploit the partial domain by design. Their incremental zero-fixed cost is unmeasured. Subtracting 880 from a scored result would be invalid.

The shear study exhausts all 1,024 maps x10 ← x10 + m·x[0:10] per loader and prices the resulting pair ranks. The best nonidentity circuits move 415 or 416 of the 829 unused addresses into the lower half. They were emitted with CNOTs and the inverse CNOTs and proved. They tie the identity in this comparator. In the broader rank screen, a bipartite graph over observed high and low labels eliminates the two pure parts via XOR potentials. Its cycles give the exact mixed output quotient rank on the masked domain. The screen checked all 165, 330 and 462 coordinate splits and 1,536 sampled CNOT networks per split size. No general GL optimum was established. The Gaussian binomial product gives 50,955,971 three-dimensional subspaces and 866,251,507 four-dimensional subspaces in eleven dimensions.

## Exact masked rank and its synthesis limit

The independent ranklift.py experiment uses low bits (x0, x1, x10 + x2) and high bits h = (x2,…,x9). Each of the 256 high rows has at least one group of four observed low values. There are 48 fully observed rows and a seven-entry row. Treat the two 140-bit output groups as projections with nine common affine high features. Choose a section for the address features, retain the jointly forced residuals, pair independent complements of the two projections and fill the last partial group by a projected solve. The completed matrices agree on every observed cell. Their ranks equal the measured ranks of the fully observed projections, giving a matching lower bound for this precise matrix model.

| Loaders | Minimum rank | Possible independent first products modulo affine functions | Possible second products per first choice |
|---|---:|---:|---:|
| 0, 1, 5, 7, 11 | 129 | 0 | — |
| 2, 4, 6, 8, 12 | 112 | 4 candidates | 0 |
| 3, 9, 10, 13, 14 | 109 | 4 candidates | 0 |

For a minimum completion, restriction to either fully observed side is injective on its column space, since the rank there already equals the total rank. A new high-only AND must restrict into both known column spaces and must remain independent of the previous features on both sides. Project candidate products into the two quotients. The off-diagonal coefficients of the product of two independent linear forms have alternating rank two. Enumerate the kernel combinations with that rank modulo the live features. For the ten coded tables none of the four surviving first-product classes permits a second independent product. The five others fail at the first product. Separately, direct enumeration of all 10,795 first planes found none inside the specific constructed completions. This obstruction covers high-only constructions that stay within the minimum column space for this particular split. Larger intermediate spaces, mixed low/high controls and other GL maps remain possible. A matrix rank is insufficient to price a physical circuit.

## Exact numerical symmetries

Sign propagation uses a bit mask for the rotations on each leaf path. Solving equality of all leaf signs allows a global sign. Constraints protect the generic adjacent differences and select the two first-batch sign mismatches. The change flips only bit 6 in 10,336 cells. A Gray path with a nearest-neighbor Hamming ordering permutes whole 16-row banks within each legal group. It moves 64 one-body rows and 800 two-body rows. The selected rho order is unchanged. U and W follow each b index, H2_I follows the rho index. Independently tested unrestricted within-group Gray, spectral and group shuffles raised the sum of mixed ranks from 385 to 470. The fixed tree was retained.

Exact zero input is tracked by integer angle arithmetic. The sine child is zero for a zero parent or w mod 64 = 0, and the cosine child for a zero parent or w mod 64 = 32. The optimizer changed 1,958 of 2,315 dead cells with no change to the live support. The independently measured maximum vector deviation up to sign was 5.83 × 10⁻¹⁶ and the maximum packed X change was 3.33 × 10⁻¹⁶. All seven unchanged-control arrays match the original exactly in dtype, shape and values.

## Proof and reproducibility

Each deserialized KMB is simulated with one packed truth vector over all 1,219 valid addresses and 35 independent incoming word symbols. The instruction whitelist forbids a word as any control, conditional data edits and arbitrary phase powers. An HMR creates a distinct formal outcome. Its sign coefficient is the measured Boolean value XOR every subsequent conditional phase term for that outcome. Each coefficient must vanish identically, the selection must return, scratch must be zero and the word must equal its initial symbol XOR the requested delta. This proves all measurement branches on the contractual domain. It makes no phase claim outside that domain for scored submissions.

A second interpreter rejected 16 mutations per loader per build including output, scratch and address flips, forbidden controls, a cancelling word-control pair, duplicate measurement, unsupported and conditional operations, and removal of a nonzero phase repair. Official scoring uses the original hash-checked CLI on a byte-identical private RAM copy with one process at a time. The verifier SHA-256 is `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` and circuits.py is `fc027b52fdcebe14404f403a089122485d097ed65d03e6d989623d620b1ab68c`.

A fresh native source extraction reproduced all 16 members and the entire ZIP for each of the two scored controls and the raw fixture. The extra experiments are separate from synthesis. See README.md for commands, source-inventory.json for hashes, audit.json for array checks and evidence.zip for the receipts and diagnostics. The winning alias best.zip has exactly the bytes of best_symmetry_opt.zip.
