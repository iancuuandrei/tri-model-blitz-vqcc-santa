# FeMoCo76o113e: factorization physics for VQCC Task 3

26 December 2026. Everything here ran on the CPU. Errors come from the unmodified `dfthc_math.py`, or from a packed form that agrees with it to 1e-12 on five stored tables. Costs come from the unmodified `SpinFreeData_V1`. A number marked *model* or *forecast* was not measured.

Terms: `(R, B, C)` is groups, rows per group, copies per group. A *pass* is one use of the angle loaders; the cost counts two. *Continuous error* is e2 before the angles are put on the grid. *Rounding part* is sqrt(e2² − continuous²). A *product* is one Gauss-Newton curvature product, the unit of solver effort.

## 1. Results

1. **I found no route below 200M.** At (9,127,45) a score of 200M needs at most 2,066 CCX per pass, even with lambda_eff at its proven floor. The public table uses 3,217. The cheapest shapes that the error model puts at 20 mHa score about 226M with loaders as efficient as the public ones, and about 253M with the best unplanted loaders seen so far (*model*, J = 10). These shapes have B = 63, where the error model is not confirmed; with B of 95 or more the figures are 233M and 262M.
2. **#43 fails on rounding, not on capacity.** Its continuous error is 13.13 mHa, lower than the 14.72 mHa of `guarded.npz`. Its rounding part is 20.3 mHa against 13.5. The missing ingredient is a decoder that has settled around grid values of its stiffest angles, plus a better tree (section 4).
3. **A better Givens tree lowers e2 by 4.36 mHa at equal effort** (27.77 → 23.41), measured on the #43 decoder against the official starter tree with the same solver (section 5).
4. **(11,127,37) passes all chemistry gates at 7 bits, made on the CPU: e1 16.40 mHa, e2 19.92 mHa, lambda_eff 49.96.** A second locking pass over a finished table made the difference: 20.22 → 19.62 mHa before the finish (section 6).
5. **`train_femoco_sub190m.py` is ready for the RTX 5050.** The five-step CPU dry run starts from the raw FCIDUMP and matches `dfthc_math.py` to 1.3e-15. It has not run on a GPU.

**Can the script push these shapes below 20 mHa at 7 bits?**

| Shape | Continuous error | Rounding part allowed at 20 mHa | Best rounding part so far | Below 20 mHa? |
|---|---|---|---|---|
| (15,127,28) | 9.90 | 17.38 | 12.73 | Yes. Table of mine passes all chemistry gates |
| (12,127,36), (13,127,32) | 11.43, 10.48 | 16.4, 17.0 | #48 tables: 19.92, 19.37 mHa in total | Yes (#48) |
| (11,127,37) | 13.16 | 15.06 | 14.56 | Yes. Table of mine passes all chemistry gates |
| (10,127,41) | 13.79 | 14.49 | 14.5 to 15.8 (*forecast*) | Open: e2 20.0 to 21.0 at the CPU effort. The most useful GPU run |
| (9,127,45) | 15.21 (14.72 in the guarded basin) | 12.98 (13.54) | 15.8 to 17.3 (*forecast*) | Unlikely: e2 22 to 23 at the CPU effort |
| (9,127,40) | 17.79 | 9.15 | none | No |
| (9,105,45) and all other 10-bit shapes | 22.25 to 35.31 | none | none | No. The continuous error is already above 20 |

Continuous errors are the best cold fits available (#48's, and mine for (9,127,48)). They are results of a local optimizer, not proven lower bounds. The two forecasts scale my measured (11,127,37) and (9,127,48) locks by the number of rows; the laws are good to about 5%.

## 2. Run this on the GPU

```powershell
cd D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_opus56_femoco_physics_basin
$py = "D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe"
$fits = "..\chem_astra_wave12_allgreen_b7_sub220m\work"
$slow = "--first","128","--growth","1.15","--steps","120","--stop","3e-4","--passes","3"

# 1. The open question: (10,127,41) from #48's cold continuous fit
& $py train_femoco_sub190m.py --shape 10,127,41 --out runs\g10 --start "$fits\s10_127_41d1.npz" @slow

# 2. Two more passes on my finished (11,127,37) table; runs\g11 already holds its state
& $py train_femoco_sub190m.py --shape 11,127,37 --out runs\g11 @slow

# 3. (9,127,45) from #48's cold continuous fit
& $py train_femoco_sub190m.py --shape 9,127,45  --out runs\g9  --start "$fits\s9_127_45d1.npz"  @slow

# 4. Continuous fit only, to test the B = 63 family (section 3)
& $py train_femoco_sub190m.py --shape 26,63,26 --out runs\g26 --fit-steps 1200 --stop-after fit
```

The `--start` files are #48's cold continuous fits. Without `--start` the script makes its own fit from random rows. Every stage writes a checkpoint, and the same command resumes. The result is `submission.npz` plus `report.json` with the official metrics.

If a run succeeds, the score still depends on the loaders. With #48's loader efficiency (4,859 CCX per pass at 1,727 addresses) and lambda_eff 47.5, (10,127,41), (11,127,37) and (9,127,45) would score about 287M, 295M and 277M (*model*), against 312.40M for #48. A table that only just meets e2 has no room to lower lambda_eff, so its score is a few percent worse than that.

## 3. Cost landscape

I called the official class at every point of brot 5–8, J 4–10, R 1–24, B 31–255, C 15–80: 9,979,200 points. All 23 regression values match.

**What moves the qubit count**

- The angle loader almost never does. A 128-wire loader raises Q at 224 points of 9,979,200, so 10-bit addresses do not lower Q. They only make each loader cheaper.
- The inner state preparation does. For brot 7, R = 9, C = 45 it charges (temporary, persistent) qubits:

| B from | 31 | 33 | 64 | 65 | 80 | 128 | 129 | 160 |
|---|---|---|---|---|---|---|---|---|
| temporary | 508 | 270 | 271 | 286 | 287 | 288 | 303 | 304 |
| persistent | 79 | 81 | 82 | 83 | 83 | 84 | 85 | 85 |

- **B = 63 is the useful cliff.** It saves 15 to 19 qubits against B = 127. B = 31 is good only at brot 5 and 6 (253 temporary qubits).
- Toffolis jump by about 410 at every B = 16m, so B = 63, 79, 95, 111, 127 are the good values.
- brot 6 saves J qubits and 300 Toffolis against brot 7.

**Loader budget for 200M** (J = 5, brot 7, lambda_eff at its floor 46.786). The last column compares the budget with a counting bound for 15 independent loaders with generic contents; below 1.00 a generic table cannot reach 200M that way.

| Shape | Addresses | Q | Toffolis without loaders | CCX per pass for 200M | Budget / bound |
|---|---|---|---|---|---|
| (9,127,45) | 1,219 | 405 | 6,422 | 2,066 | 0.77 |
| (9,127,40) | 1,219 | 405 | 6,024 | 2,265 | 0.84 |
| (9,127,36) | 1,219 | 405 | 5,706 | 2,424 | 0.90 |
| (8,127,44) | 1,092 | 404 | 5,953 | 2,314 | 0.92 |
| (8,127,40) | 1,092 | 404 | 5,671 | 2,455 | 0.97 |
| (9,105,45) | 1,021 | 405 | 5,973 | 2,291 | 0.94 |
| (9,105,36) | 1,021 | 405 | 5,338 | 2,608 | 1.07 |
| (9,95,45) | 931 | 405 | 5,548 | 2,503 | 1.08 |
| (10,94,40) | 1,016 | 405 | 5,510 | 2,522 | 1.04 |
| (10,95,34) | 1,026 | 404 | 5,103 | 2,739 | 1.13 |
| (12,79,34) | 1,024 | 404 | 5,127 | 2,727 | 1.12 |
| (13,73,31) | 1,025 | 404 | 5,086 | 2,748 | 1.13 |
| (14,67,29) | 1,014 | 404 | 5,092 | 2,745 | 1.13 |
| (15,63,27) | 1,021 | 386 | 4,649 | 3,213 | 1.32 |
| (20,47,22) | 1,016 | 389 | 4,343 | 3,323 | 1.37 |
| (11,127,37) | 1,473 | 405 | 6,439 | 2,058 | 0.69 |
| (15,127,28) | 1,981 | 405 | 6,552 | 2,001 | 0.57 |

Loaders built so far cost 1.2 times this bound for the public planted table and about 1.5 times for unplanted ones (#48: 1.49). The shapes with a comfortable budget are the ones whose continuous error is far above 20 mHa.

**Error model.** On 15 cold fits the continuous error follows

error² = (Eckart–Young tail at rank R·C)² + (e^20.620 · R^−1.940 · B^−1.941 · C^−1.121 mHa)²

within 3.1% (6.3% for (9,127,48)). So accuracy depends on the number of rows R·B and on C, not on R and B separately. Rank is not the limit at R·C = 405: the tail there is 3.90 mHa. It crosses 20 mHa at rank 290, 15 at 307 and 10 at 330.

**Best shapes that the model puts at 20 mHa** (rounding part at the effort of the two-pass (11,127,37) run)

| Loaders / bound | brot | J | Shape | Q | Toffolis without loaders | CCX per pass | Score | Continuous / total e2 |
|---|---|---|---|---|---|---|---|---|
| 1.2 | 7 | 10 | (24,63,27) | 425 | 5,779 | 2,777 | 225.8M | 15.2 / 19.9 |
| 1.2 | 7 | 5 | (24,63,27) | 390 | 5,779 | 3,746 | 242.6M | 15.2 / 19.9 |
| 1.5 | 7 | 10 | (24,63,27) | 425 | 5,779 | 3,472 | 253.4M | 15.2 / 19.9 |
| 1.5 | 7 | 5 | (22,63,33) | 390 | 6,124 | 4,468 | 275.3M | 14.3 / 20.0 |
| 1.2 | 6 | 10 | (48,63,9) | 413 | 4,477 | 3,748 | 231.8M | 13.8 / 19.9, one-body rows fail |
| 1.5 | 6 | 10 | (43,63,12) | 416 | 4,891 | 4,416 | 267.6M | 12.2 / 19.9, one-body rows fail |
| 1.2 | 8 | 10 | (7,142,52) | 467 | 6,778 | 2,346 | 251.1M | 17.6 / 19.8 |
| 1.5 | 8 | 10 | (6,143,67) | 467 | 7,153 | 2,716 | 275.4M | 16.9 / 19.9 |

brot 5 needs far more rows still: its best model score at 20 mHa is 342M.

**J.** Each step of J costs brot more qubits and pays only when the number of loaders ceil(75/J) falls. Best model score at 20 mHa for 7 bits, in millions:

| J | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| loaders per pass | 19 | 15 | 13 | 11 | 10 | 9 | 8 |
| any B, loaders 1.2 × bound | 255.7 | 242.6 | 239.5 | 231.7 | 231.8 | 229.8 | 225.8 |
| any B, 1.5 × bound | 291.6 | 275.3 | 271.3 | 261.8 | 261.6 | 258.9 | 253.4 |
| B ≥ 95, 1.2 × bound | 266.0 | 251.4 | 248.0 | 239.7 | 239.7 | 237.4 | 233.1 |
| B ≥ 95, 1.5 × bound | 303.7 | 286.6 | 282.1 | 271.5 | 271.0 | 267.7 | 261.8 |

So J = 10 would be 7 to 9% better than J = 5, if loaders with 70-bit outputs come as close to the bound as the 35-bit ones do. I have not seen such a loader in the sibling folders. The best shapes with B ≥ 95 are (16,95,27) and (13,111,31).

**How close is 200M?** The smallest total error that the model gives to any point below a target score, with every bit of every angle loaded:

| Loaders / bound | Below 200M | Below 220M | Below 240M |
|---|---|---|---|
| 1.0 | 22.1 mHa at (31,63,14) | 16.4 mHa at (32,63,19) | 12.6 mHa at (40,63,17) |
| 1.2 | 28.9 mHa at (20,63,24) | 21.6 mHa at (24,63,24) | 16.6 mHa at (31,63,20) |
| 1.5 | 38.1 mHa at (46,31,18), brot 6 | 30.2 mHa at (16,63,36) | 23.3 mHa at (20,63,32) |

All of these use J = 10. So 200M is out of reach in this model even with loaders exactly at the counting bound.

The B = 63 family with 23 to 32 groups is the main new direction this sweep found, next to J = 10. It costs 390 qubits and has as many rows as (12,127,36). **Its continuous error is not verified.** My random-start CPU fit of (26,63,26) was at 26.21 mHa and still falling after 4,826 products, while the model says 13.5. A start split from (13,127,33) stalled near 170 mHa. Check it on the GPU before anything else depends on it.

**Counting floors when precision is spent optimally** (one circuit per batch of five angles, each angle with its own number of bits, *model* for the rounding law)

| Shape | Bits per angle needed | CCX per pass at the floor | Allowed for 200M | Score at the floor, J = 5 / J = 10 |
|---|---|---|---|---|
| (9,127,45) | 4.43 | 2,100 | 2,066 | 201.3M / 193.5M |
| (9,127,40) | 5.04 | 2,251 | 2,265 | 199.5M / 189.8M |
| (10,127,41) | 4.19 | 2,158 | 2,045 | 204.3M / 196.1M |
| (11,127,37) | 4.25 | 2,289 | 2,058 | 208.7M / 199.5M |
| (12,127,36) | 3.88 | 2,282 | 1,948 | 212.6M / 203.8M |
| (15,127,28) | 3.58 | 2,464 | 2,001 | 217.5M / 207.0M |

This assumes that batches share no products. If they may share, the only bound I have is 1,428 CCX per pass at (9,127,45). So 200M is not excluded, but it needs loaders at or below an information floor that no built loader has come near.

## 4. Why guarded.npz passes and #43 does not

| | guarded (9,127,45) | #43 (9,127,48) |
|---|---|---|
| e2 as stored | 20.000 | 24.335 |
| after refitting the weights only | 19.581 | 24.335 |
| continuous error, angles free | 14.718 | 13.393 (13.130 with more steps) |
| **rounding part** | **13.54** | **20.32** |
| distance of the 512 stiffest angles from the grid after relaxing, in steps | 0.045 | 0.134 |
| ranks 512–2,048 | 0.075 | 0.206 |
| ranks 2,048–4,096 | 0.122 | 0.268 |
| ranks 4,096–8,192 | 0.192 | 0.369 |
| tree, forecast ratio to the starter (log-mass) | 0.80 | 0.98 |
| mean log2 curvature per angle | −15.13 | −14.57 |

Random grid offsets would give 0.289 steps. When the stored tables are released, guarded's stiff angles barely move: the continuous optimum next to it already sits on grid values where it matters. #43's stiff angles move three times as far, so its rounding was imposed on a decoder that wanted other values.

**The missing ingredient is therefore the order of operations.** Lock the stiffest angles, re-converge everything that is still free, repeat. #43 rounded all angles under one schedule. Splitting the ratio 0.67 between the two rounding parts gives tree 0.84, row sensitivity 0.89, decoder 0.89. That split is my inference from the price law, not a measurement.

Candidates from the task that turned out not to matter for e2:

- **Weight signs.** 49% of guarded's weights are negative, but that is a gauge. Flipping 199 of 405 column signs makes all of them nonnegative without changing any error. #43 keeps 2.8% negative mass. This affects lambda_h2 (L1 norm 437.6 against 466.6), not e2.
- **Tree depth.** The curvature-weighted depth is 6.258 against 6.280.
- **Copies per group.** guarded has one weak group (norm 2.87, the others 6.0 to 7.3). #43 has none.

**Why (9,170,52) and (9,200,52) passed.** Both parts of the error fall with the number of rows: the continuous part as (R·B)^−1.94, the rounding part as about (R·B)^−0.85. From #43's 1,143-row table the two laws predict 17.5 and 14.9 mHa for 1,530 and 1,800 rows. The stored tables have 18.61 and 13.23.

**The "70 fewer active bits".** Every row can be written with cos θ ≥ 0 in all 75 rotations: give each sine the sign of u_child · u_parent, and the row changes at most by a global sign, which no error sees. Bits 6 and 5 of every 7-bit word are then equal. So one bit in seven carries no information in any table, whatever its accuracy.

| Active mixed-output bits of 525 | as stored | after fixing the signs |
|---|---|---|
| guarded | 450 | 450 |
| #43 | 508 | 450 |
| my (15,127,28) | 500 | 450 |

Rows are unchanged to 9e-16. guarded gains nothing here that a cold table cannot have for free, and the script now writes its tables this way. I could not reproduce 385 from the stored file. The number appears in `chem_astra_fullxor_sub3200\README.md` for complete address banks, and re-encoding raised it to 449 there.

## 5. The Givens tree

**Setting.** Rotation k splits an amplitude a_k between two subtrees, so a_k² is the sum of u_v² over the orbitals below it. The tangent ∂u/∂θ_k has length a_k, and the 75 tangents of a row are mutually orthogonal: a deeper tangent lies inside one subtree and is orthogonal to that subtree's unit vector. In squared e2, angle k of row b has curvature H = 4 a_k² s_b² plus a small rank-one term, with s_b = ‖(wY)_b‖.

**If nothing re-converges**, the expected error is step²/12 · Σ H, and Σ_k a_k² = Σ_v u_v² · depth(v). That is a weighted path length, so the Huffman tree on the pooled masses Σ_b 4 s_b² u_bv² is exactly optimal. It gains only 2% over the starter (ratio 0.979 on guarded's rows, 0.984 on #43's). The starter tree is already nearly optimal in this sense, which agrees with the forum observation.

**If everything else re-converges perfectly**, what counts is the determinant of the curvature matrix. A change of tree changes log det H by exactly Σ log a_k². Checked numerically on 24 dense rows: 8,590.438574 for the chain and 103.011196 for the Huffman tree, equal on both sides to 1e-6. The best tree then has many dead angles, not a small depth.

**Real solvers sit between the two.** Fitted to the error increments of locking runs, an angle of curvature H costs step²/12 · price(H) with

price(H) = H / (1 + (H / 2.6e-8)^0.385), about 1.21e-3 · H^0.615.

The tree search minimizes Σ price(H) by prune-and-regraft moves with exact evaluation of every move, starting from the starter tree or from #43's tree. I do not claim a global optimum. Searches from different starts end within 0.7% of each other in this forecast, yet their measured locks differ by up to 2.1 mHa (last two rows below). So the forecast finds good trees but cannot rank the best ones. I chose the default by a measured lock.

**Measured on the #43 decoder at 7 bits** (same solver, same schedule, about 3,000 products each)

| Tree | e2 (mHa) | Rounding part | Ratio to starter |
|---|---|---|---|
| **official starter** | **27.774** | 24.475 | 1.000 |
| #43's own tree | 25.523 | 21.886 | 0.894 |
| log-mass tree | 25.023 | 21.301 | 0.870 |
| saturating price | 24.033 | 20.129 | 0.822 |
| **pooled price-law tree, the default** | **23.413** | 19.385 | 0.792 |
| price-law tree from another search seed | 25.495 | 21.854 | 0.893 |

Shapes forecast by the same law relative to the starter: binary heap 1.02, maximum spanning tree 1.02, chain 1.29, star 1.31, Huffman 0.97, guarded's tree 0.94 (saturating price). Every tree that ignores the pooled masses is worse than the starter, as the forum reported.

**One tree is enough.** On eleven cold fits from (9,105,45) to (15,127,28), a tree searched on pooled rows of four of them is within 0.1% of trees searched on the shape itself. So the script uses one fixed tree. `--search-tree` is off by default: it gains about 0.1% in the forecast, which is less than the forecast can resolve.

**The one-body rows use the same tree**, and e1 varies much more between trees than the two-body price does (offsets at the SOS optimum):

| Tree | Two-body forecast | e1 at the exact tensor | e1 on the (15,127,28) table | e1 on the (11,127,37) table |
|---|---|---|---|---|
| starter | 1.000 | 14.71 | 12.70 | |
| **pooled price-law tree, the default** | 0.9015 | 18.65 | 21.2–22.5 | 16.00 |
| same, one-body rows ×10 | 0.9018 | | 21.57 | 21.27 |
| same, one-body rows ×30 | 0.9108 | | 18.49 | 16.17 |
| seed 2 | 0.9046 | 18.53 | 14.62 | |
| seed 5 | 0.9046 | 18.01 | 14.85 | 13.91 |

No first-order functional of the tree predicts these numbers. The default tree has the best two-body lock and a poor one-body error; the softened offsets of section 7 repair the second.

## 6. Locking to 7 bits

The schedule locks the stiffest free angles in growing chunks. After each chunk, damped Gauss-Newton steps re-converge all other angles and all weights. About 60 conjugate-gradient iterations per step are enough: they act as a trust region, and longer solves were rejected or gained nothing.

| Decoder and tree | Products | Continuous | e2 | Rounding part |
|---|---|---|---|---|
| (9,127,48), log-mass tree, short | 2,981 | 13.13 | 25.02 | 21.30 |
| (9,127,48), log-mass tree, long | 14,225 | 13.13 | 23.58 | 19.58 |
| (11,127,37), pooled tree, short | 3,147 | 13.16 | 22.16 | 17.83 |
| (11,127,37), pooled tree, long | 13,769 | 13.16 | 20.22 | 15.35 |
| (11,127,37), pooled tree, long, then a second pass | 26,159 | 13.16 | 19.62 | 14.56 |
| (15,127,28), own tree, short | 3,598 | 9.90 | 16.13 | 12.73 |

**The second pass** keeps the 2,231 stiffest angles of a finished table, frees the other 102,544 and locks them again. After 610 products it was already below the first pass at the same point, and the gain survives to the end. The script does this by default (`--passes 2`).

**A table that passes everything.** `runs\r15-cpu\submission.npz`, (15,127,28), 7 bits, unmodified `dfthc_math.py`: e1 16.243 mHa, e2 18.138 mHa, Lambda 288.44, E_gap 3.914901, lambda_eff 47.362. The continuous fit is #48's; tree, locking and finish are mine. It is not a better score than #48: at #48's loader efficiency it would be near 328M (*model*).

**The same for (11,127,37).** `runs\r11-soft\submission.npz`, 7 bits, unmodified `dfthc_math.py`: e1 16.399 mHa, e2 19.916 mHa, Lambda 320.74, E_gap 3.914901, lambda_eff 49.960. It has 1,397 two-body rows; #48's (13,127,32) table has 1,651. The small e2 margin leaves lambda_eff at 49.96, so at #48's loader efficiency it would score about 310M (*model*, no loader was built). More passes would buy margin, then a lower lambda_eff. `runs\g11` holds this table ready for that (section 2).

**brot 6.** Halving the grid resolution doubles the rounding part. That gives about 25.5 mHa for (15,127,28), so e2 near 27 (*forecast*; I did not run a 6-bit lock). By the fitted laws a 6-bit table needs about 3,000 rows, for example (48,63,9). The model then scores it at 232M or more, no better than 7 bits. The one-body rows fail at 6 bits by measurement (section 7).

## 7. One-body error

- e1 is a hard lattice problem of its own: 5,700 angles against 2,850 reachable equations. Naive rounding gives 100 to 116 mHa. Stiffest-first locking with exact Gauss-Newton steps gives 12.7 to 22.5 mHa, depending on the tree.
- First-order theory forecasts 2.8 to 3.6 mHa. The gap comes from weak eigenvectors: they absorb the errors of strong ones by turning far, and most of the remaining residual sits on the diagonal of the eigenbasis (18.5 of 22.5 mHa in the worst case).
- **The offsets W do most of the work once.** They bring the one-body norm from 88.33 to about 2.03, with lambda_h1 near 12.8. Re-solving W at fixed rows then cuts e1 only from 22.48 to 21.82 mHa.
- **Softened offsets fix e1 almost for free.** Choose W to minimize sum|e| − sum e + ½|W|² + κ‖h1'‖² instead of the SOS energy alone (e are the eigenvalues of h1'). A smaller one-body matrix rounds better. The hard case, (15,127,28) with the default tree:

| κ | ‖h1'‖ | lambda_eff | e1 (mHa) |
|---|---|---|---|
| 0 | 2.018 | 47.362 | 21.2–22.5 |
| 0.03 | 1.979 | 47.381 | 17.05 |
| 0.1 | 1.897 | 47.515 | 15.67 |
| 0.3 | 1.715 | 48.308 | not run |

**At 6 bits e1 fails whatever the offsets.** On the same one-body matrix the starter tree gives 36.1 mHa at κ = 0, 34.3 at κ = 0.1 and 34.7 at κ = 0.3. The default tree gives 42.7 and 41.1 at κ = 0.1 and 0.3. So the one-body rows alone close brot 6, at least for this solver.

## 8. The script

`train_femoco_sub190m.py` needs only the official FCIDUMP and shift file. Stages: cold fit by damped Gauss-Newton, re-encoding on the default tree, shaping with the forecast rounding error, locking in passes, and the finish (weights under a rising lambda_h2 price, softened offsets, energy gap, one-body rows, canonical signs, official check).

| Check | Result |
|---|---|
| Dry run, (9,127,45), 5 steps per stage, raw FCIDUMP to table | e2 10,877 → 3,762 → 474 → 347 mHa; largest difference to `dfthc_math.py` 1.3e-15; 218 s; 1.41 GiB resident |
| Gradients against finite differences (float64) | relative 3e-9 to 1.5e-6 |
| Curvature and diagonal against the NumPy/C++ code | relative 1.7e-6 or better |
| Rows against the official decoder | 1.1e-16 |
| Sign gauge on random 6, 7 and 8-bit words, quarter turns and two real tables | rows equal to 9e-16, top two bits always equal |
| CUDA placement on fake tensors | no mixed-device operation in any GPU stage |
| Finish of a real table, (11,127,37), through the script | all chemistry gates pass; largest difference to `dfthc_math.py` 7.2e-13 (run before a three-line change in how the finish picks among one-body draws) |
| The commands of section 2, tried on the CPU | the `runs\g11` state resumes, frees its angles and locks again; both `--start` files load, re-encode and improve |
| Real GPU run | **not done** |

The dry run is a correctness check. Five steps from random rows do not give a useful table.

GPU time is an estimate: 2 to 5 ms per product and 100,000 to 400,000 products per shape, so roughly 5 to 30 minutes, plus one to four CPU minutes for the one-body rows. Shaping was tested only by forecast (3% smaller rounding part); it has not been locked and compared.

## 9. What did not help

- Rounding well-aligned angles first: 23.91 against 24.03 mHa at best, 24.70 at worst.
- Discrete flips and multi-level coarse grids on the #43 table: stalled at 26 mHa.
- Pulling all angles to the grid at once (homotopy): 29.4 to 34.7 mHa, against 25.0 to 25.5 for chunks.
- Exact-Hessian Newton steps instead of Gauss-Newton: 17.879 → 17.852 mHa for 729 extra products.
- 400 conjugate-gradient iterations per step instead of 60.
- One-body rows: other locking orders (25 to 32 mHa against 22.5), a pull toward the eigenvectors (21.9), unlock-and-relock of random subsets (22.47), paired word moves (0.04).
- Starting a 26-group fit from a split 13-group fit.

## 10. Files and limits

- `RESULTS.json`: the measurements behind this report, with the raw rows. `src\build_results.py` rebuilds it.
- `src\`: sweep and Pareto (`sweep.py`, `cliffs.py`, `pareto.py`, `pareto_wide.py`, `rate_floor.py`), comparison (`compare.py`, `relax.py`, `offsets_by_stiffness.py`, `weight_signs.py`, `mixed_rank.py`, `regauge.py`), trees (`trees.py`, `tree_floor.py`, `tree_search.cc`, `default_tree.py`, `tree_candidates.py`, `tree_joint.py`), locking (`progressive.py`, `relock.py`), one-body (`onebody_*.py`), tests (`test_*.py`).
- `guarded.npz` is derived from public work. I used it for comparison only. No row, weight or tree of it enters the script or the default tree.
- The rounding law rests on three shapes at one effort level, and the loader efficiencies on a handful of circuits. Treat model scores as good to about 10%.
- I read sibling folders but changed nothing outside this one. No GPU use, no uploads.
