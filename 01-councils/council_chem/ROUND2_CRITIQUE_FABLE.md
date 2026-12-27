# Round 2 — Fable 5.2 chair: cross-examination, bridge tests, vote

2026-12-26. CPU only, 2 BLAS threads, largest process 290 MB, no WSL, no `.kmb`, no upload. Scripts and JSON are in `council_chem/scripts_fable/`; they import the exact loaders, frame solvers and the official cost model from my Round 1 workspace. All real-tensor numbers use `M_pack` rebuilt from the SHA-checked FCIDUMP.

Labels: **[P]** proved, **[M]** measured on the real tensor, **[L]** measured in the 24-orbital sub-space laboratory (converged), **[C]** conjecture, **[X]** refuted.

## 0. Verdict

1. **A design-independent row floor exists, and at 512 rows it is decisive. [P + M]** Any table with n distinct two-body rows obeys `e2 ≥ e_out(U) = ‖M − ΠMΠ‖`, whatever the grouping, masks, ranks or weights. Minimising `e_out` directly over free vectors on the real tensor gives **35.5 mHa at 436 rows (512-row tables)** and **7.5 mHa at 945 rows (1,024-row tables)**. Both are the best values found, so they are upper estimates of the true floors; the 945-row run was still falling by 0.13 mHa per 100 iterations when stopped, and another start stalled at 11.4.
2. **My own Q9 (512 rows) is withdrawn. [M]** Its floor is 1.8 times the gate. **Q10 (1,024 rows) is demoted from proposal to one conditional screen**: with the floor at 7.5 and a 7-bit budget of 14.1, everything inside the span may cost at most 12.0 mHa; the untied 13-group fit has 9.8 there on 1,651 rows, and tying multiplied the total error by 1.3–1.9 in the laboratory.
3. **The same floor presses on every 10-bit shape on the table**, independently of my R·B² law and of any trainer. At 777 to 948 rows it takes 7.5 to 11.1 of the 14.1 mHa budget and leaves 8.7 to 12.0 mHa for everything inside the span, where the trained block models have 9.8 (1,651 rows), 13.2 (1,143 rows) and 18.5 (945 rows). The floor alone closes none of the 10-bit shapes; together with the law it closes all of them except, possibly, the tied 1,024-row screen.
4. **Neon's Polar-Quartimax is an initialiser, not a new exponent. [L]** With it the law `e2·R·B² ≈ const` holds from B/N = 1.67 down to 0.42 (constant within ±13 %). Against an unrotated eigen-factor start it is 18 % better at one shape and 46 % worse at another. Sixty-step rankings do not predict converged rankings.
5. **Initialisation does matter, and that corrects my Round 1. [L]** Eigen-factor starts beat random starts by 1.4–2.4×. My Round 1 laboratory numbers used random starts; the sharing "recovery of 30–39 %" is replaced below.
6. **Astra's (w, o) rotation is exact but small. [M]** On the #48 table it removes 3.0 % of the slack: λ_eff 47.5124 → 47.4944, 0.12M points. Reaching the public 46.862 would save 4.28M and needs sign-consistent columns, which a rotation cannot produce.
7. **Astra's (36,31,12) at six bits fails on capacity. [L + law]** The law holds below B = N in the laboratory; on the real tensor it gives 55–63 mHa.
8. **Neon's piggyback is real but its schedules are too aggressive. [M]** Matched by per-column stiffness, the optimum is 307 exact planes of 450 at +10 % distortion and 250 at +35 %. Neon's 242-plane schedule costs +97 % even with ideal matching, and +1,240 % with the row-weight matching their script uses.
9. **Scores. [exact cost model]** With Neon's calibrated loader the supported architecture is unshared (9,127,45) with stiffness-matched piggyback: 233M at +10 % distortion. The +35 % point, 221M, would need 12.4 mHa continuous, which this shape does not have. Below 200M needs a loader at the counting bound (197M). **No verified combination reaches 175M.**

## 1. Corrections to my Round 1

| Round 1 statement | Status now |
|---|---|
| reduced-model sharing "recovers 30–39 % of the gap" | random starts; superseded by section 4.4 |
| Q9, 512 rows, "capacity not demonstrated" | refuted by the row floor, 35.5 mHa |
| Q10 stage A "222–228M if e2 ≤ 15" | still the right gate; the floor takes 7.5 of the budget and the laboratory prices tying at ×1.3–1.9, so a pass is possible but not likely |
| capacity law is "not a trainer failure" | the law is the frontier of structured-start pipelines; the laboratory shows a random start is 1.4–2.4× worse, and the ordering of two structured starts flips with shape. One GPU A/B/C settles how much the real frontier can move |
| per-word don't-cares worth 31–37 % of the bits | confirmed through Neon's mechanism: 298–307 exact planes of 450 at +10 % |

## 2. Cross-examination of Neon

**2.1 Polar-Quartimax. [L]** I implemented the polar iteration on the sub-space factors: avg r99 14.1 → 6.1, sv-IPR 11.7 → 4.8, `LLᵀ` unchanged to 7·10⁻¹⁵. Then the same L-BFGS to convergence (8,000 iterations) from three starts:

| shape | random (best of 2) | unrotated eigen-factors | Polar-Quartimax | after 60 steps: unrotated / PQ |
|---|---:|---:|---:|---:|
| (3,40,30) | 44.87 | **31.34** | 45.71 | 199 / 802 |
| (6,40,15) | 30.99 | 15.93 | **13.06** | 184 / 259 |
| (8,30,12) | 31.59 | – | 14.43 | – |
| (12,20,8) | 39.24 | – | 20.48 | – |
| (24,10,4) | 63.66 | – | 41.32 | – |

(mHa.) At 60 steps the unrotated start leads in both shapes; converged, the order flips in one of them. Sixty Adam steps at 700–1,300 mHa measure the start, not the capacity.

With the best start of each shape, `e2·R·B²/10³` is 150, 125, 104, 98, 99. The four shapes with C/B ≤ 0.4 agree within ±13 %; (3,40,30), with C/B = 0.75, is the outlier. At fixed R·B = 240 rows the error is 13.1, 14.4, 20.5, 41.3 mHa for B = 40, 30, 20, 10. **Localisation does not bend the law; it is the start that makes the law visible at small B.**

**2.2 BP-A..D on the real tensor.** Three separate pressures: the row floor, the law, and the rank knee.

| blueprint | rows | row floor | law (screen / best) | R·C |
|---|---:|---:|---:|---:|
| BP-A (8,127,46) | 1,016 | ≈ 6.5 | 16.8 / 14.7 | 368 |
| BP-B (7,111,52) | 777 | ≈ 11.1 | 25.2 / 22.0 | 364 |
| BP-B2 (9,95,40) | 855 | ≈ 9.2 | 26.7 / 23.4 | 360 |
| BP-C (8,111,45), 6 bits | 888 | ≈ 8.5 | 22.0 / 19.3 | 360 |
| BP-D (12,79,30) | 948 | 7.5 | 29.0 / 25.4 | 360 |

Row floors are interpolated between my two measured points (35.5 at 436 rows, 7.5 at 945, exponent 2.0); they bound the error of an ordinary THC with a free n×n core, so the block-diagonal model sits above them. The floors do not close these shapes by themselves; the law does, and the floors show how little of the budget is left for the block structure (8.7 mHa at 777 rows, where the trained 945-row model needs 18.5). R·C = 360 is below the rank knee: (9,127,40) measures 17.79 against 15.21 at R·C = 405, and removing four copies from trained frames multiplies the error by 1.3–2.2.

**2.3 Piggyback against the stiffness ledger. [M]** A plane that is exact on D rows and arbitrary elsewhere turns each unmatched word into a (7−p)-bit word. With `h = a²·4‖Z_b‖²`:

- the D stiffest words of a column hold 95.5 % (D = 141), 96.3 % (160), 97.0 % (186) of its stiffness in the public basin and 92.0 %, 92.9 %, 93.9 % in the cold 13-group basin; the stiff root columns are far less concentrated than the average;
- calibration: all 75 LSB planes plus 35 second planes locked on the 13-group fit predicts 38.2 mHa; wave 12 measured 36.42;

| schedule (public basin, D = 160) | exact planes | ε, stiffness-matched | ε, row-weight-matched | e_q (mHa) | needs e_c ≤ |
|---|---:|---:|---:|---:|---:|
| one plane on every column | 375 | 0.35 | 1.14 | 15.7 | 12.3 |
| Neon BP-A | 265 | 0.75 | 7.48 | 17.9 | 8.8 |
| Neon BP-B/B2/D | 242 | 0.97 | 12.44 | 19.0 | 6.1 |
| optimal for ε = 0.10 (D = 172) | 307 | 0.10 | – | 14.2 | 14.1 |
| optimal for ε = 0.35 (D = 172) | 250 | 0.34 | – | 15.6 | 12.4 |

Two changes make the mechanism viable: match rows per column by word stiffness, not by `‖w‖²`; and let the optimiser choose planes column by column (root columns keep all six, deep columns give up three or four). The 242-plane point is then reached near ε = 0.4, not for free.

**2.4 Smaller points.** The Huffman tree gain (−4.7 %) agrees with my bound (entropy 5.93–5.96 against action 6.26–6.43). I agree with the four falsifications in Neon's section 0. `brot = 6` stays closed: BP-C fails on rows, on the law and on the bit width at once.

## 3. Cross-examination of Astra, and answers to section 7

**3.1 λ_eff. [M]** I agree with the bound. I tested the rotation on real tables by cyclic Jacobi sweeps with a global 1-D search per column pair; `wwᵀ` and `‖o‖²` are unchanged to machine precision.

| table | slack ½Σ[(ℓ+\|z\|)² − o²] before → after | removed | λ_eff before → after | points |
|---|---:|---:|---:|---:|
| #48 certified (13,127,32) | 14.433 → 13.995 Ha | 3.0 % | 47.5124 → 47.4944 | −118,508 |
| #48 strict | 14.650 → 14.209 | 3.0 % | 47.5220 → 47.5039 | −130,223 |
| 12-group tight12norm | 36.309 → 34.600 | 4.7 % | – | – |
| public comparator | 0.0001 | – | 46.8621 | 0 |

The public slack vanishes because every column is single-signed with `z·s ≤ 0`. That is a training constraint. Moving #48 from 47.5124 to 46.8621 is worth 4,275,956 points; to the universal floor 4,775,126. On a 209M quotient table the same change is worth 2.9M. I did not attempt the positive-spectrum witness: the public table leaves 2Σh₊ = 1.816 Ha, 0.39M points.

**3.2 "Can the 36/31/12 shared spans represent the dominant modes at all?"** No. In the laboratory the law holds to B/N = 0.42 with the product constant to ±13 % [L]. On the real tensor R·B² = 34,596 gives 55–63 mHa; (15,63,28) with 1.72× as many pair terms measures 35.3 at a verified local optimum. Six bits then double the quantisation part. The row floor does not exclude it (1,116 rows), so the 15-minute screen is still the clean falsifier.

**3.3 `e_out`. [M + L]** Astra's split hides the largest term. With the exact PSD block-core optimum `e_psd`:

`e2² = e_out² + (e_psd² − e_out²) + (e2² − e_psd²)` = outside the span + inside the span but across groups + weights and rank.

| table | e2 | outside span `e_out` | across groups `e_block` | weights + rank | shares (%) |
|---|---:|---:|---:|---:|---|
| public comparator, 7-bit words | 20.000 | 12.381 | 12.737 | 9.192 | 38 / 41 / 21 |
| #48 certified 7-bit words | 19.937 | 10.280 | 13.454 | 10.527 | 27 / 45 / 28 |
| cold (9,127,45), continuous | 15.211 | 7.593 | 10.855 | 7.476 | 25 / 51 / 24 |
| #48 cold (13,127,33), continuous | 10.480 | 3.661 | 7.677 | 6.122 | 12 / 54 / 34 |
| cold (9,105,45), continuous | 22.254 | 12.388 | 16.284 | 8.752 | 31 / 54 / 15 |

(mHa, `a2_three_way.py`. My `e_out` equals Astra's to four digits on the three tables we both measured. With the rank held at C, exact weights move the public table only from 20.000 to 19.585 and #48 from 19.937 to 19.534.)

Only the third term is reachable by weights. The projector gradient acts on the first.

Ablation in the laboratory, (3,40,30), same start, same 8,000 iterations:

| objective | e2 | e_out | e2 after frame noise + exact weight refit |
|---|---:|---:|---:|
| e2² | 45.71 | 32.31 | 618.7 |
| e2² + e_out² | 48.83 | 27.45 | 567.3 |
| e2² + e_out², last quarter e2² only | 47.34 | 31.08 | 550.8 |

The term lowers `e_out` by 15 %, raises `e2` by 4–7 % and improves robustness to frame noise by 8–11 %. It is a mild regulariser. Astra's 53.75 % is the out-of-span share of the gap between two quantised tables; in every table I split, the across-group term is at least as large. My recommendation is the exact reduced objective: solve the rank-C block core exactly at each checkpoint (`fx_frame.Frames.bcd`) and differentiate at those weights. It contains `e_out` and the block term.

**3.4 "Can a clean 9/45 trajectory keep e_out < 12.5 and e_in < 15.5 after seven-bit locking?"** The pair is the public endpoint itself (12.38, 15.71). The cold (9,127,45) screen starts from (7.59, 13.18), so locking may add 96 mHa² outside the span and 73 inside. For a 1,024-row quotient table the continuous `e_out` starts at 7.5 or more, so locking may add at most 100 mHa² outside the span; the public endpoint added 96.

**3.5 The J = 8 compiler.** Priced with Astra's own counting obstruction, `P ≥ 31(H_b−1)r/(2(31+H_b−1)+48)`, λ = 47.0:

| table | exact planes | ΣP | c | score |
|---|---:|---:|---:|---:|
| (9,127,45), 1,219 rows | 450 | 2,850 | 3,363 | 263.2M |
| same | 307 (ε = 0.10) | 1,945 | 2,458 | 227.0M |
| same | 250 (ε = 0.35) | 1,584 | 2,097 | 212.6M |
| same | 95 | 602 | 1,115 | 173.2M |

The 60-product budget for 175M is 95 exact planes, 1.3 exact bits per angle. The ledger needs 307 planes at ε = 0.10 and still 198 at ε = 1.0. The budget is 1.4 to 2.8 exact bits per angle short.

## 4. Bridge #1: optimal quotients, and why they do not rescue the row count

**4.1 The design space. [P]**
- Every 0-Toffoli quotient is a partition into cosets `a ⊕ K`. An affine map `La + c` gives the same partition; `c` only relabels ids.
- Row permutations inside a group and of the 76 one-body rows do not change which addresses collide. They decide which vectors are tied (section 4.4 uses that as an assignment problem).
- A non-zero mask with the top address bit clear sends every one-body address to a valid address. A subspace of dimension d contains at least 2^(d−1) − 1 such masks, so **forced one-body collisions ≥ 76·(2^(d−1) − 1)**: 0, 76, 228, 532 for d = 1..4. Zero waste is impossible beyond one mask. The forced slots carry h1′ eigenvectors, add no row, and are counted as wasted below.
- No mask below 128 is admissible (two one-body rows would have to coincide). All 38 reported designs pass this check.

**4.2 Search. [P combinatorics]** Exhaustive for one mask, sampling plus single-bit hill climbing for two to four.

| nominal | masks | rows | distinct pair terms (× public) | forced (bound) | T_heur | Q (J=5) |
|---|---|---:|---:|---:|---:|---:|
| (13,127,31) | 1856 | 1,024 | 170,876 (1.18) | 0 (0) | 6,403 | 405 |
| (15,127,27) | 1928 | 1,024 | 179,392 (1.24) | 61 (0) | 6,422 | 405 |
| (23,127,18) | 3798, 3144 | 1,024 | 220,774 (1.52) | 76 (76) | 6,500 | 406 |
| (31,127,13) | 3810, 2130 | 1,024 | 263,158 (1.81) | 228 (76) | 6,403 | 406 |
| (47,127,9) | 3 masks | 1,024 | 336,216 (2.32) | 380 (228) | 6,580 | 407 |
| (27,111,15) | 2720, 1438 | 1,024 | 200,274 (1.38) | 152 (76) | 5,985 | 406 |
| (31,95,13) | 2 masks | 1,024 | 168,380 (1.16) | 101 (76) | 5,533 | 406 |
| (31,127,13) | 3 masks | 512 | 146,088 (1.01) | 532 (228) | 6,403 | 406 |
| (55,111,8) | 4 masks | 512 | 145,440 (1.00) | 836 (532) | 6,270 | 409 |

Combinatorially the answer to the brief is yes: 1,024 rows can carry 1.2–2.3 times the public pair terms and 512 rows can carry the public count. Physically the pair count is not what limits the error.

**4.3 The row floor. [P + M]** `M̂ = PᵀZP` with `Z = Σ_ρ E_ρᵀG_ρE_ρ` symmetric, so `‖M − M̂‖ ≥ min_Z ‖M − PᵀZP‖ = e_out(U)`. `b1_thc_floor.py` minimises `e_out²` over n free unit vectors with the exact gradient `−4G⁻¹ZMΠM(I−Π)` (checked to 2·10⁻⁸).

| n (rows incl. one-body) | start | best `e_out` found | iterations |
|---|---|---:|---:|
| 436 (512) | pivoted subset of the 13-group fit | 37.38 mHa | 2,000 |
| 436 (512) | rank-one terms of the eigen-matrices | 163.3 (stalled) | 800 |
| 436 (512) | pivoted subset of the public table | **35.54** | 700 |
| 436 (512) | pivoted subset of the optimised 945-row set | 44.69 (still falling) | 600 |
| 948 (1,024) | pivoted subset of the 13-group fit | 11.43 | 1,100 |
| 945 (1,021) | the trained (9,105,45) frames, 12.39 before optimisation | **7.48** | 900 |
| 1,143 | cold (9,127,45) frames, not optimised | 7.59 | – |
| 1,651 | 13-group frames, not optimised | 3.66 | – |

These are upper estimates of the true minima and they depend on the start: at 945–948 rows two trained starts end at 7.5 and 11.4; at 436 rows three end at 35.5, 37.4 and 44.7, and an untrained start stalls at 163. A GPU confirmation with several starts is cheap and worth doing. Read with that caveat: **512 rows cannot reach the gate. 1,024 rows keep 12.0 mHa of the 14.1 mHa budget for everything inside the span.** Trained block models sit a factor 1.6–2.3 above the `e_out` of their own frames.

**4.4 Sharing in the laboratory with strong starts. [L]** Miniature of (13,127,32) + 1856: `a = 24 + 31ρ + b`, mask 224, 104 distinct rows of 186, no collision, no duplicate. Tied start by optimal-transport pairing of the converged unshared optimum (most parallel vectors first, under the quotas the mask prescribes).

| model | distinct rows | e2 (mHa) |
|---|---:|---:|
| (6,31,15) unshared, nominal | 186 | 20.52 |
| (6,31,15) + mask | 104 | **38.73** |
| (2,52,45) unshared | 104 | 30.37 |
| (3,35,30) unshared | 105 | 53.76 |
| (4,26,23) unshared | 104 | 58.39 |
| (4,31,23) unshared | 124 | 35.88 |
| (3,31,30) unshared | 93 | 68.55 |

At equal rows and equal B the quotient is about 30 % better than the unshared model (38.7 against 55–57 interpolated). Against its own nominal shape it is 1.89× worse. A wider unshared group with the same rows beats it, but pays T_heur. The laboratory is more rank-hungry than the real tensor (rank 90 on 104 rows), so the 1.89 is probably pessimistic and the 30 % optimistic. Translated: nominal (13,127,32) + 1856 lands between 13.6 and 19.8 mHa, with the row floor at 7.5.

## 5. Bridge #2: exact scores of the hybrids

Official `SpinFreeData_V1` for the nominal shape, `brot = 7`, λ = 47.0. Loader N is Neon's calibrated model `c_k = 11 + max(0, H − hb − n_inv) + (8|5) + ⌈5.47·H·r_k/75⌉` on the id register; loader C is the counting bound `t² + (2n+m)t = rows·r_k`. Planes are scheduled optimally for the distortion budget with `D = 1 + 15 + H + 80` matched rows per plane.

| table | ε | exact planes | needs e_c ≤ | J=5 N / C | J=6 N / C | J=7 N / C |
|---|---:|---:|---:|---:|---:|---:|
| (9,127,45), 1,219 rows | 0 | 450 | 14.7 | 263.6 / 216.4 | – | – |
| | 0.10 | 307 | 14.1 | **233.3 / 197.1** | – | – |
| | 0.34 | 250 | 12.4 | 221.3 / 188.1 | – | – |
| (13,127,31) + 1856, 1,024 rows | 0 | 450 | 14.7 | 239.8 / 207.5 | 238.4 / 204.2 | 236.5 / 201.0 |
| | 0.10 | 298 | 14.1 | 213.4 / 188.6 | 211.4 / 186.3 | 209.2 / 184.3 |
| | 0.35 | 240 | 12.3 | 203.3 / 180.1 | 201.0 / 178.1 | 198.7 / 176.7 |
| | 0.59 | 214 | 10.4 | 198.7 / 176.1 | 196.4 / 174.4 | 194.0 / 173.2 |
| (27,111,15) + 2 masks, 1,024 rows | 0.10 | 298 | 14.1 | 206.0 / 181.1 | 203.8 / 178.6 | 201.5 / 176.5 |
| | 0.35 | 240 | 12.3 | 195.8 / 172.5 | 193.4 / 170.4 | 190.9 / 168.9 |
| (31,127,13) + 3 masks, 512 rows (excluded: row floor 35.5) | 0.10 | 248 | 14.1 | 165.3 / 161.3 | 164.8 / 160.5 | 164.4 / 160.2 |

(Scores in millions; Q is 405, 412, 419 for J = 5, 6, 7 at (13,127,31).) On the 11-bit table I price J = 5 only: J = 6 leaves 75 workspace qubits for 76 banks, which is at the edge of Neon's full cache. J = 8 fits no 10-bit cache; on Astra's compiler the 1,024-row table costs 213.0M at ε = 0.10 and 200.0M at ε = 0.35.

Reading it against the physics:
- **Below 195M** with a Neon-class loader needs a 1,024-row table at ε ≥ 0.35–0.59, that is a continuous error of 10.4–12.3 mHa on 948 rows: 7.2–9.8 mHa inside the span, where the untied 13-group fit has 9.8 on 1,651 rows. Otherwise it needs a counting-bound loader on the unshared table: 197.1M at ε = 0.10, and 188.1M at ε = 0.34 if (9,127,45) had 12.4 mHa, which it does not.
- **Below 185M** needs a counting-bound loader and the 1,024-row table.
- **Below 175M** appears only at the counting bound with a 1,024-row table at 10–12 mHa continuous, or on 512 rows. The second is excluded by the row floor. The first needs three best cases at once: tying almost free, quantisation at 13.5 mHa on half the rows, and a loader at the counting bound.
- The supported number is **233M**: unshared (9,127,45), stiffness-matched piggyback at ε = 0.10, Neon-class loader, λ = 47.0. It is 232.6M at the public λ of 46.862 and 235.8M with #48-style weights at 47.51.

## 6. Bridge #3: Round 3 screening ladder for one RTX 5050

Each screen is 15–30 minutes and ends with the exact block weight solve, so numbers are comparable.

| # | screen | minutes | prediction | decision |
|---|---|---:|---|---|
| 0 | row floors: minimise `e_out²` over n free vectors, n = 436, 692, 948, 1143 (port of `b1_thc_floor.py`, 3 starts each) | 20 | ≤ 35.5, ≈ 14, ≤ 7.5, < 7.6 | floor(948) > 10 cancels screen 3; floor(436) > 25 closes 512 rows for good |
| 1 | start A/B/C at (9,127,45), identical trainer and steps: pivoted-Cholesky control, unrotated eigen-factors, Polar-Quartimax | 3 × 20 | control 15.2; laboratory spread between structured starts is −18 % to +46 % | a start that reaches ≤ 13.0 becomes standard; if none does, the law stands |
| 1b | (9,105,45) with the winning start, only if screen 1 gains ≥ 15 % | 20 | law 21.7; floor 7.5 | ≤ 16 reopens 10-bit unshared shapes; otherwise they are retired |
| 2 | Astra's (36,31,12), best start | 15 | 55–63 | > 20 retires it (Astra's own gate) |
| 3 | tied 1,024 rows: (13,127,32) + 1856, then (23,127,18) + {3798, 3144}; 12 min unshared, optimal-transport tie, 13 min tied | 2 × 25 | 13.6–19.8 | ≤ 15.0 proceeds to quantisation; > 17 retires quotients |
| 4 | objective ablation at (9,127,45): e2², e2² + 0.5·e_out², exact reduced objective; then nearest 7-bit rounding with exact weights | 3 × 15 | laboratory: projector term −8..11 % after noise, +4..7 % before | keep whichever is lowest after rounding |
| 5 | sign-consistent refit of the best 9/45 basin: single-signed columns, z·s ≤ 0, e2 within +0.3 mHa | 30 | slack 14 → < 1 Ha, λ ≤ 46.95 | −1.2 % of the score |
| 6 | piggyback pilot on the same basin: optimal stiffness schedule, 307 exact planes, rows matched per column | 30 | ε = 0.10, e_q × 1.05 | pass at e2 ≤ 20.0 after exact weights; then 250 planes |

Order: 0, 1, 2, 4, 5, 6, and 3 once screen 0 confirms a 948-row floor below 10. No six-bit run and no 512-row run.

## 7. Ranked vote for the Round 3 consensus

1. **Unshared (9,127,45), cold, with the best start from screen 1; sign-consistent weights; stiffness-matched piggyback; Neon-class loader at J = 5 or 6.** Every physical ingredient has been demonstrated separately (capacity 14.3–14.7, quantisation part 13.5, λ 46.86). Projected 233M at ε = 0.10; 197M with a counting-bound loader. It beats the certified 312.40M by a wide margin and is the only entry I would call a plan.
2. **Screen 0 and screen 1 before anything else.** Forty minutes of GPU decide whether any row count below 1,143 is alive and whether the frontier moves with the start.
3. **Astra's exact conditional refit and projector diagnostics inside the quantiser**, in the form of the exact reduced objective.
4. **Tied 1,024-row quotient, one conditional screen.** My own proposal; I rank it fourth because the row floor takes 7.5 of the 14.1 mHa and the laboratory prices tying at a factor 1.3–1.9.
5. **Neon BP-A (8,127,46)** only if screen 1 lowers the frontier by at least 1.3×.
6. **Retire:** Neon BP-B, B2, C, D; Astra (36,31,12) at six bits; my 512-row quotient; `brot = 6`; any 175M claim that is not accompanied by a row-floor measurement.

On the target: the measured floors and the exact cost model put the defensible range at 195–235M. I vote against writing 175M into the consensus.

## 8. Scripts (`council_chem/scripts_fable/`)

| script | what | time, RAM |
|---|---|---|
| `a1_lambda_rotation.py` | exact copy rotations on real tables, λ_eff and score change | 5 min, 50 MB |
| `a2_three_way.py` | out-of-span / block / weights split of real tables | 5 min, 260 MB |
| `b1_quotient_search.py` | coset design search with one-body accounting | 8 min, 60 MB |
| `b1_thc_floor.py n iters start` | row floor on the real tensor, five starts | 6 min (436), 20–25 min (945–948), 180–290 MB |
| `b2_piggyback_stiffness.py` | piggyback distortion from word stiffness, calibration | 2 min, 150 MB |
| `b2_scores.py` | exact hybrid scores, J = 5..10 | 1 min, 150 MB |
| `lab_core.py`, `lab_round2.py`, `lab_sharing_v2.py` | 24-orbital laboratory: starts, small B, projector objective, sharing | 40 + 16 min, 90 MB |

Results are in `scripts_fable/results/*.json`, logs in `scripts_fable/logs/`. Not done: any GPU run, any six-bit search, a certified minimum of `e_out` (the values are the best found).
