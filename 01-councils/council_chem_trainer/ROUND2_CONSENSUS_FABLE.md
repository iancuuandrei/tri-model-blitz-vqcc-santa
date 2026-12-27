# Round 2 — Fable 5.2 chair: equal-start showdown, the three clashes, and one RTX 5050 specification

2026-12-26. I read `ROUND1_ASTRA.md` and `ROUND1_NEON.md` in full and the Opus #3 dossier (`chem_opus56_femoco_physics_basin/DOSSIER_FEMOCO_PHYSICS_SUB190M.md`).

Everything measured here is on the 24-orbital reduced FeMoCo model, two-way tied frame `S2(6,40,15)` (120 distinct rows, 2,760 angles) unless stated, 7 bits. Real 76-orbital numbers are quoted from the Opus #3 dossier and the wave-12 logs; I did not re-run them. CPU only, no GPU, no WSL, no KMB, no uploads, no process terminated. Largest observed working set of a Round 2 process: 88 MB.

**How the showdown was run.** Neon's and Astra's quantisers are their own code, imported read-only from `scripts_neon/02`, `06` and `scripts_astra/engine.py`, `discrete.py`; where their loops had fixed iteration counts I replaced the count by an equal share of the CPU budget and changed nothing else. Every arm starts from the same checkpoint, uses the same Givens tree (Astra's pooled Huffman tree built on that checkpoint), runs single-threaded for 150 s of process CPU time, and is scored the same way: exact `e₂` of the integer table after an exact weight re-solve. Scripts: `scripts_fable/r2_*.py`; results: `scripts_fable/results/r2_*.json`.

Checkpoints: `S2_f0`, block-Kronecker L-BFGS with the noise-aware term (κ = 0.003), 300 s, **22.005 mHa**; a warm restart from it makes zero accepted steps. `S2_f1`, second seed, 24.407 mHa.

Labels: **[M]** measured here, **[P]** derived here, **[Q]** quoted from another report, **[C]** extrapolation.

## 0. Verdicts

1. **Clash 1.** On a converged basin at equal CPU time, the four good quantisers land within 5 % of each other: 37.3–39.1 mHa. Neon's M5 lands at 41.4 mHa and equals his own stiff-first control (41.5). Its advantage over his `sin²` port is 4–6 %, not 25–36 %. Astra's pair polish changes a finished table by 0.001–0.04 mHa. **[M]**
2. **What moves the result more than the rounding rule:** the number of locking rounds (10 waves 42.8 → 160 rounds 37.6, same solver and rounding) and the tree (Astra Huffman 38.1, Neon hub 36.3, balanced 35.6–36.4). **[M]**
3. **Clash 2.** The converged in-the-loop curve is +1.4 % error at 10 % fixed bits, +7.5 % at 17 %, +22 % at 25 %, +35 % at 30 %. Neon's "30 % free bits beats 0 %" compared a strided M5 table against a weak `sin²` baseline; against his own M5 at 0 % his table shows +20 % at 29.5 %. The two reports agree once the baseline is the same. **[M]**
4. **Clash 3, λ_eff.** Astra's bound and my complete-positivity condition are one inequality. The quantity to control is `Σ(−G_ij)₊`. Pricing it removes 93 % of it for +3.4 % continuous error and about +2 % after quantisation; forcing `W ≥ 0` costs +10.5 %. Tied frames carry 24 times more of it than a private frame with the same rows, so for them the price is not optional. **[M]**
5. **Clash 3, shapes.** At equal row count a tied frame quantises as well as a private one (27–29 mHa both) and fits better. My Round 1 warning about `q/e_c` growing with tying was a row-count effect. The row-count effect itself stands and is confirmed at 76 orbitals: a 948-row table needs a quantiser at public-table quality and a continuous error of at most 12–13 mHa; at the best cold quality so far it needs 10 mHa or cannot pass. **[M lab, Q real, C combined]**
6. **I was wrong in Round 1 on two points.** The tree matters more than the 5–8 % I allowed (3.5–6 % of total error here, 11–21 % of the rounding part at 76 orbitals **[Q]**). Coupled rounding is not worthless: Neon's LLL-Babai rounding inside a 160-round locker gains 1–2 %.

## 1. Clash 1 — equal start, equal CPU time

### 1.1 Results [M]

`e₂` in mHa of the final integer table; in brackets the quantisation component `q = √(e₂² − e_c²)`.

| arm | whose code | `S2_f0` (e_c 22.005) | `S2_f1` (e_c 24.407) |
|---|---|---:|---:|
| (d) SHL-160, then Astra's compensated pair polish | Fable + Astra | 37.32 (30.1) | 38.62 (29.9) |
| SHL-160 with Neon's LLL-Babai rounding of each block | Fable + Neon | 37.47 (30.3)¹ | 38.34 (29.6) |
| two locking passes of 80 rounds | Fable (Opus #3's scheme) | 37.31 (30.1) | 38.54 (29.8) |
| **(a) SHL-160, nearest rounding** | Fable | **38.08 (31.1)¹** | **38.78 (30.1)** |
| stiff-first lock + compensated pairs | Astra | 38.23 (31.3) | 39.97 (31.6) |
| `sin²` QAT, 83 stages, preconditioned solver | Fable | 38.27 (31.3) | 40.94 (32.9) |
| SHL-80 | Fable | 38.40 (31.5) | – |
| periodic QAT + single moves | Astra | 38.63 (31.8) | 40.36 (32.1) |
| **(c) periodic QAT + compensated pairs** | Astra | **39.15 (32.4)** | **40.46 (32.3)** |
| M5 schedule and rounding, Fable's solver, then pair polish | Neon + Fable + Astra | 40.96 (34.5) | – |
| **(b) M5, 10 waves, LLL-Babai** | Neon | **41.45 (35.1)** | **42.58 (34.9)** |
| M4a, stiff-first control, nearest rounding | Neon | 41.48 (35.2) | 43.70 (36.2) |
| M5 schedule and rounding with Fable's solver | Neon + Fable | 42.79 (36.7) | – |
| M1, port of the wave-12 `sin²` path | Neon | 43.33 (37.3) | 45.17 (38.0) |

¹ mean of three budgets (140, 150, 160 s): SHL 38.03 / 37.92 / 38.29, SHL + Babai 37.08 / 37.59 / 37.74. That spread, ±0.2–0.35 mHa, is the run-to-run noise of this protocol. Differences below about 0.6 mHa between single runs are not resolved.

### 1.2 What the table says

- **(a) against (b).** SHL-160 is 8.1 % and 8.9 % below M5. The gap is not the rounding rule: M5 and M4a use the same solver and waves and differ only in the rounding, and they tie on the converged basin (41.45 against 41.48) and differ by 2.6 % on the second.
- **Neon's 25–36 %.** Against his own `sin²` port at equal CPU, M5 gains 4.4 % and 5.7 % in `e₂` (5.9 % and 8.2 % in `q`). Three measured reasons for the shrinkage:
  1. his pre-basins were not converged (34.79 mHa for this frame against 22.0). The M5 rounding target is `θ − H⁻¹g` clipped to ±2.5 steps, with `g` the residual gradient; on an unconverged basin that is continuous progress booked as quantisation gain. On the converged basin the M5 − M4a gap is 0.03 mHa;
  2. his `sin²` port had 35 un-preconditioned L-BFGS-B iterations per stage. Run as written on `S2_f0` it gives 61.5 mHa in 14.7 CPU-s; given 150 s it gives 43.3; a preconditioned `sin²` path gives 38.3;
  3. ten waves are too coarse. The same rounding and solver with 160 geometric rounds gives 37.5 instead of 42.8.
- **(c).** Astra's engine is a close second: his stiff-first arm is 0.4 % and 3.1 % above SHL-160, his periodic arm 2.8 % and 4.3 %. In his own engine "pairs" against "single" is 39.15 against 38.63 and 40.46 against 40.36: no gain.
- **(d).** After SHL the pair polish accepted 14 and 27 row edits and lowered `e₂` by 0.001 mHa each time; after M5 it gained 0.04 mHa. The first row of the table is SHL with 85 % of the budget and sits inside the noise of SHL with 100 %. A finished table is a local optimum for compensated one- and two-row moves. I tested the polish in `discrete.py`; the arrowhead eigen-update Astra describes for finalists is not in that file and was not tested.
- **Coupled rounding is worth keeping.** Neon's LLL-Babai block rounding inside the 160-round locker is better in all four paired runs, by 0.9–2.5 % (mean 1.5 %).
- **Two passes.** The second pass (keep the 2 % stiffest words, free and re-lock the rest) changed 37.31 → 37.84, 39.24 → 38.54 and 36.49 → 36.39 on three runs. Mixed here. At 76 orbitals Opus #3 measured 20.22 → 19.62 mHa **[Q]**, and that 0.6 mHa is what made (11,127,37) pass.

### 1.3 The tree [M]

Same basin, SHL-160, 150 s:

| tree | `S2_f0` | `S2_f1` |
|---|---:|---:|
| Astra pooled Huffman | 38.08 | 38.78 |
| Neon stiffness-weighted hub | 36.33 | 38.44 |
| balanced (log depth), used in my Round 1 | 35.63 (36.40 at 300 s, 36.39 two-pass) | 37.41 |

The spread between three reasonable trees, 3.5–6.4 %, is larger than the spread between the four good quantisers. Opus #3 measured the same at full scale: rounding part 24.5 → 19.4 mHa from the starter tree to a pooled price-law tree, and no first-order functional ranked the best trees **[Q]**. Doubling the budget on the balanced tree did not help (35.63 at 150 s, 36.40 at 300 s): the lab is budget-saturated, which the 76-orbital CPU runs are not.

### 1.4 What I take from each chair

- From Neon: LLL-Babai rounding of the stiffest blocks (1–2 %), persistent L-BFGS history, the strided-coset mechanism, the FP64-anchored FP32 residual.
- From Astra: his engine's speed, the early λ rejection test, the anchored residual, the rule that a table is promoted only on integer chemistry.
- From Opus #3: tree selection by a measured lock, the second pass, softened offsets for `e₁`.
- I withdraw: "tree search is worth at most 5–8 %".

## 2. Clash 2 — in-the-loop don't-cares

### 2.1 The converged curve [M]

`S2_f0`, 7 bits, 160-round locker on the strided coset grid `q = s·z + p`, `s = 2^k`, random fill `p`; `k` per word from the water-filling allocation (cheapest first-order bits first, the rule in Neon's `fable_waterfill_dc_bits`); lock order by stiffness × stride. "Fixed bits" is the share of the six non-gauge bits per word.

| fixed bits | in the loop, `e₂` | change vs 0 % (38.08) | post-hoc on the finished table, after exact weights |
|---:|---:|---:|---:|
| 0 % | 38.08 | – | – |
| 5 % | 37.97 | −0.3 % | – |
| 10 % | 38.63 | +1.4 % | – |
| 17 % | 40.92 | +7.5 % | – |
| 25 % | 46.60 | +22.4 % | 96.7 (+154 %) |
| 25 %, Round-1 two-level allocation | 49.10 | +28.9 % | – |
| 30 % | 51.23 | +34.5 % | 123.9 (+225 %) |

My Round 1 points (+0.5 % at 5 %, +1.5 % at 8 %, +7.4 % at 17 %, +27 % at 25 %) lie on this curve. Water-filling is better than my two-level rule by 5 % at 25 %.

### 2.2 Where the discrepancy came from

Neon's table compares the strided M5 table with his **0 %-don't-care `sin²` baseline** (77.17 mHa), not with M5 at 0 % (62.21). Read against M5, his own numbers are:

| Neon Round 1, `S2`, 7 bit | `e₂` | vs his M5 at 0 % |
|---|---:|---:|
| M5, 0 % | 62.21 | – |
| strided M5, 29.5 % | 74.47 | +19.7 % |
| strided M5, 34.2 % | 83.79 | +34.7 % |

That is the same curve as mine. Run as written on my converged basin, his code gives: `sin²` 61.5, M5 at 0 % 51.1, strided 17 % 53.3 (+4.2 %), strided 30 % 66.6 (+30.2 %). At 30 % the strided table no longer beats even his own `sin²` baseline, and it is 74 % above a converged 0 % table (38.3).

**[P]** In the Babai model, fixing `k_i` low bits of word `i` before the rest re-optimises costs `d_i (4^{k_i} − 1) Δ²/24`, with `d_i` the conditional pivot at the moment the word is locked. Post-hoc the same word costs its full marginal stiffness and nothing compensates: 96.7 against 46.6 mHa at 25 %. So Neon's mechanism is right: it cuts the added variance by a factor 11–12 here and 4–5 in his runs. It does not make the bits free.

**Budget for the compiler:** 10 % of the non-gauge bits for +1.4 %. 17 % costs +7.5 %, which a table at 19.9 mHa cannot pay. A loader plan that needs 30–40 % flexible bits is not supported by either data set.

## 3. Clash 3 — λ_eff, tree, shapes

### 3.1 One inequality, read from both ends [P]

For a group with core `G = WWᵀ` in copy basis `WO`, with column ℓ₁ norms `ℓ_c` and column sums `s_c`:

```
¼ Σ_c ℓ_c²  =  ¼ 1ᵀG1  +  ½ tax(O),        tax(O) = ½ Σ_c (ℓ_c² − s_c²)
tax(O)  ≥  Σ_ij (−G_ij)₊  +  PSD correction      (Astra, any O)
tax(O)  =  0   ⇔   G completely positive, cp-rank ≤ C      (Fable)
```

`Σ_c s_c² = Σ_c (tr X^{rc})² = ⟨I ⊗ I, M̂⟩` does not depend on the factorisation at all. It is the irreducible part of the two-body norm; the tax is everything above it. Measured: `¼⟨I⊗I, M⟩ = 28.0289` for the exact lab tensor, and `¼ 1ᵀG1 = 28.0283–28.0284` on all six basins below. The entrywise bound is attained exactly when `G` is signature-similar to a completely positive matrix; Astra's PSD correction measures the failure of that.

### 3.2 What each choice costs [M]

Warm start from `S2_f0`, 200 s, lab units (Ha²-like). "Rotated" is the tax after minimising over copy rotations (`r2_rotate.py`, smoothed ℓ₁ on O(15), three starts).

| training | e_c | `Σ(−G)₊` | bound incl. PSD | tax, rotated | ¼Σℓ² after rotation | 7-bit `e₂` (SHL-160, price kept on) | `Σ(−G)₊` of the table |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed, no price | 22.005 | 12.154 | 12.396 | 16.49 | 36.27 | 35.63 | 12–80² |
| price ρ = 3·10⁻⁶ | 22.142 | 8.506 | 8.744 | 12.65 | 34.36 | 35.29 | 7.89 |
| price ρ = 3·10⁻⁵ | 22.749 | 0.901 | 1.049 | 3.38 | 29.72 | 36.47 | 1.27 |
| price ρ = 3·10⁻⁴ | 23.596 | 0.021 | 0.035 | 1.34 | 28.70 | 36.63 | 0.045 |
| `W = V∘V` (cone) | 24.322 | 0 | 0 | 0 | 28.03 | not run | – |
| private `U(3,40,30)`, 120 rows, no price | 25.678 | 0.506 | 0.522 | 0.72 | 28.39 | – | – |

² without a price, the final exact weight re-solve raised the negative mass of the finished tables from 12 to 12–80.

The price is `ρ Σ_r Σ_ij ½(√(G_ij² + ε²) − G_ij)`, gradient `ρ(sign_ε(G) − 1)W`; it is Astra's active `W`-gradient with `B = 0`.

- **Rotations alone are not enough.** They reach 1.33–1.45 times the invariant bound, and the bound of an unpriced tied core is large.
- **The price is cheap.** −30 % of the negative mass for +0.6 % `e_c`; −93 % for +3.4 % `e_c` and +2.4 % after quantisation; −99.8 % for +7.2 % and +2.8 %. The quantised differences are within twice the run-to-run noise.
- **The cone is dominated here:** +10.5 % `e_c` for the last 2.4 % of the norm. (My cone run used a diagonal metric; the Kronecker pull-back diverged. The +10.5 % is an upper estimate of its cost.)
- **Tying makes cores signed.** 8.9 % of the core mass of the tied frame is negative against 0.45 % for the private frame with the same rows: a tax of 16.5 against 0.72. This is a cost of the quotient frames that neither Round 1 report priced.
- **The final weight solve must carry the price.** An unpriced Eckart–Young solve undoes it.

**Answer to the clash.** Neither statement beats the other; they bound the same term from two sides. For reaching 46.92 without hurting `e₂`: price `Σ(−G)₊` from the first continuous step to the last weight solve, add Astra's PSD witness when his bound is above target, rotate copies at the end, and keep `W ≥ 0` as a fallback only. At full scale #48 needs its core bound cut by 17–21 % (0.887 → 0.739 for the release, 1.063 → 0.845 before the compiler) **[Q, from Astra's table]**; the lab price for a 30 % cut is +0.6 % `e_c`. A tied frame will need the stronger setting. The other part of the excess, `2 tr h₁'₊` and the offsets (Astra's η = 2.15–2.46), cannot be tested on this lab, which has no one-body data.

### 3.3 Shapes: rows, not tying [M + Q]

**Lab, equal distinct rows (120), Round-1 settings (K = 80, balanced tree):**

| frame | κ | e_c | 7-bit `e₂` | q |
|---|---:|---:|---:|---:|
| private `U(3,40,30)` | 0.003 | 25.68 | 37.79 | 27.7 |
| two-way tied `S2(6,40,15)` | 0.003 | 22.58 | 37.11 | 29.5 |
| private `U(3,40,30)` | 0.01 | 28.61 | 39.45 | 27.2 |
| two-way tied `S2(6,40,15)` | 0.01 | 24.42 | 36.36 | 26.9 |

The quantisation component is the same (27–29 mHa); tying lowers `e_c` by 12–15 % and the total by 2–8 %. The `q/e_c` trend 1.02 → 1.10 → 1.22 in my Round 1 compared 240, 120 and 80 rows. It was the row count.

**76 orbitals, 7 bits, private tables [Q, Opus #3 dossier and wave 12]:**

| table | rows N | e_c | rounding part q | `e₂` | q·√N |
|---|---:|---:|---:|---:|---:|
| public (9,127,45) | 1,143 | 14.72 | 13.54 | 20.00 | 458 |
| Opus #3 (15,127,28) | 1,905 | 9.90 | 12.73 | 16.13 | 556 |
| Opus #3 (11,127,37), two passes | 1,397 | 13.16 | 14.56 | 19.62 → 19.92 after finish | 544 |
| #48 (13,127,33) | 1,651 | 10.48 | 15.30 | 18.55 | 622 |
| #43 (9,127,48) | 1,143 | 13.13 | 20.3 | 24.3 | 686 |

Opus #3's two own points give `q ∝ N^−0.43`; his fit across the public family gives `N^−0.85`.

**[C] A 948-row table.** Scaling the public point: `q` = 14.7 (exponent 0.43) to 15.9 (0.85). Scaling Opus #3's two-pass point: 17.2 to 20.2. With the lab result that tying does not change `q` at fixed rows, the tied 948-row frames need

| quantiser quality | q at 948 rows | continuous error needed for 19.9 |
|---|---:|---:|
| public table | 14.7–15.9 | ≤ 13.4–12.0 |
| best cold locker so far (Opus #3, CPU) | 17.2–20.2 | ≤ 10.0, or none |

No tied 76-orbital frame has been trained, so its `e_c` is unknown. Scaling the Council #2 capacity law by my lab recovery fractions (25 % two-way, 45 % three-way) puts 14×127×30 near 16 mHa and 26×127×16 near 12 mHa; both are extrapolations from a 24-orbital model.

**Reconciliation.**
- (11,127,37) private passes because it has 1,397 rows: `e_c` 13.16, `q` 14.56, margin 0.02 mHa **[Q]**. (10,127,41) needs `q ≤ 14.35` and is open; (9,127,45) needs public quality.
- 26×127×16 at 902/3452 is the only quotient layout with a chance: most pair coverage, hence the lowest expected `e_c`; same `q` as the others at 948 rows; the largest wrong-sign tax. It goes first, as Astra votes.
- 14×127×30 at 1920 and 13×127×32 at 1856 are controls. I expect them to fail the continuous gate.
- The private shapes are the fallback that is known to pass chemistry. They do not reach 195M with any loader built so far (Opus #3: no route below 200M **[Q]**).

## 4. Unified RTX 5050 engine and run order

One process, one candidate on the device, allocator cap 4.5 GiB (layout 0.9–1.7 GiB by Neon's and Astra's ledgers). Measured wave-12 rate: 7.2 ms per FP32 step at R·C = 429 **[Q]**.

### 4.1 Engine

| part | specification | source |
|---|---|---|
| precision | FP32 trials on an FP64 residual anchor `E₀ = Y₀ᵀY₀ − M`, refreshed every 40–64 accepted steps and after every weight solve; TF32 off; FP64 for anchors, scoring, eigensolves, LLL, final acceptance | Neon, Astra |
| objective | `‖M + (ν/2)d*d*ᵀ − M̂‖² + κ(Δ²/12)T(U,W) + ρ Σ(−G_ij)₊`; κ set so that the noise term equals `‖M − M̂‖²` at convergence (lab: κ = 0.003 at Δ = π/32); ρ set so that the price starts at 0.75 `‖M − M̂‖²` for tied frames and 0.07 for private ones (lab: 3·10⁻⁵ and 3·10⁻⁶) | Fable; ν from the gap dual |
| optimiser | L-BFGS, 15–20 pairs kept across refreshes; H₀ = block preconditioner: row kernel `(AAᵀ)∘(UUᵀ)` for the directions, `K_rr⁻¹ ⊗ (Y_rY_rᵀ)⁻¹` for the weights; tied from step 0 | wave 12, Fable, Astra; history rule Neon |
| initialisation | three starts per layout: random, Neon's graph-aligned Polar-Quartimax, Astra's pooled rays; keep the best priced objective | untested under the preconditioner |
| tree | build four trees on the basin (Opus pooled price-law, Neon hub, Astra Huffman, balanced); lock each for 2 min with 80 rounds; keep the best measured `e₂` whose one-body `e₁` also passes | Opus #3, this report |
| quantiser | 160 geometric rounds from 0.3 % of the words; stiffness `‖a_d‖·|m|` recomputed each round; LLL-Babai on blocks of 32–64 for the stiffest 36 %, nearest after; 200 preconditioned steps per round on all free angles and W; all prices and ν stay on | Fable; rounding Neon |
| second pass | keep the 2 % stiffest words, free and re-lock the rest; keep the better table; up to two times | Opus #3 |
| don't-cares | only as coset strides inside the locker, water-filling allocation, at most 10 % of the non-gauge bits | Neon's mechanism, this curve |
| weights | never an unpriced Eckart–Young solve after the price is on; final weights from the priced solver, then copy rotations | this report |
| λ, gap, e₁ | offsets from the spectral dual on `E_gap = g₀`; Astra's bound evaluated every 256 steps, its witness gradient switched on above 46.92; softened offsets `κ₁‖h₁'‖²` for the one-body rows; one-body words locked stiff-first with offset co-adaptation; constrained finish | Astra, Opus #3, Fable |
| polish | none. Pair search and LNS are worth less than the run-to-run noise | this report |

### 4.2 Run order and gates

| step | run | time | gate |
|---|---|---:|---|
| R0 | engine parity: private (11,127,37) from the raw FCIDUMP, full pipeline | 10 min | `e₂ ≤ 19.92`, `e₁ ≤ 19.9`; otherwise fix the engine before anything else |
| R1 | continuous screens, prices on: 26×127×16 at 902/3452, then 14×127×30 at 1920 and 13×127×32 at 1856; three starts each, 20,000 steps | 3 × 8 min | `e_c ≤ 12.0`; record `Σ(−G)₊`, Astra's λ bound |
| R2 | tree selection on the best surviving basin | 8 min | best measured lock; `e₁` feasible on that tree |
| R3 | SHL-160 with LLL-Babai, then up to two second passes | 4 min per pass | hard-grid `e₂ ≤ 19.90` on the unmodified tensor in FP64 |
| R4 | priced weights, rotations, offsets, one-body words, constrained finish | 5 min | `e₁, e₂ ≤ 19.90`, `E_gap ≥ 3.91491`, `λ_eff ≤ 46.92` |
| R5 | compiler, with at most 10 % strided bits fed back into R3 | – | measured CCX; `e₂` re-checked |
| F | if R1 or R3 fails for every quotient layout: private (10,127,41), then (11,127,37) with more passes | 10 min each | same chemistry gates; the score then rests on the loader |

Stop rules: a layout is dropped at R1 if no start is below 12.0 mHa after 20,000 steps; a table is dropped at R3 if two second passes leave it above 19.90; nothing is promoted on a continuous number.

## 5. What is still open

- No tied frame has been trained at 76 orbitals. R1 decides the quotient programme.
- The 948-row requirement in 3.3 combines a lab finding with two real-scale laws whose exponents differ by a factor two.
- The lab is budget-saturated and 76-orbital CPU runs are not; rankings that depend on effort (second pass, more rounds) may differ on the GPU.
- All showdown arms are single runs per basin apart from the three-budget replicates; noise is ±0.2–0.35 mHa.
- I gave Neon's and Astra's code more CPU than their own protocols did (150 s against 13–20 s and 10 s). Their Round 1 tables are not wrong for their budgets.
- The initialisation question (Polar-Quartimax against random under the preconditioner) is still untested.
- λ: the offset and positive-spectrum part of the excess was not tested; the lab has no one-body block.

## 6. Reproduce

```
cd D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable
python -B r2_basin.py S2 0.003 300 0 S2_f0                 # converged flat basin          5 min
python -B r2_basin.py S2 0.003 300 1 S2_f1
bash r2_run_showdown.sh S2_f0 150 "shl160 shlbabai160 shl2p shl160+pair m5native m4native m1native m5pl qatpl astra_sin astra_sinpair astra_lockpair"
bash r2_run_showdown.sh S2_f0 150 "shldc5 shldc10 shldc17 shldc25 shldc30 shl2lvl posthoc25 posthoc30 neondc17 neondc30 neonm5fixed neonm1fixed"
bash r2_run_showdown.sh S2_f0 150 "shl160" balanced        # and: neon
python -B r2_basin.py S2 0.003 200 0 S2_n3e-5 --init S2_f0 --neg 3e-5      # also 3e-6, 3e-4, --cone --cone-diag
R2_RHO=3e-5 python -B r2_showdown.py S2_n3e-5 shl160 150 balanced
python -B r2_rotate.py S2_f0 S2_n3e-6 S2_n3e-5 S2_n3e-4 S2_coned U3_k0.003
python -B r2_basin.py U3 0.003 150 0 U3_k0.003 ; python -B t03_quant.py U3_k0.003 7 80 8 shl_stiff pl
```

`r2_showdown.py` sets nothing in `scripts_neon/` or `scripts_astra/`; it imports their modules with bytecode writing off. Run it with `OMP_NUM_THREADS=1`.
