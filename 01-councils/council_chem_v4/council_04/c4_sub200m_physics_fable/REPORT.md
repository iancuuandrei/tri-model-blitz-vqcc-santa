# Chem Council 4 · Seat 2 · Fable 5.2

## Clean-sheet sub-200M physics and architecture audit (`D-CHEM-0039`)

CPU only, one core, official kernels, raw FCIDUMP. 2026-12-28.
No GPU, no WSL, no `.kmb` build, no `guarded.npz`, no upload. Every other folder was only read; #60, #100, #101 and the official files are untouched.

Tags: **CERTIFIED** = official 3/3 WSL (only #100's own numbers). **VERIFIED** = computed here with the unmodified `dfthc_math.py` / `costs_prepare.py` on the raw FCIDUMP, or taken from the verified receipt of the run that is named. **PROJECTED** = extrapolated from verified numbers; the assumption is stated next to it.

---

## Verdicts

| | Question | Verdict | Reason in one line |
|---|---|---|---|
| Q1 | Can Λ / λ_eff drop by 5–25 %? | **NO-GO** | Proof: `Λ > 281.5237` and `λ_eff > 46.78618` for every table, shape, brot and error level. #100 sits 0.34 % above. The whole lever is 0.88M; 0.13–0.30M looks reachable and no all-green witness was produced. |
| Q2 | 28/63/24 with the D-CHEM-0026 loader on all 15 batches (247 CCX) | **NO-GO** | It removes 54 % of the table bits; the largest removal that ever passed chemistry is 16.7 %. At equal CCX the m = 20 family keeps 330 of 480 bits per bank, D-CHEM-0026 keeps 201. |
| Q2 | 28/63/24 with #100-style followers | **REVISE** (a tie) | Headroom rises from 38.7 to 84 mHa² with the #98 recipe, but the shape lands at 259.8–261.2M against 259.43M certified. |
| Q3 | Any route below 243.73M | **NO-GO** on shape, normalization and known followers | Every measured or projected shape is at 252–266M. Below 243.73M needs leaders 12–19 % cheaper than #100's. That is a compiler result, not a chemistry result. |
| Q3 | Below 200M | **NO-GO** | 200M needs 2,040 CCX per pass at 11/127/37. The counting floor of an unconstrained table is 2,775. No table with the required structure has passed chemistry. |

The one cell of the map that is not closed by a measurement is **B = 95** (15/95/29: 254.7M projected, range 251.8–260.0M). It is worth one GPU run. It does not reach 243.73M on its own.

---

## 0. What was run and how it was checked

`python -I -B ..\guard.py check.py` (stages A–E): 800 s, **peak RSS 693.9 MB** (cap 850 MB), one core, no stage failed. SHA-256 of `check.py` and of every input is in `receipt.json`.

**Evaluator validation (VERIFIED).** The reference was rebuilt from the raw FCIDUMP (4,285,128 lines, 4,282,201 two-electron integrals, 0 duplicates) and equals the chair cache bit for bit. Then:

| Table | e₁ (mHa) | e₂ (mHa) | Λ | λ_eff | Q | T_nl | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| #100, certified values | 19.961023 | 19.996646 | 283.433157 | 46.945769 | 405 | 6,439 | 259,432,880.42 |
| #100, this evaluator | 19.961023486 | 19.996646138 | 283.433156507 | 46.945768662 | 405 | 6,439 | 259,432,880.4229 |
| #60 `submission.npz` (rank 426) | 18.117687 | 19.797210 | 283.215705 | 46.927631401 | 390 | 5,885 | — |
| #60 tight | 12.805340 | 19.009134 | 283.241698 | 46.929799768 | 390 | 5,885 | — |

Deviation from the certified score: 0.0. The brief's `(Q, T_nl)` for all six shapes match the official `SpinFreeData_V1` model.

---

## 1. Q1 — the Λ / λ_eff floor

### 1.1 Theorem and proof

Notation of `dfthc_math.py`: copies `X_j = Σ_b w_jb u_b u_bᵀ` (unit rows `u_b`), identity offsets `W_j`, `h0 = H1_THC − (η/2)·S + β₁·I` with the fixed `(S, β₁)` of `verify.py`, `h1' = h0 − Σ_j W_j X_j`, and `neg`, `pos` the sums of |negative| and positive eigenvalues of `h1'`. The verifier computes

```
E_gap = c + 2·neg + ½·Σ_j W_j²            c = E_upper − ecore + η·β₁ = −559.1324731485 Ha
Λ     = neg + pos + ¼·Σ_j ( |W_j + tr X_j| + Σ_b |w_jb| )²
λ_eff = sqrt( E_gap · (2Λ − E_gap) )
```

Rows are unit vectors, so `tr X_j = Σ_b w_jb`. The triangle inequality gives, for every copy,

```
|W_j| = |W_j + tr X_j − tr X_j| ≤ |W_j + tr X_j| + Σ_b |w_jb|.
```

Hence `Λ ≥ neg + ¼·Σ W_j²`, and

```
2Λ − E_gap = −c + D,      D = 2·pos + ½·Σ_j [ (|W_j + tr X_j| + Σ_b |w_jb|)² − W_j² ] ≥ 0.
```

With the verifier's gate `E_gap > 3.914898`:

> **Λ > (3.914898 + 559.1324731485)/2 = 281.5236855742519**
> **λ_eff > sqrt(3.914898 × 559.1324731485) = 46.78617959252637**

The proof uses no property of the trained state. It holds for every `(U, w, W)`, every shape `(R, B, C)`, every brot, and for any value of `error_1` and `error_2` (Λ does not depend on the one-body rows; the bound never uses the two-body error). **Λ = 250, 220 or 180 is impossible.** A 5 % score cut through λ_eff would need 44.60; the floor is 46.786.

### 1.2 Λ = λ_h1 + λ_h2 on the real tables (VERIFIED)

| Table | λ_h1 = neg + pos | λ_h2 | ¼ΣW² | Slack D | = 2·pos | + two-body | λ_eff | above floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| #100 (11/127/37) | 9.9587 + 1.7226 | 271.7519 | 271.5650 | 3.8189 | 3.4453 | 0.3737 | 46.94577 | 0.341 % |
| #97 | 10.0795 + 1.7169 | 271.4442 | 271.4442 | 3.4340 | 3.4339 | 0.0001 | 46.92971 | 0.307 % |
| #60 tight (28/63/24) | 10.4305 + 1.7153 | 271.0960 | 271.0932 | 3.4360 | 3.4305 | 0.0055 | 46.92980 | 0.307 % |
| #60 rank 426 | 10.6365 + 1.6698 | 270.9094 | 270.8872 | 3.3840 | 3.3396 | 0.0444 | 46.92763 | 0.302 % |
| cold #60 state | 11.1925 + 1.6015 | 270.3312 | 270.3312 | 3.2030 | 3.2030 | 0.0000 | 46.92008 | 0.286 % |

Λ of #100 = 281.5237 (floor at its gap) + D/2 = 281.5237 + 1.9095. The identity is reproduced to 1e-9 on eight tables and states. All of Λ above the floor is the positive part of `h1'` (20–21 positive eigenvalues, the largest 0.45 Ha) plus, in #100 only, 0.37 Ha from 60 indefinite copies.

### 1.3 How much of the 0.34 % is reachable (VERIFIED, certified convex bounds)

Write `Y = −Σ_j W_j X_j` and `G = Σ_j X_j ⊗ X_j`. Then `ΣW_j² ≥ ⟨Y, G⁺Y⟩`, and for every `μ > 0`

```
pos(h0 + Y) ≥ d(μ) − μ·E_gap,   d(μ) = min_Y (1+2μ)·pos(h0+Y) + μ·( c − 2·tr(h0+Y) + ½⟨Y, G⁺Y⟩ ).
```

`d(μ)` is the minimum of a μ-strongly convex function. `check.py` bounds it from below by a Huber-smoothed value minus `|grad|²/(2μ)`, so each number below is a certificate, valid for **all offsets and all rotations of the copies**. If `error_2 ≤ ε` then `G ⪯ M + εI`, which makes the bound valid for every table within ε of the exact tensor:

| Two-body error allowed | Certified λ_eff ≥ | Best value of the relaxed problem | Smallest reachable E_gap |
|---:|---:|---:|---:|
| 0 (PSD part of M) | **47.9022** | 47.9033 | 4.0807 |
| 0.5 mHa | 47.5723 | 47.5733 | 4.0247 |
| 1 mHa | 47.2399 | 47.2409 | 3.9687 |
| 2 mHa | 46.8805 | 46.8973 | 3.8570 |
| 4 mHa | 46.8460 | 46.8539 | 3.6342 |
| 8 mHa | 46.8200 | 46.8217 | 3.1901 |
| 20 mHa | 46.7862 (the floor) | 46.8077 | 1.8676 |

Reading: with an exact tensor the gap stays near 4.08 Ha and λ_eff ≥ 47.90. About 2 mHa of error is what lets the gap reach its gate. At the 20 mHa the verifier allows, the relaxation no longer sees anything above the universal floor.

For a **fixed** two-body tensor the certificate is much tighter:

| Tensor | Certified λ_eff ≥ (any offsets, any copy rotation) | Found by offset refit | Current |
|---|---:|---:|---:|
| #100 | **46.8729** | 46.8914 | 46.9458 |
| #60 tight | **46.8965** | 46.9222 | 46.9298 |

### 1.4 Constructive witnesses (VERIFIED, and where they stop)

Refitting only the 407 offsets of #100 (two-body words and weights untouched, so `error_2` stays 19.9966 mHa) lowers `pos` from 1.7226 to 1.0725 and gives **λ_eff 46.8914** through the official kernels. That changes `h1'` by 0.45 Ha, so the 76 one-body rows must be re-extracted:

| Offsets | λ_eff | e₁ with my one-body fit | e₁ with the certified one-body words |
|---|---:|---:|---:|
| certified (control) | 46.9458 | 37.77 mHa | 19.961 mHa |
| free refit | 46.8914 | 47.75 mHa | 184.3 mHa |
| refit capped at the certified ‖h1'‖_F | 46.9220 | 36.08 mHa | 97.0 mHa |

My fit is nearest rounding plus three greedy sweeps. It fails on the certified offsets too (37.8 against the 19.961 of the #98 extractor), so it cannot decide whether the refits pass. **No all-green witness below 46.9458 was produced.** The capped refit is as easy for the same fitter as the certified offsets (36.1 against 37.8), so λ_eff ≈ 46.92 (−0.13M) is the low-risk gain if the real extractor is rerun; 46.89 (−0.30M) is at risk on e₁. Either way all 15 loaders must be recompiled. `D-CHEM-0010` already reached 46.85–46.88 on passing tables by spending `error_2` margin; #100 has no margin left (0.13 mHa²).

### 1.5 Fock-space route (VERIFIED, negative)

`Σ|λ_k|ñ_k + ½ΣL_j² = H_G + (E_gap − c)` and its norm is at most 2Λ, so `D ≥ ⟨Ψ|H_G|Ψ⟩` for every Fock state. The identity holds on #100 to 1.1e-13. In 227 mean-field sectors (closed-shell and high-spin profiles up to 152 electrons) no state lies above the vacuum (one electron: −6.04 Ha). This route does not raise the floor. The scan is mean-field only; correlated states were not searched.

### 1.6 Verdict on Q1

**NO-GO as a strategic lever.** The interval between #100 and the floor is 0.34 % (881,925 points); the other tables are 0.29–0.32 % above it. It is not locked "at 278–282": the lock is at 281.5237 exactly, and #100 is at 283.4332. A small polish (0.05–0.12 %) is available to whoever reruns the one-body extractor.

---

## 2. Q2 — 28/63/24 and the D-CHEM-0026 loader

### 2a. Headroom of 28/63/24 with γ = 0 depth and SHL1280 (D-CHEM-0033 diagnostics)

Measured on the real cold state and table of #60 (VERIFIED):

- Continuous error 11.835 mHa, table 19.009 mHa, quantization tax 221.3 mHa², **headroom 38.7 mHa²**.
- Fixed-frame ladder on the cold rows: row floor 3.93 mHa, block-diagonal core 11.16, rank-24 blocks 11.75, non-negative weights 11.76, trained 11.84. The state is at the optimum of its own rows; further gains must move rows.
- It was not converged: 76 CPU evaluations still gain 2.2 mHa². #60 stopped at 55,500 steps with γ at 0 only for the last 10,000.
- Uncompensated (Bennett) loss 65,118 mHa², price law 366.6 mHa². 2,098 of 132,300 words carry half of the loss; the softest 68 % of the words carry 4.5 % of the price. The first batch carries 31.4 % of the price, the last one 2.5 %.
- Copy rank is binding: on the same rows 22 copies per group give 18.5 mHa and 20 give 29.5 mHa (upper bounds, rows not retrained).

Projection with the recipe that took 11/127/37 from 12.5 to 10.8 mHa (**PROJECTED**):

| Step | e_c (mHa) | Tax (mHa²) | e₂ (mHa) | Headroom (mHa²) |
|---|---:|---:|---:|---:|
| #60 as trained | 11.835 | 221.3 | 19.009 | 38.7 |
| + SHL1280 and joint refit (ratio measured on #96) | 11.835 | 212.4 | 18.773 | 47.6 |
| + γ = 0 depth to 227k (sister 26/63/25 trajectory, stable ratio 0.872) | **10.167** | 212.4 | **17.769** | **84.3** |
| range over tail laws and lock recipes | 10.00–10.41 | 212–221 | 17.60–18.16 | 70.3–90.3 |

Gain +45.6 mHa²: 36.7 from depth, 8.9 from the lock. For reference 11/127/37 measured 96.5. A state-aligned tree of the #90 type cut the 64-wave probe tax of 10/127/43 by 10–17 % (#101); if that transferred, the headroom would be 106–119 mHa². No such tree exists for this shape.

### 2b. What the D-CHEM-0026 constraint costs

**Capacity (exact).** Free bits per bank of 16 addresses and per transition, out of 480:

| Family | free | m = 22 | m = 20 | m = 18 | L = 12 | D-CHEM-0026 d = 186 (HMR) | d = 125 (unitary) | d = 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bits kept | 480 | 360 | 330 | 300 | 390 | **201** | **140** | 95 |
| CCX at A = 1,840 (#100 laws rescaled; D-CHEM-0026's own formulas for its three columns) | 315 | 257 | 247 | 237 | 199 | **247** | 247 | 143 |

247 CCX on all 15 loaders means d = 186 on every transition: **54.3 % of the table bits removed** (66.1 % for the unitary variant).

**Measured exchange rates on 11/127/37 (VERIFIED, 133 arms of #96 and #98).** 34 distinct follower maps, 15 pass every gate. The largest removal that passes is **16.67 %** (8 × m20 or 10 × m22) and it uses 70–87 mHa² of headroom (88.9 were available in #96, 96.5 in #98). All five maps with four L = 12 followers fail (≥ 149.8 mHa²). Prices per follower on the passing frontier: m20 8.9, m22 9.4, L12 17.5, m18 21.0, d80 39.2 mHa². Per removed bit: 0.059 to 0.194 mHa².

**The real #60 table in the family's coordinates (VERIFIED, no retraining).**

| Projection of the tight #60 table | Words changed | e₂, weights frozen | Row floor (any weights) |
|---|---:|---:|---:|
| none | — | 19.0 mHa | 7.8 mHa |
| d = 186 on all 14 transitions, stiffness-weighted | 78 % by 9.5 ticks | 3,431 mHa (1,518 after weight refit) | 570 mHa |
| d = 186 on the last three transitions | 17 % | 887 mHa | 120.6 mHa |
| d = 186 on the softest single transition (#14) | 5.5 % | 386 mHa (236 after refit) | **65.2 mHa** |
| d = 125 on all 14 | 84 % by 12.1 ticks | 5,527 mHa | 954 mHa |

All 1,764 rows stay distinct and the transition lanes stay full rank. **There is no span or rank floor.** The cost is of the quantization-tax kind, and it is large: one transition, the softest, already puts the rows 3.3 times over the 20 mHa gate before any weight is fitted. These are projections of an existing table. A table trained under the constraint would do better; nobody has trained one.

**Price after retraining (PROJECTED from the measured families).** d = 186 removes 279 bits per bank. At the measured 0.059–0.194 mHa² per bit that is 17–54 mHa² per follower (about 30 by interpolation between d80 and m18). Fourteen followers need 230–760 mHa². The projected headroom is 84. Weighting each batch by its share of the price makes it worse (the 14 followers weigh 27.7 times the last one).

**It is dominated.** At A = 1,840 the m = 20 family costs the same 247 CCX and keeps 330 bits instead of 201; L = 12 costs 199 CCX and keeps 390. To beat m20 at equal CCX, D-CHEM-0026 would need a price of 0.032 mHa² per removed bit, below every family measured.

**Verdict 2b: NO-GO** for 247 × 15, and no reason to use d = 186 for a subset.

### 2c. 28/63/24 against the other shapes

Official `SpinFreeData_V1`, #100 compiler laws rescaled in A, λ_eff 46.93. The laws reproduce #100 exactly; #101's loaders, built with the older #98 compilers, are 1.4–3.0 % above them. "Menu" = the best follower map that actually passed on 11/127/37, charged at the headroom it used there.

| Shape | A | Q | T_nl | All leaders | Headroom (mHa²) | Best supported pass | Score | Status |
|---|---:|---:|---:|---:|---:|---|---:|---|
| 11/127/37 | 1,473 | 405 | 6,439 | 4,061 → 276.8M | 96.5 | 4 m20 + 3 L12 → 3,603 | **259.43M** | CERTIFIED |
| 10/127/43 | 1,346 | 405 | 6,641 | 3,821 → 271.5M | 54.8 | 3 L12 → 3,566 (3,628 built) | 261.8M (264.13M built) | VERIFIED #101 |
| **28/63/24** | 1,840 | 390 | 5,885 | 4,736 → 281.1M | 84.3 (70–90) | 8 m20 → 4,192 | **261.2M** (259.8–261.2) | PROJECTED |
| 28/63/24, D-CHEM-0026 × 15 | 1,840 | 390 | 5,885 | — | needs 230–760 | 3,705 | 243.33M if chemistry passed | **fails chemistry** |
| 9/127/48 | 1,219 | 405 | 6,658 | 3,581 → 262.7M | −57 (−75 to −37) | none | fails e₂ (21.4 mHa) | PROJECTED from #101 state |
| 9/127/45 | 1,219 | 405 | 6,422 | 3,581 → 258.2M | −80 (−105 to −56) | none | fails e₂ (21.9 mHa) | PROJECTED |
| 8/127/51 | 1,092 | 404 | 6,447 | 3,341 → 248.9M | −191 | none | fails e₂ (24.3 mHa) | PROJECTED, no fit exists |

28/63/24 saves 15 qubits and 554 T_nl against 11/127/37 and pays 675 more CCX per pass in all-leader form. With followers it ends within 2M of #100. With an aligned tree (what-if above) the measured menu still gives 258.4M; only the unsupported additive model gives 250.9–253.4M. **Verdict 2c: REVISE.** It is a tie with #100, not a step toward 243.73M.

---

## 3. Q3 — feasibility

### 3.1 Three laws, all read from locked tables (VERIFIED inputs)

**The tax is a function of rows, not of the continuous state.** Astra's price law, evaluated on 20 cold states with the trees that were actually locked, moves only between 317 and 386 mHa². The measured tax of the full locks moves between 187 and 334. The ratio tax / price is 0.56 on 11/127/37 and 0.62 on 10/127/43 (SHL1280 + joint), and 0.61 against 0.95 on 11/127/37 against 9/127/48 (SHL320). The price law also ranks the three trees #101 probed on one state in the wrong order (it calls the archived tree the worst; it measured best, 304.6 against 339.2 and 365.2 mHa²).

| Shape | Rows | Tax on the SHL1280 + joint scale (mHa²) |
|---|---:|---:|
| 11/127/37 | 1,397 | 187.1 |
| 10/127/43 | 1,270 | 218.9 |
| 9/127/48 | 1,143 | 282–307 (two estimates) |
| 28/63/24 | 1,764 | 212.4 |
| 26/63/25 | 1,638 | 277.6 |

A 63-row block needs **1.36–1.40 times the rows** of a 127-row block for the same tax. B = 95 and 111 are interpolated with that exponent (**PROJECTED**; no lock exists).

**Followers are bought from a menu, not by adding prices.** The certified pass of #100 is the best passing map (N1final, 95.2 mHa², −459 CCX). Additive pricing would allow five L12 followers; four already fail.

**Counting floors (D-CHEM-0025).** #100's leader is at 1.46× the XOR floor of its table, m20 at 1.51× and L12 at 1.08× the floor of their families, the whole pass at 1.30×. The public 3,210 CCX at A = 1,219 is at 1.29×.

### 3.2 Every candidate shape (PROJECTED unless marked)

| Shape | Q | T_nl | e_c (mHa) | Tax | Headroom (mHa²) | Pass (CCX) | Score | Budget for 243.73M | What 243.73M needs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 11/127/37 **CERTIFIED** | 405 | 6,439 | 10.80 | 187 | 96.5 | 3,603 | 259.43M | 3,190 | leaders 270 → 218.5 (**−19.1 %**) |
| 10/127/43 **VERIFIED** | 405 | 6,641 | 11.25 | 219 | 54.8 | 3,566 | 261.8M | 3,091 | +40 mHa² and leaders −16.1 % |
| 12/127/34 | 405 | 6,447 | 10.48 | 160 | 130 (117–143) | 3,771 / 3,612* | 265.9M / 259.8M* | 3,188 | leaders −25.6 % |
| 13/127/32 | 405 | 6,517 | 10.16 | 137 | 160 (145–175) | 3,955 / 3,772* | 274.2M / 267.3M* | 3,153 | leaders −33.3 % |
| 28/63/24 | 390 | 5,885 | 10.17 | 212 | 84 (70–90) | 4,192 | 261.2M | 3,715 | +11 mHa² and leaders −15.9 % |
| 26/63/25 | 390 | 5,788 | 11.66 | 267 | −3 (−36 to +29) | — | fails e₂ | 3,764 | +98 mHa² and leaders −7.6 % |
| 24/63/26 | 390 | 5,673 | 12.56 | 330 | −88 | — | fails e₂ | 3,821 | +174 mHa² |
| 22/63/30 | 390 | 5,831 | 12.82 | 408 | −173 | — | fails e₂ | 3,742 | +234 mHa² |
| 22/63/26 | 390 | 5,444 | 13.44 | 408 | −189 | — | fails e₂ | 3,936 | +209 mHa² (then only 3 m20) |
| **15/95/29** | 405 | 5,751 | 11.11 | 231 | **45 (21–67)** | 3,824 | **254.7M** (251.8–260.0) | 3,536 | leaders −11.7 %, or +50 mHa² and leaders −4.4 % |
| 16/95/27 (no fit) | 405 | 5,730 | 11.11† | 203 | 73 (50–96) | 3,862 | 255.7M (252.3–259.7) | 3,546 | leaders −15.8 % |
| 14/95/31 | 405 | 5,744 | 11.95 | 281 | −24 (−52 to +2) | — | fails e₂ | 3,539 | +112 mHa² |
| 9/127/45 | 405 | 6,422 | 13.62 | 294 | −80 | — | fails e₂ | 3,200 | **+175 mHa²** and leaders −1.8 % |
| 8/127/51 | 404 | 6,447 | 13.96‡ | 396 | −191 | — | fails e₂ | 3,204 | +226 mHa² |

\* additive model, more followers than any map that passed. † assumed equal to 15/95/29. ‡ no cold fit exists; assumed.
e_c of the #91 scouts (30k steps) is multiplied by the 28/63/24 depth factor 0.754 (0.741–0.772).

**The frontier is flat.** R, B and C were each moved and every direction returns 252–266M:

- one more group at B = 127 costs 169 CCX and buys headroom worth 222 CCX at the L12 rate, but no passing map can spend it;
- one copy less saves 1.5–2.7M of T_nl and costs 5.9–9.3 mHa² (measured on #83, #91, #101), which is 1.2–1.9M of loaders;
- B = 63 saves 15 qubits and about 550 T_nl and needs 1.4× the rows.

### 3.3 (i) Paths to beat `guarded.npz` (< 243.73M), 100 % cold FCIDUMP

Probabilities are my estimates for one Colab campaign. They are not measurements.

| # | Path | Shape, Q, T_nl | CCX per pass needed | Unconstrained e₂ needed | What is missing today | P(< 243.73M) |
|---|---|---|---:|---:|---|---:|
| 1 | Leader breaker on the certified table | 11/127/37, 405, 6,439 | 3,190 (now 3,603) | 17.42 mHa (have it) | leaders at 218.5 CCX = 1.18× XOR floor (now 1.46×). Chemistry is done. | 10–15 % |
| 2 | B = 95 plus a smaller leader cut | 15/95/29, 405, 5,751 | 3,536 | ≤ 18.99 mHa for 6 m20 (projected 18.84), ≤ 17.45 for the full map | a 227k cold fit (scout stopped at 30k) and leaders −11.7 % (−4.4 % if headroom reaches 95) | 5–8 % |
| 3 | 28/63/24 with followers plus leader cut | 28/63/24, 390, 5,885 | 3,715 | ≤ 17.45 mHa | 11 mHa² more headroom and leaders −15.9 % | ≈ 5 % |
| 4 | 9/127/45 lock rescue (the public shape) | 9/127/45, 405, 6,422 | 3,200 | ≤ 17.45 mHa | 175 mHa² in the lock: unconstrained e₂ is 21.9 mHa. Plus leaders −1.8 %. The public record shows it exists; the mechanism is unknown. | < 2 % |
| 5 | 28/63/24 with D-CHEM-0026 × 15 | 28/63/24, 390, 5,885 | 3,705 (it has it) | chemistry fails | 230–760 mHa² against 84 | < 0.5 % |
| 6 | 22/63/26 | 22/63/26, 390, 5,444 | 3,936 | ≤ 19.50 mHa | 209 mHa²: projected e₂ 24.3 mHa | < 1 % |
| 7 | λ_eff polish | any | — | — | worth 0.13–0.30M, never the threshold | 0 |

Without a compiler result the combined probability is 2–3 %. Paths 1–3 all reduce to the same requirement: **free-table loaders at 1.18–1.30× their XOR floor instead of 1.46×.** L12 shows that 1.08× is reachable for a structured family; nothing shows it for a free table.

What the public record tells us (its published shape, CCX and score, plus the wave-6 measurement already on record; `guarded.npz` was not opened here). It passes chemistry at 9/127/45 with 3,210 CCX per pass and λ_eff 46.8621. Its continuous neighbour was measured at 14.31 mHa in wave 6, which leaves at most 195 mHa² for quantization and loader structure together. The clean-room pipeline has a *better* continuous state on 9/127/48 (12.76 mHa) and pays 282–307 mHa² for the lock alone, before any structure; with the 95 mHa² of #100's follower map it would need about 390. The deficit at this shape is 130–175 mHa². It sits in the lock and its co-design with the loader structure, not in the continuous fit and not in loader technology: with public-level chemistry at 9/127/45, #100's compilers would give 3,234 CCX and 245.0M. Two consequences. The tax-versus-rows law of 3.1 describes the SHL recipe, not the problem. And the public record is an existence proof that half our tax is possible at 1,143 rows; neither Council 3 nor this audit found how.

**What an A100 or H100 buys.** Depth. 227k → 500k steps is worth 2.5–12.6 mHa² on 11/127/37 (0.5–2.5M) and about 6 mHa² on 28/63/24. It does not change any row of the table above.

### 3.4 (ii) What is mathematically required for < 200M

| Shape | CCX per pass for 200M | Per loader | XOR floor of an unconstrained table | Ratio | Score at the three counting floors |
|---|---:|---:|---:|---:|---|
| 11/127/37 | 2,040 | 136 | 2,775 | 0.74 | 227.9M / 213.1M / 200.6M |
| 28/63/24 | 2,521 | 168 | 3,150 | 0.80 | 223.0M / 208.2M / 195.0M |
| 15/95/29 | 2,385 | 159 | 2,805 | 0.85 | 215.9M / 201.1M / 188.6M |

(Floors: XOR oracle / any involution / involution with sign advice.)

Three things must hold at once:

1. **Tables that carry at most 53–59 % of their bits** (11/127/37: 59 % with a loader exactly at its counting floor, 53 % at 1.07×, 38 % at 1.30×). The measured chemistry frontier is 83.3 % kept.
2. **A compiler at 1.07–1.15× the counting floor of that family** on all 15 loaders. Today: 1.08× for L12 only.
3. **Chemistry that survives it.** With the families that exist, the price of removed bits is 0.06–0.19 mHa² each, and 41–47 % removal costs several hundred mHa².

One thing in this audit points the other way and I report it because it is the only open door. The ideal per-word bit allocation on the cold 28/63/24 state (stage D, uncompensated model) removes **54 % of the bits for 10 % more distortion**, because 21 % of the words are irrelevant to the error and a median row needs 4 or more bits on only 26 of its 75 words. The information is compressible. The loader families are not shaped like it: the soft words sit in a different place in every row. Exploiting it needs a compiler for incompletely specified tables near its counting floor. Nothing of that kind exists in this project, and the model behind the 54 % ignores that unspecified bits are not zeros. **This is a research direction, not a campaign.**

Without it: no shape that passes chemistry has a 200M budget above its XOR floor. **NO-GO.**

### 3.5 (iii) Corners of `SpinFreeData_V1`

Exhaustive official-model scan: 26,090 shapes per brot with 1,100–2,000 rows and 400–720 copies.

| Corner | Arithmetic | Evidence | Verdict |
|---|---|---|---|
| J = 6 | Q +7, 13 loaders | #81 emitted gates: 0 wins in 32 equal-budget comparisons, +2.66M to +41.7M; 5,300 against 4,764 CCX on the full 11/127/37 table | closed (VERIFIED) |
| J = 7–15 | Q +7 per lane. Even exactly at the XOR floor: J = 10 → 215.2M, J = 15 → 212.9M at 11/127/37 | never below 200M at 1.00× floor; workspace 47 qubits at J = 10, 12 at J = 15 | closed for 200M; unmeasured above J = 6 |
| brot = 6 | Q 400, T_nl 6,139; 239.0M at 1.30× floor | step doubles, tax ×4 (187 → ~750 mHa²); #60 rounded to 6 bits: 771 mHa, 479 after weight refit, row floor 209 | closed (VERIFIED) |
| brot = 8 | Q 697 (11/127/37), 666 (28/63/24) | about 372M even at the counting floor | closed |
| B ≤ 47 | best arithmetic of the scan: 25/44/16, Q 387, T_nl 4,175, 190.8M | #91: 28/47/28 at 22.7 mHa and B = 16 at 126–190 mHa after 15–30k steps | closed by chemistry |
| B = 63 | 18/63/23 would be 202.1M | needs 1.4× the rows of B = 127; 22/63/26 projects to e₂ 24.3 mHa | only 28/63/24 passes; tie with #100 |
| B = 79–111 | 12/95/34 would be 228.2M at 1,140 rows | at 1,425 rows 15/95/29 projects to 254.7M | **the one open cell** |
| B ≥ 143 | Q 422 | 263M at best | closed |
| R = 6–9 at B = 127 | 9/127/45 245.0M with #100 followers | unconstrained e₂ 21.4–24.3 mHa | closed for the clean-room recipe |
| R = 12–15 at B = 127 | — | 259.8–274M | no gain |
| Copies | ±1 copy = ±1.5–2.7M | 5.9–9.3 mHa² per copy, worth 1.2–1.9M of loaders | flat |

---

## 4. Colab blueprint

**Target A, below 243.73M. Two independent gates, both required.**

1. *Chemistry gate (GPU, one run).* Cold 15/95/29, #98 schedule, γ = 0, 227k steps.
   - Continue only if e_c ≤ 12.1 mHa at 100k (projection 11.9). Pass at 227k: **e_c ≤ 11.3 mHa** (projection 11.11).
   - SHL1280 lock and joint refit on the best of native, refined and #90-aligned trees (64-wave probes first, as #101 did). Pass: **e₂ ≤ 18.85 mHa** (headroom ≥ 45). Stretch: ≤ 17.45 mHa (headroom ≥ 95).
   - Followers from the measured menu: 6 m20 → 3,824 CCX → 254.7M; 8 m20 at headroom 70 → 3,730 → 251.1M; 4 m20 + 3 L12 at headroom 95 → 3,633 → 247.4M.
   - Kill if e_c > 11.8 mHa at 227k or the 64-wave probe is above 21.5 mHa.
2. *Compiler gate (CPU, the leader-breaker seat).* A free-table loader at **≤ 241 CCX for A = 1,501** (−11.7 %) with the projected chemistry, ≤ 261 CCX (−4.4 %) if the stretch chemistry is reached, or ≤ 218.5 CCX for A = 1,473 (−19.1 %) on #100's own table if the chemistry gate fails. Replay gate as in #100. Kill if the leader cannot be cut by 4.4 %: then no shape crosses even with the stretch chemistry.

Expected result if only the chemistry gate passes: 252–258M, a new clean-room best by 1–3 %, still above the public record.

**Do not spend GPU on:** 28/63/24 with D-CHEM-0026; any R ≤ 9 at B = 127 with the current lock; B ≤ 47; brot 6 or 8; J ≥ 6; λ_eff.

**Target B, below 200M.** No blueprint. 200M needs 136 CCX per loader on average at A = 1,473; the floor of an unconstrained table is 185. Entry condition before any GPU time: one leader for incompletely specified words compiled at **≤ 170 CCX at A = 1,473** on a real mask taken from stiffness. If that cannot be shown on CPU, stop.

---

## 5. What this audit does not establish

- No table was trained or locked here. Every score except #100 and #101 is PROJECTED.
- Loader costs at other address counts are #100's laws rescaled, not compiled circuits.
- The tax-versus-rows law has five locks behind it. B = 95 and 111 are interpolated.
- The 15/95/29 projection carries a 30k scout through the depth factor of another shape.
- The D-CHEM-0026 errors are projections of an existing table. The NO-GO rests on the bit ledger and on the measured prices of five other families, not on a trained D-CHEM-0026 table.
- The offset-refit witnesses pass the two-body and gap gates but not e₁ with my one-body fitter.
- The Fock scan is mean-field.
- `guarded.npz` was not opened. Statements about the public record use its published shape, CCX and score, and two numbers measured in wave 6 (λ_eff 46.8621, continuous neighbour 14.31 mHa) that are quoted, not recomputed.
- The tax-versus-rows law is measured on one lock recipe (SHL320 / SHL1280 with joint refit). The public record beats it at 1,143 rows, so it is not a floor.

---

## 6. Files and reproduction

| File | Content |
|---|---|
| [check.py](check.py) | stages A–E, Apache-2.0, CPU only |
| [receipt.json](receipt.json) | every number of this report, input hashes, `full_run` block |
| [discovery.json](discovery.json) | `D-CHEM-0039`, validated against `DISCOVERY_ARCHIVE/SCHEMA.json` |
| [run_full.log](run_full.log) | log of the final run |

```powershell
cd D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_04\c4_sub200m_physics_fable
$env:CUDA_VISIBLE_DEVICES = "-1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"; $env:NUMEXPR_NUM_THREADS = "1"
python -I -B ..\guard.py check.py        # all stages, about 13.5 minutes, peak RSS 694 MB
python -I -B ..\guard.py check.py B      # one stage; "-" only re-assembles the receipt
```
