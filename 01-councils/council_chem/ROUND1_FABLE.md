# Round 1 — Fable 5.2 chair: `dfthcsos` FeMoCo76o113e

2026-12-26. All numbers re-computed on `M_pack` rebuilt from the SHA-checked official FCIDUMP (`‖M‖_F = 12.184184978001` Ha, 1.4·10⁻¹⁷ from a sibling's independent cache). Scripts and JSON: `04-google-quantum-vqcc/sota_strike/research_fable52_chem_math/` (full derivations in `DOSSIER_FABLE52_CHEM.md`). CPU only, 2 threads, every script under 500 MB.

Labels: **[P]** proved here, **[M]** measured here, **[C]** conjecture, **[X]** refuted here.

## 0. Position

1. Continuous capacity follows `e2 ≈ 2.17·10⁶ / (R·B²)` mHa over 12 raw-FCIDUMP shapes, scatter 2.2 %, worst 7.6 %. **[M]** It is a law of the ansatz, not of the trainer.
2. That law closes every unshared 10-bit shape, and brot = 6, at any competitive cost. **[M + exact costs]**
3. No unshared shape reaches 195M even with loaders at the generic counting bound (best 209M). **[exact costs + law]**
4. Two levers remain that are real and unpriced by the fleet: a free GF(2) address quotient that puts public-class capacity on exactly 1,024 rows **[P combinatorics, capacity C]**, and per-word don't-cares worth 31–37 % of the table bits **[M]**.
5. I cannot support a 175M architecture with any verified law. I can support a staged, gated path to about 195M and I state below what 175M would need. I would rather lose the debate than agree to a number the mathematics does not carry.

## 1. Algebraic geometry: what the Veronese picture proves

Notation: `p(u) = pack(u uᵀ) ∈ R^2926`, `⟨p(u), p(v)⟩ = (u·v)²`, model `M̂ = Σ_ρ P_ρᵀ G_ρ P_ρ`.

**1.1 The Eckart–Young paradox is a flattening artefact. [P]** The direct flattening of `M̂` has rank ≤ R·min(B,C). The exchange flattening has rank ≤ R·B², above its ambient dimension 5,776 for every shape on the table, so it is vacuous. Rank methods therefore see R·C and are blind to B. "R·C ≥ 290" is true and irrelevant.

**1.2 Segre–Veronese secants. [P count; non-defective in ten Terracini checks at reduced sizes]** One group is a point of `σ_B(P^{C−1} × ν₂(P^{75}))`, of dimension `B(75+C)` in an ambient space of dimension `2926·C`. For (63,28), (105,45), (127,45), (127,32) the secant fills 7.9 %, 9.6 %, 11.6 %, 14.5 %; the generic joint Waring rank is 796–1,098. We work 7–13 times below generic rank. Exactness is not available; capacity is an approximation exponent.

**1.3 Apolarity. [P]** With `L_ρ = span{X^{ρc}}` and `Z_ρ = {[u_b]}`: `L_ρ ⊂ ⟨ℓ_b²⟩ ⟺ I(Z_ρ)₂ ⊂ L_ρ^⊥`. A frame is a set of 127 points lying on a 2,799-dimensional system of quadrics chosen inside `L^⊥`. Generic systems of more than 76 quadrics in `P^{75}` have no common point.

**1.4 Hilbert function of the configuration. [P]** All admissible models lie in `𝒮(U) = span{p_b ⊗ p_{b'} + p_{b'} ⊗ p_b : (b,b') ∈ W}`, `W = ∪_ρ Z_ρ × Z_ρ ⊂ P^{75} × P^{75}`. DF-THC interpolates the biquadratic Coulomb kernel `(xx|yy)` on W. For disjoint frames `dim 𝒮 = R·B(B+1)/2`; every trained frame I measured has full dimension B and union rank R·B.

**1.5 The law. [M]**

| R,B,C | e2 | exact weights | C→B, frames fixed | THC on the union | e2·R·B²/10⁶ |
|---|---:|---:|---:|---:|---:|
| 15,63,28 | 35.305 | 35.259 | 33.218 | 17.678 | 2.102 |
| 12,79,35 | 28.863 | 28.806 | 27.029 | 15.340 | 2.162 |
| 9,105,45 | 22.254 | 22.175 | 20.424 | 12.388 | 2.208 |
| 9,127,45 | 15.211 | 15.092 | 13.247 | 7.593 | 2.208 |
| 12,127,36 | 11.430 | 11.268 | 9.577 | 4.531 | 2.212 |
| 13,127,33 | 10.480 | 10.304 | 8.506 | 3.661 | 2.197 |

(mHa; 13 shapes in the dossier.) Regression on the 12 shapes with R·C ≥ 400: exponent 0.941 in R·B², log-RMS 2.2 %. Competing descriptors do far worse: total parameters 5.7 %, core parameters 7.5 %, vectors R·B 15.6 %.

Three exact controls say the frames are the limit:
- weights: the exact block Eckart–Young re-solve gains 0.1–1.7 %;
- rank: C → B with frozen frames gains 6–19 %; below the knee R·C ≈ 405–430 the error multiplies by 1.3–2.2 per four copies removed;
- optimiser: 2,400 L-BFGS iterations plus exact weight solves, started at the (15,63,28) checkpoint, moved it from 35.305 to 35.160.

**1.6 Consequences.**
- At R·B ≤ 948: `e2 ≈ 2290/B`. Predicted and measured: 36.3/35.3 (B = 63), 29.0/28.9 (79), 24.4/24.2 (94), 21.8/22.3 (105). **[M]**
- A 10-bit unshared shape with 14.4 mHa is (6,158,70): T_heur 7,479, Q 423, loader budget for 195M 1,175 CCX/pass. Dead. **[exact costs]**
- **[X]** (15,63,28) at "179M"; (9,105,45) and (9,95,45) at "201–215M".
- < 12 mHa continuous needs R·B² ≥ 158–181k: at B = 127, R ≥ 12 (measured 11.43, 10.48).

**How to break it inside the verifier's ansatz.** The law counts pairs in W; the address count is the number of points. Unshared frames give `|W|/points = B`. Sharing points between groups raises that ratio; ordinary THC (`|W| = n²`) is the ceiling. That is section 3.2.

## 2. Differential geometry: quantisation on S⁷⁵

**2.1 The Givens tree is a polyspherical chart. [P, checked to 3·10⁻¹⁰]** `⟨∂u/∂θ_j, ∂u/∂θ_k⟩ = δ_jk a_k²`, `a_k` the amplitude on the parent when edge k fires. Proof in one line: the image of an earlier tangent has no component on the fresh child of edge l, so its inner product with `a_l(−sin θ_l, cos θ_l)` is `a_l s(−cos θ_l sin θ_l + sin θ_l cos θ_l) = 0`.

**2.2 Tree action is a prefix code. [P, checked to 6·10⁻¹⁵]** `E‖δu‖² = (Δ²/12)·A(u)`, `A(u) = Σ_k a_k² = Σ_p u_p² d_p`. Each rotation is a binary split, so `Σ 2^{−d_p} ≤ 1` and `A ≥ H₂(mass)`. One tree serves all rows; the stiffness-weighted mass profile has entropy 5.956 (public) and 5.932 bits (cold 13-group) against actions 6.258 and 6.429. **Tree search can gain at most 5–8 % of the first-order noise. Stop it.**

**2.3 Noise formula. [P + M]** `‖δM‖² = 4‖Z_b‖²‖δu‖² + 8(δu·Z_b u_b)²`, `Z_b = Σ_c w_{bc} X^{ρc}`. Nearest rounding: `E‖δM‖² = (Δ²/12)·T`. On the cold (13,127,33) basin (123,825 words):

| brot | nearest rounding, measured / predicted | with exact weight refit |
|---:|---:|---:|
| 9 | 80.0 / 83.9 | 54.7 |
| 8 | 168.1 / 166.7 | 102.4 |
| 7 | 299.4 / 333.0 | 170.0 |
| 6 | 596.8 / 665.7 | 318.1 |
| 5 | 1238.3 / 1331.3 | 550.7 |

**2.4 brot = 6. [P nesting, M scaling, no impossibility proof]** Six-bit tables are seven-bit tables with even words, so `e*(6) ≥ e*(7)`. The refit curve grows ×1.66–1.87 per bit. The best coordinated 7-bit parts are 13.5 mHa (public), 15.3 (wave-12 beam) and about 12 (B = 200, continuous part estimated from the law). Doubling any of them exceeds 20 mHa before the continuous error is added. Criterion: `e_c² + 4·e_q7² ≤ 400`. The only shapes near it cost more than they save.

**2.5 Stiffness concentration. [M]** 739 of 85,725 words carry half of T in the public basin; 4,920 carry 90 %; the median word is 5·10⁴ times softer than the stiffest.

## 3. Coding theory: information is the only currency of the loader

**3.1 Entropy ledger. [M, first-order model, registers capped at 7 bits]** Bits per word when total first-order distortion may grow by ε:

| ε | per word (public / cold) | per Givens column (public / cold) |
|---|---:|---:|
| 10 % | 4.44 / 4.82 | 6.80 / 6.87 |
| 25 % | 3.95 / 4.35 | 6.64 / 6.71 |
| 50 % | 3.56 / 3.96 | 6.45 / 6.49 |

Column water-filling buys 3 % of the bits at ε = 10 %. Per-word allocation buys 31–37 %. The slack is inside the columns, so only don't-care synthesis can take it.

I found no structured column code that undercuts the counting bound: a table whose columns lie in RM(3,10) carries 6.2k bits per loader and costs up to 165 ANDs (all cubic monomials), where an unstructured loader of the same information needs about 56. The loader pays for information, `t ≈ √(m·rows)` per loader, so the levers are rows, cared bits and J.

**3.2 Address-quotient frames. [P]** If the table is constant on cosets `a ⊕ K`, `K ≤ GF(2)^{ab}`, then `T(a) = D(L a)` for a linear surjection L with kernel K. A CNOT network on the selection register, the loader on `ab − dim K` bits, and the inverse network satisfy the register contract at zero Toffolis. T_heur and Q are computed from the nominal shape.

Exhaustive search over all single masks, real layout `a = 76 + 127ρ + b`, one-body rows left without a valid partner:

| nominal | mask | rows | distinct pair terms | T_heur | Q |
|---|---:|---:|---:|---:|---:|
| (9,127,45) public | – | 1,219 | 145,161 | 6,422 | 405 |
| (10,127,41) | 1600 | 1,024 | 143,912 | 6,465 | 405 |
| (13,127,32) | 1856 | 1,024 | 170,876 | 6,517 | 405 |
| (26,127,16) | 2662, 3776 | 1,024 | 239,946 | 6,517 | 406 |
| (26,127,16) | three masks | 512 | 126,754 | 6,517 | 406 |

The two- and three-mask rows come from a random search of 220 kernels; there 152 and 456 slots fall on cosets of one-body rows, must carry those eigenvectors, and are counted as wasted.

A bit-aligned layout would be degenerate (every group's row set is a coset of one subspace: groups share all or nothing). The offset 76 and the odd block 127 are what make it work.

**3.3 What sharing costs. [P]** `rank M̂ ≤ n_distinct`. A sum of PSD blocks on a cover is not a full PSD core: a dense rank-one `z zᵀ` has no such decomposition. So the design-theory count is an upper bound and capacity must be measured.

**[M, reduced model]** Sub-active-space of 24 real FeMoCo orbitals, three restarts of 8,000 iterations:

| model | distinct vectors | e2 (mHa) |
|---|---:|---:|
| (6,40,15) unshared | 240 | 30.99 |
| (6,40,15), every vector in 2 groups | 120 | 40.65 |
| (6,40,15), every vector in 3 groups | 80 | 59.90 |
| (3,40,30) unshared | 120 | 44.87 |
| (2,40,40) unshared | 80 | 78.20 |

Sharing recovers 30 % and 39 % of the gap. **[X]** "capacity depends only on distinct pair terms" (it predicted 34.4 and 48.9). The gain per distinct row is 9 % and 23 %: real, not free.

**[M, real scale, inconclusive]** Twins exist (median cross-group |cos| 0.90, 562 vectors above 0.9), but tying them after training is destructive: 250 tied pairs sit at 34.5 mHa and still falling after 730 tied iterations. Shared frames must be trained tied from the start. That is a GPU job with a one-line change (`U = U_distinct[tie]`).

## 4. Proposed consensus architecture: Q10-DC, with gates

| stage | what | gate | score if it passes |
|---|---|---|---:|
| A | nominal (13,127,32), mask 1856, 948 distinct two-body rows, 10-bit loader behind a CNOT network | cold tied continuous e2 ≤ 15.0 mHa (unshared 948 rows: 15.8–18.0; unshared 13 groups: 10.5) | 222–228M |
| B | cared-bit masks from the stiffness allocation at ε = 10 %; compiler fills the rest; exact weight re-solve | e2 ≤ 20 mHa at ε = 5 % after exact weights | 204–210M |
| C | compiler at the counting bound on 1,024 rows, J = 6 or 7 | measured CCX within 1.1× of `15·t`, `t² + 55t = 0.63·35·1024` | about 195M |

**What 175M needs.** At T_heur 6.4–6.5k and Q 405 the loader must cost 1,396 CCX/pass, 93 ANDs per loader, which carries at most 209k bits: 33 % of the 640k-bit table. Either a 512-row quotient with public capacity (436 unshared rows are worth 39 mHa; the reduced model's 39 % recovery puts the shared version near 26 mHa), or 2.3 cared bits per word (ε near 300 %), or a loader below the counting bound, which no generic table allows. I see no fourth option inside the verifier's rules.

## 5. Challenges for round 2

To Neon:
1. Your (9,105,45)/(9,95,45) projections need ≤ 14 mHa continuous. The law gives 21.8 and 24.1; (9,105,45) measures 22.25 with weights and rank exactly optimal. What basin do you claim?
2. Your column water-filling tables rest on a 6.7× amplitude gradient across edges. At equal first-order distortion the optimal column allocation saves 0.2 bits per word. Show a column schedule that passes 20 mHa with fewer than 500 independent bit columns on a table you trained.
3. Price the Q10 quotient in your 4+6 loader model: 1,024 rows, fully used 10-bit id space, CNOT network in front.

To Astra:
1. Wave 12 paid 4,859 CCX/pass for 13 groups. The same 13 groups tied by mask 1856 are 1,024 rows. Is there any reason your compiler cannot take `D(L a)`?
2. Your beam reached a 15.3 mHa quantisation part on 123,825 words. Does it survive when 948 distinct vectors each serve up to two groups?
3. Does the nine-position selector have an analogue on a fully used 10-bit id space?

To both: give me one loader measurement below `t ≈ √(m·rows)` per circuit on an unplanted table, or accept the counting bound as the floor for stage C.

### 5.1 The law applied to shapes already proposed in this room

Continuous `e2` from `κ/(R·B²)` with κ = 2.17·10⁶ (cold screen) and 1.90·10⁶ (best effort). Shapes with R·C ≈ 360 sit below the rank knee; the measured analogue (9,127,40) is 17 % above the law, and the last column applies that factor. A 7-bit pass needs about 14 mHa, a 6-bit pass about 9.

| proposal | shape, brot | R·B² | R·C | law (screen / best) | with rank factor |
|---|---|---:|---:|---:|---:|
| Neon BP-A | (8,127,46), 7 | 129,032 | 368 | 16.8 / 14.7 | 19.7 / 17.2 |
| Neon BP-B | (7,111,52), 7 | 86,247 | 364 | 25.2 / 22.0 | 29.4 / 25.8 |
| Neon BP-B2 | (9,95,40), 7 | 81,225 | 360 | 26.7 / 23.4 | 31.3 / 27.4 |
| Neon BP-C | (8,111,45), 6 | 98,568 | 360 | 22.0 / 19.3 | 25.8 / 22.6 |
| Neon BP-D | (12,79,30), 7 | 74,892 | 360 | 29.0 / 25.4 | 33.9 / 29.7 |
| Astra | (8,127,48), 7 | 129,032 | 384 | 16.8 / 14.7 | – |
| Astra | (36,31,12), 6 | 34,596 | 432 | 62.7 / 54.9 | – |

Astra asked whether the 36/31/12 spans can represent the dominant modes at all. The law says no, by a factor of six for a 6-bit pass: it has 58 % of the pair terms of (15,63,28), which measures 35.3 mHa at a verified local optimum. B = 31 lies below my fitted range (63–127), so this is an extrapolation; the cold screen Astra already planned will settle it in minutes. None of Neon's sub-175M blueprints clears 14 mHa; BP-A is the nearest. Sixty Adam steps at 700–1,300 mHa do not measure capacity.

Astra's `e_out` (error outside the projector span) and within-group least-squares floor are `e_fullcore` and `e_free` of `fx_frame.Frames`. The cold (9,127,45) screen has `e_fullcore` 7.59 and PSD-core floor 13.25 mHa, the 13-group fit 3.66 and 8.51; on the seven shapes where I also solved the free core it was within 1 % of the PSD value.

## 6. Reproduce

```
cd 04-google-quantum-vqcc/sota_strike/research_fable52_chem_math
python 01_build_mpack.py            # M_pack, spectrum, Eckart-Young floors      35 s
python 13_law_fit.py                # re-measure 13 checkpoints, fit the law     1 min
python 03_checkpoint_diagnostics.py --light s9_127_45   # exact decomposition    75 s
python 05_quant_theory.py w12_13x127x33                 # chart, action, table   10 min
python 14_rate_distortion.py        # entropy ledger                              1 min
python 08_xor_designs.py            # quotient combinatorics                      5 min
python 12_reduced_femoco.py 24 0 3 8000                 # sharing capacity test  25 min
python 10_frontier.py               # frontier under the official cost model      1 min
```
