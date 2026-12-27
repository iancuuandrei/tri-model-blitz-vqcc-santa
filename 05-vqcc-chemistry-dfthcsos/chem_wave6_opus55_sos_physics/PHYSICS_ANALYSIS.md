# dfthcsos (FeMoCo76o113e): physics of `λ_eff`, `T`, `Q` — what can and cannot move

Sub-agent run `chem_wave6_opus55_sos_physics`, 2026-12-26. All code in `code/` is written from
scratch (Apache-2.0). Nothing under `data/official/` was modified; nothing was uploaded.

## 0. Executive summary

1. **`λ_eff` has a universal floor that no factorization can beat:**
   `λ_eff ≥ √(E_GAP_FLOOR · (−const)) = √(3.914898 × 559.132473) = 46.786180`,
   valid for every shape `(R, B, C)`, every `brot`, `J`, tree and factorization (proof in §2).
   It follows from the verifier's own formulas plus two triangle inequalities, because the
   verifier **fixes** the symmetry shift `(S, β₁)` (submitted `H1_I`, `Hsym_lower` are ignored)
   and therefore fixes `const = E_upper − ecore + η β₁ = −559.132473 Ha`.
2. **The public `(9,127,45)` brot-7 factorization is already at 46.862097 = floor + 0.162 %.**
   Its `Λ₂` equals `¼‖W‖²` to 5·10⁻⁵ Ha (triangle inequality saturated), `E_gap` sits 5·10⁻⁸ Ha
   above the floor, and the *only* slack is `Σ_{λ>0} λ(h1') = 0.908 Ha` → at most
   **−0.162 % score** is left in `λ_eff` for anyone (250.87M → ≥ 250.46M; 253.49M → ≥ 253.08M).
   EigenOS `(8,143,44)` brot-8 is at floor + 0.259 %.
   ⇒ The requested "`λ_eff` −2…5 %" and "lower-`λ_eff` basin" are **mathematically impossible**
   under this verifier. The 230M/215M targets cannot come from `λ_eff`.
3. **At fixed angle words the current point is a KKT point** of
   `min λ_eff² s.t. e1, e2 ≤ 20 mHa, E_gap > floor` over all 51,840 continuous weights
   (projected-gradient residual 0.20 % of ‖∇‖; an exact augmented-Lagrangian refit finds no gain).
   Multipliers: `∂λ_eff²/∂e2 = 4,329 /Ha`, `∂λ_eff²/∂e1 = 98 /Ha`, `∂λ_eff²/∂E_gap = 555 = 2Λ − 2E`.
4. **The 7-bit words, not the weights, set `e2`.** With all weights free (Λ unconstrained) the
   public words reach only `e2 = 19.59 mHa`. Pruning the public words fails everywhere:
   C = 44 → 20.64 mHa, C = 43 → 22.20, C = 40 → 29.0, B = 111 → 228, B = 95 → 514 mHa. Exact
   discrete word polishing of C = 44 plateaus at 20.32 mHa after 5,760 changed words.
5. **Error budget of the public basin:** rank-405 PSD floor of `G` 3.9 mHa → group/B-structure
   (continuous angles, this basin) 14.31 mHa → 7-bit words 19.59 mHa, i.e. 7-bit quantization
   costs 13.4 mHa in quadrature. A cheaper shape is 7-bit-feasible only if its *continuous*
   floor stays ≲ 14.5 mHa; from this basin B = 111 reaches only 31.0 mHa and B = 95 55.9 mHa
   continuous, and the rank floor alone is 6.7 mHa at R·C = 360, 16.7 mHa at R·C = 300.
6. **Everything that can still move is `T_total · Q_total`.** For `(9,127,45,brot 7,J 5)` the
   heuristic part (6,422 T, Q = 405) is fixed by the cost model; only ANGLES Toffolis (loaders)
   remain. Shape levers (B, C) are worth −0.6 % per copy-per-ρ (C) and −6…−9 % per 16 vectors (B)
   but require a new 7-bit QAT that nobody (here or siblings) has achieved for any other shape.

## 1. Verifier audit (line by line, `data/official/verifiers/dfthcsos/`)

| Quantity | Exact definition (verify.py / scoreinfra/dfthc_math.py) | Free? |
|---|---|---|
| `w` (R,B,C) | `submission.npz["W"]` (lower-case weights) | **free, continuous** (not loaded by circuits) |
| `W` (R,C) | `H2_I − Σ_b w` (identity offsets inside each square) | **free, continuous** |
| `S`, `β₁` | from `FeMoCo76o113e.fixed_shifts.npz` (SHA-checked); submitted `H1_I`, `Hsym_lower` **ignored** (`load_inputs` → `params.update(load_fixed_shifts())`) | **fixed** |
| `u` vectors | decoded from the loaded words on `tree_edges`, `θ/π = word/2^(brot−1)`; rows normalized | free but **brot-bit quantized** |
| `X_rc` | `Σ_b w_b^rc u_b u_bᵀ`, lower-triangle symmetrized | derived |
| `h1'` | `H1_THC − (η/2)S + β₁I − Σ W_rc X_rc` | derived |
| `error_1` | `‖Σ_j λ_m(j) v_j v_jᵀ − h1'‖_F`, rows matched to exact eigenvectors (Hungarian on \|overlap\|) | ≤ 20 mHa |
| `error_2` | `‖Σ X⊗X − (S⊗I + I⊗S)/2 − (pq\|rs)‖_F` (tei in float32) | ≤ 20 mHa |
| `Λ` | `Σ_j\|λ_j(h1')\| + ¼ Σ_rc (‖w_rc‖₁ + \|W_rc + Σ_b w_b^rc\|)²` | score |
| `E_SOS` | `ecore − η β₁ − (Σ\|λ\| − Σλ) − ½‖W‖²` | |
| `E_gap` | `E_upper − E_SOS = const + (Σ\|λ\| − Σλ) + ½‖W‖²` | > 3.914898 (strict) |
| `λ_eff` | `√(E_gap (2Λ − E_gap))` (+ 100-digit Decimal cross-check) | score factor |
| `T_total` | ANGLES (simulated mean CCX/CCZ/CSWAP, both passes) + outer + inner state prep + `2(N−1)(2brot−1)` | |
| `Q_total` | outer+inner persistent + `J·brot` + max(outer temp, inner temp, ANGLES temp) | |

Constants (from the packaged files, computed with the official loaders): `ecore = −21021.2140122`,
`β₁ = 4.955104996915907`, `η = 113`, `E_upper = −22140.27335` ⇒ **`const = −559.1324731485`**.

Public `(9,127,45)` decomposition (reproduced bit-exactly by `code/ref.py::metrics`):

| | value |
|---|---:|
| `Λ₁ = Σ\|λ(h1')\|` | 13.889147 (62 negative eigenvalues summing to −12.981, 14 positive summing to **0.908**) |
| `Λ₂` | 268.542546 (= ¼‖W‖² = 268.542496 + 5·10⁻⁵) |
| `E_gap` | −559.132473 + 25.962380 (2Σ\|λ₋\|) + 537.084992 (½‖W‖²) = 3.914898050 |
| `Σ‖X_rc‖_*` vs `Σ‖w_rc‖₁` | 437.6330 vs 437.6331 (L1 already equals the nuclear norm) |
| over-centering `−w_B/Tr X` | median 0.466, range 0 … 0.75 (W over-centres the squares) |

## 2. Theorem: universal lower bound on `λ_eff`

For any submission the verifier accepts:

* (i) `‖w_rc‖₁ ≥ |Σ_b w_b^rc|` and `|a| + |W + a| ≥ |W|` ⇒ `‖w_rc‖₁ + |w_B^rc| ≥ |W_rc|` ⇒ **`Λ₂ ≥ ¼‖W‖²`**.
* (ii) `Σ|λ_j| = Σ_{λ>0}λ + Σ_{λ<0}|λ| ≥ ½(Σ|λ| − Σλ)` ⇒ **`Λ₁ ≥ ½ neg`**, `neg := Σ|λ| − Σλ`.
* Adding: `2Λ ≥ neg + ½‖W‖² = E_gap − const`.
* Hence `λ_eff² = E_gap (2Λ − E_gap) ≥ E_gap·(−const) > 3.914898 × 559.1324731 = 2188.9466`.

**`λ_eff > 46.786180` for every shape, brot, tree and factorization.** Equality needs
`Σ_{λ>0} λ(h1') = 0`, every copy `X_rc` semidefinite with `W_rc` over-centring it
(`w_B` between 0 and `−W`), and `E_gap → floor`. The public solution satisfies all but the first
(slack 0.908 Ha ⇒ 0.0759 in `λ_eff`). Consequences:

* `λ_eff` is a ~constant of the competition (46.786–46.86 for every good entry); the score
  race is purely `T_total × Q_total`.
* `λ_eff ≈ √(2 E_floor Λ)` is very insensitive to `Λ` once at the floor: +10 Ha of `Λ` costs
  +0.83 (+1.8 %) in `λ_eff`. Cheaper shapes may therefore spend a lot of `Λ` (§5).
* `E_gap` is expensive: +1 Ha of `E_gap` costs as much as +71 Ha of `Λ`. The SOS tightness
  (`E_gap` at the floor) is non-negotiable.

Exact-factorization structure (`code/a2_centered.py`): for `G = Σ x xᵀ` exactly,
`Σ(Tr X_rc)² = dᵀGd = 521.849` and `Σ Tr X_rc X_rc = unpack(G d)` are fixed. With perfect
centring (`w_B = 0`) `h1' = h + unpack(Gd)` is negative definite (eigenvalues −3.97 … −1.91) and
`E_gap = 174.65 Ha` (λ_eff ≈ 312). The SOS gap is closed only by over-centring:
`E_gap = const − 2 Tr h_c + ½‖t − δ‖²` (t = Tr X, δ = −w_B), which requires `‖t − δ‖ = 13.43` vs
`‖t‖ = 22.84` (δ ≈ 0.41 t), while `h1' = h_c + Σ δ X` must stay ⪯ 0.

## 3. Fixed-word analysis (reuse the certified loaders unchanged?)

The circuits only load words; `w`, `W` live in `submission.npz`. Any (w, W) refit that keeps the
gates passes with the same loaders. `code/kkt.py` (split L1 variables, exact kinks):

| | value |
|---|---:|
| ‖∇λ_eff²‖ | 5.29·10⁵ |
| projected KKT residual | 1.04·10³ (**0.20 %**) |
| multipliers (e1, e2, −E_gap) | 97.7, 4,329, 554.6 |

`code/wrefit.py` / `code/fw.py` (PHR augmented Lagrangian, exact official formulas) oscillate
around 46.860–46.864 without a feasible improvement. **Fixed-word gain: ≈ 0.**

`code/p2_prune_e2.py` — minimum `e2` with the public words, all weights free (Λ ignored):

| words kept | min e2 |
|---|---:|
| all (9,127,45) | **19.59 mHa** |
| drop 1 copy/ρ → C = 44 | 20.64 mHa |
| drop 2 copies/ρ → C = 43 | 22.20 mHa |
| drop 5 copies/ρ → C = 40 | 29.03 mHa |
| drop 16 vectors/ρ → B = 111 | 228.5 mHa |
| drop 32 vectors/ρ → B = 95 | 513.9 mHa |

(1,500 L-BFGS iterations each, still creeping down by ≲ 0.1 mHa per 300 iterations.)

C = 44 is the only near miss (−81 T, −0.61 % score with unchanged loaders). `code/p4_copy_polish.py`
adds exact single-word moves (weights refit after each sweep): 20.64 → 20.45 mHa after 1,476 changed
words, **20.32 mHa after 5,760 changed words (plateau)**. It does not reach 20 mHa even with Λ
unconstrained, and any word change forces a full recompilation of the table-specific loaders.

## 4. Continuous (pre-quantization) floors

| quantity | e2 |
|---|---:|
| best rank-405 PSD approximation of G (no structure) | 3.895 mHa |
| rank 390 / 375 / 360 / 345 / 330 / 300 / 250 | 4.64 / 5.56 / 6.68 / 8.06 / 9.97 / 16.70 / 36.86 mHa |
| (9,127,45) near the public basin, continuous angles (LM-CG, Λ free, 1,590 s) | **14.31 mHa** |
| (9,111,45) from the pruned public basin, continuous (LM-CG, ~2,400 s) | 31.02 mHa |
| (9,95,45) from the pruned public basin, continuous (LM-CG, 1,580 s) | 55.9 mHa |
| public 7-bit words, weights free | 19.59 mHa |

* 7-bit quantization of the public basin costs `√(19.59² − 14.31²) = 13.4 mHa` in quadrature;
  the group/B structure costs `√(14.31² − 3.9²) = 13.8 mHa`. Both are needed; neither has slack.
* SOS structure vs e2: the e2-optimal continuous (9,127,45) point (14.31 mHa) has, after optimal
  `W` (W-only optimum started from the public W), **λ_eff = 48.51** (Λ = 290.40, E_gap 4.081 > floor): the triangle-tight,
  over-centred structure that puts the public point at the bound costs ≈ 6 mHa of e2. The
  public 7-bit point (20 mHa, 46.862) and this one bracket the continuous Pareto front.
* Removing vectors is far more harmful than removing copies: the continuous floors of
  B = 111 / 95 near this basin (31.0 / 55.9 mHa) are 2–4× the 14.5 mHa a 7-bit QAT would need.
* "Orbital rotations" add no freedom: the verifier compares with the FCIDUMP in its own basis and
  the u's are already arbitrary unit vectors; a different Givens *tree* changes only the
  quantization grid (would need a full new QAT). "L1 instead of L2 DF": the public weights already
  satisfy ‖w_rc‖₁ = ‖X_rc‖_* exactly, and Λ₂ = ¼‖W‖² is the theorem's lower limit.

## 5. `T × Q` — the only lever left

Heuristic part from the official `SpinFreeData_V1` (`code/a4_shapes.py`). ANGLES modelled from the
certified public loaders (3,398 CCX/pass at 1,219 rows), row scaling exponent α = 0.5…1:

| shape (brot 7, J 5) | rows | T_heur | Q | score @ λ_eff 46.862 (α=0.5 / 1) | max Λ for 230M (α=0.5 / 1) |
|---|---:|---:|---:|---:|---:|
| (9,127,45) public | 1219 | 6422 | 405 | 250.87M | impossible (needs λ_eff 42.96 < floor) |
| (9,127,44) | 1219 | 6341 | 405 | 249.33M | impossible |
| (9,127,40) | 1219 | 6024 | 405 | 243.31M | impossible (λ_eff 44.30) |
| (9,111,45) | 1075 | 5985 | 405 | 234.7M / 227.3M | impossible / 289.1 |
| (9,111,40) | 1075 | 5632 | 405 | 228.0M / 220.6M | 287.3 / 306.8 |
| (9,95,45) | 931 | 5548 | 405 | 218.0M / 203.8M | 314.1 / 359.2 |
| (9,79,45) | 787 | 5111 | 404 | 200.1M / 179.8M | 372.3 / 460.7 |
| (9,63,45) | 643 | 4649 | 386 | 173.4M / 148.9M | 495.5 / 670.8 |

(Λ budget from `λ_eff,max = 230M/(T·Q)`, `Λ = (λ_eff²/E_floor + E_floor)/2`; the floor Λ is 281.52.)

* brot 8 is ruled out by the cost model (inner QROAM block jumps to k₂ = 5: temp 574, Q ≈ 700).
* brot 6 would save 300 T and 5 Q (−3.5 %) but doubles the quantization error.
* Q = 405 is pinned by the inner QROAM temp `(2^k₂−1)·b₂ = 15·18`; B ≤ 64 lowers b₂ to 17 (Q ≈ 386–388).
* For (9,127,45) the heuristic T and Q are fixed: **only the loaders (ANGLES) can still move**.
  230M needs ANGLES ≤ 5,696 T (2,848/pass) at λ_eff 46.862, or ≤ 5,716 (2,858/pass) even at the λ_eff floor (vs 3,398/pass certified; 243.996M needs 3,217/pass).

Feasibility, not `λ_eff`, is the wall: a reduced shape must still reach `e2 ≤ 20 mHa` at 7 bits.
From §3–4 the public basin spends 13.4 mHa (quadrature) on 7-bit quantization, so a cheaper
shape needs a continuous floor ≲ 14.5 mHa — and fixed-word pruning of every kind is infeasible.

## 6. Recommendations

1. Stop spending effort on `λ_eff`/SOS/shift refits: the ceiling is −0.162 % for anyone.
2. Put the effort into ANGLES Toffolis (loader compilation) for the existing words — the only
   lever for (9,127,45). Every −100 CCX/pass = −1.5 % score.
3. Factorization-side, the only plausible small win is a C reduction (−0.6 % score per copy per ρ;
   words unchanged → loaders reusable *if* e2 could be held by the weights alone, which §3 shows it
   cannot: C = 44 is still 20.32 mHa after 5,760 word changes, and any word change forces a
   recompilation of the table-specific loaders).
4. The Λ-insensitivity of `λ_eff` cannot be cashed in as loader-friendly word edits either: the
   binding budget is `e2`, not `Λ`. With every weight free the public words have only
   `20 − 19.59 = 0.41 mHa` of e2 headroom, so beyond the zero-amplitude ("dead") positions and the
   exact sign gauge (both already exploited by the loader teams) almost no live word can be
   changed for free.
5. A genuinely cheaper shape (B ≤ 111) needs a 7-bit QAT better than the public one (13.4 mHa
   quantization cost) on a basin whose continuous floor is ≲ 14.5 mHa — not achieved by any run
   here or by the sibling agents (B = 111 near this basin: 31.0 mHa even unquantized).
