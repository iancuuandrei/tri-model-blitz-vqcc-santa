# InvSqrt Clean-Sheet Numerical Architecture · `neon_approx`

**Date:** 29 December 2026  
**Baseline:** Frozen `key13` (`Q = 36`, `1,424.0` expected products, `33` fine rotations + `1` T = `239.0315` equiv., expected score **59,869.135**, SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`).  
**Targets:** Beat public comparator `58,523.211` (`>37.39` net equiv. saved at `Q36`); sub-55k (`>135.25` net equiv. saved at `Q36`).

---

## Executive Verdict

We derived and tested a genuinely new numerical representation of the inverse-square-root recurrence—the **$\alpha$-Parametric Continued Root** with **Triple-Residual Continued Root & $\frac{4}{3}$-Scaled Phase Synthesis (`TRCR-3/4`, $\alpha = 3$)**—paired with smaller odd divisors ($m \in \{5, 6, 7\}$) and piecewise-linear cubic-only correction.

- **Numerical validity (MEASURED across all 3,133,449 legal inputs $x \in [4, 3133452]$ + $x \in \{1, 2, 3\}$):** **PASSES.** Setting $\alpha = 3$ makes the $\delta^2$ quadratic term **identically zero** (eliminating `FIVE`'s folded squaring triangle completely), while absorbing $1/3$ into 34 arbitrary phase rotations eliminates dividing by $3d$. In bit-exact finite-precision integer arithmetic, `TRCR-3/4` passes all legal $x$ with **0 failures** and `65.57M` ticks slack (`C_rot = 242.44` at $m=7$ using only 7 reachable segments, `|h| <= 26`; and `17.40M` ticks slack at $m=6$).
- **Global $Q \times C$ viability (PROJECTED via `key13`'s exact `NW.plan(L, C)` pebbling planner + PROVED reversible `3*Delta` primitive):** **FALSIFIED for sub-55k and strictly worse than `key13` (`+4,178` to `+8,054` points).** Despite killing the quadratic triangle and allowing 7–8 bit divisors ($m = 5, 6$), `TRCR-3/4` hits four compounding structural barriers: (1) $3\Delta$ + cell-escape $q \to q'$ adds **+3 live wires** during `DIV1*`, breaking `NW.plan`'s $Q = 36$ pebbling bound; (2) `MUL3` (`+31..36 T`) + $q \to q'$ (`+38..50 T`) + wider `DIV1*` (`+50..70 T`) overwhelm the `HO` savings; (3) non-dyadic $\frac{3}{4}$ scaling tightens worst-case tolerance from `1.00` to `0.75` ULP (halving post-rounding margin to `0.25` ULP and forcing `num_shift = 26` + 34 rotations); and (4) in-place upper-word carry lifting + reverse recovery imposes an irreducible `~42 T` floor in `HO*`.
- **Companion scoped obstructions (PROVED):** We also establish why (a) **unequal odd centers** with power-of-2 widths on $M = 2^m$ bins are strictly worse than uniform centers in $\max |\varepsilon|$, (b) **radix-4 digit recurrence** strictly loses to radix-2 frame-XOR division (`>= 46..52 T` + `+11..12 Q` vs `36.5 T` + `0 Q` per 2 quotient bits), and (c) **in-place $\alpha = 1$ center-width scaling** ($m \in \{6, 7, 8\}$) is flat-to-U-shaped with minimum at $m \in \{6, 7\}$ (within `~1 T`, nowhere near the `135.25 T` sub-55k threshold).

No candidate circuit was emitted for submission; no upstream files, other lanes, or official salt runs were touched.

---

## 1. Derivation: The $\alpha$-Parametric Continued Root and `TRCR-3/4`

After normalization $N = 4^k x \in [2^{20}, 2^{22})$ and $m$-bit root centering (`ROOT + CENTRE`), we have $q \in [2^m, 2^{m+1}-1]$, odd divisor $d = 2q + 1$, center $c = 2^{9-m} d$, and exact residual $\Delta = N - c^2$ on $22 - m$ signed bits. Write $\delta = \Delta / c^2$, so $|\delta| \le 2 / (2^{m+1}+1) \approx 2^{-m}$.

The exact `MAIN` numerator satisfies:
$$\frac{1}{\sqrt{N}} = \frac{1}{c\sqrt{1+\delta}} = \frac{1}{c}\left(1 - \frac{1}{2}\delta + \frac{3}{8}\delta^2 - \frac{5}{16}\delta^3 + \frac{35}{128}\delta^4 - \cdots\right).$$

Consider replacing `DIV1` (which solves $2 c S + S^2 = \Delta$ in `key13`) by the **$\alpha$-parametric quadratic recurrence**
$$2 c \tilde{S} + \alpha \tilde{S}^2 = \Delta \iff 2\tilde{\varepsilon} + \alpha\tilde{\varepsilon}^2 = \delta, \qquad \tilde{\varepsilon} = \frac{\tilde{S}}{c}.$$
Expanding $-\tilde{\varepsilon} = -\frac{\sqrt{1+\alpha\delta}-1}{\alpha}$ in powers of $\delta$:
$$-\tilde{\varepsilon} = -\frac{1}{2}\delta + \frac{\alpha}{8}\delta^2 - \frac{\alpha^2}{16}\delta^3 + \frac{5\alpha^3}{128}\delta^4 - \cdots$$

Setting **$\alpha = 3$** makes the $\delta^2$ coefficient $\frac{3}{8}$ match $(1+\delta)^{-1/2}$ **identically**. Substituting $W = 3\tilde{S}$ converts the recurrence into an **ordinary continued square root** on the tripled residual $3\Delta$:
$$(c + W)^2 = c^2 + 3\Delta, \qquad W = \sqrt{c^2 + 3\Delta} - c, \qquad u \equiv -\frac{W}{c} = -3\tilde{\varepsilon}.$$
Because $\delta = 2(-u/3) + 3(-u/3)^2 = -\frac{2}{3}u + \frac{1}{3}u^2$ depends **only on $u$** (zero dependence on $d$), we obtain the exact single-variable identity:
$$\frac{3}{\sqrt{1+\delta}} = \frac{3}{\sqrt{1 - \frac{2}{3}u + \frac{1}{3}u^2}} = 3 + u + h_3(u), \qquad h_3(u) = -\frac{2}{9}u^3 - \frac{5}{27}u^4 + O(u^5).$$

### Absorbing $1/3$ into Synthesized Phase Rotations (`TRCR-3/4`)
Dividing $W$ by $3d$ in `DIV2` would widen the divisor by 2 bits (`+58 T`) and require $d \leftrightarrow 3d$ (`+32 T`). Instead, we divide **both `DIV2*` and `MAIN*` by the exact same $(m+2)$-bit odd divisor $d$**, producing a $\frac{3}{4}$-scaled 25-bit quotient:
$$\hat{Y} \approx \frac{3}{4}\cdot\frac{2^{35}}{\sqrt{N}} = \frac{2^{24+m}\bigl(3 + u + h_3(u)\bigr)}{d} \in \bigl[0.75\cdot 2^{24},\, 1.5\cdot 2^{24}\bigr),$$
and absorb the constant factor $\frac{4}{3}$ into the bit-decomposed rotation angles $a_j \approx \frac{4}{3}\cdot 2^{j-35}$ turns (under the official mixed-fallback verifier, arbitrary non-Clifford angles have zero angle-dependent surcharge at fixed $R, m$). Because $\max_{x \ge 4}(\hat{Y} \ll k) = 0.75\cdot 2^{34} < 2^{34}$, **only bits `0..33` are live** (`34` arbitrary rotations, zero T/S/Z gates, and a 2-bit shorter output span than `key13`'s `0..35`).

**Key trade-off discovered by derivation:**
- **Gain:** $h_3(u)$ starts at **cubic** order ($-\frac{2}{9}u^3$). At $m = 7$, $|h_3(u)| \le 26$ in units of $2^{-26}$ (only 5 magnitude bits, vs `2048` in `key13`). At $m = 6$ ($d$ shrinks to 8 bits, saving ~75 T across `ROOT+CENTRE+MAIN`) and $m = 5$ ($d$ shrinks to 7 bits, saving ~130 T), $h_3(u)$ remains purely 1D with no squaring triangle.
- **Hidden costs (must all be priced):**
  1. In-place $\Delta \mapsto 3\Delta$ before `DIV1*` (and inverse).
  2. $|W| \le 3\cdot 2^{9-m}$ causes $c + W$ to escape the $[2^{10-m} q, 2^{10-m}(q+1))$ cell by $k_{\text{adj}} \in \{-2,-1,0,+1\}$, requiring `q -> q'` adjustments plus 1 temporary MSB qubit for $q' \in [2^m-1, 2^{m+1}]$.
  3. At $N \approx 2^{22}$, $\text{tol}_{\hat{Y}} = 2^{-24}\hat{Y} = \mathbf{0.75\text{ ULP}}$ (vs `1.00 ULP` in `key13`), halving the post-rounding margin from `0.50` to `0.25` ULP.

---

## 2. Full-Domain Numerical Verification (All 3,133,452 Legal Inputs)

All scripts below run single-threaded (`OPENBLAS/MKL/OMP_NUM_THREADS=1`, `-B`, `<100 MiB` RAM) against the exact 64-bit fixed-point target and tolerance from `verify_submission_invsqrt.py` (`r = isqrt(2^130 // x)`, `tol = r >> 25`).

### 2.1 Ideal Continuous + Quantized Table Screen (`exp_trcr_sweep.py` → `trcr_ideal_sweep.json`)
Status: **MEASURED** over all $3,133,449$ inputs $x \in [4, 3133452]$.

| Config ($m$, `y_bits`, table bits) | `n_rot` | $\max |h|$ | Failing $x$ | Min slack (ticks) | Worst ratio | Nominal `C_rot` |
|---|---:|---:|---:|---:|---:|---:|
| $m=7$, 25b, **no HO table** | 34 | 0 | 104,867 | $-5.50\times 10^{11}$ | 2.2649 | infeasible |
| $m=7$, 25b, 3-bit signed table | 34 | 38 | 557 | $-1.83\times 10^{11}$ | 1.3333 | infeasible |
| **$m=7$, 25b, 4-bit signed table** | **34** | **47** | **0** | **150,917,879** | **0.8448** | **236.7199** |
| $m=7$, 26b, 4-bit signed table | 35 | 47 | 0 | 315,002,336 | 0.6667 | 238.6853 |
| $m=6$, 25b, 6-bit signed table | 34 | 442 | 1,135 | $-1.52\times 10^9$ | 1.3334 | infeasible |

Notice the dramatic ideal promise: at $m=7$ with a 4-bit table, `min_slack = 150.9M` ticks is **4× larger** than `key13`'s `37.8M`, making 34 rotations **2.31 T cheaper** than `key13`'s `239.03`!

### 2.2 Bit-Exact Finite-Precision Integer Recurrences + Minimax LP (`exp_trcr_pass.py`, `exp_trcr_pwl_and_lp.py`)
Status: **MEASURED** over all $3,133,449$ inputs $x \in [4, 3133452]$ with bit-exact tapered non-restoring `DIV1*`, `DIV2*`, `MAIN*` (bias-centered via free `+0.5` ULP X gates and `main_rnd = round(d/2^(sh+1))`) and HiGHS cutting-plane minimax LP on the 34 rotation angles.

| Config ($m$, `F1`, `r1`, `r2`, `F2`, `HO`, adapt) | `num_shift` / `tail` | Nominal fails | **LP fails** | **LP min slack (ticks)** | Worst $x$ | **LP `C_rot`** | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| $m=7$, `F1=4, r1=18, r2=18, F2=1`, 3b mag | 25 / 6 | 6,968 | — | $-5.93\times 10^9$ | 1,440,214 | — | `trcr_centered_sweep.json` |
| $m=7$, `F1=5, r1=18, r2=19, F2=1`, 4b mag, no adapt | 26 / 5 | 458 | **0** | 752,602 | 811 | 273.1227 | `trcr_pass_results.json` |
| **$m=7$, `F1=5, r1=18, r2=19, F2=2`, PWL(2,3,3), no adapt** | **26 / 5** | 9 | **0** | **65,567,184** | 811 | **242.4448** | `trcr_pwl_lp_results.json` |
| **$m=7$, `F1=4, r1=18, r2=19, F2=1`, PWL(2,3,3), adapt** | **26 / 5** | 18 | **0** | **11,137,583** | 1,279 | **254.6187** | `trcr_pwl_lp_results.json` |
| **$m=6$, `F1=5, r1=19, r2=20, F2=1`, 7b mag, no adapt** | **26 / 4** | 278 | **0** | **17,403,104** | 994 | **251.5537** | `trcr_pass_results.json` |
| $m=6$, `F1=4, r1=19, r2=20, F2=1`, 7b mag, adapt | 26 / 4 | 3 | (near-0) | $-16.3\text{M}$ (nom) | 3,037,484 | — | `trcr_pass_results.json` |
| $m=6$, `F1=5, r1=19, r2=20, F2=2`, PWL(3,4,4), no adapt | 26 / 4 | 489 | 1,148 | $-156.8\text{M}$ | 3,022,119 | infeasible | `trcr_pwl_lp_results.json` |
| $m=5$, `F1=5, r1=20, r2=21, F2=2`, PWL(4,4,5), no adapt | 26 / 3 | 81,223 | $>2.6\text{M}$ | $-2.11\times 10^{10}$ | 3,086,698 | infeasible | `trcr_pwl_lp_results.json` |

- **Small inputs $x \in \{1, 2, 3\}$ (`verify_unequal_and_radix4.py` → `scoped_obstructions_proof.json`):** **MEASURED PASS** at $k = 8$ using exact 22-bit `SMALL_N` constants (`1048576`, `1527887`, `1600561`) with eighth-turn offsets `(6, 4, 3)`, giving error ratios `(0.000, 0.420, 0.854) < 1.0`.
- **Critical finite-precision lesson:** At `num_shift = 25` (same 20-bit `U` width as `key13`), `TRCR-3/4` fails on `6,968` inputs because the `0.75` ULP tolerance ceiling leaves only `0.25` ULP after `MAIN` rounding; passing requires `num_shift = 26` (`rows2 = 19` at $m=7$, `20` at $m=6$) and either `F1 = 5` or adaptive carry-in at `F1 = 4`.

---

## 3. Proved Reversible Primitive: In-Place $\Delta \mapsto 3\Delta$

Status: **PROVED** by exhaustive bit-exact reversible simulation with random HMR measurement outcomes and full Z/CZ phase-debt verification (`verify_mul3_inplace.py` → `mul3_inplace_proof.json`).

Right after `CENTRE`, only 26 data wires are live ($m$ bits of $q$, $22 - m$ of $\Delta$, 4 of $k$), leaving 10 free ancillas at $Q = 36$ (8 after sign-extending $\Delta$ by 2 bits to $3\Delta$). Because $x_{n-1} = x_{n} = x_{n+1}$ after sign extension, the top carry $\operatorname{maj}(x_n, x_{n-1}, c_n) = x_{n-1}$ costs **0 ANDs**. Partitioning the carry chain into 3 blocks of 5 bits (`HMR`-measuring carries and block-boundary copies `x5_copy`, `x10_copy` forward, and restoring $x$ in ascending order reverse with a single midpoint checkpoint `c_mid` repaid at probability $1/2$) gives:

| Input width | Tested inputs | Forward ANDs | Reverse expected ANDs | **Round-trip expected T** | Peak ancillas | Peak live qubits | Residual phase / dirt |
|---:|---:|---:|---:|---:|---:|---:|---|
| 15-bit signed ($m=7$) | 32,768 (100%) | 14 | 17.0 | **31.0** | 8 | **36** | 0 / 0 |
| 16-bit signed ($m=6$) | 65,536 (100%) | 15 | 18.5 | **33.5** | 8 | **36** | 0 / 0 |

---

## 4. Calibrated Global $Q \times C$ Budget & Sharp Scoped Obstruction

Status: **PROJECTED (calibrated)** via `budget_trcr_complete.py` → `trcr_complete_budget.json`, calling `key13`'s own `vendor/invsqrt_fc_narrow.py` `NW.plan(L, C)` carry-pebble planner directly.

### Calibration check against frozen `key13` (`output/stages.json`)
- Actual `key13`: `DIV1_fwd = 149.0`, `DIV1_rev = 172.5`, `DIV2_fwd = 122.0`, `DIV2_rev = 121.0`, `MAIN = 415.25`, total arithmetic = `1424.0`, `C = 1663.0315`, score = `59,869.14`.
- Our static `NW.plan` model on `key13`: `DIV1_fwd = 149.0` (**exact**), `DIV2_fwd = 123.0` (`+1.0 T`), total static arithmetic = `1451.75` (`+27.75 T` above actual `key13`, because our model omits `key13`'s 6 post-emission affine rewrites and row-5/6/7 mid-adder freeing). All comparisons below are therefore reported against both actual `key13` (`59,869`) and our matched static baseline (`60,868`).

### Stage-by-Stage Global $Q \times C$ Comparison Across the 2D $(\alpha, m)$ Landscape

| Architecture | $Q$ | `NORM` | `ROOT+C` | `MUL3` | `DIV1` | `FOLD` | `DIV2` | `HO` | `MAIN` | `END` | `PHASE` | **Total $C$** | **$Q \times C$** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`key13` actual ($\alpha=1, m=7$)** | **36** | 94.75 | 88.0 | 0 | 321.5 | 10.0 | 243.0 | 119.0 | 415.25 | 132.5 | 239.03 | **1663.03** | **59,869** |
| $\alpha=1$ static model ($m=7$) | 36 | 94.75 | 88.0 | 0 | 337.0 | 10.0 | 253.0 | 119.0 | 417.50 | 132.5 | 239.03 | 1690.78 | 60,868 |
| $\alpha=1$ in-place folded ($m=6$) | 36 | 94.75 | 70.0 | 0 | 360.0 | 10.0 | 241.5 | 182.0 | 363.25 | 129.5 | 239.03 | 1690.03 | 60,841 |
| $\alpha=1$ in-place folded ($m=8$) | 36 | 94.75 | 108.0 | 0 | 312.0 | 10.0 | 262.5 | 75.0 | 469.25 | 135.5 | 239.03 | 1706.03 | 61,417 |
| `TRCR-3/4` ($m=7$, `F1=4, F2=1`, adapt) | 36 | 94.75 | 88.0 | 31.0 | 460.5 | 10.0 | 276.0 | 89.0 | 425.75 | 130.5 | 254.62 | 1860.12 | 66,964 |
| `TRCR-3/4` ($m=7$, `F1=4, F2=1`, adapt) | 37 | 94.75 | 88.0 | 31.0 | 427.5 | 10.0 | 269.0 | 88.5 | 409.75 | 130.5 | 254.62 | 1803.62 | 66,734 |
| `TRCR-3/4` ($m=7$, `F1=5, F2=2`) | 38 | 94.75 | 88.0 | 31.0 | 427.5 | 10.0 | 278.5 | 88.0 | 396.75 | 130.5 | 242.44 | 1787.44 | 67,923 |
| `TRCR-3/4` ($m=6$, `F1=4, F2=1`, adapt) | 37 | 94.75 | 70.0 | 33.5 | 438.5 | 10.0 | 255.5 | 127.5 | 362.25 | 127.5 | 251.55* | 1771.05 | 65,529 |
| `TRCR-3/4` ($m=6$, `F1=5, F2=2`) | 38 | 94.75 | 70.0 | 33.5 | 435.5 | 10.0 | 265.0 | 126.5 | 349.25 | 127.5 | 251.55* | 1763.55 | 67,015 |
| `TRCR-3/4` ($m=5$, `F1=4, F2=1`, adapt) | 37 | 94.75 | 54.0 | 36.0 | 444.5 | 10.0 | 236.5 | 174.0 | 311.75 | 124.5 | 245.00† | 1731.00 | 64,047 |

*\*Optimistic floor using measured `m=6` `ho_mag_bits=7` LP `C_rot = 251.55` (PWL(3,4,4) failed LP; a passing 6-bit PWL or 7-bit table costs even more in `HO`). †Optimistic placeholder (`m=5` PWL(4,4,5) did not pass LP).*

### Why the Entire $\alpha$-Parametric Family Has a Unique Sweet Spot at $(\alpha = 1, m = 7)$
1. **$\alpha = 0$ (`DD7`, dossier `#64`):** Saves 63 T in `DIV1`, but introduces a factor of $3/8$ in $\delta^2$ that blows up `HO` (dossier cut floor `62,308`).
2. **$\alpha = 1$ (`key13`):** The **only** nonzero $\alpha$ where $4 + S \in [0, 8)$ stays strictly inside the $[8q, 8q+8)$ cell (zero $q \to q'$ adjustments, zero extra $q'$ MSB wire, `C = 5` clean wires in `DIV1` at `Q = 36`), uses pure power-of-2 scaling (`1.00 ULP` tolerance, 33 rotations + 1 T), and has clean coefficient $1$ in $\varepsilon^2$. Varying $m \in \{6, 7, 8\}$ at $\alpha = 1$ is flat-to-U-shaped (`m=6`: `-0.75 T`, `m=7`: `0 T`, `m=8`: `+15.25 T`), confirming $m = 7$ is already optimal up to `< 1 T`.
3. **$\alpha = 2$ (Double-residual):** Saves `~30 T` in `HO` (halves $\delta^2$, eliminates $\delta^3$), zero `MUL2` cost, dyadic scaling—**but** $4 + W_2 \in (-4.05, +12.05)$ still escapes $[0, 8)$, costing `+2` live wires (`C = 3` at `F1 = 5`, breaking `NW.plan` at `Q = 36`) and `+45 T` in `DIV1*` ($q \pm 1$ adjustments + wider rows).
4. **$\alpha = 3$ (`TRCR-3/4`):** Eliminates $\delta^2$ completely and drops `MAIN` by up to `-104 T` at $m = 5$, **but** pays:
   - **Cell-escape width barrier:** `28 + 1(q' MSB) + F1 = 33..34` live wires in `DIV1*` ($C = 2\text{--}3$ at $Q = 36$), making `NW.plan(L >= 11, C <= 3)` infeasible at `Q = 36` (`F1 = 5` requires `Q = 38`, `F1 = 4` requires `Q = 37` for $m \le 6$).
   - **Front-end inflation:** `MUL3` (`+31..36 T`) + $q \to q'$ (`+38..50 T`) + wider `DIV1*` (`+50..70 T`) = `+120..155 T`.
   - **$\frac{3}{4}$ tolerance compression:** `0.75 ULP` ceiling forces `num_shift = 26` (`+1` row in `DIV2*`, `+1` full row in `MAIN*`) and 34 rotations (`+3.4..15.6 T`).
   - **In-place lift floor:** Even a 6-bit cubic correction in `HO*` still spends `~42 T` propagating and recovering a 1-bit carry across the upper 15 bits of `2P`.

---

## 5. Companion Scoped Obstructions (`verify_unequal_and_radix4.py` → `scoped_obstructions_proof.json`)

1. **Unequal Odd Centers Minimax Obstruction (PROVED):** For any partition of $\sqrt{N} \in [1024, 2048]$ into $M = 2^m$ bins with power-of-2 bin widths in $\{w/2, w, 2w\}$ ($w = 1024/M$), bin count and total length force $n_{w/2} = 2 n_{2w}$. Thus any unequal partition ($n_{2w} \ge 1$) places at least one bin of width $2w$ inside $[1024, 2048]$, giving $\max|\varepsilon| \ge \frac{w}{2048 - w} > \frac{w/2}{1024 + w/2} = \max|\varepsilon|_{\text{uniform}}$. Verified exhaustively for $m \in \{5, 6, 7\}$ (e.g. $m = 6$: uniform `0.007752` vs best unequal `0.007874`). Non-power-of-2 geometric centers reach $\frac{2^{1/M}-1}{2^{1/M}+1} \approx \frac{\ln 2}{2M}$ (`0.005415` at $M=64$), but lose `ROOT` binary prefix alignment and require an explicit 9-bit divisor lookup (giving back the divisor-width savings).
2. **Base-4 Digit Recurrence Controlled-Mux Barrier (PROVED within reversible adder model):** For 9-bit odd $d$, two radix-2 non-restoring frame-XOR rows cost `16.0 fwd + 20.5 rev = 36.5 T` and `0` extra quotient qubits (sign control is CNOT-only; digit selection is the MSB wire). In contrast, per 2 quotient bits:
   - Radix-4 SRT ($q_k \in \{-2,-1,0,+1,+2\}$) requires a PD-plot comparator (`>= 6 T`), quantum-controlled addend gating for $\{0, d, 2d\}$ (`>= 8 T`), and a 9-bit adder (`9 T`) = `>= 23 T` forward (`>= 46 T` round-trip) **plus +12 extra qubits** for the redundant 3-bit-per-step quotient.
   - Radix-4 odd-digit ($q_k \in \{-3,-1,+1,+3\}$) avoids redundant quotient bits but requires storing `3d` (**+11 qubits**), a comparator $|R| \ge d/2$ (`>= 6 T`), a 10-bit controlled mux between $d$ and $3d$ (`10 T`), and an 11-bit adder (`10 T`) = `>= 26 T` forward (`>= 52 T` round-trip).
3. **Reciprocal-Square Centering Dual ($y_0 = p^*/2^{19}$, $N_0(p) = \lfloor 2^{38}/(p^*)^2 \rfloor$):** Eliminates all divisions in $\frac{1}{\sqrt{N}} = y_0(1 - \frac{1}{2}\delta + \cdots)$ with $\delta = \Delta(p^*)^2/2^{38}$, but finding $(p, \Delta)$ requires a 127-threshold comparison tree (`~420 T` vs `88 T` for `ROOT+CENTRE`), and each multiplication by $p^*$ expands the word by 9 bits (unlike division, which preserves width), forcing either `Q >= 44` or high-debt truncation.

---

## 6. Epistemic Ledger & Next Decisive Test

| Claim | Status | Artifact |
|---|---|---|
| Algebraic identity $(c+W)^2 = c^2 + 3\Delta \implies \delta^2$ cancels identically | **PROVED** | Section 1 |
| Ideal TRCR-3/4 ($m=7$, 4-bit table) passes all 3,133,449 $x \ge 4$, `150.9M` slack, `C_rot = 236.72` | **MEASURED** | `trcr_ideal_sweep.json` |
| Bit-exact integer TRCR-3/4 passes all 3,133,449 $x \ge 4$ (`m=7` PWL `65.57M` slack; `m=6` `17.40M` slack) + $x \in \{1,2,3\}$ | **MEASURED** | `trcr_pass_results.json`, `trcr_pwl_lp_results.json`, `scoped_obstructions_proof.json` |
| In-place $\Delta \mapsto 3\Delta$ costs `31.0 T` (15b) / `33.5 T` (16b) round-trip at peak `Q = 36` | **PROVED** (100% exhaustive) | `mul3_inplace_proof.json` |
| Unequal power-of-2 odd centers strictly lose to uniform; radix-4 loses to radix-2 | **PROVED** (scoped) | `scoped_obstructions_proof.json` |
| Global `TRCR-3/4` $Q \times C$ is `64,047..67,923` (`+4,178..+8,054` vs `key13`); $\alpha=1$ optimal at $m \in \{6,7\}$ | **PROJECTED** (`NW.plan`-calibrated) | `trcr_complete_budget.json` |
| Whether a non-continued-root architecture with $Q \le 33$ exists at $C \le 1666$ | **UNKNOWN** | Outside this family |

### Next Decisive Test
Our obstruction rules out altering the 55k frontier by changing $(\alpha, m)$, bin uniformity, or radix within the 3-division in-place continued-root pipeline at `Q = 36`. The next decisive numerical-architecture test is **width-first rather than `HO`-first**:
1. **Test whether an in-place folded $(\alpha = 1, m = 6)$ pipeline can achieve `Q = 35` (or `Q = 34`)** by exploiting the 1 fewer $q$ bit at the `MAIN`/`END` bottleneck (where `key13` sits at 34 live data bits + 2 free), while simultaneously checking whether `m = 6`'s `+55 T` saving in `MAIN` + `-18 T` in `ROOT+CENTRE` can be paired with a compressed `HO` (e.g. quadratic-plus-cubic table fusion) to stay within `Q = 35`'s `+9.06 T` headroom vs the public comparator (and `-91.6 T` for sub-55k).
2. **Coordinate with `neon_width` and `neon_phase`:** Any genuine sub-55k breakthrough must either drop peak width to $Q \le 33\text{--}34$ without exceeding `key13`'s `C`, or break the `END + PHASE` (`371.5 T`) and `DIV1 + DIV2 + MAIN` (`980 T`) barriers simultaneously without duplicating the 15-bit fine state.

---

## 7. Reproduction Commands

All scripts live in `architecture\neon_approx` and run cleanly with `-B` and single-thread BLAS/OMP:

```powershell
$env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OMP_NUM_THREADS=1
python -B verify_mul3_inplace.py
python -B verify_unequal_and_radix4.py
python -B exp_trcr_sweep.py
python -B exp_trcr_fixed.py
python -B exp_trcr_pass.py
python -B exp_trcr_pwl_and_lp.py
python -B budget_trcr_complete.py
```
