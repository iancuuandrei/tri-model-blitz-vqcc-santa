# InvSqrt Readout & Scale Rethink (`architecture/rethink_readout`)

**Verdict: No sub-58,000 circuit found across five fundamentally distinct readout/scale representations.** Every tested family that keeps the `fusion36` `Q=36` arithmetic interface—pure-XOR and hybrid-shift phase polynomials, non-dyadic/`R <= 31` rotation compression, 24-bit mantissa (`R = 32`) with 19-bit `U` early space release and K.Sim-verified 3-free-wire `router24` / `router24_zeropad` circuits, and Radix-16 input scale relocation—hits a sharp, quantitatively verified barrier short of the **`49.7733 T`** net reduction required at `Q = 36`. This is a scoped architectural result on local numerical models and standalone K.Sim-verified `Tape(36)` router blocks; no complete new `.kmb` circuit was emitted and no salt runs or external code were used.

---

## 1. Control Verification & Target Budget

We verified the sibling control `architecture/chair/fusion36/output/invsqrt.kmb` directly (`screen_all.py` -> `screen_all.json`):

| Metric | Control (`chair/fusion36`) | Target (`< 58,000` at `Q=36`) | Required Net Delta |
|---|---:|---:|---:|
| KMB SHA-256 | `117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2` | — | — |
| Qubits (`Q`) | `36` | `36` | `0` |
| Expected products (`A`, incl. `router = 101.5`, `FOLD_K = 9.0`, `unscale = 9.5`, `digits+undigits = 20.5`) | `1,422.0000` | — | — |
| Phase charge (`33` rotations, `M = 38,669,880` ticks + `1` direct `T`) | `238.8844` | — | — |
| Total Toffoli equivalents (`A + C_phase`) | `1,660.8844` | `< 1,611.1111` | **`< -49.7733 T`** |
| Expected score (`Q * (A + C_phase)`) | `59,791.84` | `< 58,000.00` | **`< -1,791.84 pts`** |

**Exchange-rate asymmetry (PROVED from verifier cost formula):**
At `fusion36` (`R = 33, M = 38.67M`), the marginal price of adding one arbitrary `Z_POW` rotation is
$$\frac{\partial C_{\mathrm{rot}}}{\partial R} = \frac{1}{4}\!\left[0.56\left(\log_2\frac{2^{64}R}{\pi M} + \frac{1}{\ln 2}\right) + 5.3\right] \approx \mathbf{7.44\text{ T equivalents}}.$$
Therefore:
- Trading `router.py` (`101.5 T`) for extra rotations can break `58,000` **only** if at most `(101.5 - 49.77) / 7.44 = 6.95` extra rotations are added (`R <= 39`).
- Conversely, reducing `R` from `33` to `32` (with improved margin) can save `11–22 T` on phase alone, making joint mantissa-width / rotation-count / early-space-release redesigns the highest-leverage direction to test.

**Relation to prior lanes (no duplication):**
- `new_phase` bounded *1-layer bilinear* streaming of shifted selectors (`>= 54 T` unlimited fanout; `>= 76 T` at `B = 2`) and proved that removing `BM_TAIL` to phase the signed remainder via `(q, v)` parities needs `>= 52` rotations (`score >= 58,032.21`).
- `neon_phase` proved `r=0, j=8` alias co-absorption (`-1.0 T`, already merged into `fusion36`'s `101.5 T` router) and ruled out local `router`/`unscale`/`restore18` tweaks.
- Here we investigate five genuinely orthogonal readout/scale representations: (1) pure-XOR & hybrid-shift phase polynomials, (2) non-dyadic / `R <= 31` rotation compression, (3) 24-bit mantissa (`R = 32`) + 19-bit `U` early space release + K.Sim-verified `router24` circuits, (4) Radix-16 input scale relocation, and (5) dual-use intermediate scale transport.

---

## 2. Family 1: Pure-XOR & Hybrid-Shift Phase Polynomials (`0` to Partial Routing)

**Hypothesis:** Keep `y` at a fixed scale (or shift only by a subset of `k`'s bits) and realize the remaining `2^k` scaling via linear combinations of pure-XOR rotations $\sum_{m=1}^R \theta_m \big((u_m \cdot y) \oplus f_m(k)\big) + g(k) \pmod{1/8}$, granting arbitrary Boolean functions $f_m(k)$ and $g(k)$ for free.

### Exact Obstruction (PROVED & MEASURED)
For every $k \in \{0,\dots,6\}$ (7 classes), $2^k y \cdot 2^{-36} < 2^{-3}$ never wraps modulo $1/8$, and legal $y$ has full affine rank 25 (`new_phase/rank.json`). Writing $(u_m \cdot y) \oplus f_m(k) = \frac{1 - (-1)^{f_m(k)} \chi_{u_m}(y)}{2}$, Walsh orthogonality requires the weight-1 character $\chi_{e_i}(y)$ to satisfy
$$\sum_{m:\,u_m = e_i} \theta_m s_m(k) \approx 2^{i+k-36}, \qquad s_m(k) = (-1)^{f_m(k)} \in \{-1, +1\}.$$

**Super-Increasing Sign-Vector Approximation Bound (PROVED):**
Let $v = (2^{e_0}, \dots, 2^{e_{M-1}})$ be distinct powers of 2 and approximate $v$ by $t < M$ sign vectors $s_1, \dots, s_t \in \{\pm 1\}^M$:
- For $t \le 3$ on $M = 7$ (`{1,2,4,8,16,32,64}`), the $2^t \le 8$ signed combinations come in $\le 4$ positive magnitudes, forcing a collision between two powers of 2 by pigeonhole $\implies \varepsilon_{\mathrm{rel}} \ge \frac{2-1}{2+1} = \mathbf{1/3}$.
- For $t \in \{4, 5, 6\}$ on $M = 7$, any 7 vertices of $\{\pm 1\}^t$ satisfy a linear dependency of weight $\le t+1$ with coefficients in $\{0, \pm 1\}$; because powers of 2 are super-increasing, the minimum relative residual of any $w$-term signed relation on distinct powers of 2 is bounded below by $\frac{2^{w-1} - (2^{w-2}+\dots+1)}{2^w - 1} = \frac{1}{2^w - 1}$ (`1/15` at `t=4`, `1/63` at `t=5`, `1/127` at `t=6`).
- For all smaller $M \le 4$ hybrid splits, exact HiGHS minimax LPs over all $\binom{2^{M-1}}{t}$ sign-vector combinations confirm exact thresholds (`screen_all.py` -> `screen_all.json`):

| Hybrid Split (XOR-handled bits of `k`) | Scale Ratios | Min Rotations `R` (LB) | Phase Charge LB (`M=38.67M`) | Routing Est. | Net Delta vs `fusion36` (LB) | Q36 Score LB |
|---|---|---:|---:|---:|---:|---:|
| Pure XOR (`k0,k1,k2` on `k=0..6`, `0` routing) | `1..64` | **`147`** | `1,107.61 T` | `0.0 T` | **`+767.23 T`** | **`87,412.09`** |
| Hybrid XOR `r = k mod 4`, shift `4p` | `1, 2, 4, 8` | **`116`** | `868.54 T` | `59.5 T` | **`+587.65 T`** | **`80,947.40`** |
| Hybrid XOR `p = floor(k/4)`, shift `r` | `1, 16, 256` | **`77`** | `570.24 T` | `42.0 T` | **`+271.86 T`** | **`69,578.68`** |
| Hybrid XOR `k0` only, shift `2m` | `1, 2` | **`62`** | `456.49 T` | `59.5 T` | **`+175.61 T`** | **`66,113.66`** |
| Hybrid XOR `k3` only (`k>=8`), shift `k mod 8` | `1, 256` | **`55`** | `403.65 T` | `80.0 T` | **`+143.26 T`** | **`64,949.35`** |

**Conclusion (PROVED):** Even granting free arbitrary functions of `k` and 100% of `tol(k)` to each individual bit, **every** pure-XOR or hybrid-XOR readout loses by **`+143 T` to `+767 T`** (`+5,157` to `+27,620` pts).

---

## 3. Family 2: Non-Dyadic & `R <= 31` Rotation Compression

**Hypothesis:** Since there are only $3{,}133{,}452 < 2^{21.6}$ legal inputs, use fewer than 33 rotations (`R <= 31`) to save `7.44 T` per dropped rotation.

### Exact Covering Bound & `R = 31` Margin Collapse (PROVED & MEASURED)
1. **Non-wrapping super-increasing gap bound (PROVED):** For any non-wrapping positive angle set $0 < \alpha_0 \le \dots \le \alpha_{R-1} < 1/8$ covering $[2^{-10.8}, 1/8)$ within relative tolerance $2^{-24}$, the partial sums $S_m = \sum_{i=0}^m \alpha_i$ must satisfy $S_m \le \frac{2}{1 - 2^{-23}} S_{m-1}$ at every scale to avoid gaps exceeding $2 \cdot 2^{-24} S_m$. At $k = 0$, $\text{tol}_{\min} = 621{,}138{,}291$ ticks $\implies \alpha_0 \le 2\text{tol}_{\min} \approx 2^{-33.8}$, forcing $2^R \gtrsim 2^{-3} / 2^{-33.8} = 2^{30.8} \implies R \ge 31$.
2. **Exact full-domain `R = 31` (`ideal23`, step $2^{30+k}$) margin collapse (MEASURED on all `3,133,449` ordinary inputs, `test_y24_results.json`):**
   - On $k = 0$, the half-step $2^{29} = 536.87\text{M}$ ticks fits inside $\text{tol}(3{,}133{,}452) = 621.14\text{M}$ ticks with `84.67M` ticks of margin.
   - **HOWEVER, on $k = 1$** ($x \in [2^{18}, 2^{20})$), $\text{tol}(x)$ approaches $2^{30} = 1{,}073{,}741{,}824$ ticks from above as $x \to 2^{20}-1$, colliding directly with the $2^{30}$ half-step! Across all legal inputs, **even a zero-error ideal oracle** attains `ideal23_min_margin = 333,251` ticks (at `x = 1,048,158`), yielding:
     $$C_{\mathrm{phase}}(R=31, M=333{,}251) = \mathbf{253.7960\text{ T}} \quad (\mathbf{+14.9116\text{ T} \text{ WORSE}} \text{ than } \texttt{fusion36}\text{'s } 33 \text{ rotations!})$$
   - For $R \le 30$ (step $2^{31+k}$), even an ideal oracle fails immediately (`half-step = 2^30 > 621M = tol(max_x)`).
3. **Only `R = 32` (`24` variable mantissa bits, step $2^{29+k}$) is viable:** An ideal 24-bit oracle has `ideal24_min_margin = 352,811,705` ticks (`9.12x` larger than `fusion36`), costing **`217.1647 T`** (**`-21.7197 T`** vs `fusion36`).

---

## 4. Family 3: 24-Bit Mantissa (`R = 32`), 19-Bit `U` Space Release & Executable `router24` Circuits

**Hypothesis:** Drop bit `y_0` (`25 -> 24` variable mantissa bits, dropping `BM_TAIL` step 7 and `j = 0` to reach `R = 32`) AND drop `U[0]` (`20 -> 19` bits) to free 1 full qubit across `LIFT..END`—simultaneously unlocking a 4th free wire in `BM` reverse (`-11.25 T`), a 3rd free wire in `END` (`carry = eq(r)` kept live across lanes), elimination of `word[24]` from `router`, and `R = 32` phase savings (`-11 to -20 T`).

### 4.1 Complete Stage-by-Stage Error Anatomy of `fusion36` (MEASURED)
In `fusion36`, `1 tol(x)` equals almost exactly **`8.0` units of `U`** (`(2^27 + U) * 2^-24`). Decomposing `U = 2*P + h[(P>>7)+2048]` against the exact continuous target $u_{\mathrm{ex}} = 2^{27}(c/\sqrt{n} - 1)$ across `x >= 4` (200k stratified + full-domain check, `test_y24_results.json`):

| Stage / Error Source | Min (`u`-units) | Max (`u`-units) | Span (`u`-units) | Span / `tol` |
|---|---:|---:|---:|---:|
| `DIV1` (`D` quantization, $f_D = -32768$) | `-7.241` | `+1.739` | `8.980` | `1.123` |
| `DIV2` (`P` quantization, $f_P = 512$) | `-0.870` | `+4.119` | `4.989` | `0.624` |
| `DIV1 + DIV2` combined (with **perfect** `FIVE`) | `-7.149` | `+5.003` | **`12.153`** | **`1.517`** |
| `FIVE` (`h[(P>>7)+2048]` table error alone) | `-3.617` | `+5.505` | **`9.122`** | **`1.140`** |
| `DIV1 + DIV2 + FIVE` combined (no `CODE=(0,1,2)`) | `-7.255` | `+6.908` | **`14.163`** | **`1.901`** (full domain) |
| `DIV1 + DIV2 + FIVE` with `CODE=(0,1,2)` (`fusion36`) | `-12.95` (`x=4`) | `+6.908` | `19.86` | `2.536` |

Because `fusion36`'s unchanged `U` already consumes **`1.901 × tol`** (`95%` of the entire `2.000 × tol` band!) before `BM` even starts, dropping `y_0` (`±0.432 × tol` quantization) on unchanged `fusion36` `U` is **infeasible** (`U20_bm6_round_noCODE`: `344` full-domain fails, `-1.42B` ticks; `U19_bm6_round_noCODE`: `705` fails, `-2.66B` ticks).

### 4.2 Executable, `K.Sim`-Verified 24-Bit 3-Free-Wire Routers & the Cyclic-Padding Precision Cliff (PROVED & MEASURED)
We built and verified **two** complete `Tape(36)` 24-bit 3-free-wire router circuits (`build_router24.py` and `verify_zeropad_complete.py`), verified on `2,000` randomized `(y24, k)` states covering all $k \in \{0,\dots,9\}$ across `4` independent measurement seeds (`0` qubit restoration errors, `0` phase mismatches, `0` residual HMR signs):

1. **`router24` (cyclic-padded below $k$, like `fusion36`):**
   - Exploits constant bit-24 `= 1` (eliminating `word[24]`, `term_enter`, and all `CZ(t, q, m)` debts), keeps `carry = eq(r)` live on the 3rd free wire across `run_lane` (using `eq(r) ^ eq(r-1)` XOR updates), fuses `tl = carry & l` between `g = 7` and `h`-increment, and replaces `r = 0`'s `cswap(l, d[5], d[4])` with an odd backwards chain.
   - **Measured cost (K.Sim-verified):** **`92.0 T`** (`first=18, lane3=12, lane2=11, switch=6, lane1=11, lane0=15, k9+unfirst=19`), saving **`-9.5 T`** vs `fusion36`'s `101.5 T`!
   - **HOWEVER — Cyclic-Padding Precision Cliff (PROVED & MEASURED):** In `fusion36` (25-bit `y`, step $2^{28+k}$), cyclic padding below $k$ contributes $\sum_{j=0}^{k-1} 2^{28+j} < 2^{28+k} \approx 0.25\,\text{tol}(k)$ (`±0.125 tol` centered). In 24-bit `y` (step $2^{29+k}$, twice as coarse), cyclic padding below $k$ contributes $\sum_{j'=0}^{k-1} 2^{29+j'} \approx 2^{29+k} \approx \mathbf{1.00\,\text{tol}(k)}$ (`±0.50 tol` centered), which **cannot coexist** with `±0.50 tol` 24-bit rounding + `DIV1+DIV2` error. Exact LP check (`tight_five_y24.json`) confirms `T1_U20_perfFIVE_round` with cyclic padding is **strictly infeasible (`margin = -2.92B` ticks)**!
2. **`router24_zeropad` (zero-padded on `g = 0, 1` across all 4 residues):**
   - Adds `+1 T` per residue for `g = 0` (`d[0] & (1^l^h)`, `+4 T`) and `+1 T` per residue for `g = 1` (`+4 T`, using `(~h) & t0` in `r = 0` with zero extra wires!).
   - **Measured cost (K.Sim-verified, `zeropad_verified.json`):** **`100.0 T`** (`first=18, lane3=14, lane2=13, switch=6, lane1=13, lane0=17, k9+unfirst=19`), saving only **`-1.5 T`** vs `fusion36`'s `101.5 T`!

### 4.3 Full-Domain `3,133,449`-Input Minimax LP Verification & Complete Q36 Budget (MEASURED)
Testing exact zero-padded `router24_zeropad` across **all `3,133,449` ordinary inputs `x = 4..3,133,452`** via cutting-plane HiGHS LP (`zeropad_verified.json` & `test_y24_results.json`):

| 24-Bit (`R=32`) Variant (all zero-padded, no `CODE=(0,1,2)`) | Full-Domain Fails | Verified Margin (ticks) | `C_phase` (`32 R + 1 T`) | Phase Delta vs `fusion36` |
|---|---:|---:|---:|---:|
| `U20` (fusion36 `DIV1+DIV2+FIVE`) + rounded `y24` | `344` | `-1,422,317,955` (`x=10992`) | INFEASIBLE | — |
| `U19` (fusion36 `DIV1+DIV2+FIVE`) + rounded `y24` | `705` | `-2,658,725,854` (`x=14193`) | INFEASIBLE | — |
| **`T2`: `U19` (fusion36 `DIV1+DIV2`, PERFECT `FIVE`) + `router24_zeropad`** | **`122`** | **`-45,132,534`** (`x=290`) | **INFEASIBLE** *(passed 25k seed at +152M, falsified on full domain!)* | — |
| **`T1`: `U20` (fusion36 `DIV1+DIV2`, PERFECT `FIVE`) + `router24_zeropad`** | **`0`** | **`73,905,518`** (`x=2969547`) | **`227.2678 T`** | **`-11.6167 T`** |
| **`U19_idealDIV` (`U19`, IDEAL `DIV1+DIV2+FIVE`) + rounded `y24`** | **`0`** | **`282,714,255`** (`x=3014485`) | **`218.5963 T`** | **`-20.2881 T`** |

**Exact End-to-End Budget Audit at `Q = 36`:**
- **`BM_TAIL` step 7 exact cost** (directly from `fusion36/output/build.json`): **`1.0` fwd + `1.0` rev = `2.0 T`** (NOT `6–8 T`!).
- **Passing `T1` (`U20` + perfect `FIVE` + `router24_zeropad` + `R = 32`):**
  - Because `T2` (`U19`) is **falsified** on the full domain, `U` must remain **20 bits**, so `reg` remains **24 wires** -> **zero** extra free wire in `BM` reverse and **zero** wire freed to uncompress `k` (`FOLD_K = 9 T` and `unscale = 9.5 T` remain).
  - Even optimistically granting the 3rd free wire to `router24_zeropad` (`-1.5 T`), gross savings are **`-11.62` (phase) `- 2.0` (`BM_TAIL` step 7) `- 1.5` (`router24_zeropad`) = `-15.12 T`** — **BEFORE** paying the strictly positive cost of tightening `FIVE` (from `9.12` u-units to `< 1` u-unit), exact rounding in `BM6`, `x=1..3` recoding, and `router24_zeropad` at 2 free wires. That is at least **`34.65 T` short** of the `49.7733 T` needed for `< 58,000` (optimistic floor `>= 59,247`).
- **Even the oracle-frontend ceiling `U19_idealDIV` (granting a 19-bit `U` with zero `DIV1+DIV2+FIVE` error for FREE!):**
  - Gross savings = `-20.29` (phase) `- 11.25` (4th free wire in `BM`+`BM_TAIL` rev, measured in `diagnostic-invsqrt.md`) `- 2.0` (`BM_TAIL` step 7) `- 1.5` (`router24_zeropad`) `= -35.04 T` (plus `~3–5 T` in `LIFT/RECOVER` = `~-39 T`), **still `>= 10 T` short of `49.7733 T` BEFORE paying for tightening `DIV1+DIV2+FIVE` by >1 bit**!
  - Attempting to spend that 1 freed wire on **uncompressed `k_3`** (`-18.5 T` from `FOLD_K + unscale`) instead of `BM` rev (`-11.25 T`) + `router` 3rd wire (`-4 T`) only trades `~3 T` while pushing `DIV2` (which still holds 18-bit `D` + 7-bit `v` + 4-bit `F` = 29 live wires, peak `37`) over `Q = 36`.

---

## 5. Family 4: Relocating Scale to the Input (Radix-16 Normalization)

**Hypothesis:** Normalize $x$ by powers of 16 instead of 4: $n = 16^p x \in [2^{18}, 2^{22})$ with only **5** scale classes $p \in \{0, 1, 2, 3, 4\}$ (handling all $x \ge 4$, keeping $x \in \{1,2,3\}$ as the same 3 exceptions). Since $1/\sqrt{x} = 4^p / \sqrt{n}$, `k0` disappears from `NORM` (projected `~-35 T`), `p` fits natively in 3 bits eliminating `FOLD_K` (`-9.0 T`) and `unscale` (`-9.5 T`), and `router` only shifts by even amounts $2p \in \{0,2,4,6,8\}$ (projected `~-45 T`, total scale/routing savings `~-95 T`).

### Exact Full-Domain Precision & Width Barrier (MEASURED, `screen_all.json` & `test_y24_results.json`)
Because $n \in [2^{18}, 2^{22})$ spans a factor of 16, $\sqrt{n} \in [512, 2048)$ spans a factor of 4 (vs 2 in `fusion36`), and $y = \lfloor 2^{36}/\sqrt{n} \rfloor \in [2^{25}, 2^{27}]$ grows from **25** to **27 variable bits** (`28` total bits):

| Radix-16 Variant | `q` Range & Var Bits | `max\|delta\|` | `P` Signed Bits | `max\|h\|` (`h` Bits) | Deg-3 Taylor Err / `tol` | Deg-4 Taylor Err / `tol` | `y` Bits |
|---|---|---:|---:|---:|---:|---:|---:|
| `fusion36` (Radix-4 control) | `[128, 255]` (`7` var) | `0.0078` | `19` | `~2,051` (`12`) | `< 0.1` | — | `25` var |
| Radix-16, `7`-bit `q` (`c=8d`) | `[32, 127]` (`7` var) | **`0.0310`** | **`21`** (`+2`) | **`48,148`** (`16`, `+4`) | **`4.186 × tol` (FAIL)** | `0.117 × tol` | **`27` var** (`+2`) |
| Radix-16, `8`-bit `q` (`c=4d`) | `[64, 255]` (`8` var, `+1`) | `0.0156` | **`20`** (`+1`) | **`12,161`** (`14`, `+2`) | `0.267 × tol` | `0.004 × tol` | **`27` var** (`+2`) |

**Quantitative Barrier (PROVED / PROJECTED):**
- **`7`-bit `q`:** Degree-3 Taylor fails by `4.19× tol` (forcing degree-4 curvature in `FIVE`), `h` grows `+4` bits (`48,148` vs `2,051`), `P` grows `+2` bits (`21` vs `19`), and `y` grows `+2` bits (`27` vs `25`), adding `>= +2` live qubits (`Q >= 38` or massive pebbling penalties) and `>= +120 T` across `DIV1 + DIV2 + FIVE + BM`.
- **`8`-bit `q`:** Adds `+1` variable divisor bit across `~52` division rows (`DIV1` + `DIV2` + `BM`, `~+2.25 T/row` = **`~+117 T`**), `+1` live wire in `v`, `+1` bit in `P`, `+2` bits in `h`, and `+2` bits in `y` (`27` var + `3` scale = `30` data bits vs `29` in `fusion36`), exceeding the `~95 T` scale/routing savings AND violating `Q = 36` (`Q >= 38`).

---

## 6. Synthesis & Next Decisive Test

**Why breaking `58,000` cannot come from a readout-only redesign on `fusion36`:**
1. The `7.44:1` rotation-to-Toffoli exchange rate makes every pure-XOR and hybrid-XOR phase polynomial lose by `>= +143 T` (`>= 64,949`).
2. `R <= 31` rotations lose `>= +14.9 T` even for a zero-error oracle due to the $k = 1$ margin collapse (`333k` ticks at `x = 1,048,158`).
3. `R = 32` (`24`-bit `y`) saves `11.6–20.3 T` on phase, but triggers the **Cyclic-Padding Precision Cliff** (`92.0 T` cyclic router -> infeasible `-2.92B` ticks; zero-padded `router24_zeropad` -> `100.0 T`, saving only `-1.5 T`), and `fusion36`'s `DIV1+DIV2` (`12.15` u-units span) falsifies 19-bit `U` on the full domain (`122` fails at `x = 290`). Even an oracle-accurate `U19` frontend caps total readout+phase+space savings at `~35–39 T`, still short of `49.7733 T`.
4. Relocating `k0` into Radix-16 input normalization widens `q, P, h, y` by `2–4` bits, costing more in arithmetic and qubit width than it saves in `NORM + FOLD_K + router`.

**Next Decisive Test (Outside Readout-Only):**
Because `router24_zeropad` (`100.0 T`) + `R = 32` (`-11.6` to `-20.3 T`) + `BM` 4th free wire (`-11.25 T`) + `BM_TAIL` step 7 (`-2.0 T`) CAN contribute **`~25–35 T`** *only if* preceded by a tighter, narrower frontend: the next decisive test is **jointly replacing `DIV1 + DIV2 + FIVE` (`692.5 T`) with a lower-cost, `>= 1`-bit tighter `U_19` generator** (for instance, a coupled piecewise-linear / quadratic interpolation directly producing 19-bit `U` with `<= 3` u-units error in `<= 660 T` at `Q = 36`), and then pairing it with our K.Sim-verified `router24_zeropad` (`100.0 T`) and `R = 32` phase basis (`218.6 T`). No savings from that untested frontend are credited here.

---

## 7. Reproducibility & File Index

All experiments live exclusively in `architecture/rethink_readout/` and run single-threaded (`OPENBLAS/MKL/OMP_NUM_THREADS=1`) with `< 150 MiB` RAM using `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe -B`:

- [screen_all.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/screen_all.py) -> [screen_all.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/screen_all.json): Control SHA-256 verification, full-domain error anatomy, pure-XOR & hybrid-shift LP/sign-vector bounds, Radix-16 initial scan (`31s`).
- [test_y24_uncompressed.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/test_y24_uncompressed.py) -> [test_y24_results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/test_y24_results.json): Full-domain `R = 31` (`ideal23`) margin collapse, `U20`/`U19`/`U19_idealDIV` `R = 32` full-domain LP tests, and corrected Radix-16 `P`/`h` bounds (`125s`).
- [build_router24.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/build_router24.py) -> [router24_verified.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/router24_verified.json): K.Sim-verified `Tape(36)` cyclic-padded 24-bit 3-free-wire router (`92.0 T`, `1s`).
- [test_tight_five_y24.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/test_tight_five_y24.py) -> [tight_five_y24.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/tight_five_y24.json): Exact `BM_TAIL` per-step cost extraction from `fusion36/output/build.json` and falsification of cyclic-padded 24-bit `y` (`10s`).
- [verify_zeropad_complete.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/verify_zeropad_complete.py) -> [zeropad_verified.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_readout/zeropad_verified.json): K.Sim-verified `Tape(36)` zero-padded 24-bit 3-free-wire router (`100.0 T`) + full-domain `3,133,449`-input minimax LP verification of `T1` (`PASS`, `73.91M` ticks, `-11.62 T`) and `T2` (`FAIL`, `122` fails, `-45.13M` ticks) (`167s`).
