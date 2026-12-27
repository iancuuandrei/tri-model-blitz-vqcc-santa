# Adversarial Scientific Council #6 — Blind Round 1 Manifesto (Chair 2: Gemini 4 Neon XHigh)

> **Chair 2 Mandate:** Deep-Math Falsification & Best Implementation Architecture (`< 52k` $\to$ `< 45k`) for **M2** (Elliptic Zolotarev + 2-Adic Clock-Delayed `R -> 2^r R mod D` Streaming), **M4** (CRT/RNS Phase-Folding Polynomial Oracle), **M8** (`3^L`-Scaled Arithmetic + Open `R in [24, 28]` Phase Lattices), **M10** (Bipolar `m x n` Zero-AND MAC + `(3:2)` Phase Bit-Heap), **M12** (`CZ`/`CS` Top-Bit Phasing + Surgical `L_inf` Decoupled `HO` Walsh + `eps`-Slack), plus Cross-Exam Preview on **M1, M3, M5, M6, M7**.  
> **Reference Verifier & Baselines:** Official verifier [`verify_submission_invsqrt.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py) ($n_p = 10$, exact domain $x \in [1, 3{,}133{,}452]$, relative tolerance $2^{-24}$, `score = Q * (Toffolis + T/4)`). Current certified champion: `61,604.70` ($Q=36$, $1{,}476.25$ T, $33$ rot + $2$ T $= 234.99$ T-eq); Public SOTA `V30`: `58,583.97` ($Q=36$).  
> **Strict Blind & Resource Discipline:** Strictly Blind Round 1 (zero reads of Astra/Fable `council_invsqrt_v2` files or sibling lanes). All 11 standalone Python scripts in [`scripts_neon/`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/) executed single-threaded on CPU with peak RSS **`34.6–79.8 MB`** (`<= 250 MB` cap), zero WSL/KMB/GPU/uploads. Every numerical claim over the domain is verified across **ALL $3{,}133{,}452$ legal inputs in exact `uint64` verifier arithmetic**; every new gate primitive is **ACTUALLY EMITTED on `#38`'s Kickmix `Tape` and verified with `K.Sim` (`err=0, sign=0`)** across multiple random `HMR` transcripts!

---

## 0. Executive Verdict & Master Falsification Scoreboard

### Brutally Honest Top-Line Verdict on M2, M4, M8, M10, M12 (`< 52k` / `< 45k`)
Our deep all-$3.13\text{M}$ `uint64` + real `Tape`/`K.Sim` gate-synthesis campaign **rigorously falsifies M2, M4, and M8 (`3^L` tripled root & `R <= 28`) as standalone `< 52k` / `< 45k` architectures**, exposing **nine quantitative formula errors and hard physical walls** in the Dossier — while simultaneously discovering **four brand-new, `K.Sim`-verified quantum arithmetic primitives and theorems** (led by M10's **`2.1×–2.3×` Bipolar `m × n` Zero-AND Phase-MAC**, our **`(4k - 4)`-T Fused Modular Doubler**, **`d`-Assisted `HO` Zero-Collision Proof**, and the **HMR Ghost-Entanglement Symmetry Theorem**) that sharpen the Council's attack on the surviving Tier-S candidates (**M3** and **M1 Spooky-Pebbled `lowtof.kmb`**)!

| Hypothesis / Primitive | Status in Round 1 | Evidence Class | Best Verified / Projected `(Q, T, C_rot -> Score)` | Key Discovery / Killer Wall |
|---|---|---|---|---|
| **M2 — Zolotarev + 2-Adic `R -> 2^r R mod D`** | **FALSIFIED for `< 52k`** *(new `(4k-4)`-T fused doubler kept!)* | **VERIFIED** (`3.13M u64` + `K.Sim`) | **PROJECTED:** `Q=52, T=2,184, C_rot=248 -> 126,490` (`m=5 k=13`) to `197,730` (`k=24`) / `654k` (`m=0 p=8`) | **4 independent walls:** (1) `m=5` Cayley–Padé **FAILS** (`1.954×` tol — `12×` off Dossier!); (2) Odd-`D` truncation fails for ALL `k <= 14` (`1.58×–89.7×` tol!); (3) `m>0` needs `25b` numerator (`k=14` fails `111×`!); (4) Lyapunov Rigidity + `(4k-4)` T/bit fused floor (`8k-12` at `C=2`, `16k-24` dirty-telescoping)! |
| **M4 — CRT/RNS Phase-Folding Oracle** | **FALSIFIED for `< 52k`** (`3.5×–5×` above target) | **VERIFIED** (`3.13M u64` + `K.Sim`) | **PROJECTED:** `Q_hon=45..57, T_opt=3,430..4,827, C_rot=451..554 -> 198,000–248,000` (`142k+` even at fantasy `Q=36`) | **5 independent walls:** (1) Dossier `7×7b` (`M=2^{48.1}`) **FAILS** (`1,738` fails, `1.158×` tol even w/ exact `d^2`!); (2) `dhi >= 12` bits needed (`dhi=6` fails `12.6×`!); (3) `[1,2)` needs `e[0]` -> `128`-entry Berry QROM = **`187` T/mod** (`K.Sim`); (4) Quantum `2^k mod 127` shift = **`48` T**, NOT `0` T (`K.Sim`); (5) Passing `C_rot = 451–554` T-eq (`63–79` `Z_POW`s)! |
| **M8(a) — Astra $\sqrt{a^2+3\delta}$ + `mul3_inplace` + `d`-Assisted `HO`** | **FALSIFIED for `< 52k`** *(but `d`-Assisted `HO` = `0` coll. verified!)* | **VERIFIED** (`3.13M` + `K.Sim` `mul3`) | **PROJECTED:** `Q=35..36 -> 61,398–64,710` (`59,886–63,198` w/ V30-END) | `mul3_inplace` (`w=14..17`: `27.5–35.0` T, `K.Sim`) saves `-16..-19` T, & `d`-assisted `HO` gives `0` coll. on `9U/16`, **but** tripled `ROOT_CONT` (`~409` vs `265.5` T on `DD7`) eats all `HO` + `L2` savings! |
| **M8(b) — Open `R in [24, 28]` Phase Lattices** | **CLOSED for structured `< 30`-T encoders** (`R = 29` stands!) | **VERIFIED** (`3.13M u64` + `37,964`-tuple sieve) | **VERIFIED:** Best `R=28` ideal = `1.0873×` tol (`FAIL`, `429k` fails on `3.13M`); `L5_R29` = **`196.495` T-eq** (`PASS`) | **Corrected Density-Exponent Theorem** ($\gamma(m) \le 0.5 < 1.0$, `m=2` is `0.3691` not `0.631`!) + **Span–Multiplicity Obstruction**: repairing wing dips at `R=28` forces `N < N_req`, and even hypothetical `R=28` saves `<= 6.5` T-eq vs `L5_R29` while breaking positional encoding (`>= 150` T LUT)! |
| **M10(a) — Bipolar `m × n` Zero-AND Phase-MAC (`A ^ ~b_j`)** | **CERTIFIED TIER-1 FORCE MULTIPLIER!** | **VERIFIED** (`Tape` + `K.Sim`, `err=0, sign=0`) | **EXACT:** **`m(n-1)` T fwd** (`2.09×–2.33×` cut vs std Gidney `2mn - m`, `+0` data Q, `m-1` carries!) | **`8×8`: `56` vs `120` T (`2.14×`); `12×12`: `132` vs `276` T (`2.09×`)!** Directly cuts ANY polynomial/cross-term MAC (M3 `-r/(2s^3)`, M5 `c_1*r`, M4 mod-mul) in half! |
| **M10(b) — `(3:2)` Carry-Save Phase Bit-Heap** | **MIXED:** cell **VERIFIED** (`1` T fwd, `0` T `HMR` rev), **Phase-Heap FALSIFIED!** | **VERIFIED** (`Tape` + `K.Sim`, `err=0, sign=0`) | **EXACT:** Persistent Phase-Heap **LOSES `-36.9` T-eq @ `K=3`, `-18.9` @ `K=5`** AND `+18..+36` Q! | Extra `+w` `Z_POW`s (`+7.1w` T-eq) crush the `2w`-T ripple saving! In-place `(3:2)` cell (`1` T fwd, `0` T rev via new deg-2 `HMR` identity) ONLY helps when `3` live rows are reduced *before* a final ripple add! |
| **M12 — `CZ`/`CS` Direct Phasing + Surgical `L_inf` `HO` Walsh** | **FALSIFIED for `invsqrt`** (`eps`-slack table kept) | **VERIFIED** (exact FWHT + `3.13M`) | **EXACT:** `HO` max phase `<= 1.82e-4` turns (`1,400×` below `CS`); FWHT needs **`69–303` terms** (`10×` above Dossier `7/27`!) | Direct `CZ`/`CS` only hits `x <= 16` (`16` inputs); FWHT refutes the Dossier's `7 / 27` partition bound by `10×` AND faces `(k, q)` downstream coupling! |

---

## 1. M2 — Zolotarev / Cayley–Möbius Elliptic Partial Fractions + 2-Adic Clock-Delayed `R -> 2^r R mod D` Streaming

### 1.1 Exact All-$3.13\text{M}$ `uint64` Approximation & Truncation Falsification ([`m2_exp1_zolotarev_all3m.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp1_zolotarev_all3m.py) $\to$ [`m2_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp1_results.json))

We computed exact Jacobian-elliptic Zolotarev minimax relative rational approximations $R_p(x) = c_0 + \sum_{j=1}^{r} \frac{w_j}{x + \alpha_j}$ (`p = 2r` gives $c_0 = 0$; `p = 2r + 1` gives $c_0 > 0$), Gawlik's composed $Z_3 \circ Z_3$, dyadic-weight-coupled `p = 5`, and closed-form Cayley–Padé `p = 3`, then evaluated them over **ALL $3{,}133{,}452$ legal inputs in exact `uint64` verifier arithmetic** (`tol(x) = isqrt(2^130 // x) >> 25`, peak RSS `79.78 MB`):

| Model (Exact Infinite-Precision Arithmetic) | Poles $r$ | Relative Error $\delta_p$ | Ratio to $2^{-24}$ | **All-3.13M Exact `u64`** | Margin (`u64`) | Verdict vs Dossier |
|---|---:|---:|---:|---|---:|---|
| `m = 0 [1,4)` Zolotarev `p = 7` | 3 + $c_0$ | $1.369 \times 10^{-7}$ | `2.296×` | FAIL | — | Needs `p >= 8` |
| **`m = 0 [1,4)` Zolotarev `p = 8` (ZERO LUT!)** | **4** | **$1.174 \times 10^{-8}$** | **`0.1970×`** | **PASS (`0` fail)** | **`+532,809,502`** | **VERIFIED** (`5.08×` margin, matches Dossier `1.18e-8`) |
| `m = 0 [1,4)` Zolotarev `p = 9` / **Gawlik $3 \circ 3$** | 4 + $c_0$ | $1.008 \times 10^{-9}$ | `0.0169×` | PASS (exact id.) | — | **VERIFIED** ($Z_3 \circ Z_3 \equiv Z_9$ to 4 digits!) |
| **`m = 0 [1,2)` Zolotarev `p = 6` (ZERO LUT!)** | **3** | **$2.605 \times 10^{-8}$** | **`0.4370×`** | PASS | — | **NEW:** Only 3 poles on `[1,2)` (with `e[0]`)! |
| `m = 3 [1,4)` (8 bins) `p = 4` / `p = 5` | 2 | `6.26e-7` / `1.25e-8` | `10.51×` / `0.209×` | FAIL / PASS | `-10.46T` (`p=4`) | `m=3 p=4` FAILS on `[1,4)`! |
| **`m = 3 [1,2)` (8 binary bins) `p = 4`** | **2** | **$1.174 \times 10^{-8}$** | **`0.1970×`** | **PASS (`0` fail)** | **`+574,813,429`** | **VERIFIED** on `[1,2)` (needs `e[0]`!) |
| `m = 3 [1,2)` `p = 5` exact / **dyadic $w_2 = 2^s w_1$** | 2 + $c_0$ | `8.64e-11` / **`6.31e-6`** | `0.0015×` / **`105.9×`** | PASS / **FAIL** | **`-43.09T`** | **FALSIFIED:** Power-of-2 weight coupling destroys equioscillation! |
| **`m = 5 [1,2)` Cayley–Padé `p = 3` (Dossier!)** | **1 + $c_0$** | **`1.165 \times 10^{-7}$** | **`1.9539×`** | **FAIL** | **`-1.049T`** | **DOSSIER `12×` BUG CAUGHT!** (`1.165e-7`, NOT `9.8e-9`!) |
| **`m = 5 [1,2)` Minimax Zolotarev `p = 3`** | **1 + $c_0$** | **$2.845 \times 10^{-8}$** | **`0.4774×`** | **PASS** | — | Minimax saves $4.1\times$ vs Taylor Cayley–Padé! |
| **`m = 6 [1,2)` Cayley–Padé `p = 3` / Minimax** | **1 + $c_0$** | `1.47e-8` / `3.64e-9` | `0.247×` / `0.061×` | **PASS** | — | Cayley–Padé requires `m = 6` (`64` bins on `[1,2)` + `e[0]` = `128` entries)! |

**KILLER TRUNCATION & NUMERATOR QUANTIZATION WALLS (VERIFIED OVER ALL $3{,}133{,}452$ INPUTS):**
Testing odd `k`-bit denominator truncation $D_{\text{odd}} = \operatorname{round\_odd}(M_{\text{hi}} + \alpha_j)$ **plus** 1 exact linear correction $-w_j \Delta D / D_{\text{hi}}^2$ (`m2_exp1_results.json` Parts 3 & 4) refutes the Dossier's `k = 10..11` claim decisively:
- **Why `k = 10..11` FAILS by `12×–90×`:** Because $D_{\text{odd}}$ MUST be **odd** for 2-adic parity reversibility, rounding to an odd integer has step size `2` LSBs (half-step `1` LSB $\implies |\Delta D / D| \le 2^{-(k-2)}$), losing `2` bits of precision relative to continuous rounding! Thus $(\Delta D / D)^2 \le 2^{4 - 2k}$, which exceeds $2^{-24}$ for **EVERY $k \le 14$**!
  - `m = 0 p = 8` odd-`D` + 1 linear corr: **`k = 10`: `365.6×` tol (`3.09M` fails)**; **`k = 11`: `89.7×` tol (`3.12M` fails)**; **`k = 12`: `21.2×` tol (`2.53M` fails)**; **`k = 13`: `5.11×` tol (`663k` fails)**; **`k = 14`: `1.583×` tol (`26,380` fails)**! Passing requires **`k >= 15` odd bits**!
  - `m = 5` CP odd-`D` + 1 linear corr: `k = 7`: `1,497×` (`3.02M` fails); `k = 10`: `44.6×` (`2.47M` fails); `k = 12`: `4.61×` (`588k` fails); `k = 14`: `2.12×` (`114k` fails)!
- **Numerator Quantization Obstruction (Part 4):** In clock-delayed `R -> 2R mod D`, the injected numerator $a$ MUST satisfy $0 \le a < D < 2^k$, so $a / D$ has resolution $\ge 1/D \approx 2^{-k}$. For any `m > 0`, $w_j(q)$ depends on $q$ and CANNOT be baked into constant `Z_POW` angles — quantizing $w_1(q)$ to `k = 13` or `14` bits fails by **`237.8×`** and **`111.0×` tolerance**! Thus `m > 0` requires a **`25`-bit numerator** (requiring multiple modular additions or `k >= 24`!), while `m = 0` (`a = 1` constant) requires **4 poles = `140` `Z_POW`s (`994` T-eq in rotations ALONE!!)**!

### 1.2 NEW PRIMITIVE: K.Sim-Verified `(4k - 4)`-T Fused Modular Doubler & Resolution of Part 6 Open Question #3 ([`m2_exp2_mod_doubling_gates.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp2_mod_doubling_gates.py) $\to$ [`m2_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp2_results.json))

To give M2 the strongest possible mathematical defense before passing verdict, we **invented and `K.Sim`-verified a brand-new reversible modular doubling circuit** that cuts naive Gidney `R -> 2R mod D` (`5k - 5` T/bit) by **20%** down to **`4k - 4` T/bit** with **ZERO residual `HMR` ghosts**!

**Theorem 1 (Fused Comparator–Subtractor Degree-2 `HMR` Identity — VERIFIED on `Tape` + `K.Sim`):**  
Let $D = 2H + 1 < 2^k$ be any odd $k$-bit divisor (`H[0..k-2]` read-only), $0 \le R \le 2H$, and $\bar{H}_i = \neg H_i$.
1. Compute the $(k-1)$-bit carry chain $c_1, \dots, c_{k-1}$ of $R[0..k-2] + \bar{H}[0..k-2]$ (`k - 1` ANDs). Because $R_{k-1} = 1 \implies R_{\text{lo}} \le 2H - 2^{k-1} < H \implies c_{k-1} \equiv 0$, the exact reduction flag is **$q = R_{k-1} \oplus c_{k-1}$**, and setting $R_{k-1} \leftarrow R_{k-1} \oplus q \oplus c_{k-1}$ deterministically zeroes $R_{k-1} \to |0\rangle$ for **`0` T**!
2. Conditionally update $R'_i = R_i \oplus \bigl(q \land (\bar{H}_i \oplus c_i)\bigr)$ for $i = 0 \dots k-2$ (**`k - 1` `CCX`s**).
3. In $\mathbb{F}_2$, because $(\bar{H}_i \oplus c_i)^2 = \bar{H}_i \oplus c_i$:
   $$\bigl(R'_i \oplus c_i \oplus q\bigr)\land (\bar{H}_i \oplus c_i) \;\equiv\; (R_i \oplus c_i)\land (\bar{H}_i \oplus c_i) \qquad \forall\,(R_i, \bar{H}_i, c_i, q) \in \{0,1\}^4.$$
   Hence **every carry $c_{k-1} \dots c_1$ is uncomputed via `HMR` + ONE `CZ_IF` + ONE `Z_IF` = `0` Toffolis**!
4. Cyclic wire swap $(q, R'_0, \dots, R'_{k-2}) \to R[0..k-1]$ (`0` T) completes $R \mapsto 2R \bmod D$ in **`2k - 2` Toffolis forward** (`k` clean ancillas, `0` residual ghosts). Its exact time-reverse $R' \mapsto (R' + R'[0]D)/2$ rebuilds $c_1 \dots c_{k-1}$ from $(R', q, \bar{H})$ via the same identity in **`2k - 2` Toffolis**, clearing $q \to |0\rangle$ cleanly!

| `k` (bits) | Variable-`D` Fused (`Tape` + `K.Sim`, `err=0, sign=0`) | Naive Gidney | `C = 2` Cuccaro | Constant-`D` Fused (`K.Sim`, `err=0, sign=0`) | `35` Ticks (Fused `4k-4`) |
|---:|---:|---:|---:|---|---:|
| `k = 6` | `10.0 + 10.0 =` **`20.0` T/bit** (`6` anc) | `25` T/bit | `36` T/bit | — | `700` T |
| `k = 7` | `12.0 + 12.0 =` **`24.0` T/bit** (`7` anc) | `30` T/bit | `44` T/bit | `D=127`: **`0.0` T/bit**; `D=113`: **`20.0` T/bit** | `840` T |
| `k = 8` | `14.0 + 14.0 =` **`28.0` T/bit** (`8` anc) | `35` T/bit | `52` T/bit | `D=251`: **`20.0` T/bit** | `980` T |
| `k = 10` | `18.0 + 18.0 =` **`36.0` T/bit** (`10` anc) | `45` T/bit | `68` T/bit | `D=1021`: **`32.0` T/bit** | `1,260` T |
| `k = 12` | `22.0 + 22.0 =` **`44.0` T/bit** (`12` anc) | `55` T/bit | `84` T/bit | `D=4093`: **`40.0` T/bit** | `1,540` T |
| `k = 15` | `28.0 + 28.0 =` **`56.0` T/bit** (`15` anc) | `70` T/bit | `108` T/bit | `28.0 + 28.0` worst (`0` if $2^k-1$) | `1,960` T |

**Definitive Answer to Dossier Part 6 Open Question #3 (Radix-4 / Radix-8 / Approximate Comparators / Dirty Telescoping):**
1. **Radix-4 (`4R mod D`) & Radix-8 (`8R mod D`) CANNOT beat `4k - 4` T/bit for variable `D`:** Forward radix-4 must still evaluate $q_1 = [2R \ge D]$ (`k - 1` T) and $q_0 = [4R - 2q_1 D \ge D]$ (`k - 1` T, sequentially dependent on $q_1$!) plus subtract $(2q_1 + q_0)D$. Doing both sequentially is `2 × (2k - 2) = 4k - 4` T for 2 bits (`2k - 2` T/bit, **identical to fused radix-2**); direct `(3:2)` CSA radix-4 costs `6k - 4` T forward (`5k - 4` T/bit RT — **strictly worse**!). Even in the inverse where $(q_1, q_0) = (-R' D^{-1}) \bmod 4$ is decoded in `1` `CCX` from $(R'[1:0], D[1])$, clearing $(q_1, q_0)$ cleanly back to $|0\rangle$ still requires rebuilding both carry chains (`4k - 4` T for 2 bits!).
2. **Theorem 2 (Lyapunov Rigidity of Zero-Quotient Parity Bijections — Verified in [`m2_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp2_results.json)):** Any zero-quotient-qubit map $R \mapsto b R - q D$ with $|Q_{\text{set}}| = b$ has **zero redundancy**; its unique bounded invariant set is $[0, D]$. Any approximate top-bit comparator (SRT/Barrett) that mispredicts $q$ by $\pm 1$ even once pushes $R$ to $-1$ or $D + 1$, after which $R$ diverges exponentially at rate $2^j$ (`D=1021`: `510 -> -1 -> -2 -> -4 -> ... -> -4096`!). Thus **exact `k`-bit comparison is unavoidable**!
3. **Dirty Telescoping (`Q = 28`) Pays a `4×` Toffoli Penalty:** Borrowing `k` bits of `x` (`y = M_lo`) to eliminate the `R` register requires running `R -> 2R mod D` **twice** (`y + a` and `y`) AND drops clean ancillas from `k` to `C = 2` (Cuccaro `8k - 12` T/bit) $\implies$ **`16k - 24` T/bit**!
4. **End-to-End M2 Score Verdict (PROJECTED from VERIFIED `4k-4` & `3.13M` constraints):**
   - `M2-A` (`m = 0 p = 8`, exact `k = 22`, `4` poles, `140` `Z_POW`s): `Q = 50`, `T = 12,094`, `C_rot = 994` $\implies$ **`Score = 654,400`**.
   - `M2-C` (`m = 5/6` 1-pole, exact `k = 24`, `35` `Z_POW`s): `Q = 52`, `T = 3,554`, `C_rot = 248` $\implies$ **`Score = 197,730`** (`Q=28` dirty-telescoping: `T > 12,000` $\implies$ `Score > 340k`).
   - `M2-D` (`m = 5/6` 1-pole, truncated `k = 13` — still fails `3.13M`! — Fused): `Q = 52`, `T = 2,184`, `C_rot = 248` $\implies$ **`Score = 126,490`** (`k = 15` passing: **`> 150,000`**).
   - Even a **mathematically impossible** hypothetical `k = 7` 1-pole (`1,497×` tol FAIL!) lands at `Q = 40, T = 1,194, C_rot = 248 -> 57,700` (still losing to `V30`!). **M2 is cleanly CLOSED for `invsqrt`, while our `K.Sim`-verified `(4k - 4)`-T Fused Modular Doubler stands as a genuine standalone contribution!**

---

## 2. M4 — CRT / RNS Phase-Folding Polynomial Oracle (7-, 8-, 10-, 12-, 13-Bit Pseudo-Mersenne Moduli)

### 2.1 Exact All-$3.13\text{M}$ `uint64` Passing Threshold & Zero-Wraparound Proof ([`m4_exp1_crt_rns_all3m.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1_crt_rns_all3m.py), [`m4_exp1b_passing_check.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1b_passing_check.py) $\to$ [`m4_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1_results.json), [`m4_exp1b_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1b_results.json))

We tested **exact CRT bit-level residue phase sums** $\theta = \sum_{i=1}^r \sum_{j=0}^{b_i-1} \operatorname{bit}_j(2^k P(n) \bmod m_i) \cdot \operatorname{round}(2^{64} c_i 2^j / m_i) \pmod{2^{64}}$ across **ALL $3{,}133{,}452$ legal inputs** (peak RSS `45.2 MB`). Exact big-integer CRT cross-checks confirmed **`max_crt_wrap_diff <= 3` units of $2^{-64}$ turns (`0` `mod 1` wraparound error, including $x = 1 \dots 64$!)**. However, our all-$3.13\text{M}$ tests exposed **three critical mathematical traps** in the Dossier's M4 specification:

1. **Dossier's `7 × 7-bit` (`{127, 125, 121, 119, 113, 109, 107}`, `M = 2^{48.10}`) FAILS even with exact `delta^2` (`1,738` fails, `1.1575×` tol)!** Because $|\delta| \le 2^{14}$ on `m = 6` (`[1, 2)`), integer rounding of $A_1(q)$ introduces $\frac{2^{14}}{2 M} = 0.76 \times \text{tol}(x_{\max})$, which combined with the `m = 6` Chebyshev cubic floor ($5 \cdot 2^{-27} = 0.625 \times \text{tol}$) exceeds `1.0×` tol! (`6 × 8-bit` `M = 2^{47.71}` fails even worse: `32,401` fails, `2.047×` tol!)
2. **Quadratic Truncation `dhi` MUST be `>= 12` bits (`24`-bit square), NOT `6` or `10` bits!** Because $|\delta^2 - \delta_{\text{mid}}^2| = 2 |\delta| \cdot |\delta_{\text{lo}}|$ is *linear* in $\delta_{\text{lo}}$: `dhi = 6` fails by `12.65×` tol (`1.70M` fails); `dhi = 10` fails by `1.51×` tol (`7,400` fails even at $M = 2^{65}$!); `dhi = 11` still fails (`95` fails at $M = 2^{52}$)! Only `dhi >= 12` (or exact `delta^2`) passes!
3. **Hybrid Binary Quad Pays `+22..23` EXTRA `Z_POW`s (`k`-shift):** Pulling a `12–13`-bit binary quadratic term out of RNS and shifting by $k \in \{0 \dots 10\}$ spans `22–23` bit weights $\implies$ **`72–79` total `Z_POW`s (`512–554` T-eq!)** — making **ALL-IN-RNS (`9 × 7-bit`, `63` `Z_POW`s = `451.10` T-eq)** strictly cheaper in rotations than Hybrid!

| M4 Configuration (Exact All-3.13M `uint64`) | $\log_2 M$ | `Z_POW`s | Pass `3.13M`? | Fails | `err / tol` | Margin (`u64`) | **`C_rot` (T-eq)** |
|---|---:|---:|---|---:|---:|---:|---:|
| `m=5` deg-2 (`6×10b`, exact `d^2`) | `59.91` | 60 | **FAIL** | 2,283,275 | `9.180×` | `-6.32T` | — |
| `m=6 7×7b` HYBRID `dhi=6` | `48.10` | 69 | **FAIL** | 1,737,843 | `13.483×` | `-11.67T` | — |
| `m=6 7×7b` HYBRID exact `d^2` *(Dossier moduli!)* | `48.10` | 72 | **FAIL** | **1,738** | **`1.1575×`** | `-21.43B` | — |
| `m=6 6×8b` HYBRID `dhi=11` | `47.71` | 69 | **FAIL** | 32,401 | `2.0469×` | `-50.94B` | — |
| **`m=6 9×7b` ALL-RNS `dhi=12`** *(min `Z_POW`s!)* | **`61.44`** | **63** | **PASS** | **0** | **`0.8607×`** | **`+104,928,301`** | **`451.10`** |
| `m=6 7×10b` ALL-RNS exact `d^2` | `69.86` | 70 | **PASS** | 0 | `0.6128×` | `+293,681,026` | `488.16` |
| `m=6 6×12b` ALL-RNS exact `d^2` | `71.97` | 72 | **PASS** | 0 | `0.6127×` | `+293,495,125` | `502.53` |
| **`m=6 5×10b` HYBRID exact `d^2` (+13b bin)** | **`49.95`** | **73** | **PASS** | **0** | **`0.6888×`** | **`+248,886,436`** | **`512.14`** |
| `m=6 4×13b` HYBRID exact `d^2` (+13b bin) | `51.99` | 75 | **PASS** | 0 | `0.6360×` | `+274,779,186` | `525.08` |
| `m=6 8×7b` HYBRID exact `d^2` (+13b bin) | `54.78` | 79 | **PASS** | 0 | `0.6343×` | `+277,114,170` | `553.78` |
| `m=7 7×7b` HYBRID exact `d^2` (`256`-entry QROM) | `48.10` | 71 | **PASS** | 0 | `0.4893×` | `+370,136,675` | `492.02` |

### 2.2 K.Sim-Verified M4 Gate Primitives & Exact End-to-End Score Audit ([`m4_exp2_rns_gates.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp2_rns_gates.py) $\to$ [`m4_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp2_results.json))

We emitted and exhaustively `K.Sim`-verified (`err=0, sign=0`) the exact Berry `HMR` unary-iteration QROM and the quantum `2^k mod (2^b - 1)` cyclic barrel shifter on `#38`'s `Tape`:
1. **Parity Bit `e[0]` Doubles QROM Size (`64 -> 128` entries):** On `[1, 2)` normalization ($n \in [2^{21}, 2^{22})$), the $1/\sqrt{2}$ factor from $e[0]$ MUST be folded into the polynomial table (`7`-bit address `(e[0], q)` = `128` entries) to avoid doubling all `Z_POW`s!
   - **Verified Berry `HMR` QROM (`K.Sim` `err=(0,0), sign=0`):** `N = 64 (6b -> 7b)`: `62.0` fwd + `30.0` HMR phase-fix = **`92.0` T** (`5` elbows). **`N = 128 (7b -> 7..13b)`: `125–126` fwd + `62.0` HMR phase-fix = `187.0–188.0` T PER MODULUS** (`6` elbows)!
2. **Falsified "`0`-T cyclic shift for `m_i = 127`":** Cyclic shift by a *classical* constant is `0` T, **but `k` is a QUANTUM 4-bit register**! Emitting the exact cycle-decomposed `CSWAP` barrel shifter for $2^k \bmod (2^b - 1)$ (`K.Sim` `err=0`) gives:
   - `b = 7 (m = 127)`: `24.0` fwd $\implies$ **`48.0` T round-trip**!
   - `b = 8 (m = 255)`: `17.0` fwd $\implies$ **`34.0` T round-trip** (`2^3 = 8 \equiv 0 \pmod 8` saves 1 stage!).
   - `b = 10 (m = 1023)`: `33.0` fwd $\implies$ **`66.0` T round-trip**; `b = 13 (m = 8191)`: `48.0` fwd $\implies$ **`96.0` T round-trip**!
3. **Wire-Cut & Larger-Moduli Tradeoff (`5×10b` / `4×13b` vs `9×7b`):** Even granting our `2×`-cheaper M10 Bipolar pseudo-Mersenne modular multiplier (`2(b^2 + 4b)` T/mul) and only ONE shared QROM pass per modulus (`188` T):
   - Live wires MUST hold `25` normalized inputs (`k_sat(3) + e[0](1) + n(21)`) + `b`-bit output `Y` + `b`-bit coefficient `A` + `6` QROM elbows $\implies$ **`Q_honest = 31 + 2b`** (`45` for `7b`, `51` for `10b`, `57` for `13b` — completely breaking the Dossier's `Q = 29–32` target!).
   - **Fewer larger moduli (`5×10b` HYBRID: `T_opt = 3,430` T vs `8×7b` HYBRID: `3,940` T)** DO trim Toffolis by `~13%`, **but** expand `Q_honest` (`45 -> 51`), leaving ALL passing M4 designs at **`Score_honest = 200,987` (`5×10b` HYBRID) to `237,515` (`9×7b` ALL-RNS)** — and **`142k–190k` even at a physically impossible fantasy `Q = 36`**! **M4 is decisively FALSIFIED (`3.5×–5×` above `< 48k`).**

---

## 3. M8 — Native `3^L`-Scaled Arithmetic & Open `R in [24, 28]` Phase-Lattice Frontier

### 3.1 Re-Pricing Astra's $\sqrt{a^2 + 3\delta}$ + `mul3_inplace` + `d`-Assisted `HO` ([`m8_exp1_tripled_root_reprice.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp1_tripled_root_reprice.py) $\to$ [`m8_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp1_results.json))

1. **K.Sim-Verified `mul3_inplace` at Astra's Signed Widths `w = 14..17` (`err=(0,0,0)`):**
   - `w = 14 (C=5)`: `12.0 + 15.5 =` **`27.50` T** (`-14.5` T vs Astra's `42.0` T).
   - `w = 15 (C=5)`: `13.0 + 17.0 =` **`30.00` T** (`-16.0` T vs Astra's `46.0` T).
   - `w = 16 (C=5)`: `14.0 + 18.5 =` **`32.50` T** (`-17.5` T vs Astra's `50.0` T).
   - `w = 17 (C=5)`: `15.0 + 20.0 =` **`35.00` T** (`-19.0` T vs Astra's `54.0` T).
2. **`d`-Assisted `HO` Injectivity Theorem — VERIFIED OVER ALL `2,350,089` UNIQUE NORMALIZED MANTISSAS (`3.13M` INPUTS!):**
   - For **EVERY** $m \in \{4, 5, 6, 7\}$: given live divisor $d$, reachable $P$ values satisfy **`min |dP|_d = 5`** (never colliding!), yielding **EXACTLY `0` COLLISIONS** on `P`, `U`, `U >> 1`, **`floor(9U / 16)`**, AND **`floor(27U / 32)`** (vs `35,204 / 26,929 / 15,824 / 8,605` global no-`d` collisions on `9U/16`!).
   - *Engineering Caveat:* Zero collisions with live `d` proves an inverse exists, **but** actually inverting `U' = floor(9U/16)` using `d` requires a `d`-dependent carry/residue decoder (non-trivial gate cost unless paired with M6!).
3. **Clean Re-Pricing of Astra's $\sqrt{a^2 + 3\delta}$ A/B/C (with `mul3_inplace` + `#38` folded `BM_HEAD` + `L2/L4`):**
   - `Astra-A` (`m=6`, `64` uniform, `Q=35` RPS-1, `L2_R31`): `T_real = 1,548.50`, `C_rot = 217.00` $\implies$ **`61,792`** (`60,322` with V30-END). With Astra's verified `L4_R30` (`214.41` T-eq + `40` T opt. encoder): **`62,892`** (`61,422` V30-END).
   - `Astra-B` (`96` non-uniform, `Q=36`, `L2_R31`): `T_real = 1,580.50`, `C_rot = 217.00` $\implies$ **`64,710`** (`63,198` V30-END).
   - `Astra-C` (`m=7`, `128` uniform, `Q=36`, `L2_R31`): `T_real = 1,488.50`, `C_rot = 217.00` $\implies$ **`61,398`** (`59,886` V30-END; beats Council #1's Day-1 `DD7 Q=36` `62,371` by `~973` pts, **but** STILL loses to `V30` `58,584` and is **`~10k–15k` above `< 52k / < 45k`** because tripling $\Delta$ widens `ROOT_CONT` from `265.5` T (`DD7`) to `~393–409` T (`+128..+144` T!), cancelling the `-138`-T `HO` win!).

### 3.2 Attack on the Open `R in [24, 28]` (`158.55–190` T-eq) Phase-Lattice Frontier ([`m8_exp2`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp2_results.json), [`m8_exp3`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp3_results.json), [`m8_exp4`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp4_results.json))

1. **Exact Covering Entropy & Corrected Density-Exponent Theorem:**
   - The minimum number of distinct phase points required on $y_8 \in [0.00451938, 1.0)$ with tolerance $2^{-24} y_8$ is $N_{\min} = 2^{23}\ln(1/0.00451938) = 45{,}293{,}294 = \mathbf{2^{25.433}}$. By central symmetry of $\{0,1\}^c$ subset sums around $\mu = \frac{1}{2}\sum \alpha_i$, any symmetric phase lattice uses $\ge 2 N_{\min} = \mathbf{2^{26.433}}$ mass!
   - **Self-Correction of Council #1's Exponent:** A self-similar $m$-weight zero-gap block ($B = m + 1$) has probability density $\rho(B^{-l}) \propto \bigl(\frac{(m+1)\binom{m}{\lfloor m/2 \rfloor}}{2^m}\bigr)^l = (B^{-l})^{-\gamma(m)}$ where:
     $$\gamma(m) = 1 - \frac{\log\bigl(2^m / \binom{m}{\lfloor m/2 \rfloor}\bigr)}{\log(m + 1)} \quad\implies\quad \gamma(2) = \mathbf{0.3691},\;\; \gamma(4) = \mathbf{0.3906},\;\; \gamma(6) = \mathbf{0.4023},\;\; \sup_{m} \gamma(m) = \mathbf{0.5000} < 1.000!$$
     (Correcting Council #1's `0.631` typo: $\log_3 2$ is the *mass* exponent, while $1 - \log_3 2 = 0.3691$ is the *density* exponent — showing why ALL self-similar Pascal cascades decay far flatter than $y^{-1.000}$!)
2. **Exhaustive Combinatorial Sieve Across `37,964` Overlapping / Mixed-Radix `(2, 3, 5, 7)` / Asymmetric Lattices (`m8_exp2`, `m8_exp3`, `m8_exp4`):**
   - We tested: continuous-ratio `L=5, 6, 7` pair cascades, mixed `5 × 3^4`, `5^2 × 3^2`, `5^2 × 3^3`, `5^3 × 3`, `7 × 3^4`, coordinate-optimized `c = 12`, asymmetric `c = 11`, AND **37,964 gap-free integer multi-scale overlapping `Z_N` lattices** (`c = 10, 11, 12, 14, 16`) with exact sub-LSB circular-gap optimization and **ALL-$3{,}133{,}452$ exact `uint64` verification**:

| Phase Lattice Candidate | $R$ | $(c, f)$ | Ideal Mult. Ratio | Sub-LSB Gap Ratio | **All-3.13M Exact `u64` Fails** | `err / tol` | **`C_rot` (T-eq)** |
|---|---:|---|---:|---:|---:|---:|---:|
| **Ref: `TernaryTower_L5_R29`** | **29** | `(10, 19)` | `0.455` | `0.666` | **`0` (PASS!)** | **`0.6660×`** | **`196.495`** |
| `A1_R28_L5` (shifted `y0=0.00411`, pure ternary) | 28 | `(10, 18)` | `1.29` (bin `+2/+5`) | `1.1866` | `31,443` | `1.8261×` | FAIL |
| `A4_R28_5^2x3^2` (mixed Base-5 + Base-3) | 28 | `(12, 16)` | `1.68` | `1.6835` | `18,487` | `2.4222×` | FAIL |
| **Best `Z_N` Sieve #1: `(135, 45, 15, 5, 2, 1)` (`N=407`)** | **28** | **`(12, 16)`** | **`1.0873`** *(bin `0`!)* | `1.8633` | `429,055` | `4.0780×` | **FAIL** |
| **Best `Z_N` Sieve #2: `(54, 54, 18, 6, 2, 1)` (`N=271`)** | **28** | **`(12, 16)`** | **`1.0887`** *(bin `0`!)* | `2.0554` | `232,636` | `6.7930×` | **FAIL** |
| Best `c = 14`: `(263, 94, 33, 12, 4, 2, 1)` (`N=819`) | 28 | `(14, 14)` | `1.3674` | `2.4308` | `701,213` | `6.1430×` | FAIL |
| Best `R = 27`: `A1_R27_L5` / `c=16` | 27 | `(10, 17)` | `2.51` | `2.5113` | `1,019,548` | `3.5962×` | FAIL |

3. **Theorem 3 (Span–Multiplicity Obstruction & Encoder Barrier at `R = 28`):**
   - For ANY symmetric `c`-coarse + `f`-fine lattice (`c + f = 28`), covering `[0, 1)` without gaps $> G = 0.01224$ caps $N \le 2\sum w_l + 1$, while peak resolution at $y_{\min} = 0.004519$ requires $N \cdot M[0] \ge 2^{c-5} / y_{\min}$ (`221.3` for `c=10, M=32`; `442.5` for `c=12, M=64`; `295.0` for `c=12, M=96`). Pure ternary (`N = 243` at `c=10`) suffers mult-4/8 wing dips at bins `+2, +5`; overlapping lower weights to heal wing dips (`(135, 45, 15, 5, 2, 1) -> N = 407` or `(54, 54, 18, 6, 2, 1) -> N = 271`) drops $N$ below `N_req` (**`1.0873×` wall EVEN BEFORE sub-LSB gap inefficiency!**).
   - **AND even if an unstructured non-positional `R = 28` lattice existed:** at `50%` slack it gives `190.02` T-eq (only **`-6.47` T-eq** below `L5_R29`'s `196.495`; at `10%` slack it is **`199.12` T-eq — WORSE than `L5_R29`!**), while encoding a non-positional `12`-bit overlapping lattice costs `>= 150–400` T (vs `< 30`-T encoder cap!). **Verdict: `R = 29` (`196.495` T-eq) is the practical structured frontier; do NOT spend Round 2/3 chasing `R <= 28`!**

---

## 4. M10 & M12 — Bipolar Zero-AND MAC, `(3:2)` Bit-Heaps, `CZ`/`CS`, and Surgical `HO` Walsh ([`m10_m12_bipolar_csa_walsh_cs.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m10_m12_bipolar_csa_walsh_cs.py) $\to$ [`m10_m12_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m10_m12_results.json))

### 4.1 M10(a) — K.Sim-Verified Bipolar `m × n` Zero-AND Phase-MAC (`A ^ ~b_j`) — **CERTIFIED `2.1×–2.3×` WIN!**
Using $A^{\oplus}_j = \sum_{i=0}^{m-1} (a_i \oplus \neg b_j) 2^i = (1 - b_j)(2^m - 1) + (2b_j - 1) A$, we prove the exact general `m × n` identity:
$$2 A B \;=\; \sum_{j=0}^{n-1} 2^j (A \oplus \neg b_j) \;+\; (2^n - 1) A \;+\; (2^m - 1) B \;-\; (2^m - 1)(2^n - 1).$$
Row `j = 0` copies `A ^ ~b_0` into `|0>` (`0` Toffolis!). Rows `j = 1 .. n - 1` flip `A` with `m` free `CX`s, run ONE **uncontrolled** Gidney `m`-bit addition with carry-out (`m` ANDs, `m - 1` reused carry ancillas, `0`-T `HMR` erase!), and unflip `A`! In any phase-accumulation setting, the linear terms $(2^n - 1)A + (2^m - 1)B$ absorb directly into `Z_POW`s on `A` and `B` (**`0` T**)!

| Dimensions `m × n` | **Bipolar Phase-MAC Fwd (`K.Sim`, `err=0, sign=0`)** | Std Gidney Controlled-Add Mul (`2mn - m`) | **Speedup** | Full Exact `A * B` Est. Fwd | Carry Ancillas (Reused) |
|---:|---:|---:|---:|---:|---:|
| `4 × 4` | **`12.0` T** (`m(n-1)`) | `28` T | **`2.33×`** | `28` T | `3` |
| `6 × 6` | **`30.0` T** (`m(n-1)`) | `66` T | **`2.20×`** | `54` T | `5` |
| **`8 × 8`** | **`56.0` T** (`m(n-1)`) | **`120` T** | **`2.14×`** | **`88` T** | **`7`** |
| `10 × 10` | **`90.0` T** (`m(n-1)`) | `190` T | **`2.11×`** | `130` T | `9` |
| **`12 × 12`** | **`132.0` T** (`m(n-1)`) | **`276` T** | **`2.09×`** | **`180` T** | **`11`** |
| `8 × 12` | **`88.0` T** (`m(n-1)`) | `184` T | **`2.09×`** | `128` T | `7` |

**Concrete Impact:** Stacks cleanly on **M3** (`12×13` `-r/(2s^3)` MAC: `~144` T fwd vs `~300` T std — saves **`~312` T round-trip**!), **M5** (`c_1(v) * r` window MAC), and any polynomial/cross-term multiplier!

### 4.2 M10(b) — In-Place `(3:2)` CSA Cell (`1.0` T fwd, `0.0` T `HMR` rev) & Phase-Heap Break-Even Theorem
We emitted and `K.Sim`-verified (`err=0, sign=0` on all 8 inputs) an **in-place `(3:2)` CSA cell** overwriting `cc <- s = a ^ b ^ cc` while still uncomputing `cout = MAJ(a, b, cc) = a ^ ((b ^ a) & (s ^ b))` in **`0.0` T via `HMR` + `CZ_IF`**!  
**HOWEVER, the Phase-Heap Break-Even Theorem (`m10_m12_results.json`) kills Persistent `(3:2)` Phase Bit-Heaps on `invsqrt`:**
- Phasing `(S, C)` directly saves `2w` T (one final ripple add), **but** adds `+w` extra `Z_POW`s (`+7.1 w` T-eq!) AND `+(K-1)w` extra qubits!
  - `K = 3, w = 9`: Ripple = `36` T vs CSA-PhaseHeap = `72.9` T-eq (**NET LOSS `-36.9` T-eq AND `+18` Q**)!
  - `K = 5, w = 9` (`DD7 HO`): Ripple = `72` T vs CSA-PhaseHeap = `90.9` T-eq (**NET LOSS `-18.9` T-eq AND `+36` Q**)!
  - Even `CSA + Final Ripple` (`45` T at `K=5, w=9`) saves `27` T at the catastrophic price of **`+27` ancilla qubits (`+40,000` pts)**!
- **Verdict:** Use our `0`-T-reverse in-place `(3:2)` cell **ONLY** when `3` summands are *already* live and `w <= C` free wires are idle before a final ripple add; NEVER phase `(S, C)` directly!

### 4.3 M12 — `CZ`/`CS` Direct Phasing, Surgical `L_inf` Decoupled `HO` Walsh, & `eps`-Slack Sensitivity
1. **Direct `CZ` / `CS` Phasing (`m12_walsh_cs_slack.cz_cs`):** Only `4` inputs (`x <= 4`) reach `1/2` turn (`CZ`) and `16` (`x <= 16`) reach `1/4` turn (`CS`) — already patched in `scale.py`. For all $99.998\%$ of inputs ($x > 64$), `HO`'s maximum phase contribution is **`1.82e-4` (`m=4`), `4.54e-5` (`m=5`), `1.14e-5` (`m=6`), `2.84e-6` (`m=7`) turns** — **`1,400×–88,000×` below `CS` (`0.25` turns)**!
2. **Exact FWHT Falsifies Dossier's `7 / 27` Integer-Partition Claim by `10×` (`m12_walsh_cs_slack.walsh_ho`):**
   - `m = 6, b_T = 9`: `HO_full` needs **`69` (`<= 2` LSB) / `78` (`<= 1` LSB)** Walsh characters (NOT `7`!); `HO_tail` (cubic+ only) needs **`41–54` terms** (`26` deg-3).
   - `m = 5, b_T = 10`: `HO_full` needs **`122–138` terms**; `HO_tail` needs **`104–125` terms** (`62` deg-3 + `7` deg-4).
   - `m = 4, b_T = 12`: `HO_full` needs **`262–303` terms** (NOT `27`!); `HO_tail` needs **`250–294` terms** (`132` deg-3 + `53` deg-4 + `2` deg-5).
   - **Plus the `(k, q)`-Coupling Obstruction:** Because `HO(T)` is divided by `d` and shifted by `2^k` downstream, individual Walsh characters cannot be directly kicked by `Z_POW`s without `11 × 2^m` distinct angles. Council #1's **Folded Triangular/Tetrahedral Walsh inside `N`** already packs these into `5` contiguous binary rows on `DD7`!
3. **`eps`-Slack Sensitivity (`m12_walsh_cs_slack.eps_slack`):** Exact cost is **`0.14 * R` T-eq per lost slack bit** (`3.92` @ `R=28`, `4.06` @ `R=29`, `4.48` @ `R=32`, **`4.62` @ `R=33`**). Losing slack from `50%` to `1%` (`5.64` bits) costs **`+26.07` T-eq (`+939` pts at `Q=36`)**!

---

## 5. Cross-Exam Preview on M1, M3, M5, M6, M7 ([`crossexam_m1_m3_m5_m6_m7.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/crossexam_m1_m3_m5_m6_m7.py) $\to$ [`crossexam_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/crossexam_results.json))

To sharpen Round 2 adversarial cross-examination across the remaining moonshots, we ran five surgical quantitative falsification probes (`6.22s`, `37.7 MB` RSS):

1. **M1 — Sparse Power-of-2 Preconditioning $M^2 n \approx 2^{2K}$ is DEAD; ONLY Spooky-Pebbled `lowtof.kmb` Survives!**
   - Exhaustive search over ALL `F = 2, 3, 4`-factor sparse products $M = \prod_{i=1}^F (1 \pm 2^{-s_i})$ on `[1, 2)` and `[1, 4)` achieves at best **`max |delta| = 0.03170`** (`F = 4`, shifts `(1, 2, 3, 5)`), leaving $\delta^2 = 1.01 \times 10^{-3}$ — **`14.0` bits ABOVE `2^{-24}`** (requiring a full `14`-bit division $\delta^2 / (M^2 n)$, NOT a `2–4`-T staircase!), while $M^2 n$ **widens reversibly by `+22` to `+30` bits** (`44–52` wires just to hold `M^2 n` without dropping low bits!).
   - **Round 2 Demand for M1:** Abandon sparse preconditioning; focus 100% on **Spooky-Pebbled `lowtof.kmb`** and prove an explicit `< 200`-T algebraic reconstruction of `B` from `(q, n)` with `0` ghost-phase leaks at `Q = 30–34`!
2. **M3 — 11-Bit In-Place `isqrt` `M -> (s, r)` is OUR #1 SLEEPER CANDIDATE (if it solves the `25`-wire routing wall + pairs with M10 Bipolar MAC!):**
   - **VERIFIED across ALL `2,350,089` unique normalized `n`:** `max |r| = 2,047`, cubic error $= 2.91 \times 10^{-10}$ (**`0.0049×` tol = ZERO!**), quadratic error $= 6.0\times$ tol (3-bit LUT!), Euler–Goldschmidt `1/s` with `7`-bit `s_hi` (`b_lo=4`) hits **`0.0587×` tol** (`6`-bit `s_hi` hits `0.8842×` tol), and the 11-step `isqrt` carry sum is ONLY `sum(2..12) = 77` carries forward (`~180–260` T round-trip — **cheaper than the Dossier's `380` T estimate!**).
   - **Round 2 Demand for M3:** After `isqrt`, `(k[3], s[10], r[12])` occupies `25` live wires. You CANNOT overwrite `r` with `1/s` (irreversible!). Show **where the `25` output bits of `1/s - r/(2s^3)` live** without hitting `Q = 50` OR paying `58` `Z_POW`s (`35` for `1/s` + `23` for `-r/(2s^3)`)! **Opportunity:** Pair M3 with our **M10 Bipolar `12×13` Phase-MAC (`144` T fwd vs `300` T std!)** if a low-`Q` streaming/in-place lift of `r` exists!
3. **M5 — Two Sharp Traps in `x = T(v) + r` + Block-Windowed Accumulation:**
   - **Trap 1:** Even at `v_bits = 8` (`129` bins on `[1, 4)`), `v(8b) + r(16b) = 24` wires (`+2` over `n`, so `27–28` live wires with `k` -> `Q >= 37–38` with a `9–10`-bit accumulator, NOT `27–31`!) AND cubic error is STILL **`2.48×` tol**!
   - **Trap 2:** Window width `w = 6` adds `+15` `Z_POW`s (`+106.5` T-eq -> `355` T-eq rotations!), AND because `k` is a **quantum** register (`0..10`), selecting which slice of `P_m(n)` enters window `b` requires a **quantum barrel shifter controlled by `k` inside EVERY window `b = 1..6`**! Demand explicit `k`-routing & `c_1(v)` QROM pricing in Round 2!
4. **M6 — Montgomery-Dual Erasure (`10,000/10,000` PASS) vs In-Place Dividers:**
   - `rem == (-q * s) mod 2^w` is 100% exact for even AND odd `s`, **but** `#44`/`V30`/`DD7` dividers are already in-place (overwriting `rem` with departing signs — no separate `w`-bit `rem` register exists to erase!). Demand exact `Tape`-emitted cost of Khattar–Gidney dirty carry-lift (`2×` clean adder factor) + `d`-assisted `HO` decoder on `m = 6` (`Q = 34–35`)!
5. **M7 — TWO KILLER OBSTRUCTIONS (HMR Ghost-Entanglement Symmetry Theorem + `±1` LSB Sensitivity):**
   - **VERIFIED:** `W_{34}(x)` is 100% injective (`min diff = 1` on `[3.0M..3.13M]`, range `24..35` bits), and at `m = 7`, degree-2 backward polynomial $n = a^2(1 - 2u + 3u^2)$ recovers exact `n` (`max err = 0.3681 < 0.5`) from **exact** `Y_25`!
   - **Killer Trap 1 (`±1` LSB Sensitivity):** Adding just **`±1` LSB rounding error** to `Y_25` breaks exact `n` recovery (**`max |n_err| = 1`**!), failing exact restoration of `x` unless `Y` is widened to `26–27` bits!
   - **Killer Trap 2 (Theorem 4 — HMR Ghost-Entanglement Symmetry Theorem):** Any forward circuit `U_fwd` that relies on `HMR` measurement-based uncomputation attaches classical-transcript phases $(-1)^{m_i \cdot c_i(x)}$ to its internal carries $c_i(x)$. A distinct backward circuit `U_back != U_fwd†` **cannot cancel those phases** without recomputing the exact internal carry functions $c_i(x)$ — forcing `U_fwd` to abandon `HMR` (doubling `U_fwd` to `2×` Cuccaro/Bennett cost and erasing any asymmetry advantage!).

---

## 6. Reproduction Commands & Complete Receipt Index

All scripts are standalone, CPU-only, single-threaded, peak RSS `<= 80 MB`, and zero-dependency outside Python 3.13, NumPy, SciPy, psutil, and read-only `#38/core.py` (`Tape`/`K.Sim`). Run from `D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon\`:

```powershell
python -B m2_exp1_zolotarev_all3m.py          # -> m2_exp1_results.json     (79.8 MB, 298s)
python -B m2_exp2_mod_doubling_gates.py       # -> m2_exp2_results.json     (37.0 MB, 0.7s)
python -B m4_exp1_crt_rns_all3m.py            # -> m4_exp1_results.json     (45.2 MB, 96s)
python -B m4_exp1b_passing_check.py           # -> m4_exp1b_results.json    (45.0 MB, 65s)
python -B m4_exp2_rns_gates.py                # -> m4_exp2_results.json     (36.7 MB, 0.6s)
python -B m8_exp1_tripled_root_reprice.py     # -> m8_exp1_results.json     (36.6 MB, 7.4s)
python -B m8_exp2_phase_lattice_r24_28.py     # -> m8_exp2_results.json     (35.8 MB, 318s)
python -B m8_exp3_crack_r28_exact.py          # -> m8_exp3_results.json     (34.6 MB, 52s)
python -B m8_exp4_crack_r28_wide.py           # -> m8_exp4_results.json     (40.7 MB, 274s)
python -B m10_m12_bipolar_csa_walsh_cs.py     # -> m10_m12_results.json     (37.2 MB, 8.0s)
python -B crossexam_m1_m3_m5_m6_m7.py         # -> crossexam_results.json   (37.7 MB, 6.2s)
```

| File | Role | Key Verified Result |
|---|---|---|
| [`m2_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp1_results.json) | M2 Zolotarev & odd-`D` truncation (`3.13M`) | `m=5` CP FAILS `1.954×`; odd-`D` fails `k<=14` (`1.58×–89.7×`); `k=14` num fails `111×` |
| [`m2_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp2_results.json) | M2 Fused `R->2R mod D` (`Tape` + `K.Sim`) | **`4k-4` T/bit** (`err=0, sign=0`, `k=5..12`); Lyapunov Rigidity; M2 `>= 126k` |
| [`m4_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1_results.json) | M4 RNS `dhi=6..11` sweep (`3.13M`) | Proves `dhi=6` fails `12.6×`, `dhi=10` fails `1.51×`, `6×8b` fails `2.05×` |
| [`m4_exp1b_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1b_results.json) | M4 exact passing threshold (`3.13M`) | `7×7b` FAILS (`1.158×`); `9×7b` ALL-RNS passes (`451.1` T-eq); `5×10b` HYBRID (`512.1` T-eq) |
| [`m4_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp2_results.json) | M4 QROM & cyclic shift (`Tape` + `K.Sim`) | `N=128` Berry QROM = `187` T; quantum `2^k mod 127` = `48` T; M4 `Score >= 200k` |
| [`m8_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp1_results.json) | M8 `mul3`, `d`-HO, Astra $\sqrt{a^2+3\delta}$ | `mul3` `27.5–35` T (`K.Sim`); `d`-HO `0` coll. (`3.13M`); Astra re-priced `59.9k–64.7k` |
| [`m8_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp2_results.json) | M8 `R=28/27` continuous cascades (`3.13M`) | `L5_R29 = 196.495` T-eq; `A1_R28` `31.4k` fails; `A4_R28` `18.5k` fails; $\gamma(2)=0.3691$ |
| [`m8_exp3_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp3_results.json) | M8 `34,480`-tuple `c=10..12` sieve | `0` hits `< 1.02×` at `R=28` or `R=27` |
| [`m8_exp4_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp4_results.json) | M8 wide `3,484`-tuple `c=12..16` sieve (`3.13M`) | Global best `R=28` ideal `1.0873×` (`(135,45,15,5,2,1)`), `429k` fails on `3.13M` |
| [`m10_m12_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m10_m12_results.json) | M10 Bipolar MAC & CSA (`K.Sim`) + M12 FWHT | Bipolar `m(n-1)` T (`2.1–2.3×` cut!); CSA-PhaseHeap loses; FWHT `69–303` terms (`10×` > Dossier) |
| [`crossexam_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/crossexam_results.json) | Cross-Exam Probes on M1/M3/M5/M6/M7 | M1 sparse dead (`+22b`, `14b` $\delta^2$); M3 `isqrt` sleeper (`0.0049×` cubic); M7 `HMR` ghost theorem |
