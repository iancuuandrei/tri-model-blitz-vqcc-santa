# Adversarial Scientific Council #1 — Round 2 Cross-Critique & 3-Way Synthesis (Gemini 4 Neon XHigh Chair)

> **Scope:** Complete, quantitative adversarial audit of [`ROUND1_FABLE.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_FABLE.md) (and [`DOSSIER_FABLE52_INVSQRT.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_invsqrt_math/DOSSIER_FABLE52_INVSQRT.md)) and [`ROUND1_ASTRA.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_ASTRA.md) (and [`scripts_astra/`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_astra/)), direct answers to every challenge raised by both Chairs, exhaustive all-$3{,}133{,}452$-input Python tests of **Bridges 1, 2, 3** and the **Rounded-Prefix Transplant**, a brutal clean-carry audit (`Astra §5` standard), and our **Honest Ranked Vote for Round 3 Consensus**.  
> **New Round 2 Verification Scripts (all CPU-only, `< 150 MB` RAM, exact `uint64` over all $3{,}133{,}452$ inputs):**
> - [`r2_exp1_rps_injectivity_and_dd_bridge.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp1_rps_injectivity_and_dd_bridge.py) $\to$ [`r2_exp1_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp1_results.json)
> - [`r2_exp1b_rps1_steelman.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp1b_rps1_steelman.py) $\to$ [`r2_exp1b_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp1b_results.json)
> - [`r2_exp2_astra_root3_ternary_and_rps_bridge.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp2_astra_root3_ternary_and_rps_bridge.py) $\to$ [`r2_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp2_results.json)
> - [`r2_exp2b_astra_L2_and_rounded_prefix_transplant.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp2b_astra_L2_and_rounded_prefix_transplant.py) $\to$ [`r2_exp2b_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp2b_results.json)
> - [`r2_exp3_clean_carry_audit_and_R28_sperner.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp3_clean_carry_audit_and_R28_sperner.py) $\to$ [`r2_exp3_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp3_results.json)
> - [`r2_exp4_final_bridge_ledgers.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp4_final_bridge_ledgers.py) $\to$ [`r2_exp4_bridge_ledgers.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp4_bridge_ledgers.json)

---

## 0. Executive Verdict: Four Decisive Round 2 Findings

1. **CRITICAL KILL-SHOT ON FABLE'S `RPS-2` (`51,497` Blueprint `B`, `51,057` Blueprint `C`, `48,561` Stretch `I`) — THE PIGEONHOLE INJECTIVITY THEOREM:** Fable's 2-adic odd-divisor Lemma `L1` (`N_0 = 1^r_0`, `N_1 = 1^r_0^r_1^d_1^s_0`) is **100% algebraically true** (`0` decode mismatches across all $3{,}133{,}452$ inputs in `r2_exp1`). **HOWEVER**, Fable's [`exp3_rps_lp.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_invsqrt_math/exp3_rps_lp.py) rounded synthetic `ideal_numerator + uniform(-e, +e)` to a multiple of $2^p$ and **never constructed a reversible `HO` map $P \mapsto N_{\text{hi}}$**. Because $N(P) = 2^{27}(1 - u)^{-1/2}$ has slope $N'(P) = 2(1 - u)^{-3/2} < 2$ on $P < 0$, the Pigeonhole Principle **forces massive non-reversible `HO` collisions** unless $P$ steps by at least $2^{p+1}$ N-LSBs:
   - Fable's `F1` (`#44 + RPS-1`, `0` dropped `DIV2` rows): **`1,016` forced collisions** (NON-REVERSIBLE!).
   - Fable's headline Blueprint `B` (`m=6 DD + RPS-2`, `1` dropped `DIV2` row): **`3,241` forced collisions** (NON-REVERSIBLE!).
   - Fixing `RPS-2` to be genuinely `0`-collision injective requires dropping **`2` `DIV2` rows** ($N_{\text{hi}} = 2^{27} + 8 P'' + 4 C_2$), which incurs **`N_err = [-6, +6]` EVEN UNDER INFINITE-PRECISION `DIV1 + DIV2 + HO`** and **FAILS EVEN `L = 36` (`33` rotations) BY `-46.25M` (`m=6`) AND `-49.06M` (`m=7`)** (`r2_exp1b`)! **`RPS-2` is permanently dead on any `27`-bit numerator.**
   - **Steelman Rescue of `RPS-1` (`Fix A`: `1` dropped `DIV2` row + centered `f2 = 4`, `0` collisions):** Survives `L = 36` (`W = 26`, `+25.04M` at `m=6`, `+18.39M` at `m=7`) but **FAILS `L = 35` (`W = 25`) across all $m \in \{5, 6, 7\}$** (`r2_exp1b`). On any `W = 25` `DD` baseline, forcing `W: 25 -> 26` cancels the `-1` qubit saved in `k` (**Conservation of Misery**)! Its **sole net-positive application** is **Bridge 3a (`#44`, which ALREADY uses `W = 26`)**, dropping `#44` cleanly from `Q = 36` to **`Q = 35` (`61,262` V30-grade / `61,612` honest)** with `0` collisions!
2. **BRIDGE 2 VICTORY — NEON'S `1.0`-TOFFOLI `L1_R32` INSTANTLY ERASES ASTRA'S `/3` ROTATION PENALTY (`-29` T-eq!), YET `sqrt(a^2+3*Delta)` STILL LOSES TO `DD`:** Applying Neon's **`1.0`-T `L1_R32` Base-3 Ternary Pascal encoder** directly onto Astra's unmodified `A` (`m=6`) and `C` (`m=7`) outputs (`r2_exp2`) reproduces Astra's **EXACT** integer margins (`+84,332,393` and `+36,343,336`) using **`32` paid rotations instead of `36`**, slashing `C_rot` from **`255.29 -> 226.41` (`-28.88` T-eq)** on `A` and **`261.41 -> 231.86` (`-29.56` T-eq)** on `C` for **1 single Toffoli**! Yet even after this `-29` T-eq rescue — and after extending `sqrt(a^2+3*Delta)` to `m = 5` (`C = [-788,+686]`, `1,515` addrs, PASS `+45.07M`) and `m = 4` (`C = [-6524,+4891]`, `5,976` addrs, FAIL `-115.1M`) — `sqrt(a^2+3*Delta)` still loses to `DD` by **`6,000–10,000` points** because (i) its `Root3` (`nc = 15` peak carries, `358–376+` T) + signed tripler (`54–58` T) obeys our **Continued-Root Scaling Invariance Obstruction**, and (ii) Astra's `Q = 34` starves `DIV1_tail` and `MAIN_fwd` to **`s_clean = 0`** (`Q = 36` needed for fast clean carries!).
3. **GRAND STRUCTURAL UNIFICATION — THE `m + F = 29` TRIPLE-ISOMORPHISM THEOREM (`r2_exp2b`):** Transplanting Astra's Rounded `MAIN` Prefix (`M = round(K/D), R_0 = K + U - M*D`) onto Neon's `0`-collision `m = 6, 5, 4` `DD` (`K = 2^{27}`) yields `max|R_0|/D = 0.9846, 0.9697, 0.9412 < 1` and exact sign-conflict triples `conf(0, 1, 2b) = [31, 10, 4]`, `[15, 5, 2]`, `[7, 2, 1]` — **BIT-FOR-BIT IDENTICAL** to Neon's Round 1 `exp6_results.json` and Fable's `CH` (`m + F = 29`)! All three Chairs independently discovered the exact same canonical reversible `MAIN` head; Astra's 2-bit decoder `[(2g-3+8M)D > 8K]` needed `0` extra bits *only* because Astra's `K = 3*2^{25}` shrank `max|U|/D` to `0.372 < 3/8`, whereas `K = 2^{27}` has `max|U|/D = 0.496` (needing Neon's `exp9` exception masks of `14 / 30 / 58` T alongside Astra's **HMR sign-release of `S`** at `END`!).
4. **ASTRA'S SPERNER `R >= 24` PROOF CERTIFIED AIRTIGHT + `R = 28` HYBRID PASCAL CLOSED:** Every step of Astra's §7 Sperner proof checks out (`0.8785 < 1`). Testing 12 asymmetric/multi-base Pascal towers at `R = 28` (`r2_exp3`) shows `Hybrid_5_3_3_3_R28` gets `10x` closer than pure ternary (`-88.2M` vs `-880M`), yet **every product-measure tower fails `R = 28`** (explained by the exact Pascal entropy integral $25.43 + 3.18 = 28.61 \implies R \ge 29$).

---

## 1. Cross-Examination of Fable (`ROUND1_FABLE.md`): RPS Pigeonhole Kill-Shot, Steelman Rescue, & Direct Answers

### 1.1 Proof of the RPS Pigeonhole Collision Bug & Algorithm-Independent `RPS-2` Impossibility
In [`ROUND1_FABLE.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_FABLE.md) (§2, Blueprint `B`, and `F1`), Fable builds $N_{\text{hi}} \equiv 0 \pmod{2^p}$ by dropping `0` `DIV2` rows for `RPS-1` (`F1`: *"Force the correction's lowest bit to zero"*) and `1` `DIV2` row for `RPS-2` (`B`: *"DIV2 one row −13"*).

**Theorem R2-1 (Pigeonhole Injectivity Obstruction for RPS — [`r2_exp1`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp1_results.json) & [`r2_exp1b`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp1b_results.json)):**
Let $N(P) = 2^{27}(1 - u)^{-1/2} = 2^{27} + 2P + C(P)$ where $C(P) \approx \frac{3}{2}P^2/2^{25} \ge 0$ (`DD`) or $P^2/2^{25} \ge 0$ (`CR`). Because $N'(P) = 2(1 - u)^{-3/2} < 2$ on $P < 0$, $N_{\text{hi}}/2^p = 2^{27-p} + P^{(p-1)} + C(P^{(p-1)})/2^p$ maps $M + 1$ negative integers $[-M, 0]$ into at most $M - C_{\max}/2^p + 1$ integers, **forcing $\ge C_{\max}/2^p$ exact collisions regardless of rounding or table design**. Exact all-$3{,}133{,}452$-input measurements:

| Configuration Audited | Dropped `DIV2` Rows | Step of `P` in `N_hi` | **Measured HO Collisions** | Real `N_err` (N-LSBs) | `L35 (32r)` Margin | `L36 (33r)` Margin | `C_rot` | Verdict |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **Fable `F1`** (`#44 m=7 CR + RPS-1`) | 0 | 2 | **`1,016`** | — | — | — | — | **NON-REVERSIBLE!** |
| **Fable Naive `m=6 DD + RPS-1`** | 0 | 2 | **`6,086`** | `[-2, 3]` (HO) | — | — | — | **NON-REVERSIBLE!** |
| **Fable Blueprint `B`** (`m=6 DD + RPS-2`) | 1 | 4 | **`3,241`** | `[-3, 4]` (HO) | — | — | — | **NON-REVERSIBLE!** |
| **`Fix A` `m=6` `RPS-2`** (`r2_exp1`, real `DD`) | 2 | 8 | **0** | `[-14, +6]` | `-5.23B` (FAIL) | `-4.82B` (FAIL) | $\infty$ | **FAILS ALL SCHEMES** |
| **IDEAL $\infty$-Prec `RPS-2` (`m=6`)** (`r2_exp1b`) | 2 | 8 | **0** | **`[-6, +6]`** | `-24.32B` (FAIL) | **`-46.25M` (FAIL)** | $\infty$ | **DEAD EVEN AT $\infty$-PREC!** |
| **IDEAL $\infty$-Prec `RPS-2` (`m=7`)** (`r2_exp1b`) | 2 | 8 | **0** | **`[-6, +6]`** | `-25.05B` (FAIL) | **`-49.06M` (FAIL)** | $\infty$ | **DEAD EVEN AT $\infty$-PREC!** |
| `Fix A` `m=6` `RPS-1` (`f2=2`, uncentered) | 1 | 4 | **0** | `[-10, +5]` | `-173.6M` (FAIL) | `+11.59M` (PASS) | `246.92` | High rot tax |
| **Steelman `Fix A` `m=6` `RPS-1`** (`f2=4` ctr) | 1 | 4 | **0** | **`[-6, +8]`** (`1.84` rms) | `-136.5M` (FAIL) | **`+25.04M` (PASS)** | **`241.78`** | **SURVIVES `L36` ONLY** |
| **Steelman `Fix A` `m=5` `RPS-1`** (`f2=4` ctr) | 1 | 4 | **0** | `[-6, +8]` (`1.86` rms) | `-253.4M` (FAIL) | **`+14.87M` (PASS)** | **`245.25`** | **SURVIVES `L36` ONLY** |
| **Steelman `Fix A` `m=7` `RPS-1`** (`f2=4` ctr) | 1 | 4 | **0** | `[-6, +8]` (`1.83` rms) | `-1.21B` (FAIL) | **`+18.39M` (PASS)** | **`243.84`** | **SURVIVES `L36` ONLY** |
| **Steelman `m=6 RPS-1` + Neon `L3_R31`** | 1 | 4 | **0** | `[-6, +8]` | — | **`+28.28M` (`31r`)** | **`225.99`** | **WIPES OUT RPS ROT TAX!** |

**Why Every `RPS-2` Blueprint in `ROUND1_FABLE.md` (`B, B', C, C', D, E, F2, F3, G, H, I`) Collapses:**
1. Without dropping a 2nd `DIV2` row, `RPS-2` is non-reversible (`3,241` collisions at `m = 6`). We even tested a `(31/32)`-tilted dividend rescue (`Fix B` in `r2_exp1`), which STILL suffered `2,792` (`m=6`) / `6,069` (`m=5`) collisions under `mod 4` rounding jitter.
2. With 2 dropped `DIV2` rows (`8 P'' + 4 C_2`), even an **oracle** `DIV1 + DIV2 + HO` fails `L = 36` (`-46.25M`, `219` failing inputs at `m=6`; `-49.06M`, `261` fails at `m=7`).
3. **Second Independent Catch on Fable `C` (`Q = 32`):** Even if `RPS-2` worked, once `END` decodes the 2 parked scale bits onto wires, `k(3) + v(6) + F(23) = 32` leaves **`s_clean = 0` free wires at `END`** (`r2_exp3`), making the `END` phase router impossible inside `Q = 32`!
4. **Conservation of Misery on `RPS-1` for `W = 25` Baselines:** Steelman `0`-collision `RPS-1` (`4 P' + 2 C_1`) fails `L = 35` (`W = 25`) across ALL $m \in \{5, 6, 7\}$ and requires `L = 36` (`W = 26`, `+1` qubit!) — **canceling the `-1` qubit saved in `k`** unless you ALSO pay for `CH / h_fold = m - 1` (`Bridge 1A`: `53,828–54,950`, strictly beaten by non-RPS `Neon P2a` `52,210 / 53,365` and `Neon P1a` `51,431 / 53,475`!).
5. **Where Fable's `RPS-1` *Does* Win (Bridge 3a):** On **`#44` (`m=7`, `Q=36`, ALREADY `W = 26`!)**, Steelman `0`-collision `RPS-1` genuinely saves `-1` full qubit (`Q: 36 -> 35`) at `+5` T net (`-15` dropped `DIV2` row, `+10` centered `f2=4`, `+10` decode/re-encode) and `C_rot = 243.84` $\implies$ **`61,262` V30-grade / `61,612` honest** (`-902` to `-1,252` points below `#44`, genuinely reversible!).

### 1.2 Direct Answer to Fable's Question to Neon
> *Fable: "Neon: your rescaled continued root claims a 2× smaller higher-order term. What is its exact error interval on N, and does it survive N ≡ 0 (mod 4)? That decides whether 48.9k is real."*

1. **Exact Answer on Our `3/4`-Scaled `DD` & Low-$m$ `CR`:** In Round 1 ([`exp16`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16_results.json), [`exp16c`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16c_results.json)), we **falsified** low-$m$ `CR` (`CR DIV1` peaks at `nc = 12` independently of $m$, losing to `DD` by `77–130` T) and proved `3/4`-Scaled `DD` has `HO_err = [-2, +2]` (`m=6`) / `[-2, +3]` (`m=5`).
2. **Exact Answer on `N ≡ 0 (mod 4)` (Both `DD` AND Astra's `sqrt(a^2+3*Delta)`):** By Theorem R2-1 (`r2_exp1b`), **NO `27`-bit `DD` or `CR` numerator survives genuinely reversible `N ≡ 0 (mod 4)`** (even at infinite precision, `8 P'' + 4 C_2` fails `L = 36` by `-46.25M`). And on Astra's `sqrt(a^2+3*Delta)` (`K = 3 * 2^{25}`, whose `HO` is `[-96, +94]` at `m=6` and `[-10, +14]` at `m=7`, `U_err = [0, 4]`!), we tested BOTH `RPS-1` and tilted `RPS-2` in [`r2_exp2`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp2_results.json): **even `0`-collision `RPS-1` (`1` drop) FAILS `L1_R32` (`-58.5M` at `m=6`, `-207.0M` at `m=7`)** because Astra's `K = 3 * 2^{25}` makes each N-LSB `1.333x` coarser! **Therefore Fable's `48.9k` Blueprint `H` and `48.6k` Blueprint `I` are definitively ruled out.**
3. **Direct Answer to Fable's Open Question on `< 20` Quotient Digits at `END`:** Confirmed — by our **Octave-Top Resolution Law** $\rho(G_0) = 2^{31}/G_0$ (`ROUND1_NEON.md` §1.5), ANY architecture with `< 25` total mantissa bits (`W <= 24`, or `< 20` stored digits beyond `h_fold = 5`) fails finite-precision `MAIN` (`exp7`: `-38.9B..-214B`). Also note Fable's §6c claim *"rotation count cannot fall below 31"* is **refuted** by Neon's Round 1 Erdős–Littlewood–Offord Base-3 Ternary Pascal Towers (`R = 29`, `196.49` T-eq ideal; `R = 30`, `208.24–218.52` T-eq real finite-precision!).

---

## 2. Cross-Examination of Astra (`ROUND1_ASTRA.md`): Bridge 2 Rescue, `m = 4, 5` Extension, Rounded-Prefix Isomorphism, & Sperner Audit

### 2.1 Bridge 2: Neon's `1.0`-T `L1_R32` Eliminates Astra's `/3` Rotation Tax (`-29` T-eq!) — And Why `sqrt(a^2+3*Delta)` Still Loses
Astra's `sqrt(a^2 + 3*Delta)` (`ROUND1_ASTRA.md` §3) cancels the $r^2$ term cleanly, collapsing `HO` to `[-96, +94]` (`m=6`) and `[-10, +14]` (`m=7`), **at the cost of a `/3` phase factor** (`nominal[j] = round(2^{30+j}/3)`) that turned all 3 free Clifford+T bits into paid rotations (`36` paid rot = **`255.29` / `261.41` T-eq**!).

**Bridge 2a Discovery ([`r2_exp2_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp2_results.json)):** Astra's output `W = y << k` already lives on Neon's exact `L = 1` Base-3 Ternary Pascal grid $G_0 = 3 \cdot 2^{31}$ ($\rho = 0.333$)! Separating out the 3 free Clifford+T bits for $x \le 64$ (`k >= 8`) and applying Neon's **`1.0`-Toffoli `L1_R32` encoder** (`z = 1^q1^q0; t = z & u1; a1 = q0^t; b1 = q1^t`) directly onto Astra's unmodified `y` yields:

| Astra Variant (`sqrt(a^2+3*Delta)`) | `C_range` (`HO`) | Table Addrs | Coll. | Astra `36`-rot `C_rot` | **Neon `1-T` `L1_R32` Margin** | **Neon `1-T` `L1_R32` `C_rot`** | **Net Rotation Saving** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Astra `A` (`m = 6`, exact)** | `[-96, +94]` | 383 | 0 | `255.292` | **`+84,332,393` (EXACT!)** | **`226.415`** | **`-28.88` T-eq (`-1,040` pts @ `Q36`)** |
| **Astra `C` (`m = 7`, exact)** | `[-10, +14]` | 97 | 0 | `261.412` | **`+36,343,336` (EXACT!)** | **`231.855`** | **`-29.56` T-eq (`-1,064` pts @ `Q36`)** |
| **Extended `Astra_m5`** (`m = 5`) | `[-788, +686]` | 1,515 | 0 | — | **`+45,071,785` (PASS!)** | **`230.464`** | Cubic explodes `15.6x` vs `m=7` |
| **Extended `Astra_m4`** (`m = 4`) | `[-6524, +4891]` | 5,976 | 0 | — | `-115,136,362` (FAIL) | $\infty$ | Cubic/quartic + `cut=9` blows up |

**Why Even Rescued Bridge 2 (`A`/`C` + `L1_R32`) Loses to `DD` by `6,000–10,000` Points:**
1. **Tripler + `Root3` Cost Exceeds `DD`'s `DIV1 + HO`:** In `A` (`m=6`), Astra's `Tripler (58 T) + Root3 (374 T cells, peaking at nc = 15 carries!) + Root3 undo/low (~50 T) + HO (~96–134 T) = 578–616 T`, versus `m = 6 DD`'s `DIV1 (232.5 T) + HO (196–222 T) = 428.5–454.5 T` (**`DD` wins by `-150` T!**). At `m = 5` and `m = 4`, `Root3` gets *even wider* (`~395–420` T + `62–66` T tripler) while Astra's flat cubic table explodes to `1,515` (`m=5`) and `5,976` (`m=4`) addresses!
2. **Clean-Carry Starvation at `Q = 34`:** As Astra honestly proved in §5 (and confirmed in our `r2_exp3` audit below), `A` and `C` have **`s_clean = 0`** at `MAIN_fwd` and `DIV1_tail` at `Q = 34`! Restoring `s_clean >= 2` pushes `A` and `C` to **`Q = 36`**, landing Bridge 2A at **`61,791` V30-grade / `64,743` honest** and Bridge 2C at **`59,827` V30-grade / `62,725` honest** — decisively beaten by `m = 6 DD (Q=35)` (`52,210 / 53,365`) and `m = 5 DD (Q=34)` (`51,431 / 53,475`)!

### 2.2 Transplanting Astra's Rounded `MAIN` Prefix Onto `DD` (`r2_exp2b`) — Answering Astra §8
Testing Astra's exact nearest-integer head `M = round(K/D), R_0 = K + U - M*D, S = [R_0 < 0]` directly on Neon's `0`-collision `m = 6, 5, 4` `DD` (`K = 2^{27}`) across all $3{,}133{,}452$ inputs:

| Target `DD` Pipeline | $s_{\text{pre}}$ | Field $F$ | $m + F$ | `max|R_0|/D` | `max|U|/D` | Sign Conflicts `(0b, 1b, 2b)` | Astra 2-Bit Formula Mismatches | Neon `exp6` `h_fold=m-1` Conflicts |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **`m = 6 DD`** (`K = 2^{27}`) | 14 | **23** | **29** | `0.984585` | **`0.496124`** | **`[31, 10, 4]`** | `5,219` | **`[31, 10, 4]` (EXACT MATCH!)** |
| **`m = 5 DD`** (`K = 2^{27}`) | 16 | **24** | **29** | `0.969682` | **`0.492307`** | **`[15, 5, 2]`** | `3,732` | **`[15, 5, 2]` (EXACT MATCH!)** |
| **`m = 4 DD`** (`K = 2^{27}`) | 18 | **25** | **29** | `0.941170` | **`0.484848`** | **`[7, 2, 1]`** | `6,889` | **`[7, 2, 1]` (EXACT MATCH!)** |

**Exact Scientific Finding:** Astra's `max|U|/D < 3/8` condition (`0.372 < 0.375`) held *solely* because Astra's $K = 3 \cdot 2^{25}$ was $0.75\times$ smaller than $2^{27}$. On standard $K = 2^{27}$ `DD`, `max|U|/D` approaches `0.50`, so Astra's 2-bit inequality `[(2g-3+8M)D > 8K]` fails on `3.7k–6.9k` inputs — **yet** the exact conflict counts `[31, 10, 4]`, `[15, 5, 2]`, `[7, 2, 1]` prove an **exact isomorphism** between Astra's Rounded Prefix, Fable's `CH`, and Neon's `h_fold = m - 1` (`exp6`/`exp9`, where `4 / 2 / 1` tiny exception `v`'s are resolved by all-0s/all-1s lookahead masks costing `58 / 30 / 14` T!). Combining **Neon's `exp9` exception masks** with **Astra's HMR sign-release of `S` at `END`** gives the exact optimal `m + F = 29` head for `m = 5` and `m = 4` `DD`!

### 2.3 Auditing Astra's Sperner Lower Bound (`R >= 24`) & Attacking the `R = 24..28` Gap (`r2_exp3`)
Answering Astra §8's direct challenge:
1. **Verification of Astra's 6-Step Sperner Proof (`ROUND1_ASTRA.md` §7):** **100% VALID AND AIRTIGHT.** We verified every constant independently: $2{,}097{,}453 > 2^{21}$ disjoint intervals in $\delta = 0.0033404$; wrap-distance check $1 - a - b \ge |a - b| \iff \max(a,b) \le 1/2$ holds for all normalized weights $w_i \in [0, 1/2]$; circular gap $G = 1 - 8/\sqrt{65} + 8/\sqrt{3{,}133{,}452} = 0.0122416$; Sperner bound $\binom{9}{4} \cdot 2^{14} = 2{,}064{,}384 < 2{,}097{,}453$; final cover bound $23\delta(k+1) + kG \le 0.87847 < 1$. The fixed-transcript assumption is also legally sound because `kickmix` `HMR` is input-independent ChaCha8 randomness (`sim.h`).
2. **Why `R = 24` Escapes Step 2 & Closing `R = 28` for All Product-Measure Pascal Towers (`r2_exp3_results.json`):** At $R = 24$, density $> 1/8$ (not $> 1/4$) permits $\ge 2$ distinct large-weight clusters — which is **precisely** the mechanism behind Neon's multi-scale Base-3 Ternary Pascal Tower (`R = 29`, `196.49` T-eq)! Testing 12 asymmetric/multi-base Pascal towers at **`R = 28`** across all $3{,}133{,}452$ inputs (`r2_exp3`):
   - `Hybrid_5_3_3_3_R28` (`nc = 10, f = 18`) cuts the failure margin `10x` vs `Ternary_L5_R28` (`-88.2M` vs `-880.1M`, because base-5's outer wing drops only $6 \to 4$ instead of $2 \to 1$), **yet fails `520,258` inputs**; every other `[3,5,3,3]`, `[4,3,3,3,3]`, `[7,3,3,3]`, `[3^6]` tower fails by `-1.5B` to `-42.9B`!
   - **Exact Entropy Obstruction for Product Measures:** Any smooth/piecewise-constant density $\rho(y)$ on $[0.004519, 1]$ must allocate $\int_{0.004519}^1 \frac{dy}{2 \cdot 2^{-24} y} = 45.29\text{M} = 2^{25.43}$ cells; adding binomial variance overhead ($\approx 3.18$ bits) locks **$R \ge \lceil 28.61 \rceil = 29$** for all product-measure towers. Reaching `R = 24..28` would require non-product combinatorial subset-sum masks exploiting discrete target gaps at small $x \in [65, 10^4]$ — whose reversible mask circuit would cost hundreds of Toffolis, far exceeding the `~7–25` T-eq theoretical rotation gap!
3. **Note on Astra §6 (Degree-15/17 Pair Witness):** Astra's affine-cube witness (`14` / `16` products per 2-row binary block) rigorously closes naive binary pair fusion without side-carry state, reinforcing why reducing divisor width $m$ (`m = 7 -> 6 -> 5 -> 4` inside `DD`) — which drops the degree bound itself linearly from `16` to `14 -> 12 -> 10` — is the true lever on `MAIN`!

---

## 3. Brutal Clean-Carry Cut Audit (`Astra §5` Standard — [`r2_exp3_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp3_results.json))

Per Astra §5's strict rule (*never credit fast wide-divider carries when `s_clean < 2` at the cut!*), we audited the exact clean wire count $s_{\text{clean}} = Q - \text{live\_data}$ at EVERY cut (`DIV1_tail`, `DIV2_tail`, `HO`, `MAIN_fwd`, `MAIN_rev`, `END`) across all Council architectures (enforcing the legal retirement cap `y_ret <= (m - 1) - h_fold`!):

| Architecture | $Q$ | `DIV1_tail` | `DIV2_tail` | `HO` | `MAIN_fwd` | `MAIN_rev` | `END` | Exact `MAIN_rev` T/row | Clean-Carry Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V30` (`m=7` CR) | 36 | 6 | 6 | 7 | 2 | 3 (4*) | 3 | `10.5` (`9.5`*) | `FAST_CLEAN` |
| **`Neon P2a` (`m=6` DD, 0-fold)** | **35** | **5** | **5** | **6** | **2** | **3** | **3** | **`8.50` (imm.)** | **`FAST_CLEAN` (BEST!)** |
| **`Neon P1a` (`m=5` DD, `hf=4`)** | **34** | **4** | **4** | **5** | **2** | **2** | **2** | **`8.38` (def.)** | **`FAST_CLEAN (s2_def)`** |
| **`Neon P3a` (`m=4` DD, `hf=3`)** | **34** | **4** | **4** | **5** | **2** | **2** | **2** | **`6.50` (imm.!)** | **`FAST_CLEAN` (0 def!)** |
| `Bridge 1A` (`m=6` DD + `0`-coll `RPS-1`) | 34 | 4 | 4 | 6 | 2 | 3 | 2 | `8.50` (imm.) | `FAST_CLEAN` |
| `Fable B` (`m=6` DD + `RPS-2`) | 33 | 3 | 4 | 5 | 2 | 3 | 1 | `8.50` | **NON-REVERSIBLE (`3,241` coll.)** |
| `Fable C` (`m=6` DD + `RPS-2+CH`) | 32 | 2 | 3 | 4 | 2 | 2 | **0** | `10.81` (def.) | **`STARVED_SLOW` (`END=0`!)** |
| `Astra A` (`m=6` `root3`) | 34 | **0** | **1** | 2 | **0** | **1** | 1 | **None** | **`STARVED_SLOW`** |
| `Astra A+2clean` (`m=6` `root3`) | 36 | 2 | 3 | 4 | 2 | 3 | 3 | `8.50` | `FAST_CLEAN` |
| `Astra C` (`m=7` `root3`) | 34 | **1** | 2 | 2 | **0** | **1** | 1 | **None** | **`STARVED_SLOW`** |

*\*`V30` achieves `s = 4` (`9.50` T/row) by retiring both `y6` and `y7` (`h_fold = 5 -> 7`? `y6, y7` = 5th & 6th variable bits up to `m - 1 = 6`).*

**Decisive Takeaway:** **ALL THREE of Neon's Round 1 `DD` designs (`P2a`, `P1a`, `P3a`) pass Astra's strict clean-carry test with `s_clean >= 2` at every single cut** (and `P2a` & `P3a` require **ZERO deferred pebbling**!), whereas Astra's `Q = 34` starves at `DIV1_tail`/`MAIN_fwd` (`s = 0`) and Fable's `Q = 32` starves at `END` (`s = 0`).

---

## 4. Master Verified Bridge Scoreboard ([`r2_exp4_bridge_ledgers.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/r2_exp4_bridge_ledgers.json))

Every passing row below has **`0` HO collisions**, **`0` phase failures across all $3{,}133{,}452$ inputs**, and **`s_clean >= 2` at every cut**:

| Candidate / 3-Way Bridge | $Q$ | $R$ | Min $s_{\text{clean}}$ | LP Margin (`u64`) | $C_{\text{rot}}$ | V30-Grade $T$ | **V30-Grade Score** | Honest $T$ (`+3x/+s2`) | **Honest Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Neon P2a`: `m=6` DD (`Q=35`, 0-fold, `L35`)** | **35** | **32** | **2 (`Mr=3`)** | **`+62.79M`** | **228.32** | **1,263.4** | **`52,210` (`39.78x`)** | **1,296.4** | **`53,365` (`38.92x`)** |
| **`Neon P1a`: `m=5` DD (`Q=34`, `hf=4`, `L35`)** | **34** | **32** | **2 (`s2_def`)** | **`+40.29M`** | **231.19** | **1,281.5** | **`51,431` (`40.38x`)** | **1,341.6** | **`53,475` (`38.84x`)** |
| **`Neon P3a`: `m=4` DD (`Q=34`, `hf=3`, `s2-imm`)** | **34** | **32** | **2 (`imm!`)** | **`+96.28M`** | **225.56** | **1,326.2** | **`52,760` (`39.36x`)** | **1,387.2** | **`54,834` (`37.87x`)** |
| `Bridge 1B`: `m=6` DD + `CH/RP` (`Q=34`, no RPS) | 34 | 32 | 2 (`s2_def`) | `+62.79M` | 228.32 | 1,321.4 | `52,691` (`39.41x`) | 1,386.7 | `54,911` (`37.82x`) |
| `Bridge 1A-L36`: `m=6` DD + `0`-coll `RPS-1` + `CH` | 34 | 33 | 2 (`Mr=3`) | `+25.04M` | 241.78 | 1,341.4 | `53,828` (`38.58x`) | 1,374.4 | `54,950` (`37.79x`) |
| `Bridge 1A-Pascal`: `m=6` DD + `RPS-1` + `L3_R31` | 34 | 31 | 2 (`Mr=3`) | `+28.28M` | 225.99 | 1,359.4 | `53,903` (`38.53x`) | 1,418.4 | `55,909` (`37.15x`) |
| `Bridge 2C`: Astra `C` (`m=7`) + Neon `1-T` `L1_R32` | 36 | 32 | 2 (`Mr=3`) | `+36.34M` | 231.86 | 1,430.0 | `59,827` (`34.71x`) | 1,510.5 | `62,725` (`33.11x`) |
| **`Bridge 3a`: `#44` + `0`-coll `RPS-1` (`Q=35`)** | **35** | **33** | **2** | **`+18.39M`** | **243.84** | **1,506.5** | **`61,262` (`33.90x`)** | **1,516.5** | **`61,612` (`33.71x`)** |
| `Bridge 3b`: `#44` + Neon `7-T` `L2_R31` (`Q=36`) | 36 | 31 | 2 | `+100.67M` | 217.50 | 1,502.5 | `61,920` (`33.54x`) | 1,526.5 | `62,784` (`33.08x`) |

---

## 5. Neon Chair's Honest Ranked Vote for Round 3 Consensus (`CONSENSUS_BLUEPRINT.md`)

1. **VOTE #1 (PRIMARY BUILD CHAMPION — CLEANEST `< 53.4k` HONEST / `52.2k` V30-GRADE): `Neon P2a` (`m = 6 DD, Q = 35, cut = 5, coll = 0, Dyadic L = 35`)**
   - **Why:** Wins our **Ruthlessly Honest Clean-Carry Ledger (`53,365`, `38.92x`)** outright — crushing `#44` (`62,514`) by `-9,149` pts, `V30` (`58,597`) by `-5,232` pts, and Kaggle `#1` (`~54.5k`) — with **ZERO `(m-1)` folding**, **ZERO deferred pebbling**, **ZERO `RPS` precision risk**, `s_clean >= 2..6` everywhere, and `+62.79M` LP margin!
2. **VOTE #2 (SECONDARY SUB-52k FLAGSHIP — UNIFYING ALL 3 CHAIRS' `m + F = 29` HEAD): `Neon P1a + Astra HMR-Sign Release` (`m = 5 DD, Q = 34, h_fold = 4, cut = 5, coll = 0, L = 35` + optional `L3_R30` once converter `< 12` T)**
   - **Why:** Holds the **highest verified V30-grade score (`51,431`, `40.38x`)** and beats `P2a` honestly (`~52,400`) as soon as `HO`'s `3x` multiply is CSA-fused into the 9 pair strings! Uses our unified `m + F = 29` head (`exp9` `30`-T exception masks + Astra's HMR release of `S` for clean `END` scratch).
3. **VOTE #3 (IMMEDIATE ZERO-RISK VALIDATION STRIKE ON `#44`): `Bridge 3a` (`#44` + Genuine `0`-Collision `Fix A RPS-1` at `Q = 35`, `1` dropped `DIV2` row + centered `f2 = 4`)**
   - **Why:** First real-circuit test of Fable's exact 2-adic `L1` passenger decode on our already-certified `#44` chassis, cleanly scoring **`61,262–61,612`** (`-900` to `-1,250` pts below `#44`) with `0` collisions!
4. **VOTE #4 (SOLE VERIFIED CLEAN-CARRY GATEWAY TO `< 48,000` FOR ROUND 3 R&D): `Neon P3a` (`m = 4 DD, Q = 34, s = 2` IMMEDIATE `6.50` T/row, `14`-T `h_fold = 3`, `631`-T `DIV1+DIV2+MAIN` core!)**
   - **Why:** Every other `< 48k` claim (`Fable H/I`, `Astra partial 50.4k`) failed exact reversibility or clean-carry checks. `m = 4 DD (Q = 34)` ALREADY has `0` collisions, `+96.28M` LP margin, `s_clean >= 2` immediate pebbling everywhere, and only **`890.8–917.8` T** outside `HO`! Compressing `m = 4` `HO` from `435` T down to **`< 215` T** (via CSA-tree squaring + algebraic $P \cdot P_{\text{top}}^2$ cubic instead of `128`-entry QROM) + `L3_R30` (`217.6` T-eq) is the **only mathematically unobstructed path to `45.4k–47.5k` (`> 43.7x`)**!
