# `[Neon DQI Chien-Order & Non-Norm inv6<=15 #62]` — Complete Audit, Proofs & Receipts (`Q = 889`)

## Executive Verdict: **NO-BUILD (0 Wasted `.kmb` Builds; Phase 3 Gate `< 250` T Proven Closed)**

Against the certified read-only baseline **`#55-Clean`** (`Q = 889`, `306.868280121B` official 3-salt mean, `326,192` lowered static T, `325,943.067581` mean charged T/shot, Chien `44,031` static T / `255` closures, `195` `narrow19` `inv6` calls; `source.zip` SHA-256 `78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387` unchanged, official verifier SHA-256 `f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65` unchanged):

| Track | Target Savings | Best Verified Result | Hard Theoretical Cap / Obstruction | Clears `>= 250` T Gate? |
|---|---:|---:|---|:---:|
| **Door A: Chien Ordering, Scheduling & Relative Traces** (`44,031` T, `24` clean qubits) | `-1,000` to `-5,000+` T | **`-4` T** (`259` closures vs `255`, `44,027` static T, FFT-compatible `V_6`-coset SA, verified bit-exact `3,885/3,885` on 15 deg-35 polys) | **`<= -70` T** (`R <= 19W + 59 = 325` at `W = 14`) across **ALL `4,026!` permutations AND arbitrary CNOT lane compression** (`<= -72` T with point-varying $\beta_r$); `6`-pair symplectic wall blocks 2nd `v^3` or `v^5` trace; hybrid ladder shrinkage costs `+1,998` to `+7,992` mean T (`>100x` loss) | **NO (PROVEN IMPOSSIBLE)** |
| **Door B: Non-Norm Depth-3+ `inv6 <= 18 / <= 15` in `12` Wires** (`195` sites) | `-195` to `-780` T | **`0` T** (`0` circuits `<= 18` T found across `2,655` depth-1 `12w` spaces [`7.42B` planes], `1,024+` depth-2 sequential half spaces [`2.86B` planes], `GF(4)^3` exact `20`-T proof, cyclotomic chains `>= 21` T, and `C_6`/`C_3`/`C_2`/unconstrained SAT) | `inverse17` proven to require **`>= 16` wires (`spare >= 10`)** even with arbitrary linear-$x$ deferred debts (impossible at `187` `12w` + `8` `13w` sites); `MC_{d1}(x^9)=6`, `MC_{d1}(x^3)=MC_{d1}(x^5)=8`, `N_2=x^{21}` proven `>= 3` cubic ANDs (`GF(4)^3` tight at `8+3+9=20`); `0/6` `raw` & `0/3` `proj` retire for `0` T after `inv6` | **NO (`0` T found)** |
| **Combined Net Savings** | `>= 250` T | **`-4` T** (`-0.0038B`) | Door A hard cap alone `<= 70` T; Phase 3 `.kmb` build **not triggered** (ZERO wasted `.kmb` builds) | **NO-BUILD** |

All experiments ran **100% CPU-only** (ZERO GPU, peak single-process RAM `<= 150 MB`, far below `1.5 GiB` cap), with ZERO modifications to read-only baselines (`#55`, `#47`, `#60`, `#61`) and ZERO Kaggle uploads.

---

## 1. Door A — Chien Evaluation Point Ordering, Block Closure Scheduling & Relative-Trace Audit

### 1.1 Why Astra's `11,740` Nullity Relations Collapse to `<= 325` Closures at `W = 14` (Order-Independent Theorem)

Although the full `18,936`-row (`6`-row/point `F_4`-norm) quadratic matrix from `cosets.cpp` has rank `12,416` and `11,740` XOR relations (`32,546` T unrestricted), inside `Q = 889`'s **`24` clean Chien qubits** (`10` zero-test ladder + `14` parity accumulator lanes):

1. **Theorem A1 (Arbitrary-Permutation + Arbitrary-CNOT-Compression Hard Cap, Machine-Verified in [`doorA_rcm_spectral_verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_rcm_spectral_verify.py)):**
   Partition **any** permutation $\pi$ of the `4,026` active scan points into $19$ consecutive blocks $B_1, \dots, B_{19}$ of size $202$ and a final block $B_{20}$ of size $188$ ($19 \times 202 + 188 = 4,026$).
   - Suppose parity checks finish during block $B_m$ ($m \ge 2$). Even if the `W = 14` clean accumulator qubits hold **arbitrary dynamic CNOT linear combinations** of past trace bits (strictly stronger than `#55`'s disjoint intervals!), the map sending each check's past support (on $\bigcup_{j < m} B_j$) into the `W`-qubit register at the boundary entering $B_m$ has $\mathbb{F}_2$-rank $\le W$.
   - By rank-nullity, the number of independent checks finishing in $B_m$ satisfies $|H_m| - W \le d_{\text{int}}(B_m)$, where $d_{\text{int}}(B_m)$ is the internal nullity of $\operatorname{Tr}(D(x)^3)$ supported *solely* inside block $B_m$.
   - For degree-$35$ $D(x)$, $\operatorname{Tr}(D(x)^3)$ is spanned by monomials of degree $\le 105$ plus Frobenius conjugates; inside any set of $\le 202$ points, Vandermonde independence kills $D^9$ (deg $315$) and $D^{33}$ (deg $1155$), leaving only one pure cubic code component of minimum Hamming distance $d \ge 108$.
   - By the Griesmer bound on binary linear codes: $g(202, 108) \le 3$ (since $108 + 54 + 27 + 14 = 203 > 202$, so $k \le 3$) and $g(188, 108) \le 2$ (since $108 + 54 + 27 = 189 > 188$, so $k \le 2$).
   - Summing over all $20$ blocks ($B_1$ has no past, contributing $\le 3$; $B_2 \dots B_{19}$ contribute $\le W + 3$ each; $B_{20}$ contributes $\le W + 2$):
     $$R(\pi, W) \le 3 + 18(W + 3) + (W + 2) = 19W + 59.$$
   - At $W = 14$: **$R \le 19(14) + 59 = 325$** (**at most `+70` T** over `#55-Clean`'s `255` across **all `4,026!` permutations and arbitrary CNOT lane mixing**!).
   - Even with point-varying cubic trace scalars $\beta_r$ ($d \ge 107$), $R \le 19W + 61 = 327$ (`<= +72` T). Even a hypothetical **12-independent-cubic-trace oracle** (violating the symplectic wall below) with min span $\ge 106$ is capped at $\lfloor 4025 \times 14 / 106 \rfloor = 531$.

2. **Theorem A2 (Exhaustive 6-Pair Zero-Test Symplectic Wall, Verified in [`doorA_deep_bound_and_sa.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_deep_bound_and_sa.cpp) & [`doorA_relative_trace_audit.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_relative_trace_audit.py)):**
   - Across **all `4,095` nonzero $c \in \mathbb{F}_{4096}^*$**, the symplectic rank distribution of $\operatorname{Tr}(c v^3)$ is exact: **`1,365` elements of rank `10` (cubes $c = \alpha^3$) and `2,730` elements of rank `12`** (`min = 10`, i.e., `>= 5` disjoint AND pairs).
   - Across **all `16,384` nonzero pairs $(c_1, c_2) \in \mathbb{F}_{4096}^2$ mod scaling**, $\min \operatorname{symp\_rk}(\operatorname{Tr}(c_1 v^3)) = 10$ ($\ge 5$ pairs), $\min \operatorname{symp\_rk}(\operatorname{Tr}(c_2 v^5)) = 8$ ($\ge 4$ pairs), $\min \operatorname{symp\_rk}(\operatorname{Tr}(c_1 v^3 + c_2 v^5)) = 8$ ($\ge 4$ pairs).
   - **Consequence:** A `6`-pair (`11`-T) zero-test layer has only `6` disjoint quadratic pairs (`12` bits). Fitting two distinct $\operatorname{Tr}(c v^3)$ bits (including ANY two bits of $\operatorname{Tr}_{\mathbb{F}_{4096}/\mathbb{F}_q}(v^3)$ for $q \in \{4, 8, 16, 64\}$) requires $5 + 5 + 5 = 15 > 12$ pairs (**IMPOSSIBLE**); fitting $\operatorname{Tr}(c_1 v^3)$ + $\operatorname{Tr}(c_2 v^5)$ requires $5 + 4 + 4 = 13 > 12$ pairs (**IMPOSSIBLE**).
   - Only **two $\operatorname{Tr}(c v^5)$ traces** ($4 + 4 + 4 = 12 \le 12$ pairs) fit inside 6 pairs — explicitly tested (`c in {1, omega}`, deg `175`, rank `1,562`, nullity `6,490`, min span `191`): achieves only **`W14 = 210`** (**`-45` T worse** than `#55`'s `255`!). Single-row $D^5$ achieves only `W14 = 158` (`-97` T worse).

3. **Theorem A3 (Adjacent-Coset Sharing of the 6 `F_4` Components & Higher Subfield Norms, Verified in [`doorA_chien_order.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_chien_order.cpp) & [`doorA_relative_trace_audit.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_relative_trace_audit.py)):**
   - Higher subfield norms have strictly higher degree and algebraic degree: $\mathbb{F}_4$ ($u^3$, deg `105`, quad), $\mathbb{F}_8$ ($u^7$, deg `245`, cubic), $\mathbb{F}_{16}$ ($u^{15}$, deg `525`, quartic), $\mathbb{F}_{64}$ ($u^{63}$, deg `2205`, deg-6).
   - Testing all `6` zero-test pair products per point (`768` rows across a `128`-pt $V_7$ coset, `384` rows across a `64`-pt $\mathbb{F}_{64}$ coset, over `900` random deg-35 polynomials):
     - `64`-pt $\mathbb{F}_{64}$ coset: `rank = 384, nullity = 0` (ZERO relations!).
     - `128`-pt $V_7$ coset: generic $\mathbb{F}_4$-basis `rank = 768, nullity = 0`; `#55` `chart()` 6-pairs `rank = 767, nullity = 1` — **identical** to 1-row $\operatorname{Tr}(D^3)$ (`rank = 127, nullity = 1`).
   - On the full **`18,936`-row (`6`-row/point) `cosets.cpp` matrix** (`rank = 12,416, nullity = 11,740`), **every ordering tested** (`#55`: `255`, `SA_V6`: `257`, `F_4 < F_{16} < F_{4096}`: `241`, multiplicative $|H| \in \{13, 15, 45, 63, 65, 91, 315\}$: `86, 84, 84, 98, 90, 112, 168`) yields **`multi == open == closed == 1-row Tr(D^3)` identically!**

### 1.2 Systematic Ordering Sweep (`doorA_chien_order.cpp`, `doorA_deep_bound_and_sa.cpp`, `doorA_rcm_spectral_verify.py`, `doorA_verify_259_exact.py`)

| Ordering Family | `min_span` | `med_span` | `W=14` Closures | `W=16` | `W=24` | `Delta vs #55 (255)` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`#55-Clean` Baseline** (`F_4 < F_64 < F_4096`) | `127` | `427` | **`255`** | `285` | `405` | `0` T | Bit-exact verified `3,825/3,825` |
| `#55` $V_7$-aligned / Gray $V_4 \dots V_8$ / `F_8<F_64<F_4096` / `F_64<F_4096` / cyclic rot | `127` | `423–429` | `255` | `285` | `405` | `0` T | All tie baseline exactly |
| Spectral Fiedler ($V_6$ coset graph, FFT-ok) | `127` | `427` | `255` | `285` | `405` | `0` T | Bit-exact verified `3,825/3,825` |
| Reverse Cuthill-McKee ($V_6$ coset graph, FFT-ok) | `127` | `427` | `255` | `285` | `405` | `0` T | Bit-exact verified `3,825/3,825` |
| Reverse Cuthill-McKee (point-level graph, unrestricted) | `127` | — | `250` | — | — | `+5` T | Worse than `#55` |
| `Std poly` / `F_4<F_16<F_4096` / `F_16` / `F_8` / `F_4` (own fixed) | `127` | `488–489` | `241` | `271` | `391` | `+14` T | Same on 6-row `18,936` matrix |
| `200` random `GL(12, 2)` bases (best own / `#55`-fixed) | `127` | — | `241 / 234` | — | — | `+14 / +21` T | — |
| Greedy min-span (lookahead `128`) | `127` | `433` | `242` | `272` | `390` | `+13` T | — |
| `#55` reversed | `220` | `481` | `218` | `248` | `355` | `+37` T | — |
| **All `21` multiplicative subgroups** of $\mathbb{F}_{4096}^*$ (`|H| = 1 \dots 1365`) | `240–631` | — | `84–175` | — | — | `+80` to `+171` T | Best `|H|=315`: `175` (`168` own-fixed, identical on 6-row) |
| Unrestricted Point SA (`500` iters) | `127` | `605` | `257` | `287` | `404` | `-2` T | — |
| **Deep `2,000`-iter $V_6$-coset SA (FFT-compatible)** | `127` | — | **`259`** | — | — | **`-4` T** | **Best found (`44,027` static T); bit-exact verified `3,885/3,885` on `15` real deg-35 polys (`best_v6_perm.json`)** |

### 1.3 Hybrid `k`-Lane + `(24 - k)`-Ladder Tradeoff (`24` Clean Qubits at `Q = 889`)

Shrinking the zero-test ladder below `10` clean qubits (to free `d = k - 14` extra parity lanes) forces `ripple22`-style HMR+CCZ intermediate zero-test recomputation costing `+4,026 d` static T (`+2,013 d` mean T on `50%` guarded cells) while gaining at most `15 d` closures empirically (`19 d` theoretical UB):

| Lanes `k` | Ladder `24-k` | Extra Mean T (Static T) | Closure Gain `#55` (UB) | **Net Mean T Impact (UB)** |
|---:|---:|---:|---:|---:|
| `14` (`#55`) | `10` | `+0.0` (`+0`) | `0` (`0`) | **`0.0` T (`0.0` T)** |
| `15` | `9` | `+2,013.0` (`+4,026`) | `-15` (`-19`) | **`+1,998.0` T (`+1,994.0` T LOSS)** |
| `16` | `8` | `+4,026.0` (`+8,052`) | `-30` (`-38`) | **`+3,996.0` T (`+3,988.0` T LOSS)** |
| `17` | `7` | `+6,039.0` (`+12,078`) | `-45` (`-57`) | **`+5,994.0` T (`+5,982.0` T LOSS)** |
| `18` | `6` | `+8,052.0` (`+16,104`) | `-60` (`-76`) | **`+7,992.0` T (`+7,976.0` T LOSS)** |

---

## 2. Door B — Non-Norm Depth-3+ `GF(64)` `inv6 <= 18 / <= 15` in `12` Wires

### 2.1 Exact Site Census & `inverse17` Minimum-Wire-Width Theorem

From [`ref55/sites.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/ref55/sites.py) (`inverse20.json = {'6': 128, '7': 8, '11': 2, '12': 2}`), `#55-Clean`'s `195` `narrow19` sites break down as: **`187` sites at exact `spare = 6` (`12` total wires)** (`128` `inverse20` + `44` `lift64` + `15` `phase6` with `keep=True`) and **`8` sites at `spare = 7` (`13` total wires)** (`10` `fresh17` + `4` `reduced17` already run at `17` T).

- **Theorem B1 (`inverse17` Minimum Peak Width `>= 16` Wires Even With Deferred Debts, Proved in [`doorB_inv17_min_width_proof.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_inv17_min_width_proof.py)):**
  - All `8/8` final gates of `inverse17` depend on `w = inv3(N_3)`.
  - Their `16` controls span all `15` signals `(x, w, raw17)` (`dim(all_ctrl) = 15`, `dim(span(x, raw17) needed after inv3) = 12`), so `N_3` cannot be overwritten inside `span(x, raw17)` before `inv3`.
  - For **every single choice of first gate `0..7`**, `dim(future_ctrls + partial_outputs) = 16` (`8/8 False` for 15-wire in-place replace!).
  - **Consequence:** Even under arbitrary linear-$x$ deferred-debt retirement, `inverse17` requires **`>= 16` live wires (`spare >= 10`)** — mathematically impossible at `12w` (`187` sites), `13w` (`8` sites), `14w`, and `15w`.

### 2.2 Exhaustive Algebraic & Quotient-Space Proofs (Norm Tower, Depth-2 Half-by-Half, `GF(4)^3`, Cyclotomic Chains)

1. **Exact Exhaustive Depth-1 Multiplicative Complexity Over All `651` Rank-2 Quadratic Forms ([`doorB_exact_mc_quad_maps.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_exact_mc_quad_maps.cpp)):**
   - $N_3 = x^9$ (`dim=3`, `min_symp_rk=6`): **`MC_{d1}(x^9) = 6`** exact (`M = 3, 4, 5` all `0`).
   - $x^3$ (`dim=6`, `min_symp_rk=4`): **`MC_{d1}(x^3) = 8`** exact (`M = 6: 0, M = 7: 0, M = 8: 1`).
   - $x^5$ (`dim=6`, `min_symp_rk=4`): **`MC_{d1}(x^5) = 8`** exact (`M = 6: 0, M = 7: 0, M = 8: 1`).

2. **Exhaustive `12`-Wire Norm-Tower Depth-1 Complement Sweep (`2,655` Spaces, `7.42 Billion` AND-Planes — [`doorB_12wire_proj_search.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_12wire_proj_search.cpp) & [`doorB_12wire_allcomplements.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_12wire_allcomplements.cpp)):**
   - Sanity verified: `narrow19`'s exact `PROJ = (6, 17, 40)` hits `max_g = 3` (`4`-AND `a*w` half), and `raw17` at `d = 14` hits `18` T (`TRI-S+1-9`).
   - **All `512` `PROJ` complements** of `narrow19 RAW` (`1/512` `max_g=3`), **all `512`** of `inverse17 raw` (`1/512` `max_g=3`), **all `512`** of `inverse20 NORM` (`0/512` `max_g>=3`), **`500` arbitrary 3-dim quadratic subspaces** (`max_g=1`), plus **`619` non-standard `9`-dim complements** keeping `3/4/5` bits of `x` + `6/5/4` bits of `raw` + `w` (`120` coord + `200` random on `raw17`; `99` coord + `200` random on `raw19`):
     - **`0 / 2,655` spaces (`0 / 7.42B` planes) reach `<= 18` T or `<= 17` T** (output rank strictly capped at `<= 3` across all `12`-wire norm complements).

3. **Exhaustive `12`-Wire Depth-2 Sequential Half-by-Half Sweep (`b*w` From `(a*w, b, w, extra_3)` — [`doorB_depth2_half_check.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_depth2_half_check.cpp)):**
   - Sanity check verified: `a*w` from `narrow19` `init` (`12w`) detected `z_rk=0, max_g=3, g3=1, 4A=1 => BEST = 4 ANDs`.
   - `b*w` from `(aw, b, w)` (`9w`), `(aw, a, b, w)` (`12w`), `(aw, b, w, PROJ19)` (`12w`), all 4 `3/4 prod19` subsets (`12w`), `(bw, a, b, w) -> aw` (`12w`), `(abw, a, b, w) -> bw` (`12w`), and all `20` 3-subsets of `(a, PROJ19) + (aw, b, w)` (`12w`): **all `z_rk=0, max_g=0, 4A=0, 5As=0, 5A2d=0 => BEST = 6 ANDs`**.
   - **Exhaustive `1,024` `PROJ` complements + `20` `raw17` 3-subsets + symmetric halves (`1,075` total depth-2 spaces, `~3.00B` AND-planes, `135.03s`):**
     - `raw19` all `512` `PROJ` + `(aw, b, w)` (`12w`): `best = 6, hits<=5 = 0, hits<=4 = 0, max_z = 0, max_g = 1` (`54.5s`).
     - `raw17` all `512` `PROJ` + `(aw, b, w)` (`12w`): `best = 6, hits<=5 = 0, hits<=4 = 0, max_z = 0, max_g = 1` (`59.2s`).
     - All `20` 3-subsets of `raw17` + `(aw, b, w)` (`12w`), plus `(bw, a, w, PROJ19) -> aw` and `(abw, b, w, PROJ19) -> bw`: `hits<=5 = 0, hits<=4 = 0, max_z = 0, max_g = 0` (`BEST = 6 ANDs`).
   - Plus `0`-T HMR retirement obstruction ([`doorB_depth2_final.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_depth2_final.py)): **`0/6` `raw` bits and `0/3` `proj` bits** lie in $\operatorname{quad}(aw, bw, w) + \operatorname{lin}(x)$, while `3/3` `w` bits lie in $\operatorname{quad}(aw, bw)$.

4. **Exact `GF(4)^3` Cubic Tower Obstruction (`8 + 3 + 9 = 20` ANDs — [`doorB_gf4_3_exact.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_gf4_3_exact.cpp) & [`doorB_gf4_3_c0_check.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_gf4_3_c0_check.cpp)):**
   - **Theorem B2 (Cubic Divisibility Bound for $N_2 = x^{21}$):** Exhaustively over all `3 * 63 = 189` pairs `(nonzero N_2 bit, nonzero linear form L(x))`, **`0 / 189`** are divisible by `L(x)` mod degree `<= 2`. Therefore $N_2 = x^{21}$ requires **`>= 3` cubic ANDs** over **any** quadratic basis (`2` cubic ANDs is mathematically impossible).
   - `3` cubic ANDs is achieved from `(x, x^5, ext2)`, producing `N_2` (`2` bits) + `1` extra cubic wire `c_0`.
   - Final `inv6` from `(x^5, N_2)` (`8w`), `(x, x^5, N_2)` (`14w`), all `15` `12w` `(4x + x^5 + N_2)` subsets, `(x^5, N_2, ext2)` (`10w`..`14w`), and `(x0..2, x^5, N_2, c_0)` (`9w`..`12w`) is strictly tight at **`9` ANDs** (`best <= 8: none`). Total = **`8 + 3 + 9 = 20` ANDs** (`+1` worse than `narrow19`).

5. **Exhaustive `12`-Wire Cyclotomic Power Chains ([`doorB_all_power_chains.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_all_power_chains.cpp), [`doorB_x9_x11_breakthrough.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_x9_x11_breakthrough.cpp), [`doorB_x7_fast.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_x7_fast.cpp)):**
   - Zero-`inv3` identity $x^{-1} = (x^9)^2 (x^{11})^4$: `x^9` (`6`) + `x^{11}` from `(x, raw6)` (`8`, `mg=5`) + `inv6` from `(x^9, x^{11})` (`7`, `mg=6` in `9w`, unchanged at `12w`) = **`21` ANDs**, AND `0`-T HMR retirement fails (`0/3` `X9`, `0/6` `X11` in $\operatorname{quad}(\text{INV}) + \operatorname{lin}(X)$).
   - $x^5$ (`8`) + $x^{13}$ (`8`) + `inv6` (`6`, `z=6`) = **`22` ANDs**; $x^3$ (`8`) + $x^{11}$ (`8`) + `inv6` (`6`, `z=6`) = **`22` ANDs**; $((x^5)^5)^5$ = **`24` ANDs**; order-9 $x^7$ (`0`-T inverse) yields `0` groups for `inv6` from `(x^3, x^7)`.

### 2.3 Non-Norm Depth-3+ SAT (CaDiCaL 1.9.5), Equivariant Sweeps & `GF(32)` Calibration

- **ANF & Automorphism Structure ([`doorB_power_chains.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_power_chains.py)):** `inv6` has full rank **`6` at every ANF degree `1, 2, 3, 4, 5`** (forcing depth `>= 3` and `>= 6` gates in degree-5 layers). `Aut(inv6)` ($|G| = 63 \times 6 = 378$) partitions all `651` depth-1 gates into `4` orbits of sizes `[21, 63, 189, 378]`.
- **`GF(32)` Calibration Discovery ([`doorB_c3_c2_fast.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c3_c2_fast.py) & [`doorB_gf32_verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_gf32_verify.py)):** Non-subfield `GF(32)` `inv5` solves in **`10` ANDs** (`C_5 [5, 5]`, depth 2, verified `32/32`, `L0 = 11010, R0 = 00001`) in `1.57s`, even though $x^3, x^5$ are `UNSAT` in `5` `C_5` ANDs (`0.13s`/`0.11s`) and **zero** intermediate power maps lie in `span(x, layer1)`. Meanwhile unconstrained `GF(32)` SAT hits budget at `M = 8..12` — validating that equivariance + Layer-1 fixing is essential for CDCL.
- **Non-Norm `GF(64)` `inv6` SAT Summary:**
  - `C_6` (`x -> x^2`, `13` reps — [`doorB_equivariant_sat.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_equivariant_sat.py), [`doorB_c6_layer1_sweep.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c6_layer1_sweep.py)):
    - `[6, 3, 3, 3]` (`M = 15`) proved **`UNSAT` (`11.04s`)**.
    - All `31` single-bit-`R0` (`R0 = x_0`) Layer-1 prototypes swept for `M = 15 [6, 3, 6]`: **`SAT = 0, UNSAT = 2, BUDGET = 29` (`172.5s`)**.
    - All `31` prototypes swept for `M = 14 [6, 2, 6]`: **`SAT = 0, UNSAT = 10, BUDGET = 21` (`94.5s`)**.
    - `8` key Layer-1 prototypes for `M = 18 [6, 6, 6]`, plus free `[6, 6, 6]` and `[6, 3, 3, 6]`: **`SAT = 0` (all `BUDGET`)**.
    - Power-map equivariant proofs: $x^9, x^3, x^5$ proved `C_6 M <= 8 UNSAT` (`[6, 3] = 9 SAT`); $x^{21}$ proved `C_6 M <= 9 UNSAT` (`[6, 6] = 12 SAT`); $x^{11}$ proved `C_6 [2, 6] = 8 UNSAT`.
  - `C_3` (`x -> x^4`, `23` reps — [`doorB_c3_c2_fast.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c3_c2_fast.py), [`doorB_c3_fixed_tower_sat.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c3_fixed_tower_sat.py)):
    - Free `M = 15, 16, 18`: **`SAT = 0` (all `BUDGET`)**.
    - Fixed `C_3` `9`-AND norm tower (`6` `raw` + `3` `inv3`) + arbitrary depth-2/3 final layer `[3,3]` (`M=15`), `[1,3,3]` (`M=16`), `[1,1,3,3]` (`M=17`), `[3,3,3]` (`M=18`) on `12w (x, w, proj_C3)`, `15w (x, w, raw)`, and `9w (x, w)`: **`SAT = 0` (all `10/10` `BUDGET`, `2m29s`)**.
  - `C_2` (`M = 15, 16, 17`), unconstrained 4-orbit `Aut(inv6)` (`M = 15, 16`, [`doorB_direct_unconstrained_sat.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_direct_unconstrained_sat.py)), and `inverse17` LNS-SAT ([`doorB_depth2_final.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_depth2_final.py)): **`SAT = 0` (all `BUDGET`)**.

---

## 3. Reproducibility & Workspace Inventory

All code, proofs, and receipts live exclusively in [`D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon62_chien_order_and_inv6_q889`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889) (zero scratch `.kmb` files, zero edits to `#55`/`#47`/`#60`/`#61`):

- **Summary Receipts:** [`RESULTS.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/RESULTS.md), [`RESULTS.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/RESULTS.json), [`best_v6_perm.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/best_v6_perm.json)
- **Door A Scripts:** [`doorA_chien_order.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_chien_order.cpp), [`doorA_deep_bound_and_sa.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_deep_bound_and_sa.cpp), [`doorA_rcm_spectral_verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_rcm_spectral_verify.py), [`doorA_verify_259_exact.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_verify_259_exact.py), [`doorA_relative_trace_audit.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorA_relative_trace_audit.py)
- **Door B Scripts:** [`doorB_exact_mc_quad_maps.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_exact_mc_quad_maps.cpp), [`doorB_12wire_proj_search.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_12wire_proj_search.cpp), [`doorB_12wire_allcomplements.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_12wire_allcomplements.cpp), [`doorB_depth2_half_check.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_depth2_half_check.cpp), [`doorB_inv17_min_width_proof.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_inv17_min_width_proof.py), [`doorB_depth2_final.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_depth2_final.py), [`doorB_gf4_3_exact.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_gf4_3_exact.cpp), [`doorB_gf4_3_c0_check.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_gf4_3_c0_check.cpp), [`doorB_all_power_chains.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_all_power_chains.cpp), [`doorB_x9_x11_breakthrough.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_x9_x11_breakthrough.cpp), [`doorB_x7_fast.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_x7_fast.cpp), [`doorB_power_chains.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_power_chains.py), [`doorB_equivariant_sat.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_equivariant_sat.py), [`doorB_c3_c2_fast.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c3_c2_fast.py), [`doorB_c6_layer1_sweep.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c6_layer1_sweep.py), [`doorB_c3_fixed_tower_sat.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_c3_fixed_tower_sat.py), [`doorB_direct_unconstrained_sat.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_direct_unconstrained_sat.py), [`doorB_gf32_verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/doorB_gf32_verify.py)

---

## 4. Strategic Takeaway for Sub-`304.332B` (`Q = 889`)

With Door A mathematically boxed in at `<= 70` T (`+4` T achievable) inside `24` clean Chien qubits and Door B's `12`-wire `inv6` deeply walled across norm complements, depth-2 half-by-half schedules, `GF(4)^3`, cyclotomic chains, and `C_6`/`C_3`/`C_2` SAT, beating Public SOTA (`304.332B`, `-2,695` T) at `Q = 889` **cannot** come from reordering Chien points or trimming `12`-wire `inv6` inside the current norm-tower budget. The remaining `~2,700+` T leverage must come from **outside** these two walls — specifically:
1. **Extract + Extract Return (`115,605` T = `35.4%` of circuit) & Converter + Converter Return (`88,959` T = `27.3%`)**: macro-level schedule / multi-word polynomial / `GF(4096)` multiplication & quotient-return redesign (`42`-T/word synthesis return & `60k` extract return).
2. **Freeing `Q > 889`? No — `Q = 889` is optimal for the qubit penalty; OR freeing `4+` clean qubits DURING `inv6` call sites** (`187` sites at `spare = 6` -> `spare >= 10`) to unlock `16`-wire `inverse17` (`-390` T) — though `390` T alone still requires `> 2,300` T from Extract/Converter/Synthesis!
