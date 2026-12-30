<!-- SPDX-License-Identifier: Apache-2.0 -->
# Track 1 Report: Sub-889 Q Breaker (`Q = 852..879` on Multi-Place QV2)

**Executive Verdict: HONEST `NO-GO` for reaching `< 306.23 B`, `< 295 B`, or `<= 280 B` via `Q < 889` on Multi-Place QV2 (`17` quadratic places).**

We constructively broke **both** `24`-qubit scratch barriers (`GF(2^24)` `emit_prefix` / `divide` AND `S2` `Y = qN + PD`, escaping `METHOD.md` Sec. 1's bilinear lower bound!) down to **`+13 Q` / `+14 Q` scratch** (`Q = 878..879` at `865` live) with **bit-exact, HMR-phase-exact verified circuits** in [probe_sub889.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track1_sub889_width/probe_sub889.py). However, exact circuit accounting against `#76`'s `evidence.zip` call census proves that **every** sub-`889` mechanism on multi-place QV2 incurs **`12×–15×` more Toffoli overhead than the quadratic qubit-width reward** (`>= +108,030 T` vs `+7,443 T` break-even at `Q = 879`; `>= +122,200 T` vs `+9,726 T` break-even at `Q = 876`).

---

## 1. Baseline Reference & Exact Width Economics (`CERTIFIED` / `VERIFIED`)

Baseline `#76` (`CERTIFIED`, `R0 = 1.1912604648115832`, `Score = R0 * Q^2 * mean_T`):
- **`Q = 889`**, **`mean_T = 325,266.923695`**, **`Score = 306.231705 B`** (`S1: 115,039`, `Term: 13,516`, `S2: 63,820`, `S3: 88,927`, `Chien: 43,965`).
- Peak composition across all 9 stages: `extract` (`864 + 25` via `lift64`, `864 + 24` otherwise), `extract_return[a=16..9]` (`840 + 24 carry + 1 E + 24 scratch = 889`), `terminal / synthesis / converter / chien / returns` (`852 (N,D) + 12 carry[12:] + 1 gauge.flag + 24 scratch = 889`).

| Target `Q` | Composition | `ΔQ` | Same-T Score (`B`) | Break-even `ΔT` vs `#76` | Max `mean_T` for `295 B` | Max `mean_T` for `280 B` |
|---:|---|---:|---:|---:|---:|---:|
| `889` | `865 live + 24 scratch` (`#76`, `CERTIFIED`) | `0` | `306.23` | `0` | `313,337` (`-11,930`) | `297,405` (`-27,862`) |
| `879` | `865 live + 14 scratch` (`VERIFIED` prims) | `-10` | `299.38` | `+7,443` | `320,507` (`-4,760`) | `304,210` (`-21,057`) |
| `878` | `865 live + 13 scratch` (`VERIFIED` prims) | `-11` | `298.70` | `+8,201` | `321,238` (`-4,029`) | `304,904` (`-20,363`) |
| `876` | `852 live + 24 scratch` | `-13` | `297.34` | `+9,726` | `322,706` (`-2,561`) | `306,297` (`-18,970`) |
| `866` | `852 live + 14 scratch` | `-23` | `290.59` | `+17,507` | `330,203` (`+4,936`) | `313,413` (`-11,854`) |
| `865` | `852 live + 13 scratch` | `-24` | `289.92` | `+18,300` | `330,967` (`+5,700`) | `314,137` (`-11,130`) |

---

## 2. Constructive Narrow-Scratch Primitives (`VERIFIED` Bit-Exact + HMR Phase-Exact)

All primitives below were executed in [probe_sub889.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track1_sub889_width/probe_sub889.py) (results in [probe_sub889_results.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track1_sub889_width/probe_sub889_results.json), CPU-only, `1.92 s`, `25.3 MB` tracemalloc peak, `0` value errors, `0` phase errors, all negative controls triggering `~50%` phase errors).

### 2.1 Artin-Schreier LDU `GF(2^24)` Multiplier & Locally-Closed Divider (`+13 Q` / `+14 Q`)

For any unit `s = (s_0, s_1) ∈ GF(2^24)\{0}`, let `f = [s_0 == 0]`. Swapping `cswap(f, s_0, s_1)` transforms `s` into `s' = (s_0', s_1')` with `s_0' != 0` unconditionally (`s' = s·θ^{-1}` when `f = 1`). Letting `y = s_1' / s_0'`, the `2×2` multiplication matrix over `GF(2^12)` factors as:
$$M(s') = s_0' \begin{pmatrix} 1 & 0 \\ y & 1 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ 0 & 1 + y + \Delta y^2 \end{pmatrix} \begin{pmatrix} 1 & \Delta y \\ 0 & 1 \end{pmatrix}$$
- **Artin-Schreier Bijection (`VERIFIED`):** `g(y) = y + Δ y^2` is `GF(2)`-linear with rank `11` and 1-bit kernel `{0, Δ^{-1}}` (`Δ^{-1} = 2545`, parity mask `2369`, kernel bit `0`). Storing `1` kernel bit `k` maps `(s_1 = y, k = 0) <-> (s_1 = 1 + y + Δ y^2, k)` reversibly at `0 T`, saving `42 T`/target at `+14 Q` (`+13 Q` computes `(1 + y + Δ y^2) t_1` in `2 × 42 = 84 T` without `k`).
- Applying the `f`-controlled compensating `θ`-shift **after** `u' = s'·t` (by commutativity) makes the deferred `12`-bit HMR mask (`old t_1`) **strictly `f`-independent**. All four intermediate HMR masks `(my, mu0, mu1, ms0_inv)` are repaid simultaneously in one `#76` `phase6.phase` call (`76 T`, `+12 Q`).
- Inverting `M(s')` gives a **100% locally-closed** `GF(2^24)` divider (`t <- s^{-1}·t`, zero unpaid masks) replacing `npclose._body` (`338 T`, `+24 Q`) at `+14 Q`.

| Primitive (`VERIFIED`) | Peak Scratch | Exact T Cost | Baseline `#76` T | Delta T | Trials / Errors | Neg. Control |
|---|---:|---:|---:|---:|---|---|
| `gf24_emit_prefix` (`13Q_no_k`, 1 tgt) | **`+13 Q`** | **`634 T`** (`334 + 300k`) | `99 T` | `+535 T` (`+201/tgt` amort.) | `129` / `0 val, 0 ph` | `57/100` |
| `gf24_emit_prefix` (`14Q_with_k`, 1 tgt) | **`+14 Q`** | **`592 T`** (`334 + 258k`) | `99 T` | `+493 T` (`+159/tgt` amort.) | `129` / `0 val, 0 ph` | `58/100` |
| `gf24_divide` (`npclose` repl., closed) | **`+14 Q`** | **`747 T`** | `338 T` | **`+409 T`** | `129` / `0 val, 0 ph` | `52/100` |

### 2.2 Dirty-Borrow + Residue-Correction `S2` Synthesis (`Y = q_i N + P D` at `+13 Q` Scratch)

Escapes `METHOD.md` Sec. 1 by borrowing `24` dirty live qubits (`heads[0]` for steps `i = 32..1`; `other` + split `D[34]` via `D = D_{<34} + D_{34} X^{34}` at boundary `i = 0, r = 34`):
1. Runs all `r + 2` evaluations at **`+0 Q` clean scratch** and **`0` extra T**, leaving `out[0] = Y_0 + w_0`, `out[1] = Y_1 + w_1`, and `Y_2..Y_{r+1}` clean.
2. Replaces `P <- D(α_i)·P(α_i) = Y(α_i)` via Artin-Schreier (`+13 Q` clean), subtracts `Σ_{j>=2} Y_j α_i^j` (`0 T`) to isolate `(Y_0, Y_1)` in `P`, and restores `(w_0, w_1)` at **`0 T`** (at `i = 0`, `D[34]` is restored first via `Y'_1 = hi(P(α)D_{<34}(α)) + hi(Σ_{j>=2} Y'_j α^j)`, adding `+168 T`).
3. **Verified Exact Cost across all `33` `S2_fwd` steps:**
   - `+13 Q` (`Q = 878`): `32 × 634 + 802` = **`+21,090 T`** (`0` val/phase errors across `r = 3, 10, 33, 34`; neg control `17/40`).
   - `+14 Q` (`Q = 879`): `32 × 592 + 760` = **`+19,704 T`**.
   - Strictly improves upon `neon_width`'s non-constructive `+24,948 T`, yet `S2_fwd` alone still exceeds the entire circuit's `+7,443 T` break-even by `2.65×`.

### 2.3 Narrow-Scratch `Chien` & `Terminal` (`VERIFIED` / `PROJECTED`)

`Chien` and `Terminal` are **NOT** width bottlenecks:
- **`Chien` (`VERIFIED`, `400` trials each, `0` val/phase errors):**
  - `+12 Q` (`10` ladder + `W=2` acc): `~+229 T` (`PROJECTED` from `trace_plan`).
  - `+10 Q` (`W=0`, `11.0 T/pt`): **`+259 T`** (`VERIFIED`).
  - `+9 Q` (`1` measured triple `d_0 d_1 d_2`, `11.5 T/pt`): **`+2,272 T`** (`VERIFIED`).
  - `+8 Q` (`2` measured triples, `12.0 T/pt`): **`+4,284 T`** (`VERIFIED`).
- **`Terminal` + `Terminal_return` (`PROJECTED`):** All arithmetic is `GF(2^12)` (`inv12` `+12 Q`, `phase6` `+12 Q`, chunked `zero24` `+12 Q`), dropping to `<= +14 Q` for `~+200 T`.

---

## 3. Four-Fold Structural Barrier Proving `NO-GO` on Multi-Place QV2 (`VERIFIED`)

1. **Field-Degree Barrier (Why `GF(2^24)` is Mandatory):** All `4,095` nonzero elements of `GF(2^12)` are valid error locations. Placing a root of `U(X)` at any `a ∈ GF(2^12)\{0}` causes `Ω(X) = Σ_b e_b b U(b) Λ(X)/(X+b)` to drop the `b = a` term whenever `Λ(a) = 0` (`~26%` of shots at `35` nodes), irreversibly erasing `12` bits of `e_a` (`VERIFIED` witness in `probe_sub889.py`: `e_1 = 0x111` vs `0x999` yield identical `Ω = (164, 164)`). Only `x = 0` and `x = ∞` are usable at degree `1` (already consumed by `Terminal`), forcing the remaining `66` words onto degree `>= 2` places (`GF(2^24)`).
2. **Bilinear Rank & Irreducibility Barrier (`+24 Q` vs Half-Word Arithmetic):**
   - For pure bilinear `t <- s·t` in `GF(2^24)` (`all 24 basis maps s -> s·e_j have binary rank 24`, `VERIFIED`) and `Y = qN + PD` (`METHOD.md` Sec. 1), **`k >= 24`** clean scratch qubits are strictly required — not even `k = 23` is possible.
   - Because `N(s) = s_0^2 + s_0 s_1 + Δ s_1^2` has **`0` roots in `GF(2^12)`** (`VERIFIED` exhaustively over all `4,096` elements), **every** `12`-bit half-word factorization of `M(s) ∈ GL(2, GF(2^12))` must compute and uncompute a `GF(2^12)` reciprocal (`>= 498 T` floor vs `99 T`).
   - Exact `#76` `evidence.zip` census counts **`256`** `GF(2^24)` `emit_prefix`/`adjoint_consume` calls (`57` `extract`, `58` `extract_return`, `69` `converter`, `72` `converter_return`), **`41`** `npclose` calls (`33` `S2_ret`, `8` `S3_ret`), **`22`** `stream` calls, and **`33`** `S2_fwd` steps. Even under optimistic shared-`s` amortization and **omitting all `inv24`, `stream`, `s1_dual`, and `jet` overheads**, the strict lower bound is **`+108,030 T` at `Q = 879` (`+14 Q`)** and **`+120,168 T` at `Q = 878` (`+13 Q`)**.
3. **Live-State & `carry` Conservation Barrier (`865 -> 852`):**
   - **Cannot park locally:** `(N, D)` (`852` Q) holds `4095 · 2^{840}` reachable states inside `2^{852}`, yielding only `log_2(4096/4095) = 0.000352` bits of local unused capacity vs `13` bits needed for `carry[12:] + gauge.flag`.
   - **Cannot erase `carry` cheaply:** At `a = 3..16`, `carry = c_{16}` is the alternating product of `14` intermediate degree-`2a` convergents `D^{(a)}(α_a)`. Uncomputing `carry` across `a = 3..16` costs `476` fwd + `490` ret = `966` `mul24`s = **`+95,634 T` gross** (`+89,219 T` net after saving scale-in/wide-inv2/gauge/F1) — AND `S1` still peaks at `864/865 + 24 = 888/889 Q` unless `S1` also pays `>= +33,000 T` for half-word squeezing.
   - **Cannot fuse `S1 + S2` online:** Online multi-place rational interpolation requires storing both `(N_m, D_m)` and `(N_{m-1}, D_{m-1})` (`4m` words -> `~1,584 Q`).
4. **Even `free_width_arch_28`'s `876 Q` S3+Chien (`852 + 24`) Cannot Lower Global `Q` Alone:** `S1` independently peaks at `864/865 + 24 = 888/889 Q`, and `S2` independently carries `13` dead spectators unless `S1` pays `+89.2k T` to erase `carry`.

---

## 4. Exact 5-Stage Global Comparison & Implied Scores

| Architecture / Path | `S1` Q | `Term` Q | `S2` Q | `S3` Q | `Chien` Q | Global `Q` | `ΔT` vs `#76` | Break-even `ΔT` | Score (`B`) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`#76` Baseline** | `889` | `889` | `889` | `889` | `889` | **`889`** | `0` | `0` | **`306.23 B`** | `CERTIFIED` |
| **M2b: All-5 Artin-Schreier (`+14 Q`, `865` live)** | `879` | `879` | `879` | `879` | `879` | **`879`** | **`>= +108,030`** *(S1:`>=+33.0k`, Term:`+0.2k`, S2:`+33.2k`, S3:`>=+41.4k`, Chien:`+0.3k`)* | `+7,443` | **`>= 398.81 B`** | `VERIFIED` prims / `PROJECTED` LB |
| **M2: All-5 Artin-Schreier (`+13 Q`, `865` live)** | `878` | `878` | `878` | `878` | `878` | **`878`** | **`>= +120,168`** | `+8,201` | **`>= 409.05 B`** | `VERIFIED` prims / `PROJECTED` LB |
| **M4: Erase `carry` (`a=3..16`) + S1 `+14 Q` squeeze** | `876` | `876` | `876` | `876` | `876` | **`876`** | **`>= +122,200`** *(carry:`+89.2k`, S1 squeeze:`>=+33.0k`, Term..Chien:`0`)* | `+9,726` | **`>= 409.05 B`** | `PROJECTED` LB |
| **M5: `852` live + `+14 Q` scratch** | `866` | `866` | `866` | `866` | `866` | **`866`** | **`>= +197,249`** | `+17,507` | **`>= 466.81 B`** | `PROJECTED` LB |
| **M6: `Q = 888` squeeze (`neon_width` ref.)** | `888` | `888` | `888` | `888` | `888` | **`888`** | **`>= +28,277`** | `+733` | **`>= 332.11 B`** | `VERIFIED` ref. |

---

## 5. Strategic Recommendation for `< 295 B` and `<= 280 B`

- **CLOSE THE SUB-889 MULTI-PLACE QV2 WIDTH TRACK (`NO-GO`).** `Q = 889` (`865` live + `24` scratch) is a tight local optimum of the multi-place `GF(2^24)` continued-fraction architecture: both dropping live state (`865 -> 852`) and dropping scratch (`+24 -> +13..14` or even `+23`) trigger hard algebraic walls (`+28k` to `+197k T` vs `0.7k–18k T` reward).
- **Where `< 295 B` / `<= 280 B` MUST come from:**
  1. Direct T-count reduction at `Q = 889` (`< 295 B` needs `-11,930 T`; `<= 280 B` needs `-27,862 T`), OR
  2. A **non-multi-place-QV2** decoding algorithm that natively produces `(D, N)` on `852` qubits without a `24`-bit `GF(2^24)` carry (so `S3+Chien` can exploit `free_width_arch_28`'s verified `876 Q` / `0 T` gain!), **while** keeping `S1 + S2 <= 173k T` (`280 B` at `Q = 876` allows `306,297 T` total -> `173,405 T` upstream of `S3+Chien`).

---

## 6. Deliverables & Reproducibility

- [probe_sub889.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track1_sub889_width/probe_sub889.py) — standalone bit-exact + HMR-phase-exact simulator, constructive circuits, barrier witnesses, and `#76` `evidence.zip` read-only audit (`python -B probe_sub889.py`, CPU-only, `1.92 s`, `25.3 MB` tracemalloc peak, `0` errors).
- [probe_sub889_results.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track1_sub889_width/probe_sub889_results.json) — exact machine-readable verification receipt.
- [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track1_sub889_width/REPORT.md) — this report.
