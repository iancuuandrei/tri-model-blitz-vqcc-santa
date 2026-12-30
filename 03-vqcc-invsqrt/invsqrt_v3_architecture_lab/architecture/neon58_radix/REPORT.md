# Short Odd-Divisor Radix-4 Arithmetic for VQCC InvSqrt (`neon58_radix`)

## Executive Verdict

**No sub-58,000 architecture from radix-4 division; no drop-in patch is favorable.** The verified Q36 control [`fusion36`](../chair/fusion36/output/invsqrt.kmb) remains at **59,791.84** (`1,422.0` expected Toffolis, `238.634443` rotation equivalents + `0.25` direct T). Clearing `58,000` at Q36 requires saving **`> 49.7733` expected Toffolis** with zero peak-qubit growth.

Although short odd-divisor divisions (`DIV1` `321.5`, `DIV2` `243.0`, `BM_HEAD + BM + BM_TAIL` `415.25`) account for **`979.75` Toffolis (`68.9%`)** of the Q36 control, **all three radix-4 families—Radix-4 SRT, Biased-Residual Svoboda-Tung prescaling, and Collapsed 2-Digit Non-Restoring—are strictly more expensive in both expected Toffolis and peak qubits than two consecutive `fusion36` radix-2 non-restoring rows** (`32.0 T` at `C=7` in `DIV2`; `36.5 T` at `C=3` in `BM`).

We built executable, bit-exact, measurement-simulated gate-level circuits on `fusion36`'s `Tape` + `Sim` for every architecture (4,096 random-HMR gate-level samples each, zero state/phase errors) and proved three circuit-independent structural obstructions explaining why quantum Toffoli arithmetic inverts the classical CMOS radix-4 tradeoff:

1. **Exact forward optimality of two radix-2 rows (ANF degree theorem):** On the 100%-legal 17-bit subcube $R \in [0, 1023],\, v \in [0, 127],\, s_1 = 0$, exact Mobius transform proves $\deg_{\mathbb{F}_2}(s_2) = 9$ ($\ge 8$ ANDs) and $\deg_{\mathbb{F}_2}(R_2[9]) = 17$ ($\ge 16$ ANDs by $\deg(f) \le M + 1$). Two `fusion36` radix-2 rows achieve **`16.0 T` forward**, hitting the algebraic-degree lower bound with zero slack.
2. **Variable-divisor multiple-formation barrier ($2w + 5 > 2w + 2$ for all $w \ge 0$):** In quantum Clifford+Toffoli arithmetic, sign framing (`±d`) costs `0 T` (ones'-complement CX/X), whereas introducing *any* second magnitude (`{0, 1, 2}` in SRT/Svoboda-Tung or `{1, 3}` in collapsed non-restoring) costs at least $w + 1$ ANDs by exact GF(2) bilinear rank (`8` for SRT `e1*d + e2*2d`, `7` for NR `m*(d^3d)`, `9` for Svoboda-Tung `e1*eps + e2*2eps`; Karatsuba achieves `11`, `9`, `12` ANDs) *plus* `w + 4` ANDs for the wider signed adder. Even with a **0-Toffoli magic quotient-selection oracle**, radix-4 SRT requires $\ge 2w + 5$ ANDs forward (`19 T` LB, `22 T` Karatsuba) vs `2w + 2` (`16 T`) for two radix-2 rows—never crossing over for any variable divisor width $w \ge 0$. Radix-4 SRT only wins on **classical constant divisors** ($w = 0$) where multiple formation is linear (`0 T`).
3. **Pigeonhole storage & reverse-pebbling traps:** Redundant 5-digit sets (`q4 in {-2,-1,0,+1,+2}`) cannot pack into the 2 vacated residual MSBs (388 collisions at `d=385`, e.g., `R=-964, q4=-2` and `R=+576, q4=+2` both yield `(q4 mod 4 = 2, R_after = -194)`), adding `+1` qubit/step plus conversion overhead. Meanwhile, exhaustive Dijkstra search proves `fusion36`'s `10.25 T` reverse cost for `(L=7, C=3)` (`14` rows across `BM` + `BM_TAIL`) is already globally optimal under `pay2` + `BST0`/`CREDIT`, whereas wider radix-4 adders (`L=8, 10, 11`) degrade severely or become infeasible at `C=3`.

All raw measurements, exhaustive checks, counterexamples, and bounds are recorded in [`results.json`](results.json).

---

## 1. Per-2-Digit Gate-Level Comparison (Actual Widths, `Tape` + `Sim`)

Divisor: $d = 2q + 1 = 257 + 2v \in [257, 511]$ ($n = 9$ bits, $w = 7$ variable bits `v[0..6]`, LSB = MSB = `1`).

| Architecture (executable `Tape` + `Sim`) | Select fwd / rev | Multiple fwd (LB) | Single Add fwd / rev | Step Total (fwd + rev) | Extra Qubits / Step & Ancillas | Digit Conv. | Verified |
|---|---:|---:|---:|---:|---|---:|---|
| **Baseline: 2× Radix-2 (`DIV2`, `C=7`)** | `0.0 / 0.0` | `0.0 (0)` | `16.0 / 16.0` | **`32.0 T`** | `+0/step`, `7` free (`Q36`) | `0.0 T` | 4,096 / 4,096 |
| **Baseline: 2× Radix-2 (`BM`, `C=3`)** | `0.0 / 0.0` | `0.0 (0)` | `16.0 / 20.5` | **`36.5 T`** | `+0/step`, `2/3` free (`Q36`) | `0.0 T` | 4,096 / 4,096 |
| **Radix-4 SRT (`q4 in {-2..2}`, Karatsuba `2×7`)** | `14.0 / 6.5*` | `11.0 (8)` | `11.0 / 11.0` | **`62.5 T`** (`70.0` mir.) | `+1/step` + `11` Karat. (`peak 43` local) | `Q+ - Q-` (`+11 T` fwd) | 261,800 PD + 4,096 sim |
| **Radix-4 SRT Magic-0-Sel LB (impossible `Q36`)** | `0.0 / 0.0` | `11.0 (8)` | `11.0 / 11.0` | **`44.0 T`** (`38.0` GF2 LB) | cannot fit `Q36` | `0.0` (ignored) | lower bound |
| **Svoboda-Tung `K=12` Biased Residual (`a=2`)** | `2.0 / 2.0` | `12.0 (9)` | `14.0 / 14.0`† | **`56.0 T`** + `~224 T` pre | `+9` eps + `+5` res + `+1/step` (`peak 50` local) | `Q+ - Q-` + unscale | 1,310,208 exh + 4,096 sim |
| **Collapsed 2-Digit Non-Restoring (`q4 in {±1,±3}`)** | `8.0 / 3.5` | `9.0 (7)` | `9.0 / 9.0` | **`47.5 T`** + `16 T` (`3d`) | `+9` for `d^3d` + `9` mux (`peak 46` local) | **`0.0 T`** (exact) | 4,096 / 4,096 |

*\* Optimal HMR-repay reverse for SRT selection (`0.5 * 4 + 0.5 * 9 = 6.5 T`); exact mirrored reverse measured on `Tape` is `12.0 T` (`70.0 T` total). Note all three radix-4 circuits were benchmarked with **ample ancillas** (`C >= 12`), giving optimistic lower bounds on their reverse adder costs.*  
*† Svoboda-Tung add = `2.0 T` (`+512` bias on top 4 bits) + `12.0 T` (13-bit signed framed adder).*

---

## 2. Detailed Technical Findings by Family

### 2.1 Radix-4 SRT (`q4 in {-2, -1, 0, +1, +2}`) — [`radix4_srt.py`](radix4_srt.py)

* **Minimal-bit PD selection with ones'-complement framing:** For $R_{\text{after}} \in [-\lfloor 2d/3 \rfloor,\, \lfloor (2d-3)/3 \rfloor]$, framing `R[6..10]` by $s = R_{11}$ yields 5-bit unsigned $u = \lfloor |R|/64 \rfloor$ (with symmetric `-1` negative shift) and **64-aligned thresholds**:
  * $t_1(v_6) = 2$ if $v_6 = 0$ ($128$) else $4$ ($256$) — depends on **only 1 bit** of $d$ (`4 ANDs` for `nz`).
  * $t_2(v_6, v_5, v_4) = [6, 7, 8, 8, 9, 10, 10, 11]$ — depends on **only 3 bits** of $d$ (`5 ANDs` for `t2` + `4 ANDs` 4-bit compare + `1 AND` OR with `u4`).
  * `e1 = nz ^ e2` (`0 ANDs`).
  * Exhaustively verified across all **261,800** legal `(d, R_in)` pairs (`0` violations; `max |R_in| = 1360` -> 12 bits signed; `max |R_after| = 338` -> 10 bits signed).
* **Winograd/Karatsuba `2×7` bilinear multiple:** Exploiting `A[0] = e1` and `A[9] = e2` (aliases, `0 T`), grouping `v[0..5]` into three pairs (`3×3 = 9 ANDs`) plus `v6` (`2 ANDs`) forms `A[1..8]` in **`11.0 T`** (vs `14` naive, exact GF(2) rank LB = `8`), with **`0.0 T`** `and_erase` via an invertible 11-wire linear transform.
* **Why it loses even with a magic `0-T` selector:** Because `A[0] = e1` is variable (destroying radix-2's free `c1` alias), the 12-bit signed update costs `11.0 T` forward (`c1..c11`), so `multiple + add = 11 + 11 = 22.0 T` forward vs `16.0 T` for two radix-2 rows.
* **5-vs-4 storage & conversion trap:** After clearing sign-extensions `R[10..11]`, only 2 wires are freed while `(q_s, q_e1, q_e2)` needs 3 wires (`+1 qubit/step`). Attempting 2-bit storage `(q4 mod 4, R_after)` fails injectivity on **388 pairs at `d = 385`**, e.g. `R = -964 (q4 = -2)` and `R = +576 (q4 = +2)` both give `(2, -194)`. Converting `(Q_pos, Q_neg)` to binary `Q = Q_pos - Q_neg` costs an extra subtractor (`11 T` fwd for 12 bits) *without* freeing the redundant choices.

### 2.2 Biased-Residual Svoboda-Tung Prescaling (`K = 12` & `K = 11`) — [`svoboda_tung.py`](svoboda_tung.py)

* **Biased-residual 0-Toffoli quotient extraction:** Choosing 4-bit-indexed prescaler $M(v_{\text{top4}}) \in [8, 16]$ gives $D' = M d = 4096 + \varepsilon$ with $|\varepsilon| \le 248$ ($|\delta| \le 0.06055 < 1/16$, valid for $a = 2$). Shifting the residual by constant bias $B = 2560 = 2048 + 512$ gives unsigned 13-bit $\tilde{R} = R + 2560 \in [1, 5118]$:
  $$\tilde{R}_{\text{in}} = 4\tilde{R} + b = (R_{\text{in}} + 2048) + 2 \cdot 4096 \implies u_4 = \lfloor \tilde{R}_{\text{in}} / 4096 \rfloor = q_4 + 2 \in \{0, 1, 2, 3, 4\},$$
  $$\tilde{R}_{\text{new}} = (\tilde{R}_{\text{in}} \bmod 4096) + 512 - q_4 \varepsilon.$$
  Exhaustively verified on **1,310,208** extremal `(v, R_tilde, b)` cases (`0` violations). Reading `u4 = R_tilde[12..14]` costs **`0.0 T`**, and decoding `(w2, w1, w0) -> (s, e1, e2)` uses **`e1 = w0`** (`0 T`), `s = ~w2 & ~w1` (`1 T`), `e2 = w2 ^ (s & ~w0)` (`1 T`) — only **`2.0 T` total**!
* **Why it still loses massively:** $\varepsilon = M d - 4096$ is an arbitrary 9-bit signed integer (`8` magnitude bits, not odd!), so Karatsuba `2×8` for `|q4| * |eps|` costs **`12.0 T`** (GF(2) LB = `9`), `+512` bias costs **`2.0 T`**, and the 13-bit framed adder costs **`12.0 T`**, totaling **`28.0 T` fwd + `28.0 T` rev = `56.0 T/step`**. Adding prescaling (`M(v)`, `eps = M*d - 4096`, `M*N`: `~224 T` both ways) and `+20` extra qubits (`9` for `eps`, `+5` wider residual, `+6` for 3-bit digits -> `Q54`) pushes the whole circuit above **`115,000`**.
* **Sparse CSD `K = 11` (`M in {4, 5, 6, 7}` from top 2 bits of `v`):** Achieves $|\delta| \le 0.12305 < 1/8$ with Hamming weight $\le 2$ (cheap prescale!), but requires $a = 3$ ($q_4 \in \{-3..+3\}$), which needs `3*eps` and 3 magnitudes `{1, 2, 3}`—worse per step than `K = 12`.

### 2.3 Collapsed 2-Digit Non-Restoring (`q4 in {-3, -1, +1, +3}`) — [`collapsed_nr.py`](collapsed_nr.py)

* **Exact algebraic collapse:** Writing $R_2 = R - \sigma_1(1 + 2m)d$ with $m = 1 \oplus s_1 \oplus s_2$ keeps exact `fusion36` digits `(s1, s2)` (`0.0 T` conversion). Exploiting `d = [1, v0..v6, 1]` and `3d = [1, ~v0, z2..z10]`, bit 0 is constant `ONE` (keeping the free `c1` alias!) and bit 1 is purely linear `v0 ^ m` (`0 T`), leaving `9` variable bits for `m & (d^3d)[2..10]`.
* **Optimal HMR-replayed Gidney comparator:** Forward `s2` costs `8.0 T` (`0 T` carry erase); on reversal after `R` is restored, `HMR(s2)` + conditional comparator phase repayment costs only **`3.5 T` expected** (0 T when `m_s2 = 0`, `7` `cand_compute` + `CZ` when `m_s2 = 1`).
* **Measured cost vs baseline:** `8.0 (select) + 9.0 (mux) + 9.0 (11b add) = 26.0 T` fwd and `9.0 + 9.0 + 3.5 = 21.5 T` rev = **`47.5 T`** (plus `16 T` precompute `3d` and `+9` qubits for `d^3d`), losing to `32.0 T` (`DIV2`) and `36.5 T` (`BM`).
* **Asymmetric reverse-only collapse blocked by HMR debts:** Even if one tried using 2 radix-2 rows forward (`16.0 T`) and a single collapsed adder in reverse (where `s1, s2` are already known), forward `NW.fwd` leaves `7 + 7 = 14` HMR carry debts (`c2..c8` of rows 1 and 2) whose carry vectors disagree with the collapsed adder (`d=341, R=1000`: row1 `[1,0,1,0,1,0,1]`, row2 `[0,1,0,1,1,1,1]`, collapsed `[1,1,1,1,1,1,1,1]`), making forward carry debts un-repayable.

---

## 3. Machine-Checked Algebraic Obstructions & Reverse Pebbling Audit

* **ANF Degree Proof ([`collapsed_nr.py`](collapsed_nr.py)):** On the 17-bit subcube $R \in [0, 1023],\, v \in [0, 127],\, s_1 = 0$ (legal for every $d \in [257, 511]$ since $4d - 1 \ge 1027$), exact Mobius transform gives:
  * $\deg_{\mathbb{F}_2}(s_2) = 9 \implies M \ge 8$ ANDs.
  * $\deg_{\mathbb{F}_2}(R_2[0..9]) = [1, 9, 10, 11, 12, 13, 14, 15, 16, 17] \implies M \ge 16$ ANDs.
* **Global Optimality of `(L=7, C=3)` Reverse Pebbling ([`check_bounds_and_pebbling.py`](check_bounds_and_pebbling.py)):** Exact Dijkstra search over all carry-placement, removal, ghosting, `pay2` cubic-CCZ, and `BST0`/`CREDIT` schedules for `L=7, C=3` confirms **`10.25 T`** is globally optimal (`fusion36` already attains it). Furthermore, `NW.game_add` reverse costs at `C = 3` blow up for wider radix-4 adders: `L=7: 10.25 T`, `L=8: 12.00 T`, `L=10: 16.625 T`, `L=11: None` (infeasible).
* **Exact Constant-vs-Variable Crossover ([`verify_all.py`](verify_all.py)):**

| Divisor Regime | `2×R2` fwd | Radix-4 SRT fwd (actual / magic-0-sel LB) | Radix-4 Wins? |
|---|---:|---:|:---:|
| `fusion36` actual (`n=9, w=7`) | `16 T` | `36 T` (`19 T` LB) | No |
| `reciprocal/m5` actual (`n=7, w=5`) | `12 T` | `31 T` (`15 T` LB) | No |
| Wide variable odd (`n=16, w=14`) | `30 T` | `53 T` (`33 T` LB) | No |
| **16-bit classical CONSTANT odd (`n=16, w=0`)** | `30 T` | **`24 T`** (`18 T` LB) | **Yes** |
| **24-bit classical CONSTANT odd (`n=24, w=0`)** | `46 T` | **`32 T`** (`26 T` LB) | **Yes** |

---

## 4. Whole-Circuit Implications (10 Full-Width Pairs: 4 in `DIV2` + 6 in `BM`)

| Architecture | Peak Q | 10-Pair Cost | Pre/Conv Overhead | Total Toffolis | Analytical Score |
|---|---:|---:|---:|---:|---:|
| **Control `fusion36` (radix-2)** | **36** | **347.00** | **0.0** | **1,422.00** | **59,791.84** |
| Collapsed 2-Digit NR (precomputed `3d`) | 45 | 475.00 | 16.0 | 1,566.00 | 81,219.80 *(if Q36: 64,975.84)* |
| Radix-4 SRT (Karatsuba `2×7`, HMR-opt) | 47 | 625.00 | 36.0 | 1,736.00 | 92,819.57 *(if Q36: 71,095.84)* |
| Radix-4 SRT Lower Bound (0-T sel, 0-T conv, Q36) | 36* | 440.00 | 0.0 | 1,515.00 | 63,139.84 *(impossible Q36)* |
| Svoboda-Tung `K=12` Biased Residual | 54 | 560.00 | 260.0 | 1,895.00 | 115,229.76 *(if Q36: 76,819.84)* |

**Strategic conclusion:** Do not pursue higher-radix variable-divisor division (`SRT`, `Svoboda-Tung`, or `2-digit NR` collapse) for Q36 InvSqrt. Two radix-2 non-restoring rows are provably forward-optimal (`16 T` vs `>= 16 T` ANF bound) and reverse-optimal (`10.25 T` at `L=7, C=3`). Reaching sub-58k at Q36 must reduce either the *number* of division rows/width (e.g., shorter variable divisor `m < 7` with a cheap phase-compatible correction, or reducing `DIV1` / `BM_HEAD` / `END` / rotation equivalents), not replace variable-divisor radix-2 rows with radix-4 rows.

---

## 5. Reproduction

Run from the workspace root (single-threaded BLAS, no shared files modified):

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$py = 'D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe'
& $py -B architecture/neon58_radix/analyze_baseline.py
& $py -B architecture/neon58_radix/verify_all.py
```

### Files Produced (all strictly under `architecture/neon58_radix/`)
- [`analyze_baseline.py`](analyze_baseline.py) — `fusion36` stage/row audit + PD-plot and Svoboda-Tung parameter sweeps.
- [`radix4_srt.py`](radix4_srt.py) — Exhaustive PD verifier, 5-vs-4 collision witness, Karatsuba `2×7` gate-level SRT circuit on `Tape`/`Sim`, multi-step conversion test (`srt_results.json`).
- [`svoboda_tung.py`](svoboda_tung.py) — Exhaustive biased-residual `K=12` verifier, gate-level `Tape`/`Sim` step (`2 T` decode + Karatsuba `2×8` + 13-bit add), `K=11` sparse CSD check (`svoboda_results.json`).
- [`collapsed_nr.py`](collapsed_nr.py) — Gate-level collapsed 2-digit NR circuit with `3.5 T` HMR comparator replay, exact Mobius ANF degree prover, GF(2) bilinear rank prover (`collapsed_nr_results.json`).
- [`check_bounds_and_pebbling.py`](check_bounds_and_pebbling.py) — `NW.game_add` `(L, C)` matrix, exact Dijkstra reverse-pebbling optimizer for `(L=7, C=3)`, whole-circuit score calculator (`bounds_and_pebbling.json`).
- [`verify_all.py`](verify_all.py) — Master end-to-end verification, HMR carry-debt witness, constant-vs-variable crossover check, and consolidated [`results.json`](results.json).
