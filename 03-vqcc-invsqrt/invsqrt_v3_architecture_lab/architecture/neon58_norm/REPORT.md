# `neon58_norm`: NORM and Transport to `FOLD_K` — Original Math, Attribution Audit, and Verified 36Q Implementation

## 1. Executive Summary

| Variant | Q | NORM (fwd + rev) | FOLD_K (fwd + rev) | Expected Products $A$ | Rotations + Direct T | Expected Score | KMB SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| `key13` (prior baseline) | 36 | 52.0 + 42.75 = **94.75** | 1.0 + 9.0 = **10.00** | 1424.00 | 238.78153 + 0.25 | 59,869.1350 | `27ff6f0e...` |
| `chair/fusion36` (control) | 36 | 52.0 + 42.75 = **94.75** | 0.0 + 9.0 = **9.00** | 1422.00 | 238.63444 + 0.25 | **59,791.8399** | `117e7a3c...` |
| **`neon58_norm` U5 `F_0_2` (built & verified)** | **36** | 52.0 + 43.00 = **95.00** | 0.0 + 9.0 = **9.00** | **1422.25** | 238.63444 + 0.25 | **59,800.8399** | `32177e70...` |
| Public `2f35` (comparator, non-apples-to-apples) | 36 | 46.0 + 37.625 = **83.625** | (bundled w/ DIV1) | 1386.59375 | 237.67601 + 1.375 | 58,523.2112 | `2f3501ec...` |

**Bottom line (honest accounting):**
1. **Did we beat `fusion36`'s `59,791.84`?** **Not yet (`+0.25 T` = `+9.00` pts on the complete built 36Q KMB, beating `key13` by `-68.30` pts).** However, we discovered and delivered a **complete, verified, composable 36Q gate implementation** (`output_u5/invsqrt.kmb`, SHA-256 `32177e70f2528eb5cfde1d243a285621a4a86cd8bbd1070d377802a3463e8d96`) of a radically simpler **1-product `U5 = [f0, f1, f2, f3, f1 & f2]` Reverse NORM** that cuts scale-product synthesis from `3.00 T` down to **`1.00 T` (`-2.00 T`)**, cuts reverse-NORM auxiliary records from `7` wires + `4` postponed switches down to **2 wires (`A0, A1`) + 0 postponed switches**, drops reverse-NORM peak live width to **`29Q` (`7` unused free ancillas)**, reduces circuit instructions by `-116` (`21,850` vs `21,966`) and KMB size by `-1,764` bytes, and erases `q_odd = P_3 ^ P_5 ^ P_7 ^ P_9` in **`0.00 T`** via an exact 11-term Clifford identity.
2. **Public `83.625` NORM attribution is NOT directly comparable to `fusion36`'s `94.75`.** Auditing [public/compare/audit.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/audit.json) and [diagnostic-invsqrt.md](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/diagnostic-invsqrt.md) shows the raw `11.125 T` gap shrinks to **`9.00 T` comparable front-half gap** (and only **`~2.0 T` forward + `~2.125 T` reverse** of pure NORM shift/HMR gap after removing `SMALL_N` placement).
3. **Why `<58,000` cannot come from isolated `NORM + FOLD_K` tweaks alone:** Even closing the entire comparable front-half gap (`9.0 T = 324 pts`) only reaches `~59,468`, and our provable lower bounds (`MC(P[9]) >= 16`), exhaustive `SMALL_N` uniqueness scan, and reverse `FOLD_K` separation barriers show that beating `fusion36`'s `5.75 T` reverse scale+HMR or `32 T` forward shift requires either **non-mod-2-split shift networks** (we proved `S(8,7) <= 11 < 12`!) or **joint `NORM + ROOT + FOLD_K + END` redesign** (consistent with [diagnostic-invsqrt.md](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/diagnostic-invsqrt.md)).

---

## 2. Attribution Audit: Is Public `83.625` NORM Comparable to `fusion36`'s `94.75`?

**No.** Comparing `fusion36` against public `2f35` (`2f3501ec...`) across the entire front half (`NORM + ROOT + CENTRE + DIV1 + FOLD_K + direct_T`) reveals three accounting shifts that explain `2.125 T` immediately and place `6.0 T` inside vs outside NORM:

| Component | `fusion36` (T-equiv) | Public `2f35` (T-equiv) | Delta (`fusion36 - 2f35`) | Notes |
|---|---:|---:|---:|---|
| `NORM` forward | 52.00 | 46.00 | +6.00 | `fusion36` includes `4.0 T` (`j=10` + `t1`) for `x=1,2,3 -> SMALL_N`; `2f35` outputs `x << 18`. |
| `NORM` reverse | 42.75 | 37.625 | +5.125 | `fusion36` includes `3.0 T` for `SMALL_N` undo. |
| `ROOT + CENTRE` (fwd + rev) | 88.00 | 88.00 | 0.00 | Identical. |
| `DIV1 + FOLD_K` forward | 149.00 | 150.00 | **-1.00** | `fusion36` already transports `c.rare = [4<=x<=15]` to `FOLD_K` (`FOLD_K fwd = 0.0 T`). |
| `DIV1 + FOLD_K` reverse | 181.50 | 181.50 | 0.00 | Identical (`172.5 + 9.0`). |
| Direct T gates (`/ 4`) | 0.25 | 1.375 | **-1.125** | `fusion36` uses 1 direct `-T`; `2f35` uses `5.5` direct T gates. |
| **Combined front half + direct T** | **513.50** | **504.50** | **+9.00 (+324 pts)** | True comparable gap (`9.00 T`, NOT `11.125 T`). |

**Decomposing the pure NORM gap after stripping `SMALL_N` (`4.0` fwd + `3.0` rev):**
- **Forward NORM without `SMALL_N`:** `fusion36 = 48.0 T` (`16` thermometer + `17` even + `15` odd) vs `2f35 = 46.0 T` -> **`2.00 T` pure forward gap**. By our `MC(P[9]) >= 16` theorem (Section 3.1), `2f35`'s 22-bit forward shift must execute in **`<= 30 T`** (vs `32 T`), or fuse `2` shift swaps with thermometer products.
- **Reverse NORM without `SMALL_N`:** `fusion36 = 39.75 T` (`3.0` `U7` + `34.0` shift + `2.75` HMR) vs `2f35 = 37.625 T` -> **`2.125 T` pure reverse gap**.
- **Trap avoided (`x=1,2,3 -> x<<18` without `SMALL_N`):** Testing `x=1,2,3` as `x << 18` through `fusion36`'s `ROOT/CENTRE/DIV1` gives wrapped `q_gate = (191, 165, 145)` and `D_raw = (-131072, 2534, 92078)` — all 3 phases fail and require `~6 T` of downstream patching, matching `SMALL_N`'s `6.0–7.0 T` unless `ROOT`/`END` are jointly redesigned (and `2f35` holds `q32 = [x<=15]` all the way to `MAIN` entry op 9151, repaid at `END` op 12312).

---

## 3. Original Mathematical Results

### 3.1 Information-Theoretic Lower Bound for Forward Thermometer: $\mathrm{MC}(P_9) \ge 16$
On the domain $x \in \{1, \dots, 3{,}133{,}452\}$, $x_{21} \wedge x_{20} = 0$, so $P_1 = \neg x_{21} \wedge \neg x_{20} = 1 \oplus x_{21} \oplus x_{20}$ is **affine** (`0 T`). However, the remaining 16 bits $x_{19}, \dots, x_4$ vary independently of $P_1$ on $P_1 = 1$, making $P_9 = [x \le 15] = P_1 \wedge \bigwedge_{j=4}^{19} \neg x_j$ a degree-17 monomial (17-way AND of 17 independent affine forms). Since any circuit over $\{\mathrm{XOR}, \mathrm{AND}\}$ computing a function of algebraic degree $d$ requires multiplicative complexity $\mathrm{MC}(f) \ge d - 1$, **every valid normalization circuit computing $P_9$ requires at least $16$ ANDs**. Thus `fusion36`'s $j = 2 \dots 9$ thermometer (`16.0 T`, which also extracts `Lodd` for `0 T`) is provably optimal.

*(Corollary — Exact Top-Bit Linear Identity:)* On all $3{,}133{,}452$ inputs, $x_{20} = 1 \oplus P_1 \oplus x_{21}$ holds identically (`0 T` clearing of $X_{20}$ before the shift).

### 3.2 Theorem: 1-Product `U5` Reverse Shift Network (`rev_all` + Flipped `F_0_2`)
`fusion36` computes 3 nonlinear products `U7 = [f0, f1, f2, f3, f0&f1, f0&f2, f1&f2]` (`3.00 T`) to control its 17-swap reverse shift networks. We proved that **1 single nonlinear product suffices**:
$$U_5 = \mathrm{span}_{\mathbb{F}_2}\{f_0, f_1, f_2, f_3, f_1 \wedge f_2\} \quad (\text{build cost } 1.00\,\mathrm{T}, \text{ saving } 2.00\,\mathrm{T}).$$
Specifically:
1. Using the reversed mod-2 pairing `rev_all` $= \{(0,9), (2,7), (4,5), (6,3), (8,1)\}$ controlled purely by $f_0$ splits the $L=11, K=9$ shift into $L=5$ odd ($5$ swaps) and $L=6$ even ($7$ swaps).
2. Exploiting zero-support don't-care bits on $k \in \{8, 9\}$, CaDiCaL SAT synthesis (`search_u5_records.py`, `0.29 s`) finds exact $5 + 7 + 5 = 17$-swap shift networks whose **every** switch mask lies in $U_5$, while preserving `fold_e_phase` $= f_3 \oplus (f_0 \wedge f_1 \wedge f_2)$ at **`0.00 T`** via `Z(f3); CZ(f0, u4)` where $u_4 = f_1 \wedge f_2$.
3. Time-and-position reversal (`(a, b) -> (10-b, 10-a)` in reverse order) yields the flipped route **`F_0_2`**, which uses an **exact 6-CNOT linear transform** (vs `fusion36`'s 21 CNOTs):
   $$U_5 \xrightarrow{6\text{ CNOTs}} \{q_{\mathrm{odd}} \oplus P_1,\; P_2,\; P_4,\; P_6,\; P_8\}, \quad q_{\mathrm{odd}} := P_3 \oplus P_5 \oplus P_7 \oplus P_9$$
   using the exact identity $P_2 \oplus P_4 \oplus P_6 \oplus P_8 = f_1 \implies q_{\mathrm{odd}} \oplus P_1 = f_0 \oplus f_1$.

### 3.3 Exact 2-Aux-Wire Clifford Erasure of $q_{\mathrm{odd}} = P_3 \oplus P_5 \oplus P_7 \oplus P_9$
On route `F_0_2`, recording **only two** switch-difference parities — $A_0$ on even switches $\{3, 6\}$ and $A_1$ on odd switches $\{3, 6, 7, 9, 11, 16\}$ — simultaneously captures all four even-class leading bit pairs:
$$A_0 = (P_1 \oplus P_2)x_0 \oplus P_2 x_{16} \oplus P_4 x_{12} \oplus P_6 x_8 \oplus P_8 x_4 \quad (\text{6 CZs, } 0.00\,\mathrm{T})$$
$$A_1 = P_1 x_3 \oplus P_2 x_{17} \oplus P_4 x_{13} \oplus P_6 x_9 \oplus P_8 x_5 \quad (\text{5 CZs, } 0.00\,\mathrm{T}).$$
Because $(x_{20-2k}, x_{21-2k}) \neq (0,0)$ on every even class $k \in \{2, 4, 6, 8\}$ satisfies $x_{20-2k} x_{21-2k} = 1 \oplus x_{20-2k} \oplus x_{21-2k}$, the product $A_0 (A_1 \oplus x_3)$ collapses all four odd thresholds simultaneously into an **exact 11-term Clifford identity (`0.00 T`)** over all $3{,}133{,}452$ inputs:
$$q_{\mathrm{odd}} = P_2 \oplus P_4 \oplus P_6 \oplus P_8 \oplus A_0 \oplus A_1 \oplus P_1 x_0 \oplus P_1 x_3 \oplus P_2 x_0 \oplus x_3 A_0 \oplus A_0 A_1.$$
After erasing $q_{\mathrm{odd}}, A_0, A_1$ at `0.00 T`, the remaining 4 even thresholds $P_8, P_6, P_4, P_2$ erase via conditioned double-step $C^4 Z$ (`1.50 T` each for $P_8, P_6, P_4$ via `CANDC/CCZ/CANDE`) and $P_2$ (`0.50 T`), totaling **`1.00 + 5.00 = 6.00 T`** (`43.00 T` reverse NORM, `+0.25 T` vs `fusion36`'s `3.00 + 2.75 = 5.75 T`).

### 3.4 Non-Butterfly Zero-Supported Shift Beating Butterfly: $S(8, 7) \le 11 < 12$
Using CaDiCaL SAT synthesis (`search_nonbf_fwd.py`, `2.25 s`), we proved that zero-supported shift networks **strictly beat power-of-2 butterflies** starting at $L = 8, K = 7$: butterfly uses `12` CSWAPs, whereas a depth-4 non-butterfly network uses **`11` CSWAPs** via **top-wire peeling** — swapping `(0, 7)` on all $k \ge 1$ (`11111110`) permanently retires wire `0` and $k=7$, leaving a 10-swap mixed-distance network on $\{1 \dots 7\}$ (with distance-3 swaps `(1,4)`, `(3,6)`). Exact CP-SAT optima for small lengths were proved: $S(4,3)=4, S(5,4)=5, S(6,4)=7, S(6,5)=7$, and top-wire peeling verified $S(9,8) \le 13$ (`2.04 s`).

---

## 4. Verification Status (`neon58_norm` U5 `F_0_2` 36Q Circuit & KMB)

All local verifiers pass cleanly under Windows single-thread BLAS (`python.exe -B`):

| Check | Command / Script | Scope | Result |
|---|---|---|---|
| Symbolic shift + HMR algebra | [test_u5_norm.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/test_u5_norm.py) | All $k=0 \dots 9$, all $2^{22}$ bitstrings | **PASS** |
| Full 36Q KMX + KMB build + 25k sample | `build.py --folder output_u5` | 25,000 inputs (incl. all $1 \dots 256$) | **PASS** (`0` qubit/scratch/phase errs; `Q=36`) |
| Exact stage & score ledger | `ledger.py output_u5` | Exact probability walk on KMX | **PASS** (`A = 1422.25`, score `59,800.839933`) |
| Independent KMX probability audit | `audit_cost.count(output_u5/invsqrt.kmx)` | 1,218 measurements, 1,555 static products | **PASS** (`expected = 1422.25`, `direct_t = 1`) |
| Multi-regime 36Q bit-sliced Sim | [test_u5_norm.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/test_u5_norm.py) | $N=11{,}061$ (all $1 \dots 1024$ + top + 10k rand) $\times$ 4 HMR modes (`zero`, `one`, `101`, `202`) | **PASS** (`0` qubit, `0` scratch, `0` phase errs) |
| Logic & small-input edge checks | `verify_logic.py`, `edges.py` | 22,853 prefix bins, 523,267 lift words, 255 scale rows, $x=1,2,3$ | **PASS** |
| Full-domain affine rewrite proof | `proof_rewrites.py output_u5` | All **3,133,452** inputs | **PASS** (`6` verified affine equalities) |
| Structural HMR branch proof | `branches.proof_batch` (all 8 overflow scenarios) | $N=8{,}639$ (all $1 \dots 4096$ + top + 4k rand), 1,168 active meas, 43 intervals, 118 assignments | **PASS** (`residual_signs = 0`, `input_restored = True`, `scratch_clean = True`) |
| Official `vqk` full-domain verifier | Deferred to caller (no WSL / submissions) | 3,133,452 inputs | **NOT RUN** (ready for caller) |

---

## 5. Negative Evidence & Falsified Paths

1. **Transporting `x <= 15` past `FOLD_K` in `fusion36`:** `fusion36` already transports `c.rare = [4<=x<=15]` from `NORM` to `FOLD_K`, achieving `FOLD_K fwd = 0.00 T`. Holding a predicate wire past `FOLD_K` across `DIV2/HO/MAIN` either steals 1 temporary from `MAIN` (`+9.0` to `+11.25 T`, per the Q37 diagnostic in [diagnostic-invsqrt.md](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/diagnostic-invsqrt.md)) or pushes peak width to `Q=37` (`+1,246` pts).
2. **`SMALL_N` re-selection (`search_small_n.py`):** Exhaustively scanning all $1{,}572{,}864$ odd normalized integers in $[2^{20}, 2^{22})$ at `k_route=8` with `angles.py` margin preserved found only `2` valid `n1`, `1` valid `n2`, and `1` valid `n3` — zero pairs satisfy $n_a \oplus n_b \in \{1 \ll (2k_s+1), 1 \ll (2k_s), 3 \ll (2k_s), 1 \ll 18, 1 \ll 19, 3 \ll 18\}$, ruling out eliminating `t1`/`t1_u`/`t2_u` via `SMALL_N` re-choice at fixed angles.
3. **Full-cascade Reverse NORM search (`cascade_closure.py`, `mega_cascade_hunt.py`, `scan_d4_cascade.py`):** We implemented the exact GF(2) fixed-point cascade closure $S^*$ (reproducing `fusion36`'s `Q9, P8, Q7, P3` automatically in `0.05 s`) and scanned `U5` (`1 T`), `U6_3/5/7` (`2 T`), `U7_std` (`3 T`), and `U7_P9 = [f0, f1, f2, f3, f0&f1&f2, f0&f2, f1&f2]` (`3 T`, placing missing `P9` at the top instead of `P3` at the bottom) across both `D=3` and `D=4` mod-2 split routes. While `U7_P9 FF_0_0` hit `['P9', 'P7', 'Q3']` and `U6_3` hit `['q579', 'P5']`, no mod-2 split route achieved `build_U + HMR < 5.75 T` (the `U5` `F_0_2` circuit hits `6.00 T`, within `0.25 T` of `fusion36`, and breaking `5.75 T` requires a witness pair for `P7`, `P5`, or `P3` inside `U5` — which would immediately drop `U5` to `5.50 T` / `5.00 T` / `4.50 T` — or a 4-hit cascade in `U7_P9`/`U7_std`).
4. **Reverse `FOLD_K` algebraic compression (`hunt_foldk_affine.py`, `solve_foldk_exact.py`, `try_foldk_affine_nine.py`):** Exhaustive enumeration of all $2^{15}$ (`X26`), $2^{16}$ (`X27`), and top $4{,}000$ (`X28`) pure-product splits `~fi = A & B` achieved `min k7_on_fi0 = 18` (1 row above the 17-row affine threshold `12 + 17 = 29` on `X28`, `0` affine `PRE_NINE` hits). For `PRE_EIGHT`, greedy Hamming minimization on the smallest `116`-row subset (`51 k=8 + 65 k=7`) hit minimum affine distance `35` on `X27`, blocking a rank-1 `2.00 T` replacement.
5. **Forward shift `< 32 T` via LNS / peeling (`lns_shift_search.py`, `test_peeled_shift.py`):** LNS windows `[1:3]` and `[2:4]` on `NET10` and `[2:4]` on `NET11` proved `UNSAT` at `D=3`; unconstrained top-wire peeling timed out at `80k` conflicts for `S(10,9) <= 14` and `S(11,9) <= 16`. Finding a `<= 14`-swap `L=10` or `<= 16`-swap `L=11` non-butterfly shift (which our `S(8,7) <= 11` result strongly suggests exists!) remains the single highest-leverage isolated Forward NORM path (`-1.0` to `-2.0 T`, zero downstream changes).

---

## 6. Deliverable Paths

- Verified 36Q U5 KMB binary: [invsqrt.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/fusion36/output_u5/invsqrt.kmb) (`198,915` bytes, SHA-256 `32177e70f2528eb5cfde1d243a285621a4a86cd8bbd1070d377802a3463e8d96`)
- Verified 36Q U5 KMX & ledger: [invsqrt.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/fusion36/output_u5/invsqrt.kmx), [stages.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/fusion36/output_u5/stages.json)
- Portable drop-in file: [dropin_norm_root_u5.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/dropin_norm_root_u5.py)
- Unified diff patch vs `chair/fusion36`: [u5_reverse_norm.patch](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/u5_reverse_norm.patch)
- Standalone verification suite: [test_u5_norm.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/test_u5_norm.py)
- Structured measurements: [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/results.json)
- Sandbox copy of `fusion36` (retaining `LICENSE`/`NOTICE`): [architecture/neon58_norm/fusion36](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_norm/fusion36)
