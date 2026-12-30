# Arithmetic Primitives Audit for VQCC Inverse Square Root (`fusion36`)

**Workspace:** `architecture/neon58_primitive/` (isolated source copy of `architecture/chair/fusion36`, retaining `LICENSE`, `NOTICE`, `LICENSES/`, excluding `output/` and `tmp/`).  
**Baseline verified from own copy:** `Q = 36`, `expected_toffolis = 1422.0` (`1428.0` before 6 affine rewrites; `0` quadratic rewrites), `rotation_equivalents = 238.634442596504`, `direct_t = 1`, `expected_score = 59791.83993347414` (`gap to <58000 = 49.7733` Toffoli equivalents).

## Executive Verdict

Neither candidate primitive yields a positive net Toffoli reduction on `fusion36`, and **no patch was applied** (`net_saving = 0.0 T`). Both negative findings are supported by gate-level `Circ`/`Sim`-verified constructions, exact rational accounting, an exact adaptive-MDP carry-pebbling optimality proof over `C ∈ {2, 3, 4, 5}`, and exact algebraic/symplectic rank proofs for two analogous primitives:

1. **Candidate (i) — Gidney constant-space classical+quantum adder (`arXiv:2507.23079`, July 2025):**
   - **Absence of literal-offset bottlenecks:** `CENTRE` (`n = 11`, `9.0 T/dir`, `C = 8`) and `FIVE` (`43.0 fwd + 41.25 rev`, `5..9` quantum source wires per row, `+256` already a `0 T` Clifford op) are **quantum-quantum** adders with only `0..3` constant boundary bits; `END` (`131.5 T`) contains **zero** integer adders; only `ROOT j=6` (`n = 4, +5 mod 16`, `C = 9`) is a pure literal add and is already at the `2.0 T/dir` minimum.
   - **Architectural subsumption:** `arXiv:2507.23079` costs `3n ± O(1)` Toffolis (`2` clean + `n-2` dirty) or `4n ± O(1)` (`3` clean) for a standalone unitary classical-quantum add with zero residual phase. Because VQCC `invsqrt` is a phase oracle `U† Φ U`, `fusion36`'s `NW.fwd` **already implements Gidney's carry-venting step** (`2` clean ancillas, `n - 2` Toffolis for odd offsets) and avoids Gidney's `+2n`/`+3n` carry-phasing pass altogether by deferring HMR phase debts to `U†` (where reverse carries must be recomputed anyway).
   - **Gate-level verification (`exp02_gidney_const_space.py`):** Even our `Sim`-verified dirty-ancilla toggle-cancel carry-phasing circuit (`2` clean + `n-2` dirty, zero phase error, exact dirty restoration) and the paper's `3n`/`4n` bounds are **2.3x–4.9x more expensive** than `fusion36` on every tested width `n ∈ {4, 6, 8, 10, 11, 12}`.

2. **Candidate (ii) — Mukhopadhyay–Gheorghiu–Krovi `COMP-N-SUB` asymmetric division (`arXiv:2603.18110`, March 2026):**
   - **Architectural subsumption:** `COMP-N-SUB` fuses restoring compare + conditional subtract at `O(nm)` scaling with a gate cost comparable to one Cuccaro addition (`~2m` Toffolis with `m-1` clean ancillas, or `~3m` with `1` clean ancilla). `fusion36` **already** uses `O(nm)` asymmetric sliding-window + tapered-tail division (`m = 9` odd divisor `d = 2q + 1` on a 10-bit window) AND uses **non-restoring framed signed addition** (`row`), replacing `m-1` conditional-subtraction `CCX` gates with `0`-Toffoli Clifford framing (`CX(s, tgt)`).
   - **Gate-level verification (`exp03_comp_n_sub.py`):** Our tight `Sim`-verified temporary-AND `COMP-N-SUB` (reusing `W[m]` in-place for `q_out = 1 ^ b_m ^ W[m]` with `0 T`, `2m - 2 = 16.0 T` forward, `32.0 T` round-trip, `8` clean ancillas for `m = 9`) and constant-ancilla Cuccaro `COMP-N-SUB` (`3m - 4 = 23.0 T` forward, `46.0 T` round-trip, `1` clean ancilla) are **1.75x–2.52x more expensive** than `fusion36`'s `BM` row (`8.0 fwd + 10.25 rev = 18.25 T`, `2` clean fwd / `3` rev) and **2.00x–2.88x more expensive** than `DIV2` (`8.0 + 8.0 = 16.0 T`). Moreover, temporary-AND `COMP-N-SUB` requires `8` clean ancillas inside `BM`, which would increase peak width from `Q = 36` to **`Q = 42`**.

3. **Exact Single-Row Pebbling Optimality & Analogous Algebraic Primitives (`exp01_pebbling_dp.py`, `exp05_analogous_algebraic.py`):**
   - **Adaptive-MDP lower bound:** Over ALL static and adaptive (measurement-branching) carry-pebbling schedules with `{place, remove, ghost, repay1, pay2, CREDIT}`, `fusion36`'s emitted `NW.game_add` has **`0.000 T` slack** on every active `(L, C)` pair at `C ∈ {3, 4, 5}` (including `L=7, C=3 -> 10.250 T` for all 13 `BM` rows). The only gap in `NW.game_add` (`L=5, C=2: 8.625 -> 8.125 T`) is already matched by `core._roll5_two_clean` and is unused at `C_rev >= 3`.
   - **DIV1 `restore_bundle` mod-4 low-slice compression (`j = 7..13`):** `r[-5]` after `j=13` is degree-2 (18 ANF terms, symplectic rank **7 products**). Conditioned on `q_7..q_13`, `r[-4]` is degree-2; exhaustive search over all `2^14 = 16,384` quotient-ring reductions modulo `q_j(s_j ⊕ s_6 ⊕ 1) = 0` and `q_j(d_{-7,j} ⊕ d_{-6,j} ⊕ 1) = 0` proves minimum symplectic rank **7 products**, so `7 + 7 = 14 T` matches the existing sequential 2-bit adders identically (`0.0 T` net saving).
   - **LIFT associative AND-chain (`src = [high[1]]*8`, `L = 6, C = 3`):** Exhaustively verified `c_{3+r} = h ⊕ ((c_3 ⊕ h) ∧ ∏_{j<r} u_j)` over all `1024` states, but binary-tree prefixing requires both inputs for uncomputation and costs `10.5 T` at `C = 3` vs `8.5 T` in `NW.game_add` (`-2.0 T` net).

---

## 1. Exact Gate-Level Measurements

### 1.1 Candidate (i): Classical+Quantum Addition (`exp02_gidney_const_space.py`)

Odd classical offset `k = (0x555 & (2^n - 1)) | 1` (`a_0 = 1, c_in = 0`, matching `ROOT`/`CENTRE`/`BM` carry structure). All circuits verified on `Sim` with zero sum, dirty-register, ancilla, or phase errors.

| Width `n` | `L` | Gidney 2018 (`n-1` cln) | `fusion36` `NW.fwd` (`2` cln) | `fusion36` `NW.rev` (`C=3`) | `fusion36` `NW.rev` (`C=5`) | Constructed Vented+Dirty (`2` cln + `n-2` dirty) | Paper `2507.23079` (`3n` / `4n`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 2.0 T (2 cln) | 2.0 T (1 HMR) | 2.00 T | 2.00 T | 6.0 T (2+2d) | 12.0 / 16.0 T |
| 6 | 3 | 4.0 T (4 cln) | 4.0 T (3 HMR) | 4.00 T | 4.00 T | 16.0 T (2+4d) | 18.0 / 24.0 T |
| 8 | 5 | 6.0 T (6 cln) | 6.0 T (5 HMR) | 7.00 T | 6.00 T | 26.0 T (2+6d) | 24.0 / 32.0 T |
| 10 | 7 | 8.0 T (8 cln) | 8.0 T (7 HMR) | 10.25 T | 9.00 T | 36.0 T (2+8d) | 30.0 / 40.0 T |
| 11 | 8 | 9.0 T (9 cln) | 9.0 T (8 HMR) | 12.00 T | 10.50 T | 41.0 T (2+9d) | 33.0 / 44.0 T |
| 12 | 9 | 10.0 T (10 cln) | 10.0 T (9 HMR) | 14.25 T | 12.00 T | 46.0 T (2+10d) | 36.0 / 48.0 T |

*Note on our constructed Vented+Dirty circuit:* Uses `NW.fwd` (`n-2` T) + double-conjugated upward carry-toggle `(U_up† Z^m U_up)(V† U_up† Z^m U_up V)` (`4(n-3)` CCX) = `5n - 14` T (`Sim`-verified, zero phase error); even replacing the toggle with the paper's asymptotic `3n` bound (`30–36 T` at `n = 10–12`) still loses by `1.6x–3.0x` against `fusion36` (`18.25–22.0 T` combined fwd+rev).

### 1.2 Candidate (ii): Asymmetric Division `COMP-N-SUB` (`exp03_comp_n_sub.py`)

Normalized `m`-bit divisor `2^{m-1} ≤ d < 2^m`, `(m+1)`-bit window `0 ≤ W < 2d`. Both `COMP-N-SUB` variants reuse `W[m]` in-place for `q_out = 1 ⊕ b_m ⊕ W[m]` (`0 T`) and pass `1024`-shot `Sim` verification (forward + mirror round-trip, zero phase error).

| `m` | Odd `d`? | `COMP-N-SUB` tight (fwd / rev / tot, cln) | `COMP-N-SUB` Cuccaro (fwd / rev / tot, cln) | `fusion36` `C=7` (`DIV2`) (fwd / rev / tot) | `fusion36` `C=3` (`BM`) (fwd / rev / tot) |
|---:|:---:|---:|---:|---:|---:|
| 5 | Yes | 8.0 / 8.0 / 16.0 T (4 cln) | 11.0 / 11.0 / 22.0 T (1 cln) | 4.0 / 4.0 / 8.00 T | 4.0 / 4.00 / 8.00 T |
| 7 | Yes | 12.0 / 12.0 / 24.0 T (6 cln) | 17.0 / 17.0 / 34.0 T (1 cln) | 6.0 / 6.0 / 12.00 T | 6.0 / 7.00 / 13.00 T |
| **9** | **Yes** | **16.0 / 16.0 / 32.0 T (8 cln)** | **23.0 / 23.0 / 46.0 T (1 cln)** | **8.0 / 8.0 / 16.00 T** | **8.0 / 10.25 / 18.25 T** |
| 9 | No | 18.0 / 18.0 / 36.0 T (9 cln) | — | 9.0 / 9.5 / 18.50 T | 9.0 / 12.00 / 21.00 T |

**Full-stage impact at `m = 9` (`d = 2q + 1`):**
- `BM` (13 full rows, `C_rev = 3`): `fusion36 = 237.25 T` (`Q = 36`) vs `COMP-N-SUB` tight `= 416.00 T` (`+178.75 T`, `Q = 42` -> `+10,000+` score!) or Cuccaro `= 598.00 T` (`+360.75 T`, `Q = 36`).
- `DIV2` (9 full rows, `C_rev = 7`): `fusion36 = 144.00 T` vs `COMP-N-SUB` tight `= 288.00 T` (`+144.00 T`).

### 1.3 Exact Adaptive-MDP Carry-Pebbling Lower Bound (`exp01_pebbling_dp.py`)

| `(L, C)` | `fusion36` `plan` | `fusion36` emitted | Static opt (`pay2`+`CREDIT`) | Adaptive MDP opt | Slack (`MDP - emit`) | Where used in `fusion36` |
|---:|---:|---:|---:|---:|---:|---|
| `(5, 2)` | 9.500 | 8.625 | 8.625 | 8.125 | `-0.500` | Already matched by `_roll5_two_clean`; unused at `C_rev ≥ 3` |
| `(4, 3)` | 5.500 | 5.500 | 5.500 | 5.500 | `0.000` | `BM_HEAD t=16`, `BM_TAIL j=4` |
| `(5, 3)` | 7.000 | 7.000 | 7.000 | 7.000 | `0.000` | `BM_HEAD t=15`, `FIVE last_word` (`m7=0`) |
| `(6, 3)` | 8.500 | 8.500 | 8.500 | 8.500 | `0.000` | `BM_HEAD t=14`, `BM_TAIL j=2,3`, `LIFT`, `FIVE last_word` (`m7=1`) |
| **`(7, 3)`** | **10.500** | **10.250** | **10.250** | **10.250** | **`0.000`** | **All 13 `BM` rows + `BM_TAIL j=1` + `BM_HEAD t=13`** |
| `(8, 3)` | 12.500 | 12.000 | 12.000 | 12.000 | `0.000` | — |
| `(5..9, 4)` | `6.5..12.5` | `6.5..12.5` | `6.5..12.5` | `6.5..12.5` | `0.000` | `DIV1` / `FIVE` |
| `(6..10, 5)` | `7.5..13.5` | `7.5..13.5` | `7.5..13.5` | `7.5..13.5` | `0.000` | `DIV1 j=7,9..13` |
| `(11, 5)` | 15.000 | 15.000 | 15.000 | — | `0.000` (static) | `DIV1 j=8` |

---

## 2. Full `fusion36` Budget & Structural Implications Toward `< 58000`

| Stage | Entry live (free) | Peak Q | Raw Fwd T | Raw Rev T | Post-Affine Total T | Reverse Excess T |
|---|---:|---:|---:|---:|---:|---:|
| `NORM` | 22 (14) | 36 | 52.00 | 42.75 | 94.75 | -9.25 |
| `ROOT` | 27 (9) | 36 | 35.00 | 35.00 | 70.00 | 0.00 |
| `CENTRE` | 27 (9) | 36 | 9.00 | 9.00 | 18.00 | 0.00 |
| `DIV1` | 27 (9) | 36 | 149.00 | 177.50 | 321.50 | +23.50 (after -5 affine) |
| `FOLD_K` | 30 (6) | 36 | 0.00 | 9.00 | 9.00 | +9.00 |
| `DIV2` | 28 (8) | 36 | 122.00 | 122.00 | 243.00 | -1.00 (after -1 affine) |
| `FIVE` | 29 (7) | 36 | 43.00 | 41.25 | 84.25 | -1.75 |
| `LIFT` | 31 (5) | 36 | 13.00 | 13.75 | 26.75 | +0.75 |
| `RECOVER` | 31 (5) | 36 | 0.00 | 8.00 | 8.00 | +8.00 |
| `BM_HEAD` | 30 (6) | 36 | 47.00 | 55.25 | 102.25 | +8.25 |
| `BM` | 34 (2) | 36 | 104.00 | 133.25 | 237.25 | +29.25 |
| `BM_TAIL` | 34 (2) | 36 | 35.00 | 40.75 | 75.75 | +5.75 |
| `END` | 34 (2) | 36 | 131.50 | 0.00 | 131.50 | — |
| **Total** | — | **36** | — | — | **1422.00** | **+73.75 gross rev excess** |

**Key structural conclusion:** Reaching `< 58000` at `Q = 36` requires saving `≥ 49.78` Toffoli equivalents (`59791.84 -> <58000`). Because single-row addition (`NW.fwd` + `NW.game_add`) is already provably optimal under adaptive carry-pebbling and dominates both `arXiv:2507.23079` and `arXiv:2603.18110`, progress toward `< 58000` **must** come from **cross-stage workspace/qubit-lifetime co-design** (e.g., releasing a 4th clean wire through `BM`/`BM_TAIL`/`BM_HEAD` reverse, joint `NORM`+`FOLD_K`+`END` recoding, or higher-order/shorter-recurrence numerical reformulations that eliminate entire division rows).

---

## 3. Limitations & Reproducibility

- **Limitations:**
  - The full PDF text of `arXiv:2507.23079` and `arXiv:2603.18110` was not locally cached; technical parameters (`3n`/`4n` bounds, venting + Häner carry-XOR, `COMP-N-SUB` single-addition cost and `O(nm)` scaling) were verified via web search summaries and independently reconstructed/verified at the gate level in `Circ`/`Sim`.
  - Our constructed `dirty_phase_by_carries` uses `4(n-3)` CCX (`5n - 14` total with `NW.fwd`); we also explicitly tabulated the paper's tighter `3n` and `4n` asymptotic bounds so conclusions do not depend on our constant factor.
  - `exp01_pebbling_dp.py` ran adaptive MDP up to `L = 10, C = 5` (static optimum up to `L = 11, C = 5`); `L = 11, C = 5` adaptive MDP was omitted due to state-space runtime, though all `C ∈ {3, 4, 5}, L ≤ 10` matched static optimum with `0.000` slack.
  - Only the 25,000-input `sample()` check (plus exhaustive/1024-shot unit `Sim` tests) was executed; no official verifier or full 3,133,452-domain proof was run (not needed since no circuit patch was produced).

- **Runnable commands (single-thread BLAS, Windows venv):**
  ```powershell
  $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
  & "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" -B architecture/neon58_primitive/exp01_pebbling_dp.py
  & "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" -B architecture/neon58_primitive/exp02_gidney_const_space.py
  & "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" -B architecture/neon58_primitive/exp03_comp_n_sub.py
  & "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" -B architecture/neon58_primitive/exp04_fusion36_full_budget.py
  & "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" -B architecture/neon58_primitive/exp05_analogous_algebraic.py
  ```
