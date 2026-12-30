# Quantum Phase Physics Research Report: Fusing `key13` `END` Routing with Temporal Parity-Phase Co-Absorption

- **Lane / Exclusive Folder:** `C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\neon_phase`
- **Frozen Baseline:** `key13` (`kmb` SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`, `Q = 36`, `1424.0` expected products, `END = 132.5`, `33` arbitrary rotations at `238.781528` equiv + `1` direct `T`, expected score `59,869.134997`).
- **Emitted Integrated Candidate:** [cand_r0j8](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8) + minimal unified patch [router_r0j8_alias.patch](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/router_r0j8_alias.patch) (`+22/-33` lines in `router.py` only; zero edits to upstream or other lanes).

---

## 1. Executive Summary & Evidence Classification

| Finding | Status | Net Circuit Delta (`Q = 36`) | Key Evidence |
|---|---|---:|---|
| **Temporal Parity-Phase Co-Absorption (`r = 0, j = 8` fused with `r = 3, j = 11` `alias`)** | **PROVED & MEASURED** on complete 3.13M-input circuit | **`-1.0000` charged `END` gate (`132.5 -> 131.5 T`), `-36.0000` expected pts (`59,869.135 -> 59,833.135`)** | [verify_evidence.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/verify_evidence.py), [evidence_summary.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/evidence_summary.json), [vqk_local.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8/output/vqk_local.json) |
| **Kickmix gate-set phase-polynomial boundary** (`Z_POW`, `T`-gate `CS`, absence of `H` / Margolus 4-T) | **PROVED** directly against `kickmix.so` & `verify_submission_invsqrt.py` | Break-even for +1 arbitrary `Z_POW` is `~7.44 T` equiv; `T` phase poly helps only `CS` (`0.75` vs `1.0 T`) | Section 3 below |
| **Exhaustive `j = 1..32` tolerance-boundary exclusion in `router.py`** | **PROVED** across `x = 1..4095` & exact bit-weight bounds | **`0` other `router.py` bit-controls** are sub-tolerance / `alias`-absorbable | [probe_phase_physics.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_phase_physics.py) |
| **Deferred-Clifford `q18` (`restore18`, `6.5 T -> 6.0 / 5.0 T`) across `Cut0..Cut3 + reduced(w22)`** | **EXHAUSTIVELY FALSIFIED** in tested `(m0, m1, m2')` family | `13 / 11,811` cubic triples land in 60/96-dim `Q_all` (`0` involve `w20`); `0` `5.0/6.0 T` hits | [search_q18_deferred.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/search_q18_deferred.py), [solve_q18_deferred.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/solve_q18_deferred.py) |
| **`unscale` (`9.5 T + 0.5 T`) `k=9` $2^{19}$-nullspace & bilinear `CCZ` cofactor fusion** | **PROVED / FALSIFIED** in tested families | `q1`/`q2` 2-factor sharing proved algebraically impossible; `0/21` `unscale`/`restore18` `CCZ` cofactor hits; `[k==9]` rank-1 on `e1\{k==8}` breaks even (`2.0 T`) | [probe_unscale_nullspace.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_unscale_nullspace.py), [test_ccz_fusion.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/test_ccz_fusion.py) |
| **Official 64-shot / multi-salt certification** | **UNKNOWN (intentionally not run)** | Projected mean `~59,833.14` (exact analytical expectation `59,833.1350`) | Policy prohibits official salt runs |

> [!IMPORTANT]
> Local `vqk verify invsqrt --threads 1 --shots-per-x 1` is full-domain local screening (`3,133,452` inputs, 1 shot each), **not** official 64-shot certification. All analytical expectations, symbolic all-outcome sign proofs (`branches.py`), and `BitSim` checks (`domain.py`) are deterministic and exact.

---

## 2. Winning Mechanism: Temporal Parity-Phase Co-Absorption (`-1.0000 T` on `END`)

### 2.1 Anatomy of `key13` `END` (`132.5 T`)
`key13`'s `132.5` expected `END` gates decompose into `digits` (`7.0 T`), `class` (`9.5 T`), `rotations` (`102.5 T`: `42.0 T` in `first+switch+unfirst`, `14.5 T` in `r=3`, `13.0 T` in `r=2`, `13.0 T` in `r=1`, `20.0 T` in `r=0+k9`), `unclass` (`0.0 T`), and `undigits` (`13.5 T`).

Inside `r = 0`'s backwards even chain (`router.py:341-360`), wire `t0` holds after emitting `j = 24` and `j = 16`:
$$t_0 = (1 \oplus h)\,M_2 \oplus h\,J', \qquad M_g = d_g \oplus l(d_g \oplus d_{g-1}), \qquad J' = (1 \oplus l)\,J_{\mathrm{raw}} \oplus l\,d_5,$$
where $d_0,\dots,d_5$ are the post-`switch` even-lane wires before `cswap(l, d[5], d[4])`, $(l, h) = (p \bmod 2, \lfloor p/2\rfloor)$ with $p = \lfloor(k+3)/4\rfloor \in \{0,1,2,3\}$, and $J_{\mathrm{raw}} = (1\oplus a\oplus b)\oplus(\mathrm{eq}(0)\wedge \bar q)$.

To emit phase bit $j = 8$ (weight $2^{-28}\text{ turns} = 68{,}735{,}189{,}370\text{ ticks}$), `key13` spent **2.0 unconditional Toffolis**:
1. `comp_M(d[0], d[4], s)`: computes $s = M_0 = d_0 \oplus l(d_0 \oplus d_{4,\mathrm{sw}})$ (**1.0 `CCX`**),
2. `cswap(h, t0, s)`: swaps `s` into `t0` when $h = 1$ (**1.0 `CSWAP`**),
3. `phase(t0, 8)`, `m8 = HMR(t0)`, `m_end_bit = HMR(s)`.

### 2.2 Exact Derivation of the Routing Simplification & Zero-CCZ HMR Cleanup
Observe across all $k \in \{0,\dots,9\}$:
- For $k \in \{0,1,2,3,4\}$: $h = 0$, so $s$ is never routed into `j = 8`.
- For $k \in \{5,6,7,8\}$: $h = 1$ and $l = 0$, so $M_0 \equiv d_0$ identically.
- Only for the **12 inputs** $k = 9$ ($x \in \{4,\dots,15\}$, where $h = 1, l = 1$) does $M_0 = d_{4,\mathrm{sw}} = Y_{23}$ differ from $d_0 = Y_3$.

We replace `comp_M(d[0], d[4], s) + cswap(h, t0, s)` (**2.0 T**) with the single-product in-place `mux`:
```python
mux(8, [(None, [t0]), (h, [t0, d[0]])])   # 1.0 T: u = (1^h)*t0 ^ h*d[0] = (1^h)*M_2 ^ h*d[0]
m_end_bit = c.hmr(t0); c.free_([t0])      # 0.0 T: exact Clifford + k9 + [k==8]&~q repayment
```

**HMR Sign Cleanup Identity (Proved):**
1. Inside `mux(8)`, wire `u` holds $t_0 \oplus h(t_0 \oplus d_0)$, and `t0` is still live when `m8 = HMR(u)` executes. Thus `m8` is repaid immediately with pure Cliffords `Z(t0), CZ(h, t0), CZ(h, d[0])` (**0.0 T**, zero deferred `k9` debt).
2. Next, `m_end_bit = HMR(t0)` measures $t_0 = (1\oplus h) M_2 \oplus h J'$. Because $a = 1, b = 0, \mathrm{eq}(0) = 0$ when $k = 9$ ($h\wedge l = 1$), we have $J_{\mathrm{raw}} \equiv 0$ whenever $h\wedge l = 1$. Therefore $h(1\oplus l)J_{\mathrm{raw}} \equiv h J_{\mathrm{raw}} = h(1\oplus a\oplus b)\oplus([k==8]\wedge\bar q)$, yielding the exact Boolean identity over all $k \in \{0,\dots,9\}$:
   $$t_0 \equiv d_2 \oplus l(d_2\oplus d_1) \oplus h(1\oplus a\oplus b\oplus d_2) \oplus k_9(d_2\oplus d_1\oplus d_5) \oplus ([k==8]\wedge\bar q).$$
   Every term is repaid at **0.0 T** using existing Cliffords (`Z/CZ` after un-`cswap`), the existing `k9_debts` loop (`CZ(k9, w, m_end_bit)`), and the existing zero-CCZ `[k==8] = h_post ^ k9` block at `router.py:406`. Verified exhaustively on all $10\times 2^7 = 1{,}280$ assignments of $(k, d_0\dots d_5, q)$ (`0` mismatches in [verify_evidence.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/verify_evidence.py)).

### 2.3 Falsification Counterexample (`x = 14`) & Cross-Residue `alias` Co-Absorption
Testing `j = 8 -> d[0]` alone without changing any angles or other bits **falsifies** the naive edit on exactly **1 of 3,133,452 inputs**:
- At $x = 14$ ($k = 9$), bit 8 flips $0 \to 1$, shifting error from $+235{,}291{,}196{,}079$ to $+304{,}026{,}385{,}449$ ticks against $\mathrm{tol}(14) = 293{,}856{,}843{,}136$ (**slack $= -10{,}169{,}542{,}313$ ticks**, FAIL). All other 11 inputs at $k = 9$ pass with $\ge 27.7\text{B}$ ticks slack.

Rather than refitting angles (which would add LP pressure or risk margin loss) or spending Toffolis, we **co-absorb** the $x = 14$ overshoot into `key13`'s existing **0-T temporal parity `alias` channel on `j = 11`** (weight $549{,}754{,}931{,}008$ ticks, injected in `first()` and repaid via `CZ(h, ...)` in `unfirst()`, vanishing identically on $k = 8$ since $a = b = 0$ and inactive for $k \le 7$ since $h = 0$).

Exhaustive search over all `2,048` entry-exit matched `first()`/`unfirst()` switch parities ([probe_end_opportunities.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_end_opportunities.py)) found **4 exact 0-T solutions** preserving `key13`'s exact 33 angles and global margin. We select the shortest:
- **Entry (`first()`, 3 taps — fewer than `key13`'s 6 taps):**
  $$D_{\mathrm{in}} = a \oplus a(u_4\oplus v_4) \oplus a(u_{12}\oplus v_{12}) \quad\text{which at }k=9\text{ equals } 1 \oplus (Y_5\oplus Y_6) \oplus (Y_{13}\oplus Y_{14}).$$
  `mark0 = HMR(alias)` cleanup reduces to `Z(a)` + `CZ(a, word[i]), CZ(a, word[i+1])` for $i \in \{4, 12\}$ (no `b`-terms).
- **Exit (`unfirst()`, 7 Clifford `CZ(h, ...)` taps):**
  $$D_{\mathrm{out}} = h a \oplus \bigoplus_{g\in\{2,3,4,5\}} h a (Y_{4g}\oplus Y_{4g+3}) \oplus \bigoplus_{g\in\{2,4\}} h(a\oplus b)(Y_{4g+1}\oplus Y_{4g+3}).$$
- **Exact Identity:** $D_{\mathrm{in}} \equiv D_{\mathrm{out}}$ on all 12 inputs $k=9$ (toggling $j = 11$ on $x \in \{4, 9, 14\}$) and $D_{\mathrm{in}} = D_{\mathrm{out}} = 0$ on all 51 inputs $k=8$.
- **Resulting Phase Margin:** At $x = 14$, error moves to $-245{,}728{,}545{,}559$ ticks (**slack $= +48{,}128{,}297{,}577$**). Minimum slack over all $k = 9$ inputs is **$+27{,}711{,}352{,}246$ ticks ($732.6\times$ the global margin `37,825,881`)**. All `3,133,440` inputs with $k \le 8$ are bit-for-bit identical in observable word and phase.

---

## 3. Measured Complete-Circuit Scoreboard & Verification Receipts

All tests ran single-threaded (`OMP/OPENBLAS/MKL_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`, `python -B`, WSL `ulimit -v 983040`) on isolated copy [cand_r0j8](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8).

| Metric | Frozen `key13` Baseline | **`cand_r0j8` (This Lane)** | Measured Delta |
|---|---:|---:|---:|
| Qubits (`Q`) | `36` | **`36`** | `0` |
| `END` expected products (`digits / class / rotations / unclass / undigits`) | `132.5` (`7 / 9.5 / 102.5 / 0 / 13.5`) | **`131.5`** (`7 / 9.5 / 101.5 / 0 / 13.5`) | **`-1.0000 T`** |
| Full-circuit expected products (`CCX / CSWAP / CCZ`) | `1424.0` (`1310.25 / 84.0 / 29.75`) | **`1423.0`** (`1310.25 / 83.0 / 29.75`) | **`-1.0000 T`** |
| Static product instructions (`certain / guarded`) | `1556` (`1335 / 221`) | **`1555`** (`1334 / 221`) | `-1` |
| Arbitrary rotations (`R`) / direct `T` / Clifford | `33 / 1 / 1` | **`33 / 1 / 1`** | `0` |
| Min unused phase margin (all `3,133,452` inputs) | `37,825,881` (`worst_x = 183`) | **`37,825,881`** (`worst_x = 183`) | `0` (exact) |
| Rotation + direct `T` charge (`C_rot + T/4`) | `239.031528` | **`239.031528`** | `0` (exact) |
| Total operations / `reaction_depth` | `21,966` / `1,325` | **`21,957`** / **`1,324`** | `-9` ops / `-1` depth |
| **Exact analytical score (`Q * (A + C_rot + T/4)`)** | **`59,869.134997`** | **`59,833.134997`** | **`-36.000000` pts** |
| **Local WSL `vqk` 1-shot full-domain score** *(not official certification)* | `59,869.460570` (`0` fails) | **`59,832.935963`** (`0` fails, `1.91s`) | **`-36.5246` pts** |
| `kmb` SHA-256 | `27ff6f0e634fc544...` | `1988c34d83fe63b544e59c766cbce698187b85809c3800af48e5e9afa2db39dd` | — |

**Exhaustive Verification Battery (all PASS):**
1. **Build + 25k `K.Sim` sample + `verify_logic.py`:** `0` qubit/ancilla/phase mismatches; `6` affine rewrites, `0` quadratic.
2. **All-domain `BitSim` ([domain.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8/output/domain.json)):** `3,133,452 / 3,133,452` inputs, `0` mask mismatches, `0` phase mismatches, `margin = 37,825,881`, `input_restored = True`, `scratch_clean = True`.
3. **Independent Cost Audit ([cost_proof.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8/output/cost_proof.json)):** exact `expected = 1423.0`, `analytical_score = 59,833.13499727274`.
4. **All-Outcome Symbolic Sign Proof ([measurement_proof.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8/output/measurement_proof.json)):** `3,133,452` inputs $\times$ `8/8` forced overflow scenarios $\times$ all `1,225` HMR measurement sites -> **`residual_signs = 0`**, `input_restored = True`, `scratch_clean = True` (`47.4s`).
5. **Official `kickmix.so` `.kmx == .kmb` Roundtrip + Local WSL `vqk` ([vqk_local.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8/output/vqk_local.json)):** bit-exact roundtrip, `3,133,452 / 3,133,452` shots PASS, `failed_shots = 0`, `score = 59,832.935963`.

---

## 4. Phase-Physics Obstructions & Scoped Negative Results on the Remaining `131.5 T`

We tested four other quantum phase mechanisms in Kickmix and established sharp negative bounds for each:

1. **Kickmix Permitted Gate Set & Relative-Phase Identities (Proved):**
   Direct inspection of `kickmix.so` (`CircuitBuilder`) confirms the primitive gate set is `{X, CX, CCX, SWAP, CSWAP, Z, CZ, CCZ, Z_POW, NEG, HMR, R, BIT_STORE0/1, BIT_INVERT, PUSH/POP_CONDITION}` — with **no `H` gate**. Consequently:
   - Relative-phase 4-T Margolus Toffolis (`H`–`T`–`CX`–`H`) are **not representable** in Kickmix.
   - Real-valued phase polynomials ($a\wedge b = \frac{1}{2}(a + b - (a\oplus b))$) for arbitrary `Z_POW` angles replace `1 CCX + 1 Z_POW` with `0 CCX + 3 Z_POW` (+2 arbitrary rotations). At `R = 33`, `margin = 37,825,881`, the marginal cost of 1 extra arbitrary rotation is $\partial C_{\mathrm{rot}}/\partial R = \frac{1}{4}(0.56(\log_2(1/\epsilon) + 1/\ln 2) + 5.3) \approx \mathbf{7.44\text{ T}}$ equivalents — strictly losing unless $\ge 8$ Toffolis are saved per added rotation.
   - `T`-gate phase polynomials (`0.25 T` equiv each) beat a `1.0 T` product **only** for controlled-$S$ (`CS`, 3 `T` = `0.75 T` equiv); `CCZ` (`1.0 T`, or `0.5 T` conditioned) is already cheaper than 7 `T` (`1.75 T`), and `key13` `END` emits no `CS` gates (`j <= 32`).

2. **Uniqueness of `j = 8` at `k = 9` Across All `j = 1..32` in `router.py` (Proved):**
   In [probe_phase_physics.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_phase_physics.py), evaluating exact margins across all $x \in [1, 4095]$ ($k \ge 5$) and analytic bit weights shows:
   - For $g = 1$ (`j = 4, 5, 6, 7`, `1.0 T` each): bit weight on the lowest `l = 1` class ($k = 1, 2, 3, 4$) is $4\times\mathrm{tol}(x)$, so `l` cannot be dropped.
   - For $j = 9, 10, 11$ (`h = 1` classes $k \ge 6, 7, 8$): bit weight is $4\times\mathrm{tol}(x)$ on the lowest `h = 1` class, so `h` cannot be dropped.
   - For $j = 12..32$: bit weights $\ge 1{,}099.5\text{B}$ ticks exceed both $\mathrm{tol}(4) = 549.8\text{B}$ and the `j = 11` `alias` swing.
   - Changing `j = 4` on `h = 1` ($k = 5..9$) to $M_3$ fails with `min_slack = -1.515B` at $k = 5$.
   - Thus `j = 8` at `k = 9` was the **unique** `router.py` control removable by sub-tolerance / `alias` co-absorption.

3. **Deferred-Clifford `q18` (`restore18`, `6.5 T`) Across `Cut0..Cut3 + reduced(w22)` (Exhaustive Exclusion):**
   In [search_q18_deferred.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/search_q18_deferred.py) and [solve_q18_deferred.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/solve_q18_deferred.py), we constructed the exact `96` reachable states of `(q17..q21, w20..w25)` and the combined 0-T Clifford quadratic span `Q_all` across all cuts from `restore18` through `reduced.py`'s `w22` pivot (`rank = 60/96`, vs `29/96` locally at `Cut0`).
   - Exhaustively enumerating all `11,811` 3-dimensional linear subspaces of $\mathbb{F}_2^7$ found **exactly `13`** cubic monomials $A\wedge B\wedge R_1 \in Q_{\mathrm{all}}$ (`3` self-contained in `endpoint.py`).
   - **Obstruction:** **None** of the 13 triples involve `w20` (because `q19..q21` are independent of `w20`). Testing all 13 subspaces over `(m0, R1, comp, L1)` with single-variable/$b$ split forms $L_a$ yielded **`0`** `5.0 T` or `6.0 T` schedules (while verifying the same test recovers `restore18` on `L_a = w25`).

4. **`unscale` (`9.5 T`) + `settle_seven` (`0.5 T`) Factorizations & Bilinear `CCZ` Fusion (Proved / Falsified):**
   - **Algebraic Obstruction against `q1`/`q2` Bilinear `CCZ` Merging (Proved):** On $\{e_1 = 1\}$, $q_1 = L_{0,1}\oplus(A_1\wedge B_1) = 1$, so $A_1\wedge B_1 \equiv 1\oplus L_{0,1}$ is affine. Therefore no cubic stump $t_0 = L_{0,b}\oplus w_2\wedge(L_0\oplus L_a\wedge L_b)$ separating $k\ge 8$ on $e_1$ can share a 2-dim factor subspace with $(A_1, B_1)$ without collapsing to a rank-1 quadratic on $e_1$.
   - **Bilinear `CCZ` Cofactor Sharing between `unscale` (`m_t0`, `0.5 T`) and `restore18` (`g_18`, `0.5 T`):** Tested all `21` pairs and `7` split forms from `span{A_r, B_r, R_r}` against `POST_Q2_STUMP` on `e1` ([test_ccz_fusion.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/test_ccz_fusion.py)): **`0` hits**.
   - **Exhaustive $2^{19}$ `k=9` Nullspace Scan ([probe_unscale_nullspace.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_unscale_nullspace.py)):** Using the exact 19-dim affine nullspace of `X_post[k==9]`, `[k==9]` has a rank-1 quadratic separator on `e1 \ {k==8}` (`rem = 16`, costing `2.0 T`, break-even with `p2`), and no linear/low-rem separator on all `132` rows of `e1` (`min rem = 32`) or `255` rows of `e` (`min rem = 85`).

---

## 5. Next Decisive Test

Our result proves `-1.0000 T` (`END = 131.5 T`) inside `key13`'s fixed `END` interface and shows why the remaining gap to the public `END` estimate (`126.0 T`, `-5.5 T` further) is **structural rather than a missed local phase identity**:
- Inside `r = 0`, **`6.0 T`** is still spent on the `(M_5, J', j=28, j=32)` block (`2 T` for `cswap(l, d[5], d[4])` forward/backward + `4 T` for `mux(28), s, mux(32)`), and `term_enter/exit` pays **`4.0 T`** recomputing `eq(r)` because only `2` clean ancillas exist during `router.py`.
- **Next Decisive Test:** Test whether a **3rd temporarily freed clean wire crossing into `router.py`** (co-designed with the `q26`/early-release lane on `BM_TAIL <-> END`, or freeing `q17`/`reg[0..1]` earlier across `unscale -> router -> restore`) allows:
  1. Keeping `carry = eq(r)` live across `run_lane()` + `emit_term_pair()` (potentially saving up to `3.0–4.0 T` across `r = 3, 2, 1, 0`), and
  2. Eliminating `cswap(l, d[5], d[4])` (`-1.0 T` net in `r = 0`) by streaming `M_5` directly into `j = 20` and `j = 28`,
  **priced end-to-end including the exact reconstruction and HMR sign cost of the borrowed wire**.

---

## 6. Reproducibility & File Index

All files reside exclusively under `architecture\neon_phase\`:
- [router_r0j8_alias.patch](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/router_r0j8_alias.patch) — clean unified patch against frozen `key13/router.py` (`SHA-256: 62a203951d366371ff2cc9cf16f678b23bdcd67f2b5f573aee4f6b0b145e2917`).
- [cand_r0j8/](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8) — isolated patched generator and full `output/` receipts (`stages.json`, `domain.json`, `cost_proof.json`, `measurement_proof.json`, `vqk_local.json`, `invsqrt.kmx`, `invsqrt.kmb`).
- [verify_evidence.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/verify_evidence.py) & [evidence_summary.json](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/evidence_summary.json) — 1-second verification of all symbolic HMR/alias identities and receipt hashes.
- [run_vqk.sh](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/run_vqk.sh) — WSL single-thread full-domain `vqk` screening command.
- Probe & exclusion scripts: [probe_phase_physics.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_phase_physics.py), [probe_end_opportunities.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_end_opportunities.py), [search_q18_deferred.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/search_q18_deferred.py), [solve_q18_deferred.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/solve_q18_deferred.py), [probe_unscale_nullspace.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/probe_unscale_nullspace.py), [test_ccz_fusion.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/test_ccz_fusion.py).
