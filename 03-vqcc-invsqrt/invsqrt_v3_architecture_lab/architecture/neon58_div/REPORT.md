# DIV1, FOLD_K, and DIV2 Ancilla Mathematics & Verification (`neon58_div`)

**Bottom line:** Starting from the `chair/fusion36` control (`Q=36`, `1422.0` expected Toffolis, expected score `59,791.83993`), we deliver a **zero-semantic-change, exhaustively verified KMB candidate** saving **1.00 expected Toffoli (`-36.00` score points)** in `DIV1` reverse via two exact affine invariants, bringing `fusion36` to **`1421.0` expected Toffolis** and **`59,755.83993`** (all 3,133,452 inputs and all 8 overflow HMR branch scenarios proved with zero errors). We simultaneously prove rigorous counterexamples, lower bounds, and full-domain LP obstructions showing why **no pure DIV1/DIV2 ancilla/borrowing edit on top of fixed `fusion36` NORM/MAIN/END can close a >10-T gap toward `<58,000`**, and why the public `DIV2 = 241` figure in `diagnostic-invsqrt.md` cannot be stacked onto `fusion36` without refitting `MAIN/idle.py`.

---

## 1. Delivered Candidate & Exhaustive Verification

| Metric | Control (`chair/fusion36`) | Delivered (`neon58_div/fusion36`) | Delta |
|---|---:|---:|---:|
| Qubits (`Q`) | 36 | 36 | 0 |
| `DIV1` (fwd + rev net) | 149.0 + 172.5 = 321.5 | 149.0 + 171.5 = **320.5** | **−1.00** |
| `FOLD_K` (fwd + rev) | 0.0 + 9.0 = 9.0 | 0.0 + 9.0 = 9.0 | 0.00 |
| `DIV1 + FOLD_K` total | 330.5 | **329.5** | **−1.00** (beats public 331.5 by **−2.00**) |
| `DIV2` (fwd + rev net) | 122.0 + 121.0 = 243.0 | 122.0 + 121.0 = 243.0 | 0.00 |
| All other stages | 848.5 | 848.5 | 0.00 |
| **Total expected Toffolis** | **1422.0** | **1421.0** | **−1.00** |
| Static Toffolis / Measurements | 1556 / 1225 | 1552 / 1220 | −4 / −5 |
| Rotation charge + direct T | 238.63444 + 0.25 | 238.63444 + 0.25 | 0.00000 |
| Exact full-domain margin | 38,669,880 ticks | 38,669,880 ticks | 0 (identical) |
| **Expected Q36 score** | **59,791.83993** | **59,755.83993** | **−36.00000** |

**Artifacts & Hashes:**
- Patch (56 lines, `front.py` only, 100% composable with NORM/MAIN/END lanes): [fusion36_div1_affine.patch](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/fusion36_div1_affine.patch)
- Source copy (retaining `LICENSE`, `NOTICE`, `LICENSES`): [front.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/fusion36/front.py)
- Emitted KMB: [invsqrt.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/fusion36/output/invsqrt.kmb) (`SHA-256: 4ce8c8d74e87b1234d9607397ef4859e188c601ac0e8e4ec11fa915be96871c3`)
- Emitted KMX: [invsqrt.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/fusion36/output/invsqrt.kmx) (`SHA-256: 21736b13bf4d348d074d8c2e1cffb5500c066b2194f68f241a330432a84902b6`)
- Full stage ledger & domain proof JSONs: [stages.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/fusion36/output/stages.json), [domain.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/fusion36/output/domain.json), [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/results.json)

**Exhaustive Checks Run (all PASS):**
1. `build.py` (including 25,000-input `Sim` check): 0 wire diffs, 0 phase mismatches, 6 affine rewrites.
2. `ledger.py output`: independent exact rational probability walk confirms `1421.0` expected Toffolis (`DIV1` rev `176.5 raw -> 171.5 net`) and `59755.83993347414`.
3. `verify_logic.py` & `edges.py`: all 22,853 prefix bins, 523,267 signed lifts, 255 scale rows, and all 8 random HMR seeds pass with 0 mismatches.
4. `branches.py output/invsqrt.kmx` (exhaustive QHDL `BitSim` over all **3,133,452 inputs** × all **8 forced overflow measurement branches**): `residual_signs: 0`, `input_restored: True`, `scratch_clean: True`, all 1,220 measurements verified (`all measured sign coefficients vanish; all conditioned data intervals rejoin`).
5. `proof_rewrites.py output`: all 6 affine equalities proved across all 3,133,452 inputs (`0` mismatches).
6. `domain.py output` & `audit_cost.py output`: all 3,133,452 inputs verified (`mask_mismatches: 0`, `phase_mismatches: 0`, `margin: 38669880`, `worst_margin_x: 346169`, `analytical_score: 59755.83993347414`).

---

## 2. Exact Mathematical Derivation of the Delivered Win

In `DIV1`, the fractional remainder wires `r[-1..-5]` are freshly allocated and initialized to affine functions of `sig[3..6]` (representing $-c_j^2 \bmod 1$ since the normalized input $n$ is an integer):
- Before `j = 5`: $r[-2] = 1$, $r[-1] = 1 \oplus s_4 \oplus s_3$.
- At `j = 5`, position 0 adds `bits[0] = ~s3` and `cin = ~s4` into `r[-2]` with no carry-in from below, yielding the **exact affine invariant after `j = 5`**:
  $$r[-2]^{(5)} = 1 \oplus \neg s_3 \oplus \neg s_4 = 1 \oplus s_3 \oplus s_4.$$
- Before `j = 6`: $r[-3] = 1 \oplus s_5 \oplus s_4$. At `j = 6`, position 0 adds `bits[0] = ~s3` and `cin = s6` into `r[-3]`, yielding the **exact affine invariant after `j = 6`**:
  $$r[-3]^{(6)} = (1 \oplus s_5 \oplus s_4) \oplus \neg s_3 \oplus s_6 = s_3 \oplus s_4 \oplus s_5 \oplus s_6.$$

Both invariants hold algebraically for **every** $x \in [1, 3133452]$ (also verified empirically with 0 mismatches on 200,000 inputs and exhaustively in `domain.py`/`branches.py`).

**How `front.py` exploits them safely under HMR:**
1. **`undo_div1_j6` (`-0.5` T net):** Previously freed only `r[-3]` before calling `NW.game_add` on `L = 9, C = 7` (`11.0` T + `1` affine-erased `c1` = `11.0` net). We now step one position further: compute `c2`, settle the row-7 deferred `cross` phase while `c1, c2` are live (`settle_inner` inlined before modifying `tgt[2]`), zero and free `r[-2]` via `c.xor(tgt[1], s3, s4, a)`, and invoke `NW.game_add` on `L = 8, C = 7` (`9.5` T). Total: `1.0 (c2) + 9.5 = 10.5` T net (**−0.5 T**; `c1` remains affine-erased).
2. **`undo_div1_j7` (`-0.5` T net):** Previously freed only `r[-5], r[-4]` before calling `NW.game_add` on `L = 9, C = 5` (`12.0` T net after 3 affine-erased carries `c1, c2, c3`). We now compute `c4`, zero and free `r[-3]` via `c.xor(rm3, s3, s4, y, s6, a)`, and invoke `NW.game_add` on `L = 8, C = 5` (`10.5` T). Total: `1.0 (c4) + 10.5 = 11.5` T net (**−0.5 T**; `c1, c2, c3` remain affine-erased, and `HMR(c2, cross)` is unchanged).

---

## 3. Challenging Public `DIV2 = 241` and `DIV1/FOLD` Accounting (Avoiding Double Counting)

| Block | `key13` (`diagnostic-invsqrt.md`) | Public `2f35` (`audit.json`) | Control `fusion36` | Delivered `neon58_div` |
|---|---:|---:|---:|---:|
| `DIV1 + FOLD_K` | 150.0 + 181.5 = **331.5** | 150.0 + 181.5 = **331.5** | 149.0 + 181.5 = **330.5** | **149.0 + 180.5 = 329.5** |
| `DIV2` | 122.0 + 121.0 = **243.0** | 121.0 + 120.0 = **241.0** | 122.0 + 121.0 = **243.0** | 122.0 + 121.0 = **243.0** |
| **Combined `DIV1+FOLD+DIV2`** | **574.5** | **572.5** | **573.5** | **572.5** (ties public!) |

**Exact audit of `DIV1 + FOLD_K` (`329.5` vs public `331.5`):**
- `fusion36` already beat public `DIV1 + FOLD_K` by `1.0` T (retaining `P[9]` across `DIV1` forward to eliminate the `FOLD_K` forward product). Our `j = 6, j = 7` patch widens this lead to **`−2.0` T (`−72.0` pts) ahead of public `2f35`** in `DIV1 + FOLD_K`.
- Complete exact breakdown of the remaining `+22.5` T reverse overhead in `DIV1` (`171.5` rev vs `149.0` fwd):
  - `j = 1..4`: `41.0` rev vs `41.0` fwd (`0.0`)
  - `j = 5`: `10.0` net rev vs `11.0` fwd (`−1.0`)
  - `j = 6`: `10.5` net rev vs `11.0` fwd (`−0.5`)
  - `j = 7`: `11.5` net rev vs `13.0` fwd (`−1.5`)
  - `j = 8..13` (`C = 5` clean wires): `67.5` rev vs `57.0` fwd (**`+10.5`** ghost overhead: `3.0 + 2.5 + 2.0 + 1.5 + 1.0 + 0.5`)
  - `restore_bundle` (`j = 7..13` low replay `14.0` + `j = 14` unkept carry `1.0` + `j = 14..17` `16.0`): `31.0` rev vs `16.0` fwd (**`+15.0`**)

**Exact audit of public `DIV2 = 241` vs `fusion36` `DIV2 = 243` (Double-Counting Proof):**
- In `fusion36`, `DIV2` already has **zero ghost overhead** across every single row: `j = 1` is `8 fwd / 7 rev (−1)`, `j = 2..11` is `79 / 79 (0)`, and `j = 12..18` is `35 / 35 (0)` (5 kept carries on 5 clean wires + 1 affine-erased `j = 12` carry completely offset the `j = 12` low replay).
- Direct inspection of public `2f35` ops `8267..8272` (forward) and `23409..23414` (reverse) reveals the **entire** `2.0`-T difference:
  ```text
  8267: CX q30 q25;  8268: X q21;  8269: CCX q25 q21 q29;  8270: X q21;  8271: CX q30 q25;  8272: X q29
  ```
  Public `2f35` drops the `mux(v[5], v[6])` at `DIV2 j = 18` and uses unconditional `cin = v[6]`, executing 1 CCX instead of 2 in each direction (`121 + 120 = 241`).
- **Why claiming `DIV2 = 241` on top of `fusion36` is double counting:** We tested `DIV2 j = 18` with `cin = v[6]` (`m1=15, m2=17`) and late `DIV1` no-mux drops (`m1=14, 13`) against the **exact full 3,133,452-input minimax LP** with `fusion36`'s fixed `MAIN`/`idle.py` (`TAPS`) and `correction()` ([solve_full_313m.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/solve_full_313m.py), [full_313m_lp.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/full_313m_lp.json)):

| Variant (`m1` = last `DIV1` mux, `m2` = last `DIV2` mux) | Gross T saved | 120k sample LP margin | **Full 3,133,452 LP margin** | Worst `x` | Full-domain status |
|---|---:|---:|---:|---:|---|
| Control `(m1=15, m2=18)` | 0.0 | +105.12M | **+38.67M** | 346,169 | **PASS** |
| `(m1=15, m2=17)` (`DIV2 j=18` = `v[6]`, public 241) | 2.0 | +102.03M | **−242.25M** | 15,978 | **BLOCKED** (needs `MAIN/idle.py` refit + `POST` scale refit) |
| `(m1=14, m2=18)` (`DIV1 j=15` no-mux + keep `carry_14`) | 3.0 | +90.96M | **−43.51M** | 184,446 | **BLOCKED** (needs `MAIN/idle.py` + `PRE/POST` scale refit) |
| `(m1=14, m2=17)` | 5.0 | +86.00M | **−56.95M** | 15,978 | **BLOCKED** (needs `MAIN/idle.py` + `PRE/POST` scale refit) |
| `(m1=13, m2=17)` | 8.0 | +58.98M | **−111.83M** | 10,411 | **BLOCKED** (needs `MAIN/idle.py` + `PRE/POST` scale refit) |
| `DIV1 F1=4` (drop `r[-5]` completely from `j=7`) | ~39.5 | −3,416.8M (22k) | infeasible | — | **BLOCKED** (exceeds $2^{-24}/\sqrt{x}$ even on 22k sample) |

`fusion36` already spent that margin budget in `bm.py` (`MAIN` tail dropping the 4th virtual mux for `−2.5` T, vs `DIV2 j = 18`'s `−2.0` T). Note that `(m1=14, m2=18)` misses full-domain feasibility by only `43.5M` ticks (vs `~600M` tolerance) and `(m1=14, m2=17)` by `56.9M` ticks — **so a joint `DIV1/DIV2 + MAIN/idle.py` retune (out of scope for this lane, which leaves `MAIN` to others) is a promising 3–5 T (`108–180` pt) target.**

---

## 4. Rigorous Counterexamples & Lower Bounds for Borrowed / Reclaimed Wires in `DIV1` Reverse

Why can we not recover a 6th clean wire (`C = 5 -> 6`) across `DIV1` reverse `j = 8..13` and `restore_bundle` (which would save `~4.0–4.5` T per wire) without changing the arithmetic? Every wire class was tested and rigorously bounded ([prove_div_bounds.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/prove_div_bounds.py), [bounds_proofs.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_div/bounds_proofs.json)):

1. **Scale flag `f3 = [k >= 8]` (HMR-deferred reset across `DIV1` reverse): BLOCKED (information-theoretic collision).**
   - Concrete witness triple: $x \in \{4, 16, 64\}$ all normalize to $n = 2^{20} = 1{,}048{,}576$, $q = 128$, $\delta = -8208$, and unfolded $D = 131{,}071$, yet $f_3(4) = f_3(16) = 1 \neq 0 = f_3(64)$. Once `FOLD_K` reverse un-XORs `D[0], D[1]`, `f3` cannot be reconstructed from `(D, v, f0, f1, f2)`. Deferring `FOLD_K` reverse across `DIV1` reverse corrupts `D[0], D[1]` (`sig[18], sig[17]`), which `DIV1 j=17, 16` reverse immediately consume.
2. **Borrowing untouched `F = [f0, f1, f2, f3]` as dirty ancillas: BLOCKED (strictly worse real price).**
   - A dirty wire $d$ cannot be erased via `and_erase` (HMR destroys $|d\rangle$). Computing and uncomputing a carry into $d$ costs $\ge 2.0$ T (`+1.0` T overhead), and feeding $c \oplus d$ into the next majority introduces $\mathrm{MAJ}(a,b,c \oplus d) = \mathrm{MAJ}(a,b,c) \oplus d(a \oplus b)$ (`+1.0` T). Meanwhile `NW.game_add` ghosting at `C = 5` costs only `+0.5` T per excess carry.
3. **Untouched sign bits `sig[1], sig[2], sig[3], sig[5]` during `DIV1` reverse `j = 17..9`: BLOCKED (collision witnesses).**
   - Explicit pairs with identical `(v, all other sig[1..18])` and opposite target bit:
     - `sig[1]`: `(65536, 66049)`
     - `sig[2]`: `(65536, 1052676)` ($1024^2$ vs $1026^2$)
     - `sig[3]`: `(65536, 1050625)` ($1024^2$ vs $1025^2$)
     - `sig[5]`: `(25589, 25599)`
4. **The unique redundant untouched sign bit `sig[4]` (new number-theoretic discovery) — BLOCKED for separate restoration by a `q26`-style lower bound:**
   - **Exact uniqueness theorem:** Writing $\sqrt{n} = m + f$ with integer $m = \lfloor\sqrt{n}\rfloor$ fixed by `(q, sig[1..3])`, flipping only `sig[4]` shifts $f \in [0, 1/2)$ to $f + 1/2$, changing $n$ by $(m + f + \frac{1}{2})^2 - (m + f)^2 = m + f + \frac{1}{4} \in [m+\frac{1}{4}, m+\frac{3}{4})$, which is bounded away from every integer by $\ge 1/4$. Thus `sig[4]` has **zero collisions** across all legal inputs and is untouched across 8 reverse rows (`j = 17..10`).
   - **Gross savings if HMR-freed across `j = 17..10`:** `+1.0` T in `restore_bundle` + `4 × 0.5` T on `j = 13..10` = **`3.0` T gross**.
   - **Multiplicative complexity lower bound at `j = 9`:** On the full 30-wire state at `j = 9` (restricted to $k = 0$ so $F = 0$, with `v[3..6]` and `r[0..5]` frozen), we found **61,686** nonzero displacements in the remaining 16 bits witnessing both $\Delta s_4 = 0$ and $\Delta s_4 = 1$, containing an explicit **8-dimensional GF(2) subspace** (`basis = [33, 72, 129, 256, 512, 2075, 4108, 16386]`). Any fixed-order separate restoration circuit with $t$ products has at most $2t$ linear forms, so $t \le 3$ leaves a $\ge 2$-dim common kernel where $\Delta s_4$ must be constant—contradiction. Hence **separate restoration requires $\ge 4$ products**, giving net gain $\le 3.0 - 4.0 = -1.0$ T.
5. **Quadratic invariants of `r[-5](j=17)` and `u[-1](j=18)`:**
   - `DIV1 r[-5](j=17)` is exact degree 2 (19 quadratic terms, alternating rank **9**), so its HMR phase `(-1)^(b0 * r[-5])` is Clifford (`0` T), **but** `r[-4](j=17)` is degree $\ge 3$ and `j = 13..7` reverse still require the `r[-5], r[-4]` carry trajectory.
   - `DIV2 u[-1](j=17)` is exact degree 2 (alternating rank **6**), and `fusion36` already achieves `0.0` net reverse overhead in `DIV2 j = 12..18`.
6. **`FOLD_K` reverse (`scale.py`, `9.0` T):**
   - Exhaustive enumeration of all $2^{15} = 32{,}768$ affine forms $A \equiv 1$ on $k = 9$ in 26 variables (`joint + low[:1]`) found a minimum of 23 `k=7` rows inside $S = A \land B$ (`total_S = 35`) and **0** solutions making `PRE_NINE` affine (confirming `9.0` T is tight under the `(PRE_FI, PRE_NINE, PRE_EIGHT)` split).

---

## 5. Next Decisive Experiment (Cross-Lane)

Pure local `DIV1/DIV2` ancilla/borrowing changes with fixed `NORM/MAIN/END` have a demonstrated ceiling of **`−1.0` T** (`59,755.84`) because `DIV2` is already at `0.0` reverse overhead and `DIV1` reverse's remaining `+22.5` T is protected by the `f3`, `sig[1..5]`, and `sig[4]` ($\ge 4$ products vs $3.0$ gross) bounds. The decisive next test to unlock **`3–8` T (`108–288` pts)** from `DIV1/DIV2` is a **joint `DIV1(m1=14 or 13) + DIV2(m2=17) + MAIN/idle.py` refit**, where `idle.py`'s free CNOT taps recover the `43.5M–56.9M` tick margin shortfall exposed on the full 3,133,452-input LP.
