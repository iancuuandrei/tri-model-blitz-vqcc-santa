# Track 5 Report: First-Principles Dissection of the `Q = 888..900` Band for DQI (`<= 280 B` Moonshot)

**Scope:** Clean-sheet, bit-exact gate-level dissection of every qubit width in **`Q ∈ {888, 889, 890, 892, 895, 896, 898, 900}`** (plus the adjacent `Q = 899` and `Q = 901` cliffs) for the `[4095, 4025, 71]` over `GF(2^12)` DQI decoder (`Score = R_0 * Q^2 * mean_T`, `R_0 = 1.1912604648115832`).  
**Executable Verification Suite:** [`probe_band_888_900.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track5_band_888_900/probe_band_888_900.py) (`14.57 s`, CPU-only, `peak RSS = 51.67 MB <= 400 MB`, `0` value errors, `0` HMR phase errors, `0` dirty-spectator errors, `100%` passing negative controls) → [`results_band_888_900.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track5_band_888_900/results_band_888_900.json).  
**Labeling Discipline:** Every numerical claim is strictly labeled **`CERTIFIED`** (from `#76` official build receipts / `source76/sites.py` & `expected.json`), **`VERIFIED`** (bit-exact simulated + HMR phase-verified in `probe_band_888_900.py` or `source76/trace_plan.py`), or **`PROJECTED`** (extrapolated composite decoder totals).

---

## Executive Verdict

1. **`Q = 888` is doubly blocked on the QV2 confluent architecture (`VERIFIED`):** Even if `gauge.flag` (`1 Q`) were somehow eliminated (which faces an exact **`+4,095`-state Pigeonhole obstruction** and has zero globally nonzero 12-bit anchor in `synthesis`), `extract_return` (`a = 16..9`) **independently** holds `865` live qubits via `E = f_{2a-1}` *after* `gauge.flag` is already freed. Our gate-verified 24-bit `E`-parking primitive (`71 T/cycle`, `peak_Q = 888`, `0` value/phase errors) still adds **`+1,707.5..+2,275.5 T`** (`2.3x–3.1x` over the `733.0 T` `Q = 888` break-even) — and `synthesis` + `converter` add `+26,411 T` on top (`Regime A = 332.105 B`, **`+25.87 B` worse** than `Q = 889`). Going narrower than `889` requires a non-confluent zero-carry (`Q <= 876`) or 12-bit-carry (`Q = 877`) architecture, not shaving `1 Q` off QV2.
2. **Correction to prior `neon_width` audits on `Q = 890..900` (`VERIFIED`):** Prior audits missed `s1_dual.finish`, `stream_wide`, `phase6_wide`, `fresh57_22` (new `57`-T `inv12` in **22 helpers** instead of 24!), and `npclose_321`/`319` inside `Q <= 900`. Reconciling **all `195` `narrow19` sites** in `#76` (`source76/sites.py`, `CERTIFIED`) with zero double-counting, our 16 bit-exact verified micro-kernels + exact Chien `W = 14..25` recover **`-2,248 T` at `Q = 895`**, **`-2,543 T` at `Q = 898`**, **`-2,873 T` at `Q = 900`**, and **`-4,014 T` at `Q = 901`** (a sharp `-1,141 T` single-qubit cliff at `36` spare wires!). **Yet `Q = 889` STILL strictly dominates every width `890..901` on unmodified `#76` (`306.232 B` vs `308.234 B` at `895`, `311.085 B` at `900`, `310.673 B` at `901`)** because the quadratic width tax is `4,346.5 T` (`895`), `7,902.4 T` (`900`), and `8,606.5 T` (`901`).
3. **`hoist6`/`hoist7` at `Q = 900` (`VERIFIED`):** Contrary to `DOSSIER_DQI_SUB275B.md` (which miscounted `p1 + 5 V + 1 T` as `Q = 900` when clean `hoist6` actually requires **`Q = 912`**), we constructed and bit-exact verified a **dirty-ancilla `Q = 900` (`864 + 36 = 900` exact)** 6-point `hoist6` using untouched terminal syndromes `S66..S69` (`0` value/phase/spectator errors). However, reversible pebbling of the degree-5 chain (`M2 -> M1 -> T1 -> H`) costs `54 mul12 = 2,268 T/dir` vs `hoist5`'s `19 mul12 = 798 T/dir`, yielding a net **loss** of **`-736 T` (2 dirs)** at `Q = 900` (and only **`+692..+860 T` net** even for clean `35`-`mul12` `hoist6` at `Q = 912`, or **`+1,624 T`** for clean `hoist7` at `Q = 912` vs `16.4k T` `Q^2` tax).
4. **Solving the `Q = 900` / `890`-Data-Wire (`3fb3bafb43fe`, M28) Riddle (`VERIFIED` + `PROJECTED`):**
   - M28's `S1 + Term + S2` (`189,703 T`) is only **`2,672 T`** below `#76` (`192,375 T`), which is **100% explained** by our verified `Q = 900` wide micro-kernels (`~2.7k T`).
   - The **only** large structural gap to `3fb3bafb43fe` (`S3 = 81,484 T`, `-7,443 T` vs `#76`'s `88,927 T`) and M28 (`S3 = 82,789 T`, `-6,138 T`) is **S3 Converter**.
   - `3fb3bafb43fe`'s `890` scan data wires at `Q = 900` match `split_finish.py`'s `slots = 2` split-root escrow banks (`865 + 24 + 1 = 890`, leaving `10` Chien ladder wires → `W = 0`, `+259 T` Chien penalty). We bit-exact verified `final_cells` for `slots = 1, 2` (`0` phase errors) and computed the exact hypergeometric + Clopper-Pearson frontier: unguarded `fwalk` (`32` base-field denominators) suffers **`~798` failures/102,400 draws** (`+240k T` CP tax), and even guarded `fwalk` with `slots = 2` suffers **`30.4` `final_cells` overflows/102,400 draws** (`+22.6k T` CP tax!). Reaching `0`-failure requires `slots >= 3` (`888` scan data wires *if* `carry[12:]` is freed, or `901` data wires at `Q >= 911`) OR a **guarded hybrid / fused S3 rewrite** that keeps `865` data wires (`0` escrow wires).
   - **Critical punchline:** If a `0`-failure `-7,443 T` S3 rewrite does **not** hold escrow wires across Chien, it achieves **`299.224 B` at `Q = 889`** (`PROJECTED`, beating `304.332 B` by `5.11 B` and beating `Q = 900`'s `303.903 B` by `4.68 B`!). Even if `carry[12:]` (`12 Q`) is retired before S2/S3/Chien (`853`-live → `36` spare wires inside `Q = 889`!), `Q = 889` drops another **`-2,997 T` free** to **`296.40 B` (`PROJECTED`)**.
5. **What is still mathematically missing to reach `<= 280 B` (`PROJECTED`):**
   - At `Q = 889` (`280 B` target = **`297,404 T`**, `-27,863 T` below `#76`) or `Q = 900` (`280 B` target = **`290,179 T`**, `-35,088 T` below `#76`), **no combination of `Q = 888..900` width unlocks (`-2.9k T`) + S3 split/fused converter (`-7.5k..-11k T`) reaches `280 B`** — a **`~14k–22k T` deficit** remains. Closing that gap inside `Q = 888..900` strictly requires breaking at least two core algorithmic/algebraic walls: (a) a **`Q = 864..876` zero-carry S1/S2/S3 architecture** (`-9.5k` to `-18k T` `Q^2` leverage), (b) **base-field/bilinear tensor rank breakthroughs** (`mul12: 42 -> <= 38` `-13.6k T`, `aligned166: 166 -> <= 150` `-5.8k T`, `mul24: 99 -> <= 92` `-4.6k T`), or (c) **eliminating the S2/S3 confluent/converter return asymmetry** (`~20k+ T` structural cut).

---

## 1. Certified `#76` Baseline & Exact Stage-by-Stage Live-Qubit Profile

From `source76/expected.json`, `source76/sites.py`, and `dqi_astra76_grandfusion_q889/RESULTS.json` (**`CERTIFIED`**):

| Metric / Stage | `#76` Value (`CERTIFIED`) | Persistent Live `Q` | Spare Wires (`Q=889`) | Peak `Q` | Dominant Bottleneck |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Total Score / Mean T / Static T** | **`306.2317 B`** / `325,266.92 T` / `325,796 T` | `864–865` | `24–25` | `889` | All 9 stages hit `889` |
| `extract` (S1 fwd, `a=1..16`) | `55,000 T` (S1 total `115,039 T`) | `864` (`840 S + 24 carry`) | `25` | `889` | `hoist5`, `mul24 (99)`, `aligned166`, `inv12 (63)` |
| `extract_return` (`a=16..9`) | (part of S1 `115,039 T`) | **`865`** (`840 S + 24 carry + 1 E`) | **`24`** | `889` | `E = f_{2a-1}` live (NOT `gauge.flag`!) |
| `extract_return` (`a=8..1`) | (part of S1 `115,039 T`) | `864` (`840 S + 24 carry`) | `25` | `889` | `s1_dual` (`i=7,8`), `stream` (`i=1..6`) |
| `terminal` + `terminal_return` | `13,516 T` | **`865`** (`852 (N,D) + 12 carry[12:] + 1 g`) | `24` | `889` | `SeqEnd`, `gauge_prefix`, `zero20` |
| `synthesis` + `synthesis_return` (S2) | `63,820 T` | **`865`** (`852 + 12 + 1`) | `24` | `889` | `33` `npclose (338 T)`, `mul12 (42)` |
| `converter` + `converter_return` (S3) | `88,927 T` | **`865`** (`852 + 12 + 1`) | `24` | `889` | `8` `r2_early (726 T)`, `16` `stream (218 T)`, `mul24` |
| `scan` (Chien) | `43,965.04 T` mean (`44,027` static) | **`865`** (`+10` ladder `+14` acc) | `24` (`W=14`) | `889` | `11*4026 - 259` closures (`trace_plan`) |

**Exact 100%-Reconciled `#76` `narrow19` Site Census (`source76/sites.py`, `CERTIFIED`):**  
Every single one of the **`195`** `narrow19` (`19 T`) calls in `#76` is accounted for with **zero overlap**:
- **`44`** plain `inv12_deferred` @ `864`-live (`lift64`, `63 T`) + **`63`** plain `inv12_deferred` @ `865`-live (`64 T`; includes the `8` `r2_early` calls) = **`107`**
- **`2`** `s1_dual.finish` @ `864`-live (`i=7,8`, `293 T`) + **`8`** `s1_dual.finish` @ `865`-live (`i=9..16`, `294 T`) = **`10`**
- **`41`** `npclose` @ `865`-live (`33` S2 + `8` S3 `r2_early`, `338 T`)
- **`6`** `stream` @ `864`-live (`extract_return i=1..6`, `218 T`) + **`16`** `stream` @ `865`-live (`converter_return`, `218 T`) = **`22`**
- **`15`** `phase6` @ `877`-entry (`865 + 12`: `14` S1 `inverse_closed` + `1` S3 `leaf_div`, `76 T`)
- **Sum:** `44 + 63 + 2 + 8 + 41 + 6 + 16 + 15 = 195` (`CERTIFIED` exact; the remaining `4` `reduced17` + `10` `fresh17` calls in `#76` are already at `17 T`).

---

## 2. Why `Q = 888` Fails: Double Structural Obstruction (`VERIFIED`)

Break-even for `Q = 889 -> 888` is only **`733.0 T`** (`1 - (888/889)^2` of `325,266.9 T`). Attempting to drop `865 -> 864` persistent qubits without starving `mul24` (`24 -> 23` scratch, which blew up `+28k T` in `neon_width`) hits **two independent hard walls**:

1. **Wall A (`terminal..converter`, `gauge.flag` = `1 Q`):**
   - **Exact Pigeonhole Obstruction (`VERIFIED`):** `carry ∈ GF(2^24)*` has `2^24 - 1 = 4,095 × 4,097` nonzero states, whereas a 12-bit projective pair `(lam ≠ 0, other)` has only `4,095 × 4,096` states — an exact **`+4,095`-state excess** requiring a spare-state fraction `delta >= 1/4097 = 2.4408e-4` inside the remaining registers to bijectively absorb `gauge.flag`.
   - Even **all 17** nonzero 24-bit extraction heads combined supply only `17 / 2^24 = 1.0133e-6` (`241x` too small!). Only a globally nonzero 12-bit anchor (`1/4096 = 2.4414e-4 >= 1/4097`) suffices — yet `neon_width`'s 102,400-shot census proved **zero** 12-bit coordinates of `(N, D)` are globally nonzero across `synthesis` steps `0..32`, and making `A[17]` monic in `converter` costs `+1,463 T` alone (2x the entire `733 T` budget).
2. **Wall B (`extract_return a = 16..9`, `E = f_{2a-1}` = `1 Q` — INDEPENDENT of `gauge.flag`!):**
   - `gauge.flag` is **already freed** before `extract_return`, yet `E` keeps `live = 865` across `a = 16..9` (`8` nodes).
   - Because `E = 1 => X = 0` and `P0 != 0` on regular paths, we implemented and gate-verified **24-bit `E`-parking onto `(P0, X)`** (`cswap(E, P0, X) -> HMR(E) -> [24-wire mul24 peak at Q = 888] -> zero_xor(P0, E) -> cz(mE, E) -> cswap(E, P0, X)`):
     - **`VERIFIED`:** `static_T = 71 T/park-unpark cycle`, `peak_Q = 888`, `0` value errors, `0` phase errors (negative control: `58` phase errors).
     - Across `a = 16..9` (`3–4` 24-wire peaks per node × `8` nodes + `3.5 T` `seam76` `retire_flag` overflow): **`+1,707.5 T` (min 3 parks/node)** to **`+2,275.5 T` (exact 4 parks/node)** — already **`2.3x–3.1x` worse than the `733 T` break-even** even if Wall A didn't exist!
3. **Total `Q = 888` on QV2 (`VERIFIED` + `PROJECTED`):** `+44` (`inv12`) `+ 2` (`s1_dual`) `+ 97` (`term`) `+ 15` (Chien `W=13`) `+ 24,948` (`synth` 23-wire) `+ 1,463` (`conv`) `+ 1,707.5` (`E`-parking) = **`+28,276.5 T` → `332.105 B`**.

---

## 3. Complete `Q = 894..901` Micro-Kernel Unlock Ladder (`VERIFIED` Bit-Exact)

Every kernel below was implemented from scratch in [`probe_band_888_900.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_280b_moonshot/track5_band_888_900/probe_band_888_900.py) and verified bit-exact (all output values, all HMR measurement signs across fair random masks, zero-input edge cases, exact peak `Q`, and failing negative control when phase repayment is dropped):

| Kernel (`VERIFIED`) | Static T | Helpers (`ΔQ`) | Fits `Q` (`865`-live) | Fits `Q` (`864`-live) | Saving / Call vs `#76` | Exact `#76` Sites | Max Saving (All Sites) | Value / Phase Err (Neg Ctrl) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `reduced17` (`GF(64)`) | `17` | `11` | `889` (`17` tot) | `889` | `-2 T` vs `narrow19` | sub-kernel | (rolled below) | `0 / 0` (`31`) exh. `64/64` |
| **`fresh57_22` (NEW!)** | **`57`** | **`22`** *(was 24!)* | **`899`** *(+norm12)* | **`898`** | `-7 T` / `-6 T` | `107` plain `inv12` | **`-705 T`** | `0 / 0` (`137`) exh. `4096` |
| `inv12_deferred_57` | `57` | `22` | **`899`** | **`898`** | `-7 T` (`63`) / `-6 T` (`44`) | `107` plain `inv12` | **`-705 T`** | `0 / 0` (`127`) exh. `4096` |
| `phase6_61` | `61` | `17` *(>877)* | **`894`** | `893` | `-15 T` | `15` (`14` S1 + `1` S3) | `-225 T` | `0 / 0` (`33`) |
| `phase6_59` | `59` | `19` *(>877)* | **`896`** | `895` | `-17 T` | `15` (`14` S1 + `1` S3) | **`-255 T`** | `0 / 0` (`36`) |
| **`npclose_321` (NEW!)** | `321` | `30` | **`895`** | `894` | `-17 T` | `41` (`33` S2 + `8` S3) | `-697 T` | `0 / 0` (`136`) |
| **`npclose_319` (NEW!)** | `319` | `33` | **`898`** | `897` | `-19 T` | `41` (`33` S2 + `8` S3) | `-779 T` | `0 / 0` (`123`) |
| `npclose_309` *(36h cliff)* | `309` | `36` | **`901`** | **`900`** | `-29 T` | `41` (`33` S2 + `8` S3) | **`-1,189 T`** | `0 / 0` (`112`) |
| **`stream_193` (NEW!)** | `193` | `30` | **`895`** | `894` | `-25 T` | `22` (`6` S1 + `16` S3) | `-550 T` | `0 / 0` (`35`) |
| **`stream_188` (NEW!)** | `188` | `34` | **`899`** | **`898`** | `-30 T` | `22` (`6` S1 + `16` S3) | `-660 T` | `0 / 0` (`41`) |
| `stream_173` *(36h cliff)* | `173` | `36` | **`901`** | **`900`** | `-45 T` | `22` (`6` S1 @ `900`, `16` S3 @ `901`) | **`-990 T`** | `0 / 0` (`34`) |
| **`s1_dual_277` (NEW!)** | `277` (`66` core) | `30` | **`895`** | `894` | `-17` (`8`) / `-16` (`2`) | `10` (`s1_dual.finish`) | `-168 T` | `0 / 0` (`131`) |
| **`s1_dual_275` (NEW!)** | `275` (`64` core) | `33` | **`898`** | `897` | `-19` (`8`) / `-18` (`2`) | `10` (`s1_dual.finish`) | `-188 T` | `0 / 0` (`125`) |
| **`s1_dual_272` (NEW!)** | `272` (`61` core) | `36` | **`901`** | **`900`** | `-22` (`8`) / `-21` (`2`) | `10` (`2` @ `900`, `8` @ `901`) | **`-218 T`** | `0 / 0` (`116`) |
| `reverse_pair_700` | `700` | `34` | **`899`** | `898` | `-26 T` *(already in inv12+np)* | `8` (`r2_early`) | *(in inv12+np)* | `0 / 0` (`65`) |
| `reverse_pair_633` *(36h!)* | `633` | `36` | **`901`** | **`900`** | `-93 T` *(**-57 T extra** fusion!)* | `8` (`r2_early`) | **`-456 T`** extra | `0 / 0` (`64`) |

**Key Micro-Kernel Discovery:** Replacing `fresh17` (`13` helpers) with `reduced17` (`11` helpers) inside `fresh57` creates **`fresh57_22` (`57 T`, `22` helpers)**, pulling the `57`-T source-preserving `GF(2^12)` reciprocal from `Q = 901` down to **`Q = 899`** alongside a live `norm12` (`865 + 12 + 22 = 899`). Likewise, retaining `c = N_6(N(u))` (and `w3` at `Q = 898`) across `chart_norm` in `s1_dual.finish` skips the redundant `15`-T `init_norm(lo, hi)` rebuild (`-168..-218 T` across 10 calls).

---

## 4. `hoist6` at Exact `Q = 900` (`VERIFIED`) & `890`-Data-Wire S3 Escrow (`VERIFIED`)

### 4.1 Dirty-Ancilla 6-Point `hoist6` at Exact `Q = 900` (`864 + 36 = 900`)
- **Qubit correction to `DOSSIER_DQI_SUB275B.md`:** Clean 6-point `hoist6` (`P0..PB2`, deg 5, 6 points `V[0..5]`) requires `864 + 36` (`W0..W2` for `V[3..5]` alongside `p1, carry[:12], carry[12:]`) **plus** `12` (`W3` clean temporary `T`) = **`Q = 912`**, NOT `Q = 900`.
- **Gate-Verified `Q = 900` Construction (`VERIFIED`):** By storing `V[0..5]` in `(p1, carry[:12], carry[12:], W0, W1, W2)` and toggling untouched terminal syndromes `S66..S69` as dirty ancillas for `t = 4, 5, 0`, `probe_band_888_900.py` executes full 6-point `hoist6` across all 14 nodes `a = 3..16` at **exact `peak_Q = 900`** with `0` value errors, `0` HMR phase errors (negative control: `35` phase errors), and `0` dirty-spectator errors.
- **T-Count Verdict (`VERIFIED`):** Setup + HMR cleanup costs `54 mul12 = 2,268 T/dir` (`total = 3,654 T/dir`), vs `#76` `hoist5`'s `19 mul12 = 798 T/dir` (`+1,470 T/dir` overhead vs `1,018 T/dir` PB2 excess saved + `84 T/dir` PA slot 4 = `1,102 T/dir` gross) → **net `-736 T` loss (2 dirs)** at `Q = 900` (`-904 T` without PA slot 4). Even optimal clean `hoist6` at `Q = 912` (`35 mul12 = 1,470 T/dir` via degree-2 `M2` sharing + clean `W3`) nets only **`+692..+860 T` (2 dirs)** (`PROJECTED`), and clean `hoist7` (`P0..PA3`, deg 5, `a = 4..16`, `41 mul12 = 1,722 T/dir`) nets **`+1,624 T` (2 dirs)** at `Q = 912` (tiny against `Q = 912`'s `+16,385 T` `Q^2` tax).

### 4.2 Dissecting `3fb3bafb43fe`'s `Q = 900` (`890` Scan Data Wires, `S3 = 81,484 T`)
We verified `source76/.../split_finish.py`'s `final_cells` split-root escrow banks (`slots = 1, 2`) bit-exact on forced 1- and 2-root collisions (`0` phase errors, negative control `30` phase errors) and computed the exact hypergeometric (`deg D = 35`, `16` split base-field points out of `4,095`) + Clopper-Pearson (`102,400` draws) penalty:

| Escrow `slots` | Escrow `Q` | Scan Data Wires (`865+12s`) | `P(>= s+1 roots in 16 pts)` (`VERIFIED`) | Exp. `final_cells` Fails / `102.4k` | CP Tax `final_cells` Only (`T`-eq.) | Exp. Total Fails w/ Unguarded `fwalk` (`32` denoms) | CP Tax w/ Unguarded `fwalk` (`T`-eq.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0` | `865` | `1.285e-1` | `13,163.2` | `∞` (infeasible) | `13,960.2` | `∞` |
| `1` | `12` | `877` | `7.901e-3` | `809.0` | `+242,555 T` | `1,606.0` | `+453,024 T` |
| **`2`** (`3fb3` width!) | **`24`** | **`889–890`** (`W=0`, `+259 T` Chien!) | **`2.969e-4`** | **`30.40`** | **`+22,648 T`** | **`827.4`** | **`+247,037 T`** |
| `3` | `36` | `901` (`888` if `carry[12:]` freed) | `7.572e-6` | `0.78` | `+1,452 T` | `797.8` | `+239,817 T` |

**Crucial Finding:** Holding `24–25` split-root escrow wires at `Q = 900` (`890` scan data wires, leaving `10` Chien ladder wires → `W = 0`, `0` closures, `+259 T` vs `#76`) explains `3fb3bafb43fe`'s exact wire budget and `~7.4k–10k T` S3 cut — **but raw `split_finish` (`slots = 2`) is Clopper-Pearson-fatal (`+22.6k T` even with guarded `fwalk`)**. Any *competitive, zero-failure* `Q = 889..900` S3 win (`-7,443 T` class) must either guard/hybridize split pivots without overflowing `slots`, or rewrite S3's quadratic/linear converter without persistent escrow banks (keeping `865` scan data wires so `Q = 889` also captures it!).

### 4.3 What If `carry[12:]` (`12 Q`) Were Retired Before S2/S3/Chien (`853`-Live → `36`/`47` Spare Wires)?
In `#76`, `carry[12:]` (`c_hi`) cannot be cheaply uncomputed at `gauge_prefix` because `extract_return` needs all 24 bits of `carry = 1/n_33` (HMR repayment requires re-evaluating `n_33` across 33 heads, `~16k+ T`). However, if a 12-bit-carry or zero-carry S1 architecture (Tracks 1–3) frees `carry[12:]` (`853`-live across S2/S3/Chien):
- **At `Q = 889` (`36` spare wires in S2/S3/Chien, `0` `Q^2` tax!):** Unlocks `inv12_57` on `63` S2/S3 calls (`-441 T`), `npclose_309` on `41` calls (`-1,189 T`), `reverse_pair_633` extra fusion on `8` calls (`-456 T`), `stream_173` on `16` S3 calls (`-720 T`), `phase6_59` on `1` S3 call (`-17 T`), and Chien `W = 26` (`433` closures, `-174 T`, `VERIFIED`) = **`-2,997 T` FREE at `Q = 889` (`303.41 B` on unmodified S3; `296.40 B` with `-7,443 T` S3, `PROJECTED`)**!
- **At `Q = 900` (`47` spare wires in S2/S3/Chien):** Micro-kernels are **already saturated at `36` spare wires** (`npclose_309`, `stream_173`, `reverse_pair_633` already hold all 12/24-bit intermediates!). Going from `36` to `47` spare wires only adds `+111 T` in Chien (`W = 37`, `544` closures = `-285 T` vs `-174 T`, `VERIFIED`) + `~136 T` in `inv24`-held `reverse_pair` (`616` vs `633 T`) + `~780 T` on S1 micro-kernels (`~1,027 T` total vs `7,902.4 T` `Q^2` tax) — **unless** those `36` extra wires fund `slots = 3` split-root escrow inside `Q = 900` (`852 + 36 = 888` scan wires, `W = 2`, `0.78` overflows/102k).

---

## 5. Master `Q ∈ {888, 889, 890, 892, 895, 896, 898, 900}` Co-Design Comparison Table

- **Regime A (`VERIFIED` component deltas, `PROJECTED` composite):** Complete, zero-double-counted micro-kernel + Chien (`W = Q - 875`) unlocks on `#76` (`325,266.9 T`, `CERTIFIED` at `Q = 889`).
- **Regime B (`PROJECTED`):** Regime A **plus** a zero-failure `3fb3bafb43fe`-class S3 converter cut (`-7,443 T`, preserving `865` scan data wires; note: if `Q = 900` uses `890` scan data wires with `W = 0`, add `+422 T` vs `W = 25` → **`304.310 B`**).
- **`Q = 899` and `Q = 901` included as reference cliff rows** (`fresh57_22` fires at `899`; the `36`-spare-wire cliff fires at `901`!).

| `Q` | Spare (`865` / `864`) | `Q^2` Tax vs `#76` (`T`) | `inv12` (`107`) | `s1_dual` (`10`) | `npclose` (`41`) | `r2_633` Extra | `stream` (`22`) | `phase6` (`15`) | `term` | Chien (`W`, `ΔT`) | **RegA `ΔT`** (`VERIFIED` sum) | **RegA Score** (`B`, `PROJ`) | **RegB (+S3 `-7.4k`)** (`B`, `PROJ`) | **Gap RegA → `280 B`** (`T`) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **888** | `23 / 24` | `-733.0` | `+44` | `+2` | `0` | `0` | `0` | `0` | `+97` | `W=13 (+15)` | `+28,276.5`* | `332.105` | `325.113` | `55,469` |
| **889** | **`24 / 25`** | **`0.0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`W=14 (0)`** | **`0.0`** | **`306.232`** *(CERT)* | **`299.224`** | **`27,862`** |
| **890** | `25 / 26` | `+730.5` | `-63` | `-8` | `0` | `0` | `0` | `0` | `-27` | `W=15 (-15)` | `-113.0` | `306.814` | `299.791` | `28,417` |
| **892** | `27 / 28` | `+2,184.2` | `-63` | `-8` | `-82` | `0` | `-44` | `0` | `-27` | `W=17 (-45)` | `-269.0` | `308.047` | `300.992` | `29,590` |
| **895** | `30 / 31` | `+4,346.5` | `-491` | `-168` | `-697` | `0` | `-550` | `-225` | `-27` | `W=20 (-90)` | **`-2,248.0`** | `308.234` | `301.132` | `29,588` |
| **896** | `31 / 32` | `+5,062.4` | `-491` | `-168` | `-697` | `0` | `-550` | `-255` | `-27` | `W=21 (-105)` | `-2,293.0` | `308.880` | `301.762` | `30,198` |
| **898** | `33 / 34` | `+6,487.2` | `-579` | `-188` | `-779` | `0` | `-580` | `-255` | `-27` | `W=23 (-135)` | `-2,543.0` | `310.021` | `302.871` | `31,251` |
| *899* | *`34 / 35`* | *`+7,195.9`* | *`-705`* | *`-188`* | *`-779`* | *`0`* | *`-660`* | *`-255`* | *`-27`* | *`W=24 (-149)`* | *`-2,763.0`* | *`310.500`* | *`303.334`* | *`31,679`* |
| **900** | `35 / 36` | `+7,902.4` | `-705` | `-194` | `-779` | `0` | `-750` | `-255` | `-27` | `W=25 (-163)` | **`-2,873.0`** | `311.085` | `303.903`** | `32,215` |
| *901* | *`36 / 37`* | *`+8,606.5`* | *`-705`* | *`-218`* | *`-1,189`* | *`-456`* | *`-990`* | *`-255`* | *`-27`* | *`W=26 (-174)`* | ***`-4,014.0`*** | *`310.673`* | *`303.475`* | *`31,718`* |

*\*`Q = 888` includes `+28,118.5 T` hard blockers (`+24,948` synth + `+1,463` conv + `+1,707.5` `E`-parking).*  
*\*\*`Q = 900` Regime B with `890` scan data wires (`W = 0` Chien) is `304.310 B` (`PROJECTED`, zero-failure assumption).*

---

## 6. Path to `< 295 B` and `<= 280 B`: What Actually Wins vs. What Is Still Missing

1. **Immediate `< 304.332 B` and `< 300 B` Winner (`Q = 889`, NOT `Q = 900`):**
   - Pure width widening (`Q = 890..901`) is **mathematically dominated** by `Q = 889` on `#76`: even our newly discovered `-2,873 T` (`Q = 900`) and `-4,014 T` (`Q = 901`) micro-kernel + Chien stacks recover less than **half** of the `Q^2` width tax (`7,902 T` / `8,607 T`).
   - Any **`Q = 900` win over `304.332 B`** MUST come from an architectural rewrite that genuinely requires `> 24` persistent/scratch wires (such as a guarded split-pivot S3 saving `>= 10k T`) — and if that S3 rewrite fits inside `865` live wires, porting it to **`Q = 889`** immediately wins **`~299.2 B`** (`PROJECTED`, `4.7 B` ahead of `Q = 900`), or **`~296.4 B`** (`PROJECTED`) if `carry[12:]` is also retired before S2/S3/Chien (`36` spare wires at `Q = 889`)!
2. **Exact Deficit to `<= 280 B` (`PROJECTED`):**
   - Target budgets: **`297,404 T`** at `Q = 889` (`-27,863 T` from `#76`) vs. **`290,179 T`** at `Q = 900` (`-35,088 T` from `#76`).
   - Even stacking **Regime B (`-7.4k..-11k T` S3 rewrite)** + **freeing `carry[12:]` (`-3.0k T` at `Q = 889`)** leaves **`~14k–17.5k T`** to reach `280 B` at `Q = 889` (and **`~21k–24.5k T`** at `Q = 900`!).
   - **Therefore, breaking `<= 280 B` inside `Q = 888..900` is mathematically impossible by register packing / wide micro-kernels / `hoist6–7` alone.** It requires combining S3 restructuring with **at least one of**:
     - Breaking the core bilinear/inversion tensor walls across all stages (`mul12: 42 -> 38` = `-13.6k T`, `aligned166: 166 -> 150` = `-5.8k T`, `mul24: 99 -> 92` = `-4.6k T`), **or**
     - Eliminating S1/S2/S3 return-pass asymmetry via a fundamentally cheaper algebraic elimination / polynomial evaluation pipeline (`-15k..-25k T`), **or**
     - Escaping the `888..900` band downward to a **zero-carry `Q <= 876`** architecture (`-9.5k T` `Q^2` leverage at `876`, `-18.3k T` at `864`).
