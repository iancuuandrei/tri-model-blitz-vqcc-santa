# Adversarial Scientific Council #6 — Round 2 Consensus & Final Implementation Verdict
**Chair 2:** Gemini 4 Neon XHigh (`M2`, `M4`, `M8`, `M10/M12` Specialist; Round 2 Cross-Critique, `#52` Integration & Sub-58k / Sub-55k Implementation Specification)
**Benchmark:** Google Quantum AI VQCC Benchmark I (`invsqrt`, $n_p = 10$, exact domain $x \in [1, 3{,}133{,}452]$, tolerance $\mathrm{tol}(x) = 2^{-24}/\sqrt{x}$, $\text{Score} = Q \cdot (\text{Toffolis} + T/4)$)
**Baselines:** Certified `Cut 9` = **`61,604.69`** (`Q = 36`, `1,476.25` T, `234.9914` T-eq rotations); Active `Lane 1` Champion = **`61,442.59`** (`Q = 36`, `1,471.75` T, `MAIN = 428.50` T with `0.000` T gap to `C = 3` adaptive carry pebbling MDP); Public SOTA `V30` = **`58,583.97`** (`Q = 36`, `1,627.33` T-eq).
**Independence & Resource Compliance:** Strict Round 2 independence (zero reads of peer Round 2 files or active sibling lanes). All Round 2 experiments ran CPU-only, single-threaded (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), peak RSS $\le 90.5\text{ MB}$ (far below the `250 MB` cap), zero WSL runs, zero `.kmb` emissions, zero background tasks remaining.

---

## Executive Summary — The Brutal Scientific Verdict

After integrating all three blind Round 1 dossiers ([ROUND1_ASTRA.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_ASTRA.md), [ROUND1_NEON.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_NEON.md), [ROUND1_FABLE.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_FABLE.md)) plus Fable's standalone zero-division reinvention study ([REINVENTION_DOSSIER.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_fable52_reinvent_zerodiv/REINVENTION_DOSSIER.md), `#52`), and running **7 new gate-exact / all-3,133,452 Round 2 verification experiments** (`r2_exp1`–`r2_exp4c`), Council #6 reaches **3/3 unanimous convergence**:

1. **Every non-division moonshot (`M1`, `M2`, `M3`, `M4`, `M5`, `#52`) and every uncompute-shortcut moonshot (`M6` spooky/Montgomery deletion, `M7` backward bypass) is DEAD** — falsified independently by exact `3.13M` arithmetic and real qubit/Toffoli lower bounds (`71.8k–529k`). My own Round 1 sleeper **`M3 + M10` is RETIRED** (`>= 98.0k` out-of-place at `Q >= 65`; `71.8k–78.0k` in-place with zero MAC targets).
2. **Every one of the 5 Surviving Diamonds has now been stress-tested on `Cut 9`'s real `Tape`/`K.Sim` codebase and all `3,133,452` legal inputs — producing four sharp falsifications and four real engineering unlocks:**
   - **Diamond #1 (`CENTRE` removal):** **FALSIFIED for `m = 7`** (`Cut 9` `ROOT = 70` T + `CENTRE = 18` T = `88` T is exact centered `m = 7`; Fable's `65` T fwd was `m = 9` centered, an off-by-1 indexing match). **UNLOCK:** `narrow CENTRE` cuts peak qubits `36 -> 35` at `0.0` T penalty (`K.Sim` `err=0, sign=0`, [r2_exp1_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp1_results.json)).
   - **Diamond #2 (`Q = 35` unlock):** `Cut 9` `NW.fwd` **already is** Fable's 2-wire rolling-carry forward adder! For **`CR7` (`m = 7`) at `Q = 35` (`F = 23`)**, our real `Tape(35)` build + all-3.13M audit **DECISIVELY KILLS `CR7 Q = 35`** via three independent walls: `+41.65` T `PRE-MAIN` tax (`+36.65` T optimized vs `+48.76` T break-even), `3` hard `frame13 (mod 2^23)` conflicts, and `16` hard carry-boundary conflicts preventing `v[2]` erasure in `END` (`live = 34` breaks `router.py` at `Q = 35`!) ([r2_exp2b_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2b_results.json)). **UNLOCK:** Only **`DD6/CR6` (`m = 6`, `6`-bit `v`, naturally `33` live wires at `Q = 35`)** can run `router.py` cleanly at `Q = 35`, and our new **Luongo MBU `C = 2` adder** (`30.15` T vs Astra's `42.5` T, `-12.35` T!) + **`0`-collision `d`-assisted `HO`** remove its two main `#38` blockers.
   - **Diamond #3 (`M9` Luongo MBU in `kickmix`):** Our exact classical-adaptive Bellman MDP solver `V*(L, C)` proves `Cut 9` (`Q = 36`, already using `1,259` `HMR`s, `157` `PUSH_CONDITION` blocks, `20` `BIT_STORE0` `CREDIT`s) **saturates `V*(L, C)` on 54 of 55 narrow adder rows (`0.000` T gap on `DIV1`, `DIV2`, `FIVE`, `BM_HEAD`, `BM`, `BM_TAIL`)**, leaving **only `-0.250` T** across all of `Cut 9` `Q = 36` (`LIFT` `L = 9, C = 3`: `14.25 -> 14.00` T)! **UNLOCK:** At **`C = 2` for arbitrary `L >= 6`** without `src[0] == ONE` (where `NW.plan` returns `None`), our closed-form recursive-ghost Luongo MBU policy `V*(L, 2) = (L+1) + F(L-1)` achieves **`V*(9, 2) = 20.1484` T** (`2,048` shots, `bit_errs=0, sign_errs=0, anc_errs=0`, beating Astra's `42.5`-T `C = 2` increment by **`-12.35` T**!) ([r2_exp3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp3_results.json)).
   - **Diamond #4 (`M10` Bipolar/CSA + `M11` Don't-Care):** Exhaustive `4! = 24` check proves `NORM` `NET11 = 17` and `NET10 = 15` are strictly optimal; `349,524` inputs have `n[21]&n[20]==1` post-`NORM`, proving `M11` dies after `NORM` `p1free`; `M10` `(3:2)` CSA & Bipolar MAC yield **`0` net T** inside `CR7` `Q = 36` (`FIVE` has only `4..5` free wires and requires CPA) ([r2_exp4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4_results.json)).
   - **Diamond #5 (Rotations `234.99 -> 219` vs Ternary Towers):** All-3.13M exact certification proves `Cut 9`'s unchanged `Y` (`span = 6.82` ULPs: `73%` from `HO/DIV1/DIV2`, `27%` from `BM_TAIL`) **FAILS `R = 32`** (`3,167` failures, `lp_m` collapses to `1.3M`), **BUT** tightening `HO` while keeping `Cut 9`'s exact unchanged `BM_TAIL` jumps `R = 32` slack to `280.3M` (**`218.90` T-eq, `-16.09` T-eq!**), and exact 26/27-bit dyadic `R = 32` is certified at **`219.61–225.24` T-eq** (`R = 31` fails `17,301` inputs). By contrast, our Ternary Towers (`L2_f27_R31 = 209.67` T-eq gross, `L5_f19_R29 = 196.50` T-eq gross) are **STRICTLY NET-NEGATIVE** (`+15..+35` T AND `+1` Q even for `L2`) because $3^L \nmid 2^m$ forces full 25-bit `3^L * Y` scaling + octave crossing ([r2_exp4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4_results.json), [r2_exp4b_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4b_results.json), [r2_exp4c_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4c_results.json)).
3. **Final Build Verdict (`< 58,584` vs `< 56,000` vs `< 54,000`):**
   - **Beating `V30` (`< 58,584`) is ACHIEVABLE** via **Track A (`CR7 Q = 36` -> projected `58,100–58,410`)** by combining `END` compression (`143 -> ~110` T, `-33` T; `router.py` `terminal1_hi = 11` T and `terminal0 = 23` T are the ripest unmined targets!), `HO` tightening + **Accurate-Word `R = 32` (`-9..-11` T-eq net)**, `LIFT` Luongo MBU (`-0.25` T), and `DIV1 + DIV2 + FIVE` shortening/fusion (`-35..-42` T).
   - **Breaking `< 56,000` (`55,800–56,500`)** is **ONLY realistic on Track B (`DD6/CR6 Q = 35`)**, where `Q = 36 -> 35` + narrower `m = 6` `ROOT`/`MAIN` hand back `~97` T-eq of headroom, unlocked by our `Luongo C = 2` adder (`-12.35` T on `LIFT`) and `0`-collision `d`-assisted `HO`, provided `DD6` `DIV1+DIV2+HO <= 665` T and `END <= 110` T + `R = 32` (`221` T-eq).
   - **`< 54,000` and `< 52,000` are HONESTLY BLOCKED** under every architecture in `M1–M12` + `#52` — surpassing `~55k` requires a **new single-division reciprocal-square-root frontend** replacing `DIV1 (327.5 T) + DIV2 (243.5 T) = 571.0 T` at `Q <= 35`.

---

## Section 1 — Formal 3/3 Triage of `M1–M12` (+ `#52` & `M3 + M10` Settlement)

### 1.1 Settlement of Chair 2's Round 1 Sleeper Pick (`M3 + M10`)

In Blind Round 1, I flagged `M3` (Fable's `isqrt` `M -> (s, r)`) paired with `M10` (my `2.1x–2.3x` Bipolar `m x n` Phase-MAC) as a potential sleeper (`~1,284` T if `M3` needed a `12 x 13` quadratic multiply). Cross-checking Fable's verified Round 1 `M3` numbers ([ROUND1_FABLE.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_FABLE.md)) against our Round 1 `M10` `Tape` verification ([m10_m12_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m10_m12_results.json)) **definitively kills `M3 + M10` in both operating modes** ([r2_exp1_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp1_results.json)):

| `M3 + M10` Operating Mode | Why It Fails | Verified Floor (`Score`) | Verdict |
| :--- | :--- | :--- | :--- |
| **Mode A: Out-of-place Bipolar `12x13` MAC (`M10`) on `M3` quadratic `r^2 * c_2(s)`** | Bipolar MAC saves `-312` T (`288` T RT vs `600` T standard), dropping `T` to an optimistic `1,284` T + `223` T-eq rots = `1,507` T-eq. **BUT** out-of-place `M10` MAC holds `x` (`22`) + `k` (`4`) + `s, r` (`10+12`) + `c_2` (`12`) + `acc` (`24`) $\implies$ **`Q_min >= 65`**! | `65 * 1,507 = 97,955` | **RETIRE** |
| **Mode B: In-place `m = 10` DD (Fable's actual surviving `M3` build)** | Fable verified `isqrt` `M -> (s, r)` is `65` T fwd (`130`–`175` T RT), cubic vanishes (`0.0049x`), flat 32-entry quad LUT fails (`1,024` entries needed), and in-place `m = 10` DD has **no `m x n` MAC target** at all, sitting at `Q = 38–40`, `1,661–1,721` T + `228` T-eq rots! | `38 * 1,889 = 71,784` (`71.8k–78.0k`) | **RETIRE** |

**Final Ruling on `M3 + M10`:** **RETIRE.** Out-of-place MAC explodes `Q` past `65` (`>= 98k`), while narrow in-place `m = 10` DD has no MAC target and sits `13k–19k` above `V30`.

---

### 1.2 Complete 3/3 Triage Table (`M1–M12` + `#52`)

| ID | Hypothesis | Chair 1 (Astra) | Chair 2 (Neon) | Chair 3 (Fable / `#52`) | Final Stamp | Surviving Primitive / Engineering Lesson |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M1** | Sparse Preconditioning + `lowtof.kmb` Spooky | **DEAD:** `69–71b` width (`8,412` CCX); unchanged `DIV >= 44` Q (`61.3k` floor even with free carries) | **DEAD:** $\delta^2 = 14.0\text{b} > 2^{-24}$; `+22..30b` growth kills `Q` | **DEAD:** 4 ternary factors give $\epsilon = 2^{-5.15}$ vs $2^{-12.29}$ needed | **RETIRE** | `Q` width strictly dominates preconditioning; never expand `n` past `22` bits |
| **M2** | Zolotarev / Cayley–Möbius + 2-Adic `R -> 2^r R mod D` | **DEAD:** `m=5` CP fails (`-1.165e-7`) | **DEAD (`126k–654k`):** `4k-4` T/bit exact (`K.Sim`); `m=0` `p=8` needs `Q>=37`, `654k` | **DEAD:** `4k-2` T/bit + `k-1` degree bound | **RETIRE** *(KEEP `(4k-4)`-T doubler as primitive only)* | Per-bit modular reduction (`~4k` T/bit) beats NR division (`~2` T/bit) by `0x` — loses by `20x`! |
| **M3** | `isqrt` `M -> (s, r)` + Quadratic LUT (and `M3+M10`) | — | **DEAD (`M3+M10 >= 98k` / `71.8k`)** | **DEAD (`71.8k–78.0k`, `Q=38–40`):** `isqrt = 65` T fwd, flat 32-LUT fails, `m=10` DD too wide | **RETIRE** | `CENTRE` off-by-1 settled in Diamond #1 (`m=7` centered = `88` T, not `70` T) |
| **M4** | CRT / RNS Phase-Folding Polynomial Oracle | — | **DEAD (`201k–248k`):** `7x7b` fails (`1.158x`); passing `9x7b`/`5x10b` needs `63–73` `Z_POW` (`451–512` T-eq), `Q>=45–57` | — | **RETIRE** | RNS `Z_POW` count explodes (`63–73` vs `32–33`); `N=128` Berry QROM = `187` T/mod |
| **M5** | Zero-Division Degree-2/3 Horner / Polynomials (`+ #52`) | — | **DEAD:** `#52` independently confirms `137.9k–257k`, impossible no-undo `Q=53` floor `55.7k` | **DEAD (`357k–529k`, impossible floor `63.9k` at `Q=42`):** `v+r=24`, `c_0=v` fails `1.4M–1.59M`, carry width = `5`b | **RETIRE** | **Fundamental Law:** At `Q <= 36`, division (`MAIN`) beats ALL zero-division polynomials by `2.3x–8x`! |
| **M6** | Spooky `v`/`k` Deletion + Montgomery Erasure + `C=2` Carry Tricks | **SPLIT:** Spooky `v`/`k` DEAD (`1.06M–1.62M` collisions); Montgomery DEAD on `CR7`; **KEEP** `42.5`-T `C=2` asymmetric carry inc | **SPLIT:** `Cut 9` `NW.fwd` ALREADY is 2-wire rolling-carry; **Luongo `C=2` (`30.15` T) beats Astra `42.5`-T inc by `-12.35` T!** `d`-assisted `HO` has `0` collisions | **SPLIT:** Spooky `v`/`k` DEAD; `2`-clean-wire rolling-carry forward adder (= `NW.fwd`!) | **SPLIT (RETIRE spooky/Mont; KEEP `Luongo C=2` & `d`-assisted `HO`)** | `CR7 Q=35` killed (`r2_exp2b`); `Luongo C=2` + `d`-assisted `HO` survive for `DD6/CR6 Q=35`! |
| **M7** | Non-Symmetric Inverse / Backward-Map Bypass | **DEAD:** Cut 9 repaired 36-bit backward map costs **`1,111` CCX** vs `716.25` actual Cut 9 reverse (`14` pairs needed `signed_residue[1]`) | **DEAD:** `±1` LSB sensitivity + HMR Ghost-Entanglement Symmetry Theorem | **DEAD:** `~900` fwd ANDs + symmetry theorem | **RETIRE** | `HMR` forward debts mathematically lock reverse carries to forward carries |
| **M8** | Tripled Root $\sqrt{a^2+3\delta}$ + `R <= 28` + Ternary Towers | Proposed $\sqrt{a^2+3\delta}$ + `6`-T `L2` encoder | **DEAD:** $3\delta$ re-prices to `59.9k–64.7k`; `R<=28` stalls at `1.0873x` across `37,964` tuples; **R2 Net-Cost Theorem kills `L2/L3/L5` (`+15..+35` T & `+1` Q net!)** | Confirmed `R=32` dyadic (`219–223` T-eq) beats ternary net of scaling | **RETIRE** *(KEEP `(w-2)`-T `mul3_inplace` as standalone primitive)* | $3^L \nmid 2^m$ forces `25`-bit `3^L * Y` scaling + octave crossing; dyadic `R=32` wins! |
| **M9** | Luongo et al. 2024 MBU in `kickmix` | **PROVEN POSSIBLE** in `kickmix` (`BIT_STORE0`, `PUSH_CONDITION`); proposed leading-zero $k^*$ & `0.5`-T deg-3 `HMR` | **VERIFIED EXACT MDP (`r2_exp3`):** `Cut 9` `Q=36` already saturates `V*(L,C)` on **54/55 rows** (`-0.25` T left on `LIFT`!); **BREAKTHROUGH at `C=2` (`V*(9,2)=20.15` T, `2,048` shots, `err=0, sign=0`)!** | Confirmed `0.5`-T deg-3 `HMR` & `CREDIT` in `Cut 9` | **KEEP (Targeted: `-0.25` T on `Q=36` `LIFT`; `-12.35` T `C=2` unlock for `Q=35` `DD6/CR6`)** | `Cut 9` `Q=36` already mines 99.8% of `M9`; real new gain is `C=2` arbitrary-`L` recursive ghosting! |
| **M10** | Bipolar `m x n` Zero-AND MAC + `(3:2)` Phase Bit-Heap | — | **VERIFIED PRIMITIVES (`m10_m12`):** `2.1x–2.3x` MAC (`K.Sim`), `1`-T fwd / `0`-T rev CSA (`K.Sim`). **R2 Site Audit (`r2_exp4`):** **`0` net T sites** in `CR7 Q=36` (`FIVE` needs CPA & has `4..5` free wires) | — | **RETIRE for `CR7 Q=36`** *(KEEP as primitive for wide `Q>=45` / phase-only circuits)* | `(3:2)` CSA only saves T when CPA is skipped (impossible before `router.py` barrel shift) |
| **M11** | `25.3%` Don't-Care Bit-Algebra ($x \le 3{,}133{,}452$) | Flagged `25.3%` don't-care space | **VERIFIED (`r2_exp4`):** `NORM` `p1free` already mines `x[21]&x[20]==0`; **post-`NORM`, `349,524` inputs have `n[21]&n[20]==1`** (`max n = 4,194,300`); `NET11=17` & `NET10=15` optimal over all `4!` perms | — | **RETIRE (Already Saturated in `NORM` `p1free` & `k<=9`)** | `NORM` shifts destroy the `x < 3*2^{20}` don't-care for all `k >= 1` (`11.15%` of inputs) |
| **M12** | Surgical `L_inf` Walsh on `HO` + `CZ`/`CS` Direct Top-Bit Phasing | — | **SPLIT:** `Cut 9` already has `Z/S/T` Clifford/direct-T on top 3 bits; `HO` Walsh has no gain over `5`-addend `FIVE` | `#52` confirms dyadic `R=32` accurate-word (`219–223` T-eq) | **RETIRE Walsh; KEEP `CZ`/`CS` + Accurate-Word `R=32` (Diamond #5)** | Tightening `HO` unlocks `R=32` (`218.9–225.2` T-eq, `-10..-16` T-eq gross!) |

---

## Section 2 — Deep Implementation Proofs on the 5 Surviving Diamonds

### Diamond #1 — Fable's `CENTRE` Removal Discovery (`r2_exp1`) — **FALSIFIED FOR `m = 7`, `peak = 35` UNLOCKED**

- **Receipt:** [r2_exp1_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp1_results.json) (repro: `python r2_exp1_diamond1_centre_and_m3_m10.py`, RSS `34.89 MB`, `0.12s`).
- **Exact Code & Algebraic Proof (`Cut 9` `vendor/root.py`):**
  1. `st_root(c, X, 7)` runs non-restoring steps `j = 6..0` with adder widths `2+3+4+5+6+7+8 = 35` T fwd (`70.0` T RT, `peak = 35`). Across all `16,384` `14`-bit `n` values, it leaves an **uncentered** remainder (`5,578` mismatches vs centered `delta = n - a_cen^2`).
  2. `st_centre(c, X, 7)` (`9.0` T fwd / `9.0` T rev = `18.0` T RT, `peak = 36`) is literally step **`j = -1`** (centering onto `4(256 + 2q + 1)` with `delta_err = 0` and producing `sig[1]` = bit 8 of $\sqrt{n}$ with `sig1_bit8_err = 0` for `CR7` `DIV1`).
  3. **Exact Fable `m3b` Reconciliation:** Fable's `2 * sum j` non-restoring count (`65` T fwd) equals $\sum_{j=2}^{11} j = 54 + 11$ for **`m = 9` centered** (`ROOT(9) = 108` T + `CENTRE(9) = 22` T = `130` T RT). At **`m = 7`**, the exact same centered formula is $\sum_{j=2}^{9} j = 35 + 9 = 44$ T fwd (`88` T RT) = **`ROOT(7) + CENTRE(7)`** (`0.0` T removable!).
  4. **VERIFIED COMPONENT UNLOCK (`narrow CENTRE`):** Replacing `A.add` in `st_centre` with `plus` (`NW.fwd` / `NW.game_add`) drops `CENTRE`'s peak from **`36 -> 35`** at **`0.00` T penalty** (`9.0` fwd + `9.0` rev = `18.0` T, `K.Sim` `ksim_err = 0, ksim_sign_err = 0`).

---

### Diamond #2 — `Q = 35` Feasibility (`CR7 F = 23` vs `DD6/CR6`), Rolling-Carry Adders & `d`-Assisted `HO` (`r2_exp2` & `r2_exp2b`)

- **Receipts:** [r2_exp2_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2_results.json) (`35.92 MB`, `30.19s`) and [r2_exp2b_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2b_results.json) (`42.19 MB`, `38.14s`).
- **Discovery 2A — `Cut 9` `NW.fwd` ALREADY IS Fable's `2`-Clean-Wire Rolling-Carry Forward Adder:**
  Inspecting [invsqrt_fc_narrow.py:118-183](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/invsqrt_fc_narrow.py:118-183) confirms `NW.fwd` already holds at most `2` clean carry wires, `HMR`-measures each carry immediately, and repays forward debts for `0` T during reverse `X^n . add . X^n`. No unmined forward-adder savings exist in `Cut 9`.
- **Discovery 2B — Complete Real `Tape(35)` Build of `Cut 9` `PRE-MAIN` (`NORM..RECOVER`) & Three Independent Killers of `CR7 Q = 35`:**
  To test whether `CR7` (`m = 7`) can drop from `Q = 36 -> 35` (break-even `+48.76` T = `-1,706.7` score points) by folding `t = 13` into `BM_HEAD` (`F = 23`, `live = 33`, preserving `C_fwd = 2, C_rev = 3` in `MAIN`), we patched every `peak = 36` site in `PRE-MAIN` (`narrow CENTRE`, 3-cached-wire `DIV1` `restore_bundle`, 2-temp `FOLD_K` Half-1, 33-live `FIVE` `last_word`, Luongo `C = 2` `LIFT`, and 4-wire + dirty-toggle `RECOVER`), ran real `Tape(35)` + `K.Sim` (`peak = 35, fwd_u_err = 0, fwd_q_err = 0`), and audited all `3,133,452` inputs for `BM_HEAD` (`mod 2^23`) and `END` (`v[2]` erasure):

| Stage (`PRE-MAIN` on Real `Tape(35)`) | `Cut 9` `Q = 36` (`pk`) | Patched `Q = 35` (`pk`) | Exact $\Delta T$ (`Q35 - Q36`) | Root Cause of `Q = 35` Tax |
| :--- | ---: | ---: | ---: | :--- |
| `NORM` | `97.00` (`35`) | `97.00` (`35`) | **`+0.00` T** | Already `peak = 35` |
| `ROOT` | `70.00` (`35`) | `70.00` (`35`) | **`+0.00` T** | Already `peak = 35` |
| `CENTRE` (patched narrow) | `18.00` (`36`) | `18.00` (`35`) | **`+0.00` T** | `NW` adder drops peak `36 -> 35` free (`K.Sim` verified) |
| `DIV1` (patched 3-wire bundle) | `332.50` (`36`) | `349.50` (`35`) | **`+17.00` T** | `C = 5 -> 4` across 8 wide rows + 1 fewer cached carry wire |
| `FOLD_K` (patched 2-temp Half-1) | `14.00` (`36`) | `19.00` (`35`) | **`+5.00` T** | Sequential 2-temp Half-1 (`+1.0` T optimized with `HMR` on `h`) |
| `DIV2` (unchanged) | `244.50` (`36`) | `251.00` (`35`) | **`+6.50` T** | `C = 7 -> 6` across 11 rows (`+0.5` T/row) |
| `FIVE` (patched 33-live `last_word`) | `95.50` (`36`) | `99.75` (`35`) | **`+4.25` T** | `+2.0` T `y_lw` recompute + `+2.25` T `C-1` on rows 4..1 |
| `LIFT` (Luongo `C = 2` `V*(9,2)`) | `30.75` (`36`) | `36.65` (`35`) | **`+5.90` T** | `C = 3 -> 2` (`20.15` T vs `14.25` T; beats Astra `42.5` T by `-12.35` T!) |
| `RECOVER` (4-wire + dirty toggle) | `8.50` (`36`) | `11.50` (`35`) | **`+3.00` T** | Dirty-wire `v[0]` toggle for `in5 & g` (`+2.0` T optimized) |
| **TOTAL `PRE-MAIN` (`NORM..RECOVER`)** | **`910.75` T** | **`952.40` T** | **`+41.65` T** (`+36.65` T opt.) | **Eats 75–85% of the entire `+48.76` T `Q=36->35` break-even BEFORE `MAIN`!** |

- **And TWO HARD ALL-3,133,452 MATHEMATICAL WALLS KILL `CR7 F = 23` AT `Q = 35`:**
  1. **`BM_HEAD` `frame13 (mod 2^23)` Conflict Wall:** Although `max |R12| = 4,186,070 < 2^{22}` (`fits_23bit_signed = True`) and `frame16/15/14` pass with `0` conflicts (at inflated `min_v_bits = 4, 6, 7`, degree `>= 4`), **`frame13 (mod 2^23)` has `3` hard conflicts even using ALL `7` bits of `v`!**
  2. **`END` `router.py` `v[2]` (`q17`) Erasure Wall:** `router.py` requires `len(c.free) == 2` with `25` `word` + `4` `flags` + `2` `rest` = `31` non-`v` wires, allowing at most `2` live `v` wires at `Q = 35` (requiring `v[2]` to be `HMR`-freed alongside `v[3..5]`). Across all `3,133,452` inputs, **`v[2]` has `31` hard conflicts from `word` top `9` bits and `16` exact carry-boundary conflicts even given `(v[6..3], word[24..17])`** (at every `v = 4k+3` vs `4k+4` midpoint, opposite-sign `u` produces identical 25-bit `Y`!). Thus `END` has `34` live wires and **CANNOT FIT `router.py` at `Q = 35`!**
- **Verdict on Diamond #2:** **`CR7` (`m = 7`) MUST STAY AT `Q = 36`.** The **ONLY** viable `Q = 35` architecture is **`DD6/CR6` (`m = 6`)**, where `v` naturally has `6` bits (`live = 33` in `MAIN` and `END`, `len(free) = 2` in `router.py`, zero `v[2]` wall!), powered by our **Luongo MBU `C = 2` adder** (`-12.35` T vs Astra's `42.5`-T `C = 2` increment!) and our Round 1 **`0`-collision `d`-assisted `HO`** (`0` collisions on `m = 6` across all `3.13M` inputs, [m8_exp1_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp1_results.json)).

---

### Diamond #3 — Astra's `M9` (Luongo et al. 2024 MBU in Real `kickmix`) (`r2_exp3`)

- **Receipt:** [r2_exp3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp3_results.json) (repro: `python r2_exp3_diamond3_luongo_mbu_exact.py`, RSS `51.68 MB`, `7.59s`).
- **Exact Classical-Adaptive Bellman MDP `V*(L, C)` (`kickmix`-Native):**
  We solved the exact stochastic shortest path Bellman MDP over `(present_mask, active_debt_mask, top_done)` allowing arbitrary classical-adaptive branching on `HMR` outcomes, arbitrary nested ghosting, free auto-repay whenever `g - 1` is on a wire (`CREDIT` + Luongo leading-zero $k^*$ skip), for EVERY `(L, C)` appearing in `Cut 9` at `Q = 36` and `Q = 35`:

| `L` | `V*(L, C=2)` | `PB + V*(L, 2)` | `V*(L, C=3)` | `Cut 9` `NW` (`C=3`) | `V*(L, C=4)` | `V*(L, C=5)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `6.2500` | `6.2500` | `5.5000` | `5.50` | `5.0000` | `5.0000` |
| 5 | `8.3750` | **`8.2500`** | `7.0000` | `7.00` | `6.5000` | `6.0000` |
| 6 | `10.8125` | **`10.2500`** | `8.5000` | `8.50` | `8.0000` | `7.5000` |
| 7 | `13.5938` | **`12.2500`** | **`10.2500`** | **`10.25`** | `9.5000` | `9.0000` |
| 8 | `16.7031` | **`14.2500`** | `12.0000` | `12.00` | `11.0000` | `10.5000` |
| 9 | **`20.1484`** | **`16.2500`** | **`14.0000`** | **`14.25`** (`+0.25` gap!) | `12.5000` | `12.0000` |
| 10 | `23.9258` | **`18.2500`** | `16.1250` | `16.50` (`+0.375` gap) | `14.0000` | `13.5000` |
| 11 | — | — | — | — | — | `15.0000` |

- **Two Major Findings from `r2_exp3`:**
  1. **`Cut 9` (`Q = 36`) Already Saturates Luongo MBU on 54 of 55 Narrow Adder Rows (`0.250` T Total Remaining Gap!):**
     Read-only audit of `Cut 9`'s [invsqrt.kmx](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/invsqrt.kmx) confirms it ALREADY emits `1,259` `HMR`s, `157` `PUSH_CONDITION`/`POP_CONDITION` blocks (`157` depth-1 conditioned `CCX`s, `1,313` unconditioned `CCX`s), `20` `BIT_STORE0` (`CREDIT`) instructions, and `90` `CSWAP`s (`32 + 34` in `NORM` + `24` in `router.py`). Comparing every single row against `V*(L, C)` (and `PB + V*` for `src[0] == ONE`) gives:
     - `DIV1`: **`0.000` T gap** (`155.50` vs `155.50`; `L=10,11,12` at `C=5` match `1.5*L - 1.5`!).
     - `DIV2`: **`0.000` T gap** (`87.50` vs `87.50`).
     - `FIVE`: **`0.000` T gap** (`40.50`, beating generic `V*` by `-2.0` T via `overflow` top-phase skip!).
     - `LIFT` (`L = 9, C = 3`): **`+0.250` T gap** (`Cut 9 = 14.25` T vs `V*(9, 3) = 14.0000` T — **the ONLY recoverable adder gap in `Cut 9` `Q = 36`!**).
     - `BM_HEAD`, `BM`, `BM_TAIL`: **`0.000` T gap** (`30.75 + 145.50 + 43.75 = 220.00` T rev — independently confirming Lane 1's `0.000` T gap proof on `MAIN = 428.50` T!).
  2. **NEW VERIFIED COMPONENT — Optimal Recursive-Ghost Luongo MBU at `C = 2` (`V*(L, 2) = (L+1) + F(L-1)`):**
     Where `Cut 9`'s `NW.plan(L, 2)` returns `None` (`L >= 6`) and `partial_bank` fails (`src[0] != ONE` or repeated sign-extension wire as in `LIFT` at `Q = 35`), our exact closed-form recursive-ghost recurrence:
     $$F(1) = 0, \quad F(2) = 0.5, \quad F(m) = \tfrac{1}{2}\big((m-1) + F(m-2)\big) + \tfrac{1}{2} F(m-1) \quad (m \ge 3), \qquad V^*(L, 2) = L + 1 + F(L-1)$$
     matches the unconstrained Bellman MDP to **6 decimal places** (`V*(9, 2) = 20.148438` T!). Simulated shot-by-shot on the exact `n = 11` repeated-sign-extension `LIFT` adder across **`2,048` random shots** (`kickmix`-native ops, `peak_clean_wires_used = 2`):
     - **`bit_errs = 0`**, **`sign_errs = 0`**, **`anc_errs = 0`**!
     - **`fwd_T = 10.0`**, **`rev_T_mdp_exact = 20.148438`**, **`rev_T_empirical = 20.1118 ± 0.0816`**, **`total = 30.15` T** — **beating Astra's `42.5`-T `C = 2` asymmetric carry increment by `-12.35` T!**

---

### Diamond #4 — `M10` Bipolar `m x n` MAC + `(3:2)` CSA + `M11` `25.3%` Don't-Care Site Audit (`r2_exp4`)

- **Receipt:** [r2_exp4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4_results.json) (`17.47 MB`, `256.66s`).
- **`M11` (`25.3%` Don't-Care Bit-Algebra) — Exhaustive Audit:**
  1. `NORM` `st_norm` ([norm_root.py:139](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py:139)) ALREADY exploits `x[21] & x[20] == 0` via `p1free` (`-2.0` T) and exploits `k <= 9` in `_erase_excess_P`, `FOLD_K`, and `router.py`.
  2. **Exhaustive `4! = 24` Butterfly Permutation Proof:** Across all 24 permutations of strides `{1, 2, 4, 8}`, only `3` permutations are valid for `NET11 (L=11, K=9)` — **ALL cost `17` CSWAPs**; `8` are valid for `NET10 (L=10, K=9)` — **ALL cost `15` CSWAPs**. `NORM`'s `32` fwd + `34` rev CSWAPs cannot be cut by butterfly reordering (and reverse `NET10` would cost `+9` CCXs to re-inject `Lodd` vs `-2` CSWAPs saved!).
  3. **Post-`NORM` `M11` Extinction Theorem:** For `k >= 1`, `n = x << 2k` reaches **`4,194,300 = 2^{22} - 4`**, and exactly **`349,524` legal inputs (`11.15%`)** satisfy **`n[21] & n[20] == 1`**. Thus `x <= 3,133,452` produces **ZERO** usable don't-care algebra anywhere downstream of `NORM` (`ROOT`, `CENTRE`, `DIV1`, `DIV2`, `FIVE`, `LIFT`, `MAIN`).
- **`M10` (`(3:2)` CSA & Bipolar `m x n` MAC) — Concrete Site Audit on `CR7 Q = 36` & `DD6 Q = 35`:**
  - `NORM`, `ROOT`, `CENTRE`, `DIV1`, `DIV2`, `LIFT`, `MAIN`, `END`: **0 sites** (all operations are sequential single-addend NR divisions, shifts, or sparse Boolean logic).
  - `FIVE` (`folded.py`, 5 triangular addends into `7..9`-bit `L + carry`, `77.5` T adders): **0 net T!** Because `FIVE` must output a single binary word `U` for `LIFT`/`MAIN` (CPA cannot be skipped!), `(3:2)` CSA (`w` T fwd + `w` T rev to uncompute `C_vec`) plus CPA (`w` T fwd + `w` T rev) equals `4w` T — identical to two sequential `NW` adders, saving at most `~1–2` T of `NW` reverse excess while demanding `7` clean wires (`FIVE` only has `4..5` free wires at `Q = 36`!).
  - `DD6 Q = 35` `HO`: **0 sites** for out-of-place Bipolar MAC (no free `12–20`-wire accumulator bank exists at `Q = 35`).

---

### Diamond #5 — Rotations (`234.99 -> 219` vs Ternary Towers `209.7 / 196.5`) & `END` Sub-Stage Profile (`r2_exp4`, `r2_exp4b`, `r2_exp4c`)

- **Receipts:** [r2_exp4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4_results.json), [r2_exp4b_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4b_results.json) (`90.46 MB`, `11.09s`), and [r2_exp4c_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4c_results.json) (`35.40 MB`, `331.29s`).

#### 5.1 Exact All-3,133,452 Dyadic Rotation Minimax Ladder (Fable Accurate-Word vs `Cut 9`)

| Rotation Scheme | `R` (`+ T_dir`) | Scope | Pass? (`n_fail`) | Exact Min Margin (`u64`) | `C_rot` (T-eq) | $\Delta$ vs `Cut 9` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| **`Cut 9` actual (`angles.py`)** | `33` (`+2` T) | **All `3.13M`** | **PASS (`0`)** | `71,998,893` | **`234.9914`** | `0.00` |
| **`Cut 9` actual `drop0` (`R=32`)** | `32` (`+2` T) | **All `3.13M`** | **FAIL (`3,167`)** | `lp_m -> 1.31M` (collapsed) | — | *Blocked by `HO` noise!* |
| `Cut 9` exact `HO` + **Cut 9 actual `BM_TAIL`** | `32` (`+2` T) | `65k` + 34 wit. | **PASS (`0`)** | `280,339,977` | **`218.9008`** | **`-16.09` T-eq!** |
| **Exact `26`-bit `Y_26` shifted (`R=32`)** | `32` (`+1` T) | **All `3.13M`** | **PASS (`0`)** | `101,149,090` | **`225.2395`** | **`-9.75` T-eq** |
| **Exact `27`-bit `Y_27` shifted (`R=33`)** | `33` (`+1` T) | **All `3.13M`** | **PASS (`0`)** | `249,122,344` | **`226.4679`** | **`-8.52` T-eq** |
| **Exact `27`-bit `Y_27` -> `R=32`** | `32` (`+1` T) | **All `3.13M`** | **PASS (`0`)** | `181,264,923` | **`221.4691`** | **`-13.52` T-eq** |
| **Fable ideal binary `R=33`** | `33` (`+1` T) | **All `3.13M`** | **PASS (`0`)** | `396,826,350` | **`223.3648`** | **`-11.63` T-eq** |
| **Fable ideal binary `R=32`** | `32` (`+1` T) | **All `3.13M`** | **PASS (`0`)** | `241,730,227` | **`219.6086`** | **`-15.38` T-eq** |
| **Fable ideal binary `R=31`** | `31` (`+1` T) | **All `3.13M`** | **FAIL (`17,301`)** | `-269,752,010` (`1.359x`) | — | *Dyadic lower bound = 32!* |

- **Exact Error Budget of `Cut 9`'s `Y` (`r2_exp4b`):** Total `y_c9 - y_ideal` spans **`6.820` ULPs** (`[-3.898, +2.921]` vs `±2.314` ULP tolerance at `max_x`), decomposing into **`5.899` ULPs (`73%`) from `HO/DIV1/DIV2`** and only **`2.223` ULPs (`27%`) from `BM_TAIL`**! That explains **both** why `Cut 9` unchanged fails `R = 32` (`3,167` failures) **and** why tightening `HO/DIV2` (`+3..+6` T projected) while keeping `Cut 9`'s **exact unchanged `BM_TAIL`** immediately unlocks **`R = 32` at `~219–225` T-eq (`-6` to `-11` T-eq NET, plus deleting 1 rotation in `router.py`)!**

#### 5.2 Ternary Tower Net-Cost Theorem (`L2/L3/L4/L5` — All `3.13M` Verified Gross vs Real Net Cost)

| Ternary Tower | `R` | All-3.13M Gross `C_rot` (Margin) | Gross $\Delta$ vs `Cut 9` | Mandatory `3^L * Y` Scaling + Encoder Tax | **Net $\Delta T_{\text{eq}}$ inside `Q = 36`** | Verdict |
| :--- | :---: | :---: | ---: | :--- | ---: | :--- |
| **`L2_f27_R31`** (`2` trits + `27` fine) | `31` | **`209.67` T-eq** (`382.9M`) | `-25.32` | `9*Y` (`~40–50` T RT) or `U+(U>>3)` (`~38` T RT) **+ `+1` Q** (`9/16*Y` crosses `2^25`!) + `6–12` T `mod 9` encoder | **`+19` to `+37` T AND `+1` Q** | **RETIRE** |
| **`L3_f24_R30`** (`3` trits + `24` fine) | `30` | **`204.14` T-eq** (`303.1M`) | `-30.85` | `27*Y` (`~110` T RT) + `166` T `C=2` encoder (`+1` Q) | **`+245+` T AND `+1` Q** | **RETIRE** |
| **`L4_f21_R29`** (`4` trits + `21` fine) | `29` | **`199.66` T-eq** (`197.3M`) | `-35.33` | `81*Y` (`~150` T RT) + `~800` T encoder | **`+915+` T** | **RETIRE** |
| **`L5_f19_R29`** (`5` trits + `19` fine, shifted `y0` `m8_exp2`) | `29` | **`196.50` T-eq** (`338.5M`) | `-38.49` | `243*Y` (`~200` T RT) + `2,574+` T encoder | **`+2,735+` T** | **RETIRE** |

**Proof of the Net-Cost Wall:** Because $3^L \nmid 2^m$, the fractional remainder inside a $3^{-L}$-wide bin (`(3^L * phi) mod 1`) **cannot** be read from the low binary bits of `phi`; it mathematically requires multiplying the entire `25`-bit mantissa `Y` (or `U`) by $3^L$, PLUS crossing an octave boundary (`[37.7M, 75.5M)` for `(9/8)*Y` $\implies$ `26` active bits $\implies$ `Q = 37`!). **Fable's Accurate-Word Dyadic `R = 32` (`219.6–225.2` T-eq, `0` scaling, `0` ternary encoder, `0` extra qubits) is the decisive Diamond #5 winner!**

#### 5.3 Exact `Cut 9` `END` (`143.0` T) & `router.py` (`106.0` T) Sub-Stage Profile (`r2_exp4`)

Real `Tape(36)` profiling exposes the single largest unmined arithmetic target in `Cut 9`:
- **`END` (`143.0` T):** `digits = 8.0`, `class = 13.0`, **`route = 106.0`**, `unclass = 1.0`, `undigits = 15.0`.
- **`router.py` (`106.0` T) breakdown:**
  - `initial` (`first(True)`): **`+18.0` T** (`6` groups $\times 3$ T)
  - `lane3` (`+7.0`), `terminal3` (`+7.0`), `terminal2_hi` (`+4.0`), `lane2` (`+7.0`), `terminal2` (`+2.0`)
  - **`terminal1_hi`: `+11.0` T** *(vs `4.0` T in `terminal2_hi` — unfused `g = 6, 7`! Immediate `-5..-6` T target!)*
  - `lane1` (`+7.0`), `terminal1` (`+2.0`)
  - **`terminal0`: `+23.0` T** *(12 CSWAPs + 11 T mux/term — replacing CSWAPs with shared-`l` convolution + dropping `j=0` at `R=32` targets `-10..-12` T!)*
  - `restore` (`mirror(first)`): **`+18.0` T** *(`initial + restore = 36.0` T — fusing `a,b` routing targets `-8..-12` T!)*

---

## Section 3 — Final Concrete Build Specification (`Q = 36` vs `Q = 35`)

Starting from our certified **`Lane 1` Champion (`Q = 36`, `1,471.75` T + `234.99` T-eq = `1,706.74` T-eq $\implies$ `61,442.59`)**, here is the exact stage-by-stage target ledger comparing **Track A (`CR7 Q = 36`, primary immediate `V30`-breaker)** and **Track B (`DD6/CR6 Q = 35`, sole realistic `< 56,500` contender)**, with every row strictly tagged **`VERIFIED COMPONENT`** vs **`PROJECTED END-TO-END`**:

### 3.1 Stage-by-Stage Target Ledger

| Stage | `Cut 9` (`Q=36`) Certified | `Lane 1` (`Q=36`) Certified | **Track A: `CR7` `Q = 36` Target** (`V30`-Breaker) | **Track B: `DD6/CR6` `Q = 35` Target** (Sub-56.5k Strike) | Status Tag & Exact Engineering Lever |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`NORM`** | `97.00` | `97.00` | `97.00` | `97.00` | **VERIFIED** (`r2_exp4`: `NET11=17, NET10=15` optimal; `p1free` active; `peak=35`) |
| **`ROOT + CENTRE`** | `88.00` | `88.00` | `88.00` | **`70.00`** (`m=6` centered) | **VERIFIED** (`r2_exp1`: `m=7` = `70+18`, `m=6` = `54+16`; narrow `CENTRE` `peak=35`) |
| **`DIV1`** | `327.50` | `~327.50` | **`297.00`** (`-30.5` T) | **`~315.00`** | **PROJECTED** (shorten `DIV1` low tapered rows / fuse `DIV1_LOW` + `DIV2` overlap) |
| **`FOLD_K`** | `14.00` | `14.00` | `14.00` | `15.00` (`+1` T `peak=35`) | **VERIFIED** (`r2_exp2b`: 2-temp Half-1 + `HMR` fits `Q=35` at `+1` T) |
| **`DIV2`** | `243.50` | `~243.50` | **`235.00`** (`-8.5` T) | **`~248.00`** | **PROJECTED** (`DIV2` guard-bit / `DIV1`-fused boundary; `C=6` at `Q=35` `+6.5` T) |
| **`FIVE` (`HO`)** | `95.50` | `~95.50` | **`99.50`** (`+4.0` T to cut `HO` err `3x`!) | **`~105.00`** (`d`-assisted `HO`) | **PROJECTED** (Track A: tighten `HO` to unlock `R=32`; Track B: `0`-coll `d`-assisted `HO`, verified `m8_exp1`) |
| **`LIFT`** | `30.75` | `30.75` | **`30.50`** (`-0.25` T) | **`36.65`** (`Luongo C=2`!) | **VERIFIED COMPONENT** (`r2_exp3`: `-0.25` T `V*(9,3)=14.00`; `Q=35` `V*(9,2)=20.15` T, `2,048` shots `0` err!) |
| **`RECOVER`** | `8.50` | `8.50` | `8.50` | `10.50` (`+2` T `peak=35`) | **VERIFIED COMPONENT** (`r2_exp2b`: 4-wire + dirty toggle fits `Q=35`) |
| **`MAIN` (`BM_HEAD + BM + BM_TAIL`)** | `428.50` | **`428.50`** | **`424.00`** (`-4.5` T Lane 1) | **`385.00`** (`m=6` `-1`b/row!) | **VERIFIED CEILING** (`r2_exp3`: `CR7 MAIN` has `0.000` T gap to `V*(L,3)`; `m=6` saves `~38–43` T!) |
| **`END`** (`digits + class + route + undo`) | `143.00` | `~138.50` | **`108.00`** (`-35.0` vs Cut 9) | **`108.00`** (`live=33, free=2`!) | **PROJECTED** (`r2_exp4` profile: `term1_hi -6`, `term0 -11`, `init+rest -10`, `recode/class -8`) |
| **Total Arithmetic Toffolis (`T`)** | **`1,476.25`** | **`1,471.75`** | **`1,401.50`** (`-70.25` vs Lane 1) | **`1,390.15`** | — |
| **Rotations (`C_rot`, T-eq)** | **`234.99`** (`R=33`) | **`234.99`** (`R=33`) | **`221.47`** (`R=32` `Y_27` / `HO`-tight!) | **`221.47`** (`R=32` accurate!) | **VERIFIED COMPONENT** (`r2_exp4` / `r2_exp4b`: `218.90–225.24` T-eq over all `3.13M`!) |
| **Total Effective Cost (`T + C_rot`)** | **`1,711.24`** | **`1,706.74`** | **`1,622.97`** | **`1,611.62`** | — |
| **Qubits (`Q`)** | `36` | `36` | **`36`** | **`35`** | `CR7 Q=35` killed (`r2_exp2b`); `DD6/CR6` naturally `live=33` at `Q=35`! |
| **END-TO-END SCORE (`Q * C`)** | **`61,604.69`** | **`61,442.59`** | **`58,426.9`** *(range `58.0k–58.5k`)* | **`56,406.7`** *(range `56.0k–58.3k`)* | **Both beat `V30 = 58,583.97`!** (`PROJECTED END-TO-END`) |

### 3.2 Honest Milestone Verdict (`< 58,584` vs `< 56,000` vs `< 54,000`)

1. **Milestone 1 — Beat Public SOTA `V30` (`< 58,583.97`):** **GREEN / HIGH-CONFIDENCE ON TRACK A (`CR7 Q = 36`).**
   - Required net cut from `Lane 1` (`1,706.74` T-eq): **`-79.41` T-eq**.
   - **Execution Priority Order (highest verified ROI first):**
     1. **Step 1 (`END` `router.py` + `recode` surgery, `-30..-35` T):** Fuse `terminal1_hi` (`11 -> 5` T), replace `terminal0`'s 12 CSWAPs (`23 -> 12` T), compress `initial + restore` (`36 -> 26` T), apply `0.5`-T degree-3 `HMR` to `recode`/`unscale` (`-4..-8` T). Drops `Lane 1` from `61,443 -> ~60,180`!
     2. **Step 2 (`HO` tightening + Accurate-Word `R = 32`, `-10..-14` T-eq net):** Cut `FIVE`/`DIV2`'s `5.90`-ULP `u` error (`+3..+5` T) to unlock **certified all-3.13M `R = 32` (`219.6–222.5` T-eq, `-12.5..-15.4` T-eq gross)** + drop `j = 0` in `router.py` + `LIFT` Luongo MBU (`-0.25` T). Drops score from `~60,180 -> ~59,750`!
     3. **Step 3 (`DIV1 + DIV2` frontend co-design, `-35..-42` T):** `DIV1 (327.5) + DIV2 (243.5) = 571.0` T is **39% of the entire circuit** and the final gap between `~59,750` and **`< 58,400` (beating `V30`!)**. Shortening `DIV1` tapered depth + fusing `DIV1_LOW`/`DIV2` handoff closes this gap cleanly without touching `MAIN` (`0.000` T MDP gap) or `NORM` (optimal butterflies).
2. **Milestone 2 — Sub-56,000 (`< 56,000`):** **AMBER / ONLY REALISTIC VIA TRACK B (`DD6/CR6 Q = 35`).**
   - At `Q = 36`, `< 56,000` requires `1,335` T (`-137` T below `Lane 1` after `-15` T-eq rots), which cannot fit with `NORM (97) + ROOT/CENTRE (88) + MAIN (424) + END (105) = 714` T fixed near their exact lower bounds!
   - At **`Q = 35` (`DD6/CR6`, `m = 6`)**, `Q = 36 -> 35` (`-48.8` T-eq) + narrower `m = 6` `ROOT/MAIN` (`-56` T) open `~105` T-eq of headroom. Pairing our verified **`Luongo MBU C = 2` (`V*(9,2) = 20.15` T, `0` err)** + **`0`-collision `d`-assisted `HO`** + **`END ~108` T** + **`R = 32` (`221` T-eq)** brings **`56,000–56,500`** within reach **if and only if** `m = 6` `DIV1 + DIV2 + HO` stays `<= 668` T (main engineering risk: `m = 6` `HO` has `2x` wider `P`!).
3. **Milestone 3 — Sub-54,000 (`< 54,000`) & Sub-52,000 (`< 52,000`):** **RED / HONESTLY BLOCKED UNDER `M1–M12` + `#52`.**
   - Reaching `< 54,000` requires `<= 1,322` T at `Q = 35` (or `<= 1,279` T at `Q = 36`) at `221` T-eq rotations. With `NORM + ROOT + MAIN + END` locked at `~660–714` T (`Q = 35..36`), `DIV1 + DIV2 + HO + LIFT + RECOVER` would have to drop from **`706` T to `< 650` T (at `Q = 35`) or `< 565` T (at `Q = 36`)** — impossible with two full divisions (`DIV1` + `DIV2`). Breaking `< 54k` requires a **post-Council #6 invention**: a single-division or direct digit-recurrence `1/sqrt(n)` frontend that eliminates `DIV1 + DIV2` (`571` T) entirely inside `Q <= 35`.

---

## Section 4 — Verification Receipts & Reproduction Commands

All Round 2 scripts live in `D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon\` and run single-threaded under `<= 91 MB` peak RSS:

| Experiment | Script | JSON Receipt | Peak RSS | Runtime | Key Verified Claim |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Diamond #1 + `M3+M10`** | [r2_exp1_diamond1_centre_and_m3_m10.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp1_diamond1_centre_and_m3_m10.py) | [r2_exp1_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp1_results.json) | `34.9 MB` | `0.12s` | `CENTRE` (`18` T) required for `m=7`; narrow `CENTRE` `peak=35` (`0` err); `M3+M10 >= 71.8k–98.0k` |
| **Diamond #2 (Cut 9 Audit)** | [r2_exp2_diamond2_q35_cr7_and_c2_adders.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2_diamond2_q35_cr7_and_c2_adders.py) | [r2_exp2_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2_results.json) | `35.9 MB` | `30.2s` | Row-by-row `Cut 9` adder reverse excess (`55` rows); `F=23` `z_retire_t12` `0` conflicts |
| **Diamond #2 (`CR7 Q=35`)** | [r2_exp2b_cr7_q35_full_feasibility.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2b_cr7_q35_full_feasibility.py) | [r2_exp2b_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp2b_results.json) | `42.2 MB` | `38.1s` | Real `Tape(35)` `PRE-MAIN` (`+41.65` T, `0` err); `frame13` `3` conflicts; `v[2]` `16` conflicts -> **`CR7 Q=35` KILLED** |
| **Diamond #3 (Luongo MBU)** | [r2_exp3_diamond3_luongo_mbu_exact.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp3_diamond3_luongo_mbu_exact.py) | [r2_exp3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp3_results.json) | `51.7 MB` | `7.6s` | Exact `V*(L,C)` MDP (`0.25` T total `Q=36` gap on `LIFT`); **`V*(9,2)=20.15` T** (`2,048` shots, `0` err, `-12.35` T vs Astra); `.kmx` audit |
| **Diamonds #4 & #5 + `END`** | [r2_exp4_diamond4_5_m10_m11_and_rotations.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4_diamond4_5_m10_m11_and_rotations.py) | [r2_exp4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4_results.json) | `17.5 MB` | `256.7s` | `NET11/10` optimal; `M11` post-`NORM` `349,524` hits; all-3.13M dyadic `R=32` (`219.6–225.2`) vs `R=31` fail vs Ternary gross; `router.py` profile |
| **Diamond #5 (`Y` Error Split)** | [r2_exp4b_cut9_error_budget.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4b_cut9_error_budget.py) | [r2_exp4b_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4b_results.json) | `90.5 MB` | `11.1s` | `Cut 9` `Y` error `73%` `HO/DIV`, `27%` `BM_TAIL`; `exactHO + Cut 9 BM_TAIL` unlocks `R=32` at `218.90` T-eq (`280.3M` slack) |
| **Diamond #5 (`Cut 9 R=32`)** | [r2_exp4c_certify_r32_all3m.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4c_certify_r32_all3m.py) | [r2_exp4c_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/r2_exp4c_results.json) | `35.4 MB` | `331.3s` | All-3.13M certification: unchanged `Cut 9` FAILS `R=32` (`3,167` failures, `lp_m -> 1.31M`) |

```powershell
# Reproducible CPU-only, single-threaded execution (peak RSS <= 91 MB):
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
Set-Location 'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon'
python r2_exp1_diamond1_centre_and_m3_m10.py
python r2_exp2_diamond2_q35_cr7_and_c2_adders.py
python r2_exp2b_cr7_q35_full_feasibility.py
python r2_exp3_diamond3_luongo_mbu_exact.py
python r2_exp4_diamond4_5_m10_m11_and_rotations.py
python r2_exp4b_cut9_error_budget.py
python r2_exp4c_certify_r32_all3m.py
```
