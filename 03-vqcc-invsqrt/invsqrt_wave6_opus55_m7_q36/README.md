# invsqrt wave 6: clean-room m = 7 δ/d generator at Q = 36 (outcome report)

All code in this folder is my own and licensed Apache-2.0 (SPDX headers in the sources). No competitor circuit was used as
a build input. Nothing was uploaded to Kaggle. `data/official/` was not touched.

## Outcome

**No circuit beating 62,965 (or 58,597.44) was produced, so nothing was certified.** I built and verified the
NORM/ROOT/CENTRE, DIV1/DIV2 and MAIN stages on all 3,133,452 inputs. HO, END and the full assembly were not built.
The reason is measured, not guessed: the δ/d high-order correction (HO) cannot fit a Q = 36 budget.

1. **Factor 3.** δ/d needs N = 2^27 (1+v)^(-1/2), so HO adds C = 3P²/2^26 + 5P³/2^52. The binomial coefficient 3/8
   makes every pair term cost 2 addend bits. Over all 2^19 DIV2 patterns, δ/d needs about 85 addend bits for a ±4 table
   error. The continued-root form 1/(1+u) (record architecture) needs about 48 (`model/exp_hocompare.py`).
2. **Precision.** The best implementable configuration (DIV1 F1=5 and DIV2 F2=1 with mux tail carries, MAIN with mux
   tail carries) leaves margin 141.7M with an *ideal* HO. The 84-bit integer HO table (error [−4.46, +4.61]) drives the
   exact 32-rotation LP to **−50.2M**. The smallest passing table I found uses half-unit coefficients and **100 addend
   bits** (margin 65.3M), about twice the record's HO.
3. **Workspace.** Adding that many parity bits in place, with carries cleaned, needs about 12 workspace wires (Gidney
   carries or a temporary sum register). At HO time a Q = 36 layout has about 6 (21-wire DIV2 register incl. 2 slots,
   7 d, 4 k). The MAIN head at Q = 36 also needs k on 3 wires, at most 1 held carry and a single scratch wire.

The sibling claim that δ/d saves 64–75 Toffoli-equivalents is consistent with V155's stage table, but only at V155's
Q = 39 width (DIV −79.5 T, HO +52 T against the record). At Q = 36 the δ/d HO costs more than the DIV savings.

## Verified stages (qhdl BitSim, every x)

| stage | file | fwd Tof | undo Tof | test |
|---|---|---|---|---|
| NORM + ROOT8 + CENTRE (m=7) | `gen/norm.py`, `gen/root7.py` | 53 + 35 + 9 | 44 + 50 | `tests/t_root7.py`: total 191.0, x restored, clean |
| DIV1 δ/d (F1=4, rows 5..−12) | `gen/div7.py`, `gen/stage_div.py` | 116 | 139 | `tests/t_div7.py` at NQ=36, digits exact |
| DIV2 (F2=0, rows 17..0) | same | 116 | 139 | same, 5 free wires after DIV2 |
| MAIN 24-wire field, 3-sign fold | `gen/stage_main.py`, `gen/xag_emit.py` | 229 | 229 | `tests/t_main.py` at NQ=64, digits/final sign exact, restored |

The division leftover LSB with sign-linear tail rules is a linear form of wires, so it is erased for free (HMR + Z
fix-ups). The MAIN fold frames are XAGs: SAT-minimal 3/3/3/4 ANDs and BDD fallbacks of 15/24 ANDs for post4/pre5.

## Precision model (all x, exact HiGHS minimax LP, 32 rotations unless noted)

Chain model `model/chain7.py`, LP `model/lp7.py`, configurations `model/exp_cfg.py`, logs in `logs/`.

| configuration | P error | margin | charge |
|---|---|---|---|
| exact DIVs, ideal HO, exact MAIN (F3=8) | ±1.49 | 180,329,949 | 221.503 |
| exact DIVs, ideal HO, MAIN F3=0 round tails | | 134,313,469 | 223.407 |
| … MAIN linear tails (s, ¬s) / (d⊕s) | | 132,787,948 / 131,515,210 | 223.48 / 223.54 |
| … MAIN mux ("neon") tails | | 174,420,658 | 221.718 |
| … MAIN tracked (ideal, not cheap) | | 181,558,704 | 221.459 |
| … MAIN F3=1 round | | 171,579,429 | 221.824 |
| F1=5 neon / F2=1 neon / ideal HO / MAIN neon | [−2.41, 1.96] | 141,655,313 | 223.063 |
| same, 33 rotations | | 261,774,876 | 226.138 |
| same, MAIN tracked | | 154,026,840 | 222.522 |
| F1=6 neon / F2=1 neon / ideal HO / MAIN neon | [−1.94, 1.83] | 150,340,174 | 222.678 |
| F1=5 neon / F2=2 neon / ideal HO / MAIN neon | [−2.44, 1.71] | 154,508,279 | 222.501 |
| F1=4 neon / F2=1 neon / ideal HO / MAIN neon | [−3.38, 2.22] | 56,897,919 | 228.958 |
| F1=5 linear / F2=1 linear / ideal HO / MAIN neon | [−3.26, 2.79] | 68,921,008 | 227.719 |
| F1=5 round / F2=1 round / ideal HO / MAIN linear | [−3.42, 2.85] | −20,247,666 (fails) | — |
| F1=5 neon / F2=1 neon / **HO 84-bit integer table** / MAIN neon | [−2.41, 1.96] | **−50,221,263 (fails)** | — |
| same, HO 83-bit table | | −64,092,063 (fails) | — |
| same, HO fq=1 table, 60 terms, **100 bits** (err [−3.55, 3.94]) | | 65,251,683 | 228.073 |
| same, HO fq=2 table, 60 terms, 111 bits (err [−3.23, 2.94]) | | 79,315,562 | 226.811 |
| same, HO fq=2 table, 69 terms, 120 bits (err [−2.73, 2.50]) | | 99,035,735 | 225.376 |

So the smallest passing δ/d HO table I found has **100 addend bits** (`model/exp_hofq.py`, `logs/hofq.log`). The
record's continued-root HO covers its correction with about 48 bits at 143.63 T in total. At the same efficiency,
a δ/d HO costs roughly 2× (about +110–150 T), which is more than the δ/d DIV saving (−65 T for my DIVs, −79.5 T for
V155's).

Linear tail-rule beam search (`model/search_tail4.py`): F1=4 best half-range 3.763 (remainder in [−2, 1]); with F1=5
and F2=1 no linear rule keeps the final remainder in [−2, 1], so a second leftover bit would need a quadratic erase.

## What I did not do, and what it would take

- HO, END router (k = 4a + b, 3-way select per rotation), k parking, assembly, kmx/kmb export, vqk/qhdl/official
  verification. These are moot until the HO problem above is solved.
- A Q = 36 δ/d build needs, at once: an HO of more than 100 parity bits added in place with about 4 workspace wires and
  at most 1 held carry, k parked to 3 wires, and a MAIN head with 1 scratch wire. I found no construction for the first
  item. Every in-place scheme I analysed needs O(n) workspace, or holds one carry per control level (2 levels here).

## Layout

- `gen/` stage builders (kit, NORM, ROOT7, DIV7, stage_div, stage_main, xag_emit, rows, pebble)
- `model/` integer chain model, LP, tail-rule searches, HO Walsh fits, precision experiments
- `tests/` all-x stage tests
- `tools/` XAG synthesis (SAT via PySAT, BDD fallback) for the MAIN fold frames
- `analysis/` frame tables and synthesized XAGs
- `logs/` every experiment log quoted above
- `source.zip` everything above (sources, scripts, logs)
