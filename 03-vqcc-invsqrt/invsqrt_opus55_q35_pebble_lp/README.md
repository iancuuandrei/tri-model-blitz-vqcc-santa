# invsqrt (n_p = 10): Q-width pebbling + rotation-LP strike on the clean-source V155 base (Opus 5.5)

Status, 2026-12-25 22:40 local: **no candidate below 62,994 was produced, so nothing was sent to the official
verifier.** What this folder does contain: a hash-exact clean rebuild of V155 from its pinned Apache-2.0 source, exact
all-input analysis tools, and measurements that show which levers exist and what each would cost. Everything below
was run on all 3,133,452 legal x, so the counts are exact, not sampled.

## 1. Clean-source base, rebuilt hash-exact

- Source: `src_v155/isr_source` = archive `original.tgz`, SHA-256 `5d34399e…f405` (the pinned
  `dziyanavalenta/q2026-v155-isr-generator` file of acceleratorer exp-085; Apache-2.0, lineage Syed Asad Ali →
  ThemBones → Quantum 2026; licences kept in `build_v155/LICENSES/`).
- `python -B build.py build_v155` (WSL, official kickmix.so) → `build_v155/invsqrt.kmb`, SHA-256
  **`b4ba2126a1ac435af2ab4e8e8394eb79bdf9dfae1ccb2aad06e5fad177e47608`**: every `SHA256SUMS` entry matches
  (`build_v155/isr_build_log.json`). Copies: `circuits/v155.kmb`, `circuits/v155.kmx`.
- Official record for exactly these bytes (exp-085, Kaggle): 62,993.51131 and 62,993.49991, 200,540,928 shots each.
- Local exact check (`tools/check.py`, qhdl_bitsim model, 3 outcome models): all x restored, scratch clean, phase OK;
  Toffoli 1,376.370 (random outcomes; 1,324.0 on the all-zero branch), 33 rotations + 1 T, margin 38,906,787 units,
  worst ratio 0.999666 at x = 89, projected **62,993.35** (Q 39 × C 1,615.21).

## 2. Width: where 39 binds (exact value liveness, 3 outcome models)

`tools/liveness.py` + `tools/plateaus.py` on `circuits/v155.kmx`:

- Peak 39 over 3,597 ops in **297 runs**. By region: MAIN forward 128 runs, MAIN undo 103, H1/DIV2 undo 41, END 15,
  plus a handful in DIV1, DIV2 and H1. 38 or more: 7,295 ops.
- The four k flags (`tools/name_wires.py`: q23 = k0, q24 = k1, q34 = k2, q35 = k3 = [k ≥ 8]) are idle across
  287–294 of the 297 runs (idle from NORM's end to END, then from END's exit to NORM's undo). All four carry
  information (not a function of the other live wires; `tools/depend.py`).
- Free CNOT-only parks (`tools/linear_scan.py`: a wire that is a GF(2)-affine function of the wires that stay
  untouched over its idle span): they cover **28 of the 297 runs**. MAIN and its undo have none.
- Rebuildable idle values (`tools/park_scan.py --at-restore`): MAIN's late-fed dividend bits are functions of
  24–27 other wires at their feed point. Rebuilding them would cost on the order of a 24-input carry chain each.
- Generator knob `I39_CAPS` (per-stage cap; native emit `tools/gen_emit.py` reproduces the pipeline's raw emit
  exactly — same text as the WSL build, in 27 s instead of about 5 min):

  | Stage at internal cap 38 | Result |
  |---|---|
  | DIV1, DIV2 | emitted, but x not restored on some inputs (relations re-derived on 4,000 samples); +6.0 Toffolis each |
  | H1 | generator assertion: "no schedule within 1 temporaries" (the H1 table program needs 2) |
  | MAIN (second tag) | assertion "row 24 skipE needs two clean wires"; with `FC18_C1=1`: correct, but **1,598.87 Toffolis (+197)**: every row drops to the one-clean-wire adder |
  | END | assertion "endpoint lanes 3 > 2" (the router net is a 3-lane net) |

  | Stage at internal cap 40 | Toffolis | ops at live width 40 |
  |---|---:|---:|
  | base (cap 39) | 1,401.866 | 5 |
  | H1 | 1,397.869 (−4.0) | 146 (no affine park covers them) |
  | MAIN | 1,389.626 (−12.2) | 773 |
  | END | 1,397.874 (−4.0) | 87 (no affine park covers them) |
  | DIV1, DIV2 | ±0 | |

  So V155 is tight at 39. One more wire buys at most about 20 Toffolis. One wire less in MAIN costs +197 Toffolis,
  against a break-even of 41.4 per qubit.

- **The one lever that fits:** take one k flag off a wire, as the 36-qubit public line does ([k ≥ 8] folded into
  DIV2's dividend LSB). With 3 k wires, MAIN keeps its two clean carry wires at 38. I tested this on the netlist
  (`tools/fold_probe.py`). At cut 3,378, q29 is DIV2's dividend position 0, constant 1 until 4,516. Folding there with
  `CX q35 q29; CX q29 q35; X q35` clears the k3 wire at no cost. k3 is then recoverable at END from the live state
  on every input except 6 (`tools/fold_conflicts.py`): **x = 1, 2, 4, 8, 16, 32** collide with x·4^8
  (n = 2^20 or 2^21, k and k−8). `tools/fold_trace.py` shows where the information is lost: DIV2's tail measures it
  away (`HMR q30 b191`, op 5,506). Even with those 12 inputs excluded, k3 at END is a function of **28** live
  wires (`tools/fold_support.py`; 57 k3 = 1 patterns among 2.95 M): the folded bit is spread through the division,
  so rebuilding it would cost about a full undo of the division. No other constant wire with a long span exists
  between NORM and MAIN (exact scan). Making the fold work therefore means changing the generator: the folded bit
  must stay in a position the arithmetic does not mix, DIV2's tail must keep it, and END must rebuild k3 cheaply
  (the 36-qubit line pays about 5 ANDs each way for this). Not done here.

## 3. Rotations: the LP is already at the optimum

`tools/angle_lp.py` is an exact all-x cutting-plane LP (HiGHS via scipy) on the 33 fine rotations:

- V155's angles are optimal for its word: LP margin 38,906,788 against 38,906,787 in the file. Rotation charge
  238.59 Toffoli-equivalents, so C_rot < 238 is not reachable without changing the word.
- 32 rotations (dropping the 2^-36 slot) are infeasible: best margin −53,878,718 units, worst ratio 1.0867 at
  x = 3,129,065.

## 4. qhdl (manwithacat vqcc-tools) on V155

Workspace `analysis/qhdl/b4ba2126a1ac`:

- `exec`: mean 1,376.366 ± 0.004 Toffolis, 1,324 on the zero branch, 1,490 static.
- `schedule plateaus`: 279 static runs at 39.
- `schedule repairs`: 0 blocks. V155's repairs are 177 individually conditioned CCX (`CCX … if b`), not
  PUSH_CONDITION blocks right after their HMR, so the detector finds none.
- `windows`: 4,898 windows checked, **0 with a constructive saving** (92 sit above the floor only because they
  are conditional). V155 has no cheap local Toffoli rewrite.

## 5. What would beat 62,994 / 58,597 from here (my ranking)

1. The k3 fold inside the generator (section 2). Value: Q 39 → 38 = 41.4 Toffoli-equivalents, minus the fold.
   Projected 38 × (1,615.2 + 10 to 25) ≈ 61.8k–62.3k: a real clean-source improvement, but still above 58,597.
2. Cheaper division rows. V155's DIV2/DIV1/MAIN rows cost 8 Toffolis (7 v bits plus an OR at d's constant top
   bit, read from the netlist). Areeb Ali's 39-qubit `68eb8c13` uses rows of 7 and runs 36.5 Toffolis fewer in
   total (jakedamico public.md 5.7). Worth reverse-engineering. At Q 39, every Toffoli is 39 points.
3. Beating 58,597 needs Q ≤ 36 at C ≤ 1,627.7. From V155 that means 3 wires (k fold + a 24-wire MAIN field, the
   36-line's longer root) for at most +12.5 C. Every published analysis (jakedamico headroom.md, the maoxin123
   ledger) and the measurements above put that beyond a netlist transform: it takes a new generator.

## Layout

`tools/` (all Apache-2.0, numpy; they use `qhdl_bitsim` from manwithacat-tools as a library; they run in WSL or
natively on Windows with `QHDL_SCRIPTS` set), `analysis/` (liveness npz, scan logs, qhdl workspace, native generator
home and emits under `genhome/`, `genwork/`), `src_v155/` (unpacked source plus the build tree), `build_v155/`,
`circuits/`, `logs/`, `env.sh` (WSL environment, threads capped at 3).
