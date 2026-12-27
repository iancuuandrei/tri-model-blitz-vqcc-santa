# invsqrt (n_p = 10): from-scratch m = 6 delta/d generator, Q = 35 lane (Opus 5.5)

Status, 2026-12-25 (late): **no complete circuit yet, so nothing went to vqk-full or the official verifier and there is
no score.** The front half of a new clean-source generator is built and verified exactly on every one of the
3,133,452 inputs. The back half (HO, MAIN, END) is designed but not built, and the design work showed that the brief's
54–56k projection for Q = 35, m = 6 is not reachable with the techniques the theory note assumes. The measured numbers
and the reasons are below.

Everything here is own code (Apache-2.0). Mechanisms taken from public Apache-2.0 sources are credited where used, and
no code was copied. The simulator is manwithacat's `qhdl_bitsim` (exact bitset simulation of every legal x, with random
HMR outcome models), run natively on Windows. No compiled circuit is read anywhere.

## 1. What is built and verified on all 3,133,452 x

Each test runs the stage forward, checks every register against the integer model, runs the stage's undo, and checks
that x is restored, every scratch wire is 0 and the phase sign carries no residue. Random measurement outcomes are
used throughout (`tests/t_*.py`; one full run takes about 20 s).

| Stage | File | Forward Tof | Undo Tof | Notes |
|---|---|---:|---:|---|
| NORM | `gen/norm.py` | 53 | 50 | Thermometer P_j = [k ≥ j] (P_1 is linear because x < 3·2^20), pruned low-bit-first butterfly on the even and odd pair lanes (34 CSWAP, selectors are CNOT parities of P_j), flags F = binary k. Mechanism credit: zero-supported butterfly (Syed Asad Ali, Apache-2.0), pair-lane form (ThemBones / Q2026 family C). |
| ROOT | `gen/root.py` | 27 | 27 | 7-digit non-restoring root of n >> 8. Its digits equal isqrt exactly. |
| CENTRE | `gen/root.py` | 8 | 8 | One framed add: δ = R' − (256Q+64), or R' + (256Q+192) when rem < 0. δ fits in 16 bits. |
| DIV1 | `gen/div.py` | 119 | 164 | δ/d: rows t = 7..−12 on 22 wires (13 exact + 7 tail, round carries), 3 scratch wires. |
| DIV2 | `gen/div.py` | 119 | 164 | q1/d: rows t = −1..−20 on the same 22 wires. |
| **front total** | | **326** | **413** | **739 Toffolis.** NORM+ROOT+CENTRE = 173, the same as the record's 173.5. |

Row kit (`gen/rows.py`):
- Debt-forward adder: carries alternate on two scratch wires and are measured, and the top carry is written straight
  into the window top. An m = 6 division row costs 7 Toffolis.
- Undo adder: carries with wire operands at the bottom are stored on the divisor wires (Cuccaro MAJ/UMA); the others sit
  on scratch wires and are erased for free. Forward debts are repaid when each carry is recomputed. An exact m = 6
  row's undo costs **11 / 10 / 9 / 8 / 7 Toffolis with 2 / 3 / 4 / 5 / 6 scratch wires**.
- `gen/pebble.py` solves the undo-row pebbling MDP exactly (free erasure needs the carry below; measured erasure with
  conditional repair). For the 6-carry chain plus the top carry: 14 / 9.5 / 8.5 / 8 / 7. So the hybrid adder is
  optimal at 2 scratch, and at 3–4 scratch about 0.5 a row is still available.

DIV telescoping (proved on all x): with round tail carries, DIV1's single leftover remainder bit is the constant 1,
which is exactly DIV2's implicit midpoint LSB. DIV2's leftover bit is the constant 0, so it frees a wire. DIV2's final
sign is **not** a function of the other wires (the exact GF(2) system over all x is inconsistent, and the bit carries
DIV1's final sign). The HO therefore has to consume it.

## 2. Exact model (`model/`): what the arithmetic needs

All margins below are exact LP margins (HiGHS, all x, 33 rotations unless stated), in units of 2^-64 turn.
- Ideal word (Y = floor(2^36/√n)): margin 487.5M, rotation charge 222.0.
- delta/d with the chosen DIV configuration (`exp_div*.py`): exact divisions give 388M; DIV1 p_min −5 / DIV2 p_min −13
  give 237M. A 21-wire DIV1 (p_min −4) fails with round carries.
- MAIN with 26 rows (20 exact, 6 truncated tail rows): **165M, charge 229.2**. With 25 rows and 32 rotations: 39–43M
  even with an exact HO, which is too tight for an approximate HO.
- MAIN leading signs (`exp_main_top.py`): s19 and s18 are constant, and **s17..s14 are exact functions of (d, s13)**.
  This confirms F_min = 23 for m = 6.
- Folded rows in a 23-wire field (`exp_fold*.py`): each folded sign is a function of (d, top field bit, previous
  folded sign) before the row. s16 and s15 are **not** recomputable from the state after their row. So rows 16..14
  need two frame wires at once, which leaves zero carry scratch (Cuccaro rows).

## 3. Why Q = 35, m = 6 does not land at 54–56k (measured obstructions)

1. **HO size and in-place structure.** At m = 6 the correction C = 3/8·P²/2^25 + … reaches **12,162**, 6× V155's
   m = 7 value (3,056), and its quadratic coefficient is 3/8 instead of 1, so it needs 1.5× the pair bits. For P < 0,
   C decreases, and in-place N = P + C(P) is then only bijective with one extra held carry wire (c0): every
   decomposition into control/target-disjoint steps collides otherwise. V155's H1' and the neon lane's m = 6 HO both
   hold c0. The record (m = 7, C ≤ 2,041) avoids it by an unpublished trick. A V155-style m = 6 HO is estimated at
   about 300–350 Toffolis both ways, against the theory note's 267 with no extra wire.
2. **Width at MAIN.** Field 23 + c0 + d 6 + k 4 + 2 carry wires = **36**. Q = 35 additionally needs a k fold: the
   record parks [k ≥ 8] in DIV2's dividend LSB, encodes k ≥ 8 as k_low = 7, and recovers k at END. During the folded
   rows the frame wires take the carry scratch, so those rows run as Cuccaro rows (2 Toffolis per carry).
3. **Undo premium.** MAIN's undo at 2 scratch costs 11 per exact row (Cuccaro would be 13, and the optimal pure-pebbling
   MDP is 14). The theory note's "0 undo premium carry bank" is only true with 6 or more free wires.
4. **Realistic first build.** Front 739 + HO ≈ 300 + MAIN ≈ 480 + END ≈ 150–180 ≈ 1,670–1,700 Toffolis plus about 230
   in rotations, i.e. **≈ 65–68k at Q = 35–37**. Beating 62,994 at Q = 36 needs C < 1,750: an HO near 150, END near
   133 and MAIN near 410, all record-level.

## 4. Recommended next steps

- The kit (NORM, ROOT, CENTRE, DIV rows, pebbling undo) is independent of m. An **m = 7 delta/d build at Q = 36–37**
  has an HO 4× smaller (V155-proven with c0), uses the record's 3-sign top fold, and is the realistic route to < 62,994
  (37 × ~1,640 ≈ 60.7k).
- Open sub-problems in order of value: (a) an in-place HO without c0 (the record's trick); (b) a k fold with a cheap
  END recovery (search over the 255 inputs with k_low = 7); (c) the 2-frame-wire folded rows; (d) a 4-lane router for
  END (the record pays 133).

- **m = 5 / Q = 34 is worse, not better.** The HO correction reaches 48,148 (4× m = 6), F_min = 24, and the same c0
  and k accounting gives at least 35–36 wires at MAIN.
- **A possible way around c0 (untested).** For a fixed d, the reachable P values are 2^20/d² ≥ 16 apart, so
  round(P + C(P)) is injective per d. An HO that reads d's wires as extra controls only has to break ambiguities on a
  small exceptional set and could drop c0. Note also that DIV2's final sign is a function of (P, d), just an
  expensive one.

## Layout

`gen/` generator kit (`kit.py` builder, kmx emitter and BitSim bridge; `norm.py`; `root.py`; `rows.py`; `pebble.py`;
`div.py`), `model/` exact integer models and LP (`ref.py`, `chain.py`, `divmodel.py`, `exp_*.py`), `tests/` all-x
stage tests, `analysis/` cached reference and fold tables.
