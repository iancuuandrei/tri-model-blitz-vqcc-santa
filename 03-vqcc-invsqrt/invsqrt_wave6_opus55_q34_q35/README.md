# invsqrt (n_p = 10), wave 6: can Q = 34 or 35 be had cheaply? (Opus 5.5)

Status 2026-12-26. **Answer: no.** The 36th wire is held by the head of the main division (MAIN), not by
starved carry scratch. Dropping it costs at least about 45–60 Toffolis, which is break-even with what one wire is
worth. Q = 34 costs more than it saves in every variant examined. The best Q = 35 circuit built here is **verified on
all 3,133,452 inputs**: Q 35, 2,700.0 Toffolis, vqk score 102,749. That is a hair below astra's Q35 (2,704.0 Tof,
102,889 official). It is not below 62,965, so it was not sent to the official verifier. Nothing was uploaded.

Everything below was measured on all 3,133,452 legal x (exact models or vqk), unless a line says otherwise.

## 1. Where the wires go (diagnosis)

The record-like family (maoxin123/Aaron Flouro's public 36-qubit design, as decoded in jakedamico's public
`docs/invsqrt/model.md` and `headroom.md`; astra's clean-room rebuild follows the same plan) holds, in the forward
main division:

| wires | what | can it go? |
|---:|---|---|
| 7 | divisor d = 257 + 2v (v0..v6), read by every row | only in the tail and END (low bits leave the window); the record measures 3 of them at END start |
| 3 | scale k: min(k,7) in 3 flags ([k≥8] is folded into DIV2's dividend LSB, recovered at END) | a second fold is precision-free but is a 24-input function to take back (jakedamico) |
| 24 | division field: 22 stored quotient digits + 2 remainder bits; 3 more top digits are implicit | see the head theorem below |
| 2 | ripple carries | proved minimal for 1-Toffoli-per-bit rows |
| **36** | | |

astra's clean Q36 (1,797.5 Tof) has the same ledger (its head uses a 25-wire register and Cuccaro chains in the
divisor wires). V155 (Q39, 1,376 Tof) is 7 + 4 + 25 + held carry + 2. astra's Q35 (2,704 Tof) pays +906.5. Of that,
**END is +455.5**: a 25-slot plain-CSWAP ring (408) and a recode on toggle covers (229). The rest is H1 +115,
BM head +114, body rows on Cuccaro chains +149.5 and the tail +52.

### 1.1 The head theorem (exact, all x)

In the non-restoring rows t = 18..0, R_t ∈ [−d·2^t, d·2^t). A head that keeps only R mod 2^W on W field wires needs
each row's control sign as a function of (v, the stored bits). `tools/head_width.py` plus a full-key check gives:

| control of row | sign of | W = 24 | W = 23 | W = 22 |
|---|---|---|---|---|
| 16, 15, 14 | R_17, R_16, R_15 | f(v, top bit) | f(v, top bit) | f(v, top bit) |
| **13** | **R_14** | top bit (R_14 fits) | **not a function**: 126 keys collide (343 x, all at d = 273) | same 126 collisions |
| 12 | R_13 | | top bit | 353 collisions (920 x, d ∈ {265, 273, 283, 293, 303}) |

So rows 16–14 can run on implicit signs (that is the record's "3 digits never on a wire"), but **row 13 needs the
full 24-bit R_14**: 7 + 3 + 24 = 34 data wires plus its carries. Q35 at m = 7 therefore needs row 13 (and its undo)
on one carry wire (a Cuccaro chain). Q34 needs that and a second such wire. Dropping digits after the head does not
lower this peak.

## 2. The three mechanisms

**A: streaming/early-emit Z_POW, then retire digit wires via HMR.** Emitting a digit's phase early does not let
its wire go, because the undo still needs the digit. A wire can only be retired if the digit can be rebuilt. On
every x, only the five top variable digits (astra y24..y20 = record y3..y7) are chain functions of
(v, next digit). Care sets: 131/135/143/159/191 patterns. Each is a reciprocal staircase in v with 1/3/7/15/31 steps
(`tools/early_digits.py`, `analysis/early_tables.json`). y19 and below are not (21+ collisions). The rotation of a
digit's weight also depends on k, so early emission needs the k-router during MAIN, where no wire is free.
**Verdict:** no gain at the peak. Its useful core, "drop a top digit once the next one exists", is used in the build
below (y21 after row 13). It helps the body rows, not the head.

**B: k-bit folding and early d-bit retirement.** k is already 3 wires with cheap recovery. The record folds
[k≥8] (48 inputs) and [k=9] (12 inputs) into data LSBs. [k≥4] (16,368 inputs) folds without precision loss, but its
recovery at END has support 24 (jakedamico `w35-map.md`). d is read in full by every exact row. Its bits leave only
in the tail (row −j drops the low j bits) and at END. There, on all x, v3 | (v2, y19..y24), v2 | (v1, y18..y24)
(191 keys), v1 | (v0, y17..y24) (383 keys). v0 has no support within y11..y24. The two residual remainder bits are
pure information. **Verdict:** nothing frees a wire at the head. At END it frees exactly what the record/astra
already retire, plus v2 for an 8-input rebuild.

**C: a direct 1/(4d) phase table, so that BM computes only the residual.** The leading phase 2^k/(4d) mod 1 needs
**all 127 Walsh rotations for every k class, and 2,047 jointly over (v, k)** to stay within tol/4
(`tools/mech_c_walsh.py`, `analysis/mech_c_walsh.txt`). That is against 33 rotations for the whole circuit today
(one rotation ≈ 7.15 Toffoli-equivalents). Computing the table's digits with a lookup instead needs about 128 Toffolis
plus 26 output wires. **Verdict:** dead as stated. Its useful form, "the top quotient digits are functions of d",
is exactly the implicit-digit trick above, and the head theorem caps it at 3 implicit digits.

## 3. What Q35 and Q34 cost, and what would be cheaper

- **Q35, m = 7:** Cuccaro row 13 (+~15 fwd+undo), drop the top stored digit (2 rebuilds of a degree-4 function with
  MC 4–6: +~12), body undo on 2 carries instead of 3 (+~35 over 13 rows), END rebuilds (+~30), H1 and front at 35
  (+~40). That is about +130 on astra's base and at least +45–60 on a record-level base (jakedamico: "remaking the
  field's top bit at least about 45 Toffolis a shot"). One wire is worth C/Q ≈ 46–52. So this is break-even at
  best.
- **Q35, m = 6:** the divisor is one wire narrower everywhere and rows cost 7 instead of 8 (about −84 over DIV2 and
  MAIN). The HO correction grows to C ≤ ~8,300 (14 bits, about 49–64 pair bits instead of 36). The opus55 m=6 lane
  measured an LP margin of 165M with 26 MAIN rows and a rotation charge of 229.2. That makes it roughly
  Toffoli-neutral, the only width move with a plausible net gain (~1–2%).
- **Q34:** needs both of the above, plus an END recode of 5 divisor bits. It loses in every variant.
- **The lever that matters for beating 62,965 clean is the base's Toffoli count**, not width. astra's clean Q36 is
  1,797.5 against the record's 1,433 (Dec 3 public best; the current Kaggle #1 is ~1,392). The gaps are END +96.5,
  MAIN head +87, HO +104 (astra vs record, `METHOD.md` and jakedamico `model.md` §5). At Q36, ≤ 1,513 Tof already
  beats 62,965; at Q35 the bar is ≤ ~1,563.

## 4. The Q35 build (verified)

`w6/build35.py` on astra's clean-room front and 35-wire HO (copied unchanged to `base_astra/`, Apache-2.0):

- **head:** astra's 35-wire head (24-wire register, implicit signs for rows 16–14, Cuccaro chains).
- **row 13:** a Cuccaro row on the full 24-wire field, since by the theorem the field cannot be narrower here.
- **digit drop:** ~y21 (reg[23]) = f(v, ~y20) on every x. It is measured away right after row 13 and rebuilt in the
  undo (`bm35.drop_digit`). Rows 12..0 then keep two clean carry wires at 35 (astra's Q35 ran them all as Cuccaro
  chains).
- **tail:** astra's 36-wire tail. **END:** ~y21 rebuilt, then astra's 35-wire endpoint (high35, scale35, rotate35),
  then re-measured into an owed bit that the undo's rebuild pays.

| circuit | Q | Toffolis | vqk all-x score | margin (units) | file |
|---|---:|---:|---:|---:|---|
| **this build, m2** (7-input ~y21 cover), salt '' / 'w6-b' | 35 | **2,700.00 / 2,700.00** | **102,749.0 / 102,748.8** | 62,523,662 | `circuits/w6_q35_m2.kmx` (sha256 18c34b2c…) |
| this build, m1 (8-input cover), salt '' / 'w6-a' | 35 | 2,713.99 / 2,714.00 | 103,238.5 / 103,239.0 | 62,523,662 | `circuits/w6_q35_m1.kmx` (sha256 6db3192b…) |
| astra Q35 (reference) | 35 | 2,704.0 | 102,888.9 (official) | 62,523,662 | astra folder |
| astra Q36 (reference) | 36 | 1,797.5 | 73,194.6 (official) | 62,523,662 | astra folder |

Stage costs (fwd / undo): NORM 52/45.5, ROOT 35/35, CENTRE 9/9, DIV1 150/185 (+21 low), DIV2 122/135.5 (+7 low),
FOLD_K 3/24, H1 85/106, H1_LIFT 70/102, **BM_HEAD 114/156, BM 119/266, BM_TAIL 37/58, END 754** (m2). The body
rows now cost 8 forward instead of 16. That gain is eaten by two ~y21 rebuilds on an ESOP cover (~70 each) and by undo
rows on 2 carries (14 instead of ~11.3). END breakdown (m1, `logs`): ~y21 rebuild 76, high35 recode 72 and its
revert 157, scale 24 + 24, 25-slot ring 408.

**Why it is not cheaper (yet), precisely.** At 35 wires every small program in the main-division undo and in END
runs with one clean temporary fewer than astra's 36-wire design gave it. END entry has exactly 2 free wires (23
field + 7 divisor + 3 flags). The rebuilt ~y21 takes one, so y22's program (w23: one clean temporary plus two
borrowed lines) has none left. astra's cheap Q36 endpoint (229.5: recode 35, scale 39, streaming ring 155.5)
therefore does not fit at 35 as is. `w6/end35.py` holds the attempted ledger: retire v2 for the ring's constant
slot; the scale decoders re-synthesise without v2 at the same cost, 10 + 4 Toffolis. The extra resources it would
need:
1. a rebuild of ~y21 = f(v6..v1, y20) that runs with **one** clean temporary. The function has degree 4 and MC in
   [4, 6]; the vendor 6-AND program needs 3 temporaries. This alone would save ~130 (two rebuilds).
2. y22 computed without a temporary at the recode peak, or directly from (v, y20).
3. a rebuild of v2 = f(v1, y18..y24) (8 inputs, 191 patterns); the ESOP cover prices at 467.

With all three the projected total is ~2,270 Tof (~88k at Q35). A fully engineered Q35 on this base would still be
about 1,930 (~75.7k), above astra's own Q36 (73.2k). That matches §3. Exact SAT (vendor min-AND encoding, CaDiCaL)
is too slow here beyond ~4 ANDs: the K = 4 search for ~y21 did not finish in 10 minutes, and the v2 searches at
K = 6..9 ran ~25 minutes without an answer. Their logs are in `analysis/`.

## 5. Recommendations

1. Do not spend more agents on Q34/Q35 on the current clean bases. The width frontier is flat: each wire costs about
   what it is worth.
2. Beating 62,965 needs a cheaper clean base at Q36. The work items are an END near 133, a MAIN head near 69 and an HO
   near 144 (record levels). The cheapest known clean improvement is outside this brief: the V155 k-fold to Q38
   (projected ~61.9k, see `invsqrt_opus55_q35_pebble_lp/README.md` §5).
3. If Q35 is pursued later, use m = 6, plus a real XAG synthesiser for the reciprocal-staircase functions (rebuilds of
   y21 and v2 under tight temporary budgets).

## Layout and reproduction

- `base_astra/`: astra's clean-room source, unchanged (Apache-2.0, their NOTICE/LICENSES kept).
  `python -B -c "import build,json; ..."` reproduces their 1,797.5 natively on Windows in ~20 s.
- `w6/bm35.py` (main division), `w6/build35.py` (driver), `w6/end35.py` (35-wire endpoint built from Q36 pieces;
  needs the programs listed in §4), `w6/early.py` (exact digit tables and covers), `w6/signs24.py`, synthesis scripts
  (`y21split.py`, `y21direct.py`, `y21synth.py`, `v2synth.py`).
- `tools/`: `head_width.py` (theorem), `early_digits.py`, `early_tables.py`, `mech_c_walsh.py`, `mcsat.py`.
- `analysis/`: `bm_word.npz` (exact MAIN word on all x, written by `tools/early_tables.py`), tables, logs.
  `logs/vqk_w6_q35_m1.txt`, `logs/vqk_w6_q35_m2.txt`.
- Build: `python -B w6/build35.py --folder out35` (win_gpu_venv Python with numpy), then
  `vqk verify invsqrt out35/invsqrt.kmx --shots-per-x 1`.
