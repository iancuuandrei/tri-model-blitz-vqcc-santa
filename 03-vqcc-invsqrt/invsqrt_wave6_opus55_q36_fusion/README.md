# invsqrt (n_p = 10), Q = 36: compressing the clean astra source (wave 6, Opus 5.5)

Working lane on top of `invsqrt_astra_q36_cleanroom_sub58k` (73,194.58 official, 1,797.5 Toffolis,
33 rotations). Everything here is generator source (Apache-2.0, astra's own code plus the changes
below); no external KMB or KMX is read anywhere. Status is updated as results are verified.

## Layout

| Path | What |
|---|---|
| `base/` | pristine extraction of astra's `invsqrt_source.zip` (rebuilds astra's KMX byte for byte on Windows) |
| `gen/` | the working generator (astra's tree plus the changes listed below) |
| `gen/head.py` | new 24-wire main-division head (rows t = 18..14) |
| `gen/xagsat.py`, `gen/xagls2.py`, `gen/quadform.py` | own XOR-AND synthesis tools (SAT encoding with block/chain/literal limits, local search, quadratic forms) |
| `gen/tune2.py` | orientation search over general complement masks (meet-in-the-middle subset sum) |
| `work/` | analysis and synthesis scripts, care sets (`*.pkl`), logs |
| `tools/qv.sh` | build + all-x vqk screen (`bash tools/qv.sh <outfolder>`) |
| `milestones/` | frozen verified builds |

## Verified results (vqk, every x once, 3,133,452 inputs)

| Build | Q | Toffolis | Margin (units) | vqk score | Change |
|---|---:|---:|---:|---:|---|
| astra baseline | 36 | 1,797.51 | 62,523,662 | 73,194.87 | — |
| m1 `milestones/m1_h1s6_72544` | 36 | 1,779.00 | 58,523,865 | **72,544.54** | H1: sixth pair string as carry-in of row 5 |

## Changes

1. **H1 row merge (verified, −18.5 Tof).** The single pair bit (6, 7) of the sixth string rides as the
   carry-in of the fifth row (built on a fresh wire), so the sixth row disappears. This needs the HO
   constant −4 instead of −5 (`H1_SHIFT`). The stock orientation search (`tune.py`) only found a
   complemented orientation with 11.8M margin for the new table; `tune2.py` searches all complement
   masks and recovers the full free-fit margin 58.5M (charge +0.44 T-eq against −18.5 Toffolis).
2. **New BM head (functionally verified at width 40, Q36 pending one synthesis).** The head keeps the
   remainder modulo 2^23 on wires 0..22 and the true sign on wire 23. Each head row is a framed narrow
   add on wires t..22 with the two free carry wires, followed by a toggle of the sign wire by
   delta_t = sign(V_{t+1}) xor sign(V_t), a function of v and bit 22 of the new residue; the reverse
   pass applies the same toggle. The head's signs are the Gray code of floor(8192/d) − 16, so the
   toggles are reciprocal-staircase functions: init16, delta16, delta15 need 4 ANDs each (SAT), the
   last one needs a two-temporary schedule (see Open).
3. **H1_C1 repair by a synthesized program (found, under revalidation).** The 28-Toffoli grouped ANF
   that rebuilds bit one of the lift in the reverse pass is replaced by a 7-AND program (cost 10 with
   four temporaries). The first program was synthesized on the shift −5 care set and failed 6 inputs
   on vqk; the shift −4 care set differs in one pattern and is being re-synthesized.

## Open / measured dead ends

See `work/` logs. Parity bit moved to P11 (record-style one-bit lift): LP infeasible. HO shift −1, −2:
LP infeasible. Signed lift fold: breaks hybrid_add (repeated source wire). k fold at the delta cut:
perturbation amplified to ~48 y-LSB for x <= 63. Residual bits after MAIN are information.

## Fusion onto the 64,330 generator (since 10:05)

The sibling lane `invsqrt_astra_64960_to_sub57k` reached a clean Q36 generator at 64,330.43 (1,549.5 Toffolis),
descended from the same astra code and already containing the five-string H1, a 97-T sign-framed head, a 12-T
recover and a four-wire END. My 73k line is dominated by it, so it is frozen at m1. The sibling's release
`source.zip` (sha 1f32317a...) is copied to `base_s64330/` (rebuilds byte-identical: KMB c66b94cb..., vqk 64,330.43
PASS in this folder) and `gen2/` is the working copy. `tools/qv2.sh <out>` builds gen2 and runs the all-x vqk screen.

| Build | Q | Toffolis | Margin | vqk score | Change |
|---|---:|---:|---:|---:|---|
| base_s64330 (sibling release) | 36 | 1,549.50 | 53,630,208 | 64,330.43 | — |
| f1 `milestones/f1_w23_64186` | 36 | 1,545.49 | 53,630,208 | **64,186.09** | head w23 program: 4 ANDs with 2 internal products (cost 4 instead of 6 at two temporaries, forward and undo) |
| f2 `milestones/f2_endw23_64150` | 36 | 1,544.49 | 53,630,208 | **64,149.95** | END recode computes w23 with the same program through `via` instead of `nested` (digits 13 -> 11 raw; the quadratic rewrite that saved 1 inside `nested` is gone: net -1) |
| f3 `milestones/f3_w24b_64078` | 36 | 1,542.50 | 53,630,208 | **64,078.47** | END: v3 measured before the w digit, which (exact one-internal-gate search, work/t1enum.py) is a 2-AND program of (v6, v5, v4, r23, z) and now has v3's wire as its clean temporary (digits 11 -> 9) |
| f4 `milestones/f4_res9_63971` | 36 | 1,539.51 | 53,630,208 | **63,970.63** | RECOVER: carry = f0 XOR x5 AND (f0 XOR f1); f0 (4 ANDs) straight into the zero target, the difference d has a 4-AND program (SAT, full 64-row table) on a measured temporary: 12 -> 9 |

Program audit (work/probe2.py: every small XOR-AND program, its care set on all x and its emitted cost; work/synth2.py:
SAT min-AND with at most T internal gates, which costs exactly k Toffolis with T clean temporaries):
frame16/15/14 (3 ANDs) and lift_neg (3) are minimal; w24 and q20 (degree 3) cannot be flat with 0 temporaries;
nested_w23 and q19 (degree 4) cannot be done with one temporary at k Toffolis (one internal gate caps the degree at 3).

### Release of the best build (f4)

`release_f4/source.zip` (SHA-256 f78d0a9eebdf5af82c4be472f2ef16e42b364df89391ec9ebba1719d8b6bc9f0, 83 files,
deterministic zip). It holds the gen2 tree plus `FUSION.md`, an updated `NOTICE`, the new checks in `verify_logic.py`
and the synthesis scripts under `synthesis/`. A fresh extraction passes `rebuild.py manifest`, `verify_logic.py`,
`build.py --folder output` and `rebuild.py`, and reproduces KMB 6e0ee3278f61..., KMX 58966cab4213... and
parent 601d91cebfa4... byte for byte.

f4 checks: vqk all-x PASS on the KMX and on the KMB after the official kickmix round trip (`check.sh out_res all`):
63,970.6266, 0 failed of 3,133,452, worst error 0.99983 of tolerance, margin 53,630,208.
qhdl_alloutcome (parent vs rewritten child): EQUIVALENT_ON_ACTIVATING_SAMPLES on all rows.
`branches.py`: all measured sign coefficients vanish and all conditioned intervals rejoin (1,285 measurements).
f4 is above the 62,965.17 trigger for official salts, so no official verifier run was made. Nothing was uploaded.

Searched without gain: frames and lift_neg are already minimal; w24/q20 are degree 3 with 0 temporaries
(4 T is the dirty-borrow floor); v4/v5 have no one-internal-gate program on any tested support; q19 has
no 3-AND two-internal program; the leftover bits of DIV1/DIV2 are quadratic forms that cannot be reduced
(min-rank descent: 7 and 10 products); the scale classifiers r1/coarse (9 flat products) have no input
support of 6 or fewer, and flat SAT on 26-30 inputs did not finish in 3.5 h. T=2 SAT for w22/q18 at k=7 found
nothing in 1.7 h.
