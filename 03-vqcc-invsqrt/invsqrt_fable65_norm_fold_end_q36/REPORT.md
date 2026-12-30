# [Fable invsqrt #65] NORM + FOLD_K + END on certified #56

**No Toffoli was saved.** The best circuit from this lane costs the same 1,469.00 expected Toffolis as #56 (analytical 61,334.69, measured vqk 61,334.48 on all 3,133,452 inputs, 0 failures). The 61,200 trigger was not reached, so nothing was packaged and no official salt was run. No Kaggle upload was made.

What the lane does deliver is measured closures of the three attacks, one new fact about the NORM shift network, and a drop-in slot for a better network if one is found.

## Results at a glance

| Attack | Target | Outcome |
|---|---|---|
| 1. NORM + FOLD_K (110 T) | 86 T or less | 110 T. FOLD_K redesign closed on tolerance and collisions. NORM hinges on a smaller shift network, which the search did not find at 11 positions. |
| 2. END (138.5 T) | 124 T or less | 138.5 T. The digit recode exists for wire count, not for k routing; no cheaper classifier exists under any tolerable parking code. |
| 3. ROOT + CENTRE + DIV1 seam | under 400 T | 415.5 T. ROOT and CENTRE rows already run at one AND per row index with zero reverse premium. |
| 4. Certification | if under 61,200 | Not triggered. |

## Attack 1a: FOLD_K cannot be made cheaper by re-parking the flags

All of this was measured with the #56 integer model on every input below 256 (the 255 inputs that share the saturated code), against the current margin of 71,998,893 units.

- **No affine separator exists.** For all 16 combinations of parking masks on the two low dividend bits, neither the k≥8 flag nor the k=9 flag is an affine function of the state, before DIV2 or at END. The public 19ac notes describe "a parity of a dozen wires"; our arithmetic has no such parity.
- **Only two low-significance marks are tolerable**, which forces #56's CODE = (0, 1, 2) plus the x=4 patch:

| Mark | k=8 inputs out of tolerance | k=9 inputs out of tolerance |
|---|---|---|
| flip dividend bit 0 | 0 | 0 |
| flip dividend bit 1 | 10 | 1 (x=4) |
| flip both | 10 | 3 |

- **A flag can ride the root remainder for free, but only one class can use it.** If a flag wire becomes the fractional remainder wire at weight 2⁻³ when that wire is first loaded (DIV1 row 6), parking and un-parking cost zero Toffolis in both directions, exactly and reversibly.
  - For k=9 it is within tolerance on all 12 inputs (worst 0.857 of tolerance).
  - For k=8 it fails on five inputs: 17, 18, 19, 30 (1.02 to 1.06) and 49 (2.12).
  - On most inputs riding changes only the last DIV1 sign, so it is the same mark as flipping dividend bit 0. Used for k=9 next to k=8's bit-0 flip, three input pairs collide: (4, 16), (10, 40), (14, 56).
- **The weights 2⁻⁴ and 2⁻⁵ are safe for both classes but cannot carry a flag.** Those two wires are measured after row 17 and rebuilt by replay, and when the flag changes no sign it survives only in the measured wire.
- **An extra live wire is not affordable.** Holding one through DIV2 costs +6.5 T (+4.5 T for rows 1 to 11 alone). The higher-order stage has no room for one at all; the build fails with "out of space".

## Attack 1b: the NORM shift network

NORM spends 66 of its 97 T on controlled swaps: 17 (even lane) + 15 (odd lane) forward and 2 × 17 on the inverse. Every switch removed from the 11-position network is worth 3 T; one removed from the 10-position network is worth 1 T.

- **The thermometer chain gives exactly one free bit of the leading pair.** Either ordering of the two ANDs per level yields one full leading bit plus an indicator that is its complement. #56 already takes that bit (the odd lane runs on 10 positions).
- **The butterfly is not optimal in general.** A SAT search over controlled-swap networks with arbitrary controls found:

| Positions L (shifts 0..L−1) | Butterfly | Best found | Status |
|---|---:|---:|---|
| 4 | 4 | 4 | 3 proved impossible |
| 6 | 7 | 7 | 6 proved impossible |
| 7 | 9 | 9 | 8 proved impossible (Kissat, 372 s) |
| 8 | 12 | **11** | found in 5.5 s; 10 undecided after 37 min |
| 9 | 13 | 13 | 12 not found: one run of 92 min, four more seeds of 39 min each |
| 10 (shifts 0..9) | 15 | 15 | 14 and 13 not found in 102 min |
| 11 (shifts 0..9) | 17 | 17 | 16, 15 and 14 not found in 102 min |

  Times are for Kissat; the 10- and 11-position sizes also ran up to 90 min on slower solvers with no result.

- The saving at 8 positions comes from the butterfly being a full rotation network there. It does not carry to 11 positions by any decomposition I tried: lanes modulo 2 give sub-problems of 6 and 5 (5 not checked, 6 proved optimal), and a low block of 8 plus a top block of 3 needs the 8-slot part to wrap, which the 11-switch network does not do (that restricted search found nothing at 11 switches in 73 min).
- Spare empty positions do not help at 4 or 6 positions (proved for one spare, and for two at 6); 7 positions with one spare was undecided.
- General GF(2) linear gates (a Toffoli conjugated by CNOTs) do not beat swaps at 4 positions (exhaustive).
- **Open question.** The public notes on 19ac report 28 products for the shift in each direction, against our 32 and 34. I could not reproduce that count; it needs either a 14-switch lane network or a treatment of the leading bits that I did not find. The "not found" rows above are timeouts, not proofs.

## Attack 2: END

- Cost by part: digits 8, class 10, rotations 104.5, unclass 1, undigits 15.
- The 23 T of digits and undigits rebuild three divisor bits that are measured to free wires for the router and the fourth scale flag. They are unrelated to how k is routed, so a "binary barrel over k" does not remove them.
- The rotations split as 36 (in-place lane permutation and its undo), 6 (lane switch) and 62.5 (33 tokens). Residue 0 is dearer (22 T) because it alone needs a fourth shift candidate (k=9).
- A rank-2 second classifier factor would need a first factor leaving about 90 survivors. By a counting estimate (not a search) a rank-1 first factor leaves about 159 on average, and #56 already has 131.

## Attack 3: ROOT + CENTRE + DIV1

- ROOT rows cost 2 to 8 ANDs and CENTRE 9, each equal to its row index, with no reverse premium. DIV1 rows 1 to 4 also have no premium.
- All of DIV1's row premium (16.5 T) sits in rows 5 to 13, which run on 5 to 8 clean wires. Parking one of the three always-live scale flags to free a wire there is not viable: those flags are set on half of all inputs, and by estimate (not measured) a 2⁻⁵ perturbation costs about 0.09 of the tolerance at the large inputs that set the margin.
- CENTRE cannot merge with DIV1 row 1: that row's direction depends on the sign CENTRE produces.

## What is in this folder

- `work/src/` is #56's source with NORM reading its two shift networks from verified witness lists (`vendor/shiftnet.py`, `EVEN_NET` and `ODD_NET` in `vendor/norm_root.py`). Controls are chosen using the classes in which a switch touches no item, which removes 28 Clifford operations (21,731 against 21,759). Toffoli count, rotations and margin are unchanged. It is a regression-equivalent build, not a release: `MANIFEST.sha256` and `expected.sha256` were not regenerated.
- `tools/` holds the searches and probes:
  - `netsat.py`, `netsat3.py`, `netsat_gen.py`: SAT searches for shift networks (WSL, python-sat; `kissat404` was about 20 times faster than `cadical153` here).
  - `net_8_7_11.json`: the 11-switch network for 8 positions.
  - `probe_fold.py`, `probe_born.py`, `probe_patterns.py`: the separator, tolerance and collision measurements.
  - `ringnet.py`, `transv_small.py`: the embedded-butterfly and linear-gate checks.

## Checks run on the regression build

| Check | Result |
|---|---|
| `build.py` sample (25,000 inputs) | 0 phase mismatches, input restored |
| `ledger.py` | 1,469.00 expected Toffolis, 61,334.690072 analytical |
| `verify_logic.py`, `edges.py` | pass |
| WSL kickmix round trip | pass, 36 qubits |
| WSL vqk, 2 threads, all 3,133,452 inputs | PASS, 61,334.479813, margin 71,998,893, worst x = 183 |
| Activation equivalence (4 batches) | EQUIVALENT_ON_ACTIVATING_SAMPLES 3,133,452 |

`branches.py`, `domain.py`, `audit_cost.py` and the official verifier were not run, because there is no new result to certify.

## If someone continues

- A network of 16 or fewer switches for 11 positions drops into `EVEN_NET` and is worth 3 T per switch saved; 61,200 needs four Toffolis in total.
- The free ride at weight 2⁻³ is real and exact. It becomes usable if the arithmetic changes so that k=8 tolerates it, or if the k=9 class gets a second mark that does not collide.
