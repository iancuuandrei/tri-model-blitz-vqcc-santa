# Reverse MAIN · can a later row pay the carry signs?

**No free transfer in the tested family.** I tried delaying each of 39 measured carry signs into the rest of the 13 middle reverse rows. All 39 have legal-input counterexamples even if every later wire value is available simultaneously. The exact adaptive ripple game costs **10.25 products per row with three clean wires**, or **9.5 with four**. There is no new emitted candidate or measured score gain.

## What actually runs

The source is key13, SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`. The experiment checks that encoding the actual KMX reproduces that binary. See `bm.py:mainstage`, `core.py:row,plus` and `vendor/invsqrt_fc_narrow.py:narrow_path,run_moves,game_add`. BM is the middle of MAIN, excluding BM_HEAD and BM_TAIL. The inverse traverses t=0…12. The test spans operations [8880,11632), zero-based after the 23 register lines, including all 13 arithmetic rows. Final affine taps do not change the span.

Each ten-bit addition starts with the constant 1 and zero carry-in. The low carry is a wire alias, numbered 0 here. Write c1…c7 for the next seven nonlinear carries and c8 for the top toggle. Complementing the sum before adding the same source reproduces the forward carries. In sum coordinates each step is

    next = c XOR (a XOR c)(a XOR sum).

Thus a present predecessor permits free sign repayment by Z and CZ. Two steps from a live anchor have one cubic term, the first product times (1 XOR a' XOR sum'), so cost one CCZ. The inverse settles the forward HMR signs by Z when re-creating the carries.

On the three-wire path carry 2 is measured after placing 5. After the top product and clearing 7, carries 6 and 4 are measured. Let u,v,w be those outcomes in time order (b508,b509,b510 in row 0). The exact cost is

    8 + v + 3w + u(1−w).

The v branch uses one CCZ from 4. The w branch rebuilds 1 and 2, settles u with a Z on 2 and inhibits its fallback via BIT_STORE0, then pays 4 with one CCZ. Only u=1,w=0 needs the last CCZ. The mean is 8 + 0.5 + 1.5 + 0.25 = 10.25, including 9 CCX and 1.25 CCZ. The static 10.5 omits the credit. Retaining 1 on a fourth wire makes the two repairs cost v + 2w. Forward cost remains 8. The 13 rows therefore use 104 forward and 133.25 reverse on the frozen circuit.

`rowcheck.py` generates both isolated rows from source and checks all 262,144 local inputs (10 target bits, sign, 7 divisor bits). For each assignment to the 3 or 2 branch bits it tests zero and each singleton among the other 13 outcomes. These only add linear signs at fixed branches. All sums, inverse outputs, cleared scratch and signs agree. `result.json` independently counts the actual guarded products, including classical overwrites.

## Cross-row experiment and certificates

For each fixed transcript, regard every wire value as a Boolean column on **11,264 distinct legal x**. The first 256 inputs are included. For a debt h, let S contain 1 and every wire value available after its HMR through row 12. A product-free sign made from arbitrary affine changes and NEG, Z, CZ at those cuts belongs to

    Q(S) = span over GF(2) of f·g for f,g in S.

This grants even pairs from incompatible times. A sequence of S phases whose total is a sign cannot enlarge this space either. Once the number of quarter turns is even, its half modulo two is the parity of all pairs of those turns.

**Actual cuts.** Walk the emitted KMX backwards from the last cut after packed simulation. Reinsert the old target at each CCX and HMR. Invertible affine changes preserve S. For v and w also grant the two low replay carries. For u the test is the residual w=0 branch, since w=1 already pays u. Subsequent rows may use either replay. The all-zero and all-one transcripts give the same ghost columns and final data. Within this interval the only conditioned data products are the two replay steps controlled by each w, on fresh scratch erased locally. The direct checker includes both future replay paths. Row 0's u test reaches signal rank 135 and quadratic rank 8,720. All 39 residuals lie outside their respective spaces.

**Changing the carry order.** A second test grants the constant, all 33 final data columns and **all 104 carry columns across all 13 rows**, including top toggles and earlier rows. For each c_j, j=2…8, omit just c_j and c_(j−1) from this dictionary. The full 138-column dictionary has 9,591 quadratic features of rank 9,117 on the witnesses. In **91 of 91** exclusions c_j remains outside the allowed quadratic span. This applies when available wires are affine in the offered columns. A retained masked copy containing either omitted column can change that assumption.

For each rejection a bit mask selects legal x with odd parity of the target and even parity of every allowed monomial, including 1. Hence no all-domain identity in that family can exist. A fit alone would only establish subset membership. Later HMR targets are themselves available as linear columns before their measurements, so XORing such later debts into the earliest missing sign cannot defeat its certificate. Even the omitted predecessor is quadratic from the next lower anchor and restored data. This argument concerns delayed signs with the stated signal dictionary, not arbitrary precomputed phases, new arithmetic, or transfer beyond BM.

## Scheduling bound and resource price

`game.py` enumerates (highest visited, live carries, pending signs). Place from the preceding carry for one product, update the sum on first visit, pay any accessible signs for free, measure any live carry with equiprobable outcomes, or spend one CCZ for one pending sign two steps from a live anchor. Replays and outcome-dependent scheduling are unrestricted in this game. Carry 0 is always accessible. Charge the top once on reaching 7. A potential V with V(goal)=0 and 2V(s) ≤ 2·cost + V(left) + V(right) on **every** action bounds any terminating adaptive policy from below by telescoping. Integer checks cover 840 states and 2,911 actions at C=3, 944 and 3,747 at C=4. The attained bounds include the top. They also add across interleaved rows when each action belongs to one row and follows these rules. A shared nonlinear product paying multiple debts, a different data encoding, or a wider cut falls outside the proof.

At Q36 a fourth clean wire for 12 rows saves **9 gross**, leaving less than **1.52403** products for obtaining, routing and restoring that wire to break 59,600. For all 13 the analogous figures are 9.75 and 2.27403. Merely adding a 37th wire for those 13 would raise the model score by 1,302.28 points, holding everything else fixed. These projections use key13's existing margin 37,825,881 units of 2⁻⁶⁴ turn, 33 rotations at 238.7815277 equivalents, one T at 0.25 and 1,424 expected products. No new phase or full-oracle verification is claimed.

**Next decisive test.** Retain an affine mask containing the predecessor across a row boundary by changing how one restored target is stored. Require that the following row consume the mask during its first placement and return the displaced data, with all signs and no extra peak wire. On the u fallback a separate extra product would exceed the 0.25 expected saving per row if unconditional.

## Reproduce locally

Use Python with NumPy in this directory. Set KEY13 if the frozen folder has moved. The scripts read the source tree only, run serially and write evidence here.

    python -B transport.py
    python -B predecessor.py
    python -B game.py
    python -B rowcheck.py
    python -B verify.py

`result.json` and `witness.json` contain the suffix tests. `predecessor.json` and `separators.json` contain the expanded exclusions. Bit i in each hex mask selects xs[i]. `verify.py` checks both sets directly without fitting, plus the guarded counts and bounds. See `verify.json`, `game.json`, and `rowcheck.json`.
