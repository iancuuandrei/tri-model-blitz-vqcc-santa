# InvSqrt source and width audit

## Result and scope

The best circuit uses 39 qubits. Its calibrated phase controls raise the integer margin from 38,906,787 to 43,395,661. At the same dynamic Toffoli count this reduces the score by 28.38 points. The emitted circuit has 20,853 operations, compared with 24,608 for the locally source-built V155 parent. It improves on the clean-source baseline. The 58,597.44 and Q35/Q34 targets remain open.

The matched control contains the new measurement correction and commuting cancellations with the original V155 angles. It has 20,782 operations. The three local Google verifier scores for that control average 62,993.53512. The first score reduction attributable to the new design comes from the calibrated complementary phase inputs. [The mathematical certificate](ANGLE_PROOF.md) explains the construction, optimality and scope.

The local Q36 R24 wrapper in research/build_r24_slot1_r23_7.py requires assemble_r66_e2e, pre_post_14t_r318, mint_r14s7_t0exit_sub59796, build_r20_slot1_r19_4, cert_h1_ch0x3cc3_r23_7 and additional generator inputs that are absent from this package. The alternate m7 assembler also requires unavailable generations of its modules. The Jake base.cc tool reads a public KMB. Neither path was used as generator input. There is no measured Q36–38 closed-circuit score here. The reported public cutoff is the one supplied in the task.

## Source and execution

The Quantum 2026 V155 source archive has SHA-256 5d34399e677402091cd18505637c88711dcce9a64ad66e594f1dd1e8651ef405. The builder generated b4ba2126a1ac435af2ab4e8e8394eb79bdf9dfae1ccb2aad06e5fad177e47608. Every released member checksum matched. Both the original runtime and verifier were checked against the competition files. The archive's own build script skips an unpublished base comparison. Its generated circuit was instead matched by digest and tested with the independent tools described below.

The V155 package targets m=7 with a 26-bit endpoint. Its post-H1 arithmetic is tagged MAIN. This report uses that actual tag for the stage analogous to the requested BM. The numbers below refer to the 39-wire step after the early measurements and relabeling, before the later affine, product-sharing, carry and dial passes. That step is 40ccd3e1a36977af7513e0bfcd5ddcb58b074b68d8c6431a988b818c7ff6f9f5. The full source stage tags and mirrored block lengths were mapped through the X-pair cancellation pass. Each stage's number of charged product instructions was checked across that mapping. Four early endpoint measurements are counted at the end of MAIN.

## Width and executed cost

For the released optimized circuit, the reset-liveness profile reaches 39 qubits over 4,249 operations in 278 runs. The separate peak convention reports 4,917 operations in 257 runs. [Exact pressure ranges](best/analysis/audit/levels.json) and the [window ranking](best/analysis/audit/avenues.json) are included. These are final-circuit results. The following table maps the earlier labeled generator step, where exact source stage boundaries are available.

The intervals below are zero-based and half-open, excluding register declarations. Width follows qhdl's reset-lifetime model. Executed means use one seeded random measurement transcript per legal x from qhdl exec. The means omit rotation charges.

| Stage | Operations | Peak | Operations at 39 | Mean Toffoli-like gates |
|---|---:|---:|---:|---:|
| NORM | 0–593 | 36 | 0 | 52.0000 |
| ROOT | 593–1293 | 35 | 0 | 35.0000 |
| CENTRE | 1293–1474 | 36 | 0 | 9.0000 |
| DIV1 | 1474–3371 | 39 | 14 | 125.0000 |
| DIV2 | 3371–5253 | 39 | 7 | 123.0000 |
| H1 | 5253–6605 | 39 | 325 | 88.0000 |
| MAIN | 6605–9256 | 39 | 1,066 | 185.0000 |
| END | 9256–10051 | 39 | 200 | 123.0000 |
| MAIN undo | 10051–16388 | 39 | 2,881 | 219.1186 |
| H1 undo | 16388–18432 | 39 | 381 | 107.4977 |
| DIV2 undo | 18432–20934 | 39 | 187 | 123.0000 |
| DIV1 undo | 20934–23450 | 39 | 44 | 125.0000 |
| CENTRE undo | 23450–23631 | 36 | 0 | 9.0000 |
| ROOT undo | 23631–24331 | 35 | 0 | 35.0000 |
| NORM undo | 24331–24587 | 31 | 0 | 43.2498 |

QHDL found 280 plateaus and 5,105 operations at 39 by reset liveness. The peak command's other static convention gives 256 runs and 5,755 operations. Neither convention is a lower bound on re-synthesized arithmetic. The Google register allocator returned 39 for both interval overlap and chronological allocation. Recolouring returned 39. The measurement-first pass found 538 write-only runs and no charged savings. Measure-out returned zero sites. The schedule repairs command recognized zero blocks under its particular HMR-to-PUSH pattern. The charged conditional repairs are visible in the stage data and the individual HMR analysis.

The stock avenues ranking expects a previously recorded verifier report to price rotations. Its CLI failed on a missing epsilon for the raw intermediate. The 39-wire scan calls the same qhdl_avenues scan_windows, build_rows and rank functions with the epsilon of the matching full-domain vqk run. The latter is a local estimate. Across 734 windows, the scan flagged five regions. The largest apparent savings were two gates apiece in the 9873–9916 and 13572–13610 windows. A quadratic-completion search over the 95 reachable signatures retained rank six for each final three-product sum. The two-product chain search and additional control probes produced no cheaper replacement. The evidence files distinguish exact input enumeration from sampled extensions.

## Width experiments

The raw source emitter configured at 39 initially uses 40 labels. Moving the four late retirements, canceling 666 pairs of X gates, and relabeling recovered 39. With each global cap from 34 through 38 the upstream H1 temporary scheduler reports no one-temporary schedule. Relaxing H1 and END to 39 exposes a second limit. The row-24 undo has one, zero and minus two free wires at caps 38, 37 and 35. Allowing the one-wire hybrid fallback emitted 1,610.875 expected Toffolis before postprocessing, against 1,401.875 for the corresponding 39 configuration. That +209 is the observed fallback price. The attempted build still declared 40 before relabeling. It is not a Q38 result.

On the first affine-optimized 39-wire stage the upstream squeeze pass inspected 5,496 idle stretches. It selected 106 drops, 88 of them priced at one extra CCX, leaving 2,106 of 2,742 relief operations uncovered. The first uncovered operations start at 5344. This rules out the tested cover. No global impossibility claim is implied. At the requested score, a Q35 circuit needs a charge below 58,597.44 / 35, approximately 1,674.2126 per shot. A Q34 circuit needs below 58,597.44 / 34, approximately 1,723.4541.

## Angle search

For each of 3,133,452 positive x the qhdl bit-sliced pass records a binary feature vector a(x), the signed local phase error e(x), and integer tolerance T(x), all phase quantities in units of 2^-64 turns. HiGHS maximizes t subject to

    -T(x) + t <= e(x) + a(x)·delta <= T(x) - t.

The solver uses dual simplex with one thread and adds violated constraints after full-domain scans. A restricted LP gives a numerical upper bound in this unwrap chart. Rounding delta to integers and scanning every x gives the reported feasible margin. No feasible combination is certified by checking only the active rows. Negative upper bounds on a subset are sufficient to discard that fixed-basis trial. This is floating-point LP with exact integer validation, without a rational optimality certificate.

* The precursor before V155's affine carry reached 51,917,278 units with 33 rotations, 236.670922 synthesized Toffoli equivalents and four direct T gates. Three single-rotation deletions had upper bounds of approximately −47.16, −204.20 and −511.12 million units.
* The affine last DIV2 carry gave 38,906,786 units after rounding, with an LP upper bound of 38,906,787.97. V155's integer polish gives 38,906,787. Its 33 rotations cost 238.593733 equivalents. Dropping the smallest gave a restricted upper bound of −53.88 million.
* Moving the affine approximation to the previous row yielded a negative optimized margin with 57 failing inputs. An additional sign-basis screen tested 150 scale-flag choices. The affine subspace search tested 2,047 nonzero candidate masks in its largest retained subspace. Neither screen improved the optimum.

The control retains the verified V155 angles. The 236.67 rotation charge belongs to a different precursor. For the optimized arithmetic the new orientation and integer polishing achieve 237.865949 synthesized equivalents, plus 0.25 for the direct T. The final angle proof uses exact integer and rational checks beyond the floating-point screening runs above.

## Four-term measurement correction

Write juxtaposition for Boolean AND, and + for XOR. Just before repaying b270 let x, y, z, t, c denote q11, q12, q13, q14, q36 in the restored frame following the b1001 reset. The future products are d=(x+y)t and e=(y+z)t. Temporal elimination found an initial three terms yc + zt + zc and a later contribution yd + zd + xe. The latter equals

    (y+z)(x+y)t + x(y+z)t = y(y+z)t = ye.

The compiler therefore pays three CZs before the q36 measurement and one CZ after q30 holds e and q12 has been restored to y. Each is conditioned on b270. The check script tests the six-to-four identity for all 32 Boolean assignments. An earlier draft paid at the wrong frame before the q14-to-q12 CNOT had been undone and failed the kit. Its digest starts ff97ae29. The generated output uses the corrected cut and has a different digest.

All remaining reductions cancel pairs of commuting X or CX gates. A gate is never moved through a read of its target, a write of its control, a measurement or a classical control boundary. The original charged operations and HMR order are retained. The change removes 1,894 X gates, 1,926 CX gates and six phase-correction operations.

## Evidence map

* build/v155/isr_build_log.json records the source reconstruction. output/build.json pins the control and best/output/build.json pins the optimized build.
* analysis/stage_ledger.json and analysis/width39/levels.json give stage charges and exact intervals. analysis/width39/avenues.json records local ranking and pricing. analysis/google_increment.json is a separate incremental-adder comparison.
* analysis/rawfit/lp.json, analysis/carry5280/lp.json and analysis/carry5261/lp.json hold the LP trials. analysis/carry5280/sign_screen.json and parity_subspace.json cover the follow-up searches.
* analysis/fdiff.json, analysis/alloutcome.json and analysis/vqk-reduced.json record the local checks. The all-outcome tool samples activating branches and is not a proof over all possible measurement strings.
* output/official and best/output/official contain the separately measured control and optimized results. Each has raw verifier JSON, command lines, wall times and an aggregate.
* best/analysis compares the optimized build to a separately calibrated V155 parent. That comparison holds the new angles fixed while testing the circuit rewrites. The LP changes the phase intentionally. Its accuracy relative to the target is tested with the integer checker and the official verifier.
