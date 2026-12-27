# Inverse square root at n_p = 10, Astra 57

**Best local score 61,406.664865527884 on 36 qubits.** All three complete circuits passed every legal input in the two-thread WSL vqk screen. Each has a separate zero-residual sign proof. Neither architectural strike reached 58,500. The best screen remains 2,822.69 above the supplied V30 target and 3,906.66 above 57,500. No circuit met the 61,000 trigger for three Google salts, so there are no official shots, ranking claims or uploads.

The deliverable is [src/output/invsqrt.kmb](src/output/invsqrt.kmb) with SHA-256 `23b2e280683664bd8ab87fcc827eb3d35580c8741c34660968de3bb05966bf14`. [source.zip](source.zip) contains the offline Apache-2.0 build. Its SHA-256 is `54a3eb120d5f9dd2e3b44cb6a1b60995dc90d9796b07c9d453d18b4fc06556b9`. [verification.json](verification.json) binds the three sets of receipts. [EXPERIMENTS.md](EXPERIMENTS.md) gives replay instructions for [experiments.zip](experiments.zip) and [evidence.zip](evidence.zip).

## Scores and bills

Values in the first nine rows are expected CCX, CCZ and CSWAP counts. Each divider includes its low-bit reconstruction. Higher order includes all lifts and recovery. The rotation charge includes direct T gates at one quarter of a product. vqk samples one HMR plan per x, so its score varies slightly around the analytic bill.

| Stage | Compact Q36 | Direct k Q36 | Balanced DD6 Q35 | Q36 target tested |
|---|---:|---:|---:|---:|
| NORM | 97 | 97 | 94.25 | 84 |
| ROOT | 70 | 70 | 54 | 70 |
| CENTRE | 18 | 18 | 16 | 18 |
| DIV1 | 327.5 | 327.5 | 242.5 | 312 |
| FOLD_K | 13 | 0 | 23 | 0 |
| DIV2 | 243.5 | 250 | 258.5 | 241 |
| Higher order | 134.75 | 173.75 | 736.875 | 120 |
| MAIN | 428.5 | 544.125 | 371.5 | 397 |
| END | 138.5 | 196 | 164 | 126 |
| **Arithmetic** | **1,470.75** | **1,676.375** | **1,960.625** | **1,368** |
| Arbitrary rotations / direct T | 33 / 2 | 33 / 1 | 33 / 4 | projected 32 |
| Phase charge | 234.991391 | 234.741391 | 248.668410 | assumed 220 |
| Expected score | 61,406.690072 | 68,800.190072 | 77,325.269355 | projected 57,168 |
| **Measured vqk** | **61,406.664866** | **68,800.184092** | **77,325.025491** | unbuilt |
| Failures / 3,133,452 | 0 | 0 | 0 | — |
| Minimum margin in 2⁻⁶⁴ turns | 71,998,893 | 71,998,893 | 9,970,972 | — |
| HMRs / residual signs | 1,263 / 0 | 1,109 / 0 | 1,674 / 0 | — |
| Repair intervals / local assignments | 84 / 208 | 71 / 178 | 152 / 382 | — |

The exact forward and inverse costs are in the [compact](src/output/stages.json), [direct](direct/lean/stages.json) and [DD6](dd/balanced/stages.json) ledgers. The 397 target is a working allocation from the brief. I did not have a V30 gate stream and cannot attribute its reported advantage to a specific implementation.

At Q36 and unchanged phase charge the compact circuit must still save strictly more than 11.296946 products for 61,000, 78.408891 for the supplied 58,583.97 target, 80.741391 for 58,500 or 108.519169 for 57,500. Meeting every target arithmetic row would save 102.75 products and still leave 5.769169 equivalents to remove for 57,500.

## Strike A. Six-bit division

The earlier register failures are reproducible. In the 56-pair model D1 ranges from −263,144 to 261,630. Exactly 4,050 values exceed signed 19-bit capacity and none exceeds signed 20-bit capacity. Retiring both signs from (v,y8) gives 7 and 10 conflicting keys. Retiring y6 from (v,y7) gives zero conflicts on 95 keys. The old tapered MAIN changes 336 outputs by up to 15. The fixed-wrap phase fits then fail. See [the full-domain width and tail sweep](receipts/dd_probe.json).

For the 56-pair numerical route I used 20-bit D1 and P, a 21-bit numerator adjustment, one sign retirement and the rounded divisor bit at every tapered MAIN step. The finite-width rule 9 result with the low bit of the ideal shifted word cleared has a **positive 65,666,925-unit margin** on every x and costs 227.781685 arbitrary-rotation equivalents. This is a numerical fit before implementing its scale routing. It does not confer that charge on the integrated circuit.

At the 12-bit split 250 inputs need a negative carry if the starting value is 2P. Starting instead with S = 2P − 1 and adding H + 1 in the low word gives K = (U >> 12) − (S >> 12) in 0 through 3. Counts are 1,747,898, 1,158,375, 209,027 and 18,152. All 803,654 distinct P values have a unique output. The 9-bit high addition is exact on the complete domain. [Carry proof](receipts/carry.json) and [Kickmix cross-check](receipts/adder_native.json) cover every one of the 2,048 independent H,K inputs. The symbolic check covers all 88 branch leaves and every nonbranching HMR coefficient. Its expected price is 8 forward plus 12.78125 reverse, using two clean carry wires. The separate Neon 20.148438 figure indexes a reverse schedule by nine internal carries. Those units do not directly price this 9-bit round trip.

The expensive part is preserving the information needed to undo LOW and K. I built a constructive reversible permutation on the legal low-word states and a joint dyadic decoder for both K bits. The [template and permutation test](receipts/dd_word.json) checks 803,196 transpositions in each direction and every multi-controlled primitive from 0 to 22 controls. Sharing prefixes reduced the separate interval decoder's 175,916 products to 43,624. The complete generic construction still costs 64,299,938.78125 products. It was tested as a permutation and exact gate templates, without materializing a multi-million-gate file. This is an upper bound for one construction.

The **complete 35-qubit emitter** uses the much cheaper parity-polynomial route and the alternative complemented DIV1 rounding from the supplied source. The encoded scale and its real router use 33 arbitrary rotations. Its 32-rotation fit missed by 48,468,666 units. I searched equal-weight signed digit decompositions with the carry-chain lengths and complemented bias included in the cost. The resulting lift schedule saved 13.625 products. Transferring a thermometer sign to inverse normalization and retiring the top digit earlier saved another 6. The bill fell from the supplied 1,980.25 to 1,960.625. Its higher-order operation is still 348.75 LOW + 251 lift + 137.125 recovery = 736.875. The full emitter uses that lift, whose inputs differ from the separately verified 9-bit carry operation.

With the measured 1,223.75 outside HO and 248.668410 phase charge, DD6 needs HO below 201.409304 for V30, 199.010161 for 58,500 and 170.438733 for 57,500. LOW alone exceeds all three. The Council's separate 1,255.25 plus 227.448881 assumptions give a different 188.729690 limit for 58,500. Neither budget justifies replacing the whole lift and recovery invoice with the price of an isolated addition.

## Strike B. Direct exponent and MAIN

I kept four binary scale wires through both dividers, HO and MAIN. Inputs 1 to 3 use the normalizer's replacement mantissas and k=8. The quarter-turn for k=9 is emitted from the thermometer, eliminating scale folding, the x=4 correction, and both endpoint classifiers. The high quotient sign is measured after the first sliding row. It is re-created for END and again on the inverse, where its two sign obligations are paid together.

Keeping that fourth bit makes 24 accumulator, 7 divisor and 4 exponent wires live, leaving one clean qubit. A direct monomial fallback initially cost 101,236.21 on vqk. The improved emitter uses Boolean derivatives on borrowed wires. Toggling a borrowed bit by a hidden product and applying the same derivative on both sides cancels the borrowed value. The improved score is 68,800.18. Even after this change MAIN costs 132 + 318.25 + 93.875 = 544.125. END costs 196 and includes the 104-product barrel. This identifies the cost of the implemented one-clean fallback, without ruling out a better one.

A second measured sign would free a fourth inverse carry wire only after its own row. Real emitted adders save 11.75 products over those eligible rows. The 191 occupied sign keys have no conflicts, but no degree-two expression fits. The simple degree-five reconstruction tested costs 264 products by itself. See [the row and decoder receipt](receipts/workspace.json). No free-wire credit was applied.

The [DIV1 sweep](receipts/coarse.json) tested 36 distinct masks for replacing selected low muxes with a nearest divisor digit. Only the original and masks 512 and 768 survived the fixed-intercept 33-angle screen. The latter two change 24 and 25 small-class dividends and raise the rotation cost to 240.16 and 256.42. They would also require new classifier witnesses. The unchanged R32 mask loses 14,856,490 units at fixed intercept. A [low-bit affine search](receipts/parity_sweep.json) on five divider settings did not recover a positive R32 margin. These are restricted searches, not lower bounds on other encodings.

## Best circuit and validation

The compact fallback keeps three scale bits through MAIN. I moved a measured classifier phase into the first barrel boundary. On the care set e1 = g XOR ([k=7] AND Q1), where g marks k at least 8. The k=7 selector already exists in the barrel. On this branch the original data have undergone a known invertible linear change, so the two factors of Q1 can be evaluated on the changed wires. A conditional CCZ pays the nonlinear sign. The classifier drops by 1.5 products, the router gains 0.5 and the net reduction is one product against Lane 1. The endpoint now costs 8 + 10 + 104.5 + 1 + 15 = 138.5. The change is confined to the endpoint and its checker and leaves the arithmetic word unchanged.

The [vqk screen](src/output/vqk.json) used two CPU threads. The [domain replay](src/output/domain.json) checks all 33 masks, the exact 64-bit phases and the restored wires. The [structural proof](src/output/measurement_proof.json) checks all independent external control assignments per closed interval, cancellation of every local sign coefficient and rejoining states. The [QHDL check](src/output/alloutcome.json) separately samples outcomes on four disjoint batches covering the whole domain. Its sampled verdict is not used as the all-outcome proof. The [cost audit](src/output/cost_proof.json) independently finds 1,397 unconditional, 137 half-probability and 21 quarter-probability products. Peak RSS reported for the WSL check was 723,528 KiB.

Fresh source extractions using isolated CPython on [Windows](receipts/rebuild_win.log) and [WSL](receipts/rebuild_wsl.log) reproduced the KMB, KMX, unoptimized KMX and stage ledger byte for byte. The two secondary compilers were separately rebuilt from experiments.zip. Only the winning KMB is retained. The other binaries are reproducible from source. All work was confined to this workspace and used the assigned source references and local CPU tools.
