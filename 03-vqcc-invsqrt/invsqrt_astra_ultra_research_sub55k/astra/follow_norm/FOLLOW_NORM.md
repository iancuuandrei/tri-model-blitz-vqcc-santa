# Inverse NORM on the cube3 release

**The drop-in costs 52 forward and 42.75 reverse, or 94.75 expected products.** Cube3 used 52 and 45. The saving is 2.25 expected products and exactly 81 expected score points at 36 qubits. The local native run passed 3,133,452 of 3,133,452 legal inputs at **60,660.76427438904**. This was one unsalted shot per input. No official salt run or submission was performed.

## What to apply

The generator patch is [norm9475.patch](norm9475.patch). Its only target is [vendor/norm_root.py](verified/vendor/norm_root.py). The parent generator file SHA-256 is `667cb323c178bd187660545bd819e942e7ff3cc712d46aae1c06dabf0880d33b`. The [separate proof patch](branches_nested.patch) extends the local sign checker to enumerate a control measured within a repair. Applying this patch has no effect on the circuit. The original optional checker assumes every control is measured before the interval and otherwise raises an assertion. The official checker was left untouched.

The [standalone package](norm9475-source.zip) contains both changes, the upstream notices and the regenerated hashes. Its verification launcher sets one worker. The package was built against the exact requested cube3 archive. When the shared archive changed, re-archiving the preserved clean files reproduced the original SHA-256 byte for byte. All scores here refer to that pinned baseline. A subsequent [read-only comparison](parent_compatibility.json) found byte-identical patch targets in the updated shared archive. No integrated score for that newer release is claimed. The [machine-readable record](RESULTS.json) includes the stage comparison, all variant scores, proof counts, resource measurements and artifact hashes.

| Measurement | Pinned cube3 | This revision |
|---|---:|---:|
| NORM forward | 52 | 52 |
| NORM reverse | 45 | 42.75 |
| NORM peak live wires | 35 | 36 |
| Complete oracle peak | 36 | 36 |
| Complete oracle expected products | 1,451.5 | 1,449.25 |
| Arbitrary rotations and direct T gates | 33 and 1 | 33 and 1 |
| Expected score | 60,741.771167745 | 60,660.771167745 |

The four output scale wires remain `[22,23,25,29]`. A direct [tape comparison](verified.tape.json) found identical 587 forward NORM operations and the same allocator stack. After mapping the nine extra classical measurement identifiers, the first 27,186 lines of the unsimplified oracle match cube3 exactly. This covers all stages ahead of the inverse NORM suffix. The suffix grows from 382 to 438 assembler lines.

## Arithmetic and wire schedule

Let κ be the inverse shift class, equal to min(9, floor((22 − bit_length(x))/2)). In the forward map, k equals κ for x ≥ 4, while x in {1,2,3} has k = 8 and normalized value 4,194,301, 1,527,887 or 1,600,561. The inverse first removes these constants, places the small integer at shift 18 and toggles the low scale bit to obtain κ = 9 on these three cases. This uses the same three products as cube3. The forward phase remains one eighth turn on [16,63] ∪ [4,7] ∪ {2}, plus one half turn on {2,3}.

Write P_j = [κ ≥ j] and f_i for bit i of κ. All sums and products in the following identities are over GF(2). Use the seven coordinates

    U = (f0, f1, f2, f3, f0 f1, f0 f2, f1 f2).

The last three cost three products. The requested later phase still uses P7 = f3 + f0 (f1 f2). A Z on f3 and a CZ on f0 and the stored product implement it under `fold_e_phase`. For a switch control c indexed by κ, the span of U is exactly the seven-dimensional space defined by

    c(0) = 0
    c(1) + c(8) + c(9) = 0
    c(2) + c(3) + ... + c(9) = 0.

Each control on both selected 17-switch networks belongs to this space after choosing its values on pairs of empty slots. Every control is formed in place using CNOTs and then restored. For an endpoint y of a controlled swap of y and z, two CNOTs from y into a record, one on each side of the swap, add c(y + z) to the record. This recovers useful nonlinear functions for no extra products.

At peak occupancy there are 22 data wires, seven scale coordinates, and seven records. The initial records are a6, a7, a8, b2, b7, b8 and H. Letters a and b indicate even and odd lane records. H is the parity of changes at even switch 12 and odd switches 3, 6, 11, 13 and 16, with indices in the forward-order tables. This one mixed record removes two further conditional repairs. The partial word matters. The odd switch 6 contributes to H only after a8 has been measured.

Switches run in descending index order, deferring even switch 4 and odd switches 5 to 7, which commute past the remaining disjoint endpoints. Convert the seven scale coordinates by CNOTs into

    (P2, P4, P5 + P3, P6, P7 + P3, P8, P9 + P3 + P1).

The raw high pair is already restored, and P1 = 1 + x20 + x21 because x is below 3·2^20. Remove P1 from the final coordinate and measure Q9 = P9 + P3. Rebuild P1 in its cleared slot. Retire a8, allocate b6 and finish the odd lane. Retire b8, allocate a2 and finish the even lane. The delayed even switch uses P1 + P2 because both endpoints are empty above class 2.

For the other odd coordinates write Q_j = P_j + P3, and Q_j = P_j for even j. At each cut, the generator's `repairs` table is a direct certificate for a measured bit as a quadratic polynomial of still-live wires. For example, at the Q9 measurement the identity is

    Q9 = P4 + P4 X12 + Q5 + Q5 b8 + P8 + P8 a8 + P8 X5 + a8 b8.

Here X refers to the current physical wire. Every linear term uses a conditioned Z and every product uses a conditioned CZ. The same mechanism removes the records, including H. The [independent bit-set proof](proof_norm.py) verifies the emitted operations directly for every legal x.

## Last two controls

The remaining records satisfy the following complete table, with entries referring to raw bits of x.

| κ | a2 | b2 |
|---|---|---|
| 0 | x16 + x18 | 0 |
| 1 | 0 | x1 |
| 2 | x16 | x17 |
| 3 through 9 | 0 | 0 |

At κ = 2 at least one of x16 and x17 is set. Consequently (a2 + P2)(b2 + P2) = P3. Write the two factors as A and B. The sign of Q5 = P5 + P3 uses a CZ on A and B together with the standard P5 controlled product. For P6 and P4 the circuit may need a physical P3. When m6 is set, create it as AB and use it to turn Q5 into P5 for the P6 repair. If m4 is also set, pay its correction immediately. Clear m4 under m6. Only a surviving m4 needs to create P3 again. The two retained bits are disjoint, so measuring the temporary wire requires only one conditioned CZ on each active branch. The probability of creating P3 is 1/2 + 1/4 = 3/4.

| Component | Forward | Reverse |
|---|---:|---:|
| Leading tests and small-input changes | 20 | 3 |
| Scale monomials | 0 | 3 |
| Controlled swaps | 32 | 34 |
| Expected CCZ corrections for P2, P4, Q5, P6 | 0 | 2 |
| Reconstruct P3 on demand | 0 | 0.75 |
| Total | 52 | 42.75 |

For (m6,m4) in (00,01,10,11), the conditional reverse means are 41, 43, 43, 44. Their mean is 42.75. The [symbolic receipt](norm9475.symbolic.json) covers all four assignments, 15 remaining HMR sign variables, three temporary AND erasures, and the external phase flag on every input. The [direct interface run](norm9475.interface.json) separately executed both values of the phase flag and matched the [cube3 output hashes](clean.interface.json).

## Verification

- [Native KMB](verified.native.json) passed with zero failures, 36 qubits, 22,332 operations, reaction depth 1,361 and mean 1,449.2498085178902 products. The official Kickmix reader [round-tripped](verified.roundtrip.log) all 204,001 binary bytes.
- [Exact domain check](verified/output/domain.json) found zero selector, phase and carry mismatches. The minimum slack is 61,689,477 ticks of 2^-64 turns at x = 1,081,836. The largest error divided by tolerance is 0.9992410086476144 at x = 183.
- [Whole-oracle sign proof](verified/output/measurement_proof.json) checked eight disjoint batches and all eight overflow cases. For the new interval the checker exhausts the two controls and injects the later measurement at its actual HMR site. All 1,237 static measurement sites are accounted for. The sign residual is zero, every input is restored and scratch is clean.
- [Independent cost walk](verified/output/cost_proof.json) counts 1,357 unconditional products, 142 at probability 1/2, 78 at probability 1/4 and 14 at probability 1/8. This sums to 1,449.25. Adding 235.52142132624988 rotation equivalents and 0.25 for the direct T yields the expected score above.
- [Rewrite proof](verified/output/affine_proof.json) checked six inherited affine equalities on all inputs. [Edge checks](verified/output/edges.json) cover 291 inputs with eight measurement seeds.

## Search evidence and limits

The search enumerated 30 five-slot, five-switch subnetworks and 554 six-slot, seven-switch subnetworks. Matching and mirroring them produced 74,038 candidate network rows across two grouping families. For each boundary a GF(2) solver searched for switch-difference parities whose product selects the leading pair on chosen classes and vanishes on all others. Pairing complementary masks produced four usable boundaries at 2, 6, 7 and 8. A separate local walk attempted 5,377,024 changes to legal networks and found no fifth boundary. Among 6,204 rows admitting the compressed control space, 130 pairs of distinct signatures met the four-boundary condition. The mixed helper came from linear elimination on these records in both the partial and final wire orders.

| Generator patch | NORM | Full-domain local score |
|---|---:|---:|
| [One boundary](pair3.patch) | 96.5 | 60,723.268918 |
| [Two boundaries](pair39.patch) | 96 | 60,705.865515 |
| [Three boundaries](pair3x.patch) | 95.5 | 60,687.619100 |
| [Four boundaries](pair4x.patch) | 95 | 60,669.598581 |
| [Compressed controls](cond.patch) | 94.9375 | 60,667.401048 |
| [Shared parity](norm9475.patch) | 94.75 | 60,660.764274 |

The four-boundary 95-product fallback works with the original optional proof script. The compressed versions need the proof-only extension for their coupled measurement outcomes. Restricted SAT tests of rank-one linear updates on the two earlier near-miss layouts gave 20 unsatisfiable and four budget-limited results. These tests do not establish minimal switch counts or a global lower bound.

## Reproduction and immutable hashes

Run `.\replay.ps1` in this directory for a fresh local build, native round trip, interface checks and exhaustive proofs. `.\replay.ps1 -Quick` retains the exhaustive NORM check and the native full-domain run and omits the slower whole-oracle proof. The launcher expects the existing project guard and QHDL scripts at their original locations. It uses a fresh subdirectory and removes its generated circuits. The standalone package has its own build instructions in [README.md](verified/README.md).

The selected network and sign equations are saved in [pair4x.json](pair4x.json), [compressed_spec.json](compressed_spec.json) and [helper_plan.json](helper_plan.json). The emitter can regenerate the actual patch without a search. The preserved search code covers the network bank, complementary masks, partial-coordinate solver and mixed parity selection. The separate [results checker](results.py) joins the proof and local native receipts and checks every other stage's cost against cube3.

| Artifact | SHA-256 |
|---|---|
| Pinned cube3 source | `005a29b318bf9780bb79b08c41bb7f31cd36131426a1d26397eaeb2160367658` |
| New source package | `64d51a87571d35b2a841289a4a453fed1f703653b0c37fdfb7b8fd1e1855f579` |
| KMB | `c3189a6097e49ae9b477ebfb75ca8846391a5df9056715d295e2d8cc105266f6` |
| KMX | `d541aadd80dd3e530f76701d1f5f075dfc2688ea77454b41b534ce71baf7cae3` |


