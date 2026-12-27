# Local official results

**All three salts passed** on the same KMB. The mean score was **62,513.671672956**, a reduction of **324.028515** from the #41 three-salt mean. The worst run scored **62,513.688135810**. All three missed 61,500, 60,000 and the supplied 58,597.44 benchmark.

| Salt | Shots | Mean products | Score | Seconds | Peak process RSS in KiB |
|---|---:|---:|---:|---:|---:|
| Empty | 200,540,928 | 1501.499238385 | 62,513.662654089 | 500.3 | 521,520 |
| wave11-q36-A | 200,540,928 | 1501.499282132 | 62,513.664228970 | 918.4 | 522,048 |
| wave11-q36-B | 200,540,928 | 1501.499946210 | 62,513.688135810 | 543.3 | 522,364 |

Each serial invocation used the unmodified Google verifier in WSL under the project interpreter. The verifier ran with two workers pinned to CPUs 10 and 12, 64 shots per legal input and batches of 5,376. The launcher and each descendant inherited a 960 MiB virtual address limit. GNU time reports the peak for a process. The three receipts cover 601,622,784 simulated shots. This is local verification with no upload.

| Artifact | SHA-256 |
|---|---|
| KMB | 08ea6587d8c15357819843f31e74efb04744ab71beddb19a836685fc1db57f8c |
| KMX | b75c87a00d2dcd61d6902d8334c00b5eeec012496dc75650ff61a153f86f6fdc |
| Source archive | d656ff1d0787963554fa9ffd0c3fc75019b8b5d2d4c821ec21343531bbb8a090 |
| Official verifier | ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a |
| Kickmix | c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e |

Independent Windows and WSL builds from the source archive reproduced both final files, the unsimplified parent and the stage ledger byte for byte. The evidence includes the raw official JSON, commands, timing, empty stderr files where applicable, all-input checks, sign proof, experimental logs and rebuild receipts.

# Wave 11 continued-root inverse square root

The new circuit keeps 36 qubits, seven variable divisor digits, a 24-wire MAIN field and 33 arbitrary rotations. Its **analytical score is 62,513.690072233**. The all-input vqk screen scored **62,513.698080015** with zero failures. The new implementation saves 8.5 expected product gates and two direct T gates relative to #41, worth 324 points in expectation. The 61,500, 60,000 and 58,597.44 milestones remain open.

## Stage ledger

Entries separate forward and reverse expected Toffoli-like gates. As in the supplied #41 ledger, END's entire round trip is in its forward column. Scaling here includes the FOLD_K reverse operations. Coarse rotations in the prefix and scale system are counted separately from products. V30 stage cuts are estimates from the supplied FORENSICS.md.

| Stage | #41 | Wave 11 | V30 estimate | Wave 11 total | Gap to V30 |
|---|---:|---:|---:|---:|---:|
| NORM | 51 / 43.25 | 51 / 43.25 | 46 / 37.78125 | 94.25 | 10.46875 |
| ROOT | 35 / 35 | 35 / 35 | 35 / 35 | 70 | 0 |
| CENTRE | 9 / 9 | 9 / 9 | 9 / 9 | 18 | 0 |
| DIV1 including residue | 150 / 182.5 | 150 / 182.5 | 150 / 182.5 | 332.5 | 0 |
| DIV2 including residue | 122 / 132 | 122 / 132 | 121 / 120 | 254 | 13 |
| Higher order | 59 / 77.75 | 59 / 77.25 | 56 / 64 | 136.25 | 16.25 |
| MAIN | 188 / 240.5 | 188 / 240.5 | 185 / 212.375 | 428.5 | 31.125 |
| END and scale | 160 / 16 | 151 / 17 | 126 / 0 | 168 | 42 |
| **Directional totals** | **774 / 736** | **765 / 736.5** | **728 / 660.65625** | **1,501.5** | **112.84375** |

The KMX contains 1,594 static products. Of these, 1,420 are unconditional, 152 fire with probability 1/2 and 22 with probability 1/4. The independent stream counter enumerates the local support of classical guards. The 33 rotations on q18, q19, q24 and q26 add 234.491390895356 Toffoli equivalents. Two direct T gates add 0.5. At these prices a further reduction greater than 69.824724 expected products would break 60,000. Beating the supplied V30 draw requires more than 108.784724.

## Small-input construction

NORM produces the genuine four-bit exponent for every input. ROOT, CENTRE, DIV1 and the DIV2 arithmetic are identical to the #41 source. After DIV2, the exponent-ten branch instead enters the phase dispatch at eight. The offset is paid in exact eighth turns. Each entry below is regenerated from the integer reference, the continued-root approximation and MAIN. There is no imported lookup table.

| x | Original Q | Original P | Recomputed Q | Recomputed P | Offset in eighths | Integer slack |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 261123 | 128 | 261121 | 6 | 961565037103 |
| 2 | 181 | 177723 | 154 | -4199 | 4 | 774839627290 |
| 3 | 221 | -61353 | 158 | 151737 | 3 | 568963802379 |

The offset puts the residual target in the scale-eight interval. For residual g in units of 2^-64 turn, the initial Q estimate is floor(2^69 / g). The solver in exception.py inverts the approximate main quotient and searches nearby P for a sign-preserving 20-bit corrected numerator. At x = 1 it excludes the three encodings already used by the same normalized mantissa at x = 4, 16 and 64. This is a new post-division computation. It needs no special case inside the root.

The existing low-bit Gray mask already gives the desired first point. Two independent parity tests distinguish the other two points under the high marker. The generator enumerates parity masks that give the same answer on both sides of each change. The controlled product fans out to the changed quotient and divisor bits through CNOTs, then its phase is erased using the unchanged parity. The reverse sequence pays two products to reverse the two changes. The high marker pays six eighths, and the two products apply corrections of minus two and minus three eighths.

## Dispatch and class recovery

The phase word now needs exponents zero through nine. For output residue r modulo four the high shift is floor((k + 3 - r)/4). Only residue zero can need a shift of three. Residues one, two and three use a shared product on adjacent differences for two successive output bits. The older two-residue four-way switch now runs on one residue. The lowest cyclic copies keep the #41 orientation. The full-domain numerical check compares every one of the emitted arbitrary-phase masks.

The eighth-turn indicator equals [16 <= x < 64] XOR [x <= 7]. The three summands in its prefix form are already present in NORM during construction of the last pair flag. The quarter-turn indicator is [4 <= x <= 15], available in the exponent code before measurement. The half-turn word bit is zero. Applying the first two phases in place saves one product and three direct T gates relative to the intermediate dispatch. The small-input offset itself adds one direct T gate.

For the pre-MAIN decoder, the feature distinguishing x > 3 on the short branch also participates in the large quadratic classifier. The search in newproj.py retains every affine column and projects only the quadratic part onto 22 coordinates. On the full 255-input saturated branch both large classifiers factor into eight products each. On the 63-input branch only one low-bit classifier remains at END. The second low bit of eight and nine is zero. Resaturation of that bit uses a CNOT.

| END component | #41 | Wave 11 |
|---|---:|---:|
| Forward high digits | 8 | 8 |
| Class recovery | 15 | 13 |
| Phase routing | 118 | 110 |
| Resaturation | 2 | 1 |
| Reverse high digits | 15 | 15 |
| FOLD_K including the exceptional recoding | 2 / 16 | 4 / 17 |
| **Total** | **176** | **168** |

The encoder and reverse cost remain material. Simply omitting either would leave a wrong arithmetic state or an unpaid measurement sign.

## Higher-order adjoint

The five additions cost 46 / 51. The signed lift costs 13 / 17.75. The carry reconstruction costs 0 / 8.5. In the lift, the upper output already contains the first hidden product after stripping its affine terms. The other output is measured on inverse exit. Its hidden second product now needs reconstruction only on the active half of outcomes. CZ and conditional erasure settle the phase while the first product is still live.

The independent signed-sum experiment checks the two low residue bits and the other non-parity bits of the ten-bit accumulator on all 4,096 top words. All 120 orders of the five existing strings were evaluated with a constant recentering per prefix and a modulo-1024 finish. The best sum of accumulator widths is 47, with widths 9, 9, 9, 10, 10, as in the released order. This width metric does not price all possible fused additions. The sign-preserving domain has 523,267 candidate words. Four folded high bits, bit seven and carry parity leave four conflicting keys before the lift and five after. Five folded bits remove those conflicts. The final decoder matches every reachable input. The three exceptional hypothetical quotients in verify_logic.py remain unreachable.

## Experiments and limits

* **Normalization.** The binary 16, 8, 4, 2 bit barrel passes each of 132 supported one-hot inputs and its inverse in all 24 stage orders. The four sets of pair moves have lengths 3, 7, 9 and 10. Even with exponent extraction supplied, this direct reversible construction costs 58 products per direction for the two lanes. The retained network uses 32 forward and 34 reverse switches. The binary experiment gives no general lower bound on normalization.
* **Scale parking.** With one low dividend flip and one low corrected-numerator flip, all six assignments to the three high classes passed the numerical LP at arithmetic bias -3. Each still needs the second marker between the two flips. On the 255 saturated inputs the first flip alone leaves 15 or 51 repeated dividend/divisor keys depending on the assignment. The marker separates them. With three saturated wires plus that marker, FIVE would need another wire under the tested schedule. Parking both bits on the dividend gave negative free-intercept and fixed-intercept margins in all 24 tests across biases -3 through -6. These are arithmetic screens. No saving from a missing live marker is booked.
* **DIV2.** Raw divider builds with four, three and two exponent wires were tested on 65,536 inputs each. Their reverse prices including residue, before the final affine pass, were 133, 127.5 and 127. The six-product low-digit restoration remains in each. The corresponding change in bank size by itself buys at most six in this test. A simpler terminal carry with positive LP margin of 34,070,421 costs 239.478473 rotation equivalents, about five more than the chosen arithmetic. Removing one product from the last row cannot compensate.
* **MAIN.** Prefix, full rows and tail cost 39 / 44.75, 112 / 152 and 37 / 43.75. I tested widths 22 through 26 on 45,566 distinct prefix states covering the complete legal domain. Width 22 gives four entering work wires but the first frame requires degree six with the six-high-bit divisor prefix and one accumulator bit. Its final frame needs all seven divisor bits and degree five. At width 24 the three difference frames need degree four with four high divisor bits. The two wider fields leave at most one clean work wire. The search does not establish optimality of the 24-bit prefix.
* **Inverse carries.** The regular row on two through seven wires costs 12.25, 10.25, 9.5, 9, 8.5 and 8. Each case was tested on all 262,144 assignments with a sampled measurement plan per assignment. A separate search allowed earlier carry placements and deferred phase payments. The four-wire schedule only gives a net saving if the extra sign can be retired and recovered cheaply. The full-domain sign search found 191 keys for the seven divisor bits and w20. Among nonzero linear combinations of w20, w21 and w22, only w20 preserves the ability to reconstruct all three with the divisor. A direct linear reduction of the eight key bits leaves at least ten conflicting pairs.
* **Changing the sign coordinates.** For a reversible shear x -> x XOR a L(x) M(x) with invariant affine controls, dropping a direction after the shear must match keys along one of two directions. All 32,385 pairs failed the local compatibility test. With two independent update directions, a matching-capacity screen left 130 of 680,085 cross-coset choices and 65 of 10,795 in-plane choices. The two-product search tested all six ordered bases for each survivor, 1,170 trials in total. None yielded a feasible projection. The implementation also recovered 128 synthetic positive controls. This excludes the tested coordinate changes for w21 on these keys. A larger reversible decoder or different signals could behave differently.
* **Calibration.** The arithmetic screens tested 237 individual DIV2 and MAIN carry substitutions, alternate scale codes, arithmetic biases and phase padding. Negative LP bounds may reject a variant as soon as a subset is infeasible. The final router was refitted against all 3,133,452 legal inputs with HiGHS and exact integer separation. Both the free and zero-intercept fits gave 71,998,893 units of slack after rounding. Dropping the lowest rotation gave -14,212,690 and -14,856,490 respectively. The 34 tight input indices give a full-rank system and reproduce the chosen solution by rational elimination. The minimum integer margin occurs at x = 698. The worst error ratio is 0.999114167636 at x = 183. The witness stores no angles.

## Verification and provenance

The original #41 archive matched SHA-256 ce8ca8c830dba66cedb3217114d085f72266deff7d766a062d4cbda84bcfe87f. A clean rebuild matched its expected files. All new circuit logic is generated from the Apache-2.0 tree, including the inherited credited arithmetic. The public mathematical description and forensic comparison were used for concepts and stage targets only. No competing netlist, phase table or higher-order table was imported.

The official Kickmix reader reproduced the portable writer's KMB bytes. The sampled QHDL comparison against the generated unsimplified parent covered the legal inputs in four disjoint batches, with zero and two random outcome plans per batch. There were no changed conditioned targets, skipped targets or uncovered targets. Independently, the structural proof checked all 1,276 measurement signs, 97 conditioned intervals and 236 assignments to their external outcome bits. Every local sign coefficient vanished and every branch rejoined, with correct input restoration and clean scratch. The separate numerical comparison found zero mask or phase mismatches. All six affine substitutions were certified on every legal input. The evidence archive includes the verifier receipts and isolated rebuild logs. No Kaggle upload was made.

## Additional two-digit parking test

I also let each of the three high classes apply its own permutation of the two lowest dividend bits, keeping class seven fixed. The saturated code must distinguish x, 4x and their further legal powers-of-four relatives when the normalized mantissa is identical. Removing duplicate assignments on unused symbols and excluding collisions left 24 distinct admissible mappings on the 255 affected inputs. For arithmetic biases -3 through -6 all 96 free-intercept LPs already had negative margins on a necessary subset of 356 legal inputs. The largest numerical bound was -58,488,475,006.7 units. This screen uses the original routing and the true exponent for all inputs. It does not cover changing other digits, adding other controls or recoding the three exceptional inputs. The evidence includes research/permute.py and logs/permute.jsonl.

## Repeated carry phases

The frozen instruction stream has 174 guarded product instructions controlled by 117 distinct measurement bits. I packed the value at each of those measurements for all 3,133,452 legal inputs along the zero-outcome data path. These functions have rank 117 modulo constants over GF(2). No two are equal or complementary, so XORing duplicate signs on those raw measured functions offers no additional savings. There are already 21 instructions suppressing shorter repairs. This check is limited to the current measured functions. A different carry frame or holding a different wire could expose further reuse. The evidence includes research/repairs.py and logs/repairs.json.
