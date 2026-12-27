# Short-divisor inverse square root at 35 and 34 qubits

**Best all-input vqk score of 74,334.22 on 35 qubits.** Both widths work with a 24-bit field and two free carry wires at MAIN. The best result misses 58,597.44 by 15,736.78. The official three-salt condition was not reached. No submission was uploaded.

## Measured results

| Build | Q | Expected Toffolis | vqk mean | Rotation equivalent | vqk score | Gap to 58,597.44 |
|---|---:|---:|---:|---:|---:|---:|
| [Continued root m=6](q35/vqk.json) | 35 | 1,887.0 | 1,887.008422 | 236.576429 | 74,334.219782 | +15,736.779782 |
| [Continued root m=5](q34/vqk.json) | 34 | 2,386.0 | 2,385.998463 | 238.920535 | 89,255.745915 | +30,658.305915 |
| [Direct m=6](d35/vqk.json) | 35 | 2,030.5 | 2,030.504764 | 243.135807 | 79,586.169974 | +20,988.729974 |

Each row uses all 3,133,452 legal inputs with one shot per input and two threads. Every row has zero failures. Dynamic counts vary with measurement outcomes. Each score includes one direct T worth 0.25 Toffoli equivalents. The reference score is the one supplied in the task.

## Where the gates went

| Stage | m=6 continued | m=5 continued | m=6 direct |
|---|---:|---:|---:|
| Front | 165.5 | 149.5 | 165.5 |
| DIV1 | 403.0 | 442.5 | 238.5 |
| DIV2 | 253.0 | 240.5 | 253.0 |
| FOLD_K | 28.0 | 27.0 | 27.0 |
| HO | 439.0 | 968.5 | 748.0 |
| MAIN | 392.5 | 352.0 | 392.5 |
| END | 206.0 | 206.0 | 206.0 |

The six-bit direct divider saves 164.5 Toffolis at DIV1 against the optimized continued-root version. Its higher-order correction costs 309 more. The five-bit continued root saves one qubit but increases the cost of the higher-order correction by 529.5 Toffolis. This tradeoff dominates the shorter adders.

The five-bit direct alternative with DIV1 cut 5, DIV2 cut 2, four output fractional bits in the scaled front end, L=8 and one correction guard bit was screened and rejected. The arithmetic model costs 1,530.5 Toffolis for HO alone. Its 33-signal LP upper estimate even with a free phase offset is -9,930,943,393.45 units. The 32- and 31-signal tests were also negative. This is a result for the specified polynomial and cuts. There is no verified score for that alternative.

### Cost required at the measured rotation prices

| Goal | Q35 allowed Toffolis | Q35 reduction needed | Q34 allowed Toffolis | Q34 reduction needed |
|---|---:|---:|---:|---:|
| 62,965 | 1,562.174 | 324.826 | 1,612.741 | 773.259 |
| 58,597.44 | 1,437.386 | 449.614 | 1,484.284 | 901.716 |
| 57,500 | 1,406.031 | 480.969 | 1,452.006 | 933.994 |
| 54,000 | 1,306.031 | 580.969 | 1,349.065 | 1,036.935 |

At fixed angles the best Q35 circuit needs a reduction of more than 449 expected Toffolis to beat 58,597.44. The complete correction in that build costs only 439. A record would require changes outside the correction too.

## Exact normalization and residuals

Let a = 2^(9−m) d and delta = n − a². The binomial series is in epsilon = delta / a². The factor 16 in the original ratio only normalizes the m=7 center. The largest literal and normalized ratios are positive and occur at the same x for each m.

| m | Q range for the root | x | d | delta | Max abs(delta / (16 d²)) | Max abs(epsilon) |
|---|---|---:|---:|---:|---:|---:|
| 6 | 64–127 | 1,081,599 | 129 | 16575 | 5525/88752 | 5525/355008 |
| 5 | 32–63 | 1,115,135 | 65 | 33535 | 6707/13520 | 6707/216320 |

| Method | m | Quadratic / tolerance | Cubic / tolerance | Quartic / tolerance | Fifth / tolerance |
|---|---:|---:|---:|---:|---:|
| DD | 6 | 1523.84027812 | 19.76297608 | 0.26912531 | 0.00376956 |
| CR | 6 | 1008.18556577 | 7.81539198 | 0.06058443 | 0.00046965 |
| DD | 5 | 6048.03683905 | 156.26611455 | 4.23940101 | 0.11829834 |
| CR | 5 | 3970.93869822 | 61.09136459 | 0.93986715 | 0.01445949 |

DD expands (1+epsilon)^(-1/2). CR uses the geometric series in (a−sqrt(n))/a, whose absolute maximum is 1/(2^(m+1)+1). These entries compare individual dimensionless terms with 2^-24. Full signed rational extrema, exact powers and weighted terms are in [residuals.json](analysis/residuals.json). The emitted arithmetic uses parity-polynomial coefficients and a separately verified carry lift.

## Q35 continued root

| Stage | Entry wires | Peak | Forward | Reverse |
|---|---:|---:|---:|---:|
| NORM | 22 | 34 | 51.0 | 44.5 |
| ROOT | 26 | 34 | 27.0 | 27.0 |
| CENTRE | 26 | 35 | 8.0 | 8.0 |
| DIV1 | 26 | 35 | 164.0 | 216.0 |
| DIV1_REC | 32 | 33 | 0.0 | 23.0 |
| DIV2 | 29 | 35 | 118.0 | 129.0 |
| DIV2_REC | 32 | 32 | 0.0 | 6.0 |
| FOLD_K | 30 | 33 | 3.0 | 25.0 |
| HO_LOW | 29 | 35 | 107.0 | 154.0 |
| LIFT_8 | 30 | 35 | 45.0 | 50.0 |
| LIFT_TOP | 31 | 35 | 7.0 | 8.0 |
| REC_13 | 31 | 35 | 0.0 | 68.0 |
| MAIN_PREFIX | 30 | 35 | 40.0 | 48.0 |
| MAIN_FULL | 33 | 35 | 105.0 | 137.5 |
| MAIN_TAIL | 33 | 35 | 29.0 | 33.0 |
| END | 33 | 35 | 206.0 | 0.0 |

Endpoint subcosts are digits 16.0, class 21.0, rotations 144.0, unclass 6.0, undigits 19.0.

Actual correction range 0 through 8128, first carry 0 through 32. The lift proof covers 1,040,456 even inputs with representable output, including values outside the actual front-end image.

The folded sign and exit tests on the divisor and top-bit keys give the following results. A conflict excludes that particular decision rule. An absence of conflicts establishes a truth table only. The 24-bit schedule was compiled and checked.

| Field | Implicit digits | Available work wires | Conflicting stage keys |
|---:|---:|---:|---:|
| 22 | 5 | 4 | 10 |
| 23 | 4 | 3 | 0 |
| 24 | 3 | 2 | 0 |
| 25 | 2 | 1 | 0 |

The [measurement proof](q35/measurement_proof.json) checks 1,515 measurements and 186 classically controlled intervals. Independent outcomes enter as sign coefficients. Each conditional interval is checked in both branches, with internal outcomes settled locally and identical outgoing data. The fixed unconditional sign is included in the integer phase calculation.

The [rational certificate](q35/angle_proof_check.json) proves the exact integer margin 52,658,550 in units of 2^-64 turns for these 33 rotation signals. Its bound permits a free constant and complements. A unimodular observation minor bounds modular wrapping. For each of the 33 signals, fixing its angle to either adjacent T-grid endpoint gives a negative bound. This rules out keeping only 32 or 31 of these observations. Different arithmetic and routing can change the basis. Worst tolerance use is 0.999479752414 at x=118.

KMB SHA-256 `4aa99b7f8d4fe9040537caa23bc4a9d5ad19ee3e0c500e19b11aed8d479002fd`

## Q34 continued root

| Stage | Entry wires | Peak | Forward | Reverse |
|---|---:|---:|---:|---:|
| NORM | 22 | 34 | 51.0 | 44.5 |
| ROOT | 26 | 33 | 20.0 | 20.0 |
| CENTRE | 26 | 34 | 7.0 | 7.0 |
| DIV1 | 26 | 34 | 172.0 | 247.5 |
| DIV1_REC | 32 | 33 | 0.0 | 23.0 |
| DIV2 | 29 | 34 | 110.0 | 125.5 |
| DIV2_REC | 32 | 32 | 0.0 | 5.0 |
| FOLD_K | 30 | 33 | 3.0 | 24.0 |
| HO_LOW | 29 | 34 | 172.0 | 305.5 |
| LIFT_7 | 30 | 34 | 90.0 | 102.5 |
| LIFT_11 | 31 | 34 | 36.0 | 52.5 |
| LIFT_TOP | 32 | 34 | 6.0 | 9.5 |
| REC_15 | 32 | 34 | 0.0 | 60.0 |
| REC_11 | 31 | 34 | 0.0 | 134.5 |
| MAIN_PREFIX | 30 | 34 | 35.0 | 39.5 |
| MAIN_FULL | 32 | 34 | 96.0 | 136.0 |
| MAIN_TAIL | 32 | 34 | 20.0 | 25.5 |
| END | 32 | 34 | 206.0 | 0.0 |

Endpoint subcosts are digits 16.0, class 21.0, rotations 144.0, unclass 6.0, undigits 19.0.

Actual correction range 0 through 32265, first carry 0 through 252. The lift proof covers 2,064,897 even inputs with representable output, including values outside the actual front-end image.

The folded sign and exit tests on the divisor and top-bit keys give the following results. A conflict excludes that particular decision rule. An absence of conflicts establishes a truth table only. The 24-bit schedule was compiled and checked.

| Field | Implicit digits | Available work wires | Conflicting stage keys |
|---:|---:|---:|---:|
| 22 | 5 | 4 | 48 |
| 23 | 4 | 3 | 5 |
| 24 | 3 | 2 | 0 |
| 25 | 2 | 1 | 0 |

The [measurement proof](q34/measurement_proof.json) checks 1,787 measurements and 194 classically controlled intervals. Independent outcomes enter as sign coefficients. Each conditional interval is checked in both branches, with internal outcomes settled locally and identical outgoing data. The fixed unconditional sign is included in the integer phase calculation.

The [rational certificate](q34/angle_proof_check.json) proves the exact integer margin 37,045,173 in units of 2^-64 turns for these 33 rotation signals. Its bound permits a free constant and complements. A unimodular observation minor bounds modular wrapping. For each of the 33 signals, fixing its angle to either adjacent T-grid endpoint gives a negative bound. This rules out keeping only 32 or 31 of these observations. Different arithmetic and routing can change the basis. Worst tolerance use is 0.999503680097 at x=217.

KMB SHA-256 `3860913afb3574efcca78f1825a133380b7b664a79cad168b89fefe0a14741c5`

## Q35 direct division

| Stage | Entry wires | Peak | Forward | Reverse |
|---|---:|---:|---:|---:|
| NORM | 22 | 34 | 51.0 | 44.5 |
| ROOT | 26 | 34 | 27.0 | 27.0 |
| CENTRE | 26 | 35 | 8.0 | 8.0 |
| DIV1 | 26 | 35 | 114.0 | 118.5 |
| DIV1_REC | 32 | 32 | 0.0 | 6.0 |
| DIV2 | 30 | 35 | 118.0 | 129.0 |
| DIV2_REC | 32 | 32 | 0.0 | 6.0 |
| FOLD_K | 30 | 33 | 3.0 | 24.0 |
| HO_LOW | 29 | 35 | 158.0 | 208.5 |
| LIFT_7 | 30 | 35 | 77.0 | 79.5 |
| LIFT_10 | 31 | 35 | 36.0 | 40.0 |
| LIFT_TOP | 32 | 35 | 6.0 | 7.0 |
| REC_14 | 32 | 35 | 0.0 | 50.5 |
| REC_10 | 31 | 35 | 0.0 | 85.5 |
| MAIN_PREFIX | 30 | 35 | 40.0 | 48.0 |
| MAIN_FULL | 33 | 35 | 105.0 | 137.5 |
| MAIN_TAIL | 33 | 35 | 29.0 | 33.0 |
| END | 33 | 35 | 206.0 | 0.0 |

Endpoint subcosts are digits 16.0, class 21.0, rotations 144.0, unclass 6.0, undigits 19.0.

Actual correction range 0 through 12160, first carry 0 through 95. The lift proof covers 1,040,456 even inputs with representable output, including values outside the actual front-end image.

The folded sign and exit tests on the divisor and top-bit keys give the following results. A conflict excludes that particular decision rule. An absence of conflicts establishes a truth table only. The 24-bit schedule was compiled and checked.

| Field | Implicit digits | Available work wires | Conflicting stage keys |
|---:|---:|---:|---:|
| 22 | 5 | 4 | 10 |
| 23 | 4 | 3 | 0 |
| 24 | 3 | 2 | 0 |
| 25 | 2 | 1 | 0 |

The [measurement proof](d35/measurement_proof.json) checks 1,606 measurements and 167 classically controlled intervals. Independent outcomes enter as sign coefficients. Each conditional interval is checked in both branches, with internal outcomes settled locally and identical outgoing data. The fixed unconditional sign is included in the integer phase calculation.

The [rational certificate](d35/angle_proof_check.json) proves the exact integer margin 19,682,167 in units of 2^-64 turns for these 33 rotation signals. Its bound permits a free constant and complements. A unimodular observation minor bounds modular wrapping. For each of the 33 signals, fixing its angle to either adjacent T-grid endpoint gives a negative bound. This rules out keeping only 32 or 31 of these observations. Different arithmetic and routing can change the basis. Worst tolerance use is 0.999477185474 at x=853.

KMB SHA-256 `b7176344fc46d46c55b3214bccd91d1f45ac573d9e392b6ca6058cf9feded47b`

## Reproduction

See [BUILD.md](BUILD.md) and [the clean rebuild receipt](rebuild.json). The compiler generates both file formats directly. For each binary, Kickmix independently serialized the KMX to identical bytes. The deterministic source archive contains code and small coefficient, formula and scheduling files. All circuit files are excluded from it. The separate evidence package contains the three builds, raw receipts, arithmetic checks, rational witnesses and phase proofs. SHA256SUMS covers the outputs and archives.

The optional research archive overlays the source tree. Its C++ accelerator is compiled on Windows with g++ -std=c++17 -O3 -march=native -shared -static-libgcc -static-libstdc++ -o sieve.dll sieve.cpp. The numerical fit needs SciPy and HiGHS, the Boolean search needs PySAT. The idealized screen files refer to an early variant retaining the extra first-division digits. The selected plan files and the domain reports define the implemented integer recurrences. The fast replay uses the same integer target units and a separate C++ implementation of the arithmetic.

