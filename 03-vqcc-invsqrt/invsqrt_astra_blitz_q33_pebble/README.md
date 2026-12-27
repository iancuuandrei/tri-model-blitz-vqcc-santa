# Narrow inverse square root compiler

This source builds the n_p = 10 phase circuit from arithmetic formulas at 32, 33, 34 and 35 physical qubits. The target of 53,000 remains open. This package is a local research result. There has been no leaderboard upload. See LICENSE, NOTICE and LICENSES for the Apache-2.0 provenance of the source and retained attributions.

## Results

The local two-thread vqk screen passed one shot for each of the 3,133,452 legal inputs for every listed build. The scores include rotation synthesis and direct T charges. No result here is an official salted score.

| Q | Expected Toffolis before gate simplification | End readout vqk | Early readout vqk |
|---|---:|---:|---:|
| 35 | 2,198.5 | 85,196.62 | 96,034.05 |
| 34 | 2,766.0 | 102,057.04 | 113,741.23 |
| 33 | 4,168.0 | 145,255.67 | 181,736.21 |
| 32 | 6,376.5 | 219,650.78 | — |

At Q35 the stages through the correction take 1,107 expected Toffolis. The best searched division and readout add 624 and 467.5 respectively. At the observed 235.68 charge for the 33 rotations and one T, the 53,000 target allows fewer than 1,278.61 Toffolis overall, leaving about 172 after correction. The division alone costs more. A change to this arithmetic or the allowed operations is necessary to reach the target within the search model. The score inequality does not exclude other architectures.

The Q35 readout with early phases leaves three carry wires but costs 483.5 Toffolis for early readout and 209 more at the end. On Q34 the second decoder and recovery costs also exceed the saved work. Q33 still has only one clean carry after early emission. The Q32 readout instead uses two changes of scale encoding and more rotations. No Q32 early-readout measurement is claimed.

## Checks

    python -B checks.py

This exercises the no-clean-wire adders over all operands up to nine target bits, validates the regenerated prefix formulas on their care sets, checks the first collision boundary and compares the compact phase router with the direct expression.

## Rebuild

Extract the source into an empty directory. Use Python 3.13 with the packages in requirements.txt, which were tested in the native Windows win_gpu_venv. Run commands from the extraction directory. The generator needs no public netlist, previously generated binary, reference cache or verifier. A first run generates prefix signatures under tmp by evaluating the arithmetic on all 3,133,452 legal inputs. It does this in batches. The 25,000-case preflight compares the phase and the complete uncomputed data state. The independent Python encoder writes the binary directly, using exact dyadic angles.

    python -B release.py 35
    python -B release.py 34 33 32
    python -B release.py --stream 35 34 33

The files are finalQ/invsqrt.kmx and finalQ/invsqrt.kmb for the optimized end-of-division route and earlyQ/invsqrt.kmx and earlyQ/invsqrt.kmb for the early route, with Q replaced by the width. The raw before-simplification circuit is parent.kmx. The release driver checks expected.json and the CaDiCaL interval coloring. For a fresh optimization of the discrete register graph, run the following in a separate clean extraction.

    python -B release.py --solve 35 34 33 32

The finite scheduling model is exact within its emitted variant set. It gives no global optimality guarantee for inverse square root or for arbitrary reversible implementations. The input data and compiled programs for the bounded search are in analysis and vendor. The graph costs in analysis/planQ.json are twice the expected Toffolis. Selected edges and totals are in expected Toffolis. The selection objective has a deterministic tie break. The frontend is fixed per width. The early-phase experiment uses the layouts in analysis/stream_layouts.json and is reported separately. The solver objective does not compare the different rotation counts of the early and late readouts.

## Implementation

* states.py derives the reachable divisor, residue and sign patterns. functions.py regenerates the small exact product programs with CaDiCaL using the included counterexample-guided encoder. The Python program searches one product count at a time for the listed predicates. Larger functions use deterministic partial Reed-Muller completions and the reversible change-of-basis candidates in basis.py. The logic synthesis search over these larger functions is heuristic.
* lower.py implements an in-place thermometer normalizer for the smallest widths, an exchange for the cubic magnitude, and a reversible parity identity. After the first square row the T low bit appears once in the accumulator parity. It can be recovered after row six. Two shifted additions use the same borrowed suffix V. Subtracting 4 + 16V from C + 4 + 16V cancels the borrowed bits and the lift bias. The 33-wire variant uses an adder with no clean carry. The 32-wire one uses a single retained low carry and a separate high lift.
* scale.py parks the high scale classes in the low two bits of P. The three stored flags equal min(k,7). Where those flags saturate, partial Boolean functions on x from 1 through 255 recover k. The inverse repays the measured class indicators and restores all four original normalization flags.
* carry.py solves the checkpoint partition with a CP-SAT path through the carry chain. Block interiors are reconstructed under the measurement outcome with probability one half. When no such partition fits, it enumerates a sparse single-placement schedule for supported lengths, removing simultaneous carries from high to low. An operand prefix can instead hold a destructive carry followed by a clean suffix. Every selected game is replayed by the emitted inverse. One product controlled by an independent HMR costs one half in this model.
* mainstage.py and optimizer.py choose the aperture of the leading signed remainder, separate forward and reverse sign lifetimes, and register exchanges. A vertex at the end of the division specifies the surviving low quotient prefix and a seven-bit mask of live divisor bits. A move can load the next quotient digit, replace a divisor bit in place, or measure and later reconstruct a divisor bit. Only exact care-set functions with the chosen support of at most nine inputs are admitted for these moves. Divisor drops in this graph begin at prefix length 23. Terminal states retain the lowest one, two or three divisor bits. CP-SAT chooses a path and an independent dynamic program checks the optimal cost. The compiler fails if emitted stage costs differ from that optimum.
* In early_phase.py the highest six variable positions and the implicit one are emitted as a group at the first cut where all are available under shifts of zero through ten. This is just after t = 2. A wrapped and an unwrapped pulse occupy disjoint scale classes, so their weights can be combined on the high readout and the low part emitted later. The high temporary code is undone and the remaining stored signs above b20 are measured. In this coordinate convention b1 is the least significant quotient digit. With no change to the representation, b20 cannot be recovered from b19 and all seven divisor bits on the reachable set. Early emission leaves three, two and one free wires at widths 35, 34 and 33. At 33 it does not meet the two-wire scratch goal. The small signature check can be rerun with python -B states.py.
* router.py implements a 26-position reflection with an explicit one, or a 25-position reflection with a virtual one. compact_phase.py uses the unused scale codes 11 through 15 for conditional phase differences when no clean target remains. Each change of flag encoding is undone.
* liveness.py splits intervals at unconditional HMRs. It permits each such HMR to move up to the preceding use, with other gate order fixed. Only the initial and final input locations are pinned. A maximum-overlap clique is a lower bound. CaDiCaL solves the coloring and checks a witness at the first feasible width. The model conservatively reserves any final unmeasured span and does not infer extra zeros by semantic simulation.
* The fixed angles come from the earlier Apache-2.0 local Q36 generator, as do several arithmetic modules and formula files. The fitted angle and reconstruction scripts are included. Optional angle refitting needs SciPy and HiGHS. It is not part of the default build.

## Independent tests

The checks below use the original local competition files and separate test utilities. The project root defaults to /mnt/d/tri-model-blitz/04-google-quantum-vqcc. Set VQCC_BASE to change it while retaining the sibling 00-alphaevolve-arena tree. The WSL scripts bound address space and use at most two vqk threads. Run the scripts sequentially.

    bash sweep.sh final35 final34 final33 final32 early35 early34 early33
    bash proof.sh final35

check.sh compares the in-tree encoder to unmodified Kickmix and checks a binary round trip. vqk checks one transcript per legal x. The qhdl comparison is between parent.kmx and invsqrt.kmx and is an equivalence screen. branches.py separately checks the restricted measurement grammar, conditional interval rejoining and sign-phase repayment over the full domain. These checks do not replace the salted Google verifier.

certify.py requires a matching independently rebuilt folder, complete PASS records, a qhdl equivalence report, and a vqk score below 58,597. It invokes the SHA-pinned, unmodified verifier with two workers, three distinct salts and 64 shots per input. The supplied builds did not meet that score condition and have no salted verifier result.

The evidence distribution includes results.json, per-circuit build and verification records, and a source-only archive. bundle.py is run from that workspace after validation. replay.py checks the source archive in a newly created subdirectory. Do not mix output files from earlier generator revisions with a fresh extraction.
