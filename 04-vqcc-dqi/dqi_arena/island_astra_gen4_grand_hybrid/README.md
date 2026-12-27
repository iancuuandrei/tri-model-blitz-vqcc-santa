# DQI Gen 4 • projective Reed–Solomon decoder

The main circuit is [dqi_gen4_grand_hybrid.kmb](dqi_gen4_grand_hybrid.kmb). The unmodified local Google CLI tested 102,400 shots with its default circuit-derived seed and four workers. The [raw receipt](official_certificate.log), [build record](dqi_gen4_grand_hybrid.build.json), [second compilation](rebuild.json) and [consolidated results](results_dqi_gen4.json) identify the artifact by SHA-256. Nothing was submitted to Kaggle.

The score ratio is **28.92031257×** against the archived Google sample. Gen 4 reduced the Gen 3 score by **1.4482%**. The requested 45×–85× ratio, width of at most 1,140, and gate budget of at most 320,000 remain unmet. Ratios compare resource scores. They do not predict elapsed execution time.

| Circuit | Q | Mean Toffoli-like T | Failed shots out of 102,400 | Score | Google score / score |
|---|---:|---:|---:|---:|---:|
| [Google sample](reference.official.json) | 1,893 | 5,725,108.3821 | 0 | 24,439,463,583,672.93 | 1.00000 |
| [Gen 3](gen3.official.json) | 1,345 | 397,899 | 0 | 857,480,288,001.40 | 28.50149 |
| [Fixed pole](fixed/official_certificate.log) | 1,347 | 390,973 | 0 | 845,062,221,390.91 | 28.92031 |
| [Randomized pole](official_certificate.log) | 1,347 | 390,973 | 0 | 845,062,221,390.91 | 28.92031 |
| [Explicit cubic](cubic/official_certificate.log) | 1,532 | 414,991 | 0 | 1,160,280,350,730.93 | 21.06341 |

The benchmark is the bounded-distance decoder used in [Optimization by Decoded Quantum Interferometry](https://arxiv.org/abs/2408.08292) and [Verifiable Quantum Advantage via Optimized DQI Circuits](https://arxiv.org/abs/2510.10967). All resource numbers in this report come from local CLI receipts.

The baseline JSON files are prior local receipts. Each binary has its own verifier sample. For the main binary, Q²T is **709,384,929,957**. With zero failures the effective error bound is **0.0008660587301657926** and R is **1.1912604648115832**. The SHA-256 is `71f1a52a369be07c0eaa9a229cc2c38fafc3ea18104c5a7856a72e23e2eebcd9`.

## What changed

The compiler uses the Gen 3 continued-fraction solver, nine-point Chien transforms, linear network synthesis and live-wire allocator. The allocator already recycles measured IO wires before expanding the pool and restores register order with SWAPs. The field tensor already uses 42 Toffolis. This build implements the short norm-based cleanup from the local Omega work in the existing tower representation. It keeps the complete locator and interpolation pipeline together. The separate Omega half-size experiments do not establish an integrated 18/17 split with the same live-wire bound.

- The field inverse computes a six-bit norm, its three-bit norm and reciprocal, and two lifts. A live scaffold costs 66 gates to create and no Toffolis to erase. Erasing a standalone inverse only reconstructs the six-bit reciprocal of the norm, costing 36. A new XOR-into-accumulator implementation avoids copying out an extra full inverse.
- The forward moment filter includes the leading locator term via virtual zero padding. Early recovery selects the first nonzero low coefficient and the corresponding tail using measured multiplexers. At high pressure the final masked product is streamed one bit at a time.
- The Euclidean interpolation retains the original leading dividend and the unscaled numerator of the constant quotient coefficient. A delayed divisor can use the original leading coefficient in the child. One shear then corrects the neighboring lane. The tightest levels temporarily scale the leading slot and verify physical address restoration.
- The last position of the projective coordinate system needs special treatment. Preserving one earlier moment across this step allows the return path to obtain three correlations in one product and avoids an extra recovery pivot.

| Compiled stage | Toffoli-like gates |
|---|---:|
| Locator, restoration and measurement feedback | 187,193 |
| Normalization, numerator, parity split and lift | 33,502 |
| Pivots and Euclidean quotient | 60,456 |
| Two residue lanes, Laurent terms and gap correction | 64,788 |
| 4,094 finite root flags × 11 | 45,034 |
| **Total** | **390,973** |

The 840 input qubits are included. At interpolation, 36 locator words, 35 predecessor words and 36 moments occupy 1,284 wires. The deepest pivots reach 1,347. The interpolation and cleanup cost 158,746 gates, down by only 366 from Gen 3. At this repetition factor, reaching 45× would require at most 251,268 gates at the measured width, or at most 1,079 qubits at the measured gate count.

## Why the pole correction works

For the fixed transform write x for a nonzero support point, e for its error value, and hᵢ for the sum of e xⁱ⁺¹. Change variables to y = x/(1+x). The binary Pascal transform replaces moment i by the sum of hᵢ₊ₖ over all bitwise submasks k of 69−i. Lucas' theorem gives the contribution e xⁱ⁺¹(1+x)⁶⁹⁻ⁱ. The transform is its own inverse and uses only CNOTs.

For x different from 1 this is e yⁱ⁺¹/(1+y)⁷⁰. The pole x=1 contributes only to the last moment. When that position is occupied there are at most 34 finite errors. Their locator has already converged by the last update, whose discrepancy is zero. When there are 35 finite errors, no pole is present.

The reversed interpolation window covers transformed moments 34 through 68. The value polynomial at a finite root reads e y¹⁰³/(1+y)⁷⁰. Both e and its contribution e x⁷⁰ to the last moment are linear images of this word at the fixed point y. The circuit phases the entire last moment against the pole mask, then cancels each finite contribution against the same mask on its root flag. The other phase uses the requested finite mask. There is no preimage for y=1, so that root test is absent.

In [projective.py](projective.py), twelve X-basis measurements on clean zero wires supply a shift r independently of the input. The circuit multiplies moment i by αʳ⁽ⁱ⁺¹⁾ and rotates private copies of the classical masks by the corresponding position shift. The input masks stay unchanged. After the inverse coordinate transform it reverses the moment scaling. The exponent is taken modulo 4,095, so shift zero has two 12-bit representatives. All shots execute the same number of Toffoli-like operations. The randomization adds classical operations and linear gates. It does not change the verifier's seed.

## Consecutive pivot gaps

The [original 256-case suite](interior.json) reproduces the Gen 3 construction. [The depth suite](depth.json) places a two-pivot drop at each degree 0 through 32 at weight 35, with four cases per degree and a second pass in reverse order. For the high degrees it uses complementary Vandermonde minors with transformed weights 1/(wᵢ L′(xᵢ)²), where wᵢ=eᵢ xᵢ. The [additional 132 cases](internal_gaps.json) first force a gap in the fixed projective coordinates and then invert the transform. The [unit suite](tests.log) checks the expected row-pivot distance for those constructions.

| Full-scale gate probes | Fixed pole | Randomized pole | Explicit cubic |
|---|---:|---:|---:|
| Original 256 | 0 | 0 | 0 |
| Forward and reverse 264 | 0 | 0 | 0 |
| Inverse-mapped 132 | 64 | 0 | 0 |

Entries are failed shots. All 64 fixed-pole failures were phase errors. They remain visible in the [counterexample receipt](fixed/internal_gaps.json). The randomized version passed the 652 fixed probes. It is a probabilistic preconditioner. A bad chart is still possible, including the zero shift. This sample provides no worst-case guarantee.

For a direct arithmetic remedy, [cubic.py](cubic.py) implements the four-tap update at every eligible depth. The [alternate circuit](cubic/dqi_gen4_cubic.kmb) uses the fixed chart and handles the two missing leading terms explicitly. With four consecutive moments d, f, g, k the descending coefficients are t=1/d, s=t²f, w=t²g+s²d and z=t²k+s²f. The compiler divides these by the aligned leading terms of the active polynomial. Two flags select a linear, quadratic or cubic quotient for one convolution. Cleanup erases the dependent products in reverse order. This version passed [all 652 gap cases](cubic/probes.json) without choosing a random chart. Longer gaps, multiple singular interpolation pivots and long stretches of zero recovery coefficients are outside these tests.

## Reproduction

The generator and the generated circuits are Apache-2.0. The archive is [dqi_gen4_source.zip](dqi_gen4_source.zip) and the circuit digests are in [expected.sha256](expected.sha256). See [NOTICE](NOTICE) for provenance. Google Kickmix and the verifier are external dependencies. The source archive includes code and receipts, and excludes compiled circuits. The unchanged local Google files used by the verifier are identified in [official_sources.sha256](official_sources.sha256).

Run in Bash under WSL in this island, two levels below the project root. The environment uses the project virtual environment, sets OMP_NUM_THREADS=2, limits BLAS to one thread and keeps caches and temporary files local.

~~~bash
source environment.sh
python -m unittest discover -s tests -v
python build.py --check dqi_gen4_grand_hybrid.kmb
python build.py --variant cubic --check cubic/dqi_gen4_cubic.kmb
python build.py --variant fixed --check fixed/dqi_gen4_fixed.kmb
python "$VER" dqi_gen4_grand_hybrid.kmb --max-workers 4
~~~

For a fresh build and full ladder run `bash verify.sh rotating`. Use `bash verify.sh cubic` or `bash verify.sh fixed` to reproduce the other schedules. Each command writes to its own run directory. The CLI receives no seed, salt or shot-count override. All verifier results here are local. No private salt was available. The [audit](evidence.py) checks the delivered files, exact resource accounting and rebuild hashes, and recreates the source ZIP using fixed entry timestamps.

The initial inline rebuild command could not import the local build module. The direct script invocation in the reproduction steps supersedes it. The [first log](rebuild.initial.log) and the [successful byte and digest check](rebuild.log) are both retained.

The scaled tests compiled [15,9,7] and [63,53,11] circuits with 4,096 shots each. [Smoke tests](smoke.json) use 64 full-width shots. The [structured suite](stress.json) adds 928 shots including every weight, individual masks and forced zero prefixes. Both the position phase and the field arithmetic have independent gate tests. Multiplication is checked on all binary basis pairs and one partner per input. The inverse tests cover all 4,096 inputs including zero.
