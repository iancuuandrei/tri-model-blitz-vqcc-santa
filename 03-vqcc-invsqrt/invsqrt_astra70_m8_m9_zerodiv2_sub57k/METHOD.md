# Astra invsqrt #70 — m=8 and m=9

**The best local result was 66,282.744089 on 37 qubits.** CR8 with a quadratic correction passed all 3,133,452 legal inputs with margin 64,960,131 in units of 2⁻⁶⁴ turn. It missed the supplied #56 official mean of 61,334.677085 by 4,948.067004 points. V30 and 55,000 were also missed. No official salt runs or uploads were made.

The m=9 direct circuit eliminates DIV2 and all cubic arithmetic. Its single squared-divisor stage costs 3,393.5625 expected products. Keeping the rest of that circuit fixed, even an implementation with free access to every function of the divisor requires at least 361 products at the same non-restoring division row boundaries. The available budget is less than 274.191. These are **conditional bounds on the measured contracts**. A joint redesign, a different row state, a different phase basis, or a wider prefix is outside the proof.

## Measured results

Every row below comes from a full emitted Kickmix binary. Each passed native WSL vqk on 3,133,452 inputs, one shot per input. The separate exhaustive measurement analysis found zero uncancelled signs, restored x and clean scratch on all legal inputs. It uses the original #56 branches.py with contiguous qhdl input partitions. Q is the actual width. Products are the analytic expectations including reversible cleanup. The vqk scores include sampled conditional gate counts.

| Design | Q | R | Products | vqk score | Minimum ticks | HMR |
|---|---:|---:|---:|---:|---:|---:|
| cr8_best | 37 | 33 | 1,556 | 66,282.7441 | 64,960,131 | 1,380 |
| cr9_best | 38 | 33 | 1,561.75 | 68,219.2173 | 86,850,902 | 1,392 |
| cr8_slim | 36 | 33 | 2,094.375 | 84,051.5599 | 30,800,993 | 1,083 |
| cr9_slim | 37 | 33 | 2,078.25 | 85,685.2022 | 47,124,593 | 1,040 |
| dd9_split, two preliminary divisions | 38 | 33 | 1,671.25 | 72,410.1359 | 77,310,112 | 1,468 |
| dd9, zero DIV2 | 38 | 33 | 4,503.3125 | 179,869.8385 | 143,811,241 | 4,972 |
| dd9_r32, zero DIV2 | 38 | 32 | 4,503.3125 | 179,873.4372 | 46,972,269 | 4,972 |
| dd9_opt, optimized breakpoints | 38 | 33 | 4,564.3125 | 182,188.9643 | 143,811,241 | 5,032 |
| dd9_slim, zero DIV2 | 37 | 33 | 7,049.125 | 269,332.9588 | 143,811,241 | 6,082 |
| dd8, zero DIV2 | 37 | 33 | 6,610.875 | 253,317.7826 | 63,826,630 | 6,519 |
| dd8_slim, zero DIV2 | 36 | 33 | 11,398.875 | 418,838.6789 | 63,826,630 | 9,028 |

The full 14-circuit ledger in results.csv also includes cr8, cr9 and cr8_tuned. The slim circuits are footprint diagnostics. Their one-wire endpoint and dirty-wire arithmetic are expensive implementations, with no optimality claim. The clean rebuild reproduced both KMX and KMB bytes for all 14 cases on Windows and WSL. The best KMB SHA-256 is `c4a369d365cdcb32092863f9da7a1e6c5fe30cc2c01672e103f2f7a5c487681a`. All intermediate KMB and KMX files were removed under the mission's disk rule. The matching recipes, sources, hashes and logs are retained.

## What changed in the circuit

Normalize by n = 4ᵏ x to the interval [2²⁰,2²²), with the #56 small-input remap in the physical circuits. Set s = 2⁹⁻ᵐ, q = floor(√n/(2s)), d = 2q+1, a = sd, and Δ = n−a². The target word is Y ≈ 2³⁶/√n. MAIN evaluates a tapered version of (2²⁷+U)2ᵐ/d. The centered residual is encoded differently in CR and DD.

* CR uses z = (a−√n)/a. The exact multiplier is 1/(1−z). The retained terms are 1+z+z². DIV1 continues the root in absolute positions to expose a signed word D near 2¹⁵(a−√n). DIV2 forms P near 2²⁶ z. This last normalization by a acts on the leading term. A static substitute and proxies missing even one root bit failed the tested LP bases.
* DD uses z = (a²−n)/(2a²). The exact multiplier is (1−2z)⁻¹ᐟ² and the retained expansion is 1+z+3z²/2. The direct frontier divides −Δ by the square of the odd prefix in one tapered recurrence to obtain P near 2²⁶ z. The measured DD8 uses a small correction to its linear coefficient based on the top two signed digits. No cubic evaluation is used.
* Both paths use U near 2P+H, with H near 2P²/2²⁶ for CR or 3P²/2²⁶ for DD. The actual precision, carry bit and bias are explicit in sweep.cpp and digits70.py. Each retained pair of signed digits contributes its XOR to a triangular sum. A low accumulator, an increment and one retained parity bit replace the former cubic and carry recovery logic. The top CR8 and CR9 use respective splits B=8 and 6 with two sub-ULP columns. The carry into the high word also supplies U[0]. The discarded lowest column is affine and the next is at most quadratic over the retained high digits.
* The direct square is formed inside each trial. With v the m low bits of q, append v[m]=v[m+1]=1. Write d as the sum of (2vᵢ−1)2ⁱ for i=0…m+1. Then d² = (2ᵐ⁺²−1)² − Σᵢ>ⱼ (vᵢ XOR vⱼ) 2ⁱ⁺ʲ⁺². At trial shift h the constant is rounded, each pair at exponent h−1 enters as its own carry, and lower pairs are dropped. Thus the emitted trials differ from rounding the exact whole square. The separate mode 5 numbers describe a diagnostic whole-square divider. Only mode 6 takes circuit credit.
* Seven fractional bits give 21 live numerator and residue positions for DD9. With nine root bits and four scale bits that leaves four clean wires at Q=38. Keeping the full 22-bit d² in addition to those 21 positions and four scale bits would already require 47 wires even if q were free. The streamed construction trades that storage for 114 physical adders across 16 trials plus low-band replay. Where an adder does not fit, a borrowed bit b and the carry t give the correction (−1)ᵇ(b XOR t)+b=t, so a split adder can restore b exactly.
* Four scale wires become three before MAIN. The high scale classes XOR 1 or 2 into U on the k=8 and k=9 branches. Quadratic identities on the 255 affected small inputs restore the class from the observable word, retained low root digits and two residue bits. The early normalization perturbation tried in finite.jsonl was rejected. Perturbing n by one can move Y by 32 near 2²⁰.
* MAIN's 24 live positions leave C=Q−m−3−24. This is 1 at (8,36) and (9,37), and 2 at (8,37) and (9,38). The larger layouts use a released top sign for C=3 on later reverse rows. The number of full core rows drops from 14 to 13 and 12, but the divisor widens and the tail grows. The smaller layouts keep the sign, use hybrid adders and restore one more measured root bit via a degree-four polynomial on a certified superset of quotient prefixes. The cost of this fallback is included.

### Expected product ledger

| Stage | #56 reference | CR8 best | CR9 best | DD9 zero DIV2 |
|---|---:|---:|---:|---:|
| NORM | 97 | 97 | 97 | 97 |
| ROOT + CENTRE | 88 | 108 | 130 | 130 |
| DIV1 or squared division | 327.5 | 319.5 | 292.5 | 3,393.5625 |
| DIV2 | 243.5 | 263 | 258 | 0 |
| Quadratic / higher correction and lift | 133.5 | 123 | 85 | 190.5 |
| FOLD | 13 | 16 | 16 | 17 |
| MAIN | 428 | 485.5 | 540.25 | 531.25 |
| END | 138.5 | 144 | 143 | 144 |
| **Total** | **1,469** | **1,556** | **1,561.75** | **4,503.3125** |

The best CR8 saves 10.5 products on the correction block and spends another 57.5 in MAIN alone. Its 33 rotations cost 235.177092 equivalents and its one direct T costs 0.25, for an analytic score of 66,282.802409. The 34 CR8 and 35 CR9 affine replacements were proved on the complete domain before generation of the reduced circuits. stages.csv gives the exact clean count at entry, measured peak and the forward and reverse adder banks for every stage. adder_rows.csv reports every Tape adder before the final affine replacements. The stage totals include replacements.

## Mathematical checks and LP certificates

The full sweep produced 682 records across 646 distinct parameter and rotation-count pairs. There were 168 distinct feasible numerical fits and 478 distinct infeasible fits. Both Q choices for a given m share a numerical word when the register layout changes alone. The mathematical rows include idealized words and overflow diagnostics. A feasible LP alone is insufficient to show physical fit.

Every generated word was screened over the entire input domain. For each x let h = isqrt(floor(2¹³⁰/x)), target = floor((h+1)/2) modulo 2⁶⁴, and tolerance = floor(h/2²⁵). With e the signed error of the base dyadic phases, A the observable bits and δ the angle adjustments, maximize the common margin M under ±(e+Aδ)+M ≤ tolerance. The 32-angle case removes bit zero and its base angle. The LP uses fixed bias and the specified near-dyadic, unwrapped residual chart. The numerical solver only proposes cuts. Exact nonnegative rational weights sum to one and cancel all signed angle columns, giving a checked upper bound on M. Negative upper bounds certify rejection even if separation stopped early. Every feasible set of integer angles was checked against all 3,133,452 inputs. validate70.py recomputed every dual bound and replayed all distinct positive integer fits. Each JSONL row keeps the support x values, signs, coefficients and integer fit where applicable. These certificates do not exclude other observable bases or wrap choices.

The zero-cubic quadratic model passed the ideal full-domain tests at both widths and rotation counts. Deleting the quadratic as well failed for both families. For sign plus j bits of an ideal rounded P prefix, the first passing j values among the tested adjacent depths were CR8 15/15, DD8 15/16, CR9 14/14 and DD9 14/14 for R=33/32. Some ideal words cross the physical range at the exact power-of-four inputs. See y_range_errors and u_wrap in feasibility.csv. These numbers characterize a prefix model only.

There is an independent obstruction to a tiny quotient. The legal k=0 target intervals are disjoint, with minimum gap 420,581,691 ticks at x=3,133,451 and 3,133,452. Even with the optimal fixed-center breakpoints, one m=8 bin contains 14,128 of these inputs and one m=9 bin contains 7,076. If the rest of the computation sees only that bin, k and the signed quotient prefix, injectivity requires at least 14 and 13 bits respectively, hence at least 13 and 12 rows after the sign. A circuit retaining a different residual channel is outside this count.

A separate CR experiment divides directly by the continued-root midpoint using Y = floor(2⁵² / (2¹⁶a−2D−1)). It has zero DIV2 and no polynomial correction. At uniform bins and five guard bits it passed numerically at both m with margins 357,332,951 and 229,455,533 ticks for R=33/32. In the unchanged folded MAIN interface the full denominator needs m+len(D)=25 stored variable bits. Keeping a 24-bit active register and three scale bits gives 52 live wires before carries. This is a layout obstruction only. No score is assigned to this unbuilt alternative.

### Breakpoints

For two adjacent centers a and b, minimizing |z| assigns n to the lower CR center through floor((2ab/(a+b))²), and to the lower DD center through floor(2a²b²/(a²+b²)). These thresholds shift the root boundary by 2s²−1 and 3s²−1 input units. At m=9 the physical DD implementation adds 2 before ROOT and removes 2 from the centered residue. This moves 746 distinct ordinary normalized mantissas and costs 61 products at unchanged minimum phase margin. The optimal fixed-grid thresholds can exceed the continued-root signed range on the lower side. The tested CR variants with that mismatch fail.

For arbitrary real centers, optimal70.py covers the exact normalized support [2²⁰,3,133,452] plus multiples of four through 2²²−4. Greedy longest-first interval coverage at a proposed endpoint ratio is optimal by induction. Tightness uses exact fractions and the strictly smaller-ratio test failing to cover the last legal inputs. The optimum worst interval ratios are 3,097,097/3,080,372 and 53,632/53,487. Their ideal CR radii are 0.00135371223 and 0.00067681768. No cost-free nonuniform decoder is assumed.

## A bound that survives a better adder

Fix the measured stages outside the dividers, observable basis and each trial's signed state, with no persistent extra information across trial boundaries. Grant arbitrary functions of d for free. For a fixed measurement transcript, every Clifford data update preserves or reduces the GF(2) span of the live Boolean functions plus constants. A CCX contributes at most one new direction. A controlled swap contributes the same nonlinear difference to both targets and also contributes at most one. Measurements reset data, and conditioned updates at fixed outcomes have the same limits.

For each trial write A and B for the input and output column spans. Its forward cost is at least rank(A∪B)−rank(A), and its reverse cost is at least rank(A∪B)−rank(B). rank70.py projects out all functions of d by XORing each sample against one anchor in its bin. It uses fixed legal k=0 witnesses, sufficient for a lower bound. It checks the resulting D and P against the numerical recurrence before adding the ranks. The full-domain verification is separate. The score floors retain the other emitted costs, the direct T charge and the rotation lower charge from the rational LP upper margin.

| Contract | Minimum forward + inverse divider products | Required divider below | Conditional score floor |
|---|---:|---:|---:|
| CR8 best | 141+136 and 124+122 = 523 | 448.767 | 64,081.30 |
| CR9 best | 130+125 and 122+120 = 497 | 369.329 | 66,186.17 |
| DD8 streamed | 195+188 = 383 | 271.150 | 65,473.14 |
| DD9 streamed | 184+177 = 361 | 274.191 | 64,633.44 |

The DD9 bound includes only 16 sign-state transitions, even though its actual streamed implementation is much more expensive. These bounds close divider-only work with the fixed interfaces. They leave joint interface changes and other m≥8 architectures open.

## Reproduction and provenance

The verbatim licensed #56 source is under kit/ in source.zip. Source archive SHA-256 for #56 was 92d4417e6de58bfeb8810750d24ce587e2279d70c5c1e1d3d2881cec36a0a75d. Only the provided sources and locally generated arithmetic are used. The Council #6 reports informed the scratch accounting. No third-party circuit file is read. The measured native vqk binary SHA-256 was 15bdb6237c892b69782fcc5895b36ac934071a0350fb035dbe8234a0eaad0a99.

Extract source.zip to a fresh directory. On Windows run rebuild70.ps1 with the Python parameter set to a Python 3.13 environment with NumPy. On WSL run bash rebuild70.sh with PY70 set to the interpreter. These rebuilds compile the numeric trace helper and regenerate the 14 measured circuits in memory, checking both SHA-256 hashes against recipes.json. The tested environments used CPython 3.13.7 and 3.13.13, both with NumPy 2.5.5. Only the search and certificate audit also need SciPy, tested at 1.18.1. The recipes contain fitted angles and proved affine substitutions. Rebuilds replay these records, while validate70.py checks the angular certificates independently.

To materialize the best candidate in a fresh directory under the extracted tree, run the following after building the helper.

    python -B rebuild70.py --emit cr8_best
    bash verify70.sh rebuild_cr8_best
    bash proof70.sh rebuild_cr8_best

The WSL wrappers refer to the supplied local vqk and qhdl installation. Set QHDL_SCRIPTS for other qhdl locations. All native verifier calls used two threads and a 960 MiB address-space limit. Both proof and verification wrappers set CUDA_VISIBLE_DEVICES empty, and the search used one CPU worker. Maximum observed Windows LP RSS was 303,521,792 bytes. Maximum WSL verifier and measurement-proof RSS were 83,564 and 262,628 KiB respectively.

The numerical drivers are sweep.py, finite.py, refine.py, streamed.py, study.py, extra.py, lastfit.py and breaks.py. Their retained JSONL rows feed validate70.py. Mode 0 is an ideal normalized quotient, 1 uses the constant denominator proxy, 2 uses a truncated prefix, 3 uses a truncated signed quotient, 4 is the finite split recurrence, 5 rounds the whole square, 6 streams the pair contributions, and 7 divides by the full continued root. Route 0 is the ideal dyadic chart, 1 uses normalized remaps, 2 is the rejected early perturbation and 3 parks scale in U. Numeric and physical feasibility are separate in all ledgers.

To rerun the affine search for the best two builds, use python -B polish70.py extra/26/cr8_best lastfit/35/cr9_best with the supplied qhdl scripts available. To recompute the lower bounds, run rank70.py on directories containing their build.json. The complete raw records are in evidence.zip. The championship certification gate was never reached.


