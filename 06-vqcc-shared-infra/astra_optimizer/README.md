# Astra reversible inverse square root compiler

The recommended native artifact is [v3_pebble_uncompute.kmb](gates/np10/v3_pebble_uncompute.kmb). The [text version](gates/np10/v3_pebble_uncompute.kmx) is convenient for independent parsers. The binary SHA-256 is **de96f84ca084ba91d531c89e3a4f4aa641c67422f4c879efc72b7a1017e13c21**.

The [competition paper, section III A](https://arxiv.org/pdf/2610.23832) gives a 22-bit input with \(1\le x\le3(2^{10}-2)^2=3,133,452\), \(\beta=1\) and relative tolerance \(2^{-24}\). Here n_p is a coordinate precision. For n_p=16 the register has 34 bits. At zero, outside both domains, these programs implement identity.

## Verified results

[results_astra.json](results_astra.json) contains both cost conventions, per-variant errors, counts and timings. Each experiment has a finite Pareto frontier and a list of exported variants. All 14 circuits passed logical replay, bit-for-bit phase comparison and independent Qualtran replay. The 10-bit coordinate domain was exhausted and the 16-bit coordinate experiment used 66,678 distinct inputs, including boundary values. The latter is a sampled result.

| n_p=10 circuit | Catalyst Q | Toffoli | Catalyst product | Native Q | Native Toffoli | Modeled native product |
|---|---:|---:|---:|---:|---:|---:|
| Bennett, two Newton updates | 724 | 22,317 | 16,157,508 | 684 | 22,279 | 15,408,563 |
| Linear Horner | 194 | 14,075 | 2,730,550 | 142 | 14,038 | 2,027,721 |
| Quadratic Horner | 227 | 4,000 | 908,000 | 181 | 3,963 | 761,081 |
| SelectSwap sweep, one lane | 223 | 2,918 | 650,714 | 181 | 2,883 | 565,085 |
| Same coefficients, two lanes | 285 | 2,850 | 812,250 | 243 | 2,815 | 742,126 |
| Compact CLZ and measurement erase | 202 | 2,099 | 423,998 | 158 | 2,064 | 363,290 |
| Same coefficients, eager erase | 188 | 2,456 | 461,728 | 144 | 2,421 | 382,508 |

The first row is this project's deliberately simple reference. Reductions against it describe the implementation progression. The published competition reference uses a different seed and resource schedule.

**Logical gradient accounting.** The top-level fields use a supplied reusable gradient of width \(B=b+n_p\), with \(B-2\) temporary clean carries at the point of use and \(B-2\) Toffolis per addition. The resource state remains live throughout. Its preparation is outside this convention. The simulator evaluates the exact eigenphase of adding the numerator into \(\sum_j e^{-2\pi i j/2^B}|j\rangle/\sqrt{2^B}\). There are no additional standalone T gates in these 14 logical circuits. An AND consumes one Toffoli equivalent, counted once. Its measurement-based inverse incurs none. See [Gidney](https://arxiv.org/abs/1709.06648) and [the first-quantization resource analysis](https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.2.040332).

**Native Kickmix accounting.** A basis-state Kickmix circuit cannot receive that phase-gradient state as scratch. Both exports lower its eigenphase to native Z_POW gates, omit the catalyst and carry workspace, and lower each AND_DAG to HMR plus a conditional CZ. Q and Toffoli counts are exact for the resulting binary. The winner has one direct T-angle and 34 fine rotations. Its synthesis cost is the benchmark's analytical formula \(0.56\log_2(r/(\pi m))+5.3\) per fine rotation with \(r\) rotations and minimum phase margin \(m\) in turns. This is a local model. No private Kaggle referee or submission was used.

## Method and verification

1. Normalize the argument by shifting the highest nonzero base-4 digit to the top. With L empty leading digits, \(m=x4^{L-n_p}\in[1,4)\). Phase the integer \(y2^L\) in units \(2^{-(b+n_p)}\). One integer bit contributes a whole turn and is omitted. Earlier variants keep unary prefix flags. The compact version extracts binary L and cleans the prefix computation before a controlled barrel rotation.
2. The baseline uses a seven-bit constant seed and two rounded-down Newton updates, retaining the products until the reverse traversal. The polynomial path fits the normalized grid hull of each bin by floating-point Remez exchange from Chebyshev extrema. Referencing the rightmost grid point makes the complemented fractional input u and all three coefficients nonnegative. The minimax fit is numerical. Feasibility is decided after quantization by the actual circuit outputs.
3. For an f-bit fractional multiplier, discard partial-product columns below \(f-g\), then drop the g guard bits. The separate integer model subtracts omitted row tails from the full product. The gate implementation adds only the retained windows. Its ripple uses the temporary AND identity \(c'=c\oplus((a\oplus c)\land(b\oplus c))\). Each carry is checked before measurement erasure.
4. The clean [SelectSwap](https://arxiv.org/abs/1812.00954) loader iterates the high address bits and swaps the selected low lane into position. In the compact one-lane variant, measure the data after arithmetic cleanup and correct the signs by decoding the two address halves. For each data bit j the simulator verifies \(d_j=\bigoplus_{a:T_{aj}=1}[a_{\rm low}=u][a_{\rm high}=v]\) with u,v taken from each table address a. Each outcome is used only in diagonal feedback, so vanishing sign coefficients suffice for all possible measurement branches. The eager schedule erases the first product early and recomputes it on the inverse traversal. This saves 14 logical qubits here at a cost of 357 additional Toffolis.
5. The search enumerates 4,195 rows per default experiment with degrees 0, 1, 2, coefficient precision 26 through 30, guard bits 0 through 4 for nonconstant polynomials, and powers-of-two lane counts through 16. The k ranges are 4–14, 11–16 and 7–12 respectively. Constant bins are eliminated by a pair of valid inputs with disjoint allowed intervals. Equal or dominated pairs are pruned only after a passing witness exists. The count model follows the implemented ripple windows and loader traversal. It is checked against every export. The optimum is limited to this grid and these schedules. See [the full compressed search ledger](gates/np10/search.json.gz).
6. The serialized IR is replayed with 2,048 bit-sliced lanes. Each FREE requires zero, each AND requires clean scratch, every inverse AND must match the two control bits, and input restoration is compulsory. Construction also checks these properties on its probe batch. For each exported input the 64-bit phase must equal the independent fixed-point model. For \(\epsilon=p/q\), the additional exact real-arithmetic check is
   \[
        ((q-p)2^B)^2 \le x(qY)^2 \le ((q+p)2^B)^2 .
   \]
   Here Y is the unwrapped numerator. Reported phase errors use the 65-bit integer-square-root reference with one guard bit. Absolute and RMS errors are in turns. The largest relative error for the winning n_p=10 circuit is \(4.35721\times10^{-8}\) at x=61,825, below the \(5.96046\times10^{-8}\) limit.

[Qualtran checks](qualtran_checks.json) were compiled against [revision f559b12](https://github.com/quantumlib/Qualtran/tree/f559b12af459e7e97e6c6c382434431c03b903c9/kickmix). Its parsers required identical native text and binary circuits. Its simulator tested the winner over all 3,133,452 inputs with 64 shots per input. The other exports ran one trajectory per checked input. Each batch starts with the same local seed 20261225. The verifier compares all qubits and both words of the phase against the expected result. The [Neon sample receipt](neon_check.json) is a separate 1,027-input, eight-shot check of the winning KMX. Its sampled margin differs from the full-domain minimum.

## Reproduce

Run these commands from this directory on Windows with Python 3.13, NumPy 2.x, pytest 8 and a C++20 g++. The compiler and Python simulator need only Python and NumPy. The optional WSL cross-check reads the sibling Qualtran checkout and writes its build exclusively inside this directory.

~~~powershell
New-Item -ItemType Directory -Force .temp | Out-Null
$env:TEMP = $env:TMP = $env:TMPDIR = (Resolve-Path .temp).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m engine.native
python -B run.py
python -B crosscheck.py --workers 8
python -B -m pytest -q -p no:cacheprovider --basetemp .temp/pytest
~~~

Use run.py --python-only for the slower reference backend. A separate experiment can use run.py --np 10 --epsilon 0.00000011920928955078125 --output experiment.json. The search is intended for n_p from 2 to 16, beta 1 and precisions near the benchmark. The table cap and 64-bit phase limit are enforced. The sampled domain is saved as a NumPy file in gates/np16.

**Artifact format.** Each stem in the results has a .kmb, .kmx and .json.gz. The compressed logical gate list includes explicit allocation lifetimes and little-endian qubit IDs. PG takes a low-to-high word. HMR takes a qubit and classical bit, CZ_IF takes two qubits and that bit, CHECK verifies its sign coefficient and closes the lifetime. All other arithmetic gates use controls before target. For a standard Kickmix verifier use the KMX or KMB export. See the [native instruction reference](https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_instructions.md) and [binary format](https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_binary_format.md).

[Proposed DQI and DFTHC experiments](BLUEPRINTS_DQI_DFTHCSOS.md) are separate from the measured inverse-square-root results.
