# DQI Gen 3 · in-place Lagrange interpolation

**Local official PASS with 0 value errors and 0 phase errors in 102,400 shots.** The score is **857,480,288,001.40**, a **28.50149×** reduction against the supplied Google sample. The 40× goal, score below 600 billion and 1,280-qubit target remain unmet.

The submitted circuit is [dqi_gen3_zeroforney.kmb](dqi_gen3_zeroforney.kmb). The [combined record](results_dqi_gen3.json) joins the [raw verifier output](official.json), [build accounting](dqi_gen3_zeroforney.build.json) and independent probes by SHA-256. The circuit uses no prior binary, sampled shot, seed or lookup table from the verifier.

| Official CLI record | Qubits | Mean Toffoli-like gates | Failures / 102,400 | Score | Reference / score |
|---|---:|---:|---:|---:|---:|
| [Google sample](reference.official.json) | 1,893 | 5,725,108.3821 | 0 | 24,439,463,583,672.93 | 1.00000× |
| [Gen 2](gen2.official.json) | 1,345 | 538,306 | 0 | 1,160,060,175,855.89 | 21.06741× |
| [Gen 3](official.json) | 1,345 | 397,899 | 0 | 857,480,288,001.40 | 28.50149× |

The official run used the default 400 batches of 256 shots. At $\delta=2^{-128}$ the one-sided upper bound is 0.0008660587301657926, giving $R=1.1912604648115832$ and $Q^2T=719{,}809{,}238{,}475$.

The two baselines are local CLI receipts copied from the read-only Gen 2 archive. The verifier derives a different sample from each binary. The ratios compare resource scores on the same distribution. They do not measure elapsed time. The private salt was unavailable and nothing was uploaded.

## Where the gates went

The scan now takes **11 Toffolis per position**. The 4,095 equality tests consume 45,045 gates. Gen 2 spent 327,600 gates in the scan. The polynomial arithmetic and revised cleanup add 142,148 gates outside it, leaving a net saving of 140,407 gates.

| Compiled stage | Toffoli-like gates |
|---|---:|
| Locator, reconstruction and correction of measurement phases | 193,742 |
| Normalize, numerator, parity split and final lift | 33,502 |
| Euclidean pivots and stored quotients | 58,674 |
| Two right hand sides, Laurent coefficients and gap corrections | 66,936 |
| Root tests and masked phase | 45,045 |
| **Total** | **397,899** |

The 840 input qubits are included. At the intersection of the two passes there are 36 locator words, 35 predecessor words and 35 high syndrome words. Those data alone occupy 1,272 qubits. The interpolation branch overwrites the high syndromes and peaks at 1,344 qubits. The forward and reverse locator filters set the circuit peak of 1,345.

At the measured repetition factor, the 600 billion target permits at most 278,419 gates at this width, or 1,125 qubits at this gate count. With the locator and 11-gate search fixed, the target leaves 39,632 gates for the interpolation and its cleanup. Those stages cost 159,112. The 23-gate search alone would bring the same locator to 287,927 gates before constructing any auxiliary polynomial. These limits apply to this schedule.

## How the interpolation works

The generator and tests are Apache-2.0. See [NOTICE](NOTICE) for the local arithmetic, Laurent projection and compiler provenance. The source of the phase is [interpolate.py](interpolate.py). [decoder.py](decoder.py) handles continued fractions, recovery of the displaced syndrome words and the nine-point transforms. [field.py](field.py), [crt.py](crt.py), [filters.py](filters.py) and [gates.py](gates.py) synthesize the linear and nonlinear gates.

Write $a_i=\alpha^i$, $h_j=\sum_i e_i a_i^{j+1}$ and $t=35$. The forward recurrence constructs an ascending locator $U$ whose nonzero roots are the support points. It measures the consumed moments in the X basis and keeps the sign corrections until reconstruction. Normalize by $U(0)$ and set $F(x)=x^t U(1/x)$ in the reciprocal variable. Padding a low-weight locator introduces only zero roots in $F$.

With $b_i=1/a_i$ and $w_i=e_i a_i^{70}$, the stored reverse moments satisfy $h_{69-j}=\sum_i w_i b_i^j$. The numerator $Y$ is the polynomial part at infinity of $F(x)\sum_{j=0}^{34} h_{69-j}x^{-j-1}$. In particular $Y(b_i)=w_i F'(b_i)$. A recursive triangular convolution produces these 35 coefficients in the existing words.

Split $F=A(x^2)+x B(x^2)$. In characteristic two, $F'=B(x^2)$. The desired interpolation satisfies $B E=Y \pmod F$. To obtain it, use $E=(Y+F W)/B$ and solve $A W=Y\bmod B$ separately for both parities with the same degree-17 Euclidean descent. A common power of the variable from padding is irrelevant on the nonzero support. The numerator has the corresponding zero factors.

At a step with dividend $f$, divisor $g$ and right hand side $v$, write $g w+f w'=v$. Then

$$
\frac{w}{f}=\frac{w'}{g}+\frac{v}{fg}.
$$

If $\deg f=m$, $\deg g=m-1$ and $\deg v<m$, the second term first affects the coefficient of $x^{-m}$. The return pass extends the fraction $w'/g$ by one coefficient and adds that correction. This avoids assembling a second array of polynomial continuants. Two quotient coefficients replace the top two dividend slots during recursion. An isolated degree gap uses a partial division and a correction on the next step. The leading monic coefficient is implicit at the root of the recursion. The deepest field inversions recompute the three-bit reciprocal to release three scratch wires early.

For an ordinary division write $f=(p z+q)g+f_2$ with $p=f_0/g_0$ and $q=(f_1+p g_1)/g_0$, numbering coefficients from the leading end. On a missing pivot the circuit first uses $z g$ as the divisor. The next level swaps the two affected residue coefficients. The extra correction is $q/p=f_1/f_0+g_1/g_0$. Keeping $p,q$ in the two consumed words lets the return pass recover this term with one masked multiplication per parity. At the outermost step $f_0=1$, so $1/p=g_0$ and the original normalization word can remain untouched.

The final triangular lift gives the descending coefficients of $E$. Searching at $a_i$ on that reversed row returns $a_i^{34} E(1/a_i) = e_i a_i^{104}$ on a root. The multiplication by $a_i^{-104}$ and conversion to the public basis are binary linear. The root flag controls CZ gates selected by the classical mask. Measurement and conditional Clifford corrections erase the 11-qubit AND ladder. Reversing the arithmetic restores the syndromes and releases the scratch.

## Tests and limits

All [928 structured probes](stress.json) on the delivered binary restored the syndrome, masks and scratch and produced the correct phase. They include every weight, 432 one-bit probes for a weight-35 example and forced leading zeros. The separate [forced interior-gap series](interior.json) produced **15 phase failures in 256 shots**. The failures were confined to weights 32–35, with four, three, four and four failures respectively. Every register was restored. These constructed cases are outside the scored sample.

The [gate-level suite](tests.log) checked 8,192 combinations at a single position, including all 4,096 locator values and every field value on a root. The [algebra checks](algebra.log) cover 772 round trips across three fields and five more 12-bit cases with isolated Euclidean gaps. The [certificate check](certificate.log) ties the physical export to the reference receipts, verifier output, source hashes and stage counts. The small full-circuit test at degree three had no errors in 1,024 shots. At degree six there were three syndrome mismatches and two phase mismatches in 4,096 shots, with no residual scratch or mask changes. Those counts can overlap.

A sampled pass gives no proof for every admissible word. Adjacent interior pivot losses can require a quotient of degree three or higher. Long strings of zero low coefficients can exceed the fixed recovery window. The arithmetic tests check interpolation independently of locator synthesis. The smaller-field tests deliberately expose the greater prevalence of exceptional pivots there.

## Reproduction

Use Bash in this directory under WSL with the supplied project environment and official data in place. The [environment](environment.sh) disables bytecode files and uses this directory for caches and temporary files.

~~~bash
source environment.sh
python build.py --out dqi_gen3_zeroforney
python "$VER" dqi_gen3_zeroforney.kmb --max-workers 4 > official.json
python probes.py
python evidence.py
python -m unittest discover -s tests -v
~~~

For a read-only comparison against the delivered binary use `python build.py --check dqi_gen3_zeroforney.kmb`. The [verification script](verify.sh) also records hashes of the dependencies and timestamps. Use it in place of the direct verifier line to regenerate those records. The [resource counter](count.py) skips Clifford emission and estimates the non-Clifford gates and live wires. The build independently compares its tallies with Kickmix operation statistics. The official command uses no seed or salt override and leaves the shot count at its default.

For the recorded run, a second compilation ran in a temporary in-memory subdirectory of this island to avoid heavy shared-drive traffic. [resident.sh](resident.sh) checked its digest against the generator's binary before invoking the unmodified CLI with four workers. [The independent build](resident.build.json) and the main export have identical metadata. [The timing record](resident.time) shows the start of the independent build, verification start and completion in UTC. The [verifier and Kickmix hashes](official_sources.sha256) identify the dependencies.

The exported file is 222,021,814 bytes. Its SHA-256 is `dc4e506aa359232c61978857147260b8643250e0cb2f79e4fb2b47d375416821`.

