# DQI Island 3

This directory contains a local compiler, native kickmix circuits and reproducible verification for the dual Reed–Solomon phase oracle. The full instance uses 70 symbols over GF(4096) with modulus `0x1053`, primitive element 2 and error weight at most 35. The smaller instance uses 4 symbols over GF(8) with modulus `0xb` and weight at most 2.

## Measured result

The recommended circuit is `dqi_astra.kmb` with the equivalent source `dqi_astra.kmx`. Native kickmix counted 24,245,474 instructions, 1,388 qubits, 599,177 Toffolis and zero direct T gates. This is 505 fewer qubits than the supplied baseline. The 1,200-qubit target remains open.

| Circuit | Q | Toffolis | Failed shots out of 102,400 | Local score | Speedup over 2.44e13 |
|---|---:|---:|---:|---:|---:|
| Linear quotient only | 1,362 | 685,871 | 383 | 2.162689e12 | 11.28× |
| Quadratic fallback | 1,415 | 819,877 | 0 | 1.955547e12 | 12.48× |
| Fused products | 1,399 | 635,861 | 0 | 1.482533e12 | 16.46× |
| Fused recovery | 1,388 | 599,177 | 0 | 1.375121e12 | 17.74× |

For the last row, $Q^2T=1,154,340,854,288$, $\epsilon^+=0.0008660587301657926$, $R=1.1912604648115832$ and $S=1,375,120,622,630.1228$. The simulator found no phase, syndrome, scratch or input-record errors in the 102,400 local shots. This result uses seed 261023832 with batches of 1,024. The first, second and last rows share the input errors and record masks.

The SHA-256 digest of the 239,273,660-byte binary is `5a55421937a6db12928e12f28ce0aaf39fe6faf0997a7fa1815a30170853b611`. The builds parse and export with native kickmix and require equality on binary reload. A second check compared the raw binary header against the simulator's operation statistics. See `results_dqi_astra.json` for the stage counts, shot histogram, ablations and confidence bound.

## Contract

The register `s` is the input syndrome. Its 840 qubits are ordered by symbol and then by bit, least significant first. The input record `c` holds 49,140 classical bits in the same bit order. For a point $x_i=\alpha^i$ and magnitudes $e_i$, the syndrome is

$$ h_j = \sum_i x_i^{j+1}e_i. $$

The observed sign is $(-1)^{\langle c,\mathrm{bin}(e)\rangle}$. The circuit restores the syndrome and clears its scratch qubits. It never writes to the input record. Fresh HMR bits above the input record supply temporary measurement outcomes. Record-controlled operations are diagonal Clifford gates.

The permitted specification leaves the official register names and private verifier unavailable. I chose `s` and `c`. Both names are arguments of the Python builder. The published baseline used here is the supplied approximation $2.44\times 10^{13}$. No Kaggle score, secret salt or upload is implied.

## Architecture

### Continued fractions in the syndrome register

Define $\mu(x^k)=h_k$. The active polynomial $U$ is orthogonal to $1,x,\ldots,x^{j-1}$. Its predecessor $V$ is normalized by $\mu(x^{j-1}V)=1/a$, where $a$ is the leading coefficient of $U$. Start with $U=1,V=0$ and use a formal initial previous moment of one. Write $a,b,c_2$ for the three leading coefficients of the active polynomial. A normal step with nonzero $d=\mu(x^jU)$ sets

$$ t=d^{-1},\qquad s'=t^2\mu(x^{j+1}U),\qquad p=t/a,\qquad q=(s'+pb)/a. $$

The new pair is $(V+(px+q)U,U)$. Its top two coefficients are $t,s'$. A zero pivot pads the pair. If the next moment is nonzero, the update spans two degrees and uses $V+(px^2+qx+r)U$, where

$$ r = (t^2\mu(x^{j+2}U)+(s')^2d + p c_2 + q b)/a. $$

All inversions extend zero to zero. A completed locator remains in place as the unused high coefficients are padded. The low recurrence overwrites $V$. At each step the oldest live syndrome symbol is measured in the X basis. Its sign correction is deliberately delayed until the reverse pass reconstructs that symbol. A forward and reverse pair share the cost of the same workspace.

The reverse sweep solves for $h_j$ using the first nonzero among $U_0,U_1,U_2$. When the pivot is $U_i$ with $i>0$, all lower coefficients are zero and the equation $\mu(x^{j-i}U)=0$ omits earlier symbols. Evaluation of the needed neighboring moments is fused into one transposed convolution. Near peak occupancy, replaying one dot product and two inversions costs fewer qubits than holding their results.

### Low multiplication count

The field basis inside the circuit is $a+bu+(c+du)z$ with coordinates in $\mathbb F_8$, $u^2+u=1$ and $z^2+z=u$. Basis conversion uses CNOTs and wire permutations. A GF(64) product uses Toom interpolation at all five projective points over GF(4), costing 15 Toffolis. A quadratic Karatsuba step gives a 45-Toffoli GF(4096) multiply-accumulate. The norm tower computes a complete reciprocal in 66 Toffolis. HMR and conditional CZ or Z uncompute the products and repair their signs.

The degree-dependent taps are another source of savings. A length-$n$ polynomial times $k$ taps uses $n+k-1$ evaluations, with a special case for tiny products. Transposing this bilinear map evaluates adjacent dot products with the same rank. Every constant matrix is synthesized using linear gates. This reduces the number of field products without storing a full transform.

### Direct sign computation

For a successful decode, $U$ vanishes at all support points. At a root $x_i$, the polynomial $L_i(x)=U(x)/(x+x_i)$ has leading coefficient $a$. By orthogonality, $\mu(L_iV)=1$. On the support only $x_i$ contributes, hence

$$ e_i=1/(x_iU'(x_i)V(x_i)). $$

The characteristic-two derivative makes $xU'$ exactly the odd-power part of $U$. The root test adds the even and odd evaluations. Each of the 455 multiplicative cosets uses an in-place radix-three transform on nine points. The existing coefficients hold the transformed words. Lookup and undo use CNOTs and wire relabeling.

Each point costs 11 Toffolis for the root flag, 45 for the denominator and 39 for the masked reciprocal sign. Pushing the root condition down to the three-bit base inverse saves three Toffolis per point. Conjugate times inverse norm is paired directly with the classical mask using CZ gates. The 4,095-point pass costs 389,025 Toffolis and never buffers a list of decoded error locations.

## Verification and limits

The simulation constructs the syndrome directly from known positions and nonzero magnitudes using kickmix's independent polynomial-basis field implementation. The target phase is computed directly from the sampled errors and the input record. Every shot checks phase, all syndrome bits, every scratch qubit and the input record. A single random mask probes one parity of the recovered error vector. The separate one-hot tests probe the individual recovered bits. A perfect random run alone cannot prove correctness on all possible words.

The scaled circuit is simulated on all 1,079 admissible error patterns. For each pattern the zero mask and 21 basis masks give 23,738 actual kickmix shots. Since record bits occur only as conditions on sign gates, this exhausts the record dependence by linearity. HMR randomness uses seeded samples. The test does not enumerate every possible HMR outcome.

The full circuit passed 256 additional cases covering all weights and 432 one-hot phase probes on a weight-35 pattern and an empty position. A two-error instance with positions [0, 1] and magnitudes [4046, 2023] has a vanishing first moment and passed all 24 one-hot probes. For positions [0, 1, 2] and magnitudes [1657, 1718, 3832], the first two moments vanish. This forced case failed 22 of 36 phase probes. Both cases restored the syndrome and cleared all scratch qubits. The examples, generated from barycentric weights, are recorded in `structured.json`.

The optimized circuit handles isolated missing pivots. A degree gap greater than two or a necessary recovery pivot beyond the first three low coefficients can fail. The structured stress suite includes a deliberately unsupported three-error input with two leading zero moments. Its result is kept separate from the random competition-distribution estimate. The score uses the one-sided Clopper–Pearson bound at $1-2^{-128}$ and $R(\epsilon^+)Q^2T$. For zero failures, $\epsilon^+=-\mathrm{expm1}(-128\ln(2)/N)$.

## Reproduction in WSL

Run these commands in the island directory. The supplied Python 3.13 environment already includes kickmix, NumPy and SciPy.

```bash
export PATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD"
python decoder.py --out scaled --m 3 --t 2
python decoder.py --out dqi_astra
python verify.py dqi_astra --batch 1024 --jobs 2
python evidence.py --stress
python -m unittest discover -s tests -v
python evidence.py
```

The identical binary can also be fed to `python stream_verify.py < dqi_astra.kmb` inside WSL. This keeps the simulator input in anonymous RAM and avoids repeated large cross-filesystem reads. That route produced the primary `stream.verify.json`. The manifest generator checks the binary digest and uses that record if present. A second 102,400-shot run using batches of 1,536 also had zero failures. It used the same error words with a different mask and HMR stream. The score uses only the primary sample. All six regression tests passed, including a fresh native load of the full binary.

The optional variants below rebuild the ablations. The historical JSON measurements are included, so regenerating them is optional. The same seed gives the same error positions and magnitudes. Changing batch size changes record and HMR streams. All variants use the specified tridiagonal eigenvector distribution.

```bash
python decoder.py --out initial --linear-only
python verify.py initial --batch 1024
python decoder.py --out lookahead_trial --unfused
python verify.py lookahead_trial --batch 1024
python decoder.py --out packed_trial --pair-recovery
python verify.py packed_trial --batch 512
```

The first two variants apply the root mask at six bits. The final compiler applies it at three bits and recycles classical HMR bits after each Chien point. The variant switches preserve the earlier mask placement and measurement allocation for reproducing the ablations.

