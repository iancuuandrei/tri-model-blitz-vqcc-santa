# Benchmark II • in-place Lagrange phase decoder

This directory contains a local Apache-2.0 circuit generator for Google's DQI Reed–Solomon benchmark. The binary filename follows the requested naming convention. It makes no claim about leaderboard rank. No external submission was made.

## Result

The unmodified verifier reported **PASS** for **102,400 shots** with zero value errors and zero phase errors. The score is **917,790,548,892.1002** at **1,388 qubits** and **399,906 Toffoli-like gates**. The effective error bound is 0.0008660587301657926 at the default confidence setting. The repetition factor is 1.1912604648115832.

That is **26.63×** relative to the supplied 2.444 × 10¹³ reference and a **20.9% lower score** than the supplied 1.160 × 10¹² result. The target of 5.5 × 10¹¹ was missed. With the same zero-error bound, this width would require at most 239,649 Toffolis. At this gate count it would require at most 1,074 qubits.

The binary is 227,733,744 bytes. SHA-256 is `c24c78502c32b0fd5d3447655d0d90361f535efea35efd752cceee2ef8d4056e`. See `results_dqi_hybrid_world_record.json` for the verifier output, `dqi_hybrid_world_record.build.json` for emitted counts and `dqi_hybrid_world_record.official.sha256` for the two official dependency hashes.

The contract consists of 70 quantum words named `S0` through `S69` and 4,095 classical words named `E0` through `E4094`. All 4,165 words have width 12. All other wires are unnamed. The compiler calls the official register validator and rejects any `Z_POW` instruction.

## Why the width is above 978

The 840 input wires initially hold the 70 moments. Each step releases an old moment by X-basis measurement and records its phase correction for the return traversal. The central representation holds two continuants with 36 and 35 words, plus the 35 most recent moments. Those 106 words take 1,272 qubits before temporary workspace. The measured peak adds 116 qubits. The 978-qubit design kept a different representation by repeatedly converting series into short quotient blocks. Its own receipt reports 1,074,486 Toffolis. This build retains the high moments so it can turn them directly into the value polynomial.

| Emitted stage, including cleanup | Toffoli-like gates |
|---|---:|
| Solve and restore the syndrome | 197,003 |
| Normalize, form numerator, split even and odd | 19,726 |
| Pivot handling | 25,524 |
| Euclidean elimination and its inverse | 60,984 |
| Lift Laurent coefficients | 37,848 |
| Recover the value polynomial | 13,776 |
| Chien scan, 4,095 × 11 | 45,045 |
| **Total** | **399,906** |

The per-stage allocator measurements are in `dqi_hybrid_world_record.build.json`. Widths of different stages overlap and must not be added.

## Decoder

### Recover the support

Write \(r_i=\alpha^i\) and \(\mu(X^j)=S_j=\sum_i e_i r_i^{j+1}\). Adjacent continued-fraction denominators \(U,V\) start at \(1,0\). For a regular step at index \(j\), the first moments of \(X^j U\) give \(d,f,g\). The high coefficients of the next row are \(t=1/d\) and \(s=t^2 f\). Its low coefficients come from adding the quotient times \(U\) to \(V\). A vanishing discrepancy can defer the transition. A quadratic quotient uses the extra coefficient \(t^2g+s^2d\). If the moments are exhausted, the solver keeps the existing support polynomial.

The return sweep reconstructs the omitted moment using the first available one of three low pivots and applies the saved measurement signs. `field.py` generates the two binary bases, field product tensor and interpolation maps from the public reduction polynomial 0x1053. `gates.py` emits rank-42 field products and conditional phase corrections, without precompiled gates.

### Interpolate values without a separate inverse-derivative row

Use the reversed and normalized locator \(L(y)=y^{35} U(1/y)/U(0)\). Its nonzero roots are \(\rho_i=1/r_i\). Read the last 35 syndromes in reverse order. Then

\[
H_j=S_{69-j}=\sum_i w_i\rho_i^j,\qquad w_i=e_i r_i^{70}.
\]

The polynomial part \(\Omega=[L(y)\sum_j H_j y^{-j-1}]_+\) satisfies \(\Omega(\rho_i)=w_i L'(\rho_i)\). In characteristic two write \(L=A(y^2)+yB(y^2)\). Its derivative is \(B(y^2)\). To obtain \(E(\rho_i)=w_i\), solve

\[
B(y^2)E(y)+L(y)T(y)=\Omega(y).
\]

Remove \(H_0 B(y^2)\) from the numerator, separate the even and odd residues, and solve two systems \(A T_i=K_i\pmod B\) of size 17. A common power of the variable left by padding corresponds to roots at zero, outside the scan. The unreduced evaluator and a second 35-word inverse buffer are unnecessary.

### Fuse the lift with the division

For one lane, let \(aT+bT'=K\), with \(\deg b=m\) and \(\deg a=m-1\). The next division reduces both \(b\) and \(K\) modulo \(a\). On return,

\[
\frac{T}{b}=\frac{T'}{a}+\frac{K}{ab}.
\]

The first \(m-1\) Laurent coefficients are unchanged. The coefficient of \(y^{-1}\) in \(aT/b\) determines the one new term. A degree-two division adds a second term using the first two leading coefficients of both polynomials. `residual.py` implements this update. It replaces the auxiliary continuant sweep preserved for comparison in `lagrange.py`. The two lanes are interleaved and lifted via \(E=H_0+[LT/B]_+\). After the scan, the inverse maps reconstruct the moment words.

### Apply the phase

`decoder.py` uses a nine-point transform over each of 455 multiplicative cosets. A chain of 11 ANDs tests \(L(\rho_i)=0\). A binary linear change of basis applies \(\rho_i^{70}\) to recover the public representation of \(e_i\). Mask-controlled CZ gates apply the requested sign. The ANDs are cleared by measurement with conditional corrections. The mask words are preserved. The alternate `phase23.py` kernel gates an inverse derivative on the root and contracts the field product with the classical mask. It costs 23 Toffolis per position, or 94,185 over the whole field, before any inverse preparation.

## Comparison implementations and limitations

The 18/17 split in `halfgcd.py` computes the residual through the Möbius map \(uW/(1+z^2vW)\). Both regular-boundary series must have nonzero leading coefficients. This bridge was checked in Kickmix on 256 cases, including zero-leading residuals. The static two-solver experiment peaks at 1,400 qubits and costs 233,999 Toffolis before recombination, interpolation and scanning. It leaves out the compression step needed to discard the first block's remaining high moments. This estimate is specific to the implemented schedule. It is not a bound on all possible half-GCD circuits. The verified build uses the single sweep.

The certified local circuit uses the quadratic quotient path. It can handle multiple separated zero pivots. A pair of consecutive zero pivots followed by a nonzero discrepancy can require a cubic quotient. At seven-error capacity over 63 positions, 1,024 structured tests gave one wrong phase and no incorrect data, mask or scratch bits. The failing example had positions 30, 3 and 24. Its public syndromes began with 0, 0, 3319. This sample is retained in the test suite. Passing the official sample does not prove correctness on every valid syndrome.

The optional `--max-drops 2` generator adds a cubic path to the syndrome solver. It passed those same 1,024 structured tests without an error, including the consecutive-zero case. Its full-size static counts are 1,541 qubits and 544,332 Toffoli-like gates. Its best possible default score is about 1.54 × 10¹². It has no full-size verifier receipt. The lower-cost verified binary uses the quadratic path. The interpolation stage itself supports one missing degree at a time. Longer singular runs and failure of all three low pivots remain limitations.

The polynomial tests cover weights 0 through 35 in 4,000 cases. A separate native full-width check compares every coefficient of the interpolant and checks the inverse, scratch and phase on 1,024 samples. The structured tests also exercise two distinct drops by solving small Vandermonde systems.

## Reproduce from the workspace in WSL

The scripts use the supplied Python virtual environment, the official Kickmix extension and the DQI verifier under `data/official`. No other arena source, generated arithmetic tables or previous circuit binaries are dependencies. The shell wrapper puts temporary files and caches in this directory.

```bash
bash run.sh build
bash run.sh verify
bash run.sh test
```

The verification command uses the published defaults for size, shots, batching, salt, confidence and seed. The explicit worker limit is four. `dqi_hybrid_world_record.times` records UTC start and end times. The independent 2,048-shot smoke run has a different confidence bound and score.

For other checks, set up the same interpreter and paths.

```bash
B=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$B/.venv/bin/python"
export PYTHONPATH="$B/data/official/kickmix:$B/data/official/verifiers"
export HOME="$PWD" XDG_CACHE_HOME="$PWD" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" build.py --recheck
"$py" build.py --estimate --unfused
"$py" build.py --estimate --max-drops 2
"$py" halfgcd.py
"$py" phase23.py
"$py" "$B/data/official/verifiers/dqi/verify_submission_dqi.py" dqi_hybrid_world_record.kmb --max-workers 4
```

`build.py --recheck` regenerates the circuit in memory and compares the build manifest, including the serialized SHA-256. The receipt test independently hashes the on-disk binary. `stream.py` is an optional transport for a slow Windows mount. It writes the ordinary KMB bytes to standard output and diagnostics to standard error. Use a binary-safe pipe or the simpler build command above.
