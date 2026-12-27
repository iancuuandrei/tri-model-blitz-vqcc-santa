# Benchmark II — 978-qubit in-place DQI decoder

This directory contains a source generator, a Kickmix circuit and local verification evidence for the 4,095-position, 70-syndrome, degree-12 benchmark. The generator is licensed under Apache-2.0. It has no imports from other arena entries, data tables from earlier submissions or precompiled arithmetic gadgets. The official Kickmix extension and verifier are external dependencies. No remote submission is involved.

## Result

The compiled circuit uses **978 qubits**, including the 840 input qubits, and **1,074,486 Toffoli-like gates**. There are exactly 70 quantum words named `S0` through `S69` and 4,095 classical words named `E0` through `E4094`. Each word has 12 bits in little-endian order. All 138 work qubits and all HMR scratch bits are unnamed. The circuit has no `Z_POW` instructions.

The binary is 241,300,048 bytes. Its SHA-256 digest is `069fb00809e84930595ac50e4da3f3d88f317117340cf384b555b61b1e34dbf4`.

## How the working set fits

Write $x_i=\alpha^i$, $\mu(x^j)=h_j=\sum_i e_i x_i^{j+1}$, and $S(z)=\sum_j h_j z^j$. A continued-fraction step inverts the current series. The first two coefficients $p,q$ give the linear quotient $p x+q$ with $z=1/x$. The remaining coefficients form the next series.

The generator processes blocks of 7, 6, 6, 6, 5 and 5 quotients. It stores a quotient in two consumed syndrome words. It folds the quotients into a pair of polynomials in the very same space. The forward sweep needs one extra polynomial coefficient, short local working rows and field scratch space. It never keeps a second 70-word copy. The reverse sweep inverts each block, applies every pending measurement correction, then undoes the initial basis change and wire permutations.

### Skipping several reciprocal steps

The running pair starts at $U=1,V=0$ and updates to $((px+q)U+V,U)$. After $k$ regular steps let $v(z)=z^k U(1/z)$ and $w(z)=z^{k-1}V(1/z)$. Define

$$B_i=\mu(x^{k+i}U),\qquad C_i=\mu(x^{k-1+i}V).$$

Adjacent continuants have determinant one in characteristic two. Equivalently $v C+z^2 w B=1$ through the available precision. The residual after $k$ steps is $B/C$. Its next reciprocal is

$$C/B=(1/B+z^2 w)/v.$$

This allows a single in-place reciprocal between two triangular filters. With $a=v(0)$ the first filter produces $B/a$ in the suffix starting at index $2k$. After inversion the circuit scales by $a^{-2}$, adds $z^2 w/a$ and divides by $v/a$. The first two resulting words are already the next quotient. A reverse local sweep clears both temporary polynomials while leaving that suffix intact.

The local construction uses $d=\mu(x^j U)$ and $f=\mu(x^{j+1}U)$. The new two highest coefficients are $t=1/d$ and $s=t^2 f$. If $a,b$ are the high coefficients of $U$, the quotient is $p=t/a,\ q=(s+pb)/a$. A four-word segment times two taps needs at most five field products by evaluation at the projective points over GF(4). The generator also folds changes of binary parity into consecutive multiply-accumulates.

The oldest word in each local step is erased in the X basis. To undo the step we solve the equation for $d$ using the constant term of $U$ and apply the pending sign correction. If that coefficient vanishes, the preceding orthogonality equation supplies a second possible pivot. An exhausted series keeps its existing locator. A temporary alignment places the first nonzero high coefficient in the division position. The $w$ correction is suppressed for a zero residual.

### In-place series inverse

For a nonzero constant $s_0$, peel off unit factors $1+c_i z^i$ from $s/s_0$, where $c_i$ is read from the current coefficient divided by $s_0$. An ascending triangular XOR sweep performs each division, keeping its coefficient in the vacated word. Once $2i$ reaches the truncation length, the remaining unit series squares to one. Invert the extracted factors in reverse order. The self-product at degree $2i$ is $s_i^2/s_0$. The coefficient square is linear over GF(2). Off-diagonal shears cancel if their destination cannot feed another update and their source is unchanged. This gives $s_0^2/s$ before normalization. The zero-leading extension keeps the arithmetic defined and reversible on exceptional inputs.

## Field and phase

The external basis has reduction polynomial `0x1053`. Internally the generator derives a tower $\mathbb F_8\subset\mathbb F_{64}\subset\mathbb F_{4096}$. The 42-Toffoli product comes from four finite linear places, infinity and three irreducible quadratic places over GF(4). Inverting the binary evaluation matrix generates the interpolation weights from scratch. The 66-Toffoli inverse uses two norms, a quadratic three-bit reciprocal and two lifts. Inverse workspace is released immediately after use. X-basis measurement followed by conditional diagonal gates removes the quadratic intermediate products.

At a support point $x_i$, set $L_i=U/(x+x_i)$. Normalization gives $\mu(L_i V)=1$. Only $x_i$ contributes to this moment, so

$$ e_i=1/(x_i U'(x_i)V(x_i)). $$

The odd part of $U$ is $x U'$. A radix-three transform on each of 455 multiplicative cosets evaluates nine points in place. The root flag tests the sum of the even and odd parts. The reciprocal computation gates its three-bit base by that flag, then contracts the last lift directly against the classical mask with conditional CZ gates. Supplied masks are never modified.

| Operation | Toffoli-like gates |
|---|---:|
| Local recurrence and cleanup | 84,876 |
| Triangular filters | 191,968 |
| Series reciprocals | 262,936 |
| Short quotients | 64,692 |
| Locator synthesis and undo | 93,274 |
| 4,095 root tests | 45,045 |
| 4,095 denominator products | 171,990 |
| 4,095 masked reciprocal signs | 159,705 |
| **Total** | **1,074,486** |

## Limits and alternatives

This is an approximate decoder on the benchmark distribution. A vanishing discrepancy followed by a nonzero moment requires a higher-degree quotient. The linear-quotient path can miss that case. Two vanishing low coefficients can also prevent recovery of a displaced word. The structured probes keep failures on such inputs visible, separately from the randomized competition score.

The implemented search still scans the field. For a 60,000-gate search, the 45,045 root tests would leave 14,955 gates for compaction, evaluation, phase and cleanup.

The separate `slots.py` experiment implements a reversible bank of ordered addresses. A 36-bit one-hot cursor rotates once for each detected root. XORing its prefix parities into the address bank both before and after the rotation selects exactly one slot. The four-slot version passed exhaustive capture and undo for all 1,941 subsets of up to four positions among 15. Static generation with 35 slots and both polynomial rows live needs 1,319 qubits. The two scans cost 90,090 Toffolis for zero tests and 286,650 for rotations, totaling 376,740 **before** Forney arithmetic. That cost applies only to this routing design. It explains why it is excluded from the submitted circuit.

Trace splitting would require reduction modulo a quantum locator and factor extraction. Squaring a field coefficient is linear, but these polynomial operations involve products of quantum data. No Berlekamp trace splitter was built.

The 697,746 non-search Toffolis already exceed the 438,819 total affordable for a score below $5\times10^{11}$ at this width and zero failures. Even a hypothetical 60,000-gate search with all other counts unchanged would score about $8.63\times10^{11}$ at zero failures. The weight distribution is computed by the official eigenvector routine. HMR supplies random X-basis outcomes and their phase corrections. These bits do not provide a syndrome-dependent stop flag. The circuit uses no shot-dependent early termination.

## Reproduction

Run in WSL from this directory. The supplied Python 3.13 environment already contains the required NumPy package.

```bash
B=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$B/.venv/bin/python"
export PYTHONPATH="$B/data/official/kickmix:$B/data/official/verifiers"
export HOME="$PWD" XDG_CACHE_HOME="$PWD" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" build.py
bash verify.sh
"$py" -m unittest -v test_moonshot
"$py" evidence.py
"$py" frontier.py
"$py" slots.py
```

The emission and packing steps can be separated with `build.py --stage emit` and `build.py --stage pack`. The former runs on standard Python without Kickmix. The latter runs under WSL. The verifier command in `verify.sh` passes the binary and `--max-workers 4` to the unmodified official script. All sampling, confidence, salt, batch and seed settings remain at their official defaults.

The arithmetic and reduced gate tests run with `python -B -m unittest -v test_moonshot.Algebra`. The extra native tests require the official extension and a completed receipt. The block-size sweep reports static gate counts only. Without a verifier run for each candidate those figures cannot rank candidates by measured score.
