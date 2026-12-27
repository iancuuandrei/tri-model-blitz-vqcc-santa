# Cross-domain arithmetic for the Tri-Model AlphaEvolve Arena

**Research scout 2 · 25 December 2026 · Reproducible local experiments and Gen 1 hypotheses**

The strongest circuit result is a **42-Toffoli field multiplier** tested on every input pair, plus a **98-Toffoli DQI phase block** tested on 262,144 cases. Two new sparse inverse-square-root formulas pass every legal numerical input, and a cross-program Santa solver lowers the 200-row synthetic total from **13,577 to 13,351** in memory.

| Priority | What is established | Next experiment and acceptance rule |
|---|---|---|
| 1 · DQI | A 36-wire field multiply-add and a 78-wire single-position phase circuit ran in Kickmix 1.0.0. | Substitute the phase block in the full decoder first. Replay the actual syndrome, mask and cleanup contract. Accept only a smaller $R Q^2T$. |
| 2 · Santa | 93 rows improve under the best tested portfolio. All 200 resulting register programs replayed in Python. | Add helper values to the closure algorithm in §4. First require a strict gain after register allocation. |
| 3 · Inverse square root | 42 or 49 pair terms suffice numerically. A four-input test rules out many smaller table splits. | Compile the 42-term rule with **at most 942 Toffolis at 84 qubits** under the measured numerical margin and the specified phase readout. |
| 4 · Chemistry | Orthogonal mixing of square factors preserves both decoded tensors and the SOS energy shift. An exact two-row minimization can reduce normalization. | Apply after quantizing the vectors. Score the actual decoded factorization, including the state-preparation model. |

**Scope.** Neither challenge target is established. The KMX experiments are components. The numerical inverse-square-root trials do not establish a circuit score. Santa uses the local synthetic fixture. This dossier is the only file produced. All experiments below ran in memory. There was no competition upload, solver integration, or write to an archive or registry.

**Authority.** Tanuj Khattar, Nicholas C. Rubin, Craig Gidney, Michael Broughton, Guang Hao Low and Ryan Babbush, [*Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI* (2026), arXiv:2610.23832v2](https://arxiv.org/pdf/2610.23832v2), §§III.A–C and Appendix A, define the published benchmark models. The [Kaggle evaluation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation) aggregates independent gains geometrically, $G=(\prod_b S_b^{\rm ref}/S_b)^{1/3}$. Thus a local optimization of a block occupying a fraction $f$ of the total gates and saving fraction $d$ of that block changes $G$ by a factor $(1-fd)^{-1/3}$ if all other terms stay fixed. Use the frozen verifier when available. The local VQCC data directory contained no competition verifier, reference decoder, or FeMoCo archive at inspection.

## 1. Inverse square root for a Coulomb phase

### 1.1 What the winning circuit actually spends

For $n_p=10,\ \beta=1$ the input spans $1\le x\le 3(2^{10}-2)^2=3{,}133{,}452$. Restore the 22 input wires and every zero scratch wire, applying $\exp(2\pi i/\sqrt{x})$. Measure errors in **turns** using $d_{\mathbb T}(a,b)=\min_{k\in\mathbb Z}|a-b-k|$. With $r$ fine rotations, $t$ direct T angles, $F$ Toffoli equivalents before rotation synthesis, and $m=\min_x(2^{-24}x^{-1/2}-d_{\mathbb T}(\hat f,f))$,

$$
\epsilon=\pi m/r,\qquad
C_Z(t,r,m)=\tfrac14\{t+r[0.56\log_2(r/(\pi m))+5.3]\},\qquad
S=Q(F+C_Z).
$$

For $r=0$ use $C_Z=t/4$. For $r>0$ require $m>0$. The source of the empirical synthesis rule is Vadym Kliuchnikov, Kristin Lauter, Romy Minko, Adam Paetznick and **Christophe Petit**, [*Shorter quantum circuits via single-qubit gate approximation*, Quantum 7, 1208 (2023)](https://doi.org/10.22331/q-2023-12-18-1208). Krysta Svore coauthored the separate arithmetic paper by Häner, Roetteler and Svore, [*Optimizing Quantum Circuits for Arithmetic* (2018)](https://arxiv.org/abs/1805.12445). The VQCC objective adopts a fitted cost. It does not require the submitter to synthesize every rotation explicitly.

I matched the [local feedback report](D:/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_quantum/invsqrt_feedback_report.json) against the binary SHA-256 `9e9184e38634c4382c87b561b5dc583e61c5d2ead27862ce36f00bd24c8a8664`. Its exhaustive local replay used one trajectory per input plus a symbolic table correction check. The paper requires 64 shots per input, or 200,540,928 shots. The public reference score of 2,076,774 and a 1,819,124 unsubmitted tabu-search result are documented by Gianluca Longoni, [*Agentic AI Optimization of a Verifiable $1/\sqrt{x}$ Quantum Circuit* (2026)](https://arxiv.org/abs/2612.20052). None of these comparisons implies leaderboard standing.

I counted the [source IR](D:/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_quantum/circuits/invsqrt.json) by stage, charging `AND` and `CCX` forward and `AND_DAG` and `CCX` on literal reversal. The [feedback pass](D:/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_quantum/feedback.py) replaces only the table inverse.

| Stage | Forward | Reverse or feedback | Total | Peak live wires during forward |
|---|---:|---:|---:|---:|
| Normalize base 4 and fold | 104 | 100 | 204 | 37 |
| Select 128 coefficient rows | 126 | 15 | 141 | 97 |
| Inner product | 125 | 125 | 250 | 105 |
| Outer product | 263 | 263 | 526 | 108 |
| Align phase bits to exponent | 118 | 108 | 226 | 102 |
| Total | 736 | 611 | **1,347** | **108** |

The 15 comes from forming all nonlinear monomials on a $3+4$ split, $(2^3-1-3)+(2^4-1-4)=15$. Conditional Z and CZ implement the measured table's algebraic normal form. Replacing the 126-gate table reversal already saved 111 gates in the incumbent. Its [compiler](D:/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_quantum/fusion.py) already uses folded coordinates, centered signed shifts and bounded carry windows.

With $m=34{,}106{,}188\,2^{-64}$ at $x=2{,}123{,}102$, $r=35$, $t=1$, the fee is 254.650858 and $S=172{,}978.29265$. With strict inequality the integer gate ceiling is

$$
F_{\max}(Q)=\left\lceil100000/Q-C_Z\right\rceil-1.
$$

| $Q$ | Incumbent readout | New $K=14$ readout | New $K=15$ readout |
|---:|---:|---:|---:|
| 108 | 671 | 677 | 679 |
| 96 | 787 | 793 | 795 |
| 88 | 881 | 887 | 890 |
| 84 | 935 | 942 | 944 |
| 80 | 995 | 1,001 | 1,003 |
| 72 | 1,134 | 1,140 | 1,142 |

**The margin lever is small.** Multiplying $m$ by $a$ saves $0.14Qr\log_2 a$. Doubling saves 529.2 points here. Even perfect arithmetic gives $m\le 2^{-24}/\sqrt{3{,}133{,}452}=3.3672\cdot10^{-11}$, allowing at most 2,215.66 points from extra margin at fixed $Q,r$. Removing one fine rotation at the incumbent margin saves 806.51. At $Q=108$ the reference arithmetic alone costs 145,476 before any rotations. Concentrate on the 776 product gates and lifetime overlap. If the other three stages still cost 571, the $K=14$, $Q=84$ design has **371** gates for both products and their cleanup. Even getting to 84 wires requires changing the lookup lifetime, which currently peaks at 97.

### 1.2 What transfers from hardware

| Paper | Operation to transfer | What the reversible compiler must charge |
|---|---|---|
| W. J. Stenzel, W. J. Kubitz and G. H. Garcia, [*A Compact High-Speed Parallel Multiplication Scheme*, IEEE TC (1977)](https://doi.org/10.1109/TC.1977.1674730) | Partition generation and reduction of partial-product tiles. | Keep only tiles justified by a numerical error budget. The paper concerns multiplication architecture, and gives no inverse-square-root minimax theorem. |
| Hannes Hassler and Naofumi Takagi, [*Function evaluation by table look-up and addition*, ARITH (1995)](https://doi.org/10.1109/ARITH.1995.465382) | Expand into small products of input slices, tabulate reusable terms. | Count distinct address decoders, live offsets, and carry propagation. |
| Michael J. Schulte and James E. Stine, [SBTM, ARITH (1997)](https://doi.org/10.1109/ARITH.1997.614893), [symmetric table lookup and addition, ASAP (1997)](https://doi.org/10.1109/ASAP.1997.606821), [IEEE TC (1999)](https://doi.org/10.1109/12.795125) | Fold symmetric offsets about each bin center. Share a magnitude table between signs. | A controlled one's complement conjugates addition into subtraction. Sign extension, carries and the old destination matter. |
| Florent de Dinechin and Arnaud Tisserand, [*Multipartite Table Methods*, IEEE TC 54 (2005)](https://doi.org/10.1109/TC.2005.54) | Optimize base-table width, independently shared slope prefixes and suffix slices. | Optimize the actual $Q(F+C_Z)$ Pareto frontier. Small ROM bit count can still imply many unary selections. |
| Kun-Chih Chen and Shen-Fu Hsiao, [*Low-Cost Design of a Non-uniform Symmetric Bipartite Table Method Using Hierarchical Segmentation* (2009)](https://www.researchgate.net/publication/236635460_Low-Cost_Design_of_a_Non-uniform_Symmetric_Bipartite_Table_Method_Using_Hierarchical_Segmentation) | Split only dyadic cells that fail. | Compare a prefix-tree decoder with coefficient-row sharing. A coherent circuit pays for all emitted branches. |
| Florent de Dinechin, Mioara Joldes and Bogdan Pasca, [*Automatic generation of polynomial-based hardware architectures for function evaluation*, ASAP (2010)](https://perso.citi-lab.fr/fdedinec/recherche/publis/2010-ASAP-Polynomials.pdf) | Fixed-point minimax fitting, coefficient formats, evaluation error and guard precision. | Refit against the exact truncated program. Independently rounding the real minimax coefficients can change the best architecture. |

Write a normalized mantissa $z=c_i+\sum_j u_j$ with centered nonoverlapping signed blocks $u_j$. A first-order multipartite scheme has the form

$$
P=T_0[i]+\sum_j \operatorname{sgn}(u_j)\,T_j[\operatorname{prefix}_{g_j}(i),|u_j|].
$$

For $a$ base address bits and $b_j$-bit folded offset digits its table-entry proxy is $2^a+\sum_j2^{g_j+b_j-1}$. A conservative real-arithmetic bound for $f(z)=z^{-1/2}$ with slope samples at $c_{ij}$ is

$$
|f-P|\le \frac{M_2}{2}\left(\sum_j |u_j|\right)^2+
 M_2\sum_j|c_i-c_{ij}|\,|u_j| + E_{\rm quant}+E_{\rm add},\qquad
 M_2=\max_z 3/(4z^{5/2})
$$

over a hull containing all evaluation and slope points. If $L$ terms are each rounded to $p+g$ fractional bits, their combined error is at most $L2^{-p-g-1}$ before a final rounding. For a budget of $b$ ulps at $p$ bits for those terms alone, $g\ge\max(0,\lceil\log_2(L/(2b))\rceil)$. Faithful rounding permits an adjacent representable neighbor. The benchmark additionally needs nonzero slack in absolute turns. For truncated multiplication, unsigned omitted bits of weights $2^{i+j-F_a-F_b}$ have worst sum $U=\sum_{\rm omitted}2^{i+j-F_a-F_b}$. Recentering their range by $U/2$ bounds the residual by $U/2$. For signed columns use the midpoint of their actual signed interval. Recompute the bias per address and propagate through downstream gains.

The **symmetric bipartite table method (SBTM)** uses one initial table and a folded offset table. The **symmetric table and addition method (STAM)** splits that offset across several signed contributions. In the generalized scheme each offset can see a different number of high prefix bits, as described in [de Dinechin and Tisserand, §§3–4](https://doi.org/10.1109/TC.2005.54).

### 1.3 A four-point rejection test before table search

This dossier's test is a mixed finite difference. For two suffix bits in separate blocks that never occur together in a nonlinear term, a purely additive table sum has $\Delta_h\Delta_kP=0$ modulo one turn. Define $X=\{x,x+h,x+k,x+h+k\}$ on a common prefix, with both bits initially clear. Every successful such representation needs

$$
d_{\mathbb T}\left(f(x)-f(x+h)-f(x+k)+f(x+h+k),0\right)
 \le 2^{-24}\sum_{a\in X} f(a).
$$

At $x=2^{20},h=8192,k=64$ all four are legal in the same first 6-bit mantissa bin. The left side is $3.45840\cdot10^{-10}$ turns, the right side $2.32375\cdot10^{-10}$. The ratio is **1.48828**. For $k=256$ it is **5.95205**. At the same $x,h$ and $k=32$ the ratio is only 0.74416, an inconclusive test. Since $f''>0$, increasing $k$ increases this positive mixed difference and decreases the tolerance sum here. In this cell, a partition into disjoint suffix groups must connect bit 13 to each of bits 6 through 12, by sharing the group or introducing nonlinear corrections. A single disjoint group containing all eight requires 256 input patterns before extra coefficient addressing. This rules out the cheap independent split in this cell, while allowing overlapping tables, carry-dependent rounding and nonlinear corrections. If a separate rounding stage adds error $\eta(a)$, add $\sum_{a\in X}\eta(a)$ to the screen before rejecting.

**Executable search rule.** For each base leaf build an edge for every violating pair. First test extreme base addresses, then sweep all aligned subrectangles for surviving layouts. Cover the edges with co-addressed tables or pair terms. For each layout solve a small LP in table entries $t$ and slack $m$ using $-\tau(x)+m\le A_x t-f(x)\le\tau(x)-m$ on an unwrapped branch. $A_x$ selects the signed entries and $\tau=2^{-24}f$. Add the worst violating grid points, quantize, replay, and price the emitted circuit. A real LP infeasibility rules out that linear architecture. LP feasibility alone gives no gate certificate.

### 1.4 Two tested sparse quadratics

Use $x=2^{2k+p}z$ with $p\in\{0,1\},1\le z<2$. The output is $2^{-k}(2^p z)^{-1/2}$. Put $N=32768$, $z=1+(i+n/N)/64$, $0\le i<64$. The integer $n$ exists exactly on this domain. Define

$$
c=1+(i+1/2-1/(2N))/64,\quad u=1/(64c),\quad
d_j=1-2\,\operatorname{bit}_{15-j}(n),\quad
s=32767-2n,\quad t=s/2^{16}=\sum_{j=1}^{15}d_j2^{-j-1}.
$$

Thus $z=c-t/64$. The target before exponent restoration is $y(1-ut)^{-1/2}$, $y=(2^pc)^{-1/2}$. Use $t^3=3t/16+T_3(2t)/32$ and $t^4=t^2/4-1/128+T_4(2t)/128$ to seed the linear and quadratic coefficients, following the [existing Chebyshev seed](D:/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_quantum/fixedpoint.py). The new step discards a triangular set of mixed terms and fits a row-specific intercept and rounding offset. Specifically,

$$
V_K=\sum_{\substack{1\le i'<j\le15\\i'+j\le K}} d_{i'}d_j\,2^{K-i'-j},
\quad t^2=\frac{1-4^{-15}}{12}+\frac{V_K}{2^{K+1}}+
\sum_{i'<j,\ i'+j>K} d_{i'}d_j2^{-i'-j-1}.
$$

Absorb the diagonal constant into the intercept. Every $d_i d_j=1-2(b_i\oplus b_j)$ has a **linear parity control**. There is still an integer sum and a multiplication by a row-dependent coefficient. No Toffoli charge is assumed away for either. With $\operatorname{rn}$ denoting nearest rounding,

$$
B=\operatorname{rn}(2^G y[u/2+15u^3/256]),\quad
C=\operatorname{rn}(2^H y[3u^2/8+35u^4/512]),\quad
Y=A+\left\lfloor2^{27}\left(\frac{Bs}{2^{G+16}}+\frac{CV_K}{2^{H+K+1}}\right)+b/16\right\rfloor.
$$

The phase is $Y/2^{27+k}$. For a fixed row and the integer correction $\Delta_n=Y-A$, the absolute-error minimax integer $A$ is a nearest integer to the midrange of $2^{27}/\sqrt{2^p z_n}-\Delta_n$. For a hard tolerance use the intersection of all allowable integer intervals instead. For pre-shift allowance $e_n$, its endpoints are $\max_n\lceil f_n2^{27}-\Delta_n-e_n\rceil$ and $\min_n\lfloor f_n2^{27}-\Delta_n+e_n\rfloor$ with $f_n=(2^pz_n)^{-1/2}$. This eliminates one search dimension. I tried nearby $B,C$ and 16 offsets $b$ only when needed. The replay in Appendix A fixes the surviving exceptions.

| Numerical result | $K=14$ | $K=15$ |
|---|---:|---:|
| $(G,H)$ | (25,23) | (24,22) |
| Retained off-diagonal pairs out of 105 | 42 | 49 |
| $\max \lvert V_K\rvert$ | 5,454 | 10,915 |
| Range of $Y$ over the dense normalized grid | 67,108,872–134,217,721 | 67,108,872–134,217,726 |
| Failing legal inputs out of 3,133,452 | 0 | 0 |
| Maximum relative discrepancy using the integer reference | $5.73690\cdot10^{-8}$ | $5.64232\cdot10^{-8}$ |
| Tightest input | 2,129,792 | 2,106,269 |
| Minimum margin in $2^{-64}$ turns | 28,258,585 | 40,437,979 |
| $C_Z$ if read out with one T and 34 fine rotations | 248.474797 | 246.013774 |

The uniform half-up $K=14,G=25,H=23$ seed fails the strict positive-margin screen on 12 legal inputs. $K=15,G=24,H=22$ initially misses at $x=2{,}138{,}237$. A four-bit fractional rounding offset can repair those isolated failures. The $K=14$ variant also passed a separate squared integer inequality on all $128\cdot32768=4{,}194{,}304$ normalized points. For $M=2^{21+p}z$ the check is $(2^{24}-1)^2 2^{75}\le M Y^2 2^{48}\le (2^{24}+1)^2 2^{75}$. This is a numerical feasibility result.

**Compile in this order.** First precompute $V_K$ from parity columns sharing the same $i+j$. Try a streaming signed counter, a small high-bit table plus low-bit updates, and a carry-save reduction. The word needs 14 or 15 signed bits, respectively. Second, align the two products at $R=\max(G+16,H+K+1)$, add the row bias, and perform a single arithmetic right shift. Separate product rounding changes the function. Third, expose limits on peak wires by sequencing slope and curvature loads, deleting scratch as soon as its sign correction can be expressed on live inputs. Fourth, replay every emitted phase. A cut through a signed column gets a newly fitted intercept. Reject the design if measured counts exceed the table in §1.1. The $K=15$ fee advantage over $K=14$ buys only 2.46 Toffolis at equal width. The narrower coefficients must pay for its extra pairs.

### 1.5 Plasma kernels, rational approximants and nonuniform bins

Nicholas Rubin, Dominic Berry, Alina Kononov, Fionn Malone, Tanuj Khattar, Alec White, Joonho Lee, Hartmut Neven, Ryan Babbush and Andrew Baczewski, [*Quantum computation of stopping power for inertial fusion target design*, PNAS (2024)](https://doi.org/10.1073/pnas.2317772121), give the physical motivation. The arena circuit computes a single radial phase. Bulk particle simulation techniques only help here when their algebra reduces that scalar oracle.

* **Near and far fields.** Paul Ewald, [*Die Berechnung optischer und elektrostatischer Gitterpotentiale* (1921)](https://doi.org/10.1002/andp.19213690304), and Predescu, Lerer, Lippert, Towles, Grossman, Dirks and Shaw in the [*u*-series paper, JCP (2020)](https://doi.org/10.1063/1.5129393), motivate separating kernels. With $r=\sqrt{x}$,
$$
\frac1r=\frac{\operatorname{erfc}(\alpha r)}r+\frac{\operatorname{erf}(\alpha r)}r
=\frac{2}{\sqrt\pi}\int_{0}^{\infty}e^{-xt^2}\,dt .
$$
  The smooth part integrates over $[0,\alpha]$ and expands as $\tfrac{2\alpha}{\sqrt\pi}\sum_{j\ge0}(-\alpha^2 x)^j/[j!(2j+1)]$. For $x\ge x_c$, the omitted near term has relative size at most $e^{-\alpha^2 x_c}/(\sqrt\pi\,\alpha\sqrt{x_c})$. Choose a reserved tolerance $\tau_{\rm tail}$, solve the inequality, and tabulate only the small-domain residual. This is a legitimate two-piece candidate only if the far part has a cheap implementation. There is no FFT amortization across $x$ here.
* **Quadrature as an offline constructor.** Map $t\in[0,\alpha]$ to $s\in[-1,1]$. At $s_j=\cos(j\pi/n)$ interpolate $g_x(s)=\exp[-x\alpha^2(1+s)^2/4]$ by $\sum_{k=0}^n a_kT_k(s)$ with endpoint weights absorbed in $a_k$. Integrate the interpolant to get $\alpha/\sqrt\pi\sum_{k\ {\rm even}}2a_k/(1-k^2)$. This is Clenshaw–Curtis quadrature, not equal-weight Chebyshev quadrature. See C. W. Clenshaw and A. R. Curtis, [*A method for numerical integration on an automatic computer* (1960)](https://doi.org/10.1007/BF01386223). Use the expansion to generate candidate table residuals and validate against the exact square-root oracle. Emitting exponentials online needs an independent cost win.
* **Bit-level seed.** Leonid Moroz, Cezary Walczyk, Andriy Hrynchyshyn, Vijay Holimath and Jan Cieśliński, [*Fast calculation of inverse square root with the use of magic constant* (2016)](https://arxiv.org/abs/1603.04483), analyze the floating-point seed $I_y=R-(I_x\gg1)$. The transferable feature is exponent parity and a cheap mantissa seed. An unsigned integer word is a different representation. For $y'=\frac12y(3-xy^2)$ and $\delta=y\sqrt{x}-1$ the exact recurrence is $\delta'=-\delta^2(3+\delta)/2$. For instance, $|\delta|\le2^{-13}$ leaves the one-step real error below $2.24\cdot10^{-8}$, reserving about $3.72\cdot10^{-8}$ for truncation and synthesis. Compile $xy^2-1$ modulo a proved residual window. Test all quantized partial products.
* **Dyadic segmentation.** The leading relative minimax residuals for a short interval of full width $h$ around $z$ are $3(h/z)^2/64$ for a line and $5(h/z)^3/512$ for a quadratic. They follow by removing the lower-degree parts of $T_2$ and $T_3$. Thus a quadratic wants $h/z\approx0.01828$ at the full $2^{-24}$ budget, or about 77 ideal geometric intervals over $[1,4)$. A line wants $h/z\approx0.001128$. These are asymptotic design guides. Refine them using weighted Remez exchange, solving $\sqrt{z_i}P_d(z_i)-1=(-1)^i E$ at $d+2$ points, reselecting alternating extrema including endpoints, then doing integer replay. For a dyadic tree retain the Pareto union of a parent fit and the convolution of child costs plus the shared selector. Charge both child gate bodies. Only reusable workspace combines by a maximum.
* **Padé comparator.** For $u=(z-c)/c$, $(1+u)^{-1/2}\simeq(1+u/4)/(1+3u/4)$ matches through $u^2$. The rational-minus-exact leading error is $u^3/32$. Quantize a shared short reciprocal of the denominator or clear it in the offline feasibility inequalities using its positivity. Clearing a denominator in the fit does not remove a quantum division. Discard this family unless its emitted divide or reciprocal update beats the polynomial's schedule.

### 1.6 Compile the arithmetic as a constrained pebble game

Giulia Meuli, Mathias Soeken, Martin Roetteler, Nikolaj Bjørner and Giovanni De Micheli, [*Reversible Pebbling Game for Quantum Memory Management* (2019)](https://arxiv.org/abs/1904.02121), justify solving a sequence of bounded-space feasibility problems. Craig Gidney, [*Halving the cost of quantum addition*, Quantum 2, 74 (2018)](https://doi.org/10.22331/q-2018-06-18-74) and [*Windowed quantum arithmetic* (2019)](https://arxiv.org/abs/1905.07682), supply the temporary-AND and window ideas. Separate the borrowed-qubit tradeoff in Guang Hao Low, Vadym Kliuchnikov and Luke Schaeffer, [*Trading T gates for dirty qubits in state preparation and unitary synthesis* (2018)](https://arxiv.org/abs/1812.00954), from conditional cleanliness in Tanuj Khattar and Craig Gidney, [*Rise of conditionally clean ancillae* (2024)](https://arxiv.org/abs/2407.17966).

Create a node for each version of a coefficient word, residual parity tile, carry block and shift flag. Let $p_{v,t}\in\{0,1\}$ indicate a live value and $c,u,h$ denote compute, ordinary erase and measurement erase. In a sequential expansion require

$$
p_{v,t+1}=p_{v,t}+c_{v,t}-u_{v,t}-h_{v,t},\quad
c_{v,t}\le 1-p_{v,t},\quad u_{v,t}+h_{v,t}\le p_{v,t}.
$$

For ordinary reversible moves require every parent present on both sides. For an HMR move require a *specific* surviving-input correction certificate, including its workspace and gate cost. Include mandatory phase reads with live prerequisites and final scratch zero. Apply a one-move constraint, protect overwrites by SSA version, and enforce $22+\sum_v w_vp_{v,t}+w_{\rm transient,t}\le Q_{\rm cap}$, accounting for the higher of before and after footprints. Minimize $\sum_{v,t}(F_c c+F_u u+F_h h)$ at each cap. Branch on caps 72, 76, 80, 84, 88, 96. Reprice the actual KMX using the highest allocated qubit ID after compaction.

A measured temporary $w=ab$ contributes $(-1)^{mw}$, canceled by CZ on $a,b$ conditional on measurement $m$. A word of quadratic Boolean functions can similarly use conditional Z and CZ after measuring each output. A general high-degree product or carry word needs a proved decomposition or recomputation. An exact adder identity is $c'=c\oplus((a\oplus c)(b\oplus c))$. For each two- or three-bit window compare extra decoder cost and the lifetimes of selected multiples with omitted ripple rows.

A mathematical phase-gradient eigenstate $|\gamma_b\rangle=2^{-b/2}\sum_y e^{-2\pi i y/2^b}|y\rangle$ would give $\operatorname{ADD}_a|\gamma_b\rangle=e^{2\pi i a/2^b}|\gamma_b\rangle$. VQCC supplies computational-basis scratch initialized to zero. A reusable magic state, a dirty wire and a classically known zero have different contracts. For the catalysis distinction see Craig Gidney and Austin Fowler, [*Efficient magic state factories with a catalyzed CCZ to two T transformation* (2019)](https://arxiv.org/abs/1812.01238). Price native Z_POW readout, combine angles on identical Boolean supports modulo one turn and remove Clifford angles from the synthesis count. Quantify every borrowed wire across both forward and reverse calls.

**Arena caveat.** The [live adapter](D:/tri-model-blitz/00-alphaevolve-arena/adapters/vqcc_adapter.py) ingests several cost conventions. In particular its field `C_priced_ross_selinger` reads the competitor's `C_priced`, whose [actual implementation](D:/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_quantum/gates.py) uses the mixed-fallback fit. Store $r,t,m$ alongside the score. Do not select among differently sampled margins or label the 145,503 direct-only product as a competition score.

## 2. DQI for the fixed Reed–Solomon phase oracle

### 2.1 Contract and statistical cost

Stephen P. Jordan, Noah Shutty, Mary Wootters, Adam Zalcman, Alexander Schmidhuber, Robbie King, Sergei Isakov, Tanuj Khattar and Ryan Babbush, [*Optimization by decoded quantum interferometry*, Nature (2025), preprint 2024](https://doi.org/10.1038/s41586-025-09527-5), [Lemma 9.2](https://arxiv.org/pdf/2408.08292), use a low-degree polynomial weighting of an objective, Fourier transformation and coherent decoding. Tanuj Khattar, Noah Shutty, Craig Gidney, Adam Zalcman, Noureldin Yosri, Dmitri Maslov, Ryan Babbush and Stephen P. Jordan, [*Verifiable Quantum Advantage via Optimized DQI Circuits* (2025, v2 November 2026), Appendix C, Table VIII](https://arxiv.org/pdf/2510.10967v2), give a 51-Toffoli, 1,506-CNOT 12-bit multiplier. The [2026 VQCC reference, §III.B](https://arxiv.org/pdf/2610.23832v2#page=12) uses 63 Toffolis per product, 315 per inversion, 351 per location, $Q_0=1{,}893$, $T_0=5{,}725{,}461$. These counts have different scopes from full-algorithm DQI estimates.

For this fixed, uniquely decodable $[4095,4025,71]$ RS code use $\mathbb F_2[\alpha]/(\alpha^{12}+\alpha^6+\alpha^4+\alpha+1)$, little endian, modulus `0x1053`. Put $X_j=\alpha^j$, $s_i=\sum_j e_j X_j^{i+1}$ for $0\le i<70$, with at most 35 nonzero symbols. The observable on 840 syndrome qubits is

$$
|s\rangle|0\rangle\longmapsto(-1)^{\sum_j c_j\cdot\operatorname{bin}(e_j)}
 |s\rangle|0\rangle,
$$

where 49,140 mask bits are classical. A decoded vector register would be an expensive detour. The verifier samples $w$ with probability $v_w^2$ from the normalized top eigenvector of a symmetric $36\times36$ tridiagonal matrix, with $q=4096,\ r=2016,\ M=4095$,

$$
A_{w,w}=\frac{w(q-2r)}{\sqrt{r(q-r)}},\qquad A_{w-1,w}=\sqrt{w(M-w+1)}.
$$

Draw distinct positions uniformly, independent uniform nonzero symbols, and uniform masks. For $k$ failed shots of $N_s=102400$, solve $\Pr[\operatorname{Bin}(N_s,\epsilon^+)\le k]=2^{-128}$, equivalently `scipy.special.betainccinv(k+1,Ns-k,2.0**-128)` for $k<N_s$. Using the upper-tail inverse avoids rounding $1-2^{-128}$ to 1. Set $\epsilon^+=1$ for $k=N_s$.

$$
R(\epsilon^+)=\frac{\ln(1/2)}{\ln(1/2+2\sqrt{\epsilon^+})},\qquad
S_{\rm DQI}=R(\epsilon^+)Q^2T,\qquad \epsilon^+<1/16 .
$$

At zero failures, $\epsilon^+=1-2^{-128/102400}=0.00086605873$, $R=1.19126046$. At or beyond the threshold, the published penalty is infinite. Compare variants by $T'/T <(Q/Q')^2 R/R'$. At equal error, 1,800 qubits instead of 1,893 permit 10.60% more gates. The 262,144 component tests below are **not** verifier shots from this distribution.

### 2.2 Solver schedules and invariants

Let $S(z)=\sum_{i=0}^{69}s_i z^i$, $\sigma=\prod_{j:e_j\ne0}(1-X_jz)$ and $\Omega=\sigma S\bmod z^{70}$. For a correct nonzero syndrome $\deg\Omega<\deg\sigma\le35$. Since $S=\sum_j e_jX_j/(1-X_jz)\bmod z^{70}$, evaluation at a simple locator root gives

$$
e_j=-\Omega(X_j^{-1})/\sigma'(X_j^{-1})=\Omega(X_j^{-1})/\sigma'(X_j^{-1})
$$

in characteristic two. Common nonzero scaling of $\sigma,\Omega$ cancels. Set the zero-syndrome solution to $(1,0)$. At nonroots ignore the ratio completely. Extend inversion at zero by zero for a total Boolean oracle.

1. **Synchronized Euclid control.** Start remainders $(z^{70},S)$ and syndrome multipliers $(0,1)$. Each quotient $q$ replaces $(r_0,r_1)$ by $(r_1,r_0-qr_1)$ and $(v_0,v_1)$ by $(v_1,v_0-qv_1)$. Stop once the second remainder degree is below 35, with $(v_1,r_1)$ as locator and evaluator up to scale. The reference uses two banks of 73 words and 222 synchronized microsteps. Keep growing Bézout and shrinking remainder slices in one allocation. Reuse pointer decodes for every operand in a round. Run the reverse after phase extraction.
2. **Berlekamp–Massey control.** For $n=0,\ldots,69$, initialize once $C=B=1,L=0,m=1,b=1$. Compute $d=s_n+\sum_{i=1}^{L} C_i s_{n-i}$. For $d=0$ increment $m$. Otherwise save $C_{\rm old}$, update $C\leftarrow C-(d/b)z^m B$. If $2L\le n$, update $(L,B,b,m)\leftarrow(n+1-L,C_{\rm old},d,1)$, else increment $m$. Finish with $(C,CS\bmod z^{70})$. Retain enough branch history for the inverse. The foundational reference is James L. Massey, [*Shift-register synthesis and BCH decoding*, IEEE TIT (1969)](https://doi.org/10.1109/TIT.1969.1054260).
3. **Inversionless and reformulated BM.** A projective variant uses $d=\sum_{i=0}^L C_i s_{n-i}$ including the scaled constant, $C'\!=bC-dz^m B$ on a nonzero discrepancy, and the same discrepancy/previous-polynomial updates above. Carry the corresponding evaluator scale. Dilip Sarwate and Naresh Shanbhag, [*High-speed architectures for Reed–Solomon decoders*, IEEE TVLSI 9 (2001)](https://shanbhag.ece.illinois.edu/publications/sarwt-tvlsi-2001.pdf), reformulate the discrepancy pipeline. With $D=CS,\ E=z^m BS$ truncated at 70, the same step uses $D'=bD-dE$, and $E'=zD$ on a length change or $zE$ otherwise. On a skipped zero discrepancy keep $D$ and shift $E$. Use only the still-needed diagonal strip of these polynomials. A classical truncating shift discards information. Preserve its boundary or recompute it. Benchmark checkpoints spaced 2, 4 and 8 rounds against the EEA control with the same phase block. Lower classical critical path by itself predicts little about $Q^2T$.
4. **Chien stream.** Maintain $\sigma_i X_j^{-i}$, and analogous terms for $\Omega$. Advancing $j$ multiplies term $i$ by the constant $\alpha^{-i}$. XOR reduction yields the evaluation, and only odd $i$ contribute to $\sigma'$, with the extra $X_j$ factor. These are binary linear maps. Uncompute the three evaluations after each phase. Positions advance coherently, with no free branch skipping. Check all weights 0, 1, 34 and 35, repeated magnitudes, boundary positions, and random masks. Independently test the key equation and degree bounds for every solver.

**RiBM comparator.** Sarwate and Shanbhag's [Fig. 6 and RiBM algorithm](https://shanbhag.ece.illinois.edu/publications/sarwt-tvlsi-2001.pdf#page=9) also permit a particularly simple classical control. For correction radius $t=35$, initialize $P=Q=S+z^{3t}$, $\gamma=1$, $k=0$. Each of $2t$ rounds takes $d=P_0$, shifts $U_i=P_{i+1}$ with a zero sentinel, and sets $P'=\gamma U-dQ$. If $d\ne0$ and $k\ge0$, also set $(Q',\gamma',k')=(U,d,-k-1)$. Otherwise keep $Q,\gamma$ and increment $k$. The locator coefficients are $P_{t+i}$ for $0\le i\le t$ up to scale. Recompute the evaluator as $\sigma S\bmod z^{2t}$ for a clean comparison. The appendix checks the locator against an independent product of known factors at one seeded example per weight. The literal two banks alone consume $2(3t+1)12=2544$ quantum wires if fully materialized, before branch histories. A promising reversible variant would have to compress the active strip or trade those wires against a large gate reduction.

### 2.3 A tested 42-Toffoli multiplier

**Derivation for this dossier.** A polynomial basis makes the interface immediate. In a normal basis squaring is a rotation. In either basis, Frobenius, constant multiplication, and invertible basis changes are linear and can use CNOTs. An invertible linear change alone preserves tensor rank. Change the factorization of the product tensor.

* The suggested tower $\mathbb F_2\to\mathbb F_4\to\mathbb F_{16}\to\mathbb F_{4096}$ admits a constructive $3\cdot3\cdot5=45$ upper bound, using two quadratic Karatsuba steps and five interpolation points in $\mathbb F_{16}$ for a cubic extension.
* Use $\mathbb F_8=\mathbb F_2[h]/(h^3+h+1)$ inside the specified field, choosing $h=$ `0x3a9`. The twelve elements $\alpha^j h^i$ for $0\le j<4,\ 0\le i<3$ form a binary basis. Express inputs as cubics $A(t),B(t)$ over $\mathbb F_8$, evaluated at $t=\alpha$. Their product has degree at most six. For $D=\{0,1,\ldots,6\}$ interpreted as **three-bit polynomial coordinates**,
$$
ab=\sum_{s\in D} A(s)B(s)\prod_{u\in D,\ u\ne s}\frac{\alpha-u}{s-u}.
$$
* Three diagonal bits $a_i b_i$ and three products $(a_i\oplus a_j)(b_i\oplus b_j)$ reconstruct all five unreduced GF(8) convolution coefficients. Reducing modulo $h^3+h+1$ gives the six input parity / output mask pairs `1/7 2/5 4/1 3/2 5/4 6/3`. Fold interpolation, reduction and basis changes into constant binary masks. Seven times six gives **42**.
* A rank term $z\gets z\oplus w (\langle u,a\rangle\land\langle u,b\rangle)$ needs one CCX. Fold each parity into a pivot with CNOTs. Fan the **old** target pivot into the other support wires of $w$, apply CCX to that pivot, and undo the fanout and both parity folds. This works on a nonzero accumulator. The two control words and target must be disjoint.

I checked the tensor on all 144 binary basis pairs and then ran the actual 36-qubit Kickmix multiply-accumulate on **all 16,777,216 input pairs**, varying the initial destination as $a\oplus b\oplus313$. A separate log/antilog reference used the 4,095 distinct powers of $\alpha$. Every destination, both inputs and every sign agreed. Counts were 42 CCX, 1,276 CX, 1,318 instructions, no scratch. This is a constructive upper bound. No claim of global minimality or publication priority is needed. The masks and replay are in Appendix B.

### 2.4 A tested 98-Toffoli position phase with measurement cleanup

Use a different tower for inversion. In the benchmark polynomial basis choose

$$
h=\mathtt{3a9},\quad h^3+h+1=0,\qquad
v=\mathtt{046},\quad v^2+v+1=0,\qquad
w=\mathtt{7b2},\quad w^2+w+v=0.
$$

These give $\mathbb F_8\subset\mathbb F_{64}\subset\mathbb F_{4096}$. The 12 columns $w^k v^j h^i$ in increasing $i$, then $j$, then $k$, form a nonsingular binary change of coordinates, checked by enumerating the 4,096 images. For $r^2+r+\delta=0$, over the immediate subfield with $q$ elements, $r^q=r+1$. Thus for $D=a+br$,

$$
\bar D=(a+b)+br,\quad N(D)=D\bar D=a^2+ab+\delta b^2,\quad D^{-1}=\bar D\,N(D)^{-1}.
$$

Apply this twice with $\delta=v$ and then $\delta=1$. At the bottom $t^{-1}=t^6=t^2 t^4$ over GF(8), extended by $0\mapsto0$. Each coordinate is a quadratic Boolean function of three bits, with just three shared distinct off-diagonal monomials. The map in coordinate order 0 to 7 is $[0,1,5,6,7,2,3,4]$. The two field multiplication counts in this construction are 6 and $3\cdot6=18$. Consequently the forward inversion costs

$$
\underbrace{18+6}_{\rm norms}+\underbrace{3}_{\rm GF(8)\ inverse}
+\underbrace{2\cdot6+2\cdot18}_{\rm scale\ conjugates}=75.
$$

The intermediate words have widths $6,3,3,6,12$. Leave each stage's operands live. Each stage, viewed as a function of its *immediate* inputs, has degree at most two and $f(0)=0$. Measure outputs in reverse stage order. For outcome $m_k$ on bit $k$ use conditional Z on the linear coefficients $[f(e_i)]_k$ and CZ on the quadratic coefficients $[f(e_i+e_j)\oplus f(e_i)\oplus f(e_j)]_k$. This makes the inverse cleanup Toffoli-free and corrects every measurement sign. Measuring a high-degree composition without those intermediate operands would invalidate the argument.

Let $X=\sigma(X_j^{-1})$, $D=\sigma'(X_j^{-1})$, $Y=\Omega(X_j^{-1})$, $I=D^{-1}$. Use 11 ANDs for $z=[X=0]$. For each of 12 bits $Y_i$ temporarily compute $a_i=zY_i$ into one reused scratch bit. For every set bit $k$ of the polynomial-basis product $\alpha^i\cdot\mathrm{basis}_j$ apply `CZ(a_i,I_j) if c_k`, then HMR-erase $a_i$. By bilinearity the sign is exactly

$$
(-1)^{z\,c^\top\operatorname{bin}(YI)}.
$$

This avoids materializing a general field quotient. The [Kickmix instruction definitions](https://github.com/quantumlib/Qualtran/blob/f559b12af459e7e97e6c6c382434431c03b903c9/docs/kickmix/kickmix_instructions.md) permit the required classically conditioned CZ and HMR. Count $75+11+12=98$. The tested block used 36 evaluation input wires, 42 additional wires, 12 mask bits and one reusable measurement bit. Its histogram was 98 CCX, 666 CX, 1,093 CZ, 53 HMR, 34 Z and 24 X, totaling **1,968** instructions. Basis conversions are included.

**Test evidence.** I checked the norm inverse against direct polynomial-basis multiplication at all 4,096 denominators. In Kickmix I ran 64 batches of 4,096 cases, each covering every denominator, including zero. The first 32 batches set $X=0$, the rest sampled $X$ uniformly. The first 12 used unit mask vectors, the rest used random masks. $Y$ was freshly random. Direct polynomial exponentiation supplied the reference. All 262,144 signs, input words, masks and scratch tests passed. This exercises the interior of a position, excluding the solver, Chien updates and any liveness conflicts in the enclosing circuit.

**Projection.** Holding the surrounding reference schedule fixed gives

$$
T'=5{,}725{,}461-4095(351-98)=4{,}689{,}426.
$$

This would save 1,036,035 Toffolis, or 18.10%, before any EEA multiplier replacements. At equal $R$, the gate saving survives a width ratio strictly below $\sqrt{5{,}725{,}461/4{,}689{,}426}=1.10496$. At equal $Q$ and $R$ this would contribute a factor of about 1.069 to the geometric-mean competition score. Check the actual reference phase boundaries before applying this subtraction. Additional savings of $21M$ apply only to $M$ distinct 63-gate products replaced by the 42-gate template **outside** the removed work. Do not double count inversion or phase products. Inspect the mask order and wire aliasing separately. A tensor compiled for disjoint controls is unsuitable for an in-place aliased update.

## 3. FeMoCo, double factorization, THC and sum of squares

### 3.1 Scientific lineage and exact objective

* Vera von Burg, Guang Hao Low, Thomas Häner, Damian Steiger, Markus Reiher, Martin Roetteler and Matthias Troyer, [*Quantum computing enhanced computational catalysis*, Physical Review Research (2021)](https://doi.org/10.1103/PhysRevResearch.3.033055), exploit low rank at two levels. In matrix language reshape the repulsion tensor into a sum $\sum_l L_l\otimes L_l$ and diagonalize each $L_l$ separately.
* Joonho Lee, Dominic Berry, Craig Gidney, William Huggins, Jarrod McClean, Nathan Wiebe and Ryan Babbush, [*Even More Efficient Quantum Computations of Chemistry Through Tensor Hypercontraction*, PRX Quantum 2, 030305 (2021)](https://doi.org/10.1103/PRXQuantum.2.030305), reuse nonorthogonal orbital vectors, $h^{(2)}_{pqrs}\approx\sum_{\mu\nu}\chi_{p\mu}\chi_{q\mu}\zeta_{\mu\nu}\chi_{r\nu}\chi_{s\nu}$.
* Guang Hao Low, Robbie King, Dominic Berry, Qiushi Han, A. Eugene DePrince III, Alec White, Ryan Babbush, Rolando Somma and Nicholas Rubin, [*Fast quantum simulation of electronic structure by spectrum amplification* (2025)](https://arxiv.org/pdf/2502.15882), interpolate between these structures by sharing $B$ vectors inside each of $R$ groups with $C$ squares. Spectrum amplification couples the normalization and the SOS shift. Published chemistry energy heuristics and the competition's coefficient tolerances are different validation criteria.

Use [Khattar et al., Eqs. 49–57, 74–78 and A14](https://arxiv.org/pdf/2610.23832v2#page=15) with vectors **decoded from the angle circuits**. Let $\ell=(\rho,c)$, $\|u_{\rho b}\|=1$, $S_0$ be the symmetry shift, $\eta$ the particle number, and $W_\ell$ the scalar offset. In the convention below $w_{\ell b}$ denotes only the $B$ vector weights, and $\bar w_\ell$ denotes the identity coefficient.

$$
\begin{aligned}
X_\ell&=\sum_b w_{\ell b}u_{\rho b}u_{\rho b}^{\top},&
\bar w_\ell&=W_\ell+\sum_b w_{\ell b},\\
h'&=h^{(1)}-\eta S_0/2+\beta_1 I-\sum_\ell W_\ell X_\ell,&
T(S_0)&=(S_0\otimes I+I\otimes S_0)/2,\\
\Lambda&=\|h'\|_*+\tfrac14\sum_\ell\left(|\bar w_\ell|+\sum_b|w_{\ell b}|\right)^2,&
E_{\rm SOS}&=-\eta\beta_1-(\|h'\|_*-\operatorname{Tr}h')-\tfrac12\sum_\ell W_\ell^2 .
\end{aligned}
$$

The sign of $T(S_0)$ matters. The verifier requires

$$
\left\|\sum_\ell X_\ell\otimes X_\ell-h^{(2)}-T(S_0)\right\|_F\le0.020,\quad
\|\tilde h'-h'\|_F\le0.020 .
$$

Here $\tilde h'$ uses the decoded one-body vectors matched to the eigensystem of $h'$. Reapply the verifier's matching rule after any refit, including near degeneracies. The Frobenius tests are in Hartree and give no automatic many-electron energy guarantee. For $g=-22140.27335-E_{\rm SOS}$ the guards are finite values, $0<g<2\Lambda$, $g>3.914898$ and $\Lambda>49.0$. Score

$$
S_{\rm chem}=\sqrt{g(2\Lambda-g)}\ T_{\rm tot}Q_{\rm tot}.
$$

The first-order resource criterion is
$$
d\log S_{\rm chem}=
\frac{\Lambda-g}{2\Lambda-g}\,d\log g+
\frac{\Lambda}{2\Lambda-g}\,d\log\Lambda+
d\log T_{\rm tot}+d\log Q_{\rm tot}.
$$
Use the exact product ratio for acceptance. In particular $g>\Lambda$ changes the sign of the gap derivative. The limits are strict constraints, never values at which to clamp a failed candidate.

### 3.2 A factor rotation that leaves the decoded physics fixed

**Derived proposal, with numerical unit tests.** Within one group $\rho$, form the $C\times B$ matrix $w$, the column $W$ and $V=[w\,|\,W+w\mathbf1]$. For any orthogonal $O\in\mathbb R^{C\times C}$ transform $(w,W)\mapsto(Ow,OW)$ with $u$ fixed. The $X$ list rotates by $O$. Therefore

$$
\sum_c X'_c\otimes X'_c=\sum_c X_c\otimes X_c,\qquad
\sum_c W'_c X'_c=\sum_c W_c X_c,\qquad \|W'\|^2=\|W\|^2 .
$$

Both residuals, $h'$, $E_{\rm SOS}$, $g$, and the angle table are invariant in exact arithmetic. The only variable normalization term is $\Lambda_{2,\rho}=\tfrac14\sum_c\|V_c\|_1^2$. No change to a vector or its address is needed. With $w=\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ and $W=0$, a $45^\circ$ row rotation takes that term from **5 to 4**. This 20% example concerns one term of a toy model.

**Exact pair update in real arithmetic.** For rows $u,v$ of $V$ put $u'=u\cos\theta+v\sin\theta$, $v'=v\cos\theta-u\sin\theta$. The loss is periodic with period $\pi/2$. Split $[0,\pi/2]$ at every $\operatorname{atan2}(-u_i,v_i)\bmod(\pi/2)$ excluding the zero pair. On a fixed-sign interval with midpoint signs $s,t$ define $a=s^\top u,\ b=s^\top v,\ c=t^\top v,\ d=-t^\top u$. Four times the loss equals a constant plus $P\cos(2\theta)+Q\sin(2\theta)$ with $P=(a^2+c^2-b^2-d^2)/2$, $Q=ab+cd$. Evaluate both boundaries and all interior $\theta=\frac12\operatorname{atan2}(Q,P)+k\pi/2$. Rotate the original weights and offsets together. Sweep pairs until no feasible improvement. This is globally optimal **for that pair**, with no global guarantee over $O(C)$.

The code in Appendix C passed 100 random $5\times7$ group checks for $w^\top w,w^\top W,W^\top W$ and nonincreasing loss. A separate 100 random six-coordinate pair test matched or beat a 4,097-angle grid to $10^{-10}$. For FeMoCo, check the exact file convention for offsets and the $\Lambda$ floor, reconstruct both residuals, and rerun state-preparation pricing. The starter arrays were unavailable, so no FeMoCo improvement has been measured.

### 3.3 Tensor contractions, quantization and loader compilation

1. **Avoid a dense rebuild per move.** Flatten the two orbital indices into one. Put $D_\ell=\operatorname{vec}(X_\ell)$, let $D$ contain these columns, and write $H=h^{(2)}+T(S_0)$ in the same index ordering. For symmetric $H$,
$$
\|DD^\top-H\|_F^2=\|H\|_F^2-2\operatorname{Tr}(D^\top H D)+\|D^\top D\|_F^2,\qquad
\nabla_D=4[D(D^\top D)-HD].
$$
   Also $\langle X_{\rho c},X_{\sigma d}\rangle=\sum_{bb'}w_{\rho cb}w_{\sigma db'}(u_{\rho b}^\top u_{\sigma b'})^2$. Cache the contracted Gram blocks and $HD$ for unchanged columns. For a changed column $d\mapsto e$ with residual $F=DD^\top-H$ the exact loss increment is $2(e^\top F e-d^\top F d)+\|e\|^4+\|d\|^4-2(e^\top d)^2$. Reject cancellation-sensitive borderline cases only after direct dense recalculation. For refitting $u$ use tangent projection $(I-uu^\top)\nabla_u$ and renormalize.
2. **Fit the actual tree.** A parent-before-child ordered Givens tree rooted at 0 maps $(a,0)\mapsto(a\cos\theta,a\sin\theta)$. Compute angles in reverse edge order using $\operatorname{atan2}(v_q,v_p)$ followed by $(v_p,v_q)\gets(\operatorname{hypot}(v_p,v_q),0)$, with angle zero for $(0,0)$. For $\beta$ bits store $\operatorname{rn}(2^{\beta-1}\theta/\pi)\bmod 2^\beta$. Replay using $\hat\theta=\pi\,\mathrm{word}/2^{\beta-1}$. A single edge's coefficient-vector perturbation has norm at most $2|a|\sin(|\delta\theta|/2)$ using the incoming amplitude just before that edge. Choose sibling ordering and subtrees by the observed amplitude-weighted errors and reconstructed tensor loss. All trees still have $N-1$ rotations.
3. **Exploit exact sign and permutation freedom.** $u\mapsto-u$ leaves $uu^\top$ unchanged. Try both orientations before quantization and score the resulting words. Reorder atoms within a group along with all weights. The tree and table order must match the submitted factors. Repeated high prefixes can lower lookup cost even at identical tensor rank. Rebuild decoded vectors and check the one-body assignment after each change.
4. **Build real XOR loaders.** Let $A=N+RB,\ a=\lceil\log_2 A\rceil,\ W_b=J\beta,\ K=\lceil(N-1)/J\rceil$. Use named `selection` and `word_0` through `word_(J−1)`. No Z_POW. The 128-wire limit applies separately to each angle circuit. Include output, selection, all lanes and scratch. A clean lookup planning proxy is $\lceil A/\lambda\rceil-1+(\lambda-1)W_b$ for a power-of-two $\lambda$ and at least $a+\lambda W_b$ live wires before extra decoder work. See Dominic Berry, Craig Gidney, Mario Motta, Jarrod McClean and Ryan Babbush, [*Qubitization of Arbitrary Basis Quantum Chemistry Leveraging Sparsity and Low Rank Factorization* (2019)](https://arxiv.org/abs/1902.02134). For $a=\beta=12$, two lanes of $J=4$ consume 108 wires before decoder scratch. Four would violate the cap.
5. **Replace a low-address lane by rank terms.** For each high prefix $h$, form the Boolean row matrix $M_h[\ell,:]=F(h,\ell)\oplus F(h,0)$. Factor over GF(2) as $M_h=U_hV_h$ by elimination. Compute the low indicators or monomials once. With the high flag live, each independent column parity of $U_h$ can toggle the corresponding row of $V_h$ using one parity-controlled, multi-target CCX as in §2.3. Include the flag, indicator generation, rank-zero constants, transient pivots and reversal. Compare $\sum_h\operatorname{rank}M_h$ plus decoder work with unary iteration. Dense, full-rank random words can lose. Constant or repeated output columns require reversible pre/post fanout for a general XOR target.
6. **Score full queries.** The published accounting is $T_{\rm tot}=\nu_{\rm out}C_{\rm out}+\nu_{\rm in}C_{\rm in}+\sum_k\nu_k C_{{\rm angle},k}+C_{\rm fixed}$. Use the actual multiplicities and Givens cost model. A standard forward/select/reverse pass calls each angle oracle twice. $Q_{\rm tot}$ includes persistent registers and the maximum simultaneous auxiliary demand. Test all required addresses in both directions with 64 measurement trajectories, exact word order and no residual signs. Pad the final batch deterministically. Read the tensors back from these words, then compare the complete score. The competition directory also needs the [specified factor and tree arrays](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation).

## 4. Santa 2026 Elf Calculator and bounded integer straight-line programs

### 4.1 Local evidence, scope and headroom

I independently replayed the 200 rows of [the fused program file](D:/tri-model-blitz/03-santa-2026-elf-calc/results/submission_fused.csv) against [the generated fixture](D:/tri-model-blitz/03-santa-2026-elf-calc/data/synthetic_practice_200.csv). The [generator](D:/tri-model-blitz/03-santa-2026-elf-calc/crates/runner/src/bench.rs) and [local referee](D:/tri-model-blitz/03-santa-2026-elf-calc/crates/referee/src/lib.rs) determine what was tested. The [Santa 2026 competition](https://www.kaggle.com/competitions/santa-2026/overview/evaluation) has a separate scored set. Neither a scored file nor official practice data was present.

An instruction reads two initialized registers, writes one register, and costs one. Use $+,-,\times,/$ with $1\le z\le L$, subtraction strictly positive and division exact. An initial value counts. A target remains covered after overwrite. Every row here has 48 registers. The constructive cap is 4,096 instructions and the local program field cap is 131,072 bytes. For starts $S$, targets $T$ the compulsory write bound is $B=|T\setminus S|$. Every instruction beyond $B$ creates a helper, recreates a value, or writes redundantly. The sum of $B$ is **3,391** over 3,410 targets.

| Synthetic family | Rows | Compulsory writes | Fused | Single-program closure | Portfolio closure | Rows improved vs fused | Remaining gap to write bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 34 | 345 | 5,230 | 5,164 | 5,143 | 25 | 4,798 |
| Sequence | 34 | 625 | 1,556 | 1,549 | 1,545 | 9 | 920 |
| Products | 33 | 445 | 2,095 | 2,038 | 2,036 | 28 | 1,591 |
| Powers | 33 | 646 | 719 | 717 | 717 | 2 | 71 |
| Tight | 33 | 274 | 1,630 | 1,608 | 1,603 | 11 | 1,329 |
| Shared | 33 | 1,056 | 2,347 | 2,330 | 2,307 | 18 | 1,251 |
| **Total** | **200** | **3,391** | **13,577** | **13,406** | **13,351** | **93** | **9,960** |

**Measured ablation.** The single-program pass improves 82 rows and saves 171 instructions. Taking the best row between that pass and closure over the union of values from the three local programs saves another 55. The combined result saves 226 with no regressions. For example, `synthetic_random_0001` goes from 140 to 131 and `synthetic_shared_0144` from 74 to 67. This is postprocessing existing programs with extra computation. It is not a timed standalone solver comparison. No replacement CSV was written. All input programs used as parents and all resulting programs passed the independent Python arithmetic and coverage replay. The [arena adapter](D:/tri-model-blitz/00-alphaevolve-arena/adapters/santa_adapter.py) counts program lengths for ingestion. Run the independent Rust referee on serialized candidates before archive promotion.

The original gap to 10,999 was 2,578. After the experiment it is **2,352**, or 23.61% of remaining instructions beyond the write bound. A concrete research budget, with zero dependence on further powers gains, is 1,200 random, 425 products, 325 tight, 250 shared and 152 sequence. These are allocation targets. The required random reduction is 3.48 instructions per random target. The entire remaining theoretical powers gain is only 71. A pure powers-chain project cannot deliver the target.

### 4.2 The measured solver and a small optimality certificate

For a fixed finite set $P$ of permissible output values, define the monotone closure

$$
C_0=S,\qquad
C_{k+1}=C_k\cup\{v\in P:\ \exists a,b\in C_k,\ v=a\circ b,\ \circ\ \mathrm{legal}\}.
$$

With unlimited registers $T\subseteq C_\infty$ is equivalent to realizability over this value set. A first-discovery witness for each value is acyclic and can be evaluated once. With a register cap the closure is a necessary test, and the witness needs a schedule. This allows values originally computed late, even in a different candidate, to replace early parts of the old program. A static cost that chooses a producer for each node independently can accept dependency cycles. Closure excludes them.

1. Replay each selected parent and record its actual integer intermediates. Build legal binary hyperedges among these values. The union is per puzzle. Keep starting values and compulsory target values permanently.
2. Remove each nonterminal value if closure still reaches every target. Search generation order, reverse order and a seeded shuffle. The result is inclusion-minimal under that pass's deletion order. It may be far from minimum cardinality.
3. Extract a reachable proof DAG. Try target orders by first appearance, numeric order and reverse numeric order. Release both last-use operands after reads and allocate the destination from the free set. A dead target can occupy a register for its write alone. Fall back to the incumbent if no shorter schedule fits.
4. For a compiled implementation, pack deletion scenarios into bitsets. For each value $v$ and a bit index $j$ indicating a forbidden helper, let $R_v[j]$ mean $v$ is reachable without helper $j$. For edge $(a,b)\to v$, repeatedly update $R_v\gets R_v\lor(R_a\land R_b\land\neg F_v)$, where $F_v$ forbids scenarios deleting $v$. Intersect target masks. Recompute after each accepted deletion since separately safe deletions may conflict.

**Optimal row.** `synthetic_tight_0149` starts with $(15,2,4,5,12,28)$, has cap 220 and targets $\{1,37,111,157,219,220\}$. An old 10-step program falls to nine. Here is the full value-level witness, in order.

$$
15/15=1,\quad 5+4=9,\quad28+9=37,\quad37\cdot4=148,\quad
148-37=111,\quad148+9=157,\quad12\cdot9=108,\quad108+111=219,\quad219+1=220.
$$

With eight instructions or fewer there could be at most two distinct nonterminal helpers. I enumerated all $1+208+\binom{208}{2}=21{,}737$ candidate sets from the legal domain excluding six starts and six goals. None has closure covering the goals, even with unlimited registers. The nine-step witness fits, so the exact optimum for this row is **9**. Appendix D reproduces the test. The proof does not extrapolate to other rows.

### 4.3 Addition chains and algebraic complexity translated to this ISA

| Source | Result or model | How to use it |
|---|---|---|
| Alfred Brauer, [*On addition chains* (1939)](https://doi.org/10.1090/S0002-9904-1939-07068-7) | Star-chain updates $a_i=a_{i-1}+a_j$ give a low-state constructive family. | On scalar puzzle values emit positive sums. On pure powers, multiply represented values to add exponents. |
| Andrew Yao, [*On the Evaluation of Powers*, SIAM J. Comput. (1976)](https://doi.org/10.1137/0205008) | For $N=\max n_i$ a common-base multi-power sequence has a construction of length $\log_2N+O(\sum_i\log n_i/\log\log(n_i+2))$, with trivial tiny exponents handled separately. | Reuse a power basis across targets. Only apply the exponent bound inside a common-base subproblem. |
| Nicholas Pippenger, [*On the Evaluation of Powers and Related Problems*, FOCS (1976)](https://doi.org/10.1109/SFCS.1976.21) | Obtain several coefficient-matrix rows from unit vectors by shared vector addition. | Group repeated signed digit patterns or exponent subvectors over many targets. Charge the real scalar realization of each unit and every bucket. |
| Jorge Olivos, [*On vectorial addition chains* (1981)](https://doi.org/10.1016/0196-6774%2881%2990003-1) | Transposition relates one vector chain to a multiple-output addition sequence, with the familiar $k-1$ length adjustment for $k$ active positive coefficients under the standard addition convention. | Generate both orientations and reschedule each under the puzzle's positivity, exact divisibility and register constraints. No length identity is assumed after adding those constraints. |
| Jurjen Bos and Matthijs Coster, [*Addition Chain Heuristics*, CRYPTO 1989, proceedings 1990](https://doi.org/10.1007/0-387-34805-0_37) | Reduce a set of required large exponents by introducing smaller common predecessors. | Use reverse demands $t=u+v,\ uv,\ u-v,\ u/v$ with exact forward replay. Weight repeated predecessors by the marginal cost of a proof DAG. |
| Peter Downey, Benton Leong and Ravi Sethi, [*Computing Sequences with Addition Chains* (1981)](https://doi.org/10.1137/0210047) | Joint sequence construction is computationally difficult in the addition-only setting. | Use exact local searches and witnesses for small regions. No hardness claim for the full puzzle follows solely from that paper. |
| Michael Paterson and Larry Stockmeyer, [*On the Number of Nonscalar Multiplications Necessary to Evaluate Polynomials*, SIAM J. Comput. (1973)](https://doi.org/10.1137/0202007) | Baby powers plus outer Horner blocks trade $m-1$ inner power products for about $\lfloor d/m\rfloor$ outer products. | Cost the scalar digit construction, shifts and additions too. An arithmetic SLP has no free integer coefficients here. |

**Cost discipline.** In a scalar SLP each target can be an intermediate output and a predecessor of another target. A subtraction chain on exponent vectors corresponds to an exact division only when the represented denominator divides the numerator. The formal negative vector is never a register. In a scalar signed-digit chain, keep all materialized intermediates positive and within the bound. A conventional arithmetic circuit can use free constants and a wider instruction set. For an explicit recent contrast in operation sets, Joseph M. Shunia and Mihai Prunescu, [*Short Recurrences and Straight-Line Programs for Primes* (2026)](https://arxiv.org/abs/2610.13365), include operations outside this ISA. For the arena charge every materialized constant absent from $S$ and every recomputation forced by register pressure.

### 4.4 Four complementary mutation families

**A. Search for shared *new* helpers using additive energy.** For a small working set $P$, generate a dictionary of positive pair differences, exact ratios and admissible translated products. Count $r_P(d)=|\{(u,v)\in P^2:u-v=d\}|$. The identity $E(P)=\sum_d r_P(d)^2$ is the number of ordered additive quadruples satisfying $a+b=c+d$. It indicates repeated structure. For each demanded target $t$ and reachable anchor $a$, generate positive legal $h=t-a,a-t,t+a,t/a,ta,a/t$ with exact divisions. Also allow $t=h^2$ or $2h$ when integral. Score a helper by the number of **distinct target proofs made cheaper**, subtract its constructed cost, and run closure again. Cheaply reject any pair $h_1,h_2$ with no new target or no incoming generation proof. For shared rows detect groups $t_{m,j}=m(A+jD)+b$ by repeated differences without reading the generator seed. The constant stride $mD$ gives a one-addition update. If $b$ is known, $t_{m+n,j}=t_{m,j}+t_{n,j}-b$ also connects groups. Accept the bridge only when cheaper than another independently built anchor. For periodic sequences use $t_{j+p}=t_j+D_p$ and compare building $p$ starts with a smaller library of adjacent differences.

**B. Mixed-radix polynomial factoring and joint bucket sums.** For the 345 large random targets, generate radices from small reachable products and values with cheap neighbors. Begin with a bounded set of 32 cheap radices and block lengths $m=2,3,4$. For each $t$, try both positive and balanced remainders in $t=bq+d$ with $|d|\le b/2$ for the balanced case. Then
$$
t=\sum_j P_j(b)(b^m)^j,\qquad P_j(b)=\sum_{s=0}^{m-1}d_{jm+s}b^s .
$$
Hash the repeated blocks $P_j$ and pairs of unequal targets sharing a quotient after rounding. Price using the incremental union of their construction DAGs, allowing $P_j$ to be produced by an unrelated target. For a Pippenger-style sum $\sum_{d=1}^D dB_d$, form descending partial sums $A_k=\sum_{d\ge k}B_d$ and then $\sum_k A_k$. Reuse identical buckets across rows of the digit matrix. Empty buckets are skipped conceptually. No zero register is implicit. Split positive and negative buckets only if the final subtraction and both subtotals are legal. Reject an outer Horner step with an overflowing $qb$ even if a subsequent subtraction would bring it back.

**C. Short integer relations for puzzle constants.** In fixed small dictionaries of 4–10 actual puzzle values $v=(1,h_1,\ldots,h_s,t_1,t_2)$, use the row basis
$$
B=[\operatorname{diag}(c_i)\mid Mv],\qquad
\|a^\top B\|^2=\sum_i c_i^2 a_i^2+M^2(a\cdot v)^2.
$$
Here $c_i$ are positive integer price proxies and $M$ exceeds the accepted norm radius, so every vector strictly inside that radius has zero last coordinate. The abstract algorithm is due to A. K. Lenstra, H. W. Lenstra Jr. and L. Lovász, [*Factoring polynomials with rational coefficients* (1982)](https://doi.org/10.1007/BF01457454). Use ordinary library reduction on these small public arithmetic examples. Inspect short returned rows and small sums for an exact relation with a nonzero target coefficient. LLL neither guarantees the best row nor minimizes the instruction count. For integer inputs the last coordinate can be checked exactly. The alternative real-relation methods of Johan Håstad, Bettina Just, Jeffrey Lagarias and Claus Schnorr, [HJLS (1989)](https://doi.org/10.1137/0218059), and Helaman Ferguson, David Bailey and Steve Arno, [PSLQ (1999)](https://doi.org/10.1090/S0025-5718-99-00995-3), are useful comparators on scaled features. For pure integers prioritize exact checks and discard trivial duplicate relations.

Isolate $a_t t=\sum_i b_i h_i$, choosing orientation with $a_t>0$. Prefer $a_t=1$, then exact small quotients. Generate the positive and negative sides with a shared signed chain, check the intermediate upper bound before division, and require the target dependency graph to be acyclic. Example $37\cdot4-37=111$ uses a reusable 148 also needed for $157=148+9$. Discovering the relation is only a proposal. Replay is the acceptance test.

**D. Exponent-vector SLP and exact block repair.** Use a fixed pool of small scalar helpers such as $2,3,5,7,11$ when they can be obtained cheaply. Strip repeated exact divisions by available helpers. Represent the remaining scalar as a separate base and the multiplicities by a vector. Add vectors for multiplication, subtract when the quotient is exact, and include squares as doubles. Pool equal subvectors and use reverse Bos–Coster splits. For a damaged 5–12-node SSA region use the finite closure over its live inputs, live outputs and shortlisted helpers. Enumerate helper sets by increasing cardinality for small caps. In a larger region use iterative deepening with remaining uncovered outputs as an admissible lower bound and memoize $(\operatorname{sort}(\mathrm{live\ values}),\mathrm{covered\ targets},\mathrm{steps\ left})$ where register names are interchangeable. Keep a Pareto frontier by instruction count and peak live values. Recheck the surrounding schedule, including preservation of values required by the suffix.

**Experiment policy.** Pin the fixture digest, all parent digests, seed and coverage mode. Report standalone from-scratch scores separately from paired postprocessing using the same parent portfolio and budget. Record per-family deltas, rows improved, rejected register schedules, and wall time. Compare raw closure against new-helper closure under identical limits. Keep the existing fused program on every tie or failure. A synthetic score estimates only performance on this fixture.

## 5. Gen 1 transfer table

These are self-contained mutation requests. The evidence column distinguishes tested kernels from proposed integration work.

| Source concept | Concrete Gen 1 instruction | Acceptance evidence |
|---|---|---|
| Coulomb curvature and additive mixed differences | Build the four-corner incompatibility graph per prefix. Cover high-impact edges with one shared subtable or a parity-controlled correction. | Reject the $8192,64$ split at $2^{20}$ unless another term repairs it. Replay all integer phases. |
| Chebyshev residuals and Boolean parity | Lower the $K=14$ and $K=15$ formulas in Appendix A. Evolve counter, carry-save and tiled square schedules while keeping a shared final rounding. | Dense numerical seeds tested. Require the exact native score including every reverse gate. |
| FPGA carry bounds and SAT pebbling | Identify the last reader of each guard, slope and curvature slice. Compare early sign-corrected erase with retained and reloaded slices at equal $Q$ caps. | Count both decoders and cleanup. Reject sign errors on any measurement branch. |
| Tensor interpolation and reversible coding | Substitute the 42-term GF(8) interpolation tensor for disjoint EEA products. Fold linear coordinate changes into the parity masks. | All 16,777,216 pairs passed locally. Demand the same syndrome and masks at full scale. |
| Quadratic extension norms and phase extraction | Swap only the per-position block for the 98-CCX circuit. Keep the reference EEA fixed for this ablation. | Component signs verified. Recalculate $R Q^2T$ after full cleanup. |
| Chemistry gauge freedom and plane rotations | After angle quantization sweep pairs of rows inside each $\rho$. Rotate offsets and vector weights jointly and reject guard violations. | Test both decoded tensors, $\Lambda$, gap and full price. Random invariance checks passed. |
| Binary tensor rank and Givens loaders | For each admissible address split compare the GF(2) rank of the low-address tables after sign and atom permutations with the unary cost. | Require at most 128 wires per loader, exact XOR semantics and a lower full product. |
| Reversible liveness and Santa register allocation | Treat every parent program as a pool of values. Remove helpers by closure and schedule only the reachable producer DAG. | 13,351 in local memory. Re-run a serialized independent referee before promotion. |
| Additive combinatorics and fixed-point table reuse | Mine high-frequency differences and common quotient/remainder blocks, then admit new helpers only when they shrink the union of proofs. | Compare with closure alone. Log realized instructions saved per helper and per family. |
| Exact short relations and circuit superoptimization | On small public puzzle windows enumerate cheap integer relations and discard candidates whose realization needs an illegal partial sum or cyclic target dependency. | Match the nine-instruction optimality witness in §4.2 and report gains on held-out windows. |

## 6. Reproduction and unresolved checks

All code blocks are standalone Python 3.13 snippets apart from the four blocks of Appendix B, which share definitions. Use `python -B` from `D:\tri-model-blitz` with NumPy 2.x and the existing Win64 Kickmix 1.0.0 wheel. The code only reads local fixtures and prints results. It creates no output files. The runs here used Python 3.13.7 and NumPy 2.4.4.

* **Open circuit work** includes compiling the sparse quadratics, integrating the two DQI blocks into the full decoder and checking the actual cost and statistical contracts. An upper bound for a component is not a measured benchmark improvement.
* **Open chemistry work** starts with the official integrals, normalization convention and starter array schema. The invariants can be tested now. No FeMoCo resource number is inferred from toy sweeps.
* **Open Santa work** includes independent serialized Rust verification, comparable timed trials and official fixtures. The existing CSV files and archive remain unchanged.
* The table methods, group rotations, interpolation and closure constructions are derived or adapted here. Source links identify the published foundations. No assertion is made that any construction is the first of its kind.

### Appendix A. Rebuild and exhaust the two inverse-square-root formulas

The coefficient digests use 128 rows of little-endian uint32 $(A,B,C,b)$ in parity-major order. Expected SHA-256 values are `7151fcc526c6dcec5dc6a2d0e019b74ceeffc4dc84e0bcf258a72c7a5e456f18` and `8fd1791d767106f8085556868ede2930316ee0450ebcca41838b7771775d3296`. All accepted $Y$ fit the indicated range, so the unwrapped discrepancy is the circular discrepancy even at $x=1$.

```python
from math import sqrt, isqrt, log2, pi
from hashlib import sha256
import numpy as np


def trial(K, G, H):
    n = np.arange(32768, dtype=np.int64)
    s = 32767 - 2 * n
    D = {j: 1 - 2 * ((n >> (15 - j)) & 1) for j in range(1, 16)}
    V = sum((D[i] * D[j]) << (K - i - j) for j in D for i in D if i < j and i + j <= K)
    R = max(G + 16, H + K + 1)
    rows = []
    g = []
    for row in range(128):
        p, i = divmod(row, 64)
        center = 1 + (i + 0.5 - 0.5 / 32768) / 64
        y = 1 / sqrt((1 << p) * center)
        u = 1 / (64 * center)
        B = round((y * u / 2 + 15 * y * u**3 / 256) * (1 << G))
        C = round((3 * y * u**2 / 8 + 35 * y * u**4 / 512) * (1 << H))
        if K == 14 and row == 66:
            B, C = 175015, 494
        bias = ({0: 9, 64: 0} if K == 14 else {0: 0, 64: 10, 65: 0, 66: 0}).get(row, 8)
        q = ((B * s) << (R - G - 16)) + ((C * V) << (R - H - K - 1))
        delta = (q + (bias << (R - 31))) >> (R - 27)
        M = ((64 + i) * 32768 + n) << p
        intercept = (1 << 27) / np.sqrt(M / (1 << 21)) - delta
        A = round(float((intercept.max() + intercept.min()) / 2))
        rows.append((A, B, C, bias))
        Y = A + delta
        assert Y.min() >= 1 << 26 and Y.max() < 1 << 27
        g.extend(Y.tolist())
    margin = 2**65
    for x in range(1, 3133453):
        k, p = divmod(x.bit_length() - 1, 2)
        z = x << (21 - 2 * k - p)
        y = g[(p << 21) + z - (1 << 21)]
        a = y << (64 - 27 - k)
        ref = (isqrt((1 << 130) // x) + 1) >> 1
        e = abs(a - ref)
        m = isqrt((1 << 80) // x) - e
        assert m > 0
        if m < margin:
            margin = m
            xx = x
    fee = (1 + 34 * (0.56 * log2(34 * 2**64 / (pi * margin)) + 5.3)) / 4
    print(K, margin, xx, fee, sha256(np.array(rows, dtype="<u4").tobytes()).hexdigest())


trial(14, 25, 23)
trial(15, 24, 22)
```

### Appendix B. Rebuild the field multiplier and position phase

Run the definitions first and then the three tests below in the same interpreter. The uncompressed gate strings use one LF after each instruction. The multiplier's text SHA-256 is `ace9df58c6db1148ab2db60b964192cd7309f74b97c6aa756009043f86d7c497`. The phase block's is `56a75c4614340997ddcd334de4621d46b9fc3ebe2b5f7c80b50996f07975dd23`.

```python
import sys

sys.path.insert(0, "04-google-quantum-vqcc/competitors/astra_max_quantum/.deps")
import kickmix as km
from functools import reduce
from operator import xor


def mul(x, y, P=0x1053):
    v = 0
    while y:
        if y & 1:
            v ^= x
        x <<= 1
        y >>= 1
        if x >= 1 << (P.bit_length() - 1):
            x ^= P
    return v


def pw(x, n, f=mul):
    p = 1
    while n:
        if n & 1:
            p = f(p, x)
        x = f(x, x)
        n >>= 1
    return p


def lin(C, a):
    return reduce(xor, (v for j, v in enumerate(C) if a >> j & 1), 0)


m8 = lambda x, y: mul(x, y, 11)


def m64(x, y):
    a, b, c, d = x % 8, x // 8, y % 8, y // 8
    ac, bd = m8(a, c), m8(b, d)
    return ac ^ bd ^ ((m8(a ^ b, c ^ d) ^ ac) * 8)


basis = [0x1, 0x3A9, 0x4AE, 0x46, 0xC4, 0x5A1, 0x7B2, 0x6C0, 0x232, 0xB3D, 0x18E, 0x2B4]
mask8 = [(1, 7), (2, 5), (4, 1), (3, 2), (5, 4), (6, 3)]
mask64 = (
    [(m, 9 * z) for m, z in mask8]
    + [(m << 3, z) for m, z in mask8]
    + [(9 * m, 8 * z) for m, z in mask8]
)


def bits(x):
    return [i for i in range(x.bit_length()) if x >> i & 1]


def row(I, x):
    return [I[i] for i in bits(x)]


def cx(a, b):
    return f"CX q{a} q{b}"


def lmap(I, O, f):
    return [cx(q, t) for j, q in enumerate(I) for t in row(O, f(1 << j))]


def linplace(I, columns):  # convert coordinates by CNOT network
    A = [sum(((v >> i) & 1) << j for j, v in enumerate(columns)) for i in range(len(I))]
    g = []
    for i in range(len(I)):
        if not (A[i] >> i) & 1:
            j = next(k for k in range(i + 1, len(I)) if A[k] >> i & 1)
            g.append(cx(I[j], I[i]))
            A[i] ^= A[j]
        for j in range(len(I)):
            if j != i and A[j] >> i & 1:
                g.append(cx(I[i], I[j]))
                A[j] ^= A[i]
    assert A == [1 << i for i in range(len(I))]
    return g[::-1]


def tog(A, B, C):
    g = [cx(q, L[0]) for L in (A, B) for q in L[1:]] + [cx(C[0], q) for q in C[1:]]
    return g + [f"CCX q{A[0]} q{B[0]} q{C[0]}"] + g[::-1]


def prod(A, B, C, M, fa=lambda i: i):
    return sum(
        (
            tog(row(A, m), row(B, n), row(C, z))
            for m, n, z in [
                (sum(((fa(1 << j) & l).bit_count() % 2) << j for j in range(len(A))), l, z)
                for l, z in M
            ]
        ),
        [],
    )


def erase(I, O, f):  # f(0)=0, degree at most two
    L = [f(1 << i) for i in range(len(I))]
    g = []
    for k, q in enumerate(O):
        g.append(f"HMR q{q} b12")
        for i, a in enumerate(I):
            if (L[i] >> k) & 1:
                g.append(f"Z q{a} if b12")
            for j in range(i):
                if ((f((1 << i) | (1 << j)) ^ L[i] ^ L[j]) >> k) & 1:
                    g.append(f"CZ q{a} q{I[j]} if b12")
    return g


def pos():
    def W(start, n):
        return list(range(start, start + n))

    D, Y, X, P, H, I, U, V, F = [
        W(s, n)
        for s, n in [
            (0, 12),
            (12, 12),
            (24, 12),
            (36, 6),
            (42, 3),
            (45, 3),
            (48, 6),
            (54, 12),
            (66, 11),
        ]
    ]
    back = linplace(D, basis)
    g = back[::-1]
    clean = []

    def stage(A, B, f, ops):
        g.extend(ops)
        clean[:0] = erase(A, B, f)

    for A, B, m, M, delta in [(D, P, m64, mask64, 8), (P, H, m8, mask8, 1)]:
        n = len(B)
        lo, hi = A[:n], A[n:]

        def norm(t):
            a, b = t % (1 << n), t >> n
            return m(a, a) ^ m(a, b) ^ m(delta, m(b, b))

        stage(A, B, norm, lmap(A, B, norm) + prod(lo, hi, B, M))
    inv8 = lambda t: pw(t, 6, m8)
    ops = lmap(H, I, inv8)
    for i in range(3):
        for j in range(i):
            z = inv8((1 << i) | (1 << j)) ^ inv8(1 << i) ^ inv8(1 << j)
            ops += tog([H[i]], [H[j]], row(I, z))
    stage(H, I, inv8, ops)
    for A, B, C, m, M in [(P, I, U, m8, mask8), (D, U, V, m64, mask64)]:
        n = len(B)
        lo, hi = A[:n], A[n:]
        conj = lambda x: (x ^ (x >> n)) & ((1 << n) - 1)

        def res(t):
            a, b = t % (1 << (2 * n)), t >> (2 * n)
            return m(conj(a), b) ^ (m(a >> n, b) << n)

        stage(A + B, C, res, prod(A, B, C[:n], M, conj) + prod(hi, B, C[n:], M))
    flip = [f"X q{q}" for q in X]
    g += flip
    undo = []
    for a, b, q in zip(X[:1] + F[:-1], X[1:], F):
        g.append(f"CCX q{a} q{b} q{q}")
        undo[:0] = erase([a, b], [q], lambda t: int(t == 3))
    for i, a in enumerate(Y):
        g.append(f"CCX q{F[-1]} q{a} q77")
        for j, z in enumerate(basis):
            for k in bits(mul(1 << i, z)):
                g.append(f"CZ q77 q{V[j]} if b{k}")
        g += erase([F[-1], a], [77], lambda t: int(t == 3))
    return g + undo + flip + clean + back
```

**B1. All input pairs for the multiply-accumulate.** Each three-hex-digit pair is an input parity mask and an output mask, with bit 0 the polynomial constant. The same parity mask acts on each input. A complete run checks 256 batches of 65,536 pairs.

```python
hexpairs = """141/b75 110/5a7 7e0/974 051/ed2 6a1/cd3 6f0/7a6
f0f/3fe 250/da6 260/90b d5f/e58 d6f/4ad 030/753
a39/d18 8ea/12d 664/0e1 2d3/c35 c5d/1cc e8e/cd4
f27/063 872/950 09c/4ef 755/933 fbb/dbf 8ee/ddc
189/6db 334/1b7 1fe/2fa 2bd/76c 077/34d 2ca/596
f67/003 8fc/4fb f8e/df2 79b/4f8 0e9/909 772/90a
2d9/42e 13e/19f 0da/b78 3e7/5b1 203/ae7 1e4/ec9"""
A, B, C = [list(range(k, k + 12)) for k in (0, 12, 24)]
gm = []
for t in hexpairs.split():
    u, z = (int(q, 16) for q in t.split("/"))
    gm += tog(row(A, u), row(B, u), row(C, z))
import hashlib
import numpy as np

p = "\n".join(gm) + "\n"
mc = km.Circuit(p)
print(mc.num_qubits, mc.operation_statistics(), hashlib.sha256(p.encode()).hexdigest())
look = [1]
for i in range(1, 4095):
    look.append(mul(look[-1], 2))
assert len(set(look)) == 4095
lx = np.zeros(4096, dtype=np.int32)
lx[look] = np.arange(4095)
ex = np.array(look * 2, dtype=np.int32)
sim = km.Simulator(batch_size=65536, seed=20261225)
z = np.arange(65536, dtype=np.int32)
xx = z & 4095
for step in range(256):
    yy = (z >> 12) | (step << 4)
    zz = (xx ^ yy ^ 313) & 4095
    rr = ex[lx[xx] + lx[yy]]
    rr[(xx * yy) == 0] = 0
    inp = np.vstack(
        [((v[None, :] >> np.arange(12)[:, None]) & 1).astype(bool) for v in (xx, yy, zz)]
    )
    qv = list(map(km.q, A + B + C))
    sim.clear_for_shot()
    sim.write_across_shots(qv, inp)
    sim.do(mc)
    inp[24:] ^= ((rr[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    assert np.array_equal(inp, sim.read_across_shots(qv))
    assert not sim.read_phase_flipped_across_shots().any()
print("all pairs passed", 256 * 65536)
assert mc.operation_statistics().num_toffoli_like == 42 and mc.num_qubits == 36
```

**B2. Position phase.** The input order is derivative, evaluator, locator, with classical mask bits 0 through 11. The basis change acts on the derivative register and is reversed at the end. Use a fresh measurement bit or a proven-dead bit for local `b12` in the enclosing decoder.

```python
import numpy as np
from collections import Counter
import hashlib

g = pos()
pg = "\n".join(g) + "\n"
print(Counter(x.split(" ")[0] for x in g), hashlib.sha256(pg.encode()).hexdigest())
c = km.Circuit(pg)
print(c.num_qubits, c.num_bits, c.operation_statistics())
B = 4096
sim = km.Simulator(batch_size=B, seed=20261225)
rng = np.random.default_rng(20261225)


def batch(x):
    return ((np.asarray(x)[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)


Q = lambda n, k: [km.q(x) for x in range(n, n + k)]
inputs = Q(0, 36)
cb = [km.b(i) for i in range(12)]
D = np.arange(B)
inv = [pw(i, 4094) for i in range(B)]
for k in range(64):
    mask = rng.integers(0, B, B) if k >= 12 else np.full(B, 1 << k)
    y = rng.integers(0, B, B)
    x = np.zeros(B, dtype=int) if k < 32 else rng.integers(0, B, B)
    expect = np.array(
        [
            a == 0 and (mul(int(b), inv[j]) & int(m)).bit_count() % 2 == 1
            for j, (a, b, m) in enumerate(zip(x, y, mask))
        ]
    )
    data = np.vstack([batch(t) for t in (D, y, x)])
    sim.clear_for_shot()
    sim.write_across_shots(inputs, data)
    sim.write_across_shots(cb, batch(mask))
    sim.do(c)
    assert np.array_equal(data, sim.read_across_shots(inputs))
    assert np.array_equal(batch(mask), sim.read_across_shots(cb))
    assert not any(sim.read_across_shots(Q(36, c.num_qubits - 36), out=int))
    actual = sim.read_phase_flipped_across_shots()
    assert np.array_equal(actual, expect)
assert c.operation_statistics().num_toffoli_like == 98 and c.num_qubits == 78
print("success", B * 64)
```

**B3. Classical RiBM cross-check.** Run with the definitions at the start of Appendix B. This verifies locator coefficients for the stated sample, without generating a reversible solver.

```python
import random


def ribm(s):
    t = len(s) // 2
    P = Q = s + [0] * t + [1]
    k, g = 0, 1
    for _ in range(2 * t):
        d = P[0]
        shift = P[1:] + [0]
        P = [mul(g, a) ^ mul(d, b) for a, b in zip(shift, Q)]
        if d and k >= 0:
            Q, g, k = shift, d, -k - 1
        else:
            k += 1
    C = P[t : 2 * t + 1]
    assert C[0] and not any(P[2 * t + 1 :])
    return [mul(a, pw(C[0], 4094)) for a in C]


rng = random.Random(20261225)
for w in range(36):
    s = [0] * 70
    locator = [1] + [0] * 35
    for j in rng.sample(range(4095), w):
        x = pw(2, j)
        mag = rng.randrange(1, 4096)
        for k in range(70):
            mag = mul(mag, x)
            s[k] ^= mag
        for k in range(35, 0, -1):
            locator[k] ^= mul(locator[k - 1], x)
    assert ribm(s) == locator
print("RiBM, one locator for each of 36 weights passed")
```

### Appendix C. Pairwise optimization of chemistry factors

These checks use synthetic real arrays and one toy example. In the actual scorer, evaluate feasibility after each accepted change, including the strict normalization bounds.

```python
from math import atan2, cos, sin, pi
import numpy as np


def mix(u, v, t):
    return cos(t) * u + sin(t) * v, -sin(t) * u + cos(t) * v


def pair_opt(u, v):
    # All changes of sign of either row reduce to the same event mod pi/2.
    cuts = sorted({0.0, pi / 2} | {atan2(-a, b) % (pi / 2) for a, b in zip(u, v) if a or b})
    cand = list(cuts)
    for l, r in zip(cuts, cuts[1:]):
        s, t = map(np.sign, mix(u, v, (l + r) / 2))
        a, b, c, d = s @ u, s @ v, t @ v, -(t @ u)
        P = (a * a + c * c - b * b - d * d) / 2
        Q = a * b + c * d
        theta = atan2(Q, P) / 2
        cand.extend(x for x in (theta, theta + pi / 2, theta + pi) if l < x < r)

    def loss(x):
        return sum(abs(z).sum() ** 2 for z in mix(u, v, x)) / 4

    opt = min(cand, key=loss)
    return opt, loss(0), loss(opt)


def sweep(w, W):
    # One rho group. Here W is the identity offset column.
    w = w.copy().astype(float)
    W = W.copy().astype(float)
    for i in range(len(W)):
        for j in range(i):
            V = np.c_[w, W + w.sum(axis=1)]
            t, f0, f1 = pair_opt(V[i], V[j])
            if f1 < f0 - 1e-12:
                w[i], w[j] = mix(w[i], w[j], t)
                W[i], W[j] = mix(W[i], W[j], t)
    return w, W


def lam(w, W):
    return ((abs(w).sum(axis=1) + abs(W + w.sum(axis=1))) ** 2).sum() / 4


rng = np.random.default_rng(20261225)
w = np.array([[1.0, 1.0], [1.0, -1.0]])
W = np.zeros(2)
print(lam(w, W), lam(*sweep(w, W)))
for _ in range(100):
    w = rng.normal(size=(5, 7))
    W = rng.normal(size=5)
    z, Z = sweep(w, W)
    assert np.allclose(z.T @ z, w.T @ w) and np.allclose(z.T @ Z, w.T @ W)
    assert np.allclose(Z @ Z, W @ W) and lam(z, Z) <= lam(w, W) + 1e-10
for _ in range(100):
    u, v = rng.normal(size=(2, 6))
    t, f0, f1 = pair_opt(u, v)
    x = np.arange(4097).reshape((-1, 1)) * (np.pi / 8192)
    a = np.cos(x) * u + np.sin(x) * v
    b = np.cos(x) * v - np.sin(x) * u
    g = (np.abs(a).sum(axis=1) ** 2 + np.abs(b).sum(axis=1) ** 2) / 4
    assert f1 <= g.min() + 1e-10
print("100 invariance and 100 angle-grid checks passed")
```

### Appendix D. Santa portfolio closure and the optimality test

Inputs below are relative to the [Santa project](D:/tri-model-blitz/03-santa-2026-elf-calc/README.md). Begin the snippet in the parent directory `D:\tri-model-blitz`. The digest of the result is computed from a canonical in-memory JSON map, with sorted IDs and compact separators. It is not a CSV hash.

| Input | SHA-256 |
|---|---|
| [Fixture](D:/tri-model-blitz/03-santa-2026-elf-calc/data/synthetic_practice_200.csv) | `b38e20c80d0e9166695f71f5b6d542867ce4757ae3cc4743d1d57fbf6f6f1bd3` |
| [Fused](D:/tri-model-blitz/03-santa-2026-elf-calc/results/submission_fused.csv) | `6c00e17a5201a43412f5687186980ad56a2851909489bdde8ed9cbf67e5a3715` |
| [Astra](D:/tri-model-blitz/03-santa-2026-elf-calc/results/submission.csv) | `48a7029993026973a834c39163184b79acfe21f48517098e54464865957f379a` |
| [Neon](D:/tri-model-blitz/03-santa-2026-elf-calc/results/submission_neon_on_200.csv) | `b178a0e0cdf1ab04829f8e55af92a1bb110ab8e2d57a8c0946181001254099de` |
| Result map | `f3b3be3d9db3ef56077973e5b995a6d4de552dccc21ad1f468cf38cb43acdf27` |

```python
from collections import Counter, defaultdict
import csv, json, hashlib, math, os

os.chdir("03-santa-2026-elf-calc")
tp = "data/synthetic_practice_200.csv"
sp = "results/submission_fused.csv"
rows = {
    p["id"]: (
        json.loads(p["starting_values"]),
        json.loads(p["targets"]),
        int(p["value_limit"]),
        int(p["registers"]),
    )
    for p in csv.DictReader(open(tp))
}
sub = {p["id"]: json.loads(p["program"]) for p in csv.DictReader(open(sp))}
assert rows.keys() == sub.keys() and len(sub) == 200
from collections import defaultdict, Counter
import random


def calc(op, x, y):
    if op == "+":
        return x + y
    if op == "*":
        return x * y
    if op == "-":
        return x - y
    assert op == "/" and x % y == 0
    return x // y


def improve(start, goals, L, R, old, others=(), tries=3):
    vals = dict.fromkeys(start)
    for chain in [old, *others]:
        reg = start + [None] * (R - len(start))
        for op, i, j, k in chain:
            reg[k] = calc(op, reg[i], reg[j])
            vals[reg[k]] = None
    src = set(start)
    tgt = set(goals)
    nodes = list(vals)
    order = {v: i for i, v in enumerate(nodes)}
    adj = defaultdict(list)
    for i, x in enumerate(nodes):
        for y in nodes[: i + 1]:
            a, b = max(x, y), min(x, y)
            for op, u, v, z in [
                ("+", a, b, a + b),
                ("-", a, b, a - b),
                ("*", a, b, a * b),
                ("/", a, b, a // b if a % b == 0 else 0),
            ]:
                if z in vals and z not in src and z != a and z != b:
                    adj[a].append((b, z, op, u, v))
                    if a != b:
                        adj[b].append((a, z, op, u, v))

    def closure(skip):
        q = list(start)
        used = set(start)
        parent = {}
        for x in q:
            for y, z, op, u, v in adj[x]:
                if y in used and z not in used and z not in skip:
                    q.append(z)
                    used.add(z)
                    parent[z] = (op, u, v)
        if tgt <= used:
            return parent

    def emit(p, seq):
        sol = []
        done = set(src)

        def dfs(z):
            if z in done:
                return
            op, x, y = p[z]
            if order[x] < order[y]:
                dfs(x)
                dfs(y)
            else:
                dfs(y)
                dfs(x)
            done.add(z)
            sol.append((op, x, y, z))

        for t in seq:
            dfs(t)
        use = Counter(x for _, a, b, _ in sol for x in (a, b))
        loc = {x: i for i, x in enumerate(start) if use[x]}
        free = set(range(R)) - set(loc.values())
        out = []
        for op, x, y, z in sol:
            i, j = loc[x], loc[y]
            for a in (x, y):
                use[a] -= 1
                if use[a] == 0:
                    free.add(loc.pop(a))
            if not free:
                return None
            k = min(free)
            out.append((op, i, j, k))
            if use[z]:
                free.remove(k)
                loc[z] = k
        return out

    best = old
    h = [x for x in nodes if x not in src | tgt]
    rng = random.Random(137)
    for t in range(tries):
        if t == 1:
            h.reverse()
        if t >= 2:
            rng.shuffle(h)
        skip = set()
        for v in h:
            skip.add(v)
            if closure(skip) is None:
                skip.remove(v)
        p = closure(skip)
        for seq in [sorted(goals, key=order.get), goals, goals[::-1]]:
            r = emit(p, seq)
            if r is not None and len(r) < len(best):
                best = r
    return best


def validate(start, t, L, R, ops):
    r = start + [None] * (R - len(start))
    seen = set(start)
    assert len(ops) <= 4096
    for op, i, j, k in ops:
        assert 0 <= min(i, j, k) <= max(i, j, k) < R
        a, b = r[i], r[j]
        assert a and b
        assert op in ["+", "-", "*", "/"] and (op != "/" or a % b == 0)
        z = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
        assert 1 <= z <= L
        seen.add(z)
        r[k] = z
    assert set(t) <= seen


others = [
    {p["id"]: json.loads(p["program"]) for p in csv.DictReader(open("results/" + name))}
    for name in ("submission.csv", "submission_neon_on_200.csv")
]
stat = defaultdict(Counter)
single = single_wins = 0
good = {}
for i, v in rows.items():
    old = sub[i]
    candidates = [d[i] for d in others if d[i] != old]
    for cand in [old] + candidates:
        validate(*v, cand)
    out = improve(*v, old)
    validate(*v, out)
    single += len(out)
    single_wins += int(len(out) < len(old))
    if candidates:
        out = min(out, improve(*v, old, candidates), key=len)
    validate(*v, out)
    good[i] = out
    d = len(sub[i]) - len(out)
    stat[i.split("_")[1]].update(saved=d, wins=int(d > 0), after=len(out))
print(single, single_wins)
assert (single, single_wins) == (13406, 82)
assert sum(map(len, good.values())) == 13351
print(dict(stat), sum(stat.values(), Counter()))
print(
    [
        (k, len(sub[k]), len(good[k]))
        for k in sorted(rows, key=lambda i: len(good[i]) - len(sub[i]))[:12]
    ]
)
print(
    [(k, good[k]) for k in sorted(rows, key=lambda i: len(good[i])) if len(good[k]) < len(sub[k])][
        :1
    ]
)
digest = hashlib.sha256(
    json.dumps(good, separators=(",", ":"), sort_keys=True).encode()
).hexdigest()
print(digest)
assert digest == "f3b3be3d9db3ef56077973e5b995a6d4de552dccc21ad1f468cf38cb43acdf27"
from itertools import combinations


def checktiny(start, t, L):
    T = set(t)
    S = set(start)

    def closure(P):
        known = dict.fromkeys(start)
        q = list(start)
        for a in q:
            for b in list(known):
                u, v = max(a, b), min(a, b)
                for c, op in [
                    (u + v, "+"),
                    (u - v, "-"),
                    (u * v, "*"),
                    (u // v if u % v == 0 else 0, "/"),
                ]:
                    if c in P and c not in known:
                        known[c] = (op, u, v)
                        q.append(c)
                        if T <= known.keys():
                            return known

    for k in range(3):
        for hs in combinations(sorted(set(range(1, L + 1)) - T - S), k):
            w = closure(T | set(hs))
            if w is not None:
                return hs, w


assert checktiny(*rows["synthetic_tight_0149"][:3]) is None
assert len(good["synthetic_tight_0149"]) == 9
print("Small-instance certificate passed.")
```
