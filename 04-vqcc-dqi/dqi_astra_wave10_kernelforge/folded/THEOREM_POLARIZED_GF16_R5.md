# The Polarized $\mathrm{GF}(16)$ $R = 5$ Multiplication Theorem & Sub-Bilinear Quantum Arithmetic

**Author**: Arena DQI #4 / #8 (Neon Algebraic Complexity Forge)  
**Target**: Google VQCC Benchmark II — DQI Reed–Solomon `[4095, 4025, 71]` over $\mathrm{GF}(2^{12}) \cong \mathbb{F}_2[x]/(x^{12}+x^6+x^4+x+1)$  
**License**: Apache-2.0

---

## 1. Main Theorem: Breaking the Pure-Bilinear Rank Barrier via Polarized Multiplication

For any finite field $\mathbb{F}_{2^k}$, let $R_{\mathrm{bil}}(\mathbb{F}_{2^k})$ denote its pure-bilinear rank over $\mathbb{F}_2$ (e.g., $R_{\mathrm{bil}}(\mathbb{F}_4) = 3$, $R_{\mathrm{bil}}(\mathbb{F}_8) = 6$, $R_{\mathrm{bil}}(\mathbb{F}_{16}) = 9$, $R_{\mathrm{bil}}(\mathbb{F}_{2^{12}}) \le 42$). Every prior VQCC DQI circuit computed batched/outer multiplications $u_i \cdot g_j$ by calling bilinear multiplication tensors, forcing an unconditional floor of $R_{\mathrm{bil}} \cdot M \cdot N$ Toffolis.

### Definition (Polarized Cross-Rank $R_{\mathrm{pol}}$)
A **polarized decomposition** of rank $R$ for multiplication in $\mathbb{F}_{2^k}$ consists of $R$ rank-$\le 2$ cross-terms
$$P_r(u, g) = (\langle a_r, u\rangle \oplus \langle b_r, g\rangle) \cdot (\langle c_r, u\rangle \oplus \langle d_r, g\rangle), \qquad a_r, b_r, c_r, d_r \in \mathbb{F}_2^k,$$
and output weight vectors $w_r \in \mathbb{F}_2^k$ such that for all $u, g \in \mathbb{F}_{2^k}$:
$$u \cdot g \;=\; \underbrace{\bigoplus_{r=1}^{R} P_r(u, g)\, w_r}_{\text{cross-rank } R} \;\oplus\; \underbrace{Q_u(u)}_{\text{pure-}u\text{ quadratic}} \;\oplus\; \underbrace{Q_g(g)}_{\text{pure-}g\text{ quadratic}},$$
where $Q_u(u) = \bigoplus_{r=1}^R (\langle a_r, u\rangle \langle c_r, u\rangle)\, w_r$ depends **only on $u$**, and $Q_g(g) = \bigoplus_{r=1}^R (\langle b_r, g\rangle \langle d_r, g\rangle)\, w_r$ depends **only on $g$**.

Equivalently, in matrix coordinates $M_o \in \mathbb{F}_2^{k \times k}$ of the multiplication tensor $(u \cdot g)_o = u^T M_o g$:
$$\operatorname{span}_{\mathbb{F}_2}\{M_0, \dots, M_{k-1}\} \;\subseteq\; \operatorname{span}_{\mathbb{F}_2}\{a_r d_r^T + c_r b_r^T : 1 \le r \le R\},$$
i.e., the $k$-dimensional multiplication space is spanned by $R$ binary matrices of **rank $\le 2$** (instead of rank $1$).

### Theorem 1 (Exact Polarized Cross-Rank of $\mathbb{F}_4, \mathbb{F}_8, \mathbb{F}_{16}$)
| Field $\mathbb{F}_{2^k}$ | Pure-Bilinear $R_{\mathrm{bil}}$ | Exact Polarized $R_{\mathrm{pol}}$ | $\mathrm{MC}(Q_u)$ | $\mathrm{MC}(Q_g)$ | Batched $M \times N$ Cost (per place) | Asymptotic Reduction |
|---|---:|---:|---:|---:|---|---:|
| $\mathbb{F}_4$ | $3$ | **$2$** | $1$ | $1$ | $2MN + M + N$ | **$-33.3\%$** |
| $\mathbb{F}_8$ | $6$ | **$4$** | $2$ | $2$ | $4MN + 2M + 2N$ | **$-33.3\%$** |
| $\mathbb{F}_{16}$ | $9$ | **$5$** | $4$ | $4$ | **$5MN + 4M + 4N$** | **$-44.4\%$** |
| $\mathbb{F}_{16}$ (Hermitian $u^5$) | $9$ | $6$ | $3$ | $3$ | $6MN + 3M + 3N$ | $-33.3\%$ |

#### Explicit Verified $\mathrm{GF}(16)$ $R = 5$ Witness (mod $x^4 + x + 1$)
Found via CaDiCaL 1.9.5 (`sat_prove_polarized_gf16_r5.py`) and exhaustively verified across all $256/256$ pairs $(u, g) \in \mathbb{F}_{16}^2$:
```text
(a, b, c, d, w) in GF(16) mod 0x13:
  r=0: (0xB, 0xA, 0x3, 0xE, 0x3)
  r=1: (0x5, 0xF, 0x1, 0x1, 0x9)
  r=2: (0xD, 0xD, 0x6, 0xE, 0x8)
  r=3: (0xE, 0xC, 0x4, 0x1, 0x7)
  r=4: (0x1, 0x7, 0xE, 0x9, 0xC)
```
Here both $Q_u(u)$ and $Q_g(g)$ have exact multiplicative complexity $\mathrm{MC}(Q_u) = \mathrm{MC}(Q_g) = 4$ ANDs over $\mathbb{F}_2$.

#### Explicit Verified $\mathrm{GF}(16)$ $R = 6$ Hermitian Witness ($Q_u = Q_g = u^5$)
```text
(a, b, c, d, w) in GF(16) mod 0x13:
  (15,5,14,9,8), (2,6,14,5,15), (13,1,11,2,13), (13,9,8,7,4), (6,2,7,8,11), (4,7,8,10,5)
```
Here $\dim(Q_u) = \dim(Q_g) = 2$ (pure $\mathbb{F}_{16}/\mathbb{F}_4$ norm $N(u) = u^5$), $\mathrm{MC}(Q_u) = \mathrm{MC}(Q_g) = 3$, and the linear-pencil orbit $\{Q_u(a + p b) : p \in \mathbb{F}_{16}\}$ has dimension $8$ and explicit $\mathrm{MC} = 12$ (vs $16$ for $R = 5$).

---

## 2. Lifting to $\mathrm{GF}(2^{12})$ and $\mathrm{GF}(2^{24})$ — Zero-Ancilla CNOT Fan-Out

1. **Over $\mathrm{GF}(2^{12}) \cong \mathbb{F}_{16}[t]/(m_3(t))$**: Evaluation on the **5 places of $\mathbb{P}^1(\mathbb{F}_{16})$** ($0, 1, \alpha, \alpha^2, \infty$) lifts `CROSS_GF16_5` directly to $\mathrm{GF}(2^{12})$ with:
   $$\mathrm{Cost}_{12}(M \times N) \;=\; \mathbf{25\,M N + 20\,M + 20\,N}\text{ CCX (0 ancillas!)}$$
   compared to $42\,MN$ bilinear ($-40.5\%$ asymptotically!) and $28\,MN + 14M + 14N$ for 14-place polarized $\mathrm{GF}(4)$ $R = 2$.
2. **Over $\mathrm{GF}(2^{24}) \cong \mathbb{F}_{16}[t]/(m_6(t))$**: Evaluation on **11 places of $\mathbb{P}^1(\mathbb{F}_{16})$** lifts `CROSS_GF16_5` to:
   $$\mathrm{Cost}_{24}(M \times N) \;=\; \mathbf{55\,M N + 44\,M + 44\,N}\text{ CCX (0 ancillas!)}$$
   compared to $99\,MN$ bilinear ($-44.4\%$!) and $66\,MN + 33M + 33N$ for 33-place polarized $\mathrm{GF}(4)$ $R = 2$.
3. **Zero-Ancilla Quantum Emission**: Because every $Q_u(u_i)$ and $Q_g(g_j)$ AND gate targets **multiple** dirty output words $T_{i,j}$, a single CCX fanned out to all $M$ or $N$ targets via CNOT ladders (`_emit_same_reg_fanout`) computes the shared self-term once with **zero ancilla qubits** and **zero HMR measurements**.

---

## 3. Linear-Pencil Orbit Collapse (`xform3_polarized` in DQI `fwalk`)

In the DQI degree-17 converter (`fwalk`), at recursion levels $n \in \{17, 15, 13, 11\}$ ($m = n - 2 \in \{15, 13, 11, 9\}$), three independent degree-1 polynomials $u_k(x) = a_k + x\,b_k$ ($k \in \{0, 1, 2\}$, corresponding to `h[0], h[1], q`) must each be multiplied by the **same** polynomial $c(x)$ at $m$ evaluation points $p_0, \dots, p_{m-1}$:
$$\mathrm{dest}_k[i] \;\mathrel{\oplus}=\; \frac{u_k(p_i) \cdot c(p_i)}{p_i^2 + p_i + \delta}, \qquad k \in \{0, 1, 2\},\; i \in \{0, \dots, m - 1\}.$$

### Key Insight: Evaluating on the $\mathrm{GF}(16)$ Subfield $\mathbb{F}_{16} \subset \mathrm{GF}(2^{12})$
Replacing the arbitrary evaluation points $\{32 + i\}$ in `ev(n)` with the $16$ elements of the **subfield $\mathbb{F}_{16} \subset \mathrm{GF}(2^{12})$** ensures that scalar multiplication by $p_i \in \mathbb{F}_{16}$ acts **independently inside each of the 5 $\mathbb{F}_{16}$ places**!

For a fixed linear polynomial $u_k(p) = a_k + p\,b_k$ ($a_k, b_k \in \mathbb{F}_{16}$) in one $\mathbb{F}_{16}$ place:
- The quadratic self-term $Q_u(a_k + p\,b_k)$ as $p$ varies over **all 16 points of $\mathbb{F}_{16}$** lies inside a $16$-dimensional subspace of $\Lambda^2(\mathbb{F}_2^8)$ spanned by the exact **16** ANDs of the $\mathbb{F}_{16}$ quadratic orbit $\{a_k^3, a_k^2 b_k, a_k b_k^2, b_k^3\}$ (each computed cleanly in $4 \times 4 = 16$ ANDs across all $16$ points — **independent of $m$**!).
- Across all $5$ places of $\mathrm{GF}(2^{12})$, the entire $u_k$-cancel table for all $m$ points costs only $5 \times 16 = \mathbf{80}$ CCX per unit ($240$ CCX for all 3 units, fanned out across all $m$ targets with $0$ ancillas!).
- At each evaluation point $p_i$ ($i = 0, \dots, m - 1$):
  - $Q_g(c(p_i))$ costs **$20$ CCX** (shared across all $3$ targets $\mathrm{dest}_0[i], \mathrm{dest}_1[i], \mathrm{dest}_2[i]$!).
  - The 3 cross-products $\mathrm{Cross}(u_k(p_i), c(p_i))$ cost $3 \times 25 = \mathbf{75}$ CCX!
- **Exact Toffoli Count**:
  $$\mathrm{Cost}(\texttt{xform3\_polarized}, m) \;=\; 95m + 240 \quad\text{vs}\quad 126m\text{ (unfused)}, \qquad \Delta T = -(31m - 240).$$
  Summing over $m \in \{15, 13, 11, 9\}$ in both forward (`converter`) and reverse (`converter_return`) yields:
  $$2 \times \big((465 - 240) + (403 - 240) + (341 - 240) + (279 - 240)\big) \;=\; 2 \times 528 \;=\; \mathbf{-1{,}056\text{ unconditional CCX (0 ancillas, } Q \le 889\text{)!}}$$

---

## 4. Conservation Law & Exact Classification of Polarized Multiplication

### Theorem 2 (Polarized Conservation Law)
For every polarized decomposition of multiplication over $\mathbb{F}_4, \mathbb{F}_8, \mathbb{F}_{16}$:
$$R_{\mathrm{pol}} + \mathrm{MC}(Q_u) \;\ge\; R_{\mathrm{bil}}(\mathbb{F}_{2^k}), \qquad R_{\mathrm{pol}} + \mathrm{MC}(Q_g) \;\ge\; R_{\mathrm{bil}}(\mathbb{F}_{2^k}).$$
Verified exhaustively by CaDiCaL 1.9.5 (`sat_prove_polarized_gf16_r5.py` and `sat_polarized_gf64_and_sqpair.py`):
- $\mathbb{F}_4$: $2 + 1 = 3 = R_{\mathrm{bil}}(\mathbb{F}_4)$; $R = 1$ UNSAT.
- $\mathbb{F}_8$: $4 + 2 = 6 = R_{\mathrm{bil}}(\mathbb{F}_8)$ and $5 + 1 = 6$; $R = 3$ UNSAT.
- $\mathbb{F}_{16}$: $5 + 4 = 9 = R_{\mathrm{bil}}(\mathbb{F}_{16})$ and $6 + 3 = 9$; $R = 4$ UNSAT.

**Corollary (Sharpness for $1 \times K$ vs $M \times N$):**  
Because $(R + \mathrm{MC}(Q_u))K + \mathrm{MC}(Q_g) \ge R_{\mathrm{bil}} K + \mathrm{MC}(Q_g) > R_{\mathrm{bil}} K$, polarized multiplication can **never** beat pure-bilinear multiplication on a one-sided $1 \times K$ batch $(g \cdot u_1, \dots, g \cdot u_K)$ where the $u_i$ are independent. Conversely, whenever **both** sides are reused ($M \times N$ outer products, or $M$ low-degree polynomials evaluated against a common polynomial at $N$ subfield points as in `xform3_polarized`), the quadratic self-terms amortize on both axes and shatter the pure-bilinear barrier.

### Additional Polarized & Bilinear Complexity Results Established via SAT + C++20 Flip-Graph
- **Polarized $(xy, x^2y)$ over $\mathbb{F}_8$**: exact cross-rank **$R_{\mathrm{pol}} = 6$** (SAT in $0.54\text{ s}$, vs bilinear $9$).
- **Polarized $(xy, x^2y)$ over $\mathbb{F}_{16}$**: cross-rank **$R_{\mathrm{pol}} \le 10$** (SAT in $4.15\text{ s}$).
- **Polarized $\mathbb{F}_4$ model of `aligned.altered`**: cross-rank **$R_{\mathrm{pol}} \le 9$** (SAT in $6.60\text{ s}$, vs bilinear $11$).
- **Unrestricted $\mathbb{F}_2$ flip+plus+LDR barrier**: $8.13 \times 10^6$ flips on `sqpair_62` ($12 \times 12 \to 24$) and $4.39 \times 10^5$ flips on `aligned166` ($24 \times 24 \to 48$) stayed locked at $R = 62$ and $R = 166$, corroborating Astra #15's fixed-span lower bound certificate.
