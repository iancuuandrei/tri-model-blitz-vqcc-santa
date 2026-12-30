# InvSqrt · Curvature-Absorbing Nonuniform / Redundant Quotient Codes (`grid_digits`)

**Verdict: Rigorous negative result for sub-58,000 on 36 qubits within the curved-grid / online-warped split-`DIV2` and signed-digit $\frac{3}{2}P^2$ families.**

We designed, screened, and verified two new full-domain passing integer architectures after linear `DIV1` (all 3,133,452 inputs, zero phase/range/wrap failures, 33-angle + T LP fit), proved an exact bijectivity threshold for online remainder warping, computed GF(2) multiplicative-rank lower bounds, and emitted and simulated 36-qubit reversible gate prototypes on `chair/fusion36`'s unmodified `core.Tape` + `K.Sim`. No KMB circuit was emitted and no official verifier/salt run was performed; the verified baseline remains `chair/fusion36` at **59,791.83993** (`Q=36`, 1422 products + 238.88444 phase).

---

## 1. Structural Derivation (Proved)

After `NORM + ROOT + CENTRE` ($n = x \cdot 4^k$, $q = \lfloor\sqrt{n}/8\rfloor$, $d = 2q+1$, $c = 4d$, $g = n - c^2$), linear `DIV1` (`new_linear`, 259.0 T at $f=5$, 281.5 T at $f=6$) and linear `DIV2` produce $p \approx -2^{21} g / d^2 \in [-2^{18}, 2^{18})$, requiring:
$$U_{\text{ideal}}(p) = 2^{27}\!\left(\left(1 - \frac{p}{2^{25}}\right)^{-1/2} - 1\right) = 2p + \frac{3}{2}\frac{p^2}{2^{25}} + \frac{5}{4}\frac{p^3}{2^{50}} + O(0.14),$$
with tolerance $|U - U_{\text{ideal}}| \lesssim 8$ units before `MAIN` rounding and 33-angle fitting.

1. **Why fixed/borrowed-sign nonuniform digit weights cannot alone absorb curvature:**
   - Any fixed-weight linear sum $\sum w_j a_j$ of signed digits $a_j \in \{-1, +1\}$ is odd and cannot match the even quadratic $+\frac{3}{2}p^2/2^{25}$ (max $3048$ units of $U$).
   - Borrowing only the top sign $a_1$ gives $c_0 + c_1 |p|$ (2 linear pieces), leaving minimax error $\frac{1}{8} \times 3048 \approx 381$ units ($48\times$ tolerance).
   - Piecewise-linear approximation on $2^{k-1}$ dyadic magnitude bins ($k$ top signed digits $z_1\dots z_k$, bin half-width $2^{18-k}$) leaves quadratic error $\pm 3 \cdot 2^{8-2k}$ units of $U$: $\pm 12$ ($k=4$), $\pm 3$ ($k=5$), $\pm 0.75$ ($k=6$, centered). Combined with `DIV1` + `DIV2` + `MAIN` rounding, full-domain 33-angle feasibility requires $k = 6$ and $f = 6$.

2. **Concrete new formula — Bijective Online-Warped Split-`DIV2` (`Arch B`):**
   Unlike curved-`DIV1` (`direct`/`implicit`/`boolean`), curvature in `DIV2` ($p$-space) is **completely independent of $d$**:
   - Run $k$ ordinary linear `DIV2` steps ($d \ll (9-j)$, zero extra gates), yielding $z_1\dots z_k$ (bin center $p_{\text{head}}$) and exact signed remainder $D_k = r_k / 2$ of width $19-k$.
   - Split $D_k = 2^{s_{\text{lo}}} D_{\text{hi}} + D_{\text{lo}}$ ($D_{\text{mid}} = 2^{s_{\text{lo}}} D_{\text{hi}} + 2^{s_{\text{lo}}-1}$). Allocate 1 LSB wire (`r_lsb = 0`, representing $2 D_k$) and warp **once** in-place:
     $$r_k' = 2 D_k + \Delta_r(z_1\dots z_k, D_{\text{hi}}), \qquad \Delta_r = \left\lfloor \frac{3 p_{\text{head}} D_{\text{mid}} + 2^{24}}{2^{25}} \right\rfloor.$$
   - **Exact injectivity theorem (proved & exhaustively checked over all $2^k \cdot 2^{19-k} = 524{,}288$ states):** Because $2\eta = 3 p_{\text{head}}/2^{25}$ can be negative ($p < 0$, shrinking map, $|2\eta| \le 0.0231$), $D_k \mapsto D_k + \lfloor \eta D_k \rfloor$ collides on $\sim 1.1\%$ of integers. Doubling to $2 D_k + \Delta_r$ guarantees gap $r_k'(D_k+1) - r_k'(D_k) \ge 2 - \lceil 2|\eta|\cdot 2^{s_{\text{lo}}}\rceil \ge 1$ iff $2|\eta|\cdot 2^{s_{\text{lo}}} < 1$, i.e. **$s_{\text{lo}} \le 5$**.
     - Exhaustive check (`full_domain.json`): $k \in \{5,6\}, s_{\text{lo}} \in \{4,5\} \implies$ **0 collisions (`min_gap = +1`)**; $s_{\text{lo}} = 6 \implies$ **335–341 collisions (`min_gap = 0`)**.
   - **Overlap requirement:** On the expanding branch ($p > 0, \eta > 0$), $|r_k'|$ stretches up to $1.0115 \cdot 2^{9-k} d$, causing `45–122` wraps per 65,536 inputs if `n_extra = 0`. One redundant overlap row (`n_extra = 1`, step $i = 9-k$) eliminates all wraps (`0` across all 3,133,452 inputs).
   - Run the remaining $18-k$ ordinary tapered `DIV2` steps with **unmodified 9-bit $d$**, then add the $k$-bit-input table $\Delta_0(z_1\dots z_k) \in [0, 2903]$ to $2 p_{\text{head}} + u_{2,\text{tail}}$.

3. **Two alternative formulas screened in the same study:**
   - **`Arch A` (Curved-Threshold `DIV2`):** Moves $\Delta_0$ into curved prefix steps $j=1\dots k$ ($\Delta p_j \cdot d / 2^8$), removing post-`DIV2` addition, but still requires `n_extra = 1` (`48–51` wraps at `n_extra = 0` even with `frac_k = 2`), adds variable $d$-multiplications at steps $2\dots k$, and still needs the same mid-`DIV2` warp.
   - **`Arch G` (Signed-Digit $\frac{3}{2}P^2$ after linear `DIV1` + ordinary 18-step `DIV2`):** Exploits $(P + \tfrac{1}{2})^2$ XOR cancellation:
     $$\frac{3}{2}\frac{(P+\tfrac{1}{2})^2}{2^{25}} = 3072 - \sum_{1 \le i < j,\; i+j \le d_{\text{cut}}} 3(z_i \oplus z_j)\,2^{12-i-j},$$
     plus a $c_b$-bit cubic term, avoiding any mid-`DIV2` warp or overlap row.

---

## 2. Full-Domain Numerical Verification (Measured on all 3,133,452 inputs)

All full-domain runs use the exact `isqrt`-derived targets from `direct/reference.npy`, `main(q, U)` from `chair/fusion36/numeric.py`, `code = (0, 1, 2)` for $k \ge 7$, and exact 33-angle + T minimax LP fitting (`full_screen.py`, `check_G.py`, `check_G_f6.py`).

| Model | $f$ | Params | OOB / Wraps | 33-angle LP failures | Min slack (ticks) | Phase charge (equivs) | Evidence |
|---|---:|---|---:|---:|---:|---:|---|
| `B_k5_s5_ex1_f5` | 5 | $k=5, s_{\text{lo}}=5, \text{ex}=1$ | 0 / 0 | 180,787 | $-9.01\times 10^8$ | fails | [full_domain.json](full_domain.json) |
| `B_k6_s5_ex1_f5` | 5 | $k=6, s_{\text{lo}}=5, \text{ex}=1$ | 0 / 0 | 5,796 | $-2.92\times 10^8$ | fails | [full_domain.json](full_domain.json) |
| `B_k5_s5_ex1_f6` | 6 | $k=5, s_{\text{lo}}=5, \text{ex}=1$ | 0 / 0 | 1,401 | $-1.79\times 10^8$ | fails | [full_domain.json](full_domain.json) |
| **`B_k6_s5_ex1_f6`** | **6** | **$k=6, s_{\text{lo}}=5, \text{ex}=1$** | **0 / 0** | **0** | **`+13,449,617`** | **`245.923683`** | [full_domain.json](full_domain.json) |
| `A_k5_f2_ex1_f5` | 5 | $k=5, \text{frac}_k=2, \text{ex}=1$ | 0 / 0 | 41,077 | $-5.85\times 10^8$ | fails | [full_domain.json](full_domain.json) |
| `G_d14_c4_f5` | 5 | $d_{\text{cut}}=14, c_b=4$ | 0 / 0 | 2,374,694 | $-9.22\times 10^9$ | fails | [arch_G.json](arch_G.json) |
| `G_d15_c5_f5` | 5 | $d_{\text{cut}}=15, c_b=5$ | 0 / 0 | 2,359 | $-2.07\times 10^8$ | fails | [arch_G_full.json](arch_G_full.json) |
| `G_d14_c4_f6` | 6 | $d_{\text{cut}}=14, c_b=4$ | 0 / 0 | 2,399,349 | $-9.14\times 10^9$ | fails | [arch_G_full.json](arch_G_full.json) |
| **`G_d15_c5_f6`** | **6** | **$d_{\text{cut}}=15, c_b=5$** | **0 / 0** | **0** | **`+77,092,685`** | **`234.285770`** | [arch_G_full.json](arch_G_full.json) |

Both passing models also have `255/255` unique saturated `(q mod 8, y, r mod 4)` post-`MAIN` states on `x = 1..255` (`full_domain.json` for `Arch B`; `G_d15_c5_f6` scale decoder not synthesized).

---

## 3. Measured 36-Qubit Reversible Prototypes & GF(2) Rank Lower Bounds

### A. Reversible gate measurements on `chair/fusion36`'s `core.Tape(36)` + `K.Sim` ([proto_results.json](proto_results.json))

1. **Prototype 1 (`DIV1` + 19-step Split-`DIV2` backbone for `Arch B`, $k=6$, `n_extra=1`):**
   Emitted using `core.Tape(36)` and verified on **65,536 inputs** with `K.Sim` round-trip (`ops` + `rev(ops)`): **`0` qubit errors, `0` sign errors, `0` phase errors**, peak width **36 qubits**.
   - At $f=5$: `DIV1` $252.0 + 7.0$ (`DIV1_RESIDUAL`) $= 259.0$, `DIV2_PREFIX` $99.0$, `DIV2_OVERLAP` $17.5$, `DIV2_TAIL` $158.0$, `DIV2_RESIDUAL` $7.0 \implies$ **`540.50` products** ($253.0$ fwd $+ 287.5$ rev).
   - At $f=6$: `DIV1` $268.5 + 13.0 = 281.5$, `DIV2` $281.5 \implies$ **`563.00` products** ($259.0$ fwd $+ 304.0$ rev).
2. **Prototype 2 (Incomplete 4-row mod-128 warp kernel on 36 qubits, 5 free wires at step 6):**
   Emitted on `core.Tape(36)` with the exact 5 free wires available at step 6 (`31` live: `D` 19 + `q` 7 + `k` 4 + `r_lsb` 1) using 3-bit chunked controlled-add (`AND` mask + `NW.plus` + `AND` uncompute), verified on **16,384 random inputs** with `K.Sim`: **`0` arithmetic errors, `0` round-trip errors, `0` sign errors**, peak **36 qubits**.
   - Measured two-way cost of **just** 4 unsigned controlled rows mod 128 (omitting the $3\times$ factor, sign/rounding, carry into $D_{\text{hi}}$, `c_flag` recovery, and all of $\Delta_0$): **`112.50` products** ($51.0$ fwd $+ 61.5$ rev).

### B. GF(2) multiplicative-rank lower bounds (65,536 legal inputs, clean endpoints, [rank_bounds.json](rank_bounds.json), [arch_G.json](arch_G.json))

At fixed measurement history, each product gate increases GF(2) span dimension by at most 1; two-way clean-endpoint floor is $2 \cdot \operatorname{rank}(\text{union}) - \operatorname{rank}(\text{in}) - \operatorname{rank}(\text{out})$.

- **`Arch B` ($k=6, s_{\text{lo}}=5$):**
  - `B1` (warp $D_6 \mapsto r_6'$): bare endpoint rank **`27`**; exposing $\Delta_r$: **`37`**; exposing sequential multiplier partial sums: **`151`**.
  - `B2` (post-`DIV2` $\Delta_0(z_1\dots z_6)$ add): bare endpoint rank **`38`**; exposing $\Delta_0$: **`58`**.
  - **Combined `B1 + B2` lower bound:** **`65`** (bare endpoints) / **`95`** (exposing $\Delta_r, \Delta_0$) / **`209`** (sequential warp + $\Delta_0$).
- **`Arch G` (signed-digit $\frac{3}{2}P^2$, evaluated on $d_{\text{cut}}=14$):**
  - Bare endpoint rank: **`37`** (weak floor; unachieved).
  - Narrow 9-bit `FIVE`-style traces: 4-row `3*W_i` (excluding forming $3W_i$, 5-bit cubic, and $d_{\text{cut}}=15$): **`109`**; 8-row `2*W_i + W_i` (no $3\times$): **`165`**; 10-bit sum-first $S = \sum W_i$ (excluding $3S$ + `LIFT` + `RECOVER`): **`109`**.

---

## 4. Full-Width Conditional Budget at Q36 (Target `< 58,000` $\iff$ `< 1611.111` equivs)

Using fixed control assumptions (`NORM 94.75 + ROOT 70 + CENTRE 18 + BM 415.25 + END 131.5 = 729.50`, `FOLD_K = 10.00` — **projected/assumed unchanged**, not attached in KMB):

| Architecture | Divider backbone (measured) | Phase (measured full-domain) | Fixed + `FOLD_K` (assumed) | Budget left for curvature | Curvature lower bound / measurement | Implied Q36 score |
|---|---:|---:|---:|---:|---|---:|
| Control `fusion36` | 564.50 (root `DIV1`+`DIV2`) | 238.884 | 738.50 (incl. 9 `FOLD_K`) | — | 119.00 (`FIVE+LIFT+RECOVER`, verified KMB) | **59,791.84** |
| **`B_k6_s5_ex1_f6`** | **563.00** (Proto 1, Q36) | **245.924** | 739.50 | **62.687** | **65** (bare rank) / **95** ($+\Delta_r,\Delta_0$) / **112.5+** (Proto 2 incomplete kernel) / **209** (seq rank) | **$\ge$ 58,083** (bare rank) / **$\ge$ 59,793** (Proto 2 alone) |
| **`G_d15_c5_f6`** | **539.00** (`new_linear` $f=6$, or 524.5 if bundled) | **234.286** | 739.50 | **98.325** (112.825 bundled) | **37** (bare rank) / **109+** (4-row $d=14$ trace, excl. $3\times$, $d=15$, cubic, lift) / **165** (8-row trace) | **$\ge$ 58,384** (4-row trace) / **$\ge$ 60,400** (8-row trace) |

### Caveats & Unpriced Items
- Fixed stages (`NORM+ROOT+CENTRE+BM+END = 729.50`) and `FOLD_K = 10.00` are **conditional assumptions**, not re-compiled into a full KMB circuit; `BM_HEAD` prefix identities, scale decoders, and all-branch HMR sign audits on the new $U$ words remain unverified.
- Prototype 1 verified the 19-step split-`DIV2` backbone with identity warp (`r_lsb = 0`); full closed-loop reversible uncomputation of `r_lsb`, carry into $D_{\text{hi}}$, `c_flag`, and $\Delta_0$ was not built because even the bare endpoint rank (`65`) and incomplete mod-128 warp kernel (`112.5`) already exceed the `62.687` budget.
- `Q35` was not pursued because linear `DIV1+DIV2` alone increases by $+11.5$ products at `Q35` (`new_linear/REPORT.md`) while `Q35` loses the 5th free wire needed by the warp kernel.

### Next Decisive Test
The structural bottleneck across `Arch A`, `Arch B`, and `Arch G` is identical: removing continued-root `DIV1` saves at most `40–62.5` products ($f=6$ vs $f=5$), but replacing $1\cdot P^2$ by $\frac{3}{2}P^2$ forces either (a) $f=6$ plus a mid-`DIV2` warp + overlap row + bin offset (bare rank `65 > 62.7` budget), or (b) `depth=15` signed-digit $\frac{3}{2}P^2$ whose narrow-accumulator trace (`109+` even at $d=14$) exceeds the `98.3` budget. Only a **non-sequential joint Boolean/XOR-AND network** for `G_d15_c5_f6` (operating near its `37`-product bare GF(2) endpoint rank on 36 qubits, combined with `fusion36`-style `DIV2` bundling to `524.5` T) or an architecture that **reduces `MAIN` (`415.25` T) or `NORM+ROOT+END` (`314.25` T)** has remaining headroom below 58,000.

---

## 5. Reproduction (Local Windows PowerShell, 1 CPU thread, `python -B`)

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $py -B architecture\grid_digits\screen_grid2.py
& $py -B architecture\grid_digits\full_screen.py
& $py -B architecture\grid_digits\rank_and_verify.py
& $py -B architecture\grid_digits\check_G.py
& $py -B architecture\grid_digits\check_G_f6.py
& $py -B architecture\grid_digits\proto_reversible.py
```

### Files in `architecture/grid_digits`
- Scripts: [screen_grid.py](screen_grid.py), [screen_k6.py](screen_k6.py), [screen_grid2.py](screen_grid2.py), [full_screen.py](full_screen.py), [rank_and_verify.py](rank_and_verify.py), [check_G.py](check_G.py), [check_G_f6.py](check_G_f6.py), [proto_reversible.py](proto_reversible.py)
- Captured results: [screen_sample.json](screen_sample.json), [full_domain.json](full_domain.json), [rank_bounds.json](rank_bounds.json), [full_refined.json](full_refined.json), [arch_G.json](arch_G.json), [arch_G_full.json](arch_G_full.json), [proto_results.json](proto_results.json)
