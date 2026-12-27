# Google Quantum AI — Verifiable Quantum Circuit Compilation (VQCC): Benchmark I (`1/sqrt(x)`)

Modular gate-level reversible + phase-kickback quantum circuit library, Qualtran `Bloq` wrappers, exhaustive bit-sliced verifier, and official `kickmix` v2 (`.kmx`/`.kmb`) Kaggle drop-in adapter for **VQCC Benchmark I** ($|x\rangle|0\rangle \mapsto e^{2\pi i \beta / \sqrt{x}} |x\rangle|0\rangle$ within $2^{-24}$ relative error, matching `ProblemSpecInvSqrt.for_n_p(10)` from Khattar et al., *arXiv:2610.23832v2*).

---

## 1. Environment & `quantumlib/Qualtran` / `kickmix` Probe

- **WSL2 Ubuntu Python 3.13 venv** (all caches and repos strictly on `D:` with `UV_CACHE_DIR=/mnt/d/uv-cache`):
  - Venv path: `/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv` (`Python 3.13.13`)
  - Installed packages: `numpy`, `scipy`, `pytest`, **`qualtran==0.7.0`**, **`kickmix==1.0.0`** (both installed cleanly on Python 3.13).
- **Shallow-cloned `quantumlib/Qualtran`** at `third_party/Qualtran/`:
  - **`kickmix` IS present in `Qualtran`** under `third_party/Qualtran/kickmix/` (C++20 + pybind11 engine with 64/128/256/512-way SIMD simulators, `.kmx`/`.kmb` v2 CLI tools, and subroutines for `iadd`, `lookup`, `unary_iteration`, `bit_rotate`, `flip_if_cmp`, `gf_arithmetic`, `multi_control_x`), with full format specifications in `third_party/Qualtran/docs/kickmix/{kickmix_format.md,kickmix_instructions.md,kickmix_binary_format.md}`.
  - **Qualtran Bloq library (`qualtran/bloqs/`)** contains:
    - `qualtran/bloqs/chemistry/trotter/grid_ham/inverse_sqrt.py`: Rubin et al. (2024) cubic coefficients (`get_inverse_square_root_poly_coeffs`), `build_qrom_data_for_poly_fit`, `PolynmomialEvaluationInverseSquareRoot`, and `NewtonRaphsonApproxInverseSquareRoot`.
    - `qualtran/bloqs/data_loading/{qrom.py,select_swap_qrom.py}` (`QROM`, `SelectSwapQROM`).
    - `qualtran/bloqs/arithmetic/` (`Add`, `Subtract`, `MultiplyTwoReals`, `SquareRealNumber`, `ScaleIntByReal`, `error_analysis_for_fxp_arithmetic.ipynb`).
  - **Not in `Qualtran` (Kaggle competition zip only):** `verifiers/verify_submission_invsqrt.py` and `sample_submission/invsqrt.kmb` (drop into `data/` for `src/kaggle_adapter.py`).

---

## 2. Compiled Circuit Architectures & Verified Results

All circuits export BOTH:
1. Clean JSON gate-lists in `results/circuits/*.json` (`schema_version: "vqcc-gate-ir-v1"`, gate set `{X, CNOT, CCX, AND, AND_DAG, T, TDG, RZ, PHASE, ALLOC, FREE}`) for independent tournament verification.
2. Official `kickmix` v2 binary `.kmb` files in `results/circuits/*.kmb` (cross-verified under 64 randomized `HMR`/`CZ` + `R` anti-cheat shots per input in Google's C++20 SIMD `kickmix.Simulator`).
3. Genuine `qualtran.Bloq` wrappers in `src/qualtran_bloqs.py`.

### Official Competition Scale: `ProblemSpecInvSqrt.for_n_p(10)` (22-bit $x \in [1, 3{,}133{,}452]$, **Exhaustively Verified on All 3,133,452 Inputs**)

Cost metric (exact `arXiv:2610.23832v2` §3.1.3): $C_{\mathrm{fusion}} = Q_{\mathrm{peak}} \cdot (N_{\mathrm{Toffoli}} + N_T / 4)$, where `AND_DAG` = 0 Toffolis (Gidney measurement-based uncomputation) and finer non-Clifford `PHASE`/`Z_POW` rotations are priced via Kliuchnikov et al. (2023) mixed fallback synthesis at $0.56 \log_2(1/\epsilon) + 5.3$ $T$-gates with $\epsilon = \pi \min_x(\mathrm{tol}(x) - |\mathrm{error}(x)|)/n_{\mathrm{rot}}$.

| Circuit | $Q_{\mathrm{peak}}$ | $N_{\mathrm{Toffoli}}$ | $N_T$ (dir+synth) | $C_{\mathrm{eq}}$ | **$C_{\mathrm{fusion}}$** | Speedup vs Google Ref | Max Rel Err (`err/tol`) | Clean Uncompute |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Google Official Ref (`arXiv:2610.23832v2`) | 260 | 7,735 | 1,010.4 | 7,987.6 | **2,076,774** | 1.00× | $2.84 \times 10^{-8}$ (`0.476`) | Yes |
| Longoni Tabu Champ (`arXiv:2612.20052v1`) | 251 | 6,989 | ~1,034 | ~7,247.5 | **1,819,124** | 1.14× | `0.952` | Yes |
| **`baseline_qrom_newton`** | 257 | 7,581 | 994.4 | 7,829.6 | **2,012,210.4** | 1.03× | $3.91 \times 10^{-8}$ (`0.656`) | **Yes (3.13M/3.13M)** |
| **`opt_piecewise_linear_clz`** | **124** | **4,156** | 1,431.5 | **4,513.9** | **559,721.5** | **3.71×** | $4.39 \times 10^{-8}$ (`0.737`) | **Yes (3.13M/3.13M)** |
| **`opt_quadratic_karatsuba`** | **121** | **4,320** | 1,391.1 | **4,667.8** | **564,800.9** | **3.68×** | $3.98 \times 10^{-8}$ (`0.667`) | **Yes (3.13M/3.13M)** |

### Scaling Across $n_p \in \{4, 6, 10, 12\}$

| $n_p$ (width) | Domain Tested | `baseline_qrom_newton` $C_{\mathrm{fusion}}$ | `opt_piecewise_linear_clz` $C_{\mathrm{fusion}}$ | `opt_quadratic_karatsuba` $C_{\mathrm{fusion}}$ | Speedup |
|---|---|---:|---:|---:|---:|
| $n_p = 4$ (10-bit) | Exhaustive all $2^{10}-1 = 1{,}023$ | 1,263,139.6 (`Q=233`) | **361,422.5** (`Q=111`) | **368,484.1** (`Q=108`) | **3.50×** |
| $n_p = 6$ (14-bit) | Exhaustive all $11{,}532$ | 1,571,056.4 (`Q=241`) | **432,546.1** (`Q=115`) | **440,958.3** (`Q=112`) | **3.63×** |
| $n_p = 10$ (22-bit) | Exhaustive all $3{,}133{,}452$ | 2,012,210.4 (`Q=257`) | **559,721.5** (`Q=124`) | **564,800.9** (`Q=121`) | **3.60×** |
| $n_p = 12$ (26-bit) | Stratified $8{,}192$ | 2,210,863.9 (`Q=265`) | **610,719.9** (`Q=128`) | **614,682.4** (`Q=125`) | **3.62×** |

### Key Structural Optimizations Behind the 3.71× Spacetime Reduction

1. **Binary Barrel-Shifter CLZ Normalizer:** Replaces $n_p$-qubit unary shift flags (10 qubits, 110 CSWAPs forward) with $\lceil\log_2(n_p+1)\rceil = 4$ binary qubits and 58 CSWAPs forward.
2. **Compact Minimax QROM + Early Coefficient Uncomputation:**
   - `opt_piecewise_linear_clz`: 64-bin equioscillating minimax linear QROM (`32` bins on $[1,2)$ + `32` bins on $[2,4)$) with variable-spaced subtree pruning (60 Toffolis, 4 ancillas), immediately uncomputing slope register `c1` before Newton–Raphson.
   - `opt_quadratic_karatsuba`: 32-bin degree-2 Chebyshev QROM (28 Toffolis) + truncated squaring $\Delta x^2$ + immediate uncomputation of `dx_sq`, `c1`, and `c2` before Newton–Raphson.
3. **Modular Residual Newton–Raphson:** Exploits $z = x_{\mathrm{norm}} y_0^2 = 1 + \epsilon_z$ with $|\epsilon_z| < 2^{-11}$, computing $\epsilon_z$ directly modulo $2^{-10}$ (or $2^{-11}$ for quadratic) in a **17–18-qubit** signed two's-complement register instead of a 30-qubit $z$ register — eliminating both the `3 - z` circuit and upper partial products!
4. **Gated-Carry Low-Space Controlled Adder (`src/arithmetic.py`):** Gates the carry-out of the $m$-bit overlapping slice with `ctrl` once and runs a 1-Toffoli/bit uncontrolled increment on the upper $n-m$ tail bits, achieving $m + n$ Toffolis (within +1 of buffered!) in only $n$ ancillas (half the ancillas of buffered!).
5. **Offset-Binary Split-Phase Kickback:** Adds $+2^{-(c_{\mathrm{top}}+1)}$ to $y_0$ before shifting/phasing $y_0 \ll s$, flips the sign bit of `corr` with a single `X` gate to form unsigned $\widetilde{\mathrm{corr}} = \mathrm{corr} + 2^{-(c_{\mathrm{top}}+1)}$, and phases $-\widetilde{\mathrm{corr}} \ll s$ — canceling the offset identically while eliminating the 40-qubit materialized $y_1$ register and its 600 unary CSWAPs.

---

## 3. Repository Layout & Commands

- `src/circuit_ir.py` — `ProblemSpecInvSqrt`, JSON gate-list IR, dynamic qubit pool, exact measurement-based `uncompute_range`.
- `src/arithmetic.py` — Gidney adders, gated-carry low-space controlled adder, constant adder, truncated multipliers/squarers, Babbush–Gidney variable-spaced unary QROM.
- `src/baseline_invsqrt.py` — `build_baseline_qrom_newton` (VQCC reference architecture).
- `src/optimized_invsqrt.py` — `build_opt_piecewise_linear_clz` and `build_opt_quadratic_karatsuba`.
- `src/referee.py` — 64-way bit-sliced `uint64` NumPy exhaustive verifier & resource accountant.
- `src/qualtran_bloqs.py` — Qualtran `Bloq` wrappers + built-in `grid_ham.inverse_sqrt` probe.
- `src/kaggle_adapter.py` — Official `kickmix` `.kmx`/`.kmb` exporter, 64-shot C++20 SIMD verifier, and Kaggle `data/verifiers/` drop-in loader.
- `src/run_benchmarks.py` — End-to-end compilation, exhaustive verification, export, and logging to `results/experiments.json`.
- `tests/test_invsqrt.py` — Full `pytest` suite.

```bash
# Run full test suite (WSL2 Ubuntu)
.venv/bin/pytest -v

# Re-run exhaustive benchmarks and regenerate results/circuits/* and results/experiments.json
.venv/bin/python -m src.run_benchmarks
```
