# dfthcsos (FeMoCo76o113e): new-factorization search + clean full-XOR loaders

Sub-agent run, 2026-12-25. All code in `nf/` is written from scratch and released under
Apache-2.0 (`LICENSE`). Nothing under `data/official/` was modified; nothing was uploaded.
CPU work used ≤ 3 threads (the GPU, shared with sibling agents, did the dense algebra).

## Outcome in one table

| Item | Result | Status |
|---|---|---|
| Verified clean-from-source full-XOR submission | **353,460,739.40** (`subs/eig8_J4t4`) | official verifier **PASS** (78,080 shots), 0 Z_POW |
| Beat full-XOR SOTA 251.51M / published 243.996M | **No** | see "Why not" below |
| New factorization (8,127,50) at brot 7 | best 7-bit error_2 **34.79 mHa** (limit 20) | infeasible from this basin |
| Continuous (8,127,50) basin | 17.57 mHa (unquantized) | |

## 1. Verified submission `subs/eig8_J4t4`

* Factorization: EigenOS-Quantum (Apache-2.0, `github.com/EigenOS-Quantum/eigenos-vqcc`, `chem/dfthcsos_submission.npz`),
  shape (8,143,44), brot 8. Used unchanged (it passes: error_1 19.610 mHa, error_2 19.999 mHa, E_gap at floor).
* Loaders: `nf/loader.py`, J = 4, t = 4 (19 circuits, 126 qubits each). Every circuit implements the documented
  XOR `|a>|z> -> |a>|z ^ delta_k(a)>` for **arbitrary** `z`, checked by `nf/loader_check.py` on all 1,220
  addresses with 3 random target words + the zero word, plus phase, workspace and selection checks.
* Official CLI (`data/official/verifiers/dfthcsos/verify.py subs/eig8_J4t4`, default seed/salt/shots):
  `subs/eig8_J4t4.verify.json`.

| ANGLES T | heuristic T | T total | Q | λ_eff | score |
|---:|---:|---:|---:|---:|---:|
| 11,322 (5,661/pass) | 6,662 | 17,984 | 419 | 46.907346 | **353,460,739.40** |

Instruction census (`runs/census.py`): CCX 5,661, HMR 5,661, conditioned CZ 5,661, R 5,661, CX 317,803, X 277,
**Z_POW 0**. submission_sha256 `dc1c26b44db9bc2c9ef8b0c838b7bf84dbf4c8e736ed1498e256f8b477f73718`.

Rebuild + verify (WSL):

```bash
bash runs/run_wsl.sh -m nf.assemble ref/data/eigenos_dfthcsos_submission.npz subs/NEW --J 4 --t 4
bash runs/run_wsl.sh ../../data/official/verifiers/dfthcsos/verify.py subs/NEW
```

## 2. Loader compiler (`nf/loader.py`)

Address `a = h·2^t + l`. Each output bit is written in algebraic normal form over the low bits,
`f_o = XOR_m l^m H_{m,o}(h)`, and each `H_{m,o}` in the monomial basis of the high bits on the down-closed
range `[0, M)`. High-only and low-only terms are free CNOTs from cached monomials. Two slots share one Toffoli:
`(A + l^m')(B + l^m) = A l^m + B l^m' + AB + l^(m|m')`, side terms cancelled by free CNOTs; per slot pair the
products are a GF(2) basis of the per-output vectors. Every AND is uncomputed by HMR + conditioned CZ.

Toffolis per circuit = #low monomials + #high monomials + #products. Measured: 293–311 for 32 outputs at
A = 1,220 (t = 4); 352 for 35 random outputs at A = 1,092. `t = 3` would cost 272 but needs 135 work qubits
(cap leaves 82 at J = 5), so it does not fit.

## 3. New-factorization pipeline (`nf/core.py`, `nf/lm.py`, `nf/fit.py`, `nf/qat.py`, `nf/discrete.py`)

* Exact packed residual `||V V^T − G||_F` on the GPU (float32 for search, float64 checks; matches the official
  error_2 to 5e-8). Fast Givens decode with a hand-written reverse sweep (gradcheck-verified).
* Levenberg–Marquardt / Gauss–Newton-CG on (angles, weights): `J^T J` products need only `P×K` and `K×K`
  algebra; Jacobi preconditioner from the chart metric `4 a_t^2 |z_a|^2`. 4–8× faster descent than L-BFGS.
* Exact block refit (PSD rank-≤C per group, whitened projection), exact single-vector removal costs,
  soft pruning (growing penalty on the dropped vectors' weights while LM re-optimizes everything else).
* Quantization: progressive freezing (most sensitive angles first, LM between rounds), annealed penalty,
  and exact batched single-word moves (`ΔL = 4 d·Fz + 2s d·Fd + |E|^2`, all moves scored by GPU `F @ D`).
* Exact sign gauge: `encode_np(..., signs=...)` produces any of the 2^74 equivalent word encodings of a row
  (verified bit-exact round trip); available to loader optimization, it does not change reachable vectors.

| Run | error_2 (mHa) |
|---|---:|
| EigenOS (8,143,44) 8-bit, as published | 19.999 |
| same, exact block refit C=44 / C=50 | 19.80 / 18.51 |
| continuous LM, (8,143,44) | 14.78 |
| span floor of those projectors (C = B) | 15.66 → (after LM) lower |
| naive 7-bit rounding + refit | 232 |
| progressive-freeze QAT to 7 bits, (8,143,44) | 45.0 (polish: 44.94) |
| annealed-penalty QAT to 7 bits, (8,143,44) | 95.5 |
| soft-pruned to (8,127,50), continuous LM plateau | **17.57** |
| (8,127,50) 7-bit QAT, 14-step schedule | **37.09** |
| (8,127,50) 7-bit QAT, ultra-fine schedule (0.1 % steps over the top 3 %) | **34.79** |

The rank-405 PSD floor of G is only 3.9 mHa, so the 20 mHa budget is consumed by the block structure and by
7-bit quantization. The Givens chart metric is diagonal, so per-vector rounding error (≈0.035–0.04) cannot be
reduced row by row; only joint compensation can win it back, and from a 17.6 mHa basin there is
`sqrt(20² − 17.6²) ≈ 9.5 mHa` of quadrature room, while the 0.3 % most sensitive angles alone cost ~3 mHa and
the top 2 % cost ~23 mHa.

## Why the targets were not reached

1. **Factorization.** No public brot-7 file exists for any shape other than (9,127,45/46), and that file is only on
   Kaggle (not available here). From the only public R = 8 warm start the best (8,127,50) basin is 17.6 mHa
   continuous and 37 mHa at 7 bits.
2. **Loaders.** Even a passing (8,127,50) would score about 46.9 × (10,560 + 6,376) × 404 ≈ **321M** with these
   loaders. In a two-level high×low design the product count (~7.5 per output bit at t = 4) does not depend on A,
   so fewer rows barely help. The public full-XOR loaders reach ~228 Toffolis per circuit (3,415/pass) with a
   streamed multi-level XAG that fits 82 work qubits; matching that is a prerequisite for any score below 251.51M.

## Next steps (ranked)

1. Loader: GF(2) tensor-rank decomposition of the (high-monomial × low-monomial × output) tensor
   (counting bound ≈ 320 rank-one terms → ~160 paired ANDs vs 263–280 now), then streamed t = 3 caches.
2. Factorization: search for a deeper continuous basin (≤ 12 mHa) for (8,127,50–56) by restarts from spectral
   block-pursuit seeds; regularize per-vector importance `|z_a|` so no row becomes quantization-critical.
3. Then QAT with the ultra-fine sensitive-first schedule + exact move polishing, and the W/gauge Λ stage.

## Layout

`nf/` code · `runs/` scripts, logs, checkpoints · `subs/` submissions + official verifier JSON · `cache/` reference
tensors built from the packaged FCIDUMP · `ref/` read-only clones of public repos (not part of any submission).
