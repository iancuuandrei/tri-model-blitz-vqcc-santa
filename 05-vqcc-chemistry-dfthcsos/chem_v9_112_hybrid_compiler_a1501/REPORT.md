<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN 112 · FeMoCo angle loader audit

**The best #106 family is compressed at 4,278 CCX per pass and 272,025,255.01401854.** It exceeds #100’s certified 259,432,880.4229087 by 12,592,374.59. Beating #100 at the same normalization requires saving another 332 CCX per pass. None of the three families qualified for candidate_release.

| Unchanged #106 export | CCX/pass | Walk Toffolis | λ_eff | Score | Maximum pass beating #100 | Excess CCX |
|---|---:|---:|---:|---:|---:|---:|
| [compressed](families/compressed/summary.json) | 4,278 | 14,307 | 46.946760070658414 | 272,025,255.01401854 | 3,946 | 332 |
| [trio](families/trio/summary.json) | 4,318 | 14,387 | 46.9437408249358 | 273,528,737.69558233 | 3,947 | 371 |
| [pair](families/pair/summary.json) | 4,314 | 14,379 | 46.93845659487346 | 273,345,867.2879626 | 3,948 | 366 |

Each directory contains all 15 KMBs, simulation receipts, submission.npz, tree_edges.npy, SHA256SUMS.txt and replay.json. [results.json](results.json) contains the full pricing and verification records, canonical submission hashes, source hashes and resource breakdown.

**Memory exception.** The initial unguarded #103 calibration on compressed B8 exceeded the requested 350,000,000-byte cap. Windows reported a peak working set of **3,278,835,712 bytes** before I stopped my benchmark. No calibration circuit was used. The production compiler uses a different, bounded plane search, one native worker per process and at most two concurrent processes, with Windows job commit and hard working-set limits. The largest recorded production compiler or simulator process used **119,955,456 bytes**, including the other-shape fixtures. The 45 final loaders peaked at **118,747,136 bytes**. The serial compiler build sampled 211,079,168 bytes for its process tree. The entire task therefore failed the memory requirement. CPU only throughout, with CUDA visibility empty, OMP and BLAS threads set to one, no WSL and no uploads.

## What was measured

- All 45 selected KMBs were decoded again and executed on native Windows Kickmix with 64 shots at each of 1,501 legal addresses per direction, in chunks of 12, 12, 12, 12, 12 and 4. Each circuit restored selection and scratch with zero phase or output errors. Across the three families this is 4,322,880 loader executions per direction. Each selected loader uses at most 128 qubits and zero Z_POW.
- Formal bit slicing keeps all 35 initial word bits independent, checks the exact XOR delta and discharges each HMR phase separately. Each final circuit passed four further arbitrary-word probes. The suite rejected 495 of 495 injected faults across those 45 files, including deleted gates, wrong expected data, a public-word measurement, a forbidden rotation, an uncompensated phase and dirty scratch.
- An additional whole-family run used the unmodified official circuits.load_circuits, submission_sha256 and recover_words_from_circuits with 12 shots per address, salt `112-whole-family`. It recovered all 75 columns exactly and cleared them in reverse. The measured two-pass totals were 8,556, 8,636 and 8,628.
- Chemistry comes from the SHA-256-matched #106 raw_replay.json results. The input archives, raw FCIDUMP, fixed shifts, parser, evaluator and cost model were hash-checked. No fresh integral parse or three-salt certification ran in #112. The unmodified official resource_costs and score_from_metrics functions used the measured operation totals, actual register layouts and widths, and the matched chemistry metrics. For P gates per pass the calculation is λ_eff × 405 × (5,751 + 2P). SpinFreeData_V1 contributes 343 outer, 3,458 inner and 1,950 rotation Toffolis. The 287 temporary preparation qubits dominate the 82 loader work qubits. The score uses 405 total qubits.

## Emitted CCX by batch

| Family | B0 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B9 | B10 | B11 | B12 | B13 | B14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| compressed |293|289|295|294|294|294|295|295|275|294|260|293|260|293|254|
| trio |297|294|297|297|296|297|297|298|298|293|254|296|254|296|254|
| pair |298|293|294|298|291|293|295|297|300|294|296|295|254|298|218|

All #106 sign parities are zero. The fanout representation duplicates the data bit into both physical output bits. This preserves arbitrary z. A single trailing CX from bit 5 into bit 6 would also add the original z5, so a CX implementation needs a bracket or equivalent reversible fanout. There are no independent high parity functions to reuse, unlike #100.

The leader program combines the #100 plane search, three seed choices and a low basis selected for early writes with #103 dynamic cuts. A cut can be computed before choosing a wire to retire when the remaining span has room to protect both controls and the affine residue. For a terminal trial, every legal nonzero low address in the last bank adds linear constraints on the terminal functional. The remaining pure-high equations are quadratic. The B1 extension on compressed used 188 high products, 4 low products and 97 writes, with zero two-product fallbacks. It saved six gates over the initial B1. The B6 extension also saved six. Dense 289–300 missed the requested 271–276 range. The 274 case below requires different words.

For M16, the compiler factors the legal mixed tensor before extending the short final bank. It keeps pure corrections, creates the low monomials in stages and uses #108’s streaming high cache. It tests a 5+5+5 cover, a 6+6 cover when the specified masks vanish, and a 7+8 alternative for dense m16. The last alternative won pair B14 at 218, versus 224 for the three-block plan and 234 for direct streaming. A second 3|8 path folds dependent M16 columns into products with address bit 3. Competitors are evaluated symbolically or skipped when the bound for that fixed plan already reaches the incumbent. Final circuit selection uses actual emitted counts. The search makes no global optimality claim.

## Prices for #111

| A = 1,501 | Measured unchanged #106 | Number of observations | Exact test with masks 9, 11, 13 removed | Source of modified test |
|---|---:|---:|---:|---|
| Leader r30 | 289–300 | 36 | 274 | compressed B0 |
| m24 | 275 | 1 | 239 | compressed B8 |
| m22 | 260 | 2 | 223 | compressed B10 |
| m20 | 254 | 5 | 211 | compressed B14 |
| m16 | 218 | 1 | 197 | pair B14 |

The omitted-mask trials zero only the three named low ANF coefficients in each transition and check the resulting mixed rank. The [fixtures](fixtures) include their changed word pairs and full verification receipts. These are compiler tests without chemistry claims. None of the unmodified #106 followers already satisfies these omissions. Rank alone does not determine the cost of a new table.

The following **conditional CCX/pass** values repeat the 289-cost leader and a single measured follower price. For F followers the arithmetic is (15 − F) × 289 + F × follower cost. No F7, F9, F10 or F11 export was available in the #111 exports directory at the audit cutoff. Their actual scores require their own circuits, chemistry and normalization.

| Follower price used | F7 | F9 | F10 | F11 |
|---|---:|---:|---:|---:|
| Dense m24 · 275 |4237|4209|4195|4181|
| Dense m22 · 260 |4132|4074|4045|4016|
| Dense m20 · 254 |4090|4020|3985|3950|
| Dense m16 · 218 |3838|3696|3625|3554|
| Omitted m24 · 239 |3985|3885|3835|3785|
| Omitted m22 · 223 |3873|3741|3675|3609|
| Omitted m20 · 211 |3789|3633|3555|3477|
| Omitted m16 · 197 |3691|3507|3415|3323|

At compressed’s λ_eff the 240M ceiling is 3,435 CCX/pass. Only the F10 and F11 omitted m16 examples in this grid fall below it. F10 leaves 20 CCX total headroom. Five leaders averaging 294 instead of 289 would use 25 additional gates. Maintaining chemistry after introducing those omissions is unproven.

## A = 1,588 and carrier controls

The strict leader on B1 of #106 checks/b2joint_3.npz cost 345 CCX. That table failed #106’s chemistry gate. The remaining A = 1,588 follower tests use the documented #108 synthetic seed convention and preserve the specified rank. Dense / omitted CCX were **294 / 247** for m24, **282 / 236** for m22, **280 / 224** for m20 and **231 / 213** for m16. Each fixture was measured bidirectionally with 101,632 shots per direction. Separate synthetic tests with five independent, bank-invariant high parities cost 289 CCX at A = 1,501 and 303 at A = 1,588. These two carrier controls use reachable states only. The 285–290 target at A = 1,588 was missed.

## Reproduction on native Windows

Run from this directory with CPython 3.13, assertions enabled, NumPy, psutil, SciPy and the supplied native Kickmix path. The compiler reads sibling #100, #103 and #108 Apache-2.0 sources or DLLs. The included planes112.dll was compiled locally from #100 planes89.cpp. The official verifier stays external. The implementation and pinned dependencies are listed in results.json.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TMP = $env:TEMP = $PWD.Path
python -B guard.py build.py
foreach ($name in 'compressed','trio','pair') {
    python -B v9_hybrid_compile.py "../chem_v9_106_gpu_v9_locking_strike/exports/15_95_29_$name.npz" --out "rebuilt/$name" --carrier --schedule106
}
```

For a new seven-bit table, pass its NPZ path and a new local --out directory. Use --terminal or --deep for additional terminal search. The default is strict XOR. Use --carrier only when reachable-state circuits are acceptable. Supply --replay with an official #106-style checks file keyed by the exact input digest to price the chemistry. With no matching record, the CLI reports resources and leaves the score null. Run replay112.py with a family name for an additional native replay of the saved families, and reconcile.py for the final hash and score audit. The diagnostic logs include discarded trials and the initial memory incident is recorded in results.json.

