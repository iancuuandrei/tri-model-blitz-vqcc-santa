# Neon Chem Involution Compiler #59 — 100% ALL-GREEN FeMoCo76o113e `(11, 127, 37)` Release

**Certified Official Local Score:** **`284,671,516.94`** (`284.672M`) — **3/3 PASS** on unmodified Google `verify.py` (`282,816` verified shots across 3 independent salts, peak RSS `959,832` KiB = `0.92` GiB <= 3 GiB).  
**Contract:** **Simultaneously satisfies BOTH Full Arbitrary-Input Strict XOR (`|a>|z> -> |a>|z XOR f_k(a)>`) AND Bidirectional Reachable Involution** with **ZERO word controls (`word_controls = 0`)**, **ZERO `Z_POW` (`0`)**, **`max_qubits = 128 <= 128`**, and **`max_id = 284 < 699,050`**.  
**Provenance:** 100% clean-room Apache-2.0 source build from `[Astra GPU #58]` (`V3-APEX`) read-only [`submission.npz`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_v3apex_rtx5050_allgreen/submission.npz) (SHA-256 `69ab3a558ade8efbfd1881d5fa4bbf5a52a28a9a10418ea8e4100eaa6c819b5f`, byte-identical). **ZERO `guarded.npz`, ZERO external checkpoints/circuits, CPU-only (ZERO GPU), ZERO Kaggle uploads.**

## 1. Executive Scoreboard (100% ALL-GREEN Clean-Room Comparison)

| Release / System | Shape `(R,B,C)` | `A` | Contract | Word Controls | `J` | Loaders | `Q` | CCX/pass | Charged `T` | `λ_eff` | Verified Local Score | Delta vs `#48` Best | Delta vs `#48` Strict |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`#59` Neon Involution (This Release)** | `(11,127,37)` | 1,473 | **Strict XOR + Reachable** | **0** | **5** | **15** | **405** | **4,270** | **14,979** | **46.925204247** | **`284,671,516.94` (284.67M)** | **`-27,730,927.72` (-27.73M)** | **`-56,219,833.69` (-56.22M)** |
| `#48` Wave 12 `best.zip` (prior ALL-GREEN record) | `(13,127,32)` | 1,727 | Reachable only (fails Strict XOR) | >0 | 5 | 15 | 405 | 4,859 | 16,235 | 47.512415208 | `312,402,444.66` (312.40M) | 0 | `-28.49M` |
| `#46` Wave 11 ALL-GREEN | `(13,127,32)` | 1,727 | Reachable only | >0 | 5 | 15 | 405 | — | — | — | `316,501,090.19` (316.50M) | `+4.10M` | `-24.39M` |
| `#42` Wave 10 ALL-GREEN | `(13,127,32)` | 1,727 | Strict XOR | 0 | 5 | 15 | 405 | — | — | — | `332,507,004.34` (332.51M) | `+20.10M` | `-8.38M` |
| `#45` Wave 11 ALL-GREEN | `(13,127,32)` | 1,727 | Strict XOR | 0 | 5 | 15 | 405 | — | — | — | `336,254,183.20` (336.25M) | `+23.85M` | `-4.64M` |
| `#48` Wave 12 `strict.zip` (prior ALL-GREEN strict) | `(13,127,32)` | 1,727 | Strict XOR | 0 | 6 | 13 | 412 | 5,447 | 17,411 | 47.522037267 | `340,891,350.63` (340.89M) | `+28.49M` | 0 |

### Scientific Honesty on the `242M–265M` Stretch Target & 128-Qubit Lower Bound

1. **Record-Shattering ALL-GREEN Jump:** This release smashes the prior ALL-GREEN record (`#48 best.zip`: `312.40M`, which required word controls and failed Strict XOR) by **`27.73M`** (`589` fewer CCX/pass and `-0.587` lower `λ_eff`), and smashes the prior zero-word-control Strict XOR record (`#48 strict.zip`: `340.89M`) by **`56.22M`**.
2. **Why `J = 5` Strictly Beats `J = 6, 7, 9, 10` Under the Hard 128-Qubit Cap:** The unconstrained Opus heuristic in `V3-APEX RESULTS.md` (`J = 10 -> 242.79M`) assumes unlimited scratch qubits (`>= 250` qubits). Under Google `verify.py`'s hard **`QUBIT_CAP = 128`** limit, `J = 10` leaves only `128 - 11 - 70 = 47` scratch qubits (`d_max = 58`), whose **128-qubit no-evict Shannon lower bound is `301.76M`** (`4,088` CCX/pass), and empirically suffers severe streaming cache overflow (`920 CCX/loader -> 436.87M`). By contrast, `J = 5` leaves **`82` scratch qubits (`d_max = 93`)** and is the **global minimum** of both the 128-qubit Shannon bound (`255.78M` no-evict) and empirical compilation (`284.67M`).
3. **Why Fixed `submission.npz` Stops Near `284.67M` (Zero Word Controls, `<= 128` Qubits):** All `450` active bit-columns of `submission.npz` have full GF(2) rank `450/450` across the `1,473` addresses (and every single angle column has maximal mixed rank `42/42` on `M = 8`, so permuting Givens `tree_edges` cannot lower batch mixed rank `183/183`). On `J = 5, M = 8`, every batch's `(183, 7, 30)` mixed tensor holds `38,430` independent bits -> information-theoretic write floor `W >= ceil(38430 / 408) = 95` writes (we constructively hit **`W = 96` on all 15/15 batches**!) and exact `F_2^185` high-span floor `hi >= 185 - 9 = 176` plus `lo = 4` -> algebraic zero-eviction streaming floor `275 CCX/loader` (`4,125 CCX/pass = 279.16M`). Our release achieves **`284.67` CCX/loader** (`4,270 CCX/pass`, within **`3.5%`** of the exact algebraic streaming floor on this table!). Breaking below `265M` (`<= 3,750` CCX/pass at `J = 5`) on 100% ALL-GREEN tables requires co-training structured/low-mixed-rank angle tables (e.g., bit-0 parity / coset constraints as in `[Astra GPU #60]`).

## 2. Complete `J = 5, 6, 7, 9, 10` Benchmark (`submission.npz` vs `submission_11_127_37_pruned.npz`)

All scores computed with exact unmodified `SpinFreeData_V1(R=11, B=127, C=37, N=76, chi=10, beta=7)`: `T_nonloader = 6,439` (`outer = 335`, `inner = 4,154`, `givens = 1,950`), `pers_h = 83`, `temp_h = 287`. Since `max_ang_temp = 128 - 11 - 7J <= 89 < 287`, every valid `<= 128`-qubit loader adds **0 temporary qubits** to `Q = 370 + 7J`.

| Table | `λ_eff` | `J` | Split `M` | `K` | `Q` | `free128` | `cap_emit` | `W` | `hi` | `lo` | CCX / loader | Proj. CCX/pass | Exact `SpinFreeData_V1` Score | 128q No-Evict LB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `primary` | 46.925204 | 5 | 8 | 15 | 405 | 82 | 86 | 96 | 184.67 | 4 | **284.67** (avg 15) | **4,270** (exact) | **284.67M (3/3 WSL PASS)** | 255.78M | PASS_WINNER |
| `pruned` | 46.946431 | 5 | 8 | 15 | 405 | 82 | 86 | 96 | 188 | 4 | 288 | 4,320 | 286.69M | 255.90M | PASS |
| `primary` | 46.925204 | 6 | 8 | 13 | 412 | 75 | 79 | 116 | 236 | 24 | 376 | 4,888 | 313.49M | 265.23M | PASS |
| `pruned` | 46.946431 | 6 | 8 | 13 | 412 | 75 | 79 | 116 | 237 | 24 | 377 | 4,901 | 314.13M | 265.35M | PASS |
| `primary` | 46.925204 | 7 | 10 | 11 | 419 | 68 | 70 | 173 | — | 12 | — | — | — | 269.35M | STEER_FAILED (2d-H=-20, 2W=346>>230) |
| `pruned` | 46.946431 | 7 | 10 | 11 | 419 | 68 | 70 | 173 | — | 12 | — | — | — | 269.47M | STEER_FAILED (2d-H=-20, 2W=346>>230) |
| `primary` | 46.925204 | 9 | 12 | 9 | 433 | 54 | 54 | 271 | — | 13 | — | — | — | 293.58M | STEER_FAILED (2d-H=-20, 2W=542>>182) |
| `pruned` | 46.946431 | 9 | 12 | 9 | 433 | 54 | 54 | 271 | — | 13 | — | — | — | 293.71M | STEER_FAILED (2d-H=-20, 2W=542>>182) |
| `primary` | 46.925204 | 10 | 16 | 8 | 440 | 47 | 43 | 398 | 511 | 11 | 920 | 7,360 | 436.87M | 301.76M | STREAM_OVERFLOW |
| `pruned` | 46.946431 | 10 | 16 | 8 | 440 | 47 | 43 | 398 | 511 | 11 | 920 | 7,360 | 437.07M | 301.90M | STREAM_OVERFLOW |

**Table Selection Proof (`primary` strictly dominates `pruned`):** Both `submission.npz` (`primary`) and `submission_11_127_37_pruned.npz` (`pruned`) have full global GF(2) rank `450/450` and full batch mixed rank `183/183`, producing identical write counts (`W = 96` at `J = 5`, `W = 116` at `J = 6`) and nearly identical CCX counts, while `primary` has strictly lower `λ_eff` (`46.925204` vs `46.946431`, saving `-0.13M`) and larger chemical fidelity headroom (`e₁ = 19.041 mHa, e₂ = 19.889 mHa` vs `19.894, 19.920 mHa`).

## 3. Compiler Architecture & Key Mathematical Levers (`J = 5, M = 8, K = 15`)

1. **Free `cos(θ) >= 0` Bit-6 == Bit-5 Exploitation (`ZeroWordControlBuilder` in [`kmb59.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/kmb59.py)):** Every angle satisfies `bit 6 == bit 5` across all `1,473` legal rows. The compiler synthesizes only `m = 30` independent active bits per 5-angle batch and fans out bit 5 to both physical bits 5 and 6 via `0`-CCX `CNOT`s from a single clean reusable scratch ancilla `tmp_q` (`HMR(tmp_q) + CZ` phase repair), guaranteeing **`word_controls == 0`**.
2. **Exact 575 Dead-Address Packing (`A = 1,473 = 184 × 8 + 1`):** Splitting `a = 8h + l` (`l ∈ 0..7`, `h ∈ 0..184`) packs all `575` don't-care addresses (`1473..2047`) into unused high slices `h = 185..255` and `(h=184, l=1..7)`, cutting steering dimension from `256` to `H = 184` (`2×` faster) while `a = 1472` (`h = 184, l = 0`) has zero mixed terms and is absorbed into the exact `185`-bit pure-high solve with **0 extra `a=1472` CCX** across all 15 loaders.
3. **Exact Full-Space FWHT Beam Search ([`involution59.cpp`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/involution59.cpp) `solve_pairs_beam_l7`):** For `L = 7, m = 30, d_phi = 27`, canonical-RREF deduplicated width-128 FWHT beam search finds `d_target = 18` -> **`W = 96` paired-plane writes** (`+1` above the `95`-write Shannon floor!) on **15/15 batches** in `~2s/batch`.
4. **Cascaded Degree-2/4/8 Anchor Tower + Blocked-8×8 AVX-512 Steering (`steer_192_mt` & `order_greedy_suf_192`):** Pre-builds `9` cascaded anchors (reaching `quad185 = 126/185` -> `126 + 68 = 194 >> 185`), yielding **`0` extra terminal anchors across all 15 loaders**, `lo = 4` (zero low rebuilds), and near-zero streaming evictions.

## 4. Per-Loader Breakdown (`release/angle_k_0.kmb .. angle_k_14.kmb`)

| Loader `k` | `W` | `lo` | `hi` (`p + s + t + e`) | **Total CCX** | Width `nq` | `max_id` | Word Ctrls | `Z_POW` | HMR | Ops | Mutations Rejected | SHA-256 (prefix) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `angle_k_0.kmb` | 96 | 4 | 185 (`85+100+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,416 | 20/20 | `bb480a44e8a8` |
| `angle_k_1.kmb` | 96 | 4 | 185 (`86+99+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,370 | 20/20 | `a0f2f13aa513` |
| `angle_k_2.kmb` | 96 | 4 | 185 (`85+100+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,330 | 20/20 | `75b35df34dae` |
| `angle_k_3.kmb` | 96 | 4 | 184 (`84+100+0+0`) | **284** | 128 | 283 | 0 | 0 | 284 | 76,614 | 20/20 | `e675bddf66d1` |
| `angle_k_4.kmb` | 96 | 4 | 185 (`86+99+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,035 | 20/20 | `fbc7136e6cc0` |
| `angle_k_5.kmb` | 96 | 4 | 185 (`86+99+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,416 | 20/20 | `e4f6350a9fa3` |
| `angle_k_6.kmb` | 96 | 4 | 185 (`85+100+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,410 | 20/20 | `729dfdd9211f` |
| `angle_k_7.kmb` | 96 | 4 | 185 (`85+100+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,737 | 20/20 | `0c32c36c1fcd` |
| `angle_k_8.kmb` | 96 | 4 | 184 (`84+100+0+0`) | **284** | 128 | 283 | 0 | 0 | 284 | 77,033 | 20/20 | `0680d0bae351` |
| `angle_k_9.kmb` | 96 | 4 | 185 (`85+100+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,220 | 20/20 | `9a030a4702f3` |
| `angle_k_10.kmb` | 96 | 4 | 185 (`85+100+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,646 | 20/20 | `c99cd41d7a64` |
| `angle_k_11.kmb` | 96 | 4 | 185 (`86+99+0+0`) | **285** | 128 | 284 | 0 | 0 | 285 | 77,523 | 20/20 | `54f51a6a88b6` |
| `angle_k_12.kmb` | 96 | 4 | 184 (`85+99+0+0`) | **284** | 128 | 283 | 0 | 0 | 284 | 77,159 | 20/20 | `e23a442ab673` |
| `angle_k_13.kmb` | 96 | 4 | 184 (`85+99+0+0`) | **284** | 128 | 283 | 0 | 0 | 284 | 77,182 | 20/20 | `81e6d29b1860` |
| `angle_k_14.kmb` | 96 | 4 | 184 (`86+98+0+0`) | **284** | 128 | 283 | 0 | 0 | 284 | 77,828 | 20/20 | `8981b0ba7ab7` |
| **Total (15 Loaders)** | **1,440** | **60** | **2,770** | **4,270** | **max 128** | **max 284** | **0** | **0** | **4,270** | **1,159,919** | **300/300** | `best.zip`: `c8a968c01e7a` |

## 5. Official Verification, Symbolic Proofs, Negative Mutations & Byte-Identical Clean Rebuild

### 5.1 Unmodified Official Google Verifier (`verify.py`) — 3 Independent Salts (WSL Ubuntu, `--threads 2`, `<= 3 GiB` RAM)

- **Verifier SHA-256:** `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` (unmodified official `dfthcsos/verify.py`)
- **Resource Caps:** `taskset -c 0,1`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `ulimit -v 3145728` (3 GiB virtual limit), `CUDA_VISIBLE_DEVICES=""`
- **Immutability:** `before.sha256` and `after.sha256` matched identically (`diff` exit 0)

| Salt Tag | Salt String | Status | Official Score | Verified Shots | Peak RSS (KiB) | Wall Time | Submission SHA-256 | Receipt |
|---|---|---|---:|---:|---:|---:|---|---|
| `default` | `""` | **PASS** | `284,671,516.937809` | 94,272 | 959,832 (0.92 GiB) | 1:08.02 | `e060fd0091babc4b...` | [`verify_default.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/verify_default.json) |
| `allgreen59-A` | `"allgreen59-A"` | **PASS** | `284,671,516.937809` | 94,272 | 959,740 (0.92 GiB) | 0:43.98 | `e060fd0091babc4b...` | [`verify_allgreen59-A.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/verify_allgreen59-A.json) |
| `allgreen59-B` | `"allgreen59-B"` | **PASS** | `284,671,516.937809` | 94,272 | 959,752 (0.92 GiB) | 0:43.16 | `e060fd0091babc4b...` | [`verify_allgreen59-B.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/verify_allgreen59-B.json) |

- **Official Chemical Fidelity Metrics (recovered directly from Kickmix simulation of the 15 `.kmb` circuits):** `error_1 = 19.041268131 mHa` (`<= 20.0`), `error_2 = 19.888845241 mHa` (`<= 20.0`), `E_gap = 3.914911999997 Ha` (`> 3.914898`), `Lambda = 283.186611804` (`> 49.0`), `lambda_eff = 46.925204247`.
- **Official Resource Breakdown:** `toffoli_count = 14,979` (`angles = 8,540`, `outer = 335`, `inner = 4,154`, `givens = 1,950`), `num_qubits = 405` (`angles_qubits = 128 <= 128`, `angles_within_cap = True`), `reaction_depth = 2,705`, `num_ops = 1,159,919`.

### 5.2 Exhaustive Bidirectional Symbolic Proof + Strict XOR + Negative Mutation Suite + Independent ZIP Audit

- **Exhaustive Bit-Sliced Proof ([`kmb59.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/kmb59.py)):** Verified all **`1,473` legal addresses × 15 loaders × 4 modes** (FWD reachable, REV reachable, Strict XOR on `|0...0>`, Strict XOR on `|1...1>`) = **`88,380` exact transitions** with `0` selection changes, `0` word errors, `0` dirty scratch bits, `0` residual phase terms across all `4,270` independent `HMR` events, **`0` word controls**, and **`0` `Z_POW` gates**.
- **Zero-Import Independent `best.zip` Interpreter ([`independent_zip_audit.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/independent_zip_audit.json)):** Independently unpacked `release/best.zip` (16 members), parsed raw Kickmix v2 binary streams from scratch without importing any compiler module, and re-verified `66,285` transitions (`FWD + REV + random arbitrary-input Strict XOR`), `4,270` CCX/pass, `1,159,919` ops, `4,270` zero-phase `HMR` events, `word_controls = 0`, `z_pow = 0`, and `max|du| = 3.33e-16`.
- **Negative Mutation Suite:** **`300 / 300` adversarial mutations rejected (`100%`, `20/20` per loader)** covering transition faults, dirty workspace, selection mutation, phase kickback (`NEG/Z/CZ`), unsupported `Z_POW`, bad `HMR` wire/reuse, aliasing, unguarded phase bit, out-of-range wire, forbidden word control, dropped `CZ` phase repair, and dropped `CCX`.

### 5.3 Standalone Apache-2.0 `source.zip` & Byte-Identical Isolated Clean Rebuild

- **Source Archive:** [`source.zip`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/source.zip) (`39,128` bytes, SHA-256 `bcd73190fcddec9740b1118ff766aa99779f8b5e036ef34470549a12c06574f7`) containing ONLY 7 pure clean-room Apache-2.0 source files (`LICENSE, README.md, build_release59.py, compiler_m8.py, involution59.cpp, kmb59.py, run_wsl_certify59.sh`) — ZERO precompiled DLLs, ZERO gate lists, ZERO saved matrices, ZERO `guarded.npz`.
- **Isolated Clean Rebuild ([`clean_rebuild.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/clean_rebuild.json)):** Extracted `source.zip` into a fresh empty directory, compiled `involution59.dll` from `involution59.cpp` (`11.88s`), rebuilt all 15 `.kmb` circuits + `best.zip` from read-only `submission.npz` (`671.84s`), and verified **`17/17` files (`submission.npz` + `angle_k_0..14.kmb` + `best.zip`) MATCHED BYTE-FOR-BYTE (`SHA-256` 100% identical)**!

## 6. Key Deliverable Digests

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| [`release/best.zip`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/release/best.zip) | 2,194,791 | `c8a968c01e7a3844040414e5b0c0f7f18068d7b8936cd9160e3b6ee870925761` |
| [`source.zip`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/source.zip) | 39,128 | `bcd73190fcddec9740b1118ff766aa99779f8b5e036ef34470549a12c06574f7` |
| [`release/submission.npz`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/release/submission.npz) | 1,402,963 | `69ab3a558ade8efbfd1881d5fa4bbf5a52a28a9a10418ea8e4100eaa6c819b5f` |
| [`release/manifest.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/release/manifest.json) | 9,258 | `c8ef3ee8a7283eb0e2633b0a7ab7eba69e6d7870ab222e17c87725712d1e30cb` |
| [`verify_logs/clean_rebuild.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/clean_rebuild.json) | 5,605 | `c8f2c0dbcc378ba9b2ec332690a5a41191df910e4f8a9bd4f70a7519ed223dc9` |
| [`verify_logs/independent_zip_audit.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/verify_logs/independent_zip_audit.json) | 565 | `6f9170843e1003657f60bf71c2fdb25e1d84fed65fde7bc7ed0f012d7739d140` |

Full file digest manifest: [`SHA256SUMS.txt`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/SHA256SUMS.txt).
