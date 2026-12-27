# FeMoCo76o113e `(9, 127, 45)` — Certified 3-Salt Full-XOR World-Class Record: `254,662,225.16` (`13.176×`, `3,498` CCX/pass)

## Headline Certified Result

| Metric | Prior `chem_astra_fullxor_sub3200` | Prior `chem_astra_encoded_fullxor_sub243m` | **NEW `chem_neon_qromplan_sub243m`** | Delta vs `3,531` |
|---|---:|---:|---:|---:|
| **Official 3-Salt Score** | `256,674,015` | `255,914,849` | **`254,662,225.16`** | **`-1,252,624` (`-0.49%`)** |
| **Speedup vs Baseline (`3.355B`)** | `13.073×` | `13.112×` | **`13.176×`** | `+0.064×` |
| **Angles CCX / pass (`15` loaders)** | `3,551` | `3,531` | **`3,498`** | **`-33` CCX/pass** |
| **Coded `4\|7` C-4 (`10` loaders)** | `2,265` | `2,258` | **`2,246`** | **`-12` CCX** |
| **Uncoded `3\|8` (`5` loaders)** | `1,286` | `1,273` | **`1,252`** | **`-21` CCX** |
| **Total Toffoli (`6422 + 2*CCX`)** | `13,524` | `13,484` | **`13,418`** | **`-66` Toffoli** |
| **Total Logical Qubits (`Q`)** | `405` | `405` | **`405`** (`<= 128`/loader) | `0` |
| **`lambda_eff` (`e1 / e2`)** | `46.862097` | `46.862097` | **`46.862097`** (`19.99999999 / 19.99999392 mHa`) | `0.000000` |

### Compliance & Certification Audit (100% PASS)
- **Clean-from-source Apache-2.0 Full-XOR**: All 15 `.kmb` circuits emitted directly from uncompiled classical `.plan` descriptions (`final_plans/angle_k_{0..14}.plan`). Zero precompiled public `.kmb` or extracted public plans used.
- **Symbolic 35-bit arbitrary-`z` Full-XOR proof (`emit.prove`, `best.proof.json`)**: `15/15 PASS` across all `1,219` valid addresses (`max_qubits = 128`, `word_controls = 0`, `z_pow = 0`, `clean_workspace = True`, `phase_coefficients_zero = True`).
- **Negative controls (`negative.py`, `best.negative.json`)**: `6/6` adversarial mutations rejected (`dirty_word`, `cancelled_word_control`, `address`, `ancilla`, `phase`, `constant_error`).
- **Independent C++ AVX-512 verifier (`gen_dfthcsos_prove`, `best.cpp_prove.json`)**: `15/15` forward AND reverse (`restores_previous_batch = true`, `measurements_not_fixed = 0`, `unconditional_phase_zero = true`, `workspace_clean = true`).
- **Dead-cell & unitary invariance**: `1,342` dead words edited, `0` live words changed, `max |U_dec - U| = 3.353e-16`.
- **Fast Rust prescreen (`kickmix-engine verify dfthcsos --threads 3`)**: `PASS`, `score = 254,662,225.15746126`, `canonical_sha256 = cdb54c2838504f8f5f8078b02f1f2f1975a687bad916db7be5a84cab34df1781`.
- **Google's UNMODIFIED official `dfthcsos/verify.py` (`sha256 = 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`) across 3 distinct salts (`234,048` total shots)**:
  - `salt=""` -> `PASS`, `score = 254,662,225.15746126`, `78,016` shots (`89.0s`)
  - `salt="fe76-neon-qromplan-a"` -> `PASS`, `score = 254,662,225.15746126`, `78,016` shots (`68.6s`)
  - `salt="fe76-neon-qromplan-b"` -> `PASS`, `score = 254,662,225.15746126`, `78,016` shots (`63.3s`)

---

## Per-Loader CCX Breakdown (`3,498` CCX/pass — First Clean-from-Source Full-XOR Sub-3,500!)

| Slot `k` | Compiler Family | Prior (`3,531`) | **New (`3,498`)** | Delta | Qubits | Exact Algebraic Breakdown |
|---:|---|---:|---:|---:|---:|---|
| `0` | `3\|8` uncoded | `256` | **`252`** | `-4` | `128` | `4` low + (`83` init + `67` tail) + `96` planes + `2` peeled |
| `1` | `3\|8` uncoded | `255` | **`250`** | `-5` | `128` | `4` low + (`83` init + `67` tail) + `96` planes *(beats `exp-f229` `251`!)* |
| `2` | `4\|7` C-4 | `227` | **`227`** | `0` | `126` | `79` cache + `[38, 38, 36, 36]` |
| `3` | `4\|7` C-4 | `223` | **`222`** | `-1` | `126` | `79` cache + `[38, 38, 36, 31]` (`b5_31_last1`) |
| `4` | `4\|7` C-4 | `229` | **`227`** | `-2` | `126` | `79` cache + `[38, 38, 36, 36]` (`forb=[]` + `b6_36_meet2`) |
| `5` | `3\|8` uncoded | `255` | **`250`** | `-5` | `128` | `4` low + (`83` init + `67` tail) + `96` planes *(beats `exp-f229` `251`!)* |
| `6` | `4\|7` C-4 | `229` | **`227`** | `-2` | `126` | `79` cache + `[38, 38, 36, 36]` (`forb=[]` + `b6_36_meet2`) |
| `7` | `3\|8` uncoded | `253` | **`250`** | `-3` | `128` | `4` low + (`83` init + `67` tail) + `96` planes *(beats `exp-f229` `251`!)* |
| `8` | `4\|7` C-4 | `227` | **`226`** | `-1` | `126` | `79` cache + `[38, 38, 36, 35]` (**first `35`-prod `b=6` via `b6_35_2low_2c`!**) |
| `9` | `4\|7` C-4 | `224` | **`223`** | `-1` | `126` | `79` cache + `[38, 38, 36, 32]` (`b5_32_lin2h1`) |
| `10` | `4\|7` C-4 | `226` | **`223`** | `-3` | `126` | `79` cache + `[38, 38, 36, 32]` (`forb=[]` + `b6_36_lin1h1` + `b5_32_lin2h1`) |
| `11` | `3\|8` uncoded | `254` | **`250`** | `-4` | `128` | `4` low + (`83` init + `67` tail) + `96` planes *(beats `exp-f229` `251`!)* |
| `12` | `4\|7` C-4 | `227` | **`226`** | `-1` | `126` | `79` cache + `[38, 38, 36, 35]` (**`35`-prod `b=6` via `b6_35_2low_1c`!**) |
| `13` | `4\|7` C-4 | `223` | **`222`** | `-1` | `126` | `79` cache + `[38, 38, 36, 31]` (`b5_31_hash2`) |
| `14` | `4\|7` C-4 | `223` | **`223`** | `0` | `126` | `79` cache + `[38, 38, 36, 32]` |
| **Total** | **15 loaders** | **`3,531`** | **`3,498`** | **`-33`** | **`<=128`** | **`2,246` coded + `1,252` uncoded** |

---

## Key Algorithmic Breakthroughs

1. **Exact Hash-Table Meet-in-the-Middle for C-4 `Narrow(V)` (`src/fast_meet.cc`, `src/holes_mega.py`, `-12` CCX across coded loaders)**:
   - Replaced `O(2^(2n))` brute-force pair rank checks with exact canonical RREF hashing of 1-dim and 2-dim left nullspaces (`hash_pairsearch`, `~500×` faster, `< 0.5ms` per trial).
   - Unlocked **Linear-2 + Hash-1 / Linear-2 + Hash-2** row killing on `n = 13` (`2` low-col kills, `N = 78`, `|phi| = 8`), achieving the **first `35`-product `b = 6` blocks** on `k = 8` (`226`) and `k = 12` (`226`), plus **`31`-product `b = 5` blocks** on `k = 3` (`222`) and `k = 13` (`222`).
   - Combined with automatic `detect_forbidden_next_bits` (unlocking all dead cells on `k = 4, 6, 10` preceding uncoded `3|8` slots) and paired same-column dead holes preserving the `V`-hyperplane parity (`src/holes_super.py`).

2. **Upgraded `3|8` Plane Cover Synthesizer (`super_plane38_v2`, `zdim * 10000 + w1_sq`)**:
   - Replaced boolean `n_zero_planes` with squared single-`y` kernel dimension (`w1_sq`) during the `codim > 23` `waste = 2` phase and total zero-waste kernel dimension (`zdim`) for `codim <= 23`, lifting the `96`-piece cover rate from `~5%` to `75%–88%` across all 5 uncoded loaders (`k = 0, 1, 5, 7, 11`).

3. **AVX-512 Bitmask-Accelerated `cuts_fast.cc` + Gap-Aware `TURBO83` Prefix Steering (`src/polish_g27_turbo83_v2.py`, `-21` CCX across uncoded loaders)**:
   - Eliminated 512-byte stack zeroing and redundant 192-bit XORs inside the `q < 64, d < 63` Gray walk (`2.2×` faster) and skipped mathematically futile `steer_once` calls when `gap = u - (d - 1) > 24`, concentrating `2^25` steps directly at `d = 38 (gap = 24)` and `d = 39 (gap = 23)`.
   - Achieved **`init = 83 (junk = 3, cuts = 54) + tail = 67 = 150` high CCX + `96` planes = `250` CCX** on **all four** `k = 1, 5, 7, 11` loaders (beating `exp-f229`'s `251` clean from source!) and **`252` CCX** on `k = 0`.

4. **Definitive Numerical Pareto Audit on `sum_r = 385` (`guarded.npz`)**:
   - Tested joint `(e1 + e2)`-weighted `b2` planting (`r = 384`), RTX 5050 Kronecker-preconditioned alternating `W` refit, and `6.66M` + `26.8M` native C++ `pi_onebody_sa` proposals (`pi_onebody_sa.cc`): `r = 384` stalled at `e1 = 21.10 mHa, leff = 49.64`, proving `guarded.npz` (`sum_r = 385, lambda_eff = 46.862097`) sits at a tight joint Pareto floor.

---

## Packaged Deliverables & SHA-256 Hashes

- **Official Submission ZIP (`16` files)**: `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\best.zip`
  - `zip_sha256`: `4cc7699a0dea0a64789af2f29ef9df13fe0f9782edf4577357d942bdbdecf6c4`
  - `canonical_sha256`: `cdb54c2838504f8f5f8078b02f1f2f1975a687bad916db7be5a84cab34df1781`
- **Clean Apache-2.0 Source ZIP (`60` files, no binaries/KMB/official data)**: `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\source.zip`
  - `sha256`: `8c63aa55da8347d45c13a9d27c70ebb281beaaaaab24b07da11e67da30cbd5a3`
- **Verification Receipts**:
  - `best.receipt.json`, `best.proof.json`, `best.negative.json`, `best.cpp_prove.json`, `best.default.json`, `best.fe76-neon-qromplan-a.json`, `best.fe76-neon-qromplan-b.json`, `best.engine.log`, `best.verify.log`
