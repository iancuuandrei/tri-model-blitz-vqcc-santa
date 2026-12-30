<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 3 · Chair Synthesis (`2/2` Seats Completed + Parallel GPU `#95`)

- **Date:** `2026-12-28`
- **Official 3/3 Certified ALL-GREEN Champion (`#89`):** **`267,477,822.73494348` (`267.48M`)**, `3,817` CCX/pass, `11/127/37`, `Q = 405`, `T_nl = 6,439`, `e₁ = 19.8321`, `e₂ = 19.9274 mHa`, `λ_eff = 46.929515`.
- **Execution Discipline:** Both Council 3 CPU seats ran strictly serialized via `council_03/guard.py` (`1` core, `CUDA_VISIBLE_DEVICES='-1'`, peak RSS `186.7 MB` & `747.3 MB < 880 MB`), zero GPU/WSL/KMB/`guarded.npz`/upload. Parallel GPU `#95` completed cleanly (`0 MiB` GPU, `1,257` checksums). **Total LEGO Discovery Archive: `33` validated bricks (`D-CHEM-0001..0033`).**

---

## 1. Council 3 + `#95` Final Ledger

| Run / Seat | Model | Peak RSS / VRAM | Discovery ID | Verdict & Headline Verified Finding |
|---|---|---|---|---|
| **Seat 1** (`c3_compiler_gap_astra`) | `Astra max` | `186.7 MB` CPU | `D-CHEM-0032` | **`GO` exact `J=5` patch: `3,803` CCX/pass on UNCHANGED `#89` words (`-14` CCX vs `#89`, `-9` vs `#94` → `266.95M` `PROJECTED`)!** `B0 = 281`, `B1 = 270`, `7/8` followers = `237` (`355` circuits, `1.046M` checks, `3,195/3,195` mutations). Proved exact restricted lower bounds (`B1 >= 266`, `B0 >= 271`, `B4 >= 228`). **Closed (`NO-GO`):** `J = 4` (`4,902` CCX, lost ALL matched synthetic check counts vs `J=5`), `J = 3` (`5,475`), `4+3+4` mixed feedback (`+80` CCX), quadratic word invariants (`0/1,015`), `CCZ_IF` on `B0` (`281.5`), and `B0` 14-qubit borrow (`985` CCX). |
| **Seat 2** (`c3_quant_physics_fable`) | `Fable 5.2 xhigh` | `747.3 MB` CPU (`35.8 min`) | `D-CHEM-0033` | **Complete First-Principles Physics Proof:** (1) `extra_quant = 14.0 mHa` (`196 mHa²`) is what remains after `99.7%` of Bennett variance (`72,641 mHa²`) is cancelled; `86%` of realised loss is paid in the stiffest `10.7%` (`11,182` words), while the softest `68%` carry only **`3.1%`** of priced loss! (2) **Closed (`NO-GO`):** OBQ/lattice (`0.001%`, isotropic row Hessian), Huffman/tree search (`<= 1.9%`), post-hoc discrete polish (`-0.063 mHa`), signed-W/copy-tax (`0.85–3.3 mHa²` across `R=9..28, B=47..127`), cold `9/127/45` unless `e_c` drops `~2 mHa`. (3) **Solved `12.52 vs 3.81 mHa`:** `+77.2 mHa²` block-diagonal `11`-group core + `+52.2 mHa²` rank-`37` copies (+only `0.9 mHa²` PSD!). (4) **`GO` levers (`PROJECTED` `e₂ = 16.6–17.8 mHa`, `2×–2.6×` headroom!):** `2×–4×` continuous steps (`-13..-44 mHa²`) + **`SHL1280` (`984` waves in first `12%` of words, `-20..-47 mHa²`, kill `< 17.6 mHa` at `11,182` words)** + soft-`68%` check placement! |
| **GPU `#95`** (`chem_astra_gpu95`) | `Astra max` | `938 MiB` VRAM (`0 MiB` exit) | `D-CHEM-0031` | Independently confirmed `BETA` relaxation (`NO-GO`, `-0.64 mHa` at `λ_eff=48.97`), proved `+15k` extra continuous steps at `β=1e-5` ALREADY cut `11/127/37` `e_c` `12.522 → 11.952 mHa` (`λ_eff=46.9203`, beating Fable's `12.0` gate at `77k` steps!), proved planted `fb=2` costs `+20..+29` CCX (destroys high controls), and proved contiguous `8–14`-link `P_LSB` chains fail (`21.48–30.26 mHa`, vs `#89`'s 4 disjoint `2`-link islands `19.93 mHa` PASS!). |

---

## 2. Immediate Next Action (`[Astra GPU #96]` — Direct Colab A100 Scaling Gate!)
Test Fable's **exact two `GO` compute levers** cleanly on RTX 5050 BEFORE touching Google Colab A100/H100 credits:
1. **Stage 1 (Continuous Depth Gate):** Extend `#95`'s `11.952 mHa` (`77k` steps, `β=1e-5, λ_eff=46.9203`) to **`137k`–`150k` steps** (`2×+` continuous) → target `e_c <= 11.4–11.6 mHa` (`-22..26 mHa²`).
2. **Stage 2 (`SHL1280` Early-Wave Concentration Gate):** Run **`984` lock waves on the first `11,182` stiffest words (`10.7%`)** + `160` waves on the remaining `89.3%` — exact kill criterion: **fit `< 17.4–17.6 mHa` at `11,182` locked words** (`< 17.8 mHa` unconstrained full grid = **`2×` `#89`'s variance headroom!!**).
3. **Stage 3 (Disjoint Soft-Island Compression + `D-CHEM-0032` Compiler):** On that `2×`-headroom base, pack **disjoint `2`-link / `3`-link follower islands** (`m = 20` `227` CCX, `m = 18` `217` CCX, `2–4 × 183` CCX disjoint `L = 12`) strictly onto Fable's softest `68%` edges (`3.1%` loss!) + `D-CHEM-0032`'s `281 / 270 / 237` compiler → **`< 255M` ALL-GREEN** + **immediate `GO` to package `vqcc_chem_colab_v8.tar.gz` for Colab A100/H100 (`250k–500k` + `SHL2560` multi-seed!)**!
