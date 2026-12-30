<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 2 · Controlled Information Asymmetry & Blind Dual Adversarial Review (`< 243M → < 200M` ALL-GREEN)

Only Google VQCC's public Chemistry benchmark (`dfthcsos`, `FeMoCo76o113e`, 76 spatial orbitals, 113 electrons, double-factorized THC SOS block-encoding). Work independently on original clean-room Apache-2.0 research. Write ONLY to your assigned subfolder. Never edit archived files, verifier files, `council_01/` files, or other members' files. No subdelegation. **STRICTLY BANNED:** `guarded.npz`, WSP, GPU / PyTorch CUDA / `nvidia-smi`, WSL, Kaggle uploads, `.kmb` certification, process killing, touching anything outside `D:\tri-model-blitz`.

## Official Certified Baseline (`#89` — `267.48M` ALL-GREEN)
- **CERTIFIED 3/3 Official ALL-GREEN Champion (`#89`):** **`267,477,822.73494348` (`267.48M`)**, `3,817` CCX/pass, `(11,127,37)`, `Q = 405`, `T_nl = 6,439`, `e₁ = 19.8321`, `e₂ = 19.9274 mHa`, `λ_eff = 46.929515` (`D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra89_certify_v7apex_267m_allgreen\`).
- **Official Verifier (READ-ONLY):** `D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos\` (`verify.py`, `scoreinfra/costs_prepare.py`, `scoreinfra/circuits.py`, `scoreinfra/dfthc_math.py`, `scoreinfra/reference.py`).
- **Fast Verified Binary Reference Cache (`0.15s`, `~140 MB` RSS):** `..\..\council_01\chair\femoco_ref_cache.npz`.
- **Important Memory Rule (verified in Council 1):** Full `evaluate_dfthc_vectors` allocates three `267 MB` `N⁴` arrays (`MemoryError` under `850 MB`); compute `e₂` in exact packed `(2926, 2926)` form or blockwise `N⁴` (exact to `1.4e-17 Ha` vs official verifier!), and call unmodified `dfthc_math.py` for everything else.

## Controlled Information Asymmetry Charter (STRICTLY OBEY YOUR ASSIGNED VIEW!)
To prevent groupthink and unlock genuine non-incremental breakthroughs, Council 2 enforces strict **Information Asymmetry**:
1. **Blind Dual Adversarial Reviewers (`review_astra_a` Scientific & `review_astra_b` Systems):** Blind to EACH OTHER! Audit `RECOMBINATION_REPORT.json`, `COMPATIBILITY_GRAPH.json`, `CONDITIONAL_FAILURES.json`, and `DISCOVERY_ARCHIVE/D-CHEM-0001..0022.json` to break our top `V8-OMEGA` stacks (`STACK-1A/2A/2B/2C`) BEFORE committing RTX 5050 GPU hours.
2. **Seat 1 (`c2_splitL_plsb_neon` — 40% Full Context):** Full access to Champion `#89`, Council 1 `RESULTS.md`, and `DISCOVERY_ARCHIVE/`. Build & verify the concrete **`Split-L` (`L_MSB=7..12, L_LSB=6`) + `Cross-Lane P_LSB` + Decoupled 1-Body Banks `0..4` + `odd_m20` + `149`-CCX `L=7`** circuit & warm-refit patch for `V8-OMEGA`!
3. **Seat 2 (`c2_cleansheet_loader_fable` — 25% Clean-Sheet Math + Verifier ONLY):** **DO NOT READ our prior `3+8`/`4+7`/`5+5+5`/`M32` compiler code or `council_01` reports!** Use ONLY `dfthcsos/` verifier contract (`circuits.py`, `verify.py`, `costs_prepare.py`) + raw angle arrays from `#89`'s cold `.npz` table to invent a **NON-SEPARATED / BEYOND-UNARY `ANGLE_k` ARCHITECTURE** targeting **`<= 135` CCX/loader (`<= 2,025` CCX/pass → `< 200M`)**!
4. **Seat 3 (`c2_nonsep_compiler_astra` — 20% Local Component ONLY):** Use ONLY `circuits.py` contract + one follower transition `(B_{k-1}, B_k)` (`A = 1,473`, `Q <= 128`) to break the `149`-CCX `L=7` separated floor via **hybrid-`M` (`M=8/16/32`) / address-twisted `h' = h XOR g(l)` / multi-level / `CCZ_IF`-assisted** involutions (`<= 125–135` CCX) AND test breaking `B=63` `A=1,840`'s separated `4,875`-CCX lower bound!
5. **Seat 4 (`c2_assumption_breaker_astra` — 15% Biblioraft Assumption-Breaker):** Use ONLY `CONDITIONAL_FAILURES.json` (`F-CHEM-01..30`) + official verifier (`dfthc_math.py`, `costs_prepare.py`, `circuits.py`) + cold `#78/#89/#90` `.npz` tables to break 3 hidden assumptions across all 90 runs: (a) **`J = 4` (`K = 19, Q = 398, 89` clean scratch qubits inside `128`, `+112` CCX budget vs `J=5`!)** vs `J = 5, 7, 8`; (b) **unbalanced/comb/hybrid `tree_edges` co-optimized with `U`**; (c) **exact discrete 2-opt / coordinate+weight alternating cure for `#90`'s wave `240->320` loss (`20.2556 mHa -> < 20.0 mHa`?)**!

## Operational Contract (MANDATORY)
Every shell command MUST begin with:

    $env:CUDA_VISIBLE_DEVICES='-1'
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
    $env:PYTHONDONTWRITEBYTECODE='1'
    Set-Location -LiteralPath 'YOUR_ABSOLUTE_ASSIGNED_DIRECTORY'
    $env:TMP=$env:TEMP=$PWD.Path

Run Python SOLELY via:

    python -I -B ..\guard.py check.py

`guard.py` serializes all Council 2 CPU runs via Windows Mutex (`Local\VQCC_CHEM_council_02_members`), caps commit (`850 MB`) & peak RSS (`< 880 MB`), and pins 1 CPU core.

## Mandatory Deliverables (inside YOUR assigned subfolder)
1. Concise Romanian **`REPORT.md`** (or `REVIEW_SCIENTIFIC.md` / `REVIEW_SYSTEMS.md` for Reviewers) with strict `CERTIFIED / VERIFIED / PROJECTED` tags and `GO / NO-GO / REVISE` verdict (`<!-- SPDX-License-Identifier: Apache-2.0 -->`).
2. Reproducible **`check.py`** (`# SPDX-License-Identifier: Apache-2.0`).
3. **`receipt.json`** (exact metrics, input SHA-256s, peak RSS).
4. Schema-valid **`discovery.json`** matching `..\..\DISCOVERY_ARCHIVE\SCHEMA.json` (or `verdict.json` for Reviewers).
