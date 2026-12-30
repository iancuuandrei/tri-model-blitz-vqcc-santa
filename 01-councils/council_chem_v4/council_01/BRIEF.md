<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 1 · Breaking `< 243M → < 200M` ALL-GREEN (`dfthcsos` / FeMoCo76o113e)

Only Google VQCC's public Chemistry benchmark (`dfthcsos`, `FeMoCo76o113e`, 76 spatial orbitals, 113 electrons, double-factorized tensor hypercontraction SOS block-encoding). Work independently on original clean-room Apache-2.0 research. You are not alone. Write ONLY to your assigned subfolder. Never edit archived files, verifier files, `chair/` files, or other members' files. No subdelegation. No competitor checkpoints (`guarded.npz` is STRICTLY BANNED — never load or touch it!). No WSP. No Kaggle submission or `.kmb` build in this round.

## The Central Mystery & Mandate
- **CERTIFIED 3/3 Official ALL-GREEN Champion (`#86`):** `274,279,553.9219718` (`3,996` CCX/pass, `(11,127,37)`, `Q=405`, `T_nl=6,439`, `e1=19.7239`, `e2=19.9457 mHa`, `lambda_eff=46.9291`) at `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra86_certify_f10_274m_allgreen\`.
- **VERIFIED Symbolic Best (`#83` live on RTX 5050 — DO NOT touch GPU!):** `270,328,790.79` (`3,892` CCX/pass, `(11,127,37)`, pure `M=16` gauge `mixed_at_M16=[0,0,0,0,0]`, `8` followers at `m=22`, `e1=19.8321`, `e2=19.9274 mHa`) at `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v7apex_rtx5050_allgreen\submission_best_v7.npz`.
- **Core Mystery:** A `(9, 127, 45)` (`A = 1,219`, `254` fewer rows!) 7-bit table is known to exist physically, and `#1` private LB is estimated at `~175M–190M`, whereas our cold-FCIDUMP trainer barely passes at `R = 11` (`A = 1,473`) with `extra_quant ≈ 14.9 mHa` and missed `10/127/43` (`22.39 mHa`). Meanwhile `(28, 63, 24)` ALREADY passed ALL-GREEN chemistry at `19.01 mHa` (`Q = 390, T_nl = 5,885`), only losing at `308.8M` due to `3+8` thrashing (`H_8 = 230 > 184`).

## Official Contract & Fast Cache (READ-ONLY)
- Official verifier package (READ-ONLY): `D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos\` (`verify.py`, `scoreinfra/costs_prepare.py`, `scoreinfra/circuits.py`, `scoreinfra/dfthc_math.py`, `scoreinfra/reference.py`).
- Score: `Score = lambda_eff * Q_total * (T_outer + T_inner + T_givens + 2 * CCX_angles_per_pass)`.
- Gates: `error_1 <= 0.020 Ha`, `error_2 <= 0.020 Ha`, `Lambda > 49.0`, `E_gap > 3.914898 Ha`, `0 < E_gap < 2*Lambda`, `angles_qubits <= 128`, `Z_POW = 0`, identical `J` & `brot` across all `K = ceil(75/J)` circuits, `selection` width = `ceil(log2(76 + R*B))`, `H1_I` & `Hsym_lower` fixed to `FeMoCo76o113e.fixed_shifts.npz`.
- Contract `discussion/753092` (`circuits.py:542-568`): `ANGLE_k` need only be a clean, phase-free involution on the 2-element orbit `{(a, B_{k-1}(a)) <-> (a, B_k(a))}` for all `a < A` (`B_{-1} = 0`), with `CCX`/`CCZ`/`CSWAP` charged by **mean executed count per shot** (`circuits.py:465`).
- **Fast Verified Binary Cache (`0.15s`, `~140 MB` RSS instead of `60s`/`510 MB` ASCII parse!):**
  `..\chair\femoco_ref_cache.npz` (built by Chair from official `check_fcidump()` + `load_fixed_shifts()`, containing `oei`, `h1_thc`, `M_packed` `(2926,2926)`, `M_shifted` `(2926,2926)`, `S`, `beta_1`, `ecore`, `orbitals`, `electrons`, `energy_upper`, `fcidump_sha256`, `shifts_sha256`). You may ALSO call `evaluate_dfthc_angle_words` directly (fits inside `guard.py`'s `850 MB` serialized cap).
- **Read-Only Cold-FCIDUMP Archives & Biblioraft:**
  - Biblioraft `F-CHEM-01..24` (DO NOT REPEAT CLOSED DEAD ENDS!): `D:\tri-model-blitz\00-alphaevolve-arena\MASTER_ARCHIVE\05_BIBLIORAFT_ESECURI_SI_TEORII.md`
  - Cold bases `#78`: `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v6apex_rtx5050_allgreen\` (`11/127/42` `17.304 mHa`, `11/127/37` `18.968 mHa`).
  - Cold `B28` `(28,63,24)` PASS (`19.01 mHa` & `19.80 mHa` `rank426`): `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\`
  - Prior reports: `#84` (`chem_astra84_compiler_gap_cracker\COMPILER_GAP_DOSSIER.md`), `#85` (`chem_astra85_omega_coupled_cotrain\OMEGA_COTRAIN_REPORT.md`), `#87` (`chem_astra87_m32_cptensor_compiler\CP_TENSOR_REPORT.md`), `#88` (`chem_astra88_physics_shape_tree_lab\PHYSICS_SHAPE_TREE_DOSSIER.md`).

## Already Closed (`F-CHEM-01..24` — DO NOT Re-Propose Without an Explicit New Twist)
- `J = 6` at `brot = 7` (`#81`, `0/32` wins, `+540..952` CCX, `+7` Q).
- Cartesian / hierarchical address-bit tying `T1-T5` (`#80`, `36/36` FAIL `>= 93.9 mHa`).
- `B <= 32` at `brot = 7` (`Q = 627` trap in `costs_prepare.py`).
- Effective 2-body rank `R * min(B, C) <= 289` (`#88`, exact PSD floor `20.187 mHa`; `290` allows `19.858 mHa`).
- Uniform `brot = 6` on compact `11/127/37` or `11/127/42` dictionaries (`#88`, span floor `58.3–61.4 mHa`).
- Frozen post-hoc GF(2) CP projection (`#87`, `0/280`) or frozen 4+ suffix locks without prefix/weight/GPU co-training (`#85`, `#88`).

## Six Orthogonal Council Tracks (Write ONLY to Your Assigned Subfolder)
1. **`astra_quant` (Pista A):** Crack the **`extra_quant ≈ 14.9 mHa → 8–10 mHa`** quantization tax! Diagnose mathematically WHY cold-start `10/127/43` & `9/127/45` fail while `9/127/45` physically exists, and design/verify a cold-start training + quantization geometry (initialization, flatness/curvature regularizer, simultaneous `tree_edges + U`, non-uniform stiffness shaping from continuous phase) that cuts `extra_quant` by `>= 30%`, unlocking `9/127/45`, `10/127/43`, `R=5..8 B=127`, and `B=63/47`!
2. **`astra_b28_smallr` (Pista B):** (i) Audit **`28/63/24`** (ALREADY PASSED cold-FCIDUMP at `19.01 mHa`, `Q = 390, T_nl = 5,885`!) under **non-thrashing `4+7` (`H_16 = 115 << 184`) + `#84` `5+5+5` + `L=12`/`m<=22`** — can `28/63/24` beat `11/127/37` (`< 243M`, `< 220M`)? (ii) Audit **Small-`R` High-`C` at `B = 127` (`R = 4..9`, `C = 45..101`, `A = 584..1,219`, `s = 10` bits!!)** where plain `3+8` alone scores `205M–236M` — measure exact FeMoCo continuous capacity floor/ceiling for `R = 4..9`!
3. **`astra_compiler` (Pista C):** Clean-sheet **`ANGLE_k` Involutions BEYOND Unary `4+7` & CP-Rank** (`Q <= 128`, `Z_POW = 0`, phase-free `HMR`): (i) Modular Integer Residual Decoder (`w_j = base_j(h) + delta_j(h,l) mod 128` via Gidney adders + `127!` micro-clustering, eliminating `63->64` binary wraparound!); (ii) Depth-2 nonlinear / shared-prefix / pair-of-words / sparse-angle / exact-Clifford (`0, ±pi/2, ±pi/4`) zero-bank circuits; (iii) Nonlinear `753092` involutions using ALL 35 bits of `B_{k-1}(a)` + `0.5`-T `CCZ_IF` early-eviction!
4. **`fable_chem` (Pista D — Physics & Representation Degrees of Freedom):** Audit EVERY legal degree of freedom in `verify.py` / `dfthc_math.py` / `costs_prepare.py` (`SpinFreeData_V1`) that all 88 prior runs implicitly froze: (i) Sparse/localized orbital support `u_b^{(rho)}` forcing `word = 0` on 40–70% of Givens edges; (ii) Shared vector codebook across `rho` (`D << R*B` distinct rows with cheap address map!); (iii) Hidden `W`/`H2_I`/copy/orbital symmetries and structural bottlenecks separating `270M` from `< 200M` (`#1` LB)!
5. **`neon_bitplane` (Pista E1):** **Bit-Plane Selective Locking** — compress ONLY LSB bit-planes `b_0..b_2` on soft batches `B3..B14` while keeping MSBs `b_3..b_6` exact (eliminating the `>= 50 mHa` MSB wraparound catastrophe of `#85/#87`!) + exact diagnosis & GPU `V8-OMEGA` recipe for scaling `2 -> 10+` simultaneous follower locks!
6. **`neon_code_audit` (Pista E2):** (i) Measure exact immediate `#84` `5+5+5` + `15!` batch-order + `127!` row-perm CCX reduction on `#83`'s `submission_best_v7.npz` (`3,892 CCX = 270.33M`, `0.000 mHa` exact!); (ii) Measure true conditional entropy / nonlinear predictability `H(B_k | B_{k-1}, a)` across consecutive Givens batches on real FeMoCo tables; (iii) Audit `circuits.py:465` mean-shot conditional gate charging (`CCX_IF`/`CCZ_IF`/`CSWAP_IF`) for legal average-Toffoli savings!

## Strict Evidence Standard
- **`CERTIFIED`**: ONLY official 3-salt WSL verified releases (`#86` `274.28M`).
- **`VERIFIED`**: Exact, reproducible calculations via `python -I -B ..\guard.py check.py` on unmodified `dfthc_math.py` / `SpinFreeData_V1` / symbolic replay (state exact scope!).
- **`PROJECTED`**: Conditional scores or GPU extrapolations (state EVERY assumption explicitly!).
- Rigorous negative proofs, lower bounds, and counterexamples are equally valuable — zero hype!

## Operational Contract (MANDATORY)
Every shell command MUST begin with:

    $env:CUDA_VISIBLE_DEVICES='-1'
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
    $env:PYTHONDONTWRITEBYTECODE='1'
    Set-Location -LiteralPath 'YOUR_ABSOLUTE_ASSIGNED_DIRECTORY'
    $env:TMP=$env:TEMP=$PWD.Path

Run Python SOLELY via:

    python -I -B ..\guard.py check.py

`guard.py` serializes all member scripts via Windows Mutex, caps commit (`850 MB`) & peak RSS (`< 880 MB`), and pins 1 CPU core. **STRICTLY NO GPU / PyTorch CUDA / nvidia-smi, NO WSL, NO background processes, NO process killing, NO KMB builds, NO uploads, NO writes outside your assigned subfolder, NO access outside `D:\tri-model-blitz`.** Note: `python -I` isolates `sys.path`, so insert `r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"` explicitly when importing `dfthcsos`.

## Deliverables (inside YOUR assigned subfolder)
1. Concise Romanian **`REPORT.md`** (`<!-- SPDX-License-Identifier: Apache-2.0 -->`) with clear `GO / NO-GO / NEXT-COUNCIL` verdict, exact tables (`CERTIFIED / VERIFIED / PROJECTED`), and explicit recommendation for Council 2 / `V8-OMEGA`.
2. Reproducible **`check.py`** (`# SPDX-License-Identifier: Apache-2.0`).
3. Machine-readable **`receipt.json`** with exact metrics, input SHA-256s, and peak RSS.
Finish promptly. Do NOT wait on other members or background jobs.
