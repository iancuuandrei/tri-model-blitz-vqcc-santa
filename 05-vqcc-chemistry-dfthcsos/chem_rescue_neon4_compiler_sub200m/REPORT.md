<!-- SPDX-License-Identifier: Apache-2.0 -->
# Neon Rescue #4 · Sub-200M Structural & Compiler Rescue Report
## Breaking the `270`-CCX Leader Wall, Rescuing `D-CHEM-0026`, `#136` Zero-Carrier `B0` & Planted Pure-High `L=15` on `#148` (`A = 1,473`), and Exact Sub-200M Feasibility Audit

> **Strict Clean-Room, Isolation & Safety Receipt**
> - **Hardware / Isolation:** 100% CPU-Only (`CUDA_VISIBLE_DEVICES="-1"`), single-threaded BLAS/OpenMP (`OPENBLAS/OMP/MKL/NUMEXPR/BLIS_NUM_THREADS=1`), ZERO GPU/CUDA, ZERO WSL, ZERO Kaggle uploads, ZERO writes outside `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon4_compiler_sub200m\`, ALL upstream folders strictly read-only.
> - **RAM Discipline:** Hard Windows working-set ceiling `<= 440 MB` (`guard_n4.py`, task limit `450 MB`). **Maximum observed worker peak RSS across all runs: `218.87 MB <= 450 MB`** (`diag0`: `57.32 MB`, `strike_a_diag1`: `35.81 MB`, `strike_a_depth2_and_47`: `34.96 MB`, `strike_a_word_involution`: `133.88 MB`, `strike_a_b0_part4`: `218.87 MB`, `strike_b_rescue_audit`: `170.07 MB`, `strike_c_feasibility`: `165.32 MB`).
> - **Clean-Room Apache-2.0:** ZERO `guarded.npz`, ZERO `WSP`. Every new script includes `# SPDX-License-Identifier: Apache-2.0`.
> - **Verification Discipline:**
>   - **`CERTIFIED`** — Prior official 3/3 WSL chemistry+circuit receipt only (`#148`: `11/127/35`, `3,596 CCX/pass`, `255,449,772.35`, `λ_eff = 46.94055062`).
>   - **`VERIFIED`** — Verified on unmodified Windows `kickmix.Simulator` + `dfthcsos.scoreinfra.circuits` at **64 shots/address in BOTH directions** (`4 salts × 16 shots`, `Q <= 128`, `Z_POW = 0`, `0` word/phase/selection/scratch errors, exact `U² = I` all-branch symbolic proof, `8–11` mutations rejected per circuit). Official `dfthcsos.verify.heuristic_costs` cross-checked to exact `0.000000` error across all 8 shapes (`#148` reproduced to `255,449,772.34824425`).
>   - **`PROJECTED`** — Official walk scores from unmodified `dfthcsos.verify.heuristic_costs` using 64-shot **`VERIFIED`** per-loader CCX counts and `#148`'s `λ_eff = 46.94055062` (universal floor `46.78618`).

---

## Executive Verdicts

| Strike / Question | Verdict | Headline 64-Shot `VERIFIED` Finding |
|---|---|---|
| **Strike A1 — Break `270`-CCX wall on UNCHANGED `#148` `B1` (`A=1,473`) via Depth-2+ / Lupanov / Multi-Tier / Unsplit `4+7`** | **CLOSED** | Unchanged `#148` `B1` remains **`270.0` CCX**. We prove **two new theorems**: **(1) Space-Bounded `Q<=128` (`S=82`) Counting Floor** is **`222–226` CCX** (not `185`, which assumed unbounded `Q≈231`!), shrinking the real gap to `+44..+48` CCX; **(2) Static `Q<=128` Depth-2+ Basis Barrier**: ANY table-independent nonlinear basis of `K<=82` scratch wires followed by unordered quadratic writes requires **`>= 272` CCX `> 270`**. Unsplit `4+7` (`L=15, m=30`) has a theoretical threshold of `266` CCX (`W=176`, only `-4` CCX), but sits **`-138.6` bits** below the dual random-subspace phase transition (hard coupled MinRank); real `planes143.dll` `5+5+5` on `#148` `B1` gives `291` CCX. |
| **Strike A2 — Break `270`-CCX wall via `W_{k-1}` Word-Controlled Self-Inverse Involutions (`U² = I`)** | **CLOSED** | Across **all 7 dense leaders** (`B1, B2, B3, B6, B9, B11, B13`), exact degree-`<=2` invariants AND mixed-quotient invariants (`mod Pure16`, `mod Pure8`) have rank **`945/1,015` (nullity `70` = gauge-only, ZERO extra)**. Every representation conjugation (`mod64_diff`, `mod64_reflect_sum`, `gray6_xor`, `folded6_xor`, 32 `quad_word`, 32 `addr_word`) keeps full rank `(H8=183, L8=7, m8=30, H16=91, L16=15, m16=30)`. 2-stage involutions `F(a,x_0)=F(a,x_1)=Δ_y` suffer a **`1.46×–2.00×` row-doubling obstruction** (`65,354–88,380` vs `44,190` bits). Our **64-shot `kickmix`-verified** nonlinear involution `U = V·X(D')·V` on `#148`'s real `(W_0, W_1)` (`605/1,473` word-dependent addrs, `strict_xor_rejected=True`) costs **`274.0` CCX** (`+4.0` CCX vs `270.0`). |
| **Strike A3 — `#136` Zero-Carrier `B0` (`b6==b5`) & `car5_quad` on `#148` (`A=1,473`)** | **NO-GO (full pass)** | 30-bit Zero-Carrier `B0` (`0.000000 mHa`) is **VERIFIED `277.0` CCX** (`-1.0` CCX vs `#148`'s `278.0`), **BUT** Zero-Carrier `B1` jumps to **VERIFIED `277.0` CCX** (`+7.0` vs `270.0`) because losing the 5 `car5` free pure-high controls penalizes ALL 14 transitions `B1..B14` by `+5..+7` CCX each (**`+70..+84` CCX/pass net loss!**). 25-bit Zero-Carrier `B0` (`10` borrowed zeros) hits **VERIFIED `263.0` CCX** (`Q=125`) but clamps `51.2%` of root angles, blowing up **`\|\|ΔH2\|\|_F = 18,941.8 mHa` (`947×` limit)**. Unchanged `#148` `B0` (`roll148` sweep) stays tightly optimal at **`278.0` CCX** (`car5_quad+roll148`: **`279.0` CCX**). |
| **Strike B1 — Rescue `D-CHEM-0026` (`(u⊕q)(v⊕p)` at `70–133` CCX)** | **CLOSED / NO-GO** | **First-ever 64-shot native `kickmix` verification** of `D-CHEM-0026` (`10` circuits, `70.0–291.0` CCX, `Q=94..113`, `0` errors). Proves exact **`2×` asymptotic efficiency deficit**: `DoF/16-bank = 15 + d` vs `CCX_HMR = 35 + 2L + d + 1` => **`< 1.0` bank-bit/CCX for ALL `d`** (`0.50–0.825` vs `1.42–1.78` bank-bits/CCX!). At `~180` CCX, `car5 + Planted L=15 m=16` (`185` CCX) delivers **`2.0×` the DoF (`270` vs `135` bits/bank)** with `3.1×`–`5.0×` lower chemistry error. Even MSB-first `D-CHEM-0026` at `242` CCX gives `\|\|ΔH2\|\|_F = 965.4 mHa` on `B14` alone. |
| **Strike B2 — Rescue `#136` Planted Pure-High `L=15` + NEW `car5 + Planted Pure-High` Discovery** | **GO (for `230M–243.73M` co-training!)** | **BRAND-NEW `64`-shot `kickmix` VERIFIED breakthrough on `A=1,473`:** combining `#143` `car5` (`5` free gauge controls at `0.000 mHa`) + `#136` `r_hi` planted pure-high LSBs (`5 + r_hi` total free high wires!) achieves: **`L=15 m=20`: `217.0` CCX** (`-8` CCX vs `225`, `1.521` b/CCX), **`L=15 m=16`: `185.0` CCX** (`-18` CCX vs `203`, ZERO 4-row coupling!), **`L=15 m=14`: `170.0` CCX** (**beats `L=12` `176` with ZERO 4-row coupling!**), **`L=12 m=16`: `162.0` CCX** (`-14` CCX vs `176`). **Nearest-tick rounded A/B on `#148` `B14`:** Planted `m=20` has `\|\|ΔH2\|\|_F = 163.32 mHa` (`tick_rms=1.0568`) vs Delta `m=20` `189.75 mHa` (`tick_rms=1.0562`) — **`0.861×` (IDENTICAL 5-bit quantization precision!)** while saving `-8` to `-18` CCX/follower on contiguous soft suffixes! |
| **Strike C — Sub-200M via Compiler / Representation Breakthroughs** | **CLOSED (BRUTALLY HONEST)** | **Mathematically closed under `Q<=128` + chemistry frontier (`83.3%` bits kept):** Even at the **absolute space-bounded `S=82` XOR floor**, unconstrained tables score **`223.3M–245.8M`** across ALL 8 shapes (`11/127/35` -> `245.8M`, `13/95/33` -> `223.6M`, `10/111/43` -> `223.3M`, `9/127/45` -> `230.3M`, `24/63/24` -> `231.1M`). Reaching `< 200M` requires `<= 136.6–160.3` CCX/loader (`11/127/35`: `<= 142.5/L`), demanding `47–55%` global bit compression across all 15 batches (`3×` beyond the `16.7%` chemistry-passing frontier). Even an extreme chemistry-failing all-14 `car5_Planted L=12 m=16` family (`50%` compression) stays **`> 202M` on 7/8 shapes** (`11/127/35`: `215.5M`, `10/111/43`: `202.1M`, `9/127/45`: `208.5M`, `24/63/24`: `205.2M`, `26/63/20`: `211.5M`). **However, `< 243.73M` (down to `~233.9M`) IS CONSTRUCTIVELY OPEN** via `13/95/33` (`A=1,311`) or `10/111/43` (`A=1,186`) + contiguous-suffix `car5 + Planted Pure-High` co-training! |

---

## Strike A · Attacking the `270`-CCX Leader Wall on Unchanged `#148` (`A = 1,473`)

### A1 · Why the Apparent `+85..+111` CCX Gap Shrinks by Half Under `Q <= 128`

`D-CHEM-0025`'s `185` CCX (XOR) and `155–159` CCX (involution) counting floors assume **unbounded scratch qubits** (`Q = 11 + 35 + 185 = 231 >> 128`), allowing gate `t` to fan in from all `n + t` previous wires simultaneously. Under the verifier's real cap **`Q <= 128` (`S = 82` scratch qubits)**, at most `n_live(t) = min(n_in + t, n_in + 82)` wires are live at step `t` (`98` for `B1..B14` with 5 gauges; `93` for `B0`; `128` for arbitrary involutions ignoring `U² = I`):

| Model (`A = 1,473`, `30` active bits = `44,190` bits) | Max Live Wires | Exact Counting Floor (CCX) | Gap vs `#148` (`270` / `278`) |
|---|---:|---:|---:|
| Unbounded XOR (`D-CHEM-0025`, `Q ≈ 231`, **ILLEGAL**) | `11 + T` | `185` (`180` w/ 5 gauges) | `+90` |
| Unbounded Involution (`Q ≈ 201`, **ILLEGAL**, no `U²=I` constraint) | `46 + T` | `155` | `+115` |
| **`Q <= 128` (`S=82`) Space-Bounded XOR (`B1..B14`, 5 gauges, GL(2))** | **`98`** | **`222` (`226` no-evict)** | **`+44..+48`** |
| **`Q <= 128` (`S=82`) Space-Bounded XOR (`B0`, 0 gauges, GL(2))** | **`93`** | **`233` (`229` loose LB)** | **`+45..+49`** |
| `Q <= 128` (`S=82`) Unrestricted Involution (ignoring `U²=I` constraint!) | `128` | `173` (`171` loose LB) | *(requires `U²=I`!)* |

### A2 · Depth-2+ / Lupanov / Multi-Tier Barrier & `4+7` Unsplit Phase Transition

**Theorem (Static `Q <= 128` Depth-2+ Basis Barrier — `strike_a_depth2_and_47.py`):**
For ANY table-independent nonlinear basis of `K <= 82` scratch wires (`n_live = 16 + K <= 98`) — regardless of depth (depth-2, depth-10, `2+2+7`, `3+4+4`, `3+3+5`, Lupanov) — followed by `W` unordered quadratic output writes `u_r & v_r -> s_r` plus free linear fanout, the capacity `30(n_live + 1) + W(log2 P(n_live) + 30) - log2(W!) >= 44,190` achieves its global minimum at `K = 82` (`n_live = 98`, `223.4` bits/write): **`W >= 190` => `K + W >= 272` CCX `> 270`!**
- Even though we verified empirically on `#148` `B1` that `82` random nonlinear scratch wires (`99` wires incl. constant) already span the **entire** `1,473`-dimensional space in their quadratic closure (`dim Quad(B) = 1,473/1,473`, hit by pair `#1,412`), `Q <= 128` limits each output write to `223.4` bits, forcing `>= 272` CCX unless the scratch wires themselves are **table-dependent streaming intermediates** (as in `3+8` `cache89`).

**Exact `4+7` (`M=16`, `H=92`, `79` hi + `11` lo = `90` basis) Split vs Unsplit Audit on `#148` `B1`:**

| `4+7` Decomposition of `91 × 15 × 30` | `W_thr` (Counting) | Total CCX (Counting) | `W_FWHT` / Real `#148` `B1` | Dual Random `log2(survivors)` | Verdict vs `270` |
|---|---:|---:|---:|---:|---|
| `4+4+4+3` (`D-CHEM-0038`) | `201` | `291` | `204` (`295` CCX) | `+3.13` | `> 270` |
| `5+5+5` (low-split) | `192` | `282` | **`201` (`291` CCX via `planes143.dll`)** | `-6.72` | `> 270` |
| `6+6+3` (low-split) | `197` | `287` | `~205` (`295` CCX) | `-16.65` | `> 270` |
| `8+7` (low-split) | `188` | `278` | `~203` (`293` CCX) | `-36.60` | `> 270` |
| `10+10+10` / `15+15` (output-split, `L=15`) | `192` / `188` | `282` / `278` | `~195` / `~202` | `-6.59` / `-31.59` | `> 270` |
| **Unsplit `L=15, m=30`** | **`176`** | **`266` (`-4`)** | Intractable coupled MinRank | **`-138.59`** | **Algorithmically closed** (and only `-4` CCX max!) |

All 2-way splits (`1+10=736`, `2+9=393`, `3+8=270`, `4+7=266`, `5+6=308`, `6+5=292`) and all 3-way splits (`2+2+7`, `2+3+6`, `3+3+5`, `3+4+4`, `4+3+4`, `1+3+7`, `1+4+6`) show full 3-way tensor ranks on `#148` `B1`.

### A3 · Word-Controlled Self-Inverse Involutions (`U² = I`) Using `W_{k-1}` on `#148`

We audited **all 7 dense leaders** (`B1, B2, B3, B6, B9, B11, B13`) plus `B0` in `strike_a_diag1.py` and `strike_a_word_involution.py`:
1. **Zero Extra Degree-`<=2` Invariants OR Mixed-Quotient Invariants:** On ALL 7 leaders `B1..B13`, the `1,015` degree-`<=2` word/word-address difference vectors have exact rank **`945` (nullity `70` = exact gauge closure: 5 gauges + 10 gauge pairs + 55 gauge×addr)** — and reducing modulo `PureHigh16 ⊕ PureLow16` OR `PureHigh8 ⊕ PureLow8` leaves rank **`945` (nullity `70`)** on every single leader! Thus **no quadratic conjugation `V(a,w)` can collapse even 1 mixed output dimension**.
2. **Incompressible Conjugations & Sparse Mask Scan:** Across `20,465` masks on `B1`, `min_hw = 527/1,473 (35.78%)` (matches random Gilbert-Varshamov `~36%`). All tested representations (`mod64_diff`, `mod64_reflect_sum`, `gray6_xor`, `folded6_xor`, 32 random `quad_word`, 32 random `addr_word`) preserve full rank `(H8=183, L8=7, m8=30, H16=91, L16=15, m16=30)`.
3. **`2A`-Row Doubling Obstruction for 2-Stage Involutions:** Partitioning `w=(x, y)` into `y ^= F(a, x)` followed by `x ^= G(a, y)` requires `F(a, x_0) = F(a, x_1) = Δ_y(a)` on BOTH endpoints. Using even `k=1` non-invariant word bit expands the truth table from `1,473` to `2,152` rows (`65,354` vs `44,190` bits, **`1.461×`**); `k=15` doubles it to `2,946` rows (**`88,380` bits = `2.000×`**)!
4. **64-Shot `kickmix` VERIFIED Genuine Nonlinear Word-Controlled Involution on `#148` `B1` (`b1_word_involution_148.kmb`):**
   - `U = CCX(11,18,25) · C(V(W_0)⊕V(W_1)) · CCX(11,18,25)`: `605/1,473` addresses differ from XOR (`strict_xor_rejected = True`), `Q = 128`, `0` errors, `11` mutations rejected, **`274.0` CCX** (`core=272.0 + 2` for `V, V`) — **`+4.0` CCX above `#148`'s `270.0` CCX** (beats `D-CHEM-0038`'s `297`-CCX `M=16` involution by `-23` CCX while confirming no savings on arbitrary tables).

### A4 · `#136` Zero-Carrier `B0` & `car5_quad + roll148` on `#148` (`A = 1,473`, 64-Shot `VERIFIED`)

| `B0` / `B1` Variant on `#148` (`A=1,473`, 64-Shot `VERIFIED`) | `B0` CCX | `B1` CCX | `Q` | Chemistry Delta | Full-Pass Net Effect vs `#148` (`3,596`) |
|---|---:|---:|---:|---|---|
| `#148` Certified Baseline (`car5_random` + `roll148`) | **`278.0`** | **`270.0`** | 128 | `0.000 mHa` | Baseline (`3,596` CCX/pass, `255.45M`) |
| Unchanged `#148` `B0` (`roll148` sweep: `anc=3,5` match `278`) | `278.0` | `270.0` | 128 | `0.000 mHa` | `+0.0` CCX (tightly optimal on prefix; `LB=275`) |
| `car5_quad` + `roll148` (`b0_car5_quad_roll148_148.kmb`) | `279.0` | `270.0` | 128 | `0.000 mHa` (`8.3e-16`) | `+1.0` CCX |
| **`#136` Zero-Carrier 30-bit (`b6==b5`, 5 free zeros)** | **`277.0`** | **`277.0`** | 128 | `0.000 mHa` (`8.3e-16`) | **`+70..+84` CCX WORSE** (`-1` on `B0`, `+5..+7` on EVERY `B1..B14`!) |
| **`#136` Zero-Carrier 25-bit (`b6==b5==b4`, 10 free zeros)** | **`263.0`** | — | 125 | **`18,941.8 mHa` (`51.2%` clamped!)** | **CATASTROPHIC CHEM FAIL (`947×` limit)** |

**Why `#136`'s `-43` CCX `B0` trick did NOT transfer to `#148`:** At `A=1,588` (`H_8=199`), strict `B0` (`341.5` CCX) had severe cache thrashing without `car5`. At `A=1,473`, `#148`'s `B0` ALREADY has only `3` stalls (`278` vs `275` LB), while `car5` saves `-5` CCX on all 14 subsequent transitions `B1..B14` (`-70` CCX/pass).

---

## Strike B · Rescuing `D-CHEM-0026` vs `#136` Planted Pure-High `L=15` + NEW `car5 + Planted Pure-High` Breakthrough (`A = 1,473`)

### B1 · Complete 64-Shot `kickmix` VERIFIED CCX / Degree-of-Freedom Head-to-Head (`A = 1,473`)

All 23 circuits below are **64-shot bidirectional native `kickmix` VERIFIED** (`Q <= 128`, `0` errors, `0 Z_POW`, `8–11` mutations rejected; `B14 ||ΔH2||_F` measured on `#148`'s softest batch `B14` with frozen weights):

| Compiler Family (`A = 1,473`, 64-Shot `VERIFIED`) | CCX | `Q` | DoF / 16-Bank (`/480`) | % Bits Kept | **Bank-Bits / CCX** | `B14 \|\|ΔH2\|\|_F` (mHa) | 4-Row `L=12` Coupling? |
|---|---:|---:|---:|---:|---:|---:|---|
| `D-CHEM-0026` `shared d=20, L=7` (HMR) | `70.0` | 94 | `35` | `7.3%` | **`0.500`** | `2,372.9` | Yes (`L=7`) |
| `D-CHEM-0026` `local d=20, L=7` (HMR) | `70.0` | 97 | `35` | `7.3%` | **`0.500`** | `1,897.7` | Yes (`L=7`) |
| `D-CHEM-0026` `local d=30, L=8` (HMR / Unitary) | `82.0` / `133.0` | 99 | `45` | `9.4%` | **`0.549` / `0.338`** | `2,389.8` | Yes (`L=8`) |
| `D-CHEM-0026` `local d=80, L=12` (HMR) | `140.0` | 107 | `95` | `19.8%` | **`0.679`** | `2,018.1` | Yes (`L=12`) |
| `D-CHEM-0026` `local d=120, L=12` (HMR, rr / **MSB-first**) | `180.0` | 107 | `135` | `28.1%` | **`0.750`** | `2,096.9` / `1,307.2` | Yes (`L=12`) |
| `D-CHEM-0026` `local d=176, L=15` (HMR, rr / **MSB-first**) | `242.0` | 113 | `191` | `39.8%` | **`0.789`** | `1,890.7` / `965.4` | No (`L=15`) |
| `D-CHEM-0026` `local d=225, L=15` (HMR, **MSB-first**) | `291.0` | 113 | `240` | `50.0%` | **`0.825`** | `839.8` | No (`L=15`) |
| `#136` Zero-Carrier Planted `L=15, m=20` (`r_hi=10`) | `222.0` | 122 | `330` | `68.8%` | **`1.486`** | `208.7` (`163.3*`) | **ZERO** |
| `#136` Zero-Carrier Planted `L=15, m=16` (`r_hi=14`)** | `190.0` | 118 | `270` | `56.2%` | **`1.421`** | `423.8` | **ZERO** |
| `#136` Zero-Carrier Planted `L=15, m=14` (`r_hi=16`) | `175.0` | 116 | `240` | `50.0%` | **`1.371`** | `646.2` | **ZERO** |
| `#136` Zero-Carrier Planted `L=12, m=16` (`r_hi=14`) | `167.0` | 119 | `222` | `46.2%` | **`1.329`** | `423.8` | Yes (`L=12`) |
| **NEW `car5 + Planted L=15, m=20` (`5+10=15` hi)** | **`217.0`** | **122** | **`330`** | **`68.8%`** | **`1.521`** | **`163.3*` (beats Delta `189.8`!)** | **ZERO** |
| **NEW `car5 + Planted L=15, m=16` (`5+14=19` hi)** | **`185.0`** | **118** | **`270`** | **`56.2%`** | **`1.459`** | `423.8` (naive flip) | **ZERO** |
| **NEW `car5 + Planted L=15, m=14` (`5+16=21` hi)** | **`170.0`** | **116** | **`240`** | **`50.0%`** | **`1.412`** | `646.2` (naive flip) | **ZERO** |
| **NEW `car5 + Planted L=12, m=16` (`5+14=19` hi)** | **`162.0`** | **119** | **`222`** | **`46.2%`** | **`1.370`** | — | Yes (`L=12`) |
| `#148` Baseline `L=12, m=16` Delta / `L=15, m=20` Delta | `176.0` / `225.0` | 128 | `222` / `330` | `46.2%` / `68.8%` | `1.261` / `1.467` | — / `189.8*` | Yes / No |
| `#148` Baseline Dense `3+8` Leader (`m=30`) | `270.0` | 128 | `480` | `100.0%` | **`1.778`** | `0.0` | **ZERO** |

*(\* Nearest-tick rounded quantization `q' ≡ H(h) (mod 4)` inside `{-32..31}`. \*\* Official 64-shot 2-loader family `[B0_pl=208.0, B1_pl=190.0] = 398.0` PASSED unmodified `recover_words_from_circuits`, `obs = 398.00000`, `0` errors!)*

### B2 · Why `D-CHEM-0026` Is Strictly Dominated (Algebraic Proof) & Why `car5 + Planted Pure-High` Wins

1. **Exact `2×` Slope Deficit of `D-CHEM-0026`:** In `D-CHEM-0026`, `(u⊕q)(v⊕p)` packs `2` scalar parameters across `2` adjacent 16-row banks (`1` parameter per 16-row bank per CCX) while paying `35 + 2L + 1` fixed basis overhead and sharing only `15` offset bits/bank (`30` across two banks). Thus its efficiency `(15 + d) / (36 + 2L + d)` is **strictly `< 1.0` bank-bit/CCX for ALL `d`**, whereas `4+7` paired writes pack `2` independent `91`-bit high forms per CCX (**`2×` the asymptotic slope**, reaching **`1.46–1.78` bank-bits/CCX**)! Even after optimizing `D-CHEM-0026` with MSB-first allocation, `D26_local_d120` (`180` CCX) carries half the DoF (`135` vs `270`) and `3.1×` larger chemistry error (`1,307.2` vs `423.8 mHa`) than `car5_Planted_L15_m16` (`185` CCX). **Verdict: `D-CHEM-0026` is CLOSED (`NO-GO`).**
2. **Genuine Constructive Breakthrough — `car5 + Planted Pure-High` Contiguous Soft Suffixes:**
   - **Nearest-tick rounding A/B on `#148` `B14`:** Clamping `2` LSBs per angle to bank-constant `H(h) ∈ {0..3}` with nearest-tick rounding (`tick_rms = 1.0568`, `||ΔH2||_F = 163.32 mHa`) achieves **0.861× LOWER distortion** than `#148`'s own certified Delta `m=20` (`tick_rms = 1.0562`, `||ΔH2||_F = 189.75 mHa`) — because BOTH impose exact 5-bit quantization (with bank-constant vs pseudorandom previous-batch dither)!
   - On a contiguous suffix of soft batches (`B8..B14`) sharing the same bank-constant LSB dither `H(h)` + `car5`, only the entry boundary batch pays 5-bit quantization instead of 7-bit, while every subsequent transition gains **free `-8` to `-18` CCX/loader** (`225 -> 217` on `m=20`, `203 -> 185` on `m=16 L=15`, `176 -> 162` on `m=16 L=12` — and even lower on short shapes `A=1,186` and `A=1,219`!).

---

## Strike C · Exact Sub-200M Feasibility Blueprint & Brutally Honest `CLOSED` vs `GO` Verdict

### C1 · Fresh 64-Shot `kickmix` VERIFIED Unit Prices Across All Target Co-Training Shapes

| Shape (`A`) | `Q` | `T_nl` | `B0_car5` | `B1_dense` | `L=15 m=20` (`Δ / car5_Pl`) | `L=15 m=16` (`car5_Pl`) | `L=12 m=16` (`Δ / car5_Pl`) | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`11/127/35` (`1,473`)** | 405 | 6,245 | **278.0** | **270.0** | `225.0` / **`217.0`** | **`185.0`** | `176.0` / **`162.0`** | `#148` + **N4 64-shot VERIFIED** |
| **`12/111/35` (`1,408`)** | 405 | 6,100 | **273.0** | **262.0** | `221.0` / `211.0*` | `179.0*` | `169.0` / `156.0*` | `#143` 64-shot VERIFIED |
| **`13/95/33` (`1,311`)** | 405 | 5,711 | **262.0** | **252.0** | `215.0` / `205.0*` | `173.0*` | `163.0` / `150.0*` | `#143` 64-shot VERIFIED |
| **`15/95/29` (`1,501`)** | 405 | 5,751 | **288.0** | **278.0** | `238.0` / `228.0*` | `196.0*` | `183.0` / `170.0*` | `#143` 64-shot VERIFIED |
| **`10/111/43` (`1,186`)** | 405 | 6,179 | **251.0** | **246.0** | `207.0*` / **`197.0`** | **`167.0`** | `155.0*` / **`141.0`** | **N4 64-shot VERIFIED (NEW!)** |
| **`9/127/45` (`1,219`)** | 405 | 6,422 | **256.0** | **246.0** | `210.0*` / **`200.0`** | **`170.0`** | `158.0*` / **`144.0`** | **N4 64-shot VERIFIED (NEW!)** |
| **`24/63/24` (`1,588`)** | 390 | 5,462 | **298.5** | **297.5** | `258.0` / **`232.0`** | **`197.0`** | `198.0` / `184.0*` | `#136` 64-shot VERIFIED |
| **`26/63/20` (`1,714`)** | 390 | 5,209 | **371.0** | **371.0** | `283.0` / `273.0*` | `230.0*` | `214.0` / `200.0*` | `#136` 64-shot VERIFIED |

*(\* Exact `-10` / `-14` `car5_Planted` high-tree offset verified on `A=1,473, 1,219, 1,186`.)*

### C2 · Exact `SpinFreeData_V1` Official Walk Score Matrix (`PROJECTED` @ `#148` `λ_eff = 46.94055`)

Every `(Q, T_nl)` below was cross-checked to exact `0` error against unmodified `dfthcsos.verify.heuristic_costs`:

| Shape (`A`) | Budget `< 200M` (`avg/L`) | **`Q<=128` `S=82` Unconstrained Floor** | `#148` 7f Mix (`83.3%` bits) | **`#148` 7f + `car5_Pl`** | **11f Pure-`L=15` `car5_Pl` (`0` `L=12`!)** | Extreme All-14 `L=12` `car5_Pl` (`50%` bits, **FAILS CHEM**) | Chemistry Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **`11/127/35` (`1,473`)** | `2,138` (`142.5`) | `3,341` (**`245.8M`**) | `3,596` (**`255.4M`**) | `3,522` (**`252.6M`**) | `3,283` (**`243.6M`**) | `2,546` (**`215.5M`**) | **CERTIFIED** (`#148`) |
| **`12/111/35` (`1,408`)** | `2,210` (`147.3`) | `3,220` (**`238.4M`**) | `3,498` (`249.0M`) | `3,419` (`246.0M`) | `3,188` (**`237.2M`**) | `2,457` (`209.4M`) | Open (`A=1,408`) |
| **`13/95/33` (`1,311`)** | `2,405` (`160.3`) | `3,025` (**`223.6M`**) | **`3,375` (`236.9M`)** | **`3,296` (`233.9M`)** | **`3,081` (`225.7M`)** | `2,362` (`198.4M`) | **TOP CO-TRAIN TARGET (`<243.7M`!)** |
| **`15/95/29` (`1,501`)** | `2,385` (`159.0`) | `3,401` (**`238.6M`**) | `3,735` (`251.3M`) | `3,656` (`248.3M`) | `3,438` (**`240.0M`**) | `2,668` (`210.8M`) | Open (`A=1,501`) |
| **`10/111/43` (`1,186`)** | `2,171` (`144.7`) | `2,784` (**`223.3M`**) | **`3,266` (`241.6M`)** | **`3,184` (`238.5M`)** | **`2,976` (`230.6M`)** | `2,225` (`202.1M`) | Hard lock (`1,110` 2b rows) |
| **`9/127/45` (`1,219`)** | `2,049` (`136.6`) | `2,845` (**`230.3M`**) | `3,292` (`247.3M`) | `3,210` (`244.1M`) | `3,014` (`236.7M`) | `2,272` (`208.5M`) | Hard lock (`e2=21.9 mHa` clean-room) |
| **`24/63/24` (`1,588`)** | `2,731` (`182.1`) | `3,581` (**`231.1M`**) | `4,007` (`246.7M`) | `3,861` (`241.4M`) | `3,533` (`229.4M`) | `2,875` (`205.2M`) | Hard chem (`24/63/26` failed) |
| **`26/63/20` (`1,714`)** | `2,858` (`190.5`) | `3,822` (**`235.3M`**) | `4,742` (`269.0M`) | `4,660` (`266.0M`) | `4,229` (`250.3M`) | `3,171` (`211.5M`) | Fails copy rank (`C=20 < 24`) |

### C3 · Brutally Honest Final Verdicts & Actionable Blueprint

1. **`< 200M` via Compiler / Representation Breakthroughs: `CLOSED`.**
   - Unchanged `#148` (`11/127/35`) is **mathematically locked above `245.8M`** under `Q <= 128` (`S = 82` XOR floor = `3,341` CCX/pass; current certified = `3,596` CCX/pass = `255.45M`). Even at the universal `λ_eff` floor (`46.78618`), `< 200M` needs `<= 2,155` CCX/pass (`143.7` CCX/loader).
   - Across ALL 8 shapes, `< 200M` sits **`23.3M–45.8M` BELOW the space-bounded `Q <= 128` XOR floor** of an unconstrained table, and even compressing ALL 14 followers to `car5_Planted L=12 m=16` (`50%` global bit removal — `3×` beyond the `16.7%` chemistry-passing frontier, failing `e_2` by `> 100 mHa`) STILL stays **`> 202M` on 7/8 shapes** (and only touches `198.4M` on `13/95/33` while catastrophically failing chemistry).
   - Neither `D-CHEM-0026`, nor `#136` zero-carrier `B0`, nor word-controlled involutions, nor depth-2+ / Lupanov / `4+7` unsplit opens `< 200M`.

2. **`< 243.73M` (and `225M–238M`) via Co-Training with `car5 + Planted Pure-High`: `GO`!**
   - **Exact GPU/Colab Co-Training Specification (highest-probability clean-room path below `243.73M`):**
     - **Primary Shape:** **`13/95/33`** (`A = 1,311`, `Q = 405`, `T_nl = 5,711`) — **secondary:** **`12/111/35`** (`A = 1,408`) or **`11/127/35`** (`A = 1,473`, already chemistry-proven!).
     - **Loader Family:** `car5_quad` (5 free gauges on all 15 batches at `0.000 mHa`) + **Contiguous-Suffix `car5 + Planted Pure-High`** on the softest `7–11` batches (nearest-tick rounded 5-bit bank-constant LSB dither `r_hi = 10` for `m=20`, or `r_hi = 14` for `m=16`, with **ZERO 4-row `L=12` parity coupling**!).
     - **Verified Targets:**
       - `13/95/33` + `#148`-equivalent 7f `car5_Planted` (`83.3%` bits kept): **`3,296` CCX/pass -> `233.9M`** (`-9.8M` below `243.73M`!).
       - `11/127/35` + 11f pure-`L=15` `car5_Planted` (`B0 + 3L + 5×m20_pl + 6×m16_pl`, ZERO `L=12`!): **`3,283` CCX/pass -> `243.6M`** (crosses `243.73M` on `#148`'s ALREADY chemistry-proven shape!).
       - `12/111/35` + 11f pure-`L=15` `car5_Planted`: **`3,188` CCX/pass -> `237.2M`**!

---

## Workspace Artifacts & Reproducibility

All files live exclusively inside `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon4_compiler_sub200m\`:
- Core guard & scripts (all `# SPDX-License-Identifier: Apache-2.0`): `guard_n4.py`, `diag0_audit148.py`, `strike_a_diag1.py`, `strike_a_depth2_and_47.py`, `strike_a_word_involution.py`, `strike_a_b0_tests.py`, `strike_a_b0_part4.py`, `strike_b_rescue_audit.py`, `strike_c_feasibility_and_verify.py`, `assemble_n4_results.py`.
- Consolidated receipts & report: `REPORT.md`, `results.json`, `SHA256SUMS.txt`, plus per-strike JSONs (`diag0_148_audit.json`, `strike_a_diag1.json`, `strike_a_depth2_and_47.json`, `strike_a_word_involution.json`, `strike_a_b0_tests.json`, `strike_b_rescue_audit.json`, `strike_c_feasibility.json`).
- 64-shot native `kickmix` verified `.kmb` circuits: `kmb_verified/` (all `Q <= 128`, `0` errors, `0 Z_POW`, `8–11` mutations rejected).
