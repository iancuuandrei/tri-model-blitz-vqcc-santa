<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 1 · Raport Specialist 6 (`neon_code_audit`, Pista E2)

**Rezumat Executiv (`VERIFIED` via `python -I -B ..\guard.py check.py`, `peak_RSS = 260.29 MB < 880 MB`, `ZERO GPU / WSL / KMB / guarded.npz`):**

| Sub-pistă E2 | Verdict | Rezultat Exact (`CERTIFIED / VERIFIED / PROJECTED`) | Impact Scor (`11/127/37`, `Q=405`) |
|---|---|---|---|
| **Partea 1a:** `#84` `5+5+5` `odd_m20` join-singles + re-opt lideri `3+8` pe `#83` (`3,870` CCX) | **GO IMEDIAT** (predare `#89` / certificare) | **`VERIFIED`:** **`3,870 → 3,838` CCX/pass (`-32` CCX, `0.000 mHa` exact!)** — toți `6` followeri `m=20` la **`228` CCX (`W=137`)** (`-4` CCX vs `232`, `-1` CCX sub `#84` std `229`) + `-8` CCX lideri (`252/252` mutații respinse) | `269.47M →` **`268.25M`** (`-1.216M`; **`-6.029M`** sub `#86` `CERTIFIED` `274.28M`) |
| **Partea 1b:** `#88` `λ_eff` scaling (`Variant A` 0-word-edit vs `Variant C`) | **GO OPȚIONAL (`Var A`) / NEXT-COUNCIL (`Var C`)** | **`VERIFIED` (`Var A`, 0 cuvinte modificate):** `λ_eff: 46.924985 → 46.923428` (`e₁=19.995, e₂=19.756 mHa`, PASS); `copy_spin = 0`; podea duală `46.8879`; **`PROJECTED` (`Var C` ceiling):** `46.868162` | `-8.9k` (`268.24M`, `VERIFIED`) / `-325k` (`267.93M`, `PROJECTED`) |
| **Partea 1c:** Reordonare comutativă `15!` & permutare post-lock `127!` | **NO-GO post-lock** | **`VERIFIED`:** `DAG_delta = 0` CCX pe `#83` (`2,732` ordini), `#86` (`90`), `#78` (`99,859`); `127!` aleator distruge lock-ul (`m16: 20 → 30`), swap intern de bănci păstrează `m16=20` (`0` CCX) | `0` CCX (`127!` util exclusiv **pre-lock**, `D-CHEM-0007`) |
| **Partea 2:** Entropie condițională `H(B_k \| B_{k-1}, a)` & predictibilitate neliniară | **NO-GO pasiv** | **`VERIFIED`:** `H_word = 5.861/6` biți; **0/7** predictori CV (Ridge, Poly2, kNN, GF(2) deg-2, adresă) bat marginalul `29.976/30` biți pe `#83` (`30.120–30.762`); MI max bit-cu-bit `<= 0.011` b; `gray_xor` e iluzie de gauge (`m16_35 = 25.71` identic cu `xor_B`) | `0` CCX pasiv → `<243M → <200M` cere **co-antrenare activă** (`V8-OMEGA`) |
| **Partea 3:** Audit legal `circuits.py:465` (`CCX_IF`/`CCZ_IF`/`CSWAP_IF`, `0.5` mean T) | **NEXT-COUNCIL / GO CHIRURGICAL** | **`VERIFIED`:** Legal 100% în `circuits.py:565` & `verify.py:553` (doar pe faza `HMR`, NU pe data-path datorită `circuits.py:521-524`); gadgeturi exacte `0.5` / `1-2^{-K}` / `1.0` mean T; pe `k=0` (`H=185, base9`) `n_anc=6` + `1 CCZ_IF` economisește **`+2.5` T/pass** (zero-anchor cubic e **imposibil**, `86+78=164<185`) | `~-95k` pts pe `k=0` (`~284 → 281.5` CCX); nu e silver bullet `<243M` |

---

## 0. Proveniență, Contract & Standard de Dovezi

- **Script reproductibil:** [`check.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_01/neon_code_audit/check.py) (executat curat `exit 0` via `python -I -B ..\guard.py check.py`, `GUARD peak_RSS_bytes = 272,936,960` = `260.29 MB`, `elapsed = 564.86 s`, zero `.kmb` scrise pe disc).
- **Rețetă completă & SHA-256 intrări:** [`receipt.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_01/neon_code_audit/receipt.json):
  - `#83` (`submission_11_127_37_best_v7.npz`): `cda47332e2645fd52aa3535556e71c6dc4cf5860c6a12d0f02ff1014d31e51d2`
  - `#86` (`release/submission.npz`, `CERTIFIED` 3/3 WSL): `36ddeeec7dda80f60b7fd5e8c5d31f029119dd41a7b4752db66f3e812d4226c0`
  - `#78_base` (`submission_base_11_127_37.npz`): `76daf6507a6d953ced6a815f27abe80f4d770f1cb54d7d8b7fcf171c32190ebe`
  - Cache oficial (`femoco_ref_cache.npz`): `4b135e567af661a22a2bf1b9e64d0a76f13aa5523181611eddad87a59b99dc70`
- **Etichete:** **`CERTIFIED`** = exclusiv `#86` (`274,279,553.9219718`, 3/3 salturi WSL oficiale); **`VERIFIED`** = replay simbolic bidirecțional exhaustiv (`2,946` stări direcționate/loader + `21/21` mutații), matematică exactă pe `femoco_ref_cache.npz` (agreat `< 1e-12` cu `evaluate_dfthc_angle_words`), `SpinFreeData_V1` nemodificat, și simulator exact de ramuri Kickmix v2; **`PROJECTED`** = extrapolare condiționată de o re-optimizare 1-body sau o certificare oficială WSL viitoare.

---

## 1. Partea 1 — Accelerare Lossless Exactă (`0.000 mHa`) pe `#83` (`3,870 → 3,838` CCX)

### 1.1 Tranziția de Fază Algebrică la `m <= 20` (`9m < 182`) — `228` CCX/follower (`W = 137`)
În descompunerea `#84` `5+5+5` (`G555 = {[1,2,3,7,11], [4,8,12,13,14], [5,6,9,10,15]}`, `H-1 = 91`, `L = 5`), spațiul nul al matricei aplatizate `M` (`91 × 5m`) are dimensiunea `d = 5m - 91`. Pentru ca un plan `(a, b) ⊂ F₂⁵` să aibă ambele direcții `a ⊗ s` și `b ⊗ s` **strict în interiorul lui `row(M)`**, vectorul `s ∈ F₂^m` satisface `2d` ecuații omogene:
$$2d < m \iff 2(5m - 91) < m \iff 9m < 182 \iff m \le 20.$$
- La `m = 23` (`#84`, `d = 24`): `2d = 48 > 23` ⇒ `inside = 0` (zero plane interne în `bounds.json` al `#84`, forțând beam search și `W >= 144` / `153` obținut).
- La **`m = 20` (`#83`, `d = 9`)**: `m - 2d = +2 > 0`, deci **fiecare dintre cele `155` plane din `F₂⁵` are dimensiune nulă `>= 2` (`>= 3` vectori interni `s`, deci `>= 465` perechi interne exacte!)**.
- Rezultat constructiv (`odd_m20` + `compatible_m20` în `check.py`): pentru Blocurile 0 și 1 colectăm exact `45` perechi independente + `1` singleton (`dt = d = 9`) în `< 10 ms` fără beam search, fuzionăm cei doi singletoni într-un singur `CCX` partajat pe firele publice `a₂, a₃` (`45 + 45 + 1 = 91` scrieri), iar Blocul 2 (`dt = 8`, `46` scrieri, `delayed monomial`) costă `1` singur `high CCX` adițional (`hi = 79 + 0 + 1 = 80`).
- Total scrieri: **`W = 137 = ⌈3 × 91 / 2⌉`** — atinge **exact podeaua algebrică de rang** a modelului `5+5+5`! Cost total: **`11 (low) + 80 (high) + 137 (writes) = 228 CCX`** (`Q = 128`, `HMR = 91` vs `95` la `#83`), cu **`-4` CCX/follower** sub `4+7_asym` al `#83` (`232` CCX) și **`-1` CCX/follower** chiar sub `5+5+5` standard al `#84` (`229` CCX, `W = 138`, verificat pe `k = 4`)!
- Control `4+7_asym` pe `k = 4` (`dt1_list=[16,14], dt2_list=[14,12]`): a recăzut la `dt1=14, dt2=12` (`W1=73, W2=64, W=137, hi=84, ccx=232`), confirmând că avantajul `-4` CCX al `5+5+5 join-singles` vine structural din reducerea bazei high (`hi: 84 → 80`, capacitate `92/91/90` față de `91/88`).

### 1.2 Tabel Exact Per-Loader & Scoruri (`#83` `submission_11_127_37_best_v7.npz`)

| Loader `k` | Tip / `m16` | `#83` Emis (`CCX`) | Nou `check.py` (`CCX`) | `Δ CCX` | Structură Nouă (`lo/hi/W`, `dt`, `nq`, `mut`) |
|---:|---|---:|---:|---:|---|
| `0` | Lider `3+8` (`30`) | `284` | `284` | `0` | neschimbat (`keep_anc=9`; v. Partea 3 pt `CCZ_IF`) |
| `1, 9` | Lideri `3+8` (`30`) | `273, 273` | `273, 273` | `0` | deja la minimul `dt=18, hi=173, W=96` |
| `2` | Lider `3+8` (`30`) | `276` (`dt=16`) | **`274`** | **`-2`** | `4/174/96`, `dt=18`, `nq=128`, `21/21` (`VERIFIED`) |
| `3, 13` | Lideri `3+8` (`30`) | `275, 275` | **`273, 273`** | **`-4`** | `4/173/96`, `dt=18`, `nq=128`, `42/42` (`VERIFIED`) |
| `5, 7` | Lideri `3+8` (`30`) | `274, 274` | **`273, 273`** | **`-2`** | `4/173/96`, `dt=18`, `nq=128`, `42/42` (`VERIFIED`) |
| `11` | Lider `3+8` (`30`) | `274` | `274` | `0` | `4/174/96`, `dt=18`, `nq=128`, `21/21` (`VERIFIED`) |
| `4,6,8,10,12,14` | `6×` Followeri (`20`) | `6 × 232 = 1,392` | **`6 × 228 = 1,368`** | **`-24`** | `5+5+5 join-singles`: `11/80/137`, `hmr=91`, `nq=128`, `126/126` (`VERIFIED`) |
| **TOTAL PASS** | **`15` loadere** | **`3,870`** | **`3,838`** | **`-32`** | **`0.000 mHa` exact, `252/252` mutații respinse** |

| Configurație (`11/127/37`, `Q=405, T_nl=6,439`) | `CCX/pass` | `T_total` | `λ_eff` | `e₁ / e₂ (mHa)` | Scor | Etichetă |
|---|---:|---:|---:|---:|---:|---|
| `#86` campion oficial (`f10`, `10×m=24`) | `3,996` | `14,431` | `46.929074` | `19.724 / 19.946` | `274,279,553.92` | **`CERTIFIED`** (3/3 WSL) |
| `#83` baseline (`6×m=20` cu `4+7_asym`) | `3,870` | `14,179` | `46.924985` | `19.575 / 19.755` | `269,466,489.60` | **`VERIFIED`** (simbolic) |
| `#83` + `5+5+5 join-singles` (doar followeri) | **`3,846`** | `14,131` | `46.924985` | `19.575 / 19.755` | **`268,554,267.90`** | **`VERIFIED`** (`0.000 mHa`) |
| `#83` + `5+5+5 join-singles` + re-opt lideri | **`3,838`** | `14,115` | `46.924985` | `19.575 / 19.755` | **`268,250,194.00`** | **`VERIFIED`** (`0.000 mHa`) |
| `#83` (`3,838`) + `Variant A` (`0` cuvinte editate) | `3,838` | `14,115` | `46.923428` | `19.995 / 19.756` | **`268,241,293.24`** | **`VERIFIED`** (`cache` oficial) |
| `#83` (`3,838`) + `Variant C` (plafon 1-body relock) | `3,838` | `14,115` | `46.868162` | `183.3* / 19.995` | `267,925,365.71` | **`PROJECTED`** (necesită relock 1-body) |

*\*Observații Partea 1:* (1) Toate cele `6` tranziții `m=20` ale `#83` au `pure_high_exact = 0` (`r = 0` controale plantate) — integrarea contractului `D-CHEM-0005` (`r = 10` la `m = 20`) împreună cu `odd_m20` (`W = 137`) scade followerul `m=20` la **`218` CCX** (`PROJECTED`, `-1` CCX sub `219` al `#84`). (2) `DAG DP` exact peste toate cele `2,732` ordini comutative ale `#83` (`90` pe `#86`, `99,859` pe `#78`) dă **`DAG_delta = 0` CCX**. (3) Din `92` bănci `M=16`, `81` sunt strict interne în `ρ` (`11` traversează granițele); permutarea `127!` post-lock distruge lock-ul (`k=4 m16: 20 → 30`), iar permutarea de bănci interne lasă rangul `H = 91` invariant (`0` CCX). (4) `copy_spin` (`350` pași) nu mișcă `λ_eff` (`0.000000` delta), iar podelele duale (`gram = 46.887854`, `weight = 46.888847`) închid orice drop `> 0.037` la Gram fix.

---

## 2. Partea 2 — Entropie Condițională `H(B_k | B_{k-1}, a)` & Predictibilitate Neliniară (**NO-GO Pasiv**)

Am măsurat entropia marginală, informația mutuală (corectată Miller-Madow vs null permutat `N=1,473`), `6` transformări de diferență și `8` predictori 5-fold CV pe `#78_base`, `#86_f10` și `#83_v7_3870` (`30` biți post-sign per batch, medie pe `k = 1..14`):

| Tabelă | `H_word` (6b) | `MI` Null (`p95`) | `MI` Arbore P→C | `MI` Adj. Bandă | Max Bit-MI | CV Marginal | CV Lin-Bits | CV Poly-2 | CV kNN-Ang | CV GF(2)-d2 | CV Addr+B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `#78_base` | `5.799` | `1.059 (1.157)` | `1.374` | `1.167` | `0.0219` | **`29.893`** | `29.964` | `30.005` | `30.049` | `29.987` | `29.988` |
| `#86_f10` | `5.860` | `1.087 (1.183)` | `1.235` | `1.163` | `0.0131` | **`29.971`** | `30.358` | `30.799` | `30.691` | `30.113` | `30.599` |
| `#83_v7_3870` | `5.861` | `1.092 (1.186)` | `1.245` | `1.166` | `0.0110` | **`29.976`** | `30.319` | `30.762` | `30.660` | `30.120` | `30.542` |

**Auditul celor 6 transformări pe `#83_v7_3870` (`VERIFIED`, medie pe `k = 1..14`):**

| Transformare | `H_35` (biți) | `H_30` (biți) | `m16` pe `30` biți (min) | `m16` pe `35` biți | `LZMA` (biți/rând) | Diagnostic Algebric |
|---|---:|---:|---:|---:|---:|---|
| `raw_B_k` | `34.938` | `29.943` | `30.00` (`30`) | `30.00` | `35.510` | Fără diferențiere, `m=30` peste tot |
| `xor_B` (`x ⊕ y`) | `34.969` | `29.974` | `25.71` (`20`) | **`25.71`** | **`31.129`** | Păstrează toți `5` invarianții de semn + `6×m=20` |
| `gray_xor` | `29.919` | `24.925` | `22.86`* (`20`) | **`25.71`** | **`31.129`** | **Iluzie de gauge!** `g[5]=x[6]⊕x[5]` mută doar cei `5` biți de semn în `0..5` |
| `sm_xor` | `31.281` | `26.286` | `30.00` (`30`) | `35.00` | `32.374` | Distruge și gauge-ul (`+5`) și lock-urile `m=20` |
| `mod_sum_inv` (`x+y mod 128`) | `34.960` | `29.971` | `30.00` (`30`) | `35.00` | `34.363` | Distruge ambele; confirmă negativul `D-CHEM-0014` |
| `mod_diff_noninv` (`y-x mod 128`) | `34.954` | `29.969` | `30.00` (`30`) | `35.00` | `34.366` | Idem; carry-urile distrug rangul `GF(2)` |

**Concluzie Partea 2:** Cuvintele post-sign ale tabelelor FeMoCo convergente au entropie aproape maximală (`29.976/30` biți/batch) și **zero redundanță pasivă exploatabilă** între `B_{k-1}` și `B_k` (toți cei `7` predictori CV au BCE strict mai mare decât marginalul, iar pe `#83` chiar și cel mai bun cuplaj `k=1` economisește doar `0.40` biți). Nicio involuție `753092` neliniară pasivă nu poate comprima tabelele înghețate; drumul spre `< 243M → < 200M` necesită **co-antrenare activă** a codului de tranziție (`L=12/7/6`, `D-CHEM-0008/0015`, `P x_k = H(h)` `D-CHEM-0005`, bit-plane LSB, sau forme mai mici `9/127/48` / `10/127/43` cu `D-CHEM-0013`).

---

## 3. Partea 3 — Audit Legal & Cantitativ `circuits.py:465` (`CCX_IF` / `CCZ_IF` / `CSWAP_IF`)

### 3.1 Contractul Oficial (`circuits.py` & `verify.py`)
1. **Legalitate deplină a costului mediu per shot (`VERIFIED` pe codul oficial):** [`circuits.py:446-450, 565`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py#L446-L565) calculează `toffoli = sim.operation_statistics().num_toffoli_like / (num_vectors * repeats)` (`SHOTS_PER_ADDRESS = 64` la linia `399` ⇒ `94,272` shot-uri/pass, `188,544` fwd+rev), iar [`verify.py:394, 486, 553`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py#L553) propagă direct `float(resources["toffoli"])` în scor. [`circuits.py:25-26, 415-427`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py#L415-L427) interzice exclusiv `Z_POW`/`Z_POW_IF`; `CCZ`, `CCZ ... if b<j>`, `PUSH_CONDITION` sunt 100% legale. Varianța statistică peste `188,544` shot-uri pentru `N_c` porți `CCZ_IF` independente (`p = 0.5`) este `σ = 0.00115√N_c` T/pass (`±44` pct la `N_c = 1` — practic deterministă între salturi!).
2. **Barieră structurală dură (`circuits.py:521-524`):** Toate shot-urile aceleiași adrese `a` trebuie să încarce cuvinte **identice**; așadar `CCX_IF`/`CSWAP_IF` condiționate de `HMR` **NU pot comprima data-path-ul determinist**. Economiile legale provin **exclusiv** din reparația fazei kickback (`HMR`, unde `P(b = 1) = 1/2` exact).
3. **Gol de encoder:** [`kmb77.py:18`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra84_compiler_gap_cracker/kmb77.py#L18) suportă doar `{X, CX, CCX, HMR, Z, CZ, NEG}`; folosirea `CCZ_IF`/`PUSH_CONDITION` necesită `kickmix.Circuit` (`.kmx` / `to_file(..., "kmb")`) sau extinderea opcodurilor `.kmb`.

### 3.2 Gadgeturi Verificate Exhaustiv & Auditul Terminal `k = 0` (`H = 185, base9`)
- **Gadget 1 (`CCZ_IF` grad 3):** `64/64` ramuri `0` erori, **`2.5` mean T** (`0.5` T uncompute vs `1.0`; control negativ fără `CCZ_IF`: `4/64` erori de fază).
- **Gadget 2 (Batch `K` ancile cu factor comun `u = q₀q₁`):** `32 / 128 / 512 / 2,048` ramuri `0` erori ⇒ uncompute exact **`1 - 2^{-K}` = `0.5 / 0.75 / 0.875 / 0.9375` mean T** (`0.234` T/ancilă la `K = 4`).
- **Gadget 3 (`PUSH_CONDITION` grad 4):** `256/256` ramuri `0` erori ⇒ uncompute exact **`1.0` mean T** vs `2.0` determinist.
- **Audit concret `k = 0` (`H = 185, base9 = {1, a₃..a₁₀}`, `78` fire pending):**
  - Dimensiuni exacte: `dim_lin = 9`, `dim_quad = 36` (`36+78 = 114 < 185`), **`dim_cubic = 86` (`86+78 = 164 < 185` ⇒ zero-anchor cubic peel este IMPOSIBIL!)**, `dim_quartic = 141` (`141+78 = 219 > 185`).
  - Trade-off exact pe perechi partajate `CCZ_IF` (`0.5` T/pereche) în funcție de `n_anc` ancore reținute (`#83` folosește `keep_anc = 9`, `hi = 184, ccx = 284`):

| `n_anc` | `q + rem` (țintă `>185`) | `c + rem` | `CCZ_IF` perechi | Quartic | Mean T uncompute | Economie netă vs `9` ancore |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `114` | `164` | `44` | `1` | `23.00` | `-14.00` (pierdere) |
| `2` | `131` | `243` | `27` | `0` | `13.50` | `-6.50` (pierdere) |
| `4` | `152` | `259` | `7` | `0` | `3.50` | `+1.50` |
| **`6`** | **`177`** | **`257`** | **`1`** | **`0`** | **`0.50`** | **`+2.50` T/pass (OPTIM!)** |
| `7` | `191` | `256` | `0` | `0` | `0.00` | `+2.00` T/pass (fără `CCZ_IF`!) |
| `9` | `222` | `254` | `0` | `0` | `0.00` | `0.00` (baseline `#83`) |

**Concluzie Partea 3:** `k = 1..14` au deja `n_term = 0` pe `#83`, deci `CCZ_IF` NU schimbă ordinul de mărime (`< 243M`). Totuși, la `k = 0` reduce taxa de ancore cu **`-2.5` T/pass** (`284 → ~281.5` CCX, **`n_anc = 6` + `1 CCZ_IF`**) — iar chiar fără `CCZ_IF`, `n_anc = 7` merită testat imediat pe `k = 0` (`-2` CCX gratuit!).

---

## 4. Recomandări Acționabile (`#89` & Consiliul 2 / `V8-OMEGA`)

1. **Predare imediată către `#89` (sau următoarea certificare WSL pe `#83`):** înlocuiți cei `6` followeri `4+7_asym` (`232` CCX) cu `5+5+5 odd_m20 join-singles` (`228` CCX, `W = 137`) + re-sched lideri `k = 2,3,5,7,13` (`-8` CCX) → **`3,838` CCX/pass = `268.25M`** (`0.000 mHa`, zero risc chimic, `+1.22M` câștig curat; opțional test `keep_anc = 7..8` pe `k = 0` și `sched_seed` extins pe `k = 2, 11` pt încă `-2..-4` CCX).
2. **Pentru `V8-OMEGA` (GPU, ținta `< 243M → < 200M`):**
   - **NU** alocați buget pentru compresie pasivă cross-batch (`Partea 2` dovedește podeaua `29.976/30` biți) și **NU** folosiți `15!`/`127!` post-lock (`Partea 1c` dovedește `0` CCX).
   - Ori de câte ori `V8-OMEGA` antrenează followeri cu `m <= 20` (`L = 15`), folosiți direct `odd_m20` + `join-singles` (`W = 137`, `228` CCX fără controale plantate, **`218` CCX** cu `r = 10` controale `P x_k = H(h)` din `D-CHEM-0005`, `< 10 ms` compilare!).
   - Prioritizați în Consiliul 2 combinația ortogonală: `D-CHEM-0013` (leaf-aligned tree `-52%` local quant error → deblocare `10/127/43` / `9/127/48`) + `D-CHEM-0008`/`D-CHEM-0015` (`148–149` CCX `L=6/L=7` și `178` CCX `L=12` co-antrenate cu `SHL320`) + `D-CHEM-0010`/`D-CHEM-0011` (`λ_eff` scaling + 1-body relock aplicat abia la final!).
   - Păstrați `CCZ_IF` (`Partea 3`) ca polish chirurgical final pe `k = 0` (`-2.5` T/pass) sau în compilatoarele viitoare cu presiune ridicată de scratch (`n_term > 0`).
