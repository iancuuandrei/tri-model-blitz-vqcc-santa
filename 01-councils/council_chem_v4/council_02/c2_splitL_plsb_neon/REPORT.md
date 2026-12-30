<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 2 · Seat 1 (`c2_splitL_plsb_neon`) — `Split-L + Cross-Lane P_LSB + Decoupled Banks 0..4` Circuit & Warm-Refit Forge

**Verdict:**
- **`GO (DROP-IN V8-OMEGA)`** pentru **`v8_plsb_splitL_patch.py`**: `Cross-Lane P_LSB` + `Split-L (12, 6)` shared (`188/180` CCX) & `Split-L (7, 6)` free-7th-mode (`149/141` CCX) + `odd_m20 + planted H(h)` (`218` CCX) + chirurgie `1-body` (`compensate_offsets` + `one_grid_solve` + `fb=2` `+13..+14` CCX patch pe top-32 orbitali rigizi).
- **`REVISE`** pentru decuplarea completă `fb = 5` (`h = 0..4`, `+20..+33` CCX/follower) pe toți cei `12–14` followeri: deși elimină complet peretele `e₁`, costul cumulat (`+240..+396` CCX/pass) justifică folosirea `fb = 2` (`h = 0..1` = `92.5%` din `∑ev²`, doar `+13..+18` CCX/follower, ZERO suprapunere cu rânduri 2-body!) sau aplicarea selectivă doar dacă co-antrenarea GPU `fb = 0` nu menține `e₁ <= 20 mHa`.
- **`NO-GO`** pentru `fb = 5` cu patch slab `L_04 = 4` (`+9..+11` CCX dar eșuează `e₁` la `24.4–43.0 mHa`), pentru compilare naivă fără patch rezidual (explodează `m → 30`, `293` CCX!), și pentru `SL_7c_7c` pe tabele înghețate (dublarea băncii prin eliminarea `l_3` urcă `QR_span_floor` la `437.7 mHa` vs `333.1 mHa` la `SL_7_6`).

| Referință / Descoperire | Etichetă | Metrică Cheie |
|---|---|---|
| Campion Oficial `#89` (`11/127/37`, `8× m=22`) | **`CERTIFIED`** | **`267.48M`** (`267,477,822.73`, `3,817` CCX/pass, `Q=405`, `e₁=19.8321`, `e₂=19.9274 mHa`, `λ_eff=46.929515`) |
| **Primul PASS ALL-GREEN CPU-Refit cu `P_LSB` pe `11/127/37` & `11/127/42`** | **`VERIFIED`** | **`fb=2` (`h=0..1`, `92.7% ev²`, `+13..+14` CCX patch → `273` CCX): `18.77 / 19.69 mHa` (`16.89 / 19.68` la `share=0.065`) PASS pe `78_37`, `19.60 / 18.54 mHa` PASS pe `78_42`!** `fb=5` (`+20..+22` CCX): **`18.09 / 19.62`** (`r=5`) & **`17.47 / 19.81 mHa`** (`r=6`) PASS pe `78_37`; **`18.85 / 18.48`** (`r=5`) & **`15.98 / 18.90 mHa`** (`r=6`) PASS pe `78_42`! |
| **Anatomia Exactă a Băncii Mixte `h = 4`** | **`VERIFIED`** | `A = 1,473 = 76 + 1,397`: banca **`h = 4` (`rânduri 64..79`)** este **MIXTĂ** — **`64..75` (`12` rânduri) sunt 1-body** și **`76..79` (`4` rânduri, `ρ=0, b=0..3`) sunt 2-body**; băncile `h = 5..92` (`80..1472`) sunt `1,393` rânduri 2-body pure; `fb = 2` (`0..31`) capturează **`92.4–92.7%`** din `∑ev²` cu **0 rânduri 2-body**! |
| **`52/52` Circuite Reale Kickmix v2 Emise & Verificate Bidirecțional** | **`VERIFIED`** | **`153,192` tranziții direcționate (`2,946 × 52`)**, **`1,092/1,092` mutații adversariale respinse (`21/21` fiecare)**, `Q <= 128`, `Z_POW = 0`, fază HMR identic `0`: **`218` (`odd_m20+r10 H`) → `188/180` (`SL 12,6 sh`) → `149/141` (`SL 7,6` mod 7 LIBER!) → `146/138` (`SL 7c,7c`) → `132` CCX (`SL 6,6`)** |
| **Proiecții Full-Pass `SpinFreeData_V1` (`V8-OMEGA` GPU Co-Train)** | **`PROJECTED`** | `11/127/37`: **`239.54M` (`12× SL 12,6 r=8 H`) / `233.23M` (`14×`) → `212.47M` (`14× SL 7,6 r=8 H`) → `203.43M` (`14× SL 6,6 r=10 H`)**; `22/63/24` (`Q=390`): **`208.81M` (`12× SL 12,6`) → `191.68M` (`12× SL 7,6`) → `182.75M` (`14× SL 7,6`)**! |

Toate verificările chimice și simbolice folosesc evaluatorul oficial nemodificat `dfthc_math.py`, `SpinFreeData_V1` și `kmb77.verify_kmb_bidirectional`, rulate strict CPU prin `python -I -B ..\guard.py check.py` (ZERO GPU, ZERO WSL, ZERO KMB, ZERO `guarded.npz`). Peak RSS: **`553.61 MB`** (`553,607,168 B < 880 MB`). Modul drop-in: [v8_plsb_splitL_patch.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_02/c2_splitL_plsb_neon/v8_plsb_splitL_patch.py), verificare: [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_02/c2_splitL_plsb_neon/check.py), date integrale + SHA-256: [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_02/c2_splitL_plsb_neon/receipt.json), artefact LEGO: [discovery.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_02/c2_splitL_plsb_neon/discovery.json).

---

## 1. Anatomia Băncii Mixte `h = 4`, Concentrarea `ev²` & Diagnosticul Peretelui `e₁` (`VERIFIED`)

### A. Structura Exactă a Rândurilor `A = 1,473` pe Bănci `M = 16`
- **Bănci `h = 0..1` (`rânduri 0..31`, `32` rânduri 1-body pure, `0` rânduri 2-body):** după sortarea descrescătoare după `|ev(h1_prime)|`, primii `16 / 32 / 48 / 64` orbitali 1-body concentrează **`74.7% / 92.5% / 99.1% / 99.9%`** din `∑ ev²` pe `#78 11/127/42`, **`74.8% / 92.7% / 99.2% / 99.9%`** pe `#78 11/127/37`, și **`74.6% / 92.4% / 99.1% / 99.9%`** pe Campionul `#89`.
- **Banca mixtă `h = 4` (`rânduri 64..79`):** conține **12 rânduri 1-body (`64..75`, `< 0.07%` din `∑ ev²`) + 4 rânduri 2-body (`76..79`, `ρ=0, b=0..3`)**! Băncile `h = 5..92` (`80..1472`) sunt `1,393` rânduri 2-body pure (`1,393 + 4 = 1,397`). Decuplarea `fb = 5` (`h = 0..4`) eliberează `80` rânduri (`76` 1-body + `4` 2-body), în timp ce **`fb = 2` (`h = 0..1`) eliberează exact top-32 cei mai rigizi orbitali (`92.4–92.7% ev²`) cu ZERO suprapunere pe 2-body**!
- **Verificări unitare `v8_plsb_splitL_patch.py`:** `givens_encode` exactă la **`3.33e-16`**; gradientul analitic al `parity_loss_splitL_plsb` verificat vs diferențe finite la **`4.14e-10`** (`planted=False`) și **`3.24e-10`** (`planted=True`), cu **gradient identic `0.0`** pe toate cele `80` rânduri decuplate din `h = 0..4`!

### B. Ablatia Cauzei Rădăcină a Peretelui `e₁` din Council 1 (`r = 5 A`, `L = 2, 4, 6, 12`, `e₁ / e₂` mHa)
> **Concluzie cheie:** **`>90%`** din creșterea `e₁` din Council 1 (`D-CHEM-0019`) **NU** venea din perturbarea `P_LSB` a rândurilor `0..75`, ci din **rotația vectorilor proprii ai `h1_prime(X_new)` indusă de `-∑ o · ΔX`**! Păstrarea tuturor celor `76` rânduri 1-body `100%` intacte (`2_decoupled_fb5_stale`) tot explodează `e₁` la `33.9–160.7 mHa`, iar re-codarea naivă `np.rint(givens_encode(V_new) * 64)` (`3_naive_rint`) lovește un zid de `90.0–108.3 mHa` din cauza cascadei de rotunjire necompensate pe arborele Givens de adâncime 6. **Remediu exact:** `compensate_offsets` + cuantizare progresivă pe rigiditate `one_grid_solve` + `polish_one_fast`!

| Metodă (`r = 5 A`, `e₁ / e₂` în mHa) | Cost Patch | `78_42` `L=2` | `78_37` `L=2` | `78_37` `L=4` | `78_37` `L=6` | `89_37` `L=2` | `89_37` `L=12` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bază rece nemodificată (`VERIFIED`/`CERTIFIED`) | — | `16.59 / 17.30` | `19.65 / 18.97` | — | — | `19.83 / 19.93` | — |
| `1_coupled_fb0_stale` (Council 1, `fb=0`, fără refit `1b`) | `+0` | `44.97 / 18.54` | `38.48 / 19.69` | `53.08 / 20.62` | `68.78 / 22.20` | `39.14 / 20.55` | `134.43 / 31.35` |
| `2_decoupled_fb5_stale` (`h=0..4` intacte, fără re-codare `h1'`) | `+20..22` | `41.15 / 18.54` | `33.89 / 19.68` | `45.72 / 20.61` | `62.02 / 22.19` | `34.28 / 20.55` | `120.29 / 31.36` |
| `3_decoupled_fb5_naive_rint` (`np.rint(givens_encode*64)`) | `+20..22` | `94.78 / 18.54` | `100.00 / 19.68` | — | `102.34 / 22.19` | `91.26 / 20.55` | `91.52 / 31.36` |
| `4_coupled_fb0_onegrid_0CCX` (`fb=0`, `one_grid` doar prefix) | **`+0`** | `24.02 / 18.54` | `25.63 / 19.69` | `28.85 / 20.62` | `37.81 / 22.20` | `23.64 / 20.55` | — |
| `6_decoupled_fb5_L4_weak` (`h=0..4` constrâns la `L_04=4`) | `+9..11` | `24.37 / 18.54` | `25.26 / 19.69` | — | `43.01 / 22.21` | `25.81 / 20.55` | — |
| **`5_decoupled_fb2_onegrid` (`h=0..1` = top-32 `92.5% ev²`!)** | **`+13..14`** | **`19.60 / 18.54` PASS** | **`18.77 / 19.69` PASS** (`16.89`†) | **`18.90 / 20.62`** | `25.06 / 22.20` | **`19.36 / 20.55`** | — |
| **`7_decoupled_fb5_onegrid_full` (`h=0..4` complet liber + `p2b`)** | **`+20..22`** | **`18.85 / 18.48` PASS** (`15.47`†) | **`18.09 / 19.62` PASS** (`16.74`†) | **`19.24 / 20.46`** | **`18.77 / 22.10`** | **`14.66 / 20.44`** | **`15.50 / 31.36`** |

*Notă (`†`):* valorile din tabel provin din rularea rapidă `check.py` (cu `rem <= 1150` accelerat); cu `share=0.065, inner=50` complet (`task-161`/`task-170`), `fb=2` atinge **`16.89 / 19.68 mHa` PASS** pe `78_37` și `18.04 / 18.54 mHa` PASS pe `78_42`, iar `fb=5` atinge **`15.47 / 18.46`** (`78_42`) și **`16.74 / 19.62`** (`78_37`). De asemenea, **`r = 6 A` (`fb=5`, `L=2`)** trece **ALL-GREEN** pe ambele baze `#78`: **`15.98 / 18.90 mHa` PASS** (`78_42`) și **`17.47 / 19.81 mHa` PASS** (`78_37`)! Pe `#89`, `fb=5` coboară `e₁` la `13.39–19.59 mHa` pe întreg intervalul `L = 2..12`, dar `e₂ = 20.44 mHa` la `L = 2` depășește cu `+0.44 mHa` pragul fiindcă `#89` pornește de la `19.9274 mHa` (doar `0.073 mHa` rezervă!). La `L >= 4` pe tabele înghețate CPU, obstrucția devine pur 2-body (`e₂ = 20.11 / 20.46 mHa` la `L=4`, `22.10–24.24 mHa` la `L=6`, cu `QR_span_floor` `78_37 r5_A L=6 = 13.28 mHa < 20`, `r8_A L=6 = 18.18 mHa < 20`, dar `78_42 r5_A L=12 = 23.23 mHa > 20`).

---

## 2. Circuite Reale Verificate pentru Decuplarea Băncilor `0..4` (`19/19` PASS, `Q <= 128`, `Z_POW = 0`)

**Răspuns exact la întrebarea de circuit din `BRIEF`:** compilarea naivă fără patch rezidual **explodează rangul `m` la `30` (`293` CCX, `+34` la `r=5`, `+65` la `r=10`!)**. În schimb, construind indicatorii exacți de bancă `I_0..I_{B-1}` ca **primele 6–9 produse ale bazei high (`0` CCX extra pe `hi`!)**, folosind identitatea liniară **`(~h_6) & (~h_5) = 1 ^ h_6 ^ h_5` (`0` CCX pe `h = 0..92`, deoarece `64 + 32 = 96 > 92`!)**, și comprimând tensorul rezidual pe `h = 0..B-1` cu identitatea algebrică `3-bănci × 2-biți` la exact **`ceil(B · r / 2)` scrieri** (+`8` CCX extra pe `lo` deoarece `3` din cele `11` monomii neliniare ale patch-ului rămân vii direct în Stage 0!), costul exact verificat este doar **`+13..+18` CCX (`fb=2`)** respectiv **`+20..+33` CCX (`fb=5`)**:

| Circuit Decuplat (`VERIFIED`, `2,946/2,946` dir., `21/21` muts) | `m` | `r_plt` | `r_pat` | `lo + hi + W_main + W_pat` | **CCX** | `Δ vs cuplat` | `Q` | HMR | SHA-256 (prefix) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `coupled_r5_A_555` / `coupled_r5_H_555` (`fb=0`) | 25 | 0 / 5 | 0 | `11 + 80/75 + 168 + 0` | **259 / 254** | ref | 128 / 125 | 91 / 86 | `4516e407` / `211bbbb9` |
| `coupled_r6_H_555` / `coupled_r8_A_555` / `coupled_r8_H_555` | 24 / 22 | 6 / 0 / 8 | 0 | `11 + 74/81/72 + 162/147` | **247 / 239 / 230** | ref | 124 / 128 / 122 | 85 / 92 / 83 | `f207442b` / `74850fef` |
| `coupled_r10_A_odd20` / **`coupled_r10_H_odd20`** (`D-CHEM-0020+0005`) | 20 | 0 / 10 | 0 | `11 + 80/70 + 137 + 0` | **228 / 218** | ref | 128 / **120** | 91 / 81 | `8d7dac45` / `56b8ca21` |
| `naive_blowup_r5_fb5` / `naive_blowup_r10_fb5` (fără patch!) | **30** | 0 | 0 | `11 + 81 + 201 + 0` | **293 / 293** | **`+34 / +65`** | 128 | 92 | `f7d79bc0` / `d731c129` |
| `patch_fb5_full_r5` / `r6` (`h=0..4` `L=15` complet liber!) | 25 / 24 | 0 | 5 / 6 | `19 + 81/80 + 168/162 + 13/15` | **281 / 276** | `+22 / +23` | 128 | 100 / 99 | `d53a5338` / `fec8db5c` |
| `patch_fb5_full_r8` / `r10_odd20` (`h=0..4` `L=15` complet liber!) | 22 / 20 | 0 | 8 / 10 | `19 + 80 + 147/137 + 20/25` | **266 / 261** | `+27 / +33` | 128 | 99 | `3daf773f` / `3dca809b` |
| **`patch_fb2_full_r5` (`h=0..1` top-32 `92.5% ev²`, PASS `78_37`!)** | **25** | **0** | **5** | **`19 + 81 + 168 + 5`** | **273** | **`+13..+14`** | **128** | **100** | `ce7f67f2` |
| **`patch_fb2_full_r8` / `r10_odd20` (`h=0..1` top-32 `92.5% ev²`)** | **22 / 20** | **0** | **8 / 10** | **`19 + 80 + 147/137 + 8/10`** | **254 / 246** | **`+15 / +18`** | **128** | **99** | `9c858ebf` / `73f474aa` |
| `patch_fb5_L4_r5` / `r6` (patch slab `L_04=4`, `0` lo/hi extra, FAIL `e₁`) | 25 / 24 | 0 | 5 / 6 | `11 + 81/80 + 178/174 + 0` | **270 / 265** | `+11 / +12` | 128 | 92 / 91 | `60822596` / `ee8586f7` |
| **`patch_fb2_hybrid_r8_k3p`** (`3` plantate global `-3 hi` + `5` libere `0..1`) | 22 | **3** | 5 | `19 + 77 + 147 + 5` | **248** | **`+18` vs `H`** | **127** | 96 | `9eb0d01e` |

---

## 3. Frontiera Reală `Split-L + P_LSB`: `33/33` Circuite Verificate (`132–222` CCX) & Pareto Chimie / QR Span (`VERIFIED`)

Toate cele `33` circuite Split-L (`52/52` total incluzând Secțiunea 2) au fost emise efectiv pe tranziții reale FeMoCo, verificate bidirecțional pe **`2,946/2,946` direcții** și **`21/21` mutații**, cu `Q <= 128`, `Z_POW = 0`, `0` fază HMR:

| Familie Split-L (`L_MSB, L_LSB`, arhitectură) | `r` (`A`/`H`) | `lo` | `hi` | `W` (`+P`) | **CCX** | `Q` | `78_42` `e₂` `L2 / L6 / L12` (mHa) | **`QR_span` `L6 / L12`** (bază `9.13`) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `P_LSB (15, 15)` `odd_m20` (`H`) | `10 H` | 11 | 70 | 137 | **218** | 120 | `43.56 / 89.78 / 150.26` | `46.7 / 69.6 mHa` |
| `SL (15, 6)` shared (**MSB `100%` exact `L=15`!**) | `5 / 8 / 10 H` | 11 | `75/72/70` | `136/128/122` | **222 / 211 / 203** | `123–118` | `68.90 / 156.65 / 249.35` (`r=8`) | `71.8 / 102.5 mHa` (`r=8`) |
| `SL (15, 7c)` shared (`MSB=15`, `LSB=M8`) | `8 / 10 H` | 11 | `72/70` | `125/119` | **208 / 200** | `124 / 122` | `69.58 / 163.37 / 271.03` (`r=8`) | `72.5 / 106.8 mHa` (`r=8`) |
| `SL (12, 12)` uniform `L=12` (`6+6 plane84`) | `5 / 8 / 10 H` | 12 | `75/72/70` | `136/120/108` | **223 / 204 / 190** | `126–121` | `59.40 / 145.72 / 225.22` (`r=8`) | `76.9 / 109.6 mHa` (`r=8`) |
| `SL (12, 6)` **Disjoint** (`0` `plane84` mixing) | `5 / 8 / 10 H` | **8** | `75/72/70` | `120/112/106` | **203 / 192 / 184** | `123–118` | — | — |
| **`SL (12, 6)` Shared `plane84`** (**-4 CCX vs Disj!**) | **`5 / 8 / 10 H`** | **11** | **`75/72/70`** | **`113/105/99`** | **199 / 188 / 180** | **`125–120`** | **`82.54 / 194.76 / 318.66`** (`r=8`) | **`95.3 / 138.5 mHa`** (`r=8`) |
| `SL (12, 6)` Shared neplantat (`A`) / `+ fb=2` | `8 A` / `+fb2` | `11 / 20` | `80` | `105 / +30` | **196 / 235** | `128` | `83.38 / 186.32 / 315.95` (`r=8 A`) | `94.0 / 141.2 mHa` |
| `SL (8, 6)` closed `4`-pair | `5 / 8 / 10 H` | 4 | `75/72/70` | `90/82/76` | **169 / 158 / 150** | `122–117` | `184.90 / 411.81 / 618.97` (`r=8`) | `186.3 / 286.9 mHa` |
| **`SL (7, 6)` closed — MOD 7 LIBER NECUPLAT (`mon 5`)!** | **`5 / 8 / 10 H`** | **3** | **`75/72/70`** | **`83/74/68`** | **161 / 149 / 141** | **`123–118`** | **`216.98 / 503.08 / 720.41`** (`r=8`) | **`224.6 / 333.1 mHa`** |
| `SL (7, 6)` closed neplantat (`A`) / `+ fb=2` | `5 / 8 A` / `+fb2` | `3 / 11` | `80` | `83/74 / +30` | **166 / 157 / 195** | `128` | — | — |
| `SL (7c, 7c)` subalgebră `M=8` `{1..7}` + `plane84` | `5 / 8 / 10 H` | 4 | `75/72/70` | `80/70/64` | **159 / 146 / 138** | `124–119` | `379.73 / 779.34 / 1334.46` (`r=8`) | `299.9 / 437.7 mHa` |
| `SL (6, 6)` uniform `tri` (`r=0 A` / `r=5,8,10 H`) | `0 A` / `5,8,10 H` | **2** | `80 / 75..70` | `90 / 76..60` | **172 / 153 / 140 / 132** | `127–117` | `273.10 / 582.76 / 891.31` (`r=8`) | `249.4 / 395.9 mHa` |

**Trei Descoperiri Structurale Majore în Split-L:**
1. **Shared `plane84` bate Disjoint `(12, 6)` cu `-4` CCX** (`188/180` vs `192/184` CCX) și bate uniform `(12, 12)` cu **`-10..-24` CCX** (`223/204/190`), păstrând exact aceeași expresivitate MSB `L_MSB = 12` și un `QR_span_floor` de doar **`138.5 mHa` la `L = 12`** (**`2.4×` sub `SL (7, 6)`** și **`2.86×` sub `SL (6, 6)`**!).
2. **`SL (7, 6)` relaxează ipoteza `D-CHEM-0015` (`7th_feature_coupled_to_first_6`):** la exact **`149` CCX (`r=8 H`, `Q=120`)** și **`141` CCX (`r=10 H`, `Q=118`)**, al 7-lea mod MSB (`mon 5 = l_0 l_2`) este **100% LIBER și NECUPLAT** (nu doar un dreptunghi cuplat `P(l)Q(l)`), cu doar `lo = 3` (`{3, 12, 5}`)!
3. **Eșecul `SL (7c, 7c)` la chimie pe tabele înghețate (`QR = 437.7 mHa > SL (6, 6) 395.9 mHa`):** subalgebra închisă `{1..7}` impune `d[l] = d[l ^ 8]`, eliminând complet bitul de adresă `l_3` și înjumătățind rezoluția efectivă a băncii, deci în `V8-OMEGA` trebuie preferate **`SL (12, 6)`** (`188/180` CCX) și **`SL (7, 6)`** (`149/141` CCX)!

---

## 4. Proiecții Exacte `SpinFreeData_V1` (`PROJECTED`, `λ_eff = 46.929515` ref. `#89`) & Integrare Drop-In `V8-OMEGA`

| Scenariu (`V8-OMEGA` GPU `SHL320` Co-Training) | Etichetă | Formă | `Q` | `T_nl` | CCX/pass | **Scor** | `Δ vs #89` |
|---|---|---|---:|---:|---:|---:|---:|
| Campion `#89` (`8× m=22`) | **`CERTIFIED`** | `11/127/37` | 405 | 6,439 | 3,817 | **267.48M** | ref |
| `12× P_LSB r=10 H odd_m20` (`L=15`, `218` CCX) | `PROJECTED` | `11/127/37` | 405 | 6,439 | 3,442 | **253.22M** | `-14.25M` |
| `12× SL (15, 6) r=8 H` (MSB exact `L=15`, `211` CCX) | `PROJECTED` | `11/127/37` | 405 | 6,439 | 3,358 | **250.03M** | `-17.45M` |
| **`12× / 14× SL (12, 6) sh r=8 H` (`188` CCX — ținta principală `<240M`)** | `PROJECTED` | `11/127/37` | 405 | 6,439 | `3,082 / 2,916` | **239.54M / 233.23M** | **`-27.94M / -34.25M`** |
| `12× SL (12, 6) sh r=10 H` (`180` CCX) | `PROJECTED` | `11/127/37` | 405 | 6,439 | 2,986 | **235.89M** | `-31.59M` |
| `12× SL (8, 6) cl r=8 H` (`158` CCX) | `PROJECTED` | `11/127/37` | 405 | 6,439 | 2,722 | **225.85M** | `-41.62M` |
| **`12× / 14× SL (7, 6) cl r=8 H` (`149` CCX, mod 7 LIBER)** | `PROJECTED` | `11/127/37` | 405 | 6,439 | `2,614 / 2,370` | **221.75M / 212.47M** | **`-45.73M / -55.00M`** |
| `14× SL (7, 6) cl r=10 H` (`141` CCX) / `14× SL (6, 6) r=10 H` (`132` CCX) | `PROJECTED` | `11/127/37` | 405 | 6,439 | `2,258 / 2,132` | **208.22M / 203.43M** | `-59.26M / -64.05M` |
| `12× / 14× SL (7, 6) cl r=8 H` (`133` CCX, `H16=77`) | `PROJECTED` | `9/127/48` | 405 | 6,658 | `2,374 / 2,130` | **216.79M / 207.51M** | `-50.69M / -59.97M` |
| **`12× SL (12, 6)` (`188`) / `12×, 14× SL (7, 6)` (`149` CCX) pe `Q=390`** | `PROJECTED` | **`22/63/24`** | **390** | **5,245** | `3,082 / 2,614 / 2,370` | **208.81M / 191.68M / 182.75M** | **`-58.66M..-84.73M`** |

*Ipoteze explicite (`PROJECTED`):* (1) co-antrenare GPU `V8-OMEGA` (`SHL320`) converge la `e₁ <= 20`, `e₂ <= 20 mHa`, `λ_eff <= 46.93` (inclusiv pe forma `22/63/24` unde `A = 1,462`, `H16 = 92`, `Q = 390`, `T_nl = 5,245`); (2) liderii folosesc `826` CCX (`3` lideri la `12×`) sau `284` CCX (`1` lider la `14×`), respectiv `-16` CCX/loader pe `9/127/48` (`H16 = 77`); (3) dacă GPU necesită decuplare `fb = 2` pe `k_d` followeri (`+15..+39` CCX/follower), fiecare follower decuplat adaugă doar `+0.57M..+1.48M` (față de economia `-28M..-55M`!).

### Rețeta Drop-In `v8_plsb_splitL_patch.py` pentru `V8-OMEGA`
1. **Paritate LSB-Only (`omega_cotrain85.py:407`):** înlocuiește `bank_solver82.output_basis(m, seed)` cu `H_LSB, P_LSB, checks_all, lane_syn = v8.build_cross_lsb_rref(r=8, seed=2026)` (ZERO suport pe `b_3..b_5`).
2. **Pierdere diferențiabilă Split-L + mască de bănci (`omega_cotrain85.py:274`):** apelează `v8.parity_loss_splitL_plsb(theta, H_LSB, L_msb=12, L_lsb=6, free_banks=2, planted=True)` (suportă direct `torch.Tensor` cu autograd; gradient identic `0` pe `h = 0..free_banks-1`; la `free_banks = 0` se testează întâi varianta cuplată `0`-CCX overhead, iar dacă `e₁ > 20 mHa`, se activează `free_banks = 2`!).
3. **Recuperare `1-body` post-proiecție:** apelează `v8.compensate_offsets(...)` + `v8.one_grid_solve(h1p, edges_orig, GA[:76], share=0.068, inner=40, polish_rounds=10)` pentru a elimina complet rotația `h1_prime(X_new)`.
4. **Emitere simbolică garantată `Q <= 128, Z_POW = 0`:** apelează `v8.compile_decoupled_plsb_follower(...)` (pentru `L=15` + `odd_m20` + patch `fb=2/5`) sau `v8.compile_splitL_follower(..., L_msb=12, L_lsb=6, arch="shared")` / `(7, 6, "closed")` — ambele verificate bidirecțional pe toate `2,946` tranzițiile + `21/21` mutații.
