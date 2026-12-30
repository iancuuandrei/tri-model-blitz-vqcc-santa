<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 1 · Pista E1 (`neon_bitplane`) — Blocare Selectivă pe Planuri de Biți (`b_0..b_2` vs `b_3..b_5`, Cod Gray `0`-CCX) & Diagnosticul Scalării Multi-Lock

**Verdict:** **`NEXT-COUNCIL / GO-COMPONENT` pentru `V8-OMEGA` (ca bază de paritate `P_LSB` + Split-L); `NO-GO` ca soluție izolată `L = 15` pentru `< 243M` / `< 200M`.**

| Referință / Descoperire | Etichetă | Metrică Cheie |
|---|---|---|
| Campion `#86` (`11/127/37`, `10× m=24 M8`) | **`CERTIFIED`** | `274.28M` (`3,996` CCX/pass, `e1=19.72`, `e2=19.95 mHa`, `λ=46.9291`) |
| Cel mai bun simbolic `#83` (`6` perechi disjuncte `m=20`, pur `M16`) | **`VERIFIED`** | `269.47M` (`3,870` CCX/pass, `e1=19.57`, `e2=19.76 mHa`, `λ=46.9250`) |
| **Cross-Lane LSB-Only Parity `P_LSB` (`r=5`, ZERO suport MSB, `L=2..12`)** | **`VERIFIED`** | **`e2 = 18.40 mHa` (`L=2`, 42 copii) & `19.63 mHa` (`L=2`, 37 copii); `33.18 mHa` la `L=12` (`4.72×` sub single-lane `bin_k1`, `2.58×` sub `#85` la `L=11`!); QR span floor `L=12` = `22.653 mHa` (vs `61.082 mHa` single-lane)!** |
| **Teorema Pasului de Rețea (`0`-CCX Gray vs Binar, `k=1,2,3`)** | **`VERIFIED`** | Gray `0`-CCX e **strict inferior** binarului la `k >= 2` (**`1.667×`** MSE la `k=2`, **`1.909×`** MSE la `k=3`), confirmat identic pe FeMoCo (`715.6` vs `629.3 mHa`, `1446.0` vs `1346.8 mHa`) |
| **14 circuite reale `4+7` / `#84` `5+5+5` & `8+7` emise & verificate** | **`VERIFIED`** | `41,244` direcții verificate (`2,946 × 14`), `294/294` mutații respinse, `Q <= 128`, `Z_POW = 0`, fază HMR identic `0`: **`254` (`r=5`), `247` (`r=6`), `230` (`r=8`), `218` (`k=2`, `8+7`), `179` CCX (`k=3`, `8+7`)** |
| **Compus `V8-OMEGA`: `P_LSB` (`r=8..10`) + `L=6/7` (`D-CHEM-0015`) [+ `9/127/45`]** | **`PROJECTED`** | `11/127/37`: **`241.06M`** (`L=12`) → **`203.96M`–`214.60M`** (`L=6/7`); `9/127/45`: **`194.51M`** (`1,906` CCX, condiționat de convergență GPU `<= 20 mHa`) |

Toate calculele chimice folosesc evaluatorul oficial nemodificat `dfthc_math.py` + `SpinFreeData_V1`, executate exclusiv CPU prin `python -I -B ..\guard.py check.py` (ZERO GPU, ZERO WSL, ZERO KMB, ZERO `guarded.npz`). Peak RSS: **`399.77 MB`** (`399,769,600 B < 880 MB`). Date integrale + SHA-256: [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_01/neon_bitplane/receipt.json), cod reproductibil: [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_01/neon_bitplane/check.py), artefact LEGO: [discovery.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_01/neon_bitplane/discovery.json).

---

## 1. Anatomia Bit-Plane & Teorema Pasului de Rețea (`VERIFIED`)

Pe baza rece `#78` `11/127/42` (`e1 = 16.5946`, `e2 = 17.3044 mHa`, `λ_eff = 46.9348`, SHA `ac707f33...`) și `11/127/37` (`e1 = 19.6466`, `e2 = 18.9678 mHa`, `λ_eff = 46.9349`, SHA `2d7bdece...`), reordonarea topologică comutativă a cozii moi (`0.000000 mHa`, diferență `<= 7.11e-15`) concentrează **`64.32%`** din curbura `H_2` în `B00..B02` și ordonează monoton `B03..B14` de la `7.57%` până la `0.97%` (`B09..B14` totalizează doar **`9.49%`** din `H_2`).

1. **Disparitate `393×` în energie între `b_5` și `b_0` (`50%` flip aleator pe `B3..B14`, `11/127/42` soft-reord):**
   - `pg_bin6`: `b_0 = 390.78`, `b_1 = 806.42`, `b_2 = 1,571.28`, `b_3 = 3,651.94`, `b_4 = 6,447.75`, **`b_5 = 7,743.91 mHa`** (`19.8×` în normă, `393×` în `H`!).
   - `pg_gray6`: `b_0 = 390.78`, `b_1 = 903.24`, `b_2 = 1,953.81`, `b_3 = 4,451.54`, `b_4 = 7,403.97`, `b_5 = 4,408.09 mHa` — Gray reduce *doar* `b_5`, dar **înrăutățește toate planele `b_1..b_4`**!
   - `pg_sm6` (Sign-Magnitude, [probe.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v4_council/council_01/neon_bitplane/probe.py), `307.8 MB` RSS): distruge `b_0` la **`3,618.7 mHa`** (`9.05×` mai prost decât binar!).
2. **Teorema Pasului de Rețea (`Binary` vs `0`-CCX `Gray` la blocarea ultimilor `k` LSB):**
   - Blocarea `k` LSB binari `b_0..b_{k-1} = c` impune o **rețea uniformă** `s ≡ c (mod 2^k)` cu distanță maximă `2^{k-1}` și MSE exact **`0.500 / 1.500 / 5.500` bin²** (`k = 1, 2, 3`).
   - Blocarea `k` LSB Gray `g_0..g_{k-1} = c` (circuit `0`-CCX CNOT pur) impune perechi reflectate `{a, 2^{k+1}-1-a} mod 2^{k+1}` cu goluri alternante `1, 7, 1, 7` (`k=2`) și `1, 15, 1, 15` (`k=3`), crescând eroarea maximă la `3 / 7` bini și MSE la **`0.500 / 2.500 / 10.500` bin²** (**`1.000× / 1.667× / 1.909×`** mai prost decât binar!).
   - **Re-rotunjirea MSB cu carry** (`s_q = 2^k round((s-c)/2^k) + c`, `0` CCX extra fiindcă MSBs rămân la `L=15`) taie eroarea `L=12` cu **`-10.3%`** (`k=2`: `701.78 → 629.31 mHa`) și **`-13.7%`** (`k=3`: `1,560.82 → 1,346.83 mHa`).
3. **Închiderea `g_4 = 0` (Range-Clamp `|s| <= 15`):** pe TOATE cele 15 batch-uri, `|s|_med = 12..18`, `p90 = 25..31` și `P(|s| <= 15) = 44.5%..64.2%`. Moliciunea cozii `B3..B14` vine exclusiv din **amplitudinea ramurii Givens `amp²`**, nu din unghiuri mici; clamping-ul `gray_g4zero` explodează la `2,620 → 11,951 mHa` (`hybrid_b0_g4`: `1,001 → 5,556 mHa`).

---

## 2. Scalare Multi-Lock (`2..12` Followeri): Single-Lane vs Cross-Lane LSB-Only Parity (`VERIFIED`)

### A. Zero-Refit (`11/127/42` soft-reord, `e1 / e2` în mHa; bază `16.59 / 17.30 mHa`)

| Schemă (`L=15` pe MSB) | `m` | `r` | `L=2` | `L=4` | `L=6` | `L=8` | `L=10` | `L=12` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bin_k1_H` (single-lane `b_0`, plantat `H(h)`) | 25 | 5 | 401.2 / 86.29 | 774.9 / 140.08 | 894.6 / 178.94 | 1039.1 / 219.75 | 1246.4 / 270.89 | 1720.6 / 349.68 |
| `gray_k1_H` (`g_0`, plantat `H(h)`) | 25 | 5 | 393.0 / 82.71 | — | 915.6 / 175.34 | — | — | 1811.7 / 350.87 |
| `bin_k1_A` (single-lane `b_0`, ancoră `A(a)`) | 25 | 0 | 142.8 / 36.40 | 221.1 / 49.26 | 484.2 / 104.98 | 572.7 / 121.48 | 721.7 / 146.01 | 1071.5 / 226.42 |
| `bin_k2_H` (`b_0,b_1`, carry-reround) | 20 | 10 | 689.8 / 141.12 | 1066.4 / 199.03 | 1595.8 / 298.83 | 1986.0 / 384.88 | 2452.3 / 479.01 | 3245.2 / 629.31 |
| `gray_k2_H` (`g_0,g_1`, plantat `H(h)`) | 20 | 10 | 824.3 / 166.13 | — | 1979.9 / 347.13 | — | — | 3648.5 / 715.63 |
| `bin_k3_H` (`b_0..b_2`, carry-reround) | 15 | 15 | 1471.8 / 270.64 | 2540.6 / 423.61 | 3450.9 / 583.13 | 4283.6 / 728.23 | 5144.8 / 909.26 | 7595.4 / 1346.83 |
| `gray_k3_H` (`g_0..g_2`, plantat `H(h)`) | 15 | 15 | 1732.8 / 291.65 | — | 4348.2 / 756.92 | — | — | 7891.9 / 1445.95 |
| `split_L15L6_k3` (`L_MSB=15`, `L_LSB=6`) | 30 | 0 | 104.1 / 25.60 | — | 294.5 / 60.20 | — | — | 593.5 / 117.48 |
| **`cross_lsb_r5_A` (Cross-Lane LSB-Only, `A`)** | **25** | **0** | **42.5 / 18.50** | **66.7 / 20.28** | **97.6 / 23.93** | **109.3 / 25.66** | **129.0 / 28.47** | **165.3 / 33.60** |
| **`cross_lsb_r5_H` (Cross-Lane LSB-Only, `H`)** | **25** | **5** | **66.3 / 20.70** | **95.0 / 23.90** | **148.4 / 32.42** | **157.7 / 33.99** | **170.8 / 36.20** | **217.3 / 42.63** |
| **`cross_lsb_r6_A` (Cross-Lane LSB-Only, `A`)** | **24** | **0** | **50.9 / 19.20** | — | **119.4 / 27.00** | — | — | **207.5 / 40.91** |
| **`cross_lsb_r6_H` (Cross-Lane LSB-Only, `H`)** | **24** | **6** | **84.4 / 22.66** | — | **200.1 / 43.51** | — | — | **298.5 / 57.59** |
| **`cross_lsb_r8_A` (Cross-Lane LSB-Only, `A`)** | **22** | **0** | **72.6 / 21.01** | — | **180.2 / 35.65** | — | — | **318.8 / 58.55** |
| **`cross_lsb_r8_H` (Cross-Lane LSB-Only, `H`)** | **22** | **8** | **126.1 / 29.14** | — | **347.1 / 72.79** | — | — | **675.8 / 94.14** |

### B. Recuperare CPU Cuplată (Aliniere Hungarian Bănci + Refit `W` + Reparație Prefix 1-Body) & Podea Necondiționată QR Span (`L=12`)

| Metodă (`11/127/42` și `11/127/37`) | `L=2` (`e1 / e2` mHa) | `L=6` (`e1 / e2` mHa) | `L=12` (`e1 / e2` mHa) | **QR Span Floor `L=12`** (bază `9.134`) |
|---|---:|---:|---:|---:|
| `#85` control uniform `(24,12)` (refit masiv CPU) | `15.63 / 19.63` (PASS) | `46.38 / 47.05` | `127.04 / 85.58` (`L=11`) | — |
| `42_bin_k1_A` (single-lane `m=25`) | `108.50 / 29.51` | `329.11 / 79.08` | `679.56 / 156.73` | `61.082 mHa` (`>20`) |
| `42_bin_k1_H` (single-lane, `-76%/-63%/-51%` H) | `149.44 / 37.08` | `347.66 / 82.90` | `751.02 / 166.60` | `66.394 mHa` (`>20`) |
| `42_bin_k2_H` (`m=20`, `-73%/-57%/-47%` H) | `260.45 / 56.91` | `702.29 / 147.75` | `1438.42 / 285.79` | `100.378 mHa` (`>20`) |
| `42_bin_k3_H` (`m=15`, `-70%/-58%/-52%` H) | `513.03 / 104.42` | `1616.54 / 295.22` | `2862.58 / 531.42` | `185.995 mHa` (`>20`) |
| **`42_cross_lsb_r5_A`** (ZERO aliniere bănci!) | **`41.93 / 18.40`** | **`95.51 / 23.68`** | **`161.67 / 33.18`** | **`22.653 mHa`** (`2.70×` sub `bin_k1`!) |
| **`42_cross_lsb_r5_H`** (plantat `H(h)`, ZERO aliniere!) | **`65.67 / 20.57`** | **`142.11 / 31.53`** | **`208.16 / 41.38`** | **`27.054 mHa`** |
| **`42_cross_lsb_r6_A`** (`m=24`, ZERO aliniere!) | **`50.34 / 19.11`** | `119.4 / 27.00` (0-refit) | **`203.21 / 40.29`** | **`27.059 mHa`** |
| **`42_cross_lsb_r8_A`** (`m=22`, ZERO aliniere!) | **`71.77 / 20.87`** | `180.2 / 35.65` (0-refit) | **`304.09 / 56.43`** | **`35.603 mHa`** |
| **`37_cross_lsb_r5_A`** (pe `11/127/37`!) | **`37.66 / 19.63`** | **`66.93 / 21.79`** | — | — |
| **`37_cross_lsb_r5_H`** (plantat pe `11/127/37`!) | **`58.65 / 21.23`** | **`84.83 / 24.11`** | — | — |

**Descoperirea cheie (Cross-Lane LSB-Only Parity `P_LSB`):** Blocarea *single-lane* (`bin_k1`) forțează TOATE cele 5 benzi (inclusiv cea mai rigidă bandă a fiecărui rând `a`!) să plătească eroarea de cuantizare LSB (`156.73 mHa` la `L=12`). În contrast, o matrice RREF `H_LSB` de dimensiune `r × 30` cu suport **strict pe cei 15 biți LSB `{b_0, b_1, b_2}` across all 5 lanes (ZERO suport pe MSB `b_3..b_5`)** permite programării dinamice pe 5 benzi să ruteze ajustările de paritate **exclusiv pe cele mai moi 1–2 benzi ale fiecărui rând**, păstrând benzile rigide **bit-cu-bit exacte (`Δs = 0`)** și eliminând complet wraparound-ul MSB (`±8..±32` bini) care distrugea `#85/#87`! La același cost CCX (`254` CCX, `r=5`), eroarea `e2` scade cu **`4.03×–8.20×`** față de single-lane și **`2.58×`** față de `#85` la `11–12` lock-uri — chiar *fără* permutare de bănci și *fără* GPU!

**Ablatie Multi-Chain Segmentat (`seg_r5_A`, zero-refit):** Spargerea lanțului monolitic în `6` perechi disjuncte (`#83` layout exact) scade `e2` la **`21.14 mHa`** (vs `23.93` monolitic `L=6`), `4×2` (`8` lock-uri) la `23.88 mHa` (vs `25.66`), și `5+5` (`10` lock-uri) la `27.90 mHa` (vs `28.47`).

---

## 3. Circuite Reale Verificate (`14/14` PASS, `41,244` Direcții) & Limita Informațională `L=15`

Toate cele 14 circuite de mai jos au fost emise efectiv pe tranziții reale FeMoCo (`B13 → B14`), verificate bidirecțional pe toate `2 × 1,473 = 2,946` direcții, cu fază HMR identic `0`, `Z_POW = 0`, și **`21/21` mutații adversariale respinse** (`294/294` total):

| Circuit (`VERIFIED`) | Grup | `m` | `r_plt` | `lo + hi + W = CCX` | `Q` | HMR | SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---|
| `bin_k1_H_555` / `gray_k1_H_555` / **`cross_lsb_r5_H_555`** | `5+5+5` | 25 | 5 | `11 + 75 + 168 =` **`254`** | 125 | 86 | `61f4d7a0...` |
| `bin_k1_A_555` (neplantat) | `5+5+5` | 25 | 0 | `11 + 81 + 168 =` **`260`** | 128 | 92 | — |
| **`cross_lsb_r6_H_555`** | `5+5+5` | 24 | 6 | `11 + 74 + 162 =` **`247`** | 124 | 85 | `99202dce...` |
| **`cross_lsb_r8_H_555`** | `5+5+5` | 22 | 8 | `11 + 72 + 147 =` **`230`** | 122 | 83 | `e5d1c6c3...` |
| `bin_k2_H_555` / `bin_k2_A_555` | `5+5+5` | 20 | 10 / 0 | `219` / `230` | 120 / 128 | 81 / 92 | — |
| **`bin_k2_H_87`** / **`gray_k2_H_87`** | `8+7` | 20 | 10 | `11 + 70 + 137 =` **`218`** | 122 | 81 | `48a815da...` |
| `bin_k3_H_555` | `5+5+5` | 15 | 15 | `11 + 65 + 114 =` **`190`** | 115 | 76 | `704016df...` |
| **`bin_k3_H_87`** / **`gray_k3_H_87`** | `8+7` | 15 | 15 | `11 + 65 + 103 =` **`179`** | 117 | 76 | `e6d53431...` |
| `bin_k3_A_87` (neplantat) | `8+7` | 15 | 0 | `11 + 84 + 103 =` **`198`** | 128 | 95 | `2a309c26...` |

**Notă structurală (`8+7` vs `5+5+5` la `m=15`):** la `m = 15`, `5 × 15 = 75 < 91` are nulitate `0` în `5+5+5` (`190` CCX), în timp ce `8+7` (`8 × 15 = 120 > 91`, `7 × 15 = 105 > 91`) deblochează compresia `plane84` și taie **`-11` CCX** (`179` CCX, `Q=117`). De asemenea, `gray_k1/k2/k3` au **exact același cost CCX** ca `bin_k1/k2/k3` (`254 / 218 / 179`), confirmând costul `0`-CCX al transformării Gray, dar fără niciun avantaj chimic.

**Teorema Plafonului Informațional la `L = 15` (`A = 1,473`, `Q = 405`, `T_nl = 6,439`):** Păstrând toate cele 15 plane MSB la `L = 15`, un tensor generic `(91 × 15 × m)` conține `1,365 · m` biți, iar fiecare scriere biliniară împerecheată `(f_1 ⊕ l_1)(f_2 ⊕ l_2)s` livrează cel mult `209.4 + m` biți. Limita de numărare impune `W >= 150 / 133 / 122 / 94` (`>= 236 / 216 / 203 / 170` CCX/follower cu `r` plantat) la `m = 25 / 22 / 20 / 15` — deci **`L = 15` pur NU poate coborî sub `241M` (`m=20`) sau `223M` (`m=15`)** chiar cu `14` followeri!

### Proiecții Exacte `SpinFreeData_V1` (`λ_eff = 46.9291` referință `#86`; `#83` folosește `46.9250 → 269.47M`)

| Scenariu | Etichetă | Formă | `Q` | CCX/pass | Scor |
|---|---|---|---:|---:|---:|
| Campion `#86` (`10× m=24 M8`) | **`CERTIFIED`** | `11/127/37` | 405 | 3,996 | **274.28M** |
| Best `#83` (`6` perechi disjuncte `m=20`, pur `M16`) | **`VERIFIED`** | `11/127/37` | 405 | 3,870 | **269.47M** (`269.49M` la `λ_86`) |
| `12×` Cross-LSB `r=6 H(h)` (`247` CCX, `L=15`) | `PROJECTED` | `11/127/37` | 405 | 3,794 | 266.60M |
| `12×` / `14×` Cross-LSB `r=8 H(h)` (`230` CCX, `L=15`) | `PROJECTED` | `11/127/37` | 405 | 3,590 / 3,504 | 258.85M / 255.58M |
| `12×` / `14×` Bit-Plane `k=2 H(h)` (`218` CCX, `L=15`) | `PROJECTED` | `11/127/37` | 405 | 3,446 / 3,336 | 253.37M / 249.19M |
| `12×` / `14×` Bit-Plane `k=3 H(h)` (`179` CCX, `L=15`) | `PROJECTED` | `11/127/37` | 405 | 2,978 / 2,790 | 235.58M / 228.44M |
| `12×` Hibrid Cross-LSB `r=8 H(h) + L=12` (`199` CCX) | `PROJECTED` | `11/127/37` | 405 | 3,218 | 244.71M |
| `12×` Hibrid `k=2 H(h) + L=12` (`191` CCX) | `PROJECTED` | `11/127/37` | 405 | 3,122 | **241.06M** |
| `12×` / `14×` Hibrid `k=2 H(h) + L=6/7` (`133` CCX) | `PROJECTED` | `11/127/37` | 405 | 2,426 / 2,146 | **214.60M / 203.96M** |
| `12×` Cross-LSB `r=8 H(h)` (`214` CCX, `H16=77`) | `PROJECTED` | `9/127/48` | 405 | 3,350 | 253.89M |
| `14×` Hibrid `k=2 H(h) + L=6/7` (`117` CCX, `H16=77`) | `PROJECTED` | `9/127/45` | 405 | 1,906 | **194.51M** |

*Ipoteze explicite pentru toate rândurile `PROJECTED`:* (1) co-antrenare GPU `V8-OMEGA` (`SHL320`) atinge simultan `e1 <= 20`, `e2 <= 20 mHa` și `λ_eff <= 46.93`; (2) `3` lideri costă `830` CCX (`284+273+273`) sau `1` lider `284` CCX pe `A=1,473`, respectiv `-16` CCX/loader pe `A=1,219` (`H16=77`); (3) pentru `9/127/45` se presupune reducerea `extra_quant` (`D-CHEM-0013`) pentru a deschide `R=9`.

---

## 4. Diagnosticul Scalării `2 → 12` Lock-uri & Rețeta Drop-In pentru `V8-OMEGA` / Council 2

1. **De ce `#83` s-a oprit la `6` followeri (`3,870` CCX = `269.47M`):** auditul `submission_best_v7.emitted_ccx.json` arată că `#83` a blocat `6` perechi disjuncte `(3→4, 5→6, 7→8, 9→10, 11→12, 13→14)`, risipind **`9` lideri full-rank** (`~2,478` CCX doar pe lideri!) pentru că baza `bank_solver82.output_basis(m)` forța cuplare densă pe MSB `b_3..b_5`, ceea ce prăbușește lanțurile lungi (`>= 4` lock-uri). Un pattern alternant are plafon absolut `7` followeri (`8` lideri = `>= 2,200` CCX); spargerea `< 243M / < 200M` necesită obligatoriu **lanțuri continue de `10–14` followeri cu un `P` comun**.
2. **De ce `e1` lovește zidul înaintea lui `e2` (`e1 / e2 ≈ 2.3×–5.5×`):** pe baze înghețate, `cross_lsb_r5_A` trece deja `e2 <= 20` (`18.40` pe 42 copii, `19.63` pe 37 copii), dar `e1 = 41.93 / 37.66 mHa` deoarece cele `76` stări proprii 1-body (`|ev| ~ 10–20 Ha`) au amplitudine `O(1)` pe frunzele terminale. Însă rândurile `0..75` ocupă **exclusiv băncile `h = 0..4` (`5/93` bănci)**, complet disjuncte de băncile 2-body `h = 5..92`!
3. **Bariera demonstrată a proiecției înghețate:** Podeaua necondiționată QR Span la `L=12` este **`22.653 mHa > 20 mHa`** chiar și pentru `cross_lsb_r5_A` (și `27.054` / `35.603` la `r=5_H` / `r=8_A`), dovedind că niciun refit de `W` pe unghiuri înghețate nu poate trece `12` lock-uri — co-antrenarea continuă a unghiurilor `SHL320` pe GPU este matematic necesară, dar distanța de recuperat scade de la `61–186 mHa` la **doar `+2.65..+15.6 mHa`**!
4. **Rețeta Drop-In pentru `V8-OMEGA` (3 modificări chirurgicale, ZERO recompilare C++):**
   - **Patch 1 (`bank_solver82.py:48` & `omega_cotrain85.py:407`):** înlocuiți `P = bank.output_basis(m, seed)` (care cuplează `b_3..b_5`) cu **`P = bank.null(H_LSB)`**, unde `H_LSB` (`r × 30`, `r = 6..10`) are suport **strict pe `{6j, 6j+1, 6j+2}` (ZERO suport pe MSB `b_3..b_5`)** și rang plin pe cei 3 LSB ai fiecărei benzi. Funcționează direct în `prices82`, `project_chain`, `lock_suffix`, `parity_loss_l12/l6` și `plant84.validate_training` cu **`0` CCX extra**!
   - **Patch 2 (`omega_cotrain85.py:274`, Split-L asimetric):** în `_parity`, aplicați `low_checks(6)` (sau `7` conform `D-CHEM-0015`) pe cei 15 LSB `b_0..b_2` și `low_checks(12)` (sau `7` doar după warmup continuu `D-CHEM-0016`) pe MSB `b_3..b_5`; păstrați `L=15` pe MSB în primele 246 valuri `SHL320` pentru a evita wraparound-ul `63 → 64`, apoi coborâți treptat `L_MSB = 15 → 12 → 7`.
   - **Patch 3 (Bănci 1-body `h = 0..4` decuplate + `D-CHEM-0011`):** folosiți `76!` permutare independentă și pondere `H_1` completă pe băncile `0..4` + pași Gauss-Newton pe `offsets` (ca `VO` în `#85`), înlăturând vârful `e1` fără a perturba `e2`.

**Recomandare Council 2:** Combinați **`D-CHEM-0019` (`P_LSB` + Split-L)** + **`D-CHEM-0015` (`149`-CCX `L=7`)** + **`D-CHEM-0013` (leaf-aligned tree)** + **`D-CHEM-0012` (`9/127/48` / `11/127/36`)** în pilotul GPU `V8-OMEGA` (începând cu un lanț de `6 → 10 → 12` followeri `Cross-LSB r=6..8` cu `L_MSB=12/7`, plus `D-CHEM-0010` `-0.085` pe `λ_eff` la final).
