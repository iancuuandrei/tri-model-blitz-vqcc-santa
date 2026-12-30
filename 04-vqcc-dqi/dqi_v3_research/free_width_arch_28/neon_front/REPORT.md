<!-- SPDX-License-Identifier: Apache-2.0 -->
# Runda 28 (`neon_front`) · Fuziunea extracției $q$-adice cu prima coloană ponderată R13 $(D^*, A^*)$ fără inversare terminală

## 1. Obiectiv și rezultat principal

Am investigat o rută reversibilă nouă, sub **`880–889 Q`** și **fără pivot sau oracol furnizat**, din cele 70 de momente brute inversate ($z = 1/x$) către prima coloană ponderată R13 $(D^*, A^*)$ ($D^* = X^h F$, $A^* = q^{35} P^* + H D^*$, $q = X^2 + X + 2048$), compatibilă direct cu adaptorul fără factori multipli din R24/R28 + `#76` S3/Chien, **fără inversare terminală** (`P.transform`). Ținta de buget pe toată intrarea (ambele direcții) a fost **`<= 160.000 T`**.

**Concluzie onestă (`build=false`, `net_saving=null`, `new_score=null`):**
1. **Avans constructiv verificat pe porți:** noua construcție **Factored-Möbius în loc** rezolvă zidul de `4b` cuvinte al cadrelor R14/R17 (încape în **71 de cuvinte persistente = `852 Q`** pentru orice $b$) și, pentru blocul consecutiv de **3 cifre** `16 -> 19` ($b=2$, fără $Q_2$, fără $A_2$, fără conversie/peel), atinge pe **`ExactGateSim`** (toate cele **`102.400`** intrări reale ponderate $w_k^2$) **`peak_Q = 888 <= 889`** și **`45.300 T`** dus+retur (**`15.100,0 T/cifră`**, de **`2,623×` mai ieftin per cifră** decât `R27 whole18.py` la `39.610 T` pentru 1 cifră).
2. **Blocaj cantitativ față de `160.000 T`:** în ciuda acestui salt, **niciuna dintre rutele $q$-adice într-un singur loc sub `889 Q` nu coboară sub `160.000 T`** pe întreaga intrare. Din cauza asimetriei transpunerii $M J = J M^T$ și a zidului Pareto dintre inversiunile de serii (`R17 ratio.py`) și reconstrucția/conversia cadrelor + baleierile cu bandă, minimul proiectat pe calea simplă este **`398.604 T`** ambele direcții (**`+238.604 T`** peste `160.000 T`, înainte de controalele coerente pentru salturi impare și stopuri).

---

## 2. PROVED · Obstrucții structurale și construcția nouă

1. **Asimetria transpunerii $M(d,e) J = J M(d,e)^T$ ($J = \mathrm{diag}(q,1)$):**
   - Fie $T_i = M_0 \cdots M_{i-1} = \begin{pmatrix} F_i & q G_i \\ A_i & q B_i \end{pmatrix}$. `R13 first_column` înmulțește la **stânga** în ordine inversă ($34 \to 0$), păstrând coloana 1 $(D_k, A_k)$ auto-conținută în $2(35-k)+1$ cuvinte (`29.444 + 39.236 = 68.680 T` la `877 Q`).
   - Extracția înainte ($0 \to 34$) înmulțește la **dreapta** ($T_{i+1} = T_i M_i$), ceea ce păstrează auto-conținute **rândurile** ($(F_i, G_i)$ sau $(A_i, B_i)$), **nu** coloana 1 $(F_i, A_i)$. Păstrarea întregii matrici $T_i$ + coada necitită cere **`70 + 2i` cuvinte** (`> 888 Q` pentru orice $i \ge 3$; vârf **`1.656 Q`** la $i=34$).
   - Conversia directă a rândului 1 în coloana 1, $(D^*, G^*) \leftrightarrow (D^*, A^*)$, prin peel-and-build costă singură **`137.360 T`** ambele direcții (dublul `R13 first_column`).
2. **Zidul de lățime al celor două reziduuri (`R13 placed.py`, $O(N^2)$):**
   - Pe rânduri cere **`140 - 2i` cuvinte** (`1.656 Q` la $i=1$, $\ge 888$ Q pentru $i \le 33$); anti-diagonal cere **`68 + 4k` cuvinte** (`2.448 Q` la $k=34$).
3. **Identitățile de bloc-$b$ pentru $U_i$ și telescoparea $\Omega_i = U_i / F_i$:**
   - Pentru orice bloc de lungime $b$ cu intrarea $(2,1)$ egală cu $s$, au loc exact $q^b F_i U_{i+b} = s + F_{i+b} U_i$ și $q^b \Omega_{i+b} = \Omega_i + s/(F_i F_{i+b})$ (verificate explicit pe 64 de intrări ponderate la $b=4$). Pentru $b \ge 3$, accesul simultan la $F_i$ și $F_{i+b}$ depășește 71 de cuvinte (`> 889 Q`).
4. **Construcția nouă — *In-Place Factored-Möbius* (71 cuvinte) și blocul $b=2$ cu zero $Q_2$:**
   - Cu $U_b = Q_b + F_b S_{\text{hi}} = \lfloor F_b S / t^b \rfloor$ în baza $t$ (`R14/max_foldjet`), determinantul $\det T_b = t^b$ reduce transformarea cozii la:
     $$\frac{1}{S_b} = F_b^{-1}\!\left(U_b^{-1} + t G_b\right) = \hat{d}_b + t S_{b+1}.$$
   - Identitatea elimină **2 din 4** înmulțiri triunghiulare față de $F_b U_b / (1 + q G_b U_b)$, extrage **1 cifră gratuită** $\hat{d}_b$ per inversiune de serie (`R17 ratio.py`) și încape în **71 de cuvinte persistente (`852 Q`)** pentru orice $b$ prin predare în loc $(F_b, A_b) \leftrightarrow (F_b, Q_b) \leftrightarrow (F_b, G_b)$.
   - Pentru $b=2$ (**3 cifre consecutive** $d_0, d_1, d_2$), reprezentarea normalizată în cadrul $\tau_0 = \bar{d}_0 / d_0$, $\tau_1 = y / \bar{y}$ cu $\rho = \tau_0 \tau_1$, $\mu = \tau_0 + \tau_1 + \sqrt{N(x)N(y)\rho}$ elimină complet $Q_2$, $A_2$, conversia și peel-ul, rulând baleierile $f_2(t) = 1 + \mu t + \rho t^2$ prin produs de mijloc **Karatsuba $2\times 2$** (`297 T`/pereche, 0 ancile, 0 HMR) și termenii pătratici de frontieră ($x\sqrt{x}, x^2\sqrt{x}$) prin `emit_mixed` cu 0 ancile.

---

## 3. VERIFIED · Dovezi la nivel de cuvânt (`103.737` intrări inversate)

Rulate prin `python -I -B ..\guard.py check.py` pe toate cele 6 cohorte R25/R27 (momente brute inversate, fără inversare terminală):

| Cohortă | Rânduri | Simple (`e=0`) | Triplete `b=2` (dus = retur) | Salturi impare (`h>1`) | Eșecuri |
|---|---:|---:|---:|---|---:|
| `weighted` | 102.400 | 102.400 | 1.025.599 | 0 (`stop`: 99.582) | 0 |
| `historical` | 14 | 14 | 143 | 0 (`stop`: 14) | 0 |
| `directed` | 664 | 530 | 4.650 | `h=3`: 57, `h=5`: 39, `h=7`: 50 | 0 |
| `missed_draws` | 6 | 6 | 61 | 0 (`stop`: 6) | 0 |
| `synthetic` | 648 | 648 | 4.854 | 0 (`stop`: 612) | 0 |
| `extra` | 5 | 5 | 52 | 0 (`stop`: 5) | 0 |
| **Total** | **103.737** | **103.603** | **1.035.359** | **146 evenimente `h=3,5,7`** | **0** |

- **Potrivire exactă cu referințele R27:** `raw_sha256` (`59798f41...`) și `DP_sha256` (`94588634...`, reconstruind $P^* = (H D^* + A^*)/q^{35}$ direct din R13 $(D^*, A^*)$) coincid bit-cu-bit cu `R27/receipts/product.json`. Amprenta țintă `DA_sha256`: `30eaa1e6a024c4d04629c4061a35b0ca68dd15a4c702c1d8c2fe4efb0fc2086a`.
- **Half-GCD fuzionat direct `DA(35)` (fără pas de bandă):** verificat exact pe toate cele `146` rânduri simple `m=35` eșantionate (`64` weighted + `46` directed + `36` synthetic), potrivind bit-cu-bit $(D^*, A^*)$ din R13.

---

## 4. VERIFIED · Experiment exact pe porți (`ExactGateSim`, `102.400` intrări reale $w_k^2$)

Blocul de mijloc de **3 cifre consecutive `16 -> 19`** ($d_{16}, d_{17}, d_{18}$, $L = 19 \to 16$, cel mai adânc bloc în care toate cele `102.400` intrări ponderate $w_k^2$ sunt active și simple — primul stop apare la $i=19$), frontieră de 70 cuvinte (`840 Q`), **fără pivot, priză joasă sau oracol de lungime**:

- **Lățime și corectitudine:** `peak_Q = 888` (`<= 889 Q`), `rows = 102.400` (4 tranșe de `25.600`, `peak_RSS = 132,6 MB`), **`0` erori de valoare, `0` erori de fază, `0` scratch murdar**, `96` HMR pendinte la proba de fază, **`621.158.400`** perechi semn–bandă HMR verificate.
- **Control negativ prins:** coruperea unei singure plăți HMR (`mid=36`) pe 256 intrări a fost oprită imediat de simulator (`HMR sign mismatch on mid=36 (115 lanes)!`).
- **Cost exact măsurat:** **`22.344 T` dus + `22.956 T` retur = `45.300 T`** (`15.100,0 T/cifră` ambele direcții).
  - Comparativ: `R27 whole18.py` = `39.610 T` pentru **1 cifră** (raport **`2,623×`** per cifră); `R23 neon_local` (`16 -> 18`, **2 cifre**) = `70.092 T` ($k=1$) / `49.002 T` ($k=2$).

| Sub-etapă bloc `16 -> 19` (`L=19->16`) | Dus (T) | Retur (T) | Total (T) | Notă |
|---|---:|---:|---:|---|
| `ratio_inv17` (`R17 ratio.py`) | 6.633 | 6.633 | 13.266 | 1 inversiune de lungime 17 pentru 3 cifre |
| `f2_mul_sweep` + `f2_div_sweep` | 5.286 | 5.286 | 10.572 | Karatsuba $2\times 2$ (`297 T`/pereche, 0 ancile, 0 HMR) |
| `norm_tail` + `scale_out` | 3.624 | 4.044 | 7.668 | Retur optimizat *flip-first* (`-2.100 T`) |
| `border_q0_q1` | 2.256 | 2.256 | 4.512 | Termeni $x\sqrt{x}, x^2\sqrt{x}$ prin `emit_mixed` (0 ancile) |
| `tau_enter` + `tau_exit` (×2) | 2.232 | 2.232 | 4.464 | Schimbare în loc în cadrul $\tau_0, \tau_1$ |
| `add_c1_c2` (flip-once) | 1.068 | 1.068 | 2.136 | Optimizat (`-1.740 T` față de `pt.narrow`, `876 Q`) |
| `form_d2` + `step1_d0_y` + `flip_d1/u0` | 1.245 | 1.437 | 2.682 | `pt.narrow` unic pe `(d0*d1)^2` |
| **Total verificat (`888 Q`)** | **22.344** | **22.956** | **45.300** | **`15.100,0 T/cifră` (ambele direcții)** |

### Măsurători empirice de rang $\mathbb{F}_2$ (VERIFIED, nesaturate, `n = 2.048` linii `m=35`)

Pe `2.048` intrări reale ponderate de grad maxim $m=35$ (`2.048 > 1.693`, zero saturare), fiecare tăietură intermediară atinge rangul maxim teoretic (`1.681..889` pe bandă, `1.693` pentru `tape->DA` și `H->DA`). Modelul condițional (`42 T / 12` biți noi, creditând toți `49` biții liberi sub `889 Q`) dă:
- Plan `b=2` (11 blocuri + `tape->DA`): **`38.850 T`** (`43.218 T` cu `0` biți liberi).
- Plan `b=8` (4 blocuri + `tape->DA`): **`18.690 T`**.
- Tăietură unică `H->DA`: **`5.586 T`**.

Acestea mărginesc numai implementările care materializează acele tăieturi și arată că blocajul la `~400k T` nu provine din entropia liniară $\mathbb{F}_2$, ci din **costul algebric multiplicativ** al operațiilor în 71 de cuvinte.

---

## 5. PROJECTED · Frontiera Pareto pe toată intrarea și ce lipsește (`build=false`)

Formula calibrată pe porți (verificată exact la $L=19$: `22.344 / 22.956 T`) + programarea dinamică exactă pe calea simplă (ambele direcții, **fără** controale de salturi/stopuri):

| Rută proiectată (calea simplă, ambele direcții) | Cost proiectat (T) | Diferență față de `160k T` | Observații |
|---|---:|---:|---|
| Lanț uniform `b=2` (11 blocuri + `R13 head`) + `R13 first_column` | **623.040** | `+463.040` | Doar inversiunile + `first_column` = `258.562 T` |
| PD optim blocuri variabile Factored-Möbius (`b=12,8,4,3` + `leaf4`) + `R13 first_column` | **398.604** | **`+238.604`** | Cel mai bun compromis sub `889 Q` |
| Arbore Half-GCD fuzionat `DA(35)` — split explicit `17+1+17` | **420.714** | `+260.714` | Nivelul 0 singur = `201.458 T` (`merge = 70.656 T > first_column`) |
| Plafon inferior doar `inversions + R13 first_column` ($b=1..4$) | `363.700 .. 173.224` | `+203.700 .. +13.224` | Depășește `160k T` chiar la cost `0` pentru cadre/baleieri |
| Plafon inferior doar `inversions + R13 first_column` ($b=5,8,17$) | `152.236 / 116.992 / 83.530` | `-7.764 .. -76.470` | Sub `160k T`, dar cadrele + $Q_b$ + $(F_b,A_b)\leftrightarrow(F_b,G_b)$ împing totalul la $\ge 398.604$ T |

**Componente neconstruite (niciun credit acordat, niciun scor global revendicat):**
- Celelalte blocuri (`L = 35..5`) și cablarea completă din cele 70 de momente inversate către `R13 first_column`.
- Controalele cuantice coerente pe porți pentru salturi impare ($h \ge 3$) și stopuri terminale ($m < 35$).
- Integrarea cu `R13 first_column` (`68.680 T` simplă), adaptorul fără factori multipli R24/R28 și `#76` S3/Chien.
- Reconcilierea globală de lățime/cost și calificarea independentă (fără emitere KMB/KMX și fără verificator oficial).

---

## 6. Proveniență (Apache-2.0 clean-room) și reproducere

Primitivele reutilizate în mod read-only (hash-uri SHA-256 în `receipt.json`): `R27/chair/product.py`, `R27/chair/normalized_product.py`, `R27/receipts/product.json`, `R27/receipts/whole18.json`, `R17/chair/ratio.py`, `R13/chair/head.py`, `R13/chair/odd.py`, `R13/chair/first_column.py` (cu `ExactGateSim` și tensorii de bază importați prin lanțul R23/R16/R12/R11/R03/R01).
Reproducere deterministă din `free_width_arch_28/neon_front`: `python -I -B ..\guard.py check.py` (cu prefixul CPU din `BRIEF.md`).
