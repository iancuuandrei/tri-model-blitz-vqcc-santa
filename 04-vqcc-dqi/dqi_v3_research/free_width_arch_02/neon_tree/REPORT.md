<!-- SPDX-License-Identifier: Apache-2.0 -->
# Recursia copilului drept prin compoziția transformărilor fracționare cu acțiune leneșă pe prefix (`neon_tree`)

*Credite upstream păstrate (Apache-2.0): importuri exclusiv în regim de citire din [shared.py](../shared.py) și din biblioteca consiliului [free_width_arch_01/chair](../../free_width_arch_01/chair/core.py) (inclusiv `ExactGateSim` din `neon_walk/check.py`, inelele de jeturi din `neon_dual/check.py`, primitivele Toeplitz din `neon_blocks/check.py` și creditele aritmetice `#76`: Syed Asad Ali / Matt Liston / Arena). Cod original, fără acțiuni externe, fără build KMB.*

## 1. Verdict executiv și distincție epistemică

- **`CERTIFIED` (exclusiv arhiva `#76`):** `Q = 889`, `325,266.92369466147` T taxat mediu, scor **`306.231705418 B`** (`S3 + Chien = 132,891.804150 T`, $R_0 = 1.1912604648115832$). Nu revendicăm niciun scor nou calificat și nicio economie netă (`net_saving: null`, `build: false`).
- **`VERIFIED` (rezultat structural pozitiv la nivel de cuvinte și porți izolate, `0` erori pe toate cohortele):**
  1. **Eliminarea completă a materializării lui $F_r$:** prin compoziția exactă de transformări fracționare (Möbius / matrice $2 \times 2$ peste $\mathbb{F}_{4096}[[z]]$) cu propagare exclusivă de proiecții trunchiate $(\hat{D} = D \bmod z^{2r_{\text{loc}}},\; \hat{Q} = Q \bmod z^{2r_{\text{loc}}-2})$ și reducere canonică de etalon $E' = \lfloor \hat{D}' E / z^{2a}\rfloor / \hat{D}$, rezolvăm direct ecuația copilului drept $(D v + z^2 Q u) E \equiv u \pmod{z^{2r}}$ pe toate cele **102,400** sindroame ponderate + **14** martori istorici + **631** cazuri dirijate (`0` erori, toate cele 19 tăieturi $m = 0..18$, salturi lungi, $Q_0=0$, $D_m=0$ și copii nuli), **fără a materializa vreodată $F_r \bmod z^{2r}$**. Pe toate cele `102,414` cazuri locale, ambele variante recursive (`base_r = 1` și `base_r = 2`) materializează **cel mult `3` cuvinte de tip $F$ simultan** (1 cuvânt ne-brut pe frunzele normale $r_{\text{loc}} = 1$, 2 pe frunzele $r_{\text{loc}} = 2$ cu anulare exactă a lui $D_1$, și 3 pe salturile interne de ordin $t = 1$). Inversa fără istoric $E = u / (D_1 v + z^2 Q_1 u) \bmod z^{2r}$ și restaurarea tuturor celor 70 de momente $S = N / A \bmod z^{70}$ trec cu `0` erori fără a forma $F_r$.
  2. **Trei primitive reversibile verificate exact pe porți (`ExactGateSim`, ambele sensuri, fază externă martor, ancile curate, `25,187,012` căi HMR verificate individual, `0` erori):**
     - **`G1_leaf2_lazy_lft`** ($r_{\text{loc}} = 2 \to 1 + 1$, anulare exactă a lui $D_1$, gardă coerentă $E_0 = 0$): **`103,301`** rânduri (`102,400 + 14 + 631 + 256` sintetice, acoperire **100%** fără excluderi), vârf **`Q = 883`** (`43` biți auxiliari), **`658` T dus / `646` T întors**, `172` biți HMR dus-întors (`17,767,772` căi HMR verificate).
     - **`G2_jet_merged_Dprime`** (proiecție fuzionată prin produse scurte pe inele de jeturi peste subcorpuri, cu anularea Clifford `0 T` la $z^1$): `L = 4` ($d = 2$, $\mathbb{F}_{16}$, HMR-șters) pe **`103,045`** rânduri, **`Q = 864`** (`24` aux.), **`198` T dus / `0` T întors** (economie **`-54` T / `-21.4%`** față de `252` T Vandermonde); `L = 6` ($d = 4$, $\mathbb{F}_{64}$, HMR-șters) pe **`103,045`** rânduri, **`Q = 888`** (`48` aux.), **`450` T dus / `0` T întors** (economie **`-138` T / `-23.5%`** față de `588` T Vandermonde), plus varianta unitară `0`-ancile (`Q = 840`, `450` T/sens pe `256` ținte murdare).
     - **`G3_dirty_DL_wrap`** ($a = 4, 2b = 8$, actualizare in-place $Y \leftarrow T_4 Y \oplus T_2 E_A \oplus T_3 E_B = E_{\text{num}}$ prin împrumutarea registrului murdar $D_L$): **`103,045`** rânduri, **`Q = 840`** (`0` aux.), **`3,948` T pe sens** (`94` produse $\mathbb{F}_{4096}$, restaurare exactă a $D_L$ și $N_L$).
  3. **Obstrucții finite exacte de rang afin binar** (măsurate pe **`2,398`** rânduri de greutate maximă $k = 35$ la joncțiunea internă $(m = 18, a = 9, b = 8)$): citirea afină simultană necesită cel puțin **`948` qubiți** pentru $(D_1, D', E_{<18}, E_{\ge 18})$, **`1,044` qubiți** pentru $(D_1, Q_1, D_L, N_L, E_{<18}, E_{\ge 18})$, **`1,176` qubiți** pentru proiecția `T-Proj` de adâncime 1 (depășind întreg intervalul `889..1150`) și **`1,272` qubiți** pentru $(D_1, Q_1, D', Q', E_{\ge 18})$.
- **`PROJECTED` (obstrucție tăioasă pe familia de arbori divide-et-impera LFT fără acces gratuit M1):**
  - Într-un model contrafactual ultra-optimist (`L0_opt_jet`), care oferă simultan gratuit (i) accesul la prefixul suprascris $E_{<2a}$, (ii) stocarea proiecțiilor $(\hat{D}', \hat{Q}')$ fără lărgirea lui $Q$ și (iii) cofactorii $(Q_L, P_L)$ fără `refresh(a)`, arborele LFT asimetric stânga-greu `(12 | 5)` atinge **`72,850` T** dus-întors la `(18, 17)` (`-6,670.1` T sub plafonul `79,520.054` T pentru `300 B` la `Q = 889`), iar amortizarea prin produse scurte pe inele de jeturi contribuie exact **`-1,290` T** dus-întors (`74,140` vs `72,850` T).
  - **Însă eliminarea ORICĂREIA DINTRE CELE TREI PRESUPUNERI DE TIP M1, luată SINGURĂ (păstrând celelalte două gratuite!), împinge copilul drept strict peste bugetul `79,520.054 T` (`300 B` la `Q = 889`):**
    1. **Ablation `A1` (doar recuperarea onestă a lui $E_{<2a}$):** `105,568` T (`A1a` cu wrap curat pt. $a \le 4$ + murdar pt. $a > 4$, **`+26,047.9` T** exces, **`+14,707.9` T** chiar creditând `merge(18,17)`) și `115,024` T (`A1b` murdar `0`-ancile, **`+35,503.9` T** exces).
    2. **Ablation `A2` (doar taxarea qubiților persistenți ai lui `T-Proj`):** pe întreg frontul Pareto (`Q = 889..1153`), excesul minim este **`+44,768.9` T** la `Q = 949` (`348.030 B`) și **`+52,471.9` T** la `Q = 889` (`349.401 B`); penalizarea pătratică $Q^2$ anulează orice câștig în T.
    3. **Ablation `A3` (doar taxarea `refresh(a)` pt. $Q_L, P_L$):** **`88,672` T** (`+9,151.9` T peste `79,520.054` T, `308.616 B` la `Q = 889`; chiar optimizând tăietura de rădăcină pe întreg frontul peste toate $m \in \{1..34\}$, minimul `A3` este `200,182` T = `313.582 B > 300 B` la `15+20`).
    4. **Modelul onest complet (`L1_honest`):** **`185,074` T** (`+105,553.9` T peste `79,520` T, `399.377 B`), iar varianta hibridă onestă (`L3_hyb_honest`) **colapsează integral la `TWIN(34)`** (`108,412` T, zero tăieturi LFT leneșe).
  - **Toate tăieturile $m \in \{1..34\}$ și toate cele `262` de lățimi `Q = 889..1150`:** niciun model onest (fără acces gratuit M1) nu coboară sub `300 B` la nicio combinație $(m, Q)$ (`min = 338.115 B` la `Q = 889`, tăietura `20+15`, chiar în modelul `twin_opt` care acordă încă gratuit $S_{\text{pref}}$; `min = 494.837 B` la `Q = 889`, tăietura `16+19`, în modelul complet onest `twin_honest`).

---

## 2. Teoria algebrică: compoziția transformărilor fracționare cu acțiune leneșă pe prefix

Lucrăm în $\mathbb{F}_{4096}[[z]]$ (caracteristică 2). Datele vii unice la intrarea copilului drept după tăietura stângă normală $m \le 18$ ($r = 35 - m$, $L = 2r$) sunt $(D = D_1, Q = Q_1, E)$ de dimensiuni $(m, m, 2r)$ cuvinte (`70` cuvinte = `840` qubiți, $D(0) = 1$ implicit). $N_1, P_1$, momentele originale $S$ și greutatea NU sunt gratuite.

### Teorema 1 (Compoziția LFT, păstrarea determinantului și unicitatea etalonului $\gamma = D$)
**Ipoteză.** Fie $G(z) = \begin{pmatrix} D(z) & 0 \\ z^2 Q(z) & 1 \end{pmatrix}$ cu $D(0) = 1$, $\det G = D$, astfel încât seria țintă implicită este $F_r = G \cdot E = \frac{D E}{1 + z^2 Q E} \pmod{z^{2r}}$. Fie $r = a + b$ ($1 \le a < r$) și fie $M_L = \begin{pmatrix} D_L & z^2 Q_L \\ N_L & z^2 P_L \end{pmatrix}$ convergentul normal de grad $a$ al prefixului $F_r \bmod z^{2a}$, cu $\det M_L = z^{2a}$ ($D_L P_L + N_L Q_L = z^{2a-2}$, $D_L(0) = 1$, $\deg N_L < a$, $\deg P_L < a - 1$).

**Demonstrație și concluzii.**
1. **Compoziția proiectivă și anularea lui $N_L, P_L$ pe coadă:** aplicând $M_L^T$ asupra lui $G \binom{E}{1}$ obținem
   $$M_L^T G \begin{pmatrix} E \\ 1 \end{pmatrix} = \begin{pmatrix} D' & N_L \\ z^2 Q' & z^2 P_L \end{pmatrix} \begin{pmatrix} E \\ 1 \end{pmatrix} = z^{2a} \begin{pmatrix} E_{\text{num}} \\ C_{\text{den}} \end{pmatrix},$$
   unde $D' = D D_L + z^2 Q N_L$ ($D'(0) = 1$, $\deg D' \le m + a$) și $Q' = D Q_L + z^2 Q P_L$ ($\deg Q' < m + a$). Deoarece $\deg N_L \le a - 1 < 2a$ și $\deg P_L \le a - 2 < 2a - 2$ (cu $P_L = 0$ pentru $a = 1$), $N_L$ și $P_L$ dispar identic din coeficienții de ordin $\ge 2a$ (respectiv $\ge 2a - 2$), iar:
   $$E_{\text{num}} = \left\lfloor \frac{D' E}{z^{2a}} \right\rfloor \pmod{z^{2b}}, \qquad C_{\text{den}} = \left\lfloor \frac{Q' E}{z^{2a-2}} \right\rfloor \pmod{z^{2b}}, \qquad E_{<2a} \equiv \frac{N_L}{D'} \pmod{z^{2a}}.$$
2. **Constrângerea exactă de determinant la joncțiune:** din $\det(M_L^T G) = z^{2a} D$ și inversarea matricei $2 \times 2$ în caracteristică 2 rezultă:
   $$D' C_{\text{den}} + z^2 Q' E_{\text{num}} = D \pmod{z^{2b}}, \qquad F_R = \frac{E_{\text{num}}}{C_{\text{den}}} = \frac{D' E_{\text{num}}}{D + z^2 Q' E_{\text{num}}} \pmod{z^{2b}}.$$
3. **Unicitatea etalonului $\gamma = D$:** dacă nu păstrăm al doilea canal $C_{\text{den}}$ (care ar adăuga $+2b$ cuvinte vii, exact ca în algoritmul `PM-Basis`), și nu acceptăm creșterea multiplicativă a intrării $G_{11}^{(d)} = D \cdot D^{(1)} \cdots D^{(d-1)}$ odată cu adâncimea $d$ (care sparge invariantul de 70 de cuvinte cu $+m$ cuvinte încă de la adâncimea 1), atunci **singura** rescalare $E' = E_{\text{num}} / \gamma$ ($\gamma(0) = 1$) care restaurează determinantul canonic $D' C' + z^2 Q' E' = 1$ și forma auto-similară $F_R = D' E' / (1 + z^2 Q' E')$ este $\gamma = D$:
   $$E' = \frac{E_{\text{num}}}{D} = \frac{\lfloor D' E / z^{2a}\rfloor}{D} \pmod{z^{2b}} = \frac{D' S + N'}{z^{2(m+a)}} \pmod{z^{2b}}. \quad \square$$

### Teorema 2 (Invarianța la proiecții trunchiate, anularea $D_1$ la $r_{\text{loc}} = 2$ și colapsul liniar pe salturi lungi)
1. **Proiecție trunchiată:** la orice subproblemă de grad local $r_{\text{loc}} = a + b$ (lungime $L = 2 r_{\text{loc}}$), înlocuirea lui $(D, Q)$ cu proiecțiile $(\hat{D} = D \bmod z^{2 r_{\text{loc}}},\; \hat{Q} = Q \bmod z^{2 r_{\text{loc}} - 2})$ și a lui $(D', Q')$ cu $\hat{D}' = (\hat{D} D_L + z^2 \hat{Q} N_L) \bmod z^{2 r_{\text{loc}}}$ și $\hat{Q}' = (\hat{D} Q_L + z^2 \hat{Q} P_L) \bmod z^{2b - 2}$ lasă **neschimbate identic** $E_{\text{num}}$, $E' = E_{\text{num}} / \hat{D} \bmod z^{2b}$ și $F_R \bmod z^{2b}$.
2. **Frunza $r_{\text{loc}} = 1$:** $F \bmod z^2 = E_0 + (E_1 \oplus D_1 E_0) z$ folosește **0 cuvinte din $Q$**, **1 produs $\mathbb{F}_{4096}$** și materializează **1 singur cuvânt de tip $F$** ($F_1$, deoarece $F_0 = E_0$).
3. **Anularea exactă a lui $D_1$ la $r_{\text{loc}} = 2$ ($a = 1, b = 1$):** pentru $E_0 \neq 0$, punând $\alpha = E_1 / E_0 \oplus D_1$, avem $\hat{D}'_1 = D_1 \oplus \alpha = E_1 / E_0$, iar în $F_R \bmod z^2 = (\hat{D}' / \hat{D}) E_{\text{num}} \bmod z^2 = (1 + (D_1 \oplus \hat{D}'_1) z) E_{\text{num}} \bmod z^2 = (1 + \alpha z) E_{\text{num}} \bmod z^2$, factorul $D_1$ **se anulează identic**. Frunza dublă necesită **0 împărțiri la $D$** și **0 cuvinte din $\hat{Q}'$**.
4. **Colapsul liniar pe salturi lungi:** dacă $\operatorname{ord}_z(E) = t \ge 1$ ($E = z^t \tilde{E}$, salt minimal $k = t + 1$), atunci $z^2 Q E^2 = z^{2t+2} Q \tilde{E}^2 \equiv 0 \pmod{z^{2k}}$, deci
   $$F_r \bmod z^{2k} = \frac{D E}{1 + z^2 Q E} \bmod z^{2k} = D E \bmod z^{2k}.$$
   Neliniaritatea Möbius **dispare complet** pe orice salt $k = t + 1$; se calculează numai cei $k + 1$ coeficienți nenuli ai produsului liniar $D E \bmod z^{2k}$. $\square$

### Teorema 3 (Inversa fără istoric, fără materializarea lui $F_r$)
Date fiind numai ieșirea $(u = N_2, v = D_2)$ și $(D_1, Q_1)$, polinomul $A = D_1 v + z^2 Q_1 u$ satisface $A(0) = 1$ și $A E \equiv u \pmod{z^{2r}}$. Rezultă $E = u / A \bmod z^{2r}$ (o singură împărțire triunghiulară Toeplitz, **fără** a forma $F_r$ sau involuția $M_{z^2 Q}$), iar perechea unită $(N, A)$ reface toate cele 70 de momente prin $S = N / A \bmod z^{70}$ fără istoric de intrare. $\square$

### Teorema 4 (Descompunerea pe blocuri pentru $E_{\text{num}}$ și buffer-ul împrumutat murdar $D_L$)
Deoarece $D' E_{<2a} \equiv N_L \pmod{z^{2a}}$ cu $\deg N_L < a$, partiționând matricea Toeplitz inferioară $T(D')$ pe blocuri $(a, a, 2b)$ și scriind $E_{<2a} = (E_A, E_B)$, rezultă:
$$E_A = T_0^{-1} N_L, \qquad E_B = T_0^{-1} (T_1 E_A), \qquad E_{\text{num}} = T_4 E_{\text{hi}} \oplus T_2 E_A \oplus T_3 E_B.$$
Când $(D', D_L, N_L, E_{\text{hi}})$ sunt vii și disjuncte, $E_A$ suprascrie $N_L$ in-place ($a$ cuvinte), iar $T_3 E_B$ poate fi acumulat în $Y = E_{\text{hi}}$ cu **0 qubiți auxiliari** folosind $D_L$ ca buffer murdar:
$$Y \leftarrow Y \oplus T_3 D_L, \quad D_L \leftarrow T_0^{-1}(T_0 D_L \oplus T_1 E_A) = D_L \oplus E_B, \quad Y \leftarrow Y \oplus T_3(D_L \oplus E_B),$$
urmat de restaurarea exactă a lui $D_L$ și $N_L$. Costul exact este $\mathrm{tri}(2b) + 6\,\mathrm{tri}(a) + 2(2a - 1) + 3(a + 2b - 1)$ produse $\mathbb{F}_{4096}$ pe sens (sau $4\,\mathrm{tri}(a) + (2a - 1) + 2(a + 2b - 1)$ produse pentru împachetare dacă $a \le b_{\text{sp}}$ încape în cuvinte curate cu ștergere HMR în `0 T`). $\square$

### Contabilitatea explicită a cuvintelor de tip $F$, a tampoanelor și a rutării (`VERIFIED` pe `102,414 + 631`)
În [check.py](check.py) (rezultate deterministe în [receipt.json](receipt.json)):
- **Cohorta locală (`102,400` ponderate + `14` istorice, tăieturi `{18: 102,376, 17: 38}`):**
  - `base_r = 1`: **`max_F_words_simultaneous = 3`** (`1,495,424` apeluri de frunză, `1,393,010` joncțiuni normale, `230,068` subcopii nuli, `302` salturi interne, `0` erori).
  - `base_r = 2`: **`max_F_words_simultaneous = 3`** (`750,553` apeluri `leaf2`, `102,568` apeluri `leaf1`, `750,707` joncțiuni normale, `108,250` cazuri `e0=0` la `leaf2`, `122,120` subcopii nuli, `0` erori).
  - Amprente SHA-256 identice între `base_r = 1`, `base_r = 2` și referințele `sh.right_reference` / `sh.whole_reference`: `U_sha256 = 24cc96134335d10e6ca8d2f8a71ca3bd0d75062b95174b8141248dbebd6aebf6`, `V_sha256 = faa6f1cc701d9097b8c37eaab2129ed333e375672b3b6fd233893d65ed8a5f65`, `DN_sha256 = 817bec172c630f385c0192d63c34753dfb8e1d8702eba9dfbc7135d1aff4dbd1`.
  - Invarianții de determinant ($D' C_{\text{den}} + z^2 Q' E_{\text{num}} = D$, $D' C' + z^2 Q' E' = 1$), reconstrucția $E_{<2a} = N_L / D'$ și descompunerea pe blocuri $E_{\text{num}} = T_4 E_{\text{hi}} \oplus T_2 E_A \oplus T_3 E_B$ sunt verificate pe lotul 0, pe cei 14 martori istorici și pe toate cele 631 de cazuri dirijate (`0` erori).
- **Cohorta dirijată (`631` cazuri, toate cele 19 tăieturi $m = 0..18$, incluzând `154` cazuri $m = 0$ netăiate):** `0` erori pentru ambele sensuri și ambele `base_r`; `max_F_words_simultaneous = 36` apare exclusiv pe cazurile dirijate netăiate $m = 0$ cu un singur salt de grad `35` (produs liniar $D E$, zero neliniaritate Möbius).
- **Tampoane de înlocuire și rutare pivoți:** la nivel de cuvinte, toate tăieturile adaptive și salturile sunt rutate explicit; la nivel de porți, rutarea coerentă a gradelor interne $(a, b, k_{\text{jump}})$ și izomorfismul in-place `S0 <-> S_mid` rămân neimplementate (costul cuantic global și HMR-ul complet sunt marcate `null` în [handoff.json](handoff.json)).

---

## 3. Obstrucții tăioase de rang afin, durată de viață și lățime (`VERIFIED` + `PROJECTED`)

### Teorema 5 (Obstrucții finite de rang afin binar la joncțiunea internă $(m = 18, a = 9, b = 8)$)
Pe toate cele **`2,398`** de rânduri cu $(m = 18, a = 9)$ din felia de greutate maximă $k = 35$ (`S.npy[100000:102400]`), orice stare din care vectorul indicat poate fi citit simultan prin funcții afine fixe pe biți necesită cel puțin numărul de qubiți din coloana `Rang afin binar`:

| Stare simultană de joncțiune la $(m = 18, a = 9, b = 8)$ | Cuvinte | Biți max. | Rang afin (`VERIFIED`) | Deficit vs `Q=889` | Deficit vs `Q=960` | Deficit vs `Q=1150` | Semnificație |
|---|---:|---:|---:|---:|---:|---:|---|
| `(D_1, D', E_{<18}, E_{\ge 18})` | 79 | 948 | **948** | **+59** | -12 | -202 | Imposibilă evaluarea $E' = \lfloor D' E / z^{18}\rfloor / D_1$ dintr-o trecere la `Q=889` |
| `(D_1, Q_1, D_L, N_L, E_{<18}, E_{\ge 18})` | 88 | 1,056 | **1,044** | **+155** | **+84** | -106 | $E_0 = N_{L,0}$ (12 biți); toate celelalte 87 cuvinte sunt afine-independente |
| `T-Proj` adâncime 1: `(D_1, Q_1, \hat{D}'_{1..15}, \hat{Q}'_{0..13}, D_L, N_L, E_{\ge 18})` | 99 | 1,188 | **1,176** | **+287** | **+216** | **+26** | $D'_1 = D_{1,1} \oplus D_{L,1}$ (12 biți); **depășește întreg intervalul `889..1150`!** |
| `(D_1, Q_1, D', Q', E_{\ge 18})` | 106 | 1,272 | **1,272** | **+383** | **+312** | **+122** | Reținerea simultană a vechiului și noului $(D, Q)$ depășește `1150` |
| `S_mid` fără $U$: `(D', D_L, N_L, E_B, E_{\ge 18})` | 70 | 840 | **840** | -49 | -120 | -310 | Încape în `840 Q`, dar impune buffer murdar $D_L$ (`G3`) sau eliberarea lui $U$ |

### Dihotomia fizică (fără acces gratuit M1)
1. **Peretele A (`T-Absorb`, rămânând la `Q = 889`):** pentru a păstra cadrul de 70 de cuvinte fără tampoane persistente suplimentare, fiecare joncțiune trebuie (a) să recupereze $E_{<2a}$ suprascris de subcopilul stâng (prin `G3` murdar sau curat pentru $a \le b_{\text{sp}}$), (b) să obțină $(Q_L, P_L)$ prin `refresh(a)` și (c) să rescrie in-place `S0 <-> S_mid <-> S1` + `merge(m, a)`.
2. **Peretele B (`T-Proj`, propagând doar proiecții trunchiate $(\hat{D}' \bmod z^{2b}, \hat{Q}' \bmod z^{2b-2})$):** fiecare ramură dreaptă cu $b \ge 2$ necesită $4b - 3$ cuvinte persistente suplimentare (`+12(4b - 3)` qubiți) pe durata execuției subcopilului drept (doar $b = 1$ folosește `0` cuvinte persistente datorită anulării $D_1$). Constrângerea `cap_w = 0` (`Q = 889`) forțează un pieptene stâng cu cost quadratic (`131,992 T`), iar lărgirea lui $Q$ pierde $\approx 6,700$ T/cuvânt din plafonul $300\text{B}/(R_0 Q^2)$, agravând deficitul.

---

## 4. Verificare exactă pe porți a primitivelor critice (`VERIFIED`)

Toate cele cinci configurări de circuite au fost simulate bit-cu-bit în `TestSim / ExactGateSim` (`base_live = 840`, ambele sensuri, sondă externă de fază `Z_IF`, ancile curate la ieșire, **`25,187,012`** căi HMR verificate individual, **`0`** erori de valoare, **`0`** erori de fază, **`0`** erori HMR):

| Circuit verificat (`ExactGateSim`) | Cohorte verificate | `peak_Q` (`aux`) | `fwd T` | `ret T` | Comparație / Rol | Biți HMR (căi verificate) |
|---|---|---:|---:|---:|---|---:|
| **`G1_leaf2_lazy_lft`** ($r_{\text{loc}}=2$, anulare $D_1$, gardă $E_0=0$) | `102,400 + 14 + 631 + 256` (`103,301`, `523` cu $E_0=0$) | **883** (`43`) | **658** | **646** | Zero $F_4$, zero $1/D$, zero $\hat{Q}'$ | `172` (`17,767,772`) |
| **`G2_jet_merged_Dprime` (`L=4`, $d=2$, $\mathbb{F}_{16}$, HMR)** | `102,400 + 14 + 631` (`103,045`) | **864** (`24`) | **198** | **0** | vs `252` T Vdm (**`-54 T`, `-21.4%`**) | `24` (`2,473,080`) |
| **`G2_jet_merged_Dprime` (`L=6`, $d=4$, $\mathbb{F}_{64}$, HMR)** | `102,400 + 14 + 631` (`103,045`) | **888** (`48`) | **450** | **0** | vs `588` T Vdm (**`-138 T`, `-23.5%`**) | `48` (`4,946,160`) |
| **`G2_jet_merged_Dprime` (`L=6`, $d=4$, unitar `0`-ancile)** | `256` sintetice (ținte murdare) | **840** (`0`) | **450** | **450** | vs `588` T Vdm (**`-138 T/dir`**) | `0` (`0`) |
| **`G3_dirty_DL_wrap`** ($a=4, 2b=8$, buffer murdar $D_L$) | `102,400 + 14 + 631` (`103,045`) | **840** (`0`) | **3,948** | **3,948** | Exact `94` prod. $\mathbb{F}_{4096}$, `0` aux. | `0` (`0`) |

*(Notă `G1`: sensul de retur este cu `12` T mai ieftin decât turul — `646` vs `658` T — deoarece masca de anulare $z \cdot E_1$ din tur devine o plată Clifford `0 T` prin `CZ_IF` în ștergerea HMR din retur. `G1` acoperă 100% din cazuri fără excluderi, incluzând toate cele `523` de instanțe $E_0 = 0$ întâlnite în cohortele locale, dirijate și sintetice.)*

---

## 5. Modelul de cost și durată de viață: `18+17` vs tăieturi alternative și `Q = 889..1150` (`PROJECTED`)

### 5.1. Copilul drept `(m = 18, r = 17)` la `Q = 889`: ablația pe câte o singură presupunere M1

La `Q = 889`, păstrând stânga (`62,220 T`) și restul rădăcinii (`44,016 T`), plafonul combinat pentru `E <-> F` + copilul drept este strict sub **`79,520.054 T`** pentru `300 B` și **`68,898.459 T`** pentru `290 B`. Creditând suplimentar și fuziunea de la rădăcină `merge(18, 17) = 11,340 T` (credit disjunct pentru producerea părintelui complet), plafonul devine **`90,860.054 T`**:

| Model copil drept `(18, 17)` la `Q = 889` | Ce taxează / ce presupune gratuit | `1-way T` | `2-way T` | Exces vs `79,520` (`300 B`) | Exces vs `90,860` (`+merge`) | Scor `Q=889` (`B`) | Arbore optim la vârf |
|---|---|---:|---:|---:|---:|---:|---|
| **`L0_opt_vdm`** (contrafactual) | Gratuit simultan: $E_{<2a}$, $Q_L/P_L$, stocare $(\hat{D}', \hat{Q}')$; Vandermonde | 37,070 | 74,140 | -5,380.1 | -16,720.1 | 294.935 | `(12 | 5)` |
| **`L0_opt_jet`** (contrafactual) | Idem + produse scurte pe jeturi (`-1,290 T` amortizare) | 36,425 | 72,850 | -6,670.1 | -18,010.1 | 293.720 | `(12 | 5)` |
| **`L3_hyb_opt_jet`** (contrafactual) | Idem + comutare opțională la `TWIN(2r)` | 36,425 | 72,850 | -6,670.1 | -18,010.1 | 293.720 | `(12 | 5)` |
| **`A1a_clean_wrap_only_b4`** (ablație 1a) | **Doar** recuperarea onestă a lui $E_{<2a}$ (curat $a \le 4$, murdar $a > 4$) | 52,784 | **105,568** | **+26,047.9** | **+14,707.9** | **324.524** | `(8 | 9)` |
| **`A1b_dirty_wrap_only`** (ablație 1b) | **Doar** recuperarea `0`-ancile `G3` a lui $E_{<2a}$ | 57,512 | **115,024** | **+35,503.9** | **+24,163.9** | **333.426** | `(8 | 9)` |
| **`A3_refresh_only`** (ablație 3) | **Doar** `refresh(a)` pt. $(Q_L, P_L)$ (încă gratuit $E_{<2a}$ & stocare!) | 44,336 | **88,672** | **+9,151.9** | -2,188.1 | **308.616** | `(9 | 8)` |
| **`L1_honest_clean_wrap_absorb_b4`** | Onest in-place `Q=889`: wrap curat/murdar + `refresh(a)` + `merge(m, a)` | 92,537 | **185,074** | **+105,553.9** | **+94,213.9** | **399.377** | `(7 | 10)` |
| **`L1_honest_dirty_wrap_absorb`** | Onest in-place `0`-ancile (`G3` + `refresh(a)` + `merge(m, a)`) | 96,821 | **193,642** | **+114,121.9** | **+102,781.9** | **407.443** | `(7 | 10)` |
| **`L3_hyb_honest_b4`** | Onest + comutare opțională la `TWIN(2r)` | 54,206 | **108,412** | **+28,891.9** | **+17,551.9** | **327.201** | **`TWIN(34)`** |

**Interpretare structurală:**
- În `L0`, optimul este arborele asimetric stânga-greu **`(12 | 5)`** (`12 -> 8+4`, `8 -> 5+3`, `5 -> 3+2`, `3 -> 2+1`), deoarece ramura stângă feliază gratuit prefixul lui $(D, Q)$, pe când ramura dreaptă plătește tranziția completă.
- Amortizarea prin produse scurte pe inele de jeturi (`G2`) + anularea $z^1$ economisește exact **`1,290` T** dus-întors în `L0` (`-1.74%`) — utilă local (`-21.4%..-23.5%` pe proiecția $\hat{D}'$), dar insuficientă cu peste un ordin de mărime pentru a absorbi costurile reale de durată de viață.
- Notă de precizie asupra `A3_refresh_only`: acesta depășește bugetul copilului drept `79,520 T` cu `+9,151.9 T` (`308.616 B`) și plafonul `290 B` cu `+19,773.5 T`; coboară sub `90,860 T` doar dacă îi acordăm simultan gratuit accesul la $E_{<2a}$, gratuit stocarea tampoanelor $(\hat{D}', \hat{Q}')$ ȘI creditul întregului `merge(18, 17)` (iar pe întreg frontul peste toate $m = 1..34$ rămâne strict `>= 313.582 B > 300 B`).
- În varianta hibridă onestă `L3_hyb_honest_b4`, DP-ul **respinge complet** divizarea LFT și colapsează la `TWIN(34)`!

### 5.2. Frontul Pareto al lui `T-Proj` (`A2`: taxarea exclusivă a qubiților persistenți ai proiecțiilor)

Chiar acordând gratuit și $E_{<2a}$ și $(Q_L, P_L)$, taxarea exclusivă a celor $4b - 3$ cuvinte persistente pe ramurile drepte ($b \ge 2$) generează frontul Pareto de mai jos (toate punctele rămân cu **`>= +44,768.9` T** peste plafonul copilului drept):

| Vârf tampoane `T-Proj` | `Q` minim | `2-way` copil drept (`T`) | Plafon întreg front `DN` (`T`) | Plafon copil drept (`T`) | Exces copil drept (`T`) | Scor proiectat (`B`) | Structură ramuri drepte |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0` cuv. | **889** | 131,992 | 185,756.1 | 79,520.1 | **+52,471.9** | **349.401** | Pieptene stâng ($b = 1$, anulare $D_1$) |
| `5` cuv. | **949** | 85,270 | 146,737.1 | 40,501.1 | **+44,768.9** | **348.030** | Ramuri $b \le 2$ (`+5` cuv.) |
| `9` cuv. | **997** | 76,090 | 120,460.1 | 14,224.1 | **+61,865.9** | **373.257** | Ramuri $b \le 3$ (`+9` cuv.) |
| `13` cuv. | **1,045** | 74,104 | 97,720.2 | -8,515.8 | **+82,619.8** | **407.479** | Ramuri $b \le 4$ (`+13` cuv.) |
| `18` cuv. | **1,105** | 73,660 | 73,356.3 | -32,879.7 | **+106,539.7** | **454.968** | Ramuri $b \le 4$ imbricate (`+18` cuv.) |
| `22` cuv. | **1,153** | 72,850 | 56,541.3 | -49,694.7 | **+122,544.7** | **494.071** | Arbore optim `(12 | 5)` (`+22` cuv.) |

### 5.3. Comparația `18+17` vs tăieturi alternative ($m \in \{1..34\}$) la `Q = 889` și pe toate cele `262` lățimi `Q = 889..1150`

Folosind costul exact cu tăietură fixă `twin(2r, m)` (`26,040` T/dir la `L=34, m=18`, mai favorabil decât `30,162` T/dir cu rotații și control `17/18`, întărind concluzia negativă) și fără accesul ilegal M1 la `C` sau `hold` când $m + 4 > b_{\text{sp}}$:

| Tăietură $m + r$ (`Q = 889`, `b = 4`, plafon front `185,756.1 T`) | `twin_opt` (`T` / `B`) | `L0_opt` (`T` / `B`, contrafactual) | `A1a_clean_wrap` (`T` / `B`) | `A3_refresh` (`T` / `B`) | `L1_honest` (`T` / `B`) |
|---|---:|---:|---:|---:|---:|
| `4 + 31` | 354,424 (`458.80 B`) | 176,638 (`291.42 B`) | 270,958 (`380.22 B`) | 228,856 (`340.58 B`) | 393,166 (`495.27 B`) |
| `9 + 26` (optim `L0_opt`) | 289,660 (`397.82 B`) | **169,576 (`284.77 B`)** | 242,290 (`353.23 B`) | 208,480 (`321.39 B`) | 349,648 (`454.30 B`) |
| `12 + 23` | 259,924 (`369.83 B`) | 170,494 (`285.63 B`) | 229,942 (`341.60 B`) | 201,970 (`315.27 B`) | 330,622 (`436.39 B`) |
| `15 + 20` (optim `A3_refresh`) | 240,940 (`351.95 B`) | 176,824 (`291.59 B`) | 222,976 (`335.04 B`) | **200,182 (`313.58 B`)** | 307,690 (`414.80 B`) |
| **`18 + 17` (referință consiliu)** | **228,508 (`340.25 B`)** | **186,478 (`300.68 B`)** | **219,196 (`331.48 B`)** | **202,300 (`315.58 B`)** | **298,702 (`406.34 B`)** |
| `19 + 16` (optim `A1a_clean_wrap`) | 227,080 (`338.91 B`) | 190,984 (`304.92 B`) | **218,848 (`331.16 B`)** | 204,568 (`317.71 B`) | 290,212 (`398.34 B`) |
| `20 + 15` (optim `twin_opt`) | **226,240 (`338.11 B`)** | 195,922 (`309.57 B`) | 221,290 (`333.45 B`) | 207,682 (`320.64 B`) | 291,262 (`399.33 B`) |
| `23 + 12` (optim `L1_honest`) | 229,180 (`340.88 B`) | 213,556 (`326.17 B`) | 229,738 (`341.41 B`) | 221,092 (`333.27 B`) | **280,846 (`389.53 B`)** |
| `28 + 7` | 257,152 (`367.22 B`) | 253,348 (`363.64 B`) | 257,830 (`367.86 B`) | 255,310 (`365.48 B`) | 290,254 (`398.38 B`) |

Eșantion din baleiajul complet peste toate cele **`262` de lățimi `Q = 889..1150`** (optimul global al fiecărui model este atins la **`Q = 889`**; **niciun model onest nu atinge `< 300 B` la nicio lățime**):

| `Q` (`b_sp`) | Plafon front `DN` (`T`) | `twin_opt` (`top`, `T`, `B`) | `twin_18+17` (`T`, `B`) | `twin_honest` (`top`, `T`, `B`) | `lft_A1a` `18+17` (`B`) | `lft_L1` `18+17` (`B`) |
|---:|---:|---|---:|---|---:|---:|
| **889** (`4`) | 185,756.1 | `R20`, `226,240` (**`338.115 B`**) | `228,508` (`340.250 B`) | `R16`, `392,704` (**`494.837 B`**) | **`331.483 B`** | **`406.336 B`** |
| **900** (`5`) | 178,014.5 | `R20`, `226,240` (`346.534 B`) | `228,508` (`348.722 B`) | `R16`, `392,704` (`507.158 B`) | `339.135 B` | `415.151 B` |
| **924** (`7`) | 162,073.3 | `R21`, `221,704` (`360.649 B`) | `224,896` (`363.895 B`) | `R16`, `387,778` (`529.557 B`) | `351.483 B` | `431.272 B` |
| **960** (`10`) | 140,365.7 | `R20`, `211,456` (`378.048 B`) | `213,388` (`380.169 B`) | `R15`, `375,838` (`558.517 B`) | `369.840 B` | `458.240 B` |
| **1,008** (`14`) | 114,960.8 | `R20`, `197,764` (`400.225 B`) | `198,688` (`401.343 B`) | `R17`, `352,666` (`587.718 B`) | `399.513 B` | `496.974 B` |
| **1,056** (`18`) | 92,940.8 | `R20`, `180,964` (`416.932 B`) | `182,476` (`418.940 B`) | `R16`, `347,008` (`637.507 B`) | `425.301 B` | `532.265 B` |
| **1,104** (`22`) | 73,730.1 | `H18`, `175,336` (`447.524 B`) | `175,336` (`447.524 B`) | `H18`, `313,420` (`648.012 B`) | `464.355 B` | `581.264 B` |
| **1,150** (`25`) | 57,531.0 | `H21`, `153,244` (`450.790 B`) | `173,656` (`482.948 B`) | `H21`, `299,992` (`681.983 B`) | `503.858 B` | `630.712 B` |

**Concluzii privind tăieturile alternative:** `18+17` nu este punctul slab al arhitecturii — mutarea tăieturii la `20+15` (optim `twin_opt`, `-2,268 T`), `19+16` (optim `A1a`, `-348 T`), `15+20` (optim `A3`, `-2,118 T`), `16+19` (optim `twin_honest`, `-2,688 T`) sau `23+12` (optim `L1_honest`, `-17,856 T`) lasă toate modelele oneste cu `+14k..+207k T` deasupra bugetului `300 B`.

---

## 6. Limitări explicite, artefacte livrate și reproducere

- **Excluderi explicite:** (1) Nu a fost sintetizat un circuit complet `S <-> (D, N)` și nici rutarea coerentă a tăieturilor adaptive sau a salturilor interne; (2) transformarea in-place `S0 <-> S_mid` nu are circuit de porți fără ancile; (3) nicio economie netă față de `#76` nu este revendicată (`net_saving: null`, `build: false`); (4) rezultatul negativ privește strict familia de arbori divide-et-impera prin compoziție de transformări fracționare cu acțiune leneșă pe prefix și nu exclude alte paradigme de decodare care evită tăieturile Padé recursive.
- **Artefacte în `neon_tree`:**
  - [check.py](check.py) (unic punct de intrare `main`)
  - [receipt.json](receipt.json) (determinist, SHA-256 `828b6127d5493f0c176457ec78d85f73794c8402cb925415e620250aafc941b4`, `GUARD peak_RSS_bytes = 169,947,136 B << 400 MB`, `144.907 s`)
  - [handoff.json](handoff.json) (SHA-256 `423a4cf5095348ce373bc4de0e68f88cfc94ce1ba18bf1ef35beef023157bd09`)
  - [REPORT.md](REPORT.md)
- **Reproducere deterministă (PowerShell, CPU-only, limita guard `< 400 MB`):**

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\neon_tree'; $env:TMP=$env:TEMP=$PWD.Path; pwsh -NoProfile -Command "`$env:CUDA_VISIBLE_DEVICES=''; python -I -B ..\guard.py check.py"
~~~
