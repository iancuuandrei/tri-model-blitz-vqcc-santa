<!-- SPDX-License-Identifier: Apache-2.0 -->
# Eliminarea seriei $F_r$ prin automat scară adaptiv la rang și defect (`neon_defects`)

*Cercetare originală Apache-2.0 pentru benchmark-ul fix Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F}_{4096}$ (caracteristică 2). Importă exclusiv în citire [shared.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/shared.py) și modulele rundei anterioare (păstrând creditele upstream Apache-2.0 din [NOTICE](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/NOTICE): Syed Asad Ali, Matt Liston, James Barlow, contribuitori Arena/Council). Fără KMB, fără verificator de competiție, fără build.*

---

## 1. Verdict executiv și distincție epistemică (`build: false`, `net_saving: null`)

- **`CERTIFIED`:** exclusiv arhiva `#76` din runda precedentă (`Q = 889`, `325.266,923695 T` taxat, scor **`306,231705418 B`**, din care `S3 + scanare = 132.891,804150 T`). Niciun scor nou sau reducere globală față de `#76` nu este revendicată.
- **`VERIFIED` (structură algebrică, 6 contraexemple dure și 4 circuite exacte pe porți la `Q <= 889`):**
  1. **Rezolvarea exactă fără $F_r$ în cadru fix de 70 de cuvinte (`0` cuvinte $F_r$ calculate sau stocate):** am derivat și verificat automatul scară adaptiv la rang și salt $(D, Q, E) \mapsto (D', Q', E')$ cu pas arbitrar $d = 1 + \operatorname{ord}_z(E) \in \{1, \dots, 35\}$ în cadrul fix de 70 de cuvinte (`840 Q`) + 6 biți `j_reg` ($j = t - m$), care nu presupune niciodată rang Hankel plin, operează direct pe $(D, Q, E)$, oprește exact la rangul real $k = m + d_2$, și șterge `j_reg` exclusiv din ieșirea finală $(D_{\text{tot}}, Q_{\text{tot}})$. Inversa fără istoric pornește **exclusiv** din cele 70 de cuvinte $(D_{\text{tot}}, Q_{\text{tot}})$ (fără tăietură, fără deficit, fără bandă) și recuperează exact atât $(m_{\text{cut}}, D_1, Q_1, E)$, cât și toate cele 70 de momente $S[0..69]$. Verificat cu **0 erori** pe toate cele **103.078 de cazuri** (**102.400** ponderate + **14** istorice + **631** `shared.directed()` + **33** martori `neon_cuts`, incluzând **toate cele 339 de cazuri dirijate anterior neacoperite** cu $m \le 16$ și salturi $d \le 35$).
  2. **Criterii exacte de oprire și extracție/ștergere a etichetelor exclusiv din ieșire (`0` violări pe 103.078 cazuri) + 6 contraexemple dure (`VERIFIED`):**
     - Oprire pe $E$: $E_{<r} = 0 \iff E_{<2r} = 0$ pe pondere $\le 35$ (`1.439.447` verificări, 0 violări; **CE1a/CE1b** falsifică atât oprirea sub $r$ cuvinte, cât și absența promisiunii $k \le 35$ printr-un sindrom RS valid de pondere 36 cu $E_{0..16}=0, E_{17}=1$).
     - Certificare la rang real $d_2$: $(D v + z^2 Q u) E \equiv u \pmod{z^{r + d_2}} \iff \pmod{z^{2r}}$ (**CE2**: 17 martori RS valizi pentru fiecare $d_2 \in \{0, \dots, 16\}$ care satisfac $\bmod z^{r+d_2-1}$ și eșuează exact la $z^{r+d_2-1}$).
     - Orizontul fără $Q$: $F_r \equiv D E \pmod{z^{2g+2}}$ pentru $g = \operatorname{ord}_z(E)$ (**CE3**: rupt pe `102.370 / 102.400` cazuri ponderate, inclusiv unicul caz real $d_2 = 1$ unde omiterea lui $Q$ eșuează imediat la $z^2$).
     - Invariant de capăt Bézout $(D_k, Q_{k-1}) \neq (0, 0)$, $(D_1[m], Q_1[m-1]) \neq (0, 0)$ și $(v[d_2], u[d_2-1]) \neq (0, 0)$ (`0` violări pe 103.078 cazuri; **CE4**: citirea rangului dintr-un singur polinom eșuează pe cazuri reale ponderate: `D1[m]=0` de 26×, `Q1[m-1]=0` de 28×, `v[d2]=0` de 26× ponderate / 31× dirijate, `u[d2-1]=0` de 23× / 29×, `Qtot[k-1]=0` de 19×, plus un sindrom rațional de grad 35 cu `Dtot[35]=0, Qtot[34]=1`).
     - **CE5a/CE5b (coliziuni în 70 de cuvinte fără etichetă de tăietură):** pereche explicită de două sindroame **RS valide** de pondere 19 ($m = 18$ vs. $m = 17$) cu același vector de 70 de cuvinte în cadrul `[Q | E | rev(D)]` al lui [align.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/align.py), plus coliziune pentru ieșirea nefuzionată `[Q | u[j..r-1] | v[1..r] | rev(D)]`.
     - **CE6:** două sindroame RS valide de pondere 20 cu aceeași mască de suport de 70 de cuvinte în $(D_{\text{tot}}, Q_{\text{tot}})$ (toate 40 cuvinte active nenule, deficit 15), dar tăieturi diferite ($m = 18$ vs. $m = 17$) — exclud citirea locală a tăieturii $m$ doar din suportul ieșirii fuzionate.
  3. **Patru circuite reversibile compilate și verificate poartă-cu-poartă în `ExactGateSim` (`peak_Q <= 889`, ambele sensuri, fază externă, ancile curate, `1.245.384.364` semne HMR verificate individual, `0` erori):**
     - **Gate 1 (`output_deficit_tag`, `Q = 889`, `2.089 T/sens`, toate `103.078` cazurile):** extrage și șterge cei 6 biți ai deficitului $a = 35 - k$ exclusiv din ieșirea $(D_{\text{tot}}, Q_{\text{tot}})$ de 70 de cuvinte fără umplere fără factori multipli.
     - **Gate 2 (`coherent_staircase_step_m18`, `Q = 883`, `18.472 / 18.442 T`, `102.789` cazuri):** pas coerent complet fără $F_r$ la $m = 18 \to 19$ cu gardă locală `[E_0 == 0]` decomputată la `|0>` prin `[Q'_0 == 0]` (`0` biți vii de control).
     - **Gate 3 (`coherent_jump2_lookahead_m17`, `Q = 889`, `19.912 / 19.852 T`, `206` cazuri):** pas coerent look-ahead $d = 2$ fără $F_r$ la $m = 17 \to 19$ cu gardă locală `[E_1 == 0]` decomputată la `|0>` prin `[Q'_1 == 0]`.
     - **Gate 4 (`prefix_stopping_probe_E`, `Q = 873..888`, `390 T/sens` la $m=18$, `413 T/sens` la $m=17$, toate `103.078` cazurile inclusiv cele 339 cazuri cu $m \le 16$):** sondă coerentă de oprire pe prefixul $E_{0..r-1}$ (economie exactă de 50% față de testarea celor $2r$ cuvinte).
- **`PROJECTED` (rezultat negativ delimitat pentru `< 300 B` pe toate cele 262 de lățimi `Q = 889..1150`):**
  - Chiar **podeaua pură a Etapei B fără gardă** (numai aplicațiile triunghiulare `D' * E` și `/ D`, acordând gratuit Stage A, Stage C, inversările, transporturile, gărzile și salturile!) costă **`156.912 T`** dus–întors (`362,19 B` la `Q = 889`), depășind bugetul `300 B` de **`79.520,054 T`** (Credit A: `E <-> F_r` + copil drept) și chiar **`90.860,054 T`** (Credit B: `+ merge(18, 17)`).
  - **Programare coerentă vs. ramificare liberă ponderată:** ramificarea liberă ponderată iluzorie (`S0`, oprire timpurie gratuită la media `mean_d2 = 13,045`) dă **`273.308,79 T`** (`471,77 B`), în timp ce o programare coerentă reală crește la **`387.084 T`** (`S1`, `1,416×`, doar $d = 1$, incompletă), **`462.366 T`** (`S2b`, `1,692×`, $d \in \{1, 2\}$ cu Etapa B partajată), și **`>= 580.698 T`** (`S3`, `2,125×`, look-ahead complet $d \le 35$).
  - **DP hibrid pe blocuri parțiale de $F_r$ (`0..20` cuvinte $F_r$ stocate) și syzygie directă `(G, H)`:** niciun blocaj parțial $1 \le s_{\max} \le 17$ nu coboară sub `106.144 T` (optimist cu buffer gratuit de `32` cuvinte, încă `+15.284 T` peste Credit B la `Q = 889`), iar calea directă `(G, H) = (DE, 1 + z^2 Q E)` lovește peretele de lățime `Q >= 1.224 > 1.150` și pierde 4 cuvinte de informație dacă suprascrie `(D, Q, E)`.

---

## 2. Automatul scară exact fără $F_r$ și cadrul fix de 70 de cuvinte

Pornim de la ecuația copilului drept peste $\mathbb{F}_{4096}[z]/(z^{2r})$ ($r = 35 - m$, $L = 2r$, $D(0) = 1$, $\deg D \le m$, $\deg Q < m$):
$$(D v + z^2 Q u) E \equiv u \pmod{z^{2r}}, \qquad \deg u < r,\ \deg v \le r,\ v(0) = 1.$$

### Teorema 1 (Reducerea exactă pe pas adaptiv $d = g + 1$ fără calculul lui $F_r$)
*Ipoteză:* $(D, Q, E)$ provine dintr-un sindrom rațional de grad McMillan $k \le 35$ la un indice normal $m \le 35$, cu $E \not\equiv 0 \pmod{z^{2r}}$. Fie $g = \operatorname{ord}_z(E) \ge 0$, $d = g + 1 \le r$, $E(z) = z^g \tilde{E}(z)$ cu $E_g = \tilde{E}_0 \ne 0$.
*Concluzie:*
1. **Orizontul fără $Q$:** deoarece $z^2 Q E^2 = O(z^{2g+2}) = O(z^{2d})$, seria ascunsă satisface $F_r(z) = \frac{D E}{1 + z^2 Q E} \equiv D(z) E(z) \pmod{z^{2d}}$. Primul convergent $(u_1, v_1)$ al lui $F_r$ are grad $d$, cu $u_1(z) = E_g z^{d-1}$, $v_1(z) = E_g (D \tilde{E})^{-1} \bmod z^{d+1}$, și cofactor Bézout trivial $(p_1, q_1) = (0, E_g^{-1} z^{d-1})$ ($u_1 q_1 + v_1 p_1 = z^{2d-2}$).
2. **Actualizarea directă $(D, Q, E) \mapsto (D', Q', E')$ la $m' = m + d$ (0 cuvinte $F_r$):**
   $$D'(z) = D(z) v_1(z) + z^{d+1} E_g Q(z), \qquad Q'(z) = E_g^{-1} z^{d-1} D(z), \qquad E'(z) = \frac{D'(z) E(z) + E_g z^{d-1}}{z^{2d} D(z)} \pmod{z^{2(r - d)}}.$$
   În particular, $D'(z) \bmod z^{d+1} = E_g / \tilde{E}(z) \bmod z^{d+1}$ nu depinde de $D$, iar $D' E + E_g z^{d-1}$ este întotdeauna divizibil cu $z^{2d}$.
3. **Inversa exactă fără istoric:** din $(D', Q', E')$ cu $m' > 0$ și $D(0) = 1$, obținem unic:
   $$g = \operatorname{ord}_z(Q'),\quad d = g + 1,\quad E_g = (Q'_g)^{-1},\quad D(z) = E_g \frac{Q'(z)}{z^g},$$
   $$v_1 = \frac{D'}{D} \bmod z^{d+1},\quad Q = E_g^{-1} \frac{D' + D v_1}{z^{d+1}},\quad E = \frac{E_g z^g + z^{2d} D E'}{D'} \pmod{z^{2(35-m'+d)}}.$$
4. **Cadrul fix Markovian de 70 de cuvinte + 6 biți `j_reg`:** la nivelul $t \in \{0, \dots, 35\}$, cu $m \le t$ ultimul indice normal $\le t$ și $j = t - m$, așezarea `[Q_0..Q_{m-1} | 0..0 (j zerouri) | E_j..E_{69-2m} | D_m..D_1]` ocupă invariant 70 de cuvinte (`840 Q`), plasează pivotul exact $E_j$ al nivelului $t \to t+1$ la adresa fizică fixă `frame[t]` (independent de $j$), și se încheie la $t = 35$ cu `frame = [Q_0..Q_{k-1} | 0..0 (2a zerouri) | D_k..D_1]` și `j_reg = 35 - k = a`. La tranziția $t \to t+1$: dacă `frame[t] != 0`, executăm saltul $d = j + 1$ și ștergem `j_reg ^= ord_z(Q')` la `0`; altfel incrementăm `j_reg += 1`; apoi decomputăm bitul `active` prin `[j_reg == 0]`. La $t = 35$, `j_reg = a` este șters exclusiv din `frame` prin **Gate 1**. $\square$

*Domeniu de verificare pe cuvinte (`VERIFIED`, [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/receipt.json)):*

| Cohortă verificată | Cazuri | Tăieturi $m$ | Medie $k$ / $d_2$ / pași | Salturi $d$ observate | Verificări oprire `E[:r]==0` | Erori dus / inversă $(m, D_1, Q_1, E)$ / inversă $S_{0..69}$ |
|---|---:|---|---:|---|---:|---:|
| `weighted_102400` | 102.400 | `17` (38), `18` (102.362) | 31,045 / 13,045 / 13,042 | `1` (1.335.199), `2` (302) | 1.435.083 | **0 / 0 / 0** |
| `historical_14` | 14 | `18` (14) | 31,429 / 13,429 / 13,429 | `1` (188) | 202 | **0 / 0 / 0** |
| `directed_631 + neon_cuts_33` | **664** (`325` + **`339`**) | **toate 19 (`0..18`)** | 23,378 / 11,505 / 5,337 | `1..8, 15, 18..35` (max **35**) | 4.162 | **0 / 0 / 0** |
| **Total** | **103.078** | **`0..18`** | — | **`1..35`** | **1.439.447** | **0 / 0 / 0** |

În plus, pe toate cele `664` cazuri dirijate și `14` istorice, rularea directă din $m = 0$ (`S[0..69]`, fără tăietură) a produs exact același digest de 70 de cuvinte `(D_tot, Q_tot)` ca pornirea din tăietura $m$. În cohorta ponderată, `97,25%` (`99.579 / 102.400`) au $d_2 < 17$ (defect $a \ge 1$), `2.820` au $d_2 = 17$, și exact `1` caz real ponderat are `(m=17, k=35, d_2=18)`.

---

## 3. Criterii exacte de oprire, etichete din ieșire și cele 6 contraexemple dure

### Criterii exacte demonstrate și verificate (`VERIFIED`)
1. **Oprirea pe $E$ (Lema A):** sub promisiunea $k \le 35$, la orice tăietură normală $m$ ($r = 35 - m$), $E \equiv 0 \pmod{z^r} \iff E \equiv 0 \pmod{z^{2r}} \iff d_2 = 0$. (*Demonstrație:* dacă $E_{<r} = 0$ și $E \not\equiv 0$, atunci $g = \operatorname{ord}_z(E) \ge r \implies$ următorul indice normal ar avea grad $m + g + 1 \ge 36 > 35$, contradicție. $\square$)
2. **Pragul exact de certificare la rang real $d_2$ (Lema B):** sub $k \le 35$, un candidat $(u, v)$ cu $\deg u < d_2, \deg v \le d_2$ ($d_2 \le r$) este soluția exactă a ecuației mod $z^{2r}$ **dacă și numai dacă** $(D v + z^2 Q u) E \equiv u \pmod{z^{r + d_2}}$. (*Demonstrație:* $\deg(u v_{\text{adev}} + v u_{\text{adev}}) < r + d_2$, iar multiplicarea cu unitatea $1 + z^2 Q E$ conservă ordinul. $\square$ Observație reversibilă: deși certificarea se încheie la $z^{r+d_2}$, cuvintele $E_{r+d_2..2r-1}$ sunt nenule și trebuie totuși decomputate la `|0>`.)
3. **Invariantul de capăt Bézout (Lema C):** pentru orice pereche normală de grad $k \ge 1$ cu $N Q + D P = z^{2k-2}$, termenul $z^{2k-2}$ dă $N_{k-1} Q_{k-1} + D_k P_{k-2} = 1$, deci **$(D_k, Q_{k-1}) \neq (0, 0)$** (și analog $(v[d_2], u[d_2-1]) \neq (0, 0)$ pentru copilul drept). Rezultă $k = \max\{j \in \{1..35\} : (D_j, Q_{j-1}) \neq (0, 0)\}$ (sau $0$ dacă toate sunt nule), permițând extracția și ștergerea celor 6 biți ai deficitului $a = 35 - k$ exclusiv din ieșirea fuzionată fără umplere fără factori multipli.

### Cele 6 contraexemple dure pentru scurtături plauzibile (`VERIFIED` în `receipt.json`)

| ID | Scurtătură plauzibilă falsificată | Martor / contraexemplu verificat determinist | Consecință circuit |
|---|---|---|---|
| **CE1a/b** | Oprirea pe $< r$ cuvinte din $E$ (sau testarea $E_{<r}=0$ fără promisiunea $k \le 35$) | În `directed_664` există martori RS valizi cu $E_{0..t-1}=0, E_t \neq 0$ pentru **toți** $t \in \{1..34\}$ (plus **57** cazuri ponderate cu $E_0 = 0, E \neq 0$). **CE1b:** sindrom RS valid de pondere **36** (`S_sha256 = 1198417f...`) la $m=18$ cu $E_{0..16}=0$ și $E_{17}=1$. | Testul exact cere toți $r$ cuvintele și depinde strict de promisiunea $k \le 35$. |
| **CE2** | Certificarea unui candidat de rang $d_2$ pe mai puțin de $r + d_2$ momente | **17 martori RS valizi** (pondere 35, $m=18, r=17$, câte unul pentru fiecare $d_2 \in \{0, \dots, 16\}$) care verifică identic $\bmod z^{r+d_2-1}$ și au prima discrepanță nenulă exact la $z^{r+d_2-1}$ (ex. $d_2=0 \to z^{16}$, $d_2=8 \to z^{24}$, $d_2=16 \to z^{32}$). | Pragul $z^{r+d_2}$ este exact la un singur coeficient; nicio trunchiere timpurie nu este sigură. |
| **CE3** | Ignorarea lui $Q$ peste orizontul $z^{2g+2}$ sau la oprire de rang $d_2 = 1$ | Deși $F_r \equiv D E \pmod{z^{2g+2}}$ pe toate 103.078 cazurile, `F[2g+2] != (DE)[2g+2]` pe **102.370 / 102.400** cazuri ponderate (`Q_0 != 0`). Pe unicul caz ponderat real cu $d_2 = 1$ (`index = 0`, `Q_0 = 3578`, `E_0 = 641`), verificarea $(D v_1) E \equiv u_1$ fără $Q$ eșuează imediat la $z^2$ (`reziduu = 2344`). | $Q$ nu poate fi omis din etapa de actualizare sau verificare, nici măcar la $d_2 = 1$. |
| **CE4** | Citirea rangului / deficitului dintr-un singur polinom ($D$, $Q$, $v$ sau $u$) | Pe cohorta reală ponderată: `D1[m]=0` (**26×**), `Q1[m-1]=0` (**28×**), `v[d2]=0` (**26×** ponderate / **31×** dirijate!), `u[d2-1]=0` (**23×** / **29×**), `Qtot[k-1]=0` (**19×**). Pe sindromul rațional $S = z^{34}$ ($k=35$): `Dtot[35]=0, Qtot[34]=1`. În schimb, perechile Bézout au **0** anulări simultane pe toate 103.078 cazurile. | Orice sondă universală de rang trebuie să testeze perechea Bézout $(Q_{j-1}, D_j)$ sau $(u_{j-1}, v_j)$, nu un singur polinom. |
| **CE5a/b** | Eliminarea bitului de tăietură în 70 de cuvinte pe `[Q\|E\|rev(D)]` sau pe ieșirea nefuzionată `[Q\|u\|v\|rev(D)]` | **CE5a:** două sindroame **RS valide** de pondere 19 (19 rădăcini comune în $\mathbb{F}_{4096}^*$, erori distincte, `S_A = add88129...`, `S_B = 87baf506...`), cu tăieturi `18` vs. `17` (`Q_A[17]=0, D_A[18]=656=E_B[35]`), produc **același** vector `[Q\|E\|rev(D)]` (`2722857b...`). **CE5b:** sindrom RS valid de pondere 35 ($m=17$) vs. sindrom rațional de grad 19 ($m=18$) produc **același** vector nefuzionat `[Q\|u[j..r-1]\|v[1..r]\|rev(D)]` (`1fdb87f1...`). | Bitul de tăietură (sau `j_reg` / slack) este strict necesar la granița $t = 18$; abia la fuziunea finală $t = 35$ cadrul de 70 de cuvinte devine bijectiv fără etichetă. |
| **CE6** | Citirea locală a tăieturii $m$ din masca de zerouri a ieșirii fuzionate $(D_{\text{tot}}, Q_{\text{tot}})$ | Două sindroame RS valide de pondere 20 (`S_A = 337bc046...`, `S_B = eae676e3...`), ambele cu deficit 15 și toate cele 40 de cuvinte active $(D_{1..20}, Q_{0..19})$ nenule (mască de suport de 70 de cuvinte identică), dar `m_cut = 18` vs. `17`. | Tăietura $m$ este recuperabilă algebric doar prin derularea completă a inversei scară, nu printr-un test local pe ieșire. |

---

## 4. Cele 4 circuite reversibile verificate pe porți (`ExactGateSim`, `Q <= 889`)

Toate cele 4 circuite au fost compilate la porți elementare (`X, CX, CCX, SWAP, HMR, Z_IF, CZ_IF`), simulate în ambele sensuri cu sondă externă de fază liniară și verificare individuală a tuturor celor **`1.245.384.364`** de căi HMR, cu ancile complet curate și **`0` erori de valoare, fază, curățare sau HMR** ([receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/receipt.json)):

| Circuit verificat (0 cuvinte $F_r$) | Cazuri acoperite (incl. bypass) | `base_Q` / `aux_Q` / **`peak_Q`** | `fwd T` | `rev T` | `T` ambele dir. | `HMR` (2 dir.) | Căi HMR verificate |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gate 1: `output_deficit_tag`** (extrage/șterge `a[0..5]` din 70 cuv.) | **103.078** (toate $k=0..35$, toate **339** $m \le 16$) | 846 / 43 / **889** | **2.089** | **2.089** | **4.178** | 4.040 | 416.435.120 |
| **Gate 2: `staircase_step_m18`** ($m=18 \to 19$, gardă `E_0==0`, 0 biți vii) | **102.789** (`102.362` w + `14` h + `285` d + `128` s; `98` bypass) | 840 / 43 / **883** | **18.472** | **18.442** | **36.914** | 7.336 | 754.060.104 |
| **Gate 3: `jump2_lookahead_m17`** ($m=17 \to 19$, gardă `E_1==0`, 0 biți vii) | **206** (`38` w + `40` d + `128` s; `75` bypass) | 840 / 49 / **889** | **19.912** | **19.852** | **39.764** | 7.384 | 1.521.104 |
| **Gate 4: `stopping_probe_E`** (`E[0..r-1]==0`) — `m=18 (r=17)` / `m=17 (r=18)` / `m=0..16` | **103.078** (`102.661` / `78` / **`339`**) | 841 / 32..47 / **873..888** | **390** / **413** | **390** / **413** | **780** / **826** | 710 / 752 | 73.368.036 |

**Tehnici cheie verificate în Gate 2 și Gate 3 (fără $F_r$, în `<= 889 Q`):**
1. **Eliberarea imediată a turnului de norme:** copiem `inv_raw = E_g^{-1}` în `inv_hold` (`12 Q`) și apelăm `free_inv()` în `0 T` (HMR), eliberând cei `30 Q` ai turnului înainte de etapele A și B (`peak_Q = 883` la Gate 2, `889` la Gate 3).
2. **Toeplitz triunghiular controlat cu doar 1 cuvânt auxiliar (`+12 T/produs`):** înlocuind `tri_toeplitz_inplace` (3 cuvinte auxiliare) prin evaluarea-interpolarea in-place tip [chart.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/chart.py) mascată cu `c` într-un singur cuvânt scratch `t` decomputat în `0 T` prin HMR (`54 T` pe produs Vandermonde, exact `short_tri_plan(32, 19) = short_tri_plan(32, 18) = short_tri_plan(32, 17) = 129`), întreaga actualizare `E -> E'` încape sub `889 Q`.
3. **Decomputarea fără istoric a gărzii:** deoarece inversarea scalară $x \mapsto x^{-1}$ (cu $0 \mapsto 0$) conservă anularea, `[E_0 == 0]` la intrare coincide identic cu `[Q'_0 == 0]` la ieșire (respectiv `[E_1 == 0] <-> [Q'_1 == 0]` la Gate 3), permițând decomputarea gărzii în `11 T` fără niciun bit de control viu la graniță. Returul este cu `30 T` (Gate 2) / `60 T` (Gate 3) mai ieftin datorită ștergerii prin HMR în `0 T` a lui `alp` / `b1, b2`.

---

## 5. Programare coerentă reală vs. ramificare liberă ponderată și DP hibrid (`Q = 889..1150`)

Formulele analitice `step_d1_cost(t, True)` și `step_d2_cost(t, True)` din [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/check.py) reproduc **exact la poartă** măsurătorile Gate 2 (`18.472 / 18.442 T`) și Gate 3 (`19.912 / 19.852 T`).

### 5.1. Credite disjuncte la `Q = 889` (`R_0 = 1,1912604648115832`, `S3 + scan = 132.891,804150 T`)
- **Credit A (înlocuire `E <-> F_r` + copil drept, fără fuziune):** buget `< 79.520,054 T` pentru `300 B` (`< 68.898,459 T` pentru `290 B`).
- **Credit B (înlocuire `E <-> F_r` + copil drept + `merge(18, 17) = 11.340 T` din `price.py`):** buget `< 90.860,054 T` pentru `300 B` (`< 80.238,459 T` pentru `290 B`). *Atenție explicită de interfață:* automatul produce $(D_{\text{tot}}, Q_{\text{tot}})$, nu $(D_{\text{tot}}, N_{\text{tot}})$; conversia la $N_{\text{tot}}$ (`flip`) sau un `S3` nativ în orientarea $(D, Q)$ nu este inclusă gratuit în Credit B.
- **Credit C (întregul front din $m = 0$):** buget `< 185.756,054 T` la `Q = 889` pentru `300 B` (cu aceeași rezervă de orientare $(D, Q)$).

### 5.2. Programare coerentă reală vs. ramificare liberă ponderată (`PROJECTED`, `Q = 889`)

| Programare (toate 0 cuvinte $F_r$) | Acoperire | `T` (ambele dir.) | Raport vs. `S0` | Exces vs. Credit B (`90.860 T`) | Scor proiectat `Q = 889` (`B`) | Statut fizic |
|---|---|---:|---:|---:|---:|---|
| **Podea Etapa B fără gardă** (doar `D'*E`, `/D`) | Minim absolut fără A/C/gărzi | **156.912** | 0,574× | +66.052 | **362,19 B** | Margine inferioară optimistă |
| **Podea Etapa B cu gardă** (`54 T`/produs) | Doar triunghiularele Stage B | **201.744** | 0,738× | +110.884 | **404,40 B** | Margine inferioară coerentă |
| **`S0`: Ramificare liberă ponderată** | Medie clasică (`mean_d2=13,045`) | **273.308,79** | 1,000× | +182.449 | **471,77 B** | **ILUZORIU** (necuantic) |
| **`S1`: Coerent doar $d = 1$** (`t = 18..34` + Gate 1) | Ratează `302` salturi + `38` `m=17` + `339` dir. | **387.084** | **1,416×** | +296.224 | **578,89 B** | Coerent incomplet (`Q = 889`) |
| **`S2b`: Coerent $d \in \{1, 2\}$ (Etapa B partajată)** | 100% ponderate+istorice; ratează $d \ge 3$ | **462.366** | **1,692×** | +371.506 | **649,76 B** | Coerent pe `102.414` |
| **`S2a`: Coerent $d \in \{1, 2\}$ (nepartajat)** | 100% ponderate+istorice | **824.632** | 3,017× | +733.772 | **990,82 B** | Coerent nepartajat |
| **`S3`: Coerent look-ahead complet ($d \le t+1$)** | **Toate 103.078** (incl. `339` dir.) | **580.698** | **2,125×** | +489.838 | **761,17 B** | Margine inferioară coerentă |
| **`S3` întreg frontul (`t = 0..34`, fără tăietură)** | **Toate 103.078** (Credit C `185.756 T`) | **1.389.438** | — | +1.203.682 | **1.433,24 B** | Margine inferioară front |

**De ce eșuează exploatarea rangului real prin scară fără $F_r$:** (1) în superpoziție coerentă, oprirea timpurie la `mean_d2 = 13,045` nu economisește porți — toate cele 17 niveluri trebuie executate cu gardă, iar inflația coerentă față de media clasică `S0` este **`+113.775 T` (`1,416×`)** pentru `S1`, **`+189.057 T` (`1,692×`)** pentru `S2b`, și **`2,125×`** pentru look-ahead complet `S3`; (2) fără stocarea seriei cofactor $C = (1 + z^2 Q E)/D$ (`34` cuvinte) și fără $F_r$, **fiecare** pas scară trebuie să plătească o înmulțire cu $D'$ și o împărțire triunghiulară la $D$ pe coada rămasă $L' = 68 - 2t$, cumulând $\Theta(r^2 \log r)$ (`156.912 T` chiar fără gardă și fără Stage A/C!) față de $\Theta(r \log^2 r)$ al unui Half-GCD.

### 5.3. DP hibrid cu blocuri parțiale de $F_r$ (cuvinte $F$-like și buffer explicite, `Q = 889`)

Pentru a verifica dacă un compromis intermediar (calculând doar $2s$ cuvinte $F$-like pe bloc, $1 \le s \le s_{\max}$, cu punte de reducere $(D', Q', E')$) poate evita atât costul $\Theta(r^2 \log r)$ al scării cât și costul complet al lui `twin.py`, am optimizat prin DP toate partițiile lui $r = 17$ acordând **optimist gratuit** bufferul out-of-place pentru $E_{\text{lo}}$ și $D$:

| $s_{\max}$ | Partiția optimă a lui $r=17$ | Max cuvinte $F$-like stocate | Total cuvinte $F$-like calculate | Buffer înlocuire (cuvinte) | Cost optimist (2 dir., `T`) | Exces peste Credit B (`90.860 T`) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `1×17` (scară pură fără $F_r$) | **0** | **0** | 0 (in-place) / 20 (out) | 315.036 | +224.176 |
| 2 | `2×7 + 1 + 2` | 4 | 32 | 22 (`+264 Q`) | 183.928 | +93.068 |
| 3 | `3×4 + 2 + 3` | 6 | 34 | 24 (`+288 Q`) | 138.232 | +47.372 |
| 4 | `4, 4, 3, 3, 3` | 8 | 34 | 26 (`+312 Q`) | 123.952 | +33.092 |
| 6 | `6, 5, 6` | 12 | 34 | 30 (`+360 Q`) | 107.236 | +16.376 |
| 8 | `7, 5, 5` | 14 | 34 | 32 (`+384 Q`) | 107.068 | +16.208 |
| 9 | `8, 9` | 18 | 34 | 34 (`+408 Q`) | 106.228 | +15.368 |
| **12..17** | **`7, 10`** | **20** | **34** | **32 (`+384 Q`)** | **106.144** | **+15.284** |

Chiar cu un buffer nerealist gratuit de `32` de cuvinte (`+384 Q`, care ar duce lățimea reală la `Q >= 1.224 > 1.150`), optimul hibrid rămâne la **`106.144 T`** (`+15.284 T` peste pragul `300 B`). Separat, **calea directă pe syzygie $(G, H) = (D E, 1 + z^2 Q E)$** necesită `34 + 32 = 66` cuvinte: păstrarea lui $H$ lângă cadrul de 70 de cuvinte cere minimum **`Q = 1.224`** (`+74 Q` peste `1.150`), starea Berlekamp–Massey / Beckermann–Labahn pe 2 rânduri cere **`Q = 1.656`**, iar suprascrierea lui $(D, Q, E)$ prin $(G, H)$ pierde `70 - 66 = 4` cuvinte (neinjectivă).

### 5.4. Sensibilitatea pe toate cele 262 de lățimi `Q = 889..1150` (`PROJECTED`)

| `Q` | Buget `DN` `300 B` | Credit A `300 B` | Credit B `300 B` | Podea Etapa B (`B`) | `S0` iluzoriu (`B`) | `S1` coerent $d=1$ (`B`) | `S2b` coerent $d \in \{1,2\}$ (`B`) | `S3` look-ahead complet (`B`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **889** | 185.756,1 | 79.520,1 | 90.860,1 | **362,19** | **471,77** | **578,89** | **649,76** | **761,17** |
| 900 | 178.014,5 | 72.366,5 | 83.706,5 | 370,64 | 482,95 | 592,74 | 665,38 | 779,56 |
| 924 | 162.073,3 | 59.785,3 | 71.125,3 | 387,25 | 505,63 | 621,35 | 697,92 | 818,27 |
| 960 | 140.365,7 | 42.781,7 | 54.121,7 | 412,85 | 540,64 | 665,55 | 748,20 | 878,11 |
| 1020 | 109.163,3 | 17.459,3 | 28.799,3 | 458,78 | 603,04 | 744,05 | 837,36 | 984,02 |
| 1080 | 83.015,3 | -5.748,7 | 5.591,3 | 510,26 | 671,99 | 830,08 | 934,68 | 1.099,10 |
| 1150 | 57.531,0 | -30.309,0 | -18.969,0 | 577,09 | 760,47 | 939,71 | 1.058,32 | 1.244,74 |

Toate cele **262 de lățimi `Q = 889..1150`** depășesc strict `300 B` chiar pe podeaua fără gardă a Etapei B (`min = 362,19 B` la `Q = 889`), iar bugetul Credit A devine negativ încă dinainte de `Q = 1080` (`-5.748,7 T` la `Q = 1080`, `-30.309,0 T` la `Q = 1150`). Aceasta exclude decisiv familia de rezolvări scară fără $F_r$ și variantele ei hibride cu blocuri parțiale $(D', Q', E')$ și syzygie directă $(G, H)$ pentru atingerea pragului `< 300 B`, fără a pretinde o excludere universală a altor arhitecturi globale.

---

## 6. Limitări explicite, livrabile și reproducere

- **Excluderi explicite:** nu am sintetizat compilarea multi-nivel a tuturor celor 17..35 de pași cu barrel-shift coerent al lui `j_reg`, nici conversia $(D_{\text{tot}}, Q_{\text{tot}}) \leftrightarrow (D_{\text{tot}}, N_{\text{tot}})$, nici interfața de umplere fără factori multipli / scară `#76` / KMB. Costul complet al frontului, lățimea completă și economiile nete rămân `null`, iar `build` rămâne `false`.
- **Livrabile în `free_width_arch_02/neon_defects`:**
  - [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/check.py) (SHA-256 `8b167b6edf097dc196c6b232e5afc78a7564d8745d5699126776def29df59ca2`)
  - [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/receipt.json) (determinist, SHA-256 `9ebcb9a53148fdc390cfbcd7dbb3f811a606e53f945a403f45c772748e69e3aa`, rulat sub `guard.py` cu `peak_RSS = 237.068.288 B < 400 MB`, `110,939 s`)
  - [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/handoff.json)
  - [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_defects/REPORT.md)
- **Reproducere (`--replay` verifică potrivirea deterministă byte-cu-byte a `receipt.json`):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\neon_defects'; $env:TMP=$env:TEMP=$PWD.Path; python -I -B ..\guard.py check.py
  ```
  *(Notă PowerShell 5.1 Windows: `$env:CUDA_VISIBLE_DEVICES=''` elimină variabila din blocul de mediu al .NET 4.x; pentru a o trece explicit ca șir vid către `guard.py`, s-a folosit `[Win32.K32Env]::SetEnvironmentVariable('CUDA_VISIBLE_DEVICES','')` în aceeași sesiune PowerShell.)*
