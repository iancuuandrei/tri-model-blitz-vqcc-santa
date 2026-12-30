<!-- SPDX-License-Identifier: Apache-2.0 -->
# neon_roll · Traversarea ferestrelor de grad 2 cu formula inversă `jump2`, punți de reziduuri și obstrucții

## 1. Rezumat executiv

Am investigat cuplarea formulei inverse din `jump2.py`,
$$A(z) = \frac{Q_0^2 D(z) + L(z) Q(z)}{z^2}, \qquad L(z) = D(z)Q(z) \bmod z^2,$$
cu reconstrucția a 2 sau 4 momente/reziduuri noi din $(D,Q)$ și banda curentă, exploatând supraviețuirea directă $Q_0=E_0,\;Q_1=E_1$ și identitatea $D(z)E(z)\equiv L(z)\pmod{z^4}$. Toate rezultatele de mai jos sunt verificate prin [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_09/neon_roll/check.py) (rulat exclusiv prin `python -I -B ..\guard.py check.py`, vârf RSS **145,7 MB** $< 400$ MB) și consemnate determinist în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_09/neon_roll/receipt.json) și [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_09/neon_roll/handoff.json).

**Răspunsul direct la întrebarea de cercetare:**
- **Rigiditatea fără bandă de reziduuri:** Cât timp registrul drept ($70-2k$ cuvinte) păstrează sindroame brute $S_{2k\dots 69}$, nicio reprezentare de $2k+1$ cuvinte în registrul stâng (inclusiv momente pare/impare sau jumătate $B$ / jumătate $R$) nu poate furniza simultan atât coada de proiecție $W_{0..3}$, cât și $B$ fără o inversiune modulară $\bmod A$ de ordin $O(k^2)$. Am construit martori negativi reproductibili pe coduri RS valide de greutate 35 pentru toate variantele neinjective.
- **Ce funcționează cu puține recitiri sau zero materializări $R$:** Păstrarea unei **benzi rulante de reziduuri** $E^{(k)}_{0\dots b-1}$ (sau a întregii cozi $E^{(0)}=S_{0\dots 69}$ în schema `S0_zero_R`) cuplată cu `jump2` și formula $A=(Q_0^2 D+LQ)/z^2$ traversează exact oricâte ferestre consecutive de grad 2 **fără materializare reversibilă $R$ între tăieturi** (reducând materializările $R$ pe sens de la **13** la **7, 3, 1 sau 0**).
- **Circuite exacte de porți verificate la $Q \le 889$:** Am construit și verificat pe `ExactGateSim` pe toate cele **103.078** intrări reale (`102.400` weighted, `14` historical, `664` directed) plus **8.190** cazuri sintetice de stres (`4.095` salturi $E_0=0$ și `4.095` bypass-uri $D_0=0$ / $A_0=0$): `proj8` ($Q=882$), `sel_A0` ($244$ T/sens, $Q=889$), `bridge4` ($4.624/4.552$ T, $Q=889$) și `bridge2` ($2.410/2.338$ T, $Q=889$), cu **0 erori de valoare, 0 erori de fază, 0 scratch murdar și 1.316.864.492 perechi semn-bandă HMR verificate**.

---

## 2. Rezultate matematice și algoritmice verificate (`VERIFIED`)

### 2.1. Punți cuplate `bridge4` / `bridge2` și compatibilitatea calibrării `jump2`
La tăietura $k+2$, imediat după `jump2` ($(A,B,E_{0..3})\to(D,Q)$), cele $n$ reziduuri următoare satisfac $z^4 A(z) E'(z) = D(z)E(z)+L(z) \pmod{z^{n+4}}$.
- $E_0=Q_0$, $E_1=Q_1$ supraviețuiesc direct în $Q$; $E_2 = D_0^{-1}(D_1 Q_1 + D_2 Q_0)$ și $E_3 = D_0^{-1}(D_1 E_2 + D_2 Q_1 + D_3 Q_0)$ folosesc doar $D_0^{-1}$ (**nicio împărțire la $E_0$**).
- Pentru $n=4$ (`bridge4`), transformarea $E_{4..7}\leftrightarrow E'_{0..3}$ citește exclusiv $(D_{0..7}, Q_{0..5})$ — **cost $O(1)$ independent de $k$** — și funcționează identic atât pentru perechi ordinare ($E_0\neq 0$), cât și pentru salturi $h=2$ ($E_0=0, E_1\neq 0$).
- **Descoperire de integrare (`mirror_scaled`):** `path35.mirror` din rundele 06–08 impune `a == 1` la baza recurenței și **eșuează** pe stări scalate `jump2` $(f A_{\text{can}}, f^{-1} B_{\text{can}})$. Am demonstrat și verificat `mirror_scaled(A,B)` (covariant pentru orice scalare $(\alpha,\beta)\neq(0,0)$: la terminare $a_0 u = A$ și $a_0^{-1} v = V$, păstrând $AU+BV=z^{2m-2}$ cu constantă 1).

### 2.2. Patru scheme end-to-end pe 103.078 intrări + 3 rezultate structurale noi
Toate cele 4 scheme au trecut cap-coadă (dus + ieșire terminală `emit`/`recover` + invers complet fără $S, V$, istoric de grad sau etichete de pivot), reproducând exact hash-ul `pk` din `rec7('chain')` pe toate cele 3 cohorte (`failed = 0`):

| Schemă | Tăieturi $R$/sens | Recitiri $R$ eliminate (ambele sensuri) | Verificare pe 103.078 intrări |
|---|---:|---:|---|
| `S7_stride2` | 7 (`9,13,17,21,25,29,33`) | 24 / 52 | `pk`, `normalized_D`, `D_K`, `raw_S` exacte + peeling local $w=2$ |
| `S3_windows8` | 3 (`9,17,25`) | 40 / 52 | `pk`, `normalized_D`, `D_K`, `raw_S` exacte + peeling local $w=4,5$ |
| `S1_single_R9` | 1 (`9`) | 48 / 52 | `pk`, `normalized_D`, `D_K`, `raw_S` exacte (doar $R_9$ de 9 cuvinte) |
| `S0_zero_R` | **0** (start la $k=0$, $E^{(0)}=S$) | **52 / 52** | `pk`, `normalized_D`, `raw_S` exacte, **zero materializare $R$** |

1. **Teorema de peeling local pe coeficienți joși (`local_peel`):** Pentru $w$ ferestre `jump2` consecutive ($k=\text{lo}+2w$), recuperează matricea compusă $(P_{12}, P_{22})$ de grade $(2w-1, 2w-2)$, polinomul $z^{4w-2}A^{(\text{lo})}=P_{22}D+P_{12}Q$ și toate cele $4w$ reziduuri consumate $E^{(\text{lo})}_{0..4w-1}=(P_{12}/D)\bmod z^{4w}$ citind **doar primele $4w$ cuvinte** din $(D,Q)$, independent de $k$. Verificat pe $w=2,4,5$ (`4.095`/`4.092`/`3.572` benzi pe lotul `weighted`, plus `historical` și `directed`).
2. **Starea intermediară cu $(D,A,Q_0,Q_1)$ live (`midpoint_forward`):** Bijecția $(A,B,E_{0..3})\leftrightarrow(D,A,Q_0,Q_1)\leftrightarrow(D,Q)$ ocupă $2k+6$ cuvinte (**exact 1 cuvânt auxiliar = 12 qubiți** din cei 36 disponibili), permițând împărțirea la $A$ direct fără factorul $2\times$ al reconstrucției $(Q_0^2 D+LQ)/z^2$. Verificată pe `S0_zero_R` (atât $Q_0\neq 0$ prin recurență bidiagonală $(L_0+L_1 z)Q=Q_0^2 D+z^2 A$, cât și $Q_0=0$ prin $Q=zA/L_1$).
3. **Seria aditivă cât $X^{(k)}=E^{(k)}/A^{(k)}$:** Satisface telescoparea pur aditivă $z^4 X^{(k+2)}=X^{(k)}+L/(AD)$, cu $X^{(0)}=S$ și $X^{(35)}=\emptyset$. Verificată pe **49.813** tranziții în `S0_zero_R` (`49.382` weighted + `210` historical + `221` directed).

### 2.3. Momente pare/impare, Bostan–Mori și involuția reciprocă pe o stare alternativă
- **Momente pare/impare — martori negativi pe coduri RS valide:**
  - Pe setul real de 103.078 intrări, $A_{\text{odd}}\equiv 0$ apare natural în **50** de cazuri la tăieturile $k=9\dots 29$ (`11` la $k=9$, `11` la $k=17$, etc.), iar $\deg\gcd(A_{\text{even}}, A_{\text{odd}})>0$ apare deja în primele 2.048 de benzi la $k=11,13,15,17,21$.
  - **Martor 1 (`cut_k=10`):** Două intrări RS valide distincte de greutate 35 cu $A_{\text{odd}}\equiv 0$, **același $A^{(10)}$ inclusiv calibrarea exactă $A_0^{(10)}$**, același $S_{\text{even}}$, dar $S_{\text{odd}}$ și $B^{(10)}$ distincte (`same_A_with_gauge=true`).
  - **Martor 2 (`cut_k=2`, split jumătate $B$ / jumătate $R$):** Două intrări RS valide de greutate 35 cu $A_{\text{monic}}=(1,5,11)$, $B_0=7$, $S_2=R_0=3015$ identice, dar $B_1\in\{13,1585\}$ distincte (cele două rădăcini ale ecuației pătratice din rezultantă).
  - **Bostan–Mori în caracteristică 2:** $V/A=(VA)/A^2$ (ridicarea la pătrat a lui $A$ costă 0 T) extrage $W_{0..3}$ în $\le 7$ pași fără $R$ (verificat la $k=9,17,25,33$), dar proiecția par/impar **nu este inversabilă in-place** când $A_{\text{odd}}=0$, iar versiunea out-of-place cere **3.228 qubiți** la $k=33$ ($>889$).
- **Involuția reciprocă pe coada de proiecție (`mirror_W`):** Am demonstrat și verificat pe **1.205.276** stări reale (inclusiv **418** cazuri defective $\deg A=p<k$) identitatea Bézout $A\Phi+z^2 BW=1$, echivalentă cu involuția reciprocă
  $$\tilde{B}(x)\tilde{W}(x) \equiv x^{2k} \pmod{\tilde{A}(x)}, \qquad \text{respectiv } \tilde{B}(x)\tilde{W}_*(x)\equiv x^{k+p}\pmod{\tilde{A}_*(x)} \text{ pentru } p<k.$$
  Aceasta obține direct $W_{0..3}$ din $(A,B)$ prin Euclid extins **fără materializarea lui $R$ și fără `solve(V,A,2k)`** (verificat pe 64 de intrări la $k=9$). Limite: (i) pe $A$ defectiv ($p<k$), $(A,W)$ necompletat pierde $k-p$ cuvinte (martor la $k=2$: $A=(1,1,0)$, $W=(7,0)$, $S_0\in\{1,2\}$); (ii) inversiunea modulară $\bmod \tilde{A}$ rămâne $O(k^2)$ dacă este executată la fiecare tăietură.

---

## 3. Circuite exacte de porți (`ExactGateSim`, $Q \le 889$)

| Circuit | Tăieturi verificate (103.078 intrări) | Cost T dus | Cost T întors | Vârf $Q$ | Semne HMR verificate |
|---|---|---:|---:|---:|---:|
| `proj8` (proiecție 8 cuvinte) | $k\in\{9,13,17,21,25,29\}$ | $42(k+32)+102$ (`1824..2664`) | $42(k+32)+102$ | **882** | 185.540.400 |
| `sel_A0` ($[D_0\neq 0][A_0(D,Q)\neq 0]$) | $k+2\in\{11,15,19,23,27,31\}$ | **244** | **244** | **889** | 68.031.480 |
| `bridge4` ($E_{4..7}\leftrightarrow E'_{0..3}$) | $k+2\in\{11,15,19,23,27,31\}$ | **4.624** | **4.552** | **889** | 954.914.592 |
| `bridge2` ($E_{4..5}\leftrightarrow E'_{0..1}$) | $k+2=11$ | **2.410** | **2.338** | **889** | 94.831.760 |
| `sel_A0 + bridge4` (stres sintetic) | 8.190 benzi (`4095` $E_0=0$ + `4095` bypass) | **4.868** | **4.796** | **889** | 13.546.260 |

- `sel_A0` economisește **46 T / apel** față de `routed.right` ($290$ T), adică **1.196 T** pe 26 apeluri, acoperind nativ și salturile $h=2$ ($Q_0=0, Q_1\neq 0$).
- `proj8` economisește **$42k-150$ T / sens** față de două proiecții `proj4` consecutive (`42(k+12)+102` + `42(k+14)+102`), adică **7.776 T** pe cele 6 perechi (ambele sensuri) la $Q=882$.

---

## 4. Contabilitatea completă a costurilor (tranziții, capete, zerouri, invers și `PROJECTED`)

| Schemă ($k=9\dots 35$) | Materializări $R$/sens | Proiecții (2 sensuri, T) | Punți directe (2 sensuri, T) | Punți model midpoint (2 sensuri, T) | Proxy $B\leftrightarrow R$ naiv (2 sensuri, T) |
|---|---:|---:|---:|---:|---:|
| `S13_baseline_w1` | 13 | 38.688 | 0 | 0 | 1.588.776 |
| `S7_stride2` (`proj8`+`bridge4`) | 7 | **30.912** | **55.056** | 18.120 | 865.704 |
| `S3_windows8` (`9,17,25`) | 3 | **27.408** | 111.332 | 69.764 | 256.200 |
| `S1_single_R9` (`9`) | 1 | **26.244** | 407.712 | 278.580 | 26.376 |
| `S0_zero_R` (fără $R$) | **0** | **0** | 407.784 | 278.580 (+154.796 pt. $0\to 9$) | **0** |

- **Prima fereastră ($0\to 9$):** Prefixul existent (`23.434` T ambele sensuri) livrează sindroame brute $S_{18..69}$. O singură proiecție `S1_single_R9` de 52 de cuvinte la $k=9$ costă **26.244 T** (ambele sensuri, necesitând un singur $R_9$ de dimensiune 9), iar `S0_zero_R` evită complet $R$ (cost de coadă modelat `154.796` T pe $0\to 9$).
- **Ultima fereastră ($33\to 35$):** Coada rămasă are lungime $n_{33}=0$ cuvinte $\implies$ **0 T cost de punte**.
- **Cazuri zero / singulare:** Salturile $E_0=0, E_1\neq 0$ (`254` apariții pe `weighted` în `S7`, `345` în `S0`, `4.095` sintetice) sunt absorbite fără împărțire la $E_0$ și fără ramură separată. Pe `weighted` (13 tăieturi), $\Delta=0$ apare de **99.816** ori din **1.202.173** tăieturi complete (**8,30%**, dominat de opririle timpurii $t\le 33$ unde $E\equiv 0$; singularitatea autentică pe mijlocul traiectoriei este $\approx 0,024\%$) și este tratat ca bypass identitate la $C=0$ (necesitând ramura fallback separată).
- **Invers:** Toate circuitele și schemele sunt exact reversibile fără informație ascunsă; `bridge4` este cu 72 T mai ieftin pe retur (`4.552` față de `4.624` T) deoarece faza $A$ de retur nu necesită mascarea lui $A_0$.
- **Concluzie `PROJECTED` (`build=false`, `net_saving=null`):**
  - **Economii locale izolate verificate:** `+7.776 T` (`proj8` vs `proj4`, 6 perechi, 2 sensuri) și `+1.196 T` (`sel_A0` vs `routed.right`, 26 apeluri), plus eliminarea a **24 / 40 / 48 / 52** conversii $B\leftrightarrow R$ (ambele sensuri) în `S7` / `S3` / `S1` / `S0`.
  - **Cost nou local izolat (`S7`):** cele 6 punți fizice `bridge4` costă `55.056 T` (ambele sensuri), depășind cu `+47.280 T` economia `proj8` **dacă** $B\leftrightarrow R$ este ignorat (`c_BR = 0`). În programarea dinamică din `receipt.json`, îndată ce tariful real $B\leftrightarrow R$ depășește ~`10 T * k^2` (față de `~168 T * k^2` pentru `mirror+solve` naiv), tăieturile optime scad imediat de la 13 la **7, 6, 4 și apoi 2 tăieturi** (`9, 19`).
  - **Costuri nerezolvate (blocante pentru scor < 300 B la $Q=889$):** (1) circuitul fizic `jump2` pe rânduri $(D,Q)$ (ideal exploatând starea intermediară live $(D,A,Q_0,Q_1)$ care scade puntea de 4 cuvinte de la `9.176 T` la `~3.020 T` ambele sensuri) și ramura fallback $\Delta=0$; (2) închiderea fizică sau eliminarea completă a conversiei $B\leftrightarrow R$ pe tăieturile rămase; (3) alinierea fizică a gradului, interfața terminală Chien/`involution` și asamblarea scorului global.
