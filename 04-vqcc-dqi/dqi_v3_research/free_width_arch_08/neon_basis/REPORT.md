<!-- SPDX-License-Identifier: Apache-2.0 -->
# neon_basis · Împerechere fără derivată, bază confluentă și transportul funcționalei de reziduu pe 9→13, 17→21, 25→29

**Verdict · fără build (`build=false`, `net_saving=null`).**
1. **Răspuns algebric — DA, exact.** Împerecherea canonică fără derivată $\tau_A$, diferențele divizate confluente (cu derivate Hasse) și baza confluentă $f_j$-adică tratează cu **zero erori** toate cele **270 de incidențe de rădăcini repetate** și toate cele **272 de cazuri cu pierdere de grad în $z$** ($A(0)=0$) din `architecture_review_07/evidence.json`, și coincid **identic** cu formula clasică cu derivată pe rădăcini simple.
2. **Răspuns de cost — NU atinge țintele `< 14.184 / 19.368 / 24.552 T`.** Cel mai rapid transport fără istoric verificat pe cuvinte (Half-GCD interpolat + dublare $W = A W^2$ în caracteristica 2 + transport de feedback în 4 pași) consumă **546 M + 24 I**, **1.144 M + 40 I** și **1.928 M + 56 I** dus–întors, adică **22.932 / 48.048 / 80.976 T** la 42 T/M înainte de inversări, control, semne HMR și curățare (1,62× / 2,48× / 3,30× peste ținte). Martorii de rang afin binar exclud în modelul produselor de corp la 42 T/M materializarea matricei $L_B$ la $m \in \{17, 25\}$ și a lui $\operatorname{Bez}(A,B)$ sau a coborârii $\{a_i, f_i\}$ la $m = 25$. Nicio afirmație de circuit pe porți (`gate_T`, `HMR`, `Q`, `global_Q`, `new_score` sunt `null`).

## 1. Identitatea unificată și transportul fără istoric

În $X = 1/z$, fie $a_i(X) = X^i D_i(1/X)$ cu coeficient dominant $k_i = D_i[0] \neq 0$ ($\deg_X a_i = i$ chiar când $D_i[i] = a_i(0) = 0$). La tăietura $m$, perechea de intrare $(A, B) = (a_m, a_{m-1})$ verifică $\gcd(A, B) = 1$ și $B v_m \equiv 1 \pmod A$ pentru numărătorul Padé $v_m(X) = X^{m-1} V_m(1/X)$. Funcționala de reziduu $\mathcal{L}_m(P) = [X^{-1}](P v_m / A)$ coincide cu momentele reale $S_j$ pentru $j < 2m$ și dă corecțiile ferestrei $\delta_r = \mathcal{L}_m(X^{2m+r})$ ($r = 0, \dots, 7$), astfel încât $X = T + \delta$ și $E = A X \bmod z^8$.

**Trei realizări algebric identice ale lui $\mathcal{L}_m$ (fără $A'$):**
- **Împerecherea fără derivată.** Definim $\tau_A(R) := [X^{-1}](R/A) = [X^{m-1}](R \bmod A)/k_m$ și $\langle P, Q \rangle_A := \tau_A(PQ)$. În baza monomială, matricea Gram $G_A$ a lui $\tau_A$ este anti-triunghiulară cu $1/k_m \neq 0$ pe anti-diagonală (deci $\tau_A$ este **întotdeauna nedegenerată**, indiferent de multiplicitățile rădăcinilor sau caracteristica 2, unde $\operatorname{Tr}_{K/F}$ se anulează identic pe factori de multiplicitate pară). Nucleul reproducător al lui $\tau_A$ este prima diferență divizată $A[X,Y] = (A(X)+A(Y))/(X+Y)$ ($G_A \mathcal{C}_A = I_m$), iar matricea Bézout $\mathcal{B}_{A,B}$ din $(A(X)B(Y)+A(Y)B(X))/(X+Y)$ este inversa exactă a matricei Hankel a momentelor ($H_m \mathcal{B}_{A,B} = I_m$). Atunci $\mathcal{L}_m(P) = \langle P, B^{-1} \rangle_A$.
- **Diferențe divizate confluente.** Dacă $A(X) = k_m \prod_{i=1}^m (X - \alpha_i)$ peste $\overline{F}$ (cu multiplicități), deoarece $\gcd(A, B) = 1$, funcția rațională $f = P/B$ este regulată în fiecare $\alpha_i$. Interpolantul Hermite $H \equiv P B^{-1} \pmod A$ ($\deg H < m$) are coeficientul dominant egal cu diferența divizată confluentă $f[\alpha_1, \dots, \alpha_m]$ (definită pe noduri coincidente prin derivate Hasse $D_H^{(r)} f(\alpha) = [\epsilon^r] f(\alpha + \epsilon)$, valide în caracteristica 2). Rezultă $\mathcal{L}_m(P) = k_m^{-1} (P/B)[\alpha_1, \dots, \alpha_m]$. Pentru rădăcini simple, aceasta se reduce exact la $\sum_{i=1}^m P(\alpha_i)/(A'(\alpha_i) B(\alpha_i)) = \operatorname{Tr}_{K/F}(P/(A'B))$.
- **Bază confluentă $f_j$-adică (fără extensii).** Prin descompunerea fără pătrate în caracteristica 2 (folosind rădăcina pătrată exactă $x^{2^{11}}$ din $\mathrm{GF}(4096)$), $A = k_m \prod_j f_j^j$ cu $f_j$ fără pătrate și prime între ele. Pe fiecare componentă $Q_j = f_j^j$ ($A = Q_j \tilde{A}_j$), inversăm $G_j = \tilde{A}_j B \bmod f_j$ și ridicăm Hensel în caracteristica 2 prin $w \leftarrow G_j w^2 \bmod f_j^{2^r}$. Scriind $P w \bmod f_j^j = \sum_{\ell=0}^{j-1} c_\ell f_j^\ell$ ($\deg c_\ell < \deg f_j$), toți termenii $\ell < j-1$ au reziduu nul la infinit, rămânând doar stratul superior:
  $$\mathcal{L}_m(P) = \sum_j \tau_{f_j}(c_{j-1}) = \sum_j \operatorname{Tr}_{(F[X]/f_j)/F}\!\left(\frac{c_{j-1}}{f_j'}\right).$$
  Fiecare $f_j'$ este inversabil modulo $f_j$.

**Transportul în 4 pași ($m \to m+4$ și retur fără istoric).** Din identitatea determinantului pe fereastra de 4 pași ($a_{m+4} = P_4 a_m + P_3 a_{m-1}$), funcționala se transportă telescopic prin:
$$\mathcal{L}_{m+4}(P) = \mathcal{L}_m(P) + \tau_{a_m a_{m+4}}(P \cdot P_3), \qquad D_{m+4}(z) E(z) \equiv p_3(z) \pmod{z^8}.$$
Mai mult, în caracteristica 2 pătratele conțin doar puteri pare ale lui $z$, iar pentru fiecare pas $t \in \{0, 1, 2, 3\}$ cu $r_{-1}=0, r_0=1, r_1=f_{m+2}, r_2=f_{m+3}f_{m+2}+z^2$, termenul polinomial $p_t r_{t-1}$ are grad $2t-1 < 2t$ și dispare din coeficienții $z^{2t}, z^{2t+1}$. Rezultă transportul de feedback exact:
$$Y^{(t)} = D_{m+t} E_{m+t} \bmod z^2 = \left[ D_{m+t}(z)^2 X(z) + z^2 r_{t-1}(z)^2 \frac{B(z)}{A(z)} \right]_{2t,\,2}.$$
Aceeași relație se inversează direct pe retur după 4 împărțiri unitare din $(D, Q)$ la $(A, B)$, fără a păstra istoric.

## 2. VERIFIED · Auditul `evidence.json` și testul pe 103.078 traiectorii

- **Audit integral al celor 13 tăieturi impare ($m = 9, 11, \dots, 33$, primele 102.400 intrări ponderate, `level >= m+2`).** Am reprodus identic tabela din `architecture_review_07/evidence.json`: **1.097.290** cazuri active, **270** rădăcini repetate, **272** `degree_loss_z`, **0** suprapuneri.
- **Structura tuturor celor 270 de rădăcini repetate.** În **toate cele 270 de cazuri din 270**, profilul fără pătrate este exact $\{1: m-2,\; 2: 1\}$, adică $A(X) = (X - \alpha)^2 A_{\mathrm{sep}}(X)$ cu o rădăcină dublă rațională $\alpha \in \mathrm{GF}(4096)$ și cofactor separabil de grad $m-2$. Pe toate 270 (inclusiv martorul `tape_index=6812`, $m=9$, $\alpha=2277$, $\delta_0\dots\delta_7 = [1088, 4007, 3408, 3744, 561, 996, 3075, 2033]$), formula naivă cu $A'$ eșuează ($\gcd(A, A') = (X-\alpha)^2$), în timp ce $\tau_A$, baza confluentă $f_j$-adică și jetul Hasse local în $\alpha$ dau exact aceleași valori, cu **0 diferențe** față de seria reală.
- **Rădăcini simple, `degree_loss_z`, Bézout–Hankel și stres sintetic.** Am verificat egalitatea exactă cu $\operatorname{Tr}(P/(A'B))$ pe 36 cazuri reale separabile și 3 cazuri reale `degree_loss_z` (câte unul pe fiecare fereastră), am verificat explicit $G_A \mathcal{C}_A = I_m$ și $H_m \mathcal{B}_{A,B} = I_m$ pe 8 cazuri reale (simple, repetate și `degree_loss_z`), și am verificat 4 teste sintetice peste $\mathrm{GF}(4096)$: scindare simplă (inclusiv suma Lagrange și tabelul de diferențe divizate), multiplicități combinate $\{1:2, 2:2, 3:1\}$ cu $0$ dublu, pătrat pur ($A' \equiv 0$ identic, profil $\{2:2, 4:1\}$) și factor pătratic ireductibil la pătrat ($p_2 = X^2+X+2048$, profil $\{1:3, 2:3\}$). Zero erori.
- **Toate 103.078 traiectorii pe cele trei ferestre (`9→13`, `17→21`, `25→29`).** Controlul $c$ este furnizat; pe $c=0$ datele ocupate $(1, S)$ și pachetul 0 rămân intacte. Pe $c=1$, forward primește doar $(A, B, T, 1/A_0)$ și reverse primește doar $(D, Q, 1/D_0)$. S-au verificat cu **0 diferențe** $(D, Q)$, pachetele, $X$, $E$, cele 4 câturi, identitatea telescopică $D E \equiv p_3 \pmod{z^8}$, sufixul, restaurarea portului fizic și coincidența exactă a amprentelor SHA-256 de ieșire și control cu `recent.json` din runda 06 la tăieturile $m+2 \in \{11, 19, 27\}$.

| Fereastră | Active / 103.078 | Bypass | Rădăcini repetate | `degree_loss_z` | SHA-256 ieșire (prefix) | Coincide `recent` r.06 |
|---|---:|---:|---:|---:|---|---:|
| `9→13` | 102.104 | 974 | 29 | 22 | `c1c4e72a7c80064f…` | tăietura 11 (exact) |
| `17→21` | 101.880 | 1.198 | 27 | 28 | `a3797ef04141d9be…` | tăietura 19 (exact) |
| `25→29` | 88.732 | 14.346 | 28 | 15 | `916335a915b92a6d…` | tăietura 27 (exact) |

## 3. Costuri oneste pe cuvinte și limite de rang afin binar

**Algoritmul principal (`HGCD + W`)** calculează $v_m = B^{-1} \bmod A$ fără istoric prin Half-GCD interpolat (direct la $m=9$, împărțire $d=6$ la $m=17$, $d=9 \to 6$ la $m=25$, evaluând combinațiile de grad mărginit $p a + q b$ în $2\cdot\text{len}$ M), urmat de dublarea reciprocă în caracteristica 2 $W = A^{-1} \bmod z^{2m+8}$ ($W = A W^2$, 0 inversări, produse de mijloc prin interpolare transpusă: `64 / 111 / 158 M`) și de transportul de feedback în 4 pași (`106/138/170 M + 4 I` dus, `110/142/174 M + 4 I` întors, reutilizând $W[0:6]$). Toate cele 4 metode de mai jos sunt 100% fără derivată și au fost verificate cu 0 diferențe.

| Metodă (dus + întors, pe cuvinte) | `9→13` M (+ I) | `9→13` @ 42 T/M | `17→21` M (+ I) | `17→21` @ 42 T/M | `25→29` M (+ I) | `25→29` @ 42 T/M |
|---|---:|---:|---:|---:|---:|---:|
| **Țintă BRIEF (2+2 local + minim rang)** | — | **< 14.184 T** | — | **< 19.368 T** | — | **< 24.552 T** |
| **Principal: `HGCD + W` + feedback** | **546 (+ 24 I)** | **22.932 T** | **1.144 (+ 40 I)** | **48.048 T** | **1.928 (+ 56 I)** | **80.976 T** |
| Coborâre directă + `W` + feedback | 546 (+ 24 I) | 22.932 T | 1.168 (+ 40 I) | 49.056 T | 2.046 (+ 56 I) | 85.932 T |
| Bază ortogonală Jacobi + feedback | 720 (+ 24 I) | 30.240 T | 1.488 (+ 40 I) | 62.496 T | 2.512 (+ 56 I) | 105.504 T |
| Sistem explicit $L_B$ ($O(m^3)$) + feedback | 1.232 (+ 26 I) | 51.744 T | 5.112 (+ 42 I) | 214.704 T | 13.984 (+ 58 I) | 587.328 T |

**De ce baza confluentă pe rădăcini nu scade costul fără istoric.** Factorizarea lui $A$ variază de la o intrare la alta (inclusiv ireductibile de grad $m$), iar rădăcinile lui $a_{m+4} = P_4 a_m + P_3 a_{m-1}$ nu au transport algebric închis din rădăcinile lui $a_m$. Chiar oferind $A$ public și ireductibil cu aplicații liniare gratuite, lanțul Frobenius al normei pentru $B^{-1}$ + 8 scalări costă `68 / 157 / 278 M + 1 I` pe sens (la $m=25$, singura proiecție cu $A$ public depășește deja bugetul rămas după transport).

**Martori de rang afin binar (VERIFIED, fără saturare).** Pe primele $N = 2.560 / 5.376 / 9.600$ cazuri active ponderate, acordând gratuit toate operațiile afine binare, pătratele și toate cele $m+5$ inversări scalare (ambele pachete, cele 4 inverse de pas și cele $m-1$ inverse de coborâre), rangul crește identic pe ambele sensuri de la 865 la $1.009 / 1.105 / 1.201$ biți după inversări, apoi exact cu rang maxim pe fiecare familie (12 biți/cuvânt):

| Familie materializată (peste port + $m+5$ inverse gratuite) | `9→13` M/sens (`2×` T) | `17→21` M/sens (`2×` T) | `25→29` M/sens (`2×` T) |
|---|---:|---:|---:|
| Doar I/O (`2m+9` cuvinte) | 27 (2.268 T) | 43 (3.612 T) | 59 (4.956 T) |
| I/O + `(v_m, X)` (`3m+17` cuvinte) | 44 (3.696 T) | 68 (5.712 T) | 92 (7.728 T) |
| I/O + Bézoutian $\mathcal{B}_{A,B}$ ($\binom{m+1}{2}$ minori) | 72 (6.048 T) | 196 (16.464 T) | **384 (32.256 T > țintă)** |
| I/O + coborâre $\{a_1\dots a_{m-2}, f_2\dots f_m\}$ | 78 (6.552 T) | 210 (17.640 T) | **406 (34.104 T > țintă)** |
| I/O + matricea cât $L_B$ ($m^2$ cuvinte) | 108 (9.072 T) | **332 (27.888 T > țintă)** | **684 (57.456 T > țintă)** |

## 4. PROJECTED · Limitări, ce lipsește și reproducere

Limitele de rang de mai sus se aplică doar algoritmilor pe produse de corp la 42 T/M care materializează explicit respectivele familii pe porturi independente; ele nu exclud circuite binare generale sau un eventual algoritm cu constantă liniară care evită materializarea lui $\mathcal{B}_{A,B}$, $\{a_i\}$ și $L_B$ (întrucât pragul de informație pentru `(v_m, X)` este doar `3.696 / 5.712 / 7.728 T`). Lipsesc circuitul pe porți la `Q=889`, semnele HMR, faza, curățarea, controlul coerent, salturile de grad $>1$ și integrarea globală. **Fără build, fără economie netă (`build=false`, `net_saving=null`, `gate_T=HMR=Q=global_Q=new_score=null`).**

Reproducere din directorul `neon_basis`, cu prefixul de mediu din [BRIEF.md](../BRIEF.md) și comanda `python -I -B ..\guard.py check.py`. Fișiere livrate: [check.py](check.py), [receipt.json](receipt.json), [handoff.json](handoff.json), [REPORT.md](REPORT.md).
