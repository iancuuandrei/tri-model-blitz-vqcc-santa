# DQI Clean-Sheet Council (290B) · `neon_phase` (Runda 1)

**Întrebarea de specialitate:** *Putem calcula semnul DQI $(-1)^{\sum_{j=0}^{4094}\operatorname{popcount}(e_j \,\&\, M_j)}$ ca o singură funcțională liniară transpusă de momente ponderate, fără a genera toate rădăcinile (Chien) și fără a converti payload-urile de eroare (S3/Forney), sub scorul $< 290\text{ miliarde}$ în metrica $R_0 Q^2 T$?*

**Verdict executiv (dublu — descoperire constructivă în $T$ + obstrucție cantitativă în $Q^2 T$):**
1. **DA în cost pur de Toffoli (`VERIFIED` algebric, `PROJECTED` ca circuit):** Am derivat și verificat bit-exact o identitate nouă în caracteristică 2 (**Cartier-Split cu dublare Newton printr-un singur produs mediu transpus și contracție biliniară `CZ` cu 0 T**). Aceasta calculează faza DQI exactă **fără nicio rădăcină, fără Chien, fără Forney și fără conversie S3**, inclusiv întregul retur prin `HMR+CZ` cu 0 T, în doar **`50.324` T** (`PROJECTED`, la `K=2`, cu `mul12=42` T și `paired62=62` T; **`77.724` T** conservator la `51` T/mul fără `paired62`) — o reducere de **`2,64×` (`-82.600` T)** față de `S3 + Chien` din `#76` (`132.924` T, `VERIFIED` din [RESULTS.md](../RESULTS.md)).
2. **NU în metrica $Q^2 T < 290\text{B}$ (`VERIFIED` rang complet + `PROJECTED` scor):** Datorită entropiei măștilor clasice $M \in \mathbb{F}_2^{49.140}$, matricea clasică de cuplaj $\widetilde{W}^{(K)}$ are **rang complet** $\min(D_K, N_K)$ (`VERIFIED` empiric: `256/256` la `K=4`). Materializarea vectorului de dreapta $I_K = \Lambda^{-1} \bmod y^{N_K}$ adaugă $12 N_K$ qubiți (`Q_peak = 13.188` la `K=2`, scor **`50.321B`**), iar minimul în $Q^2 T$ se atinge la `K=6` (`Q_peak = 1.668`, `Phase_T = 380.908` T, scor **`1.900,65B`**, de **`6,55×`** peste ținta `290B`). Inversarea direcției (stocarea băncii stângi + streaming LFSR) readuce costul de `1,5M–6,0M` T. **Nicio construcție cunoscută de tip bancă densă / momente transpuse nu bate `290B` la $Q \le 889$ fără a sparge bariera spațiu-timp $Q_{\text{aux}} \cdot T_{\text{step}}$ demonstrată mai jos.** Nu se autorizează nicio construcție `.kmb` în această rundă.

---

## 1. Ancorare: contractul Benchmark II și delimitarea literaturii

**Date `CERTIFIED` (doar din arhivă) și `VERIFIED` (din surse primare):**
- **Contractul public (`VERIFIED`, [arXiv:2610.23832](https://arxiv.org/html/2610.23832) Sec. II.1 Ec. 1 & Sec. III.2 Ec. 32–43; liniile 1–28 din verificatorul oficial, citit doar read-only):** $\mathbb{F} = \mathrm{GF}(2^{12})$, modul `0x1053` ($x^{12}+x^6+x^4+x+1$), element primitiv $\alpha = 2$, $m = 4095$ puncte $x_j = \alpha^j$, $n = 70$ sindroame $S_i = \sum_{j=0}^{4094} e_j x_j^{i+1}$ ($840$ qubiți de intrare), $\operatorname{wt}(e) = k \le \ell = 35$, măști clasice independente $M_0, \dots, M_{4094}$ ($49.140$ biți clasici).
- **Modelul de cost Kickmix (`VERIFIED`, [arXiv:2610.23832](https://arxiv.org/html/2610.23832) Sec. II.1 & [BRIEF.md](../BRIEF.md)):** Doar `CCX`, `CCZ`, `CSWAP` cu toți cei 3 operanzi cuantici costă `1 T`. Operațiile pur clasice pe $M$ (inclusiv DFT pe 4095 de puncte sau XOR clasice), porțile controlate clasic `if c: Z(q)`, `if c: CX(q1,q2)`, `if c: CZ(q1,q2)`, ridicarea la pătrat Frobenius $a \mapsto a^2$ și corecția `HMR + if b: CZ` pentru produse biliniare out-of-place costă **`0 T`**. Limită de index: `< 699.050`.
- **Referință `CERTIFIED`:** `#76` are $Q = 889$, medie $T = 325.266,923695$, $R_0 = 1,1912604648115832$ (`VERIFIED`), scor **`306,231705418B`**. Ținta `< 290B` cere la $Q = 889$ un total `T < 308.026,26` (`PROJECTED`, economie `> 17.241` T), iar la $Q = 840$ cere `T < 345.010,81`.
- **Defalcarea `#76` (`VERIFIED` din [RESULTS.md](../RESULTS.md)):** `S1 + Terminal + S2` (rezolvarea ecuației cheie) costă **`192.551` T** dus-întors, în timp ce motorul de fază **`S3 + Chien`** costă `88.959 + 43.965 = ` **`132.924` T** (`S3` calculează polinomul de erori convertit $E(z) = \Omega \Lambda'^{-1} \bmod \Lambda$ în `88.959` T dus-întors, iar `Chien` scanează cele 4095 de puncte în `43.965` T, `~10,74` T/punct).
- **Corpus literatură primară:** Au fost deschise și inspectate integral **12 articole distincte (`full_text`)** acoperind algoritmi polinomiali transpuși, compoziție modulară, proiecție de puteri, coeficienți de funcții raționale (Bostan–Mori, Kinoshita–Li), operatori Cartier/de secțiune (Bostan–Christol–Dumas), matrici cu structură de deplasare, evaluare multipunct/Frobenius și baze aditive peste $\mathbb{F}_{2^r}$ — inventariate complet în [SOURCES.json](SOURCES.json).

---

## 2. Reformulare exactă (proprie, `VERIFIED`) și 4 conjecturi full-stack

### 2.1. Identitățile de bază (derivate din literatură + specifice contractului DQI)

- **Identitatea A (Compresie trace-dual, `VERIFIED`):** Deoarece $(a,b) \mapsto \operatorname{popcount}(a \,\&\, b) \bmod 2$ este o formă $\mathbb{F}_2$-biliniară nedegenerată, există o matrice fixă $D \in \mathrm{GL}_{12}(\mathbb{F}_2)$ (baza duală $\beta_0,\dots,\beta_{11}$ cu $\operatorname{Tr}(\alpha^u \beta_v) = \delta_{u,v}$) astfel încât, definind clasic $\widetilde{M}_j = D(M_j)$ (`0 T`, `0 Q`):
  $$\Phi(S; M) = \operatorname{Tr}_{\mathbb{F}/\mathbb{F}_2}\!\big(\Psi(S; \widetilde{M})\big), \qquad \Psi(S; \widetilde{M}) := \sum_{j=0}^{4094} e_j \widetilde{M}_j \in \mathbb{F}_{2^{12}}.$$
- **Identitatea B (Dualitate Mattson–Solomon / rest modular / coeficient rațional unic, `VERIFIED`):** Fie $\widehat{M}(X) = \sum_{d=0}^{4094} \hat{\mu}_d X^d$ polinomul clasic unic (DFT pe $4095 = 9\cdot 5\cdot 7\cdot 13$ puncte, `0 T`, `0 Q`) cu $\widehat{M}(\alpha^j) = \alpha^{-j}\widetilde{M}_j$. Fie $\sigma(X) = \prod_{r=1}^k(X - x_{j_r})$, $\Lambda(z) = \prod_{r=1}^k(1 - x_{j_r} z)$, și $\Omega(z) = \Lambda(z) S(z) \bmod z^{70}$ ($\deg \Omega < k \le 35$). Atunci funcționala de sindroame $\ell_e(P) = \sum_r e_{j_r} x_{j_r} P(x_{j_r})$ satisface $\ell_e(X^d) = S_d = [z^d]\frac{\Omega(z)}{\Lambda(z)}$ pentru toți $d \ge 0$ (periodicitate $4095$) și se anulează pe multiplii lui $\sigma(X)$, deci:
  $$\Psi = \sum_{d=0}^{4094} \hat{\mu}_d S_d = \left\langle \widehat{M}(X) \bmod \sigma(X), \; \mathbf{S}_{<k} \right\rangle = [z^{4094}] \left(\frac{\widetilde{M}^{\mathrm{rev}}(z)\,\Omega(z)}{\Lambda(z)}\right), \qquad \widetilde{M}^{\mathrm{rev}}(z) = \sum_{u=0}^{4094}\hat{\mu}_{4094-u} z^u.$$
  Observăm *faptul crucial al modelului Kickmix* (`VERIFIED` din Sec. II.1 al `2610.23832`): **orice formă biliniară ponderată clasic** $\operatorname{Tr}(A(S)^{\top} W(M) B(S))$ între două registre cuantice live $A(S), B(S)$ se aplică în fază exclusiv cu porți `if c: CZ(A_u, B_v)` la cost **`0 T`** și **`0 Q`**.

### 2.2. Patru conjecturi aventuroase, falsificabile (distinse clar de literatură)

| # | Conjectură speculativă full-stack (sursa de inspirație) | Mecanism principal | Status și motiv exact |
|---|---|---|---|
| **C1** | **Împerechere biliniară Hankel Baby-Step / Giant-Step** (Neiger–Salvy–Schost–Villard `2110.08354` Sec. 3.4.2; Bostan–Mori `2008.08822` Alg. 4) | Scriem $\widehat{M} = \sum_{b=0}^{G-1}\widehat{M}_b(X)(X^B)^b$, calculăm $S_{70\dots B+33}$ (`(B-36)*35` mul) și pașii giganți $V_b = X^{bB}\bmod\sigma$ (`(G-1)*c_poly` mul); contracția $\sum \hat{\mu} v_{b,j} S_m$ are **`0 T`** (`CZ`). | **FALSIFICATĂ** (`PROJECTED`): Minimul la $B^*\!\approx\!265, G^*\!\approx\!16$ cere `~17.000` mul/sens (`~1,4M` T dus-întors) + `+2.748` qubiți pt $S_{70..298}$. Fără sindroame extra ($B=36, G=114$): `~67.800` mul/sens + `Q >= 1.680`. |
| **C2** | **LFSR ciclic in-place cu auto-decalculare** (structură companion / deplasare, Bostan et al. `1703.03734`) | Păstrăm $(S_t,\dots,S_{t+34})$ și $(\sigma_0,\dots,\sigma_{34})$ exact în cei `840` qubiți de intrare (`Q ≈ 864`), pășim reversibil $S_{t+k} = \sum \sigma_i S_{t+i}$ de $4095$ ori; faza `if mu_t: Z(S_t)` costă `0 T`, iar periodicitatea $S_{t+4095}=S_t$ elimină complet returul LFSR! | **FALSIFICATĂ** (`PROJECTED`): Excelent în spațiu (`Q ≈ 864`), dar fiecare pas multiplică cuantic $\sigma_i \times S_{t+i}$: $4025 \times 35 = 140.875$ mul $\approx$ **`5,9M` T** (la `42` T/mul) — de `45×` peste buget. |
| **C3** | **Factorizare pe subcâmpul $\mathbb{F}_{2^6}$ (Normă $X^{65}$ / Subspațiu $W_6=X^{64}+X$)** (Schipani–Elia–Rosenthal `1102.4771`; Lin–Chung–Han `1404.3458`; Bhargava et al. `2205.00342`) | Proiectăm rădăcinile prin norma $N(x)=x^{65}\in\mathbb{F}_{64}^\times$ ($63$ puncte, mul pe 6 biți) sau rescriem $\widehat{M}$ clasic în baza $(X^{64}+X)$-adică. | **FALSIFICATĂ** (`PROJECTED`): Cu `k=35` erori uniforme, $\sim 27/63$ coseturi sunt lovite (fără ramificare cuantică gratuită); calculul polinomului normă $\operatorname{Res}_X(\sigma, Y-X^{65})$ sau al puterilor $(X^{64}+X)^b \bmod \sigma$ ($b=1..63$) costă tot $\Omega(k^2)$–$62$ produse modulare de grad 35 (`> 1,5M` T). |
| **C4 (Aleasă)** | **Secționare Cartier $2^K$ în caracteristică 2 + Dublare Newton printr-un singur produs mediu transpus + Streaming Itoh–Tsujii + Contracție `CZ` cu `0 T`** (Bostan–Mori `2008.08822`; Bostan–Christol–Dumas `1602.00545`; Bostan–Salvy–Schost `0804.2337`; Kinoshita–Li `2404.05177`; Lin–Chung–Han `1404.3458`) | Derivată complet în Secțiunea 3. Elimină complet rădăcinile, Chien, Forney, S3 și reducerile modulare! | **BIFURCATĂ (`VERIFIED` identitate):** **Bate `#76` în $T$ cu `-82.600` T (`50.324` vs `132.924` T)** la `K=2`, dar **eșuează în $Q^2 T$ (`>= 1.900,65B`)** din obstrucția de rang complet a lui $\widetilde{W}^{(K)}$. |

---

## 3. Derivarea exactă a Conjecturii C4 și contabilizarea completă dus + retur

### 3.1. Identitățile derivate (`VERIFIED` algebric și în `verify_cartier_phase.py`)

În caracteristică 2, ridicarea la pătrat a polinoamelor satisface $\Lambda(z)^2 = \Lambda^{(2)}(z^2)$, unde $\Lambda^{(2^s)}(z) = \sum_{j=0}^{k} \lambda_j^{2^s} z^j$ este **$\mathbb{F}_2$-liniar (`0 T`)**. Deoarece $\Lambda(0)=1$, pentru orice întreg $K \in \{0, 1, \dots, 12\}$ și $N_K := 2^{12-K}$:
$$\frac{\Omega(z)}{\Lambda(z)} = \frac{\Omega(z)\,\Lambda(z)^{2^K - 1}}{\Lambda^{(2^K)}(z^{2^K})} \equiv U^{(K)}(z) \cdot I_K^{(2^K)}(z^{2^K}) \pmod{z^{4095}},$$
unde:
1. **Factorul stâng** $U^{(K)}(z) := \Omega(z) \Lambda(z)^{2^K - 1}$ are grad $\le 34 + 35(2^K - 1) = D_K - 1$, cu $D_K := 35 \cdot 2^K$. Alegând $D_K$ puncte fixe distincte $x_0, \dots, x_{D_K-1} \in \mathbb{F}_{2^{12}}$ (cu matrice de interpolare Lagrange fixă $L^{(K)}_{i, d}$, astfel încât $u_d = \sum_i L^{(K)}_{i, d}\, U^{(K)}(x_i)$), **absorbim clasic întreaga interpolare Lagrange și DFT-ul Mattson–Solomon** în matricea clasică (`0 T`, `0 Q`):
   $$\widetilde{W}^{(K)}_{i, t} := \sum_{d=0}^{\min(D_K,\,4095-2^K t)-1} \hat{\mu}_{d + 2^K t} \, L^{(K)}_{i, d}, \qquad 0 \le i < D_K, \;\; 0 \le t < N_K.$$
   Obținem **Identitatea D (Cartier-Split Pointwise-Streamed Bilinear Phase, `VERIFIED`)**:
   $$\boxed{\Phi(S; M) = \sum_{i=0}^{D_K - 1} \operatorname{Tr}_{\mathbb{F}_{2^{12}}/\mathbb{F}_2}\!\left( \Omega(x_i)\,\Lambda(x_i)^{2^K - 1} \cdot \sum_{t=0}^{N_K - 1} \widetilde{W}^{(K)}_{i, t} \, \iota_t^{2^K} \right)}$$
   unde $I_K(y) = \sum_{t=0}^{N_K-1} \iota_t y^t := \Lambda(y)^{-1} \bmod y^{N_K}$.
2. **Factorul drept — Identitatea C (Dublare Newton în caracteristică 2 printr-un singur produs mediu transpus, `VERIFIED`):**
   Dacă $\Lambda(y) I_m(y) \equiv 1 \pmod{y^m}$, ridicarea la pătrat în caracteristică 2 dă $\Lambda(y)^2 I_m(y)^2 \equiv 1 \pmod{y^{2m}}$, deci:
   $$I_{2m}(y) = \Lambda(y) \cdot I_m^{(2)}(y^2) \bmod y^{2m}.$$
   Deoarece primii $m$ coeficienți ai lui $I_{2m}$ coincid cu $I_m$, calculăm **doar jumătatea superioară out-of-place** $I_{m \dots 2m-1}$. Descompunând $\Lambda(y) = \Lambda_e(y^2) + y \Lambda_o(y^2)$ ($\deg \Lambda_e, \Lambda_o \le 17$, lungime $L \le 18$), cele $m/2$ componente pare și cele $m/2$ impare sunt **două produse medii pe exact același vector** $I_m^{(2)}(w)$:
   $$[y^{2r}] I_{2m} = [w^r]\big(\Lambda_e(w)\, I_m^{(2)}(w)\big), \qquad [y^{2r+1}] I_{2m} = [w^r]\big(\Lambda_o(w)\, I_m^{(2)}(w)\big), \qquad r \in [m/2, m-1].$$
   Prin **transpunerea evaluării multipunct** (principiul lui Tellegen, Bostan–Lecerf–Schost 2003 / Bostan–Salvy–Schost `0804.2337`), produsul mediu $(m/2 + L - 1) \times L \to m/2$ are rang biliniar exact $M_m = m/2 + \min(18, m) - 1$: evaluăm pe $M_m$ puncte fixe ale lui $\mathbb{F}_{2^{12}}$ (`0 T` prin Vandermonde / bază aditivă `1404.3458`), iar la fiecare punct $x_p$ produsele $\alpha_p \cdot \Lambda_e(x_p)$ și $\alpha_p \cdot \Lambda_o(x_p)$ **partajează exact același operand** $\alpha_p$ (`paired62 = 62 T` per pereche din `F-DQI-05`!).

### 3.2. Planificarea cu memorie minimă și contabilizarea explicită a fiecărui produs + retur

- **Partea dreaptă ($I_K$, forward + retur):** Pornim cu $I_1 = 1$, $I_2 = 1 + \lambda_1 y$ (`0 T`), apoi dublăm $m = 2, 4, \dots, N_K/2$. La fiecare pas $m$, stream-uim pe rând câte un punct $p \in [0, M_m-1]$: calculăm perechea $(q_e, q_o) = (\alpha_p \Lambda_e(x_p), \alpha_p \Lambda_o(x_p))$ (`62 T`, `24` qubiți temporari), acumulăm liniar (`0 T`) în registrele proaspete $I_{m \dots 2m-1}$, și decalculăm $(q_e, q_o)$ cu **`HMR + CZ` (`0 T`)** deoarece $(\Lambda, I_{0..m-1})$ rămân nemodificate. **Returul final al lui $I_K$:** în ordine inversă $m = N_K/2 \to 2$, fiecare bloc $I_{m \dots 2m-1}$ este biliniar în $(\Lambda, I_{0..m-1})$, deci se decalculează cu **`HMR` + `if b: CZ(\Lambda, I_{0..m-1})` la cost exact `0 T`!**
- **Partea stângă ($U^{(K)}$, streaming 1 punct odată + retur):** Pentru $i = 0, \dots, D_K-1$:
  1. Calculăm liniar $\omega_i = \Omega(x_i)$ și $b = \Lambda(x_i)$ (`0 T`, `24` qubiți).
  2. Calculăm $v_i = \omega_i \cdot b^{2^K-1}$ prin lanțul de adunare Itoh–Tsujii (ex. la `K=2`: $b_3 = b \cdot b^2$, $v_i = \omega_i \cdot b_3$ — `2` produse; la `K=4`: $b_3$, $b_{15}=b_3 \cdot b_3^4$, $v_i = \omega_i \cdot b_{15}$ — `3` produse), taxând conservator `42 T` pe fiecare produs variabilă×variabilă (chiar și pentru formele unare $b^3, u^5$).
  3. Aplicăm faza $\operatorname{Tr}(v_i \sum_t \widetilde{W}^{(K)}_{i,t} \iota_t^{2^K})$ cu `if bit: CZ(v_i, iota_t)` (**`0 T`**). Rândul clasic $\widetilde{W}^{(K)}_{i,\cdot}$ are doar $12 N_K \le 12.288$ biți clasici live simultan (respectând confortabil limita de index `< 699.050`).
  4. Decalculăm $v_i, \dots, b_3$ în ordine inversă prin **`HMR + CZ` (`0 T`)** (toți factorii anteriori sunt live!), apoi curățăm $\omega_i, b$ prin CNOT (`0 T`). Scratch total pentru stream-ul stâng: **`<= 60` qubiți** (4–5 registre $\mathbb{F}_{2^{12}}$).

### 3.3. Registrul exact de porți, qubiți și scor (`VERIFIED` numeric în `verify_cartier_phase.py`, `PROJECTED` pentru circuit)

S-a presupus `S1 + Terminal + S2 = 192.551 T` (`VERIFIED` din `#76`, [RESULTS.md](../RESULTS.md)), `mul12 = 42 T`, `paired62 = 62 T`, `HMR` cu `0 T` la retur, `Q_peak = 840 + 12 N_K + 60` (fără suprapunere de registre).

| $K$ | $D_K$ | Pași IT | Left T (dus+retur) | $N_K$ | Perechi Newton | Right T (dus+retur) | **Total Phase T** | **`Q_peak`** | **Scor `PROJECTED`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35 | 0 | 0 | 4096 | 2.192 | 135.904 | 135.904 | 50.052 | 980.224,33B |
| 1 | 70 | 1 | 2.940 | 2048 | 1.151 | 71.362 | 74.302 | 25.476 | 206.319,99B |
| **2** | **140** | **2** | **11.760** | **1024** | **622** | **38.564** | **50.324** | **13.188** | **50.320,79B** |
| 3 | 280 | 3 | 35.280 | 512 | 349 | 21.638 | 56.918 | 7.044 | 14.745,59B |
| 4 | 560 | 3 | 70.560 | 256 | 204 | 12.648 | 83.208 | 3.972 | 5.182,69B |
| 5 | 1.120 | 4 | 188.160 | 128 | 123 | 7.626 | 195.786 | 2.436 | 2.745,18B |
| **6** | **2.240** | **4** | **376.320** | **64** | **74** | **4.588** | **380.908** | **1.668** | **1.900,65B** |
| 7 | 4.480 | 5 | 940.800 | 32 | 41 | 2.542 | 943.342 | 1.284 | 2.230,87B |

*Verificare de sensibilitate (`VERIFIED` în script):* Chiar și la preț conservator de `51 T/mul` fără partajare `paired62` (`102 T`/pereche), la `K=2` avem `Left = 14.280 T`, `Right = 63.444 T`, **`Phase_T = 77.724 T`** — tot cu **`55.200 T` sub `S3 + Chien` (`132.924 T`)**!

---

## 4. Catalogul eșecurilor băncilor dense și comparație cu barierele vechi

Comparând rezultatele noastre independente cu [RESULTS.md](../RESULTS.md) și [05_BIBLIORAFT_ESECURI_SI_TEORII.md Partea II](file:///D:/tri-model-blitz/00-alphaevolve-arena/MASTER_ARCHIVE/05_BIBLIORAFT_ESECURI_SI_TEORII.md) (`F-DQI-01`, `F-DQI-05`, `F-DQI-08`, `F-DQI-09`), obținem un catalog unificat care explică **de ce toate băncile dense eșuează în $Q^2 T$** fără a repeta calculele vechi:

1. **Obstrucția de entropie/rang pentru orice contracție biliniară $\operatorname{Tr}(A(S)^{\top} W(M) B(S))$ (`VERIFIED` demonstrat):** Pentru sindroame de greutate 1 (valide cu $k=1 \le 35$), funcționala $M \mapsto \Phi(S; M)$ generează întregul spațiu $\mathbb{F}_2^{49.140}$. Prin urmare, dimensiunile $D, N$ ale celor două ramuri trebuie să satisfacă $D \cdot N \ge 4095$ (peste $\mathbb{F}_{2^{12}}$) și $\operatorname{rank}_{\mathbb{F}_{2^{12}}}(W(M)) = \min(D, N)$ (`VERIFIED` empiric: `256/256` la `K=4`). Astfel, cel puțin o ramură trebuie materializată cu $\ge 12\min(D, N)$ qubiți, altfel costul se înmulțește cu $\min(D, N)$ prin recomputare.
2. **Eșecul băncii de resturi / Baby-Giant (`F-DQI-08` extins, C1):** Deși `CZ` face contracția de fază gratuită (`0 T`), pașii giganți $V_b = X^{bB}\bmod\sigma$ implică produse polinomiale cuantic×cuantic (`>= 17.000` mul) și bancă de $\ge 2.748$ qubiți.
3. **Eșecul băncii Frobenius / Cartier-Split în $Q^2 T$ (C4):** Deși C4 **zdrobește bariera de Toffoli** a vechii piste `Residue` din `F-DQI-08` (`50.324` T față de milioanele de T ale schemelor clasice de resturi!), produsul $D_K \cdot N_K = 35 \cdot 4096$ este invariant în $K$. Orice $K$ din zona ieftină în $T$ ($K \in \{2,3,4\}$) plătește $\Delta Q \in [3.072,\, 12.288]$ qubiți (`Q^2` de `20×–220×` mai mare decât $889^2$, confirmând structural `F-DQI-09`).
4. **Eșecul streaming-ului pur (C2 și decimation window transpus Kinoshita–Li `2404.05177`):** Încercarea de a elimina cei $12 N_K$ qubiți prin transpunerea lanțului Newton $L_m(\Lambda)^\top$ (piramidă de decimare cu fereastră glisantă de lățime 36) sau prin LFSR in-place (`Q ≈ 864`) distruge gruparea FFT/evaluare: costul sare brusc de la `31 T`/scalar la `35 × 42 = 1.470 T`/scalar (`~6,0M` T).
5. **De ce Chien supraviețuiește la $Q = 889$:** Chien ocupă singurul colț extrem $(D=1, N=4095)$ unde pasul de avansare $\alpha^{-j} \mapsto \alpha^{-(j+1)}$ este **cuantic × clasic (`0 T`)**, plătind doar testul de zero (`~10,74` T/punct, `43.965` T total) în `<= 14` linii de paritate (`F-DQI-01`), în timp ce în domeniul momentelor pasul de avansare este **cuantic × cuantic** ($\Lambda \times S$).

---

## 5. Verificare experimentală, pasul lipsă, primul mod de eșec și condiție de ieșire

- **Test executat (`VERIFIED`):** Scriptul original [verify_cartier_phase.py](verify_cartier_phase.py) (Apache-2.0, stdlib Python `-B`, single-thread) a verificat bit-exact peste $\mathrm{GF}(2^{12})$ (`0x1053`, $\alpha=2$):
  1. Rangul biliniar exact $M = 33$ al produsului mediu transpus ($16 \times 18 \to 16$) via inversă Vandermonde explicită;
  2. Harta duală $D$ (toate cele 144 perechi de bază) și DFT-ul clasic Mattson–Solomon pe 4095 puncte;
  3. Identitățile A, B, C și D pe 10 instanțe cu greutăți $k \in \{0, 1, 7, 19, 31, 35\}$ pentru toate tăieturile $K \in \{0,1,2,3,4\}$ (inclusiv verificare rând-cu-rând pe $\widetilde{W}^{(2)}$);
  4. Rangul complet `256/256` al matricei de cuplaj $\widetilde{W}^{(4)}$.
  5. **Amprentă resurse (`VERIFIED`):** Rulaj `< 2 s`, `Peak RSS = 24,70 MB` măsurat prin `K32GetProcessMemoryInfo` (limită `400 MB`).
- **Pasul lipsă pentru a face C4 competitivă sub `290B`:** O metodă *neliniară în $M$* (preprocesare clasică neliniară pe măștile $M$ care comprimă contracția biliniară sub rangul $\min(D_K, N_K)$ fără ramificare pe sindrom) SAU o schemă de *evaluare cuantic×clasic* a recurenței $I_K$ fără a stoca cei $N_K$ coeficienți — niciuna nu există în literatura inspectată; mai mult, liniaritatea lui $\Phi(S;M)$ în $M$ blochează compresia de rang pe forme $M$-liniare.
- **Primul mod exact de eșec:** Încălcarea bugetului de lățime $Q$ (deja la `K=7`, cea mai mică bancă dreaptă `N_7 = 32` necesită `Q_peak = 1.284`, unde chiar `S1+Term+S2` singur ar necesita `Phase_T < -44.000` T pentru `< 290B`!).
- **Condiție de ieșire (Exit Condition):** **Închidem pista „funcțională biliniară transpusă de momente peste $(D_K, N_K)$” ca înlocuitor direct al `S3+Chien` în metrica $Q^2 T < 290\text{B}$.** Redeschiderea merită **exclusiv** dacă: (a) metrica s-ar schimba la cost pur de Toffoli (unde C4 la `K=2` economisește imediat **`~82,6k` T**), SAU (b) un alt membru al consiliului (ex. `neon_moments` / `neon_geometry`) găsește un operator de evaluare *în domeniul pozițiilor* care elimină `S3` (`88.959` T) păstrând colțul $D=1$ (`Q <= 889`) fără a materializa cei 35 de coeficienți convertiți $E(z)$.
