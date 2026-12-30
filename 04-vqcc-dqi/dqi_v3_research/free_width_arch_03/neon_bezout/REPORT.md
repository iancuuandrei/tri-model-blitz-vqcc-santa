<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI consiliul 03 · Identități Bézout, stocare dinamică divizată și forfecare comună (`neon_bezout`)

**Verdict final.** **EXCLUDERE PENTRU ȚINTA GLOBALĂ <300 B / <290 B** a familiei de programe reversibile bazate pe stocare dinamică divizată în $D C + z^2 Q E = 1$ și $N Q + D P = z^{2m-2}$ (forfecare comună fără $F_r$ și comutare de sufix în baza $C$), cu **DOUĂ PRIMITIVE CONSTRUCTIVE NESINGULARE VERIFICATE PE PORȚI** la $\le 888\text{ Q}$ (`pack_C_9` la $2.016\text{ T}$ pe sens, $876\text{ Q}$; `bezout_open_9` la $1.386\text{ T}$ pe sens, $888\text{ Q}$, cu $37\%$ mai ieftin și fără singularitatea $E_0 = 0$ față de `opening.py`). Niciun câștig net global nu este validat (`build: false`, `net_saving: null`). **CERTIFIED** rămâne `#76` ($306{,}231705418\text{ B}$, $q = 889$, $325.266{,}923695\text{ T}$ taxate).

---

## 1. Identitățile Bézout și cele patru relații încrucișate

Lucrăm exclusiv pe instanța structurată Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F}_{2^{12}}$ (caracteristica doi, cel mult $35$ erori distincte nenule). La o tăietură normală $m \ge 1$ ($r = 35 - m$), definim reziduul adiacent $C$ prin $Q S + P = z^{2m-2} C \pmod{z^{70}}$, alături de $D S + N = z^{2m} E \pmod{z^{70}}$ și $N Q + D P = z^{2m-2}$. Eliminarea lui $S$ dă cele două identități duale de determinant:

$$D C + z^2 Q E = 1 \pmod{z^{2r+2}}, \qquad N C + z^2 P E = S \pmod{z^{\min(70, 2r+2)}},$$

cu $D_0 = C_0 = 1$ și $C_1 = D_1$ **necondiționat** pe orice intrare validă. Pentru orice bloc care avansează de la $m$ la $m + t$ ($t \ge 1$) cu matricea de tranziție

$$M_t = \begin{pmatrix} v & z^2 u \\ q_t & z^2 p_t \end{pmatrix}, \qquad v(0)=1, \quad \deg v \le t, \quad \deg u, \deg q_t < t, \quad \deg p_t < t - 1, \quad v p_t + u q_t = z^{2t-2},$$

ambele jumătăți — perechea de polinoame $(D, Q)$ și perechea de reziduuri $(E, C)$ — evoluează prin **exact aceeași forfecare**:

$$\begin{pmatrix} A \\ B \end{pmatrix} = \begin{pmatrix} v & z^2 u \\ q_t & z^2 p_t \end{pmatrix} \begin{pmatrix} D \\ Q \end{pmatrix}, \qquad \begin{pmatrix} z^{2t} E' \\ z^{2t-2} C' \end{pmatrix} = \begin{pmatrix} v & u \\ q_t & p_t \end{pmatrix} \begin{pmatrix} E \\ C \end{pmatrix}.$$

Înmulțirea lui $(A, B)$ cu $E$, respectiv cu $C$, și substituția $D C + z^2 Q E = 1$ furnizează cele **patru identități Cross-Bézout** și relațiile inverse de îmbinare:

| Identitate | Formulă exactă | Congruență de prefix și singularitate |
|---|---|---|
| **(1a)** | $A E + u = z^{2t} D E'$ | $A E \equiv u \pmod{z^{2t}}$ — singulară când $E_0 = 0$ (baza rundei 02) |
| **(1b)** | $B E + p_t = z^{2t-2} D C'$ | $B E \equiv p_t \pmod{z^{2t-2}}$ — singulară când $E_0 = 0$ |
| **(2a)** | $A C + z^{2t+2} Q E' = v$ | **$A C \equiv v \pmod{z^{2t+2}}$ — NECONDIȚIONAT NESINGULARĂ ($C_0=v_0=A_0=1$)** |
| **(2b)** | $B C + z^{2t} Q C' = q_t$ | **$B C \equiv q_t \pmod{z^{2t}}$ — NECONDIȚIONAT NESINGULARĂ ($C_0=1$)** |
| **Inversă** | $p_t A + u B = z^{2t-2} D$, $q_t A + v B = z^{2t} Q$ | Recuperează $(D, Q)$ exact fără a păstra istoric de pași |

**VERIFIED (pe cuvinte, toate cele $103.078$ cazuri).** În [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_bezout/check.py), toate identitățile de mai sus au fost verificate cu $0$ erori pe lotul ponderat ($102.400$), istoric ($14$) și dirijat ($664$, acoperind toate cele $19$ tăieturi $m = 0\dots 18$ și salturi până la $35$).

---

## 2. Teorema 1: Stocare dinamică divizată, clasificare de singularități și pragul $m = 23$

**Teorema 1 (Unicitatea împachetării nesingulare în $70$ de cuvinte și orizontul critic $m = 23$).**
La tăietura $m \ge 1$ ($r = 35 - m$), considerăm cele patru serii din $D C + z^2 Q E = 1 \pmod{z^{2r+2}}$.

1. **Partea pozitivă (împachetare $C$-în-$D$).** Pentru orice $0 \le K \le \min(m, 2r - 1)$, reprezentarea în exact $70$ de cuvinte ($840$ qubiți)
   $$\mathcal{S}_D(m, K) = \big(C[1:K+1],\; D[K+1:m+1],\; Q[0:m],\; E[0:2r]\big)$$
   este în **involuție reversibilă exactă și necondiționat nesingulară** cu $(D[1:m+1], Q[0:m], E[0:2r])$ prin $D C = 1 + z^2 Q E \pmod{z^{K+1}}$, deoarece $D_0 = C_0 = 1$ identic. Deoarece $C_1 = D_1$, doar $K - 1$ cuvinte ($D_2\dots D_K \leftrightarrow C_2\dots C_K$) se modifică efectiv.
2. **Pragul critic $m = 23$.** Orizontul maxim al prefixului împachetabil este $K_{\max}(m) = \min(m, 69 - 2m)$.
   - Pentru $m \in \{18, 19, 20, 21, 22\}$: $69 - 3m > 0$ cuvinte înalte din $C$ ($15, 12, 9, 6, 3$ cuvinte, respectiv) nu încap în $D$.
   - Pentru **$m \ge 23$**: $2r - 1 = 69 - 2m \le m$, deci **întregul reziduu adiacent activ $C[1:2r]$ încape în $D[1:2r]$**, lăsând $3m - 69$ cuvinte superioare ale lui $D$ ($0$ la $m=23$, crescând cu $3$ pe pas până la $35$ la $m=35$) neatinse.
3. **Obstacolele de singularitate ale alternativelor.**
   - *Împachetarea lui $C$ în $Q$* ($Q E = (1 + D C)/z^2$) devine singulară ori de câte ori $E_0 = 0$.
   - *Împachetarea lui $C$ în $E$* devine singulară ori de câte ori $Q_0 = 0$.
   - *Împachetarea nealiniată* a unui bloc deplasat $C[I_C]$ în locul $D[I_D]$ cu $I_C \ne I_D$ (de exemplu, $C[16:34]$ în $D[1:19]$ la $m = 18$ pentru a acoperi coada) are Jacobian $\partial C_{c_a}/\partial D_{d_b} = [(1 + z^2 Q E)/D^2]_{c_a - d_b}$; la $W = D^2$ (inclusiv starea validă $D = 1, Q = 0, E = 0$), rangul Jacobianului $18 \times 18$ colapsează de la $18$ la **$3$**.

**VERIFIED (dovezi cantitative din [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_bezout/receipt.json)).**
- Involuția $\mathcal{S}_D(m, K_{\max})$ a trecut cu $0$ erori pe toate cele $102.414$ cazuri locale și toate cele $506$ cazuri dirijate cu $m \ge 1$ ($158$ cazuri dirijate au $m = 0$).
- Rangul afin binar măsurat pe $2.048$ stări valide ale hărții $\mathcal{S}_D$ este exact **$840 / 840$** atât la $m = 18$ (SHA `9b516f0d0371e79f77e641765102be9f67fd124fb12d2e12b19afe3c2e6ec860`), cât și la $m = 23$ (SHA `ad5b9983f7e2e64114d7fb32c8035266de42fc1198e914879ac1abe0b9b926a1`).
- Martori reali de singularitate pentru hărțile respinse: pe lotul local ($102.414$), $E_0 = 0$ apare de **$57$** ori la tăietura inițială și de **$152$** ori la $m = 23$; $Q_0 = 0$ apare de **$30$** ori la tăietura inițială și de **$24$** ori la $m = 23$ ($D_m = 0$ apare de $26$ ori). Pe lotul dirijat ($664$), $E_0 = 0$ apare de **$260$** ori la tăietură și $23$ ori la $m = 23$, iar $Q_0 = 0$ de **$60$** ori la tăietură și $31$ ori la $m = 23$.

---

## 3. Teorema 2: Forfecare reversibilă fără $F_r$ în $4r - 1$ cuvinte și îmbinare în loc Sylvester–LDU

1. **Forfecarea directă fără $F_r$ pe $(E, C)$ cu conservarea exactă a $4r - 1$ cuvinte.**
   La orice pas de salt $h = 1 + \mathrm{ord}_z E \ge 1$ ($U = E/z^{h-1}$, $\rho = U_0$), deoarece $z^2 Q E \equiv 0 \pmod{z^{h+1}}$, din $D C + z^2 Q E = 1$ rezultă $D^{-1} \equiv C \pmod{z^{h+1}}$, deci
   $$\alpha = \frac{\rho C}{U} \pmod{z^{h+1}}, \qquad z^{h+1} E' = \alpha U + \rho C, \qquad C'_{\text{full}} = \frac{U}{\rho}.$$
   Pentru a evita materializarea lui $F_r = E/C$ și a păstra reversibilitatea exactă la **orice** salt $h \ge 1$ și orice terminare timpurie, înghețăm la fiecare pas exact $h + 1$ cuvinte de vârf din $C'_{\text{full}}[2r-2h : 2r-h+1]$ (sau $h$ cuvinte când $r = h$) plus $h - 1$ cuvinte neconsumate din $C[2r-h+1 : 2r]$. Suma cuvintelor vii rămâne constantă la exact $(2r-2h) + (2r-2h-1) + 2(t+h) + 2(t+h) \to \mathbf{4r - 1}$ (alături de $Q$, exact $70$ de cuvinte la $m = 23$). Returul desface parametrii $(h, \rho, \alpha)$ doar din perechea $(v, q_t)$ fără nicio bandă externă de salturi.
2. **Îmbinarea în loc Sylvester–LDU pentru $2t \le m$.**
   Fixând $Q_{\text{lo}} = Q[0:m-t]$, $u[0:t]$ și $v[1:t+1]$, aplicația afină pe $m + t$ cuvinte
   $$\Phi_{Q_{\text{lo}}, u, v}:\; \big(D[1:m+1],\; Q[m-t:m]\big) \;\longmapsto\; A[1:m+t+1] = (D v + z^2 Q u)[1:m+t+1]$$
   se reduce la o parte joasă unitriunghiulară ($v_0 = 1$) și blocul Sylvester $(2t - 1) \times (2t - 1)$ al perechii $(v, u)$. Din $v p_t + u q_t = z^{2t-2}$ și $v(0) = 1$ rezultă $\gcd(v, u) = 1$ și $(v_t, u_{t-1}) \ne (0, 0)$, deci **determinantul Sylvester este necondiționat nenul** chiar când $u_0 = 0$, $v_t = 0$ sau $u_{t-1} = 0$. Apoi $B$ rezultă prin factorizarea LDU a matricei $M_t$:
   $$B[0:2t] = \left(\frac{q_t A}{v}\right)[0:2t], \qquad v \cdot B[2t:m+t] = Q_{\text{lo}} + (q_t A)[2t:m+t] + \left\lfloor \frac{v B[0:2t]}{z^{2t}} \right\rfloor \pmod{z^{m-t}}.$$

**VERIFIED (traseu complet $m \to 23 \to 35$ pe toate cele $103.078$ cazuri).**
- Amprentele canonice (`frame_sha` și `final_DQ_sha`) obținute prin `check.py` coincid identic cu `sweep.json` din runda 02:
  - Local ($102.414$): `frame_sha = dcb2b5fad77ec69803894c5bcca27f83be273d53ed5655215f064db58b671ee7`, `final_DQ_sha = 4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174`.
  - Dirijat ($664$): `frame_sha = c4c067eca8154ff60b2732725ba8c82a06f52b2275581db625991b6738129129`, `final_DQ_sha = eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852`.
- Blocul Sylvester–LDU a trecut cu $0$ matrice singulare pe $102.414$ blocuri de intrare + $99.368$ sufixe locale (restul de $2.946$ fiind exact cele $2.818$ cazuri cu $t = 12$, unde $2t = 24 > 23$, plus $128$ terminări timpurii $t = 0$ la $m = 23$) și $300 + 210$ blocuri/sufixe dirijate.

---

## 4. Două prototipuri fizice la nivel de porți ($\le 888\text{ Q}$, 0 singularități, toate cele $103.078$ cazuri)

Pentru ancora $m = 18, t = 5$ ($18 \to 23$) am sintetizat și reluat explicit în ambele sensuri pe `ExactGateSim` două circuite **necondiționate** (fără bit de ramură $c$, fără `inv_into`, fără ocolire la $E_0 = 0$ sau $Q_0 = 0$) folosind involuția Newton în două jumătăți ($2d \ge K + 1$, cu $d = 5$ la $K = 9$):

1. **`pack_C_9` ($D[1:10] \leftrightarrow C[1:10]$ prin $D C = 1 + z^2 Q E \pmod{z^{10}}$):**
   - Port activ: $25$ cuvinte ($D[1:10], Q[0:8], E[0:8]$); $3$ cuvinte auxiliare curate ($36$ qubiți) $\implies$ vârf exact **$876\text{ Q}$** (incluzând cele $840$ fire de date).
   - Folosește identitatea de caracteristică doi $C_0 \leftrightarrow W_0/D_0$ pe $3$ cuvinte ($W_0 \to C_0$ în doar $3$ produse), pasul Newton $D_0 C_1 = C_0 D_1 + W_1 + \lfloor D_0 C_0/z^5\rfloor$ și ștergerea HMR în $0\text{ T}$ a lui $W_0 = (Q[0:3] E[0:3]) \bmod z^3$.
   - **VERIFIED:** **$2.016\text{ T}$ ($48$ produse) pe sens** ($4.032\text{ T}$ dus-întors), $36$ HMR pe sens ($72$ dus-întors), **$7.421.616$ perechi semn HMR–intrare verificate** ($7.372.800$ ponderate + $1.008$ istorice + $47.808$ dirijate), $0$ erori de valoare, $0$ erori de fază externă, $0$ scratch murdar. Procesează $100\%$ din lotul local ($102.414/102.414$), inclusiv cele $57$ cazuri $E_0 = 0$ și $30$ cazuri $Q_0 = 0$ fără nicio ocolire (pe lotul dirijat, cele $461$ cazuri $m \ge 9$ rulează direct, iar cele $203$ cazuri $m < 9$ completate cu zero verifică aceeași involuție fără singularități).
2. **`bezout_open_9` ($C[1:10] \leftrightarrow A[1:10]$ prin identitatea Cross-Bézout $A C \equiv v \pmod{z^{10}}$):**
   - Port activ: $14$ cuvinte ($C[1:10], v[1:6]$); $4$ cuvinte curate ($48$ qubiți) $\implies$ vârf exact **$888\text{ Q}$** ($\le 889\text{ Q}$), **0 HMR** (pur unitar `CX + CCX + SWAP`).
   - **VERIFIED:** **$1.386\text{ T}$ ($33$ produse) pe sens** ($2.772\text{ T}$ dus-întors), $0$ erori de valoare/fază/scratch pe toate cele $103.078$ cazuri.
   - **Comparație directă cu `opening.py` din runda 02** ($2.202\text{ T}$ pe sens, $883\text{ Q}$, cu bit $c$ furnizat și ocolire obligatorie la $E_0 = 0$): `bezout_open_9` economisește **$816\text{ T}$ pe sens ($37\%$)**, elimină complet `conditional_reciprocals` și HMR, și reproduce exact $A[1:10]$ pe **$102.362 / 102.362$ ($100\%$) cazuri ponderate cu $m = 18$** (inclusiv toate cele $19$ cazuri cu $E_0 = 0$ și toate cele $100$ terminări timpurii!) și $14/14$ istorice.
   - **Salturi nesuportate marcate explicit:** pe lotul dirijat ($285$ cazuri cu $m = 18$), $275$ potrivesc exact $A[1:10]$ (inclusiv $36$ cu $E_0 = 0$ și $107$ terminări timpurii), iar exact **$10$ cazuri dirijate** (și **$0$ ponderate/istorice**) au un salt care sare strict peste $m = 23$ ($k_{\text{end}} < 23, V \ne 0$); acolo $A C \equiv v$ ține doar modulo $z^{2t+2} < z^{10}$, deci circuitul rămâne o involuție reversibilă fără singularități, dar necesită tratare separată pentru pragul $23$.

| Circuit fizic VERIFIED | Port (cuvinte) | T dus | T întors | Vârf Q (incl. 840) | HMR / probă (dus+întors) | Verificări HMR | Amprentă ieșire (weighted) |
|---|---:|---:|---:|---:|---:|---:|---|
| `pack_C_9` ($D[1:10]\leftrightarrow C[1:10]$) | 25 | **2.016** | **2.016** | **876 Q** | 72 | **7.421.616** | `6b3eb88fa03d...91b4989` |
| `bezout_open_9` ($C[1:10]\leftrightarrow A[1:10]$) | 14 | **1.386** | **1.386** | **888 Q** | 0 | 0 | `dac72a5241dd...3614493e` |
| *Referință runda 02 `opening.py` ($A H \equiv u$)* | *14 + $c$* | *2.202* | *2.202* | *883 Q* | *—* | *113.798.112* | *ocolește $E_0=0$ (157 ponderate)* |

---

## 5. Audit exhaustiv de resurse (65.536 partiții, $q = 889\dots 1150$) și dovada obstrucției globale

**PROJECTED.** La $q = 889$, plafonul strict pentru partea înlocuită (ambele sensuri, acordând gratuit $Q \to N$ final) este **$90.860{,}054\text{ T}$** ($1.081$ produse/sens la $84\text{ T}$) pentru $300\text{ B}$ și **$80.238{,}459\text{ T}$** ($955$ produse/sens) pentru $290\text{ B}$, față de reperul rundei 02 (`frontier.py`: $1.217$ produse/sens $= 102.228\text{ T} \implies 310{,}703\text{ B}$). Am evaluat exhaustiv toate cele $65.536$ de partiții fixe ale drumului normal $18 \to 35$ și toate cele $262$ de lățimi $q \in [889, 1150]$ (optimul de lățime rămâne $q = 889$ în toate cele șase modele).

| Model PROJECTED (traseu normal $18 \to 35$, optim peste $q \in [889,1150]$) | Partiție optimă | Produse / sens | T ambele sensuri | Scor la 889 Q | Marja vs 300 B |
|---|---|---:|---:|---:|---:|
| Reper runda 02 (`frontier.py`) | `(23,27,30,33,35)` | 1.217 | 102.228 | 310,703 B | −11.368 T |
| **B0**: Forfecare comună pas cu pas pe $(D,Q)$ și $(E,C)$ | pas unitar | 1.462 | 122.808 | 330,078 B *(+1224 Q)* | −31.948 T |
| **B1**: Zero-$F$ Split-Bézout **optimist** (out-of-place, 65.536 partiții) | `(25,30,35)` | **1.075** | **90.300** | **299,473 B** | **+560 T** |
| **B1 + DOAR `pack_C_9` verificat** pe cele două blocuri $K=9$ din `(25,30,35)` | `(25,30,35)` | 1.155 | 97.020 | **305,799 B** | **−6.160 T** |
| **B1p**: Toate 65.536 partițiile, **DOAR împachetarea Newton în loc** (restul optimist!) | `(23,27,31,35)` | 1.170 | 98.280 | **306,986 B** | **−7.420 T** |
| **B2**: Toate 65.536 partițiile, **complet în loc** (Newton + Sylvester–LDU + `schedule`) | `(23,27,30,33,35)` | 1.217 | 102.228 | **310,703 B** *(0 blocuri BZ)* | **−11.368 T** |
| *Același `(25,30,35)` evaluat complet în loc* | `(25,30,35)` | *1.962* | *164.808* | *369,620 B* | *−73.948 T* |
| **Sufix unic Zero-$F$** la pragul optim $m_* = 27$ ($r = 8$, tot $C$ în $D$) | `23,27 -> BZ(35)` | 1.146 | 96.264 | 305,088 B *(340,438 B în loc)* | −5.404 T |
| **B3 (contrafactual local-$F_r$)** la $m_* = 28$ cu `refresh(r)` real | `23,28 -> F7(35)` | 1.149 | 97.748 | 306,485 B *(338,672 B în loc)* | −6.888 T |
| **B3 (contrafactual dublu)** la $m_* = 23$, acordând gratuit `refresh(12)` + out-of-place | `23 -> F12(35)` | ~1.074 | 90.228 | 299,405 B | +632 T |

### De ce este exclusă familia Split-Bézout pentru <300 B la 889 Q (mecanism exact)

Deși împachetarea parțială a lui $C[1:2t]$ în $D[1:2t]$ amortizează actualizarea lui $(D, Q)$ de la $O(m \cdot t)$ la $O(m + t)$ — permițând modelului optimist out-of-place **B1** să coboare aparent la **$1.075$ produse/sens ($299{,}473\text{ B}$)** pe partiția în trei blocuri `(18→25→30→35)` — marginea de sub $300\text{ B}$ este de numai **$560\text{ T}$ ($6{,}67$ produse/sens)** și este distrusă de **trei penalizări ireductibile de reversibilitate în loc**:

1. **Penalizarea de dus-întors $D \leftrightarrow C$ (verificată fizic la nivel de porți).** Pe cele două blocuri cu $t = 5$ ($K = 9$) din `(25, 30, 35)`, modelul optimist taxează $2 \times 28 = 56$ produse pentru împachetare + despachetare, dar circuitul fizic optim Newton `pack_C_9` ($876\text{ Q}$, cu condiția exactă $2d \ge K + 1$) costă **$2 \times 48 = 96$ produse** ($+40$ produse pe bloc). Simpla înlocuire a acestor două blocuri cu costul verificat pe porți urcă `(25, 30, 35)` de la $299{,}473\text{ B}$ la **$305{,}799\text{ B}$**. Mai tare, înlocuind **doar** tariful de împachetare cu `pack_cost_inplace_newton(K)` pe toate cele $65.536$ de partiții (**B1p**, păstrând îmbinarea out-of-place și cozile `tri` gratuite!) elimină complet sub-$300\text{ B}$: optimul global devine **$1.170$ produse/sens ($306{,}986\text{ B}$)**, peste pragul `#76`. În plus, pentru $K \ge 12$, condiția $2d \ge K + 1$ depășește cele $4$ cuvinte curate disponibile la $889\text{ Q}$.
2. **Penalizarea de ștergere a vârfurilor înghețate din $C$ în forfecarea fără $F_r$.** Deoarece $(E, C)$ ocupă $4r - 1$ cuvinte față de $2r$ ale lui $(u, v)$, conservarea reversibilă îngheață $2t$ cuvinte de vârf din $C$ care trebuie dezcalculate ($+74, +40, +40 = +154$ produse pe `(25, 30, 35)` și $+89$ produse la sufixul $m_* = 27$) pentru a reface $C$ și apoi $D$.
3. **Penalizarea îmbinării în loc față de îmbinarea out-of-place.** Înlocuirea produsului out-of-place $4(m+t)-3$ (`97/117/137` produse pe `(25, 30, 35)`) cu îmbinarea reversibilă în loc Sylvester–LDU (`285/300/360` produse) costă mai mult decât actualizarea pas cu pas a lui $(D, Q)$ pe care o înlocuiește, astfel încât în modelul **B2** nu supraviețuiește niciun bloc Split-Bézout din cele $65.536$ de partiții ($1.217$ produse/sens $= 310{,}703\text{ B}$). Analiza de sensibilitate la $m_* = 27$ confirmă că abia în scenariul ne-fizic în care atât împachetarea/despachetarea, cât și dezcalcularea vârfurilor din $C$ și îmbinarea out-of-place ar fi simultan gratuite, costul ar coborî la $953$ produse/sens ($289{,}824\text{ B}$).

---

## 6. Reproducere și execuție

Comanda exactă executată prin `guard.py` (PowerShell 7 pentru păstrarea `CUDA_VISIBLE_DEVICES=""`, 1 nucleu logic, cap $295\text{ MB}$ commit):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_03\neon_bezout'; pwsh -NoProfile -Command "`$env:CUDA_VISIBLE_DEVICES=''; & python -I -B ..\guard.py check.py"
```

- **Performanță observată (stdout/stderr, neinclusă în `receipt.json` determinist):** timp activ CPU `156.408 s`, vârf memorie `GUARD peak_RSS_bytes = 152.330.240` ($152{,}3\text{ MB} < 400\text{ MB}$).
- **Fișiere livrate în `neon_bezout`:** [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_bezout/REPORT.md), [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_bezout/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_bezout/receipt.json), [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_bezout/handoff.json).
- **Amprente intrări:** `source_hash = 70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`, `extras_hash = 13409f024f904e9706d013a06ff61ba09195abed67b2288ba3b7c7fc83b6672b`.
- **Restricții respectate:** niciun fișier extern modificat, niciun fișier suplimentar creat, niciun fișier KMB/KMX accesat, `build: false`, `net_saving: null`.
