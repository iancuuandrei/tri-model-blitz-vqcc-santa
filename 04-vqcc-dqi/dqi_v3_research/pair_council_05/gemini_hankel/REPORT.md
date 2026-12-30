<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 5 · `gemini_hankel` — Sisteme integrabile discrete, reconstrucție de momente, rang de deplasare și interpolare rațională structurată pentru transformarea $H$

**Verdict și sinteză pe prima pagină.** Pentru transformarea în loc $H : (S_0,\dots,S_{69}) \leftrightarrow (S_0,\dots,S_{34}, D_0,\dots,D_{34})$ peste $\mathbb{F}=\mathrm{GF}(2^{12})$ (modul `0x1053`) cu **36 de biți inițial liberi** (`Q = 876`), obținem atât o **construcție pozitivă verificată literal la nivel de porți** pentru reducerea canonică a frontierei și **două hărți bijective exacte în 70 de cuvinte** care tolerează minori principali conducători nuli arbitrari și orice $k < 35$, cât și o **excludere cantitativă precisă** pentru sintetizarea întregii perechi $H + H^{-1}$ sub bugetul rămas `< 132.622,43 T` (SP) / `< 134.442,43 T` (AB) la `Q = 876` prin oricare dintre cele patru familii structurate investigate:

1. **Punte constructivă `VERIFIED` la nivel fizic de porți (`Q = 840`, `0` ancile, `0 HMR`, `6.174 T` pe sens):** Prin principiul de transpunere Tellegen (Bostan–Lecerf–Schost 2003) cu interpolare recursivă pe subcorpul $\mathbb{F}_{64}$, construim și simulăm literal (`CX` + `CCX`, zero scurtături) puntea triunghiulară Toeplitz în loc
   $$T_{\mathrm{Tel}} : (S_0,\dots,S_{34}, D_0,\dots,D_{34}) \;\longleftrightarrow\; (\Omega_0,\dots,\Omega_{34}, D_0,\dots,D_{34})$$
   la exact **`147 mul12 = 6.174 T`** pe sens (`12.348 T` dus–retur, economie de **`18.816 T`/sens = `37.632 T` dus–retur** față de conversia triunghiulară naivă `595 mul12 = 24.990 T` din runda 3), verificată bit cu bit pe toate **`102.480` de cazuri** (`102.400` ponderate $w_k^2$ + `40` dirijate oficiale + `40` cazuri de margine adversariale incluzând Lagrange $k=0\dots 35$ și Martorul R), cu **0 erori de valoare, 0 erori de restaurare și 0 HMR**.
2. **Factorizare bijectivă exactă în 70 de cuvinte a întregului $H$ și $H^{-1}$ (`VERIFIED` algebră, 0 erori):** Derivat original din unificarea fracțiilor continue P ale lui Magnus (1962), sistemului Toda discret nenormal, factorizării bloc-$LDL^T$ cu profil arbitrar de rang a lui Pal–Kailath (1994) și pasului `divstep` al lui Bernstein–Yang (2019), obținem descompunerea bijectivă în **exact 70 de cuvinte** (zero deplasări de tablou dependente de date):
   $$(S_0,\dots,S_{69}) \;\overset{\text{Toda nenormal }\mathcal{T}^{70}}{\longleftrightarrow}\; \mathcal{P} \;\overset{O(N)}{\longleftrightarrow}\; \mathcal{A} \;\overset{\text{Mirror-Divstep}}{\longleftrightarrow}\; (\Omega_0,\dots,\Omega_{34}, D_0,\dots,D_{34}) \;\overset{T_{\mathrm{Tel}}\;(6.174\text{ T})}{\longleftrightarrow}\; (S_0,\dots,S_{34}, D_0,\dots,D_{34}).$$
   Ambele hărți noi (Etapa 1: Toda discret nenormal cu scalare fuzionată $O(N^2)$ și Etapa 2: `Mirror-Divstep` cu capete duble pe exact `1.190` perechi-oglindă fixe) funcționează fără erori pentru orice $k \in \{0,\dots,35\}$ și pentru profiluri arbitrare de minori Hankel nuli (inclusiv toți 34 de minori conducători nuli la Lagrange $k=35$ și profilul `[1, 1, 29, 1, 1, 1, 1]`).
3. **Patru obstrucții limitative cantitative pentru circuitul complet $H + H^{-1}$ sub `< 290B`:**
   - **Obstrucția de grad boolean 12 pentru HMR (`VERIFIED`, Suita 5):** **Toate cele 420 / 420** direcții binare independente ale lui $D_{35}$ sunt simultan independente modulo polinoamele booleene de grad $\le 11$ în $S_{0..69}$ (certificat prin familii afine de 1 pondere $g_1\in\mathbb{F}_{2^{12}}$, verificat exhaustiv pe `4.096` puncte și eliminare gaussiană $\mathbb{F}_2$). **Niciun singur bit** din $D_{35}$ nu poate fi șters din $S_{0..69}$ prin `HMR` (`0 T`, grad $\le 2$) sau cu ancile pătratice (grad $\le 4$).
   - **Plafonul absolut de lățime $Q_{\max}$ (`PROJECTED` din subtotalurile `VERIFIED` R4):** Cu subtotalurile `184.614 T` (SP) / `182.794 T` (AB), pragul `< 290B` impune **$Q_{\max} = 1.148$ (SP) / $1.154$ (AB)** chiar dacă $H=H^{-1}=\text{selectoare}=0\text{ T}$. Orice algoritm cu două stări simultane sau divide-et-impera super-rapid — Berlekamp–Massey, Sarwate–Shanbhag `RiBM`, Euclid extins, Beckermann–Labahn `PM-Basis` ($\ge 140$ cuvinte = `1.680` qubiți), respectiv half-GCD / `jumpdivsteps` / Bostan–Jeannerod–Schost ($\ge 142$ cuvinte = `1.704` qubiți) — pleacă deja într-un deficit de **`−98.361,30 T`** la `Q = 1.680` înainte de prima poartă a lui $H$.
   - **Prăbușirea Toda/qd clasic pe lotul real $w_k^2$ (`VERIFIED`, Suita 4):** Algoritmul qd al lui Rutishauser / Toda discret normal eșuează prin împărțire la zero pe **`100.291 / 102.400` (`97,9404%`)** din lotul oficial ponderat (`90.193` la $k\le 33$, `9.351` la $k=34$ și **`747 / 2.856 = 26,155%`** chiar la $k=35$, dintre care `20` au minor principal conducător nul $\tau_n^{(0)}=0$, ex. `cohort_idx = 4301` la $n=27$).
   - **Pragul de cost T și ireversibilitate locală al hărților $O(N^2)$ în 70 de cuvinte (`PROJECTED` + martor `VERIFIED`):** Chiar după comprimarea în 70 de cuvinte, `Mirror-Divstep` oblivious necesită $\approx \mathbf{105.210\text{ T}}$ pe sens (`~210.420 T` dus–retur) plus *pebbling* pentru contorul $\delta_t$ din cauza coliziunii 2-la-1 verificate $\delta_2\in\{-1,+1\}\mapsto\delta_3=0$, iar Toda progresiv (chiar pe ramura normală, ignorând salturile) are podeaua de `197.283 T` pe sens (total combinat $\gtrsim \mathbf{617.334\text{ T}}$ dus–retur, de **`4,65×`** peste întregul buget rămas `< 132.622,43 T`).

**Statutul strict al cifrelor.** **CERTIFIED:** exclusiv arhiva oficială `#76` (`Q = 889`, `306,231705418 B`, `0` erori din `307.200` probe; ne-relansată aici). **VERIFIED:** toate cele 5 suite din [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/check.py) și [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/receipt.json), rulate prin `python -I -B ..\guard.py check.py` (PowerShell 7.7.1), cod `0`, **`GUARD peak_RSS_bytes = 160.116.736`** (`152,7 MiB < 400 MB`), `time_s = 200,674`. **PROJECTED:** pragurile `< 290B` cu $R_0 = 1{,}1912604648115832$ și podelele T ale variantelor oblivious nesintetizate. **Niciun circuit complet de build nu este propus (`build_allowed = false`).**

---

## 1. Formularea exactă, variabilele de frontieră și durata de viață a firelor

Lucrăm peste $\mathbb{F}=\mathrm{GF}(2^{12})$ cu polinomul ireductibil `0x1053` ($x^{12}+x^6+x^4+x+1$). Pentru $k \in \{0,\dots,35\}$ etichete nenule distincte $x_1,\dots,x_k \in \mathbb{F}^\times$ și ponderi nenule arbitrare $g_i = x_i e_i \in \mathbb{F}^\times$, definim seria formală a momentelor și polinomul monic completat la stânga cu zerouri:
$$S(z) = \sum_{i=0}^{69} S_i z^i \equiv \frac{\Omega(z)}{\sigma(z)} \pmod{z^{70}}, \qquad S_i = \sum_{j=1}^k g_j x_j^i,$$
$$D_{35}(X) = X^{35-k} \prod_{j=1}^k (X+x_j) = X^{35} + \sum_{j=0}^{34} D_j X^j, \qquad \sigma(z) = z^{35} D_{35}(z^{-1}) = 1 + \sum_{t=1}^{35} \sigma_t z^t, \quad \sigma_t = D_{35-t},$$
$$\Omega(z) = \sigma(z)\, S(z) \bmod z^{35} = \sum_{m=0}^{34} \Omega_m z^m, \qquad \Omega_m = S_m + \sum_{t=1}^{m} D_{35-t}\, S_{m-t}.$$

**Observație de structură (completare automată cu zerouri pentru $k < 35$).** Deoarece $\deg\sigma = k$ și $\deg\Omega < k$, avem simultan $D_0 = \dots = D_{34-k} = 0$ (zerouri în stânga în $D_{35}$, adică $\sigma_{k+1}=\dots=\sigma_{35}=0$) și $\Omega_k = \dots = \Omega_{34} = 0$ (zerouri în dreapta în $\Omega$), cu $\gcd(\Omega,\sigma) = 1$ pentru orice $k \in \{0,\dots,35\}$.

### Frontiere și durate de viață ale firelor

| Frontieră / Registru | Lățime (qubiți) | Variabile exacte (cuvinte de 12 biți) | Durată de viață & spațiu cuantic suplimentar |
|---|---:|---|---|
| Intrare `H` | `840` | `W[0..34]` $= S_0\dots S_{34}$, `W[35..69]` $= S_{35}\dots S_{69}$ | Toate 840 fire vii; **`+36` fire curate** disponibile la `Q = 876` (`+49` la `Q = 889`). |
| Hartă intermediară $\mathcal{P}$ / $\mathcal{A}$ | `840` | `W[0..69]` $= [0^{d_1-1}, Q_1, \dots, 0^{d_m-1}, Q_m, 0^{70-2k}]$ | Exact 70 de cuvinte; zero deplasări; `0` ancile permanente (clasic). Oblivious necesită ancile de control (`>36` biți pt. Toda; `~44–65` biți pt. Mirror-Divstep cu $\delta$-pebbling). |
| Frontieră rațională canonică | `840` | `W[0..34]` $= \Omega_0\dots \Omega_{34}$, `W[35..69]` $= D_0\dots D_{34}$ | **Identică ca dispunere** cu capetele duble din `Mirror-Divstep` (`W[69-j+1] = \sigma_j` fără nicio permutare de fire!). |
| Ieșire `H` (intrare R4 `q2chain.py`) | `840` | `W[0..34]` $= S_0\dots S_{34}$, `W[35..69]` $= D_0\dots D_{34}$ | Conectată la frontiera rațională prin **$T_{\mathrm{Tel}}$** cu **`0` ancile (`Q = 840`)** și **`0 HMR`**. |

---

## 2. Puntea constructivă `VERIFIED`: transformarea triunghiulară Toeplitz Tellegen $T_{\mathrm{Tel}}$ (`Q = 840`, `6.174 T`/sens)

Pentru trecerea în loc $(S_0,\dots,S_{34}, D_0,\dots,D_{34}) \leftrightarrow (\Omega_0,\dots,\Omega_{34}, D_0,\dots,D_{34})$, operatorul $T_{35}(\sigma)$ este triunghiular inferior Toeplitz cu diagonală unitară ($T_{35}(\sigma)_{m,j} = \sigma_{m-j}$ pentru $m \ge j$, cu $\sigma_0=1$ și $\sigma_t = D_{35-t}$).

### Derivare prin principiul lui Tellegen peste $\mathbb{F}_{64}$ (Bostan–Lecerf–Schost 2003)

Împărțind $n = b + a$ (cu $b = \lceil n/2 \rceil$, $a = \lfloor n/2 \rfloor$, `lo` $= S_{\text{start}\dots\text{start}+b-1}$, `hi` $= S_{\text{start}+b\dots\text{start}+n-1}$), descompunerea pe blocuri dă:
$$\begin{pmatrix} T_b & 0 \\ B & T_a \end{pmatrix} \begin{pmatrix} S_{\mathrm{lo}} \\ S_{\mathrm{hi}} \end{pmatrix} = \begin{pmatrix} T_b S_{\mathrm{lo}} \\ T_a S_{\mathrm{hi}} + B S_{\mathrm{lo}} \end{pmatrix}.$$
**Ordinea strictă în loc (0 ancile):** executăm întâi $S_{\mathrm{hi}} \leftarrow T_a S_{\mathrm{hi}}$, apoi $S_{\mathrm{hi}} \leftarrow S_{\mathrm{hi}} + B S_{\mathrm{lo}}$ (cât timp $S_{\mathrm{lo}}$ este intact!), iar la final $S_{\mathrm{lo}} \leftarrow T_b S_{\mathrm{lo}}$. Inversa $T_{35}(\sigma)^{-1}$ rulează exact aceeași secvență în ordine inversă (în caracteristica 2 fiecare adunare este involuție).

Blocul extradiagonal $B$ calculează $y_i = \sum_{j=0}^{b-1} \sigma_{b+i-j} S_j$ ($0\le i < a$). Pentru un vector dual $w_0,\dots,w_{a-1}$, punem $W(X)=\sum_{i=0}^{a-1} w_i X^i$ și $S_{\mathrm{rev}}(X)=\sum_{j=0}^{b-1} S_j X^{b-1-j}$. Produsul $W(X)S_{\mathrm{rev}}(X)$ are grad $a+b-2 = n-2 \le 33$, deci este determinat unic de evaluările sale în $n-1 \le 34$ puncte distincte $\alpha_0,\dots,\alpha_{n-2} \in \mathbb{F}_{64} \subset \mathbb{F}_{2^{12}}$ cu baza Lagrange $\{L_r(X)\}_{r=0}^{n-2}$:
$$\sum_{i=0}^{a-1} w_i y_i = \sum_{r=0}^{n-2} W(\alpha_r)\, S_{\mathrm{rev}}(\alpha_r)\, \sum_{t=0}^{n-2} L_r[t]\, \sigma_{t+1} \implies y_i = \sum_{r=0}^{n-2} \alpha_r^i \cdot \Bigl(S_{\mathrm{rev}}(\alpha_r) \cdot \sum_{t=0}^{n-2} L_r[t]\, D_{34-t}\Bigr).$$
Deoarece mulțimile de registre (`S_lo`, `D`, `S_hi`) sunt **strict disjuncte**, fiecare produs din cei 42 de termeni biliniari ai formulei din `shear.json` se realizează prin conjugare `CX` pe pivoți direct în `S_hi`, cu **0 ancile (`Q = 840`), 0 HMR și exact `42 CCX` per punct $\alpha_r$**.

Recurența numărului de `mul12` este $M(1)=0$, $M(n) = M(\lceil n/2\rceil) + M(\lfloor n/2\rfloor) + (n-1)$, atingând prin programare dinamică (`dp_min_tellegen(35)`) minimul unic **`M(35) = 147 mul12`** (cu `6.174 T` pe sens, față de $\binom{35}{2}=595$ `mul12` = `24.990 T` naiv din `pair_council_03/neon_inverse`, o reducere de **`4,05×`**, economisind **`18.816 T`/sens = `37.632 T` dus–retur**).

**VERIFIED la nivel fizic de porți (`Suita 1`, [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/receipt.json)):** simulare bit cu bit (`CX = 1.926.754`, `CCX = 6.174`, `HMR = 0`, `Q = 840`) în ambele sensuri pe **`102.480` de cazuri** (`102.400` ponderate $w_k^2$ + `40` dirijate comune, `pair_sha256 = 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`, plus `40` cazuri adversariale incluzând toate cele 36 Lagrange $k=0\dots 35$, Martorul R, etichete adiacente și etichete înalte `4061..4095`): **0 erori de valoare, 0 erori de restaurare, 0 HMR**.

---

## 3. Două hărți bijective noi în 70 de cuvinte pentru $H$ cu minori conducători nuli arbitrari și $k < 35$

Reducerea prin $T_{\mathrm{Tel}}$ izolează nucleul pur al problemei $H$: bijecția rațională canonică $\Psi : (S_0,\dots,S_{69}) \leftrightarrow (\Omega_0,\dots,\Omega_{34}, D_0,\dots,D_{34})$. Pentru a elimina dublarea spațiului la `140` cuvinte (`1.680` qubiți) a algoritmilor clasici (`BM`, `RiBM`, `EEA`, `PM-Basis`), derivăm două hărți exacte în **exact 70 de cuvinte** care se întâlnesc bit-cu-bit într-o hartă comună normalizată $\mathcal{A}=(\alpha_0,\dots,\alpha_{69})$.

### 3.1. Harta 1 (`Stage 1`): Toda discret nenormal / fracție P Magnus în 70 de cuvinte (`Suita 2`)

Pentru seria Laurent $F(X)=\sum_{i=0}^{L-1} S_i X^{-i-1} + O(X^{-L-1})$, fracția P a lui Magnus (1962) se scrie:
$$F(X) = \cfrac{1}{Q_1(X) + \cfrac{1}{Q_2(X) + \ddots + \cfrac{1}{Q_m(X)}}}, \qquad \deg Q_j = d_j \ge 1,\quad \mathrm{lc}(Q_j)\neq 0,\quad \sum_{j=1}^m d_j = k \le 35.$$
Stocând fiecare bloc complet ca $[0^{d_j-1}, q_{j,d_j}, q_{j,d_j-1},\dots,q_{j,0}]$ ($2d_j$ cuvinte), tabloul plat $\mathcal{P} \in \mathbb{F}^{70}$ păstrează **exact 70 de cuvinte** pentru orice $k \le 35$ (cu $70-2k$ zerouri finale) și chiar pentru orice secvență arbitrară din $\mathbb{F}^{70}$ (prin trunchierea ultimului bloc la $p_r = L_{\text{rem}} - d_r + 1$ coeficienți când $2d_r > L_{\text{rem}}$).

**Teorema de propagare Toda–Darboux nenormală în loc (zero deplasări de tablou, $O(N^2)$).** Transformarea Darboux elementară $\mathcal{S} : F(X) \mapsto (S_0,\; F^{(1)}(X) = X F(X) + S_0)$ (precizie $L \to L-1$) și inversa ei $\mathcal{T} : (S_0, F^{(1)}) \mapsto X^{-1}(S_0 + F^{(1)})$ acționează **fără a muta niciun element din poziția sa** în tabloul plat `W[0..L-1]`:
- **Cazul 1 ($d_1 > 1$, deci `W[0] = 0`, $S_0 = 0$):** blocul parțial rămâne nemodificat; pentru bloc complet, $Q_1^{(1)}=\lfloor Q_1/X\rfloor$ rămâne pe indicii `1..2d_1-2`, iar $q_{1,0}$ (deja la `2d_1-1`) apelează $\mathcal{T}$ pe coada `W[2d_1-1..L-1]`.
- **Cazul 2a ($d_1 = 1$, $Q_1 = a_1 X + b_1$, $b_1 \neq 0$, ramura Rutishauser qd / Toda clasică):** `W[0]` $\leftarrow a_1^{-1}=S_0$, `W[1]` $\leftarrow a_1^2/b_1$, adăugăm $b_1^{-1}$ la termenul constant $q_{2,0}$ al blocului 2, aplicăm $\mathcal{S}$ pe `W[2..L-1]` cu factor de scalare fuzionat $\lambda' = (a_1/b_1)^2 \lambda^{-1}$, și adăugăm $a_1$ în `W[2]` (reproducând exact ecuația qd $q_1^{(1)} = q_1^{(0)} + e_1^{(0)}$).
- **Cazul 2b ($d_1 = 1$, $b_1 = 0$, minor deplasat nul $\tau_1^{(1)} = 0 \implies$ fuziune de blocuri):** $\frac{1}{F^{(1)}} = a_1 + a_1^2 X(Q_2 + F_2)$ fuzionează blocurile 1 și 2 într-un bloc de grad $d'_1 = d_2 + 1$: zeroul `W[1]` devine primul din cele $d_2$ zerouri conducătoare, $Q_2$ se scalează pe loc cu $a_1^2 \lambda$, iar $\mathcal{S}$ acționează pe $F_2$ la `2d_2+2` (exact poziția termenului constant al noului bloc!).

Deoarece scalarea unei fracții P cu $\lambda \neq 0$ alternează $(\lambda^{-1}, \lambda, \lambda^{-1},\dots)$ între blocuri, propagarea unui singur scalar $\lambda$ în trecerea recursivă (`shift_S_fused` / `prepend_T_fused`) atinge complexitatea adevărată **$O(N^2)$**. Aplicând $\mathcal{T}$ de la dreapta la stânga ($m=69,\dots,0$) obținem $(S_0,\dots,S_{69}) \leftrightarrow \mathcal{P}$, iar normalizarea $O(N)$ pe bloc (`P_to_A_inplace`) o transformă bijectiv în harta monică $\mathcal{A} = (\alpha_0,\dots,\alpha_{69})$.

**Corespondența Pal–Kailath (1994) (`VERIFIED`, 60 de cazuri).** În `verify_pal_kailath_block_ldl` am verificat explicit factorizarea bloc-$LDL^T$ a matricei Hankel $H_{35} = (S_{i+j})_{0\le i,j<35} = L\operatorname{diag}(D_1,\dots,D_m,0_{35-k})L^T$: indicii regulari ai lui $H_{35}$ coincid exact cu sumele cumulative ale salturilor $(d_1,\dots,d_m)$ din $\mathcal{P}$, iar fiecare bloc diagonal $D_j$ de dimensiune $d_j\times d_j$ este Hankel triunghiular dreapta-jos cu anti-diagonală nenulă (exact ca în Pal–Kailath 1994, §§3–4).

### 3.2. Harta 2 (`Stage 2`): `Mirror-Divstep` cu capete duble și fire fixe în 70 de cuvinte (`Suita 3`)

Aplicând versiunea monic-normalizată a pasului `divstep` (Bernstein–Yang 2019, §3.1) perechii $f_0(z)=\sigma(z)$ ($f_0(0)=1$, 35 de cuvinte) și $g_0(z)=\Omega(z)$ (35 de cuvinte), demonstrăm prin inducție invariantul exact de grad la fiecare pas $t = 0,\dots,70$:
$$d_f(t) + d_g(t) = 69 - t, \qquad d_f(t) - d_g(t) = \delta_t \quad\Longrightarrow\quad d_f(t) = \frac{69-t+\delta_t}{2},\quad d_g(t) = \frac{69-t-\delta_t}{2},$$
deci $d_f(t) + (d_g(t)+1) + t = \mathbf{70}$ cuvinte exact la fiecare pas!

**Eliminarea completă a deplasărilor dependente de $\delta_t$ prin buffer cu capete duble (`Double-Ended Mirror-Divstep`).** La pasul $t$:
- `W[0..t-1]` stochează scalarii emiși $\alpha_0,\dots,\alpha_{t-1}$;
- `W[t..t+d_g(t)]` stochează $g_t[0\dots d_g(t)]$ crescător de la stânga (deci $\alpha_t = g_t(0)$ este **întotdeauna pe firul fix `W[t]`**!);
- `W[69], W[68], ..., W[70-d_f(t)]` stochează $f_t[1\dots d_f(t)]$ descrescător de la dreapta — observăm că intrarea inițială `[Omega_0..Omega_34, D_0..D_34]` este **deja în această dispunere exactă fără niciun `SWAP`**, deoarece $D_{35-j} = \sigma_j = f_0[j]$!
- Cele $69-t$ cuvinte din `W[t+1..69]` se cuplează în **perechi-oglindă fixe** $(L_j, R_j) = (W[t+j], W[70-j])$ pentru $j = 1,\dots,\lfloor(69-t)/2\rfloor$ (**exact $\sum_{t=0}^{69}\lfloor(69-t)/2\rfloor = 1.190$ perechi-oglindă**). Pentru $j \le m_t = \frac{69-t-|\delta_t|}{2}$ perechea execută eliminarea/scalarea; pentru $j > m_t$ (zona mediană de grade neîmperecheate), un simplu schimb $L_j \leftrightarrow R_j$ (când $\mathrm{sw}=1$) inversează automat ordinea întregului subtablou median pe loc! Mai mult, inversa `A_to_DN_mirror` folosește **0 inversiuni de corp** (doar înmulțiri cu $\alpha_t$).

**VERIFIED (`Suite 2+3`, [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/receipt.json)):** `A_from_S == A_from_DN` (identitate bit cu bit între Toda nenormal și Mirror-Divstep!) și reconstrucția integrală $H$ și $H^{-1}$ pe toate `150` secvențele ne-promisiune ($L=1\dots 70$), toate **`40` cazurile de margine adversariale** și **`1.000` de cazuri ponderate** (0 erori):

| Caz de test (`VERIFIED`) | Salturi $(d_1,\dots,d_m)$ | Toda `S→P` (`mul` / `inv`) | Toda `P→S` (`mul` / `inv`) | Mirror `DN→A` (`mul` / `inv`) | Mirror `A→DN` (`mul` / `inv`) |
|---|---|---:|---:|---:|---:|
| `Lagrange_k=0` | `[]` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `Lagrange_k=17` | `[17]` | `4.851 / 2.263` | `4.324 / 2.263` | `324 / 1` | `324 / 0` |
| `Lagrange_k=34` | `[34]` | `3.861 / 1.939` | `3.824 / 1.939` | `35 / 1` | `35 / 0` |
| `Lagrange_k=35` (34 minori nuli) | `[35]` | `3.644 / 1.839` | `3.610 / 1.839` | `0 / 1` | `0 / 0` |
| `Witness_R_k=35` ($S_0=1,S_{1..34}=0$) | `[1, 34]` | `3.466 / 1.737` | `3.433 / 1.737` | `34 / 2` | `34 / 0` |
| `AllHigh_Lagrange_k=35` (`4061..4095`) | `[35]` | `2.370 / 1.187` | `2.270 / 1.187` | `0 / 1` | `0 / 0` |
| `Mix_NullMinors_k=35` | `[1, 1, 29, 1, 1, 1, 1]` | `5.201 / 2.346` | `5.063 / 2.346` | `266 / 7` | `266 / 0` |
| `Adjacent_k=35` (`1..35`, normal) | `[1]×35` | `8.192 / 3.674` | `7.001 / 3.674` | `1.190 / 35` | `1.190 / 0` |
| Lot ponderat $w_k^2$ (`1.000` probe, min/medie/max) | max jump `2` | `7.397 / 8.114,6 / 8.195` (`inv`: `3.310–3.675`) | — | `1.080 / 1.180,2 / 1.190` (`inv`: `24–35`) | `1.080–1.190 / 0` |

---

## 4. Cele patru obstrucții limitative pentru $H + H^{-1}$ în 36 de biți liberi sub `< 290B`

### 4.1. Certificat de grad boolean 12 pentru toți cei 420 de biți ai lui $D_{35}$ (`VERIFIED`, Suita 5)

Fixăm $35$ puncte nenule distincte $x_1,\dots,x_{35}\in\mathbb{F}^\times$ și ponderi nenule $g_2,\dots,g_{35}$, lăsând $g_1$ să parcurgă toate cele $4.096$ elemente ale lui $\mathbb{F}$ ($g_1=0$ fiind o intrare validă pe promisiune cu $k=34$). Atunci:
1. Toți cei 840 de biți ai lui $S_{0..69}(g_1) = S_{\text{bază}} + g_1 (x_1^0,\dots,x_1^{69})$ depind **strict afin** de cei 12 biți ai lui $g_1$;
2. $D_{35}(g_1) = X Q(X) + \mathbf{1}_{g_1\neq 0}\cdot x_1 Q(X)$ unde $Q(X)=\prod_{j=2}^{35}(X+x_j)$, deci suma XOR a lui $D_{35}(g_1)$ peste tot cubul afin de dimensiune 12 este exact $\Delta D_{35} = x_1 Q(X)$. Orice polinom boolean de grad $\le 11$ în $S_{0..69}$ are sumă XOR nulă pe acest cub de dimensiune 12.
3. Prin eliminare gaussiană exactă peste $\mathbb{F}_2$ pe vectorii $\Delta D_{35} = x_1 Q(X)$ (`423` linii eșantionate, `basis_sha256 = 5d6668ed...`), obținem **rang complet `420 / 420` modulo grad $\le 11$** (cu 3 linii verificate exhaustiv pe toate `4.096` valorile lui $g_1$).

**Consecință pentru `HMR`:** **0 din 420 de biți** ai lui $D_{35}$ pot fi șterși prin `HMR` (`0 T`, grad $\le 2$) sau cu ancile pătratice (grad $\le 4$) — sau chiar de grad $\le 11$ — din starea $S_{0..69}$. În plus, Jacobianul recurenței directe pentru $H^{-1}$ la $S_{0..34}$ fixat satisface $T(\sigma)\,\frac{\partial S_{35..69}}{\partial D_{0..34}} = H_{35} \implies \det\frac{\partial S_{35..69}}{\partial D_{0..34}} = \det H_{35}$, care se anulează identic pentru orice $k < 35$, iar Martorul L ($S_{0..33}=0, S_{34}=1$) și Martorul R ($S_0=1, S_{1..34}=0$) anulează împreună toate cele 35 de poziții de pivot $S_j$ (blocând suprascrierea fixă cuvânt cu cuvânt).

### 4.2. Recensământul minorilor singulari pe lotul oficial $w_k^2$ (`VERIFIED`, Suita 4)

Pe toate cele **`102.400`** de intrări ponderate ale cohortei comune (`pair_sha256 = 2e538846...`):
- **$k \le 33$:** `90.193` (`88,079%`) — qd/Toda clasic se blochează la $e_k = 0$;
- **$k = 34$:** `9.351` (`9,132%`) — qd/Toda clasic se blochează la $e_{34} = 0$;
- **$k = 35$:** `2.856` (`2,789%`) — dintre care **`20`** au un minor principal conducător nul $\tau_n^{(0)} = 0$ (contraexemplu explicit: `cohort_idx = 4301`, primul minor principal nul la $n=27$, $e_{26}=0$), iar **`747 / 2.856 = 26,155%`** suferă o împărțire la zero în triunghiul qd (`S_m=0`: 55, `e_3=0`: 48, `e_2=0`: 48, `e_4=0`: 44, `e_1=0`: 41 etc.).
- **Total prăbușire qd/Toda clasic:** **`100.291 / 102.400` (`97,9404%`)**, excluzând definitiv orice metodă care presupune greutăți generice sau minori principali nenuli.

### 4.3. Contraexemplu de coliziune 2-la-1 al contorului $\delta_t$ (`VERIFIED`, Suita 3)

În `Mirror-Divstep`, tranziția $\delta_t \mapsto \delta_{t+1} = 1 - \delta_t$ (dacă $\mathrm{sw}=1$) sau $1+\delta_t$ (dacă $\mathrm{sw}=0$) **nu este local inversabilă** fără a cunoaște istoria $(\alpha_0,\dots,\alpha_{t-1})$: am verificat două intrări valide $k=2$ unde la pasul $t=2$, ambele au $\alpha_2 \neq 0$ și produc **exact același $\delta_3 = 0$** din stări și ramuri opuse:
- `Lagrange_k=2` ($d_1=2$): $t=0: 1\to 2$, $t=1: 2\to -1$, **$t=2: \delta_2=-1,\; \alpha_2=3,\; \mathrm{sw}=\mathrm{false} \implies \delta_3 = 0$**;
- $k=2$ normal ($x=\{1,2\}, g=\{1,2\}$): $t=0: 1\to 0$, $t=1: 0\to 1$, **$t=2: \delta_2=+1,\; \alpha_2=2,\; \mathrm{sw}=\mathrm{true} \implies \delta_3 = 0$**.

Prin urmare, curățarea reversibilă a bitului `sw_t` în `Mirror-Divstep` necesită fie stocarea a `70` de biți de istorie (`> 36` biți), fie *pebbling* Bennett pe contorul de 7 biți $\delta_t$ între pași (încăpând în cele 36 de fire libere *între* pași, dar ridicând vârful în timpul pasului $t$ la `840 + 24 (inv) + 12 (prod) + 7 (\delta) + 1 (sw) = 884` qubiți, peste `Q = 876`). Analog, automatul de flux în 34 de biți al etapei Toda nenormale $(\lambda, \mu, \mathrm{rem}, \mathrm{mod})$ acumulează în $\lambda_{\text{final}}$ produsul tuturor raporturilor $r_j^2$ (funcție rațională de grad $\ge 68$ în `W[0..69]`), imposibil de curățat prin HMR în 36 de biți.

### 4.4. Auditul cantitativ unificat de lățime și cost T (`VERIFIED` + `PROJECTED`)

Folosind $R_0 = 1{,}1912604648115832$, subtotalurile `VERIFIED` R4 (`184.614 T` SP / `182.794 T` AB la `Q = 876`) și prețurile elementare verificate din `pair_council_02/chair/retain.py` (`42 T/mul12`, `75 T/inv` în loc, `117 T/div` în loc):

| Familie / Metodă pentru $H$ | Minori nuli & $k<35$? | Vârf $Q$ minim | Buget global `<290B` la $Q$ | Cost T (`dus` / `dus+retur`) | Statut & Obstrucție precisă |
|---|---|---:|---:|---:|---|
| **Punte $T_{\mathrm{Tel}}$** (`(S_lo,D)↔(Ω,D)`) | **Da (100%)** | **`840`** | `317.236` (la 876) | **`6.174` / `12.348`** | **`VERIFIED` porți (`102.480` cazuri, `0` anc, `0` HMR)** |
| BM / `RiBM` / EEA / `PM-Basis` (2 stări) | Da | `≥ 1.680` | `86.252,7` | `—` | **EXCLUȘI prin lățime**: deficit **`−98.361,3 T`** înainte de $H$ (`Q > Q_max=1.148`) |
| Half-GCD / `jumpdivsteps` / BJS (2008) | Da | `≥ 1.704` | `83.840,0` | `—` | **EXCLUȘI prin lățime**: deficit **`−100.774,0 T`** înainte de $H$ |
| Rutishauser qd / Toda clasic (70 cuvinte) | **NU** (`97,94%` fail) | `≥ 876` | `317.236,4` | `≥ 197.283` / `≥ 394.566`* | **EXCLUS** (`97,94%` prăbușire $w_k^2$ + `3×` peste buget chiar pe ramura normală) |
| **Nou: `Mirror-Divstep`** (Etapa 2 singură) | **Da (100%)** | `~884–905` | `311.520` (la 884) | `~105.210` / `~210.420`† | **`VERIFIED` algebră, `PROJECTED` T**: depășește singur `< 132.622 T` + coliziune $\delta$ |
| **Nou: Toda nenormal + Mirror + $T_{\mathrm{Tel}}$** | **Da (100%)** | `≥ 884` | `≤ 311.520` | `≳ 308.667` / `≳ 617.334`† | **`VERIFIED` algebră (70 cuvinte), `PROJECTED` NO-GO `< 290B`** (`4,65×` peste buget) |

*\*Podeaua `197.283 T` reprezintă doar `69 div + 1.190(mul+div)` pentru trecerea $S\to A_{69}$ pe ramura normală, fără $A_{69}\to T_0$, fără continuanți și fără ramificare.*  
*†Estimări `PROJECTED`: `Mirror-Divstep` = `1.190 × 84 T + 70 × 75 T = 105.210 T`/sens (fără costul de *pebbling* al lui $\delta$); costul total al pipeline-ului de 70 de cuvinte adună podeaua normală Toda (`197.283 T`) ca margine inferioară optimistă peste Etapa 1 nenormală.*

**Conjectură matematică (distinsă de demonstrație).** *Conjectură:* în modelul porților Clifford+Toffoli+HMR cu cel mult `36` biți curați peste cele `70` de cuvinte (fără spațiu de `140` cuvinte pentru algoritmi $O(N\log^2 N)$), orice circuit oblivious exact pentru transformarea $H : S_{0..69} \mapsto (S_{0..34}, D_{0..34})$ pe întreaga promisiune $k \le 35$ necesită $\Omega(N^2)$ operații de corp ($\gtrsim 10^5\text{ T}$), depășind cota disponibilă sub `< 290B` la `Q = 876`. Demonstrația noastră actuală stabilește riguros obstrucția pentru **HMR direct** (grad $\ge 12$, `420/420`), pentru **toți algoritmii cu 2 stări / super-rapizi** (`Q ≥ 1.680 > Q_max = 1.148`), și pentru **hărțile $O(N^2)$ în 70 de cuvinte din cele 4 familii studiate**; nu revendicăm o limită inferioară necondiționată de circuite asupra oricărei metode ne-Hankel (de ex. transformări pe suport/spectru sau schimbarea interfeței R4).

---

## 5. Primul pas neimplementat și interfața precisă către R4 și alte ramuri

- **Primul pas neimplementat:** Sinteza oblivious la lățime mică ($Q \le 876$ și cost combinat $T(\Psi)+T(\Psi^{-1}) < 120.274\text{ T} - 2\sum S_r$) a nucleului $\Psi : S_{0..69} \leftrightarrow (\Omega_{0..34}, D_{0..34})$ **sau** reproiectarea interfeței globale R4 astfel încât să evite transformarea explicită $H$ în ambele sensuri.
- **Interfață precisă livrată către codul R4 (`pair_council_04/chair/q2chain.py`) și către ramurile surori (`gemini_curve`, `gemini_geometry`, `gemini_spectral`, `gemini_stream`, `astra_link`):**
  Orice ramură care produce sau consumă frontiera rațională coprimă zero-completată `[Omega_0..Omega_34, D_0..D_34]` (unde $\deg\Omega < k$, $\deg\sigma = k$, $\Omega_{k..34}=0$, $D_{0..34-k}=0$) se poate conecta direct la intrarea R4 `[S_0..S_34, D_0..D_34]` din `q2chain.py` apelând circuitul nostru `VERIFIED` `run_tellegen_gate_circuit` (`build_tellegen_plan(35)`) la costul exact de **`6.174 T` pe sens, `Q = 840` (`0` ancile din cele 36 curate consumate!), `0 HMR`**.

---

## 6. Surse primare consultate (URL-uri, secțiuni, ce am verificat și derivarea proprie)

Toate lucrările primare au fost inspectate prin căutare academică web (fără date private de proiect):

1. **H. Rutishauser (1954)**, *Der Quotienten-Differenzen-Algorithmus*, ZAMP 5:233–251 — https://doi.org/10.1007/BF01600331. Reguli rombice qd și legătura cu fracțiile continue și transformarea LR. **Verificat / derivat:** recensământul exact al prăbușirii pe `102.400` probe $w_k^2$ (`97,94%` fail) și podeaua progresivă `197.283 T` pe sens.
2. **A. Magnus (1962)**, *Certain continued fractions associated with the Padé table*, Math. Z. 78:361–374 — https://doi.org/10.1007/BF01195180. Introducerea fracțiilor P pentru serii formale și corespondența cu blocuri din tabelul Padé. **Verificat / derivat:** codificarea plată în exact 70 de cuvinte cu trunchiere la blocul parțial și operatorii de propagare fără deplasare $\mathcal{S}, \mathcal{T}$.
3. **W. B. Gragg (1972)**, *The Padé table and its relation to certain algorithms of numerical analysis*, SIAM Rev. 14(1):1–62, §§2, 5, 7–8 (Thm. 5.1) — https://doi.org/10.1137/1014001. Identități de determinanți Hankel/bigradient și structura de blocuri pătratice singulare. **Verificat / derivat:** legătura dintre blocurile de zerouri ale determinanților $\tau_n^{(m)}$ și fuziunile de bloc din Cazul 2b al lui $\mathcal{S}$.
4. **S. Cabay, R. Meleshko (1993)**, *A weakly stable algorithm for Padé approximants and the inversion of Hankel matrices*, SIAM J. Matrix Anal. Appl. 14(3):735–765 — https://doi.org/10.1137/0614053. Algoritmul `NPADE` pe blocuri peste segmente singulare. **Verificat:** evaluarea cerinței de memorie față de compresia noastră în 70 de cuvinte.
5. **D. Pal, T. Kailath (1994)**, *Fast triangular factorization and inversion of Hankel and related matrices with arbitrary rank profile*, SIAM J. Matrix Anal. Appl. 15(2):451–478, §§3–5 — https://doi.org/10.1137/S0895479889172643. Factorizarea $H = L D L^T$ cu blocuri diagonale Hankel triunghiulare de dimensiuni arbitrare și structură de deplasare. **Verificat / derivat:** demonstrația și verificarea explicită (`60` cazuri) a egalității exacte între profilul blocurilor $D_j$ și salturile $(d_1,\dots,d_m)$ din $\mathcal{P}$.
6. **B. Beckermann, G. Labahn (1994)**, *A uniform approach for the fast computation of matrix-type Padé approximants*, SIAM J. Matrix Anal. Appl. 15(3):804–823, §§2–5 (Thm. 3.1) — https://doi.org/10.1137/S0895479892230031. Baze minimale ale modulelor de soluții fără ipoteze de normalitate ($O(\sigma^2)$ și $O(\sigma\log^2\sigma)$). **Verificat:** identitatea wronskiană de grad $\delta_0+\delta_1=t$ și excluderea prin lățime `Q ≥ 1.680 > 1.148`.
7. **V. Spiridonov, A. Zhedanov (1995)**, *Discrete Darboux transformations, the discrete-time Toda lattice, and the Askey-Wilson polynomials*, Methods Appl. Anal. 2(4):369–398 — https://doi.org/10.4310/MAA.1995.v2.n4.a3. Echivalența dintre transformările Darboux discrete ale polinoamelor ortogonale și lanțul Toda discret. **Verificat / derivat:** extensia nenormală a transformării Darboux $F\mapsto XF+S_0$ direct pe fracția P cu scalare alternantă fuzionată.
8. **P. Fitzpatrick (1995)**, *On the key equation*, IEEE Trans. Inf. Theory 41(5):1290–1302, §III (Thm. 3.2) — https://doi.org/10.1109/18.412677. Baze Gröbner ale modulului ecuației-cheie. **Verificat:** contabilitatea de 140 de cuvinte a perechilor de bază complete și reducerea la 70 de cuvinte via identitatea de determinant.
9. **D. V. Sarwate, N. R. Shanbhag (2001)**, *High-speed architectures for Reed-Solomon decoders*, IEEE Trans. VLSI Syst. 9(5):641–655, §III-B (Alg. 2 `RiBM`) — https://doi.org/10.1109/92.953498. Reformularea fără inversiune a algoritmului Berlekamp–Massey. **Verificat:** auditul de lățime (`2×70 = 140` cuvinte = `1.680` qubiți, exclus de `Q_max = 1.148`).
10. **A. Bostan, G. Lecerf, É. Schost (2003)**, *Tellegen's principle into practice*, Proc. ISSAC '03, pp. 37–44 — https://doi.org/10.1145/860854.860870. Principiul de transpunere pentru produse de mijloc și matrici Toeplitz/Hankel. **Verificat / derivat:** circuitul cuantic recursiv verificat la nivel de porți $T_{\mathrm{Tel}}$ (`147 mul12 = 6.174 T`, `Q = 840`, `0` ancile, `0 HMR`).
11. **A. Bostan, C.-P. Jeannerod, É. Schost (2008)**, *Solving structured linear systems with large displacement rank*, Theor. Comput. Sci. 407(1–3):155–181 — https://doi.org/10.1016/j.tcs.2008.05.014 (HAL: https://hal.inria.fr/hal-00611651). Algoritmi super-rapizi $\tilde O(\alpha^{\omega-1}n)$ pentru sisteme cu structură de deplasare. **Verificat:** excluderea prin lățimea matricilor intermediare divide-et-impera (`Q ≥ 1.704 > Q_max = 1.148`).
12. **P. E. Spicer, F. W. Nijhoff, P. H. van der Kamp (2011)**, *Higher analogues of the discrete-time Toda equation and the quotient-difference algorithm*, Nonlinearity 24(8):2229–2263 — https://arxiv.org/abs/1005.0482. Determinanți Hankel ca funcții $\tau$ și scheme qd/Toda de ordin superior. **Verificat:** persistența indeterminării $0/0$ pe blocuri pătratice de determinanți nuli în caracteristica 2.
13. **D. J. Bernstein, B.-Y. Yang (2019)**, *Fast constant-time gcd computation and modular inversion*, IACR TCHES 2019(3):340–398, §§3.1, 4, 5 — https://doi.org/10.13154/tches.v2019.i3.340-398 (ePrint: https://eprint.iacr.org/2019/040). Pasul polinomial fără ramificare `divstep` și `jumpdivsteps`. **Verificat / derivat:** varianta noastră nouă `Double-Ended Mirror-Divstep` în 70 de cuvinte cu `1.190` perechi-oglindă fixe și zero deplasări, contraexemplul 2-la-1 al contorului $\delta_t$ și excluderea prin lățime a `jumpdivsteps`.

---

## 7. Reproducere

În PowerShell 7.5+ (din directorul alocat):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_05\gemini_hankel'
$env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
```

Fișiere produse exclusiv în `gemini_hankel`: [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/REPORT.md), [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/receipt.json), [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_hankel/handoff.json).
