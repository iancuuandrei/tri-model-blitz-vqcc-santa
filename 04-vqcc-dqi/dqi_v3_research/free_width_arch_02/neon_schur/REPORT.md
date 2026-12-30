<!-- SPDX-License-Identifier: Apache-2.0 -->
# Complement Schur bloc-Hankel, Bezoutian și factorizare cu structură de deplasare pentru eliminarea seriei $F_r$ (`neon_schur`)

*Cercetare originală Apache-2.0 în directorul `free_width_arch_02/neon_schur` pentru codul Reed–Solomon fix $[4095, 4025, 71]$ peste $\mathrm{GF}(4096)$ (caracteristică 2). Reutilizează exclusiv în citire [shared.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/shared.py), modulele din [free_width_arch_01/chair](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/core.py), [neon_blocks/check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_blocks/check.py) și simulatorul de porți [neon_walk/check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_walk/check.py), păstrând creditele upstream Apache-2.0 (Syed Asad Ali, Matt Liston, James Barlow, Arena, Council).*

---

## 1. Rezumat executiv și distincție epistemică

**Verdict pentru `< 300 B` (și `< 290 B`) în `Q = 889..1150` — FALSIFICAT pentru întreaga familie studiată (`build: false`, `net_saving: null`).**

Am investigat înlocuirea matricei de momente a copilului drept $\mathcal{H}_r(F_r)$ (unde $F_r = DE/(1 + z^2 Q E) \bmod z^{2r}$) cu un sistem structurat ale cărui generatoare sunt direct intrările vii $(D, Q, E)$ ($m + m + 2r = 70$ cuvinte = $840$ qubiți, $D(0) = 1$ implicit, $r = 35 - m$), permițând congruențe structurate (cu taxarea formării lor) și extragerea perechii drepte $(u, v)$ dintr-o coloană de frontieră sau prin actualizări de deplasare.

1. **`CERTIFIED` (control arhivat):** exclusiv arhiva `#76` (`Q = 889`, `325.266,923695 T` taxat, `325.796 T` static, scor **`306,231705418 B`**, cu `S3 + scan = 132.891,804150 T` și $R_0 = 1{,}1912604648115832$).
2. **`VERIFIED` (rezultat structural pozitiv — Teorema 1 & Lemele 1–2):**
   - Inversa blocului principal stâng $H_{11} = \mathcal{H}_m(S)$ este **exact** Bezoutianul Hankel $m \times m$ al perechii vii $(d, q)$, anume $H_{11}^{-1} = B(d, q)$, fără acces la $N_1, P_1$ sau $S_{<2m}$.
   - În baza unitară superior-triunghiulară $\{1, \dots, X^{m-1}, d(X), \dots, X^{r-1} d(X)\}$, complementul Schur bloc-Hankel al lui $\mathcal{H}_{35}(S)$ este **exact congruența bilaterală Toeplitz** a lui $\mathcal{H}_r(F_r)$:
     $$\widetilde{\mathcal{S}} := \mathcal{H}_r(D E) + M_{12}^T B(d, q) M_{12} = L_{C_{\mathrm{lo}}}\,\mathcal{H}_r(F_r)\,L_{C_{\mathrm{lo}}}^T,$$
     unde $(M_{12})_{k,j} = e_{k+j-m}$ depinde **exclusiv** de jumătatea joasă $E_{0..r-2}$ ($0$ înmulțiri la formare), iar jumătatea înaltă $E_{r..2r-1}$ intră **strict liniar** prin $\mathcal{H}_r(DE)$ (datorită anulării exacte a lui $C_{\mathrm{lo}}^2$ în caracteristică 2).
   - $\widetilde{\mathcal{S}}$ are **rang de deplasare Hankel exact 2** pentru **toate** tăieturile normale $m \in \{1, \dots, 18\}$:
     $$Z_r \widetilde{\mathcal{S}} + \widetilde{\mathcal{S}} Z_r^T = \mathbf{c}_{\mathrm{lo}}\mathbf{g}_{\mathrm{sh}}^T + \mathbf{g}_{\mathrm{sh}}\mathbf{c}_{\mathrm{lo}}^T, \qquad \mathbf{c}_{\mathrm{lo}} = (1 + z^2 Q E)_{0..r-1},\quad \mathbf{g}_{\mathrm{sh}} = (z D E)_{0..r-1}.$$
   - **Unicitatea congruenței (Lema 1):** $L_{C_{\mathrm{lo}}}$ este **unica congruență Toeplitz minimală** care elimină inversiunea Möbius $(1 + z^2 Q E)^{-1}$ din generatoarele de deplasare; scalarea doar la stânga $L_C \mathcal{H}_r(F_r)$ nu elimină $F_r$ din coloanele $j \ge 1$.
   - **Cazuri deficitare în rang, rangul Kronecker și coloană de frontieră (Lema 2):** pe distribuția reală ponderată, $\widetilde{\mathcal{S}}$ este **singulară** ($\mathrm{rank}(\widetilde{\mathcal{S}}) = k := \max(\deg_z v, \deg_z u + 1) < r$) pe **`99.582 / 102.400` (`97,25%`)** dintre instanțe și pe **`14 / 14` (`100%`)** martori istorici; în `26` cazuri ponderate și `31` cazuri dirijate, $\deg_z v < k$ (rădăcină la infinit în $X = 1/z$). Extragerea naivă $\widetilde{\mathcal{S}}^{-1}\mathbf{e}_{r-1}$ eșuează pe `97,25%` din intrări. Soluția $\mathbf{w}^{(k)}$ a primei coloane dependente $k$ din $[\widetilde{\mathcal{S}} \mid \tilde{\mathbf{r}}]$ extrage **exact** perechea minimală $(u, v)$ **fără împărțire la $C$**:
     $$v(z) = \big(C_{\mathrm{lo}}(z) w^{(k)}(z)\big) \bmod z^{k+1}, \qquad u(z) = \big(G_{\mathrm{lo}}(z) w^{(k)}(z)\big) \bmod z^k,$$
     precum și numitorul fuzionat $a_{\min}(X) = d(X) w^{(k)}(X) + B(d, q)(\mathbf{r}_1^{(k)} + M_{12}^{(k)} \mathbf{w}^{(k)})$.
   - **Algoritmul Schur generalizat vectorizat pe $(C, G)$** (cu pași de bloc $h = \mathrm{val}_z(B_t) + 1 \ge 1$ și oprire exactă la $B_t = 0$) împreună cu **inversa fără istoric** $E = u / (Dv + z^2 Q u) \bmod z^{2r}$ (fără a forma $F_r$) și restaurarea completă a celor 70 de momente $S = N/A \bmod z^{70}$ au fost verificate pe **toate** cele `102.400` cazuri ponderate + `14` istorice + `631` dirijate (inclusiv toate cele `154` cazuri $m = 0$ netăiate), cu **0 erori** și amprentă fuzionată `(N, A)` identică bit-cu-bit cu `lifting.json` (`817bec172c630f385c0192d63c34753dfb8e1d8702eba9dfbc7135d1aff4dbd1`).
3. **`VERIFIED` (primitivă cuantică reversibilă compilată pe porți exacte — `schur2x2_direct`):**
   - Am compilat și verificat poartă-cu-poartă (`ExactGateSim`, ambele sensuri, fază externă, ancile curate, toate semnele HMR verificate individual) cel mai dificil nucleu local al familiei: rezolvitorul bloc $2 \times 2$ congruent Schur–Bezoutian direct din $(D, Q, E)$ in-place pe `(e0, e1, e2, e3) <-> (u0, u1, v1, v2)`, care tratează coerent **toate cele 3 ramuri de rang** (`B1`: $\Delta \ne 0$, inclusiv toate cazurile $e_0 = 0, e_1 \ne 0$ / tăietura $m = 17$; `B2`: $\Delta = 0, e_0 \ne 0$, fallback rang 1; `B3`: $e_0 = e_1 = 0$, bypass rang 0 / salt $\ge 3$) cu **0 biți de control vii la ieșire** și **0 cuvinte buffer $F$**.
   - Cost verificat: **`forward_T = 1.319 T`**, **`return_T = 1.541 T`** (`2.860 T` ambele sensuri), **`peak_Q = 957`** (`840 + 117` aux), **`698` HMR** ambele sensuri, **0 erori** pe toate cele **`106.987` cazuri** acoperite (`102.400` ponderate + `14` istorice + `477` dirijate nevide + `4.096` sintetice 3-ramuri; **`74.676.926` benzi HMR** verificate individual).
4. **`VERIFIED` + `PROJECTED` (obstrucții de lățime și limite inferioare exacte — Teoremele 2–3):**
   - **Neinjectivitate:** $(D, Q, E) \mapsto (C, G)$ pierde generic **4 cuvinte (48 biți)** (martor constructiv explicit pe rândul 0 real din `S.npy`) și se prăbușește cu **36 cuvinte (432 biți)** la $E = 0$ (`171` cazuri dirijate). Astfel $(D, Q)$ nu poate fi suprascris de $(C, G)$.
   - **Zidul de rang afin simultan:** `(D, Q, G, C)` are rang afin binar exact **`1.224 / 1.224`** ($Q_{\min} = 1.224 > 1.150$ la $m = 18$, $1.248$ la $m = 17$), unde întregul buget al frontului pentru `300 B` s-a prăbușit la `35.201,994 T` (iar bugetul `tail + right` este negativ; scor minim `525,813 B`). Chiar jumătatea `(D, Q, G, C_lo)` ($k = 9$) are rang afin binar **`1.032 / 1.032`**, unde bugetul `tail + right` a scăzut la `12.618,805 T` (aproape epuizat de formarea lui $G = DE$ singur la `11.844 T`), în timp ce Half-GCD costă **`75.652 T`** (`+63.033,195 T` exces, **`379,972 B`**).
   - **Falsificare completă pe toate cele 262 de lățimi `Q = 889..1150`:** nicio sub-familie — **S1** (Schur explicit, $Q \ge 2.880$, $\ge 207.792\text{ T}$), **S2** (Schur generalizat pas-cu-pas, $Q \ge 1.224$, `89.520 T` / `88.512 T`), **S3** (Half-GCD pe $(C, G)$ / $(C_{\mathrm{orig}}, E)$, $Q \ge 1.224$ complet sau $Q \ge 1.032$ half-split `379,972 B`), sau **S4** (recursie bloc-Schur zero-Möbius `SolveDQE` direct pe $(D, Q, E)$: `88.084 T` / `108.664 T` chiar cu stocare infinită gratuită, iar sub constrângerea reală de lățime $4 r_2 - 3 \le b$ minim **`369,067 B`** la `Q = 900` cu $E_{\mathrm{lo}}$ gratuit și **`421,714 B`** la `Q = 948` cu reconstrucție reală $E_{\mathrm{lo}}$) — nu atinge `< 300 B` sau `< 290 B` la nicio lățime $Q \in [889, 1150]$.

---

## 2. Derivare algebrică și demonstrații (Teoremele 1–3)

### 2.1. Teorema 1 (Complementul Schur bloc-Hankel, Bezoutianul $B(d, q)$ și liniarizarea lui $E_{\mathrm{hi}}$)

**Ipoteză.** Fie $S_0, \dots, S_{69} \in \mathbb{F}_{4096}$, $m \in \{1, \dots, 18\}$ ultima tăietură normală în primele 36 de momente ($r = 35 - m$, $L = 2r$), și intrarea vie $(D, Q, E)$ în puteri crescătoare ale lui $z$ cu $D(0) = 1$, $\deg D \le m$, $\deg Q < m$, $\mathrm{len}(E) = 2r$, satisfăcând $N_1 Q + D P_1 = z^{2m-2}$ și $D S + N_1 \equiv z^{2m} E \pmod{z^{70}}$. Notăm $d(X) = X^m D(1/X)$, $q(X) = X^{m-1} Q(1/X)$ și funcționala Hankel $\Lambda_S(X^k) = S_k$.

**Enunț.**
1. Blocul principal $H_{11} = \mathcal{H}_m(S)$ este inversabil și inversa sa coincide exact cu Bezoutianul Hankel $m \times m$:
   $$H_{11}^{-1} = B(d, q), \qquad \sum_{i,j=0}^{m-1} B_{i,j} X^i Y^j = \frac{d(X)q(Y) + d(Y)q(X)}{X + Y}.$$
2. Schimbarea de bază unitară superior-triunghiulară $L = \begin{pmatrix} I_m & C_1 \\ 0 & C_2 \end{pmatrix}$ de la $\{X^{m+j}\}$ la $\{X^j d(X)\}_{0 \le j < r}$ transformă $\mathcal{H}_{35}(S)$ în
   $$L^T \mathcal{H}_{35}(S) L = \begin{pmatrix} H_{11} & M_{12} \\ M_{12}^T & \mathcal{H}_r(D E) \end{pmatrix}, \qquad (M_{12})_{k,j} = e_{k+j-m}\ \ (e_{<0} := 0),$$
   al cărei complement Schur $\widetilde{\mathcal{S}} = \mathcal{H}_r(DE) + M_{12}^T B(d, q) M_{12}$ și membru drept extins $\tilde{\mathbf{r}} = (DE)_{r..2r-1} + M_{12}^T B(d, q) \mathbf{r}_1$ ($\mathbf{r}_{1,k} = e_{k+r-m}$) verifică identitatea exactă:
   $$\widetilde{\mathcal{S}} = L_{C_{\mathrm{lo}}}\,\mathcal{H}_r(F_r)\,L_{C_{\mathrm{lo}}}^T, \qquad \big[\widetilde{\mathcal{S}} \mid \tilde{\mathbf{r}}\big] = L_{C_{\mathrm{lo}}}\,\mathcal{H}_{r, r+1}(F_r)\,L_{C_{\mathrm{lo}}, r+1}^T,$$
   unde $C = 1 + z^2 Q E$, $L_{C_{\mathrm{lo}}} = T_r(C)$.
3. **Liniarizarea jumătății înalte $E_{\mathrm{hi}}$:** scriind $E = E_{\mathrm{lo}} + z^r E_{\mathrm{hi}}$, avem $F_r \equiv \frac{D E_{\mathrm{lo}}}{C_{\mathrm{lo}}} + z^r \frac{D E_{\mathrm{hi}}}{C_{\mathrm{lo}}^2} \pmod{z^{2r}}$. Pentru orice matrice Toeplitz inferior-triunghiulară $L_A$, $L_A \mathcal{H}_r(z^r X) L_A^T = \mathcal{H}_r(z^r A(z)^2 X(z))$ fără trunchiere de frontieră, deci factorul $C_{\mathrm{lo}}^2$ se simplifică identic în $\widetilde{\mathcal{S}}$; $E_{\mathrm{hi}}$ nu intră niciodată în $M_{12}$ sau $\mathbf{r}_1$.
4. **Rang de deplasare Hankel exact 2 ($\forall m \in \{1, \dots, 18\}$):**
   $$Z_r \widetilde{\mathcal{S}} + \widetilde{\mathcal{S}} Z_r^T = \mathbf{c}_{\mathrm{lo}}\mathbf{g}_{\mathrm{sh}}^T + \mathbf{g}_{\mathrm{sh}}\mathbf{c}_{\mathrm{lo}}^T, \qquad \mathbf{c}_{\mathrm{lo}} = C_{0..r-1},\quad \mathbf{g}_{\mathrm{sh}} = (0, G_0, \dots, G_{r-2})^T.$$

**Demonstrație.**
(1) Din $d(X)\tilde{S}(X) + n_1(X) = X^{-m-1}E(1/X)$ și $q(X)\tilde{S}(X) + p_1(X) = X^{-m}C(1/X)$ cu $C(0)=1$, rezultă $\Lambda_S(X^k d(X)) = 0$ ($0 \le k < m$), $\Lambda_S(X^k q(X)) = \delta_{k, m-1}$ ($0 \le k < m$). Pentru $0 \le k < m$, descompunerea $X^k = (X^k + Y^k) + Y^k$ anulează termenul $\frac{X^k+Y^k}{X+Y}(d(X)q(Y)+d(Y)q(X))$ sub $\Lambda_{S,X}$, iar din $n_1(Y)q(Y)+p_1(Y)d(Y) = 1$ rezultă $\Lambda_{S,X}(B(X,Y)) = 1$, deci $\Lambda_{S,X}(X^k B(X,Y)) = Y^k$, adică $H_{11} B(d, q) = I_m$.
(2) Direct din definiția lui $\Lambda_S$: $\Lambda_S(X^i d(X) \cdot X^j d(X)) = [X^{-1}] X^{i+j-1} D(1/X) E(1/X) = [z^{i+j}](D E)$ și $\Lambda_S(X^k \cdot X^j d(X)) = [z^{k+j-m}] E = e_{k+j-m}$. Deoarece $L_C$ comută cu $Z_r$, $Z_r(L_C \mathcal{H}_r(F_r) L_C^T) + (L_C \mathcal{H}_r(F_r) L_C^T) Z_r^T = (L_C \mathbf{e}_0)(L_C \mathbf{f}_{\mathrm{sh}})^T + \mathrm{sim.} = \mathbf{c}_{\mathrm{lo}}\mathbf{g}_{\mathrm{sh}}^T + \mathbf{g}_{\mathrm{sh}}\mathbf{c}_{\mathrm{lo}}^T$. Pentru $m \in \{16, 17, 18\}$ (ținând cont de cele $18-m$ zerouri inițiale ale lui $E$), avem exact $Z_m M_{12} = M_{12} Z_r^T$; pentru $m \le 15$, defectul de rang 1 $Z_m M_{12} + M_{12} Z_r^T = \mathbf{e}_0 \mathbf{u}^T$ cu $\mathbf{e}_0^T B(d, q) = D_m \mathbf{q}_{\mathrm{hi}}^T + Q_{m-1}\mathbf{d}_{\mathrm{hi}}^T$ furnizează exact termenii $D_m$ și $Q_{m-1}$, iar $2 D_m Q_{m-1} \mathbf{u}\mathbf{u}^T = 0$ în caracteristică 2. $\square$

### 2.2. Lema 1 (Unicitatea congruenței $L_{C_{\mathrm{lo}}}$) și Lema 2 (Extragerea în cazuri deficitare în rang)

**Lema 1 (Unicitatea congruenței care elimină inversiunea Möbius).** Fie $L_A, L_B$ matrice Toeplitz inferior-triunghiulare inversabile ($A(0)=B(0)=1$) ale căror coeficienți sunt polinoame în $(D, Q, E)$. Pentru ca generatoarele deplasării Hankel ale lui $L_A \mathcal{H}_r(F_r) L_B^T$, anume $L_A \mathbf{f}_{\mathrm{sh}} = (z A D E / C)_{0..r-1}$ și $L_B \mathbf{f}_{\mathrm{sh}}$, să fie polinoame în $(D, Q, E)$ fără inversiune $(1+z^2 QE)^{-1}$, este necesar și suficient ca $C(z) \mid A(z)$ și $C(z) \mid B(z) \pmod{z^{r-1}}$. În plus, o scalare unilaterală $L_C \mathcal{H}_r(F_r)$ păstrează $(L_C \mathcal{H}_r(F_r))_{i,j} = G_{i+j} + \sum_{b=0}^{j-1} C_{i+j-b} F_b$, deci **nu** elimină $F_r$ pentru $j \ge 1$. $\square$

**Lema 2 (Cazuri deficitare în rang, rangul Kronecker și extragere fără împărțire la $C$).** Deoarece $L_{C_{\mathrm{lo}}}$ este unitară inferior-triunghiulară, $\det(\widetilde{\mathcal{S}}_{0..t-1}) = \det(\mathcal{H}_t(F_r))$ pentru orice $1 \le t \le r$, iar rangul exact al matricei este **rangul Kronecker** al perechii minimale $(u, v)$:
$$\mathrm{rank}(\widetilde{\mathcal{S}}) = \mathrm{rank}(\mathcal{H}_r(F_r)) = k := \max(\deg_z v,\; \deg_z u + 1) \in \{0, \dots, r\},$$
cu convenția $\deg_z(0) = -\infty$ (când $v(z)$ are o rădăcină la infinit în $X = 1/z$, avem $\deg_z v < k$ — verificat pe **`26`** cazuri ponderate și **`31`** cazuri dirijate, inclusiv $u = u_0 \ne 0, v = 1 \implies \deg_z v = 0, k = 1$).
- Pentru $k = 0$ ($u = 0, v = 1$, i.e. $E = 0$), $\widetilde{\mathcal{S}} = 0$ și $A_{\min} = D$.
- Pentru $1 \le k \le r$, submatricea principală $\widetilde{\mathcal{S}}_{0..k-1}$ este nesingulară, iar soluția unică $\widetilde{\mathcal{S}}_{0..k-1}\mathbf{w}^{(k)} = \widetilde{\mathcal{S}}_{0..k-1, k}$ (cu $w^{(k)}(z) = 1 + w_{k-1} z + \dots + w_0 z^k = v(z)/C(z) \bmod z^{k+1}$) furnizează ambele polinoame **fără inversiune**:
  $$v(z) = \big(C_{\mathrm{lo}}(z) w^{(k)}(z)\big) \bmod z^{k+1}, \qquad u(z) = \big(G_{\mathrm{lo}}(z) w^{(k)}(z)\big) \bmod z^k,$$
  precum și numitorul fuzionat $a_{\min}(X) = d(X) w^{(k)}(X) + B(d, q)(\mathbf{r}_1^{(k)} + M_{12}^{(k)} \mathbf{w}^{(k)})$ de grad $m + k$.
- **Inversa fără istoric și fără $F_r$:** pentru orice $m \in \{0, \dots, 18\}$ și orice rang $k \in \{0, \dots, r\}$, polinomul $A(z) = D(z) v(z) + z^2 Q(z) u(z)$ are $A(0) = 1$, deci $E(z) = u(z) / A(z) \bmod z^{2r}$ restaurează exact $E$ (și $S = N/A \bmod z^{70}$ restaurează toate cele 70 de momente) fără istoric și fără a forma $F_r$. $\square$

### 2.3. Teorema 2 (Obstrucții de neinjectivitate și rang afin simultan pentru generatoarele de deplasare)

**Ipoteză.** Orice circuit reversibil care formează perechea de generatoare $(C, G) = (1 + z^2 Q E, D E) \bmod z^{2r}$ (sau $(C_{\mathrm{orig}}, E) = ((1 + z^2 Q E)/D, E) \bmod z^{2r}$) din intrarea vie $(D, Q, E)$ la $m = 18, r = 17$ (respectiv $m = 17, r = 18$).

**Enunț.**
1. **Neinjectivitatea suprascrierii $(D, Q, E) \mapsto (C, G)$:** aplicația mapează $\mathbb{F}_{4096}^{70} \to \mathbb{F}_{4096}^{66}$, având fibră generică de dimensiune exact **4 cuvinte (48 biți)** chiar pe $E_0 \ne 0, D_{18} \ne 0, Q_{17} \ne 0$. Martor constructiv verificat pe rândul `0` din `S.npy`: două stări distincte $(D^{(1)}, Q^{(1)}, E^{(1)})$ (`c86cd7e3...`) $\ne$ $(D^{(2)}, Q^{(2)}, E^{(2)})$ (`33f7e6e5...`) produc identic aceeași pereche $(C, G)$ (`8322fac3...`). Pe fibra $E = 0$ (`171` cazuri dirijate), colapsul este de **36 cuvinte (432 biți)**. Prin urmare, $(D, Q)$ nu poate fi șters în favoarea lui $(C, G)$.
2. **Zidul de lățime prin rang afin binar (verificat pe primele `2.048` rânduri ponderate $m = 18$):**
   - `(D[1..18], Q[0..17], G[0..33], C[2..33])` (`102` cuvinte = `1.224` biți, SHA-256 `a3cf0d89...`): rang afin binar exact **`1.224 / 1.224`** (`+335` qubiți peste `Q889`, `+74` qubiți peste `Q1150`; la $m = 17$: `1.248` biți).
   - `(D[1..18], Q[0..17], G[0..33], C[2..17])` (`86` cuvinte = `1.032` biți, SHA-256 `731ea1e9...`): rang afin binar exact **`1.032 / 1.032`** (`+143` qubiți peste `Q889`). Orice stare din care aceste valori sunt simultan citibile prin funcții afine fixe pe biți necesită cel puțin `1.224` (respectiv `1.032`) qubiți. $\square$

---

## 3. Recensământ complet al cazurilor deficitare în rang și verificări pe cuvinte (`VERIFIED`)

Toate verificările pe cuvinte au rulat prin [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_schur/check.py) sub `guard.py` (`peak_RSS = 74.133.504 B << 400 MB`, `65,658 s`, rezultate deterministe în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_schur/receipt.json), SHA-256 `844678973cc5bb151cfafe84eb4e69e13bc07ca0b51229a59591490834e031c8`):
- **Schur generalizat vectorizat pe $(C, G)$** (fără formarea lui $F_r$) + **inversa fără istoric** $E = u/(Dv+z^2Qu) \bmod z^{2r}$ + **restaurarea completă a celor 70 de momente** $S = N/A \bmod z^{70}$: verificate integral cu **0 erori** pe toate cele **`102.400` cazuri ponderate + `14` istorice + `631` dirijate** (inclusiv toate cele `154` cazuri $m = 0$ netăiate). Amprenta fuzionată `(N, A)` pe cele `102.414` cazuri locale coincide bit-cu-bit cu `merged_sha256` din [lifting.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/receipts/lifting.json) (`817bec172c630f385c0192d63c34753dfb8e1d8702eba9dfbc7135d1aff4dbd1`).
- **Verificări matriceale explicite ale Teoremei 1 și Lemei 2** ($H_{11} B(d, q) = I_m$, $\widetilde{\mathcal{S}} = L_C \mathcal{H}_r(F_r) L_C^T$, deplasare rang 2, rang Kronecker exact, extragere $(u, v)$ și $a_{\min}(X)$ din prima coloană dependentă $k$): verificate cu **0 erori** pe **`1.173` cazuri matriceale explicite** (`477` toate cazurile dirijate nevide acoperind `48` perechi distincte $(m, k)$ pe toate cele 18 tăieturi $m = 1 \dots 18$; `14` toți martorii istorici; `682` cazuri ponderate incluzând toate cele `38` cazuri $m = 17$, toate cazurile $E_0 = 0$, $D_m = 0$, $Q_0 = 0$, $k \le 2$, toate cele `26` perechi distincte $(m, k)$ observate și `64` cazuri de rang plin).

| Cohortă | Total rânduri | Tăieturi $m$ | $m=0$ | Rang plin ($k=r$) | Deficitar ($k<r$) | Copil nul ($k=0$) | $\deg_z v < k$ | $E_0 = 0$ | $E_0=E_1=0$ | $D_m = 0$ | $Q_0 = 0$ | Salturi Schur ($h$) | Erori |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Ponderată | 102.400 | `18`: 102.362, `17`: 38 | 0 | 2.818 (`2,75%`) | **99.582 (`97,25%`)** | 0 | 26 | 57 | 0 | 26 | 30 | `h=1`: 1.335.199, `h=2`: 302 | **0** |
| Istorică | 14 | `18`: 14 | 0 | 0 (`0%`) | **14 (`100%`)** | 0 | 0 | 0 | 0 | 0 | 0 | `h=1`: 188 | **0** |
| Dirijată | 631 | toate 19 (`0..18`) | 154 | 18 | **459** | 171 | 31 | 232 | 223 | 22 | 58 | `h=1..8, 19..35` | **0** |

*Observație critică:* pe **`99.582 / 102.400` (`97,25%`)** din probele ponderate și **`14 / 14` (`100%`)** din martorii istorici, matricea $\widetilde{\mathcal{S}}$ este **singulară** ($k < r$), invalidând orice algoritm bazat pe inversabilitatea blocului drept complet ($\widetilde{\mathcal{S}}^{-1}\mathbf{e}_{r-1}$).

---

## 4. Primitiva cuantică verificată pe porți exacte: `schur2x2_direct` (`VERIFIED`)

Pentru a evalua cel mai dificil nucleu local al familiei (eliminare bloc Schur–Bezoutian direct pe $(D, Q, E)$ cu tratarea coerentă a deficitului de rang și a saltului $e_0 = 0$), am proiectat, compilat și verificat integral pe porți (`ExactGateSim`) kernelul reversibil in-place **`schur2x2_direct`**:

- **Interfață și registre (cadru viu `840 Q`):** citește nemodificat 5 cuvinte `(d1, d2, d3, q0, q1)` din `(D, Q)` și transformă in-place 4 cuvinte `(e0, e1, e2, e3) <-> (u0, u1, v1, v2)` din `E`, cu **0 biți de control vii la ieșire**.
- **Cantități de tip $F$ și buffer de înlocuire (declarație explicită):** **0 cuvinte buffer $F$**. Etapa 1 (`stage1_shear`, `336 T`/sens, `12 aux`, `12 HMR`) aplică o forfecare unitară inferior-triunghiulară $(e_0, e_1, e_2, e_3) \mapsto (s_{00}=F_0, s_{01}=F_1, r_0=(DE)_2, r_1=(DE)_3+q_0 e_0 e_1+q_1 e_0^2 = F_3 + C_2 F_1)$. În Etapa 2, `r0` este comutat temporar în $s_{11} = r_0 \oplus q_0 e_0^2 = F_2$ (deoarece $L_{C_{\mathrm{lo}}, 2} = I_2$). Nici $F_3$, nici $F_4 \dots F_{33}$ nu sunt calculate sau stocate vreodată.
- **Rutarea coerentă a pivotului (bijecție totală pe $\mathbb{F}_{4096}^4$ cu 1 singură inversare `inv_into`):** folosim invariantul exact dintre intrare și ieșire
  $$\Delta = s_{00} s_{11} \oplus s_{01}^2 \equiv u_0^2 v_2 \oplus u_1(u_1 \oplus u_0 v_1), \qquad s_{00} \equiv u_0,$$
  împreună cu fanioanele locale decomputate complet $z = [\Delta = 0]$, $g = z \land [s_{00} = 0]$, $b_2 = z \land \neg g$ și numitorul comun nenul $\mathrm{denom} = (\neg z)\Delta \oplus b_2 s_{00} \oplus g$:
  - **Ramura `B1` ($\Delta \ne 0$):** acoperă uniform atât pasul regulat ($e_0 \ne 0$), cât și **toate** salturile $h = 2$ ($e_0 = 0, e_1 \ne 0$, inclusiv toate cele `38` cazuri ponderate $m = 17$ și cazurile $m = 18$ cu $e_0 = 0$); rezolvă $\widetilde{\mathcal{S}}_{2\times 2}\mathbf{w} = \tilde{\mathbf{r}}$ și extrage $(u_0, u_1, v_1, v_2)$ prin congruența $v_2 = w_0 \oplus q_0 s_{00}$, $u_1 = s_{01} \oplus s_{00} w_1$, satisfăcând exact $(Dv + z^2 Q u)E \equiv u \pmod{z^4}$.
  - **Ramura `B2` ($\Delta = 0, e_0 \ne 0$):** fallback rang 1 cu $v_1 = s_{01}/s_{00} = e_1/e_0 \oplus d_1$, $u_1 = r_1 \oplus r_0 v_1$ (nul identic când rangul exact este 1) și $v_2 = u_1(u_1 \oplus s_{01})/s_{00}^2$ (forțând $\Delta_{\mathrm{out}} = 0$, $u_0 \ne 0$, disjunct de `B1` și `B3`).
  - **Ramura `B3` ($e_0 = e_1 = 0$):** bypass $(0, 0, r_0, r_1)$ (nul identic la $E = 0$, disjunct prin $u_0 = u_1 = 0$).

| Cohortă verificată pe porți (`ExactGateSim`) | Rânduri acoperite | Excluse ($m=0$) | `B1` (reg. incl. $e_0=0$) | `B2` ($\Delta=0, e_0\ne 0$) | `B3` ($e_0=e_1=0$) | `peak_Q` (`aux`) | `fwd T` / `ret T` | HMR/inst (benzi verificate) | Erori (val/fază/HMR/scratch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ponderată (`102.400`) | 102.400 | 0 | 102.386 | 14 | 0 | **957** (117) | **1.319 / 1.541** | 698 (`71.475.200`) | **0 / 0 / 0 / 0** |
| Istorică (`14`) | 14 | 0 | 14 | 0 | 0 | **957** (117) | **1.319 / 1.541** | 698 (`9.772`) | **0 / 0 / 0 / 0** |
| Dirijată (`631`, $m\ge 1$)* | 477 | 154 | 222 | 32 | 223 | **957** (117) | **1.319 / 1.541** | 698 (`332.946`) | **0 / 0 / 0 / 0** |
| Sintetică 3-ramuri | 4.096 | 0 | 2.048 | 1.024 | 1.024 | **957** (117) | **1.319 / 1.541** | 698 (`2.859.008`) | **0 / 0 / 0 / 0** |
| **Total verificat pe porți** | **106.987** | **154** | **104.670** | **1.070** | **1.247** | **957** | **2.860 T/total** | **74.676.926** | **0 / 0 / 0 / 0** |

*\*Notă explicită de domeniu:* pe toate cele `102.414` cazuri locale ($m \in \{17, 18\}$) și pe cele `317` cazuri dirijate cu $m \in \{17, 18\}$, toate cele 5 cuvinte `(d1, d2, d3, q0, q1)` există direct în cadrul viu de `840 Q`; pe cazurile dirijate cu $m \in \{1, 2\}$, coeficienții absenți de grad înalt sunt completați clasic cu zero; cele `154` cazuri $m = 0$ (netăiate) sunt excluse explicit. Număr exact de porți pe ambele sensuri: `CCX = 2.860`, `CX = 91.880`, `CZ_IF = 8.772`, `HMR = 698`, `SWAP = 72`, `X = 240`, `Z_IF = 246`.

---

## 5. Teorema 3: Costuri exacte, limite inferioare și falsificarea `< 300 B` pe `Q = 889..1150` (`VERIFIED` + `PROJECTED`)

Comparăm toate cele patru sub-familii (**S1–S4**) cu plafonul de înlocuire simultană `(E <-> F_r) + copil drept` din [shared.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/shared.py) (`entry_budget(Q, goal)`), unde copilul stâng + restul rădăcinii (`left + root_except_EF`) și `S3 + scan = 132.891,804150 T` rămân la valorile optimiste din `council.py`. La `Q = 889`, bugetul combinat este strict sub **`79.520,054 T`** pentru `300 B` și **`68.898,459 T`** pentru `290 B` (ambele sensuri).

### 5.1. Contabilizare exactă pe sub-familii ($m = 18, r = 17, L = 34$)

*Corectitudine contabilă (fără penalizări artificiale):* pentru generatoarele $(C, G)$ unde $C_{2..33} = (QE)_{0..31}$ primește deja un buffer separat de 32 cuvinte, calculul out-of-place al lui $C$ din $(Q, E)$ costă exact **$18 + 32 - 1 = 49$ înmulțiri** (nu `161` ca triunghiular in-place), urmat de $G = DE \bmod z^{34}$ in-place (`short_tri(34, 18) = 141` înmulțiri), total setup **`190` înmulțiri** (respectiv **`178`** pentru $(C_{\mathrm{orig}}, E)$: `49` + `short_tri(32, 18) = 129`).

| Sub-familie (fără materializarea lui $F_r$) | Buffer înlocuire (cuv. / Q) | $Q_{\min}$ (fără scratch pivot) | Mul / sens | T ambele sensuri (fără rutare/salturi) | Buget `tail+right` 300 B la $Q_{\min}$ | Verdict |
|---|---|---:|---:|---:|---:|---|
| **S1:** Complement Schur explicit $\widetilde{\mathcal{S}}, \tilde{\mathbf{r}}$ | 170 / +2.040 | **2.880** | $\ge 2.447$ | $\ge 207.792$ | negativ ($\ll 0$) | **Falsificat** (lățime + T) |
| **S2:** Schur generalizat pas-cu-pas $(C, G)$ | 32 / +384 | **1.224** | 1.039 (+17 inv) | **89.520** | **negativ** (`DN_cap = 35.202 T`) | **Falsificat** (T > Q889 și $Q > 1150$) |
| **S2':** Schur generalizat pas-cu-pas $(C_{\mathrm{orig}}, E)$ | 32 / +384 | **1.224** | 1.027 (+17 inv) | **88.512** | **negativ** (`DN_cap = 35.202 T`) | **Falsificat** (T > Q889 și $Q > 1150$) |
| **S3a:** Half-GCD pe $(C, G)$ (`refresh`, full $C$) | 32 / +384 | **1.224** | 844 | **73.888** (`525,81 B`) | **negativ** (`DN_cap = 35.202 T`) | **Falsificat** (zid $Q = 1.224 > 1.150$) |
| **S3b:** Half-GCD pe $(C_{\mathrm{orig}}, E)$ (`2x2-matrix`, fără `refresh`) | $32 + 4k$ | **$> 1.224$** | 797 | **69.940** (`> 521 B`) | **negativ** (`DN_cap < 35.202 T`) | **Falsificat** (zid $Q > 1.224$) |
| **S3c:** Half-GCD half-split $k=9$ ($C_{\mathrm{pre}}, C'$ 16 cuv.) | 16 / +192 | **1.032** | 865 | **75.652** (`379,97 B`) | **`12.618,8 T`** (epuizat de $G$ singur!) | **Falsificat** (`6,0×` peste buget) |
| **S4a:** `SolveDQE` zero-Möbius, nelimitat (`opt_free_cof`) | $\ge 76$ (ignorat!) | contrafactual ($\ge 1.752$) | 828 | 72.544 (cofactor+stocare gratis!) | `79.520 T` (@ Q889) | Contrafactual ne-fizic |
| **S4b:** `SolveDQE` zero-Möbius, nelimitat (`mat_free_elo`) | $\ge 55$ (ignorat!) | contrafactual | 939 | **81.868** | `79.520 T` (@ Q889) | **Falsificat** (`+2.348 T` chiar cu $E_{\mathrm{lo}}$ gratis) |
| **S4c:** `SolveDQE` zero-Möbius, nelimitat (`opt_ref`) | $\ge 55$ (ignorat!) | contrafactual | 1.013 | **88.084** | `79.520 T` (@ Q889) | **Falsificat** (`+8.564 T` chiar cu $E_{\mathrm{lo}}$ gratis) |
| **S4d:** `SolveDQE` zero-Möbius, nelimitat (`mat_real_elo` / `real_elo_ref`) | $\ge 41$ (ignorat!) | contrafactual | 1.216 / 1.258 | **105.136 / 108.664** | `79.520 T` (@ Q889) | **Falsificat** (`+25,6k..+29,1k T`) |
| **S4e:** `SolveDQE` zero-Möbius, **lățime mărginită** (`opt_ref`) | $\le b$ cuv. | **900** (optim `b=5`) | 1.678 | **143.944** (`369,07 B`) | **`72.366,5 T`** (@ Q900) | **Falsificat** (`+71.577,5 T` exces) |
| **S4f:** `SolveDQE` zero-Möbius, **lățime mărginită** (`real_elo_ref`) | $\le b$ cuv. | **948** (optim `b=9`) | 1.895 | **162.172** (`421,71 B`) | **`48.483,4 T`** (@ Q948) | **Falsificat** (`+113.688,6 T` exces) |

*Notă pentru $m = 17, r = 18, L = 36$:* costurile cresc și mai mult: `S3a` = `79.944 T` (la $Q \ge 1.248$), `S4c (opt_ref)` = `96.408 T`, `S4d (real_elo_ref)` = `119.088 T`.
*Notă privind creditarea disjunctă a fuziunii rădăcinii (`merge(18, 17) = 11.340 T`):* deoarece intrările vii sunt exclusiv $(D, Q, E)$ (iar $N_1, P_1$ **nu** sunt vii), absorbția în $(D_{35}, Q_{35})$ nu produce perechea $(N_{35}, D_{35})$ fără o inversare modulară completă de grad 35 (`flip(D_35, Q_35)`). Chiar acordând ipotetic creditul nevalid de `-11.340 T`, varianta realistă `S4d` rămâne la `97.324 T > 79.520 T`, iar variantele cu lățime mărginită `S4e/S4f` depășesc bugetul cu `+60k..+102k T`.

### 5.2. Profilul pe lățimi `Q = 889..1150` (`PROJECTED`, toate cele 262 lățimi scanate)

| Lățime `Q` | Cuvinte libere `b` | Buget `DN` 300 B (T) | Buget `tail+right` 300 B (T) | Buget `tail+right` 290 B (T) | `S4` mărginit `opt_ref` (T / scor B) | `S4` mărginit `real_elo` (T / scor B) | `S3` half-split `k=9` (scor B) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **889** | 4 | 185.756,05 | **79.520,05** | 68.898,46 | 263.980 / **473,665 B** | 420.892 / **621,394 B** | imposibil ($Q < 1.032$) |
| **900** | 5 | 178.014,49 | **72.366,49** | 62.002,94 | 143.944 / **369,067 B** *(optim `opt_ref`)* | 218.536 / **441,042 B** | imposibil ($Q < 1.032$) |
| **913** | 6 | 169.223,67 | 65.255,67 | 55.185,16 | 143.944 / 378,137 B | 218.536 / 452,207 B | imposibil ($Q < 1.032$) |
| **924** | 7 | 162.073,26 | 59.785,26 | 49.953,09 | 143.944 / 385,595 B | 218.536 / 461,461 B | imposibil ($Q < 1.032$) |
| **936** | 8 | 154.558,54 | 53.446,54 | 43.864,86 | 143.944 / 394,448 B | 218.536 / 472,297 B | imposibil ($Q < 1.032$) |
| **948** | 9 | 147.327,37 | 48.483,37 | 39.142,73 | 113.032 / 369,105 B | 162.172 / **421,714 B** *(optim `real_elo`)* | imposibil ($Q < 1.032$) |
| **957** | 9 | 142.081,58 | 44.245,58 | 35.079,80 | 113.032 / 375,047 B | 162.172 / 428,659 B | imposibil ($Q < 1.032$) |
| **960** | 10 | 140.365,68 | 42.781,68 | 33.673,09 | 113.032 / 377,125 B | 162.172 / 431,075 B | imposibil ($Q < 1.032$) |
| **1.008** | 14 | 114.960,79 | 21.408,79 | 13.147,03 | 99.172 / 394,124 B | 135.880 / 438,556 B | imposibil ($Q < 1.032$) |
| **1.032** | 16 | 103.566,81 | **12.618,81** | 4.736,85 | 99.172 / 409,812 B | 135.880 / 456,384 B | 75.652 / **379,972 B** *(optim `S3c`)* |
| **1.056** | 18 | 92.940,82 | 3.252,82 | −4.274,93 | 93.880 / 420,391 B | 124.792 / 461,455 B | > 395 B |
| **1.150** | 25 | 57.530,95 | −30.309,05 | −36.656,47 | 89.680 / 489,036 B | 114.040 / 527,414 B | > 468 B |

**Concluzie cantitativă (Teorema 3):**
- Pentru familia **S2/S3** bazată pe generatoarele de deplasare $(C, G)$ sau $(C_{\mathrm{orig}}, E)$: deși Half-GCD pe $(C, G)$ scade sub `79.520 T` în număr brut de porți (`73.888 T` cu `refresh`, respectiv `69.940 T` pe $(C_{\mathrm{orig}}, E)$ cu matrice $2\times 2$), **Teorema 2** blochează fizic executarea sa sub `Q = 1.224` (pentru $C$ complet) și sub `Q = 1.032` (pentru half-split $k = 9$), lățimi la care factorul $Q^2$ reduce bugetul rămas la `12.618,8 T` (la `Q = 1.032`, scor minim **`379,972 B`**) sau negativ (la `Q = 1.224`, unde întregul buget al frontului este `35.202 T`, scor **`525,813 B`**). Orice tăietură $k < 9$ mărește coada $C'$ ($2(r-k) \ge 18 > 16$), agravând lățimea.
- Pentru familia **S4 (`SolveDQE`)** care elimină complet atât $F_r$, cât și $C$: evitarea lui $C$ forțează formarea lui $(D', Q')$, multiplicarea cu $D'$, împărțirea la $D$ și produsul de wrap $\lfloor D' E_{\mathrm{lo}}/z^{2k}\rfloor$ la fiecare nod al arborelui binar; optimul exact peste toți cei $C_{16} = 35.357.670$ arbori binari depășește deja bugetul chiar cu stocare infinită gratuită (`81.868..88.084 T` cu $E_{\mathrm{lo}}$ gratuit, `105.136..108.664 T` cu reconstrucția reală $E_{\mathrm{lo}} = u_1/D'$), iar impunerea lățimii reale $4r_2 - 3 \le b$ duce scorul proiectat minim la **`369,067 B`** (`Q = 900`, `opt_ref`) și **`421,714 B`** (`Q = 948`, `real_elo_ref`) pe întreg intervalul `Q = 889..1150`.
- Aceasta reprezintă o **falsificare precisă și delimitată** pentru familia complementului Schur bloc-Hankel, Bezoutian și factorizare cu structură de deplasare $(C, G)$ / $(D', Q', E')$, **nu** o excludere universală a altor arhitecturi (de exemplu, eliminarea tăieturii de la rădăcină sau schimbarea completă a frontului).

---

## 6. Limitări explicite, fișiere livrate și reproducere

- **Lipsuri și excluderi explicite:** (1) Nu există un circuit complet de porți pentru întregul copil drept ($r = 17/18$); doar primitiva locală $2 \times 2$ `schur2x2_direct` este compilată și verificată pe porți (`peak_Q = 957`). (2) Rutarea coerentă a gradelor/salturilor pentru $h \ge 3$ și tăieturi $m \le 16$, curățarea reziduului de coadă din Schur generalizat (32 cuvinte), conversia monic $\to$ nativ `#76` și construcția KMB nu sunt implementate (`complete_Q = null`, `forward_T = null`, `return_T = null`, `HMR = null`, `net_saving = null`, `build = false`).
- **Fișiere livrate în `free_width_arch_02/neon_schur`:**
  - [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_schur/check.py) (script unic principal, SHA-256 `653a11f4ad6f0205623871662dc3f097ae3bd2f41b59e256c64fe5a75394c6cb`),
  - [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_schur/receipt.json) (determinist, scris prin `Path.write_text`, SHA-256 `844678973cc5bb151cfafe84eb4e69e13bc07ca0b51229a59591490834e031c8`),
  - [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_schur/handoff.json),
  - [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_02/neon_schur/REPORT.md).
- **Reproducere (CPU-only, Windows PowerShell):**

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\neon_schur'; $env:TMP=$env:TEMP=$PWD.Path; pwsh -NoProfile -Command "`$env:CUDA_VISIBLE_DEVICES=''; python -I -B ..\guard.py check.py"
```
