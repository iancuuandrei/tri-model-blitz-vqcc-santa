<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raport `neon_dual` — Realizări biliniare comune, polarizat-transpuse și cu jeturi pe subcorpuri pentru `(E, C)` la o tăietură Padé (`Q = 889..960`)

## 1. Verdict executiv

- **Verdict (`VERIFIED`, rezultat negativ delimitat pentru tăietura completă + lemă pozitivă izolată pe jeturi):**
  1. **Nu există amortizare biliniară comună pentru `(E, C)` pe prefixul comun de sindroame `S` și nici realizare completă cu intrări accesibile sub `300 B` la lățimile `Q = 889..960` (`build: false`, `net_saving: null`).**
  2. **Fără amortizare la nivel de corp $\mathbb{F}_{2^{12}}$ (Teorema 1):** chiar cu registre disjuncte și fără panelare, rangul biliniar exact peste $\mathbb{F}_{2^{12}}$ al perechii de produse de mijloc $(\tilde{E}, C_{2..L-1})$ pe **același** vector de sindroame $\mathbf{s}$ este exact suma $(m + L - 1) + (m + L - 3) = 2m + 2L - 4$. Partajarea transformării Vandermonde a lui $\mathbf{s}$ amortizează doar porți Clifford (`CX`) și **exact `0` porți `T`**. Singura economie algebrică exactă peste `../chair/price.py` este identitatea dovedită **$C_0 = 1, C_1 = D_1$**, care scurtează `C` de la $L - 1$ la $L - 2$ cuvinte.
  3. **Avertisment critic de tarifare (`M1` vs. `M4`/`M5`):** aplicată direct peste modelul optimist `../chair/price.py` (`M0 = 303.32 B`), singura identitate $C_1 = D_1$ elimină câte un panel complet ori de câte ori $L \equiv 2 \pmod b$ (inclusiv toate sub-tăieturile cu $r = 1$, unde $L - 2 = 0$), reducând tariful optimist `M0` cu **`-5,124 T`** până la **`M1 = 298.49 B`** la `Q = 889` (`b = 4`, `top_m = 14`). **Această cifră este însă iluzorie:** ea depinde simultan de patru cadouri ne-fizice din `price.py` (stocare gratuită de 14 cuvinte pentru $Q_1$ într-un registru liber de 4 cuvinte, acces gratuit la prefixul distrus $S_{14..27}$, supraviețuire gratuită a lui $S_{\text{hi}}$ după suprascrierea cu $E$, și sub-blocuri/curățare gratuite pentru $C$). Îndată ce taxăm onest chiar și **una** dintre constrângerile de accesibilitate — stocarea lui $Q_1$ în spațiul liber (`M4`, optim **`363.66 B`** la `Q = 960`, **`468.45 B`** la `Q = 889`) sau dublu `refresh` involutiv $N_1 \leftrightarrow Q_1$ + reconstrucția prefixului $R_E$ (`M5`, optim **`336.15 B`** la `Q = 889`, `+38,402 T` peste `300 B`) — tăietura Padé este respinsă decisiv pe întreg intervalul `Q = 889..960`.
  4. **Fără amortizare polarizată / mixt-pătratică pe locurile $\mathbb{F}_4 / \mathbb{F}_{16}$ (Teorema 3):** peste $\mathbb{F}_2$, $(s; d, q) \mapsto (sd, sq)$ în $\mathbb{F}_4$ are complexitate multiplicativă exactă `6` chiar și cu porți `CCX` mixt-pătratice arbitrare (verificat exhaustiv pe toate cele `651` forme alternante de rang 2 pe 6 biți: $\max \dim = 2 < 4$). Peste $\mathbb{F}_4$, $I_2 \otimes \mathbb{F}_{16}$ are rang exact `6` (inegalitatea Sylvester). Chiar la limita de mediere pe $\mathbb{F}_8$ (`11` față de `12`, adică `77` CCX/pereche față de `84`), economia maximă de `7` CCX/punct comun valorează doar **`-2,520 T`** (`M3` vs. `M1` la `Q = 889`), insuficientă chiar peste `M0` (`+3,524 T` deficit) și complet irelevantă peste modelele oneste `M4`/`M5` (`+38k..+58k T` deficit).
  5. **Overlap-Save domină strict Overlap-Add în spațiu mărginit `b` (Teorema 2):** pentru `b < m` (toate tăieturile de vârf la `Q = 889..960`, unde `b = 4..10`), Overlap-Add este imposibil; chiar pentru `b >= m`, Overlap-Save (`price.py`) îl domină strict cu decalaj $\frac{(m-1)^2}{b(b-m+1)} > 0$.
  6. **Lemă pozitivă izolată (`VERIFIED` pe porți `ExactGateSim`, `0` ancile extra, toate cele `102,414` cazuri):** deși jeturile pe subcorpuri **înrăutățesc** produsele de mijloc dreptunghiulare ($60N - 15 > 42N$), izomorfismele monogene $\mathbb{F}_{2^{12}}[z]/(z^d) \cong \mathbb{F}_{16}[T]/(q(T)^d)$ ($d \in \{2, 3\}$) și $\mathbb{F}_{64}[T]/(p(T)^d)$ ($d \ge 4$) **bat strict** limita biliniară $\mathbb{F}_{2^{12}}$ pe **produse scurte** $A B \bmod z^d$ și pe **blocul triunghiular de prefix** $R_E$ (reducere `21.43%–27.42%` în `T`, cu **`0` ancile suplimentare** și ștergere HMR în `0 T`).

---

## 1.1. Distincția epistemică (`CERTIFIED` / `VERIFIED` / `PROJECTED`)

- **`CERTIFIED`**: exclusiv cifrele arhivate `#76` din [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/RESULTS.json) (`Q = 889`, `325,796` T static, `325,266.923695` T taxat, scor `306.231705418 B`, `S3 = 88,926.763743` T, `Chien = 43,965.040407` T, `Front = 192,375.119544` T).
- **`VERIFIED`**: toate demonstrațiile algebrice, verificările exhaustive (`GF(4)` mixt-pătratic, `GF(16)/GF(4)` Sylvester, `GF(8)` mediere), identitățile Padé pe `102,400 + 14 + 631` cazuri, simulările exacte pe porți (`ExactGateSim`, ambele sensuri, ancile curate, `14,815,764` căi HMR independente, `0` erori) și reluarea exactă DP `M0..M5` generate determinist de [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_dual/check.py) sub `python -I -B ..\guard.py check.py` (`peak_RSS = 112,291,840 B << 400 MB`, `38.472 s`) în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_dual/receipt.json) (SHA-256 `6913c9dc8a5f09d8bce94f42ceaebbbf482b71ca3efb0d8825e2d5eef8a9d170`).
- **`PROJECTED`**: scorurile DP `M0..M5` (inclusiv contrafactualele optimiste `M1`, `M2`, `M3` care nu taxează accesibilitatea completă) — modele de screening, **nu** circuite complete compilate (`build: false`, `net_saving: null`).

---

## 2. Identități algebrice exacte și pericole de accesibilitate (`VERIFIED`)

Pe toate cele **`102,400` cazuri ponderate**, **`14` martori istorici** (`../tmp/S.npy`, SHA-256 `70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`) și **`631` cazuri direcționate** (`154` la `cut_0`, `477` netriviale `cut_1..18`) din [lifting.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/lifting.py) (`0` erori):

1. **Structura comună a ferestrei de sindroame** la tăietura adaptivă $m \in \{17, 18\}$ ($r = 35 - m$, $L = 2r$, $D_1 P_1 + N_1 Q_1 = z^{2m-2}$, $D_1(0) = 1$):
   $$E_k = S_{2m+k} \oplus \sum_{j=0}^{m-1} D_{j+1} S_{2m-1-j+k} \quad (0 \le k < L), \qquad C_0 = 1,\quad C_1 = D_1,$$
   $$C_{k+2} = \sum_{j=0}^{m-1} Q_j S_{2m+k-j} \quad (0 \le k \le L - 3).$$
   Partea multiplicativă a lui $E$ citește exact $\mathbf{W}_E = (S_m, \dots, S_{2n-2})$ (lungime $m + L - 1$), iar $C_{2..L-1}$ citește $\mathbf{W}_C = (S_{m+1}, \dots, S_{2n-3}) \subset \mathbf{W}_E$.
2. **Eliminantul exact, identitatea unimodulară de prefix și inversarea în $Y = E/C$:**
   $$D_1(z) C(z) \equiv 1 + z^2 Q_1(z) E(z) \pmod{z^L}, \qquad \bigl(D_1(z) + z^2 Q_1(z) Y(z)\bigr) C(z) \equiv 1 \pmod{z^L},$$
   $$E = R_E + D_1 S_{\text{hi}} \bmod z^L, \qquad C = R_C + z^2 Q_1 S_{\text{hi}} \bmod z^L, \qquad D_1 R_C + z^2 Q_1 R_E = 1.$$
   Inversând ordinea coeficienților, blocul de prefix $R_E$ este exact un produs scurt:
   $$R_{E, m-1-t} = [z^t]\bigl(\tilde{D}(z)\tilde{S}_{\text{pref}}(z)\bigr) \pmod{z^m}, \qquad \tilde{D}_j = D_{m-j},\; \tilde{S}_{\text{pref}, j} = S_{2m-1-j}.$$
3. **Contoare empirice de risc pe `S.npy` (`102,400` ponderate / `14` istorice / `477` direcționate netriviale):**
   - `cut_18 = 102,362` (`14` istorice), `cut_17 = 38` (`0` istorice);
   - **`zero_Dm = 26`** ponderate (`0` istorice, `22` direcționate): pe `26` cazuri reale, $D_m = 0$, ceea ce face **singulară** deplasarea triunghiular-superioară $S_{0..m-1} \mapsto W \mapsto S_{m..2m-1}$ ($W_{m-1} = D_m S_{m-1} = 0$);
   - `zero_Q0 = 30` ponderate (`0` istorice, `58` direcționate); `zero_N0 = 21` ponderate (`0` istorice, `442` direcționate).

---

## 3. Demonstrații concise (Teoremele 1–5)

### Teorema 1 (Rangul biliniar exact peste $K = \mathbb{F}_{2^{12}}$ — amortizare zero la nivel de corp)
**Enunț.** Pentru orice corp $K$ cu $|K| \ge m + L - 1$, $m, L, L' \ge 1$, $\delta \ge 0$, $L' + \delta \le L$, aplicația biliniară $\mathcal{B}_{m, L, L', \delta}(\mathbf{s}; \mathbf{d}, \mathbf{q}) = (M_{L \times m}(\mathbf{s})\mathbf{d},\; M'_{L' \times m, \delta}(\mathbf{s})\mathbf{q})$ are rang biliniar exact:
$$\operatorname{rank}_K(\mathcal{B}_{m, L, L', \delta}) = (m + L - 1) + (m + L' - 1).$$

**Demonstrație.** Prin principiul transpunerii, $\operatorname{rank}_K(\mathcal{B}) = \operatorname{rank}_K(\Phi)$ pentru $\Phi((a,b),(d,q)) = a(x)d(x) + x^\delta b(x)q(x) \in K[x]_{< m+L-1}$ ($\deg a < L, \deg b < L', \deg d, q < m$). Fie $\Phi = \sum_{r=1}^R \ell_r(a,b)\tilde{\ell}_r(d,q) w_r$.
1. Pe $U_+ = \{a_0 = b_0 = 0\}$ ($\dim U_+ = L + L' - 2$), restricțiile $\ell_r|_{U_+}$ generează $U_+^*$ (dacă $\ell_r(a,b)=0\ \forall r$, setarea $(d,q)=(1,0)$ și $(0,1)$ implică $a=b=0$).
2. Reordonăm ultimele $L + L' - 2$ forme să fie bază pe $U_+^*$ și le anulăm exprimând $(a_+, b_+)$ liniar în $(a_0, b_0)$: obținem $a(x) = a_0 P_1(x) + b_0 Q_1(x)$, $b(x) = a_0 P_2(x) + b_0 Q_2(x)$ cu $P_1(0)=Q_2(0)=1$, $Q_1(0)=P_2(0)=0$.
3. Cele $R' = R - (L + L' - 2)$ produse rămase calculează exact $a_0(P_1 d + x^\delta P_2 q) + b_0(Q_1 d + x^\delta Q_2 q)$ în $K[x]$ (fără trunchiere). Matricea $M(x) = \begin{pmatrix} P_1 & x^\delta P_2 \\ Q_1 & x^\delta Q_2 \end{pmatrix}$ are $\det M(x) = x^\delta(P_1 Q_2 - P_2 Q_1)$ cu $(P_1 Q_2 - P_2 Q_1)(0) = 1 \neq 0$, deci $\det M(x) \neq 0$ în domeniul de integritate $K[x]$. Astfel $(d, q) \mapsto M(x)\binom{d}{q}$ este injectivă pe $K^{2m}$, forțând $R' \ge 2m$, deci $R \ge (m + L - 1) + (m + L' - 1)$. Limita superioară este atinsă de Vandermonde (în `isolated_joint_EC_panel`, punctul `pt = 0` se anulează identic pentru $C_{2..w}$, atingând exact $2N - 1$). $\square$

*(Corolar: pentru $k$ produse de mijloc simultane de lungimi $L_1, \dots, L_k$ pe același $\mathbf{s}$, $\operatorname{rank}_K = \sum_{j=1}^k (m + L_j - 1)$.)*

### Teorema 2 (Overlap-Save domină strict Overlap-Add în spațiu $b$)
Pentru calcularea a $L'$ coeficienți ai lui $C$ într-un buffer de $b$ cuvinte: Overlap-Save (`price.py`) costă $L' + \lceil L'/b \rceil(m-1) \approx L'(1 + \frac{m-1}{b})$ pentru orice $b \ge 1$. Overlap-Add necesită $m - 1$ cuvinte de transport (imposibil pentru $b < m$), iar pentru $b \ge m$ produce doar $w' = b - m + 1$ ieșiri/bloc la cost $b$, adică $\approx L' \frac{b}{b-m+1}$, strict mai scump cu $\frac{(m-1)^2}{b(b-m+1)} > 0$ (decalaj minim `0.011111` pe $m \in [2, 18], b \in [m, 10]$). $\square$

### Teorema 3 (Absența amortizării polarizate / pe biți pe locurile $\mathbb{F}_4 / \mathbb{F}_{16}$ și plafonul $\mathbb{F}_8$)
1. **$\mathbb{F}_4$ polarizat / mixt-pătratic:** cele 4 forme pătratice ale lui $(sd, sq)$ generează un subspațiu $\mathcal{Q}$ de dimensiune 4 în care orice formă nenulă are matrice alternantă de rang 4. Cinci porți `CCX` mixte $p_1, \dots, p_5$ ar forța $\mathcal{Q}$ să fie hiperplan în $\operatorname{span}(p_1 \dots p_5)$, deci $p_1 \oplus w_k$ ar trebui să aibă rang 2 pentru 4 elemente independente $w_1 \dots w_4 \in \mathcal{Q}$. Intersecția imaginilor $\operatorname{Im}(B(w_k))$ obligă $p_1 = s_0 s_1$, dar $B(s_0 s_1) \oplus B(w)$ rămâne de rang 4. Verificarea exhaustivă pe toate cele `651` forme de rang 2 pe 6 biți confirmă $\max \dim = 2 < 4$, deci $\mathrm{MC}_{\mathbb{F}_2}(I_2 \otimes \mathbb{F}_4) = 6$.
2. **$I_2 \otimes \mathbb{F}_{16}$ peste $\mathbb{F}_4$:** dacă $s_0 I_4 + s_1(I_2 \otimes C) = U \operatorname{diag}(\alpha_r s_0 + \beta_r s_1) V^T$ cu $R$ termeni, la o rădăcină $\lambda \in \mathbb{F}_{16} \setminus \mathbb{F}_4$ matricea diagonală $P(\lambda)$ este inversabilă, iar inegalitatea Sylvester dă $2 = \operatorname{rank}(I_2 \otimes C - \lambda I_4) \ge 4 + 4 - R \implies R \ge 6$. În descompunerea de 14 locuri $\mathbb{F}_4$ a lui `tensor_gf4096_42` (`5` locuri $\mathbb{F}_4$ + `3` locuri $\mathbb{F}_{16}$), $(sd, sq)$ costă exact `84` CCX fără economie polarizată (spre deosebire de `gf4_group_lift`, care obține `5` CCX/loc doar pentru că dispune deja de produsul $dq$ pentru anularea diafoniei).
3. **Limită de mediere pe $\mathbb{F}_8$:** pentru $I_2 \otimes \mathbb{F}_8$ peste $\mathbb{F}_2$, fiecare formă liniară nenulă se anulează pe `3` din cele `7` elemente ale lui $\mathbb{F}_8^\times$, deci $7R - 3R \ge 7 \cdot 6 \implies R \ge 11$, forțând $\ge 7 \times 11 = 77$ CCX/pereche în factorizarea $\mathbb{F}_{2^{12}}/\mathbb{F}_8$ (economie cel mult `7` CCX/punct comun). $\square$

### Teorema 4 (Lemă pozitivă: inele de jeturi pe subcorpuri pentru produse scurte și $R_E$, cu `0` ancile)
Fie $p(T) = T^2 + T + \delta \in \mathbb{F}_{64}[T]$ (din `quad_basis(12)`) și $q(T) \in \mathbb{F}_{16}[T]$ ireductibil de grad 3. Deoarece $p'(\theta) = 1 \neq 0$ (respectiv $q'(\gamma) \neq 0$), $g = \theta + z$ induce izomorfisme monogene:
$$\mathbb{F}_{2^{12}}[z]/(z^d) \cong \mathbb{F}_{64}[T]/(p(T)^d), \qquad \mathbb{F}_{2^{12}}[z]/(z^d) \cong \mathbb{F}_{16}[T]/(q(T)^d).$$
Produsul scurt $A B \bmod z^d$ (sau blocul triunghiular $R_E$) realizat prin schimbare de bază `CX` in-place + `hold`/`fan` fără ancile costă:
- $d = 2$ ($\mathbb{F}_{16}$, 11 puncte): **`99` T** față de `126` T (`-27` T, `-21.43%`);
- $d = 3$ ($\mathbb{P}^1(\mathbb{F}_{16})$, 17 puncte): **`153` T** față de `210` T (`-57` T, `-27.14%`);
- $4 \le d \le 16$ ($\mathbb{P}^1(\mathbb{F}_{64})$, $4d-1$ puncte): **`60d - 15` T** față de `84d - 42` T (economie `24d - 27` T, până la `-27.42%` la $d = 16$: `945` vs. `1,302` T);
- $d = 17$ (`65` puncte $\mathbb{P}^1(\mathbb{F}_{64})$ + `1` loc pătratic): **`1,020` T** față de `1,386` T (`-366` T, `-26.41%`);
- $d = 18$ (`65` puncte $\mathbb{P}^1(\mathbb{F}_{64})$ + `3` locuri pătratice): **`1,110` T** față de `1,470` T (`-360` T, `-24.49%`).

Criteriul exact de câștig pentru $A B \bmod z^N$ ($\deg A < a, \deg B < b$) este $60N - 15 < 42(a + b - 1) \iff a + b > \frac{10}{7}N + \frac{9}{14}$. Pentru produse de mijloc dreptunghiulare ($N = m + w - 1$, $a = m$, $b = w$), $a + b = N + 1 < \frac{10}{7}N$, deci jeturile **nu** accelerează produsele de mijloc `E` sau panelurile `C`. $\square$

### Teorema 5 (Obstrucția de lățime și accesibilitate a intrărilor la `Q = 889..960`)
1. **Imposibilitatea `hold`-only:** recurența $H(n) = \min_{1 \le m < n}\max(H(m), m + H(n-m))$ dă prin inducție $H(n) = n - 1$, deci $H(35) = 34$ cuvinte libere peste cei `43` qubiți ai frunzei ([leaf.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/leaf.py)), adică **`Q >= 840 + 43 + 34 × 12 = 1,291`**.
2. **Deficitul de lățime la tăieturi echilibrate ($m \in \{15, 17, 18\}$, $L \in \{40, 36, 34\}$):** la `Q = 889..960`, există doar `b = 4..10` cuvinte libere (`49..120` qubiți). Stocarea lui $Q_1$ cere `Q >= 1,020..1,056`, a lui $(Q_1, S_{\text{pref}})$ cere `Q >= 1,200..1,272`, a întregului $C_{2..L-1}$ cere `Q >= 1,224..1,296`, a lui $E$ disjunct de $S_{\text{hi}}$ cere `Q >= 1,248..1,320`, iar stocarea simultană a lui $(Q_1, S_{\text{pref}}, C_{2..L-1})$ cere `Q = 1,656`.
3. **Costul explicit al cofactorului (`refresh(m) = m^2 + m - 4` pentru $m \ge 2$):** ignorând chiar inversiunile și normalizările euclidiene, un singur `refresh(m)` din `price.py` costă `236` produse (`19,824` T dus-întors) la $m = 15$, `302` (`25,368` T) la $m = 17$ și `338` (`28,392` T) la $m = 18$. Suprascrierea involutivă $N_1 \leftrightarrow Q_1$ ($N_1 Q_1 \equiv z^{2m-2} \bmod D_1$) dublează acest cost (`2 × refresh(m)`), fără a rezolva accesul simultan la $(N_1, D_1, P_1, Q_1)$ în `merge`.

### Suprapunerea registrelor și interfețele exacte pe faze (bază live `840 Q`, liberi `b = 4..10` cuvinte)

| Fază a tăieturii Padé $(m, r)$ | Registre live în cei `840 Q` (`70` cuvinte) | Intrări necesare absente / suprapuse | Lățime minimă fără suprascriere |
|---|---|---|---|
| **1. Recursie stânga** | $S_{0..2m-1} \mapsto (N_1, D_1)$ (`2m` cuv.) + $S_{\text{hi}}$ (`L` cuv.) | Distruge $S_0 \dots S_{2m-1}$ în loc | `840` (in-place) |
| **2. Prefix & `E`** | $(N_1, D_1)$ + $S_{\text{hi}} \mapsto E$ | $S_m \dots S_{2m-1}$ absent (`m` cuv.); $E$ suprascrie $S_{\text{hi}}$ (`L` cuv.) | `1,020..1,056` (prefix) / `1,248..1,320` (`E` disjunct) |
| **3. Cofactor `Q_1`** | $(N_1, D_1)$ + payload drept | $Q_1$ (`m` cuv.) nu încape în `b <= 10` pt. $m > 10$; $N_1 \leftrightarrow Q_1$ distruge $N_1$ | `1,020..1,056` (`Q_1` disjunct) |
| **4. `C` panelat & $Y = C^{-1} E$** | $(N_1, D_1)$ + $E \mapsto Y$ + buffer `b` cuv. | `C` din `S` cere $S_{\text{hi}}$ neatins; `tri(L)` cere `E` deja scris; eliminantul $D_1 C = 1 + z^2 Q_1 E$ cere fereastră `m > b` | `1,224..1,296` (`C_{2..L-1}` întreg) |
| **5. Unire (`merge`)** | $(N_1, D_1, N_2, D_2) \mapsto (N, D)$ | Necesită simultan $N_1, D_1, P_1, Q_1$ | Reconstrucție $(P_1, Q_1)$ |

---

## 4. Verificare exactă pe porți (`ExactGateSim`, `VERIFIED`)

Toate kernelurile izolate au fost simulate pe planuri de biți (`X, CX, CCX, HMR, CZ_IF, Z_IF`, fără oracole), cu `base_live = 840`, ancile curate, ambele sensuri, sondă externă de fază și **verificare separată a tuturor celor `14,815,764` căi HMR** (`0` erori de valoare, `0` erori de fază, `0` erori HMR):

| Kernel verificat (`ExactGateSim`) | Cazuri verificate | Mod | `fwd T` | `ret T` | vs. Vandermonde $\mathbb{F}_{2^{12}}$ | `peak_Q` (`aux`) | HMR / inst. (căi verificate) |
|---|---:|---|---:|---:|---|---:|---:|
| **`jet_d2_gf16`** (jet $\mathbb{F}_{16}$, $d=2$) | `102,414 + 631` | Unitar / HMR | `99` / `99` | `99` / `0` | `126` (**`-27 T`, `-21.43%`**) | `840 (0)` / `864 (24)` | `0` / `24` (`2,473,080`) |
| **`jet_d3_gf16`** (jet $\mathbb{P}^1(\mathbb{F}_{16})$, $d=3$) | `102,414 + 631` | Unitar / HMR | `153` / `153` | `153` / `0` | `210` (**`-57 T`, `-27.14%`**) | `840 (0)` / `876 (36)` | `0` / `36` (`3,709,620`) |
| **`jet_d4_gf64`** (jet $\mathbb{P}^1(\mathbb{F}_{64})$, $d=4$) | `102,414 + 631` | Unitar / HMR | `225` / `225` | `225` / `0` | `294` (**`-69 T`, `-23.47%`**) | `840 (0)` / `888 (48)` | `0` / `48` (`4,946,160`) |
| **`lifting_RE_wrap_m17`** ($R_E$, $m=17$) | `38` (`cut_17`) | Unitar | `1,020` | `1,020` | `1,386` (**`-366 T`, `-26.41%`**) | `840 (0)` | `0` (`65 lin + 1 quad`) |
| **`lifting_RE_wrap_m18`** ($R_E$, $m=18$) | `102,376` (`cut_18`) | Unitar | `1,110` | `1,110` | `1,470` (**`-360 T`, `-24.49%`**) | `840 (0)` | `0` (`65 lin + 3 quad`) |
| **`isolated_joint_EC_panel_m17_w4`** ($E_{0..3}, C_{2..4}$) | `38` (`cut_17`) | $E$ unit. + $C$ HMR | `1,638` | `840` | `39 × 42` (exact Thm 1) | `876 (36)` | `36` (`1,368`) |
| **`isolated_joint_EC_panel_m18_w4`** ($E_{0..3}, C_{2..4}$) | `102,376` (`cut_18`) | $E$ unit. + $C$ HMR | `1,722` | `882` | `41 × 42` (exact Thm 1) | `876 (36)` | `36` (`3,685,536`) |

---

## 5. Analiză de senzitivitate DP pe toate cele `72` lățimi `Q = 889..960` (`VERIFIED` + `PROJECTED`)

Toate modelele folosesc constanta exactă $R_0 = 1.1912604648115832$, `S3 + Chien = 132,891.804150 T` și tariful frunzei `leaf.json` (`extra = 6,160 T`). `M0` reproduce identic `../receipts/screen.csv` pe toate cele `72` lățimi.

| Model DP (`Q = 889..960`) | Ce taxează / ce presupune gratuit | Optim `Q` | `top_m` (`dec.`) | `front_T` | Scor `DN` (`B`) | Exces față de `300 B` (`T`) | Statut fizic |
|---|---|---:|---|---:|---:|---:|---|
| **`M0`** (`price.py` baseline) | Tariful separat din `price.py` (`Q_1` & `S_pref` & `S_hi` gratuite la `refresh`) | `889` | `15` (`refresh`) | `189,280` | `303.3177` | `+3,523.9` | Optimist (ne-fizic) |
| **`M1`** (`M0` + $C_1 = D_1$) | Scurtează `C` la $L - 2$ (`-5,124 T` vs `M0`), păstrând cadourile `price.py` | `889` | `14` (`refresh`) | `184,156` | `298.4936` | `-1,600.1` | **Iluzoriu** (`m=14 > b=4`, `S` distrus) |
| **`M2`** (Thm 1 fără panelare) | Contrafactual: elimină total panelarea (`C = m + L - 3`), cadourile `M1` rămân | `889` | `14` (`refresh`) | `168,784` | `284.0212` | `-16,972.1` | Contrafactual ne-fizic (`Q >= 1,224` real) |
| **`M3`** (`M1` + plafon $\mathbb{F}_8$ `77 CCX`) | Contrafactual: `-7 CCX`/punct comun peste `M1` (`-2,520 T` vs `M1`) | `889` | `14` (`refresh`) | `181,636` | `296.1211` | `-4,120.1` | Contrafactual ne-fizic |
| **`M4`** (onest: $Q_1$ încape în `b`) | $Q_1$ ocupă $m$ cuvinte libere lângă $\ge 1$ slot pentru `C` ($m \le b - 1$ pt. $L > 2$) | `960` | `8` (`refresh_fit`) | `198,352` | **`363.6612`** | **`+57,986.3`** | **`> 300 B` pe tot `889..960`** (`468.45 B` la `889`) |
| **`M5`** (onest: dublu `refresh` + $R_E$ jet) | Taxează `2 × refresh(m)` ($N_1 \leftrightarrow Q_1$) + `tri(m) + jet(m)` pt. $R_E$ când $m > b$ | `889` | `10` (`refresh`) | `224,158` | **`336.1546`** | **`+38,401.9`** | **`> 300 B` pe tot `889..960`** (încă omite blocajul `S_hi`) |

Eșantion din tabelul pe lățimi (`DN` în `B`):
- `Q = 889` (`b = 4`): `M0 = 303.32`, `M1 = 298.49`, `M2 = 284.02`, `M3 = 296.12`, **`M4 = 468.45`**, **`M5 = 336.15`**.
- `Q = 900` (`b = 5`): `M0 = 306.98`, `M1 = 302.68`, `M2 = 291.09`, `M3 = 300.28`, **`M4 = 428.48`**, **`M5 = 340.65`**.
- `Q = 924` (`b = 7`): `M0 = 314.69`, `M1 = 310.24`, `M2 = 302.04`, `M3 = 307.82`, **`M4 = 382.69`**, **`M5 = 344.11`**.
- `Q = 948` (`b = 9`): `M0 = 324.32`, `M1 = 319.19`, `M2 = 312.54`, `M3 = 316.66`, **`M4 = 365.69`**, **`M5 = 347.25`**.
- `Q = 960` (`b = 10`): `M0 = 328.80`, `M1 = 324.19`, `M2 = 317.27`, `M3 = 321.59`, **`M4 = 363.66`**, **`M5 = 350.29`**.

---

## 6. Limitări exacte și artefacte livrate

- **Limitări explicite:** (1) Kernelurile verificate la nivel de porți (`jet_d2/3/4`, `lifting_RE_wrap_m17/18`, `isolated_joint_EC_panel_m17/18`) presupun registre disjuncte de intrare/ieșire și **nu** constituie un circuit complet `S -> (D, N)`; (2) `M1`, `M2`, `M3` sunt contrafactuale de screening care nu taxează comutarea coerentă a tăieturii (`m = 18` vs `m = 17`), stocarea simultană a lui $(N_1, D_1, P_1, Q_1)$ în `merge`, supraviețuirea lui $S_{\text{hi}}$ față de `E` și `C`, ori sub-panelurile recursive din `tri(L)`; (3) nicio economie netă pe întreg circuitul nu este revendicată (`net_saving: null`, `build: false`).
- **Artefacte în `neon_dual`:** [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_dual/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_dual/receipt.json), [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_dual/handoff.json), [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_dual/REPORT.md).
