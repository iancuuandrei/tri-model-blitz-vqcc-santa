<!-- SPDX-License-Identifier: Apache-2.0 -->
# Evaluarea Horiguchi–Koetter / Wu prin polinomul auxiliar BM · `neon_weights`

**Verdict (falsificare decisivă a eliminării conversiei S3, plus două identități algebrice exacte noi; `build = false`, `net_saving = null`).** Formula Horiguchi–Koetter / Wu **nu elimină** derivata Forney $\Lambda'$ (contrar citării eronate din `track6`), **nu poate** elimina etapa de conversie S3 din `#76` și **nu admite** proiecție liniară sau Laurent directă în masca clasică pentru greutăți $w \ge 3$ (100% din lotul real ponderat). În paralel demonstrăm și verificăm pe toate cele `103.078` probe reale două identități exacte noi: **(i) identitatea confluentă `#76`** cu polinom companion $B_{76}$ care anulează complet factorul necunoscut de padding $F(X)$ și **(ii) colapsul pătratic în caracteristica 2** $B\Lambda' + B_o(z^2)\Lambda = H^2$, care scade gradul fazei locale de la `34` la `23`, dar rămâne blocat de reciprocă (`>= 21` T/punct limită de grad, `49` T/punct explicit verificat pe porți).

**CERTIFIED (exclusiv arhiva `#76`).** `306,231705418 B`, $Q = 889$, `325.266,923695` T taxate/shot (`325.796` T statice), `0` erori observate; blocul înlocuibil `S3 + Chien + S3_ret` consumă `132.891,804150` T taxate (`43.965,040407` T în Chien). Pragurile **PROJECTED** la $Q = 889$ sunt `< 126.272,739` T pentru `300 B` și `< 115.651,144` T pentru `290 B`.

---

## 1. Derivarea exactă a formulei Horiguchi–Koetter / Wu și erorile de convenție (`VERIFIED`)

Pe codul RS `[4095, 4025, 71]` peste $\mathbb{F} = \mathrm{GF}(2^{12})$ (modul `0x1053`), cele $2t = 70$ sindroame din `tape.npy` au prima rădăcină consecutivă $b = 1$: $S_j = \sum_{l=1}^w e_l X_l^{j+1}$ ($j = 0 \dots 69$), $S(z) = \sum_{j=0}^{69} S_j z^j$. Cu $\Lambda(z) = \prod_l(1 + X_l z)$ și $\Omega(z) \equiv \Lambda(z) S(z) \pmod{z^{70}}$, formula Forney în caracteristica 2 la $b = 1$ este $e_l = \Omega(X_l^{-1}) / \Lambda'(X_l^{-1})$.

În Berlekamp–Massey fără inversare (iBM), cu starea inițială $\big(\begin{smallmatrix}\Lambda^{(0)} & \Omega^{(0)} \\ \Theta^{(0)} & \Psi^{(0)}\end{smallmatrix}\big) = \big(\begin{smallmatrix}1 & 0 \\ z & 1\end{smallmatrix}\big)$, $L^{(0)} = 0$, $\gamma^{(0)} = 1$, pasul $r = 0 \dots 69$ înmulțește la stânga cu $\big(\begin{smallmatrix}\gamma^{(r)} & \Delta^{(r)} \\ 0 & z\end{smallmatrix}\big)$ pe Ramura 1 ($\Delta^{(r)} = 0$ sau $2L^{(r)} > r$) ori $\big(\begin{smallmatrix}\gamma^{(r)} & \Delta^{(r)} \\ z & 0\end{smallmatrix}\big)$ pe Ramura 2 ($\Delta^{(r)} \ne 0$ și $2L^{(r)} \le r$, actualizând $L^{(r+1)} = r + 1 - L^{(r)}$, $\gamma^{(r+1)} = \Delta^{(r)}$). Prin inducție, în orice caracteristică, $\Lambda^{(r)}\Psi^{(r)} - \Omega^{(r)}\Theta^{(r)} = -\gamma^{(r)}\Lambda_0^{(r)} z^r$. Pentru $r \ge 1$, $\Theta^{(r)} = z B^{(r)}$ și $\Psi^{(r)} = z \Gamma^{(r)}$, rezultând la $r = 2t = 70$ (în caracteristica 2):

$$\Lambda^{(70)}(z)\,\Gamma^{(70)}(z) + \Omega^{(70)}(z)\,B^{(70)}(z) = \gamma^{(70)}\,\Lambda_0^{(70)}\,z^{69}.$$

Evaluând în $z = X_l^{-1}$ (unde $\Lambda^{(70)}(X_l^{-1}) = 0$) rezultă **identitatea Horiguchi–Koetter exactă**:

$$\Omega^{(70)}(X_l^{-1})\,B^{(70)}(X_l^{-1}) = \gamma^{(70)}\,\Lambda_0^{(70)}\,X_l^{-69} \;\implies\; e_l = \frac{\gamma^{(70)}\,\Lambda_0^{(70)}\,X_l^{-69}}{B^{(70)}(X_l^{-1})\,\big(\Lambda^{(70)}\big)'(X_l^{-1})}.$$

- **Falsificarea citării fără derivată (`track6`).** Expresia $\gamma^{(70)}\Lambda_0^{(70)} X_l^{-69} / B^{(70)}(X_l^{-1})$ este egală cu $\Omega^{(70)}(X_l^{-1})$ (iar împărțită la $\Lambda_0^{(70)}$ cu $\Omega_{\text{std}}(X_l^{-1}) = \Lambda'_{\text{std}}(X_l^{-1}) e_l$), **nu** cu $e_l$. Contraexemplu minimal $w = 2$, $X = (1, 2)$, $e = (1, 1)$: formula fără derivată normalizată dă `[3, 3] != [1, 1]`; la $w = 3$, $X = (1, 2, 4)$, $e = (1, 1, 1)$, derivata normalizată ia trei valori distincte `[15, 5, 2094]`, excluzând orice factor scalar global. Pe lotul real ponderat eșuează **`102.400 / 102.400`** probe (atât nenormalizat: `3.178.178 / 3.178.965` rădăcini, cât și normalizat: `3.178.162 / 3.178.965`), plus `14 / 14` istorice și `661 / 662` dirijate nenule (trece doar o probă dirijată $w = 1$ cu $X_1 = 1$, unde $\Lambda' = 1$). Evaluarea literală în $X_l$ (în loc de $X_l^{-1}$) eșuează pe `102.400 / 102.400`.
- **Depășirea gradului la $w < 35$ și înghețarea Wu.** Fie $r^* \le 2w - 1$ ultimul pas de creștere a lungimii. Atunci $B^{(70)}(z) = z^{69 - r^*}\Lambda^{(r^*)}(z)$, cu $\deg B^{(70)} = 70 - w - d_{\text{drop}}$ ($d_{\text{drop}} = L^{(r^*)} - \deg\Lambda^{(r^*)}$). Pe lotul ponderat, $\deg B^{(70)} \in [34, 51]$ depășește `35` pe **`99.581 / 102.400`** probe (`97,247%`; `19` probe reale au cădere de grad $d_{\text{drop}} = 1$, inclusiv o probă $w = 34$ cu $\deg B^{(70)} = 35$ și una $w = 35$ cu $\deg = 34$). Trunchierea la grad `35` (stil `RiBM`) eșuează pe `99.581 / 102.400` ponderate, `14 / 14` istorice, `616 / 662` dirijate nenule și devine **identic nulă** la $w = 17$ ($B^{(70)} \bmod z^{36} \equiv 0$).
- **Înghețarea exactă Wu ($r \ge t + L^{(r)}$) și inversarea în variabila $X = z^{-1}$.** Pentru orice $w \le t$, $r \ge t + L^{(r)}$ forțează $\Delta^{(r)} = 0$ (altfel $L^{(r+1)} \ge t + 1$). Înghețând deplasarea lui $B$ la $B_{\text{Wu}} := B^{(t+w)}$ obținem $\deg B_{\text{Wu}} \le 35$ întotdeauna, $B^{(70)} = z^{t-w} B_{\text{Wu}}$ și $e_l = \gamma^{(70)}\Lambda_0^{(70)} X_l^{1-t-w} / \big(B_{\text{Wu}}(X_l^{-1})(\Lambda^{(70)})'(X_l^{-1})\big)$. Trecând în variabila `#76` $X = z^{-1}$ prin $\widetilde{A}(X) = X^w \Lambda^{(70)}(X^{-1})$ și $\widetilde{B}_{\text{Wu}}(X) = X^{35} B_{\text{Wu}}(X^{-1})$, **atât $t$ cât și $w$ se simplifică**:

$$e_l = \frac{\gamma^{(70)}\,\Lambda_0^{(70)}}{X_l\,\widetilde{B}_{\text{Wu}}(X_l)\,\widetilde{A}'(X_l)}.$$

Toate cele cinci formule exacte (Forney, HK complet, Wu înghețat, Wu inversat în $X$, colaps pătratic char-2) au fost verificate cu **`0` erori** pe toate cele **`102.400`** probe ponderate (`3.178.965` rădăcini, `3.177.503` egalități $2L = r$, `19` căderi de grad), **`14`** istorice (`440` rădăcini), **`664`** dirijate (`15.523` rădăcini, incluzând `2` probe de greutate zero și cele `74` respinse de `#76` S1) și martorii sintetici ($w = 0, 2, 3, 17$ și cădere strictă de grad).

---

## 2. Portul fizic `(D, N)` din `#76` și identitatea confluentă nouă $B_{76}$ (`VERIFIED`)

Am rulat `run_76_batch` (orientarea **originală**, sursă fixată `SHA-256 1da17fea...`) pe toate cele `103.078` probe: acceptate `102.400 / 102.400` ponderate, `14 / 14` istorice, `590 / 664` dirijate (`74` respinse în S1), cu egalitate bit-cu-bit față de reconstrucția noastră cu polinom companion.

- **Eșecul substituției naive BM în portul `(D, N)`.** În `#76`, $D(X) = F(X)\widetilde{A}(X)$ ($\deg D = 35$) poartă factorul de padding dependent de probă $F(X)$ ($\deg F = 35 - w$), deci $D'(X_l) = F(X_l)\widetilde{A}'(X_l)$. Introducerea directă a lui $\widetilde{B}_{\text{Wu}}$ lângă $D'(X_l)$ (chiar după normalizarea coeficientului dominant) eșuează pe toate **`99.582 / 102.400`** probele cu $w < 35$ (`97,248%`).
- **Identitate nouă: polinomul companion confluent $B_{76}(X)$.** Propagând prin exact aceeași recurență S2 de 33 de pași a lui `#76` perechea terminală companion $(D_{33}^*, N_{33}^*) = (P_{33}, 1)$ când $\neg C_{\text{fl}}$ și $(1, 0)$ când $C_{\text{fl}}$, obținem $(B_{76}, N_{\text{aux}})$ cu $\deg B_{76} \le 34$, satisfăcând identitatea Bézout confluentă (verificată pe toate cele **`103.004`** probe acceptate, incluzând toate cele 4 ramuri terminale accesibile: `47.947` `(C0,s1,h1)`, `51.635` `(C1,s0,h0)`, `2.817` `(C0,s0,h0)` și unicul caz rar `1` `(C0,s1,h0)`):

$$D(X)\,N_{\text{aux}}(X) + N(X)\,B_{76}(X) = \Delta_{\text{term}}(X)\,\frac{U(X)}{X^2} \;\implies\; e_x = \frac{\Delta_{\text{term}}(x)}{x^3\,B_{76}(x)\,D'(x)},$$

unde $\Delta_{\text{term}}(X) \in \{X^2,\; 1,\; 1 + X + 2048 X^2,\; X\}$ nu se anulează niciodată pe $\mathbb{F}^\times$, iar **factorul de padding $F(X)$ se simplifică exact** (`0` erori pe `3.194.184` rădăcini reale).
- **De ce nici $B_{\text{Wu}}$, nici $B_{76}$ nu elimină conversia S3.** Conversia S3 din `#76` inversează $D'(X) = A_0(X^2)$ modulo $D(X) = B_e(X^2) + X A_0(X^2)$, exploatând faptul că $D'$ este **pătrat pur** pentru a reduce inversarea la grad **17** (`8` nivele Hermite). Atât $B_{\text{Wu}}$ cât și $B_{76}$ au coeficienți impari nenuli pe **`102.400 / 102.400`** probe ponderate (`0` cazuri pătrat pur): inversarea $B \Lambda' \bmod \Lambda$ sau $B_{76} D' \bmod D$ distruge reducerea la jumătate de grad (redevine grad `35`), iar la portul fizic `(D, N)` produs deja de S2, obținerea lui $B_{76}$ cere fie dublarea sintezei S2, fie inversarea lui $N \bmod D$ de grad `35`.

---

## 3. Polinoame auxiliare transformate/rescalate și proiecția directă în masca clasică (`VERIFIED`)

1. **Identitate nouă — colapsul pătratic în caracteristica 2.** Scriind $B(x) = B_e(x^2) + x B_o(x^2)$ și $D(x) = D_e(x^2) + x D_o(x^2)$, avem **identic în $\mathbb{F}[x]$**:
   $$B(x)\,D'(x) + B_o(x^2)\,D(x) = H(x)^2, \qquad H(x) = \sqrt{B_e}(x)\sqrt{D_o}(x) + \sqrt{B_o}(x)\sqrt{D_e}(x),$$
   verificată polinomial și pe toate cele `3.194.928` rădăcini BM și `3.194.184` rădăcini `#76` (`0` erori). În Chien, derivata dispare din numitor, iar $\mathrm{Tr}(\mu_x e_x) = \mathrm{Tr}(\sqrt{\tilde{\mu}_x} / H(x))$ scade gradul boolean local de la **`34`** ($[d=0]\,\mathrm{Tr}(c/(b d'))$) la **`23`** ($[d=0]\,\mathrm{Tr}(\sqrt{c}/h)$).
2. **Clasificarea exactă a rescalărilor scalare $\rho(\mathbf{e}) B_{\text{mod}}$.**
   - **$w \in \{1, 2\}$ (excepție pozitivă):** pentru $w = 2$, rescalarea $\rho = e_1 e_2$ (realizată natural de $B^{(3)}(z) = S_0 + S_1 z$) transformă $(e_1^{-1}, e_2^{-1}) \mapsto (e_2, e_1)$ liniar (verificat pe `4.094` valori $e_1$ cu $S_0 \ne 0$, `0` erori).
   - **$w \ge 3$ (imposibilitate completă, acoperă 100% din lotul ponderat $w \in [19, 35]$):** nu există nicio rescalare scalară $\rho: (\mathbb{F}^\times)^w \to \mathbb{F}^\times$ independentă de mască astfel încât $e_1, \dots, e_w$ să fie funcții $\mathbb{F}_2$-liniare de $\rho(\mathbf{e}) B_{\text{mod}}$. *Demonstrație:* bijectivitatea impune $\rho(\mathbf{e}) c_i e_i^{-1} = L_i(\mathbf{e})$ (polinoame liniarizate de grad individual $\le 2048$), deci $c_j e_i L_i(\mathbf{e}) = c_i e_j L_j(\mathbf{e})$ pe $(\mathbb{F}^\times)^w$ (grad individual $\le 2049 < 4095 \implies$ egalitate formală de monoame); singurul monom comun este $e_i e_j$, deci pentru $w \ge 3$ alegerea a doi indici distincți $j_1, j_2 \ne i$ forțează $L_i \equiv 0$, contradicție. Falsificator numeric la $w = 3$ confirmat prin rang $\mathbb{F}_2$ (`37 -> 38`).
3. **Certificate exhaustive pe $\mathrm{GF}(2^{12})$: grad `11`, Kloosterman și limite de grad.**
   - $\deg_{\mathbb{F}_2}\mathrm{Tr}_{12}(c / h) = 11$ pentru **toți `4.095`** $c \ne 0$ (rang `12/12` pe monoamele de grad 11).
   - Suma Kloosterman $K(a) = \sum_{e \in \mathbb{F}^\times} (-1)^{\mathrm{Tr}(e + a e^{-1})}$ calculată exhaustiv pe toți `4.095` $a \ne 0$: $K(a) \in [-125, +127]$ ($\max|K| = 127 \le 128$ atins la $a = 678$). Orice proiecție $\mathbb{F}_2$-liniară în $e_l^{-1}$ greșește pe cel puțin **`1.984 / 4.095 = 48,449%`** dintre amplitudini.
   - Transformata Möbius exhaustivă pe $\mathbb{F}_4, \mathbb{F}_8, \mathbb{F}_{16}$ confirmă gradele exacte $2b - 1$ (colapsat) și $3b - 2$ (HK brut), dând la $b = 12$ limitele necondiționate $M \ge \deg(F) - 2$ (Clifford + HMR `0` T): **`32` T/punct** (HK brut, grad `34`) și **`21` T/punct** (colapsat $H$, grad `23`).
4. **Falsificatorul proiecției globale Laurent / reziduuri.** Din identitățile Bézout rezultă descompunerile exacte în fracții parțiale (verificate pe `4.193.280` termeni Laurent BM și `4.193.280` termeni `#76` pe `1.024` probe reale):
   $$\frac{\gamma^{(70)}\Lambda_0^{(70)} z^{69}}{B^{(70)}\Lambda^{(70)}} = \frac{\Omega^{(70)}}{\Lambda^{(70)}} + \frac{\Omega^{(r^*)}}{\Lambda^{(r^*)}}, \qquad \frac{\Delta_{\text{term}} U / X^2}{B_{76} D} = \frac{N}{D} + \frac{N_{\text{aux}}}{B_{76}}.$$
   Termenii polari paraziți ($\Omega^{(r^*)}/\Lambda^{(r^*)}$, $N_{\text{aux}}/B_{76}$) poluează proiecția Laurent pe **`1.024 / 1.024`** valori de corp și **`501–516 / 1.024`** biți de fază, **chiar după anularea exactă a primelor 70 de momente** ($c_0 = \dots = c_{69} = 0$). În plus, pe toate cele `102.400` probe ponderate, **`0 / 102.400`** dintre $\Lambda^{(r^*)}$ și **`0 / 102.400`** dintre $B_{76}$ divid $X^{4096} + X$: nu există cât polinomial / contracție Cartier fără separarea fracțiilor parțiale (care reface inversarea de grad `35`).

---

## 4. Verificare pe porți a celulei colapsate și bilanț comparativ (`VERIFIED` / `PROJECTED`)

Am verificat la nivel de porți (simulator binar exact cu toate semnele formale HMR) celula colapsată $[d = 0]\cdot\mathrm{Tr}_{12}(c / h) = [d = 0]\cdot\mathrm{Tr}_6(L_c(a,b)/N(h))$: `phase17_component.TABLE` verificat exhaustiv pe `4.096` perechi (`17` T, `9` auxiliari, `0` erori), iar celula completă verificată pe `2.048` benzi (`16` măști $\times$ `128` intrări incluzând $d = 0$, $h = 0$), **`49` T/punct** (`11` test zero + `15` normă $\mathrm{GF}(64)$ + `6` `CCX` + `17` `phase17`), **`32` auxiliari** (ștergere HMR `0` T pe `96.256` perechi semn-bandă, `0` erori, `4/4` controale negative prinse).

| Regim evaluat pe `4.025,017` puncte active | Grad | T/punct | Cost total (T) | Diferență vs `#76` S3+Chien+S3\_ret (`132.891,80` T) | Statut |
|---|---:|---:|---:|---:|---|
| `#76` bloc real `S3 + Chien + S3_ret` ($Q = 889$) | `13` (Chien) | `10,92` (Chien) | `132.891,80` | referință (`306,232 B`) | **CERTIFIED** (total `#76`) / **VERIFIED** (defalcare) |
| HK brut $[d=0]\,\mathrm{Tr}(c/(b d'))$ — limită de grad | `34` | `>= 32` | `>= 128.800,55` | peste pragul `300 B` (`126.272,74`) fără overhead | **PROJECTED** |
| Colaps char-2 $H$ — limită necondiționată de grad | `23` | `>= 21` | `>= 84.525,36` | prag teoretic, exclude inversarea pe 12 biți și pregătirea $H$ | **PROJECTED** |
| Colaps char-2 $H$ — celulă verificată `norm6+phase17` | `23` | `49` | `197.225,84` | **`+64.334,03` T** și **`897 Q`** (`+8 Q` peste `889 Q`) | **VERIFIED** (celulă) / **PROJECTED** (bloc) |

---

## 5. Reproducere și proveniență

Din `binary_divsteps_01/neon_weights`, cu prefixul CPU din `../BRIEF.md`, rulați `python -I -B ..\guard.py check.py` (sau `--quick`). Scrie determinist `receipt.json` și `handoff.json` fără timpi; în rularea completă de referință toate cele `103.078` probe reale au trecut cu `0` erori (vârf `101.113.856` octeți RSS `< 400 MB`). Surse locale Apache-2.0 fixate read-only: `free_width_arch_30/neon_bridge/check.py` (`1da17fea...`), `free_width_arch_06/tmp/tape.npy`, `source76/phase17_component.py` (Syed Asad Ali / echipa `#76`), și referința `CERTIFIED` din `dqi_astra76_grandfusion_q889/RESULTS.json`. Niciun build, niciun verificator oficial, niciun upload.
