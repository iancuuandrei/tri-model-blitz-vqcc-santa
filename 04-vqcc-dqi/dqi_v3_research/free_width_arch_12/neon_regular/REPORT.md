<!-- SPDX-License-Identifier: Apache-2.0 -->
# Geometrie fixă cu surplus inversat pentru pivoți nenuli divizibili cu $Q$

**VERIFIED pe porți (nucleu local) și pe cuvinte.** Nucleul reversibil cu geometrie fixă din [check.py](check.py) tratează **exact** orice polinom nenul $C$ divizibil cu $Q = X^2 + X + 2048$ la toate cele 15 ceasuri $m = 17, \dots, 3$ (multiplicități $1 \dots 8$), păstrează opririle autentice $C = 0$ cu un singur fanion, păstrează porturile benzii $\alpha$ și cele 17 prize centrale din [quadratic.py](../chair/quadratic.py), și oferă inversa completă cu toate semnele HMR verificate. Pe portul de 71 cuvinte (852 qubiți), nucleul măsurat în `ExactGateSim` costă **93.090 CCX** la dus, **91.746 CCX** la retur (**184.836 CCX** ambele sensuri) și vârf **939 Q** — o creștere incrementală exactă de **+39.004 CCX/sens (+78.008 CCX total)** și **+50 Q** față de [quadratic.py](../receipts/quadratic.json) (`54.086 + 52.742 = 106.828 CCX`, `889 Q`), care exclude evenimentul $Q \mid C, C \ne 0$.

## Obstrucția forfecării locale $C \leftarrow C + k B$

Am analizat întâi ideea de a forța o unitate modulo $Q$ prin forfecarea $C \leftarrow C + k B$ ($k \in \mathbb{F}^\times$) la un ceas $m \in \{17, \dots, 3\}$ unde $Q \mid C_m$, $C_m \ne 0$ și $Q \nmid B_m$ (garantat fiindcă $\gcd(B, C) \mid X^s$ este coprim cu $Q$).

1. **Sustragerile cu deplasare fixă strică matricea Bézout.** Încercarea de a păstra $\deg C \le m - 1$ prin $C' = C + k B - k B_m S_m$ (cu $\deg S_m = m$, monic) modifică $\operatorname{Bez}(B, C)$ cu $-k B_m \operatorname{Bez}(B, S_m)$. Această corecție se anulează dacă și numai dacă $S_m$ este multiplu de $B$, caz în care $C' = C$ rămâne divizibil cu $Q$. Verificat numeric pe locatorul real cu 7 rădăcini ($C = X^{14} Q$).
2. **Forfecarea cu grade egale este conjugată în $\mathrm{SL}_2$ cu schimbul de rol din [max_place](../../free_width_arch_11/max_place/REPORT.md).** Dacă păstrăm $\hat C = C + k B$ ($\deg \hat C = \deg B = m$), forma alternantă $x \tilde z + z \tilde x = (x + k z)\tilde z + z(\tilde x + k \tilde z)$ rămâne identică, dar deoarece $C \equiv 0 \pmod Q$, câtul modulo $Q$ este obligatoriu constanta $\hat \alpha_m = k^{-1}$, iar restul redus este $b'_m = (B + k^{-1}\hat C)/Q = k^{-1} C/Q$ ($\deg \le m - 3$). Perechea următoare $(\hat C, b'_m)$ are **exact același** dezechilibru de lungimi $(m + 1 + r_m,\; m - 2 - r_m)$ ca schimbul de rol $(B, C/Q)$. Dacă forțăm programarea fixă `flip = True` din `quadratic.py`, gradele se inversează la ceasul $m - 2$ și nu mai termină într-un scalar la $m = 1$ (verificat pe $m = 4$ cu $(X^4 + X^3, Q) \to (2, 1)$ și $(X^4, Q) \to (2, 0)$, pe $m = 17$ cu $(X^{17}, Q) \to (2, 1)$ și pe locatorul cu 7 rădăcini unde nefiltrarea lui $C = 0$ produce $(14, -1)$).
3. **Obstrucție necondiționată pentru factorizarea centrală nemodificată.**
   - Prin forma normală Smith peste inelul local $\mathbb{F}[X]_{(Q)}$, dacă $Q \mid C$ și $Q \nmid B$, nicio bandă $(\alpha_{17}, \dots, \alpha_2)$ a produsului nemodificat $T_{17} \cdots T_2$ ($T_m = \begin{psmallmatrix} 0 & 1 \\ Q & \alpha_m \end{psmallmatrix}$) nu poate face $(B, C) T_{17} \cdots T_2$ divizibil cu $Q^{16}$.
   - Mai general, pentru **orice** matrice polinomială $\widetilde T_m \in \mathbb{F}[X]^{2 \times 2}$ cu $\det \widetilde T_m = \lambda Q$ ($\lambda \in \mathbb{F}^\times$) la un ceas $m \ge 3$ cu $Q \mid c_m$ și $Q \nmid b_m$, divizibilitatea $(b_m, c_m)\widetilde T_m \equiv 0 \pmod Q$ impune $Q \mid t_{11}, t_{12}$. Scriind $t_{11} = Q p_{11}$, $t_{12} = Q p_{12}$ cu $(p_{11}, p_{12}) \ne (0, 0)$, pe subspațiul $x_m = 0$ (unde $\deg z_m \le m - 1$ este arbitrar) obținem $(x_{m-1}, z_{m-1}) = \lambda^{-1}(-p_{12}, p_{11}) z_m$, deci obligatoriu $\max(\deg x_{m-1}, \deg z_{m-1}) \ge m - 1$. Acesta depășește spațiul fix $(\le m - 3, \le m - 2)$ reconstruit de `central_layout()` nemodificat din `quadratic.py`.
   - În plus, dintre cele două variante conjugate în $\mathrm{SL}_2$ care urmăresc dezechilibrul $r_m$, schimbul de rol ($\alpha_m = 0$) este **strict mai ieftin** decât forfecarea ($\hat\alpha_m = k^{-1} \ne 0$), deoarece anulează actualizarea cozii numitorului și elimină cuplajul de forfecare din centru.

## Construcția exactă cu geometrie fixă (surplus inversat)

Păstrăm exact aceleași 71 cuvinte de date (852 qubiți), aceleași felii statice `(b_slot, c_slot, f_slot)`, aceleași 32 cuvinte de bandă `tape[2..17]` (cu $\alpha_m = 0$ când `bad[m] = 1`) și aceleași 17 poziții de priză `taps` în centru. La fiecare ceas $m$, dezechilibrul $r_m \in \{0, \dots, R_m\}$ cu $R_m = \min(17 - m, m - 1) \le 8$ evoluează prin $r_{m-1} = r_m + 1$ dacă `bad[m] = 1`, respectiv $r_{m-1} = r_m - 1$ dacă `noflip[m] = (r_m > 0) & (~bad[m])`, și revine întotdeauna la $r_1 = 0$.

- **Împachetarea fără cuvinte suplimentare.** `b_m` are lungime $m + 1 + r_m$, iar `c_m` are lungime $m - r_m$ (suma $2m + 1$ rămâne constantă). Stocăm `b_m[0..m]` în `b_slot`, `c_m[0..m-r_m-1]` în prefixul lui `c_slot`, iar cele $r_m$ cuvinte de surplus `b_m[m+1..m+r_m]` **în ordine inversată** la capătul superior `c_slot[m-1], ..., c_slot[m-r_m]`.
- **Rutare independentă de valoarea lui $r_m$.** Un singur `cswap(bad[m], b_slot[:m], c_slot[:m])` înainte de pasul de cifră pune simultan pivotul `b_m[:2]` în `c_slot[:2]`, pune `(0, 0)` în `b_slot[:2] = tape[m]` și mută exact surplusul lui `b_m` în `c_slot_next` în ordine inversată; un singur `cswap(noflip[m], b_slot[2:m+1], c_slot[:m-1])` după actualizarea cozii realizează recuperarea $r_m \to r_m - 1$ fără nicio indexare dinamică după $r_m$. La ceasurile $m = 2 \dots 9$, cazul limită $\text{len}(c_m) = 1$ ($r_m = m - 1$) izolează `c_slot[1]` într-un cuvânt auxiliar curat `z12` pe durata apelului nemodificat `digit.service`.
- **Opriri autentice $C = 0$ cu un singur fanion (Teorema 4).** Deoarece $\gcd(Q, X^s) = 1$, dimensiunea nucleului rămâne $s$ la fiecare ceas. Dacă $c_m = 0$ la ceasul $m$, atunci $s = \dim \ker = m + r_m$; pe de altă parte, dacă $m < 17$ și $c_{m+1} \ne 0$, atunci $X^s \mid c_{m+1}$ impune $s \le \deg c_{m+1} \le m - r_{m+1}$. Rezultă $r_m + r_{m+1} \le 0$, adică $r_m = r_{m+1} = 0$ și $m = s$. Astfel orice oprire autentică are loc exclusiv la $r_m = 0$, iar testul reversibil din [marker.py](../chair/marker.py) rămâne valabil nemodificat pe întregul sufix $m \le s$. Detecția distinge reversibil `stop = remzero & (~u[0]) & [c_slot[2:] == 0]` de `bad[m] = remzero ^ stop` și dezcalculează curat atât `bad[m]` cât și `noflip[m]` la urcare.
- **Stare persistentă și secționare pară.** Păstrăm 39 de qubiți de control: `1 flag + 15 bad[17..3] + 15 noflip[16..2] + 8 u[0..7]` (codare unară a lui $r_m$, actualizată prin rotații Fredkin cu 224 CCX total pe sens). Cozile `common_ext` (inclusiv contribuția de surplus $P_{\text{hi}}$ pe $f$ când `bad[m] = 1`) și convoluțiile `masked_x_conv` din centru sunt secționate în calupuri de $\le 3$ cuvinte mascate aliniate la indici pari în baza $Q$; `join` și `trim` folosesc factorizări locale cu o singură mască pe index, iar `tap(p)` se scindează în blocul $2 \times 2$ necondiționat și cuplajul extradiagonal. Vârful fizic rămâne **939 Q** (`852 + 39 + 36 + 12`), redus cu 56 Q față de varianta nesecționată (995 Q).

## Resurse incrementale (Cuvinte vs. Porți)

### Nivel de cuvinte (`VERIFIED_WORDS`, `word_solve_ext` fără `SplitBatch`)

Unitățile sunt $M$ (înmulțire variabilă în $\mathrm{GF}(4096)$) și $I$ (inversare nenulă), excluzând hărțile publice liniare, testele pe biți și rutarea, în aceeași convenție cu [max_place](../../free_width_arch_11/max_place/REPORT.md).

| Variantă pe cuvinte | Dus | Retur | Total | $\Delta$ vs. `max_place` |
|---|---:|---:|---:|---:|
| `max_place` (geometrie variabilă, `SplitBatch`) | 1.140 M + 36 I | 1.092 M + 18 I | 2.232 M + 54 I | 0 |
| `word_solve_ext` (geometrie fixă, fără `SplitBatch`) | 1.310 M + 36 I | 1.262 M + 18 I | 2.572 M + 54 I | +340 M + 0 I |

Diferența de cuvinte provine exclusiv din coada de surplus $P_{\text{hi}}$ pe partea dreaptă (`+85 M` la coborâre și `+85 M` la urcare pe sens, zero produse noi în centrul pliat).

### Nivel de porți (`VERIFIED_GATES`, `ExactGateSim` pe 71 cuvinte)

Toate valorile de mai jos sunt măsurători exacte în `ExactGateSim` (număr de porți `CCX`, vârf fizic `Q`, număr de măsurări `HMR`, toate benzile de semne verificate, zero ancile murdare).

| Componentă (`CCX` / sens) | `quadratic.py` (regulat) | `neon_regular` (complet $m=17\dots 3$) | $\Delta$ incremental |
|---|---:|---:|---:|
| `endpoint` | 3.228 | 3.228 | 0 |
| `digits` (dus / retur) | 16.320 / 14.976 | 16.320 / 14.976 | 0 / 0 |
| `scalar` | 288 | 288 | 0 |
| `stop` / `stop_detect` | 1.574 | 7.126 | +5.552 |
| `routing` (`cswap` `bad`/`noflip`/`z12`) | 0 | 6.864 | +6.864 |
| `control_u` (`noflip` + unar `u`) | 0 | 224 | +224 |
| `tails` (cozi + surplus $P_{\text{hi}}$ + măști) | 25.368 | 39.304 | +13.936 |
| `fold` (centru pliat cu geometrie fixă) | 7.308 | 19.736 | +12.428 |
| **Total Dus (`forward_T`)** | **54.086** | **93.090** | **+39.004** |
| **Total Retur (`return_T`)** | **52.742** | **91.746** | **+39.004** |
| **Total ambele sensuri (`both_T`)** | **106.828** | **184.836** | **+78.008** |
| **Vârf fizic (`peak_Q`)** | **889 Q** | **939 Q** | **+50 Q** |
| **HMR (dus / retur)** | **6.570 / 6.186** | **18.840 / 18.456** | **+12.270 / +12.270** |

## Verificări

- **Lot excepțional independent dirijat (95 perechi $\times$ 35 vectori = 3.325 coloane):** include locatorul real cu 7 rădăcini ($C = X^{14} Q$, `bad` la $m=17$ + oprire la $s=14$), toate cele 64 de perechi $(X^{17}, X^s Q^k)$ pentru $k = 1 \dots 8$, câte o pereche independentă construită invers pentru **fiecare** ceas $m = 17, 16, \dots, 3$ (toate cele 15 ceasuri acoperite), 6 perechi cu ceas `bad` + oprire autentică $s \in \{1, 3, 4, 5, 7, 10\}$, 5 perechi cu multiple ceasuri `bad` disjuncte/grupate (ex. `[17, 13, 7, 3]`, `[17, 16, 15, 8, 7, 6]`), și 4 perechi regulate cu $Q \mid B$ ($\alpha_{17} = 0, \text{bad}_{17} = 0$). Verificat atât pe cuvinte (`word_solve_ext` + `max_place` + `apply_pair` + inversă) cât și complet pe porți în `ExactGateSim`: **124.009.200** perechi de semne HMR, zero erori de valori, zero erori de fază, zero ancile murdare.
- **Toate cele 103.078 intrări reale ale benchmark-ului** (14 istorice, 664 dirijate, 102.400 ponderate): amprente `D_K`, `canonical`, `input_sha` și `output_sha` identice bit cu bit cu [receipts/quadratic.json](../receipts/quadratic.json) și cu R09. Verificat pe porți în 4 felii de memorie pe toate cele 103.078 de rânduri: **3.844.397.088** perechi de semne HMR, zero erori, vârf RSS **141,6 MB** (sub limitele de 295 MB commit / 400 MB RSS). Costurile fizice pe lotul excepțional și pe cel real coincid identic, confirmând geometria complet independentă de date.

## PROJECTED

Nu există integrare cu pregătirea intrării din cele 70 de momente inițiale, cu ieșirea triunghiulară sau cu scanarea globală; niciun scor global nou nu este revendicat. `build = false`, `net_saving = null`, `new_score = null`, `full_T = null`, `full_Q = null`.

## Proveniența primitivelor și reproducere

Primitivele reutilizate read-only (Apache-2.0): baza $Q$, `rank_plan`, `Qsplit`, `tap`, `TOP` din [max_place/check.py](../../free_width_arch_11/max_place/check.py); `digit.service`, `quad.top`, `quad.common`, `quad.update`, `quad.linear` și `marker.param` din [../chair/quadratic.py](../chair/quadratic.py), [../chair/digit.py](../chair/digit.py) și [../chair/marker.py](../chair/marker.py); simulatorul `ExactGateSim` și `cswap`/`cadd`/`zero`/`mask`/`hold`/`ag.spread` din bibliotecile read-only R09–R11. Împachetarea cu surplus inversat, contorul unar reversibil, detecția combinată `stop`/`bad`, planurile de felii `qtail_slice_plan`, factorizările locale `inner_join`/`outer_trim`/`outer_tap`, `masked_x_conv` și verificările de obstrucție sunt implementări clean-room originale în [check.py](check.py).

Artefacte: [check.py](check.py) · [receipt.json](receipt.json) · [handoff.json](handoff.json). Reproducere din directorul `neon_regular`, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`.
