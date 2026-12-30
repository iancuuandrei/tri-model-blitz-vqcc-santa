<!-- SPDX-License-Identifier: Apache-2.0 -->
# Bază simplectică cu resturi alternate, feedback de deplasare și certificate structurale pentru $S J S^T = \operatorname{offdiag}(H, H)$

**VERIFIED, porți și cuvinte.** Pe benchmark-ul public fix Google VQCC DQI Reed–Solomon ($\mathbb{F}_{4096}$, grad 35), înlocuim baza canonică pe toți cei 17 pivoți din [carry17](../../free_width_arch_10/chair/carry17.py) cu o nouă **bază simplectică cu resturi alternate ($M_{\text{2step}}$)**, o **formă off-diagonală modificată $K_{\text{rem}}^T D^{-1} K_{\text{rem}}$**, **extindere de cât prin feedback de deplasare pe ceasurile impare** și **refacere polinomială amânată cu înlănțuire HMR**.

Rezultate verificate exact la nivel de porți în `ExactGateSim` ($\le 889$ Q, exact aceleași 852 fire active și amprente de porturi `dual35` ca `carry17`):

- **Cost verificat nucleu (`solve_symp`)**: **58.876 T dus + 61.044 T retur = 119.920 T dus-întors** la **889 Q vârf** (37 Q auxiliari, zero scurgeri).
- **Economie locală verificată față de `carry17` (132.382 T dus-întors)**: **−12.462 T** (`same_ports_as_carry17 = true`, nicio modificare de interfață).
- **Acoperire fizică (`ExactGateSim`)**: toate cele **102.468 rânduri eligibile de benchmark** (toate **102.400** ponderate, incluzând toate cele 356 salturi duble și toate opririle $s \in [0, 8]$, plus 14 istorice și 54 dirijate) și toate cele **20.292 coloane sintetice** din `all_patterns` (toate cele 6.764 tipare de salturi 1/2, toate cele 18 opriri $s = 0\dots 17$, 83.778 salturi duble). Total: **2.091.216.600 perechi semn HMR–intrare** (1.745.542.380 benchmark + 345.674.220 sintetic), cu **0 erori de valoare, 0 erori de fază, 0 auxiliari murdari**.
- **Acoperire pe cuvinte (salturi arbitrare)**: varianta generalizată `M_2step` trece pe toate cele **103.078 rânduri** ale benchmark-ului (inclusiv cele 664 dirijate cu salturi până la 15) cu retur complet și amprente SHA-256 identice cu [dual35.json](../../free_width_arch_09/receipts/dual35.json).
- **Certificate și contraexemple**: livrăm hărți concrete și demonstrații verificate în [check.py](check.py) pentru toate familiile cerute (unicitatea bazei diagonale $n=4$ + identitatea Jacobi $n=17$, rigiditate triunghiulară simplectică, Householder simplectic pe bloc în car. 2, descompunere Toeplitz/circulantă cu 25 de martori reali singulari, amestec local $\mathrm{SL}_2(\mathbb{F}[C_B])$ + Teorema Inversei Drepte Reversibile pentru Sylvester singular).

Nu revendicăm scor global nou, nici economie netă de circuit complet (`build=false`, `net_saving=null`, `new_score=null`).

---

## 1. Baza simplectică cu resturi alternate ($M_{\text{2step}}$) și forma off-diagonală modificată

În [NO_PROJECTION.md](../../free_width_arch_10/chair/NO_PROJECTION.md), matricea Sylvester $S \in \mathbb{F}_{4096}^{34 \times 34}$ satisface $S J_{34} S^T = \operatorname{offdiag}(H, H)$, cu $H = \operatorname{Bez}(B, A) = M_{\text{carry}} D M_{\text{carry}}^T$. Fie $R_0 = B$, $R_1 = C = A \bmod B$, $R_{i-1} = q_i R_i + R_{i+1}$ șirul fracției continue și $C_B$ matricea companion a lui $B$. În baza $M_{\text{carry}} = [R_{17}, \dots, R_1]$, multiplicarea cu $X$ induce exact matricea **Jacobi tridiagonală simetrică**:

$$M_{\text{carry}}^{-1} C_B M_{\text{carry}} D = \operatorname{tridiag}(1, q_{i,0}, 1).$$

Aceasta arată că fiecare rest de ceas impar $R_{2m-1}$ este combinație de doar 3 termeni din restul par vecin $R_{2m}$, deplasatul său $X R_{2m}$ și restul $R_{2m+1}$:

$$X c^{(k)} = \alpha_k^{-1}\!\big(c^{(k+1)} + \beta_k c^{(k)} + r^{(k)}\big), \qquad k \in \{2, 4, \dots, 16\}.$$

Schimbăm baza stocată de la toate cele 17 resturi $M_{\text{carry}} = [c^{(1)}, c^{(2)}, \dots, c^{(17)}]$ la **numai resturile pare și deplasatele lor cu $X$**:

$$M_{\text{2step}} = \big[c^{(1)},\; c^{(2)},\; X c^{(2)},\; \dots,\; c^{(16)},\; X c^{(16)}\big] = M_{\text{carry}} K_{\text{full}},$$

cu factorizarea $K_{\text{full}} = K_{\text{rem}} K_{\text{scale},\beta}$. Absorbită prin $L = K_{\text{scale},\beta} M_{\text{2step}}^{-1}$, inversa formei off-diagonale devine

$$\mathcal{H}^{-1} = (L^T \otimes I_2) \begin{pmatrix} 0 & K_{\text{rem}}^T D^{-1} K_{\text{rem}} \\ K_{\text{rem}}^T D^{-1} K_{\text{rem}} & 0 \end{pmatrix} (L \otimes I_2),$$

unde:
1. **Eliminarea produselor pe ceasurile impare.** La fiecare ceas par $k \in \{16, 14, \dots, 2\}$, un singur pas `four.add_product` / `add_product_T` cu $(a_0 + a_1 X) c^{(k)}_{\text{low}}$ aplică simultan coloanele $c^{(k)}$ și $X c^{(k)}$ pe ambele rânduri $(U, V)$ în $k$ produse pe rând (față de $(k) + (k-1) = 2k-1$ în `carry17`). Ceasurile impare $k \in \{17, 15, \dots, 3\}$ nu mai execută niciun produs de payload: fac doar scalarea pe un singur cuvânt cu inversa $c^{(k)}_0{}^{-1}$ deja calculată pentru numitor, absorbind exact factorii $\alpha_k^{-1}$ ai lui $K_{\text{scale},\beta}$, în timp ce termenii $\beta_k$ se aplică local pe ceasurile pare.
2. **Tranziția centrală pur unitar superior-triunghiulară $K_{\text{rem}}$.** După absorbția lui $\alpha_k^{-1}$ și $\beta_k$, $K_{\text{rem}}$ are diagonala identic $1$ (zero `make()`), și pe fiecare pereche $(k, k-1)$ combină exact ramurile unitare, salturile duble aliniate, salturile duble care încalecă paritatea (`straddle`) și opririle arbitrare printr-un singur produs fuzionat cu multiplicatorul $(\text{straddle} \cdot \gamma_k \oplus m_1 \cdot 1)$ pe poziția $k-2$, urmat de două `cadd`-uri pe $k-3$ și $k-4$ (pentru $k \ge 4$).
3. **Optimalitatea pasului $b = 2$ și generalizarea pe salturi arbitrare.** Pentru baza de pas $b$ care păstrează $c^{(bm)}, X c^{(bm)}, \dots, X^{b-1} c^{(bm)}$, numărul total de produse biliniare pe ambele rânduri (payload + tranziție $K$) este **646** ($b=1$, `carry17`), **482** ($b=2$, minim unic!), **502** ($b=3$) și **582** ($b=4$). Generalizarea `generalized_M2step_single` acoperă orice salt intern $k \in \{1, \dots, 15\}$ (cazurile interioare unui salt $k \ge 2$ au coloane identitate în $K_{\text{gen}}$; granițele folosesc exact recurența $X^k R_{\text{st}} = q_k^{-1}(R_{\text{st}-1} + \sum_{r<k} q_r X^r R_{\text{st}} + R_{\text{st}+1})$), fiind verificată pe toate cele 664 rânduri dirijate.

Această scurtătură este structural distinctă atât de eliminarea Sylvester de rang înalt (care nu schimbă baza de resturi a lui $H$), cât și de fereastra semiliniară brută (nu folosește seria $1/D^*$).

---

## 2. Feedback de deplasare pe ceasurile impare și refacere amânată

### Extinderea de cât prin feedback de deplasare (`SHIFT_CLOCKS = {17, 15, 13, 11, 9, 7}`)
Pe un salt dublu ($j = 1$), `carry17` aplică `rotate_one(j, c)` în `enter` și `leave`, costând $48(k-1)$ T pe ceas. Deoarece ceasurile impare nu mai apelează produsul de payload pe $c$, putem înlocui rotația completă pe $k$ cuvinte cu un singur schimb de 1 cuvânt `cswap(j, c[0], c[1])` (24 T) și deplasarea coeficientului de cât $(q_0 + q_1 X) \mapsto (0 + q_0 X + q_1 X^2)$ în `den_tail`:

- Când $j = 0$: $q_2 = 0$, deci $\deg(q \cdot c_{\text{low}}) \le m$.
- Când $j = 1$: `cswap(j, c[0], c[1])` mută zero-ul inițial din $c[0]$ în $c[1]$, deci cuvântul de grad maxim al lui $c_{\text{low}}$ este identic $0$; rezultă $q_2 \cdot c_{\text{low}}[m-1] = 0$ și din nou $\deg(q \cdot c_{\text{low}}) \le m$.

În ambele cazuri, interpolarea `add_product_deg2_exact` pe $m + 1$ puncte (`table(m+1)`) calculează produsul de grad 2 **fără niciun produs suplimentar** (0 T extra pe produs), economisind exact **2.016 T pe sens (4.032 T dus-întors)** pe cele 6 ceasuri impare $k \in \{17, 15, 13, 11, 9, 7\}$. Pentru $k \in \{5, 3, 1\}$, costul de `cswap` pe `p2` și corecția `cadd(j, c[2], c[1])` din `den_head` anulează economia, iar pentru ceasurile pare $\{16, 14, 12, 10\}$ transpusa produsului de grad 2 ar cere $36 + 3 = 39\text{ Q} > 37\text{ Q}$.

### Refacerea polinomială amânată și înlănțuirea HMR
La urcarea din sensul dus (`up=True, rev=False`), nu mai inversăm pas cu pas `den_head` și `den_tail` cu `make(c[0])`:
- Pe toate cele 10 ceasuri non-shift ($k \in \{16, 14, 12, 10, 8, 6, 5, 4, 3, 2\}$) și pe $k = 17$, o singură interpolare pe $k + 1$ puncte (`once_restore_nonshift` / `once_restore_shift_k17`) reface simultan $a[2:]$, $a[1]$ și $a[0]$ direct din $(q, c)$, măsurând vechile cuvinte de cât prin HMR (`fwd_debts[('q', k)]`), rambursate la coborârea de retur.
- Pe ceasurile shift $k \in \{15, 13, 11, 9, 7\}$, `once_restore_shift_partial` reface $a[2:]$ și $a[1]$ înainte de `cswap(j, c[0], c[1])`, permițând scalarea unică `scale(c[0], u, a[0], False)` în timpul aceluiași `make(c[0])` folosit de payload-ul de urcare (păstrând vârful exact la 889 Q).
- Similar, `initial_deferred` evită `make(B[17])` la refacerea finală a lui $A$, iar fanioanele de zero `z[0..16]` sunt înlănțuite prin HMR de-a lungul lanțului $K_{\text{rem}} \to D^{-1} \to K_{\text{rem}}^T \to \text{sondă fază} \to K_{\text{rem}}^{-T} \to D \to K_{\text{rem}}^{-1}$, împreună cu `z0` pe ceasurile pare și marcajele `enter` (`pending_at_phase = 411`, toate datoriile HMR identice la intrare și ieșire).

---

## 3. Contabilitate verificată la nivel de porți (`ExactGateSim`, $\le 889$ Q)

| Componentă nucleu | `carry17` dus T | `carry17` retur T | `neon_symp` dus T | `neon_symp` retur T | Diferență dus-întors T |
|---|---:|---:|---:|---:|---:|
| `in_control` | 4.969 | 4.969 | 2.962 | 3.529 | −3.447 |
| `den_head` | 4.200 | 4.200 | 2.538 | 4.488 | −1.374 |
| `payload` | 25.704 | 25.704 | 19.688 | 19.776 | −11.944 |
| `reciprocal` | 3.468 | 3.468 | 3.468 | 3.468 | 0 |
| `den_tail` | 12.684 | 12.684 | 6.630 | 13.260 | −5.478 |
| `out_control` | 7.632 | 7.632 | 6.192 | 6.192 | −2.880 |
| `K_rem` (nou) | — | — | 2.786 | 2.973 | +5.759 |
| `diagonal` | 5.818 | 5.818 | 5.642 | 5.642 | −352 |
| `once_restore` (nou) | — | — | 7.356 | — | +7.356 |
| `prepare_both` | 1.716 | 1.716 | 1.614 | 1.716 | −102 |
| **Total nucleu** | **66.191** | **66.191** | **58.876** | **61.044** | **−12.462** |
| **Dus + Retur** | **132.382** | | **119.920** | | **−12.462 (−9,41%)** |

| Verificare `ExactGateSim` | Rânduri | Vârf Q | Dus T | Retur T | HMR (dus / retur) | Pending fază | Perechi semn–intrare | Erori |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark eligibil (102.400 pond. + 14 ist. + 54 dir.) | 102.468 | 889 | 58.876 | 61.044 | 8.150 / 8.885 | 411 | 1.745.542.380 | 0 |
| Sintetic `all_patterns` (6.764 tipare, 18 opriri, 83.778 duble) | 20.292 | 889 | 58.876 | 61.044 | 8.150 / 8.885 | 411 | 345.674.220 | 0 |

Amprentele `input_sha` (`78db97fe...` benchmark, `c8887009...` sintetic) și `output_sha` (`2606e410...` benchmark, `1b9ecc59...` sintetic) coincid bit cu bit cu [carry17.json](../../free_width_arch_10/receipts/carry17.json).

---

## 4. Hărți concrete, contraexemple și certificate structurale

Toate cele 5 familii simplectice investigate suplimentar sunt verificate numeric și simbolic în [check.py](check.py) (martor principal $s=0$: index global `90756` din lotul ponderat):

1. **Unicitatea bazei diagonale și structura Jacobi ($n=4$ exhaustiv + $n=17$).** Enumerarea exhaustivă a tuturor celor **15.000** de baze de fracție continuă ordonate după grad pentru $n = 4$ demonstrează că există exact **1** bază cu matrice Gram diagonală ($\operatorname{nnz} = 8$), anume $M_{\text{carry}} \oplus M_{\text{carry}}$ (`[(4,0),(3,0),(2,0),(1,0),(4,4),(3,4),(2,4),(1,4)]`). Orice altă alegere a vectorilor stocați induce inevitabil cuplaje off-diagonale guvernate de matricea Jacobi tridiagonală $J_R D = \operatorname{tridiag}(1, q_{i,0}, 1)$; baza $M_{\text{2step}}$ (pas $b=2$) realizează optimul global în bugetul de 889 Q.
2. **Rigiditatea triunghiulară simplectică.**
   - Sub forma simplectică pe bloc $\Omega_{\text{blk}} = \bigoplus_{i=0}^{16} J_2$, orice matrice superior-triunghiulară simplectică colapsează la $\bigoplus \mathrm{SL}_2$, eliminând cuplajul între blocuri.
   - Sub forma anti-diagonală $\Omega = J_{34}$ din `NO_PROJECTION.md`, **nu există** nicio matrice superior-triunghiulară $U \in \mathbb{F}_{4096}^{34\times 34}$ cu $U J_{34} U^T = \operatorname{offdiag}(H, H)$: linia 33 a lui $U J_{34} U^T$ are cel mult **1** element nenul (la coloana 0), pe când linia 33 a lui $\operatorname{offdiag}(H, H)$ are exact **17** elemente nenule.
   - Sub forma alternativă $\tilde{\Omega} = \operatorname{offdiag}(I_{17}, I_{17})$, factorizarea superior-triunghiulară $34 \times 34$ există explicit cu shear companion:
     $$U = \begin{pmatrix} M_c D_c & f(C_B) M_c \\ 0 & M_c \end{pmatrix} \implies U \tilde{\Omega} U^T = \begin{pmatrix} f(C_B) H + H f(C_B)^T & H \\ H & 0 \end{pmatrix} = \operatorname{offdiag}(H, H),$$
     verificată exact pentru $f(C_B) = C_B$ (costul rămâne însă cel al lui $M_c$ plus $C_B$, deci nu bate $M_{\text{2step}}$).
3. **Operatori Householder simplectici pe bloc în caracteristica 2.** Demonstrăm și verificăm două familii de rang 4 care păstrează $S \Omega S^T = \operatorname{offdiag}(H, H)$:
   - *Involuții izotrope*: $Q_{\text{iso}} = I + \Omega W C W^T$ cu $W^T \Omega W = 0$, $C = C^T$ ($Q_{\text{iso}}^2 = I$, $Q_{\text{iso}} \Omega Q_{\text{iso}}^T = \Omega$).
   - *Operatori ne-izotropi pe bloc*: $Q_{\text{blk}} = I + \Omega W L^{-1} W^T$ unde $L + L^T = W^T \Omega W$ (în car. 2 diagonala lui $L$ este liberă și nenulă arbitrară, garantând inversabilitatea lui $L$ fără pivotare).
   Deoarece $S Q$ acționează pe dreapta, operatorii sunt independenți de $D^*$ sau necesită stocarea generatoarelor $W$, neoferind un compresor mai ieftin decât tranziția locală $K_{\text{rem}}$.
4. **Descompunerea Toeplitz/circulantă a lui $S$ și contraexemplul de singularitate.** Operatorul $E_{\varphi_1,\varphi_2} = \begin{pmatrix} I & \varphi_1 I \\ I & \varphi_2 I \end{pmatrix}$ transformă exact $S$ în blocuri $\varphi$-circulante $E S = \begin{pmatrix}\operatorname{Circ}_{\varphi_1}(B) & \operatorname{Circ}_{\varphi_1}(A) \\ \operatorname{Circ}_{\varphi_2}(B) & \operatorname{Circ}_{\varphi_2}(A)\end{pmatrix}$ cu $E \mathcal{H} E^T = (\varphi_1 + \varphi_2)\mathcal{H}$. Pentru $(\varphi_1,\varphi_2)=(0,1)$, complementul Schur satisface identitatea exactă $T_{\text{lo}}(A) + T_{\text{lo}}(B)\operatorname{Circ}_1(B)^{-1}\operatorname{Circ}_1(A) = H J_{17}\operatorname{Circ}_1(B)^{-1}$. Totuși:
   - $X^{17} + 1 = (X + 1)\prod_{r=1}^8 (X^2 + c_r X + 1)$ peste $\mathbb{F}_{4096}$ (fără rădăcini primitive de ordin 17, urmele ireductibile $c_r \in \{1970, 1971, 2036, 2037, 2877, 2939, 3214, 3273\}$).
   - Auditul complet pe toate cele **103.078 rânduri** demonstrează că $\operatorname{Circ}_1(B)$ este **singular pe 25 de rânduri ponderate reale** (toate prin $B(1) = 0$; martor: rând ponderat `519`, index global `1197`, $s = 5$, $\deg\gcd(B, X^{17}+1) = 1$). Chiar și când $\operatorname{Circ}_1(B)$ este inversabil, complementul Schur păstrează întregul factor $H$ în baze CRT incompatibile, cerând de asemenea $\ge 204$ Q auxiliari.
5. **Amestec local $(A, B, U, V)$, $\mathrm{SL}_2(\mathbb{F}[C_B])$ și Teorema Inversei Drepte Reversibile pentru Sylvester singular ($s > 0$).**
   - Simetria companion $C_B H = H C_B^T$ induce grupul de izometrii locale $\mathrm{SL}_2(\mathbb{F}[C_B])$ pe perechea $(U, V)$ (verificat pe $G = \begin{pmatrix} I+C_B & C_B^2 \\ I & I+C_B \end{pmatrix}$: $G \mathcal{H} G^T = \mathcal{H}$), iar shear-ul de deplasare $E_Z = \begin{pmatrix} I & Z_{17} \\ 0 & I \end{pmatrix}$ produce exact $E_Z \mathcal{H} E_Z^T = \begin{pmatrix} b a^T + a b^T & H \\ H & 0 \end{pmatrix}$ (de rang 2 în colțul superior-stâng, dar nu decuplează eliminarea lui $H$).
   - **Teorema pentru $s > 0$ (răspunzând întrebării deschise din `NO_PROJECTION.md`).** Pentru orice oprire $s \in \{1, \dots, 17\}$, $\operatorname{rank}(S) = 34 - s$, $\operatorname{rank}(\mathcal{H}) = 34 - 2s$, nucleul $\ker(S)$ este **total izotrop** sub $\Omega = J_{34}$ și satisface $\Omega(\ker S) = S^T(\operatorname{span}\{e_{17}, \dots, e_{17+s-1}\})$. În consecință, **orice** extensie inversabilă $M_{\text{rev}} \in \mathrm{GL}_{34}(\mathbb{F}_{4096})$ cu $S M_{\text{rev}} S = S$ (cu perturbare arbitrară în $\ker S$) dă operatorul reversibil neproiectat $W = M_{\text{rev}}^T \Omega M_{\text{rev}}$: scriind $M_{\text{rev}} S = I + K$ cu $\operatorname{im} K \subseteq \ker S$, avem $S K = 0$, $K^T S^T = 0$ și $K^T \Omega K = 0$, de unde imediat $\mathcal{H} W \mathcal{H} = S \Omega S^T = \mathcal{H}$. Verificat exact pe martori reali din benchmark la $s \in \{1, 2, 3, 5, 8, 13, 17\}$.

---

## 5. Contabilitate PROJECTED și reproducere

**PROJECTED.** În acest track s-a măsurat exclusiv nucleul dual izolat pe tăietura `carry17` (`119.920 T` dus-întors la `889 Q`, economie locală verificată de `12.462 T` față de `132.382 T`). Ca **estimare pur orientativă** (neconectată și nemăsurată end-to-end aici), înlocuirea nucleului `carry17` în traseul `joint_carry` din runda 10 (`296.374 T` dus-întors) ar corespunde la `283.912 T` dus-întors la `889 Q`, păstrând exact aceleași elemente lipsă:
- pregătirea fizică a benzii pereche din cele 70 de sindroame;
- execuția coerentă pe porți a salturilor interne $\ge 3$ (610 rânduri dirijate, verificate aici doar pe cuvinte);
- integrarea conectată cu `idle35`, `dual_frame35`, scanarea Chien și calificarea globală.

`build=false`, `net_saving=null`, `new_score=null`.

**Reproducere.** Din directorul `neon_symp`, cu prefixul CPU convenit:

```powershell
python -I -B ..\guard.py check.py
```

Vârf RSS măsurat de `guard.py`: **149.340.160 octeți** ($\approx 142{,}4$ MB, sub limitele de 295 MB commit / 400 MB RSS), timp total de verificare $\approx 45{,}1$ s.

Fișiere livrate: [check.py](check.py) · [receipt.json](receipt.json) · [handoff.json](handoff.json) · [REPORT.md](REPORT.md).
