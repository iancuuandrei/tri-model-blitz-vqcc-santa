<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reprezentare pe 70 de cuvinte (866–867 Q) pentru intrări strict monice $(D^*, P^*)$ în rezolvitorul pătratic de 17 pași

**Răspuns direct (VERIFIED pe cuvinte și pe porți, 103.078 intrări de referință + 86 sintetice).** **DA** — cele 12 fire redundante ale coeficientului $B_{17} = 1$ pot fi eliminate **pe parcursul tuturor celor 17 pași** (`70` cuvinte = **840 Q** de date, niciodată 71 de cuvinte), coborând vârful fizic măsurat în `ExactGateSim` sub pragul de 870 Q:
- **`k_cross = 2` (lățime minimă strictă):** **866 Q** (**−23 Q** față de [quadratic.py](../chair/quadratic.py) la 889 Q, **−11 Q** față de bordura monică directă de 877 Q), cu **77.156 T** dus + **75.794 T** retur = **152.950 T**, **1.465.356.848** perechi semn HMR–intrare verificate, 0 erori.
- **`k_cross = 6` (minim global de porți T al familiei):** **867 Q** (**−22 Q** față de 889 Q), cu **74.120 T** dus + **72.686 T** retur = **146.806 T** (**−6.144 T** față de `k = 2`), **1.854.579.376** perechi semn HMR–intrare verificate, 0 erori.
- **`k_cross = 17` (gauge proiectiv complet, 0 recalculări $\mathrm{SL}_2$):** **867 Q** și **212.228 T** (verificat pe cuvinte pe toate cele 103.078 intrări și pe porți pe lotul sintetic de 86 cazuri).

Nu se construiește circuit de concurs (`build = false`, `net_saving = null`).

## 1. Obstacolul $\mathrm{PGL}_2$, invariantul $\mathrm{SL}_2$ la infinit și constrângerile reale

La intrarea strict monică $D^*_{\text{monic}} = (D^*_{35})^{-1} D^*$, $P^*_{\text{monic}} = (D^*_{35})^{-1} P^*$, în spațiul rădăcinilor pătrate avem $B_{17} = 1$ (constant, eliminat din cele 70 de cuvinte de intrare), iar $K = P^*/(D^*)' \bmod D^*$ rămâne invariant. Reducerea de cap (`endpoint`) nu inversează și nu scalează cu $B_{17}$ (**−372 T/sens**), iar trecerea lui $B$ în baza $Q$-adică $(1, X, Q, XQ, \dots)$ aplică `grid(17)` urmat de o constantă publică din coloana 17 a lui `matrix('grid', 18)` (doar porți `X`, 0 T).

1. **Invarianță la schimbarea locului pătratic ireductibil.** Peste $\mathbb{F}_{4096}$, grupul $\mathrm{PGL}_2(\mathbb{F}_{4096})$ acționează tranzitiv pe perechile (punct rațional $P_1$, loc pătratic ireductibil $Q_2$) ale lui $\mathbb{P}^1(\mathbb{F}_{4096})$. În consecință, nicio schimbare Möbius de variabilă și niciun alt loc pătratic ireductibil $Q$ nu poate elimina deriva coeficientului conducător după pasul 17.
2. **Invariantul exact $\mathrm{SL}_2(\mathbb{F}_{4096})$ la infinit.** Deoarece baza $Q$-adică este superior triunghiulară cu 1 pe diagonală, ultimele coordonate $u_m := B^{(m)}[m] = [X^m]B^{(m)}$ și $v_m := C^{(m)}[m-1] = [X^{m-1}]C^{(m)}$ satisfac la fiecare pas $m = 17, \dots, 1$ (inclusiv după orice oprire $s \ge 2$, unde ridicarea $C^{(s)}[0] \oplus= u_s$ nu atinge $v_s = 0$):
   $$\begin{pmatrix} u_{m-1} \\ v_{m-1} \end{pmatrix} = \begin{pmatrix} 0 & 1 \\ 1 & \alpha_{m,1} \end{pmatrix} \begin{pmatrix} u_m \\ v_m \end{pmatrix}, \qquad \begin{pmatrix} u_m \\ v_m \end{pmatrix} = M_m \begin{pmatrix} 1 \\ C_{16} \end{pmatrix}, \quad M_m \in \mathrm{SL}_2(\mathbb{F}_{4096}).$$
   În particular, $u_{m-1} = v_m$ identic și $(u_m, v_m) \neq (0, 0)$ mereu, deci starea $(B^{(m)}, C^{(m)}, \text{bandă})$ are exact **34 de cuvinte independente** (niciodată 35).
3. **De ce eșuează schemele naive (măsurat pe toate cele 103.078 intrări reale):**
   - **Gauge monic la $\infty$ ($B^{(m)}_m = 1$):** $u_m = 0$ apare de **25.379** ori (`23.723` pe lotul ponderat; `u2_zero = 16.678`, `u6_zero = 134`). Împărțirea la $u_m$ eșuează pe $>16\%$ din lotul ponderat.
   - **Eliminare directă prin $v_m$ sau inversare $C_{16} \mapsto v_m = c_m + d_m C_{16}$:** $v_m = 0$ fără oprire apare de **33.174** ori (`32.487` ponderat), iar elementul $d_m$ al lui $M_m$ se anulează pe date reale (`d2_zero = 22`, `d6_zero = 18` pe lotul ponderat).
   - **Normalizare pe o singură hartă ($C^{(m)}_0 \neq 0$):** $C^{(2)}_0 = 0$ (`f2_one`) apare de **34.884** ori (`34.813` ponderat: toate cele `34.811` opriri la $m=1$ plus 2 cazuri fără oprire, 6 istorice, 65 dirijate), iar `f6_one = 116`, `f17_one = 18`. Harta dublă proiectivă $\mathbb{P}^1(\mathbb{F}_{4096})$ de cardinal $4097 = 2^{12}+1$ (12 biți + 1 bit de hartă $f$) este strict necesară.

## 2. Arhitectura originală: familia Hibrid $\mathrm{SL}_2$-Infinit + Gauge Proiectiv $Q$

Parametrizăm construcția după adâncimea de tranziție $k_{\text{cross}} \in \{2, \dots, 17\}$:

- **Faza $\mathrm{SL}_2$ ($m = 17, \dots, k_{\text{cross}} + 1$, 841 Q activi = 840 date + 1 flag `stop`):** păstrăm doar cuvântul $C_{16}$ în locul perechii $(u_m, v_m)$ și nu scalăm nicio coadă. `pair24(spare=24)` rulează direct pe cifrele joase vii (**841 + 24 = 865 Q**). Pentru cozi (`common_monic`, 0 ancile, omitând ținta $u_m$ prin `t[:-1]`) și `marker(m-1)`, alocăm un singur registru `u` (12 Q, **853 Q**), rulăm $M_m$ pe loc pe `(u, C16)` și exploatăm identitatea **$u_{m-1} = v_m$** pentru a rula `marker(m-1)` direct cu `lead = W3` fără pas suplimentar $\mathrm{SL}_2$ (la $m=17$: 0 alocare `u` și 0 produse $\mathrm{SL}_2$). Testul `zero(24)` la $m \le 15$ se împarte în două teste de 12 biți (`+12 Q` $\implies$ **865–866 Q**).
- **Tranziția simetrică la $m = k_{\text{cross}}$ (fără HMR amânat):** după oprirea la $m = k$ și calculul bitului de hartă $f_k = [C^{(k)}_0 = 0]$, facem `cadd(f_k, W3, c0)` (la $k=2$) sau `cswap + cadd` (la $k \ge 3$), apoi aplicăm inversul **$M_k^{-1}(u_k, v_k)^T = (1, C_{16})^T$**. Registrul $u_k$ devine constant `1` și este eliberat imediat (`854 -> 842 Q`), permițând scalarea celor $4k-2$ cuvinte active cu $\lambda_k = \sigma_k^{-1}$ (inversare în turnul $\mathbb{F}_8 \subset \mathbb{F}_{64} \subset \mathbb{F}_{4096}$, vârf `+18 Q`) și `scale_with_inv` (`+12 Q`, **866 Q**), urmată de $M_k(\lambda_k, \lambda_k C_{16})^T = (\hat{u}_k, \hat{v}_k)^T$. Ieșirea la urcare este oglinda exactă.
- **Faza Gauge Proiectiv $Q$ ($m = k_{\text{cross}}, \dots, 1$, 842 Q activi):** scalăm sincron $(\hat{B}^{(m)}, \hat{C}^{(m)}, \hat{F}^{(m)}) = (\lambda_m B^{(m)}, \lambda_m C^{(m)}, \lambda_m^{\pm 1} F^{(m)})$ astfel încât $\hat{C}^{(m)} \bmod Q = (\bar{f}, c_1) \in \mathbb{P}^1(\mathbb{F}_{4096})$ cu $c_1 = 1$ când $f = 1$. Toate cotele $\alpha_m, \gamma_m$, testul liniar omogen din `marker.py` și centrul `fold` rămân **identice bit cu bit**. În plus:
  1. Norma **$\mathrm{Norm}_Q(\bar{f} + c_1 X) = 1 \oplus c_1 \oplus D c_1^2$ este identică pentru ambele valori ale lui $f$ și pur liniară (0 T)**; produsul `raw_proj` costă 108 T (față de 126 T în `pair24`), economisind **258 T** dus / **276 T** retur per pas.
  2. `common_proj` citește doar $\hat{C}[1:]$ (toate cuvintele sunt vii, 0 ramificări pe $f$, 0 ancile).
  3. La tranziția $m \to m-1$, $\rho_m$ și bitul $f_m$ se recuperează local la urcare din $\hat{B}^{(m-1)}[0] = 0 \iff f_m = 1$, fără stocarea biților trecuți. La $m=1$, $\hat{C}^{(1)} = [1]$ automat (0 scalări la $m=1$, $f$ eliberat la **841 Q** înainte de `fold`). Pentru $k \ge 3$, coexistența momentană a lui $f_m$ și $f_{m-1}$ ridică vârful de la **866 Q** la **867 Q** (`+1 Q`).

## 3. Măsurători VERIFIED: Cuvinte vs. Porți

Distingem strict **modelul pe cuvinte** (`M` = înmulțire variabilă în $\mathbb{F}_{4096}$, `I` = inversare; hărțile liniare și testele pe biți excluse) de **modelul fizic pe porți** (`ExactGateSim`: `peak_Q` inclusiv toate ancilele, `T` = `CCX`, fiecare semn `HMR` verificat individual).

| Variantă (toate pe 103.078 intrări, exceptând porțile la `k=5,7,17` pe 86 sintetice) | Date Q | Vârf Q | Cuvinte dus (`M + I`) | Cuvinte retur (`M + I`) | Porți dus T | Porți retur T | Total T |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referință `max_place` / `quadratic.py` (`digit.py`) | 852 | 889 | 1.140 + 36 | 1.092 + 18 | 54.086 | 52.742 | 106.828 |
| **`neon_monic` `k_cross = 2` (vârf minim)** | **840** | **866** | 1.602 + 36 | 1.555 + 20 | **77.156** | **75.794** | **152.950** |
| `neon_monic` `k_cross = 5` (sintetic porți) | 840 | 867 | 1.518 + 42 | 1.474 + 26 | 74.150 | 72.734 | 146.884 |
| **`neon_monic` `k_cross = 6` (minim global T)** | **840** | **867** | **1.514 + 44** | **1.471 + 28** | **74.120** | **72.686** | **146.806** |
| `neon_monic` `k_cross = 7` (sintetic porți) | 840 | 867 | 1.522 + 46 | 1.480 + 30 | 74.594 | 73.142 | 147.736 |
| `neon_monic` `k_cross = 17` (gauge complet, sintetic porți) | 840 | 867 | 2.258 + 66 | 2.226 + 50 | 106.930 | 105.298 | 212.228 |

**Descompunerea pe porți (`forward_T` / `return_T`, 103.078 intrări):**
- `k = 2` (**866 Q**): `endpoint` 2.856, `stop` 2.166, `digits` 19.230 / 17.868, `tails` 25.284, `sl2_track` 16.548, `gauge_entry_exit` 3.310, `m1_gauge` 454, `fold` 7.308 (`HMR`: 7.306 dus / 6.910 retur; **1.465.356.848** perechi semn–intrare).
- `k = 6` (**867 Q**): `endpoint` 2.856, `stop` 1.990, `digits` 18.198 / 16.764, `tails` 25.368, `sl2_track` 8.484, `gauge_entry_exit` 4.006, `gauge_step` 5.456, `m1_gauge` 454, `fold` 7.308 (`HMR`: 9.218 dus / 8.774 retur; **1.854.579.376** perechi semn–intrare).

La `k = 6`, ambele curbe (cuvinte `2.985 M` și porți `146.806 T`) ating minimul global exact: `gauge_mul = 4 k²` pe sens crește pătratic, în timp ce `sl2_track` scade pătratic în $(17-k)$. Compromisul față de `quadratic.py` (889 Q, 106.828 T) este **−23 Q** (sau **−22 Q**) pe întreg nucleul în schimbul a **+46.122 T** (`k = 2`) respectiv **+39.978 T** (`k = 6`), unde ~3.168 T/sens provin deja din trecerea de la `digit.py` (36 Q) la `pair24` (24 Q).

## 4. Verificări, atribuiri și PROJECTED

- **Verificări:** Toate cele **103.078** de intrări de referință (14 istorice, 664 dirijate, 102.400 ponderate) au trecut pe cuvinte (`k = 2, 6, 17`), cu amprente `D_K` identice bit cu bit cu [quadratic.json](../receipts/quadratic.json) și amprente canonice identice cu R09 `dual35.json`, plus inversare exactă `reverse_raw` pe perechile monice. Pe porți (`ExactGateSim`), atât `k = 2` (866 Q) cât și `k = 6` (867 Q) au trecut toate cele 103.078 de intrări (dus, probă externă de fază pe 840 fire, retur, 0 erori de valoare/fază/curățare). Lotul sintetic de 86 de cazuri acoperă explicit toate cele 18 ordine de oprire $s = 0 \dots 17$, `f2_one = 27`, `f6_one = 4`, `d2_zero = 8`, `u2_zero = 16`, `u_zero = 133` și verifică minimul local la `k = 6` pe porți (`k = 2, 5, 6, 7, 17`).
- **Primitive citate (Apache-2.0, read-only):** aritmetica, baza $Q$-adică, planurile de rang și centrul din [max_place](../../free_width_arch_11/max_place/check.py); serviciul de 24 Q și turnul $\mathbb{F}_8 \subset \mathbb{F}_{64} \subset \mathbb{F}_{4096}$ din [max_pair24](../../free_width_arch_11/max_pair24/check.py); parametrul de oprire `param(m)` din [marker.py](../chair/marker.py); simulatorul `ExactGateSim` și cadrele de referință din R09–R11 ([fold.py](../../free_width_arch_11/chair/fold.py)). Reprezentarea monică pe 70 de cuvinte, fuziunea $u_{m-1}=v_m$, eliberarea simetrică $M_k^{-1}$, gauge-ul proiectiv pe $\mathbb{P}^1$ cu normă 0-T (`service_proj`) și familia parametrizată $k_{\text{cross}}$ sunt originale.
- **PROJECTED:** `build = false`, `net_saving = null`, `new_score = null`, `full_Q = null`, `full_T = null`. Lipsesc: schimbul de roluri pentru multipli nenuli ai lui $Q$, pregătirea directă monică din cele 70 de momente brute, integrarea scanării Chien și calificarea completă.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Reproducere din `neon_monic`, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py` (vârf RSS măsurat de gardă: 153,8 MB < 400 MB).
