<!-- SPDX-License-Identifier: Apache-2.0 -->
# Blocuri simultane cu determinant $Q^2$ / $Q^{2e}$, obstrucția de rețea $Q^k$ și fuziunea de graniță în nucleul pătratic

**VERIFIED pe porți (`ExactGateSim`) și pe cuvinte.** Analiza și implementarea clean-room din [check.py](check.py) sparg obstrucția de grad pe un singur pas din [R12/neon_regular](../../free_width_arch_12/neon_regular/REPORT.md) prin blocuri simultane cu $\det = Q^{2e}$, demonstrează obstrucția exactă a oricărei partiții statice cu $k < 16$ (inclusiv falsificarea explicită pe cele 8 suporturi negative vechi și pe multiplicități $e \ge 2$), și furnizează două nuclee reversibile exacte pe portul de 71 cuvinte (852 qubiți) care reduc substanțial costul față de [R12/neon_regular](../../free_width_arch_12/neon_regular/receipt.json) (`184.836 T`, `939 Q`):

- **Nucleu complet exact (`solve_gates_full`, $e = 1 \dots 8$, toate cele 15 ceasuri $m = 17 \dots 3$, zero restricții de domeniu):** **77.568 T** la dus + **81.984 T** la retur = **159.552 T** și vârf **937 Q** (**-25.284 T** și **-2 Q** față de `neon_regular`; reduce surplusul față de [R12/deferred.py](../../free_width_arch_12/receipts/deferred.json) de la `+80.360 T` la `+55.076 T`, `-31,5%`). Varianta îngustă (`solve_gates_full_narrow`, același domeniu complet $e = 1 \dots 8$) atinge **165.096 T** la vârf **920 Q** (**-19.740 T** și **-19 Q** față de `neon_regular`).
- **Nucleu glisant $\det = Q^2$ (`solve_gates_e1`, $e \le 1$, toate cele 15 ceasuri și toate cele 8 suporturi negative vechi):** **62.563 T** la dus + **66.966 T** la retur = **129.529 T** și vârf **904 Q** (**-55.307 T** și **-35 Q** față de `neon_regular`; surplus doar `+25.053 T` față de `deferred.py`, `-68,8%`), **falsificat explicit** pe porți la multiplicitatea $e = 2$ ($C_{17} = X^{12} Q^2$).

## 1. Spargerea obstrucției pe un pas și Teorema Cortului Pur

La un ceas $m \in \{3, \dots, 17\}$ cu intrări echilibrate ($\deg B_m \le m$, $\deg C_m \le m - 1$, $r_m = 0$, $Q \nmid B_m$) și $Q^e \parallel C_m$ ($1 \le e \le \lfloor (m-1)/2 \rfloor$, $C_m = Q^e \widehat C$, $Q \nmid \widehat C$):

1. **Blocul simultan $\det = Q^{2e}$ (`word_tent_block`).** Matricea
   $$T_{2e} = \begin{pmatrix} Q^e & 0 \\ \beta_e & Q^e \end{pmatrix}, \qquad \beta_e \equiv B_m / \widehat C \pmod{Q^e}, \quad \deg \beta_e \le 2e - 1$$
   are $\det T_{2e} = Q^{2e}$, respectă exact cota de grad echilibrată $\deg T_{2e} \le \begin{psmallmatrix} 2e & 2e-1 \\ 2e+1 & 2e \end{psmallmatrix}$, și trimite $(B_m, C_m)$ direct în ieșiri regulat împachetate cu **dezechilibru nul** ($r_{m-2e} = 0$):
   $$C_{m-2e} = \widehat C = \frac{C_m}{Q^e}\;(\deg \le m - 2e - 1), \qquad B_{m-2e} = \frac{B_m + \beta_e \widehat C}{Q^e}\;(\deg \le m - 2e).$$
   Partea dreaptă se reduce exact prin $\gamma_x \equiv F_m / B_m \pmod{Q^e}$, $F'_m = (F_m + B_m \gamma_x)/Q^e$, $\gamma_z \equiv F'_m / \widehat C \pmod{Q^e}$, $F_{m-2e} = (F'_m + \widehat C \gamma_z)/Q^e$ ($\deg F_{m-2e} \le 2(m - 2e) - 2$), iar necunoscutele $(x_{m-2e}, z_{m-2e})$ revin exact în spațiile nemodificate `central_layout()` ($\deg x_{m-2e} \le m - 2e - 2$, $\deg z_{m-2e} \le m - 2e - 1$). Pentru $e = 1$ ($Q \parallel C_m$), $T_2 = \begin{psmallmatrix} Q & 0 \\ \beta & Q \end{psmallmatrix}$ sparge complet obstrucția pe un pas din R12.
2. **Teorema Cortului Pur și a absenței tranziției `noflip -> bad`.** La orice pas de recuperare `noflip` ($r_m > 0$, $Q \nmid C_m$), polinomul $C$ este **invariant**: $C_{m-1} = C_m$. Deoarece $Q \nmid C_m$ și $C_m \ne 0$, rezultă necondiționat că $Q \nmid C_{m-1}$ și $C_{m-1} \ne 0$. Așadar:
   - orice incursiune excepțională este un **cort pur** de lungime exactă $2e$ ($e$ pași `bad` consecutivi urmați imediat de $e$ pași `noflip`, niciodată imbricați/cu vârfuri multiple), factorizând exact $T_{2e} = \begin{psmallmatrix} Q & 0 \\ 0 & 1 \end{psmallmatrix}^e \prod_{j=0}^{e-1} \begin{psmallmatrix} 1 & 0 \\ \beta_j & Q \end{psmallmatrix}$;
   - pentru orice ceas $m$, `noflip[m] == 1` implică necondiționat `bad[m - 1] == 0` și `stop[m - 1] == 0` (inclusiv când $r_m = 1 \to r_{m-1} = 0$, separând corturile printr-un pas regulat).

## 2. Obstrucția exactă de rețea $Q^k$ și falsificarea partițiilor statice

Pentru rețeaua $\mathbb{F}[X]$-liberă $L_k = \{(u, v) \in \mathbb{F}[X]^2 : B_m u + C_m v \equiv 0 \pmod{Q^k}\}$ dotată cu gradul ponderat $w(u, v) = \max(\deg u + 1, \deg v)$, forma redusă Popov/Mahler (`lattice_minima_Lk`, calculată independent de `max_place`) are minimele succesive exacte
$$\mu_1(L_k) = k - r_{m-k}, \qquad \mu_2(L_k) = k + 1 + r_{m-k}, \qquad \mu_1 + \mu_2 = 2k + 1.$$
Un bloc $\det = \lambda Q^k$ cu ieșiri regulat împachetate ($\deg T \le \begin{psmallmatrix} k & k-1 \\ k+1 & k \end{psmallmatrix}$) există **dacă și numai dacă** $r_{m-k} = 0$.

- **Falsificare pe cele 8 suporturi negative vechi (`m = 17, 10, 14, 15, 7, 8, 17, 14`):**
  - Partiția statică impară `(17,16), (15,14), ..., (3,2)`: trece pe cele **4** suporturi cu ceas impar (`17, 15, 7, 17`, $\mu = (2, 3)$, $r_{\text{exit}} = 0$), dar este **falsificată necondiționat** pe cele **4** suporturi cu ceas par (`10, 14, 8, 14`), unde perechea încalecă cortul și are $\mu = (1, 4)$, $r_{\text{exit}} = 1$.
  - Partiția statică pară `(16,15), ..., (4,3)`: simetric, **4/8** trec și **4/8** sunt falsificate ($\mu = (1, 4)$ / $(0, 3)$).
- **Multiplicități mai lungi ($e = 1 \dots 8$):** pe $(X^{17}, Q^e)$, orice $k < 2e$ are $\mu_2(L_k) > k + 1$ (fără bloc echilibrat); minimul bloc echilibrat este $k = 2e$ ($\mu = (2e, 2e+1)$).
- **Toate cele 15 granițe interioare $m_j \in \{2, \dots, 16\}$:** pentru fiecare graniță există martor valid cu $e = 1$ la $m_j + 1$ care produce $r_{m_j} = 1$ și $\mu(L_{17-m_j}) = (16-m_j,\; 19-m_j)$. Prin urmare **nicio** partiție statică cu $k < 16$ fără transport de dezechilibru peste graniță nu poate acoperi toate intrările.

## 3. Construcția reversibilă pe porți și reducerea costului

Combinăm cinci reduceri algebrice exacte (fără oracol de excepții, fără rutare gratuită):
1. **Cifre amânate (`R12/chair/deferred.py`):** 4 vizite per pivot cu turnul de 24 Q (`-2.352 T`, `-12 Q` temporar).
2. **Fuziunea de graniță pe doi pași (`noflip[m] ^ bad[m-1]`):** prin absența tranziției `noflip[m] -> bad[m-1]`, permutările adiacente de la granița dintre ceasul $m$ și $m - 1$ fuzionează într-un singur `cswap` controlat de `noflip[m] ^ bad[m-1]`, atât în coborâre/urcare (`-5.616 T` în `routing`), cât și în centrul pliat (`-2.976 T` în `fold`).
3. **Detecție `stop`/`bad` cu HMR amânat pe 4 vizite:** vizita 1 (`fwd-up`) sare integral `zero_narrow` și `remz` (plătite cu `Z_IF` pe vizita 2), iar biții de calup ai lui `c[2:]` se eliberează cu HMR pe vizitele 0 și 2 (`-5.740 T` în `stop_detect`).
4. **Transpusa biliniară `delta + HMR` și partajarea controalelor în centru:** pe `trans = True` în `masked_x_conv`, un singur `cadd` per cuvânt mascat urmat de `hmr` + `pay_bipartite_hmr` elimină `cadd`-urile din bucla Vandermonde; `bad[m] & u[k] == u[k] ^ nf_u[k]` (cu `nf_u[0] == u[0] ^ bad[m]`, `0 CCX`), `k >= R_nf => u[k]` și `and_bit_hmr` pe 1 CCX reduc `fold` cu `-7.880 T`.
5. **Alocare leneșă a controalelor (`bad`, `noflip`, `u`, cu `noflip[2] = u[0]`):** eliberează lățime pentru calupuri mai mari în `common_pure_tent` (`-3.696 T` în `tails`) păstrând vârful sub `939 Q` (`937 Q`, sau `920 Q` în varianta îngustă).

### Comparație exactă `ExactGateSim` (ambele sensuri, 71 cuvinte)

| Componentă (`CCX`, dus + retur) | `R12/deferred.py` (incomplet) | `R12/neon_regular` ($e \le 8$) | `solve_gates_full` ($e \le 8$) | `solve_gates_e1` ($e \le 1$) |
|---|---:|---:|---:|---:|
| `endpoint + scalar` | 7.032 | 7.032 | 7.032 | 7.032 |
| `digits` | 28.944 | 31.296 | 28.944 | 28.944 |
| `stop_detect` | 3.148 | 14.252 | 8.512 | 8.473 |
| `control_u` | 0 | 448 | 448 | 0 |
| `routing` | 0 | 13.728 | 8.112 | 7.440 |
| `tails` | 50.736 | 78.608 | 74.912 | 57.216 |
| `fold` | 14.616 | 39.472 | 31.592 | 20.424 |
| **Total (`both_T`)** | **104.476** | **184.836** | **159.552** | **129.529** |
| **Vârf fizic (`peak_Q`)** | **877 Q** | **939 Q** | **937 Q** | **904 Q** |
| **Economie vs `neon_regular`** | — | **0** | **-25.284 T (-2 Q)** | **-55.307 T (-35 Q)** |

### Frontiera Pareto după limita de multiplicitate $E_{\max}$ (`VERIFIED_GATES`)

| Varianta (`e_max`) | Vârf `Q` | `both_T` | $\Delta$ vs `deferred.py` | Economie vs `neon_regular` | Falsificat la $e = E_{\max} + 1$ |
|---|---:|---:|---:|---:|---|
| `e_max = 1` (`solve_gates_e1`) | 904 Q | 129.529 | +25.053 T | -55.307 T | Da ($e = 2$) |
| `e_max = 2` | 920 Q | 136.824 | +32.348 T | -48.012 T | Da ($e = 3$) |
| `e_max = 3` | 924 Q | 142.100 | +37.624 T | -42.736 T | Da ($e = 4$) |
| `e_max = 4` | 931 Q | 148.304 | +43.828 T | -36.532 T | Da ($e = 5$) |
| `e_max = 8` (`solve_gates_full_narrow`) | 920 Q | 165.096 | +60.620 T | -19.740 T | Nu (complet) |
| `e_max = 8` (`solve_gates_full`) | 937 Q | 159.552 | +55.076 T | -25.284 T | Nu (complet) |

## 4. Verificări și interfața următoare

- **Cele 8 suporturi negative vechi (2.768 coloane, inclusiv verificarea directă Horner $K(r_i) = q(r_i)^{35} r_i e_i$):** verificate integral pe porți cu `solve_gates_full` (`83.992.192` perechi semn HMR) și `solve_gates_e1` (`53.967.696` perechi), zero erori de valoare, fază sau ancile.
- **Lotul structurat de 74 perechi (1.184 coloane, toate cele 15 ceasuri $m = 17 \dots 3$, toate multiplicitățile $e = 0 \dots 8$, corturi multiple, cort + oprire autentică, cazuri regulate $Q \mid B$):** verificat pe `word_tent_block` pe fiecare cort și pe porți pentru `solve_gates_full` (`937 Q`), `solve_gates_full_narrow` (`920 Q`) și întregul spectru Pareto (`e_max = 1, 2, 3, 4, 8`).
- **Toate cele 103.078 intrări reale ale benchmark-ului (14 istorice, 664 dirijate, 102.400 ponderate, în felii read-only, vârf RSS 111,7 MB):** amprente `D_K`, `canonical`, `input_sha` și `output_sha` identice bit cu bit cu [R12/receipts/deferred.json](../../free_width_arch_12/receipts/deferred.json); **3.127.798.832** perechi semn HMR pentru `solve_gates_full` și **2.009.711.766** pentru `solve_gates_e1`, zero erori, `pending_at_phase = 1.722` toate achitate la retur.
- **Interfața matematică și de cod pentru pasul următor:** [check.py](check.py) exportă drop-in `solve_gates_full(s, w, reverse)`, `solve_gates_full_narrow(s, w, reverse)`, `solve_gates_e1(s, w, reverse)`, `make_pure_tent_solver(e_max, target_q)`, `word_tent_block(b_poly, c_poly, f_poly, m)` și `lattice_minima_Lk(b_poly, c_poly, k)`. Surplusul rămas al nucleului complet (`+55.076 T`, din care `+24.176 T` în `tails` și `+16.976 T` în `fold`) provine preponderent din cozile mascate $P_{\text{hi}}$ și din hărțile liniare controlate ale împachetării cu surplus separat; eliminarea lui necesită o reprezentare comună a celor două rânduri fără măști de coadă (direcția ortogonală `neon_transport`), compusă direct cu fuziunea de graniță `noflip[m] ^ bad[m-1]` și cu `stop_detect` amânat de aici.

## PROJECTED

Nu există integrare cu conversia directă din cele 70 de momente, cu tratarea coerentă a salturilor la extracție sau cu scanarea globală; niciun scor global nou nu este revendicat. `build = false`, `net_saving = null`, `new_score = null`, `full_T = null`, `full_Q = null`.

## Proveniență și reproducere

Primitivele reutilizate read-only (Apache-2.0): `cross`, `pt`, `quad`, `mp`, `g`, `ag`, `dw`, `mark`, `param`, `lift` și hărțile din [R12/chair](../../free_width_arch_12/chair), [R11/max_place](../../free_width_arch_11/max_place/check.py) și [R11/max_pair24](../../free_width_arch_11/max_pair24/check.py). Blocurile simultane $T_{2e}$, reducerea de rețea Popov/Mahler `lattice_minima_Lk`, demonstrațiile de obstrucție și falsificare, fuziunea de graniță `noflip[m] ^ bad[m-1]`, `detect_and_stop_deferred`, `and_bit_hmr`, `masked_x_conv_hmr` (`delta + HMR`), partajarea `bad & u = u ^ nf_u` și alocarea leneșă a controalelor sunt implementări clean-room originale în [check.py](check.py).

Artefacte: [check.py](check.py) · [receipt.json](receipt.json) · [handoff.json](handoff.json). Reproducere din `neon_twostep`, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`.