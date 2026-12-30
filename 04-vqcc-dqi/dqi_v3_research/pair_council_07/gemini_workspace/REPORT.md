<!-- SPDX-License-Identifier: Apache-2.0 -->
# Runda 7 · DQI · `gemini_workspace` · Mecanisme de suprascriere cuantică reversibilă `H → turn` la `Q ≤ 876`

## Rezumat executiv și verdict

Am investigat mecanisme de suprascriere cuantică reversibilă în loc pe întregul traseu `H → turn` ($\mathbb{F}_{4096} \to \mathbb{F}_{64} \to \mathbb{F}_8$) sub plafonul strict $Q \le 876$ (840 de biți de date și cel mult 36 de auxiliari curați), combinând transformări de tip lifting, circuite aritmetice în loc cu HMR verificat, rețele de permutări și eliminări de blocuri.

- **CERTIFIED (exclusiv istoric).** Rămâne doar [arhiva `#76`](../../../dqi_astra76_grandfusion_q889/RESULTS.md) (`306,231705418 B`, $Q = 889$, `325.266,923695 T/shot`, `325.796 T` statice, 0 erori în 307.200 de probe oficiale). **Nu revendicăm niciun scor nou și nu propunem build.**
- **VERIFIED pe porți la lățime completă $Q = 876$ (`r = 35`) și pe 102.400 de grupuri ponderate (`r = 8`).**
  1. **Demonstrator complet pe porți `GF(64) → GF(8)` ($h=6 \leftrightarrow h=9$) în loc, fără coexistența simultană a întregului $D$ cu întregul $F$:**
     - **Lățime completă $r = 35$, $Q = 876$** (840 fire de date $P \parallel L \parallel N$ + exact 36 auxiliari curați; varianta hibridă `u=0` polinom + `u=1..7` frunze sortate rulează la **$Q = 868$**, cu 8 auxiliari liberi): `T_forward = 305.493 T`, `T_inverse = 305.493 T` (`610.986 T` dus-întors; varianta hibridă: `283.029 T` pe sens). Verificat bit cu bit (`X, CX, CCX, CSWAP, HMR, CZ_IF, Z_IF`) pe **256 de cazuri de grad 35** incluzând **toate cele 136 de grupuri reale de grad 35** din [tower6.npy](../../pair_council_06/tmp/tower6.npy) $\to$ [tower9.npy](../../pair_council_06/tmp/tower9.npy), **44 de martori dirijați** (toate 35 în `u=0`, 4 grupe maxime egale `8+8+8+8+3`, 2 grupe maxime egale `8+8`, reziduuri care se anulează, Lagrange $N = Y^{35-k}$, toate multiplicitățile de zero $p = 0 \dots 35$) și **76 de grupuri ponderate extinse**. **Zero erori de valoare, zero erori de restaurare la inversă, `63.088.128` semne HMR verificate cu 0 eșecuri**, și invarianța SHA-256 a jurnalului de porți între loturi.
     - **Lot ponderat complet la $r = 8$ (`peak_anc = 36`, $Q = 228$):** `T_forward = 30.126 T`, `T_inverse = 30.126 T` (`60.252 T` dus-întors), verificat pe **102.400 de grupuri reale $h=6$ ponderate $w_k^2$** (cel mai mare grup nenul pe fiecare shot; maximul observat în toate cele 102.400 de probe este `m = 7`) + **64 de cazuri adversariale** (`3.274.752.000` semne HMR verificate, **0 erori**).
  2. **Primitive aritmetice optime în baza aliniată, verificate pe porți:**
     - Înmulțitor biliniar peste $\mathbb{F}_{64}$ prin interpolare Toom-3 în 5 puncte peste $\mathbb{P}^1(\mathbb{F}_4)$: **`15 CCX`**, `0` auxiliari, `0` HMR (verificat exhaustiv pe toate cele `4.096` de perechi). Înmulțirea $\mathbb{F}_{4096} \times \mathbb{F}_{64}$ se descompune fără suprasarcină în două produse independente: **`30 CCX`**.
     - Inversor peste $\mathbb{F}_{64}$ prin norma $\mathbb{F}_{64}/\mathbb{F}_8$ ($x^{-1} = \bar{x} \cdot (a^2 + ab + \nu b^2)^{-1}$): **`21 CCX`**, `7` auxiliari de vârf, `9` HMR cu dezcalculare de grad $\le 2$ la `0 T` (verificat exhaustiv pe toate cele `64` de elemente, inclusiv $0 \mapsto 0$).
     - Scalare în loc $\mathbb{F}_{4096} \times \mathbb{F}_{64}$ cu HMR: **`72 CCX`** pe sens (`13` auxiliari de vârf, `30` HMR, verificat dus-întors pe `2.048` de perechi).
- **VERIFIED pe cuvinte (obstrucție de ridicare și Half-GCD în 70 de cuvinte).**
  1. **Teorema 1 (Obstrucția pe jumătăți aliniate $D = D_0 + \gamma D_1$):** contraexemple finite explicite la $r = 2$ și $r = 35$ demonstrează că nici suprascrierea $D_1 \to F$ păstrând $D_0$, nici $D_0 \to F$ păstrând $D_1$ nu sunt injective (prima este 2-la-1 pe perechi fără coliziuni; a doua colapsează pe orice coliziune $u_1 = u_2$).
  2. **Half-GCD prin ridicare în exact 70 de cuvinte (`H: S[0..69] ↔ (N, D)`):** am descoperit **forfecarea Möbius involutivă în caracteristica 2**, $f_A(H) = H / (1 + A H)$ ($f_A(f_A(H)) = H$ chiar și când $H(0) = 0$), care elimină stocarea cofactorilor $(P_1, Q_1)$ alături de jumătatea înaltă $H$. Verificat exact dus și întors în 70 de cuvinte pe **`494 / 512`** probe reale din `inputs()[:102440]` (100% din toate probele cu $k \ge 18$: 472 ponderate + 22 dirijate), însoțit de **contraexemplul explicit de salt peste tăietură** la $k = 35$ ($S_0 = \dots = S_{17} = 0, S_{18} = 1$, toate $g_x \neq 0$).
- **PROJECTED (buget și ziduri rămase deschise).** Plafonul global după coada verificată de `65.381 T` la $Q = 876$ este **`< 251.855,432078 T`** dus-întors (`< 125.927 T` pe sens simetric) pentru **întregul** bloc `H + (0→6) + (6→9)`. Rezultatele noastre arată cantitativ:
  1. Demonstratorul verificat `GF(64) → GF(8)` la $r = 35$ costă `305.493 T` pe sens (și extinderea multi-grup pe 35 de sloturi cu limite cuantice de grup printr-un cursor $t = 0\dots 34$ ar multiplica costul, depășind plafonul).
  2. Extrapolarea directă a decojirii punct-cu-punct la $\mathbb{F}_{4096} \to \mathbb{F}_{64}$ (4.032 puncte) este necompetitivă (`> 4M T`).
  3. Pentru `H`, trecerea de la $O(n^3)$ (`bridge.py`: `3.215.440 T`) la ridicarea Half-GCD în 70 de cuvinte proiectează **`~46.200 T` aritmetică** pe ramura normală (`~1.100` produse $\mathbb{F}_{4096}$), însă fuziunea reversibilă $2\times 2$ în loc, tratarea salturilor nenormale peste tăieturi și controlul recursiv Karatsuba în 36 de auxiliari rămân necompilate.

---

## 1. Surse primare din literatură și cum au fost folosite

Toate construcțiile, obstrucțiile și modelele de spațiu-timp se bazează pe următoarele surse primare verificate:

1. **I. Daubechies, W. Sweldens (1998)**, *"Factoring Wavelet Transforms into Lifting Steps"*, *Journal of Fourier Analysis and Applications*, Vol. 4, Nr. 3, pp. 245–269.
   - **Rol:** factorizarea transformărilor polinomiale în pași elementari triunghiulari de ridicare (lifting) invertibili în loc fără tampoane auxiliare; stă la baza descompunerii noastre în 4 pași a înmulțirii modulare $(Y + c_j) R(Y) \bmod D_0(Y)$ și a forfecărilor Feistel din Half-GCD.
2. **P. Giorgi, B. Grenet, D. S. Roche (2020)**, *"Fast In-place Algorithms for Polynomial Operations: Division, Evaluation, Interpolation"*, *Proc. ISSAC '20*, ACM, pp. 210–217 (`arXiv:2002.10304`, DOI `10.1145/3373207.3404061`); și **J.-G. Dumas, B. Grenet (2024)**, *"In-place fast polynomial modular remainder"*, *Proc. ISSAC '24*.
   - **Rol:** paradigma împărțirii euclidiene și a restului modular în loc fără alocarea unui tampon suplimentar de cât; folosită direct în Sub-pasul II.1 ($N = Q_N D_0 + R_N$ în ordine descrescătoare fără offset cuantic) și în analiza limitei de spațiu pentru `H`.
3. **D. S. Roche (2009)**, *"Space- and Time-Efficient Polynomial Multiplication"*, *Proc. ISSAC '09*; și **D. Harvey, D. S. Roche (2010)**, *"An in-place truncated Fourier transform and applications to polynomial multiplication"*, *Proc. ISSAC '10*.
   - **Rol:** înmulțire polinomială în spațiu $O(\log n)$ / $O(1)$ auxiliar pentru proiecțiile de cost ale ridicării Half-GCD în 36 de auxiliari.
4. **R. P. Brent, F. G. Gustavson, D. Y. Y. Yun (1980)**, *"Fast Solution of Toeplitz Systems of Equations and Computation of Padé Approximants"*, *Journal of Algorithms*, Vol. 1, Nr. 3, pp. 259–295; **J. L. Massey (1969)**, *"Shift-register synthesis and BCH decoding"*, *IEEE Trans. Inform. Theory*; și **Y. Sugiyama, M. Kasahara, S. Hirasawa, T. Namekawa (1975)**, *"A method for solving key equation for decoding Goppa codes"*, *Information and Control*.
   - **Rol:** ecuația cheie Padé/Hankel pentru $H$, recurența Half-GCD și condiția de normalitate a minorilor Hankel la tăieturile diadice (verificate în `hgcd_lifting.py`).
5. **D. G. Cantor (1989)**, *"On arithmetical algorithms over finite fields"*, *Journal of Combinatorial Theory, Series A*, Vol. 50, Nr. 2, pp. 285–300; și **S. Gao, T. Mateer (2010)**, *"Additive Fast Fourier Transforms over Finite Fields"*, *IEEE Trans. Inform. Theory*, Vol. 56, Nr. 12, pp. 6265–6272.
   - **Rol:** proiecții Artin–Schreier în turnul de subcorpuri binare $\mathbb{F}_{4096} \supset \mathbb{F}_{64} \supset \mathbb{F}_8$ și interpolarea Toom-3 peste $\mathbb{F}_4 \subset \mathbb{F}_{64}$ (15 CCX).
6. **A. Bostan, G. Lecerf, É. Schost (2003)**, *"Tellegen's Principle into Practice"*, *Proc. ISSAC '03*, ACM, pp. 37–44.
   - **Rol:** produsul de mijloc / transpusa evaluării în relația $(N, D) \leftrightarrow S_0 \dots S_{69}$ și analiza lui `transpose_plan` din R5.
7. **A. Waksman (1968)**, *"A Permutation Network"*, *Journal of the ACM*, Vol. 15, Nr. 1, pp. 159–163; și **K. E. Batcher (1968)**, *"Sorting networks and their applications"*, *Proc. AFIPS SJCC*, pp. 307–314.
   - **Rol:** rețele de permutări controlate în loc (Faza II.2 și Faza IIIa: inversarea simultană a două segmente de lungime cuantică printr-o singură rotație ciclică pe 6 straturi de `CSWAP`).
8. **C. Jones (2013)**, *"Low-overhead constructions for the fault-tolerant Toffoli gate"*, *Physical Review A*, Vol. 87, Nr. 2, 022328; și **C. Gidney (2018)**, *"Halving the cost of quantum addition"*, *Quantum*, Vol. 2, p. 74.
   - **Rol:** calcul-dezcalcul AND temporar (`1 CCX` calcul, `0 T` dezcalcul prin `HMR` + `CZ_IF`/`Z_IF`), aplicat sistematic în `inv64_xor`, `scale_12x6_inplace`, `ctrl_inc` și blocurile de prefix `iter_eq_const_bits`.
9. **S. P. Jordan, N. Shutty, M. Wootters, A. Zalcman, A. Schmidhuber, R. King, S. V. Isakov, T. Khattar, R. Babbush (2024)**, *"Optimization by Decoded Quantum Interferometry"*, *Nature*, Vol. 646, pp. 831–836 (`arXiv:2408.08292`).
   - **Rol:** formularea decodorului cuantic reversibil Reed–Solomon la distanță mărginită din DQI.

---

## 2. Obstrucții de memorie și Teorema 1 (de ce ridicarea naivă pe jumătăți eșuează)

În Runda 6, [OBSTRUCTION.md](../../pair_council_06/chair/OBSTRUCTION.md) a demonstrat că nu se pot elibera 210 biți reținând câte o funcție individuală $f_i(D_i)$ de 6 biți pe fiecare coeficient al lui $D$. O alternativă naturală în baza aliniată $K = B \oplus \gamma B$ este descompunerea globală $D(X) = D_0(X) + \gamma D_1(X)$ ($D_0$ monic de grad $r$, $\deg D_1 < r$, câte $r \cdot w$ biți fiecare) și încercarea de a suprascrie direct una dintre jumătăți prin polinomul proiectat $F(Z) = \prod(Z + u_i) \in B[Z]$ într-un singur pas de ridicare.

**Teorema 1 (VERIFIED prin contraexemple finite în [hgcd_lifting.py](hgcd_lifting.py)).** *În ambele extensii $\mathbb{F}_{4096}/\mathbb{F}_{64}$ și $\mathbb{F}_{64}/\mathbb{F}_8$, nici aplicația $D \mapsto (D_0, F)$, nici aplicația $D \mapsto (D_1, F)$ nu sunt injective pe domeniul promis.*

1. **Eșecul lui $(D_0, F)$ (neinjectivitate 2-la-1 fără coliziuni):** Pentru $x_1 = v_1 + \gamma u_1$ și $x_2 = v_2 + \gamma u_2$ cu $u_1 \neq u_2$ și $v_1 \neq v_2$, intervertirea $v_1 \leftrightarrow v_2$ lasă invariante $F(Z) = (Z+u_1)(Z+u_2)$, $D_{0,1} = v_1+v_2$ și $D_{0,0} = v_1v_2 + \nu u_1u_2$, dar modifică $D_{1,0} = v_1 u_2 + v_2 u_1 + \delta u_1 u_2$ cu $(v_1+v_2)(u_1+u_2) \neq 0$. La $r=35$ cu 33 de zerouri de umplere: `xA = [932, 1808]` și `xB = [1187, 23]` (în baza `0x1053`) dau $D_0$ și $F$ identice, dar $D_{1,33}$ diferă (`7` vs `6`). În $\mathbb{F}_{64}/\mathbb{F}_8$ la $r=2$: perechile în coordonate turn `(10, 21)` și `(13, 18)` au $(D_0, F)$ identic și $D_1$ distinct.
2. **Eșecul lui $(D_1, F)$ (colaps pe coliziuni):** Pentru $u_1 = u_2 = u$, $D_1$ depinde doar de $v_1 + v_2$ (pierzând complet $v_1 v_2$). La $r=35$: `yA = [13, 933]` și `yB = [1186, 1802]` au $(D_1, F)$ identice și $D_{0,33}$ distinct (`8` vs `11`).

**Principiul de suficiență pentru suprascrierea în loc la $Q \le 876$.** Fără a co-stoca întregul $D$ și întregul $F$, o suprascriere reversibilă pe 840 de biți cu cel mult 36 de auxiliari curați necesită fie (a) forfecări bipartide fără reacție pe blocul țintă, fie (b) un **invariant compact $I$ de lățime $|I| \le 36$ biți** care eliberează progresiv câte un cuvânt din sursa $D$ la `0` înainte de a scrie eticheta/coeficientul de turn în exact acel slot eliberat. Circuitul din Secțiunea 3 realizează exact mecanismul (b).

---

## 3. Schema pe registre numite la $Q \le 876$ și demonstratorul verificat pe porți (`GF(64) → GF(8)`)

### 3.1 Harta registrelor numite (la lățime completă $r = 35$, exact $840 + 36 = 876$ qubiți)

| Registru | Biți ($r=35$) | Rol inițial ($h=6$) | Rol intermediar (după Fazele I–II) | Rol final ($h=9$) | Orientare |
|---|---:|---|---|---|---|
| `P[0..34]` | 210 | Prefix $h=6$ repetat | Neschimbat (`0` porți) | Prefix $h=6$ repetat | Invariantă |
| `L[0..34]` | 210 | Coef. $D(Y) \in \mathbb{F}_{64}$ | `Ld[0..m0-1]=D_0`, `Ld[m0..34]=c` | `u \|\| d_local` ($u \in \mathbb{F}_8, d \in \mathbb{F}_8$) | Cresc. $\to$ Desc. (0 porți) $\to$ Cresc. |
| `N[0..34]` | 420 | Coef. $N(Y) \in \mathbb{F}_{4096}$ | `Nd[0..m0-1]=N_0`, `Nd[m0..34]=g` | `n_local` ($\mathbb{F}_{4096}$) | Cresc. $\to$ Desc. (0 porți) $\to$ Cresc. |
| `S_cnt` | 6 | `0` | $s = 35 - m_0 \in [0..35]$ (nr. rădăcini $u \ge 1$) | **`0`** (șters din $\sum [u_i \neq 0]$) | Contor binar 6 biți |
| `Scratch` | $\le 30$ | `0` | `hit`, `act`, `en_R`, `Y_eff`, `Y_inv`, lanțuri AND/HMR | **`0`** (toți 36 restaurați) | Alocare stivă `ExactGateSim` |

### 3.2 Traseul complet de suprascriere (sursă ștearsă, orientare, controale)

Toate etapele sunt implementate și simulate la nivel de bit în [peel_circuit.py](peel_circuit.py) și [gf64_ops.py](gf64_ops.py):

| Fază | Sursa care se șterge / suprascrie | Orientare | Controale și auxiliari de vârf | Cost VERIFIED ($r=35$) | Cost VERIFIED ($r=8$) |
|---|---|---|---|---:|---:|
| **Faza I** (`phase1_peel_D`) | Pentru fiecare $c = 8\dots 63$ ($c \in \mathbb{F}_{64}\setminus\mathbb{F}_8$), împărțirea sintetică exactă în loc șterge ultimul cuvânt activ `Ld[r-1-s]` la `000000` când $D_{\text{rem}}(c)=0$; apoi scrie eticheta $c=(u\parallel v)$ în slotul eliberat și incrementează `S_cnt`. `N` rămâne complet neatins. | `Ld` descrescător ($i=0\dots r-1$ la dus; invers $r-1\dots 0$); $c$ crescător $8\dots 63$ $\Rightarrow$ etichetele aterizează descrescător în `Ld[m0..r-1]`. | `S_cnt` (6), `hit` (1), `act` (1), blocuri partajate pe 4 sloturi `iter_eq_const_bits` (5), `ctrl_eq_const_xor` (5). Vârf: **18 auxiliari** (`Q=858`). | `78.288 T` (`51.408` HMR) | `16.688 T` (`10.976` HMR) |
| **Faza II** (`phase2_lift_N`) | **II.1** Împărțire euclidiană în loc a lui `Nd` la $D_0 \in \mathbb{F}_8[Y]$ (`Nd[0..s-1] ← Q_N`, `Nd[s..r-1] ← R_N`, `24 CCX`/pereche). **II.2** Rotație ciclică stânga a lui `Nd` cu `S_cnt` (aliniere `R_N` cu `D_0`, `Q_N` cu `c`). **II.3** Conversie Monom descrescător $\to$ Newton hibrid $\widetilde{B}_k = D_0 \prod_{i=k+1}^{r-1}(Y+c_i)$ pe `Nd[m0..r-1]`. **II.4** Ridicare Newton hibrid $\leftrightarrow$ fracții parțiale `(N_0, g)`: scalare Newton cu `scale_12x6_inplace` (`72 CCX` HMR) + înmulțire/împărțire modulară $(Y+c_j) R \bmod D_0$ în 4 pași de ridicare Horner fără niciun tampon polinomial suplimentar. | `Nd`, `Ld` descrescător; la split $j = 0 \dots r-1$ (la merge $j = r-1 \dots 0$); buclele restului restrânse strict la $i < j$ (zero coliziuni de fire). | `S_cnt` (6), `j_ok` (1), `m0_nz` (1), `en_R` (1), `Y_eff` (6), `scale_12x6_inplace` (13). Vârf: **28 auxiliari** (`Q=868`). | `200.754 T` (`59.393` HMR) | `9.350 T` (`2.710` HMR) |
| **Faza IIIa** (`phase3a_align_clear`) | Relabelare statică (`0` porți) `Ld → L`, `Nd → N` (inversare totală) + **o singură rotație ciclică stânga cu `S_cnt`** pe `L` și `N`: inversează simultan `[0..m0-1]` și `[m0..r-1]` din descrescător în crescător. Șterge `S_cnt` la `0` prin decrementare controlată de $[L[i][3:6] \neq 0]$. | De la descrescător la crescător canonic R6; toate zerourile de umplere rămân în `u=0` la `[0..m0-1]`. | `S_cnt` (6), `nz` (1), `ctrl_inc` HMR (5). Vârf: **12 auxiliari** (`Q=852`). | `3.987 T` (`245` HMR) | `362 T` (`40` HMR) |
| **Faza IIIb** (`phase3b_h9_merge_nz`) | Fuziune `Tower` (`newton8 → mono8 → labels8`, stil R6 `roll.py`) păzită de $u \neq 0$: lasă grupul `u=0` neatins (deja în forma exactă $h=9$) și convertește frunzele sortate $u \in \{1..7\}$ în polinoamele locale exacte $h=9$. | Crescător pe `[0..r-1]`. | `S_cnt` deja eliberat (`0`); `eq` fereastră de 6 biți + `h0` (1) + `out_bits` (7) + `z` (21) + 1 AND = exact **36 auxiliari** (`Q=876`). | `22.464 T` (`12.173` HMR) | `3.726 T` (`2.264` HMR) |
| **Total ($h=6 \leftrightarrow h=9$)** | **Suprascriere completă `L, N` ($630$ biți modificați în loc, `P` neatins)** | **Simetric dus-întors exact** | **Vârf exact $Q = 876$** (hibrid fără IIIb: **$Q = 868$**) | **`305.493 T`/sens** (`610.986 T` dus-întors) | **`30.126 T`/sens** (`60.252 T` dus-întors) |

#### Identitatea de ridicare Horner în 4 pași pentru $(Y + c_j) R(Y) \bmod D_0(Y)$ (Faza II.4)
Fie $D_0(Y) = (Y + c_j) H_0(Y) + D_0(c_j)$ (calculată în loc pe `Ld[0..m0-1]` și restaurată la final), cu $D_0(c_j) \neq 0$ garantat deoarece toate rădăcinile lui $D_0$ sunt în $\mathbb{F}_8$ (inclusiv zerourile repetate $Y^p$), iar $c_j \in \mathbb{F}_{64} \setminus \mathbb{F}_8$. Scriind $R(Y) = r_0 Y^{m_0-1} + \dots + r_{m_0-1}$ (`r_0` stând la slotul fix `Nd[0]`):
$$(Y + c_j) R(Y) + r_0 D_0(Y) = (Y + c_j)\underbrace{\big(R(Y) + r_0 H_0(Y)\big)}_{\deg \le m_0 - 2,\text{ în } \texttt{Nd[1..m0-1]}} + r_0 D_0(c_j).$$
Termenul dominant $r_0 Y^{m_0-1}$ se anulează exact în $R + r_0 H_0$, lăsând `Nd[0] = r_0` intact pentru scalarea în loc $r_0 \leftarrow r_0 D_0(c_j)$ (`72 CCX` HMR), urmată de deplasarea ciclică stânga pe `Nd[0..m0-1]` și forfecarea bidiagonală cu $c_j$. Inversa (împărțirea modulară la $(Y+c_j)$) execută exact aceiași 4 pași în ordine inversă cu $D_0(c_j)^{-1}$, cu **zero** registre polinomiale auxiliare, funcționând uniform de la $m_0 = 1$ la $m_0 = 35$.

### 3.3 Rezultate VERIFIED ale suitelor pe porți ([receipt.json](receipt.json))

- **Primitive (`Suite 1`):**
  - `mul64_toom3_gf4`: `15 T`, `0` auxiliari, `0` HMR — `4.096 / 4.096` perechi exacte.
  - `inv64_gf8_norm`: `21 T`, `7` auxiliari, `9` HMR — `64 / 64` elemente exacte, `0` erori HMR.
  - `scale_12x6_inplace_HMR`: `72 T` pe sens (`144 T` dus-întors), `13` auxiliari, `30` HMR/sens — `2.048` perechi exacte, `0` erori HMR.
- **Demonstrator `r = 8` (`Suite 2`):**
  - `64` cazuri adversariale (toate în `u=0`, toate în `u=7`, toate în `u=1` cu `v=0`, două grupe maxime egale `4+4`, reziduuri care se anulează $\sum g = 0$, Lagrange $N = Y^{8-k}$, toate multiplicitățile $p = 0\dots 8$, toate 8 clasele de mărime 1, toate `v=0` pe $u=0\dots 7$) + **`102.400` grupuri reale ponderate $h=6$** din [tower6.npy](../../pair_council_06/tmp/tower6.npy) (verificat SHA-256 `0437e5fd...01e8`) $\leftrightarrow$ [tower9.npy](../../pair_council_06/tmp/tower9.npy) (`356435b0...4599`).
  - Histograma dimensiunii celui mai mare grup $h=6$ cu prefix nenul pe cele `102.400` de probe ponderate: `m=1: 47`, `m=2: 44.478`, `m=3: 49.875`, `m=4: 7.367`, `m=5: 599`, `m=6: 32`, `m=7: 2` (`max = 7`).
  - `T_forward = 30.126 T`, `T_inverse = 30.126 T`, `peak_anc = 36`, **`3.274.752.000` semne HMR verificate**, `0` erori de valoare, `0` erori de restaurare, `0` semne HMR neplătite. Amprente jurnal: dus `9a508034...e69c`, întors `1b79df98...b691`.
- **Demonstrator la lățime completă `r = 35`, $Q = 876$ (`Suite 3`):**
  - `256` cazuri complete: **toate cele `136` de grupuri reale de grad 35** din `tower6.npy → tower9.npy` + `44` martori adversari de grad 35 (`4×8+3` la `m_0=0`, `2×8` + 19 zerouri, `3×8` incluzând `u=0`, reziduuri care se anulează pe fiecare grupă, Lagrange $N = 1$ și $N = Y^{15}$, toate cele 36 de multiplicități de zero $p = 0\dots 35$) + `76` grupuri ponderate extinse la `r = 35`.
  - Contract exact $h=6 \leftrightarrow h=9$: `T_forward = 305.493 T`, `T_inverse = 305.493 T`, **$Q = 876$**, `63.088.128` semne HMR verificate, `0` erori. Amprente jurnal: dus `349b0d6a...cc02`, întors `a06e5965...737e` (invarianță pe 64 vs 256 benzi verificată).
  - Varianta hibridă (fără Faza IIIb — frunze gata de fază pentru $u \ge 1$, polinom pentru $u = 0$): `T_forward = 283.029 T`, `T_inverse = 283.029 T`, **$Q = 868$**, `0` erori de restaurare.

---

## 4. Cuplarea cu `H`: Half-GCD prin ridicare în 70 de cuvinte și bariera `O(n³)`

### 4.1 De ce `bridge.py` (R5) costă `3.215.440 T` și cum rupe ridicarea bariera $O(n^3)$

Analiza exactă a programului reversibil `bridge.py` (`Q = 876`, `0` HMR) arată că **~2,1M T** (`~50.000` produse $\mathbb{F}_{4096}$) provin din inversarea repetată a întregii serii rămase $1/c(z) = c^3 \cdot c^5 \cdot c^{17}$ la fiecare pas $n = 35 \dots 1$, cu calcul și dezcalcul dublu (`delta(False)` + `delta(True)`). Chiar înlocuind `scale` (`120 T` $\to$ `42 T` HMR) și folosind Karatsuba la fiecare pas, 35 de inversări secvențiale de lungime $2n$ rămân **PROJECTED $\ge 420.000\text{ T}$** pe sens — peste bugetul total de `125.927 T`/sens.

### 4.2 Forfecarea Möbius involutivă în caracteristica 2 (VERIFIED pe cuvinte în 70 de cuvinte)

În [hgcd_lifting.py](hgcd_lifting.py) împărțim registrul de `70` de cuvinte (`840` biți) în `L = S[0..35]` (36 cuvinte, $m = 18$) și `H = S[36..69]` (34 cuvinte, $r = 17$). Când tăietura $m = 18$ este normală ($\gcd(N_1, D_1) = 1$, ordinul Padé al lui $N_1/D_1$ egal cu $2m = 36$), perechea penultimă $(P_1, Q_1)$ care satisface identitatea Bézout $Q_1 N_1 + P_1 D_1 = z^{2m-2}$ este **unic determinată exclusiv de $L = (N_1, D_1)$** — nu trebuie stocată alături de `H`.

1. **Pasul 1 (recursie pe `L`):** suprascrie `S[0..35]` în loc prin `(N_1[0..17], D_1[1..18])` (36 cuvinte; `H` neatins).
2. **Pasul 2 (forfecare Feistel pe `H`):** `H ← H ⊕ [N_1/D_1]_{36..69}` (depinde doar de `L`; involuție în $\operatorname{char} 2$).
3. **Pasul 3 (înmulțire unitriunghiulară Toeplitz pe `H`):** `H ← D_1(z)^2 · H mod z^34` (`D_1^2` este Frobenius pur, `0 T`, cu termen constant 1).
4. **Pasul 4 (forfecare Möbius involutivă pe `H`):** punând $A(z) = z^2 Q_1(z)/D_1(z)$ ($A(0) = 0$),
   $$F_{\text{mid}}(z) = f_A(H) := \frac{H(z)}{1 + A(z) H(z)} \pmod{z^{34}}, \qquad f_A\big(f_A(H)\big) = \frac{H}{1 + A H + A H} = H.$$
   Numitorul $1 + A H$ are **întotdeauna termenul constant $1$**, deci transformarea este **involutivă și bine definită chiar și când $H(0) = 0$** (salt arbitrar imediat după tăietura $m$).
5. **Pasul 5 (recursie pe `H`):** suprascrie `F_mid` (34 cuvinte) prin `(N_2[0..16], D_2[1..17])`.
6. **Pasul 6 (fuziune $2 \times 2$):** $(N, D) = (N_1 D_2 + z^2 P_1 N_2,\; D_1 D_2 + z^2 Q_1 N_2)$.

**Verificare și contraexemplu explicit (`Suite 1`):**
- Pe `512` probe reale din `inputs()[:102440]` (`472` ponderate + toate `40` dirijate), **toate cele `494` de probe cu $k \ge 18$** (100% din cele `472` ponderate și `22/22` dirijate cu $k \ge 18$) au trecut exact atât la dus cât și la inversa strictă în 70 de cuvinte (`0` erori; 1 caz cu `zero_tail` la $k = 18$). Singurele `18` cazuri nenormale au fost cele cu $k < 18$ din lotul dirijat.
- **Contraexemplu de salt peste tăietură la $k = 35$:** pentru $x_i = 1 \dots 35$ și $g_i = x_i^{16} / D'(x_i) \neq 0$ (corespunzător $N(X) = X^{16}$), toate $g_i$ sunt nenule, $D$ este fără pătrate, dar $S_0 = \dots = S_{17} = 0$ și $S_{18} = 1$; algoritmul detectează corect `non_normal_pade_order_lt_2m`, arătând că un circuit cuantic fix Half-GCD trebuie să trateze explicit salturile peste tăieturi diadice (de ex. prin detectarea/deplasarea gradelor anormale).
- **Cost PROJECTED (necompilat):** recurența $M(n) = 2M(n/2) + 5\cdot\text{Mul}(n)$ dă ~`1.100` produse $\mathbb{F}_{4096}$ (`~46.200 T` aritmetică la `42 T`/produs), dar fuziunea $2\times 2$ în loc fără tampon de cofactori, tratarea salturilor nenormale și controlul recursiv Karatsuba în 36 de auxiliari rămân **costuri nerezolvate** (neincluse într-un scor).

---

## 5. Comparație cu plafonul de buget și pași următori recomandați

| Componentă | Statut | `T` pe sens | `T` dus-întors | `Q` | Observații critice |
|---|---|---:|---:|---:|---|
| Coada $h=9 \to \text{fază} \to h=9$ (R6 `end_tower`) | **VERIFIED** | — | `65.381` | `876` | Baza comună de comparație |
| **Buget rămas pentru `H + (0→6) + (6→9)`** | **PROJECTED** | `< 125.927` | `< 251.855,432` | `876` | Plafon strict la 0 erori |
| R5 `bridge.py` (`H` singur) | **PROJECTED** | `3.215.440` | `6.430.880` | `876` | Bârfă $O(n^3)$ în `power` |
| Half-GCD 70 cuvinte (ramura normală, aritmetică) | **PROJECTED** | `~46.200` + nerez. | `~92.400` + nerez. | `876`? | Lipsesc: fuziune $2\times 2$ în loc, salturi nenormale, control Karatsuba |
| `GF(64)→GF(8)` demonstrator `r=8` (102.400 ponderate) | **VERIFIED** | `30.126` | `60.252` | `228` (36 anc.) | Grup unic $m \le 8$, 0 erori, `3,27B` HMR |
| `GF(64)→GF(8)` demonstrator `r=35` (lățime completă) | **VERIFIED** | `305.493` (`283.029` hibrid) | `610.986` (`566.058` hibrid) | **`876`** (`868` hibrid) | Grup unic $r=35$, 0 erori, `63,1M` HMR; depășește plafonul global |
| `GF(4096)→GF(64)` (`h=0→6`) în `Q=876` | **DESCHIS** | `null` | `null` | `876` | Decojirea pe 4.032 puncte e prea scumpă; necesită schemă algebrică sub-liniară în $q$ |

**Concluzie constructivă pentru Consiliul 7:** Am demonstrat constructiv la nivel de porți, cu inversă exactă și toate semnele HMR verificate, că suprascrierea reversibilă `GF(64) → GF(8)` este realizabilă strict în $Q \le 876$ (`Q = 868` hibrid, `Q = 876` contract exact $h=9$) fără a co-stoca $D$ și $F$ simultan și ocolind obstrucția pe coeficienți din R6. Totuși, decojirea punct-cu-punct peste $q-8$ elemente nu atinge bugetul de `< 125.927 T`/sens (nici nu scalează la $q=64$). Următoarea direcție esențială este înlocuirea celor 56 de decojiri de puncte printr-o **eliminare de bloc pe cosete** (7 cosete la $q=8$, respectiv o descompunere pe subcorpuri/norme cu păstrarea fibrei în loc la $q=64$) cuplată cu **fuziunea $2\times 2$ în loc** pentru ridicarea Half-GCD a lui `H`.

---

## 6. Reproducere

Din Windows PowerShell (cu prefixul obligatoriu al rundei; în Windows PowerShell 5.1 se apelează `SetEnvironmentVariable` pentru a păstra `CUDA_VISIBLE_DEVICES=""` ca șir vid în loc de variabilă ștearsă; în PowerShell 7.5+ prefixul direct este suficient):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\gemini_workspace'
$env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
```

Rezultatul verificat al rulării complete ([receipt.json](receipt.json)): `GUARD peak_RSS_bytes 103354368` (`103,4 MB < 400 MB`), `time_s 77.535`. Fișiere sursă și amprente SHA-256:
- [gf64_ops.py](gf64_ops.py): `c247dfbe0ed17eb4eedd623df4da55690fa2f98912f4595f74a2ea6c9becfdcf`
- [hgcd_lifting.py](hgcd_lifting.py): `6c3239c3bc59f82f6b3be3dc47603080cac11568392d2ef25c73c0f681d24847`
- [peel_circuit.py](peel_circuit.py): `f6cd550f10cdd35d10fdb47ba5051fb9395f8a4c6891b367c9338ebc5a4abaf9`
- [check.py](check.py): `aedf0ffe46f5d3ff98536e729a28b8c7acee862206e9113cebf6bbe6d86a84b8`
