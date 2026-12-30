<!-- SPDX-License-Identifier: Apache-2.0 -->
# Runda 6 · Gemini Phase · Polinoame de interpolare, forme liniare pe numărătorii copiilor și punte verificată la adâncimea 11

## Rezumat executiv și verdict

Am studiat dacă ultimele $s \in \{1, 2, 3, 4\}$ niveluri ale arborelui de fracții pe prefixe (`TREE.md`, adâncimi $h = 12 - s \in \{11, 10, 9, 8\}$) pot fi ocolite prin evaluarea fazei celor 4.095 de măști clasice independente printr-o formă liniară aplicată direct pe numărătorii copiilor $(N_p, D_p)$, incluzând integral prețul cuantic de acces la date fără ramificare clasică după grad sau prefix.

- **VERIFIED (algebră, ranguri și circuit binar complet, dovezi locale limitate).**
  1. **Identitatea exactă de interpolare și reziduuri (pentru $s = 1, 2, 3, 4$):** pe fiecare fereastră afină $\mathcal{W}_p = c_p + V_s$ de mărime $M = 2^s$, faza fiecărui nod copil $(N_p, D_p)$ — **inclusiv nodul $p = 0$ cu umplere arbitrară $X^m$** — satisface exact
     $$\phi_p = \operatorname{Tr}\!\left(\sum_{t=0}^{2^s-1} \mu_{p,t}\hat{n}_{p,t}\right) = \operatorname{Tr}\!\left(\sum_{j=0}^{2^s-1} a_{p,j} M_{p,j}\right) = \operatorname{Tr}\!\left(\sum_{k=0}^{r_p-1} \Lambda_k(p,\Delta_p) N_{p,k}\right),$$
     unde $\widehat{N}_p(X) = \left[L_s(X)\,N_p(X)/D_p(X)\right]_{\ge 0}$ nu folosește $c_p$ în cât, iar recurența Laurent $M_{p,j} = n_j + \sum_{i=1}^j d_i M_{p,j-i}$ este complet oarbă la gradul $r_p$ și la multiplicitatea zerourilor $m$. Transformarea băncii clasice de 49.152 de biți $\tilde{c}_x \leftrightarrow \mu_{p,t} \leftrightarrow a_{p,j}$ este liniară inversabilă peste $\mathbb{F}_{2^{12}}$ (`0 T`, exclusiv `BIT_INVERT_IF`). Verificat cu **0 erori** pe toate cele **102.400 de probe ponderate $w_k^2$ + 40 dirijate comune + 114 dirijate suplimentare = 102.554 de cazuri** la toate cele patru adâncimi $h = 11, 10, 9, 8$.
  2. **Excludere îngustă (zidul de acces la date și lățime pentru evitarea ultimelor $s$ scindări prin forme liniare directe):**
     - **Umflarea exactă a tabelelor pe numărători bruti ne-translați:** coeficienții $\Lambda_k(p, \Delta)$ amestecă puterile prefixului $c_p^0, \dots, c_p^{2^s-1}$ în măștile clasice și au rang exact peste $\mathbb{F}_{2^{12}}$ egal cu $\binom{2^s+1}{2} \in \{1, 3, 10, 36, 136\}$ pentru $s = 0, 1, 2, 3, 4$ (factori de umflare $1\times, 1{,}5\times, 2{,}5\times, 4{,}5\times, 8{,}5\times$), respectiv rang peste $\mathbb{F}_2$ egal cu $\min(2^{12-s}, 12\binom{2^s+1}{2}) \in \{12, 36, 120, 432, 256\}$ (**saturând toate cele 256 de funcții binare ale prefixului de 8 biți la $s = 4$**).
     - **Legea de conservare CZ-biliniară și zidul frontierei de 851 de biți:** chiar după eliminarea umflării tabelelor (prin translația $Y = X + c_p$ și ridicarea $(N_p, D_p) \mapsto \widehat{n}_p(Y)$ de $12\cdot 2^s$ biți), accesul CZ-biliniar pe un nod cu $h_L$ biți joși pe auxiliari curați costă $T_{\text{acces/nod}}(s, h_L) = 12\cdot 2^{12-h_L} + 2^{h_L} + 2^{12-s-h_L} - 12\cdot 2^s + s - 14$, unde termenul dominant $12\cdot 2^{12-h_L}$ este **invariant în $s$**, iar numărul maxim de noduri ocupate rămâne $b_{\max} = \min(35, 2^{12-s}) = 35$ (atins efectiv în lotul ponderat $w_k^2$ de 1.272 ori la $h=8$ și de 10.540 ori la $h=11$). Direct pe codarea canonică de 851 de biți la $Q = 876$ rămân doar 25 de fire curate ($h_L \le 4$), ceea ce ridică accesul de fază singur la **101.570–116.130 T**. Pentru $s \ge 2$, costul ridicării locale $M'_p$ (înaintea translației cu $c_p$) depășește deja economiile de recombinare ale arborelui (`10.920–11.760 T` vs `5.922 T` la $s=2$; `79.380 T` vs `9.072 T` la $s=3$; `352.800 T` vs `12.348 T` la $s=4$).
  3. **Circuit netrivial verificat la nivel de bit pentru ultima scindare ($s = 1$, adâncimea $h = 11$):** am construit o codare Elias–Fano fără pierderi în **750 de qubiți** a frontierei de adâncime 11 (cu **101 qubiți sub** cei 851 ai lui `TREE.md`), în care fiecare nod nenul de grad $r_p = 2$ păstrează direct perechea brută de coeficienți ai numărătorului $(N_{p,0}, N_{p,1})$, iar nodul $p = 0$ nu necesită nicio scindare a factorului de umplere $X^m$. Circuitul fuzionat de punte + fază rulează la vârf exact **$Q = 876$ qubiți**, costă **`2.958 T` punte dus + `19.215 T` nucleu fază + `2.958 T` punte retur = `25.131 T` total** (zero `CSWAP` suplimentari, zero `Tr`/`gcd`/`mod` la nivelul 12, multiplicator in-place `11×12` de 41 CCX), verificat la nivel de bit cu **0 erori de fază, 0 erori de restaurare, 0 semne HMR neplătite** (`2.054.656.000` coeficienți HMR pe lotul ponderat) și restaurare SHA-256 exactă a celor 4.095 de măști clasice pe toate cele **102.400 ponderate + 40 dirijate comune + 114 dirijate suplimentare**.
- **PROJECTED.** Circuitul verificat de 25.131 T înlocuiește nivelul 12 al arborelui (`Tr`/`gcd`/`quot` dus-întors) împreună cu faza frunzelor, dar **nu include** nivelurile $h = 1 \dots 11$ ale arborelui (dus-întors), conversia $851 \leftrightarrow 750$ (dacă nivelul 11 nu livrează direct formatul Elias–Fano) sau $H / H^{-1}$. Nu revendicăm niciun scor global DQI și nu propunem build.
- **CERTIFIED.** Rămâne exclusiv arhiva oficială `#76` (`Q = 889`, `306,231705418 B`, 0 erori la 307.200 de probe). Nu s-au atins fișiere `.kmb`, verificatorul sau uploadul.

---

## 1. Surse primare din literatură și ce am verificat

Toate identitățile algebrice și formulele de acces la date provin din următoarele surse primare, verificate direct în text și numeric pe $\mathbb{F}_{2^{12}}$ (`0x1053`) în [check.py](check.py):

1. **A. Bostan, G. Lecerf, É. Schost (2003)**, *"Tellegen's Principle into Practice"*, Proc. ISSAC '03, ACM, pp. 37–44.
   - **URL primar:** `https://specfun.inria.fr/bostan/publications/BoLeSc03.pdf` (arhivă HAL: `https://hal.science/hal-00186758`).
   - **Rezultat utilizat:** principiul transpunerii pentru arborele de subproduse și evaluarea multipunct (Secțiunile 3–4, produsul de mijloc / evaluare transpusă): transpusa evaluării unui polinom $P(X)$ pe un suport $S$ este calculul sumelor de puteri $M_j = \sum_{x \in S} g_x x^j = [X^{-1-j}](N(X)/D(X))$, dând identitatea de împerechere $\sum_{x \in S} P(x) g_x = [X^{-1}](P(X) N(X)/D(X))$.
   - **Verificare:** implementat și verificat cu 0 erori pe 102.554 de intrări la adâncimile $h = 11, 10, 9, 8$ în `verify_algebraic_depths_s1_to_s4`.

2. **S. Gao, T. Mateer (2010)**, *"Additive Fast Fourier Transforms over Finite Fields"*, IEEE Trans. Inform. Theory 56(12), pp. 6265–6272 (`https://doi.org/10.1109/TIT.2010.2079016`); și **S.-J. Lin, W.-H. Chung, Y. S. Han (2014)**, *"Novel Polynomial Basis and Its Application to Reed-Solomon Erasure Codes"*, Proc. FOCS 2014 (`https://arxiv.org/abs/1404.3458`).
   - **Rezultat utilizat:** polinomul de anulare $L_s(Y) = \prod_{\delta \in V_s}(Y + \delta)$ al unui subspațiu $\mathbb{F}_2$-liniar $V_s \subset \mathbb{F}_{2^{12}}$ este polinom $2$-liniarizat $\sum_{a=0}^s \ell_{s,a} Y^{2^a}$; pe orice clasă laterală (fereastră de prefix) $\mathcal{W}_p = c_p + V_s$, polinomul de anulare este translația constantă $W_p(X) = L_s(X) + L_s(c_p)$, iar în caracteristica 2 derivata formală $W_p'(X) = L_s'(X) \equiv \ell_{s,0} \neq 0$ este **constantă**, independentă atât de $x$, cât și de $p$.
   - **Verificare:** am calculat explicit $L_1, L_2, L_3, L_4$ peste $\mathbb{F}_{2^{12}}$ (`0x1053`), am verificat liniaritatea, anularea pe toate cele $2^{12-s}$ ferestre și derivata constantă $\ell_{s,0} \in \{1, 6, 1904, 125\}$ în `build_subspace_info`.

3. **R. Babbush, C. Gidney, D. W. Berry, N. Wiebe, J. McClean, A. Paler, A. Fowler, H. Neven (2018)**, *"Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity"*, Phys. Rev. X 8, 041015 (`https://arxiv.org/abs/1805.03662`); **G. H. Low, V. Kliuchnikov, L. Schaeffer (2024)**, *"Trading T gates for dirty qubits in state preparation and unitary synthesis"*, Quantum 8, 1375 (`https://arxiv.org/abs/1812.00954`); și **D. W. Berry, C. Gidney, M. Motta, J. R. McClean, R. Babbush (2019)**, *"Qubitization of Arbitrary Basis Quantum Chemistry Leveraging Sparsity and Low Rank Factorization"*, Quantum 3, 208 (`https://arxiv.org/abs/1902.02134`, Anexa C).
   - **Rezultat utilizat:** compromisul QROM / SelectSwap între numărul de porți Toffoli și numărul de auxiliari curați/murdari, precum și dezcalcularea prin măsurare (measurement-based uncomputation, Anexa C) a căutărilor în tabele clasice; în modelul VQCC cu `Z_IF_M` și `CZ_IF_M` gratuite în T, împărțirea biliniară $(h_L, h_H)$ atinge o lege de conservare explicită pentru măștile clasice.
   - **Verificare:** tabelul exact `cz_bilinear_access_table` și comparația cu QROAM în `verify_table_bloat_and_bounds`.

4. **C. Gidney (2018)**, *"Halving the cost of quantum addition"*, Quantum 2, 74 (`https://arxiv.org/abs/1709.06648`).
   - **Rezultat utilizat:** AND logic temporar (`1 CCX` la calcul, `0 T` la dezcalculare prin `HMR` + corecție `CZ_IF_HMR`).
   - **Verificare:** utilizat și verificat bit cu bit (inclusiv pentru forme pătratice cu 15 termeni `CZ_IF_HMR` la `q_h`) în `Depth11Circuit`.

---

## 2. Identitatea algebrică exactă pe ferestre de prefix ($s = 1, 2, 3, 4$)

În baza polinomială a corpului $\mathbb{F}_{2^{12}} = \mathbb{F}_2[X]/(X^{12}+X^6+X^4+X+1)$ (`0x1053`), oprirea arborelui din `TREE.md` la adâncimea publică $h = 12 - s$ partiționează $\mathbb{F}_{2^{12}}$ în $2^h$ subspații afine disjuncte:
$$\mathcal{W}_p = c_p + V_s, \qquad c_p = (p \ll s), \qquad V_s = \operatorname{span}_{\mathbb{F}_2}\{1, \alpha, \dots, \alpha^{s-1}\} = \{0, 1, \dots, 2^s - 1\}.$$

Fie $M_x \in \mathbb{F}_2^{12}$ cele 4.095 de măști clasice independente ($M_0 = 0$) și $g_x = x e_x$ (sau $x w(x) e_x$). Deoarece împerecherea prin urmă $(a, b) \mapsto \operatorname{Tr}(a b)$ are matrice Gram $G_{u,v} = \operatorname{Tr}(\alpha^{u+v})$ inversabilă peste $\mathbb{F}_2$, există măști clasice unice $\tilde{c}_x \in \mathbb{F}_{2^{12}}$ ($\tilde{c}_0 = 0$), obținute prin transformare $\mathbb{F}_2$-liniară inversabilă (`0 T`, `BIT_INVERT_IF`) din $M_x$, astfel încât $\langle M_x, e_x \rangle = \operatorname{Tr}(\tilde{c}_x g_x)$ pentru orice $x, e_x$.

### Teorema 1 (Identitatea de interpolare și ridicare fără $c_p$ în cât)

Fie $L_s(X) = \prod_{\delta \in V_s}(X + \delta) = \sum_{a=0}^s \ell_{s,a} X^{2^a}$ (cu $\ell_{s,s} = 1$, $\ell_{s,0} = L_s'(X) \neq 0$) și $W_p(X) = L_s(X) + L_s(c_p) = \prod_{x \in \mathcal{W}_p}(X + x)$. Pentru fiecare fereastră $p \in \{0, \dots, 2^h - 1\}$, fie $P_p(X) = \sum_{j=0}^{2^s-1} a_{p,j} X^j$ polinomul unic de interpolare Lagrange cu $P_p(x) = \tilde{c}_x$ ($\forall x \in \mathcal{W}_p$) și fie măștile duale de moment:
$$\mu_{p, t} := \ell_{s,0}^{-1} \sum_{x \in \mathcal{W}_p} x^t \tilde{c}_x \qquad (t = 0, \dots, 2^s - 1).$$

Atunci, pentru **orice** nod copil $(N_p, D_p)$ de grad $r_p$ al arborelui la adâncimea $h = 12 - s$ — **inclusiv $p = 0$ cu orice factor de umplere $X^m$ ($0 \le m \le 35$)** — cu coeficienți de sus în jos $n_u = [X^{r_p - 1 - u}] N_p$, $d_u = [X^{r_p - u}] D_p$ ($0$ în afara gradului):

1. **Partea polinomială a ridicării este independentă de $c_p$ și de umplerea $X^m$:**
   $$\widehat{N}_p(X) := \left[ L_s(X) \frac{N_p(X)}{D_p(X)} \right]_{\ge 0} = \sum_{t=0}^{2^s - 1} \hat{n}_{p,t} X^t, \qquad \hat{n}_{p,t} = \sum_{\substack{a=0 \\ 2^a > t}}^{s} \ell_{s,a}\, M_{p,\, 2^a - 1 - t},$$
   unde $L_s(c_p) N_p(X)/D_p(X) = O(X^{-1})$ dispare complet la trunchierea $[\,\cdot\,]_{\ge 0}$ (iar la $p = 0$, $L_s(0) = 0$ și $X^m$ se simplifică exact între $N_0$ și $D_0$).
2. **Recurența Laurent oarbă la grad și la umplere:**
   $$M_{p,0} = n_0, \qquad M_{p,j} = n_j + \sum_{i=1}^{j} d_i M_{p, j - i} \qquad (j = 0, \dots, 2^s - 1).$$
3. **Egalitatea exactă a celor trei forme de fază:**
   $$\phi_p = \operatorname{Tr}\!\left(\sum_{x \in S_p} \tilde{c}_x g_x\right) = \operatorname{Tr}\!\left(\sum_{j=0}^{2^s - 1} a_{p,j} M_{p,j}\right) = \operatorname{Tr}\!\left(\sum_{t=0}^{2^s - 1} \mu_{p,t} \hat{n}_{p,t}\right) = \operatorname{Tr}\!\left(\sum_{k=0}^{r_p - 1} \Lambda_k(p, \Delta_p) N_{p,k}\right),$$
   unde $\Delta_p = S_p + c_p \subseteq V_s$, iar $\Lambda_k(p, \Delta) = \sum_{\delta \in \Delta} \frac{(c_p + \delta)^k}{d_\Delta'(\delta)} \tilde{c}_{c_p + \delta}$ (pentru $p = 0$ aplicat pe coeficienții reali $N_{0, m+k}$).
4. **Cazuri speciale cu aritmetică zero pe $(N_p, D_p)$:**
   - **Fereastră plină ($p \ge 1, r_p = 2^s$):** $D_p = W_p$, deci $\widehat{N}_p(X) = N_p(X)$ identic; faza este direct forma liniară $\operatorname{Tr}(\sum_{t=0}^{2^s-1} \mu_{p,t} N_{p,t})$ fără nicio operație pe $(N_p, D_p)$.
   - **Nodul zerourilor la $s = 1$ ($p = 0, h = 11$):** $N_0(X) = g_1 X^{r_0 - 1}$ are cel mult un coeficient nenul ($n_0 = g_1$ dacă $1 \in S_0$, altfel $0$), deci $\phi_0 = \operatorname{Tr}(\tilde{c}_1 n_0)$, eliminând complet cea mai costisitoare scindare de grad 35 ($D_0 = X^{34}(X+1)$) de la nivelul 12.

### Polinoamele $L_s$, verificarea pe 102.554 de cazuri și exemple concrete ($s = 1 \dots 4$)

**VERIFIED (`check.py` Părțile A și C, `receipt.json`).** Toate cele 3 identități au dat **0 erori** pe **102.554** de intrări (102.400 ponderate + 154 dirijate, cu verificare exhaustivă a tuturor celor $4096 - 2^s$ noduri de grad 1 și construcție polinomială explicită `build_node_poly` pe toate nodurile cu $r_p \ge 2$ sau $p = 0$):

| $s$ | Adâncime $h$ | $M = 2^s$ | Termeni nenuli ai lui $L_s(X)$ (în hex/dec) | $\ell_{s,0}$ | Noduri polinomiale verificate explicit | Cazuri $w_k^2$ cu $b = 35$ | Noduri $p \ge 1, r_p \ge 2$ ($w_k^2$ / dirijate) | Ferestre pline $r_p = M$ ($w_k^2$ / dirijate) | Erori (toate 3 identitățile) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 11 | 2 | $X^2 + X$ | 1 | 112.087 | 10.540 | 11.683 / 702 | 11.683 / 702 | **0** |
| 2 | 10 | 4 | $X^4 + 7 X^2 + 6 X$ | 6 | 134.959 | 7.810 | 34.842 / 357 | 0 / 312 | **0** |
| 3 | 9 | 8 | $X^8 + 381 X^4 + 1548 X^2 + 1904 X$ | 1904 | 179.635 | 4.318 | 79.581 / 197 | 0 / 121 | **0** |
| 4 | 8 | 16 | $X^{16} + 1250 X^8 + 1391 X^4 + 497 X^2 + 125 X$ | 125 | 263.659 | 1.272 | 163.489 / 136 | 0 / 35 | **0** |

**Exemple numerice verificate (în `receipt.json`, `worked_examples_s1_to_s4`, sămânță `20260606`):**
- **Fereastră plină $p = 1$ ($\mathcal{W}_1 = \{2^s, \dots, 2^{s+1}-1\}$, $r_1 = 2^s$, $g_{2^s+d} = 1 + (37(d+1) \bmod 4095)$):** la toate $s \in \{1, 2, 3, 4\}$ avem exact $\widehat{N}_1 = N_1$, iar produsul scalar $\sum_t \mu_{1,t} N_{1,t}$ coincide bit-cu-bit cu $\sum_{x \in \mathcal{W}_1} \tilde{c}_x g_x$: `0x821` (bit fază 1) la $s=1$; `0xb33` (1) la $s=2$; `0xf6c` (1) la $s=3$; `0x6c8` (0) la $s=4$.
- **Fereastră cu umplere $p = 0$ ($r_0 = 35$):** la $s = 1$ cu $m = 34$ zerouri și $S_0 = \{1\}$ ($g_1 = \text{0x123}$), $N_0 = \text{0x123}\cdot X^{34}$ are un singur coeficient nenul și recurența Laurent dă exact `0x5d7` (fază 0); la $s = 2, 3, 4$ cu $m = 33$ zerouri și $S_0 = \{1, 3\}$ ($g = (\text{0x123}, \text{0x456})$), doar primii 2 coeficienți superiori ai lui $N_0$ și $D_0$ sunt nenuli, iar recurența Laurent dă exact `0xa2f` (fază 1) fără a cunoaște $m = 33$.

---

## 3. Excludere îngustă: de ce forma liniară directă nu închide faza la $s = 1 \dots 4$ cu prețul de acces la date inclus

Deși Teorema 1 este exactă algebric, **accesul cuantic la cele 4.095 de măști independente fără ramificare clasică după grad sau prefix** introduce trei obstrucții cuantificate și verificate în `check.py` Partea B:

### Obstrucția 1 · Teorema umflării exacte a tabelelor pe numărători bruti ne-translați

Dacă aplicăm forma liniară $\operatorname{Tr}(\sum_{k=0}^{r_p-1} \Lambda_k(p, \Delta_p) N_{p,k})$ **direct** pe coeficienții bruti $N_{p,k}$ (evitând atât scindările de jos ale arborelui, cât și translația $X \mapsto c_p + Y$), atunci prin formula lui Lucas:
$$\Lambda_k(p, \Delta) = \sum_{j=0}^{k} \binom{k}{j}_{\!2} c_p^j \sum_{\delta \in \Delta} \frac{\delta^{k-j}}{d_\Delta'(\delta)} \tilde{c}_{c_p + \delta}.$$
Pentru $j$ fix ($0 \le j \le 2^s - 1$), ortogonalitatea interpolării Lagrange $\sum_{\delta \in \Delta} \delta^m / d_\Delta'(\delta) = 0$ ($0 \le m \le |\Delta|-2$, verificată în `check.py`) restrânge vectorul ponderilor la complementul ortogonal al lui $\{1, \delta, \dots, \delta^{j-1}\}$, de dimensiune $2^s - j$. Însumând peste $j = 0 \dots 2^s - 1$, matricea funcțiilor $p \mapsto \Lambda_k(p, \Delta)$ are rang exact peste $\mathbb{F}_{2^{12}}$ egal cu $\sum_{j=0}^{2^s-1}(2^s - j) = \binom{2^s + 1}{2}$, spre deosebire de doar $2^s$ tabele în baza translată $Y = X + c_p$:

| $s$ | $h$ | $M = 2^s$ | Ferestre $2^h$ | Submulțimi verificate | Rang brut $\mathbb{F}_{2^{12}}$ | Rang translat $\mathbb{F}_{2^{12}}$ | Factor umflare | Rang brut $\mathbb{F}_2$ (din $2^h$) | Rang translat $\mathbb{F}_2$ | Cost brut $H \times g$ doar 35 sloturi ($h_L=7$) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 12 | 1 | 4.096 | 1 (exhaustiv) | **1** | 1 | $1{,}0\times$ | 12 / 4.096 | 12 | 13.020 T |
| 1 | 11 | 2 | 2.048 | 3 (exhaustiv) | **3** | 2 | **$1{,}5\times$** | 36 / 2.048 | 24 | **19.740 T** (+6.720 T) |
| 2 | 10 | 4 | 1.024 | 15 (exhaustiv) | **10** | 4 | **$2{,}5\times$** | 120 / 1.024 | 48 | **33.180 T** (+20.160 T) |
| 3 | 9 | 8 | 512 | 255 (exhaustiv) | **36** | 8 | **$4{,}5\times$** | 432 / 512 | 96 | **60.060 T** (+47.040 T) |
| 4 | 8 | 16 | 256 | 921 (saturează) | **136** | 16 | **$8{,}5\times$** | **256 / 256 (saturat!)** | 192 | **113.820 T** (+100.800 T) |

Chiar la ultimul nivel ($s = 1$), păstrarea lui $\mu_{p,1} = 2p\tilde{c}_{2p} + (2p+1)\tilde{c}_{2p+1}$ ca al treilea tabel independent peste prefixul de 11 biți mărește feliile înalte ale fazei de la 32 la 48, adăugând **+6.720 T** doar pe produsele $H \times g$ (înaintea selecției de mod și comparațiilor de prefix), față de doar **2.958 T** pe sens cât costă puntea verificată din §4.

### Obstrucția 2 · Legea de conservare CZ-biliniară și zidul de lățime de 851 de biți

Chiar dacă eliminăm complet umflarea tabelelor (trecând în baza translată $Y = X + c_p$ și ridicând fiecare nod la $\widehat{n}_p(Y)$ de lungime $K = 2^s$ cuvinte = $12\cdot 2^s$ biți), numărul maxim de noduri ocupate rămâne $b_{\max} = \min(35, 2^{12-s}) = 35$ pentru toți $s \in \{1, 2, 3, 4\}$ (atins pe toate cele 4 niveluri chiar în lotul $w_k^2$). Pentru o schemă CZ-biliniară pe nod cu $h_L$ biți joși pe $2^{h_L} - 1 - h_L$ auxiliari curați și $h_H = 12 - s - h_L$ biți înalți:
$$T_{\text{acces/nod}}(s, h_L) = (2^{h_L} - 1 - h_L) + (2^{h_H} - 1 - h_H) + 12\cdot 2^s(2^{h_H} - 1) = 12\cdot 2^{12 - h_L} + 2^{h_L} + 2^{12 - s - h_L} - 12\cdot 2^s + s - 14.$$

1. **Invarianța termenului dominant $12\cdot 2^{12 - h_L}$:** scurtarea prefixului cu $s$ biți împarte $2^{h_H}$ la $2^s$, dar lățimea payload-ului ridicat $\widehat{n}_p$ crește exact cu $2^s$.
2. **Zidul frontierei de 851 de biți la $Q = 876$:** la 851 de biți rămân doar **25 de fire curate** ($2^4 - 1 - 4 = 11 \le 25 < 26 = 2^5 - 1 - 5$), deci $h_L \le 4$:
   - La $h_L = 4$: doar accesul de fază pe 35 de noduri costă **116.130 T** ($s=0$), **111.265 T** ($s=1$), **108.220 T** ($s=2$), **105.455 T** ($s=3$), **101.570 T** ($s=4$) — fără ridicarea $(N_p, D_p) \to \widehat{n}_p$ și fără decodarea codului prefix de 851 de biți.
   - Chiar dacă o compresie ulterioară eliberează 120 de auxiliari ($h_L = 7$), bonusul $-12\cdot 2^s$ din formula de mai sus economisește cel mult `945 T` ($s=1$), `2.030 T` ($s=2$), `3.815 T` ($s=3$), `7.210 T` ($s=4$) pe 35 de noduri — în timp ce:
     - stocarea lui $\widehat{n}_p$ cere $12\cdot 2^s$ fire ($48$ la $s=2$, $96$ la $s=3$, **$192 > 127$** la $s=4$, depășind toți auxiliarii curați la $Q = 876$);
     - recurența locală translată $M'_j = n'_j + \sum_{i=1}^j \sigma_i M'_{j-i}$ (folosind lățimile reduse ale coeficienților simetrici $\sigma_i(\Delta)$ pe $V_s$, chiar **fără** costul translației $X \mapsto c_p + Y$!) costă în dus-întors pe 35 de noduri: `840 T` ($s=1$), `11.760 T` ($s=2$, sau `10.920 T` exploatând că $\sigma_3 \in \{0, 6\}$ are dimensiune $\mathbb{F}_2$ egală cu 1 deși popcount-ul măștii OR este 2), `79.380 T` ($s=3$), `352.800 T` ($s=4$).
3. **Comparație cu economiile maxime ale arborelui (`TREE.md` §5, doar aritmetică de recombinare):** oprirea la adâncimea $h = 12 - s$ scade suma maximă $\sum(r - 1)$ de la `342` (cu umplere) la `319` ($s=1$, economisește `2.898 T` pe sens), `295` ($s=2$, `5.922 T`), `270` ($s=3$, `9.072 T`), `244` ($s=4$, `12.348 T`). Astfel, la $s = 2, 3, 4$, costul ridicării pe 35 de noduri depășește deja economiile de recombinare (chiar înaintea translației cu $c_p$ și a rutării).
   *(Notă constructivă la $s = 2$: am verificat exhaustiv pe toate cele 15 submulțimi nevide $\Delta \subseteq \{0, 1, 2, 3\}$ că din $(M'_0, M'_1, M'_2, M'_3)$ inversa Vandermonde fixă — pur Clifford, `0 T` — recuperează exact $(g_{c_p}, g_{c_p+1}, g_{c_p+2}, g_{c_p+3})$. Aceasta elimină `Tr`/`gcd`/`mod` pe o fereastră izolată de 4 puncte cu preț local $\le 156\text{ CCX}$ după translație, dar aplicarea uniformă pe 35 de noduri costă $\ge 10.920\text{ T}$ dus-întors plus translațiile cu $c_p$.)*

### Obstrucția 3 · Limite de rang pe un singur slot și bariera parcurgerii clasice a prefixelor

- **Limită de rang pentru o schemă biliniară cu schelet cuantic independent de măști (`Z_IF_M`, `CZ_IF_M`):** cele 49.140 de biți de mască cer:
  - în spațiul pătratic general pe $24 + T$ fire (incluzând amestec arbitrar $x, g$): $\binom{25 + T}{2} + 1 \ge 49.140 \implies T \ge \mathbf{289\text{ T/slot}}$ (**10.115 T** pe 35 de sloturi);
  - pentru spații separate $V_0(x)$ și $V_1(x, g)$ liniar în $g$: $(1 + d_0) d_1 \ge 49.140$ cu $d_0 + d_1 \le 24 + T \implies T \ge \mathbf{419\text{ T/slot}}$ (**14.665 T** pe 35 de sloturi; față de `438 T/slot` = `15.330 T` cu $h_L = 8$ și `518 T/slot` = `18.130 T` nucleu ANF la $h_L = 7$).
  *(Domeniu explicit: aceste limite nu se aplică circuitelor cu porți `CX` controlate de măști sau unui acces global fuzionat peste toate cele 35 de sloturi simultan, dar orice circuit în setul de porți `Z_IF_M`/`CZ_IF_M` din VQCC pe un singur slot le respectă.)*
- **Parcurgerea clasică a tuturor celor $2^h$ ferestre ($p = 0 \dots 2^h - 1$):** elimină `T` din aplicarea fazei (`Z_IF_M` direct pe $p$ clasic), dar pentru că ocuparea fiecărei ferestre $r_p \in [0, 2^s]$ este cuantică, extragerea fără ramificare clasică cere până la $2^h \cdot 2^s = 4.096$ tentative condiționate de extragere din starea comprimată (sau $2^h \cdot 35 = 8.960$ comparații la $h = 8$).

---

## 4. Circuitul netrivial verificat la adâncimea 11 ($s = 1$, $Q = 876$)

La $s = 1$ (ultima scindare, adâncimea $h = 11$), Obstrucțiile 1 și 2 arată calea optimă: **nu** stocăm al treilea tabel $\mu_{p,1}$ (`+6.720 T`), dar **nici** nu executăm scindarea `Tr`/`gcd`/`mod` de la nivelul 12 (`tree.cpp`). În schimb, exploatăm două proprietăți exacte ale adâncimii 11:

### 4.1. Registrele de intrare și ieșire (750 de qubiți, bijecție exactă cu frontiera de adâncime 11)

Fiecare nod al frontierei de adâncime 11 (`TREE.md`) are fie $p = 0$ ($r_0 = m + \beta_0$, $N_0(X) = g_1 X^{r_0-1}$ dacă $\beta_0 = 1$, altfel $0$), fie $p \ge 1, r_p = 1$ ($D_p = X + 2p + \beta$, $N_p = g_{2p+\beta}$), fie $p \ge 1, r_p = 2$ ($D_p = (X+2p)(X+2p+1)$ fixat de $p$, $N_p(X) = N_{p,0} + N_{p,1} X$).

Împachetăm frontiera de adâncime 11 în exact **750 de qubiți** (cu 101 qubiți sub codarea de 851 de biți):
- **50 de markeri Elias–Fano** `H[0..49]` (cu paritate fixă 1, greutate 35; `H[49]` este curățat reversibil cu 49 `CX` + 1 `X`, lăsând 49 de fire vii) codificând cei 4 biți superiori $h_i = p_i \gg 7 \in \{0, \dots, 15\}$ ai celor 35 de sloturi în ordine nedescrescătoare;
- **35 de sloturi** a câte 20 de qubiți:
  - 7 biți joși de prefix $p_i \& 127$ + 1 bit $b_i \in \{0, 1\}$ (unde $b_i = \beta$ pentru $r_p = 1$; $(b_i, b_{i+1}) = (0, 1)$ pentru o pereche $r_p = 2$; $(0, \dots, 0, \beta_0)$ pentru $p = 0$), astfel încât $x_i = 2p_i + b_i$ este exact poziția numerică ordonată;
  - 12 biți de cuvânt $w_i$: **coeficienții bruti ai numărătorului de adâncime 11** (`w_i = N_{p,0}`, `w_{i+1} = N_{p,1}` pe toate nodurile $p \ge 1, r_p = 2$; `w_i = N_{p,0} = g_x` pe $r_p = 1$; `0, ..., 0, N_{0, r_0-1}` pe $p = 0$).

Cross-verificarea în `check.py` confirmă egalitatea exactă dintre `w11` și `build_node_poly` pe toate cele 114 cazuri dirijate suplimentare (696 perechi de grad 2).

### 4.2. Identitatea de punte in-place și multiplicatorul `11×12` de 41 CCX

Pentru orice pereche adiacentă $(i, i+1)$ ($0 \le i \le 33$), indicatorul de egalitate a prefixelor de 11 biți este $c_i = \mathbf{1}[p_i = p_{i+1}]$.
- Dacă $p_i = p_{i+1} \ge 1$ ($r_p = 2$): $N_{p,0} = (2p+1) g_{2p} + (2p) g_{2p+1}$ și $N_{p,1} = g_{2p} + g_{2p+1}$, deci transformarea involutivă în doi pași
  $$w_i \leftarrow w_i \oplus c_i \cdot (2p_i) \cdot w_{i+1}, \qquad w_{i+1} \leftarrow w_{i+1} \oplus c_i \cdot w_i$$
  convertește exact $(N_{p,0}, N_{p,1}) \mapsto (g_{2p}, g_{2p+1})$, iar exact pașii în ordine inversă restaurează $(g_{2p}, g_{2p+1}) \mapsto (N_{p,0}, N_{p,1})$.
- **Cazul $p_i = p_{i+1} = 0$ (fără test $p_i \neq 0$!):** avem $2p_i = 0$ și $w_i = 0$ întotdeauna (deoarece $i < r_0 - 1$, iar singurul cuvânt posibil nenul $g_1$ este pe ultimul slot $r_0 - 1$ al ferestrei $0$). Prin urmare ambii pași acționează automat ca **identitatea**, fără interferență între perechi consecutive!
- **Detectarea $h_i = h_{i+1}$ fără `CSWAP` suplimentari și cu HMR gratuit (`0 T`):** în interiorul buclei fazei, când pointerul one-hot `R[0..15]` se află la slotul $i$, avem identitățile exacte în `H[0..48]` (nu ating niciodată `H[49]`):
  $$q_h^{\text{fwd}}(i) = R[15] \oplus \bigoplus_{j=0}^{14} R[j]\, H[i + 1 + j], \qquad q_h^{\text{bwd}}(i) = R[0] \oplus \bigoplus_{j=1}^{15} R[j]\, H[i - 1 + j].$$
  Fiecare costă `15 CCX` la calcul și **`0 T`** la dezcalculare (`1 HMR` + `1 Z_IF_HMR` + `15 CZ_IF_HMR`).
- **Multiplicatorul `11×12` de 41 CCX (0 auxiliari, 0 HMR):** pornind de la descompunerea biliniară de 42 de termeni din `shear.json`, alegem scalarul $\gamma = 3892 \in \mathbb{F}_{2^{12}}^\times$ cu $L_\gamma^T f_0 = 1$; deoarece bitul 0 al lui $2p_i$ este identic zero, termenul 0 se anulează identic, lăsând **41 de produse `CCX`** in-place (verificat exhaustiv pe toate cele $11 \times 12 = 132$ perechi ale bazei, garantând exactitatea pe toate cele $2^{23}$ intrări).

### 4.3. Contabilitatea exactă a porților, lățimii și restaurării

În fiecare iterație $i \in \{0, \dots, 34\}$ (după cei 15 `CSWAP` existenți ai pointerului `R[0..15]`):
1. Pentru $i < 34$ (înainte de alocarea lui `lo`, când sunt libere 111 fire curate): `bridge_pair(i, i+1, fwd)` — `15 CCX` (`q_h`) + `7 CCX` (egalitate 7 biți joși) + `12 CCX` (`u = c_i & w_{i+1}`) + `41 CCX` (`w_i ^= (2p_i) * u`) + `0 T` HMR pe `u` + `12 CCX` (`w_{i+1} ^= c_i & w_i`) + `0 T` HMR pe lanțul `AND` și `q_h` = **87 CCX** (vârf local punte: $749 + 16 + 1 + 7 + 4 + 12 = \mathbf{789\text{ qubiți}}$).
2. Evaluarea fazei pe slotul $i$ (`534 CCX` + `15 CSWAP`, vârf exact **$Q = 876$ qubiți**, 2 biți clasici HMR amânați).
3. Pentru $i > 0$ (după reconstrucția lui `R[0..15]`): `bridge_pair(i-1, i, bwd)` — exact **87 CCX** (vârf 789), restaurând $(N_{p,0}, N_{p,1})$ pe perechea $(i-1, i)$.

| Componentă (VERIFIED pe 102.400 ponderate + 40 dirijate comune + 114 dirijate suplimentare) | CCX | CSWAP | Total T | HMR | Vârf Q |
|---|---:|---:|---:|---:|---:|
| Punte dus adâncime 11 $\to$ amplitudini (34 perechi × 87 CCX) | 2.958 | 0 | **2.958** | 680 | 789 |
| Nucleu fază 4.095 măști (35 sloturi, 16 grupe) | 18.690 | 525 | **19.215** | 18.705 | **876** |
| Punte retur amplitudini $\to$ adâncime 11 (34 perechi × 87 CCX) | 2.958 | 0 | **2.958** | 680 | 789 |
| **Total modul fuzionat adâncime 11 (dus + fază + retur)** | **24.606** | **525** | **25.131** | **20.065** | **876** |

- **Alte porți:** `CX = 89.533`, `X = 2.074`, `SWAP = 1`, `Z_IF_HMR = 83`, `CZ_IF_HMR = 21.122`, `Z_IF_M = 13.440`, `CZ_IF_M = 1.706.880`, `BIT_INVERT_IF = 1.177.870`, `BIT_STORE0 = 14`. Biți clasici: `49.154` (`49.152` bancă măști + `2` HMR amânate simultan, `70` HMR amânate pe probă).
- **Verificare completă (`receipt.json`):**
  - `102.400` probe ponderate $w_k^2$ (`11.683` perechi nenule de grad 2, `51.168` semne negative, amprente `pair_sha256_102440 = 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`, toate cele 9 amprente `mask_bank_sha256` și `support_and_values_sha256` identice cu referința);
  - `40` cazuri dirijate comune (`6` perechi de grad 2) + `114` cazuri dirijate suplimentare din `dual.py` (`696` perechi de grad 2, `pair_sha256_extra114 = 2a314bc0ab2f7cb9d6a4749d8c59b509db08c165b60ea095c9df2119cf870c5e`);
  - **0 erori de fază, 0 erori de restaurare a celor 750 de qubiți, 0 erori de restaurare a măștilor clasice, 0 coeficienți HMR neplătiți** (`2.054.656.000` coeficienți HMR verificați pe lotul ponderat).
- **Comparație cu `TREE.md` §5:** numai aritmetica de recombinare de la nivelul 12 (presupunând grade cunoscute, fără `Tr`, fără `gcd`, fără `quot`, fără rutare) era `2.898 T` pe sens (`5.796 T` dus-întors). Puntea noastră concretă, complet cuantică și verificată bit cu bit costă `2.958 T` pe sens (`5.916 T` dus-întors) și **elimină întreaga scindare de nivel 12** (inclusiv `Tr`/`gcd`/`mod` și cazul de grad 35 cu 34 de zerouri la $p = 0$), păstrând exact `Q = 876`.

---

## 5. Necunoscute explicite și primul pas lipsă

- **Costuri neincluse (PROJECTED / necunoscute):**
  1. Scindările reversibile ale arborelui pentru nivelurile $h = 1 \dots 11$ (dus și retur), împreună cu gestiunea gradelor variabile în $\le 876$ qubiți.
  2. Conversia de interfață de la frontiera codată pe 851 de biți (dacă arborele folosește codul prefix din `TREE.md` până la nivelul 11) la frontiera Elias–Fano de 750 de biți — ideal evitată prin emiterea directă a celor 750 de biți la ieșirea nivelului 11.
  3. Implementarea competitivă a transformării $H$ și a inversei $H^{-1}$ (referința pe cuvinte din R5 rămâne proiectată la `3.215.440 T` pe sens).
- **Primul pas lipsă:** construirea unui pas reversibil complet al arborelui pentru nivelurile $h \le 11$ (cu grad variabil și control cuantic, fără alocarea unui al doilea polinom dens în `Q = 876`) care să livreze direct cei 750 de biți ai frontierei de adâncime 11 pentru conectare imediată la `run_depth11_phase_circuit`.

---

## 6. Reproducere

Executat în PowerShell 7.5+ pe un singur fir CPU prin `guard.py` (vârf RSS raportat: `170.717.184` octeți $< 295\text{ MB} < 400\text{ MB}$, durată `313,906 s`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_06\gemini_phase'
$env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
```

Fișiere livrate în directorul asignat: [REPORT.md](REPORT.md), [handoff.json](handoff.json), [check.py](check.py), [receipt.json](receipt.json).
