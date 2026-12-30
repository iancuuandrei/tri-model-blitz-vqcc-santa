<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 7 · DQI · `gemini_projection` — Obstrucția proiecțiilor liniare mixte și suprascrierea reversibilă neliniară

**Concluzie.** Preluăm obstrucția pe coeficienți individuali din R6 (`chair/OBSTRUCTION.md`) și demonstrăm riguros că **nicio codare $\mathbb{F}_2$-liniară sau $\mathbb{F}_2$-afină mixtă între cuvinte** de 210 biți pe $D$ — și nici măcar o codare liniară comună de 630 de biți pe toți cei 840 de biți ai perechii $(D, N)$ — nu poate însoți polinomul proiectat $F(D)$ la $q=64, r=35$ (**VERIFIED** analitic + martor explicit de grad 35 cu suport plin). Pe realizarea mică $\mathbb{F}_{64} \to \mathbb{F}_8$ ($r=2,3,4$) demonstrăm exhaustiv limita **strânsă** $m = (2r-1)n$ (9/12, 15/18, 21/24 biți): liniar pot fi eliberați exclusiv cei $n$ biți superiori $\pi(D_{r-1}) = F_{r-1}$. În sens constructiv, arătăm că suprascrierea *in-place* cu $\le 36$ auxiliare devine posibilă numai prin **codări neliniare** (lanțuri regulate, simetrie Galois, normalizări), și livrăm două realizări verificate pe $\mathbb{F}_{64} \to \mathbb{F}_8$: (1) un **circuit reversibil complet la nivel de porți, zero-HMR și fără scanare de puncte** pentru $r=2$ (192 T pe sens, vârf 23 auxiliare, verificat exhaustiv pe toate cele 2.017 intrări valide, cu formula unificată Artin–Schreier verificată și pe $\mathbb{F}_{4096} \to \mathbb{F}_{64}$); (2) o **transformare reversibilă *in-place* pentru orice grad $r \in \{1,\dots,35\}$** pe $\mathbb{F}_{64} \to \mathbb{F}_8$ cu vârf $\le 36$ auxiliare, fără a stoca simultan $D$ și $F$ întregi, verificată pe toate cele 4 familii adversariale din R6 și pe 31.588 de grupuri din tabelele R6 `tower6`/`tower9` validate prin SHA-256 (inclusiv toate cele 136 de rânduri de grad 35 într-o singură grupă). **Nu revendicăm un circuit global DQI sau un scor nou.**

**CERTIFIED, exclusiv arhiva istorică #76.** `306,231705418 B`, `Q=889`, `325.266,923695 T/shot`, `325.796 T` static, zero erori în `307.200` probe oficiale. Toate rezultatele de mai jos au statut **VERIFIED** (în domeniul explicit declarat) sau **PROJECTED** (unde este marcat explicit).

Fișiere livrate: [check.py](check.py) · [obstruction_suite.py](obstruction_suite.py) · [r2_circuit.py](r2_circuit.py) · [gf64_transfer.py](gf64_transfer.py) · [receipt.json](receipt.json) · [handoff.json](handoff.json).

---

## 1. Cadrul algebric și formularea în geometrie finită

Lucrăm în extensia pătratică $K / B$ cu $K = \mathbb{F}_{q^2}$, $B = \mathbb{F}_q$, $q = 2^n$ ($n=6$ pentru $\mathbb{F}_{4096}/\mathbb{F}_{64}$ cu baza polinomială `0x1053` și $\gamma = 12, \delta = \gamma^{64}+\gamma = 937$; respectiv $n=3$ pentru $\mathbb{F}_{64}/\mathbb{F}_8$ cu $\beta = 70, \delta = \beta^8+\beta = 1$), în baza aliniată din R6 `chair/tower.py`. Fiecare etichetă $x \in K$ se scrie unic $x = v + \gamma u$ ($u, v \in B$) cu proiecția $\pi(x) = (x^q + x)/\delta = u$, nucleu $B$ și automorfism Galois $\sigma(x) = x^q = x + \delta u \in \operatorname{Gal}(K/B)$.

O intrare promisă de grad $r$ ($r=35$ la rădăcină) este o pereche $(D, N)$ unde $D(X) = X^{r-k}\prod_{i=1}^k(X + x_i)$ cu $0 \le k \le r$, $x_1,\dots,x_k \in K^*$ distincte nenule, iar $N(X) = \sum_{i=1}^k g_i D(X)/(X+x_i)$ cu $g_i \in \mathbb{F}_{4096}^*$. Polinomul proiectat este $F(Z) = \prod_{i=1}^r(Z + \pi(x_i)) \in B[Z]$ ($rn$ biți: 210 biți la $q=64, r=35$). Deoarece $D_{r-1} = \sum x_i = \sum v_i + \gamma \sum u_i$, rezultă identitatea liniară universală
$$\pi(D_{r-1}) = F_{r-1}.$$
În consecință, mulțimea **diferențelor de fibră**
$$\Delta_r := \{ D \oplus D^* : (D, N), (D^*, N) \text{ valide},\; D \ne D^*,\; F(D) = F(D^*) \}$$
este inclusă întotdeauna în subspațiul de codimensiune $n$ (414 biți din 420 la $q=64, r=35$):
$$\Delta_r \subseteq V \setminus \{0\}, \qquad V := B \times K^{r-1} \subset K^r, \quad \dim_{\mathbb{F}_2} V = (2r-1)n.$$

**Traducere în geometrie finită.** O aplicație $\mathbb{F}_2$-afină $L(D) + c_0 : K^r \to \mathbb{F}_2^m$ (amestecând arbitrar toți cei $2rn$ biți ai celor $r$ cuvinte ale lui $D$) separă toate perechile cu același $(F(D), N)$ **dacă și numai dacă**
$$\ker(L) \cap \Delta_r = \emptyset.$$
În spațiul proiectiv $\mathrm{PG}(2rn-1, 2)$, nucleul proiectiv $W = \mathbb{P}(\ker L)$ este un subspațiu de dimensiune vectorială $2rn - m$ disjunct de mulțimea proiectivă $\mathbb{P}(\Delta_r)$; echivalent, $\mathbb{P}(\Delta_r)$ este un **blocking set** în raport cu $(2rn - m)$-subspațiile vectoriale (Bose–Burton 1966; Jamison 1977; Brouwer–Schrijver 1978). Obstrucția R6 (`chair/OBSTRUCTION.md`) a tratat doar proiecții bloc-diagonale cuvânt cu cuvânt $f_i(D_i)$ pe 9 coordonate; un $L$ mixt poate avea nucleu diagonal care evită axele de coordonate individuale, de unde necesitatea unei analize globale asupra lui $\Delta_r$.

---

## 2. Obstrucția proiecțiilor liniare și afine mixte (VERIFIED)

### 2.1. Teorema 1 (Imposibilitatea oricărei codări $\mathbb{F}_2$-afine mixte de 210 biți pe $D$ la $q=64, r=35$)

> **Teorema 1 (VERIFIED, demonstrație analitică + martor explicit).** La $K = \mathbb{F}_{4096}$, $B = \mathbb{F}_{64}$, $r = 35$, nu există nicio aplicație $\mathbb{F}_2$-afină $L : K^{35} \to \mathbb{F}_2^m$ cu $m \le 210$ astfel încât $(D, N) \mapsto (F(D), L(D), N)$ să fie injectivă pe domeniul promis DQI (chiar restricționat la suport plin $k=35$ și $N=1$). Așadar **$\operatorname{rank}_{\mathbb{F}_2}(L) \ge 211$**.

**Demonstrație (în patru pași compleți):**

1. **Bijecție pe o fibră generică.** Deoarece $r = 35 \le 63 = q - 1$, alegem $r$ elemente distincte nenule $u_1,\dots,u_r \in B^*$ și $F_0(Z) = \prod_{i=1}^r(Z + u_i)$. Pentru fiecare $v = (v_1,\dots,v_r) \in B^r$, polinomul $D(v) = \prod_{i=1}^r(X + \gamma u_i + v_i)$ are $r$ rădăcini distincte nenule și admite $N = 1$ (cu $g_x = 1/D'(x) \ne 0$). Fibra $A = F^{-1}(F_0)$ are cardinal $|A| = q^r = 2^{rn} = 2^{210}$. Pentru $m < 210$ rezultă imediat coliziune prin principiul cutiei. Pentru $m = 210$, injectivitatea lui $L$ pe $A$ implică faptul că $v \mapsto L(D(v))$ este o **bijecție** $B^r \to \mathbb{F}_2^{rn}$.
2. **Criteriul caracterelor (Niederreiter 1970; Lidl–Niederreiter 1983, Cap. 7 §5).** O aplicație $G : B^r \to \mathbb{F}_2^{rn}$ este bijectivă dacă și numai dacă orice caracter aditiv netrivial al codomeniului are sumă nulă. Prin urmare, fiecare funcțională liniară nenulă $\chi \in \operatorname{im}(L^T) \setminus \{0\} \subset (K^r)^*$ trebuie să satisfacă
   $$\widehat{\mathbf{1}_A}(\chi) := \sum_{v \in B^r} (-1)^{\langle \chi,\, D(v)\rangle} = 0.$$
3. **Lema de paritate multiafină (5 rânduri).** Scriind $\langle \chi, P \rangle = \operatorname{Tr}_{K/\mathbb{F}_2}(\sum_{j=0}^{r-1} c_j P_j)$, obținem $\langle \chi, D(v) \rangle = \operatorname{Tr}_{B/\mathbb{F}_2}(P_\chi(v_1,\dots,v_r))$, unde $P_\chi(v) = \operatorname{Tr}_{K/B}(\sum_{j=0}^{r-1} c_j D_j(v)) \in B[v_1,\dots,v_r]$ este **multiafin** (grad $\le 1$ în fiecare $v_i$), iar unicul monom de grad maxim $v_1 v_2 \cdots v_r$ provine din $D_0 = \prod(\gamma u_i + v_i)$ și are coeficientul $\alpha := \operatorname{Tr}_{K/B}(c_0) \in B$.
   *Afirmație:* Pentru orice $r \ge 2$ și orice polinom multiafin $P \in B[v_1,\dots,v_r]$ cu $[v_1 \cdots v_r]P = \alpha \in B^*$,
   $$\frac{1}{q} \sum_{v \in B^r} (-1)^{\operatorname{Tr}_{B/\mathbb{F}_2}(P(v))} \equiv 1 \pmod 2 \implies \widehat{\mathbf{1}_A}(\chi) \ne 0.$$
   *Demonstrație:* Scriem $P(v) = v_1 Q(v_2,\dots,v_r) + R(v_2,\dots,v_r)$ cu $[v_2 \cdots v_r]Q = \alpha \ne 0$. Sumând după $v_1 \in B$, obținem $\frac{1}{q}\sum_{v \in B^r} (-1)^{\operatorname{Tr}_B(P(v))} = \sum_{Q=0}(-1)^{\operatorname{Tr}_B(R)} \equiv N(Q) \pmod 2$, unde $N(Q) = |\{Q(v_2,\dots,v_r)=0\}|$. Demonstrăm $N(Q) \equiv 1 \pmod 2$ prin inducție după numărul de variabile $m = r-1 \ge 1$: la $m=1$, $\alpha v_2 + \beta = 0$ are exact $1$ soluție. La $m \ge 2$, scriem $Q = v_2 A(v_3,\dots,v_{m+1}) + C(v_3,\dots,v_{m+1})$; pentru $A \ne 0$ există exact $1$ soluție $v_2 = C/A$, iar pentru $A = 0$ există fie $q$ fie $0$ soluții (ambele pare!). Deci $N(Q) \equiv q^{m-1} - N(A) \equiv N(A) \equiv 1 \pmod 2$. $\square$

   *(Această congruență de paritate în caracteristică 2 este analogul direct al teoremelor Chevalley–Warning 1935 și Ax 1964 pentru polinoame multiafine de grad maxim.)*
   Prin pasul 2, fiecare $\chi \in \operatorname{im}(L^T)$ trebuie să aibă $\operatorname{Tr}_{K/B}(c_0) = 0$, adică $c_0 \in B$. Dar $\operatorname{Tr}_{K/\mathbb{F}_2}(c_0 b) = \operatorname{Tr}_{B/\mathbb{F}_2}(b\operatorname{Tr}_{K/B}(c_0)) = 0$ pentru orice $b \in B$, ceea ce forțează incluziunea obligatorie:
   $$B \cdot X^0 = \{ b \in B \} \subseteq \ker(L).$$
4. **Martor explicit de grad 35 cu diferență constantă în $B_{64}^*$.** Folosim subgrupul rădăcinilor de ordin 7, $U_7 \subset B_{64}^*$, și substituția $Y = X^7$: pentru $a \in K^*$ și $a^* \in a + B$, factorii $X^7 + a^7$ și $X^7 + (a^*)^7$ au exact aceeași proiecție $F$. Restricționând $P(Y) = (Y + y_0)(Y + y_1)(Y + y_1^{64})(Y + y_2)(Y + y_2^{64}) \in B_{64}[Y]$ la un factor liniar din $\{v^7 : v \in B_{64}^*\}$ și două perechi conjugate Galois din fibrele $u_1 = \text{coord } 1$, $u_2 = \text{coord } 8$ (orbite $U_7$-disjuncte), [obstruction_suite.py](obstruction_suite.py) construiește și verifică prin `transfer.project` 7 coliziuni de grad 35 în aceeași fibră, dintre care prima dă explicit $D_1, D_2$ monice de grad 35, cu 35 de rădăcini distincte nenule fiecare, $F(D_1) = F(D_2)$, $N = 1$ valid pentru ambele și
   $$D_1(X) \oplus D_2(X) = 70 = \beta \in B_{64}^* \quad (\text{coord. turn } 8;\; \text{SHA-256 martor } \texttt{6569afac...b6bf131}).$$
   Scalarea cu $B_{64}^*$ acoperă 36/63 valori nenule din $B_{64}^*$. Deoarece $70 \in B_{64}^* \cdot X^0 \subseteq \ker(L)$, rezultă $L(D_1) = L(D_2)$ cu $D_1 \ne D_2$ — contradicție. $\blacksquare$

*Control computațional independent al Lemei de paritate:* Pe $\mathbb{F}_{64} \to \mathbb{F}_8$ (`r=2` și `r=3`), am evaluat prin FWHT toate funcționalele care ating $a_0$ (448 la $r=2$, 28.672 la $r=3$): **zero** dintre ele au sumă nulă și absolut toate satisfac $\widehat{\mathbf{1}_A}(\chi)/8 \equiv 1 \pmod 2$.

### 2.2. Teorema 2 (Imposibilitatea oricărei codări $\mathbb{F}_2$-afine comune de 630 biți pe $(D, N)$)

> **Teorema 2 (VERIFIED).** La $q = 64, r = 35$, nu există nicio aplicație $\mathbb{F}_2$-afină comună $L(D, N) = L_D(D) + L_N(N) + c_0 : K^{35} \times K^{35} \to \mathbb{F}_2^M$ cu $M \le 630$ astfel încât $(D, N) \mapsto (F(D), L(D, N))$ să fie injectivă pe domeniul promis DQI. Așadar **$\operatorname{rank}_{\mathbb{F}_2}(L) \ge 631$**.

**Demonstrație (reducere prin spațiul factor):** Fixăm un $D_0$ de suport plin ($k=35$); pentru orice $\delta N \in K^{35} \setminus \{0\}$, numărul de $N \in K^{35}$ care evită cele cel mult $70$ hiperplane $N(x_i) = 0$ și $(N+\delta N)(x_i) = 0$ este cel puțin $4096^{34}(4096 - 70) > 0$, deci $L_N$ trebuie să fie injectivă ($\operatorname{rank}_{\mathbb{F}_2}(L_N) = 420$). Factorizând codomeniul $\mathbb{F}_2^{420 + m}$ ($m = M - 420 \le 210$) prin $\operatorname{im}(L_N)$ obținem $\widetilde{L} := \pi_\perp \circ L_D : K^{35} \to \mathbb{F}_2^m$. Dacă există $(D, D^*)$ de suport plin cu $F(D)=F(D^*)$, $D \ne D^*$ și $\widetilde{L}(D) = \widetilde{L}(D^*)$, atunci $L_D(D \oplus D^*) = L_N(\delta N)$ pentru un $\delta N \in K^{35}$ unic. Cum $70 < 4096$, există $N$ valid pentru $D$ astfel încât $N^* = N \oplus \delta N$ este valid pentru $D^*$, producând $L(D, N) = L(D^*, N^*)$ — contradicție. Deci $\widetilde{L}$ trebuie să separe toate perechile de suport plin, ceea ce contravine Teoremei 1 (care folosește exclusiv perechi de suport plin $k=35$!). $\blacksquare$

### 2.3. Teorema 3 (Limită exactă și strânsă pe $\mathbb{F}_{64} \to \mathbb{F}_8$, $r = 2, 3, 4$)

Prin enumerare exhaustivă în [obstruction_suite.py](obstruction_suite.py), stabilim acoperirea integrală $\Delta_r = (B_8 \times K_{64}^{r-1}) \setminus \{0\}$ pe $\mathbb{F}_{64} \to \mathbb{F}_8$:

| Grad $r$ | $|\Delta_r|$ verificat / $|V \setminus \{0\}|$ | Fibre folosite | Rang minim $L(D)$ / total biți | Rang minim $L(D, N)$ / total biți | Biți maxim eliberați liniar |
|---:|---:|---|---:|---:|---:|
| 2 | **511 / 511** | toate fibrele $k=1,2$ | **9 / 12** | **21 / 24** | 3 ($= F_1$) |
| 3 | **32.767 / 32.767** | doar 12 fibre *squarefree* ($k=3$) | **15 / 18** | **33 / 36** | 3 ($= F_2$) |
| 4 | **2.097.151 / 2.097.151** | doar 7 fibre *squarefree* ($k=4$; 1 fibră atinge 2.007.088 = 95,7%) | **21 / 24** | **45 / 48** | 3 ($= F_3$) |

*Observație structurală:* La $r=2$, aplicația liniară $(a_1, b_0)$ (6 biți) *este* bijectivă pe fiecare fibră fără coliziuni ($u_1 \ne u_2$) și eșuează exclusiv pe fibrele de coliziune $u_1 = u_2$. Începând cu $r \ge 3$, obstrucția maximă $m = (2r-1)n$ se atinge deja **exclusiv pe fibre fără coliziuni ($u_i$ distincte)**.

### 2.4. Teoremele 4 și 5 (Subspații analitice $U_Q$ pe $q=64$ și extinderea R6 `chair/OBSTRUCTION.md`)

- **Teorema 4 (Lema subspațiilor $U_Q$ pentru $r=2$ și $r=3$, VERIFIED):**
  - Pentru orice $q \ge 4$ și orice $Q$ monic de grad $r-2$ care se descompune în rădăcini nenule distincte (cu $q^2 > 4r - 2$, deci pentru $q=64$ la toate $r \le 1024$), întreg subspațiul de dimensiune $3n = 18$ biți $U_Q^{(2)} = \{Q(X)(c_1 X + c_0) : c_1 \in B, c_0 \in K\} \setminus \{0\}$ este inclus în $\Delta_r^{\text{full}}$ (la $c_1 \in B^*$, alegerea $d_1, d_2 \in B^*$ distincte cu $d_1 + d_2 = c_1$ și $x_2 = (d_2/d_1)x_1 + c_0/d_1 + d_2$ lasă $\ge 4096 - 138 = 3958$ soluții).
  - La $s=3$, pentru orice $c_2 \in B^*$ și $d_1, d_2, d_3 \in B^*$ distincte cu $d_1+d_2+d_3 = c_2$, eliminarea liniară a lui $x_3$ din $c_1$ transformă ecuația lui $c_0$ în caracteristică 2 într-o **parabolă explicit parametrizabilă** $t^2 + \alpha_1 x_1 + \alpha_2 x_2 = \tilde{c}_0$ (termenul mixt $x_1 x_2$ se anulează identic prin $d_1 s_1 + d_2 s_2 + d_3 s_3 = 0$!). Am verificat în `check.py` că toate cele 63 de valori $c_2 \in B_{64}^*$ admit două triple cu $c_1$ interzis disjunct; pentru $c_2 = 0, c_1 \ne 0$ valoarea interzisă este identic $0$; iar pentru $c_2 = c_1 = 0$, toate cele 4.095 valori $c_0 \in K^*$ admit $b \in B_{64}^*$ cu $\operatorname{Tr}_{K/\mathbb{F}_2}(c_0 / b^3) = 0$ (generând soluții $U_3$-translatate). Rezultă $\Delta_3 = (B_{64} \times K_{4096}^2) \setminus \{0\}$ cu cel puțin **3.688** soluții care evită orice $\le 32$ rădăcini fixate, inducând $\binom{4095}{32}$ subspații distincte $U_{Q_{32}}$ de dimensiune **30 biți** în $\Delta_{35}$.
- **Teorema 5 (Extinderea coordonatelor individuale din R6 `chair/OBSTRUCTION.md`, VERIFIED):**
  R6 acoperise 9 poziții ($D_{33}, D_{31}, D_{27}, D_{19}, D_3$ arbitrar; $D_{32}, D_{29}, D_{23}, D_{28}$ afin). Adăugăm analiza pozițiilor $r = m \cdot 2^k$ suplimentare cu $m \mid 63$ și a lui $r = 35$ ($D_0$):
  - $D_{26}$ ($r=9$): $a^9 + (a+d)^9$ acoperă exact **511** diferențe nenule, identificate algebric cu subspațiul 9-dimensional $\ker(\operatorname{Tr}_{K/\mathbb{F}_8}) \setminus \{0\}$ (deoarece $d^9 \in \mathbb{F}_8^*$ și $\operatorname{Tr}_{K/\mathbb{F}_8}(1) = 0$); prin urmare orice cod afin individual pe $D_{26}$ cere **cel puțin 9 biți** (strict $> 6$).
  - $D_{14}$ ($r=21$): **3.672 / 4.095** diferențe nenule acoperite la $k=0$ (un singur subspațiu), forțând $\dim \ker \le 8$ prin simpla cardinalitate ($4095 - 3672 = 423 < 511$).
  - $D_{21}$ ($r=14$): **1.467 / 4.095** diferențe nenule pe 63 de subspații de dimensiune 1.
  - $D_{17}$ ($r=18$): **0** diferențe din metoda $T(X)^9 + a^9$ ($k=1$), deoarece subgrupul $U_9 \subset \mathbb{F}_{64}^*$ generează întregul corp $\mathbb{F}_{64}$ (dim 6), deci nu încape în niciun subspațiu propriu $T(B)$ de dimensiune 5.
  - $D_0$ ($r=35$): **36 / 63** diferențe nenule în $B_{64}^*$ verificate explicit prin martorii cu suport plin din Teorema 1 (suficient pentru blocarea oricărei proiecții liniare mixte de 210 biți).

---

## 3. Simetrie Galois, lanțuri regulate și normalizări — de ce $r=2$ se rezolvă închis și unde apare obstacolul la $r \ge 3$

Scriind $D(X) = A(X) + \gamma C(X)$ cu $A, C \in B[X]$ ($\deg A = r$ monic, $\deg C < r$), conjugatul Galois este $D^\sigma(X) = D(X) + \delta C(X)$, iar norma Galois $M(X) = D(X) D^\sigma(X) = A^2 + \delta A C + \nu C^2 \in B[X]$ ($\nu = \gamma^{q+1} \in B^*$).

### 3.1. Identitatea unificată Artin–Schreier și lanțul regulat la $r = 2$

La $r = 2$, $M(X)$ are grad 4. Rezolventa sa cubică separă rădăcina cunoscută $t_2 = D_1^{q+1}$ (corespunzătoare factorizării cunoscute $M = D \cdot D^\sigma$), lăsând o **singură ecuație pătratică Artin–Schreier** (Artin–Schreier 1927) peste $B$ pentru $F_0$:
$$\delta^2 F_0^2 + N_1 F_0 + \big(b_0^2 + a_1 b_1 b_0 + b_1^2 a_0\big) = 0, \qquad N_1 := D_1^{q+1} = a_1^2 + \delta a_1 b_1 + \nu b_1^2 \in B.$$
Cu substituția $z = \delta^2 F_0 / N_1$, obținem ecuația $\mathbb{F}_2$-liniară în $z$:
$$z^2 + z = W := \frac{\delta^2 (b_0^2 + a_1 b_1 b_0 + b_1^2 a_0)}{N_1^2},$$
**valabilă simultan pe toate cele trei straturi ale lanțului regulat** (Kalkbrener 1993; Aubry–Lazard–Moreno Maza 1999):
- **Strat generic ($b_1 = F_1 \ne 0$, fibre distincte $u_1 \ne u_2$):** cele două rădăcini $z_0, z_0 + 1$ diferă la $\operatorname{Tr}_B(F_0 / b_1^2)$ exact prin $\operatorname{Tr}_B(N_1 / (\delta^2 b_1^2)) = \operatorname{Tr}_B(\nu / \delta^2) = 1$, deci exact o rădăcină face $F(Z)$ reductibil în $B$. Coeficientul $a_0$ este determinat rațional de $(a_1, b_1, b_0, F_0)$ și se suprascrie direct cu $F_0$; normalizarea lanțului regulat $(P_{1,0}, P_{1,1}) = ((b_0 + \delta F_0)/b_1, a_1/b_1)$ este bijectivă *in-place*.
- **Strat de coliziune ($b_1 = 0, a_1 \ne 0$, $u_1 = u_2 = u$):** ecuația devine $(\delta u / a_1)^4 + (\delta u / a_1)^2 = (\delta b_0 / a_1^2)^2$ — exact același $W$! Rădăcina unică este selectată de $\operatorname{Tr}_B((a_0 + \nu F_0)/a_1^2) = 0$ (din nou $\Delta \operatorname{Tr}_B = \operatorname{Tr}_B(\nu / \delta^2) = 1$). Aici $b_0 = a_1 \sqrt{F_0} + \delta F_0$ se suprascrie direct cu $F_0$, iar $P_1 = a_1$, $P_2 = a_0 + \nu F_0$.
- **Strat de umplere ($b_1 = a_1 = 0$, $x_1 = x_2 = 0$):** convenția $0^{-1} = 0$ dă automat $N_1 = 0 \implies F_0 = P_0 = P_1 = 0$ fără ramură suplimentară.

Un singur bit de control $z_1 = [b_1 = 0]$ (și un `CSWAP` controlat pe $a_0 \leftrightarrow b_0$) unifică toate straturile, iar bitul de selecție $s \in \{0,1\}$ se de-calculează reversibil și fără HMR ca bitul 0 al produsului $(F_0 / N_1)$ (alegând inversa canonică $\mathrm{AS}(W)$ cu bitul 0 identic nul).

### 3.2. Diagnoza rezultantului Galois la $r \ge 3$ (VERIFIED)

Pentru $r$ arbitrar, considerăm rezultantul Galois $\operatorname{Res}_X(D(X), D^\sigma(X + \delta Z)) = \prod_{i, j}(\delta Z + x_i + x_j^q)$.
- Rădăcinile diagonale ($i=j$) sunt exact $u_i = (x_i + x_i^q)/\delta$, producând factorul $F(Z)$.
- Rădăcinile nediagonale ($i \ne j$) satisfac $\pi((x_i + x_j^q)/\delta) = 0 \iff u_i = u_j$.
- **Consecință (VERIFIED în `obstruction_suite.py`):** Pe fibre fără coliziuni ($u_i$ distincte), $F(Z) = \gcd(\operatorname{Res}_X(D(X), D^\sigma(X + \delta Z)), Z^q + Z)$ este **exactă** (ex. pe $\mathbb{F}_{64}/\mathbb{F}_8$, rădăcini `[11, 16, 47]` $\implies$ zerouri în $\mathbb{F}_8$: `[1, 2, 5]`). La coliziune $u_i = u_j$, apar **rădăcini false în $B$** de forma $u_i + (v_i + v_j)/\delta$ (contraexemplu explicit: rădăcini `[8, 11, 47]` cu proiecții reale `{1, 5}` produc în rezultant rădăcina falsă $1 \oplus (0 \oplus 3) = 2 \in \mathbb{F}_8$). Aceasta explică exact de ce norma pătratică Galois $D \cdot D^\sigma$ separă $r=2$, dar pentru $r \ge 3$ cu coliziuni necesită fie norma aditivă Ore $\prod_{b \in B} D(X+b)$ (Ore 1933) și derivatele Hasse (Hasse 1936), fie deflația Galois–CRT fibră cu fibră.

---

## 4. Realizări constructive verificate pe $\mathbb{F}_{64} \to \mathbb{F}_8$

### 4.1. Realizarea 1: Circuit complet la nivel de porți, zero-HMR și fără scanare pentru $r = 2$ (VERIFIED)

Implementat în [r2_circuit.py](r2_circuit.py) și simulat bit cu bit pe planuri de biți în ambele sensuri:

| Metrică (Realizarea 1, $r = 2$, $\mathbb{F}_{64} \to \mathbb{F}_8$) | Valoare verificată |
|---|---|
| Domeniu verificat | **Exhaustiv**: toate cele **2.017** polinoame monice valide peste $\mathbb{F}_{64}$ ($k=0$: 1, $k=1$: 63, $k=2$: 1.953, toate coliziunile $u_1=u_2$ și umplerile) |
| Ieșire suprascrisă *in-place* (12 fire de date) | Exact pachetul R6 `graded.compress(D, q=8)` $(F_0, F_1, P_0, P_1)$ bit cu bit |
| Cost porți sens direct (`T_forward`) | **192 T** (180 `CCX` + 12 `CSWAP`, 572 `CX`, 14 `X`, **0 HMR**); fără normalizarea finală `graded`: **147 T** |
| Cost porți retur (`T_inverse`) | **192 T** (invers exact poartă cu poartă; restaurare completă a celor 12 fire de date și 23 auxiliare) |
| Vârf auxiliare curate / vârf Q | **23 auxiliare** ($\le 36$); $Q = 35$ izolat (într-un cadru de 840 biți: $Q = 863 \le 876$) |
| Amprentă flux de porți (`ledger_sha256`) | `25f01f4514afde559ccc446e0b3d0d80ccba11afbe869cdfd7b949c8a404ab65` |
| Verificare algebrică pe $\mathbb{F}_{4096} \to \mathbb{F}_{64}$ | **504** cazuri (toate straturile: $k=0,1,2$, coliziuni, fibre distincte), **0 erori** |

*Notă privind relevanța în turn:* În tabelul R6 `tower6.npy` (116.993 intrări), 485.026 de grupuri la $h=6$ (18,3% din toate grupurile, al doilea caz după grupurile triviale de grad 1) au exact gradul $r=2$.

### 4.2. Realizarea 2: Suprascriere reversibilă *in-place* $(D, N) \leftrightarrow \text{h=9}$ pe $\mathbb{F}_{64} \to \mathbb{F}_8$ pentru orice $r \in \{1,\dots,35\}$ cu $\le 36$ auxiliare (VERIFIED pe cuvinte și registru de auxiliare)

Implementată în [gf64_transfer.py](gf64_transfer.py). Pentru o grupă $\mathbb{F}_{64}$ de grad arbitrar $r \in \{1,\dots,35\}$ (registru $D$ de $6r$ biți, $N$ de $12r$ biți, fără a primi rădăcini sau multiplicități), algoritmul extrage fibrele $u = 7, 6, \dots, 1$ în ordine descrescătoare:
1. Testează cele 8 valori $x = \beta u + v$ ($v \in \mathbb{F}_8$) prin evaluare liniară a lui $D_{\text{rem}}(x) = 0$ în masca de 8 biți `mask[0..7]` (vârf 25 auxiliare).
2. Pentru fiecare $v$ activ, aplică **deflație Horner *in-place*** $D_{\text{rem}} \leftarrow D_{\text{rem}}/(X+x)$, eliberând imediat **6 biți curați zero** în `D[k-1]`. Folosește temporar acești 6 biți curați pentru $Q(x)^{-1} \in \mathbb{F}_{64}^*$, extrage reziduul $g_x = N_{\text{rem}}(x)/Q(x)$ în 12 auxiliare, scade $g_x Q(X)$ și deflează $N_{\text{rem}}$ *in-place* (eliberând 12 biți zero în `N[k-1]`), mută $g_x$ în `N[k-1]` și scrie eticheta $x$ în `D[k-1]` (vârf exact **36 auxiliare**).
3. De-calculează `mask[0..7]` din etichetele scrise în `D[k..k_old-1]`, apoi convertește perechile `(v_i, g_i)` ale grupei $u$ ($m_u \le 8$) *in-place* în polinoamele locale exacte `(u << 3 | D_{u,j}, N_{u,j})` (inversa exactă a lui R6 `roll.py` / `labels8.py`, vârf 25 auxiliare).
4. După $u = 1$, grupa $u = 0$ (incluzând toate zerourile de umplere $X^{r-k}$!) rămâne deja în sloturile `0..k-1` cu biții superiori `000` și numărătorul netranslat $N_0$, în formatul exact R6 `h=9`. La retur se parcurg pașii exact în ordine inversă.

| Lot de verificare (Realizarea 2, $\mathbb{F}_{64} \to \mathbb{F}_8$) | Cazuri / grupuri | Grad max $r$ | Vârf auxiliare (dus / întors) | Erori |
|---|---:|---:|---:|---:|
| Cazuri adversariale R6 §4 (toate 35 într-o grupă, 2 grupe maxime egale de 8 și 4, reziduuri anulate multi-ordin $\deg N_u=0 < 3$, zerouri repetate $k=0\dots 35$, toate 35 în $u=0$) | 14 cazuri | 35 | **36 / 36** | **0** |
| Tabele independente R6 `tower6.npy` $\leftrightarrow$ `tower9.npy` (amprente SHA-256 verificate față de `receipts/tower.json`: `0437e5fd...cd01e8`, `356435b0...ee4599`) | 2.138 rânduri (incl. toate **136** rândurile de grad 35 într-o grupă) / **31.588 grupuri** | 35 | **36 / 36** | **0** |

---

## 5. Limite explicite și întrebări rămase deschise

1. **Intervalul $211 \le m \le 413$ la $q = 64, r = 35$:** Teoremele 1 și 2 exclud complet $m \le 210$ pentru $L(D)$ și $M \le 630$ pentru $L(D, N)$, iar Teorema 3 atinge limita strânsă $m = (2r-1)n$ pe $q=8, r=2,3,4$. Întrebarea dacă rangul minim pe $q=64, r=35$ este strict $414$ (sau depășește $210 + 36 = 246$) rămâne deschisă ca teoremă formală la $r=35$, deși densitatea de perechi ($2^{478,7}$ perechi de fibră în $2^{414}$ diferențe) și rezultatele exhaustive pe $q=8$ indică puternic $m_{\min} = 414$.
2. **Scalarea Realizării 2 la $\mathbb{F}_{4096} \to \mathbb{F}_{64}$:** Realizarea 2 folosește 56 de evaluări de puncte pe $\mathbb{F}_{64} \setminus \mathbb{F}_8$ ($u \in \{1,\dots,7\}, v \in \mathbb{F}_8$). Aplicată direct la $\mathbb{F}_{4096} \to \mathbb{F}_{64}$, ar necesita $63 \times 64 = 4.032$ evaluări, revenind la scanarea brută exclusă în R6. În schimb, pentru pasul al doilea al turnului ($h=6 \to h=9$), ea respectă strict limita de 36 de auxiliare pe grupe de grad până la 35 (costul în porți T al Realizării 2 nu a fost încă compilat/măsurat pe planuri de biți, deci `T_forward` și `T_inverse` globale rămân `null`).
3. **Realizarea 1 ($r=2$):** Este compilată și verificată la nivel de porți doar pentru $D$ (12 biți) la $r=2$ pe $\mathbb{F}_{64} \to \mathbb{F}_8$ (fără $N$ și fără extindere uniformă fără scanare la $r \ge 3$, unde rezultantul Galois are rădăcini false la coliziuni).
4. **Niciun circuit global sau scor nou:** Nu au fost compilate frontiera $h=6$, blocul $H$, faza sau un program cap-coadă la $Q=876$ sub plafonul de `251.855,432078 T`.

---

## 6. Reproducere

Din directorul `gemini_projection`, rularea deterministă prin `guard.py` (1 CPU logic, limită 295 MB angajament / 400 MB RSS, fără CUDA):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\gemini_projection'
$env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
```

*(Notă Windows PowerShell 5.1: deoarece `$env:CUDA_VISIBLE_DEVICES=''` elimină variabila din mediul procesului în .NET Framework, pe PowerShell 5.1 se setează explicit valoarea goală via `kernel32!SetEnvironmentVariableW('CUDA_VISIBLE_DEVICES','')` înainte de `python -I -B ..\guard.py check.py`; pe PowerShell 7.5+ comanda de mai sus rulează direct.)*

Rezultat măsurat în [receipt.json](receipt.json): `GUARD peak_RSS_bytes 83214336`, `time_s 49.239`, zero erori pe toate cele 6 suite.

---

## 7. Surse matematice primare verificate

1. **C. Chevalley**, *Démonstration d'une hypothèse de M. Artin*, Abhandlungen aus dem Mathematischen Seminar der Universität Hamburg **11** (1935), 73–75; **E. Warning**, *Bemerkung zur vorstehenden Arbeit von Herrn Chevalley*, ibid. **11** (1935), 76–83.
2. **J. Ax**, *Zeroes of polynomials over finite fields*, American Journal of Mathematics **86**(2) (1964), 255–261.
3. **H. Niederreiter**, *Permutation polynomials in several variables over finite fields*, Proceedings of the Japan Academy **46** (1970), 1001–1005; **R. Lidl & H. Niederreiter**, *Finite Fields*, Encyclopedia of Mathematics and its Applications Vol. 20, Cambridge University Press (1983), Cap. 7 §5.
4. **R. C. Bose & R. C. Burton**, *A characterization of flat spaces in a finite geometry and the uniqueness of the Hamming and the MacDonald codes*, Journal of Combinatorial Theory **1**(1) (1966), 96–104.
5. **R. E. Jamison**, *Covering finite fields with cosets of subspaces*, Journal of Combinatorial Theory, Series A **22**(3) (1977), 253–266; **A. E. Brouwer & A. Schrijver**, *The blocking number of an affine space*, Journal of Combinatorial Theory, Series A **24**(2) (1978), 251–253.
6. **E. Artin & O. Schreier**, *Eine Kennzeichnung der reell abgeschlossenen Körper*, Abhandlungen aus dem Mathematischen Seminar der Universität Hamburg **5** (1927), 225–231.
7. **Ø. Ore**, *On a special class of polynomials*, Transactions of the American Mathematical Society **35**(3) (1933), 559–584.
8. **H. Hasse**, *Theorie der höheren Differentiale in einem algebraischen Funktionenkörper mit vollkommenem Konstantenkörper bei beliebiger Charakteristik*, Journal für die reine und angewandte Mathematik **175** (1936), 50–54.
9. **M. Kalkbrener**, *A generalized Euclidean algorithm for computing triangular representations of algebraic varieties*, Journal of Symbolic Computation **15**(2) (1993), 143–167; **P. Aubry, D. Lazard & M. Moreno Maza**, *On the theories of triangular sets*, Journal of Symbolic Computation **28**(1–2) (1999), 105–124; **F. Rouillier**, *Solving zero-dimensional systems through the rational univariate representation*, AAECC **9**(5) (1999), 433–461.
10. **Surse locale interne citite (read-only):** `../../pair_council_06/RESULTS.md`, `../../pair_council_06/chair/OBSTRUCTION.md`, `../../pair_council_06/chair/TAIL.md`, `../../pair_council_06/synthesis/SYNTHESIS.md`, `../../pair_council_06/synthesis/graded.py`, `../../pair_council_06/synthesis/transfer.py`, `../../pair_council_06/chair/tower.py`, `../../pair_council_06/chair/roll.py`, `../../pair_council_06/receipts/tower.json`, `../../pair_council_06/receipts/obstruction.json`, `../../pair_council_05/astra_link/MATH.md`.
