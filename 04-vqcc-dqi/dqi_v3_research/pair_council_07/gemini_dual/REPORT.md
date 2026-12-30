<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 7 · `gemini_dual` · Transferul tangent prin algebră locală, momente pe scara Lazard, transpunere și reziduuri pe strate

## 1. Rezumat executiv și statutul probelor

Obiectivul pistei `gemini_dual` este reformularea transferului tangent $N \to T_j$ (și direct $S \to T_j$, împreună cu inversa) pe fibra de multiplicitate arbitrară $m \le 35$, **fără** calculul fiecărei coloane Taylor a normei deformate până la ordinul $h = 17$ din [SYNTHESIS.md](../../pair_council_06/synthesis/SYNTHESIS.md) și **fără** poziții, prefixe sau multiplicități furnizate de un oracol de referință.

**Statutul rezultatelor:**
- **VERIFIED (la nivel de cuvinte/polinoame):** trei identități algebrice exacte (A, B, C) și patru contraexemple finite decisive, verificate cu **zero erori** prin [check.py](check.py) și [receipt.json](receipt.json) pe **818 instanțe complete** ($h=6$ și $h=9$ — `18.231` grupe la $h=6$ și `21.955` grupe la $h=9$): `16` cazuri-limită adverse, toate cele `290` de cazuri comune din R6 (reproducând **octet cu octet** amprenta pachetelor compacte de 105 octeți `0e4e72182ee4805fd1d0a8247f65371489e3524d51ca3bebafba662c93507f89` din [norm.json](../../pair_council_06/receipts/norm.json) și toate cuvintele din `tower6.npy`/`tower9.npy` după verificarea SHA-256 față de [tower.json](../../pair_council_06/receipts/tower.json)) și `512` probe ponderate locale ($w_k^2$).
- **PROJECTED (exclusiv modele aritmetice de înmulțiri în corp, fără sinteză de porți):** în modelul de evaluare Lagrange/Barrett comparabil cu [SYNTHESIS.md §6](../../pair_council_06/synthesis/SYNTHESIS.md), **Identitatea A** reduce transferul tangent la $q=64$ pe martorul critic Astra $h=17$ (`astra_w2`) de la `14.280` produse tangente (`21.630` totale, doar plierile) la **`1.394`** produse complete (cu normalizări și translații incluse, factor **10,2$\times$**), iar pe cazul extrem $m=35$ cu 34 de anulări consecutive la **`434`** produse (factor **33$\times$**). Pe toate cele 818 instanțe (inclusiv cele 16 partiții extreme), maximul global al Identității A este **`7.907`** produse la dus ($S[0..69] \to T_j$) și **`8.483`** la întors ($T_j \to S[0..34]$, fără $D$).
- **NICIUN SCOR NOU ȘI NICIUN CIRCUIT COMPILAT LA $Q=876$:** `T_forward`, `T_inverse` și `peak_Q` sunt raportate explicit ca `null` în [handoff.json](handoff.json). Producerea lui $(F, P_j)$ este separată explicit (§5), iar compilația reversibilă la $Q=876$ (36 de fire curate) pentru aritmetică polinomială cu grade $d_j, c_m, m$ dependente de starea cuantică rămâne deschisă. Statutul **CERTIFIED** aparține exclusiv arhivei istorice `#76`.

---

## 2. Cadrul algebric și baza locală exactă

Lucrăm în $K = \mathrm{GF}(4096)$ cu polinomul primitiv `0x1053` și baza aliniată din [tower.py](../../pair_council_06/chair/tower.py): pentru $q = 64$, $(g, \delta) = (\gamma, \delta_{64}) = (12, 937)$; pentru $q = 8$, $(g, \delta) = (\beta, \delta_8) = (70, 1)$. Fiecare etichetă $x \in \mathrm{GF}(q^2)$ se scrie unic $x = v + g u$, cu $u = \pi(x) = (x^q + x)/\delta \in B = \mathrm{GF}(q)$ și $v = x + g u \in B$.

Pentru o intrare validă cu $k \le 35$ etichete nenule distincte $x$, amplitudini nenule $g_x \in K^\times$ și $p = 35 - k$ perechi de umplere $(0,0)$ la stânga:
$$D(X) = X^p \prod_{x} (X + x) = \prod_{u \in \operatorname{supp}(F)} D_u(X + g u), \qquad \frac{N(X)}{D(X)} = \sum_x \frac{g_x}{X + x} = \sum_{i=0}^\infty S_i X^{-1-i} = \sum_u \frac{N_u(X + g u)}{D_u(X + g u)}.$$

Polinomul proiectat $F(Z) = \prod_u (Z + u)^{m_u} \in B[Z]$ de grad $r = \deg D$ admite filtrarea fără pătrate ([graded.py](../../pair_council_06/synthesis/graded.py), optimizată prin folosirea lui $Z^q+Z$ o singură dată):
$$G_1 = \gcd\big(F,\; (Z^q + Z) \bmod F\big), \qquad F_1 = F / G_1, \qquad G_j = \gcd(F_{j-1}, G_{j-1}), \qquad F_j = F_{j-1} / G_j \quad (j \ge 2),$$
cu $G_M \mid \dots \mid G_1 \mid (Z^q + Z)$ și $\sum_{j=1}^M \deg G_j = r$. Definim **stratele de multiplicitate exactă** (descompunerea fără pătrate, Yun 1976):
$$K_m(Z) := \frac{G_m(Z)}{G_{m+1}(Z)} \qquad (1 \le m \le M,\;\; G_{M+1} := 1).$$
Polinoamele $K_m \in B[Z]$ sunt fără pătrate, două câte două prime între ele, $F = \prod_{m=1}^M K_m^m$, iar $\sum_{m=1}^M m \deg K_m = r$. La $r = 35$, deoarece $1 + 2 + \dots + 8 = 36 > 35$, pot coexista **cel mult 7 strate netriviale** ($\deg K_m > 0$). În pachetul compact R6 de 840 de biți, pentru $1 \le j \le M$, polinoamele $P_j \in B[Z]_{<\deg G_j}$ și $T_j \in K[Z]_{<\deg G_j}$ satisfac la fiecare $u$ cu $m_u \ge j$:
$$P_j(u) = [Y^{m_u - j}] D_u(Y), \qquad T_j(u) = [Y^{m_u - j}] N_u(Y).$$

---

## 3. Cele trei reformulări exacte ale transferului tangent

### 3.1. Identitatea A: Proiecție Artin–Schreier, momente pe scara Lazard și transpunere ($S[0..69] \leftrightarrow T_j$)

**Teorema 1 (Idempotentul Artin–Schreier și invarianța funcționalei $\Lambda_S$).**
*În algebra locală $\mathcal{A} = K[X]/(D(X))$, fie $U := \pi(X) \bmod D(X) = \frac{X^q + X}{\delta} \bmod D(X)$, $\widehat{U} := U^{64} \bmod D(X)$ și $\widehat{V} := X + g \widehat{U} \bmod D(X)$. Pentru orice $q \in \{64, 8\}$ și orice umplere $0 \le p \le 35 < 64$, sub izomorfismul CRT $\mathcal{A} \cong \prod_u K[Y]/(D_u(Y))$ ($Y = X + g u$) avem:*
$$\widehat{U} \equiv u \pmod{D_u(X + g u)}, \qquad \widehat{V} \equiv X + g u \pmod{D_u(X + g u)}, \qquad G_1(\widehat{U}) \equiv 0 \pmod{D(X)}.$$
*Mai mult, funcționala $\Lambda_S(Q) := \sum_x g_x Q(x) = \operatorname{Res}_\infty\!\big(\frac{Q(X) N(X)}{D(X)} dX\big)$ anulează componenta nilpotentă $K[Y]/(Y^p)$ (întrucât $X^p \mid N$), deci nu necesită ridicarea la puterea 64:*
$$L_{k, b} := \Lambda_S\big( U(X)^b X^k \big) = \Lambda_S\big( \widehat{U}(X)^b X^k \big) = \sum_{u:\,G_1(u)=0} u^b r_{u, k}, \qquad r_{u, k} := \sum_{x:\,\pi(x)=u} g_x x^k.$$

*Demonstrație.* Pe orice fibră $u \neq 0$, rădăcinile lui $D_u(Y)$ sunt distincte în $B$, deci $D_u(Y) \mid (Y^q + Y)$ și $\pi(Y + g u) = u + (Y^q + Y)/\delta \equiv u \pmod{D_u(Y)}$, cu $u^{64} = u$ ($u \in \mathbb{F}_q \subseteq \mathbb{F}_{64}$). La $u = 0$, $D_0(Y) = Y^p \widetilde{D}_0(Y)$ cu $\gcd(Y^p, \widetilde{D}_0) = 1$ și $\widetilde{D}_0 \mid (Y^q + Y)$; pe $\widetilde{D}_0$ avem $\pi(Y) \equiv 0$, iar pe $Y^p$ avem $Y \mid \pi(Y) \implies Y^{64} \mid \pi(Y)^{64} \implies \widehat{U} \equiv 0 \pmod{Y^p}$ deoarece $p \le 35 < 64$. Pentru $U$ simplu, $U(x) = \pi(x) = u_x$ pe toate rădăcinile reale $x \neq 0$, iar $g_0 = 0$ pe toate zerourile de umplere, deci $\Lambda_S(U^b X^k) = \sum_{x \neq 0} g_x u_x^b x^k = \Lambda_S(\widehat{U}^b X^k)$. $\square$

**Teorema 2 (Transfer direct $S[0..69] \to (T_1, \dots, T_M)$ prin proiecție de puteri baby-step/giant-step și recuperare triunghiulară pe strate).**
1. *Pasul A (Cele 35 de momente pe scara Lazard):* La $q = 64$, calculul lui $U = (X^{64} + X)/\delta \bmod D(X)$ cere **o singură reducere de monom** $X^{64} \bmod D$. Pentru fiecare $0 \le k < M$ și $0 \le b < d_{k+1} = \deg G_{k+1}$, funcționala translatată $\Lambda^{(k)} := X^k \cdot \Lambda_S$ are vectorul de momente $(\Lambda^{(k)}(X^0), \dots, \Lambda^{(k)}(X^{34})) = (S_k, \dots, S_{k+34})$, disponibil **direct** în intrarea brută $S[0..69]$ (deoarece $k + 34 \le 34 + 34 = 68 \le 69$), fără a construi $N(X)$. Prin proiecție de puteri (Shoup 1994; Bostan–Lecerf–Schost 2003) cu pas fix $s = 6$:
   - calculăm pașii mici $U^0, U^1, \dots, U^{\min(6, d_1)} \bmod D$ (cel mult 5 înmulțiri mod $D$),
   - pe fiecare rând $k$, aplicăm pasul mare (înmulțire transpusă $U^6 \cdot \Lambda^{(k)}$ mod $D$) de $\lfloor (d_{k+1} - 1)/6 \rfloor$ ori. Numărul total de pași mari peste **orice** partiție a lui 35 este:
     $$\sum_{k=0}^{M-1} \left\lfloor \frac{d_{k+1} - 1}{6} \right\rfloor \le \left\lfloor \frac{35 - M}{6} \right\rfloor \le 5$$
     (și **0 pași mari** pe toate cazurile de multiplicitate înaltă cu $d_1 \le 6$, inclusiv $m \in \{17, 18, 35\}$).
2. *Pasul B (Recuperare triunghiulară netranslatată pe strate $K_m$):* Pe fiecare strat activ $K_m$ ($\deg K_m > 0$, cel mult 7 strate), fie locatorul local netranslatat
   $$\mathbf{D}_m^{\mathrm{untr}}(Z, X) := \mathbf{D}_m(Z, X + g Z) = X^m + \sum_{a=1}^m P_{m, a}^{\mathrm{untr}}(Z) X^{m-a} \in \big(K[Z]/(K_m)\big)[X].$$
   Momentele locale netranslatate $\mathbf{r}_{m, k}(Z) \in K[Z]/(K_m)$ satisfac recurența liniară de ordin $m$:
   $$\mathbf{r}_{m, k}^{\mathrm{pred}} := \sum_{a=1}^{\min(k, m)} P_{m, a}^{\mathrm{untr}} \, \mathbf{r}_{m, k-a} \pmod{K_m}, \qquad \mathbf{r}_{m, k} = \mathbf{r}_{m, k}^{\mathrm{pred}} + \mathbf{1}_{m \ge k+1}\big(T_{k+1}^{\mathrm{untr}} \bmod K_m\big).$$
   Pentru $k = 0, \dots, M - 1$, la fiecare $0 \le b < d_{k+1}$, scăderea urmelor prezise anulează automat toate stratele deja încheiate ($m \le k$, prin teorema Cayley–Hamilton pentru $\mathbf{D}_m^{\mathrm{untr}}$):
   $$\sigma_{k+1, b}^{\mathrm{untr}} := L_{k, b} + \sum_{m:\,\deg K_m > 0} \operatorname{Tr}_{K_m / K}\!\big( Z^b \mathbf{r}_{m, k}^{\mathrm{pred}}(Z) \big) = \sum_{u:\, G_{k+1}(u) = 0} u^b \, T_{k+1}^{\mathrm{untr}}(u).$$
   Prin formula de reziduu Euler–Lagrange pe polinomul fără pătrate $G_{k+1} \mid (Z^q + Z)$:
   $$T_{k+1}^{\mathrm{untr}}(Z) \equiv \left[ G_{k+1}(Z) \sum_{b=0}^{d_{k+1}-1} \sigma_{k+1, b}^{\mathrm{untr}} Z^{-1-b} \right]_{\ge 0} \cdot \big(G_{k+1}'(Z)\big)^{q-2} \pmod{G_{k+1}(Z)}.$$
   Translatarea finală $\mathbf{N}_m(Z, Y) = \mathbf{N}_m^{\mathrm{untr}}(Z, Y + g Z)$ pe fiecare strat activ și recombinarea CRT în $G_j$ furnizează exact $(T_1, \dots, T_M)$, păstrând **toate** anulările (inclusiv $r_{u,0} = \dots = r_{u, m-2} = 0$ la $m = 35$).

**Teorema 3 (Inversa comună $(F, P_j, T_j) \to S[0..69]$ fără $D(X)$ și fără rădăcini).**
*Pe fiecare strat activ $K_m$, translatăm $\mathbf{D}_m, \mathbf{N}_m$ cu $g Z$ și rulăm recurența de ordin $m$: $\mathbf{r}_{m, k} = T_{m, k+1}^{\mathrm{untr}} + \sum_{a=1}^{\min(k, m)} P_{m, a}^{\mathrm{untr}} \mathbf{r}_{m, k-a} \pmod{K_m}$. Atunci, exclusiv prin urma de ordin zero (produs scalar $B \times K$ cu vectorul urmei $\operatorname{Tr}_{K_m}(Z^b) \in B$):*
$$S_k = \sum_{m:\,\deg K_m > 0} \operatorname{Tr}_{K_m / K}\!\big(\mathbf{r}_{m, k}(Z)\big) \qquad (0 \le k < 70),$$
*iar pe stratul dominant $m = 1$, calculul lui $\operatorname{Tr}_{K_1}(T_{1,1}^{\mathrm{untr}} (P_{1,1}^{\mathrm{untr}})^k)$ folosește același principiu de transpunere baby-step/giant-step ($s = 6$). Echivalent, în $\mathcal{B} = K[Z]/(G_1)$ cu extensiile prin zero $\widehat{P}_j, \widehat{T}_j$, seria generatoare este:*
$$\sum_{i=0}^\infty S_i t^{i+1} = \operatorname{Tr}_{\mathcal{B}/K}\!\left( \frac{\widetilde{\mathbf{N}}\!\left(\frac{t}{1 + g Z t}\right)}{\widetilde{\mathbf{D}}\!\left(\frac{t}{1 + g Z t}\right)} \right).$$

---

### 3.2. Identitatea B: Reziduu direct pe stratul de multiplicitate $m$ și inversare fără ramificații ($N \to T_j$)

**Teorema 4 (Reziduu pe strat și lanț aditiv de 6/5 înmulțiri).**
*Pe fiecare strat activ $K_m = G_m / G_{m+1}$, în inelul $\mathcal{B}_m[Y] = (K[Z]/(K_m))[Y]$, polinomul monic $\mathbf{D}_m(Z, Y) = Y^m + \sum_{j=1}^m (P_j \bmod K_m) Y^{m-j}$ divide exact $D(Y + g Z)$, iar cofactorul $\mathbf{E}_m(Z, Y) := D(Y + g Z) / \mathbf{D}_m(Z, Y)$ este unitate în $\mathcal{B}_m[Y]/(\mathbf{D}_m)$ cu inversa exactă fără ramificații euclidiene:*
$$\mathbf{E}_m(Z, Y)^{-1} \equiv \mathbf{E}_m(Z, Y)^{64(q^2 - 1) - 1} \pmod{\mathbf{D}_m(Z, Y)}, \qquad \mathbf{N}_m(Z, Y) \equiv N(Y + g Z) \cdot \mathbf{E}_m(Z, Y)^{-1} \pmod{\mathbf{D}_m(Z, Y)}.$$

*Demonstrație.* La fiecare rădăcină $u$ a lui $K_m$, rădăcinile lui $D_u(Y)$ aparțin subcorpului $B$, în timp ce rădăcinile lui $E_u(Y) = \prod_{w \neq u} D_w(Y + g(u+w))$ sunt de forma $v' + g(w+u) \notin B$, deci $\gcd(D_u, E_u) = 1$. Pe orice rădăcină simplă $v \in B$ a lui $D_u$, $E_u(v) \in \mathbb{F}_{q^2}^\times \implies E_u(v)^{q^2 - 1} = 1$. Pe singura posibilă rădăcină multiplă $Y^p$ ($u = 0$, $p \le 35 < 64$), $E_0(Y) = c_0 (1 + Y B(Y))$ ($c_0 \in \mathbb{F}_{q^2}^\times$) dă $E_0(Y)^{64} \equiv c_0^{64} \pmod{Y^p}$, deci $(E_0^{64})^{q^2 - 1} \equiv (c_0^{q^2 - 1})^{64} = 1 \pmod{Y^p}$. Scriind $64 \cdot 4095 - 1 = 4094 \cdot 64 + 63$ ($4094 = 63 \cdot 64 + 62$) și $64 \cdot 63 - 1 = 62 \cdot 64 + 63$, lanțul aditiv $(a \to a^3 \to a^{15} \to a^{31} \to a^{62}, a^{63})$ calculează inversa exactă în **6 înmulțiri + 17 pătrate** ($q = 64$), respectiv **5 înmulțiri + 11 pătrate** ($q = 8$) în $\mathcal{B}_m[Y]/(\mathbf{D}_m)$, evitând complet divizorii lui zero din algoritmul lui Euclid peste $\mathcal{B}_m$. $\square$

---

### 3.3. Identitatea C: Baza Gröbner Lazard și dualitatea Krylov strict pe frontiera de 840 de biți (fără $D(X)$)

**Teorema 5 (Izomorfismul cu baza Gröbner Lazard, Lazard 1985; FGLM 1993).**
*Idealul $I = \ker\big(B[Z, Y] \to K[X]/(D(X)),\; Z \mapsto \widehat{U},\; Y \mapsto \widehat{V}\big)$ are baza Gröbner lexicografică ($Y \succ Z$) dată exact de pachetul compact R6 $(F, P_1, \dots, P_M)$:*
$$g_k(Z, Y) = G_{k+1}(Z)\left(Y^k + \sum_{j=1}^k \widehat{P}_j(Z) Y^{k-j}\right) \pmod{G_1(Z)}, \qquad k = 0, \dots, M \;\; (G_{M+1} = 1),$$
*cu scara monomială standard $\mathcal{B}_{\mathrm{std}} = \{Z^b Y^k : 0 \le k < M,\; 0 \le b < \deg G_{k+1}\}$ de dimensiune $\sum \deg G_j = r$. Prin urmare, exclusiv din $(F, P_j)$ (fără $D(X)$ și fără $S[35..69]$) se construiește matricea de înmulțire $M_X$ a lui $X = Y + g Z$ pe $K[Z, Y]/I$, cu polinomul caracteristic $D(X) = \det(X I + M_X)$ și relația Krylov $K(M_X, \mathbf{1}) \cdot \mathbf{m}_{\mathrm{stair}} = (S_0, \dots, S_{r-1})^T$, care dă o formulă directă $S[0..34] \to T_j$ strict pe starea de 840 de biți $(S[0..34], F, P_j)$.*

---

## 4. Patru contraexemple finite decisive (VERIFIED)

Toate cele 4 contraexemple sunt verificate constructiv în [check.py](check.py) (`verify_counterexamples`) și consemnate cu amprente în [receipt.json](receipt.json):

| Contraexemplu | Construcție explicită (intrare validă DQI) | Ce exclude decisiv |
|---|---|---|
| **CX1a** | $k=35$, $M=1$ (35 fibre distincte, fără coliziuni!), două suporturi cu același $F$ (`d70a103e...`) diferind într-un sufix, ponderi nenule cu același $S[0..34]$ (`35780864...`) | **Nicio formulă $S[0..34] \to T_j$ nu poate depinde numai de $F$ fără $P_j$**, nici măcar la multiplicitate $m = 1$ ($T_1$ diferă: `2fd18b7f...` vs `4ab0d448...`). |
| **CX1b** | $k=35$, două fibre $(16, 19)$, $N(X) = 1$, același $F$ și aceleași $P_1, \dots, P_{15}, P_{17}, \dots, P_{19}$; se schimbă doar $P_{16}$ (clasă afină pe $u=1$) | **Chiar cu $N$ și $F, P_1 \dots P_{15}$ fixe**, schimbarea exclusivă a lui $P_{16}$ pe fibra $u=1$ lasă $T_1 \dots T_{18}$ neschimbate și **modifică $T_{19}$ pe fibra complementară $u=2$**. |
| **CX2** | $p = 20$ zerouri de umplere + $15$ rădăcini reale | Pentru $p \ge 2$, proiecția simplă $U = \pi(X) \bmod D$ încalcă $G_1(U) \equiv 0 \pmod{D}$ și $\mathbf{E}_{20}^{4094} \mathbf{E}_{20} \not\equiv 1 \pmod{\mathbf{D}_{20}}$; idempotentul $\widehat{U} = U^{64}$ și exponentul $64(q^2-1)-1$ elimină complet eroarea, iar $U$ simplu rămâne exact în $\Lambda_S(U^b X^k)$ deoarece $X^p \mid N$. |
| **CX3** | $u = 3 \neq 0$, $m = 2$, rădăcină reală $v = 0$ ($g = 777$) și $v = 5$ ($g = 888$) | Polinomul reciproc $\widetilde{D}_3(W)$ are grad $1 < m = 2 = \deg \widetilde{N}_3(W)$, deci reducerea reciprocă naivă pierde exact $T_2(3) = 3029 \neq 0$; identitățile A, B, C păstrează exact acest termen. |

---

## 5. Separarea explicită a ipotezelor și a costului lui $(F, P_j)$

| Componentă / Metodă | Intrări asumate | Ieșire | Cost $(F, P_j)$ inclus? | Cost aritmetic eval-model (`max` / `medie w512`) [PROJECTED] | Statut $Q=876$ |
|---|---|---|---|---|---|
| **Identitatea A (directă, $q=64$)** | $S[0..69], D, F, P_j$ (+ $G_j, K_m$) | $T_1, \dots, T_M$ | **Nu (separat)** | **`7.907`** max / **`7.559`** medie (pe `astra_w2`: **`1.394`**; pe `m=35`: **`434`**) | Necompilat (`T=null`) |
| **Identitatea A (inversă $S[0..34]$, $q=64$)** | $F, P_j, T_j$ (**fără $D$!**) | $S[0..34]$ | **Nu (separat)** | **`8.483`** max / **`5.777`** medie (pe `astra_w2`: **`269`**; pe `m=35`: **`131`**) | Necompilat (`T=null`), stă în 840 biți |
| **Identitatea A (pasul $q=8$, toate grupele)** | $(D_u, N_u), F_u, P_{u,j}$ | $T_{u,j}$ / inversă | **Nu (separat)** | dus **`1.586`** max (`608` medie); întors **`807`** max (`148` medie) | Necompilat (`T=null`) |
| **Identitatea B (directă, $q=64$)** | $N, D, F, P_j$ (+ $G_j, K_m$) | $T_1, \dots, T_M$ | **Nu (separat)** | **`44.414`** max / **`37.520`** medie (pe `m=35`: **`121`**; pe `astra_w2`: **`4.285`**) | Necompilat (`T=null`) |
| **Identitatea C (directă $D$-free, $q=64$)** | $S[0..34], F, P_j$ (**fără $D$!**) | $T_1, \dots, T_M$ (+ $D$) | **Nu (separat)** | Inversare Krylov $35 \times 35$ ($O(r^3)$) — verificată pe 32 instanțe | Necompilat (`T=null`), stă în 840 biți |
| **Filtrarea $F \to (G_j, K_m)$** | $F$ | $G_1 \dots G_M, K_1 \dots K_M$ | **Separat (sub-etapă)** | **`1.992`** max / **`1.032`** medie (toate peste $B = \mathrm{GF}(64)$!) | Necompilat (`T=null`, GCD variabil) |
| **Producerea bazei $D \to (F, P_j)$** | $D$ | $F, G_j, P_1 \dots P_M$ | **Da (separat)** | **`26.914`** max / **`17.999`** medie (din care $F$: doar `210` produse $t=0$) | Deschis la $Q=876$ |
| *Referință R6 ([SYNTHESIS.md §6](../../pair_council_06/synthesis/SYNTHESIS.md))* | *$(N, D)$* | *Doar plierile $J_0, J_1$ la $h=17$* | *Include doar plierile $J_0$* | *`14.280` doar tangente / `21.630` total (= `599.760` / `908.460` T proiectat)* | *Necompilat (`T=null`)* |

**De ce $(F, P_j)$ și lățimea $Q = 876$ rămân separabile dar neînchise:**
1. **Separarea lui $(F, P_j)$:** În [check.py](check.py), `produce_FP_stratum` demonstrează constructiv că și baza $(F, P_j)$ se poate obține din $D$ **fără** coloane Taylor până la 17, prin $F = \delta^{-r}\operatorname{Norm}_\pi(D)$ (210 produse), stratele $D^{(m)} = \gcd(D, K_m(\widehat{U}))$ și relația monică minimă a lui $\widehat{V}_m$ peste $B[Z]/(K_m)$ (cost separat: max `26.914` eval-produse, medie `17.999` — care include însă GCD și sisteme liniare pe strate, încă necompilate reversibil).
2. **Problema lățimii ($Q = 876$ vs coexistența $D$ și $(F, P_j)$):** Frontiera $(S[0..34], F, P_j)$ ocupă exact $420 + 420 = 840$ de biți (lăsând 36 de ancile curate). Inversa A și directa C respectă strict această frontieră; directa A folosește $S[0..69]$ și $D$ (necesitând fuziune cu $H$ sau reconstrucția lui $D$ din $(F, P_j)$), iar directa B folosește $N, D$ și $(F, P_j)$.
3. **Evaluare onestă față de plafonul de `251.855,432 T` la $Q=876$:** Chiar în modelul optimist de produse izolate (42 CCX/produs, ignorând controalele, rutarea și diferența de lățime a subcorpurilor $B \times B$ / $B \times K$), suma dus–întors a transferului tangent A pe cel mai defavorabil caz (`7.907 + 8.483 = 16.390` produse) este încă de ordinul `~688k T` dacă toate produsele ar fi taxate la 42 CCX (deși o fracțiune substanțială din Pasul B și din inversă sunt produse $B \times K$ și $B \times B$ mult mai ieftine decât $K \times K$, iar pe `astra_w2` suma dus–întors este doar `1.394 + 269 = 1.663` produse $\approx$ `70k T`). Prin urmare, eliminarea exploziei Taylor $h = 17$ este **verificată algebric**, dar un circuit reversibil sub `251.855 T` la $Q = 876$ necesită încă (i) compilație fără ramificații dependente de gradele $d_j, c_m$, (ii) exploatarea costului redus al aritmeticii în $B = \mathrm{GF}(64)$ și (iii) cuplarea producerii lui $(F, P_j)$ cu $H$.

---

## 6. Tabelul rezultatelor experimentale (VERIFIED în [receipt.json](receipt.json))

| Caz / Lot | $M$ | $d_1$ | Strate | Pași mari | A Pas A (`eval` / `sb`) | A Pas B (`eval` / `sb`) | **A Total dus** (`eval` / `sb`) | **A Invers $S_{35}$** (`eval` / `sb`) | **B Total dus** (`eval` / `sb`) | $q=8$ A dus (`eval`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_zeros_k0` ($k=0$) | 35 | 1 | 1 | 0 | 267 / 1.054 | 38 / 38 | **305** / 1.092 | **0** / 0 | **2** / 2 | 1.375 |
| `single_fiber_m35_34_cancellations` | 35 | 1 | 1 | 0 | 265 / 1.052 | 169 / 169 | **434** / 1.221 | **131** / 131 | **121** / 121 | 1.586 |
| `astra_w1_a` (19+16 coset) | 19 | 2 | 2 | 0 | 1.071 / 3.938 | 114 / 114 | **1.185** / 4.052 | **53** / 53 | **2.287** / 2.287 | 836 |
| `astra_w2_a/b` ($h=17$, 16 anulări) | 18 | 2 | 2 | 0 | 1.132 / 4.130 | 262 / 262 | **1.394** / 4.392 | **269** / 269 | **4.285** / 4.285 | 1.083 |
| `double_fiber_18_17_full_cancel` | 18 | 2 | 2 | 0 | 1.078 / 3.816 | 189 / 189 | **1.267** / 4.005 | **259** / 259 | **8.011** / 8.011 | 1.328 |
| `tie_17_17_1` | 17 | 3 | 2 | 0 | 1.371 / 6.580 | 540 / 607 | **1.911** / 7.187 | **921** / 1.060 | **10.772** / 11.747 | 1.092 |
| `seven_strata_1_2_3_4_5_6_14` | 14 | 7 | 7 | 1 | 2.260 / 16.310 | 2.292 / 2.648 | **4.552** / 18.958 | **1.710** / 1.710 | **15.280** / 15.280 | 823 |
| `partition_18_plus_17x1` | 18 | 18 | 2 | 2 | 2.292 / 18.550 | 4.880 / 24.748 | **7.172** / 43.298 | **3.446** / 10.886 | **28.648** / 94.139 | 956 |
| `distinct_35_fibers_M1` | 1 | 35 | 1 | 5 | 3.403 / 26.285 | 2.089 / 15.684 | **5.492** / 41.969 | **8.483** / 43.859 | **37.935** / 323.767 | 385 |
| **Lot R6 comun (`290` cazuri) medie** | — | — | 2,6 | 3,2 | 2.672 / 20.685 | 2.844 / 11.458 | **5.517** / 32.143 | **3.776** / 11.844 | **23.620** / 84.153 | 703 |
| **Lot ponderat (`512` probe) medie** | — | — | 3,3 | 4,1 | 3.112 / 23.954 | 4.448 / 20.167 | **7.559** / 44.121 | **5.777** / 17.633 | **37.520** / 135.882 | 608 |
| **Maxim global (toate `818` instanțe)** | 35 | 35 | 7 | **5** | **3.403** / 26.285 | **4.982** / 30.327 | **7.907** / 53.987 | **8.483** / 43.859 | **44.414** / 323.767 | **1.586** |

**Concluzie cantitativă comparativă:**
- **Identitatea A domină categoric Identitatea B** pe distribuția reală ponderată (`7.559` vs `37.520` medie eval-produse, factor **5,0$\times$**) și rămâne strict sub `7.907` produse pe **orice** partiție de la $M=1$ până la $M=35$, eliminând explozia $h=17$ a normei deformate.
- **Identitatea B** este cea mai compactă expresie în formă închisă direct din $N$ pe strate de multiplicitate înaltă cu $c_m$ mic (doar `121` produse la $m=35$), demonstrând totodată inversarea complet fără ramificații euclidiene prin exponentul $64(q^2-1)-1$.
- **Identitatea C** demonstrează riguros că starea de 840 de biți $(S[0..34], F, P_j)$ conține întreaga informație necesară fără a stoca $D(X)$, prin structura de bază Gröbner Lazard.

---

## 7. Reproducere și verificarea amprentelor

Comanda completă de reproducere (PowerShell 7.5+, CPU unic, fără GPU, memorie limitată prin `..\guard.py`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\gemini_dual'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py
```

*(Notă Windows PowerShell 5.1: atribuirea `$env:CUDA_VISIBLE_DEVICES=''` șterge variabila în PS 5.1; `guard.py` cere șir vid `""`, comportament nativ în `pwsh` 7.5+, la fel ca în [replay.ps1](../../pair_council_06/replay.ps1).)*

- **Timp de execuție măsurat (`guard.py`):** `180,605 s` (`180,085 s` în script).
- **Vârf memorie RSS (`guard.py`):** `116.248.576` octeți (`110,9 MB` < limita `295 MB` / `400.000.000` octeți).
- **Amprente externe R6 verificate înainte de citire:**
  - `tower6.npy`: `0437e5fdd1f9c1eccca3b4b6a056ba16f4fa252c4bb49a2e1c908210edcd01e8`
  - `tower9.npy`: `356435b0f660551a2fe52c6e37eb7098d28c1e3f4f234ed218ff23a21bee4599`
  - `common (102.440)`: `2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`
  - **Pachete compacte (290 comune, reproduse independent de Identitatea A):** `0e4e72182ee4805fd1d0a8247f65371489e3524d51ca3bebafba662c93507f89` (identic cu [norm.json](../../pair_council_06/receipts/norm.json)).

---

## 8. Surse matematice primare verificate

1. **D. Lazard (1985)**, *"Ideal bases and primary decomposition: case of two variables"*, *Journal of Symbolic Computation*, Vol. 1, Issue 3, pp. 261–270 — structura bazelor Gröbner lexicografice pentru ideale bivariate zero-dimensionale (Teorema 5).
2. **V. Shoup (1994)**, *"Fast construction of irreducible polynomials over finite fields"*, *Journal of Symbolic Computation*, Vol. 17, pp. 371–391 — compunerea modulară și proiecția de puteri ca probleme duale (principiul baby-step/giant-step în Teoremele 2 și 3).
3. **A. Bostan, G. Lecerf, É. Schost (2003)**, *"Tellegen's Principle into Practice"*, *ISSAC '03*, pp. 34–41 — transpunerea efectivă a înmulțirii/diviziunii modulare și a proiecției de puteri (pasul mare `transpose_mul_mod_D`).
4. **A. Bostan, B. Salvy, É. Schost (2003)**, *"Fast algorithms for zero-dimensional polynomial systems using duality"*, *Applicable Algebra in Engineering, Communication and Computing (AAECC)*, Vol. 14, pp. 239–272 — structura de $\mathcal{A}$-modul a dualului $\widehat{\mathcal{A}}$ și parametrizări raționale fără ipoteza de poziție generică (forma Teoremelor 1, 2 și 5).
5. **J.-C. Faugère, P. Gianni, D. Lazard, T. Mora (1993)**, *"Efficient computation of zero-dimensional Gröbner bases by change of ordering"*, *Journal of Symbolic Computation*, Vol. 16, Issue 4, pp. 329–344 — schimbarea bazei algebrei cât prin matrici de înmulțire (FGLM / $M_X$ în Teorema 5).
6. **E. Kunz (2008)** (cu D. A. Cox și A. Dickenstein), *Residues and Duality for Projective Algebraic Varieties*, AMS; **M. Elkadi, B. Mourrain (2007)**, *Introduction à la résolution des systèmes polynomiaux*, Springer (*Mathématiques et Applications*, Vol. 59); **B. Mourrain (1999)**, *"A new criterion for normal form algorithms"*, *AAECC-13*, LNCS 1719, pp. 430–443 — dualitatea reziduului, urma și forme normale în algebre zero-dimensionale.
7. **D. Y. Y. Yun (1976)**, *"On square-free decomposition algorithms"*, *SYMSAC '76*, pp. 26–35, DOI `10.1145/800205.806320` — descompunerea fără pătrate $F = \prod K_m^m$.
8. **D. G. Cantor (1989)**, *"On arithmetical algorithms over finite fields"*, *Journal of Combinatorial Theory, Series A*, Vol. 50, Issue 2, pp. 285–300, DOI `10.1016/0097-3165(89)90020-4`; **S. Gao, T. Mateer (2010)**, *"Additive Fast Fourier Transforms Over Finite Fields"*, *IEEE Trans. Inf. Theory*, Vol. 56, No. 12, pp. 6265–6272, DOI `10.1109/TIT.2010.2079016` — proiecții aditive / Artin–Schreier în caracteristică 2.
9. **E. Kaltofen, V. Shoup (1998)**, *"Subquadratic-time factoring of polynomials over finite fields"*, *Mathematics of Computation*, Vol. 67, No. 223, pp. 1179–1197, DOI `10.1090/S0025-5718-98-00944-2` — tehnici baby-step/giant-step și algebră liniară black-box peste corpuri finite.
10. **V. Y. Pan (2001)**, *Structured Matrices and Polynomials: Unified Superfast Algorithms*, Birkhäuser — matrici Vandermonde confluente, interpolare Hermite și dualitate prin structură de deplasare.
