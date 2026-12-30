<!-- SPDX-License-Identifier: Apache-2.0 -->
# Modul de aproximare modulară simultană, baze Popov deplasate și reducere pe două locuri (`neon_module`)

*Cercetare originală Apache-2.0 pentru reperul structurat Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F} = \mathrm{GF}(4096)$ (caracteristică $2$). Importă exclusiv în regim de citire utilitarele consiliului din [shared.py](../shared.py), [core.py](../../free_width_arch_01/chair/core.py), [lifting.py](../../free_width_arch_01/chair/lifting.py), [pivot.py](../../free_width_arch_01/chair/pivot.py), [price.py](../../free_width_arch_01/chair/price.py) și biblioteca de porți reversibile din [neon_blocks/check.py](../../free_width_arch_01/neon_blocks/check.py) / [neon_walk/check.py](../../s3_chien_s2_council_01/neon_walk/check.py) (credite upstream păstrate: Syed Asad Ali / Matt Liston / Arena). Fără acces la fișiere `.kmb`/`.kmx`, fără verificator oficial, fără build.*

---

## 1. Rezumat executiv și verdict

**CERTIFIED (ancoră nemodificată).** Arhiva `#76` rămâne singura soluție certificată: $Q_{\text{biți}} = 889$, $T = 325.266,92369466147$, scor **$306,231705418\text{ B}$** (cu $R_0 = 1,1912604648115832$ și $132.891,804150\text{ T}$ în afara frontului). În întreg raportul, $Q(z)$ desemnează polinomul cofactor stâng, iar $Q_{\text{biți}}$ desemnează lățimea totală a circuitului în qubiți.

**VERIFIED (algebră pe cuvinte, 0 erori, 0 cuvinte $F_r$ materializate).** Pornind exclusiv din intrarea vie de $70$ de cuvinte ($840$ qubiți) $(D = D_1 \text{ cu } D(0)=1 \text{ implicit}, Q = Q_1, E)$ de dimensiuni $(m, m, 2r)$ ($m + r = 35$), am demonstrat structura completă a modulului pe două locuri
$$A E \equiv u \pmod{z^{2r}}, \qquad A \equiv z^2 Q u \pmod{D}, \qquad A = D v + z^2 Q u,$$
și am verificat exact trei familii de algoritmi care rezolvă direct pentru $(u, v)$ și $A$ **fără a materializa seria $F_r = D E / (1 + z^2 Q E) \bmod z^{2r}$** (zero coeficienți ai lui $F_r$ sau $F_r^{-1}$ calculați vreodată), împreună cu inversa exactă fără istoric și fără involuție Möbius
$$E = \frac{u}{D v + z^2 Q u} \pmod{z^{2r}}.$$
Verificarea acoperă integral cele **102.400** sindroame ponderate, **14** martori istorici, **631** instanțe dirijate (toate cele 19 tăieturi $m = 0 \dots 18$, inclusiv $E = 0$, $E_0 = 0$, $Q_0 = 0$, $\deg D < m$ și soluții completate neunice) și contraexemple sintetice/fizice dedicate:
1. **Obstrucția deplasării diagonale pentru $\deg D < m$ (Teorema 2):** demonstrăm că atunci când $d = \deg_z D < m$ și $\deg Q \ge d$, cele $\Delta = m - d$ condiții lipsă din congruența $\bmod D$ migrează la locul $\infty_z$ ca $[z^k](A + z^2 Q u) = 0$ pentru $d + r < k \le m + r$. Pe instanțe fizice RS de pondere $35$ cu $D_{18} = 0$, **nicio deplasare diagonală** $(s_1, s_2)$ în coordonatele $(A, u)$ nu poate izola soluția adevărată $(A_{\min}, u_{\min})$. Soluția exactă este fie omogenizarea în $X = 1/z$ prin $d(X) = X^m D(1/X)$ (întotdeauna monic de grad exact $m$), fie izomorfismul $\Psi^{-1}$ în coordonatele $(v, u)$ cu deplasare uniformă $(0, 1)$.
2. **Trei rezolvări directe fără $F_r$:**
   - **M-1 (asimetric Locul 1 $\to$ Locul 2+$\infty$):** calculează baza $(0, m+1)$-Popov $B_1$ a modulului $\mathcal{M}_1 = \{A E + u \equiv 0 \bmod z^{2r}\}$, apoi rezolvă problema modulară de grad $m$ modulo $d(X) = X^m D(1/X)$ cu deplasare $(k_1, k_0)$ ($k_0 + k_1 = m - 1$), recuperând exact deficitul $a = (m - 1) - \mu_0$.
   - **M-2 (auto-similar `Direct-Split` pe $(D, Q, E)$):** avansează tăietura $m \to m + r_1'$ prin $(A_1, B_1) = (D v_1 + z^2 Q u_1, D q_1 + z^2 Q p_1)$ și actualizarea pur liniară unitriunghiulară $E_{\text{nou}} = ((A_1 E + u_1)/z^{2r_1'})/D \bmod z^{2(r - r_1')}$, eliminând complet $Q$ la cazul de bază $r = 1$ ($D v E \equiv u \bmod z^2$).
   - **M-3 (intercalare pas-cu-pas Beckermann–Labahn M-Basis pe $\mathcal{M}_{v,u}$):** urmărește simultan $(v_i, u_i, A_i)$ cu discrepanțe $\Delta_i = [z^k](A_i E) \oplus u_{i, k}$.
3. **Obstrucții finite de rang afin peste $\mathbb{F}_2$ (Teorema 6, fără matrice polinomială gratuită):** pe 2.048 de rânduri reale ponderate de pondere înaltă cu $m = 18$, stocarea simultană afină a matricelor intermediare depășește sever $889$ qubiți (și în mai multe cazuri chiar plafonul superior al rundei, $1.150$ qubiți).
4. **VERIFIED pe porți reversibile exacte (`ImplicitA_over_D_Kernel`):** am compilat și verificat bit-cu-bit (ambele sensuri, curățare completă a auxiliarelor, conservarea fazei externe și verificarea individuală a fiecărui semn HMR pe toate cele **102.400** ponderate + **14** istorice + **631** dirijate + **256** sintetice, zero erori) nucleul liniar implicit cel mai dificil al tranziției pe două locuri, $y \longleftrightarrow \frac{D v_1 + z^2 Q u_1}{D} y \bmod z^{16}$, la lățime de vârf **$Q_{\text{biți}} = 888 \le 889$** ($4$ cuvinte libere, panouri de cel mult $3$ cuvinte din $A_1$ șterse cu $0\text{ T}$ prin HMR, interpolare Tellegen cu un singur cuvânt de lucru).

**PROJECTED (ecran condiționat exact pe $Q_{\text{biți}} = 889 \dots 1.150$ și decizie).** Cu nicio matrice polinomială gratuită și contabilizare reversibilă onestă, **toate cele trei familii modulare (M-1 reversibil Bennett, M-2 `Direct-Split`, M-3 M-Basis) depășesc strict pragul de $300\text{ B}$ pe toate cele 262 de lățimi $Q_{\text{biți}} \in [889, 1150]$**, inclusiv după acordarea creditului disjunct de $+5.712\text{ T}$ pentru înlocuirea producerii lui $A$ în fuziunea de la rădăcină. Inclusiv contrastul diagnostic bazat pe identitatea reciprocă $F_r^{-1} = (E^{-1} + z^2 Q)/D$ (care încalcă obiectivul nematerializării și se blochează la $E_0 = 0$) depășește $300\text{ B}$ chiar sub o limită inferioară imposibil de favorabilă pentru $E^{-1}$. **Verdict:** rezultat negativ net și verificat pentru aceste familii modulare (`build: false`, `net_saving: null`), fără a exclude universal alte reprezentări algebrice ale frontului întreg.

---

## 2. Structura algebrică a modulului pe două locuri și demonstrații

Fie $\mathbb{F} = \mathrm{GF}(4096)$ ($\mathrm{char}\,\mathbb{F} = 2$), $m \in \{0, 1, \dots, 18\}$, $r = 35 - m$, $D(z) \in \mathbb{F}[z]$ cu $D(0) = 1$ și $d := \deg_z D \le m$, $Q(z) \in \mathbb{F}[z]$ cu $\deg_z Q < m$, și $E(z) \in \mathbb{F}[z]/(z^{2r})$. Pentru $m \ge 1$, convergentul stâng satisface identitatea Bézout $N_1 Q + D P_1 = z^{2m - 2}$; întrucât $D(0) = 1$, rezultă $\gcd(D, z) = 1$, deci $\gcd(D, Q) = 1$ și $\gcd(D, z^2 Q) = 1$.

### Teorema 1 (Izomorfismul modulelor și determinanții)
*Ipoteză:* $D(0) = 1$, $\deg D \le m$, $\deg Q < m$, $E \in \mathbb{F}[z]/(z^{2r})$ arbitrare (nu se presupune $\deg D = m$, $E_0 \neq 0$, $E \neq 0$ sau $Q_0 \neq 0$).
Definim sub-modulele $\mathbb{F}[z]$-libere de rang $2$:
$$\mathcal{M}_{A, u} := \bigl\{(A, u) \in \mathbb{F}[z]^2 \;\big|\; A E + u \equiv 0 \pmod{z^{2r}},\; A + z^2 Q u \equiv 0 \pmod{D}\bigr\},$$
$$\mathcal{M}_{v, u} := \bigl\{(v, u) \in \mathbb{F}[z]^2 \;\big|\; v \cdot (D E) + u \cdot (1 + z^2 Q E) \equiv 0 \pmod{z^{2r}}\bigr\}.$$
*Demonstrație:* Aplicația $\mathbb{F}[z]$-liniară $\Psi(v, u) := (D v + z^2 Q u,\; u) = (v, u)\begin{pmatrix} D & 0 \\ z^2 Q & 1 \end{pmatrix}$ are determinant $D(z)$ și trimite bijectiv $\mathbb{F}[z]^2$ pe $\ker\bigl((A, u) \mapsto A + z^2 Q u \bmod D\bigr)$. Substituind $A = D v + z^2 Q u$ în $A E + u$ se obține $v(D E) + u(1 + z^2 Q E)$, deci $\Psi : \mathcal{M}_{v, u} \xrightarrow{\sim} \mathcal{M}_{A, u}$ este izomorfism de $\mathbb{F}[z]$-module. Deoarece $(1 + z^2 Q E)(0) = 1 \neq 0$, morfismul $(v, u) \mapsto v(D E) + u(1 + z^2 Q E) \bmod z^{2r}$ este surjectiv pe $\mathbb{F}[z]/(z^{2r})$, rezultând $\det \mathcal{M}_{v, u} = z^{2r}$ și $\det \mathcal{M}_{A, u} = z^{2r} D(z)$ (până la scalari nenuli), cu $\deg(\det \mathcal{M}_{A, u}) = 2r + d$. $\square$

### Teorema 2 (Constrângeri la infinit, obstrucția $\deg D < m$, cazul $E = 0$, soluții completate neunice și blocuri Padé singulare)
*Ipoteză:* aceleași ca în Teorema 1. Fie $\mathbf{s} = (0, 1)$ deplasarea pe $(v, u)$, $\deg_{\mathbf{s}}(v, u) := \max(\deg v, \deg u + 1)$, și fie $P = \begin{pmatrix} v_1 & u_1 \\ v_2 & u_2 \end{pmatrix}$ o bază $\mathbf{s}$-Popov a lui $\mathcal{M}_{v, u}$ cu grade deplasate $d_1 \le d_2$.

1. **Separare strictă și spațiul complet al soluțiilor:** Deoarece $\det(P\,\mathrm{diag}(1, z)) = c z^{2r + 1}$, proprietatea gradului predictibil dă $d_1 + d_2 = 2r + 1$ (impar), deci întotdeauna $d_1 \le r < r + 1 \le d_2$. Astfel, mulțimea tuturor perechilor $(v, u) \in \mathcal{M}_{v, u}$ cu $\deg v \le r$ și $\deg u < r$ este exact spațiul vectorial de dimensiune $a + 1 = r - d_1 + 1$:
   $$\mathcal{V}_{\le r} = \bigl\{c(z)\cdot (v_1, u_1) \;\big|\; c \in \mathbb{F}[z],\; \deg c \le r - d_1\bigr\}.$$
2. **Existența normalizării și soluțiile completate neunice:** O soluție normalizată ($v(0) = 1$) există în $\mathcal{V}_{\le r}$ dacă și numai dacă $v_1(0) \neq 0$.
   - Pe orice sindrom RS valid de pondere $\le 35$, fracția rațională dreaptă reală $(N_2, D_2) \in \mathcal{V}_{\le r}$ satisface $D_2(0) = 1$, deci $v_1(0) \neq 0$ este garantat. Scalând prin $v_1(0)^{-1}$ obținem unica soluție minimală $(v_{\min}, u_{\min})$ (cu $\gcd(v_{\min}, u_{\min}) = 1$), iar toate soluțiile normalizate completate sunt exact $c(z)\cdot(v_{\min}, u_{\min})$ cu $c(0) = 1$ și $\deg c \le a := r - d_1$. Alegerea $c(z) = 1$ dă harta normală $z$ cu zero completare sus (`lifting.rational`), iar $c(z) = z^a F_a(1/z)$ dă completarea fără rădăcini multiple în $X$.
   - Pentru serii arbitrare nenecodificabile (de ex. $E(z) = z^{2r - 1}$), avem $d_1 = 1$, $(v_1, u_1) = (z, 0)$ cu $v_1(0) = 0$: bloc Padé singular irealizabil, fără soluție cu $v(0) = 1$ în $\mathcal{V}_{\le r}$.
3. **Cazul $E = 0$:** Avem $D E = 0$, $1 + z^2 Q E = 1$, $\mathcal{M}_{v, u} = \mathbb{F}[z] \times z^{2r}\mathbb{F}[z]$, baza Popov $\mathrm{diag}(1, z^{2r})$, $d_1 = 0$, $d_2 = 2r + 1$, $(v_{\min}, u_{\min}) = (1, 0)$, $A_{\min} = D$, deficit maxim $a = r$, iar toate soluțiile completate sunt $(c(z), 0)$ cu $c(0) = 1, \deg c \le r$.
4. **Imposibilitatea deplasării diagonale pe $\mathcal{M}_{A, u}$ când $\deg D < m$:** Fie $d = \deg_z D < m$ și $\Delta = m - d \ge 1$.
   - Dacă $\deg Q \le d - 1$ (în particular întotdeauna când $d = m$), atunci $\deg(z^2 Q u) \le d + r$ pentru orice $\deg u < r$, deci $\deg(A + z^2 Q u) \le d + r \iff \deg A \le d + r$, iar baza $(0, d + 1)$-Popov a lui $\mathcal{M}_{A, u}$ izolează unic $(A_{\min}, u_{\min})$ ($\delta_1 + \delta_2 = 2(d + r) + 1$).
   - Dacă însă $\deg Q \ge d$ și $a = 0$ (pondere $35$, $\deg v_{\min} = r$, $\deg u_{\min} = r - 1$), atunci $\deg(z^2 Q u_{\min}) = 2 + \deg Q + r - 1 > d + r$ (până la $m + r = 35$), deci $\deg A_{\min} = m + r > d + r$. Întrucât al doilea vector al bazei $\mathcal{M}_{v, u}$ are $\deg v_2 = r + 1$ și generic $\deg u_2 \le r - 1$, imaginea sa $A_2 = D v_2 + z^2 Q u_2$ satisface $\deg A_2 \le \max(d + r + 1, m + r) = m + r = \deg A_{\min}$ și $\deg u_2 \le r - 1 = \deg u_{\min}$. **Prin urmare, nicio deplasare diagonală $(s_1, s_2)$ pe $(A, u)$ nu poate separa $(A_{\min}, u_{\min})$ de $(A_2, u_2)$**; constrângerea lipsă se află la $\infty_z$: $[z^k](A + z^2 Q u) = 0$ pentru $d + r < k \le m + r$. Conservarea gradelor pe $\mathbb{P}^1$ este exactă:
     $$\deg(z^{2r}) + \deg(D) + \deg(\infty_z^{\Delta}) = 2r + d + (m - d) = m + 2r.$$
   - În coordonatele inversate $X = 1/z$, polinomul $d(X) = X^m D(1/X)$ are **întotdeauna grad exact $m$ și este monic** (cu $X^\Delta \mid d(X)$), astfel încât congruența $\tilde{A}(X) \equiv q(X)\tilde{u}(X) \pmod{d(X)}$ impune simultan locul $D = 0$ și cele $\Delta$ anulări la $\infty_z$. $\square$

### Teorema 3 (Algoritmul M-1: reducere asimetrică Locul 1 $\to$ Locul 2+$\infty$, zero $F_r$)
*Ipoteză:* $m \ge 1$, $D(0) = 1$, $\deg D \le m$, $\deg Q < m$, $E \in \mathbb{F}[z]/(z^{2r})$ provenind dintr-o problemă realizabilă ($v_1(0) \neq 0$). (Pentru $m = 0$ se aplică direct problema netăiată.)
1. **Etapa 1 (Locul $z = 0$):** Calculăm baza $(0, m + 1)$-Popov $B_1 = \begin{pmatrix} A^{(0)} & u^{(0)} \\ A^{(1)} & u^{(1)} \end{pmatrix}$ a lui $\mathcal{M}_1 = \{(A, u) : A E + u \equiv 0 \pmod{z^{2r}}\}$, cu grade deplasate $\delta_0 \le \delta_1$, $\delta_0 + \delta_1 = 2r + m + 1$.
   - Dacă $\delta_1 > m + r$ (inclusiv cazul $E = 0$, unde $\delta_0 = 0, \delta_1 = 2r + m + 1$), atunci orice $(A, u)$ cu $\deg A \le m + r, \deg u < r$ are $c_1 = 0$, deci $(A, u) = c_0(z)(A^{(0)}, u^{(0)})$ cu $c_0 = D / \gcd(D, A^{(0)} + z^2 Q u^{(0)})$.
   - Dacă $\delta_1 \le m + r$, punem $k_i := m + r - \delta_i \ge 0$; rezultă $k_0 + k_1 = m - 1$ și $(A, u) = c_0 (A^{(0)}, u^{(0)}) + c_1 (A^{(1)}, u^{(1)})$ cu $\deg c_i \le k_i$.
2. **Etapa 2 (Locul $D$ + Locul $\infty_z$):** Formăm reziduurile $R_i = A^{(i)} + z^2 Q u^{(i)}$ ($\deg R_i \le \delta_i$) și inversăm în $X = 1/z$: $\tilde{R}_i(X) = X^{\delta_i} R_i(1/X) \bmod d(X)$ cu $d(X) = X^m D(1/X)$ monic de grad $m$. Deoarece $\det B_1 = c z^{2r}$ este unitate $\bmod D$, singurul factor comun posibil al lui $(\tilde{R}_0, \tilde{R}_1, d)$ este $X^\gamma$ ($0 \le \gamma \le m - d$). Împărțind la $X^\gamma$, modulul $\tilde{\mathcal{M}}_2 = \{(\tilde{c}_0, \tilde{c}_1) : \tilde{c}_0 \tilde{R}_0 + \tilde{c}_1 \tilde{R}_1 \equiv 0 \pmod{d/X^\gamma}\}$ admite baza inițială $\begin{pmatrix} h & \tilde{R}_0 a \bmod d_0 \\ 0 & d_0 \end{pmatrix}$, unde $h = \gcd(\tilde{R}_1, d/X^\gamma) = a \tilde{R}_1 + b (d/X^\gamma)$ și $d_0 = (d/X^\gamma)/h$.
3. **Unicitate și deficit:** Întrucât $\tilde{\mathcal{V}}_{\le r}$ are rang $1$ peste $\mathbb{F}[X]$ (generat de imaginea lui $(v_{\min}, u_{\min})$), al doilea rând al bazei $(k_1, k_0)$-Popov a lui $\tilde{\mathcal{M}}_2$ nu poate aparține lui $\tilde{\mathcal{V}}_{\le r}$, deci $\mu_0 \le m - 1 < \mu_1$. Deficitul exact este $a = (m - 1) - \mu_0$, iar inversarea $c_i(z) = z^{k_i - a} \tilde{c}_i^{(0)}(1/z)$ (urmată de scalarea $v(0) = 1$) produce unic $(A_{\min}, u_{\min}, v_{\min})$. $\square$

### Teorema 4 (Algoritmul M-2: avansare recursivă auto-similară `Direct-Split`, zero $F_r$, zero Möbius)
*Ipoteză:* stare de $70$ cuvinte $(D_m, Q_m, E)$ la tăietura $m$ cu $D_m C_m + z^2 Q_m E = 1 \pmod{z^{2r}}$.
Fie $r_1' \in \{1, \dots, r_1\}$ ultima tăietură normală $\le r_1$ a prefixului $(D_m, Q_m, E_{<2r_1})$, cu perechea $(v_1, u_1)$ și cofactorul $(q_1, p_1)$ satisfăcând $v_1 p_1 + u_1 q_1 = z^{2r_1' - 2}$. Definim:
$$A_1 := D_m v_1 + z^2 Q_m u_1, \qquad B_1 := D_m q_1 + z^2 Q_m p_1, \qquad E_{\text{nou}} := \frac{(A_1 E + u_1) / z^{2r_1'}}{D_m} \pmod{z^{2(r - r_1')}}.$$
*Demonstrație:* Avem $A_1 E + u_1 = D_m v_1 E + u_1 (1 + z^2 Q_m E) = D_m (v_1 E + u_1 C_m)$. Deoarece $v_1 F_r + u_1 \equiv 0 \pmod{z^{2r_1'}}$ și $C_m(0) = 1$, $z^{2r_1'}$ divide $v_1 E + u_1 C_m$, iar $D_m(0) = 1$ garantează inversabilitatea lui $D_m$ în $\mathbb{F}[[z]]/(z^{2(r - r_1')})$ indiferent de $\deg D_m$. Rezultă $E_{\text{nou}} = (v_1 E + u_1 C_m)/z^{2r_1'}$ și $C_{\text{nou}} = (q_1 E + p_1 C_m)/z^{2r_1' - 2}$, cu invariantul exact $A_1 C_{\text{nou}} + z^2 B_1 E_{\text{nou}} = (D_m C_m + z^2 Q_m E)(v_1 p_1 + u_1 q_1)/z^{2r_1' - 2} = 1$. La cazul de bază $r = 1$, congruența $(D v + z^2 Q u) E \equiv u \pmod{z^2}$ elimină complet $Q$: $u = E_0$, $v = 1 + (D_1 + E_1/E_0)z$ pentru $E_0 \neq 0$, și $(0, 1)$ pentru $E_0 = 0$. Astfel nu apare nicio involuție Möbius nicăieri în arbore. $\square$

### Teorema 5 (Inversa directă fără $F_r$ și contrastul diagnostic reciproc $F_r^{-1}$)
1. **Inversa fără $F_r$:** Pentru orice soluție validă $(D, Q, u, v)$ (inclusiv soluții completate $c(z)(v_{\min}, u_{\min})$ cu $c(0) = 1$), $A = D v + z^2 Q u$ satisface $A(0) = 1$, deci
   $$E = \frac{u}{D v + z^2 Q u} \pmod{z^{2r}}$$
   reface exact toate cele $2r$ cuvinte ale lui $E$ fără istoric, fără $F_r$ și fără involuție Möbius. (În schimb, harta $(D, Q, E) \mapsto (D, A, u)$ nu este injectivă când $\gcd(u, D) \neq 1$, de ex. la $E = 0$, unde $Q$ dispare din $A = D v$.)
2. **Contrast diagnostic (încalcă contractul de nematerializare):** Pentru $E = z^\nu \tilde{E}$ cu $\tilde{E}_0 \neq 0$, din $D v + z^{2+\nu} Q \tilde{u} \equiv \tilde{E}^{-1} \tilde{u} \pmod{z^{2r-\nu}}$ rezultă
   $$F_r = z^\nu \tilde{F}_r, \qquad \tilde{F}_r^{-1} = \frac{\tilde{E}^{-1} + z^{2+\nu} Q}{D} \pmod{z^{2r-\nu}}.$$
   Deși $Q$ devine pur aditiv ($0\text{ T}$), materializarea celor $2r - \nu$ cuvinte ale lui $\tilde{F}_r^{-1}$ constituie o conversie separată completă într-o bază echivalentă lui $F_r$, se blochează fără rutare variabilă a lui $\nu$ ori de câte ori $E_0 = 0$ (toate cele 38 de cazuri $m = 17$, 57 de cazuri ponderate $m = 18$ și 386 de cazuri dirijate), iar costul ei depășește oricum bugetul de $300\text{ B}$ chiar sub o limită inferioară imposibilă (`tri(34)` pentru inversarea in-place $\tilde{E}^{-1}$).

---

## 3. Verificări pe cuvinte și cazuri limită ($\deg D < m$, $E = 0$, completare neunică)

**VERIFIED pe cuvinte (0 erori).** [check.py](./check.py) verifică independent toți cei trei algoritmi fără $F_r$ (**M-1**, **M-2**, **M-3**), inversa directă fără istoric $E = u / (D v + z^2 Q u) \bmod z^{2r}$, fuziunea completă $(A, N) = (D v + z^2 Q u,\; N_1 v + z^2 P_1 u)$ față de `shared.whole_reference(s)` și soluțiile completate neunice $c(z)\cdot (v_{\min}, u_{\min})$ ($c(0) = 1, \deg c \le r - d_1$) pe toate cohortele obligatorii:
- **102.400** sindroame ponderate ($102.362$ cu $m = 18$, $38$ cu $m = 17$, $57$ cu $E_0 = 0, E \neq 0$, $30$ cu $Q_0 = 0$, $26$ cu $\deg D < m$, $99.582$ cu deficit $a = r - d_1 > 0$);
- **14** martori istorici (toți cu $m = 18$ și deficit $a > 0$);
- **631** instanțe dirijate (toate cele 19 tăieturi $m = 0 \dots 18$, incluzând $154$ cu $m = 0$ netăiat, $172$ cu $E = 0$, $214$ cu $E_0 = 0, E \neq 0$, $58$ cu $Q_0 = 0$, $22$ cu $\deg D < m$, $596$ cu deficit pozitiv și $451$ verificări explicite de soluții completate neunice);
- **Cazuri sintetice și martori fizici de pondere 35 cu $\deg D < 18$:**
  - Bloc Padé singular irealizabil ($E = z^{2r - 1}$): M-3 identifică exact $d_{\min} = 1$, $(v_1, u_1) = (z, 0)$ cu $v_1(0) = 0$.
  - Pe cele $26$ de cazuri ponderate și $22$ de cazuri dirijate cu $\deg D < m$, deficitul $a \ge 1$ menține accidental $\deg(z^2 Q u_{\min}) \le d + r$, mascând obstrucția deplasării diagonale. Pe cei **5 martori fizici RS de pondere $35$** ($a = 0$, descoperiți determinist din $16.384$ probe `word_sample(35, seed=20261228)`) cu $m = 18$ și $D_{18} = 0$, **toți 5/5** au $\deg A_{\mathrm{true}} = 35 > d + r = 34$, **toți 5/5** eșuează sub deplasarea $(0, d + 1)$, **toți 5/5** produc egalitate și eșuează sub $(0, m + 1)$, și **toți 5/5** admit un vector independent $(A_{\mathrm{sp}}, u_{\mathrm{sp}}) \in \mathcal{M}_{A, u}$ cu $\deg A_{\mathrm{sp}} \le 35 = \deg A_{\mathrm{true}}$ și $\deg u_{\mathrm{sp}} \le 16 = \deg u_{\mathrm{true}}$, confirmând empiric Teorema 2.4; în același timp **M-1** (cu $d(X) = X^m D(1/X)$), **M-2**, **M-3** și inversa directă rezolvă exact toți acești 5 martori cu $0$ erori.

---

## 4. Obstrucții finite de rang afin peste $\mathbb{F}_2$ (nicio matrice polinomială gratuită)

Orice schemă reversibilă care stochează simultan datele vii și o matrice polinomială intermediară printr-o reprezentare liniară/afină fixă pe biți necesită cel puțin rangul afin peste $\mathbb{F}_2$ al diferențelor față de primul rând (deoarece o proiecție afină nu crește dimensiunea afină). Am calculat exact prin eliminare gaussiană peste $\mathrm{GF}(2)$ rangurile pe $2.048$ de rânduri reale ponderate de pondere înaltă cu $m = 18$ din `S.npy`:

*(Verificat exact pe $2.048$ de rânduri ponderate de pondere înaltă din `S.npy`, toate $2.048/2.048$ având $m = 18$, bază generică $(26, 27)$ în M-1 și tăietură normală $r_1 = 9$ în M-2.)*

| Pachet simultan (citire afină fixă pe biți) | Cuvinte | Biți total | Rang $\mathbb{F}_2$ măsurat | Deficit față de $889\text{ Q}_{\text{biți}}$ | Față de $1.150\text{ Q}_{\text{biți}}$ | Identitate liniară exactă observată |
|---|---:|---:|---:|---:|---:|---|
| Intrare vie $(D_{1..18}, Q_{0..17}, E_{0..33})$ | 70 | 840 | **840** | $+49$ liberi | încape | bază de referință |
| M-1: $(D, Q, A^{(0)}_{\text{mon}}, u^{(0)}_{\text{mon}})$ (doar rândul 0) | 70 | 840 | **840** | $+49$ liberi | încape | insuficient fără rândul 1 |
| M-1: $(D, Q, R_0 \bmod D, R_1 \bmod D)$ | 72 | 864 | **864** | $+25$ liberi | încape | necesită și $B_1$ pentru fuziune |
| M-1: $(D, Q, B_1)$ complet monic (ambele rânduri) | 106 | 1.272 | **1.236** | **$-347$** | **$-86$ (depășește)** | $3$ cuvinte liniare din $\det B_1 = c z^{34}$ |
| M-2: $(D, Q, E, v_1, u_1)$ ($r_1 = 9$, păstrare prefix) | 88 | 1.056 | **1.044** | **$-155$** | încape | $-12$ biți: $u_{1, 0} = E_0$ |
| M-2: $(D, Q, E_{\ge 18}, v_1, u_1, A_{1,[1..15]})$ | 85 | 1.020 | **1.008** | **$-119$** | încape | $-12$ biți: $A_{1, 1} = D_1 \oplus v_{1, 1}$ |
| M-2: $(D, Q, E_{\ge 18}, v_1, u_1, A_{1,[1..15]}, B_{1,[0..13]})$ | 99 | 1.188 | **1.176** | **$-287$** | **$-26$ (depășește)** | $-12$ biți: $A_{1, 1} = D_1 \oplus v_{1, 1}$ |
| Inversă directă: $(D, Q, v, u, A_{[1..33]})$ | 103 | 1.236 | **1.224** | **$-335$** | **$-74$ (depășește)** | $-12$ biți: $A_1 = D_1 \oplus v_1$ |

Consecință structurală:
- În **M-1**, baza completă $B_1$ de la Etapa 1 alături de $(D, Q)$ depășește chiar lățimea maximă $Q_{\text{biți}} = 1.150$ a rundei (și nu încape în $889$ qubiți); în plus, inversarea Etapei 2 nu se poate face pe loc fără a reconstrui $E = u / (D v + z^2 Q u)$ și a rula invers Etapa 1 (uncomputare Bennett).
- În **M-2 (`Direct-Split`)**, păstrarea simultană a prefixului $E_{<2r_1}$ lângă $(v_1, u_1)$ sau a trunchierilor $(A_1 \bmod z^{2r_2}, B_1 \bmod z^{2r_2-2})$ depășește $889$ qubiți (iar $(A_1, B_1)$ depășește $1.150$ qubiți la tăietura echilibrată $r_1 = 9, r_2 = 8$).
- În **inversa directă**, materializarea completă a lui $A \bmod z^{34}$ lângă $(D, Q, v, u)$ depășește $1.150$ qubiți. Prin urmare, orice implementare la lățime compactă ($Q_{\text{biți}} \approx 889$) trebuie să renunțe la matricile polinomiale materializate și să folosească acces reversibil pe panouri sau transport pe loc.

---

## 5. Prototip reversibil compact verificat pe porți (`ImplicitA_over_D_Kernel`, $Q_{\text{biți}} = 888 \le 889$)

Pentru a testa direct cea mai dificilă primitivă liniară a tranziției pe două locuri fără matrice polinomială gratuită, am compilat și verificat pe porți elementare (`X, CX, CCX, HMR, Z_IF, CZ_IF`, simulatorul exact `TestSim` / `ExactGateSim`) operatorul unitriunghiular implicit compus:
$$y \longleftrightarrow \frac{D v_1 + z^2 Q u_1}{D} \cdot y \pmod{z^{16}},$$
operând **pe loc** peste registrul viu de $70$ de cuvinte ($840$ qubiți) $[D_{1..18},\; Q_{0..17},\; v_{1,1..9},\; u_{1,0..8},\; y_{0..15}]$, fără a materializa vreodată polinomul $A_1 = D v_1 + z^2 Q u_1$ în întregime și fără a calcula vreun coeficient al lui $F_r$.

### Arhitectura circuitului în exact $4$ cuvinte libere ($48$ qubiți auxiliari, vârf $Q = 888$)
1. **Interpolare Tellegen cu un singur cuvânt de lucru (`tellegen_1scratch_xor`) și plată HMR fără niciun cuvânt de lucru (`tellegen_0scratch_pay_hmr`):** în loc de cele $3$ cuvinte auxiliare din `toeplitz_block_xor`, combinațiile liniare pe operanzii disjuncți $(D, v_1)$, $(Q, u_1)$ și $(\text{panou}, y_{\text{sursă}})$ sunt pliate reversibil **pe loc** pe pivotul fiecărui termen de rang $1$ ($0\text{ T}$, $0$ auxiliare), folosind un singur cuvânt temporar `prod_w` ($12$ qubiți) șters imediat prin HMR cu $0\text{ T}$.
2. **Flux pe panouri de cel mult $3$ cuvinte din $A_1$ cu ștergere HMR la $0\text{ T}$:** fiecare panou $A_{1,[\text{lo}..\text{hi}-1]}$ ($\le 3$ cuvinte = $36$ qubiți) este calculat ca funcție biliniară de $(D, v_1, Q, u_1)$ (alocând cel mult $1$ cuvânt `prod_w` $\implies$ vârf total $36 + 12 = 48$ qubiți, **$Q_{\text{biți}} = 888$**), aplicat blocurilor încrucișate ale lui $y$, apoi măsurat în baza $X$ (HMR) și compensat prin `pay_z` + `tellegen_0scratch_pay_hmr` cu **$0\text{ T}$**.
3. **Partajarea panoului $A_{1,[1..3]}$ pe blocurile de lungime $8$:** panoul de $3$ cuvinte $A_{1,[1..3]}$ (doar $6$ înmulțiri $\mathrm{GF}(4096)$ și $0$ cuvinte suplimentare de lucru) este construit o singură dată pentru fiecare bloc $y_{[a..a+7]}$ și folosit atât la triunghiul superior $4 \times 4$, cât și la banda $[1..3]$ a blocului încrucișat $4 + 4$, înaintea eliberării la $0\text{ T}$.
4. **Împărțirea finală prin $D$ mod $z^{16}$:** aplică `tri_toeplitz_inplace(D[:15], y, inverse=True)` ($49$ înmulțiri, vârf $3$ cuvinte libere = $876$ qubiți).
5. **Reversibilitate exactă:** sensul invers aplică întâi înmulțirea cu $D$, apoi inversa exactă poartă-cu-poartă a aplicării implicite $A_1^{-1}$, în ordine inversă a blocurilor și panourilor, cu număr identic de porți $T$ și curățare completă.

### Registrul exact de porți verificat (`VERIFIED`, [receipt.json](./receipt.json))

| Metrică (`ImplicitA_over_D_Kernel`, $L_2 = 16$) | Sens direct | Sens invers | Ambele sensuri |
|---|---:|---:|---:|
| Înmulțiri $\mathrm{GF}(4096)$ — construcție panouri $A_1$ ($\le 3$ cuv., șterse HMR la $0\text{ T}$) | 160 | 160 | 320 |
| Înmulțiri $\mathrm{GF}(4096)$ — aplicare panouri $A_1^{\pm 1}$ pe $y_{0..15}$ | 80 | 80 | 160 |
| Înmulțiri $\mathrm{GF}(4096)$ — împărțire/înmulțire cu $D$ (`tri_1scratch_inplace`) | 49 | 49 | 98 |
| **Total înmulțiri $\mathrm{GF}(4096)$** | **289** | **289** | **578** |
| **Porți $T$ (`CCX`) taxate** | **12.138** | **12.138** | **24.276** |
| Porți Clifford / condiționate (`CX` / `CZ_IF` / `Z_IF`) | 1.133.208 / 142.844 / 768 | 1.133.208 / 142.844 / 768 | 2.266.416 / 285.688 / 1.536 |
| Măsurători `HMR` | 3.024 | 3.024 | 6.048 |
| **Lățime de vârf $Q_{\text{biți}}$** ($840$ vii + $48$ auxiliare curate) | **888** | **888** | **888** |
| Coeficienți $A_1$ materializați simultan / coeficienți $F_r$ materializați | $\le 3$ / **0** | $\le 3$ / **0** | $\le 3$ / **0** |

| Cohortă verificată pe porți (`ExactGateSim`, ambele sensuri) | Rânduri | Benzi HMR verificate individual | Erori valoare / fază / scratch / HMR | Amprentă ieșire SHA-256 (prefix 16 hex) |
|---|---:|---:|---:|---|
| Local ponderat ($102.400$) + istoric ($14$) | 102.414 | 619.399.872 | 0 / 0 / 0 / 0 | `74fa81978de497e2` |
| Dirijat complet (toate cele $19$ tăieturi $m = 0 \dots 18$) | 631 | 3.816.288 | 0 / 0 / 0 / 0 | `65a68c677bcc31bc` |
| Cazuri sintetice de frontieră ($D=1, Q=0, v_1=1, u_1=0, y=0, D_{18}=0, Q_0=0, y_0=0$) | 256 | 1.548.288 | 0 / 0 / 0 / 0 | `a50c01e09a5b20ca` |
| **Total verificat pe porți** | **103.301** | **624.764.448** | **0 / 0 / 0 / 0** | — |

**Excluderi explicite ale prototipului pe porți:** Nu există excluderi de domeniu pe nucleul liniar izolat (toate tăieturile $m = 0 \dots 18$ sunt acoperite prin completare cu zero a registrelor $D, Q, v_1, u_1$). Rămân **neimplementate pe porți** (marcate `null` în [handoff.json](./handoff.json)): sub-rezolvarea stângă $(v_1, u_1)$, reconstrucția transportului de prefix $E_{<2r_1}$, construcția/transportul lui $B_1$, sub-rezolvarea dreaptă, fuziunea și rutarea coerentă a tăieturilor adaptive.

---

## 6. Ecran condiționat exact pe toate cele $262$ de lățimi $Q_{\text{biți}} = 889 \dots 1.150$ și concluzie

**PROJECTED (condiționat de modelul de scor $R_0 = 1,1912604648115832$, zero erori și $132.891,804150\text{ T}$ în afara frontului).** Comparăm toate familiile modulare la înlocuirea simultană a conversiei $E \leftrightarrow F_r$ și a copilului drept (păstrând stânga și restul rădăcinii optimiste din [council.py](../../free_width_arch_01/chair/council.py), cu verificare separată a creditului disjunct de $+5.712\text{ T}$ pentru înlocuirea calculului lui $A = D v + z^2 Q u$ din fuziunea de la rădăcină).

### 6.1. Rezumat pe familii (cel mai bun $Q_{\text{biți}} \in [889, 1150]$ și valoarea la $Q_{\text{biți}} = 889$)

| Familie / Model (toate valorile T sunt dus–întors) | Statut model | $Q_{\text{biți}}$ optim | T la $Q_{\text{biți}}$ optim | Buget 300 B la acel $Q_{\text{biți}}$ | Scor minim (B) | T / Scor la $Q_{\text{biți}} = 889$ |
|---|---|---:|---:|---:|---:|---|
| **M-2 `Direct-Split` (`opt`, fără matrice gratuită)** | Onest stocare, prefix optimist | 943 | 121.096 | 51.210,821 | **374,031 B** | 208.960 T / 421,865 B |
| **M-2 `Direct-Split` (`hon`, prefix + stocare oneste)** | Onest complet | 943 | 145.960 | 51.210,821 | **400,370 B** | 231.136 T / 442,743 B |
| **M-1 Place-1 $\to$ Place-2+$\infty$ (cu Bennett)** | Reversibil minim (fără $B_1$ taxat) | 889 | 159.016 | 79.520,054 | **374,844 B** | 159.016 T / 374,844 B |
| **M-3 M-Basis pe $\mathcal{M}_{v, u}$ (`G_free`, fără Bennett)** | Limită inf. biliniară ($G_0, G_1$ gratuite) | 889 | 154.224 | 79.520,054 | **370,332 B** | 154.224 T / 370,332 B |
| **M-3 M-Basis pe $\mathcal{M}_{v, u}$ (`trackA`)** | Urmărire $(v, u, A)$ fără Bennett | 889 | 232.764 | 79.520,054 | **444,276 B** | 232.764 T / 444,276 B |
| *Contrast diagnostic:* $F_r^{-1} = (E^{-1} + z^2 Q)/D$ + M1 | **Încalcă contractul** + $E^{-1} = \mathrm{tri}(34)$ imposibil | 889 | 80.020 | 79.520,054 | **300,471 B** | 80.020 T / 300,471 B |
| *Diagnostic imposibil:* M-2 cu $(A_1, B_1)$ gratuite | **Nefizic** (încalcă rangul $1.176$ biți) | 889 | 78.760 | 79.520,054 | *299,284 B* | 78.760 T / 299,284 B |
| *Diagnostic imposibil:* M-1 fără Bennett și $B_1$ gratuit | **Nefizic** (ireversibil + rang $1.236$ biți) | 889 | 70.772 | 79.520,054 | *291,764 B* | 70.772 T / 291,764 B |

### 6.2. Secțiune pe lățimi reprezentative ($Q_{\text{biți}} = 889 \dots 1.150$)

| $Q_{\text{biți}}$ | $b$ cuv. | Buget 300 B (T) | Buget 290 B (T) | Buget 300 B + credit $A$ (T) | M-2 `opt` (T / B) | M-2 `hon` (T / B) | M-1 Bennett (T / B) | M-3 `G_free` (B) | Recip. LB (B) |
|---:|---:|---:|---:|---:|---|---|---|---|---|
| 889 | 4 | 79.520,1 | 68.898,5 | 85.232,1 | 208.960 / 421,86 | 231.136 / 442,74 | 159.016 / 374,84 | 370,33 | 300,47 |
| 900 | 5 | 72.366,5 | 62.002,9 | 78.078,5 | 150.580 / 375,47 | 181.996 / 405,78 | 159.016 / 383,61 | 378,99 | 307,30 |
| 924 | 7 | 59.785,3 | 49.953,1 | 65.497,3 | 146.968 / 388,67 | 178.384 / 420,62 | 154.648 / 396,48 | 396,05 | 317,33 |
| 943 | 8 | 51.210,8 | 41.770,9 | 56.922,8 | **121.096 / 374,03** | **145.960 / 400,37** | 149.440 / 404,06 | 409,12 | 323,76 |
| 960 | 10 | 42.781,7 | 33.673,1 | 48.493,7 | 119.332 / 384,04 | 145.204 / 412,45 | 147.760 / 415,25 | 422,35 | 332,68 |
| 1008 | 14 | 21.408,8 | 13.147,0 | 27.120,8 | 94.468 / 388,43 | 120.928 / 420,46 | 147.424 / 452,53 | 460,76 | 356,20 |
| 1056 | 18 | 3.252,8 | $-4.274,9$ | 8.964,8 | 84.808 / 408,34 | 107.152 / 438,02 | 138.688 / 479,91 | 500,55 | 382,45 |
| 1104 | 22 | 14.282,1 | 7.394,7 | 19.994,1 | 208.960 / 582,66 | 231.136 / 614,86 | 159.016 / 510,14 | 503,19 | 395,45 |
| 1150 | 25 | $-1.917,0$ | $-8.264,5$ | 3.795,0 | 146.632 / 534,03 | 178.048 / 583,52 | 154.648 / 546,66 | 546,00 | 420,62 |

### 6.3. Limită inferioară ancorată în circuitul măsurat la $Q_{\text{biți}} = 889$ și diagnostic final

Combinând **doar** nucleul nostru verificat pe porți `ImplicitA_over_D_Kernel` (**$24.276\text{ T}$** dus–întors la $Q_{\text{biți}} = 888$, de **$2,48\times$** mai ieftin decât `twin.py`'s $60.324\text{ T}$) pentru nodul de vârf $(18, 17 \to 9 + 8)$ cu sub-rezolvările optimiste `dp(9) + dp(8) + refresh(9) + merge(9, 8)` și cele $17$ frunze ($47.092\text{ T}$), obținem **$71.368\text{ T}$** ($292,325\text{ B}$) **înainte** de patru componente obligatorii încă netaxate:
1. Reconstrucția și propagarea transportului din prefixul suprascris $E_{<18}$ (rang afin $1.044$ biți; numai recuperarea lui $E_{<18}$ prin `tri(18)` adaugă cel puțin $57 \times 84 = 4.788\text{ T}$, plus produsul de transport $A_1 E_{<18}$);
2. Construcția/transportul polinomului $B_1$ către sub-apelul drept (rang afin $1.176$ biți pentru $(A_1, B_1)$ trunchiate; transportul in-place adaugă peste $100.000\text{ T}$ la $Q_{\text{biți}} = 889$);
3. Tranzițiile implicite ale nodurilor interne din sub-arborii de dimensiune $9$ și $8$;
4. Rutarea coerentă a tăieturilor adaptive ($m = 0 \dots 18$ și sub-tăieturile interne).

Marja reziduală de **$8.152,054\text{ T}$** ($97$ înmulțiri $\mathrm{GF}(4096)$) sub $300\text{ B}$ — și deficitul deja pozitiv de **$+2.469,541\text{ T}$** peste ținta de $290\text{ B}$ — este depășită imediat de prima și a doua componentă. În mod analog, comparația dintre `M2_imp_free_mat` ($78.760\text{ T}$, $299,284\text{ B}$) și `M2_opt` ($208.960\text{ T}$, $421,865\text{ B}$) la $Q_{\text{biți}} = 889$ dovedește cantitativ că **obstrucția de stocare a matricelor polinomiale (fără matrice gratuită)** este cauza directă a unui exces de $+130.200\text{ T}$.

**Verdict final (`build: false`, `net_saving: null`).** Eliminarea seriei $F_r$ este **algebric exactă și complet verificată** în toate cele trei familii de module pe două locuri (M-1, M-2, M-3), inclusiv pentru $\deg D < m$, $E = 0$, $E_0 = 0$, $Q_0 = 0$ și soluții completate neunice, iar nucleul liniar implicit $y \leftrightarrow ((D v_1 + z^2 Q u_1)/D) y \bmod z^{16}$ încape reversibil în exact $Q_{\text{biți}} = 888$ cu $24.276\text{ T}$ ambele sensuri și zero erori HMR. Totuși, **toate cele trei familii modulare eșuează net sub pragul de $300\text{ B}$ pe întregul interval $Q_{\text{biți}} \in [889, 1150]$** odată ce nu se acordă matrice polinomiale gratuite și se impune reversibilitate reală. Rezultatul respinge precis aceste trei familii de rezolvare directă a copilului drept în cadrul 18+17, fără a exclude o arhitectură globală diferită a frontului.

---

## 7. Reproducere deterministă și fișiere livrate

Toate rezultatele și amprentele deterministe sunt generate de singurul script principal [check.py](./check.py) în [receipt.json](./receipt.json) și [handoff.json](./handoff.json) (amprente verificate: `source_S_sha256 = 70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`, `local_uv_sha256 = dadb1191b2106f633c8a94862d75e0639356f9561a1fa4fead0abe46d1d8183a`, `local_merged_AN_sha256 = 817bec172c630f385c0192d63c34753dfb8e1d8702eba9dfbc7135d1aff4dbd1`, `first_w35_degD_witness_sha256 = 1c0660e42bd97eeb99e49c9129be905ae8da97c5b89d9510f9dab1a5e8a59f73`; rulare protejată sub `guard.py`: vârf RSS `243.195.904` octeți $< 400\text{ MB}$, timp `126,256 s`).

Comandă de reproducere din Windows PowerShell (notă: în PowerShell 5.1, `$env:CUDA_VISIBLE_DEVICES=''` elimină cheia din blocul de mediu al procesului, astfel încât invocarea `pwsh` păstrează valoarea vidă cerută de `guard.py`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\neon_module'; $env:TMP=$env:TEMP=$PWD.Path; pwsh -NoProfile -NonInteractive -Command "`$env:CUDA_VISIBLE_DEVICES=''; python -I -B ..\guard.py check.py"
```


