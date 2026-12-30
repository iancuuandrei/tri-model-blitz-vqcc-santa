<!-- SPDX-License-Identifier: Apache-2.0 -->
# Rute directe semiliniare prin $G_D$ și adjunctul $F_D$, bordura nilpotentă și obstacolele în 889 Q

**Rezultat (VERIFIED pe cuvinte, 103.078 rânduri + lot sintetic).** Pornind de la harta deplasată pe 34 de cuvinte $G_D(y) = (S^T y)^2$ din [NO_PROJECTION.md](../../free_width_arch_10/chair/NO_PROJECTION.md), demonstrăm structura exactă a lui $G_D$ și a adjunctului său semiliniar $F_D(w) = S\sqrt{w}$, derivăm **trei rute directe exacte fără fereastră separată și fără $s$** pe toate cele **103.078 de rânduri** ale benchmark-ului DQI (14 istorice, 664 dirijate cu $h = 0\dots 35$, 102.400 ponderate) și închidem riguros întrebarea rezolvării lui $S J S^T$ prin două treceri semiliniare, incluzând bordura nilpotentă, cu **10 contraexemple reale din lotul ponderat** și un **contraexemplu sintetic la $h = 4$ par**.

Nu construim circuit nou de porți și nu revendicăm scor sau economie netă (`build = false`, `net_saving = null`).

## 1. Dualitatea exactă $(G_D, F_D)$ și bordura nilpotentă

Fie $D^*(X) = A(X)^2 + X B(X)^2 = X^h D_{\text{true}}(X)$ ($\deg D^* = 35$, $h \in \{0,\dots,35\}$, $s = \lfloor h/2 \rfloor$, $m = 35 - h$), cu $D_{\text{true}}(X) \mid (X^{4095} + 1)$ având $m$ rădăcini nenule distincte $\Omega \subset \mathbb{F}_{4096}^\times$, și $S = S(a, b) \in \mathbb{F}_{4096}^{34 \times 34}$ matricea Sylvester cu coloane intercalate $B, A, X B, X A, \dots, X^{16} B, X^{16} A$ ($\operatorname{rank} S = \operatorname{rank} S^T = 34 - s$). Definim cele două hărți semiliniare pe $\mathbb{F}_{4096}^{34}$:

$$G_D(y) := (S^T y)^2 = S(D_{\text{par}}, D_{\text{impar}})^T (y^2), \qquad F_D(w) := S\sqrt{w}.$$

Pentru orice $y, w \in \mathbb{F}_{4096}^{34}$ și orice $k \ge 0$, are loc identitatea exactă de adjuncție:

$$\langle G_D^k(y), w \rangle = \langle y, F_D^k(w) \rangle^{2^k}, \qquad \text{în particular } F_D^{12} = (G_D^{12})^T.$$

Pe fiecare rădăcină $x \in \Omega$ (cu $A(x) = \sqrt{x}\,B(x)$ și $(D^*)'(x) = B(x)^2 \neq 0$):
- $G_D(c\,v_x) = B(x)^2 c^2 v_x$ pe $v_x = (1, x, \dots, x^{33})^T$; în baza normalizată $e_x := v_x / B(x)^2$, $G_D$ este Frobenius pur ($\gamma_x e_x \mapsto \gamma_x^2 e_x$), deci $G_D^{11}(c\,v_x) = (\sqrt{c}/B(x))\,v_x$.
- $F_D(w)(x) = B(x)\sqrt{w(x)}$, deci $F_D^{11}(w)(x) = w(x)^2 / B(x)^2 = w(x)^2 / (D^*)'(x)$ (împarte automat la $(D^*)'(x)$ fără diviziune prin $D^*$).

**Teorema de descompunere și indicele exact de nilpotență.** Pentru orice $h \in \{0, \dots, 35\}$, fie $R_D = \operatorname{span}\{v_x : x \in \Omega\}$ și $N_h = \operatorname{span}\{e_0, \dots, e_{h-2}\}$ (cu $N_0 = N_1 = \{0\}$). Atunci:

$$\mathbb{F}_{4096}^{34} = R_D \oplus N_h, \qquad \mathbb{F}_{4096}^{34} = N_h^\perp \oplus R_D^\perp,$$

unde $N_h^\perp = \{w : \deg w < 34,\; X^{h-1} \mid w\}$ și $R_D^\perp = \{w : \deg w < 34,\; D_{\text{true}} \mid w\}$. Pe $N_h$, suportul maxim al lui $S^T e_k$ ($k \le h-2$) este exact $(h-1) - 2(h-1-k)$ (cu coeficient nenul $a_s$ la $h=2s$, respectiv $b_s$ la $h=2s+1$). Distanța față de $h-1$ se dublează la fiecare pas, deci:
- $G_D|_{N_h}$ și $F_D|_{R_D^\perp}$ sunt nilpotente cu indicele exact **$\nu(h) = \lceil \log_2 h \rceil$** pentru $h = 1\dots 35$ ($\nu(0) = 0$, maxim $\nu(33)=\nu(34)=\nu(35)=6 \le 11$);
- $G_D^{12} = \Pi_{R_D \parallel N_h}$ și $F_D^{12} = \Pi_{N_h^\perp \parallel R_D^\perp}$ sunt proiecțiile liniare exacte, iar $G_D^{11}$ (resp. $F_D^{11}$) este inversa lui $G_D$ pe $R_D$ (resp. a lui $F_D$ pe $N_h^\perp$) și $0$ pe subspațiul nilpotent.

## 2. Trei rute directe exacte pe datele active (fără fereastră separată și fără $s$)

Toate trei rutele funcționează pentru **toți $h \in \{0, \dots, 35\}$**, au **0 erori pe toate cele 103.078 de rânduri** ale benchmark-ului și pe toate cele 36 de cazuri sintetice dense ($h = 0\dots 35$), plus cazurile limită $A_{17} = 0$ și $B_0 = 0$ la $s = 0$:

1. **Ruta `P_laurent` ($G_D^{11}$ pe două vederi deplasate ale lui $P/D^*$, fără fereastră și fără pregătirea `dual_frame35`).**
   Calculăm în loc primii 35 de coeficienți Laurent ai lui $P(X)/D^*(X) = \sum_{k \ge 0} q_k X^{-k-1}$ printr-o singură rezolvare triunghiulară Toeplitz $q = \operatorname{rev}_{34}(P)/\operatorname{rev}_{35}(D^*) \bmod z^{35}$. Deoarece $X^h$ se simplifică exact între $P$ și $D^*$, nu există pol la $X=0$, deci **ambele** vederi pe 34 de cuvinte $q[:34]$ și $q[1:]$ aparțin strict lui $R_D$ ($G_D^{12}(q[:34]) = q[:34]$, $G_D^{12}(q[1:]) = q[1:]$), cu $q_0 = P_{34}/D_{35} = T^2$. Atunci:

   $$y^{(0)} = G_D^{11}(q[:34]), \qquad y^{(1)} = G_D^{11}(q[1:]), \qquad L_p = \big(y^{(0)}_0, y^{(1)}_0, \dots, y^{(0)}_{16}, y^{(1)}_{16}, \sqrt{q_0}\big), \qquad K_p = \operatorname{apply}(D^*, L_p).$$

   - *Proprietate de suprapunere:* din identitatea $G_D(W_r(f)) = W_{2r}(f^2)$, vederile $W_0(P^{2^k})$ și $W_{2^k}(P^{2^k})$ se suprapun în primii 5 pași ($k = 0\dots 4$), putând fi calculate într-o singură fereastră de lungime $34 + 2^k$ (economisind 54 din 374 perechi $S^T$ la nivel de cuvinte: 320 față de 374).
   - *Proprietate exactă a ieșirii:* $K_p(X) = X^h \widetilde{K}(X)$ este **unicul** polinom de grad $\le 34$ divizibil cu $X^h$ care egalează $K_0(x) = P(x)/(D^*)'(x)$ pe $\Omega$ (verificat pe **103.078 / 103.078** rânduri). Se inversează exact atât prin `reverse_raw(D*, K_p)` (recuperând identic $P$ și $L_p$), cât și prin $P = K_p (D^*)' \bmod D^*$.

2. **Ruta `UV_laurent` ($G_D^{11}$ direct pe $(U, V)$ la tăietura duală).**
   Deoarece $\operatorname{ord}_0(X U^2), \operatorname{ord}_0(X V^2) \ge 2s + 1 \ge h$ pentru orice $h$, seriile Laurent $c^{(U)} = \operatorname{rev}_{33}(U^2)/\operatorname{rev}_{35}(D^*) \bmod z^{34}$ și $c^{(V)} = \operatorname{rev}_{33}(V^2)/\operatorname{rev}_{35}(D^*) \bmod z^{34}$ au pol nul la zero și aparțin lui $R_D$. Atunci $Y_U^{\text{raw}} = G_D^{11}(c^{(U)})[:17]$, $Y_V^{\text{raw}} = G_D^{11}(c^{(V)})[:17]$ reproduc **bit cu bit** rezultatele `L_raw` și `K_raw` din [no_projection.json](../../free_width_arch_10/receipts/no_projection.json) pe toate cele 103.078 de rânduri.

3. **Ruta `F_direct` (adjunctul $F_D^{11}$ direct pe $(u, V) = (\sqrt{P[::2]}, \sqrt{P[1::2]})$ — fără diviziune prin $D^*$, fără `dw.apply`, fără fereastră și fără $s$).**
   Fie $u(X) = \sum_{j=0}^{17} \sqrt{P_{2j}} X^j$ și $V(X) = \sum_{j=0}^{16} \sqrt{P_{2j+1}} X^j$ (completate cu zerouri la 34 de cuvinte). Atunci:

   $$\widehat{K}(X) := F_D^{11}(u)(X) + X\,F_D^{11}(V)(X)$$

   satisface $\widehat{K}(x) = (u(x)^2 + x V(x)^2)/B(x)^2 = P(x)/(D^*)'(x)$ pentru orice $x \in \Omega$ și $X^{h-1} \mid \widehat{K}(X)$ ($h \ge 1$). Rezultă exact $\widehat{K}(X) = K_p(X) + c\cdot X^{h-1} D_{\text{true}}(X)$ pentru un singur scalar $c$ ($c = 0$ pentru $h \in \{0, 1\}$), care afectează **exclusiv** prima coordonată $L_0$ (verificat: $L_f[1:35] = L_p[1:35]$ identic pe **103.078 / 103.078** rânduri, cu $L_f[0] \neq L_p[0]$ pe 90.046 rânduri ponderate). Atât `reverse_raw(D*, K_hat)` cât și $P = \widehat{K}(D^*)' \bmod D^*$ recuperează exact $P$ pe toate cele 103.078 de rânduri.
   - *Atenție la separarea lui $T$:* dacă se folosește $(U, V)$ separat ca $T^2 + F_D^{11}(U) + X F_D^{11}(V)$, valorile pe $\Omega$ rămân corecte, dar `reverse_raw` **eșuează pe 42.125 de rânduri ponderate** (toate la $h \ge 3$ impar cu $T \neq 0$), deoarece termenul constant $T^2$ încalcă condiția $X \mid (K - K_p)$ cerută la $h$ impar. Includerea lui $T B$ în $u = U + T B = \sqrt{P[::2]}$ elimină complet această problemă.

**Teorema de conservare a exponentului Frobenius (imposibilitatea unei singure treceri $P \mapsto P/B^2$).** Nicio hartă semiliniară diagonală pe rădăcini $\mathcal{M}(f)(x) = \lambda(x) f(x)^{2^r}$ iterată de $k$ ori nu poate realiza direct $P(x) \mapsto P(x)/B(x)^2$: păstrarea exponentului $1$ al lui $P$ impune $12 \mid kr$, ceea ce forțează exponentul acumulat al lui $\lambda(x)$ să fie multiplu de $4095/(2^{\gcd(r,12)}-1) \ge 65$, niciodată congruent cu $-2 \pmod{4095}$ deoarece $\gcd(2, 4095) = 1$. Cele două vederi (fie $(u, V)$, fie $(q[:34], q[1:])$, fie două treceri adjuncte) sunt așadar structural necesare.

## 3. Poate fi rezolvat $S J S^T$ prin două treceri semiliniare, incluzând bordura nilpotentă?

**Răspuns: NU la dimensiune fixă 34 fără $s$ pentru $h \ge 3$ (72,55% din lotul ponderat); DA exact pentru $h \in \{0, 1, 2\}$, respectiv pe toate cazurile doar după deflație variabilă cu $s$ cunoscut.**

Considerăm operatorul liniar de două treceri pe 34 de cuvinte $z_{\text{2pass}} := G_D^{11}(J F_D^{11}(w))$ aplicat lui $w = (V, U)^T \in \operatorname{Im}(S J S^T)$.

1. **Identitatea izotropă în caracteristica 2 și pragul exact $h \le 2$.** Pentru orice $\kappa, \kappa' \in \ker S$ (provenind din $(\tilde{A} q, \tilde{B} q)$ cu $\deg q < s$), în caracteristica 2 avem identic $\langle \kappa', J\kappa \rangle = [X^{16}](2\tilde{A}\tilde{B} q q') = 0$, deci $J(\ker S) \subset (\ker S)^\perp = \operatorname{Im}(S^T)$. Fie $b(h) := \max(0, h - 1 - s) = \max(0, \lceil h/2 \rceil - 1)$ dimensiunea bordurii nilpotente $N_h / \ker(S^T) \cong \operatorname{Im}(S) / N_h^\perp$.
   - Pentru **$h \in \{0, 1, 2\}$**, $b(h) = 0$: $\operatorname{Im}(F_D^{12}) = N_h^\perp = \operatorname{Im}(S)$ și $\sqrt{R_D} = \operatorname{Im}(S^T)$. Prin izotropia lui $\ker S$, $S J S^T z_{\text{2pass}} = w$ este **exact** pentru **toate** intrările cu $h \le 2$: **28.109 / 28.109** ponderate (2.818 la $h=0$, 9.504 la $h=1$, 15.787 la $h=2$), 113 / 113 dirijate și 5 / 5 istorice. La $h = 0, 1$ coincide cu soluția canonică `dual35`; la $h = 2$ este necanonică pe toate cele 15.787 de rânduri ponderate, dar satisface exact $S J S^T z = w$ și se inversează complet prin `reverse_raw`.
   - Pentru **$h \ge 3$** ($b(h) \ge 1$), apar două moduri de eșec care anulează **74.291 / 74.291 (100%)** din rândurile ponderate cu $h \ge 3$:
     - *Eșecul 1 (trecerea 1):* $S J S^T z_{\text{2pass}} = F_D^{12}(w) + S(J\sqrt{\eta})$ cu $\eta \in N_h$, iar $S(J\sqrt{\eta})$ este suportat exclusiv pe indicii $17\dots 33$. Astfel, $(H Y_V')_{s\dots h-2} = (F_D^{12}(w))_{s\dots h-2} = 0$, distrugând cele $b(h)$ coordonate active $V_s, \dots, V_{h-2}$.
     - *Eșecul 2 (trecerea 2, chiar cu $V_{s\dots h-2}=0$):* chiar când $F_D^{12}(w) = w$ este exact (martor sintetic $h=3, V_1=0$, precum și 31/32 cazuri dirijate la $h=3$), cele $h-1$ grade de libertate ale lui $\eta \in N_h$ au doar $s$ constrângeri din $U[:s]=0$, lăsând $b(h)$ parametri care corup $U$.
2. **Obstacolul ireductibil de subspațiu $R_D$ (valabil pentru ORICE hartă $z = G_D^{11}(M(w))$ cu ieșire în $R_D$).** Există o soluție $z \in R_D$ a lui $S J S^T z = w$ pentru orice $w \in \operatorname{Im}(S J S^T)$ dacă și numai dacă $R_D + \ker(S J S^T) = \mathbb{F}_{4096}^{34}$, echivalent cu rang maxim de coloană $b(h)$ pentru matricea Toeplitz $T_{s, b(h)}(D_{\text{true}}) \in \mathbb{F}_{4096}^{s \times b(h)}$ cu intrări $(i, c) \mapsto D^*_{h + 17 + i - s - c}$.
   - La fiecare $h = 2s + 1 \ge 3$ impar, $T_{s,s}$ este **pătratică** (la $h=3$: $D^*_{19}$; la $h=5$: $D_{20}^2 + D_{19} D_{21}$). În lotul ponderat real am identificat **10 contraexemple efective** (4 la $h = 3$, e.g. indice ponderat `63588` / global `64266` cu $D^*_{19}=0$, $\operatorname{rank}(S J S^T|_{R_D}) = 31 < 32$; și 6 la $h = 5$, e.g. indice ponderat `24704` / global `25382`, $\operatorname{rank} = 29 < 30$), pe toate 10 fiind verificat prin eliminare gaussiană peste $\mathbb{F}_{4096}$ că **nu există niciun** $z \in R_D$ cu $S J S^T z = w$.
   - Chiar și la $h = 4$ par ($s=2, b(4)=1$), martorul sintetic complet descompus $D_{\text{true}}(X) = (X^{13} + g^{13})(X^{13} + g^{26})(X^5 + g^{15})$ ($g = 2$, 31 rădăcini nenule distincte, $D^*_{19} = D^*_{20} = 0$) dă $\operatorname{rank}(S J S^T|_{R_D}) = 29 < 30$ și `solvable_in_RD = false`, în timp ce `P_laurent` și `F_direct` rămân exacte (deoarece extrag $Y_U$ și $Y_V$ din **doi** vectori separați din $R_D$, nu dintr-un singur vector stivuit $z = (Y_U, Y_V)^T \in R_D$).
3. **Varianta deflatată (cu $s$ cunoscut).** După împărțirea la $X^s$ la dimensiune variabilă $2(17-s)$, avem $\tilde{h} = h - 2s \in \{0, 1\}$, deci $b(\tilde{h}) = 0$, iar $\tilde{G}_{\tilde{D}}^{11} \circ J_{34-2s} \circ \tilde{F}_{\tilde{D}}^{11}$ reproduce **bit cu bit** soluția canonică `dual35` pe toate cele 103.078 de rânduri — dar reintroduce dependența explicită de $s$.

## 4. Dependențe, costuri proiectate și obstacole la plafonul de 889 Q

**Dependența de descompunerea Reed–Solomon.** Toate rutele semiliniare (`P_laurent`, `UV_laurent`, `F_direct`, `two_pass`, `deflated_two_pass`) depind strict de $D_{\text{true}}(X) \mid (X^{4095} + 1)$: pe martorul sintetic nedescompus $D^* = X^{35} + X^2 + 1$, $G_D^{12} \neq I_{34}$ și toate rutele semiliniare eșuează, în timp ce identitatea $S J S^T = \begin{pmatrix} 0 & H \\ H & 0 \end{pmatrix}$ și `reverse_raw` rămân universale.

**Costuri VERIFIED (referințe R09/R10) vs. PROJECTED (rute semiliniare).** Unitățile verificate din [dual_frame35](../../free_width_arch_09/chair/dual_frame35.py) și [carry17](../../free_width_arch_10/chair/SOLVER.md) sunt: `sqrt`/`sq` = 0 T, produs în $\mathbb{F}_{4096}$ = 42 T, inversă = 102 T, `triangle(34)` = 7.452 T (`plan(34,1)=141`), `triangle(35)` = 7.746 T (`plan(35,1)=147`); nucleul R10 `carry17` costă **66.191 T pe sens / 132.382 T dus-întors** la **878 Q vârf** (din 852 Q date + 37 Q liberi până la 889 Q).

Un singur pas out-of-place al lui $G_D$ (`syl_t`) sau $F_D$ (`syl`) efectuează două produse polinomiale $18 \times 17 \to 34$ (sau transpusele lor Tellegen), cu rang biliniar optim peste $\mathbb{F}_{4096}$ de $2 \times 34 = 68$ produse = **2.856 T/pas** (612 produse = 25.704 T naiv; 1.428 T pentru ultimul semi-pas de 17 cuvinte).

| Rută / Mecanism | Domeniu valid $h$ | Necesită $s$ / fereastră | Ancile min. PROJECTED (p=4) | Cost calcul 1-sens PROJECTED (p=4 / p=10) | Obstacol decisiv la 889 Q (37 Q liberi) |
|---|---|---|---:|---:|---|
| R10 `carry17` (**VERIFIED**) | $0\dots 35$ (salt $\le 2$) | nu / nu | **26 Q** (878 Q vârf) | **66.191 T** (măsurat) | referință (+ pregătire bandă lipsă) |
| `P_laurent` ($G_D^{11}$ pe $q[:34], q[1:]$) | $0\dots 35$ (toate) | nu / nu | **2.052 Q** (+2.015 Q) | 193.386 T / 124.842 T | singularitate $S^T$ pe loc + pebbling Bennett |
| `F_direct` ($F_D^{11}$ pe $u, V$) | $0\dots 35$ (toate) | nu / nu | **2.052 Q** (+2.015 Q) | 188.496 T / 119.952 T | singularitate $S$ pe loc + pebbling Bennett |
| `two_pass` fix 34 ($G_D^{11} J F_D^{11}$) | **$0, 1, 2$ doar** | nu / nu | 2.040 Q (+2.003 Q) | eșuează la $h \ge 3$ | bordură nilpotentă + 10 contraexemple $R_D$ |
| `deflated_two_pass` | $0\dots 35$ (toate) | **da** / nu | 2.040 Q (+2.003 Q) | $> 119.952$ T | necesită $s$ + pebbling Bennett |

Două obstacole fizice stricte blochează toate rutele semiliniare la 889 Q:
1. **Singularitate și circularitate pe loc:** implementarea pe loc în 34 de cuvinte a unui singur pas $G_D$ sau $F_D$ cere aplicarea reversibilă pe loc a lui $S^T$ sau $S$. Pentru $h \ge 2$ (**90.078 / 102.400 = 87,97%** din lotul ponderat), $\operatorname{rank}(S) = \operatorname{rank}(S^T) = 34 - s < 34$, deci nicio poartă unitară pe 34 de cuvinte nu poate implementa $S$ sau $S^T$. Chiar și la $s = 0$, un circuit reversibil pe loc pentru $S, S^T$ este circular: 2 apeluri inverse rezolvă direct $(S J S^T)^{-1} = (S^T)^{-1} J S^{-1}$, fără 22 de pași Frobenius.
2. **Bariera de lățime și T-count a pebbling-ului Bennett out-of-place:** prin programare dinamică exactă pe lanțul de lungime 11, atingerea pasului 10 în schema compute–copy–uncompute cere cel puțin $p = 4$ registre suplimentare de 34 de cuvinte ($2^3 - 1 = 7 < 10 \le 15 = 2^4 - 1$, $16$ pași la urcare + $16$ la dezcalculare = 33 pași compleți / 32,5 semi-pas), adică $4 \times 408 = 1.632$ Q + $420$ Q pentru registrul țintă = **2.052 Q suplimentari** (de $55\times$ peste bugetul de 37 Q), iar curățarea completă a stării 11 cere $p \ge 5$ (**2.040 Q** fără țintă, 33 pași/trecere). Chiar cu $p = 10$ registre suplimentare (**4.500 Q** extra), doar calculul direct al celor două treceri costă **119.952 T** (`F_direct`)–**124.842 T** (`P_laurent`) pe un singur sens, înaintea dezcalculării intrării $P$ (prin $P = \widehat{K} D' \bmod D^*$ sau `reverse_raw`) și a dublării dus-întors — depășind deja de $> 2\times$ nucleul verificat `carry17` (66.191 T/sens) la o lățime de peste $5\times$ mai mare.

## 5. Ce rămâne deschis și reproducere

Rutele `P_laurent` și `F_direct` oferă identități algebrice globale exacte fără $s$ și fără fereastră separată pe cuvinte, însă nu furnizează o reducere fizică sub 889 Q (lipsesc: o realizare reversibilă pe loc a hărților semiliniare care ar ocoli singularitatea de pe 87,97% din lot și circularitatea, pregătirea benzii de câturi din 70 de momente, salturile $> 2$ și certificarea globală).

**Reproducere.** Din directorul `neon_window`, cu prefixul CPU convenit: `python -I -B ..\guard.py check.py` (vârf RSS măsurat de gardă: 93,2 MB < 400 MB). Fișiere livrate: [check.py](check.py), [receipt.json](receipt.json), [handoff.json](handoff.json), [REPORT.md](REPORT.md).
