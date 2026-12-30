<!-- SPDX-License-Identifier: Apache-2.0 -->
# Runda 6 · `gemini_trace` — Colapsul afin al urmei, operatorul Cartier–Niederreiter fără reduceri modulare și interfața cu scindarea factorilor (inclusiv zerouri)

## 1. Rezumat executiv și delimitarea statutului

- **CERTIFIED (exclusiv arhiva oficială, nerulată):** arhiva `#76` (`Q = 889`, `306,231705418 B`, `0` erori pe `307.200` probe oficiale).
- **VERIFIED (evidență finită deterministă, algebră și martori, fără circuit complet de porți / HMR / build):** [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/check.py) și [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/receipt.json), rulate prin `python -I -B ..\guard.py check.py` (PowerShell 7.5+, un singur nucleu CPU, `time_s = 26,979`, `peak_RSS_bytes = 70.561.792 < 400 MB`, `0` erori):
  - **Suita 1:** verificare exhaustivă pe toate cele `4.096` elemente din $\mathbb{F}_{2^{12}}$ (`0x1053`) $\times$ `12` adâncimi $\times$ `4` reprezentări (`196.608` evaluări).
  - **Suitele 2–3:** `654` cazuri reale din cohorta comună verificată (`154` dirijate acoperind $k=0\dots 35$ + `500` ponderate din lotul `pair_sha256 = 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`), totalizând **`131.466` scindări de noduri** pe toate cele `12` niveluri, `31.153` verificări ale ecuației diferențiale Niederreiter, `3.192` evaluări Cartier în $r$ puncte, `12.616` inverse locale Sylvester–Bézout $\mathcal{C}_1^{-1}$, `428` teste de ordin `12` ($\mathcal{C}_1^{12}=\mathrm{id}$) și `654` cicluri dus–întors in-place pentru extragerea lui $N$ la frunze.
  - **Suitele 4–6:** `204` turnuri de pliere aditivă ($F_0 \to F_{11}$), `75` ridicări inverse complete cu `273` eliminări de perechi cuplate, construcția explicită a bazei normale optime de tip I ($\zeta_{13}=\mathtt{0xa85}$, $C_N=23$) și toți cei **`7` martori de infirmare W1–W7**.
- **PROJECTED (exclusiv model aritmetic în `mul12` la `42 T/mul12` și plafoane $Q^2$ la `< 290 B`):** fără rutare cuantică variabilă, fără sinteză reversibilă a GCD-ului, fără codare/decodare de antet `851` biți, fără $H, H^{-1}$ și fără plăți HMR. Nu revendicăm un circuit competitiv complet; `T_forward`, `T_inverse` și `peak_Q` sunt lăsate explicit `null` în [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/handoff.json).

**Rezultatul structural central.** În arborele de prefixe din [TREE.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/chair/TREE.md), evaluarea naivă a lui $B = N\operatorname{Tr}(\alpha_{11-h} X)\bmod D$ plătește `11` pătrări cu reducere densă modulo $D$ + produsul $NT\bmod D$ (`15.505 mul12` la $r=35$, `186.060 mul12` pe un drum de grad `35` de-a lungul celor `12` niveluri). Când suportul se află în clasa afină cunoscută $c + V_d$ ($d = 12 - h$, baza standard `0x1053` care păstrează ordinea `GROUP16`):

1. **Identitatea I (Colaps afin + dublare de semi-urmă pentru $B$):** $\operatorname{Tr}(\alpha_{d-1}x) = \kappa_d(c) + \eta_{d-1}^{-1} s_{d-1}(x) = \kappa_d(c) + L_{\text{low}}(x) + (L_{\text{hi}}(x))^{2^s}$ cu $s = \max(0, 6-h)$, $\deg L_{\text{low}}, \deg L_{\text{hi}} \le 32$, $\kappa_d(c)$ **$\mathbb{F}_2$-liniar (0 T chiar pentru $c$ cuantic)** și $\kappa_d(0)=0$. La rădăcină ($h=0$), $T = H_6 + H_6^{64}\bmod D$ atinge limita inferioară exactă de dublare a gradului $\lceil\log_2(2048/34)\rceil = 6$ fără registru acumulator; la $h \ge 6$ pătrările și registrul $T$ dispar complet (`21` pătrări vs `132` naiv; reducere $4{,}47\times$ în `mul12` școlar).
2. **Identitatea II (Operatorul Cartier–Niederreiter $\mathcal{C}_1$ fără nicio reducere modulară pentru $Q = D_L D_R'$):** cu $D = D_0^2 + X D_1^2$, operatorul $\mathcal{C}_1(M) := M_0 D_1 + M_1 D_0$ acționează pe fracții parțiale prin $r_x \mapsto r_x^{1/2}$, **conservă exact $X^m \mid M$ pentru orice $m \ge 0$ (par sau impar)** și costă doar **$2r$ `mul12`** prin evaluare Clifford în $r$ puncte publice. Schema **Cartier–Horner** pe baza Moore inversată $\{x^{2^{-k}}\}_{k=0}^{d-1}$ construiește determinist soluția exactă $Q = D_L D_R'$ a ecuației lui Niederreiter ($Q'D + QD' = Q^2$, $\mathcal{C}_1(Q)=Q$) în **$(2d-3)r$ `mul12` cu ZERO reduceri modulare** (`735 mul12` la $h=0, r=35$, de **`21,1×`** mai puțin decât `15.505`; **`4.235 mul12`** cumulat pe toate cele `12` niveluri, **liniar în $\sum r_i = 35$ indiferent de partiția rădăcinilor**, de **`43,9×`** sub naiv!). Varianta **Half-Trace Cartier** reduce adâncimea secvențială de la $d-1$ la $s = \max(0, 6-h)$ (cu $\mathcal{C}_1^6$ involuție la $h=0$). În plus, pe subspațiul fizic $X^m \mid M$, $\mathcal{C}_1$ este **bijectiv** (spre deosebire de $P \mapsto P^2\bmod D$, care este singular la $m \ge 2$!) și are inversă locală într-un singur pas prin Bézout de jumătate de grad pe $(P_0, P_1)$.
3. **Identitatea III (Interfața cu $N$ și zerouri — amânarea lui $N$ la frunze in-place):** deoarece $Q = D_L D_R'$ depinde numai de $D$ și $\gcd(D, Q) = D_L$ păstrează exact toate zerourile $X^m$, arborele pe `12` niveluri poate rula exclusiv pe $D$ (`431` biți frontieră $D$ + `420` biți $N$ neatins = aceiași **`851` biți**), urmat la frunze de conversia **100% in-place** (triunghi Newton + fracții parțiale) $(N, x_1\dots x_{35}) \leftrightarrow (g_1\dots g_{35}, x_1\dots x_{35})$ cu numitor sigur la zerouri $\tilde{\delta}_{k,j}=(x_{k+1}+x_{j+1})\oplus[x_{k+1}=0] \neq 0$ (cost invers fără nicio inversare de corp: `1.190 mul12`).
4. **Obstrucția structurală decisivă (lățimea la `Q = 876` + martorii W1–W7):** chiar cu reducerea de `43,9×` a operațiilor aritmetice pentru mască, **niciuna** dintre identitățile polinomiale dense nu încape în cei `36` qubiți liberi la $h=0$ (`25` la $h\ge 1$) ai lui `Q = 876`: materializarea unui singur polinom dens ($T, B$ sau $Q$) ridică vârful la cel puțin `Q >= 1.260` (tăind bugetul `< 290 B` de la `317.236 T` la `153.338 T`), iar cu un registru auxiliar suplimentar de lucru (`Q >= 1.691`) plafonul scade la `85.134 T`.

---

## 2. Identități matematice falsificabile

Lucrăm peste $K = \mathbb{F}_{2^{12}} = \mathbb{F}_2[\theta]/(\theta^{12}+\theta^6+\theta^4+\theta+1)$ (`0x1053`). Fie $\alpha_j \in K$ ($j=0\dots 11$) baza duală cu $\operatorname{Tr}(\alpha_j x) = (x \gg j) \mathbin{\&} 1$, și steagul $V_0=\{0\} \subset V_1 \subset \dots \subset V_{12} = K$, $V_d = \operatorname{span}_{\mathbb{F}_2}\{1,\theta,\dots,\theta^{d-1}\}$. La adâncimea publică $h \in \{0\dots 11\}$, punem $d = 12 - h$, bitul de scindare $j = d - 1 = 11 - h$, și un nod cu prefix `id` are toate rădăcinile reale în clasa afină $c + V_d$, $c = \mathrm{id}\cdot 2^d$. Polinomul nodului este $D(X) = X^m P(X)$ monic de grad $r$, $P(0)\neq 0$ liber de pătrate, $X^m \mid N(X)$, $N/D = \sum_{x \in S} g_x/(X+x)$.

### 2.1 Identitatea I — Polinoame de subspațiu și dublare de semi-urmă (Ore 1933; Cantor 1989; Lin–Chung–Han 2014; von zur Gathen–Shoup 1992)

Definim polinoamele liniarizate de subspațiu $s_0(X) = X$, $s_{k+1}(X) = s_k(X)^2 + \eta_k s_k(X)$, $\eta_k = s_k(\theta^k) \neq 0$, astfel încât $\ker(s_k) = V_k$ și $\deg s_k = 2^k$. Pentru $x = c + b\theta^{d-1} + u \in c + V_d$ ($u \in V_{d-1}, b \in \{0,1\}$), liniaritatea lui $s_{d-1}$ dă $s_{d-1}(x) = s_{d-1}(c) + b\eta_{d-1}$, deci exact pe toată clasa $c + V_d$:

$$\operatorname{Tr}(\alpha_{d-1} x) = T_{d,c}(x) := \underbrace{\frac{s_{d-1}(c)}{\eta_{d-1}}}_{\kappa_d(c)} + \sum_{i=0}^{d-1} \beta_{d,i} x^{2^i} = \kappa_d(c) + L_{\text{low}}(x) + \bigl(L_{\text{hi}}(x)\bigr)^{2^s}, \qquad s := \max(0, 6-h),$$

unde $\beta_{d,i} = \lambda_{d-1,i}/\eta_{d-1}$ sunt **constante publice independente de $c$**, $\deg L_{\text{low}}, \deg L_{\text{hi}} \le 32$, iar:
- pentru $h \le 5$ ($s = 6 - h$): $L_{\text{low}}(X) = \sum_{i=0}^{5}\beta_{d,i}X^{2^i}$ și $L_{\text{hi}}(X) = \sum_{i=6}^{d-1}\beta_{d,i}^{2^{-s}} X^{2^{i-s}}$ (la $h=0$: $L_{\text{low}} = L_{\text{hi}} = H_6(X) := \sum_{i=0}^5 \alpha_{11}^{2^i}X^{2^i}$, deci $T = H_6 + H_6^{64}\bmod D$ **fără registru acumulator**);
- pentru $h \ge 6$ ($s = 0$): $L_{\text{hi}} = 0$, iar $B(X) = \kappa_d(c) N(X) + \bigl(L_{\text{low}}(X) N(X) \bmod D(X)\bigr)$ nu formează niciodată $T(X)$ și folosește **zero pătrări** (doar $2^{d-1}$ pași de reducere modulo $D$);
- $\kappa_d(c)$ este o aplicație **$\mathbb{F}_2$-liniară (`0 T` Clifford)** de cei $h$ biți cuantici ai lui `id`, cu $\kappa_d(0)=0$.

Deoarece $P(X) \mid (T_{d,c}(X) + \operatorname{Tr}(\alpha_{d-1} X))$ și $X^m \mid N(X)$, rezultă identitatea exactă (inclusiv pe nilpotenții $X^m$):

$$B(X) = N(X)\operatorname{Tr}(\alpha_{d-1}X)\bmod D(X) \equiv N(X)\,T_{d,c}(X) \pmod{D(X)}.$$

**Limită de dublare a gradului (`VERIFIED`):** pornind de la orice polinoame de grad $\le 34$ și folosind doar pătrări + combinații liniare, atingerea gradului $2^{11}=2.048$ cere cel puțin $\lceil\log_2(2048/34)\rceil = \mathbf{6}$ pătrări la $h=0$. $H_6 + H_6^{64}$ atinge exact acest prag (identic pentru toate turnurile de subcorpuri $\mathbb{F}_{64}, \mathbb{F}_{16}, \mathbb{F}_8, \mathbb{F}_4$).

### 2.2 Identitatea II — Operatorul Cartier–Niederreiter fără reducere modulară și inversa locală Sylvester–Bézout (Cartier 1957, 1958; Niederreiter 1993, 1994; Göttfert 1994; Bostan–Caruso–Roques 2024)

Scriem unic peste corpul perfect $K$ de caracteristică `2` (operație pur Clifford, `0 T`, prin extragerea coeficienților pari/impari și radicalul $\mathbb{F}_2$-liniar $a \mapsto a^{1/2}$):

$$D(X) = D_0(X)^2 + X D_1(X)^2, \qquad M(X) = M_0(X)^2 + X M_1(X)^2.$$

Definim **operatorul Cartier** $\mathcal{C}_1 : K[X]_{<r} \to K[X]_{<r}$ (relativ la $D$ fix) și sămânța de grad $<r$:

$$\mathcal{C}_1(M)(X) := M_0(X) D_1(X) + M_1(X) D_0(X), \qquad Z_0(X) := X D'(X) + (r \bmod 2) D(X).$$

**Teorema 2.2 (Acțiune pe fracții parțiale, invarianța la zerouri și ecuația Niederreiter — `VERIFIED`):**
1. $Z_0$ costă **`0 T`** (selectează termenii pari ai lui $D$ pentru $r$ impar, respectiv termenii impari pentru $r$ par), satisface **$X^m \mid Z_0$ pentru orice $0 \le m \le r$ (par sau impar)** și $Z_0/D = \sum_{x \in S} x/(X+x)$. Mai mult, $\mathcal{C}_1(Z_0) = D_0 D_1$ (un singur produs de jumătate de grad, `r mul12`).
2. Pentru orice $M \in K[X]_{<r}$ cu $X^m \mid M$ și $M/D = \sum_{x \in S} r_x/(X+x)$, rezultă $\deg\mathcal{C}_1(M)<r$, **$X^m \mid \mathcal{C}_1(M)$ necondiționat**, $\mathcal{C}_1(M)/D = \sum_{x\in S} r_x^{1/2}/(X+x)$ și $\mathcal{C}_1(\lambda M)=\lambda^{1/2}\mathcal{C}_1(M)$. Pe subspațiul fizic $\mathcal{P}_D = \{M : \deg M < r,\; X^m \mid M\}$, $\mathcal{C}_1$ este **bijectiv** cu $\mathcal{C}_1^{12}=\mathrm{id}$.
3. Pe clasa afină $c+V_d$, matricea Moore inversată $(v_j^{2^{-k}})_{0\le k,j < d}$ are determinant $(\det M(v))^{2^{-(d-1)}}\neq 0$, deci există constante publice unice $\mu_{d,0}\dots \mu_{d,d-1}\in K$ și forma $\mathbb{F}_2$-liniară $\tilde{\kappa}_d(c) = \sum_{k=0}^{d-1}\mu_{d,k} c^{2^{-k}}$ ($\tilde{\kappa}_d(0)=0$) cu $\operatorname{Tr}(\alpha_{d-1}x) = \tilde{\kappa}_d(c) + \sum_{k=0}^{d-1}\mu_{d,k} x^{2^{-k}}$. Recurența **Cartier–Horner**

$$W_{d-1} = \mu_{d,d-1}^{2^{d-1}} Z_0, \quad W_{d-2} = \mu_{d,d-1}^{2^{d-2}} D_0 D_1 + \mu_{d,d-2}^{2^{d-2}} Z_0, \quad W_j = \mathcal{C}_1(W_{j+1}) + \mu_{d,j}^{2^j} Z_0\;(j=d-3\dots 0),$$

$$Q(X) := W_0(X) + \tilde{\kappa}_d(c)\,D'(X)$$

satisface exact:

$$Q(X) = D_L(X)\,D_R'(X), \qquad \mathcal{C}_1(Q) = Q \iff Q'D + QD' = Q^2, \qquad \gcd(D, Q) = D_L(X)$$

(cu toate zerourile $X^m \mid D_L$ păstrate exact, deoarece $m \ge 1 \implies c=0 \implies \tilde{\kappa}_d(0)=0$, deci $D'$ nu se adună niciodată când există zerouri).
4. **Evaluare fără reducere modulară:** deoarece $\deg(M_0 D_1), \deg(M_1 D_0) < r$, evaluarea în $r$ puncte publice $\xi_0\dots\xi_{r-1}\in K$ (transformări Clifford fixe) calculează un pas $\mathcal{C}_1(M)$ în exact **$2r$ `mul12`** (`r mul12` pentru $Z_1 = D_0 D_1$). Costul întregului Cartier–Horner la adâncimea $h$ este **$(2d-3)r$ `mul12`** ($d\ge 2$) și **`0 mul12`** la $h=11$ ($d=1$, unde $D'=1$ pentru $c\neq 0$, deci $Q=Z_0+c$, **`0 T` chiar cu $c$ cuantic**!).
5. **Varianta Half-Trace Cartier (adâncime redusă $s = \max(0, 6-h)$):** alegând baza Moore mixtă $\{x^{2^0}\dots x^{2^5}\} \cup \{x^{2^{-1}}\dots x^{2^{-s}}\}$, obținem $Q = (M_{\text{low}}D'\bmod D) + \mathcal{C}_1^s(M_{\text{hi}}D'\bmod D) + \hat{\kappa}_d(c)D'$. La $h=0$, $M_{\text{low}}=M_{\text{hi}}=H_6$, deci $Q = U_6 + \mathcal{C}_1^6(U_6)$ cu $U_6 = H_6 D'\bmod D$ și $(\mathcal{C}_1^6)^2 = \mathrm{id}$.
6. **Inversa locală $\mathcal{C}_1^{-1}$ într-un singur pas (fără stivă de 11 pași):** scriind $D = X^m P$, $P = P_0^2 + X P_1^2$ ($\deg P = k = r-m$, $\gcd(P_0,P_1)=1$ necondiționat!) și $M = X^m(\tilde{M}_0^2+X\tilde{M}_1^2)$, ecuația $\mathcal{C}_1(M) = X^m \tilde{A}$ se reduce atât pentru $m$ par cât și pentru $m$ impar la sistemul Sylvester nesingular $\tilde{M}_0 P_1 + \tilde{M}_1 P_0 = \tilde{A}$. Cu un singur Bézout de jumătate de grad $u P_1 + v P_0 = 1$ ($\deg P_0, P_1 \le 17$), recuperăm direct $\tilde{M}_0 = \tilde{A}u\bmod P_0$ ($k$ par), respectiv $\tilde{M}_1 = \tilde{A}v\bmod P_1$ ($k$ impar), și celălalt factor prin împărțire exactă.

### 2.3 Identitatea III — Interfața cu $N$ și zerouri: arbore exclusiv pe $D$ + extragere in-place la frunze

Deoarece $Q = D_L D_R'$ nu folosește $N$, putem păstra $N$ neatins (`420` biți) de-a lungul tuturor celor `12` niveluri, scindând numai $D$ (`431` biți frontieră $D$ + `420` biți $N$ = aceiași `851` biți). La frunze obținem rădăcinile ordonate $x_1=\dots=x_m=0 < x_{m+1}<\dots<x_{35}$. Conversia $(N, x_1\dots x_{35}) \leftrightarrow (g_1\dots g_{35}, x_1\dots x_{35})$ se execută **100% in-place** pe cei `420` de biți ai lui $N$:
1. **Monomial $\to$ baza Newton** (împărțire sintetică succesivă cu $X+x_t$, $t=1\dots 34$): $\binom{35}{2} = 595$ `mul12`, `0` inversări. Deoarece $X^m \mid N$, primii $m$ coeficienți Newton sunt automat $c_0=\dots=c_{m-1}=0$.
2. **Newton $\to$ reziduuri $g_j$** (telescoparea fracțiilor parțiale $\frac{1}{(X+x_j)(X+x_k)} = \frac{1}{x_k+x_j}(\frac{1}{X+x_j}+\frac{1}{X+x_k})$): pentru $k=1\dots 34$, $j=0\dots k-1$,
   $$\tilde{\delta}_{k,j} := (x_{k+1} \oplus x_{j+1}) \oplus [x_{k+1}=0] \neq 0, \qquad a_j \leftarrow a_j \cdot \tilde{\delta}_{k,j}^{-1}, \qquad a_k \leftarrow a_k \oplus a_j.$$
   Deoarece zerourile sunt sortate la stânga și rădăcinile nenule sunt distincte, $x_{k+1}=x_{j+1} \iff x_{k+1}=0$, deci un singur bit de test $[x_{k+1}=0]$ pe $k$ (`34×11 = 374 T`) garantează $\tilde{\delta}_{k,j}\neq 0$ pe tot suportul, iar la $x_{k+1}=0$ avem deja $a_j=0$, deci $0\cdot 1^{-1}=0$ rămâne invariant.
   - **Atenție la reversibilitate cuantică:** pasul clasic invers $a_j \leftarrow a_j \cdot \tilde{\delta}_{k,j}$ are `0` inversări (`1.190 mul12` total), însă într-un circuit cuantic in-place, suprascrierea $a_j \mapsto a_j \cdot \tilde{\delta}_{k,j}$ necesită tot $\tilde{\delta}_{k,j}^{-1}$ pentru curățarea vechiului $a_j$ (`595` inversări dacă se face pereche-cu-pereche, față de `~17` inversări în [numerator.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/chair/numerator.py) pe rădăcini cunoscute).

### 2.4 Identitatea IV — Turnul de pliere aditivă $F_0 \to F_{11}$ (Cantor 1989; Gao–Mateer 2010) și baza normală de tip I (Mullin et al. 1988)

1. **Pliere aditivă:** descompunerea Taylor Clifford (`0 T`) $F_k(Y_k) = A_k(Z) + Y_k B_k(Z)$ cu $Z = Y_k^2 + \eta_k Y_k$ produce $F_{k+1}(Z) = F_k(Y_k)F_k(Y_k+\eta_k) = A_k(Z)^2 + \eta_k A_k(Z)B_k(Z) + Z B_k(Z)^2$ printr-un **singur produs de jumătate de grad $A_k B_k$** (`35 mul12` la $r=35$, `385 mul12` pentru toate cele `11` niveluri -> $F_{11}(Y_{11}) = Y_{11}^{r_L}(Y_{11}+\eta_{11})^{r_R}$, dând exact gradele $(r_L, r_R)$ fără GCD). Ridicarea inversă $(L_{k+1}, R_{k+1}) \to (L_k, R_k)$ satisface exact reconstrucția rațională $B_k P \equiv A_k Q \pmod{L_{k+1}}$ după eliminarea perechilor cuplate $G=\gcd(A_k, B_k, L_{k+1})$ ($G^2 \mid L_{k+1}$). Totuși, harta $F_k \mapsto F_{k+1}$ este ireversibilă (martorul W6), impunând stocarea punctelor de control $F_k$.
2. **Baza normală optimă de tip I în $\mathbb{F}_{2^{12}}$:** cum $12+1=13$ este prim și $\operatorname{ord}_{13}(2)=12$, $\zeta_{13}=\theta^{315}=\mathtt{0xa85}$ generează o bază normală optimă de tip I cu $C_N=23$ și bază duală normală $\delta^{2^j}$ ($\delta=1+\zeta_{13}^{-1}=\mathtt{0xa07}$). Întrucât schimbarea de bază pe elementele corpului este Clifford (`0 T`), iar pragul de dublare a gradului $s=\max(0, 6-h)$ este **invariant la alegerea bazei** (și compoziția modulară Brent–Kung / von zur Gathen–Shoup cere $\ge 11$ produse modulare + `1.260 mul12` la $r=35$, strict mai scumpă), baza normală nu aduce economie de T-count și ar rupe ordinea `GROUP16`.

---

## 3. Martori expliciți de infirmare (W1–W7 — `VERIFIED` în `receipt.json`)

| Martor | Scurtătura infirmată | Instanță concretă în `0x1053` | Verdict verificat |
|---|---|---|---|
| **W1** | Scindarea naivă $\gcd(D, T)$ fără $N$ și fără Cartier | $D = X^2(X+2048)$ ($m=2$) | $\gcd(D, T) = X \neq X^2$; $\gcd(D, Q) = X^2$ exact. |
| **W2** | Pătrarea in-place $P \mapsto P^2 \bmod D$ reversibilă | $D = X^2(X+1)$, $P_a = X(X+1)$, $P_b = 0$ | $P_a^2 \equiv P_b^2 \equiv 0 \pmod D$: **neinjectivă** la $m\ge 2$. |
| **W3** | Inversarea globală a matricei Sylvester $\mathcal{S}_D$ la $m\ge 2$ | $D = X^2(X+1)$, $M = 1+X \notin \mathcal{P}_D$ | $\mathcal{C}_1(1+X)=0$ ($\operatorname{Res}(D_0,D_1)=0$), dar $\mathcal{C}_1(5X^2)=\sqrt{5}X^2$ bijectiv pe $\mathcal{P}_D$. |
| **W4** | Termen constant $\tilde{\kappa}_d(0)\neq 0$ la $m$ impar | $D = X(X+2048)$ ($m=1$) | $\tilde{\kappa}=0\implies\gcd=X$; $\tilde{\kappa}=1\implies X+2048$ (inversare!); $\tilde{\kappa}=2\implies 1$ (pierde $X$). |
| **W5** | Folosirea lui $\operatorname{egcd}(D, Q)$ ca Bézout pentru $(D_L, D_R)$ | $D_L=(X+1)(X+2)$, $D_R=(X+2048)(X+2049)$ | $\operatorname{egcd}(D,Q)$ dă $aD_R+bD_R'=1$; $bD_L \bmod D_R = 2X+126 \neq 1$. |
| **W6** | Pliere aditivă $F_k \mapsto F_{k+1}$ in-place fără stocare | $D_a=(X+2)(X+4)$, $D_b=(X+3)(X+4)$ | $D_a \neq D_b$, dar $F_1(D_a)=F_1(D_b)=Z^2+18Z+120$ ($2^{\text{necuplate}}$-la-1). |
| **W7** | Transfer Frobenius $T_0\bmod D \to T_1\bmod D$ în bază normală | $D=(X+2843)(X+3506)$ în ONB $\zeta_{13}$ | $T_0 \equiv 0 \pmod D$, $T_1 = 3817X+531 \not\equiv 0$; $\sigma(X^2\bmod D)\neq X^2\bmod D$. |

---

## 4. Registre, restaurare, lățime cu toate controalele și contabilitatea costurilor

### 4.1 Registre de intrare/ieșire și restaurare (pentru un pas de nod cu grad $r$ la adâncimea $h$)

- **Intrare:** $(D, N)$ de $24r$ biți (la $h=0$: `840` biți; pe o tăietură generală: `851` biți incluzând antetul de prefixe și grade) + `id` ($h$ biți, din antet).
- **Ieșire dorită:** $(D_L, D_R)$ (și $(N_L, N_R)$ dacă nu amânăm $N$) + actualizarea antetului (`851` biți).
- **Restaurarea măștii $Q$ după scindare:** un avantaj structural nou al lui $Q = D_L D_R'$ este că, **odată obținuți $(D_L, D_R)$**, ștergerea registrului $Q$ nu mai repetă bucla Cartier–Horner: se execută un singur produs polinomial $Q \leftarrow Q \oplus D_L D_R'$ (`r mul12`, adică `35 mul12 = 1.470 T` la $r=35$), iar restaurarea părintelui $D$ este $D \leftarrow D \oplus D_L D_R$ (`r mul12`).
- **Restaurarea intermediarilor $W_j$ din bucla Cartier:** pentru a nu acumula $d-2$ registre dense, există două opțiuni — ambele **netaxate încă la nivel de porți**:
  1. *Cu inversa locală $\mathcal{C}_1^{-1}$:* necesită `2` registre de lucru de $12r$ biți ($W, W'$), `1` registru de $12r$ biți pentru perechea Bézout $(u, v)$ a lui $(P_0, P_1)$ + `6` biți de control pentru multiplicitatea cuantică $m = \operatorname{ord}_X(D)$ și scratch-ul unui EEA reversibil de jumătate de grad ($\le 17$) pe $(P_0, P_1)$.
  2. *Cu pebbling Bennett fără $\mathcal{C}_1^{-1}$:* pe Half-Trace Cartier ($s=6$ la $h=0$), cel puțin `3` registre dense de $12r$ biți (`+1.260` qubiți) + un factor $\sim 2\times$–$3\times$ de recalculare.

### 4.2 Contabilitatea aritmetică (`PROJECTED`, exclusiv `mul12` pentru calculul măștii, `42 T / mul12`)

| Metodă pentru mască (sens unic, fără uncomputare/GCD/rutare/$H$) | $h=0, r=35$ (`mul12`) | Drum $r=35$, toate `12` niv. (`mul12`) | Medie pe `654` cazuri (`mul12`) | Max pe `654` cazuri (`mul12`) | Echiv. `42 T` pe max (`PROJECTED`, **doar mască!**) | Registre dense extra la $r=35$ |
|---|---:|---:|---:|---:|---:|---:|
| Naiv `tree.cpp` ($11$ pătrări + $NT\bmod D$) | `15.505` | `186.060` | `48.237,7` | `186.060` | `7.814.520 T` | $\ge 4$ (`Q >= 2.520`) |
| Colaps subspațiu singur ($11-h$ pătrări) | `15.505` | `107.520` | — | — | `4.515.840 T` | $\ge 3$ (`Q >= 2.100`) |
| Identitatea I: Half-Trace $B$ (`s=max(0,6-h)`) | `9.415` | `41.615` | `27.520,8` | `41.893` | `1.759.506 T` | $\ge 3$ (`Q >= 2.100`) |
| Identitatea IIb: Half-Trace Cartier $Q$ (`s=max(0,6-h)`) | `1.540` | `11.480` | `9.717,7` | `11.480` | `482.160 T` | $\ge 2$–`3` (`Q >= 1.691`) |
| **Identitatea IIa: Cartier–Horner $Q$ (`0` reduceri)** | **`735`** | **`4.235`** | **`3.546,6`** | **`4.235`** | **`177.870 T`** | $\ge 2$–`3` (`Q >= 1.691`) |
| Corecție $\tilde{\kappa}_d(c) D'$ pentru $c$ cuantic ($h=1\dots 10$) | `0` | `<= 180` | — | `<= 180` | `<= 6.264 T` | `12` biți (`0` la $h=0,11$) |
| Identitatea IV: Pliere aditivă $F_0\to F_{11}$ (doar grade $r_L,r_R$) | `385` | — | `385,0` | `385` | `16.170 T` | `1`–`10` (ireversibilă, W6) |

**Tabelul pe adâncimi la $r=35$ (`mul12`):** Cartier–Horner scade exact liniar de la `735, 665, 595, 525, 455, 385, 315, 245, 175, 105, 35, 0` (`h = 0..11`), comparativ cu `15.505` constant la fiecare nivel în varianta naivă. Deoarece costul unui nod de grad $r_i$ este $(2d-3)r_i$ (liniar în $r_i$), suma peste toată frontiera de la adâncimea $h$ nu depășește niciodată $(2d-3)\cdot 35$ indiferent de cum se sparg rădăcinile.

### 4.3 Costul în ambele sensuri, necunoscute explicite și bariera $Q^2$ la `< 290 B`

- **Plafoane totale `< 290 B` ($R_0 = 1{,}1912604648115832$, `0` erori):**
  - `Q = 876`: **`317.236,43 T`** (`36` fire libere la $h=0$, `25` la $h\ge 1$) — **nu încape niciun polinom dens de `420` biți**.
  - `Q = 1.271` (`851 + 420`, un singur polinom dens auxiliar): **`150.695,46 T`**.
  - `Q = 1.691` (`851 + 2×420`, minimul pentru un pas Cartier/GCD cu $Q$ și $W$): **`85.134,20 T`**.
  - `Q = 2.111` (`851 + 3×420`, incluzând $(u,v)$ pentru $\mathcal{C}_1^{-1}$): **`54.627,94 T`**.
- **Consecință cantitativă explicită (dus + întors):** chiar doar calculul măștii Cartier–Horner (`177.870 T` sens unic, $\ge 355.740$ T dus–întors **înainte** de uncomputarea intermediarilor $W_j$, GCD-ul reversibil, rutarea de grade variabile, extragerea lui $N$, împachetare + fază `20.937 T` și $H, H^{-1}$) depășește deja plafonul la `Q = 1.691` (`85.134 T`) și chiar plafonul la `Q = 876` (`317.236 T`) dacă se execută pe toate cele `12` niveluri.
- **Unde ar putea fi totuși utilă identitatea:** (i) pe o tăietură parțială mică (ex. primele $h \le 2$–`4` niveluri combinate cu un extractor local, sau ultimele niveluri $h \ge 8$ unde gradul și pașii Cartier sunt $5, 3, 1, 0$, total `9r` `mul12`), ori (ii) dacă există o scindare cu memorie sub-polinomială care evaluează doar câteva coordonate/evaluări punctuale fără a materializa $Q$ dens.
- **Necunoscute explicite (`null` în `handoff.json`):** `T_forward`, `T_inverse`, `peak_Q` ale unui circuit complet; costul și lățimea unui GCD reversibil cu grad cuantic variabil; costul sintezei $\mathcal{C}_1^{-1}$ cu $m$ cuantic (extragerea lui $X^m$); costul rutării în codul prefix de `851` biți; $H$ și $H^{-1}$ sub buget.

### 4.4 Primul pas lipsă

Construcția unui **pas elementar reversibil și verificat pe porți (cu plăți HMR)** care, pornind de la un nod $(D, N)$ de grad variabil $r$ fără ramificare clasică, realizează scindarea $(D) \mapsto (D_L, D_R)$ din $Q = D_L D_R'$ (incluzând uncomputarea intermediarilor Cartier și a lui $Q \oplus D_L D_R'$), sau o demonstrație de rang/lățime că nicio schemă care materializă un polinom dens de grad `35` la $h=0$ nu poate bate `290 B` (întrucât `Q >= 1.271` coboară bugetul total sub `150.695 T`, iar `Q >= 1.691` sub `85.134 T`).

---

## 5. Surse matematice primare consultate

| Sursă primară | URL primar (DOI / arXiv / Numdam) | Rezultat exact utilizat | Ce am verificat în text și în `check.py` |
|---|---|---|---|
| Ø. Ore (1933), *On a special class of polynomials*, Trans. AMS 35(3):559–584 | https://doi.org/10.1090/S0002-9947-1933-1501703-0 | Polinoame liniarizate ($p$-polinoame), caracterizarea prin subspații de rădăcini, determinanți Moore. | Invertibilitatea matricilor Moore pozitive și inversate pe $V_d$ (`0x1053`), exhaustiv `4.096 × 12`. |
| P. Cartier (1957), *Une nouvelle opération sur les formes différentielles*, C. R. Acad. Sci. Paris 244:426–428; P. Cartier (1958), *Questions de rationalité des diviseurs en géométrie algébrique*, Bull. SMF 86:177–251 | https://doi.org/10.24033/bsmf.1503 (https://www.numdam.org/articles/10.24033/bsmf.1503/) | Operatorul Cartier în char $p$ pe $K(X)\,dX$: $(f_0^2+Xf_1^2)\,dX \mapsto f_1\,dX$; puncte fixe = derivate logaritmice. | Formula polinomială $\mathcal{C}_1(M)=M_0D_1+M_1D_0$, invarianța $X^m \mid \mathcal{C}_1(M)$ ($m$ par/impar), $\mathcal{C}_1^{12}=\mathrm{id}$, inversa Sylvester–Bézout (`131.466` noduri). |
| E. R. Berlekamp (1970), *Factoring polynomials over large finite fields*, Math. Comp. 24(111):713–735 | https://doi.org/10.1090/S0025-5718-1970-0276200-X | Scindarea cu polinomul de urmă $\operatorname{Tr}(\alpha X)\bmod D$ în char `2`. | Echivalența cu $T_{d,c}(X)$ pe $c+V_d$ și martorul W1 ($\gcd(D,T)$ eșuează la $m\ge 2$). |
| R. C. Mullin, I. M. Onyszchuk, S. A. Vanstone, R. M. Wilson (1988), *Optimal normal bases in $\mathrm{GF}(p^n)$*, Discrete Appl. Math. 22(2):149–161 | https://doi.org/10.1016/0166-218X(88)90090-X | Criteriul ONB tip I ($n+1$ prim, $2$ rădăcină primitivă mod $n+1$), complexitatea $C_N=2n-1$. | Construcția ONB tip I pentru $n=12$ ($\zeta_{13}=\mathtt{0xa85}$, dual $\delta=\mathtt{0xa07}$, $C_N=23$) și martorul W7 (netransferabilitatea Frobenius pe $T_j\bmod D$). |
| D. G. Cantor (1989), *On arithmetical algorithms over finite fields*, J. Combin. Theory Ser. A 50(2):285–300 | https://doi.org/10.1016/0097-3165(89)90020-4 | Lanțul de polinoame de subspațiu $s_{k+1}=s_k^2+\eta_k s_k$ și transformări aditive. | Turnul de pliere $F_{k+1}=A_k^2+\eta_k A_k B_k + Z B_k^2$ (`204` turnuri, `75` ridicări inverse) și martorul W6. |
| J. von zur Gathen, V. Shoup (1992), *Computing Frobenius maps and factoring polynomials*, Comput. Complexity 2(3):187–224 | https://doi.org/10.1007/BF01272074 | Iterarea Frobenius, evaluarea urmei și compoziția modulară. | Atingerea pragului de dublare a gradului (`6` pătrări la $h=0$) vs compoziția modulară Brent–Kung ($\ge 11$ produse modulare + `1.260 mul12` la $r=35$). |
| H. Niederreiter (1993), *Factorization of polynomials and some linear-algebra problems over finite fields*, Linear Algebra Appl. 192:301–328; H. Niederreiter (1994), *Factoring polynomials over finite fields using differential equations and normal bases*, Math. Comp. 62(206):819–830; R. Göttfert (1994), *An acceleration of the Niederreiter factorization algorithm in characteristic 2*, Math. Comp. 62(206):831–839 | https://doi.org/10.1016/0024-3795(93)90247-L ; https://doi.org/10.1090/S0025-5718-1994-1216262-2 ; https://doi.org/10.1090/S0025-5718-1994-1218344-8 | Ecuația diferențială $(Q/D)'=(Q/D)^2 \iff Q'D+QD'=Q^2$ în char `2` și extracția factorilor din soluțiile ei. | Construcția deterministă a soluției exacte $Q=D_L D_R'$ fără sistem liniar (`31.153` noduri) și martorul W5 (Bézout pe $(D_R,D_R')$ vs $(D_L,D_R)$). |
| S. Gao, T. Mateer (2010), *Additive Fast Fourier Transforms over Finite Fields*, IEEE Trans. Inform. Theory 56(12):6265–6272 | https://doi.org/10.1109/TIT.2010.2078655 | Dezvoltarea Taylor în $Z = Y^2+\eta_k Y$ și FFT aditiv pe subspații. | Bijectivitatea Clifford $F_k \leftrightarrow (A_k, B_k)$ și corectitudinea turnului `F_0..F_11`. |
| S.-J. Lin, W.-H. Chung, Y. S. Han (2014), *Novel Polynomial Basis and Its Application to Reed-Solomon Erasure Codes*, FOCS 2014 | https://arxiv.org/abs/1404.3458 | Baza polinomială normalizată $\bar{s}_k(X)=s_k(X)/\eta_k$ pe steag de subspații $V_k$. | Identitatea $T_{d,c}(X)=\bar{s}_{d-1}(X)+\bar{s}_{d-1}(c)$ păstrând ordinea `GROUP16`. |
| A. Bostan, X. Caruso, J. Roques (2024), *Algebraic solutions of linear differential equations: an arithmetic approach*, Bull. AMS 61(4):609–658 | https://doi.org/10.1090/bull/1835 (https://arxiv.org/abs/2304.05061) | Ecuații diferențiale de ordin 1 în char $p$ și caracterizarea derivatelor logaritmice prin operatorul Cartier. | Legătura directă între punctele fixe $\mathcal{C}_1(Q)=Q$ și scindarea $Q=D_L D_R'$ cu umplere $X^m$. |

## 6. Reproducere

Din `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_06\gemini_trace`, în PowerShell 7.5+ cu mediul din [BRIEF.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/BRIEF.md):

    python -I -B ..\guard.py check.py

Fișiere livrate exclusiv în directorul alocat: [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/REPORT.md), [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/handoff.json), [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_trace/receipt.json).
