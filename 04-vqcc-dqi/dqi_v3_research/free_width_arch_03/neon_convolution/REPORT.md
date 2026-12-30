<!-- SPDX-License-Identifier: Apache-2.0 -->
# Interpolare comună, evaluare matricială polinomială, multipunct transpus cu algebre locale scurte și convoluții fuzionate (`neon_convolution`)

*Cercetare originală Apache-2.0 pentru reperul fix structurat Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F} = \mathrm{GF}(4096)$ (caracteristică $2$, cel mult $35$ erori distincte nenule). Reutilizează exclusiv în regim de citire utilitarele din [joint.py](../joint.py) și din rundele anterioare (`free_width_arch_02`, `free_width_arch_01`, `s3_chien_s2_council_01`, păstrând atribuirile upstream Syed Asad Ali / Matt Liston / Arena). Fără acces la fișiere `.kmb`/`.kmx`, fără verificator oficial, fără build.*

---

## 1. Rezumat executiv și verdict

- **CERTIFIED (ancoră nemodificată).** Singura referință certificată rămâne `#76`: **$306,231705418\text{ B}$**, $889$ qubiți, $325.266,92369466147\text{ T}$ taxate pe probă. În întregul raport, $Q(z)$ desemnează polinomul cofactor anterior, iar lățimea fizică a circuitului este notată explicit în qubiți ($Q_{\text{biți}}$).
- **Obiectiv și prăpastie de buget.** Pentru un înlocuitor al traseului normal de $17$ grade ($18 \to 35$, acordând gratuit conversia finală $Q \to N$) la $Q_{\text{biți}} = 889$, bugetul `j.budget3(889, goal)` cere $< 90.860,054259\text{ T}$ (ambele sensuri) pentru $300\text{ B}$ ($\le 1.081$ produse/sens) și $< 80.238,458979\text{ T}$ pentru $290\text{ B}$ ($\le 955$ produse/sens). Referința complet-normală din runda 02 (`frontier.py`, modelul `S0`) folosește **$1.217$ produse/sens** ($867$ rând + $51$ scalări de margine + $299$ triunghiulare, $102.228\text{ T}$, $310,702673\text{ B}$), cerând o economie netă de $\ge 136$ (pentru $300\text{ B}$) sau $\ge 262$ (pentru $290\text{ B}$) produse/sens înaintea costurilor omise.
- **Două constatări complementare (martori constructivi VERIFIED + obstrucție netă PROJECTED):**
  1. **Ce produse dispar autentic (martori constructivi VERIFIED pe toate cele $103.078$ cazuri):**
     - **Colapsul pe blocuri al actualizării rândurilor** ($(A, B) = M_t(D, Q)$ o dată pe bloc în loc de $t$ actualizări pas-cu-pas) și **partajarea comună Strassen $2 \times 2$** pe perechea $(A, B)$: $7(\lceil m/2\rceil + t - 1) - 1 < 4(m+t)-5$ pentru toți $m > 6t - 5$, economisind constructiv $+12$ produse la $(30, 2)$ (verificat pe $4$ cazuri `designed` + $3$ `local`, $0$ erori) și $+13$ la $(32, 2)$;
     - **Fuziunea Tellegen (multipunct transpus) a înfășurării joase** ($W = \lfloor A E/z^{2t}\rfloor \bmod z^L$ în exact $L + \min(m+t, 2r-1) - 1$ înmulțiri): la ancora $m=18, t=5$, exact **$46$ produse** (verificat pe toate cele $102.276 + 168 = 102.444$ cazuri, $0$ erori) față de $45 + 23 = 68$ separat (sau $47$ prin CRT peste algebra locală $\mathbb{F}[z]/(z^{10})$, verificat pe $8.112 + 168 = 8.280$ cazuri). Pe traseul complet `18 -> 35` cu prefix plat (`S2a` vs `S2b`), fuziunea Tellegen economisește exact **$38$ produse/sens** ($979 \to 941$ produse, $-3.192\text{ T}$, $-3,005\text{ B}$);
     - **Factorizarea unimodulară în loc Bruhat–Toeplitz în 4 pași** pentru cele $2m$ cuvinte înalte $(\tilde{D}, \tilde{Q}) \leftrightarrow (\tilde{A}_{\text{hi}}, \tilde{B}_{\text{hi}})$, care elimină identic polinomul $\tilde{p}$ și folosește involuția exactă $(v, u) \leftrightarrow (v, q)$ pe $2t$ cuvinte (zero cuvinte suplimentare pentru $(q, p)$). Verificată atât la nivel de cuvinte (inclusiv toate cele $21 + 1 = 22$ cazuri de excepție $v_5 = 0$ și sistemul Sylvester $2t \times 2t$ pentru cuvintele joase), cât și ca **prototip reversibil la nivel exact de porți** (`Bruhat_HighRows_m18_t5`) reluat în **ambele sensuri** pe toate cele $102.400 + 14 + 664 = 103.078$ cazuri: vârf exact **$883\text{ Q} \le 889$** ($840$ date vii + $1$ bit de ramură $c$ + $42$ ancile), **$9.780\text{ T}$ pe sens** ($19.560\text{ T}$ ambele sensuri), **$482.405.040$ benzi HMR verificate, $0$ erori de valoare, $0$ erori de fază, $0$ reziduuri murdare**;
     - **În modelul idealizat out-of-place (fără suprascriere și fără barieră de lățime)**, aceste mecanisme coboară întregul traseu normal `18 -> 35` (zero $F_r$, cu înfășurare joasă completă) de la $1.217$ produse/sens ($310,703\text{ B}$) la **$941$ produse/sens** ($79.044\text{ T}$, **$288,875\text{ B}$**, `S2b`, prefix plat) și **$913$ produse/sens** ($76.692\text{ T}$, **$286,661\text{ B}$**, `S11`, prefix recursiv) la $Q_{\text{biți}} = 889$.
  2. **De ce aceste economii NU supraviețuiesc suprascrierii și lățimii (rezultat negativ net delimitat):**
     - **Zero partajare biliniară/multiliniară între $(A, B)$ și reziduul $W_{\text{tail}} = A_{\ge 1} T \bmod z^L$** (Teorema 2.1, Jacobian de rang plin $m+t$ pentru toți $t=1\dots 17$);
     - **Penalizarea de suprascriere în loc** (`tri_band` și `tri_fused_carry` în loc de `J` și `mp_rank`) crește costul blocurilor cu un factor $\approx 2{,}3\times$–$3{,}3\times$. Chiar dacă întregul solver de prefix $M_{17}$ ar fi gratuit out-of-place și s-ar taxa suprascrierea doar la actualizarea rândurilor (`R4`/`R5`), totalul sare deja la **$1.128$ produse/sens** ($94.752\text{ T}$, **$303,664\text{ B} > 300\text{ B}$**);
     - **Obstrucția de rang afin binar $\mathbb{F}_2$** (`rank(D, A, H, T) = 840 + 12t > 889` de la $t \ge 5$, chiar fără $Q$ și $B$) și **ne-injectivitatea hărții de $70$ cuvinte $(D, A, u, T)$** (verificată constructiv pe **`26` rânduri reale** din `S.npy`, prima coliziune la `global_row = 358` cu $\deg\gcd(D, u) = 1$, două stări distincte $(Q_1, v_1) \neq (Q_2, v_2)$ cu exact același pachet $(D, A, u, T)$);
     - Pe întreaga scară de ablație verificată exhaustiv peste toate cele $2^{16} = 65.536$ partiții și peste toate cele $262$ lățimi $Q_{\text{biți}} \in [889, 1150]$ (inclusiv o limită inferioară optimistă cu blocare HMR pe toate cele $w_{\text{clean}} = \lfloor(Q_{\text{biți}}-840)/12\rfloor$ cuvinte curate), **cel mai bun scor în loc rămâne $322,012\text{ B}$** ($1.360$ produse/sens, $114.240\text{ T}$ la $Q_{\text{biți}} = 889$), iar în modelul complet fără blocare HMR (`R6`) este **$325,412\text{ B}$** ($1.403$ produse/sens) — toate strict peste $300\text{ B}$ și peste `#76` ($306,232\text{ B}$) chiar înaintea costurilor lipsă (blocul jos $2t$, involuția $(v,u)\leftrightarrow(v,q)$, excepția $v_t = 0$, rutarea coerentă și conversia $Q \to N$).
- **Verdict final:** **`build: false`**, **`net_saving: null`**. `#76` ($306,231705418\text{ B}$) rămâne singura referință certificată.

---

## 2. Demonstrații algebrice: ce produse dispar și ce produse NU pot dispărea

Fie $\mathbb{F} = \mathrm{GF}(4096)$ ($\operatorname{char}\mathbb{F} = 2$). La tăietura normală $m$ ($D(0) = 1$, $\deg D \le m$, $\deg Q < m$, $E = H + z^{2t} T$ de lungime $2r = 70 - 2m$), avansarea cu $t \ge 1$ grade este guvernată de matricea polinomială de tranziție $2 \times 2$
$$M_t(z) = \begin{pmatrix} v(z) & z^2 u(z) \\ q(z) & z^2 p(z) \end{pmatrix}, \qquad \det M_t(z) = z^2\bigl(v(z) p(z) + u(z) q(z)\bigr) = z^{2t},$$
cu $v(0) = 1$, $\deg v \le t$, $\deg u \le t - 1$, $\deg q \le t - 1$, $\deg p \le t - 2$ ($p = 0$ la $t = 1$), și de sistemul cuplat:
$$\begin{aligned}
A(z) &= v(z) D(z) + z^2 u(z) Q(z) && (\deg A \le m + t,\; A(0) = 1,\; A_1 = D_1 + v_1), \\
B(z) &= q(z) D(z) + z^2 p(z) Q(z) && (\deg B \le m + t - 1,\; B_0 = q_0), \\
D(z) V(z) &\equiv W(z) := \Bigl\lfloor \frac{A(z) E(z)}{z^{2t}} \Bigr\rfloor \equiv A(z) T(z) + \Bigl\lfloor \frac{A(z) H(z)}{z^{2t}} \Bigr\rfloor \pmod{z^L}, && A(z) H(z) \equiv u(z) \pmod{z^{2t}}.
\end{aligned}$$

**Principiul de ne-retaxare a muncii liniare.** Peste $\mathbb{F}_{4096}$ există $4.096 \gg 70$ puncte distincte, iar orice aplicație $\mathbb{F}_{4096}$-liniară (evaluare multipunct, interpolare Lagrange/Vandermonde, transpunere Tellegen, combinații Strassen, derivare formală, CRT) costă **$0\text{ T}$**. Reutilizarea valorilor $A(\alpha_j)$ între calculul lui $A$ și produsul $A \cdot E$ nu elimină nicio înmulțire de câmp, deoarece re-evaluarea liniară a lui $A$ este deja gratuită. O reducere autentică de produse apare exclusiv din: (i) colapsul algebric pe blocuri, (ii) partajare tensorială autentică $R(T_1 \oplus T_2) < R(T_1) + R(T_2)$, sau (iii) fuziunea convoluției cu înfășurarea joasă.

### Teorema 1 (Rangul biliniar exact pe rând individual vs. martor constructiv Strassen pe perechea comună $(A, B)$)
Scriind $D(z) = 1 + z \hat{D}(z)$ ($\deg \hat{D} < m$) și $v(z) = 1 + z \hat{v}(z)$ ($\deg \hat{v} < t$), avem:
$$\frac{A(z) + 1 + (D_1 + v_1)z}{z^2} = \hat{D}(z) \hat{v}(z) + Q(z) u(z), \qquad \frac{B(z) + q(z)}{z} = \hat{D}(z) q(z) + z Q(z) p(z).$$

1. **Rang biliniar exact pe rând individual (demonstrație Sylvester).** Fie $R$ rangul biliniar peste $\overline{\mathbb{F}}$ al aplicației $\Phi_A : ((\hat{v}, u), (\hat{D}, Q)) \mapsto \hat{D}\hat{v} + Q u$. Scriem feliile de ieșire $M_c = U \Lambda_c V^T$ ($0 \le c \le m+t-2$), cu $U \in \mathbb{F}^{2t \times R}$ de rang $2t$, $V \in \mathbb{F}^{2m \times R}$ de rang $2m$ și polinoame nenule $w_r(\lambda) = \sum_c \Lambda_{c, r}\lambda^c \not\equiv 0$ (prin minimalitatea lui $R$). Pentru $\lambda \in \overline{\mathbb{F}}$ cu $\prod_r w_r(\lambda) \neq 0$, $D(\lambda) = \operatorname{diag}(w_1(\lambda), \dots, w_R(\lambda))$ este inversabilă, deci $\operatorname{rank}(U D(\lambda)) = 2t$. Întrucât $M(\lambda) = \sum_c \lambda^c M_c = I_2 \otimes (\mathbf{v}_t(\lambda)\mathbf{v}_m(\lambda)^T)$ are rang exact $2$, inegalitatea lui Sylvester dă:
   $$2 = \operatorname{rank}\bigl((U D(\lambda)) V^T\bigr) \ge 2t + 2m - R \implies \mathbf{R(\Phi_A) = 2(m + t - 1)}.$$
   Analog pentru $B$ ($2t - 1$ variabile stângi $(q, p)$, $2m$ drepte $(\hat{D}, Q)$, cu $z p|_{z=0} = 0$):
   $$2 = \operatorname{rank}(M_B(\lambda)) \ge (2t - 1) + 2m - R(\Phi_B) \implies \mathbf{R(\Phi_B) = 2(m + t) - 3} \quad (t \ge 2).$$
   Suma rangurilor separate este $4(m + t) - 5$. (La $t = 1$, $p = 0$ și $B = D/\rho$ este reetichetat gratuit în harta scalată, lăsând $2m - 1$ produse.)

2. **Martor constructiv de partajare comună autentică pe $(A, B)$ (evaluare matricială Strassen $2 \times 2$).** Împărțind $(\hat{D}, Q)$ în două jumătăți de lungime $s = \lceil m/2 \rceil$, $\hat{D} = \hat{D}_0 + z^s \hat{D}_1$ și $Q = Q_0 + z^s Q_1$:
   $$\begin{pmatrix} P_{00}(z) & P_{01}(z) \\ P_{10}(z) & P_{11}(z) \end{pmatrix} = \begin{pmatrix} \hat{v}(z) & u(z) \\ q(z) & z p(z) \end{pmatrix} \begin{pmatrix} \hat{D}_0(z) & \hat{D}_1(z) \\ Q_0(z) & Q_1(z) \end{pmatrix}.$$
   Evaluând în $s + t - 1$ puncte din $\mathbb{F}_{4096}$ (punctul $z = 0$ are $z p(0) = 0 \implies 6$ înmulțiri; celelalte $s + t - 2$ puncte folosesc formula Strassen $2 \times 2$ în caracteristica $2$ cu $7$ înmulțiri), obținem **ambele rânduri $(A, B)$ simultan** în exact
   $$R_{\text{Strassen}}(m, t) = 7\bigl(\lceil m/2 \rceil + t - 1\bigr) - 1$$
   înmulțiri, bătând strict suma separată $4(m+t) - 5$ ori de câte ori $m > 6t - 5$. Prin teorema Hopcroft–Kerr ($R(\langle 2, 2, k\rangle) = \lceil 7k/2\rceil$), coeficientul asimptotic $3{,}5 m$ nu poate fi îmbunătățit prin scindarea lui $(D, Q)$ în $k > 2$ blocuri. $\square$

| Bloc $(m, t)$ | Pas-cu-pas (`step`) | Bruhat IP (`bruhat_IP`) | Separat OOP (`4(m+t)-5`) | Strassen $2 \times 2$ OOP | Economie Strassen vs Sep. | Economie Bruhat IP vs Step |
|---:|---:|---:|---:|---:|---:|---:|
| $(18, 2)$ | $72$ | $122$ | $75$ | **$69$** | $+6$ | $-50$ |
| $(18, 3)$ | $111$ | $138$ | $79$ | **$76$** | $+3$ | $-27$ |
| $(18, 4)$ | $152$ | $154$ | $83$ | $83$ | $0$ | $-2$ |
| **$(18, 5)$ (ancoră)** | $195$ | **$162$** | **$87$** | $90$ | $-3$ | **$+33$** |
| **$(23, 4)$ (ancoră 2)** | $192$ | $199$ | **$103$** | $104$ | $-1$ | $-7$ |
| $(23, 5)$ | $245$ | **$209$** | **$107$** | $111$ | $-4$ | $+36$ |
| $(27, 3)$ | $165$ | $211$ | $115$ | **$111$** | $+4$ | $-46$ |
| $(27, 4)$ | $224$ | $235$ | $119$ | **$118$** | $+1$ | $-11$ |
| $(27, 8)$ | $480$ | **$281$** | **$135$** | $146$ | $-11$ | **$+199$** |
| $(30, 2)$ | $120$ | $206$ | $123$ | **$111$** | **$+12$** | $-86$ |
| $(30, 3)$ | $183$ | $234$ | $127$ | **$118$** | $+9$ | $-51$ |
| $(30, 5)$ | $315$ | **$276$** | $135$ | **$132$** | $+3$ | $+39$ |
| $(32, 2)$ | $128$ | $220$ | $131$ | **$118$** | **$+13$** | $-92$ |

### Teorema 2 (Separarea între rânduri $(A, B)$ și reziduu $W_{\text{tail}}$, algebre locale scurte și fuziunea Tellegen)
1. **Zero partajare între $(A, B)$ și $W_{\text{tail}} = A_{\ge 1} T \bmod z^L$.** Jacobianul aplicației $(D, Q, v, u) \mapsto (A_1, \dots, A_{m+t})$ are rang plin exact $m + t$ pentru toți $t = 1 \dots 17$ la $m = 18$ (verificat explicit peste $\mathbb{F}_{4096}$, de la $19$ la $35$), certificând independența algebrică a lui $A_1, \dots, A_{m+t}$. Deoarece $(A, B)$ au grad $0$ în $T$, iar $W_{\text{tail}}$ are grad $1$ în $T$ cu rang activ Winograd–Fiduccia–Zalcstein $J(L, m+t)$ chiar și când orice funcție rațională de $(A, B, D, Q, v, u, q, p)$ este gratuită, evaluarea comună în puncte $\alpha_j$ nu elimină niciun produs între $(A, B)$ și $W_{\text{tail}}$.
2. **Algebre locale scurte $\mathbb{F}[z]/(z-\alpha)^e$.** Prin teorema lui Winograd, un factor cu multiplicitate $e \ge 2$ crește rangul multiplicării de la $e$ (puncte distincte, disponibile din plin în $\mathbb{F}_{4096}$) la $2e - 1$. Multiplicitățile la $z = 0$ ajută **exclusiv** prin coeficienți cunoscuți: $-4$ pe $A$ ($\bmod z^2$), $-3$ pe $B$ ($B_0 = q_0, z Q p|_{0}=0$), și $-2t$ pe $A E$ prin $A E \equiv u \pmod{z^{2t}}$, permițând CRT peste $\mathbb{F}[z]/(z^{2t}) \times \prod_{i=1}^{L+m+t} \mathbb{F}[z]/(z - \alpha_i)$ în exact $L + m + t$ înmulțiri ($47$ la $m=18, t=5$; verificat pe $8.280$ rânduri, $0$ erori).
3. **Fuziunea Tellegen a înfășurării joase (produs de mijloc transpus).** Transpunând multiplicarea polinomială de lungimi $(d, L)$ (cu $d = \min(m+t, 2r-1)$ și $A_0 = 1$ gratuit), extragem $W_k = E_{2t+k} + \sum_{j=1}^d A_j E_{2t+k-j}$ ($k = 0 \dots L-1$) — incluzând **integral** înfășurarea joasă $\lfloor A H/z^{2t} \rfloor$ — în exact
   $$R_{\text{MP}}(L, m+t, 2r) = L + \min(m + t,\; 2r - 1) - 1$$
   înmulțiri: la ancora $18 \to 23$ ($t=5, L=24, 2r=34$), exact **$46$ produse** (față de $45 + 23 = 68$ separat, economie de $22$ produse, doar $+1$ peste `J(24, 23) = 45`); la ancora $23 \to 27$ ($t=4, L=16, 2r=24$), exact **$38$ produse** (față de $29 + 23 = 52$ separat, economie de $14$ produse, dezvăluind exact $+9$ produse reale ale lui $A_{16..23}$ pe $H$ care lipseau din `frontier.py`). $\square$

### Teorema 3 (Factorizarea unimodulară Bruhat–Toeplitz în loc și cele trei obstrucții de suprascriere)
1. **Factorizarea unimodulară Bruhat–Toeplitz în 4 pași (zero cuvinte pentru $(q, p)$).** Inversând în $X = 1/z$, $\det \tilde{M}(X) = \tilde{v}\tilde{p} + \tilde{u}\tilde{q} = 1$, iar cele $2m$ cuvinte înalte satisfac omogen (fără termen de frontieră de la $D_0 = 1$):
   $$\begin{pmatrix} \tilde{A}_{\text{hi}}(X) \\ \tilde{B}_{\text{hi}}(X) \end{pmatrix} \equiv \begin{pmatrix} \tilde{v}(X) & \tilde{u}(X) \\ \tilde{q}(X) & \tilde{p}(X) \end{pmatrix} \begin{pmatrix} \tilde{D}(X) \\ \tilde{Q}(X) \end{pmatrix} \pmod{X^m}.$$
   La $v_t \neq 0$ ($\hat{v} = \tilde{v}/v_t$, $\hat{v}(0) = 1$), $\tilde{p}$ dispare identic în secvența reversibilă în loc pe $(R_1, R_2) = (\tilde{D}, \tilde{Q})$:
   $$R_1 \xleftarrow{\times \hat{v}} \hat{v}\tilde{D} \xleftarrow{\times v_t} \tilde{v}\tilde{D} \xleftarrow{+\tilde{u} R_2} \tilde{A}_{\text{hi}}, \qquad R_2 \xleftarrow{+\tilde{q} R_1} \tilde{v}\tilde{B}_{\text{hi}} \xleftarrow{\div \hat{v}} v_t\tilde{B}_{\text{hi}} \xleftarrow{\div v_t} \tilde{B}_{\text{hi}}.$$
   Între pașii $2$ și $3$, transformarea $(v, u) \leftrightarrow (v, q)$ ($u q \equiv z^{2t-2} \pmod{v}$) este o involuție exactă pe cele $2t$ cuvinte, deci $(q, p)$ nu necesită registru suplimentar. La $v_t = 0$ ($21$ cazuri în `local` + $1$ caz în `designed`), $\det \tilde{M}(0) = 1 \implies u_{t-1} q_{t-1} = 1$, iar permutarea coloanelor $(R_1, R_2)$ restabilește aceeași factorizare cu pivot $\tilde{u}$ (verificată exact în ambele sensuri pe cuvinte pe toate cele $22$ excepții, $0$ erori). Cele $2t$ cuvinte joase $(A[1..t], B[0..t-1])$ satisfac sistemul liniar $2t \times 2t$ $v B + q A \equiv 0 \pmod{z^{2t}}$, necondiționat inversabil deoarece $\operatorname{Res}(v, q) \neq 0$ (verificat pe $8.280$ rânduri, $0$ erori).

2. **Cele trei obstrucții de suprascriere și lățime (VERIFIED):**
   - **Penalizarea în loc (`tri_band` și `tri_fused_carry`):** fără $O(m)$ cuvinte curate, înmulțirile unitriunghiulare în loc costă $\approx 2{,}3\times$–$3{,}3\times$ față de rangurile out-of-place `J` / `mp_rank` (de ex., `tri_band(18, 5) = 50` față de `J(18, 5) = 21`).
   - **Rang afin binar $\mathbb{F}_2$ (măsurat exact pe $2.048$ stări reale $m=18$):**

| Avans $t$ | `(D,Q,E)` | `(D,Q,v,u,T)` | `(D,A,u,T)` | **`(D,A,H,T)`** (fără $Q,B$) | **`(D,Q,v,u,q,T)`** | **`(D,Q,v,u,q,p,T)`** | **`(D,A,B,H,T)`** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $1$ | $840$ | $840$ | $840$ | $852$ | $852$ | $852$ | $1.080$ |
| $2$ | $840$ | $840$ | $840$ | $864$ | $864$ | $876$ | $1.104$ |
| $3$ | $840$ | $840$ | $840$ | $876$ | $876$ | **$900$** ($>889$) | $1.128$ |
| $4$ | $840$ | $840$ | $840$ | $888$ | $888$ | **$924$** ($>889$) | $1.152$ |
| **$5$** | $840$ | $840$ | $840$ | **$900$** ($>889$) | **$900$** ($>889$) | **$948$** ($>889$) | $1.176$ |
| $6$ | $840$ | $840$ | $840$ | **$912$** | **$912$** | **$972$** | $1.200$ |
| $8$ | $840$ | $840$ | $840$ | **$936$** | **$936$** | **$1.020$** | $1.248$ |

   - **Cauzalitate și ne-injectivitatea hărții de $70$ cuvinte $(D, A, u, T)$:** în $V = A(T/D) + K/D$, termenul cuplat $K/D$ necesită acces simultan la $A$ și $D$. Deși pachetul $(D, A, u, T)$ are exact $70$ cuvinte ($840$ biți), harta **nu este injectivă** pentru niciun $t \ge 2$: ori de câte ori $g = \gcd(D, u)$ are grad $\ge 1$, perturbația $\Delta_v = u/g$ ($\deg \le t-2$), $\Delta_Q = D/g$ ($\deg < m$) produce două stări distincte $(Q_1, v_1) \neq (Q_2, v_2)$ cu exact același pachet $(D, A, u, T)$. Scanarea exhaustivă peste `S.npy` ($102.257$ rânduri ordinare $m=18, t=5, E_0 \neq 0$) a găsit **`26` coliziuni reale cu $\gcd(D, u) \neq 1$** ($0$ în cele $155$ rânduri ordinare din `designed`). Primul martor concret (`global_row = 358`) are $g(z) = 2002 + 295 z$ ($\deg g = 1$), $v_1 \neq v_2$ și $Q_1 \neq Q_2$ dar identic $A = D v_1 + z^2 Q_1 u = D v_2 + z^2 Q_2 u$ (salvat integral în [receipt.json](./receipt.json)). $\square$

---

## 3. Verificări pe cuvinte și prototip reversibil la nivel exact de porți (`Bruhat_HighRows_m18_t5`) — VERIFIED

### 3.1 Martori constructivi la nivel de cuvinte ($102.400 + 14 + 664 = 103.078$ cazuri)
- **Amprente SHA-256 ale seturilor de intrare și ale referinței canonice `sweep`:**
  - `source_sha256` (`102.400 + 14`): `70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`
  - `extras_sha256` (`664`): `13409f024f904e9706d013a06ff61ba09195abed67b2288ba3b7c7fc83b6672b`
  - `canonical_sweep_ref.frame_sha`: `dcb2b5fad77ec69803894c5bcca27f83be273d53ed5655215f064db58b671ee7`
  - `canonical_sweep_ref.final_DQ_sha`: `4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174`
  - `canonical_sweep_ref.padded_ND_sha`: `817bec172c630f385c0192d63c34753dfb8e1d8702eba9dfbc7135d1aff4dbd1`
- **Rezultate (`0` erori peste tot):**
  - `local` ($102.414$ cazuri): $102.276$ ancore $m=18, t=5$ ($21$ cu $v_5 = 0$), toate verificate pentru Strassen $(A, B)$, Fused MP ($46$ produse), Bruhat 4-pași înainte+înapoi (inclusiv toate cele $21$ excepții $v_5 = 0$); $8.112$ verificate suplimentar pentru CRT local ($47$ produse) și Sylvester $2t \times 2t$; $3$ cazuri $(30, 2)$ cu economie constructivă exactă $+12$ produse (`111` vs `123`).
  - `designed` ($664$ cazuri): $168$ ancore $m=18, t=5$ ($1$ cu $v_5 = 0$), toate verificate pentru Strassen, Fused MP ($46$), CRT local ($47$), Bruhat înainte+înapoi (inclusiv excepția $v_5 = 0$), Sylvester $2t \times 2t$; $4$ cazuri $(30, 2)$ cu economie constructivă exactă $+12$ produse.

### 3.2 Prototip reversibil la nivel exact de porți (`Bruhat_HighRows_m18_t5`)
Prototipul implementează în `ExactGateSim` transformarea unimodulară în loc în 4 pași a celor $36$ de cuvinte înalte $(\tilde{D}[1..18], \tilde{Q}[0..17]) \leftrightarrow (\tilde{A}[6..23], \tilde{B}[5..22])$ la $m=18, t=5$, operând pe $51$ porturi active de cuvinte (`[D_rev(18), Q_rev(18), v_rev(5), u_rev(5), q_rev(5)]`) în interiorul cadrului de **$840$ qubiți de date vii + $1$ bit de ramură furnizat $c$** (`base_live_Q = 841`), reluând ambele sensuri (`forward` + injectare de fază $Z$ + `return`) pe toate cele $103.078$ cazuri. Pe toate ramurile inactive ($m \neq 18$, $E_0 = 0$, $\text{adv} < 5$ sau $v_5 = 0$), circuitul execută identitatea exactă.

| Cohortă | Rânduri | Active ($c=1$) | Inactive ($c=0$) | Motive `disabled` | Vârf $Q_{\text{biți}}$ | `forward_T` / `return_T` | `HMR_both` | Benzi HMR verificate | Erori (val / fază / scratch) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `weighted` | $102.400$ | $102.222$ | $178$ | `e0_zero`: $19$, `short_adv`: $100$, `v5_zero`: $21$, `diff_cut`: $38$ | **$883$** ($841+42$) | $9.780$ / $9.780$ | $4.680$ | $479.232.000$ | $0 / 0 / 0$ |
| `historical` | $14$ | $14$ | $0$ | — | **$883$** ($841+42$) | $9.780$ / $9.780$ | $4.680$ | $65.520$ | $0 / 0 / 0$ |
| `designed` | $664$ | $154$ | $510$ | `diff_cut`: $379$, `e0_zero`: $39$, `short_adv`: $91$, `v5_zero`: $1$ | **$883$** ($841+42$) | $9.780$ / $9.780$ | $4.680$ | $3.107.520$ | $0 / 0 / 0$ |
| **Total** | **$103.078$** | **$102.390$** | **$688$** | $22$ cazuri $v_5=0$ protejate | **$883 \le 889$** | **$19.560\text{ T}$** ambele | **$4.680$** | **$482.405.040$** | **$0 / 0 / 0$** |

- **Contabilitatea exactă pe sub-pași a celor $9.780\text{ T}$ / sens** (identică pe `forward` și `return`, porți pe sens: `CCX = 9.780`, `CX = 713.124`, `HMR = 2.340`, `CZ_IF = 13.322`, `Z_IF = 90`, `SWAP = 528`, `X = 12`):
  - `cond_recip` ($1/v_5$ condiționat de $c$): **$156\text{ T}$**;
  - `v_scale` + `v_unscale` ($4$ cuvinte $\hat{v}_1 \dots \hat{v}_4$ la $42\text{ T}$): **$168 + 168 = 336\text{ T}$**;
  - `step1_vhat_R1` (`tri_band(18, 5) = 50` produse Karatsuba controlate $\times 54\text{ T}$): **$2.700\text{ T}$**;
  - `step1_scale_R1` ($18$ cuvinte $\times 42\text{ T}$): **$756\text{ T}$**;
  - `step2_u_R2_to_R1` (`22` produse Karatsuba $\times 54\text{ T}$): **$1.188\text{ T}$**;
  - `step3_q_R1_to_R2` (`22` produse Karatsuba $\times 54\text{ T}$): **$1.188\text{ T}$**;
  - `step4_div_vhat_R2` (`50` produse Karatsuba $\times 54\text{ T}$): **$2.700\text{ T}$**;
  - `step5_unscale_R2` ($18$ cuvinte $\times 42\text{ T}$): **$756\text{ T}$**.
- **Comparare onestă:** Prototipul actualizează toate cele **$36$ de cuvinte înalte** ale lui $(A, B)$ la $m=18, t=5$ în $9.780\text{ T}$/sens la $883\text{ Q}$ (față de vechea punte parțială de $8$ cuvinte `bridge.py` care costa $11.850\text{ T}$/sens la $883\text{ Q}$), **dar NU include** construcția lui $(v, u)$, involuția $(v, u)\leftrightarrow(v, q)$, cele $10$ cuvinte joase (Sylvester), actualizarea reziduului $V$, ramura $v_5 = 0$ sau bitul de control $c$. Performanța rulării protejate (raportată exclusiv în stdout / acest raport, absentă din JSON): `122,40 s` CPU intern (`124,564 s` wall guard), vârf RSS **`175.276.032` octeți** ($167{,}16\text{ MiB} \ll 400\text{ MiB}$).

---

## 4. Ecran complet pe traseul de $17$ grade ($65.536$ partiții, $262$ lățimi $Q_{\text{biți}} = 889 \dots 1.150$) — PROJECTED

Toate modelele de mai jos sunt verificate exhaustiv peste **toate cele $2^{16} = 65.536$ partiții** ale traseului complet-normal `18 -> 35` ($84\text{ T}$ per produs de câmp în ambele sensuri, contabilitatea rundei 03 `j.budget3`, `j.whole3`). Praguri la $Q_{\text{biți}} = 889$: **`90.860,054 T`** ($300\text{ B}$) și **`80.238,459 T`** ($290\text{ B}$).

### 4.1 Scara completă de ablație la $Q_{\text{biți}} = 889$

| Model | Descriere | Prod./sens | $\Delta$ vs `1217` | `T_both` | Scor $Q=889$ (`B`) | Marjă $300\text{ B}$ (`T`) | Marjă $290\text{ B}$ (`T`) | Partiție optimă |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `S0` | Referință `frontier.py` ($+51$ scalări margine) | $1.217$ | $0$ | $102.228$ | $310,7027$ | $-11.367,9$ | $-21.989,5$ | `[23, 27, 30, 32, 34, 35]` |
| `S1a` | OOP, rânduri separate, prefix plat, fără înfășurare joasă | $926$ | $-291$ | $77.784$ | $287,6892$ | $+13.076,1$ | $+2.454,5$ | `[22, 27, 31, 35]` |
| `S1b` | OOP, Strassen comun, prefix plat, fără înfășurare joasă | $920$ | $-297$ | $77.280$ | $287,2147$ | $+13.580,1$ | $+2.958,5$ | `[23, 28, 32, 35]` |
| `S2a` | OOP, Strassen, prefix plat, înfășurare joasă separată (CRT) | $979$ | $-238$ | $82.236$ | $291,8806$ | $+8.624,1$ | $-1.997,5$ | `[23, 28, 32, 35]` |
| **`S2b`** | **OOP, Strassen, prefix plat, Fused Tellegen MP (zero $F_r$)** | **$941$** | **$-276$** | **$79.044$** | **$288,8754$** | **$+11.816,1$** | **$+1.194,5$** | `[23, 28, 32, 35]` |
| `S6` | Diagnostic: OOP + Strassen + $F_t$ local ($2t$) + Fused MP | $861$ | $-356$ | $72.324$ | $282,5487$ | $+18.536,1$ | $+7.914,5$ | `[27, 35]` |
| `S10a` | OOP, rânduri separate, prefix recursiv, fără înfășurare joasă | $880$ | $-337$ | $73.920$ | $284,0513$ | $+16.940,1$ | $+6.318,5$ | `[24, 30, 35]` |
| `S10b` | OOP, Strassen, prefix recursiv, fără înfășurare joasă | $877$ | $-340$ | $73.668$ | $283,8141$ | $+17.192,1$ | $+6.570,5$ | `[24, 30, 35]` |
| **`S11`** | **OOP, Strassen, prefix recursiv, Fused Tellegen MP (zero $F_r$)** | **$913$** | **$-304$** | **$76.692$** | **$286,6611$** | **$+14.168,1$** | **$+3.546,5$** | `[25, 31, 35]` |
| **`R4`** | **Hibrid: rânduri Bruhat IP + prefix & cozi OOP** | **$1.128$** | $-89$ | **$94.752$** | **$303,6642$** | **$-3.891,9$** | $-14.513,5$ | `[35]` |
| **`R5`** | **Hibrid: rânduri Bruhat IP + cozi IP + prefix OOP** | **$1.128$** | $-89$ | **$94.752$** | **$303,6642$** | **$-3.891,9$** | $-14.513,5$ | `[35]` |
| **`R6`** | **Complet în loc (hibrid Bruhat/step + Fused IP tail + prefix IP)** | **$1.403$** | $+186$ | **$117.852$** | **$325,4123$** | **$-26.991,9$** | $-37.613,5$ | `[28, 31, 33, 34, 35]` |
| `R6b` | Complet în loc pas-cu-pas ($+51$ scalări + Fused IP tail) | $1.519$ | $+302$ | $127.596$ | $334,5861$ | $-36.735,9$ | $-47.357,5$ | `[24, 29, 32, 34, 35]` |

*Notă diagnoză `R4`/`R5`:* ambele ating exact `1.128` produse pe o singură săritură `[35]` ($L = 0$, deci zero coadă lungă!), demonstrând că **doar** impunerea suprascrierii în loc pe actualizarea rândurilor distruge singură pragul de $300\text{ B}$ ($303,664\text{ B}$), chiar înainte de a taxa suprascrierea pe cozi sau pe solverul de prefix!

### 4.2 Sensibilitatea la lățime ($262$ lățimi $Q_{\text{biți}} = 889 \dots 1.150$)

1. **Limită inferioară optimistă în loc cu blocare HMR pe $w_{\text{clean}} = \lfloor(Q_{\text{biți}}-840)/12\rfloor$ cuvinte curate:**
   Chiar presupunând că fiecare cuvânt curat suplimentar deblocat de creșterea lățimii poate fi folosit cu $0\text{ T}$ overhead pentru blocuri out-of-place în interiorul tuturor înmulțirilor triunghiulare și al fuziunii înfășurării joase, **scorul crește monoton cu lățimea** (penalizarea de lățime din `j.whole3` depășește mereu câștigul de produse):

| $Q_{\text{biți}}$ | $w_{\text{clean}}$ | Prod./sens | `T_both` | Buget $300\text{ B}$ (`T`) | Scor (`B`) | Partiție optimă |
|---:|---:|---:|---:|---:|---:|---|
| **$889$ (minim)** | $4$ | $1.360$ | $114.240$ | $90.860,1$ | **$322,0117$** | `[28, 31, 33, 34, 35]` |
| $900$ | $5$ | $1.345$ | $112.980$ | $83.706,5$ | $328,2466$ | `[26, 30, 33, 34, 35]` |
| $912$ | $6$ | $1.304$ | $109.536$ | $77.258,6$ | $331,9812$ | `[28, 32, 34, 35]` |
| $924$ | $7$ | $1.287$ | $108.108$ | $71.125,3$ | $337,6140$ | `[25, 32, 34, 35]` |
| $936$ | $8$ | $1.242$ | $104.328$ | $64.786,5$ | $341,2678$ | `[26, 32, 34, 35]` |
| $960$ | $10$ | $1.208$ | $101.472$ | $54.121,7$ | $351,9843$ | `[25, 32, 34, 35]` |
| $1.008$ | $14$ | $1.110$ | $93.240$ | $32.748,8$ | $373,2184$ | `[28, 35]` |
| $1.056$ | $18$ | $1.083$ | $90.972$ | $14.592,8$ | $401,4634$ | `[26, 35]` |
| $1.104$ | $22$ | $1.067$ | $89.628$ | $-2.769,9$ | $434,1550$ | `[26, 35]` |
| $1.150$ | $25$ | $1.045$ | $87.780$ | $-18.969,0$ | $468,1769$ | `[26, 35]` |

2. **Verificarea lățimii necesare pentru modelele OOP (`S2b`, `S11`, `R4`):**
   - `S2b` ($941$ prod, $79.044\text{ T}$): rămâne sub $300\text{ B}$ doar până la $Q_{\text{biți}} \le \mathbf{908}$; la $Q_{\text{biți}} = 900$ (rangul minim al lui $(D, A, H, T)$ la $t = 5$, fără ancile) dă $295,501\text{ B}$, iar la $Q_{\text{biți}} = 936$ (cu numai $36$ qubiți de ancile de lucru peste `DAHT`) sare deja la **$314,880\text{ B}$**.
   - `S11` ($913$ prod, $76.692\text{ T}$): rămâne sub $300\text{ B}$ doar până la $Q_{\text{biți}} \le \mathbf{912}$; la $Q_{\text{biți}} = 936$ sare la **$312,425\text{ B}$** (iar un evaluat OOP real pentru $(A, B)$ și $W$ cere sute de qubiți de rang $1.176+$ pentru $(D, A, B, H, T)$, mult dincolo de $Q = 912$).
   - `R4` ($1.128$ prod, $94.752\text{ T}$): **nicio lățime** din $[889, 1.150]$ nu coboară sub $300\text{ B}$ (`last_Q_under_300B = null`).

---

## 5. Limite explicite, excepții și reproducere

- **Domeniu și excluderi explicite:** Reper fix structurat RS $[4095, 4025, 71]$ peste $\mathrm{GF}(4096)$, cel mult $35$ erori distincte nenule. Concluzia negativă se aplică explicit familiei de evaluări polinomiale pe blocuri (interpolare comună, evaluare matricială $2 \times 2$ / Strassen, multipunct transpus Tellegen, algebre locale scurte, factorizări Bruhat–Toeplitz în loc cu blocare HMR) care păstrează cadrul viu de $70$ cuvinte $(D, Q, E)$ în jurul lui $Q_{\text{biți}} \in [889, 1.150]$ fără materializarea unei serii globale $F_r$.
- **Elemente neconstruite (`missing` în [handoff.json](./handoff.json)):** implementarea reversibilă în loc a blocului jos $2t$ (Sylvester) și a involuției $(v, u) \leftrightarrow (v, q)$; transportul simultan la lățime joasă al reziduului $V$ fără pierderea lui $D$ și $H$ (`rank(D,A,H,T) = 840+12t > 889` pentru $t \ge 5$); ramura coerentă de excepție $v_t = 0$, întârzierile $E_0 = 0$, avansurile scurte și rutarea tăieturilor variabile ($m = 0 \dots 18$); solverul de prefix $M_t$ la nivel de porți și integrarea cu conversia $Q \to N$ / `S3`. Nu se revendică niciun câștig net (`net_saving: null`, `build: false`).
- **Fișiere livrate:** [REPORT.md](./REPORT.md), [check.py](./check.py), [receipt.json](./receipt.json), [handoff.json](./handoff.json).
- **Comandă de reproducere deterministă** (în PowerShell 5.1, `ProcessStartInfo` păstrează `CUDA_VISIBLE_DEVICES=""` în mediu conform aserțiunii din `..\guard.py`):
```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_03\neon_convolution'; $env:TMP=$env:TEMP=$PWD.Path; $psi = New-Object System.Diagnostics.ProcessStartInfo; $psi.FileName = 'python'; $psi.Arguments = '-I -B ..\guard.py check.py'; $psi.WorkingDirectory = $PWD.Path; $psi.UseShellExecute = $false; $psi.Environment['CUDA_VISIBLE_DEVICES'] = ''; $p = [System.Diagnostics.Process]::Start($psi); $p.WaitForExit(); exit $p.ExitCode
```
