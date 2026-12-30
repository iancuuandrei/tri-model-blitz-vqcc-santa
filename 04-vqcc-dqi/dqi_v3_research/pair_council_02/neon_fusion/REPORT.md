# DQI · Fuzionarea actualizării reversibile cu selecția perechilor (`neon_fusion`)

**Verdict.** Ipoteza că actualizarea reziduală din arhitectura cu extrageri de perechi necesită ambele treceri triunghiulare (**194.208 T** dus+retur la $Q=840$) este **infirmată constructiv**. Înlocuind cele două treceri de forfecare cu un **arbore ciclotomic de explozii tensoriale Galois** bazat pe izomorfismul $\mathbb{F}_{2^{12}} \otimes_{\mathbb{F}_{2^d}} \mathbb{F}_{2^{12}} \cong \prod_{c=0}^{12/d-1} \mathbb{F}_{2^{12}}$ ($d \in \{1,2,3,4,6,12\}$) și curățare **HMR la zero T** a părinților interni, reducem actualizarea reziduală exactă — pe **exact aceeași interfață** $(R_0,\dots,R_{2r-3},a,g)$, fără ramificări, fără împărțiri și cu **zero qubiți globali suplimentari** (vârf local $Q=876 < 877$) — la **83.274 T** dus+retur (**economie VERIFIED de 110.934 T**, reducere de **57,12%** față de 194.208 T), respectiv **79.566 T** la $Q=888 < 889$ (**economie VERIFIED de 114.642 T**, reducere de **59,03%**). La $Q=877$, subtotalul verificat al modulelor scade de la **220.377 T** la **109.443 T**, iar bugetul **PROJECTED** rămas pentru cele 68 de schimburi lipsă ($E_2,\dots,E_{35}$ și inversele) crește de **2,15×**: de la **96.136,39 T** (1.413,77 T/op) la **207.070,39 T** (**3.045,15 T/op**).

Pe celelalte trei ipoteze cerute obținem **rezultate algebrice exacte și obstrucții definitive**:
1. **Deflația Newton cu o singură trecere** (`1.190` `mul12`/sens = **99.960 T** dus+retur la $Q=840$, zero HMR) este injectivă pe întreaga promisiune $k \le 35$ cu schimb de un singur cuvânt $\tilde{E}_r$, dar recuperarea etichetelor originale $g$ din momentele Newton $c = N(z)g$ necesită cel puțin **$\ge 1.428$ `mul12`/sens** (total $\ge \mathbf{219.912\text{ T}}$ dus+retur) prin substituție inversă, sau **595 de inversări** în Björck–Pereyra / măturarea fracție-liberă în loc, sau **~2.100 qubiți** în arborele de subproduse Tellegen — fiind dominată strict de exploziile Galois chiar înainte de recuperarea lui $g$ (`99.960 T > 83.274 T`).
2. **Evaluarea fazei prin măști clasice transpuse pe etichete transformate** este **obstruată definitiv** (Teorema de Separabilitate + contraexemplu explicit la $k=2$): nicio mască clasică pe un singur punct nu poate absorbi o transformare $c = A(z)g$ nedecupată pe blocuri diagonale dependente exclusiv de $z_u$, iar o tabelă clasică de perechi ($B=2$) cere **100.589.580 de biți clasici** ($143{,}9\times$ peste limita de index `< 699.050`).
3. **Schimbarea reprezentării după grupuri de $B$ pași** ($B \in \{2,\dots,34\}$) este obstruată pentru recuperarea timpurie: cele $B$ momente Newton înghețate $c_0,\dots,c_{B-1}$ păstrează cuplaj de rang complet $B$ cu toate cele $r-B$ noduri active rămase.

**Etichete și restricții.** **CERTIFIED** (exclusiv arhiva anterioară): `#76` are $Q=889$, media $325.266{,}923695$ T/shot, scor $306{,}231705418\text{B}$. Nu am emis/citit niciun `.kmb`, nu am rulat/importat verificatorul oficial și nu am modificat fișierele altor membri. **Prima operație lipsă:** schimbul reversibil coerent de două cuvinte $E_r$ ($r=2,\dots,35$) și inversa $E_r^{-1}$ la $Q \le 877$ (sau $Q \le 889$).

---

## 1. De ce nu sunt necesare ambele treceri ale actualizării de 194.208 T

În [`clean_sheet_290/chair/EXCHANGE.md`](../../clean_sheet_290/chair/EXCHANGE.md), actualizarea reziduală aplică involuția
$$R_j \leftarrow R_j \oplus g a^j, \qquad j = 0, 1, \dots, M = 2r - 3 \qquad (r = 2, \dots, 35)$$
peste un total de $\sum_{r=2}^{35}(2r-3) = 1.156$ cuvinte-țintă pe sens (plus $R_0 \leftarrow R_0 \oplus g$ în 12 `CX`, zero T). Strategia coordonatorului impune $Q=840$ (zero ancile), ceea ce forțează două treceri triunghiulare ($R_j \leftarrow R_j \oplus a R_{j-1}$ descendent, $R_0 \oplus= g$, apoi ascendent), adică $2 \times 1.156 = 2.312$ `mul12` pe sens (**194.208 T** dus+retur, **84 T per țintă**).

Observația critică este că modulele deja verificate ale arhitecturii (`last.py` pentru $E_1$ și `pack.py` pentru Elias–Fano) ating deja vârful local **$Q = 877$** (37 de fire auxiliare curate peste cei 840 de qubiți de stare). Folosind **cel mult 36 dintre aceste 37 de fire deja plătite** (3 registre temporare de 12 biți $\implies$ vârf $Q = 876 < 877$), combinăm trei mecanisme algebrice și cuantice exacte:

### 1.1. Izomorfismul tensorial Galois $\mathbb{F}_{2^{12}} \otimes_{\mathbb{F}_{2^d}} \mathbb{F}_{2^{12}} \xrightarrow{\sim} \prod_{c=0}^{12/d-1} \mathbb{F}_{2^{12}}$

Pentru orice divizor $d \mid 12$ ($d \in \{1, 2, 3, 4, 6, 12\}$), subcorpul $K = \mathbb{F}_{2^d} \subset \mathbb{F}_{2^{12}}$ are grad $m = 12/d$, iar automorfismul Frobenius $\sigma_d(x) = x^{2^d}$ fixează elementele lui $K$. Prin izomorfismul canonic Galois ([Bourbaki, Algebra II, Ch. V, §10, nr. 4](https://doi.org/10.1007/978-3-642-61698-3)), aplicația $K$-biliniară
$$v \otimes_K a^{2^{b_0}} \longmapsto \Big(v \cdot a^{2^{b_0 + c d}}\Big)_{c=0}^{m-1}$$
este un izomorfism de $\mathbb{F}_{2^{12}}$-algebre. Scriind $v = \sum_{p=0}^{m-1} v_p \omega_p$ și $a^{2^{b_0}} = \sum_{q=0}^{m-1} a'_q \omega_q$ cu $v_p, a'_q \in K$, toate cele $m$ produse Frobenius simultan sunt combinații $\mathbb{F}_2$-liniare fixe ale celor $m^2$ produse în $K$: $v_p a'_q$. Prin urmare, rangul biliniar total pentru calculul **simultan** al tuturor celor $m$ produse Frobenius (în loc, direct în registrele țintă murdare $R_{s + 2^{b_0 + cd}}$, cu **zero ancile** și **zero HMR**) este $m^2 \cdot \mu(\mathbb{F}_{2^d}/\mathbb{F}_2)$ ([Randriambololona 2012, Sec. 1–2](https://arxiv.org/abs/1107.0336)):

| Subcorp $K = \mathbb{F}_{2^d}$ | Co-clasă Frobenius $b \pmod d$ | Ieșiri utile în $\{0..6\}$ | Formula $\mu(\mathbb{F}_{2^d}/\mathbb{F}_2)$ | **CCX total** | **CX (toate $m$ ieșiri)** | Cost/țintă minim | `extra_Q` |
|---|---|---:|---|---:|---:|---:|---:|
| $\mathbb{F}_{2^{12}}$ ($d=12$) | $\{b_0\}$ | 1 | 7 puncte $\mathbb{F}_8^*$ (`rank42`) | **42** | 1.332 | 42,00 | 0 |
| $\mathbb{F}_{64}$ ($d=6$) | $\{0, 6\}$ | 2 | 5 puncte $\mathbb{P}^1(\mathbb{F}_4)$: $5 \times 3 = 15$ ([Winograd 1977](https://doi.org/10.1007/BF01683270)) | **60** ($4 \times 15$) | 2.232 | 30,00 | 0 |
| $\mathbb{F}_{16}$ ($d=4$) | $\{0,4\},\{1,5\},\{2,6\}$ | 2 | Karatsuba peste $\mathbb{F}_4$: $3 \times 3 = 9$ | **81** ($9 \times 9$) | 3.990 | 40,50 | 0 |
| $\mathbb{F}_8$ ($d=3$) | $\{0, 3, 6\}$ | 3 | 3 diagonale + 3 perechi = 6 | **96** ($16 \times 6$) | 5.440 | 32,00 | 0 |
| $\mathbb{F}_4$ ($d=2$) | pare $\{0,2,4,6\}$ / impare $\{1,3,5\}$ | 4 / 3 | Karatsuba = 3 | **108** ($36 \times 3$) | 6.824 | **27,00** | 0 |
| $\mathbb{F}_2$ ($d=1$) | toate $\{0,1,2,3,4,5,6\}$ | **7** | $1 \times 1 = 1$ (produs exterior $v_i \land a_j$) | **144** ($144 \times 1$) | 15.584 | **20,57** | 0 |

Fiecare termen biliniar $(f_v(v) \land f_a(a))$ propagă rezultatul prin `CX` în loc (conjugând un singur bit pivot din mulțimea țintelor disjuncte de $v$ și $a$), aplică **un singur `CCX`**, apoi inversează `CX`-urile — generalizarea multi-țintă exactă a scăderii fizice din `chair/shear.py`. În plus, aceeași explozie de la părintele $v = g a^s$ poate scrie **simultan** (cu **0 CCX suplimentare**) atât în registrele murdare $R_{s+2^b}$, cât și în registre temporare curate `T` pentru copiii interni.

### 1.2. Curățarea HMR la zero T și acoperirea completă la $Q = 876$ ($S = 3$)

Orice registru temporar `T` creat ca $v \cdot m^{2^b}$ (cu $v \neq m$ păstrați vii pe durata subarborelui lui `T`) se șterge prin măsurare în baza $X$ (**HMR**) și corecții biliniare condiționate `CZ_IF_HMR` pe $(v, m)$ cu **0 CCX** și **0 fire auxiliare** ([Gidney 2018, Fig. 3](https://arxiv.org/abs/1709.06648); [Meuli et al. 2019, Def. 2–3](https://arxiv.org/abs/1904.02121); [Kornerup et al. 2021, Sec. 2, Def. 2](https://arxiv.org/abs/2110.08973)).

Pentru $S = 3$ registre temporare ($Q = 876 < 877$), arborii puri cu pași $+2^b$ ating toate țintele cu pondere Hamming $\le 4$ (60 din 67). Pentru $M \ge 31$ (19 din cei 34 de pași), alocăm `T1` $= u_3 = a \cdot a^2$ (42 CCX, folosind 1 fir de paritate cât timp `T2, T3` sunt goale $\implies$ vârf instantaneu $840 + 12 + 1 = 853 \ll 876$), lăsând `T2, T3` ($F_0 = 2$) pentru explozii cu $a$ (pași $+2^b$) și $u_3$ (pași $+3 \cdot 2^b$). **Demonstrație de completitudine:** orice $t \in \{1,\dots,63\}$ se scrie în baza 4 ca $d_0 + 4 d_1 + 16 d_2$ ($d_i \in \{0,1,2,3\}$), adică sumă de cel mult 3 termeni din $\{2^b, 3\cdot 2^b\}$ (adâncime de părinte $\le 2 = F_0$), iar $64, 65, 66, 67$ sunt sume de cel mult 2 termeni ($64 + \{0,1,2,3\}$). O programare dinamică exactă `dp_tree_plan` pe numărul real de registre libere $F_{\text{avail}}$ garantează static și dinamic că lățimea nu depășește niciodată $840 + 12 S$. La final, $u_3$ se șterge prin HMR la 0 T când `T2, T3` sunt goale ($853 \ll 876$). Procedura funcționează **fără ramificări** pentru $(a,g)=(0,0)$ ($k < r$), pentru $k = 0, 1, 35$ și pentru familia singulară $e_i = 1/(x_i D'(x_i))$. (Notă pentru $S=2$, $Q=864$: o singură fază $u_3$ lasă doar $F_0=1$, insuficient pentru ținte precum $21=1+4+16$; o schemă cu 2 faze folosind $u_7, u_{15}, u_{27}, u_{51}$ ar acoperi $\{1..67\}$ la $Q=864$, dar nu ar reduce vârful global $Q=877$ impus deja de `last.py` și `pack.py`.)

---

## 2. Rezultate VERIFIED (`check.py` și `receipt.json`)

Scriptul autonom [`check.py`](check.py) (executat prin `python -I -B ..\guard.py check.py`, vârf RSS **63.623.168 octeți** $\ll 400\text{ MB}$, durată `568,058 s`) produce dovada completă [`receipt.json`](receipt.json):

- **Suite A (Primitive Galois & scădere fizică ne-fuzionată — VERIFIED):** Toate cele 6 familii $d \in \{1,2,3,4,6,12\}$ au trecut verificarea exhaustivă pe toate cele $144 \cdot d$ perechi ale bazei (toate co-clasele $b_0 = 0 \dots d-1$) și scăderea fizică pură `CX+CCX` (zero fuzionare algebrică) pe 4.096 de benzi cu ținte arbitrare murdare (`extra_Q = 0`). Ștergerea fizică HMR bit-cu-bit a trecut pe 4.096 benzi atât pentru operanzi distincți (`0 CCX, 12 HMR, 262 CZ_IF_HMR, 5.526 CX, parity_Q = 0`), cât și pentru `u3 = a*a^2` (`0 CCX, 12 HMR, 262 CZ_IF_HMR, 6.168 CX, parity_Q = 1`).
- **Suite B (Simulare cuantică exactă cu alocator strict pe banda de instrucțiuni — VERIFIED):**
  - **47 de cazuri dirijate** (toate greutățile $k = 0, 1, \dots, 35$, 4 cazuri extreme și 7 cazuri din familia adversarială $e_i = 1/(x_i D'(x_i))$ pentru $k \in \{1,2,3,5,10,17,35\}$, cu verificarea explicită că la $k=35$ toți primii 34 de minori principali Hankel se anulează, $S_0=\dots=S_{33}=0, S_{34}=1$): **0 erori de valoare, 0 erori de restaurare, 0 semne HMR neplătite** atât pentru $S=3$ (vârf actualizare $Q=876$, cu $E_1$ $Q=877$) cât și pentru $S=4$ (vârf $Q=888$ atât singur cât și cu $E_1$).
  - **102.400 de probe independente din distribuția $w_k^2$** (8 loturi $\times$ 12.800, sămânță independentă `0xF0510402`, $k \in [18, 35]$, greutate medie observată `31,050928` vs teoretică `31,046737`) pe $S=3$ + $E_1, E_1^{-1}$ (cu frontiera oracol clasică explicit etichetată pentru $E_2,\dots,E_{35}$): **0 erori**, **808.550.400 de coeficienți HMR verificați cu 0 nepotriviri** (`7.896` HMR/shot = `7.680` actualizare + `216` $E_1$), **1 singur bit clasic reutilizat pentru HMR** (total biți clasici cu scanarea: $49.153 \ll 699.050$). $S=4$ a trecut identic și pe un lot de 12.800 de probe ponderate (`peak_Q = 888`, `CCX = 80.322`, `HMR = 8.880`, 0 erori).

| Variantă actualizare reziduală | Vârf local actualizare $Q$ | Vârf module + $E_1$/`pack` | **VERIFIED, T dus** | **VERIFIED, T dus+retur** | **Economie vs 194.208 T** | `HMR` / `CZ_IF_HMR` (actualizare) | **PROJECTED, subtotal verificat** | **PROJECTED, buget rămas 68 op (<290B)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bază coordonator (2 treceri) | 840 | 877 | 97.104 | 194.208 | 0 | 0 / 0 | 220.377 | 96.136,39 (1.413,77/op) |
| **`neon_fusion` $S=3$ (Galois+HMR)** | **876** | **877** | **41.637** | **83.274** | **110.934** | 7.680 / 167.680 | **109.443** | **207.070,39 (3.045,15/op)** |
| **`neon_fusion` $S=4$ (Galois+HMR)** | **888** | **889** | **39.783** | **79.566** | **114.642** | 8.664 / 189.164 | **105.735** | **202.291,26 (2.974,87/op)** |

*(Notă: `CX` pentru actualizarea reziduală dus+retur este `6.983.156` la $S=3$ față de `6.160.800` la coordonator — același ordin de mărime, gratuit în scorul VQCC.)*

---

## 3. Deflația Newton cu o singură trecere, măștile transpuse și gruparea pașilor (Obstrucții și limite)

### 3.1. Deflația fracție-liberă într-o singură trecere și recuperarea etichetelor $g$

Dacă înlocuim schimbul de două cuvinte $E_r$ cu un schimb de **un singur cuvânt** $\tilde{E}_r: (M_0,\dots,M_{2r-2},M_{2r-1}) \mapsto (M_0,\dots,M_{2r-2}, a_r)$ (eliminând calculul lui $g_r$ în timpul extragerii) urmat de **o singură trecere triunghiulară** $R_j \leftarrow R_j \oplus a_r R_{j-1}$ ($j = 33+r \dots 36-r$), atunci:
- **VERIFIED (algebric pe 1.047 cazuri: toate cele 47 dirijate incl. $k=0..35$ și familia cu 34 de minori nuli + 1.000 probe $w_k^2$):** $\tilde{E}_r$ este injectiv pe întreaga promisiune $k \le 35$, iar deflația transformă reversibil starea în pozițiile $z = (z_0,\dots,z_{34})$ și **momentele în baza Newton** $c = N(z) g$:
  $$c_t = \sum_{u=t}^{34} g_u \prod_{s=0}^{t-1} (z_u + z_s), \qquad t = 0, \dots, 34.$$
- Costul deflației singure este $\sum_{r=2}^{35}(2r-2) = 1.190$ `mul12`/sens = **99.960 T** dus+retur la $Q=840$, zero HMR — deja cu **16.686 T mai scump** decât actualizarea noastră completă Galois+HMR (`83.274 T`) chiar înainte de a recupera $g$!

În plus, **recuperarea lui $g$ din $(z, c)$** întâlnește o obstrucție cantitativă severă (toate identitățile sunt **VERIFIED** în Suite C):
1. **Măturarea inversă fracție-liberă:** Am demonstrat și verificat că recurența $c_t \leftarrow (z_t + z_v) c_t + c_{t+1}$ ($v = 34 \dots 1,\; t = 0 \dots v-1$) anulează identic contribuțiile superioare și produce $c_v = g_v D'(z_v)$ (cerând doar 35 de împărțiri finale). **Obstrucție de reversibilitate:** scalarea în loc $c_t \leftarrow (z_t + z_v) c_t$ are determinant $(z_t + z_v) \neq 1$; ștergerea vechiului $c_t$ într-un circuit reversibil necesită $(z_t + z_v)^{-1}$, reintroducând toate cele $\binom{35}{2} = 595$ inversări de corp.
2. **Factorizarea bidiagonală Björck–Pereyra ([Björck & Pereyra 1970, Sec. 2–3](https://www.ams.org/journals/mcom/1970-24-112/S0025-5718-1970-0290541-1/)):** Etapa 2 împarte explicit fiecare $c_j$ prin $(z_j + z_{j-k-1})$, adică **595 de împărțiri** ($\ge 595 \times 9 \times 42 \times 2 = 449.820\text{ T}$ dus+retur chiar fără gărzi pentru zerourile de umplere).
3. **Substituția inversă Newton ($u = 34 \dots 0$, fără ramificări prin $0^{4094}=0$):** Reduce inversările la 34 ($P_u = \prod_{s<u}(z_u+z_s)$), dar cere cel puțin $\sum_{u=1}^{34}(u-1) = 561$ `mul12` pentru produsele prefix $q_t$, $34 \times 9 = 306$ `mul12` pentru inversările $P_u^{-1}$ și încă $561$ `mul12` pentru scăderea $g_u q_t$ din $c_0,\dots,c_{u-1}$ — un prag inferior de **$1.428$ `mul12`/sens** (înainte de penalizarea de *pebbling* în 3 registre temporare). Împreună cu deflația într-o trecere ($1.190$ `mul12`/sens), totalul este **$\ge 219.912\text{ T}$ dus+retur**, depășind baza coordonatorului (194.208 T) și fiind de **$2{,}64\times$ mai scump** decât actualizarea Galois+HMR (`83.274 T`).
4. **Inversare Vandermonde prin arbore de subproduse / principiul lui Tellegen ([Bostan, Lecerf & Schost 2003, Sec. 3 & 6](https://specfun.inria.fr/bostan/publications/BoLeSc03.pdf)):** La $n = 35$, arborele de subproduse necesită $\sim 175$ cuvinte intermediare (**2.100 de qubiți** față de 37 liberi, sau 146 după împachetarea Elias–Fano) și $> 1.800$ `mul12`/sens (sub pragul de încrucișare asimptotică $O(M(n)\log n)$).

### 3.2. Obstrucție definitivă: evaluarea fazei prin măști clasice transpuse

Prin nedegenerarea urmei binare, există o matrice binară fixă inversabilă $B \in \mathrm{GL}_{12}(\mathbb{F}_2)$ (verificată pe 500 de triplete în `check.py`) astfel încât $\operatorname{popcount}(e \land M) \equiv \operatorname{Tr}(g \cdot \hat{M}(x)) \pmod 2$, unde $\hat{M}(x) = x^{-1} B(M(x))$. În coordonate Newton $c = N(z)g$, faza devine $\phi = \sum_t \operatorname{Tr}(c_t \cdot y_t)$, cu $y_t = ((N(z)^T)^{-1}\hat{M}(z))_t = \hat{M}[z_0,\dots,z_t]$ (a $t$-a diferență divizată Newton a măștii clasice).

**Teorema de Obstrucție a Separabilității (VERIFIED):** Fie $c = A(z) g$ o reetichetare $\mathbb{F}_2$-liniară inversabilă arbitrară dependentă de suport. O scanare clasică pe un singur punct $\sum_{u=0}^{34} \operatorname{Tr}(c_u \cdot \widetilde{M}_u(z_u; M))$ reproduce faza DQI pentru toate măștile clasice independente $M$ pe promisiunea $k \le 35$ **dacă și numai dacă** $A(z)$ este strict bloc-diagonală, iar fiecare bloc $12 \times 12$ diagonal $A_{u,u}(z_u)$ depinde **exclusiv de poziția unică $z_u$**.

*Demonstrație:* Egalitatea liniară în $g$ impune $\widetilde{M}_u(z_u; M) = \sum_{v=0}^{34} B_{u,v}(z)\hat{M}(z_v)$, unde $B(z) = (A(z)^T)^{-1}$. Pentru orice $u$, orice $z_u$ valid și orice $y^* \neq z_u$, alegem masca nenulă doar la $y^*$. Pe întreaga promisiune $k \le 35$ există atât un suport $z^{(1)}$ cu slotul $u$ egal cu $z_u$ care **omite** $y^*$ (implicând $\widetilde{M}_u(z_u;M)=0$), cât și suporturi $z^{(2)}$ care conțin $y^*$ la slotul $w \neq u$, de unde $B_{u,w}(z^{(2)})=0$ identic. Luând apoi $M$ suportată doar la $y^* = z_u$ rezultă că $B_{u,u}(z)$ nu poate depinde de $\{z_w : w \neq u\}$, deci $A(z) = (B(z)^{-1})^T$ este strict bloc-diagonală și locală. $\square$

- **Contraexemplu explicit ($k=2$, VERIFIED în `check.py`):** La $z_1 = 3$ cu $\hat{M}(1)=1, \hat{M}(2)=\hat{M}(3)=0$, alegerea $z_0 = 1$ impune $\widetilde{M}_1(3) = (1+0)/(3+1) = 2^{-1} = 2089 \neq 0$ (în $\mathbb{F}_{2^{12}}$ mod `0x1053`), în timp ce $z_0 = 2$ impune $\widetilde{M}_1(3) = 0$ — contradicție.
- **Obstrucția tabelelor multi-punct ($B \ge 2$):** Chiar o tabelă clasică de perechi $(z_a, z_b)$ necesită $\binom{4095}{2} \times 12 = \mathbf{100.589.580}$ de biți clasici, depășind de **$143{,}9\times$** limita de index VQCC (`< 699.050`), iar adresarea cuantică a 24 de biți explodează costul T.

### 3.3. Schimbarea reprezentării după grupuri de $B$ pași

După $B$ deflații de o trecere ($B \in \{2,\dots,34\}$), cele $B$ momente Newton înghețate satisfac $c_t = \sum_{u=t}^{r-1} g_u \prod_{s=0}^{t-1}(z_u + z_s)$. Am verificat explicit pentru $B \in \{2, 4, 7\}$ la $r = 35$ că submatricea de cuplaj către cele $35 - B$ noduri active rămase are **rang complet $B$ peste $\mathbb{F}_{2^{12}}$** (și nicio coloană nulă). Prin urmare, etichetele $g_1,\dots,g_B$ **nu pot fi recuperate** după grupul de $B$ pași fără a cunoaște restul momentelor sau fără a le extrage în $E_r$. Chiar dacă $E_r$ furnizează deja $(a_s, g_s)$, desfacerea în bloc prin $Q_B(X) = \prod_{s=1}^B(X+a_s)$ necesită tot $B(2r-2B)$ `mul12` (sau $O(r)$ registre suplimentare), fiind dominată strict de exploziile Galois+HMR.

---

## 4. Decizie cantitativă falsificabilă și pași următori

1. **ADOPTĂ** actualizarea reziduală **Galois-Tensor Frobenius-Burst + HMR** la $S=3$ (vârf actualizare $Q=876$, vârf comun cu $E_1$ și `pack.py` $Q=877$) ca înlocuitor direct al actualizării de 194.208 T din `EXCHANGE.md`: economie **VERIFIED** de **110.934 T** la zero qubiți globali suplimentari și zero erori pe 102.400 probe $w_k^2$ + 47 cazuri dirijate (808.550.400 coeficienți HMR verificați).
2. **RESPINGE** deflația Newton cu o singură trecere (globală sau pe grupuri de $B$ pași) și evaluarea fazei prin măști clasice transpuse. **Criteriu falsificabil de redeschidere:** deflația Newton într-o singură trecere redevine competitivă **numai dacă** se demonstrează că partea de calcul al lui $g_r$ din schimburile $E_2,\dots,E_{35}$ costă peste $219.912 - 83.274 = \mathbf{136.638\text{ T}}$ dus+retur ($> 2.009\text{ T}$ per schimb numai pentru $g_r$).
3. **Ținta următorului modul lipsă:** sinteza coerentă reversibilă a lui $E_r, E_r^{-1}$ ($r=2,\dots,35$) cu un buget mediu **PROJECTED** ridicat acum de la 1.413,77 T/op la **3.045,15 T/op** la $Q=877$ (total **207.070,39 T** pentru cele 68 de operații lipsă), sau **2.974,87 T/op** la $Q=889$ (total **202.291,26 T**).

---

## 5. Surse primare utilizate

Lista completă cu adâncimea consultării este înregistrată în [`SOURCES.json`](SOURCES.json). Principalele referințe:
- Google VQCC Benchmark: `https://arxiv.org/pdf/2610.23832` (Secțiunea III.2, ecuațiile 38–43).
- C. Gidney (2018), *Halving the cost of quantum addition*, `https://arxiv.org/abs/1709.06648` / `https://quantum-journal.org/papers/q-2018-06-18-74/` (Figura 3 — computare 4 T / decomputare prin măsurare 0 T).
- Å. Björck, V. Pereyra (1970), *Solution of Vandermonde Systems of Equations*, Math. Comp. 24(112), pp. 893–903, `https://www.ams.org/journals/mcom/1970-24-112/S0025-5718-1970-0290541-1/` (Secțiunile 2–3).
- A. Bostan, G. Lecerf, É. Schost (2003), *Tellegen's Principle into Practice*, ISSAC '03, `https://specfun.inria.fr/bostan/publications/BoLeSc03.pdf` (Secțiunile 3 și 6).
- G. Meuli et al. (2019), *Reversible Pebbling Game for Quantum Memory Management*, DATE 2019, `https://arxiv.org/abs/1904.02121` (Definițiile 2–3).
- N. Kornerup, J. Sadun, D. Soloveichik (2021), *Tight Bounds on the Spooky Pebble Game: Recycling Qubits with Measurements*, `https://arxiv.org/abs/2110.08973` (Secțiunea 2, Definiția 2).
- H. Randriambololona (2012), *Bilinear complexity of algebras and the Chudnovsky–Chudnovsky interpolation method*, `https://arxiv.org/abs/1107.0336` (Secțiunile 1–2).
- S. Winograd (1977), *Some bilinear forms whose multiplicative complexity depends on the field of constants*, Math. Syst. Theory 10, pp. 169–180, `https://doi.org/10.1007/BF01683270`.
- N. Bourbaki (1990), *Elements of Mathematics: Algebra II, Chapters 4–7*, `https://doi.org/10.1007/978-3-642-61698-3` (Capitolul V, §10, nr. 4 — izomorfismul $L \otimes_K L \cong \prod_{\sigma \in \mathrm{Gal}(L/K)} L$).
