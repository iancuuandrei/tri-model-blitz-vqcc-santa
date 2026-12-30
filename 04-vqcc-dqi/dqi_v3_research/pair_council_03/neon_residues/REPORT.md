<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 3 (`neon_residues`) — Problema comună a amplitudinilor pentru $E_{35}$ și $E_{34}$

**Verdict (rezultat pozitiv verificat la nivel de porți + limite exacte).** Rezolvăm problema comună a amplitudinilor $(u,v)$ și actualizării prefixului pentru $E_{35}$ și $E_{34}$ **fără reprezentarea $(D,N)$**, fără inversarea repetată a unei matrici Hankel mari și fără ramificări pe suport.

1. **Ieșirea algebrică minimă utilă a unui selector (`VERIFIED`, Teorema 1).** Pentru a izola chiar și **un singur bit** din $(u,v)$ printr-o funcțională $\mathbb{F}_2$-liniară în $S_0,\dots,S_{69}$ aleasă după un sfat de suport $w(U)$, sunt necesari strict **$\ge 199$ biți** pe suporturi ordonate $a<b<\min U_{\text{rem}}$ (**$\ge 208$ biți** pe $U_{\text{rem}}$ neconstrâns, **$\ge 274$ biți** entropie pentru $R$). Generatorul monic unic de grad minim al idealului anulator este **locatorul complementar** $R(X)=X^{33-k'}\prod_{x\in U_{\text{rem}}}(X+x)$ (**33 de cuvinte = 396 biți**), strict mai mic decât $D(X)$ (35 de cuvinte), $(D,a,b)$ (37) sau polinoamele Lagrange separate (70). Deoarece $840+396=1.236>889$, $R$ nu poate coexista cu toți cei 70 de termeni ai lui $S$; **înlocuirea în loc** a lui $S_{37..69}$ cu $R$ dă starea complementară bijectivă de exact **840 de qubiți** $\Sigma_{\text{comp}}=(S_0,\dots,S_{36};\,R)$ (cazul $m=2$ al familiei constante de 840 qubiți $(S_0,\dots,S_{34+m};\,R^{(35-m)})$).
2. **Două protocoale explicite noi (`VERIFIED` la nivel fizic pe 102.593 de cazuri, zero erori, `0` HMR neplătite):**
   - **`CRJP-R`** *(selectorul livrează **exclusiv $R(X)$** în locul lui $S_{37..69}$; **nu necesită $(a,b)$** de la selector și nu folosește $N(X)$)*: **`10.805 T` pe sens** (`21.610 T` dus–întors, sub cota diagnostică de `22.020,96 T`), **`723 HMR`/sens**, vârf fizic exact **`Q = 877`**, cu **`148.349.478` coeficienți HMR verificați**. Bate `chair/RETURN.md` (`11.322 T`/sens) cu **`-517 T`/sens** incluzând găsirea și ordonarea numerică a lui $(a,b)$!
   - **`CRJP-ab`** *(selectorul livrează $R(X)$ și $(a,b)$ împachetate în 840 de qubiți `[S_0..S_34, a, b, R]`, fără $E_2$ și fără $N(X)$)*: **`9.525 T` pe sens** (`19.050 T` dus–întors), **`336 HMR`/sens**, vârf fizic exact **`Q = 876`**, cu **`68.942.496` coeficienți HMR verificați**. Economisește **`1.797 T`/sens** (`3.594 T` dus–întors) față de `chair/RETURN.md` și **`1.830 T`/sens** (`3.660 T` dus–întors) față de `astra/REPORT.md` reevaluat cu `117 T/E1`.
3. **Prima operație lipsă (contabilitate explicită, fără sfaturi gratuite).** Conversia reversibilă în loc de la starea sursă canonică $S_{0..69}$ la $(S_{0..36};\,R)$ (respectiv $(S_{0..34},a,b;\,R)$) și selectoarele ulterioare $E_{33}\dots E_4$ **nu** sunt incluse în aceste prețuri; niciun circuit complet nu este aprobat pentru build.

**Artefacte în acest subdirector:** [check.py](check.py) (Apache-2.0, rulat prin `python -I -B ..\guard.py check.py`), [receipt.json](receipt.json) și acest raport. Reperul **CERTIFIED** din arhivă rămâne `#76` ($Q=889$, $325.266{,}923695$ T/shot, scor $306{,}231705418$B; necompilat și nerulat aici).

---

## 1. Ieșirea minimă utilă a selectorului și starea complementară de 840 qubiți · `VERIFIED`

Lucrăm peste $\mathbb{F}=\mathrm{GF}(2^{12})$ (modul `0x1053`, element primitiv $2$) cu momentele $S_j=\sum_{x\in U} g_x x^j$ ($j=0\dots 69$, $g_x=x e_x\in\mathbb{F}^\times$, $|U|=k\le 35$). Notăm funcționala de momente $\mathcal{L}_S(P)=\sum_{j=0}^{69} p_j S_j=\sum_{x\in U} g_x P(x)$.

### Teorema 1 (Idealul anulator minimal și barierele informaționale pe suport)

Fie $U=\{a,b\}\cup U_{\text{rem}}$ cu $0<a<b<\min U_{\text{rem}}$, $|U_{\text{rem}}|=33$, și $R(X)=\prod_{x\in U_{\text{rem}}}(X+x)$.

1. **Caracterizare exactă.** Orice funcțională $\mathbb{F}_2$-liniară $\ell:\mathbb{F}^{70}\to\mathbb{F}_2$ are forma unică $\ell(S)=\sum_{j=0}^{69}\mathrm{Tr}(\alpha_j S_j)=\sum_{x\in U}\mathrm{Tr}(g_x P(x))$ cu $P(X)=\sum_{j=0}^{69}\alpha_j X^j$, $\deg P\le 69$. Deoarece $g_x\in\mathbb{F}^\times$ variază liber pe $U_{\text{rem}}$ și $\mathrm{Tr}(c g)$ este neconstantă pe $\mathbb{F}^\times$ pentru orice $c\neq 0$, $\ell(S)$ depinde exclusiv de $(u,v)$ (independent de toți cei 33 de termeni din coadă) **dacă și numai dacă** $P(x)=0\;\forall x\in U_{\text{rem}}$, adică $R(X)\mid P(X)$.
   - **Verificare în `check.py` (Suita 1):** matricea constrângerilor binare peste $\mathbb{F}_2$ are rang exact `396` ($=33\times 12$) și nucleu de dimensiune exactă `444` ($=37\times 12$) atât pe suporturi aleatoare, cât și pe $1\dots 35$; baza nucleului este exact $\{c X^t R(X): 0\le t\le 36\}$.
   - **Minimalitate algebrică:** $R(X)$ (**33 cuvinte = 396 biți**) este unicul generator monic de grad minim al idealului $I(U_{\text{rem}})\cap\mathbb{F}[X]_{<70}$ (vs $D(X)$: 35 cuvinte / 420 biți; $(D,a,b)$: 37 cuvinte / 444 biți; $L_a,L_b$: 70 cuvinte / 840 biți).
2. **Limite inferioare întregi exacte pe sfatul de suport $w(U)$ (`VERIFIED` aritmetică întreagă):** orice $P\neq 0$ cu $\deg P\le 69$ are $\le 69$ rădăcini în $\mathbb{F}^\times$, acoperind cel mult $\binom{69}{33}$ submulțimi $U_{\text{rem}}$ și cel mult $N_{\max}=\sum_{i=1}^{37}\binom{4025+i}{2}\binom{69-i}{32}$ suporturi ordonate de cardinal 35 (maxim atins când cele 69 de rădăcini sunt plasate în $4027\dots 4095$). Rezultă:

| Cerință asupra ieșirii de suport $w(U)$ | Limită minimă exactă (`VERIFIED`) |
|---|---:|
| Izolarea măcar a **1 bit** din $(u,v)$ prin $\ell_{w(U)}(S)$ pe suporturi ordonate $a<b<\min U_{\text{rem}}$ | **$\ge 199$ biți** |
| Izolarea măcar a **1 bit** din $(u,v)$ pe $U_{\text{rem}}$ de mărime 33 neconstrâns | **$\ge 208$ biți** |
| Identificarea unică a generatorului minimal $R(X)$ ($\lceil\log_2\binom{4095}{33}\rceil$) | **$\ge 274$ biți** |
| Reprezentarea explicită în baza polinomială a lui $R(X)$ (33 coeficienți nemonici) | **396 biți** |

**Consecință directă de lățime:** nici $(a,b)$ singure (24 biți), nici orice rezumat care încape în cei 36–49 de qubiți auxiliari inițiali de lângă $S_{0..69}$ nu pot izola măcar un bit din $(u,v)$ printr-o funcțională liniară în $S$. Deoarece $R$ nu poate sta lângă $S_{0..69}$ ($840+396=1.236>889$), unica soluție fără creștere de lățime de bază este **starea complementară de 840 qubiți**:
$$\Sigma_{\text{comp}}^{(m)} = \bigl(S_0,\dots,S_{34+m};\; R^{(35-m)}\bigr), \qquad (35+m)+(35-m)=70\text{ cuvinte} = 840\text{ qubiți}.$$
La $m=2$, $\Sigma_{\text{comp}}^{(2)}=(S_0,\dots,S_{36};\,R)$ este bijectivă cu $S_{0..69}$ pe toată promisiunea $k=0\dots 35$: cele 4 reziduuri $M_t=\mathcal{L}_S(X^t R)=\tilde u a^t+\tilde v b^t$ ($t=0\dots 3$, $\tilde u=uR(a),\,\tilde v=vR(b)$) determină unic $(a,\tilde u,b,\tilde v)$ și astfel $M_t$ pentru $t=4\dots 36$, de unde $S_{33+t}=M_t+\sum_{j=0}^{32} r_j S_{j+t}$ recuperează exact $S_{37..69}$ (`VERIFIED` pentru $m=0,1,2,3$ pe $24$ verificări în Suita 1).

---

## 2. Actualizări low-rank Hankel, forma Cauchy–Stieltjes și obstrucția idempotentului $H(X)$ · `VERIFIED`

### Teorema 2 (Obstrucțiile Woodbury pe $H_{35}^{-1}$ și formulele deflatate nesingulare pe familia Hankel)

1. **Identitatea Christoffel–Bézoutian la $k=35$ și eșecul Woodbury direct (`VERIFIED`, Suita 2):** Pentru $k=35$, $H_{35}(S)=V_{35}^T\operatorname{diag}(g)V_{35}$ satisface $\mathbf{v}(a)^T H_{35}^{-1}\mathbf{v}(a)=u^{-1}$, $\mathbf{v}(b)^T H_{35}^{-1}\mathbf{v}(b)=v^{-1}$, $\mathbf{v}(a)^T H_{35}^{-1}\mathbf{v}(b)=0$, iar $H_{35}^{-1}$ coincide exact cu Bézoutianul $B(D, N^{-1}\bmod D)$. Totuși actualizarea directă Woodbury/Sherman–Morrison pe $H_{35}^{-1}$ este **triplu obstruată**:
   - **(i) Singularitate pentru orice $k\le 34$:** $\det H_{35}(S)=0$ inclusiv la $k=34$, unde $(b,v)$ este real și trebuie emis;
   - **(ii) Singularitatea downdate-ului de rang 1 chiar la $k=35$:** numitorul Sherman–Morrison la extragerea lui $(a,u)$ este identic $1+u\,\mathbf{v}(a)^T H_{35}^{-1}\mathbf{v}(a)=1+1=0$ (rangul scade de la 35 la 34);
   - **(iii) Colapsul Bézoutianului pe umplere $k<35$:** pentru $D=X^{35-k}\prod(X+x)$ și $N$ corespunzător, $\gcd(D,N)=X^{35-k}\neq 1$ (verificat $\gcd=X$ la $k=34$), deci $N^{-1}\bmod D$ nu există.
2. **Deflarea $T_j=S_{j+1}+a S_j$, $W_j=S_{j+2}+(a+b)S_{j+1}+ab S_j$ și identitățile Cauchy–Stieltjes (`VERIFIED` pe familia Hankel singulară):** Cu $F_W(z)=\sum_{x\in U_{\text{rem}}}\frac{g_x(x+a)(x+b)}{z+x}$,
   $$u=\frac{S_1+b S_0+F_W(a)}{a+b},\qquad v=\frac{S_1+a S_0+F_W(b)}{a+b},$$
   $$\det H_{35}(S)=u D'(a)\det H_{34}(T)=uv D'(a)D'(b)\det H_{33}(W).$$
   Pe familia Hankel singulară $x=1\dots 35$, $e_x=1/(xD'(x))$ — unde **toți cei 34 de minori conducători** $\det H_1(S)=\dots=\det H_{34}(S)=0$ — **toți trei determinanții deflatați** $\det H_{35}(S)$, $\det H_{34}(T)$ și $\det H_{33}(W)$ sunt **strict nenuli** (la $k=34$, $\det H_{35}(S)=0$ dar $\det H_{34}(T)\neq 0$ și $\det H_{33}(W)\neq 0$). Evaluarea lui $F_W(a),F_W(b)$ doar din $(S,a,b)$ rămâne însă echivalentă cu rezolvarea sistemului Padé/Hankel de ordin 33 pe $W$, confirmând din nou necesitatea lui $R(X)$.

### Teorema 3 (Obstrucțiile idempotentului CRT de două noduri $H(X)$ față de $R(X)$)

Idempotentul CRT de două noduri $H(X)\equiv 1\pmod Q$, $H(X)\equiv 0\pmod R$ ($\deg H\le 34$, $H(X)=(\alpha_0+\alpha_1 X)R(X)$) produce prin funcționala comună $\mathcal{L}_S$ momentele **nescalate** $K_t=\mathcal{L}_S(X^t H)=u a^t+v b^t$ ($t=0\dots 3$), evitând împărțirile la $R(a),R(b)$. Demonstrăm însă **două obstrucții decisive** pentru înlocuirea lui $R$ cu $H$ în starea de 840 qubiți (`VERIFIED`, Suita 2):
- **Depășire de lățime:** $H$ ocupă 35 cuvinte, iar $K_3=\sum_{j=0}^{34} h_j S_{j+3}$ citește $S_0\dots S_{37}$ (38 cuvinte) $\implies 35+38=\mathbf{73\text{ cuvinte}=876\text{ qubiți}}$, lăsând **0 qubiți liberi** pentru $E_2$ (și `+36` peste baza 840).
- **Ne-injectivitate pe umplere $k\le 33$:** pe orice $k\le 33$, $H(X)\equiv 0$ șterge complet suportul rezidual $U_{\text{rem}}$ (încălcând reversibilitatea); suplimentar, când $R(a)=R(b)$ (martor explicit verificat: $a=49,b=57,U_{\text{rem}}=\{3000\dots 3032\},R(a)=R(b)=1571$), $\alpha_1=0$ și $\deg H$ scade la 33.

---

## 3. Protocoalele explicite noi `CRJP-R` și `CRJP-ab` · `VERIFIED` la nivel de porți

Pornind de la starea complementară bijectivă $[S_0,\dots,S_{32},\;S_{33},S_{34},S_{35},S_{36},\;r_0,\dots,r_{32}]$ (`CRJP-R`) sau $[S_0,\dots,S_{32},\;S_{33},S_{34},a,b,\;r_0,\dots,r_{32}]$ (`CRJP-ab`), ambele protocoale livrează **exact** $[S'_0,\dots,S'_{32},\;b,v,a,u,\;r_0,\dots,r_{32}]$ și inversa exactă, prin patru etape fără $N(X)$:

1. **Etapa 1 — Funcționala duală simultană Tellegen–Lagrange (în loc, `0 HMR`).** Fixăm 33 de puncte distincte $\alpha_0,\dots,\alpha_{32}\in\mathbb{F}_{64}\subset\mathbb{F}_{2^{12}}$ ($\alpha_0=0$), $E(X)=\prod_{m=0}^{32}(X+\alpha_m)$ și baza Lagrange $\tilde L_k(X)=\frac{E(X)}{(X+\alpha_k)E'(\alpha_k)}$ ($\deg\tilde L_k=32$, deci $\mathcal{L}_S(\tilde L_k)$ citește **doar $S_0\dots S_{32}$**, niciodată $S_{33..36}$). Prin principiul transpunerii pe $C(X)R_{\text{low}}(X)=Q_\infty(X)E(X)+\sum_{k=0}^{32} C(\alpha_k)R_{\text{low}}(\alpha_k)\tilde L_k(X)$:
   - Pentru **toate 4 momentele $(M_0,M_1,M_2,M_3)$** (`CRJP-R`), coada la $\infty$ ($\deg Q_\infty\le 2$, convoluție triunghiulară $3\times 3$) costă **5** `mul12` în ordine strict aciclică de sus în jos (`S36 -> S35,S36 -> S35 -> S36 -> S34`), iar cele 33 de puncte finite adaugă simultan $\alpha_k^t R_{\text{low}}(\alpha_k)\mathcal{L}_S(\tilde L_k)$ în `S[33..36]` prin **33** `mul12` (un singur `mul12` per $k$, difuzare liniară `0 T`): total **`38 mul12 = 1.596 T`** (față de `132 mul12` naiv — reducere **$3{,}47\times$**, la doar $+2$ produse peste limita biliniară neconstrânsă de 36!), **`0 HMR`**, verificat atât cu 2 cuvinte cache (`Q=864`, `382.416 CX`) cât și **cu 0 ancile (`Q=840`)** prin conjugare de pivot în Suita 3!
   - Pentru **2 momente $(M_0,M_1)$** (`CRJP-ab`): coada la $\infty$ este un singur produs $r_{32}\mathcal{L}_S(E)\to S_{34}$, total **`34 mul12 = 1.428 T`** (**optim algebric exact $r-1$**), **`0 HMR`**, verificat și la **`Q=840`**.
2. **Etapa 2 — Extragerea comună a perechilor ponderate $(b,\tilde v,a,\tilde u)$:**
   - În **`CRJP-R`**: aplicăm $E_2$ verificat pe $(M_0,M_1,M_2,M_3)$ (`1.112 T`, vârf `Q=877`), scădem $(a,\tilde u)$ din $(M_0,M_1)$ (`1 mul12 = 42 T`) și aplicăm `E1` (`Retain.scale`, `117 T`) pe $(\tilde v, b\tilde v)\to(b,\tilde v)$. Total **`1.271 T`**, `435 HMR`. Rezolvă și ordonează numeric $(a,b)$ fără selector extern!
   - În **`CRJP-ab`**: $M_1\leftarrow M_1+a M_0=s\tilde v$ (`42 T`), scalare în loc prin $s=a\oplus b$ (`117 T`, `Q=876`), $M_0\leftarrow M_0\oplus\tilde v=\tilde u$ (`0 T`) și un `SWAP` (`0 T`). Total **`159 T`**, `48 HMR`, **`Q=876`**.
3. **Etapa 3 — Evaluare duală Ruffini înlănțuită pe $R$ și descalare $(\tilde u,\tilde v)\to(u,v)$.** Prin diviziune sintetică în loc a lui $R$ la $(X+a)$ (`32 mul12`, `R[0]=R(a)`), `Retain.scale(R[0],[u_tilde],True)` (`117 T`), apoi a câtului $Q_a$ la $(X+b)$ (`31 mul12`, `R[1]=Q_a(b)`), folosim identitatea universală (fără $p=ab$, fără împărțire la $s$, validă inclusiv la $a=b=0$!):
   $$R(b) = R(a) + (a+b)\,Q_a(b)$$
   (`1 mul12` cu $a\oplus b$ format temporar în loc), `Retain.scale(R[0],[v_tilde],True)` (`117 T`) și restaurarea exactă a lui $R$ (`64 mul12`). Total **`128 mul12 + 2×117 = 5.610 T`**, `96 HMR`, **`Q=876`**.
4. **Etapa 4 — Actualizarea fuzionată Galois-Burst pe jumătate de lungime (`S_0..S_32`).** Actualizăm doar cele 33 de momente $S_0\dots S_{32}$ (nu 68+66!) printr-un plan explicit de 32 de exponenți (`cap=3`, `scratch=36`, `Q=876`) cu 4 burst-uri `d=1` (`144 T` fiecare) și 14 produse `d=12` (`42 T` fiecare): **`1.164 T` și `96 HMR` per nod** (doar `+18 T` peste optimul `0..31` de `1.146 T`, absorbind $2^5=32$ în burst-ul rădăcină `G*A^{0,1,3,5}`), deci **`2.328 T` și `192 HMR`** pentru ambele noduri!

### Tratarea explicită a tuturor cazurilor limită (zero ramificări, `VERIFIED` pe 102.593 de cazuri)

| Regim pe promisiune | Cazuri testate (`receipt.json`) | Comportament în `CRJP-R` și `CRJP-ab` |
|---|---:|---|
| Umplere $k\le 33$ (inclusiv $k=0$ și frontiera $k=33$ cu $R(0)\neq 0$) | `90.278` (`k=0`: `4`; `k=33`: `15.711`; `R(0)=0`: `74.567`) | $R(x)=0\;\forall x\in U\implies M_0\dots M_3=0$, $(a,u)=(b,v)=(0,0)$; toate apelurile `Retain.scale` primesc numărător nul ori de câte ori numitorul este nul (`0/0=0`). |
| Un singur nod real ($k=34$) | `9.383` (incl. `30` dirijate / greutăți egale) | $M_t=v R(b)\,b^t$: $E_2+E_1$ dă $(b,\tilde v,0,0)$; în `CRJP-ab`, $s=b\neq 0$, $M_1+0=b\tilde v\to\tilde v$, $\tilde u=0$; $R(0)\neq 0$ și $R(b)\neq 0$ ambele nenule! |
| Toate greutățile egale și $M_0=0$ ($\tilde u=\tilde v$) | `42` cazuri $k=35$ cu $M_0=0$ (`3` cu $S_0=0$, `4` cu $R(a)=R(b)$ și $u=v$) | `CRJP-R` delegă $M_0=0$ la $E_2$; `CRJP-ab` nu împarte niciodată la $M_0$ sau $S_0$ (împarte doar la $s=a+b\neq 0$, $R(a)\neq 0$, $R(b)\neq 0$). |
| Familia Hankel singulară $x=1\dots k$, $e_x=1/(xD'(x))$ | `36` cazuri (toate $k=0\dots 35$) | La $k=35$ (34 minori nuli): $M_0=0, M_1=1\implies \tilde u=\tilde v=(a+b)^{-1}\implies u=1/D'(a), v=1/D'(b)$; la $k=34$: $M_0=1, M_1=b\implies u=0, v=1/R(b)$. Zero singularități! |

---

## 4. Jurnal ne-suprapus, comparație cu lucrările anterioare și legătura cu restul circuitului

### Jurnal exact de porți per sens (`VERIFIED` dus și retur identic în T/Q/HMR, [receipt.json](receipt.json))

| Etapă (`E35+E34` comun, un sens) | `CRJP-R` (T) | `CRJP-R` (HMR / Q) | `CRJP-ab` (T) | `CRJP-ab` (HMR / Q) |
|---|---:|---:|---:|---:|
| 1. Tellegen–Lagrange (`4` / `2` momente) | `1.596` | `0` / `864` (`840` fără cache) | `1.428` | `0` / `864` (`840` fără cache) |
| 2. Extragere `(b, ṽ, a, ũ)` (`E2+E1` / split) | `1.271` | `435` / **`877`** | `159` | `48` / **`876`** |
| 3. Ruffini dual înlănțuit + `2 × Retain.scale` | `5.610` | `96` / `876` | `5.610` | `96` / `876` |
| 4. Actualizare `S_0..S_32` (`2 × burst 0..32`) | `2.328` | `192` / `876` | `2.328` | `192` / `876` |
| **Total un sens (`VERIFIED`)** | **`10.805 T`** | **`723 HMR` / `Q=877`** | **`9.525 T`** | **`336 HMR` / `Q=876`** |
| **Total dus–întors (`VERIFIED`)** | **`21.610 T`** | **`1.446 HMR` / `Q=877`** | **`19.050 T`** | **`672 HMR` / `Q=876`** |

Amprente de jurnal SHA-256: `CRJP-R` dus `e7d10513…89a`, retur `da6a3e17…86b`; `CRJP-ab` dus `9826d999…b13`, retur `a8a852ad…d5f`.

### Comparație directă cu Council 2 (blocul $E_{35}+E_{34}$ și bugetul `< 290B`)

| Metodă pentru blocul $E_{35}+E_{34}$ (incl. actualizări) | Stare intrare (840 q) | Necesită $(a,b)$ de la selector? | Vârf $Q$ | Un sens (T) | Dus–întors (T) | Statut |
|---|---|---|---:|---:|---:|---|
| `group16` actualizări singure (fără schimburile $E_{35},E_{34}$) | $S_{0..69}$ | Da (oracol) | `876` | `4.608` | `9.216` | `VERIFIED` parțial |
| `pair_council_02/chair/RETURN.md` (`RO`, $r=35,34$) | $(\Omega,\sigma)$ | Da | `876` | `11.322` | `22.644` | `VERIFIED` parțial |
| `pair_council_02/astra/REPORT.md` (orig. / reevaluat `117 T`) | $(D,N)$ | Da | `877`/`876` | `12.138`/`11.355` | `24.402`/`22.710` | `PROJECTED` algebric |
| **Nou: `CRJP-R`** *(fără $N$, fără $(a,b)$!)* | $(S_{0..36};\,R)$ | **Nu (doar $R$!)** | **`877`** | **`10.805`** | **`21.610`** | **`VERIFIED` la porți** |
| **Nou: `CRJP-ab`** *(fără $N$)* | $(S_{0..34},a,b;\,R)$ | Da ($R,a,b$) | **`876`** | **`9.525`** | **`19.050`** | **`VERIFIED` la porți** |

*Cota diagnostică egală din `BRIEF.md` pentru blocul $E_{35}+E_{34}$ cu toate cele patru actualizări la $Q=876$ este `22.020,96 T` (`PROJECTED`, buget total `< 317.236,43 T` la $Q=876$ și `< 316.513,39 T` la $Q=877$, $R_0=1{,}1912604648115832$).*

**Legătura cu nivelurile următoare (`E33..E1`) și costuri neincluse (`VERIFIED` algebric, Suita 5):**
- La ieșire, $[S'_0,\dots,S'_{32},\;b,v,a,u,\;R]$ păstrează $R=D^{(33)}$ intact (fără a-l deteriora sau reconstrui) și determină unic toate cele 66 de momente $S'_0\dots S'_{65}$ prin recurența $S'_{33+t}=\sum_{j=0}^{32} r_j S'_{t+j}$ (verificat pe toate `72` cazurile `k=0..35` aleatoare + familia Hankel singulară).
- Pentru a închide un circuit complet sub 290B rămân de construit și plătit: **(1)** convertorul reversibil în loc $S_{0..69}\leftrightarrow(S_{0..36};\,R)$ (prima operație lipsă) și **(2)** selectoarele/extragerile de la $r=33$ la $r=4$ (fie continuând pe scara moment–locator $(S', D^{(33)})$, fie după conversia $(S'_0\dots S'_{32}, D^{(33)})\leftrightarrow(\Omega^{(33)},\sigma^{(33)})$).

---

## 5. Domeniul verificării și reproducere

Rulat integral prin `python -I -B ..\guard.py check.py` (via PowerShell 7.5+ pentru păstrarea variabilei `CUDA_VISIBLE_DEVICES=""`), **cod ieșire 0**, `GUARD peak_RSS_bytes = 152.825.856` (`< 400.000.000`), `time_s = 355,373`:
- **VERIFIED în [receipt.json](receipt.json):** toate cele 5 suite — limite întregi (`199/208/274` biți) și rang binar (`396/444`); contraexemple Woodbury/Bézoutian/idempotent și determinanți deflatați pe familia Hankel cu 34 minori nuli; scăderea fizică `Q=840` și `Q=864` pentru Tellegen–Lagrange (`1.596 T` / `1.428 T`), burst `0..32` (`1.164 T`, `4.240` benzi) și turnul de norme (`4.096` elemente); simularea fizică literală (toate porțile `CX, CCX, CSWAP, X, SWAP, HMR, CZ_IF, Z_IF`) dus și retur pentru **ambele** `CRJP-R` și `CRJP-ab` pe **`102.593` cazuri** (`102.400` lotul comun `w_k²` + `40` dirijate comune, amprentă SHA-256 `2e538846…e51c` identică cu `pair_council_02/RESULTS.json`, + `36` Hankel singulare `k=0..35` + `117` cazuri adversariale), cu **zero erori de valoare, zero erori de restaurare și zero erori HMR** peste **`217.291.974` coeficienți HMR verificați cumulat** (`148.349.478` + `68.942.496`).
- **Exclus din verificare:** convertorul $S_{0..69}\leftrightarrow(S_{0..36};R)$, selectoarele $E_{33}\dots E_4$, emisia `.kmb`, verificatorul oficial și faza măștilor. Nu am modificat niciun fișier din afara `neon_residues`.
