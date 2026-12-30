# DQI · Cercetare `neon_split`: Bisecție recursivă pe subspații afine, urmă, factori linearizați și partiționare pe subcorp

**Verdict cantitativ (falsificabil).** **RESPINGEM** în starea actuală atât selecția recursivă prin bisecție de urmă / factori linearizați peste decodorul `#76`, cât și înlocuirea directă a schimburilor $E_2,\dots,E_{35}$ în bugetul `< 290B` la $Q \le 889$. Deși demonstrăm **trei poduri algebrice exacte** (inclusiv selecția prefixului ordonat fără listă prealabilă completă, fără GCD și fără inversări de corp, plus o **partiționare neașteptată pe subcorpul $\mathbb{F}_{2^6}$ care comprimă frontiera la 728 de qubiți** — cu 112 qubiți sub 840!), **patru obstrucții cuantice riguroase** blochează intrarea în `< 290B`:
1. **Saturarea rangului Hankel pe filtre de momente** (niciun polinom de subspațiu de grad $2^m < 70$ nu poate detecta măcar o rădăcină la $k=35$ fără $\ge 2^{m-1}+1$ coincidențe), plus **grad boolean exact 420** pentru bitul de vid al unui subspațiu și pentru $\mathrm{MSB}(\min U)$;
2. **Explozia de lățime a bucket-urilor vide** pe subspații care nu sunt subcorpuri ($\ge 899$–$901 > 889$ la $\ell=5$) și **bariera de lățime a operatorului activ** ($Q \ge 840 + 420 = 1.260$, unde bugetul `< 290B` se prăbușește la $153.338$ T);
3. **Bariera de cost dus-întors (pregătire + tăiere + retur)**: chiar cu inversarea rapidă Newton în caracteristică 2 ($R_6 = X^{64} \bmod D$: `157` înmulțiri $\mathrm{GF}(2^{12})$, `13.188` T dus-întors), suma `#76 (S1–S3) + R_6 + fază` este `281.510 + 13.188 + 20.125 = 314.823` T **PROJECTED** ($> 308.026,26$ T la $Q=889$), înainte de orice GCD sau retur de tăiere;
4. **Incompatibilitatea testului scalar de vid** $\sigma(q_m)=0$ pe familii cu amplitudini egale și pe familia dirijată singulară $e_i = 1/(x_i D'(x_i))$.

**Prima operație lipsă:** un convertor reversibil direct, în loc ($\le 49$ qubiți auxiliari peste cei 840 de intrare), de la cele 70 de sindroame $S_0,\dots,S_{69}$ la frontiera comprimată pe subcorpul $\mathbb{F}_{2^6}$ de 728 de qubiți $(\widehat{D}_v, \widehat{N}_v, H_{98})$, fără a materializa simultan $D(X)$ (420 biți) și operatorul de partiționare $V(X)$ (încă 420 biți) și cu cost dus-întors strict sub `287.901` T (la $Q=889$).

**Statutul cifrelor:** **CERTIFIED** (exclusiv arhivă): `#76` $Q=889$, $325.266,923695$ T/shot, scor $306,231705418$B; subtotalul componentelor din `clean_sheet_290` este `220.377` T la $Q=877$ (cu $E_2,\dots,E_{35}$ oracol). **VERIFIED** în acest folder: toate identitățile algebrice, contraexemplele, rangurile și testele din [check.py](check.py) și [evidence.json](evidence.json) pe 93 de instanțe exacte peste $\mathrm{GF}(2^{12})$ (`0x1053`), `GUARD peak_RSS_bytes = 27.090.944` (`< 400.000.000`). **PROJECTED**: costurile în porți T și pragurile `< 290B` calculate cu $R_0 = 1,1912604648115832$ (nu s-a construit niciun circuit la nivel de porți, nu s-au testat semne HMR sau 100.000 de probe $w_k^2$).

---

## 1. Trei poduri algebrice exacte (VERIFIED)

Lucrăm peste $\mathbb{F} = \mathrm{GF}(2^{12}) \cong \mathbb{F}_2[z]/(z^{12}+z^6+z^4+z+1)$ (`0x1053`), cu momente $S_j = \sum_{x \in U} g_x x^j$ ($0 \le j < 70$, $|U|=k \le 35$, $g_x = x e_x \in \mathbb{F}^\times$), $D(X) = \prod_{x\in U}(X+x)$ și $N(X) = \sum_{x\in U} g_x D(X)/(X+x)$.

### Podul I · Bisecție duală pe urmă, bază Frobenius partajată (6 puteri) și selecția prefixului ordonat fără listă completă și fără GCD

Fie $\{\beta_0,\dots,\beta_{11}\}$ baza duală a bazei puterilor $\{1,2,\dots,2^{11}\}$ față de urma absolută $\mathrm{Tr}_{12/1}(z)=\sum_{i=0}^{11} z^{2^i}$. Atunci bitul numeric $m$ al fiecărui $x \in \mathbb{F}$ este identic $x_m = \mathrm{Tr}_{12/1}(\beta_m x)$ (**VERIFIED exhaustiv** pe toate $4.096$ elementele).

1. **Partajarea muncii Frobenius între toți cei 12 biți și toate nodurile.** Deoarece $X^1, X^2, X^4, X^8, X^{16}, X^{32}$ au deja grad $< 35$, toți cei 12 idempotenți de bit $e_m(X) = \mathrm{Tr}_{12/1}(\beta_m X) \bmod D(X) \in \mathcal{A} = \mathbb{F}[X]/(D(X))$ sunt combinații $\mathbb{F}_2$-liniare (0 T) ale monomurilor de grad $\le 32$ și ale doar **șase** polinoame Frobenius partajate $R_i(X) = X^{2^i} \bmod D(X)$ ($i=6,\dots,11$). Mai mult, $R_{11}(X)^2 \equiv X \pmod{D(X)}$ și $R_{11}(X) = D_{\text{even}}(X)/D_{\text{odd}}(X) \bmod D(X)$ coincide exact cu polinomul $L(X)$ din `clean_sheet_290/chair/DERIVATIVE.md`.
2. **Selecția prefixului de rădăcini ordonate fără listă completă, fără GCD și fără inversări.** În inelul $\mathcal{A}=\mathbb{F}[X]/(D(X))$, pornind de la $p_{12}=1$ (respectiv $0$ pentru $k=0$), iterăm de la bitul cel mai semnificativ $m=11$ la $0$:
   $$q_m = p_{m+1}(1 + e_m) \bmod D, \qquad b_m = \mathbf{1}[q_m = 0], \qquad p_m = q_m + b_m p_{m+1}.$$
   - Cazul de bucket stâng vid este detectat **exact** prin $q_m(X) \equiv 0$ (polinom nul).
   - La final, $(b_{11},\dots,b_0)$ este exact $a_1 = \min(U)$ (sau $0$ la $k=0$), iar $p_0(X) = D(X)/(D'(a_1)(X+a_1))$ este **idempotentul Lagrange exact al lui $a_1$**.
   - **Extracția etichetei $g_{a_1}$ fără inversare și fără derivata Forney:** aplicând funcționala de momente direct pe $p_0$:
     $$g_{a_1} = \sum_{j=0}^{k-1} (p_0)_j S_j, \qquad g_{a_1} a_1 = \sum_{j=0}^{k-1} (p_0)_j S_{j+1}.$$
   - Pentru următoarea rădăcină ordonată (prefix de lungime $t \le k$) actualizăm $P_{\text{rem}} \leftarrow P_{\text{rem}} + p_0$ (fără deflarea lui $D$ și refolosind aceleași $R_6\dots R_{11}$), sau păstrăm fratele drept $r_m = p_{m+1}+q_m$ într-un DFS partajat (exact $k-1 \le 34$ scindări netriviale).
3. **Bisecție reversibilă Trace-GCD cu conservarea etichetelor și a gradului.** Pentru varianta cu factorizare $D_0 = \gcd(D, e_m)$, $D_1 = D/D_0$, fracțiile simple $N_0 = N D_1^{-1} \bmod D_0$, $N_1 = N D_0^{-1} \bmod D_1$ conservă exact $\deg D_0 + \deg D_1 = k$ și $N/D = N_0/D_0 + N_1/D_1$, cu retur exact $D = D_0 D_1$, $N = N_0 D_1 + N_1 D_0$ (**VERIFIED** pe toate cele 93 de cazuri, cu restaurare bit-exactă a tuturor celor 70 de momente $S_0\dots S_{69}$).
4. **Contraexemplu exact la testul scalar de vid (VERIFIED).** Înlocuirea testului $q_m(X)\equiv 0$ cu testul scalar $\sigma(q_m)=\sum_j (q_m)_j S_j = 0$ **eșuează** determinist pe perechi cu amplitudini egale în $H_0$ (`scalar_test_counterexample`) și pe familia dirijată singulară $e_i = 1/(x_i D'(x_i))$ (`directed_singular_k=2,35`), unde $S_0=\dots=S_{k-2}=0$ anulează $\sigma(q_m)$ chiar pe bucket-uri nevide (`3/3` eșecuri confirmate în `check.py`).

### Podul II · Pliere aditivă Graeffe prin factori linearizați ($Y = X^2 + wX$) care păstrează etichetele și multiplicitățile

Pentru orice subspațiu 1D $W_1=\{0,w\}$ ($w\in\mathbb{F}^\times$), schimbarea de bază $D(X)=A(Y)+X B(Y)$, $N(X)=U_N(Y)+X V_N(Y)$ în $Y=X^2+wX$ este o aplicație $\mathbb{F}_2$-liniară inversabilă de **0 T** (în spiritul expansiunii Taylor pe polinoame de subspațiu, Gao–Mateer §II). Atunci:
$$\widetilde{D}(Y) := \prod_{x\in U}(Y + x^2 + wx) = D(X)D(X+w) = A(Y)^2 + w A(Y)B(Y) + Y B(Y)^2.$$
1. **Cost minim pe pas de pliere.** Pătrările $A^2, B^2$ costă **0 T** în caracteristică 2; rezultă **un singur produs polinomial** $A(Y)B(Y)$ de grad $17\times 17$ = `35` puncte de evaluare-interpolare $\times 42\text{ T} = \mathbf{1.470\text{ T}}$ pe sens (0 auxiliari la acumulare). Aplicată de 11 ori pe o bază a hiperplanului $H_0$, plierea produce exact $\widetilde{D}_{11}(Y_{11}) = Y_{11}^{k_0}(Y_{11}+c)^{k_1}$ (**VERIFIED** pe 32 de cazuri).
2. **Păstrarea exactă a multiplicităților și etichetelor fără anulare pe coliziuni.** Dacă $\{x, x+w\}\subseteq U$ colidează la același $y$, atunci $(Y+y)^2 \mid \widetilde{D}(Y)$ și exact $(Y+y)\mid \gcd(A,B)$; rădăcinile simple se recuperează printr-o singură împărțire $x=A(y)/B(y)$, iar cele colidate prin operatorul liniar Artin–Schreier de **0 T** $Q_\gamma(z)=\sum_{j=1}^{11}(\sum_{i=0}^{j-1}\gamma^{2^i})z^{2^j}$ ($\mathrm{Tr}(\gamma)=1$, $Q_\gamma(z)^2+Q_\gamma(z)=z+\gamma\mathrm{Tr}(z)$). Etichetele sunt conservate fără anulare (inclusiv când $g_x=g_{x+w}$!) de perechea $(\widetilde{N}_1, \widetilde{N}_0) = (U_N B + V_N A,\; U_N(A+wB)+Y V_N B)$, duală transformării inferior-triunghiulare inversabile de **0 T** a momentelor $(S_0,\dots,S_{2r-1}) \leftrightarrow (A_0,B_0,\dots,A_{r-1},B_{r-1})$ unde $A_m=\sum g_x (x^2+wx)^m$, $B_m=\sum g_x x(x^2+wx)^m$. **VERIFIED** pe cazul adversarial `adversarial_17coll_equal_g` ($k=35$, 17 perechi colidate cu $g_x=g_{x+1}$, deci $a_y=0$ pe toate 17, recuperare 100% exactă).
3. **Ecuația de depliere Artin–Schreier.** Pe $\widetilde{D}$ fără pătrate, $Z(Y)=A/B \bmod \widetilde{D}$ satisface $Z^2+wZ \equiv Y \pmod{\widetilde{D}}$, având soluția particulară explicită $Z_{\text{part}}(Y)=w Q_\gamma(Y/w^2)\bmod\widetilde{D}$ (întrucât $\mathrm{Tr}(y/w^2)=0$ pe toate rădăcinile lui $\widetilde{D}$) plus nucleul Berlekamp $K$ de dimensiune $k$ peste $\mathbb{F}_2$ (**VERIFIED**).

### Podul III · Partiționare surprinzătoare pe subcorpul $\mathbb{F}_{2^6}$ ($V(X)=X+(X^{64}\bmod D)$) și compresia unică la 728 de qubiți

Scriem $\mathbb{F}_{2^{12}} = \mathbb{F}_{2^6}[\theta]$ cu $\theta^{64}=\theta+1$, $\theta^2+\theta+c=0$ ($c\in\mathbb{F}_{2^6}$). Orice $x\in\mathbb{F}$ are forma unică $x=u+\theta v$ cu $u,v\in\mathbb{F}_{2^6}$ și $v = \mathrm{Tr}_{12/6}(x) = x + x^{64}$ (**VERIFIED exhaustiv** pe $4.096$ elemente). Schimbarea de bază $x \leftrightarrow (v,u)$ permută doar adresele clasice ale măștilor (0 T).
1. **Un singur rest Frobenius $R_6 = X^{64}\bmod D$.** Spre deosebire de urma absolută (care cere $R_6,\dots,R_{11}$), operatorul de partiționare $V(X)=X+(X^{64}\bmod D(X))$ nu necesită nicio pătrare densă $X^{128}\dots X^{2048}$. Mai mult, deoarece $64<69$, primele 6 momente ponderate cu urma relativă $\sum_{x\in U} g_x v_x x^j = S_{j+1}+S_{j+64}$ ($j=0,\dots,5$) sunt combinații liniare de **0 T** direct din intrare (**VERIFIED**).
2. **Inversare Newton în caracteristică 2 pentru $R_6$.** Dacă $f(t)=D^{\text{rev}}(t)$ și $g\cdot f\equiv 1\pmod{t^s}$, în caracteristică 2 pasul Newton se simplifică la un singur produs: $g_{2s} = g_s^2 \cdot f \bmod t^{2s}$ ($f\cdot(g^2 f)=(fg)^2\equiv 1\pmod{t^{2s}}$). Prin împărțire par/impar în $u=t^2$ și evaluare-interpolare, $R_6$ necesită doar `157` înmulțiri $\mathrm{GF}(2^{12})$ pe sens = `6.594` T (`13.188` T dus-întors, **VERIFIED** exactitatea inversării pe 20 de cazuri $k=35$).
3. **Teorema de compresie unică a subcorpului $\mathbb{F}_{2^6}$ (VERIFIED).** Deplasând fiecare factor $D_v(X)=\gcd(D(X), V(X)+v)$ la $\widehat{D}_v(U)=D_v(U+\theta v)$, închiderea multiplicativă a subcorpului $\mathbb{F}_{2^6}$ forțează **toți coeficienții** tuturor celor 64 de polinoame $\widehat{D}_v$ în $\mathbb{F}_{2^6}$ (6 biți/coeficient, **VERIFIED** 93/93 cazuri, inclusiv `clustered_single_gf64_coset` cu 63 de clase vide și un polinom de grad 35!). Comparativ cu toate subcorpurile $\mathbb{F}_{2^d} \subset \mathbb{F}_{2^{12}}$ și subspațiile ordinare $V_{12-\ell}$ (tabelul de mai jos), **$\mathbb{F}_{2^6}$ este unicul subcorp care comprimă frontiera cu markeri unari**: $35\times 6 + 98\text{ markeri} + 35\times 12 = \mathbf{728\text{ qubiți}}$ (`-112` qubiți sub 840, chiar sub frontiera de 731 qubiți din `SCAN.md`!).

---

## 2. Patru obstrucții cantitative riguroase (VERIFIED & PROJECTED)

### Obstrucția I · Bariera de grad-vs-codimensiune pe momente directe și grad boolean 420 (VERIFIED)

1. **Saturarea rangului Hankel.** Pentru orice polinom de subspațiu $s_m(X+c)$ de grad $d=2^m \le 64$, momentele filtrate de 0 T $\widetilde{S}_j = \sum g_x s_m(x+c) x^j$ ($0 \le j \le 69-d$) permit doar o matrice Hankel de ordin maxim $r = 35 - 2^{m-1}$. La $k=35$, rangul acestei matrice rămâne saturat la $r$ cât timp $|U \cap (c+W_m)| \le 2^{m-1}$ și scade abia la $\ge 2^{m-1}+1$ coincidențe (**VERIFIED** pentru toți $m=1,\dots,6$: ex. la $m=6$, $r=3$, rangul rămâne 3 de la 0 până la 32 de rădăcini în clasă și scade la 2 abia la 33!). Niciun filtru liniar de grad $<70$ nu poate izola un hiperplan ($2.048$ puncte) din cele 70 de momente.
2. **Grade booleene exacte.** Prin inversare Möbius pe o felie inversabilă de 70 de puncte (`BOUNDS.md` §4), orice bit al momentului tăiat $S_0^{(1)}$ are grad global $> 35$ în $S$. Pe felia liniară de 35 de puncte $x_1,\dots,x_{34}\in H_0\setminus\{0\}$, $x_{35}\in H_1$, atât bitul de vid $\mathbf{1}[U\cap H_0=\emptyset]$ cât și $\mathrm{MSB}(\min U)$ au **grad boolean exact $12\times 35 = 420$** (coeficientul monomului complet este $1^{34}\cdot 4095 \equiv 1 \pmod 2$), iar bitul 5 al cardinalului $k_0=|U\cap H_0|$ are grad $\ge 32\times 12 = \mathbf{384}$ (**VERIFIED** în `check.py`).

### Obstrucția II · Explozia de lățime (bucket-uri vide, pliere ne-inversabilă, operator activ $Q\ge 1.260$)

| Partiție (frontieră împachetată) | $\mathrm{rank}_{\mathbb{F}_2}(V\cdot V)$ (VERIFIED) | Biți $D$ (cel mai rău caz $d_b=35$) | Markeri unari / comp. min. | $Q$ total unar / min. | $\Delta Q$ vs 840 |
|---|---:|---:|---:|---:|---:|
| Subspațiu $V_{11}$ ($\ell=1, M=2$) | 12 | 419 | 36 / 10 | 875 / 849 | +35 / +9 |
| Subspațiu $V_8$ ($\ell=4, M=16$) | 12 | 416 | 50 / 43 | 886 / 879 | +46 / +39 |
| Subspațiu $V_7$ ($\ell=5, M=32$) | 12 | 415 | 66 / 64 | **901 / 899** | **+61 / +59** |
| **Subcorp $\mathbb{F}_{2^6}$ ($d=6, M=64$)** | **6** | **210** | **98 / 90** | **728 / 720** | **−112 / −120** |
| Subcorp $\mathbb{F}_{2^4}$ ($d=4, M=256$) | 4 | 140 | 290 / 151 | 850 / 711 | +10 / −129 |
| Subcorp $\mathbb{F}_{2^3}$ ($d=3, M=512$) | 3 | 105 | 546 / 184 | 1.071 / 709 | +231 / −131 |

- **Subspații care nu sunt subcorpuri ($\ell=1\dots 5$):** pentru $V_7$ (și chiar pentru $V_6$ numeric, unde $\mathrm{rank}(V_6\cdot V_6)=11$), $e_2,\dots,e_{35}$ nu se comprimă; la $\ell=5$, chiar și codificarea optimă a compoziției $(d_0,\dots,d_{31})$ cere 64 de biți $\implies Q \ge 899 > 889$ (**OBSTRUAT**). Bucket-urile neîmpachetate de capacitate fixă 35 cer $1.680$ qubiți chiar la o singură bisecție ($\ell=1$).
- **Plierea Graeffe (Podul II):** $D \mapsto \widetilde{D}$ este $2^k$-la-1 (pierde până la 35 biți/pas), dar $\widetilde{D}$ economisește doar 1 bit în coeficienți (`graeffe_e2_values_rank12_verified = true`, $e_2$ are rang 12!). Păstrarea istoricului $D_0,\dots,D_{10}$ urcă lățimea la $840 + 11\times 420 = 5.460$ qubiți, iar ștergerea lui $D_0$ înainte de factorizarea lui $\widetilde{D}_1$ cere rezolvarea nucleului Berlekamp $K$ ($420\times 420$ peste $\mathbb{F}_2$).
- **Lățimea operatorului activ (Podurile I și III):** chiar pentru frontiera $\mathbb{F}_{2^6}$ de 728 qubiți, calcularea lui $V(X)=X+(X^{64}\bmod D)$ sau a oricărui idempotent $e_m(X)$ și executarea lui $\gcd(D, V+v)$ necesită păstrarea unui polinom de 420 qubiți simultan cu starea vie $(D,N)$ de 840 qubiți $\implies$ **$Q_{\text{vârf}} \ge 1.260$** (pentru Podul I cu istoric reversibil de cale $p_{11}\dots p_1$, $Q \ge 5.460$). La $Q=1.260$, pragul `< 290B` scade la **$T_{\max}(1260) = 153.338,14$ T** (**PROJECTED**), deja sub jumătate din `#76`.

### Obstrucția III · Contabilitatea ne-suprapusă de porți T (pregătire + tăiere + retur + bucket-uri vide)

| Componentă / Scenariu (fără scăderi de suprapuneri, ambele sensuri) | $Q$ minim | Cost T (**PROJECTED**, cu `42 T/mul12`) | Buget maxim `< 290B` la acel $Q$ | Verdict |
|---|---:|---:|---:|---|
| `#76` (`S1+Term+S2+S3`) + $R_6$ Newton char-2 + fază (`20.125`) — **fără niciun GCD** | $\ge 889$ ($\ge 1.260$ real) | $281.510 + 13.188 + 20.125 = \mathbf{314.823}$ | $308.026,26$ ($153.338$ la $Q=1.260$) | **EȘEC** (`+6.797` T înainte de GCD) |
| Podul I · Pregătire 6 puteri $R_6\dots R_{11}$ (dus-întors) | $\ge 1.260$ | **71.148** (doar pregătire!) | $153.338$ | Eșec cu selecție |
| Podul I · 1 rădăcină ($a_1$, 12 pași inel deg 35, dus-întors + $R_6\dots R_{11}$) | $\ge 1.260$ | **279.804** | $153.338$ | **EȘEC** ($1,8\times$ peste) |
| Podul I · 35 rădăcini (34 scindări DFS ideale, ignorând cei 223 pași vizi!) | $\ge 1.260$ | **662.340** | $153.338$ | **EȘEC** ($4,3\times$ peste) |
| Asimetria merge vs split: arbore echilibrat de subproduse $(x_i,g_i)\to(D,N)$ | 840+ | `543` mul12 = **22.806** (1 sens) vs shear `97.104` | — | **VERIFIED** 4,26× mai ieftin doar la retur |

Observăm și costul real al **bucket-urilor vide** pe lotul testat: în DFS-ul partajat pe inelul de idempotenți au apărut până la **223** de pași cu copil vid (față de 34 scindări netriviale), iar în bisecția Trace-GCD până la **89** de pași vizi (`max_empty_steps_gcd = 89`). Într-un circuit cuantic oblivious (fără ramificare clasică după date), niciun pas vid nu poate fi sărit gratuit.

De asemenea, deși îmbinarea echilibrată pe arbore de subproduse (`eval_interp_merge`, **VERIFIED** exact `543` înmulțiri $\mathrm{GF}(2^{12})$ = `22.806` T pe sens) este de $4,26\times$ mai ieftină decât `shear` secvențial (`2.312` mul12 = `97.104` T pe sens), reversibilitatea unitară nu permite înlocuirea sensului greu (tăierea din $S$) prin sensul ușor (îmbinarea din $(x_i,g_i)$): pentru a șterge $(x_i,g_i)$ la retur trebuie inversat tot decodorul direct.

---

## 3. Domeniul verificărilor și reproducere

Scriptul autonom [check.py](check.py) (Apache-2.0, exclusiv bibliotecă standard Python) a fost rulat prin `python -I -B ..\guard.py check.py` (via `pwsh` pentru `CUDA_VISIBLE_DEVICES=""`), încheind cu cod 0, `GUARD peak_RSS_bytes = 27.090.944` (`~25,8 MiB`) și `time_s = 181.258`, salvând dovada în [evidence.json](evidence.json):
- **VERIFIED exhaustiv ($4.096$ elemente):** baza duală $\mathrm{Tr}_{12/1}(\beta_m x) = (x \gg m)\&1$, turnul $\mathbb{F}_{2^{12}}=\mathbb{F}_{2^6}[\theta]$, solverul Artin–Schreier $Q_\gamma$, închiderea subcorpului $\mathbb{F}_{2^6}$ și rangurile biliniare $\mathrm{rank}_{\mathbb{F}_2}(V_{12-\ell}\cdot V_{12-\ell})$.
- **VERIFIED pe 93 de instanțe exacte:** $k=0$, $k=1$ (extreme + aleator), **toate 35** instanțele dirijate singulare $e_i=1/(x_i D'(x_i))$ cu primii $k-1$ minori Hankel principali nuli, clusterizare extremă `[1..35]`, clusterizare de grad 35 într-o singură clasă $\mathbb{F}_{2^6}$ (63 clase vide), test adversarial cu 17 coliziuni și amplitudini egale $g_x=g_{x+1}$ ($a_y=0$ pe toate 17), contraexemplu explicit la testul scalar de vid, și 50 de suporturi aleatoare ($k\in[2,35]$, dintre care 20 cu $k=35$).
- **Nu s-a verificat** (necesar doar dacă apare un convertor direct $\le 49$ auxiliari): sinteza la nivel de porți, coeficienții HMR, vârful fizic global și lotul de $\ge 100.000$ probe după $w_k^2$.

---

## 4. Surse matematice primare consultate

Detaliile complete și adâncimea exactă de consultare (`search_summary` / `abstract`, obținute prin instrumentul web de căutare, fără pretenție de lectură integrală PDF) sunt consemnate în [SOURCES.json](SOURCES.json):
- E. R. Berlekamp (1970), *Factoring polynomials over large finite fields*, Math. Comp. 24(111):713–735, §§4–5 — https://doi.org/10.1090/S0025-5718-1970-0276200-X
- P. C. van Oorschot, S. A. Vanstone (1989), *A geometric approach to root finding in $\mathrm{GF}(q^m)$*, IEEE Trans. Inf. Theory 35(2):444–453, §§II–IV — https://doi.org/10.1109/18.32128
- J. von zur Gathen, V. Shoup (1992), *Computing Frobenius maps and factoring polynomials*, Comput. Complexity 2(3):187–224, §§2–3 — https://doi.org/10.1007/BF01272074
- S. V. Fedorenko, P. V. Trifonov (2002/2006), *Finding roots of polynomials over finite fields*, IEEE Trans. Commun. 50(11):1709–1711 — https://arxiv.org/abs/cs/0606035
- A. Bostan, P. Flajolet, B. Salvy, É. Schost (2006), *Fast computation of special resultants*, J. Symb. Comput. 41(1):1–29 — https://hal.science/inria-00000960
- S. Gao, T. Mateer (2010), *Additive Fast Fourier Transforms over Finite Fields*, IEEE Trans. Inf. Theory 56(12):6265–6272, §§II–III — https://doi.org/10.1109/TIT.2010.2079016
- D. J. Bernstein, T. Chou, P. Schwabe (2013/2015), *McBits: fast constant-time code-based cryptography*, §3 — https://eprint.iacr.org/2015/610
- S.-J. Lin, W.-H. Chung, Y. S. Han (2014), *Novel Polynomial Basis and Its Application to Reed-Solomon Erasure Codes*, §II-B — https://arxiv.org/abs/1404.3458
- W.-D. Li, M.-S. Chen, P.-C. Kuo, C.-M. Cheng, B.-Y. Yang (2018), *Frobenius Additive Fast Fourier Transform*, ISSAC '18, §§2–3 — https://arxiv.org/abs/1802.03932
- Google VQCC (2026), *Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI*, §III.2, ec. (38)–(43) — https://arxiv.org/abs/2610.23832
