<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul DQI 6 · `gemini_group` · Recombinarea grupată a polinoamelor duale pe 35 de sloturi: planuri fixe, tensori, preț de control și obstrucții

## Verdict executiv

**Rezultat mixt, cu obstrucție structurală dovedită pentru recombinarea oarbă pe 12 niveluri fără buffer dens, plus două metode fixe verificate algebric și o primitivă de control verificată la nivel de biți + HMR.**

1. **Obstrucția principală (lățime, reversibilitate și buget la $Q=876$).** Recombinarea simultană a tuturor perechilor de frați $(L_i+\varepsilon U_i)(R_i+\varepsilon V_i)=D_i+\varepsilon N_i \pmod{\varepsilon^2}$ pe 35 de sloturi ($840$ fire de date, $851$ cu antetul R5; rămân doar $25\text{–}36$ fire curate la $Q=876$) **nu poate fi realizată în loc fără buffer dens exclusiv prin multiplicare/interpolare polinomială**, și **niciun plan fix orb nivel-cu-nivel peste arborele diadic pe 12 niveluri nu încape în bugetul de `317.236,43 T` în ambele sensuri**:
   - **Obstrucția I (neinjectivitate și spațiu, `VERIFIED` prin martori).** Harta polinomială nerestricționată $(L,U,R,V)\mapsto(D,N)$ nu este injectivă (fibră de mărime $4.096$ la rădăcină comună și coliziune de interschimbare $(L,U)\leftrightarrow(R,V)$). Fără apelul la promisiunea bitului de urmă (adică fără un circuit reversibil de scindare `SPLIT` în sens invers), orice circuit reversibil cere **buffer dens** ($+420$ până la $+840$ fire de ieșire, plus tampon local de evaluare $\ge 3\cdot 24 K_I$ fire, adică vârf $\ge 1.680 \gg 876$). Măsurarea HMR la `0 T` (fază Clifford/CZ) nu o poate ocoli: chiar la $r=2$ ($D=X^2+sX+p$, $\mathrm{bit}_{11}(s)=1$), toți cei $11$ biți ai rădăcinii din stânga $a(s,p)$ sunt liniar independenți modulo toate cele $301$ monoame de grad binar $\le 2$ în $(s,p)$ (`rang = 277`, `rang augmentat = 288`, `0` combinații nenule de grad $\le 2$).
   - **Obstrucția II (compromis spațiu–control $O(S\log S)$ vs $\Theta(S^2)$).** Fără un buffer de mascare de lungime $K_I$ cuvinte duale ($24 K_I$ fire), masca cuantică $\mu_{I,u}$ trebuie reaplicată la fiecare punct de evaluare, urcând controlul de la $O(S\log S)$ la $\Theta(S^2)$ (`~38.400 T/nivel` în arborele diadic, sau `>120.000 T/nivel` în interpolarea Newton în 34 de sloturi).
   - **Obstrucția III (buget global pe 12 niveluri, `PROJECTED`).** Chiar și cu buffer dens nelimitat și contorizând **exclusiv** multiplicările de corp (`0 T` pentru control, deplasări, `SPLIT`, împachetare, fază și `H`), planul fix hibrid pe arbore diadic (secvențial la $h\le 3$ + arbore diadic trunchiat pe fereastră la $h\ge 4$) costă **`1.294` puncte duale = `3.882` produse de corp = `163.044 T`/sens** (sau `1.345` puncte ciclice = `169.470 T`/sens), adică **`326.088 T` în ambele sensuri > `317.236,43 T`**. Chiar și plafonul armonic sortat după mărime (`801` puncte brute / `910` ciclice) costă `201.852 T` / `229.320 T` în ambele sensuri *înainte* de rețelele de rutare cuantică (Beneš, `~8.976 T`/nivel), control, `SPLIT`, fază și `H`.
2. **Rezultate constructive verificate (algebră, tensori și primitivă de control HMR).**
   - **Identitate ciclică exactă la nivelul $h=1$ modulo $(X^{35}+1,\varepsilon^2)$** (`35 | 4095`, `DFT/IDFT` pur Clifford `0 T`, exact $35$ puncte duale = `105` produse de corp = `4.410 T`), cu rotație ciclotomică pe doar **5 coseturi Frobenius** nenule (`2.836 T` față de `4.896 T` pentru barrel-shift pe 6 biți, economie `42,08%`) și identitatea binară de mască-treaptă $\mathbf{1}[u<t] = (u\bmod 2)\oplus((u-t)\bmod 35\bmod 2)\oplus(t\bmod 2)$.
   - **Arbore diadic ciclic trunchiat pe fereastră $\mathcal{T}_{35}$** pentru toate cele 12 niveluri (`34` tăieturi fixe, `147` puncte brute la lățime maximă, reduse prin **lema de anulare a zerourilor de umplere** a Părintelui 0 la $W_h=\min(35,2^{13-h})$, cu Părintele 0 identitate pură la $h=12$, `0` porți!). Verificat exact pe **254 cazuri reale DQI $\times$ 12 niveluri = `3.048` tranziții de nivel** (`0` erori).
   - **Interpolare Newton segmentată în loc pe 34 de sloturi** (`376` puncte duale pe 12 niveluri = `47.376 T` aritmetică, dar control $\Theta(S^2)$), verificată exact pe toate cele `154` cazuri dirijate $\times$ 12 niveluri = `1.848` tranziții (`0` erori).
   - **Factorizare exactă în loc pentru numărător** $N=UR+VL$ cu $(L,R)$ fixe (`3.438` noduri reale verificate, `0` erori): forfecare $U\leftarrow U+\lfloor VL/R\rfloor$ + înmulțire modulară inversabilă $V\leftarrow VL\bmod R$ + forfecare și Toeplitz unitriunghiular $N=U'R+V'$.
   - **Primitivă reutilizabilă verificată la nivel de biți + HMR (`Suite 4`):** multiplicator controlat cu constantă $Z\mapsto c^b Z$ peste $\mathrm{GF}(2^{12})$ în exact **`12 T`** (`12 CSWAP` + `12 HMR` plătite exclusiv cu `Z`/`CZ` la **`0 T`**, `12` fire auxiliare curate), verificat exhaustiv pe `40.960` stări (`491.520` biți HMR, `0` erori).

**Etichete de statut:**
- **CERTIFIED:** exclusiv arhiva oficială `#76` (`Q=889`, `306,231705418 B`, `0/307.200` erori). Nu s-a construit binarul, nu s-a citit/scris `.kmb`, nu s-a rulat verificatorul.
- **VERIFIED (dovezi limitate):** [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_group/check.py) rulat prin `python -I -B ..\guard.py check.py` ([receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_06/gemini_group/receipt.json), `17,629 s`, `GUARD peak_RSS_bytes = 69.562.368 < 400.000.000`, `0` erori): probe algebrice/tensoriale pe `254` intrări DQI (`40` dirijate comune + `114` dirijate noi + `100` ponderate $w_k^2$, amprentă `0b25d7868bc2f0893975d1f3c37b3500cbf125b37b73c4ecbbba1e3d083ec145`), plus verificare exhaustivă la nivel de biți și semne HMR pentru multiplicatorul controlat de `12 T` (`491.520` verificări HMR) și rotația în loc (`5.950` cazuri). **Nu** reprezintă o simulare la nivel de porți pe `102.400` probe și nu implică un scor competitiv.
- **PROJECTED:** bilanțurile de cost `T` pe 12 niveluri (aritmetică, control, rutare) și comparația cu pragul R5 de `317.236,432078 T` la `Q=876`.

---

## 1. Tensorii biliniari ai recombinării duale și limite exacte per nod / per nivel

Fie $\mathbb{F}=\mathrm{GF}(2^{12})$ (modul `0x1053`) și algebra numerelor duale $\mathbb{A}=\mathbb{F}[\varepsilon]/(\varepsilon^2)$. Pentru o pereche activă de frați de grade $m,n\ge 1$ ($r=m+n$), scriem $L(X)=X^m+\tilde L(X)$ ($\deg\tilde L<m$), $R(X)=X^n+\tilde R(X)$ ($\deg\tilde R<n$), $\deg U<m$, $\deg V<n$. Recombinarea $(L+\varepsilon U)(R+\varepsilon V)=D+\varepsilon N \pmod{\varepsilon^2}$ se descompune exact în:
$$D - X^r = \underbrace{X^n \tilde L + X^m \tilde R}_{\text{liniar (monic)}} + \underbrace{\tilde L \tilde R}_{\deg\le r-2}, \qquad N = \underbrace{X^n U + X^m V}_{\text{liniar (monic)}} + \underbrace{U \tilde R + V \tilde L}_{\deg\le r-2}.$$
Partea liniară $X^m(\tilde R+\varepsilon V)$ se află **deja la poziția finală** $[t,e)$ în tabloul de 35 de sloturi; numai $X^n(\tilde L+\varepsilon U)$ se deplasează la dreapta cu $n$ sloturi. Partea neliniară este tensorul biliniar
$$\Phi_{m,n} = T_{\mathrm{poly}}(m,n) \otimes_{\mathbb{F}} T_{\mathrm{dual}} : \mathbb{A}[X]_{<m}\times \mathbb{A}[X]_{<n} \longrightarrow \mathbb{A}[X]_{<m+n-1}.$$

### Teorema 1 (Rangul biliniar al algebrelor $\mathcal{A}_K$, al lui $\Phi_{m,n}$ și al sumelor directe)

1. **Rangul exact al algebrei ambiante $\mathcal{A}_K = \mathbb{F}[X,\varepsilon]/(X^K+1,\varepsilon^2)$ ($K\mid 4095$).** Deoarece $4095 = 3^2\cdot 5\cdot 7\cdot 13$, polinomul $X^K+1$ scindează complet în $K$ factori liniari distincți peste $\mathbb{F}_{2^{12}}$, deci prin teorema chineză a resturilor $\mathcal{A}_K \cong \prod_{j=0}^{K-1} \mathbb{A}$. Avem $\dim_{\mathbb{F}}\mathcal{A}_K = 2K$ și exact $t=K$ ideale maximale. Prin **limita Alder–Strassen (1981)** ($R(\mathcal{A}) \ge 2\dim\mathcal{A}-t$) și evaluarea în cele $K$ rădăcini ale unității (3 produse de corp per punct: $\tilde L\tilde R$, $U\tilde R$, $V\tilde L$), rezultă exact:
   $$R_{\mathbb{F}}(\mathcal{A}_K) = 2(2K) - K = 3K,$$
   iar $\mathcal{A}_K$ este o **algebră de rang minimal** (Alder–Strassen 1981; Bläser 2006), cu aditivitate exactă la sume directe: $R_{\mathbb{F}}\!\left(\bigoplus_i \mathcal{A}_{k_i}\right)=\sum_i 3k_i$.
2. **Mărginiri pentru tensorul netruncheat $\Phi_{m,n}$ (demonstrație proprie prin substituție în două etape).**
   - *Limită superioară:* $R_{\mathbb{F}}(\Phi_{m,n}) \le 3(m+n-1) = 3(r-1)$ prin interpolare Lagrange în $r-1$ puncte distincte din $\mathbb{F}_{2^{12}}$.
   - *Limită inferioară:* Pentru orice descompunere de rang $R$ a lui $\Phi_{m,n}$: (a) proiectarea spațiului de ieșire de-a lungul celor $m+n-1$ produse care generează $D_0=\tilde L\tilde R$ anulează $m+n-1$ produse, lăsând o hartă $U\tilde R + V\tilde L - M(\tilde L\tilde R)$; (b) rezolvarea liniară a $n$ forme independente în $V$ ca $V = K\tilde R$ anulează încă $n$ produse; (c) la $\tilde L=0$, produsele rămase calculează încă produsul polinomial complet $U\tilde R$, care are rang exact $m+n-1$ (Winograd 1977). Prin simetrie între $m$ și $n$:
     $$2(m+n-1) + \max(m,n) \;\le\; R_{\mathbb{F}}(\Phi_{m,n}) \;\le\; 3(m+n-1).$$
   - Pentru $\min(m,n)=1$, limita este **exactă**: $R_{\mathbb{F}}(\Phi_{m,1}) = 3m = 3(r-1)$ (confirmat și de teorema fasciculelor de matrice a lui JáJá 1979, unde fasciculul $\lambda I_{2m}+\mu(J_2(0)^{\oplus m})$ are $m$ factori invarianți nepătrați-liberi $\lambda^2$). Pentru $m=n=2$ rămâne un interval îngust $8\le R_{\mathbb{F}}(\Phi_{2,2})\le 9$ (căutările exploratorii ALS regularizate peste $\mathbb{R}$ și flip-graph peste $\mathbb{F}_2$ nu au găsit rang $8$; exactitatea $8$ vs $9$ pentru $m,n\ge 2$ rămâne o problemă deschisă în afara algebrei ambiante).
3. **De ce pragul `43.092 T` (`342` puncte) din R5 nu poate fi atins de un plan fix nivel-cu-nivel.** În R5 (`TREE.md` §5), `342` este maximul pe o *singură* intrare a sumei $\sum_{h=1}^{12}\sum_{i\text{ activ}}(r_{h,i}-1)$ (presupunând ramificare clasică după grade). Într-un plan cuantic fix nivel-cu-nivel (fără ramificare clasică), fiecare nivel $h$ trebuie dimensionat pentru **cel mai defavorabil** profil activ de la acel nivel. Chiar și după eliminarea completă a zerourilor de umplere ale Părintelui 0 (Lema 2 de mai jos, lățime activă $\le W_h=\min(35,2^{13-h})$), suma maximelor per nivel este:
   $$\sum_{h=1}^{12} M_{\mathrm{nz}}(h) = 7\cdot 34 + 33 + 32 + 30 + 26 + 17 = \mathbf{376\text{ puncte duale}} \quad (1.128\text{ produse} = 47.376\text{ T/sens}),$$
   iar limita inferioară prin substituție în două etape pe aceleași partiții (fără niciun cost de control sau rutare) este `967` produse de corp (`40.614 T/sens`, `81.228 T` dus–întors).

---

## 2. Metode comune pe 35 de sloturi fără acces clasic la grade

### Lema 2 (Anularea umplerii Părintelui 0 și lățimea activă $W_h$)
La adâncimea $h\in\{1,\dots,12\}$, toate zerourile de umplere $X^z$ ($z=35-k$) intră exclusiv în copilul stâng $L_0$ al Părintelui 0 ($\mathrm{id}=0$, situat mereu în prefixul $[0,e_0)$). Cum $L_0(X)=X^z \hat L_0(X)$ și $U_0(X)=X^z \hat U_0(X)$ cu $\deg\hat L_0\le 2^{12-h}-1$ și $\deg R_0\le 2^{12-h}$, sloturile $[0,z)$ sunt identic nule în $(L_0,U_0)$ și rămân nule în $(D_0,N_0)=X^z(\hat L_0+\varepsilon\hat U_0)(R_0+\varepsilon V_0)$. În consecință:
- **Orice** pereche activă de frați de la nivelul $h$ (inclusiv Părintele 0!) are suport biliniar nenul de lungime cel mult **$W_h = \min(35, 2^{13-h})$**.
- La $h=12$, $\hat L_0 = 1, \hat U_0 = 0$, iar $X^z(R_0+\varepsilon V_0)$ se află deja la pozițiile $[z,e_0)$: **Părintele 0 la $h=12$ este identitatea pură pe tabloul de 35 de sloturi (`0` porți)** (verificat pe toate `36` cazurile cu Părinte 0 activ la $h=12$ din cohortă).

### Metoda A · Convoluție ciclică duală exactă la nivelul $h=1$ modulo $(X^{35}+1,\varepsilon^2)$

La $h=1$ există un singur părinte (tăietura cuantică $t\in\{0,\dots,35\}$). Deoarece $35\mid 4095$ și $35\equiv 1\pmod 2$, $\zeta=\gamma^{117}\in\mathbb{F}_{2^{12}}$ este rădăcină primitivă de ordin $35$, iar $\mathrm{DFT}_{35}$ / $\mathrm{IDFT}_{35}$ sunt **pur Clifford (`0 T`)**. Definim $A(X)+\varepsilon U_A(X) = \sum_{u=0}^{t-1}(D_c[u]+\varepsilon N_c[u])X^u$ și $B(X)+\varepsilon V_B(X) = \sum_{v=t}^{34}(D_c[v]+\varepsilon N_c[v])X^v$. Pentru **toți** $t\in\{0,\dots,35\}$ (inclusiv $t=0$ și $t=35$):
$$1 + \tilde D(X) + \varepsilon N(X) \;\equiv\; \Big(1 + X^{-t}\big(A(X)+\varepsilon U_A(X)\big)\Big)\Big(1 + B(X)+\varepsilon V_B(X)\Big) \pmod{X^{35}+1,\; \varepsilon^2}.$$
- **Verificare:** `254/254` cazuri reale DQI, `0` erori. Include automat deplasarea liniară monică $X^{35-t}\tilde L + X^t\tilde R$.
- **Identitate de mască-treaptă în caracteristica 2** (verificată exhaustiv pe $35\times 36 = 1.260$ perechi):
  $$\mathbf{1}[u < t] = (u\bmod 2) \oplus ((u-t)\bmod 35\bmod 2) \oplus (t\bmod 2).$$
- **Reducerea costului de deplasare $X^{-t}$ prin coseturi Frobenius (primitivă verificată la nivel de biți + HMR):**
  În domeniul $\mathrm{DFT}_{35}$, deplasarea $X^{-t}$ înmulțește frecvența $j$ cu $\omega_j(t)=\zeta^{-jt}$. Grupul $\mathbb{Z}_{35}$ se descompune în `{0}` și doar **5 coseturi 2-ciclotomice** de mărimi `[12, 12, 3, 4, 3]` (lideri `1, 3, 5, 7, 15`). Deoarece ridicarea la pătrat $x\mapsto x^2$ este Clifford (`0 T`), toate cele `34` constante $\omega_j(t)$ rezultă din doar 4 valori de bază (`<= 100 T`).
  - Pe cele `24` frecvențe din coseturile de mărime `12`, aplicăm înmulțirea în loc $\widehat A[j]\mapsto \omega_j \widehat A[j]$ (`42 T`, `12` auxiliare curate + `SWAP` + `HMR` cu fază biliniară `tmp = w_{35-j} * A_new` la **`0 T`**!).
  - Pe cele `10` frecvențe din coseturile de mărime `3` și `4` (dependente doar de $t\bmod 7$ sau $t\bmod 5$, câte 3 biți), aplicăm de 3 ori **multiplicatorul controlat cu constantă de `12 T`** (Secțiunea 4).
  - **Total rotație $X^{-t}$ pe $(A, U_A)$ (un sens, cu buffer):** $100 + 24\cdot 84 + 10\cdot 72 = \mathbf{2.836\text{ T}}$, cu **`42,08%` mai ieftin** decât un barrel-shift pe 6 biți în domeniul timpului (`6 × 34 × 24 = 4.896 T`). Adăugând `35×3×42 = 4.410 T` aritmetică, `840 T` copiere mascată a lui $A$ (eliberare HMR la `0 T`) și `<=34 T` decodare unară a lui $t$, un apel `h=1` cu buffer costă **`~8.120 T` dus** (dar cere buffer dens, vezi Secțiunea 3).

### Metoda B · Arborele diadic ciclic trunchiat pe fereastră $\mathcal{T}_{35}$ (toate cele 12 niveluri, fără rutare de noduri)

Construim arborele binar fix $\mathcal{T}_{35}$ peste $[0,35)$ prin divizări la mijloc $M=a+\lfloor(b-a)/2\rfloor$ (`34` noduri interne $I=[a,b)$ de lungime $L=b-a$, exact recurența $T(35)=\sum_I(L-1)=147$ din `triangular.py`).
- **Proprietate de unicitate și trunchiere:** Orice pereche de sloturi $(u,v)$ din aceeași pereche activă ($u\in[s_{\mathrm{nz}},t)$, $v\in[t,e)$) are un unic strămoș comun minim $I=[a,b)\in\mathcal{T}_{35}$ cu $u<M\le v$. Reciproc, la fiecare nod fix $I$, **cel mult o singură** pereche activă $i^*(I)$ are suportul nenul traversând $M$.
- **Lema de anvelopă ciclică:** Pentru orice pereche traversând $M$ de lățime nenulă $\le W_h$, suma $u+v$ acoperă cel mult $\min(L-1, W_h-1)$ grade consecutive, iar ieșirea $w=u+v-t_{i^*}$ cade strict în $[a,b-1]$. Prin urmare, convoluția duală ciclică modulo $(X^{K_I}+1,\varepsilon^2)$ cu $K_I=\min\{d\mid 4095 : d\ge \min(L-1, W_h-1)\}$ are **zero coliziuni de împachetare**:
  $$\sum_{I\in\mathcal{T}_{35}} \mathrm{shift}_{-t_{i^*(I)}}\!\Big(A_I(X) B_I(X) \bmod (X^{K_I}+1,\varepsilon^2)\Big) \;=\; \bigoplus_{i\text{ activ}} \Phi_{m_i^{\mathrm{nz}}, n_i}(\tilde L_i^{\mathrm{nz}}, U_i^{\mathrm{nz}}; \tilde R_i, V_i).$$
- **Verificare:** `254` intrări reale DQI $\times$ `12` niveluri = **`3.048` tranziții de nivel, `0` erori** (inclusiv toate cele `154` cazuri dirijate și `100` ponderate $w_k^2$).

### Metoda C · Interpolare Newton segmentată în loc pe 34 de sloturi (minim de produse, control $\Theta(S^2)$)

Fie $\alpha_0,\dots,\alpha_{33}\in\mathbb{F}_{2^{12}}$ puncte publice fixe. Fiecărei perechi active de suport nenul $[s_{\mathrm{nz}},e)$ îi atribuim direct sloturile contigue $[s_{\mathrm{nz}}, e-1)$ (`<= 34` sloturi în total pe nivel, exact `3` produse de corp per slot). Interpolarea tuturor segmentelor simultan folosește două baleiaje în loc condiționate doar pe predicatele binare $\mathrm{same\_seg}(i,j)$ și constante **clasice**:
1. *Diferențe divizate:* pentru $k=1\dots W_h-2$ și $j=33\dots k$, dacă $\mathrm{same\_seg}(j-k,j)$, atunci $y[j]\leftarrow (y[j]\oplus y[j-1])(\alpha_j\oplus\alpha_{j-k})^{-1}$.
2. *Bază Newton $\to$ monomială:* pentru $r=32\dots 0$ și $j=r\dots \min(32, r+W_h-3)$, dacă $\mathrm{same\_seg}(r, j+1)$, atunci $y[j]\leftarrow y[j]\oplus \alpha_r y[j+1]$.

Verificat exact pe `154 × 12 = 1.848` tranziții (`0` erori). Atinge `376` puncte duale (`47.376 T` aritmetică pe 12 niveluri), dar prețul de control este $\Theta(S\cdot W_h)$ operații controlate pe 24 biți (`>120.000 T` la un singur nivel superficial $W_h=35$ incluzând evaluarea).

### Tabel comparativ pe toate cele 12 niveluri (aritmetică pură, 1 sens, fără control / rutare / `SPLIT` / `H`)

| Nivel $h$ | $W_h$ | Max cunoscut $\sum(r_i^{\mathrm{nz}}-1)$ | $\mathcal{T}_{35}$ brut (pct) | $\mathcal{T}_{35}$ ciclic DP (pct) | Hibrid ($h\le 3$ secv. + DP) ciclic | Armonic sortat brut / ciclic |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35 | 34 | 34 | 35 | 35 | 34 / 35 |
| 2 | 35 | 34 | 147 | 154 | 70 | 50 / 56 |
| 3 | 35 | 34 | 147 | 154 | 140 | 67 / 76 |
| 4..7 (×4) | 35 | 34 | 147 | 154 | 154 | 84..96 / 96..111 |
| 8 | 32 | 33 | 144 | 154 | 154 | 93 / 111 |
| 9 | 16 | 32 | 125 | 128 | 128 | 76 / 85 |
| 10 | 8 | 30 | 98 | 100 | 100 | 57 / 63 |
| 11 | 4 | 26 | 67 | 68 | 68 | 36 / 39 |
| 12 | 2 | 17 | 34 | 34 | 34 | 17 / 17 |
| **Total 12 niv. (pct)** | — | **376** | **1.384** | **1.443** | **1.345** (`1.294` brut) | **801 / 910** |
| **Produse de corp (×3)** | — | **1.128** | **4.152** | **4.329** | **4.035** (`3.882` brut) | **2.403 / 2.730** |
| **Aritmetică T (1 sens, ×42)** | — | **47.376** | **174.384** | **181.818** | **169.470** (`163.044` brut) | **100.926 / 114.660** |
| **Aritmetică T (ambele sensuri)** | — | **94.752** | **348.768** | **363.636** | **338.940** (`326.088` brut) | **201.852 / 229.320** |

*(Referință R5 cu grade clasice cunoscute: `342` pct = `1.026` produse = `43.092 T`/sens. Plafon 290B la $Q=876$ cu zero erori: **`317.236,432078 T`** total pe tot circuitul.)*

---

## 3. Obstrucții dovedite (spațiu fără buffer dens, control, HMR și buget)

1. **Obstrucția I · Imposibilitatea recombinării în loc fără buffer dens și fără `SPLIT`.**
   - Pe polinoame generale $(L,U,R,V)$, harta $(L,U,R,V)\mapsto(D,N)$ nu este injectivă: la $L=R=X+7$, toate cele `4.096` perechi $(u\oplus c, v\oplus c)$ dau exact același $(D,N)$; la rădăcini distincte, interschimbarea copiilor dă exact același $(D,N)$ (`Suite 3`, `VERIFIED`).
   - În consecință, **niciun** algoritm de recombinare care ignoră promisiunea de urmărire a bitului $j$ (convoluție, interpolare, CRT, arbore diadic) nu poate suprascrie cele `70` cuvinte (`840` fire) de intrare cu ieșirea $(D,N)$ în `Q=876` (`25–36` fire curate): el cere fie un **buffer dens** (`+420` fire doar pentru $D$, `+840` pentru $(D,N)$ + tampon local de evaluare `>= 3·24·K_I`), fie apelarea unui circuit de **scindare (`SPLIT`)** pentru eliberarea lui $(L,R)$.
   - **Factorizarea exactă în loc a numărătorului** (verificată pe `3.438` noduri reale, `0` erori): chiar cu $(L,R)$ păstrați intacți, transformarea liniară $(U,V)\mapsto N=UR+VL$ se factorizează în:
     1. forfecare pură $U'\leftarrow U + \lfloor VL/R\rfloor$ (`0` buffer de date);
     2. **înmulțire modulară inversabilă** $V'\leftarrow VL\bmod R$ în $\mathbb{F}[X]/(R)$ (inversabilă exact deoarece $\gcd(L,R)=1$ pe promisiune, dar netriunghiulară — echivalentă cu algoritmul lui Euclid extins / Bézout pe $(L,R)$);
     3. forfecare pură $V'\leftarrow V' + (U'R\bmod X^n)$ urmată de produs Toeplitz unitriunghiular $U'\leftarrow \lfloor U'R/X^n\rfloor$ (`0` buffer, exact clasa `triangular.py`).
     Nici măcar recombinarea liniară a numărătorului nu se reduce la o simplă convoluție fără inversare/Euclid în loc!
   - **Obstrucția HMR la `0 T` (`Suite 3`, `VERIFIED`).** Eliberarea lui $(L,R)$ prin măsurare Hadamard cu plată de fază Clifford/CZ cere ca fiecare bit șters al lui $L$ să aibă grad binar $\le 2$ în starea supraviețuitoare $(D,N)$. La $r=2$ ($D=X^2+sX+p$, $\mathrm{bit}_{11}(s)=1$), pe $1.200$ de puncte valide, matricea monoamelor de grad $\le 2$ în cei $24$ biți ai lui $(s,p)$ are rang `277`, iar adăugarea celor $11$ biți ai rădăcinii stângi $a(s,p)$ crește rangul la **`288 = 277 + 11`**: **nicio paritate nenulă a lui $a(s,p)$ nu are grad $\le 2$**. (Pentru $s$ fixat, $X^2+sX+p=0$ este Artin–Schreier liniar în $p$, grad `1`, verificat prin transformata Möbius pe `2.048` puncte; obstrucția provine din dependența neliniară comună de $s$ și $p$.)

2. **Obstrucția II · Compromisul spațiu–control ($O(S\log S)$ cu buffer vs $\Theta(S^2)$ fără buffer).**
   - În $\mathcal{T}_{35}$ la nodul $I=[a,b)$ de lungime $L$ și modul ciclic $K_I$, aplicarea $\mathrm{DFT}_{K_I}$ Clifford (`0 T`) cere materializarea vectorului mascat $\mu_I\odot W$ într-un tampon de $K_I$ cuvinte duale (`24 K_I` fire; `840` fire la $K_I=35$).
   - Cu doar $O(1)$ fire auxiliare (`25–36` fire la `Q=876`), masca $\mu_{I,u}$ nu poate fi stocată pe $K_I$ cuvinte simultan și trebuie reaplicată la fiecare dintre cele $K_I$ frecvențe: `24 L K_I` CCX pe nod $\implies \Theta(S^2)$ porți `T` de control pe nivel (`~38.400 T/nivel` doar pentru mascarea intrărilor).
   - **Clarificare de domeniu:** Obstrucțiile I–II sunt dovedite pentru algoritmi pur polinomiali / de evaluare–interpolare cu tampoane locale; nu exclud o transformare unitară cuantică neliniară fuzionată care combină `SPLIT` și `JOIN` pe un singur nod mic sau pe o adâncime trunchiată a arborelui.

3. **Obstrucția III · Depășirea plafonului de `317.236,43 T` de către recombinarea oarbă pe 12 niveluri.**
   Din tabelul de mai sus, chiar cu buffer nelimitat și **zero** cost de control/rutare/`SPLIT`/`H`/fază, `2 × 163.044 = 326.088 T` depășește deja pragul de `317.236,43 T`. Adăugarea controlului minim cu buffer (mascare intrare/ieșire + rotație Frobenius pe toate cele 34 noduri) și a lui `SPLIT` împinge un arbore complet orb de adâncime 12 mult peste `500.000 T`.

---

## 4. Primitiva verificată la nivel de biți + HMR (`12 T`) și interfața în 35 de sloturi

### Primitiva verificată (`Suite 4`): multiplicator controlat cu constantă $Z\mapsto c^b Z$ în `12 T`
- **Registre:** bit de control $b$ (`1` q), țintă $Z\in\mathbb{F}_{2^{12}}$ (`12` q), auxiliar curat $\mathrm{tmp}$ (`12` q). Vârf: `25` fire (`12` auxiliare, încape ușor în cele `25` fire libere la `Q=876`!).
- **Circuit:** (1) $\mathrm{tmp}\leftarrow c\cdot Z$ (Clifford, `0 T`); (2) `CSWAP(b, Z[i], tmp[i])` pentru $i=0\dots 11$ (**`12 T`**); (3) măsurare HMR pe $\mathrm{tmp}$ cu rezultat clasic $m\in\{0,1\}^{12}$.
- **Justificare exactă de paritate HMR (`0 T`):** După `CSWAP`, valoarea măsurată satisface identic:
  $$\mathrm{tmp}_{\mathrm{măsurat}} = c\cdot Z_{\mathrm{nou}} \;\oplus\; b\cdot (c \oplus c^{-1})\cdot Z_{\mathrm{nou}}.$$
  Faza $(-1)^{\langle m,\,\mathrm{tmp}\rangle} = (-1)^{\langle m,\,c Z_{\mathrm{nou}}\rangle}\cdot (-1)^{b\cdot \langle m,\,(c\oplus c^{-1})Z_{\mathrm{nou}}\rangle}$ se plătește integral prin porți `Z` pe $Z_{\mathrm{nou}}$ și porți `CZ(b, Z_nou[j])` (**`0 T`**).
- **Verificare (`receipt.json`):** Exhaustiv pe toți cei $5$ lideri de coset modulo $35$, ambele valori $b\in\{0,1\}$ și toate cele `4.096` elemente $Z$ (`40.960` stări, `491.520` verificări de biți HMR, `0` erori).

### Interfața concretă în 35 de sloturi (`Interface-35`)

```
Stare de frontieră la nivelul h (compactată R5: 851 fire; despachetată: 840 fire + control):
  W[0..34]      : 35 cuvinte duale (D[u], N[u]) ∈ GF(2^12)^2 = 840 q
                  (coeficienți în puteri crescătoare per nod; termenul monic X^r implicit;
                   zerourile de umplere X^z ocupă sloturile [0..z-1] ale Părintelui 0 ca (0,0)).
  Antet R5      : cod prefix de 11 + Σ h_i biți (economisind Σ h_i biți de prefix din D_i[r_i-1])
                  => 851 q total (25 fire curate la Q=876).
  Control nivel : derivate booleene din antet la trecerea h <-> h-1:
                  - cut[0..33]    : 34 biți (1 la granița t_i dintre L_i și R_i activi)
                  - pbound[0..33] : 34 biți (1 la granița e_i dintre părinți consecutivi)
                  - z             : 6 biți (numărul de zerouri de umplere; s_nz(Părinte 0) = z)
                  Din (cut, pbound, z) rezultă determinist măștile μ_{I,u}, ν_{I,v}, t_I și same_seg(i,j).

Contract direcții:
  - Sens invers (RECOMBINE h -> h-1): aplicabil OUT-OF-PLACE W_out ^= M_pi(W_in) (necesită buffer
    dens >= +840 q + tampon local), sau IN-PLACE numai cuplat cu un pas reversibil SPLIT (Astra).
  - Sens direct (SPLIT h-1 -> h): NECONSTRUIT aici (alocat Astra pentru un singur nod).
```

### Bilanț explicit al costurilor și necunoscutelor

- **`T_forward` (SPLIT pe 12 niveluri):** `null` (necunoscut; obiectul pistei Astra per nod).
- **`T_inverse` (RECOMBINE pe 12 niveluri, model cu buffer dens):**
  - *Aritmetică pură (fără control):* `163.044 T` (hibrid brut) / `169.470 T` (hibrid ciclic) / `100.926 T` (armonic sortat brut, fără rutare).
  - *Cu control la `h=1` (cu buffer dens, 1 sens):* `4.410 T` (aritmetică) + `2.836 T` (rotație Frobenius) + `840 T` (mascare intrare, HMR `0 T`) + `<=34 T` (decodare $t$) + `840 T` (acumulare ieșire, dacă out-of-place) $\approx$ `8.960 T` (ne-sintetizat integral în porți la toate `12` nivelurile; costul total cu control pe 12 niveluri și eliberarea bufferului rămân `null` ca sumă certificată).
- **Vârf `peak_Q`:** `851` fire la frontierele R5; pentru primitiva de multiplicare controlată cu constantă: `25` fire (`12` auxiliare); pentru recombinare oarbă fără `SPLIT` (cu buffer dens): `>= 1.680` fire (depășește `Q=876`).
- **Primul pas lipsă:** Nu trebuie continuată sinteza unei recombinări oarbe pe toate cele 12 niveluri. Primul pas viabil este **fuzionarea scindării și recombinării pe adâncime mică** (de ex. doar `h=1` sau `h=1..2` prin convoluția ciclică `X^35+1` sau arbore trunchiat, unde există doar 1–2 noduri, cuplat cu un algoritm în loc pe nod unic din pista Astra), sau un mecanism complet diferit care nu materializează 12 frontiere oarbe de 35 de sloturi.

---

## 5. Surse primare consultate

Toate sursele de mai jos au fost verificate prin instrumentul web de căutare (rezumate/abstracte și metadate bibliografice; nu s-a citit PDF-ul integral al lucrărilor); toate demonstrațiile, formulele peste $\mathrm{GF}(2^{12})$ (`0x1053`) și verificările numerice din `check.py` sunt derivate și verificate independent:

1. **A. Alder, V. Strassen (1981)**, *On the algorithmic complexity of associative algebras*, Theoretical Computer Science 15(2):201–211, [doi:10.1016/0304-3975(81)90070-0](https://doi.org/10.1016/0304-3975(81)90070-0). *Rezultat utilizat:* limita inferioară $R(\mathcal{A})\ge 2\dim\mathcal{A}-t$ ($t$ = numărul de ideale bilaterale maximale), care dă rangul exact $3K$ pentru $\mathcal{A}_K=\mathbb{F}[X,\varepsilon]/(X^K+1,\varepsilon^2)$. *Verificat:* enunțul teoremei din rezumate bibliografice; verificat direct pe $\mathcal{A}_K$ în `check.py`.
2. **M. Bläser (2006)**, *A Complete Characterization of the Algebras of Minimal Bilinear Complexity*, SIAM J. Comput. 34(2)/35(4), [doi:10.1137/S009753970544719X](https://epubs.siam.org/doi/10.1137/S009753970544719X). *Rezultat utilizat:* caracterizarea algebrelor de rang minimal ($R(\mathcal{A})=2\dim\mathcal{A}-t$) și rolul structurii radicalului / factorilor locali comutativi. *Verificat:* titlu, DOI și abstract bibliografic.
3. **S. Winograd (1977 / 1980)**, *Some bilinear forms whose multiplicative complexity depends on the field of constants* (Math. Systems Theory 10:169–180) și *Arithmetic Complexity of Computations* (SIAM CBMS-NSF 33, 1980), [SIAM](https://epubs.siam.org/doi/book/10.1137/1.9781611970364). *Rezultat utilizat:* rangul biliniar $m+n-1$ al produsului polinomial și metoda substituției peste corpuri mari ($|\mathbb{F}|\ge m+n-2$), folosită în pasul final al limitei inferioare în două etape pentru $\Phi_{m,n}$. *Verificat:* enunțuri din rezumate bibliografice; pasul de substituție demonstrat și verificat independent.
4. **J. JáJá (1979)**, *Optimal Evaluation of Pairs of Bilinear Forms*, SIAM J. Comput. 8(3):443–462, [doi:10.1137/0208037](https://epubs.siam.org/doi/10.1137/0208037). *Rezultat utilizat:* caracterizarea rangului exact al perechilor de forme biliniare (fascicule de matrice) prin forma canonică Kronecker și factorii invarianți, confirmând $R(\Phi_{m,1})=3m$. *Verificat:* enunțul din abstract/rezumat; verificat prin demonstrație directă de compresie a fasciculului $J_2(0)^{\oplus m}$.
5. **A. Bostan, G. Lecerf, É. Schost (2003)**, *Tellegen's Principle into Practice*, Proc. ISSAC '03, pp. 37–44, [HAL hal-00186758](https://hal.science/hal-00186758) / [BoLeSc03.pdf](https://specfun.inria.fr/bostan/publications/BoLeSc03.pdf). *Rezultat utilizat:* principiul transpunerii, produsul median și evaluarea/interpolarea pe arbori de subproduse (baza legăturii dintre produsul Toeplitz unitriunghiular și evaluarea segmentată). *Verificat:* abstract și sumar al secțiunilor din indexul HAL/Inria.
6. **P. Giorgi, B. Grenet, A. Khorrami (2019)**, *Generic reductions for in-place polynomial multiplication*, [arXiv:1902.02967](https://arxiv.org/abs/1902.02967) (și **D. Harvey, D. S. Roche (2010)**, *An in-place truncated Fourier transform and applications to polynomial multiplication*, [arXiv:1001.5272](https://arxiv.org/abs/1001.5272)). *Rezultat utilizat:* distincția esențială dintre modelul clasic „in-place” cu tablou de ieșire separat ($2n$–$3n$ cuvinte, intrări păstrate) și constrângerea noastră cuantică strictă (`70` cuvinte totale cu suprascriere reversibilă). *Verificat:* abstractele directe de pe `arxiv.org`.

## Reproducere

Din `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_06\gemini_group`, în PowerShell 7.5+ cu prefixul din mandat:

    python -I -B ..\guard.py check.py
