<!-- SPDX-License-Identifier: Apache-2.0 -->
# Predare Runda 4 → Consiliul 5 (`gemini_fusion`) · Pista Tellegen, recalculare pe domeniul R4 și piese reutilizabile pentru $F_r$ și $H$

## Verdict executiv (excludere precisă + 3 piese reutilizabile verificate)

1. **Închiderea pistei de grupare multi-etapă din R4 (`EXCLUDERE PRECISĂ`).** Pe domeniul Consiliului 3 (fără $F_3$ și fără cele 16 împărțiri/refaceri ale locatorului), planul [design_exact.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_fusion/design_exact.py) (`Q = 876`, programare statică pură, grupare `[(35,4),(27,3),(21,2),(17,2),(13,2),(9,2),(5,1),(3,1)]`) a proiectat **`165.662 T`** (față de `200.774 T` în R3). Recalculat pe **exact același domeniu cu R4** — adăugând $F_3$ complet (`797 + 839 = 1.636 T`) și cele 16 împărțiri + refaceri cu blocuri variabile pe `SP` (`17.136 + 15.792 = 32.928 T`) — bilanțul devine **`200.226 T` (`PROJECTED`)**:
   - bate `R4 chain_wide` (`204.510 T`) cu `−4.284 T`, dar **pierde cu `+15.612 T` față de `R4 q2chain SP = 184.614 T`** și cu **`+17.432 T` față de `R4 q2chain AB = 182.794 T`**.
   - **Motiv structural:** cu selectoare XOR pe o singură pereche $U_r:(D_r,0,0)\mapsto(D_r,s,p)$, gruparea a $B\ge 2$ pași obligă materializarea secvențială a locatorilor intermediari $D_{r-2},\dots,D_{r-2B}$ (plătind integral împărțirea și refacerea), blocând fuzionarea par/impar $D_r=q^2E+qR$ din [`SQUARE.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/chair/SQUARE.md) care sare peste $C$ înainte de contracție. **Închidem pista de grupare ca alternativă la `q2chain` pentru $r\ge 11$.**
2. **Răspunsul la întrebarea prioritară (identități utile și piese reutilizabile pe noua interfață $F_r / H$):** **DA** — predăm **trei primitive algebrice și de circuit verificate** în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_fusion/check.py) și [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_fusion/receipt.json):
   - **Piesa A (reutilizabilă în $U_r$ la $r\in\{25,23\}$ și în $H$):** **`Retain.scale` îngustat la `24` (`147 T`) și `30` (`132 T`) qubiți auxiliari** prin identitatea bi-direcțională de normă $w=(d^{65})^{-1}=h^{65}$ (**VERIFIED** exhaustiv la nivel de porți pe toate cele `4.096` elemente din $\mathrm{GF}(2^{12})$, `0` erori, `0` HMR neplătite). Deblochează împărțirea în loc pe corp în interiorul selectoarelor $U_{25}$ (`27` fire libere) și $U_{23}$ (`33` fire libere) și în $H$ când un acumulator de 12 biți ocupă o treime din cele 36 de fire libere.
   - **Piesa B (reutilizabilă în $H / H^{-1}$ și selectoare multi-pereche):** **Tellegen–Lagrange ciclotomic strict aciclic pe $M$ momente** folosind scindarea completă a lui $X^{K+1}+1$ în $\mathrm{GF}(2^{12})$ pentru $K+1\in\{3,5,7,9\}\mid 4095$, cu coadă la infinit de exact $B^2+B-1$ produse pentru $M=2B\le 10$ (`VERIFIED` tensorial și aciclic pentru $m=35$, $M\in\{2,3,4,6,8,10\}$: `38 mul12` pentru 3 momente în 36 de auxiliari vs `105` naiv, $2{,}76\times$; `64 mul12` pentru 10 momente vs `350` naiv, $5{,}47\times$).
   - **Piesa C (înlocuire directă în `R4 q2chain` la $r=5,7,9$ + evaluare fără deteriorare în $U_r$):** **Evaluare sumset cu puteri reținute și ștergere HMR la `0 T` pe coseturi impare** (**VERIFIED** la nivel de porți pe `4.096` cazuri/nivel, `0` erori, `0` HMR neplătite). Aplicată direct peste `wide4.py` la $r\in\{5,7,9\}$ (exact aceeași interfață, zero schimbări la selectoare sau $H$, vârf local $\le 849 < 876$), **economisește imediat `756 T` pe `R4 SP`** (`184.614 → 183.858 T` proiectat pe lanț) și **`588 T` pe `R4 AB`** (`182.794 → 182.206 T`, sau `−707 T` dacă $r=9$ trece de la `square_ab` la `ordinary_sp` + blocul `m=7`).

**Etichete de statut:** **CERTIFIED** (exclusiv arhiva oficială `#76`: $Q=889$, $306{,}231705418$B, `0/307.200` erori). **VERIFIED** în acest folder: toate cele 5 suite din [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_05/gemini_fusion/check.py) (rulat prin `python -I -B ..\guard.py check.py`, `19,062 s`, `GUARD peak_RSS_bytes = 28.401.664 < 400.000.000`): porți literale pe `4.096` elemente/cazuri pentru Piesele A și C (`4.866.048` coeficienți HMR verificați cumulat: `1.327.104` în Suita 2 + `3.538.944` în Suita 4, `0` neplătiți), verificare tensorială exactă pentru Piesa B și 130 instanțe pentru identitățile de derivată. **PROJECTED**: totalurile de lanț complet (`200.226 T`, `183.858 T`, `182.206 T`) și bugetele rămase `< 290B` la $R_0 = 1{,}1912604648115832$ (nu s-a relansat simularea pe 102.400 probe a întregului `q2chain`; $H$, $H^{-1}$ și cele 32 apeluri $U_r$ rămân nesintetizate).

---

## 1. Recalculare exactă față de R4 (`SP = 184.614 T` și `AB = 182.794 T`)

Pe același domeniu complet al Consiliului 4 (toate cele 17 niveluri, $F_3$ `astra_domain`, împachetarea `1.722 T`, faza `19.215 T`, și toate cele 16 împărțiri și refaceri ale locatorului $D_r\leftrightarrow(s,p,C)$, lăsând neplătite exclusiv $H$, $H^{-1}$ și cele 32 apeluri XOR $U_r$ pentru $r=35,33,\dots,5$):

| Variantă la $Q=876$ (aceeași graniță de 750 q) | Domeniu R3 (fără $F_3$, div/merge) | $F_3$ ambele sensuri | 16 div + refaceri (`SP`) | Total pe domeniul R4 (T) | $\Delta$ vs `R4 SP` | $\Delta$ vs `R4 AB` | Statut |
|---|---:|---:|---:|---:|---:|---:|---|
| R3 `locator.py` + `F3` inițial + div R4 | 200.774 | 1.750 | 36.288 | 238.812 | +54.198 | +56.018 | `VERIFIED` R4 |
| R4 `chain_wide.json` (`wide4.py`, `F3` nou) | — | inclus (1.636) | inclus (32.928) | 204.510 | +19.896 | +21.716 | `VERIFIED` R4 |
| **R4 `neon_fusion/design_exact.py` repricat** | **165.662** | **+1.636** | **+32.928** | **200.226** | **+15.612** | **+17.432** | `PROJECTED` |
| **R4 `q2chain` SP (reper curent)** | — | inclus | fuzionat $q^2$ | **184.614** | **0** | +1.820 | `VERIFIED` R4 |
| **R4 `q2chain` SP + Piesa C (`r=5,7,9`)** | — | inclus | fuzionat $q^2$ | **183.858** | **−756** | +1.064 | `PROJECTED` (bloc `VERIFIED`) |
| **R4 `q2chain` AB (reper curent)** | — | inclus | fuzionat $q^2$ | **182.794** | −1.820 | **0** | `VERIFIED` R4 |
| **R4 `q2chain` AB + Piesa C (`r=5,7`)** | — | inclus | fuzionat $q^2$ | **182.206** | −2.408 | **−588** | `PROJECTED` (bloc `VERIFIED`) |

*(Notă pe `r=9` în AB: `q2chain` plătește `4.902 T` cu `square_ab` la `r=9`, față de `4.951 T` cu `ordinary_sp`; după Piesa C pe `m=7`, `ordinary_sp` coboară la `4.783 T`, cu `−119 T` sub `square_ab` schimbând interfața la `r=9` din AB în SP.)*

**Buget rămas (`PROJECTED`, `< 290B` la `Q=876` global, `0` erori) pentru $H$, $H^{-1}$ și cele 32 apeluri $U_r$:**
- Cu Piesa C pe `SP`: **`133.378,43 T`** (creștere de `+756 T` față de `132.622,43 T`).
- Cu Piesa C pe `AB`: **`135.030,43 T`** (creștere de `+588 T` față de `134.442,43 T`).

**Legătura cu identitatea de derivată în caracteristica 2 (`Suite 5`, `VERIFIED` pe 130 instanțe, $k=0\dots 35$):**
Pentru $D_r(X)=E_r(X^2)+XO_r(X^2)=(X+a)Q_a(X)=(X^2+sX+p)C(X)$ ($r$ impar) avem identitățile exacte:
$$O_r(a^2)=D_r'(a)=s\,C(a),\qquad \Psi_a(b^2)=Q_a'(b)=C(b),\qquad C(a)=O_r(a^2)s^{4094}\oplus\mathbf{1}[s=0]C(0).$$
În descompunerea Astra $D_r=q^2E+qR$ (`SQUARE.md`), derivarea dă direct $D_r'(a)=s\,R(a)$, confirmând că `SQUARE.md` absoarbe deja scindarea par/impar într-o singură împărțire la $q^2$ (deci evaluarea separată pe $O_r,\Psi_a$ nu mai aduce câștig suplimentar la $r\ge 11$). Totuși, identitatea de corecție $\mathbf{1}[s=0]C(0)$ rezolvă exact singularitatea $k=r-2$ ($s=0, C(0)\neq 0$) ori de câte ori $D_r'(a)/s$ este utilizat.

---

## 2. Cele trei piese reutilizabile pentru Consiliul 5 (formule, lățimi, cazuri limită, interfețe)

### Piesa A · `Retain.scale` îngustat la 24 și 30 de fire curate (pentru $U_{25}, U_{23}$ și $H$)

- **Identitate coerentă:** în turnul de norme $\mathbb{F}_{2^{12}}/\mathbb{F}_{2^6}/\mathbb{F}_{2^3}$, cu $n=d^{65}\in\mathbb{F}_{64}$, $w=n^{-1}\in\mathbb{F}_{64}$ și $h=d^{64}w=d^{4094}$, avem identitatea exactă pentru **toți** $d\in\mathbb{F}_{2^{12}}$ (inclusiv $d=0\implies n=w=h=0$):
  $$w = (d^{65})^{-1} = (d^{-1})^{65} = h^{65}.$$
  Prin urmare, imediat după formarea lui $h$ (la `24` fire: `n:6, w:6, h:12`), putem șterge prin HMR la `0 T` atât $n=d^{65}$ (din $d$ viu), cât și $w=h^{65}$ (din $h$ viu!), coborând starea temporară la doar **`12` fire (`h`)** înainte de alocarea lui `tmp = h*v` (`12` fire). După `SWAP(v,tmp)` și ștergerea lui `tmp=d*v_nou`, recalculăm $w=h^{65}$ (`15 CCX`) și $n=d^{65}$ (`15 CCX`) pentru a închide turnul.
- **Variabile de frontieră și durate de viață:** intrare $(d, v)$ (`24` fire), ieșire $(d, v\cdot d^{\mp 1})$ (`24` fire, `0/0=0` când $d=0\implies v=0$).
- **Cost și spațiu (`VERIFIED` exhaustiv pe toate `4.096` elementele, ambele sensuri):**
  - `36q` (referință): `117 T`, `48 HMR`, vârf `36` fire auxiliare.
  - `30q` (șterge doar `n`): **`132 T` (`+15 T`)**, `54 HMR`, vârf **`30` fire auxiliare** (încape în $U_{23}$ cu `33` fire libere!).
  - `24q` (șterge `n` și `w`): **`147 T` (`+30 T`)**, `60 HMR`, vârf **`24` fire auxiliare** (încape în $U_{25}$ cu `27` fire libere și în $H$ alături de un acumulator viu de `12` biți în cei `36` de auxiliari!).
- **Cazuri excepționale:** $d=0$ (necesită precondiția $v=0$, verificată identic cu `Retain.scale`), $d=1$, toți $d\in\mathbb{F}_{2^{12}}^\times$.

### Piesa B · Tellegen–Lagrange ciclotomic strict aciclic pe $M$ momente (pentru $H / H^{-1}$ și selectoare de grad $2B$)

- **Identitate coerentă:** pentru $C$ monic de grad $m$, $E(X)=\prod_{i=0}^{m-1}(X+\alpha_i)$ ($\alpha_i\in\mathbb{F}_{64}$) și $e_j=\mathcal{L}_S(X^jE)$, contribuția la infinit a celor $M=2B$ momente $T_t=\mathcal{L}_S(X^tC)$ ($t=0\dots 2B-1$) pe fiecare pereche descrescătoare $(e_{2g+1}, e_{2g})$ este produsul median de lungime $K=2(B-1-g)$ al lui $A(X)=\sum_{i=0}^K \tilde r_i X^i$ cu $B(X)=e_{2g}+e_{2g+1}X$. Reducerea modulo $X^{K+1}+1$ păstrează **nepoluați** toți cei $K$ coeficienți $X^1\dots X^K$. Întrucât $4095=3^2\cdot 5\cdot 7\cdot 13$, polinomul $X^{K+1}+1$ scindează complet în rădăcini distincte ale unității din $\mathbb{F}_{2^{12}}$ pentru toți $K+1\in\{3,5,7,9\}$ (cu factor DFT invers $K+1\equiv 1\pmod 2$). Rezultă o coadă la infinit **strict aciclică** de exact $B^2+B-1$ `mul12` (și `3 mul12` pentru $M=3$).
- **Aplicare directă la recurența $H / H^{-1}$ ($m=35$, `VERIFIED` tensorial & aciclic în `Suite 3`):**
  - `M=3` (încape în exact `36` fire curate la $Q=876$): `38 mul12` (`1.596 T`) vs `105` naiv (**$2{,}76\times$**).
  - `M=4, 6, 8, 10`: `40, 46, 54, 64 mul12` (`1.680..2.688 T`) vs `140..350` naiv (**$3{,}50\times$–$5{,}47\times$**).
- **Spațiu suplimentar:** `0` fire prin conjugare de pivot (`Q=840`) sau `24` fire cache (`Q=864`) + țintele de ieșire.
- **Primul pas neimplementat pentru $H^{-1}$:** la $Q=876$ lipsesc cele `420` de fire pentru a scrie simultan $S_{35..69}$ lângă $D_{35}$; Piesa B accelerează evaluarea ferestrelor de momente, dar nu elimină de una singură problema conversiei în loc a celor 35 de cuvinte superioare ale lui $H$.

### Piesa C · Evaluare sumset cu puteri reținute și ștergere HMR la `0 T` (`r=5,7,9` în `q2chain`)

- **Identitate coerentă:** pentru $C(x)=x^m+\sum_{j=0}^{m-1} c_j x^j$ ($m\in\{3,5,7\}$), scriem:
  - $m=3$: $C(x)=c_0+(c_1+x^2)x+c_2x^2$ (`2 mul12 = 84 T`, `U_p=\emptyset`, vârf `12+36=48 q ≤ 111 q`);
  - $m=5$: $C(x)=c_0+(c_1+x^4)x+c_2x^2+c_4x^4+c_3U_3$ cu $U_3=x\cdot x^2$ (`5 mul12 = 210 T`, vârf `24+36=60 q ≤ 105 q`);
  - $m=7$: $C(x)=c_0+c_1x+c_2x^2+(c_4+U_3)x^4+c_3U_3+c_6U_3^2+c_5U_5$ cu $U_3=x^3, U_5=x^5$ (`8 mul12 = 336 T`, vârf `36+36=72 q ≤ 99 q`).
  Reținând $U_3$ (și $U_5$ la $m=7$) pe durata `Retain.scale(Y, [g])` (`117 T`), **fiecare** termen al lui $Y=C(x)$ (inclusiv termenul monic $x^3=x\cdot x^2$, $x^5=x\cdot x^4$, $x^7=U_3\cdot x^4$) este cel mult biliniar în registre vii. Măsurarea HMR a lui $Y$ se plătește integral prin `Z_IF`/`CZ_IF` la **`0 T`** (folosind baza duală la urmă $\beta_k$ cu $(z)_k=\mathrm{Tr}(\beta_k z)$), fără a modifica niciun coeficient al lui $C$.
- **Interfață precisă cu codul R4 (`pair_council_04/chair/wide4.py` & `q2chain.py`):** înlocuiește direct blocul de evaluare + rest + refacere `C` din `active`/`inactive` în `wide4.py` (`m=3,5,7`) păstrând intactă starea `(S_0..S_{m-1}, b, \tilde v, a, \tilde u, C) \leftrightarrow (S_0..S_{m-1}, b, v, a, u, C)`:
  - `r=5 (m=3)`: `402 T`/sens vs `570 T`/sens (**`−336 T`** ambele sensuri, `peak_Q = 813`);
  - `r=7 (m=5)`: `654 T`/sens vs `780 T`/sens (**`−252 T`** ambele sensuri, `peak_Q = 831`);
  - `r=9 (m=7, SP)`: `906 T`/sens vs `990 T`/sens (**`−168 T`** ambele sensuri, `peak_Q = 849`).
- **Cazuri excepționale (`VERIFIED` pe `4.096` cazuri/nivel, `0` erori):** $k=0$, $k\le m$ ($a=b=0$, inclusiv $C(0)=0$ și $C(0)\neq 0$), $k=m+1$ ($a=0<b$), $k=m+2$, etichete maxime și familia Hankel singulară $g_x=1/D'(x)$. Pentru credit complet de circuit de lanț rămâne de integrat în `q2chain.py` și reluat pe lotul ponderat de `102.400` probe $w_k^2$.

---

## 3. Surse primare consultate și reproducere

Toate sursele de mai jos au fost verificate prin instrumentul web de căutare (rezumate/abstracte bibliografice, fără lectură PDF completă; nicio dată privată din workspace în interogări), iar derivările peste $\mathrm{GF}(2^{12})$ (`0x1053`) sunt proprii:
- **A. Bostan, G. Lecerf, É. Schost (2003)**, *Tellegen's Principle into Practice*, ISSAC '03, [inria-00071849](https://inria.hal.science/inria-00071849), §§2–5 (principiul transpunerii, produsul median și evaluarea transpusă — bază pentru Piesa B).
- **M. S. Paterson, L. J. Stockmeyer (1973)**, *On the Number of Nonscalar Multiplications Necessary to Evaluate Polynomials*, SIAM J. Comput. 2(1):60–66, [doi:10.1137/0202007](https://doi.org/10.1137/0202007) (descompunerea în pași mici/mari a evaluării polinomiale — adaptată cu puteri Frobenius gratuite și HMR în Piesa C).
- **H. Randriambololona (2012)**, *Bilinear complexity of algebras and the Chudnovsky–Chudnovsky interpolation method*, [arXiv:1107.0336](https://arxiv.org/abs/1107.0336), §§1–2 (rang biliniar al algebrelor de corp finit — bază pentru descompunerile pe subcorp).
- **N. Kornerup, J. Sadun, D. Soloveichik (2021/2025)**, *Tight Bounds on the Spooky Pebble Game: Recycling Qubits with Measurements*, *Quantum* (2025), [arXiv:2110.08973](https://arxiv.org/abs/2110.08973), §2 (eliberarea de qubiți prin măsurări în baza Hadamard cu plată ulterioară a fazelor — cadru teoretic pentru Piesa A și Piesa C).

**Reproducere** (PowerShell 7.5+, în `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_05\gemini_fusion`, conform mandatului):

    python -I -B ..\guard.py check.py
