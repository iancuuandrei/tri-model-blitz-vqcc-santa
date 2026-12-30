<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul DQI 4 (`neon_global`) · Alternative structurale globale la cele 17 apeluri individuale $F_r$

**Verdict falsificabil.** Pornind exact de la starea post-$H$ de 840 de qubiți $(S_0,\dots,S_{34};\,D_{35})$ (fără nicio modificare a lui $H$), demonstrăm prin circuite verificate la nivel literal de poartă și limite structurale exacte patru concluzii decisive:

1. **Podul cheie unitriunghiular în loc $U_{\text{key}}: (S_{0..34};\,D_{35}) \leftrightarrow (N_{35};\,D_{35})$ (`VERIFIED` la porți pe `102.480` cazuri: `102.400` ponderate $w_k^2$ + `40` dirijate comune + `40` singulare Hankel / extreme, 0 erori, 0 HMR neplătite):** înlocuiește în loc cele 35 de momente joase cu numărătorul $N_{35}(X)=X^{35-k}N(X)$ în **`14.700 T` dus–întors la `Q = 840` (`0` auxiliari, `0` HMR)** sau **`14.196 T` dus–întors la `Q = 876` (`396` HMR/sens, `81.100.800` coeficienți HMR verificați pe lotul ponderat)**. Dovedim și verificăm exact pe toate `102.480` de cazuri **invarianța la umplerea cu zerouri**: $D_{35}(x)=0 \iff x\in U$ și $N_{35}(x)/D'_{35}(x)=g_x$ pentru toți $k=0\dots 35$. Structural, aceasta expune că orice lanț cu 17 apeluri $F_r$ + extracții de amplitudini (`200.774 T` în Consiliul 3, respectiv `175.502 T` în reperul actualizat al Chair-ului, *înainte* de $F_r$ și $H$) plătește un cost fix de **`161–186k T`** față de lucrul direct pe $(N_{35},D_{35})$ (nu propunem scanarea densă Chien ca nou candidat de build; $H$, $H^{-1}$ și orice fază directă în $(N_{35},D_{35})$ la `Q <= 876` rămân neprețuite).
2. **Trilema de baleiaj online în sloturi comprimate (`VERIFIED`, limite întregi + martori):** **RESPINGEM** înlocuirea celor 17 apeluri $F_r$ printr-un baleiaj unic cu extracție online în sloturi comprimate la `Q <= 889`. Păstrarea simultană a lui $S_{0..34}$, a lui $D_{35}$ intact și a oricărei codificări injective a mulțimii rădăcinilor cere **$Q \ge 1.127$** (`1.170` cu `pack16`), impunând o suprapunere fizică de **$\ge 251$ qubiți** la `Q = 876` (**$\ge 238$** la `Q = 889`). Suprapunerea online cu grad cuantic $35-c$ distruge afinitatea $\mathbb{F}_2$ a evaluării $D_{\text{rem}}(\alpha)$, forțează $\ge 114$–$171$ puncte de deflație pe bloc (la $L \le 24$–$36$) și declanșează **obstrucția de decalcul al bitului de lovitură $z_\alpha$ pe rădăcini simple** ($D_{\text{rem}}^{\text{nou}}(\alpha)=D'_{\text{rem}}(\alpha)\neq 0$ verificat pe `6.948/6.948` rădăcini nenule, `100%`), care obligă o căutare cu index cuantic în coada tamponului la fiecare pas.
3. **Arbori de subproduse / evaluare multipunct / Björck–Pereyra (`VERIFIED` algebric + porți, cu separarea explicită a reperelor):**
   - Un arbore binar echilibrat de factorizare reduce suma gradelor tăierilor nesolubile ($\deg\ge 5$) de la **`320` la `120`** ($2{,}67\times$), dar extragerea pe momente cu $P_R$ monic (care evită prăbușirea Sylvester $\operatorname{Res}(P_L,P_R)=0$ verificată la toți $k\le 17$) crește numărul de împărțiri de la `34` la **`85`**, iar fracțiile parțiale pe $N_r$ necesită `204` qubiți auxiliari (`> 36`) la rădăcină. Algortimul **Björck–Pereyra** dual în loc (`VERIFIED` exact pe toți $k=0\dots 35$, cu `0/0=0` totalizat, 0 cuvinte suplimentare) confirmă că nici măcar cu toate cele 35 de rădăcini deja extrase recuperarea amplitudinilor din $S_{0..34}$ fără $D_{35}$ nu scade sub ~`90–95k T`/sens (`595` produse + `595` împărțiri sau `34` împărțiri + pebbling).
   - Evaluarea multipunct cu ștergere HMR pe blocuri Frobenius + scalarea îngustă **`scale_narrow30`** (`VERIFIED` pe toate `4.096` elementele: **`129 T`**, **`30` auxiliari** peste $d$, 0 erori) și identitatea monică $(c_{m-1}\oplus x)x^{m-1}$ reduc evaluările de cofactor + scalări de la `99.348 T` (reper Consiliu 3) la **`87.684 T`** dus–întors la `Q <= 876` (**`-11.664 T`** față de Consiliul 3, verificat la porți pe `240` cazuri și toate cele 11 etape modificate; `79.500 T` proiectat la `Q = 888`). **Separare explicită de reperul Chair Consiliu 4:** Chair are independent **`79.188 T`** pentru cele 17 evaluări de cofactor cu scalare și **`39.864 T`** pentru actualizări; varianta noastră Frobenius-bloc (`87.684 T` la `Q = 876`) **nu** depășește reperul Chair și nu revendicăm economie față de acesta.
4. **Ordine alternativă comprimată pe subcorpul $\mathbb{F}_{64}$ (`GROUP64`, frontieră `728` qubiți) și faza reevaluată `phase64` (`VERIFIED` la porți pe `1.064` cazuri × `4.095` măști):** exploatând singura partiție care comprimă coeficienții factorilor $\widehat{D}_v(U)$ la 6 biți (`308` qubiți vs `420`), `phase64` costă **`20.860 T` la exact `Q = 876`** (`0` HMR amânate, `-77 T` față de `pack16 + phase16 = 20.937 T` dacă selecția produce direct coșuri $\mathbb{F}_{64}$), **`20.510 T` la `Q = 880`** (`-427 T`) și **`22.330 T` la `Q = 858`** (`-18` qubiți sub `876`).

**Prima operație lipsă:** sinteza reversibilă în loc în $Q \le 876$ (sau $889$) a lui $H$ (și $H^{-1}$) împreună cu fie (a) cele 17 factorizări $F_r, F_r^{-1}$ în bugetul rămas (`< 116.462,43 T` pe reperul Consiliului 3, respectiv `< 141.734,43 T` pe reperul Chair la `Q = 876`), fie (b) o evaluare coerentă de fază directă pe perechea $(N_{35}, D_{35})$ furnizată de $U_{\text{key}}$ (`14.196 T` la `Q = 876`), în strict sub `303.040,43 T - T(H + H^{-1})`. **Gate de build închis:** nu s-a emis niciun KMB, nu a rulat verificatorul oficial și nu există scor global nou.

---

## 1. Statutul cifrelor și separarea explicită a reperelor

- **CERTIFIED (exclusiv arhiva oficială `#76`, nerulat aici):** `Q = 889`, `325.266,923695` T/shot, scor `306,231705418` B, `0` erori din `307.200` probe.
- **VERIFIED (acest subdirector, [check.py](check.py), [receipt.json](receipt.json)):** rulat integral prin `python -I -B ..\guard.py check.py` (PowerShell 7+, CPU unic, fără GPU), cod ieșire `0`, `GUARD peak_RSS_bytes = 159.797.248` (`~152,4 MiB < 400 MB`), `time_s = 249,718` s. Domeniul verificat pe fiecare suită este consemnat explicit în secțiunile 2–5.
- **PROJECTED (`R_0 = 1,1912604648115832`, prag `< 290 B` la 0 erori):**

| Reper / Interfață post-$H$ (toate valorile pe ambele sensuri unde e cazul) | Vârf $Q$ | Subtotal post-$H$ verificat / proiectat (T) | Ce rămâne neprețuit | Buget `< 290 B` pt. partea lipsă (T) |
|---|---:|---:|---|---:|
| **Reper Consiliu 3 (`BRIEF.md`)** (`99.348` eval + `44.976` upd + `25.704` ctr + `9.809` quad + `1.722` pack + `19.215` phase16) | 876 | `200.774` (`VERIFIED` C3) | $H, H^{-1}$ + $17(F_r, F_r^{-1})$ | `< 116.462,43` (`< 107.252,26` la `Q=889`) |
| **Reper actualizat Chair C4** (înlocuind `99.348 -> 79.188` eval și `44.976 -> 39.864` upd, restul C3) | 876 | `175.502` (`PROJECTED` combinat) | $H, H^{-1}$ + $17(F_r, F_r^{-1})$ | `< 141.734,43` (`< 132.524,26` la `Q=889`) |
| **Pod global `U_key_Q876`** (fără cele 17 blocuri cofactor / fără $F_r$) | 876 | **`14.196`** (`VERIFIED` `102.480` cazuri) | $H, H^{-1}$ + fază directă pe $(N_{35},D_{35})$ | `< 303.040,43` (`< 293.830,26` la `Q=889`) |
| **Pod global `U_key_Q840`** (`0` auxiliari, `0` HMR) | 840 | **`14.700`** (`VERIFIED` `102.480` cazuri) | $H, H^{-1}$ + fază directă pe $(N_{35},D_{35})$ | `< 302.536,43` (la `Q=876`) |

---

## 2. Alternativa 1 · Podul unitriunghiular în loc $U_{\text{key}}: (S_{0..34};\,D_{35}) \leftrightarrow (N_{35};\,D_{35})$ (`VERIFIED`, `102.480` cazuri)

### Maparea coerentă explicită și invarianța la umplerea cu zerouri
Pe starea post-$H$ de 840 de qubiți $(S_0,\dots,S_{34};\,D_{35})$ unde $D_{35}(X)=X^{35}+\sum_{i=0}^{34} d_i X^i = X^{35-k}\prod_{x\in U}(X+x)$, definim $N_{35}(X)=\sum_{t=0}^{34} n_t X^t = X^{35-k}\sum_{x\in U} g_x D(X)/(X+x)$. Din ecuația cheie $\sum_{j\ge 0} S_j X^{-j-1} = N_{35}(X)/D_{35}(X)$ rezultă relația **strict unitriunghiulară în $S$** (cu diagonala monică $d_{35}=1$ implicită și fără a citi $d_0$):
$$n_{34-r} \;=\; S_r \;\oplus\; \sum_{m=0}^{r-1} d_{35-r+m}\, S_m, \qquad r = 0, 1, \dots, 34.$$
1. **Invarianță universală la umplerea $X^{35-k}$ (`VERIFIED` pe toate `102.480` cazurile):** în caracteristică 2, $D'_{35}(X)=(35-k)X^{34-k}D(X)+X^{35-k}D'(X)$. În orice rădăcină nenulă $x\in U$ avem $D(x)=0$, deci $D'_{35}(x)=x^{35-k}D'(x)\neq 0$ și $N_{35}(x)/D'_{35}(x) = (x^{35-k}g_x D'(x))/(x^{35-k}D'(x)) = g_x$, identic pentru toți $k\in\{0,\dots,35\}$ (inclusiv $D_{35}=X^{35}$, $k=34$ cu un zero de umplere și familia singulară Lagrange cu 34 de minori Hankel nuli).
2. **Descompunerea recursivă în loc cu produs mijlociu Tellegen–Mulders:** partiționând blocul triunghiular inferior de ordin $m=a+b$ în (A) triunghiul dreapta-jos de ordin $b$, (B) dreptunghiul stânga-jos $a\to b$ — care este exact un **produs mijlociu** de rang biliniar $L=a+b-1 \le 33$ interpolat pe $L$ puncte din $\mathbb{F}_{64}\subset\mathbb{F}_{4096}$ (Bostan–Lecerf–Schost 2003, §4; Hanrot–Quercia–Zimmermann 2004) pe trei registre **strict disjuncte** (`D`, `S_src`, `S_dst`) prin conjugare de pivot fără auxiliari — și (C) triunghiul stânga-sus de ordin $a$, obținem recurența $T(m)=\min_{a}(T(a)+T(m-a)+m-1)$.
   - Cu bazele $T(1)=1, T(2)=3$: $T(34)=\mathbf{175}$ `mul12` = **`7.350 T`/sens (`14.700 T` dus–întors)**, **`Q = 840` (`0` auxiliari)**, **`0` HMR** (față de `595` `mul12` = `24.990 T`/sens naiv — reducere $3{,}40\times$).
   - Adăugând frunza Winograd $T(3)=5$ (exact limita algebrică $2\cdot 3-1$) în 3 cuvinte curate + ștergere HMR (`36` qubiți auxiliari): $T(34)=\mathbf{169}$ `mul12` = **`7.098 T`/sens (`14.196 T` dus–întors)**, **`Q = 876`**, `396` HMR/sens.

| Variantă `U_key` (`VERIFIED`, `102.480` cazuri) | `mul12`/sens | T dus + retur | Vârf $Q$ | HMR/sens | Coeficienți HMR verificați ($w_k^2$) | Erori valoare / retur / HMR |
|---|---:|---:|---:|---:|---:|---:|
| **`U_key_Q840`** (0 auxiliari, 0 HMR) | 175 | `7.350 + 7.350 = 14.700` | **840** | **0** | 0 | `0 / 0 / 0` |
| **`U_key_Q876`** (frunză Winograd $T(3)=5$) | 169 | `7.098 + 7.098 = 14.196` | **876** | 396 | `81.100.800` | `0 / 0 / 0` |

**Semnificație structurală:** fără a schimba $H$, trecerea de la $(S_{0..34};D_{35})$ la $(N_{35};D_{35})$ costă doar `14.196`–`14.700 T` dus–întors, comparativ cu `175.502 T` (reper Chair C4) sau `200.774 T` (Consiliul 3) cheltuiți în cele 17 blocuri cofactor *înainte* de orice cost al lui $F_r$. Respectând interdicția din `BRIEF.md`, nu prezentăm o scanare Chien densă ca nou candidat de build; rezultatul fixează însă un prag structural obiectiv: dacă $H+H^{-1}$ depășește singur `141.734 T`, niciun $F_r$ (nici măcar un oracol de `0 T`) nu poate atinge `< 290 B` prin lanțul de 17 pași, singura ieșire fiind operarea directă peste $(N_{35},D_{35})$ (unde bugetul disponibil pentru $H+H^{-1}$ + evaluarea de fază rămâne `303.040 T` la `Q=876`).

---

## 3. Alternativa 2 · Baleiaj unic și extracție online în sloturi comprimate: Trilema și contabilitatea lui $D_{35}$ (`VERIFIED`)

Analizăm riguros înlocuirea celor 17 apeluri $F_r$ printr-un baleiaj coerent peste $\mathbb{F}_{4096}^\times$ (sau o partiție fixă $B_1,\dots,B_M$ de mărime maximă $L$) care extrage rădăcinile online în sloturi comprimate, fără decizii clasice din date cuantice și cu restaurarea lui $S_{0..34}$ (420 qubiți independenți de $D_{35}$ la $k=35$ prin Vandermonde):

1. **Teorema 2.1 (Suprapunere fizică obligatorie și debordare pe bloc — `VERIFIED` pe întregi exacți):**
   - Entropia mulțimii rădăcinilor pentru $k\in\{0,\dots,35\}$ este $\lceil\log_2 \sum_{k=0}^{35}\binom{4095}{k}\rceil = \mathbf{287}$ biți (`286,865538`). Fără suprascrierea online a lui $D_{35}$, lățimea minimă este **$420 + 420 + 287 = 1.127 > 889$** (`1.170` cu `pack16`, `1.151` cu `pack32`, `1.148` cu `GROUP64`).
   - Prin urmare, orice circuit la `Q <= 876` (resp. `889`) obligă ca cel puțin **`251` qubiți** (resp. **`238`**; `294`/`281` cu `pack16`, `272`/`259` cu `GROUP64`) să alterneze fizic între coeficienții locatorului rămas $D_{\text{rem}}$ și biții rădăcinilor extrase.
   - Într-un bloc fix de mărime $L \le 35$, toate submulțimile sunt valide pe promisiune ($\sum_{j\le L}\binom{L}{j}=2^L$), cerând exact **$L$ biți** de tampon înainte de deflație (`64` biți la $L=64$, `144` biți la $L=256$). Cu `36` auxiliari curați la `Q = 876` (minus $\ge 12$ qubiți pentru evaluarea lui $D(\alpha)$), avem **$L \le 24 \implies M \ge 171$ puncte de deflație** (sau $M \ge 114$ chiar la $L=36$ cu 0 biți de evaluare; $M = 4.095$ la $L = 1$).
2. **Teorema 2.2 (Frontieră de grad cuantic și pierderea afinității evaluării — `VERIFIED`):** după primul bloc $B_1=\{1,\dots,35\}$, numărul de rădăcini deja extrase $c=|U\cap B_1|$ acoperă coerent toate cele `36` valori $\{0,\dots,35\}$. Polinomul rămas $D_{\text{rem}}$ are **grad cuantic $35-c$**; pe cei $\ge 251$ qubiți partajați cu tamponul de rădăcini, evaluarea $D_{\text{rem}}(\alpha)$ nu mai este $\mathbb{F}_2$-afină (derivata a doua booleană `= 1`, grad $\ge 2$), impunând mascarea cuantică a coeficienților cu indicatorul $\mathbf{1}[j\ge c]$ (`~408 CCX` per evaluare/bloc).
3. **Teorema 2.3 (Obstrucția de decalcul al bitului de lovitură $z_\alpha$ pe rădăcini simple — `VERIFIED` pe `6.948/6.948` rădăcini nenule):** dacă la pasul $\alpha$ calculăm $z_\alpha=\mathbf{1}[D_{\text{rem}}(\alpha)=0]$ și, controlat pe $z_\alpha$, împărțim $D_{\text{rem}}(X)$ la $(X+\alpha)$ pentru a elibera un cuvânt de stocare, deoarece toate rădăcinile nenule sunt simple, imediat după deflație avem
   $$D_{\text{rem}}^{\text{nou}}(\alpha) \;=\; D'_{\text{rem}}(\alpha) \;\neq\; 0 \qquad (\text{verificat } 6.948/6.948 = 100\%).$$
   Astfel $z_\alpha$ **nu** mai poate fi decalculat din $D_{\text{rem}}^{\text{nou}}$ (spre deosebire de un $D_{35}$ nemodificat). Fără a stoca `4.095` biți de istoric, decalculul reversibil al lui $z_\alpha$ obligă comparația indexată cuantic în coada tamponului (`slot[c-1] == alpha`), ceea ce — împreună cu deflația controlată pe `4.095` pași (sau $M\ge 114$ împărțiri polinomiale controlate) — urcă prețul `PROJECTED` peste `688k–3,5M T` dus–întors.

*Observație structurală:* motivul precis pentru care schema cu grad clasic fixat din Consiliul 3 ($D_r = Q_2 C_{r-2}$, umplere cu zerouri la stânga) scapă de Teoremele 2.2 și 2.3 este că gradul rezidual $r-2$ rămâne **clasic**, eliminând frontiera cuantică și mascarea.

---

## 4. Alternativa 3 · Evaluare multipunct, arbori de subproduse și Björck–Pereyra (`VERIFIED`)

### 4.1 Arbore binar echilibrat vs lanț de 17 pași și algoritmul dual Björck–Pereyra (`VERIFIED` pe `240` cazuri, incl. toți $k=0\dots 35$ Lagrange singulari)
- **Reducerea sumei gradelor nesolubile:** partiționând $D_{35}$ într-un arbore binar cu grade clasice fixate $(17,18)\to(8,9,9,9)\to\dots$ (cu frunze rezolvate închis la $\deg\le 4$), suma gradelor nodurilor nesolubile ($\deg\ge 5$) scade de la **`320`** (Consiliul 3) la **`120`** (**$2{,}67\times$**).
- **Contraexemplu la scindarea Sylvester / resturi pe umplere:** la scindarea de rădăcină $(17,18)$ cu zerouri la stânga, $\gcd(P_L,P_R)=X^{18-k}\neq 1 \implies \operatorname{Res}(P_L,P_R)=0$ pentru **toate `18` greutățile $k\in\{0,\dots,17\}$** (`VERIFIED` exhaustiv). În reprezentarea $N_r = N_L P_R + N_R P_L$, calculul lui $P_R^{-1}\bmod P_L$ la rădăcină cere în plus `17×12 = 204` qubiți auxiliari (`> 36` la `Q=876`).
- **Arborele binar monic-$P_R$ în momente (fără singularități):** contracția unitriunghiulară în loc a lui $S$ cu $P_R$ monic (`290` `mul12` în tot arborele, față de `306` în Consiliul 3), recursia pe stânga, descalarea cu `0/0=0` totalizat și scăderea momentelor stângi funcționează **exact pe toți $k=0\dots 35$** (`0` erori pe `240` cazuri, inclusiv familia Lagrange cu 34 de minori nuli). Însă fiecare frunză ramifică stânga în medie de $2{,}43$ ori: numărul de împărțiri de descalare urcă de la `34` (`3.978 T`) la **`85`** (`9.945 T`), iar costul total pe sens rămâne ~`86k T` (comparabil cu `89.910 T` din Consiliul 3).
- **Björck–Pereyra dual în loc (`V(x)^T g = S`):** am verificat pe toate `240` cazurile (inclusiv toți $k=0\dots 35$ Lagrange singulari) că factorizarea bidiagonală Björck–Pereyra (1970) cu `0/0=0` totalizat funcționează strict în loc în cei 420 de qubiți ai lui $S$ (`0` cuvinte polinomiale auxiliare). Faza 1 costă `595` `mul12` (`24.990 T`), iar Faza 2 costă fie `595` împărțiri (`69.615 T`, total `94.605 T`/sens), fie `34` împărțiri (`3.978 T`) + produse prefix cu pebbling (`~92,6k T`/sens). Astfel, chiar având toate cele 35 de rădăcini extrase global, extragerea amplitudinilor din $S_{0..34}$ fără $D_{35}$ rămâne de ordinul `~180–190k T` dus–întors — confirmând avantajul structural al podului $U_{\text{key}}$.

### 4.2 Scalarea îngustă `scale_narrow30` și evaluarea multipunct pe blocuri Frobenius cu ștergere HMR (`VERIFIED` la porți)
1. **`scale_narrow30` (`VERIFIED` exhaustiv pe toate `4.096` elementele din $\mathbb{F}_{4096}$, `0` erori, `0` HMR neplătite):** folosind involuția exactă a normei peste turnul $\mathbb{F}_{4096}/\mathbb{F}_{64}/\mathbb{F}_8$ ($w=n^{-1}$ șterge $n,t,z$ prin `TOWER_W(w+t)=n`, `TOWER_Z(z)=t`, `TOWER_T(w)=z` la `0 T` HMR, inclusiv la $d=0$), obținem un scalator în loc în **`129 T`** și doar **`30` qubiți auxiliari peste $d$** (cu `6` qubiți mai îngust decât `Retain.scale` de `117 T / 36` qubiți).
2. **Evaluarea ne-mutativă `unscale_frob` cu identitatea monică $(c_{m-1}\oplus x)x^{m-1}$ (`VERIFIED` pe `240` cazuri, toate `11` etapele $r=25\dots 5$, dus și retur, `0` erori, `0` HMR neplătite, vârf `Q = 873 <= 876`):** în loc de împărțirea sintetică mutativă Ruffini ($2(m-1)$ `mul12`/punct), evaluăm $C(x)$ în cuvinte de bloc peste puterile Frobenius gratuite $x^{2^e}$, absorbim termenul monic $x^m$ prin comutarea liniară de `0 T` $(c_{m-1}\oplus x)x^{m-1}$, și plătim faza HMR a tuturor celor $m-1$ produse de coeficienți prin `CZ_IF` (`0 T`), reconstruind doar cele $K$ puteri impare (sau $K=0$ în arborele `zero_tree` pentru $m\le 9$, exact $m-1$ `mul12` total — jumătate din Ruffini!).
   - **Față de reperul Consiliului 3 (`99.348 T` ambele sensuri):** scade la **`87.684 T`** (`-11.664 T` la `Q <= 876`; respectiv `79.500 T` proiectat la `Q = 888`).
   - **Față de reperul independent Chair Consiliu 4 (`79.188 T`):** nu îl depășește (`+8.496 T` la `Q = 876`), deci îl raportăm strict ca reper tehnic separat și ca dovadă constructivă a principiului evaluării multipunct cu ștergere HMR.

---

## 5. Alternativa 4 · Ordinea comprimată pe subcorpul $\mathbb{F}_{64}$ (`GROUP64`) și faza reevaluată `phase64` (`VERIFIED` la porți)

Spre deosebire de cercetarea anterioară de ordonare (`GROUP16`/`GROUP32`/`ORDERFREE`/`dyadic` din Consiliul 2), analizăm singura ordine indusă algebric de factorizarea pe subcorp care comprimă efectiv locatorul: baza $\mathbb{F}_2$-liniară inversabilă (`0 T`, rang 12 verificat exhaustiv pe `4.096` elemente, $\theta=54$, baza $\mathbb{F}_{64}=[1,70,130,270,548,1068]$) cu $x = u + \theta v$, $v=\mathrm{Tr}_{12/6}(x)=x+x^{64}\in\mathbb{F}_{64}$. Pe `80` cazuri (inclusiv clusterizarea tuturor celor 35 de rădăcini într-o singură clasă $\mathbb{F}_{64}$), toți coeficienții tuturor celor 64 de factori deplasați $\widehat{D}_v(U)$ rămân în $\mathbb{F}_{64}$ (`308` qubiți față de `420`, eliberând `112` qubiți), iar frontiera de fază scade la **`728` qubiți** (`98` markeri unari + `35 × 6` biți joși + `35 × 12` biți de amplitudine; `-22` qubiți față de `phase16`).

Exploatând gratuit cele 31 de monomuri înalte $R[2m]$ produse de transformarea Möbius `0 T` asupra indicatorului one-hot $R[0..63]$ (cu $H[97]$ resetat prin paritate la `727` fire vii, `0` HMR amânate), am verificat la nivel literal de poartă pe `1.064` cazuri (`1.024` ponderate $w_k^2$ + `40` dirijate) × toate cele **`4.095` măști independente** (`4.357.080` verificări de mască, plus permutări intra-coș și restaurare bit-exactă a băncii de măști):

| Protocol `phase64` (`VERIFIED`, `1.064 × 4.095` măști, 0 erori, 0 HMR amânate) | Frontieră $Q$ | Vârf $Q$ | T/slot | Total T | HMR | $\Delta$ T vs `pack16+phase16` (`20.937 T`) |
|---|---:|---:|---:|---:|---:|---:|
| **`phase64_Q876`** (păstrează 26/31 monomuri gratuite din `zeta`) | **728** | **876** | 596 | **20.860** | 18.718 | **−77** *(fără `pack16`)* |
| **`phase64_Q880`** (păstrează toate 31 monomuri gratuite) | **728** | **880** | 586 | **20.510** | 18.368 | **−427** *(fără `pack16`)* |
| **`phase64_Q858`** (DFS curat, 0 monomuri păstrate) | **728** | **858** | 638 | **22.330** | 20.188 | +1.393 *(dar −18 q sub `876`)* |

*(Notă de domeniu: `phase64` este verificat pe `1.064` cazuri locale, nu pe `102.400`, și economisește `77`–`427 T` numai în scenariul în care un factorizator pe subcorpul $\mathbb{F}_{64}$ livrează direct coșuri comprimate fără pasul `pack16`.)*

---

## 6. Surse matematice primare consultate

*(Metadate, teoreme și secțiuni verificate prin instrumentul web de căutare asupra surselor publice; nu revendicăm prioritate și nu pretindem citirea integrală dincolo de secțiunile menționate.)*

1. **A. Bostan, G. Lecerf, É. Schost (2003)**, *Tellegen's Principle into Practice*, Proc. ISSAC '03, §§3–4 (principiul transpunerii și produsul mijlociu), §6 (evaluare multipunct și interpolare transpusă) — https://inria.hal.science/inria-00071921
2. **G. Hanrot, M. Quercia, P. Zimmermann (2004)**, *The Middle Product Algorithm I: Speeding up the division and square root of power series*, AAECC 14(6):415–438; și **T. Mulders (2000)**, *On short multiplications and divisions*, AAECC 11(1):69–88 — baza descompunerii triunghiulare în loc din $U_{\text{key}}$.
3. **P. Giorgi, B. Grenet, D. S. Roche (2020)**, *Fast In-place Algorithms for Polynomial Operations: Division, Evaluation, Interpolation*, ISSAC 2020, https://arxiv.org/abs/2002.10304 — analiza limitelor de spațiu pentru evaluare multipunct în loc.
4. **Å. Björck, V. Pereyra (1970)**, *Solution of Vandermonde Systems of Equations*, Math. Comp. 24(112):893–903, §2 (algoritmul dual $V^T y = c$ prin factorizare bidiagonală).
5. **S. V. Fedorenko, P. V. Trifonov (2002/2006)**, *Finding roots of polynomials over finite fields*, IEEE Trans. Commun. 50(11):1709–1711, https://arxiv.org/abs/cs/0606035 — polinoame afine/linearizate și evaluare cu cod Gray.
6. **D. J. Bernstein, T. Chou, P. Schwabe (2013/2015)**, *McBits: fast constant-time code-based cryptography*, https://eprint.iacr.org/2015/610, §3 (FFT aditivă Gao–Mateer în timp constant pentru căutarea rădăcinilor peste $\mathbb{F}_{2^m}$).
7. **S. Gao, T. Mateer (2010)**, *Additive Fast Fourier Transforms over Finite Fields*, IEEE Trans. Inf. Theory 56(12):6265–6272, §§II–III — evaluare pe subspații afine în caracteristică 2.
8. **Google VQCC (2026)**, *Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI*, https://arxiv.org/pdf/2610.23832, §III.2, ec. (38)–(43).

---

## 7. Reproducere

Din `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_04\neon_global`, în PowerShell 7.5+:

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_04\neon_global'; $env:TMP=$env:TEMP=$PWD.Path
python -I -B ..\guard.py check.py
```

Fișiere produse exclusiv în `neon_global`: [REPORT.md](REPORT.md), [check.py](check.py), [receipt.json](receipt.json).
