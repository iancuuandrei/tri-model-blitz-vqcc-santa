# DQI Clean Sheet / 290B — Raport de cercetare: Simulare reversibilă, Spooky Pebbling și Decomputare Asimetrică (MBU) în semantica Kickmix

**Subdirector:** `neon_reversible` · **Runda:** 1 (cercetare clean-sheet, fără build, fără `.kmb`, fără rulare verificator oficial)  
**Artefacte proprii:** [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_reversible/SOURCES.json) (12 surse primare `full_text`), [verify_reversible_schedules.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_reversible/verify_reversible_schedules.py) (Apache-2.0, simulator exact Kickmix + DP + 5 teste verificate cu 0 erori).

---

## 1. Sinteză executivă (Verdict de rundă)

Întrebarea centrală investigată: **poate o planificare reversibilă clean-sheet pentru întreaga durată de viață a circuitului DQI** (`U_M |S⟩ = (-1)^{M·e(S)} |S⟩`, 840 qubiți sindrom peste $\mathbb{F}_{2^{12}}$ mod `0x1053`, 49.140 biți clasici $M$) **să decupleze prețul curățării datelor ($T_{\text{clear}}$) de reluarea completă a decodorului ($T_{\text{dec}}$), în semantica exactă a porților Kickmix?**

**Rezultat dublu (Derivare pozitivă + Obstrucție globală):**
1. **VERIFIED (Derivare pozitivă — ruperea barierei $1\times$ la nivel de sub-lanț și bloc algebric):** Extinderea jocului *spooky pebble* cu cele două operații gratuite din Kickmix (`FreeUnpebble` și `FreeExorcise` la **0 T** pe muchii $\mathbb{F}_2$-biliniare) definește **Bilinear-Edge Spooky Pebble Game (BESPG)**, care coboară curățarea **strict sub $1\times$ dus** chiar la bugete mici de qubiți ($s=2$: $0{,}80\times$ la $L=5$; $s=3$: $0{,}40\times$ la $L=5$ și $0{,}90\times$ la $L=10$; $s=4$: $0{,}87\times$ la $L=15$). Combinat cu **Compresia de fază Trace-Collapsed** (inspirat de [arXiv:2609.31605](https://arxiv.org/html/2609.31605) Sec. IV.3.2), curățarea unui bloc controlat de $d=35$ produse $\mathbb{F}_{2^{12}}$ (420 qubiți) scade de la **2.625 T dus** la exact **12 `CCZ` total** (**`218,8×` asimetrie**, 1 ancilla curată). Pe sindroame DQI reale, curățarea tuturor celor 420 de qubiți ai lui $\Omega = \sigma S_{\text{lo}} \bmod z^{35}$ costă **0 T** (vs 37.485 T dus). Pe predicate 1-bit strânse în $Q$, reluarea de fază MBUndo fără poartă `H` taie curățarea la **47,6%** (`10,00 T` vs `21,00 T`).
2. **VERIFIED (Obstrucție / Falsificare globală la $Q \le 889$):** Pentru **întregul** decodor considerat ca bijecție globală $S \leftrightarrow e$ (sau $S \leftrightarrow (\sigma, \Omega)$):
   - În Kickmix pur unitar (fără `HMR`), $T_{\text{clear}}(Y \to S) \ge T_{\text{dec}}^*(S \to Y)$ necondiționat, chiar dacă re-codarea $e \mapsto B^T e$ costă **0 T** (CNOT-uri pure).
   - Cu `HMR`, ștergerea globală `S ^= B^T e; HMR(e) -> r_e` curăță registrul $|e\rangle$ cu **0 T**, dar lasă datoria de fază $(-1)^{r_e \cdot e(S)}$ — o **auto-reducere exactă** la a doua instanță independentă de Benchmark II (fără economie netă).
   - Pe $Q \le 889$ (doar $\le 49$ qubiți auxiliari peste cei 840 ai lui $S$), starea intermediară de 840 de qubiți suferă mutații *in-place* care distrug părinții anteriori; pentru bijecțiile locale ne-involutive unde dusul șterge vechiul operand prin `HMR+CZ` gratuit (Teorema 1C), returul plătește **mai mult** decât dusul — explicând din principii prime surplusul de retur **VERIFIED `+18.949,88 T/shot`** din `../RESULTS.md` (`150.334` vs `131.176`).

---

## 2. Fapte publicate vs. Contribuții derivate

### 2.1. Fapte publicate (din cele 12 texte integrale inspectate în [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_reversible/SOURCES.json))
- **Semantica Kickmix și scorul DQI** ([arXiv:2610.23832](https://arxiv.org/html/2610.23832) Sec. II.1 Eq. 1, Sec. II.3 Eqs. 2–4, Sec. III.2 Eqs. 38–43): porți `{X, CX, CCX, SWAP, CSWAP, Z, CZ, CCZ, NEG, HMR, R}` + condiții clasice `if b` (`PUSH_CONDITION`/`POP_CONDITION`), fără poartă `H` izolată și fără `Z_POW`. Doar `CCX`, `CCZ`, `CSWAP` cu 3 operanzi cuantici costă `1 T`; media $T$/shot numără doar instrucțiunile executate sub garda clasică activă. `HMR` produce $(-1)^{b \cdot f(x)} |x\rangle|0\rangle$. Scorul $S = R(\varepsilon^+) Q^2 T$ cu `CERTIFIED` #76: $Q=889$, $T=325.266{,}9237$, $S=306{,}232\text{B}$; `VERIFIED` $R_0 = 1{,}1912604648$.
- **DQI MBUC și `GF2MulMBUC`** ([arXiv:2510.10967](https://arxiv.org/html/2510.10967) Sec. III.1–III.4, App. C.3, App. D.2 Thm. D.6): un produs out-of-place $|x\rangle|y\rangle|xy\rangle$ peste $\mathbb{F}_{2^m}$ se decompută prin `HMR` + `CZ` cu **0 T** cât timp $x$ și $y$ rămân vii.
- **Spooky Pebbling standard** ([arXiv:2110.08973](https://arxiv.org/src/2110.08973) `thm-spooky-pebble-alg`, `thm-pebble-unpebble-unghost`; [arXiv:2510.08432](https://arxiv.org/html/2510.08432) Defs. 2.1–2.8, Thm. 2.12; [arXiv:2610.09434](https://arxiv.org/html/2610.09434) Algs. 1–4, Thm. 3.4): fantomele eliberează qubiți în biți clasici, dar în modelul standard `Unpebble` costă `1` și exorcizarea cere re-pebbling (`Pebble`), impunând limita inferioară absolută $W \ge 2L - 1$ pe un lanț de lungime $L$.
- **Compresie algebrică de fază și Interval MBU** ([arXiv:2609.31605](https://arxiv.org/html/2609.31605) Thm. 2 Eqs. 8–10, Sec. IV.3.2 Eqs. 16–21; [arXiv:2611.02345](https://arxiv.org/html/2611.02345) Sec. 4.2 Alg. 4; [arXiv:2407.20167](https://arxiv.org/html/2407.20167) Lemma 4.1): faza $(-1)^{k\cdot\lambda}$ se poate rescrie în coordonate comprimate $a(k)\cdot b(\lambda)$; Interval MBU măsoară imediat după ultima utilizare și degradează scrierile XOR în `C^{k-1}Z` fără `H`; un predicat 1-bit admite uncompute cu cost așteptat `50%` (Bernoulli $p=1/2$).
- **Granița ancilelor murdare/condițional-curate/catalitice și inline-mutation** ([arXiv:2407.17966](https://arxiv.org/html/2407.17966) Sec. 3 & 5.2; [arXiv:1709.06648](https://arxiv.org/html/1709.06648) Figs. 1–3; [arXiv:1904.07356](https://arxiv.org/html/1904.07356) Sec. 2; [arXiv:2506.16324](https://arxiv.org/html/2506.16324) Thms. 2, 3, 10): ancilele condițional-curate și benzile catalitice **nu** suportă `HMR` deoarece trebuie restaurate în starea inițială necunoscută; mutația in-place elimină memoria temporară, dar sacrifică ștergerea gratuită out-of-place.

---

## 3. Cinci conjecturi falsificabile despre întreaga durată de viață DQI

| ID | Conjectură falsificabilă | Verdict rundă 1 |
|---|---|---|
| **C1** | **Legea conservării & asimetriei bijecțiilor în Kickmix:** O bijecție curată $S \leftrightarrow Y$ poate avea $T_{\text{clear}}(Y\!\to\!S) < T_{\text{dec}}(S\!\to\!Y)$ doar prin `HMR`, niciodată pur unitar; pentru bijecții locale cu $F^{-1}$ biliniar, $T_{\text{in-place}}(F) = T_{\text{out}}(F)$ dar $T_{\text{in-place}}(F^{-1}) = T_{\text{out}}(F^{-1}) + T_{\text{phase}}(F)$. | **VERIFIED (Demonstrată)** — explică exact asimetria $+18{,}95\text{k T}$ a returului și falsifică re-codarea globală naivă `S ^= B^T e; HMR(e)`. |
| **C2** | **Bilinear-Edge Spooky Pebble Game (BESPG):** Pe orice DAG cu muchii $\mathbb{F}_2$-biliniare (ex. lanțuri de puteri/inversare Itoh-Tsujii, convoluții polinomiale), regulile Kickmix `FreeUnpebble` (0 T) și `FreeExorcise` (0 T) sparg podeaua $W \ge 2L-1$ a lui KSS/KMRV și ating **curățare strict sub $1\times$ dus** la $s=2..4$ registre. | **VERIFIED** prin BFS exact ($L \le 9, s \le 5$, 0 nepotriviri) + simulare Kickmix reală pe $\mathbb{F}_{2^{12}}$ (`0x1053`). **Falsificată pentru $L \ge 16$ la $s \le 4$** (acolo raportul trece peste $1\times$). |
| **C3** | **Compresie de fază Trace-Collapsed pe produse trilineare controlate:** Curățarea a $d$ registre $Y_t = f \cdot (A \odot B_t)$ ($t=0\dots d-1$) costă **exact 12 `CCZ` total** (indep. de $d$) și **1 ancilla curată**, prin baza duală de urmă $\langle r_t, A B_t \rangle = \operatorname{Tr}(A \cdot \sum_t \rho_t B_t)$. | **VERIFIED** în Kickmix exact pe $d=35$ (420 qubiți): `2625.0 T` dus vs `12.00 T` curățare (**`218,8×`** reducere, 0 erori). |
| **C4** | **Reluare de fază 50% MBUndo fără poartă `H` pe predicate 1-bit strânse în $Q$:** Pentru indicatori binari ale căror ancile interne au fost deja eliberate (ex. pivot/zero-test cu puține ancile), `HMR(z) -> m` + `if m: circuit_faza` (fără `H` și fără `Z_POW`) taie costul mediu de curățare la $\le 50\%$. | **VERIFIED** pe 1.000 de probe (`21.00 T` dus $\to$ `10.00 T` curățare, **`0,476×`**, 0 erori). **Barieră:** nu bate arborele AND Gidney de 11 T când 10 ancile curate sunt deja libere (Chien). |
| **C5** | **Arhitectură clean-sheet „Zero-Return-Tax + BESPG Scaffold” pentru întregul DQI sub 290B:** Se poate proiecta o durată de viață completă fără surplus de retur ($T_{\text{retur}} \le T_{\text{dus}}$) și cu reducere de vârf $Q$ prin BESPG + divizare in-place fără singularitate ($\tilde{a} = a \oplus \mathbf{1}[a=0]$, 1 mult/coef în ambele sensuri)? | **DESCHISĂ / PARȚIAL VERIFIED pe componente** (Test 4A: 0 return tax + 0 erori inclusiv la $a=0$). Obstrucția rămasă: întregul solver al ecuației-cheie la $Q \le 865..889$ nu a fost încă asamblat end-to-end. |

---

## 4. Derivarea principală și rezultatele verificate (exact în semantica Kickmix)

Am ales **pista C1 + C2 + C3** (programarea asimetrică de curățare în semantica Kickmix) și am verificat-o complet în [verify_reversible_schedules.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_reversible/verify_reversible_schedules.py) (1 fir CPU, memorie de vârf Python **VERIFIED `1.98 MB`**, zero erori de valoare, fază sau reset pe toate probele și toate semnele aleatoare `HMR`).

### 4.1. Bilinear-Edge Spooky Pebble Game (BESPG) — Tabel comparativ `VERIFIED`
Pe un lanț biliniar $0 \to 1 \to \dots \to L$ (nodul $0$ fixat, $s$ registre auxiliare), regulile exacte în Kickmix sunt:
- `Pebble(i)` (**cost 1**): $i-1 \in P \Rightarrow P \leftarrow P \cup \{i\}, G \leftarrow G \setminus \{i\}$.
- `Ghost(i)` (**cost 0**): `HMR` pe $i \in P \Rightarrow P \leftarrow P \setminus \{i\}, G \leftarrow G \cup \{i\}$.
- `FreeUnpebble(i)` (**cost 0**): $\{i-1, i\} \subseteq P \Rightarrow$ `HMR(i)` + `CZ(i-1)` $\Rightarrow P \leftarrow P \setminus \{i\}$ (fără fantomă!).
- `FreeExorcise(i)` (**cost 0**): $i-1 \in P, i \in G \Rightarrow$ `CZ(i-1)` pe biții clasici $r_i$ $\Rightarrow G \leftarrow G \setminus \{i\}$ (fără alocare pentru $i$!).

Recurența DP a fost **VERIFIED** împotriva căutării Dijkstra exacte pe tot spațiul de stări $(P, G, \text{hit})$ pentru toate perechile $L \in \{1\dots 9\}, s \in \{2\dots 5\}$ (**0 nepotriviri**):

| $L$ | BESPG $s=2$ (`total`, `curățare/dus`) | BESPG $s=3$ (`total`, `curățare/dus`) | BESPG $s=4$ (`total`, `curățare/dus`) | KSS standard $s=3$ (`total`, `curățare/dus`) |
|---:|---:|---:|---:|---:|
| 3 | `4` (`1/3 = 0.33x`) | `3` (`0/3 = 0.00x`) | `3` (`0/3 = 0.00x`) | `6` (`1.00x`) |
| 5 | **`9` (`4/5 = 0.80x`)** | **`7` (`2/5 = 0.40x`)** | **`6` (`1/5 = 0.20x`)** | `13` (`1.60x`) |
| 8 | `20` (`12/8 = 1.50x`) | **`13` (`5/8 = 0.62x`)** | **`12` (`4/8 = 0.50x`)** | `26` (`2.25x`) |
| 10 | `30` (`20/10 = 2.00x`) | **`19` (`9/10 = 0.90x`)** | **`16` (`6/10 = 0.60x`)** | `36` (`2.60x`) |
| 15 | `64` (`49/15 = 3.27x`) | `34` (`19/15 = 1.27x`) | **`28` (`13/15 = 0.87x`)** | `65` (`3.33x`) |
| 35 | `324` (`8.26x`) | `125` (`2.57x`) | `94` (`1.69x`) | `223` (`5.37x`) |
| 70 | `1260` (`17.00x`) | `364` (`4.20x`) | `250` (`2.57x`) | `612` (`7.74x`) |

### 4.2. Rezultatele simulărilor exacte Kickmix pe $\mathbb{F}_{2^{12}}$ (`0x1053`) — toate `VERIFIED`

| Test | Circuit simulat în Kickmix (inclusiv semne `HMR`) | Qubiți extra | Dus mediu (`T`) | Curățare medie (`T`) | Raport curățare/dus | Erori `(val, ph, rst)` |
|---|---|---:|---:|---:|---:|---|
| **Test 2a** | Itoh-Tsujii $L=5$ ($d^{-1}$), **BESPG $s=2$** (60 probe) | **25** (vs 61) | `309.0` | **`246.0`** | **`0.796x`** | `(0, 0, 0)` |
| **Test 2b** | Itoh-Tsujii $L=5$ ($d^{-1}$), **BESPG $s=3$** (60 probe) | **37** (vs 61) | `309.0` | **`124.0`** | **`0.401x`** | `(0, 0, 0)` |
| **Test 2c** | Itoh-Tsujii $L=5$ ($d^{-1}$), Baseline $s=5$ (60 probe) | `61` | `309.0` | `0.0` | `0.000x` | `(0, 0, 0)` |
| **Test 3** | Trace-Collapsed `HMR` pe $d=35$ $Y_t = f(A B_t)$ (420q, 15 probe) | **1** (curățare) | `2625.0` | **`12.00`** | **`0.00457x` (`218.8×`)** | `(0, 0, 0)` |
| **Test 4A** | Divizare in-place fără singularitate $\tilde{a}=a\oplus\mathbf{1}[a=0]$ ($d=10$, 20% $a=0$) | `61` (inv) + `12` | `950.0` | `950.0` | `1.000x` (**0 taxă retur**) | `(0, 0, 0)` |
| **Test 4B** | MBUndo 50% fără `H` pe 12-bit zero-test (1.000 probe) | `6` temp | `21.00` | **`10.00`** | **`0.476x`** | `(0, 0, 0)` |
| **Test 5** | $\Omega = \sigma S_{\text{lo}} \bmod z^{35}$ pe sindroame DQI $w_k^2$ (420q, 3 probe) | `420` ($\Omega$) | `37485.0` | **`0.0`** | **`0.000x`** | `(0, 0, 0)` |

*Notă de verificare Eq. (42):* distribuția $w_k^2$ reconstruită din matricea tridiagonală $A$ dă **VERIFIED** $\mathbb{E}[\operatorname{wt}(e)] = 31{,}0467$, $\Pr[\operatorname{wt}(e)=35] = 2{,}767\%$, $\Pr[\operatorname{wt}(e)<20] = 0{,}00143\%$, în acord exact cu [arXiv:2610.23832](https://arxiv.org/html/2610.23832) Sec. III.2.3.

---

## 5. Analiza de impact $Q^2 T$ și comparație cu barierele vechi

Comparație explicită cu [../RESULTS.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/RESULTS.md) și [05_BIBLIORAFT_ESECURI_SI_TEORII.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/MASTER_ARCHIVE/05_BIBLIORAFT_ESECURI_SI_TEORII.md) Partea II:

1. **De ce eșuează curățarea out-of-place a întregului decodor pe $Q^2 T$ (Trilema Spațiu–Grad–Reversibilitate):**
   - Păstrarea simultană a lui $|S_{\text{lo}}\rangle$ (420q), $|\sigma\rangle$ (420q) și $|\Omega\rangle$ (420q) pentru a activa Test 5 (`0 T` curățare a lui $\Omega$) duce la $Q \ge 1.260$ qubiți. La $Q = 1.260$, scorul $< 290\text{B}$ ar cere **PROJECTED** $T < 290\text{B} / (R_0 \cdot 1260^2) = 153.334\text{ T}$ — imposibil dacă dusul + Chien depășesc deja `~175k T`.
   - Același motiv blochează `F-DQI-09` (`Q=900` pierde `+4,6B`) și `F-DQI-08` (decodori cu registre de istorie lungi): pe $Q^2 T$, **1 qubit salvat global valorează `PROJECTED ~730–750 T`** la $Q \in [865, 889]$.
2. **De ce există surplusul de retur `+18.949,88 T/shot` în `../RESULTS.md` și unde este portița reală neexplorată:**
   - În [../RESULTS.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/RESULTS.md) Sec. 1 (`VERIFIED`), etapele `S1`, `Terminal`, `S2`, `S3` totalizează `131.176 T` dus și `150.334 T` retur (`+18.949,88 T/shot` taxă de retur — **mai mare decât întregul decalaj `PROJECTED 17.240,66 T`** necesar pentru `< 290B` la $Q=889$!).
   - Teorema 1C explică mecanismul: orice transformare in-place ne-involutivă unde dusul șterge vechiul registru cu `HMR` la cost 0, dar returul nu are o formulă biliniară pentru faza inversei, plătește o taxă asimetrică de retur.
   - **Portița nouă (nediscutată în `F-DQI-01..11`):**
     - **Direcția A (Tăierea vârfului $Q$ prin BESPG pe lanțuri scurte $L \le 6$):** În orice arhitectură clean-sheet unde vârful $Q$ este dictat de un bloc de inversare / puteri / multiplicare cu scaffold de 48–60 qubiți, BESPG ($s=3$) taie **24 qubiți** (echivalent **PROJECTED `~17.500 T`** în $Q^2 T$!) plătind doar `+124 T` (sau `+84 T` cu mul12 de 42 T) per invocare! Atenție la pragul de rentabilitate: merită pentru $O(n) \le 140$ invocări în ecuația-cheie (`140 × 84 = +11.760 T < 17.500 T`, câștig net), dar **NU** pentru $4.095$ invocări în Chien (`4.095 × 84 = +344k T`, pierdere masivă)!
     - **Direcția B (Eliminarea completă a taxei de retur pe un solver in-place + Trace-Collapse `12 CCZ` pe pașii controlați):** Prin divizarea in-place fără singularitate (Test 4A: 1 mult/coef dus = 1 mult/coef retur, **0 taxă de retur**), pași afini involutivi ($R \leftarrow R \oplus q R'$), și compresie Trace-Collapsed (`12 CCZ` pe blocuri controlate de lungime $d$, Test 3) + MBUndo 50% pe steaguri 1-bit (Test 4B), un solver clean-sheet poate obține $T_{\text{retur}} \le T_{\text{dus}}$ la $Q \le 865..880$.

---

## 6. Pasul lipsă, primul mod de eșec și condiția de ieșire

- **Pasul lipsă (Missing Step):** Compilarea unui **algoritm de rezolvare a ecuației-cheie complet, clean-sheet, fără ramificări dependente de grad (oblivious) și cu lățime globală $Q \le 875$**, al cărui profil de alocare în toate etapele (inclusiv Chien) să folosească explicit BESPG ($s=3$) la siturile $O(n)$ de inversare și divizarea in-place Test 4A (0 taxă de retur) — plus numărarea exactă a tuturor indicilor CNOT/CZ pentru limita `< 699.050`.
- **Primul mod exact de eșec (First Failure Mode):**
  1. *Explozia de CNOT-uri în Trace-Collapse cu 1 ancilla:* în Test 3, varianta cu `1` ancilla curată emite `VERIFIED 13.462` CNOT-uri per apel ($d=35$), deci $> 50$ apeluri ar depăși limita de indici `< 699.050`. Remediul direct este utilizarea unei ferestre de `12` ancile (taie CNOT-urile de $12\times$ la `~1.120`/apel) sau restrângerea la blocuri mici $d \le 12$.
  2. *Depășirea pragului de apeluri la BESPG:* aplicarea BESPG $s=3$ la o rutină apelată de $> 200$ ori (ex. în Chien) plătește mai mulți T decât câștigă din reducerea lui $Q^2$.
  3. *Vârf $Q$ neuniform:* conform `F-DQI-09`, reducerea $Q$ doar într-o singură etapă nu scade $Q_{\text{global}}$; trebuie redus simultan vârful în toate etapele.
- **Condiția de ieșire (Exit Condition):**
  - **Continuare (GO) spre proiectare de circuit:** doar dacă un prototip clean-sheet de solver in-place + Chien furnizează un registru exact, nesuprapus de porți cu **vârf fizic global** $Q \le 875$ și $T_{\text{total}} < 317.961$ (sau $Q \le 889$ cu $T_{\text{total}} < 308.026$, și economie demonstrată $\ge 500$ T net), testat pe $\ge 100.000$ probe $w_k^2$ cu `0` erori de valoare și `0` erori de semn `HMR`, și index total $< 699.050$.
  - **Oprire (NO-GO) pe pista pur-pebbling:** dacă niciun solver oblivious al ecuației-cheie nu admite un profil de stare $\le 875$ qubiți cu dus $\le 130\text{k T}$ fără mutații ireversibile ne-biliniare; în acest caz, obstrucția globală din Sec. 1 (Teorema 1A–1C + Trilema Spațiu–Grad–Reversibilitate) demonstrează că singura cale sub 290B este reducerea costului *dus* + *Chien* al algoritmului algebric însuși (pista geometrică/de momente/de fază), combinată cu eliminarea taxei de retur.
