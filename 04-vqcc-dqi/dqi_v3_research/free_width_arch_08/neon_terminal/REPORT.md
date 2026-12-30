<!-- SPDX-License-Identifier: Apache-2.0 -->
# Combinarea transformării terminale cu faza Chien · `neon_terminal`

**Verdict (rezultat negativ structural, cu martori reproductibili și prototipuri de porți la $Q = 889$; `build = false`, `net_saving = null`).** Am investigat cinci familii distincte de combinare a ieșirii terminale $(A, B)$ (respectiv $(D, N)$) cu faza Chien — incluzând interpolanți echivalenți doar pe suport ($K_0$ necompletat, interpolantul radical $V = W^{-1} \bmod A$ cu $W^2 = (AB)'$ și ridicarea coprimă $G_W$), evaluarea cotangentă/reziduală pe 2.048 de cuadratice ireductibile ale lui $2X^{4096} + 2X + 1$ în $\mathbb{F}_{4096^2}$, prototipuri reale pe porți pentru scanarea neliniară directă fără transformare terminală (`177` T/pt la `889` Q) sau pe $(A, W)$ (`57` T/pt la `889` Q), precum și reducerea transpusă a măștilor $\langle P \bmod D, S \rangle$. **Niciuna dintre cele cinci familii nu intră în bugetul disjunct la $Q = 889$** — nici sub `132.891,80` T (reperul `#76` `S3 + Chien`), nici sub plafonul combinat `140.753,47` T rămas pentru 285 B după minimul de rang pe cele 52 de schimbări de hartă. Păstrăm **#76 CERTIFIED** la **306,231705418 B** (`889 Q`, `325.266,923695` T taxate). Nu raportăm niciun scor nou și nu propunem build.

---

## 1. Interpolanți echivalenți doar pe suport și rigiditate algebrică (`VERIFIED`, 103.078 probe)

La ieșirea recurenței H la grad $k \in \{0, \dots, 35\}$, pe cele 71 de cuvinte (865 de fire vii cu mediul) se află $(A, B)$ în $X = 1/z$, cu scara omisă $t = A_k \neq 0$, $A = t D_{\text{monic}}$, $B = Q_{\text{monic}}/t$ și $A'(x) B(x) w_x = 1$ pe suportul $\mathrm{supp}(A)$. Spre deosebire de [involution.py](../../free_width_arch_06/chair/involution.py), care forțează anularea pe completarea fără pătrate $F_k$ prin $K_{\text{inv}} = F_k((D' B)^{-1} \bmod A)$, am verificat pe toate cele **103.078** de traiectorii reale (`102.400` ponderate + `14` istorice + `664` dirijate, cu `0` erori și potrivire exactă SHA-256 cu `involution.py` pe toate trei loturile):

1. **Involuția directă necompletată $(A, B) \leftrightarrow (A, K_0)$, $K_0 = (A' B)^{-1} \bmod A$:** invariantă la scara $t$, coincide cu $K_{\text{inv}}$ pe $\mathrm{supp}(A)$, dar **diferă ca polinom** de $K_{\text{inv}}$ pe **`99.578 / 99.582`** cazuri ponderate completate, **`14 / 14`** istorice și **`597 / 616`** dirijate. Elimină complet înmulțirea/împărțirea cu $F_k$ și lanțul `detect(D)`. Pe toate cele 4.026 de puncte din `SCAN`, $A(x) = 0 \iff D(x) = 0$ (inclusiv la $k = 0$, unde $A(x) = t \neq 0$), iar toate cele **259 de relații de scurtare `trace_scan`** $\bigoplus \mathrm{Tr}(A(x)^3) = 0$ au trecut cu **`0`** abateri pe `1.190` intrări acoperind toate cele 36 de grade $k = 0 \dots 35$.
2. **Interpolantul radical invariant la scară $V = W^{-1} \bmod A$, unde $W(X) = \sqrt{\text{coeff}}((AB)') = \tilde{A}_0 \tilde{B}_1 + \tilde{A}_1 \tilde{B}_0$:** se obține **fără reducere `mod A`** ($\deg W < k$), este simetric în $(A, B)$ (înainte de schimbul de paritate) și invariant la $t$. Pe suport satisface $V(x) = \sqrt{w_x}$, $V^2 \equiv K_0 \pmod A$, iar faza Chien rămâne identică prin remapare liniară **0 T** a măștii clasice $\mu_x \mapsto \sqrt{\mu_x}$ (verificată pe toate cele `144` perechi de bază, păstrând identic măștile nule și cele 259 de închideri).
3. **Ridicarea coprimă la grad fix 35 și martori de completare:** pentru $D = F_k A$, definim $G_W = F_k W + [k < 35]\cdot A$ ($\deg G_W \le 34$). Pe $\mathrm{supp}(A)$ avem $G_W = F_k W \neq 0$, iar pe rădăcinile lui $F_k$ avem $G_W = A \neq 0$, deci $\gcd(G_W, D) = 1$ pe **103.078 / 103.078** intrări (`4.211` verificate prin inversare euclidiană completă de grad 35). Prin contrast, completarea naivă $X^{35-k}$ strică proprietatea fără pătrate pe `90.078` ponderate ($k \le 33$), iar inversarea naivă a lui $B$ modulo $D = F_k A$ eșuează deoarece $X \mid \gcd(B, F_k)$ pe **`7` cazuri ponderate reale** (primul martor: `weighted`, index `12.192`, $k = 28$, $B_0 = F_{28,0} = 0$).
4. **Contraexemplu pentru raportul euclidian parțial $U_r / R_r$:** oprirea anticipată a lui Euclid la pasul $r$ ($U_r W_0 + V_r A = R_r$) produce indeterminarea $0/0$ la rădăcini active $x \in \mathrm{supp}(A)$ ori de câte ori $\gcd(A, U_r) \neq 1$. Pe toate cele `2.818` intrări ponderate de grad $k = 35$, eșecurile la $r = 1, 2, 4, 8, 17$ sunt **`25, 33, 29, 27, 14`** pentru $A' B \bmod A$ (martor: pasul `1`, index local `17`, rădăcină comună $x = 788 \in \mathrm{SCAN}$) și **`31, 29, 22, 20, 16`** pentru $W$ (martor: pasul `1`, index local `27`, rădăcină $x = 3.263 \in \mathrm{SCAN}$).
5. **Rigiditate și asimetria gradului 35 vs. 17:** limita Kloosterman din [astra_exit](../../free_width_arch_06/astra_exit/REPORT.md) (`654` T pentru scară arbitrară, `710` T DP / `766` T martor pentru scară fixă) rămâne identică pentru **orice** bijecție liniară $\sigma(w)$ (verificată pe toate cele 12 puteri Frobenius $w^{2^r}$, bias `515`). Decisiv, spre deosebire de S3 din `#76` (unde $D' = \tilde{D}_1^2$ are grad 17 în $X^2$ și înjumătățește inversarea la grad 17), $W = \sqrt{(AB)'}$ are grad **34** în $X$, deci nici $K_0$, nici $V$ nu reduc inversarea de grad 35 la grad 17. Chiar doar rândurile joase ale transpusului euclidian de grad 35 costă `99.960` T (`132.216` T pe celule), plus `43.965,04` T Chien = **`143.925`–`176.181` T**.

---

## 2. Evaluarea cotangentă/reziduală în $\mathbb{F}_{4096^2}$ (2.048 de cuadratice) (`VERIFIED`)

O arhitectură cu adevărat diferită înlocuiește **simultan** S3 și testul de zero Chien prin **Teorema Reziduurilor pe $\mathbb{P}^1(\overline{\mathbb{F}}_{4096})$**. Alegem $Q_2(X) = 2 X^{4096} + 2 X + 1 = \prod_{\mathrm{Tr}(d)=1} (4 X^2 + 2 X + d)$:
- Pentru orice $x \in \mathbb{F}_{4096}$, $Q_2(x) = 1$, iar derivata sa este constantă, $Q_2'(X) = 2$.
- Toate cele `2.048` de cuadratice au termenul liniar $2X \neq X$ și sunt **100% disjuncte** de toate cele 36 de completări $F_k$ (`73.728 / 73.728` evaluări $F_k(y_d) \neq 0$ verificate).
- Pentru interpolantul clasic $P(X)$ al măștilor ($\deg P \le 4.095$, $P(x) = \mu_x$ pe `SCAN`, $P(x) = 0$ pe `FULL[:70]`, verificat pe toate cele `4.096` puncte), funcția rațională proprie $R(X) = P(X)/Q_2(X)$ are reziduuri $\alpha_d = P(y_d)/2$ la rădăcinile $y_d = 2^{-1}(s_d + \theta)$ ale lui $Q_2$. Întrucât $R(X) N(X)/D(X) = O(X^{-2})$ la infinit, iar scara $t$ și completarea $F_k$ **se simplifică identic** în $N(y_d)/D(y_d)$:

$$\Phi = \sum_{x \in \mathrm{SCAN}} [D(x) = 0]\cdot \mathrm{Tr}(\mu_x w_x) = \sum_{\mathrm{Tr}(d) = 1} \mathrm{Tr}_{\mathbb{F}_{4096^2}/\mathbb{F}_2}\!\left(\frac{P(y_d)}{2} \cdot \frac{N(y_d)}{D(y_d)}\right).$$

**Verificare numerică (`934` intrări acoperind toate cele 36 de greutăți $k = 0 \dots 35$):** `0 / 14` erori istorice, `0 / 664` dirijate, `0 / 256` ponderate și **`0` numitori nuli** $D(y_d) = 0$.

**Două obstrucții decisive:**
1. **Polii paraziți ai lui $B$ pe interfața $(A, B)$:** pornind doar din $(A, B)$, identitatea Bézout $CB + QA = 1$ dă $\frac{1}{AB} = \frac{C}{A} + \frac{Q}{B}$. Înlocuirea lui $N/D$ prin $1/(AB)$ eșuează pe **`454 / 934` cazuri (`48,6%`)** (`9/14` istorice, martor index `0`, $k=31$, $\Phi=1$, $1/(AB) \mapsto 0$, $Q/B \mapsto 1$; `325/664` dirijate; `120/256` ponderate) și atinge chiar un pol efectiv $B(y_d) = 0$ (`directed`, index `48`, $k = 10$, $d = 2.577$). Pe toate cele `933` cazuri fără pol pe $Q_2$, $\frac{1}{AB} \oplus \frac{Q}{B} = \Phi$ exact (`0` erori), dovedind că eroarea provine integral din polii lui $B$.
2. **Bariera de cost chiar pornind din $(D, N)$:** sunt necesare minimum $M \ge 2.048$ cuadratice ($2M \ge 4.095$ grade de libertate peste $\mathbb{F}_{4096}$; polii în $\mathbb{F}_{4096}^*$ sunt excluși de rădăcinile arbitrare ale lui $A$, iar extensiile cubice/superioare agravează costul). Deși pragul necondiționat de grad ANF este `22` T/cuadratică (`45.056` T), cel mai bun circuit verificat de urmă duală în $\mathbb{F}_{2^{24}}$ ([s3_chien_s2_council_01](../../s3_chien_s2_council_01/RESULTS.md)) costă `158` T la `910` Q (`323.584` T), respectiv `225` T la `889` Q (**`460.800` T**, minim `428.032` T sub limita de plată `209` T din `OBSTRUCTIONS.md`). Pentru a egala reperul `S3 + Chien` (`132.891,80` T) ar fi necesar un apel $\mathbb{F}_{2^{24}}$ de **$\le 64,89$ T la 889 Q**, aproape de costul actual de `59` T pentru $\mathbb{F}_{2^{12}}$ (jumătate de lățime).

---

## 3. Scanare cotangentă directă: limite ANF și prototipuri pe porți la $Q = 889$ (`VERIFIED`)

Evaluarea directă pe `SCAN` evită transformarea terminală și completarea $F_k$, dar plătește inversa punctuală pe fiecare poziție activă (`[4.019,804; 4.020,367]` puncte medii active deduse exact din formula `#76`; folosim conservator `4.019,804`):

- **Teoreme necondiționate de grad ANF (HMR la `0` T, lățime nelimitată, indiferent de valorile „don't-care” pe numitori nuli):** verificate exhaustiv prin transformata Möbius pe $\mathbb{F}_4, \mathbb{F}_8, \mathbb{F}_{16}$ și algebric/Möbius pe $\mathbb{F}_{4096}$:
  - $F_W(a, w) = [a = 0]\cdot \mathrm{Tr}(\sqrt{\mu_x}/w)$ are grad $\ge 2b - 1 = \mathbf{23} \implies \ge \mathbf{21}$ T/punct (`84.415,88` T);
  - $F_{AB}(a, a', b) = [a = 0]\cdot \mathrm{Tr}(\mu_x/(a'b))$ are grad $\ge 3b - 2 = \mathbf{34} \implies \ge \mathbf{32}$ T/punct (`128.633,73` T).
- **Prototip `Cell_AW_57` (57 T, exact 889 Q, 24 de auxiliare):** construiește arborele echilibrat al testului $[a = 0]$ păstrând doar 3 fire $(r, q_2, z)$ (`11 + 8` T), norma $N(u) \in \mathbb{F}_{64}$ (`15` T, 6 fire), $u_1' = z u_1$ (`6` T, 6 fire) și `phase17(N(u), u_1')` (`17` T, 9 fire; vârf exact $3 + 6 + 6 + 9 = 24 \implies Q = 889$). **VERIFIED** pe **toate cele 103.078 de probe terminale reale** la $x_0 = 2.084 \in \mathrm{SCAN}$ (`790` rădăcini, `27` nerădăcini cu $W(x_0) = 0$; `40` HMR, `4.123.120` benzi HMR), plus `8.192` cazuri de margine (inclusiv $w = 0, a \neq 0$) și control negativ HMR: **`0` erori** de valori, restaurare, fază sau semne HMR. (Varianta fără recalculare: `49` T la `897` Q, verificată tot pe 103.078 probe.) **Obstrucție:** doar faza Chien costă **`229.128,83` T** la `889` Q (`196.970,40` T la `897` Q), la care se adaugă obținerea lui $(A, W)$ din $(A, B)$ — păstrarea lui $B$ duce la `1.309` Q (penalizare $Q^2$ de **`2,168×`**), iar ștergerea lui $B$ din $(A, W)$ cere rezolvarea $A' B \equiv W^2 \pmod A$, echivalentă cu un apel S3 (`+88.926,76` T).
- **Prototip `Cell_AB_177` (177 T, exact 889 Q, 0 T transformare terminală):** calculează $N_{\text{prod}} = N(\tilde{a}')N(b)$ (`45 + 30` T), $u_1 = (a_0+a_1)(b_0+b_1)+a_0 b_0$ (`30 + 30` T), $z = [a=0]$ (`11 + 8` T), $z u_1$ (`6` T) și `phase17` (`17` T). **VERIFIED** pe **toate cele 103.078 de probe reale** (`42` nerădăcini cu $A'(x_0) = 0$ sau $B(x_0) = 0$; `76` HMR, `7.833.928` benzi HMR), plus `8.192` cazuri de margine și control negativ HMR: **`0` erori**. Cost total proiectat: **`711.505,32` T** la `889` Q (`365.802,17` T chiar la estimatul `91` T/pt în `909` Q).

---

## 4. Reducerea transpusă a măștilor $\langle P \bmod D, S \rangle$ (`VERIFIED`)

Am verificat cu **`0 / 934` erori** (toate cele 36 de greutăți $k = 0 \dots 35$, invariant la $t$ și $F_k$) identitatea exactă $\Phi = \mathrm{Tr}(\sum_{j=0}^{34} (P \bmod D)_j S_j) = \mathrm{Tr}(\sum_{j=0}^{k-1} (P \bmod A)_j S_j)$, care elimină complet atât S3, cât și scanarea Chien. Aceasta este însă blocată dublu: (1) la tăietura terminală $(A, B)$ momentele $S_0 \dots S_{34}$ sunt indisponibile (păstrarea lor cere `+420` Q, iar recuperarea cere inversarea $C = B^{-1} \bmod A$); (2) chiar cu $S$ gratuit, reducerea Horner a lui $P$ ($\deg 4.095$) modulo $D$ cuantic costă `142.100` produse/sens (`11.936.400` T dus–întors la `42` T), iar Paterson–Stockmeyer cere minimum `11 × 420 = 4.620` auxiliare ($Q \ge 5.485$) și `≥ 258.720` T optimist.

---

## 5. Contabilitate disjunctă la $Q = 889$ (`PROJECTED`, fără scor nou)

Ancorare exactă în [evidence.json](../../architecture_review_07/evidence.json) și [BRIEF.md](../BRIEF.md): `#76 CERTIFIED` are `306,231705418 B`, `889 Q`, `325.266,923695` T taxate (`S3 = 88.926,763743` T, `Chien = 43.965,040407` T, împreună **`132.891,804150` T**). Cu subtotalul regulat `0→35` de `148.858` T (și minimul `13.104` T pentru cele 52 de schimbări separate de hartă), bugetul rămas pentru **întregul rest al circuitului** (controale, salturi, depășiri de hartă **plus** înlocuirea comună `terminal + S3 + Chien`) la `889 Q` este **`153.857,47` T** (respectiv **`140.753,47` T** după minimul de hartă) sub `285 B`, **`146.064,26` T** sub `290 B` și **`156.685,86` T** sub `300 B`.

| Familie combinată Terminal + Chien | Înlocuiește | Prag necondiționat (T) | Cost realist `PROJECTED` la 889 Q (T) | Diferență față de `140.753` T (285 B) | Obstrucție principală |
|---|---|---:|---:|---:|---|
| **A.** $K_0$ necompletat / $V = W^{-1}\bmod A$ + Chien vechi | Terminal + S3 | 654 (rang interfață) + 43.965 | 143.925 (doar rânduri joase) – 176.181 | **+3.172 .. +35.428** | Inversare grad 35 nu se înjumătățește la 17; control coerent pentru $k$ lipsă |
| **B.** Reziduuri cotangente $\mathbb{F}_{4096^2}$ (2.048 cuadratice) | S3 + Chien (din $D, N$) | 45.056 (grad ANF 24) | **460.800** (`323.584` la `910` Q) | **+320.047** | Polii lui $B$ invalidează $(A, B)$ (48,6% erori); cere apel $\mathbb{F}_{2^{24}} \le 64,9$ T |
| **C.** Scanare directă $(A, B)$ (`Cell_AB_177`, 0 T terminal) | Terminal + S3 + Chien | 128.634 (grad ANF 34) | **711.505** (`365.802` la `909` Q) | **+570.752** | Inversă punctuală de două cuvinte + recalculare în 24 de auxiliare |
| **D.** Scanare pe $(A, W)$ (`Cell_AW_57`) | Terminal + S3 + Chien | 84.416 (grad ANF 23) | **229.129** (+88.927 S3 pt. $B$ sau 1.309 Q) | **+88.375** (+S3) | Ștergerea lui $B$ din $(A, W)$ este un S3; păstrarea lui $B$ dublează $Q^2$ |
| **E.** Reducere transpusă $\langle P \bmod D, S \rangle$ | S3 + Chien (cere $S$) | — | **11.936.400** (Horner) / 258.720 la 5.485 Q | **+11.795.647** | $S_0 \dots S_{34}$ lipsesc la $(A, B)$; stocare masivă la BSGS |

**Concluzie operațională.** Toate cele cinci modalități de fuziune terminal + Chien izbesc o barieră structurală clară: pe $(A, B)$ fără S3 costul inversării punctuale explodează (cel puțin `32` T/pt necondiționat și `177` T/pt măsurat la `889` Q), pe $(A, W)$ ștergerea lui $B$ reintroduce un S3 complet iar scanarea rămâne la `57` T/pt, pe $(D, N)$ evaluarea reziduală pe 2.048 cuadratice elimină complet S3 și testele de zero dar cere o primitivă $\mathbb{F}_{2^{24}}$ de sub `65` T la `889` Q (de 3,5× mai ieftină decât stadiul actual), iar interpolanții echivalenți doar pe suport ($K_0$, $V$) scapă de completarea $F_k$ și de `detect(D)` dar păstrează inversarea modulară de grad 35.

---

## 6. Reproducere și fișiere livrate

Executat strict cu prefixul din mandat prin `python -I -B ..\guard.py check.py` din acest director (CPU single-core, `CUDA_VISIBLE_DEVICES=""`, vârf măsurat **`129.146.880` octeți RSS**, `67,568` s, zero scrieri externe, fără KMB/verificator). Prototipurile de porți acoperă o singură celulă Chien pe toate cele 103.078 de probe; valorile globale (`complete_Q`, `complete_T`, `HMR`, `net_saving`) rămân `null`, `build = false`.

- [check.py](check.py) — script determinist Apache-2.0 pentru toate cele cinci experimente (suportă `--replay`).
- [receipt.json](receipt.json) — recipisa completă deterministă (`VERIFIED` + `PROJECTED`, fără timpi sau memorie).
- [handoff.json](handoff.json) — predarea structurată conform mandatului.
- [REPORT.md](REPORT.md) — acest raport.
