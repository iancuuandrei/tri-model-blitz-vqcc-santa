<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI consiliul 04 · Identități Cross-Bézout, reziduu dual și puntea părinte–copil pentru cele două transferuri $t = 3$ (`neon_bridge`)

**Verdict final.** **EXCLUDERE SCOPATĂ PENTRU ȚINTA $< 300\text{ B}$ LA $889\text{ Q}$** a ambelor familii bazate pe Cross-Bézout / reziduu dual (inclusiv propagarea din părinte pe 2 cuvinte sau pe fereastra completă de 8 cuvinte și purtarea nativă a primilor doi coeficienți ai unui al doilea reziduu) și pe forma biliniară unică pentru $a T + \lfloor a H / z^6 \rfloor$ la cele două intervenții $t = 3$ ($18 \to 21 \to 22$ și $28 \to 31 \to 32$), împreună cu **TREI PRIMITIVE CONSTRUCTIVE VERIFICATE PE PORȚI LA EXACT $889\text{ Q}$** pe toate cele $2 \times 103.078 = 206.156$ cazuri (`eta_apply_gate`, `bilinear_bridge_gate`, `dual_bridge_3step_gate`; **$321.603.360$ perechi semn HMR–intrare verificate, $0$ erori**) și două algoritme optimizate pe cuvinte la frontiera dreaptă (`Route R1`: $39 + 42 = 81$ produse/sens, $-9$ față de `direct3.py`; `Route R2`: eliminare proiectivă fără $d_1[2:4]$ la $42 + 44 = 86$ produse/sens). Niciun câștig net global nu este validat (`build: false`, `net_saving: null`). **CERTIFIED** rămâne exclusiv arhiva `#76` ($306{,}231705418\text{ B}$, $889\text{ Q}$).

---

## 1. Cadrul exact, bugetul țintă și teorema plafonului de lățime

Lucrăm exclusiv pe instanța structurată Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F}_{2^{12}}$ (caracteristica doi, cel mult $35$ erori distincte nenule), pe cele două fișiere fixe furnizate `../tmp/site18.npy` (SHA-256 `c86829a502de0d219c2891f02818111a5e1f1f45880f500b6c65c5ec12ddccc4`) și `../tmp/site28.npy` (SHA-256 `71036d1ed13950b351418ed11a35247b40dd12c578ceca6dd29a63e1033f8a88`), verificând în ordine toate cele $102.400$ probe ponderate, $14$ istorice și $664$ dirijate la fiecare sit ($103.078$ rânduri/sit, $206.156$ în total).

În arborele de referință cu derulare forțată $2$ (`retree.py`, $88.022\text{ T}$ dus–întors la $889\text{ Q}$), eliminarea celor două tarife de transfer $t = 3$ ($2 \times (467 + 563) = 2.060\text{ T}$) lasă baza de **$85.962\text{ T}$**. Plafonul strict pentru a coborî sub $300\text{ B}$ la $889\text{ Q}$ prin `four.room4(889, 300)` este:

$$T_{\text{both}}(m=18) + T_{\text{both}}(m=28) < \mathbf{4.898{,}054259\text{ T}} \qquad (\text{adică } < 2.449{,}027\text{ T pe sens}).$$

Dacă o construcție relocă lucrul și înlocuiește toate cele patru transferuri ale subarborilor stângi din același plan (`[18,19,21]` $= 963\text{ T}$, `[19,20,21]` $= 696\text{ T}$, `[28,29,31]` $= 1.380\text{ T}$, `[29,30,31]` $= 696\text{ T}$, adică $3.735\text{ T}$/sens $= 7.470\text{ T}$ dus–întors), bugetul agregat consistent al întregului bloc de șase transferuri este $7.470 + 4.898{,}054259 = \mathbf{12.368{,}054259\text{ T}}$ dus–întors ($6.184{,}027\text{ T}$/sens).

La o frontieră de $71$ de cuvinte ($852$ biți de date) plus $1$ bit de control $c$ ($853$ qubiți vii), la $q = 889\text{ Q}$ rămân exact **$36$ biți auxiliari curați ($3$ cuvinte)**, deja saturați de nucleele fizice `pivot`, `high_gate` și `triangular_gate`. Evaluarea exactă a `four.room4(q, 300)` și `four.project4(0, q)` pe toată plaja $q \in [889, 1150]$ stabilește o barieră imediată pentru orice stare persistentă suplimentară:

**Teorema 1 (Plafonul strict de lățime la $q = 896\text{ Q}$).**
*Chiar dacă ambele transferuri $t = 3$ ar costa $0\text{ T}$ în ambele sensuri, orice creștere a lățimii cu cel puțin $7$ qubiți ($q \ge 896$, mai puțin de un singur cuvânt de $12$ biți) depășește deja pragul $300\text{ B}$:*

| Lățime $q$ | Cuvinte suplimentare față de $889\text{ Q}$ | `room4(q, 300)` (T) | `project4(0, q)` (B, cu $T_{t=3} = 0$) |
|---:|---:|---:|---:|
| **889 Q** | $0$ | $+4.898{,}054$ | $295{,}388589\text{ B}$ |
| **895 Q** | $+0{,}5$ ($+6$ biți) | $+640{,}002$ | $299{,}389292\text{ B}$ |
| **896 Q** | $+0{,}58$ ($+7$ biți) | **$-61{,}370$** | **$300{,}058692\text{ B}$** |
| **901 Q** | $+1$ cuvânt ($+12$ biți) | **$-2.945{,}268$** | **$302{,}848270\text{ B}$** |
| **913 Q** | $+2$ cuvinte ($+24$ biți) | **$-9.366{,}329$** | **$309{,}300745\text{ B}$** ($> \#76$) |
| **961 Q** | $+6$ cuvinte ($+72$ biți) | **$-32.408{,}722$** | **$335{,}654587\text{ B}$** |
| **973 Q** | $+7$ cuvinte ($+84$ biți) | **$-38.589{,}389$** | **$343{,}521145\text{ B}$** |

Prin urmare, orice nouă hartă competitivă pentru $< 300\text{ B}$ trebuie să funcționeze cu **$0$ cuvinte persistente suplimentare** ($q \le 889\text{ Q}$) și exclusiv în cei $36$ biți auxiliari existenți.

---

## 2. Identitățile Cross-Bézout și reziduul dual în harta cu scări reciproce

Fie $(d_j, q_j, e_j)$ starea cu scări reciproce la pasul $j \in \{0, 1, 2, 3\}$ ($d_j = t_j D_j$, $q_j = Q_j / t_j$, $e_j = t_j E_j$, $d_j[0] = t_j \neq 0$, cu $d_3 = a$, $d_2 = q_3 = b$, $e_0 = H + z^6 T + \dots$, $e_3[0:2] = Y$). Definim **reziduul dual scalat** $c_j := C_j / t_j$, unic modulo $z^{72 - 2(m+j)}$ prin identitatea Bézout cu scări reciproce:

$$d_j c_j + z^2 q_j e_j = 1.$$

La un pas ordinar ($h = 1$), $d_{j+1} = f_{j+1} d_j + z^2 q_j$, $q_{j+1} = d_j$ și $d_{j+1} e_j + z^2 d_j e_{j+1} = 1$. Eliminând $z^2 q_j e_j = 1 + d_j c_j$ rezultă **forfecarea fără împărțire prin $d_j$**:

$$\begin{pmatrix} d_{j+1} \\ q_{j+1} \end{pmatrix} = \begin{pmatrix} f_{j+1} & z^2 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} d_j \\ q_j \end{pmatrix}, \qquad \begin{pmatrix} z^2 e_{j+1} \\ c_{j+1} \end{pmatrix} = \begin{pmatrix} f_{j+1} & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} e_j \\ c_j \end{pmatrix},$$

adică **$c_{j+1} = e_j$ exact (fără rescalare)** și **$z^2 e_{j+1} = f_{j+1} e_j + c_j$**. Prin compunerea celor trei pași ($M_3 = \begin{pmatrix} v & z^2 u \\ w & z^2 f_2 \end{pmatrix}$, cu $u = f_3 f_2 + z^2$, $w = f_2 f_1 + z^2$, $v = u f_1 + z^2 f_3$, $v f_2 + u w = z^4$) obținem cele șapte relații exacte verificate pe toate cele $206.156$ cazuri în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_bridge/check.py):

1. **(1a) Transferul standard:** $a e_0 + u = z^6 d_0 e_3 \implies d_0 Y = a T + \lfloor a H / z^6 \rfloor \pmod{z^2}$.
2. **(2a) Cross-Bézout dual (nesingular):** $a c_0 + v = z^8 q_0 e_3 \implies c_0[0:8] = (v / a) \bmod z^8$ (independent de $T$; $T$ intră în $c_0$ abia la $z^8, z^9$ și înmulțit cu $q_0$, care se poate anula la $z = 0$ — $30$ cazuri ponderate la $m = 18$, conform `neon_bezout`).
3. **(3) Forfecarea directă pe 3 pași:** $z^6 e_3 = v e_0 + u c_0 \implies Y = [z^6, z^7](v(H + z^6 T) + u c_0)$, respectiv propagarea locală în 3 pași fără împărțire prin $d_0, d_1, d_2$:
   $$e_1[4:6] = F_1 T + (M_1 H_5, 0) + c_0[6:8], \quad e_2[2:4] = F_2 e_1[4:6] + (M_2 e_1[3], 0) + H[4:6], \quad Y = F_3 e_2[2:4] + (M_3 e_2[1], 0) + e_1[2:4],$$
   unde $F_j = \begin{pmatrix} L_j & 0 \\ M_j & L_j \end{pmatrix}$ reprezintă înmulțirea cu $f_j = L_j + M_j z \pmod{z^2}$.
4. **(4) Eliminarea rândului $d_1$ prin Cross-Bézout:** $f_2 a + u b = z^4 d_0$ și $f_2 d_1 + b = z^2 d_0$. În etalonul proiectiv $\tilde{f}_2 = \lambda f_2 = 1 + \alpha z$ ($\lambda = 1 / f_{2,0} = d_{1,0}/b_0$, $\tilde{u} = \lambda u$), rezultanta satisface identic $\tilde{u}_2 + \tilde{u}_1 \alpha + \tilde{u}_0 \alpha^2 = \lambda$.
5. **(5) Telescopare în fracții parțiale:** $\frac{u}{d_0 a} = \frac{1}{d_0 d_1} + \frac{z^2}{d_1 d_2} + \frac{z^4}{d_2 d_3}$, echivalent cu harta câtului $W_j = e_j / d_j$, $z^2 W_{j+1} = W_j + 1/(d_j d_{j+1})$.
6. **(6) Identități inverse în $c_3 = e_2$:** $a c_3 + z^2 b Y \equiv 1 \pmod{z^4}$ și $u c_3 + z^2 f_2 Y \equiv H[0:4] \pmod{z^4}$.
7. **(7) Formă biliniară unică pentru $a T + \lfloor a H / z^6 \rfloor$:** $[z^6, z^7]\big(a[0:8] \cdot (H_0,\dots,H_5, T_0, T_1)\big)$.

**VERIFIED (pe cuvinte, toate cele $206.156$ cazuri).** Toate cele $6$ amprente de referință ale `direct3.json` coincid identic pe loturile ponderat, istoric și dirijat pentru ambele situri (`18` și `28`), cu $0$ erori. În loturile ponderate și istorice, toți cei trei termeni de decalaj sunt **nenuli în $100\%$ din cazurile active**: la $m = 18$, $c_0[6:8] \ne 0$, $e_0[4:6] \ne 0$, $e_1[2:4] \ne 0$ și $\eta \ne 0$ pe toate $102.293$ cazurile ponderate active și $14/14$ istorice (dirijat: $169, 178, 181, 182$ din $185$); la $m = 28$, pe toate $64.708$ cazurile ponderate active și $10/10$ istorice (dirijat: $102, 120, 117, 120$ din $145$). Niciun termen superior nu este identic nenul ($f_{1,1}=0$ de $34/16$ ori, $f_{2,1}=0$ de $25/22$ ori, $f_{3,1}=0$ de $29/16$ ori, $u_2=0$ de $20/13$ ori, $v_3=0$ de $31/15$ ori în ponderat la $m = 18 / 28$).

---

## 3. Pot fi purtați nativ primii doi coeficienți ai unui al doilea reziduu?

Răspunsul este **NU** pentru închiderea transferului $t = 3$ la $889\text{ Q}$, demonstrat prin două teoreme structurale complementare:

**Teorema 2 (Neînchiderea în indici absoluți a unei felii de $2$ cuvinte din $c_j$).**
*În indicii absoluți de sindrom, $e_j[r]$ ocupă poziția $2(m+j)+r$, iar $c_j[r]$ ocupă poziția $2(m+j-1)+r$. În recurența $z^2 e_{j+1} = f_{j+1} e_j + c_j$, $c_{j+1} = e_j$, propagarea benzii țintă $\{2m+6, 2m+7\}$ ($T = e_0[6:8] \to e_1[4:6] \to e_2[2:4] \to Y = e_3[0:2]$) necesită la fiecare pas banda **inferioară** $\{2m+4, 2m+5\}$ a lui $c_j$ — anume $(c_0[6:8],\; c_1[4:6] = e_0[4:6],\; c_2[2:4] = e_1[2:4])$ — în timp ce ieșirea duală $c_{j+1} = e_j$ cade în banda **superioară** $\{2m+6, 2m+7\}$ ($e_0[6:8],\; e_1[4:6],\; e_2[2:4]$), care alimentează exclusiv $e_3[2:4]$ și niciodată $Y = e_3[0:2]$.*

Analiza exhaustivă a celor două sensuri posibile ale „primilor doi coeficienți ai unui al doilea reziduu” confirmă obstrucția:

1. **Purtarea lui $c_j[0:2] = (1/d_j[0],\; d_j[1]/d_j[0]^2)$ (primii doi coeficienți ai lui $c_j$).** Aceștia coincid nativ cu pivotul precedent ($c_{j+1}[0:2] = e_j[0:2]$), însă:
   - adaugă **$+2$ cuvinte persistente ($+24\text{ Q} \implies 913\text{ Q}$)** peste cele $853$ fire vii + $36$ auxiliare, impunând prin Teorema 1 o penalizare care urcă scorul la **$309{,}301\text{ B}$** chiar cu $T_{t=3} = 0$;
   - curățarea vechiului $c_j[0:2]$ din $q_{j+1} = d_j$ necesită tot o inversă completă `reciprocal(d_j[0])` ($102\text{ T}$) $+$ `times_square` ($42\text{ T}$), anulând avantajul lui `pivot_scale`;
   - nu poartă **nicio informație** despre $H[2:6]$ sau $\eta$ (economisește doar $r_0, r_1$, adică $1$ inversă și $1$ produs la $j = 3$).
2. **Purtarea feliilor de coadă $(c_0[6:8], e_0[4:6], e_1[2:4])$ sau a ferestrei complete $c_0[2:8]$.**
   - Conul cauzal exact al lui $Y = [z^6, z^7](v e_0 + u c_0)$ necesită **$7$ cuvinte suplimentare** ($H[3:6]$ și $c_0[4:8]$, $+84\text{ Q} \implies 973\text{ Q}$, $343{,}521\text{ B}$ chiar la $0\text{ T}$!).
   - **Harta completă pe fereastra de $8$ cuvinte** (ce înlocuiește toate cele $6$ transferuri din cei doi subarbori $t = 3$, buget agregat $12.368\text{ T}$): miezul de propagare costă doar $7 + 5 + 3 = \mathbf{15}$ produse/sit/sens ($630\text{ T}$/sit/sens $= 2.520\text{ T}$ total, folosind $(L_j, M_j)$ deja mascați în `high0..2`), însă necesită **$+6$ cuvinte vii ($+72\text{ Q} \implies 961\text{ Q}$)**, pregătirea intrării $c_0[2:8] = [z^2..z^7]((1 + z^2 q_0 H)/d_0)$ ($\ge 34 + 38 = 72$ produse/sens) și dezcalcularea celor $6$ cuvinte înghețate la ieșire $(e_2[2:4], e_1[4:6], T)$ — unde dezcalcularea copiei reziduale a lui **$T = d_0 Y / a + \eta \bmod z^2$** este literalmente problema inversă completă a lui `direct3` ($\ge 39 + 42$ produse/sens)! Chiar ignorând $+72\text{ Q}$, costul net peste cele $7.470\text{ T}$ înlocuite este **$11.598\text{ T}$ ($306{,}308\text{ B}$)**, iar la lățimea reală de $961\text{ Q}$ ajunge la **$348{,}414\text{ B}$**.
   - **Harta în loc pe $2$ cuvinte** (`dual_bridge_3step_gate`, transformând $T \to e_1[4:6] \to e_2[2:4] \to Y$ fără copie înghețată a lui $T$): miezul de propagare fuzionat costă doar $660 + 702 = 1.362\text{ T}$/sens ($2.724\text{ T}$ dus–întors, sub plafonul de $4.898\text{ T}$!), însă doar calculul $+$ dezcalcularea lui $c_0[6:8]$ la intrarea $j = 0$ ($\ge 2 \times 25 + 2 \times 27 = 104$ produse/sens $= 8.736\text{ T}$ fără inverse!) ridică totalul la **$11.460\text{ T}$ ($306{,}178\text{ B}$)** chiar acordând gratuit păstrarea/refacerea lui $e_0[4:6]$ și $e_1[2:4]$.
   - **Harta câtului $W_j[6-2j:8-2j] = [z^{6-2j}, z^{7-2j}](e_j / d_j)$** (exact $0$ cuvinte suplimentare, $889\text{ Q}$): cere inversiuni de grad $7$ pentru $d_0$ (intrare) și $d_0 d_1$ (pasul $0$), plus grad $5$ pentru $d_1 d_2$ și grad $3$ pentru $d_2 d_3$ ($\ge 55$ produse/sit/sens, strict mai scumpă decât `direct3`).

---

## 4. Forma biliniară unică, optimizările de frontieră dreaptă și termenii cu adevărat comuni

**Teorema 3 (Rangul exact $9$ out-of-place vs. $10$ produse în loc pentru $a T + \lfloor a H / z^6 \rfloor$).**
*Aplicația biliniară $(a[0:8], (H[0:6], T[0:2])) \mapsto [z^6, z^7](a(H + z^6 T))$ corespunde fasciculului nilpotent $8 \times 8$ cu un singur bloc Jordan $J_8(0)$. Prin teorema Ja'Ja'–Grigoriev, rangul său biliniar exact out-of-place peste $\mathbb{F}_{4096}$ este **$8 + 1 = 9$** (realizat explicit în `check.py` prin $8$ produse `middle_k(a[0:8], [H0..H5, T0], 2)` plus $a_0 T_1$, economisind $1$ produs față de $3 + 7 = 10$). În circuit reversibil **în loc** pe registrul $T$, însă, suprascrierea lui $T_0$ simultan ca intrare și țintă în evaluarea Vandermonde necesită un registru auxiliar `Y0`, iar ștergerea HMR a vechiului $T_0 = (Y_0 + [z^6](a H))/a_0$ conține termeni **cubici** $(1/a_0) a_k H_{6-k}$ ce nu pot fi plătiți prin `payprod` (strict pătratic) fără rematerializarea lui $[z^6](a H)$; prin urmare, circuitul în loc la $889\text{ Q}$ cere exact **$3 + 7 = 10$ produse**.*

La frontiera dreaptă $(a[0:8], b[0:6], T[0:2])$ fără schimbarea subarborelui stâng, am optimizat și verificat pe toate cele $206.156$ cazuri două algoritme:

- **`Route R1` (Cross-Bézout + `vdm(5)`/`vdm(3)` + Frobenius $r = a r^2$):** reduce `d1[0:4]` de la $8$ la $5$ produse (`vdm(5)`), `d0[0:2]` la $m = 28$ de la $4$ la $3$ produse (`vdm(3)`) și $r_0\dots r_3$ de la $6$ la $5$ produse ($r_2 = a_2 r_0^2 + a_0 r_1^2$). Total: **$39$ produse ($3$ inverse) la $m = 18$** și **$42$ produse ($4$ inverse) la $m = 28$** $\implies$ **$81$ produse/sens ($-9$ față de $90$ din `direct3.py`)**.
- **`Route R2` (Eliminare proiectivă $f_2 a + u b = z^4 d_0$ fără $d_1[2:4]$ și fără $f_2$ explicit):** **$42 + 44 = 86$ produse/sens ($-4$ față de `direct3.py`)**; demonstrând că evaluarea `vdm(5)` pentru $d_1[2:4]$ costă doar $+2$ produse față de $d_1[0:2]$ și bate direct $[z^4, z^5](f_2 a + u b)$.

**Cuantificarea termenilor cu adevărat comuni cu pașii $0, 1, 2$ din subarborele stâng (în `Route R1`):**
- **Termeni cu adevărat comuni** (deja calculați în pașii $0, 1, 2$, dar suprascriși până la frontiera $j = 3$): $f_3$ ($3+3$), $d_1[0:4]$ ($5+5$), $f_2$ ($3+3$), $d_0[0:2]$ ($2+3$), $r_0, r_1 = e_2[0:2]$ ($1+1$) $\implies$ **$14 + 15 = 29$ produse/sens** (față de $17 + 19 = 36$ în `direct3.py`), plus $6$ inverse ($1/b_0, 1/d_{1,0}, 1/a_0$ la ambele situri și $1/d_{0,0}$ din `high0` la $m = 28$).
- **Termeni genuin noi** (niciodată calculați în subarborele stâng): $u$ ($3+3$), $r_2..r_3$ ($4+4$), $r_4..r_7$ ($10+10$), $\eta$ ($4+4$), $a(T+\eta)/d_0$ ($4+6$) $\implies$ **$25 + 27 = 52$ produse/sens**.
- **Bariera de ancile (pebbling) la $889\text{ Q}$:** chiar pentru `Route R1` la frontiera dreaptă, graful intermediarilor $(f_3, d_1, f_2, d_0, u, r_0..r_7, \eta)$ necesită $> 11$ cuvinte temporare, în timp ce la $889\text{ Q}$ sunt disponibili doar $36$ biți ($3$ cuvinte), iar o singură inversă `reciprocal` consumă $30$ biți.

---

## 5. Trei primitive fizice verificate pe porți la exact $889\text{ Q}$

Toate cele trei prototipuri fizice au fost sintetizate și verificate în ambele sensuri pe `ExactGateSim` ($853$ qubiți vii $+$ $36$ auxiliari $= \mathbf{889\text{ Q}}$) pe toate cele $206.156$ cazuri (inclusiv date arbitrare ocupate și nule pe ramura inactivă, cu identitate exactă $Y = T$, fază externă liniară martor, $0$ erori de valoare, $0$ erori de fază, $0$ scratch murdar):

| Primitivă VERIFIED (`889 Q`) | Port (cuv. + $c$) | $T$ dus/întors $m=18$ | $T$ dus/întors $m=28$ | Total ambele situri și sensuri | Perechi semn HMR–intrare | Semnificație de plafon / nucleu |
|---|---:|---:|---:|---:|---:|---|
| `eta_apply_gate` ($T \mapsto a(T+\eta)/d_0$) | $8 + c$ | **342** | **552** | **1.788 T** | **69.268.416** | Plafon fizic cu $(\eta, d_0)$ gratuit; lasă doar $3.110\text{ T}$ ($777{,}5\text{ T}$/sit/sens) pt. sinteză $+$ curățare $(\eta, d_0)$ |
| `bilinear_bridge_gate` ($T \mapsto (a T + \lfloor a H/z^6\rfloor)/d_0$) | $18 + c$ | **696** | **906** | **3.204 T** | **103.902.624** | Plafon fizic cu $(H, d_0)$ gratuit; consumă $65{,}4\%$ din buget înainte de orice citire a lui $H, d_0$ |
| `dual_bridge_3step_gate` ($T \to e_1[4:6] \to e_2[2:4] \to Y$) | $15 + c$ | **1.026** | **1.026** | **4.104 T** | **148.432.320** | Miez de propagare fără împărțire prin $d_j$ ($2.724\text{ T}$ fuzionat); intrarea/curățarea $c_0[6:8], e_0[4:6], e_1[2:4]$ e separată |
| **Total verificat pe porți** | — | — | — | — | **321.603.360** | **0 erori valoare / fază / HMR / scratch la exact 889 Q** |

---

## 6. Auditul consistent al bugetului global (`PROJECTED`)

Toate scenariile de mai jos sunt evaluate coerent cu `four.project4(T_both, q)` și `four.room4(q, 300)` (bază fixă $85.962\text{ T}$, fără economii suprapuse, acordând restul nodurilor neimplementate și controalelor la tariful de referință; `build: false`, `net_saving: null`):

| Scenariu `PROJECTED` | $q$ | $T_{\text{both}}$ (echiv. $t=3$) | Scor global (B) | Marjă vs. $300\text{ B}$ | Trece $300\text{ B}$? |
|---|---:|---:|---:|---:|:---:|
| Referință `retree.py` (tarife ideale $467 + 563\text{ T}$/sens) | 889 | 2.060 | 297,328034 B | $+2.838{,}05\text{ T}$ | Da *(tarif ideal)* |
| `direct3.py` (90 produse/sens, inv/ctrl/cleanup gratuite) | 889 | 7.560 | 302,506164 B | $-2.661{,}95\text{ T}$ | **Nu** |
| **`Route R1`** (81 produse/sens, inv/ctrl/cleanup gratuite) | 889 | **6.804** | **301,794406 B** | **$-1.905{,}95\text{ T}$** | **Nu** |
| **`Route R1` + 7 inverse controlate** (ctrl/cleanup gratuite) | 889 | **8.400** | **303,297005 B** | **$-3.501{,}95\text{ T}$** | **Nu** |
| **`Route R2` proiectiv** (86 produse/sens, inv/ctrl/cleanup gratuite) | 889 | 7.224 | 302,189827 B | $-2.325{,}95\text{ T}$ | **Nu** |
| Contrafactual: 29 produse comune + inv/ctrl/cleanup **gratuite** (52 noi/sens) | 889 | 4.368 | 299,500965 B | $+530{,}05\text{ T}$ | Da *(nerealist)* |
| **Același contrafactual + DOAR overhead-ul VERIFIED `eta_apply_gate` ($+474\text{ T}$/sens)** | 889 | **5.316** | **300,393487 B** | **$-417{,}95\text{ T}$** | **Nu** |
| Plafon VERIFIED `eta_apply_gate` (doar aplicare, $(\eta, d_0)$ gratuit) | 889 | 1.788 | 297,071952 B | $+3.110{,}05\text{ T}$ | *(doar aplicare)* |
| Plafon VERIFIED `bilinear_bridge_gate` (doar aplicare, $(H, d_0)$ gratuit) | 889 | 3.204 | 298,405085 B | $+1.694{,}05\text{ T}$ | *(doar aplicare)* |
| Miez VERIFIED `dual_bridge_3step_gate` (doar propagare, decalaje gratuite) | 889 | 4.104 | 299,252415 B | $+794{,}05\text{ T}$ | *(fără intrare/cleanup)* |
| Miez fuzionat `dual_bridge_3step` + **doar I/O $c_0[6:8]$** ($e_0[4:6], e_1[2:4]$ gratuite!) | 889 | **11.460** | **306,177929 B** | **$-6.561{,}95\text{ T}$** | **Nu** |
| Forfecare duală completă $8$ cuvinte (intrare+prop+cleanup, ignorând $+72\text{ Q}$) | 889 | 11.598 | 306,307853 B | $-6.699{,}95\text{ T}$ | **Nu** |
| **Forfecare duală completă $8$ cuvinte la lățimea reală $961\text{ Q}$ ($+6$ cuv.)** | **961** | **11.598** | **348,414173 B** | **$-44.006{,}72\text{ T}$** | **Nu** |
| Derulare `unroll = 3` literală ($2.196 + 2.280\text{ T}$/sens) | 889 | 8.952 | 303,816701 B | $-4.053{,}95\text{ T}$ | **Nu** |
| Derulare `unroll = 3` cu inversele și `y` din pasul 2 gratuite | 889 | 7.776 | 302,709523 B | $-2.877{,}95\text{ T}$ | **Nu** |

**Concluzia structurală.** Nici optimizarea algebrică la frontiera dreaptă (`Route R1`: $81$ produse/sens), nici eliminarea proiectivă (`Route R2`: $86$ produse/sens), nici forma biliniară unică ($9$ out-of-place / $10$ în loc), nici hărțile noi bazate pe reziduul dual $c_j$ nu pot coborî cele două intervenții $t = 3$ sub plafonul de $4.898\text{ T}$ la $889\text{ Q}$. Mai tare, chiar în scenariul ne-fizic în care toți cei $29$ de termeni comuni cu subarborele stâng, toate inversele de sinteză și toată curățarea lui $\eta$ ar fi gratuite, simpla adăugare a costului măsurat pe porți al aplicării în loc `eta_apply_gate` ($+474\text{ T}$/sens peste $10 \times 42\text{ T}$) depășește deja $300\text{ B}$ ($5.316\text{ T} \implies 300{,}393\text{ B}$).

---

## 7. Amprente deterministe și reproducere

Comanda executată prin `guard.py` (păstrând `CUDA_VISIBLE_DEVICES=""`, $1$ nucleu logic, cap $295\text{ MB}$ commit):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_04\neon_bridge'; pwsh -NoProfile -Command "`$env:CUDA_VISIBLE_DEVICES=''; & python -I -B ..\guard.py check.py"
```

- **Performanță măsurată (stdout/stderr, neinclusă în `receipt.json`):** timp activ `220.106 s` (script `205.568 s`), vârf memorie `GUARD peak_RSS_bytes = 47.292.416` ($45{,}1\text{ MiB} \ll 400\text{ MB}$).
- **Amprente deterministe verificate:**
  - `check.py` (`script_sha`): `256731d12973600489fe78ca0a1a3b373aacfe9e3b02d5906f714cc8d089a044`
  - `receipt.json`: `94a07815274b91d9585c0cb587ddda5fca6076152cd93c9a9c26f630b170c0c4`
  - `handoff.json`: `8a8b29b3e7e2766f74fcb54b064d187ad26baa241b34e9923acb1a80899c9d53`
  - `output_Y_sha` ($m = 18$, weighted / historical / directed): `995b5a4d...911f85` / `a243ca87...b0e8dc` / `3a4de1dc...dacbfe`
  - `output_Y_sha` ($m = 28$, weighted / historical / directed): `6e35653f...d41f77` / `9a5da557...c159ac` / `0129858a...8d6968`
  - `dual_c0_67_active_sha` ($m = 18$, weighted / historical / directed): `64d646e9...6c4f54` / `11141f22...2c0774` / `c6b3706a...c3fb9d`
  - `dual_c0_67_active_sha` ($m = 28$, weighted / historical / directed): `b1acb0e8...3bb90c` / `8eb13c5a...acfad0` / `754b4083...317039`
- **Fișiere livrate în `neon_bridge`:** [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_bridge/REPORT.md), [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_bridge/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_bridge/receipt.json), [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_bridge/handoff.json).
