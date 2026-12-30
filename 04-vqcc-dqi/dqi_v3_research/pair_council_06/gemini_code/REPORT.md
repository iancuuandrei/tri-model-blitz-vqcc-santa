<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 6 · Metadate reversibile locale FODEF (fără întregi mari) pentru arborele de prefixe

**Verdict.** Înlocuim complet antetul combinatoric Kraft din [R5 TREE.md](../../pair_council_05/chair/TREE.md) (448-bit big-int, 851 biți) cu **FODEF (Fixed-Overhead Double Elias–Fano, $u=4, \ell_c=2$)** — o codificare locală pur unar/binară fără întregi mari, fără tabele binomiale și fără biți de mod, de lățime constantă exactă **861 biți** (+21 peste 840, 15 ancile curate la $Q=876$) în stare de repaus și **866 biți** (+26 peste 840, 10 ancile curate) în formă activă. Construim și verificăm la nivel de poartă (`X, CX, CCX, CSWAP, HMR, Z_IF, CZ_IF`) în ambele sensuri accesul reversibil `rank/select` la gradele nodurilor ($r_i$, paritatea $r_i \bmod 2$), capetele de interval ($e_i$), prefixele superioare ($q_i$), testul de frați (`same_bkt`) și actualizarea locală de scindare/reunire (`local_split_update` / `local_join_update`), strict în **`peak_Q = 876`**, cu **zero fire murdare în payload** și **zero erori HMR** pe toate cele **102.400 cazuri ponderate + 154 dirijate (102.554 total)**.

**Concluzie critică privind prețul real al accesului.** Deși codarea locală și actualizarea reversibilă încap exact în $Q=876$, executarea separată nod-cu-nod pentru toate cele 8 tranziții $h=4 \to 12$ costă **1.099.258 T pe sens** doar pentru `local_split_update` și **576.039 T pe sens** doar pentru citirile `access_deg` (fără dezcalculare, fără rutarea Astra, fără aritmetica polinomială, fără $H$ și fără fază). Acest subtotal izolat depășește singur plafonul global de **317.236,43 T** la $Q=876$. Rezultatul este o dovadă constructivă de fezabilitate spațială ($Q \le 876$) și, simultan, o măsurare exactă care arată că **o buclă clasică naivă nod-cu-nod peste deplasări de coadă este necompetitivă** și impune o actualizare fuzionată pe nivel ($O(L_{\text{meta}})$ în loc de $O(b \cdot L_{\text{meta}})$).

- **VERIFIED (evidență locală izolată, fără rutare/aritmetică/H/fază).** [check.py](check.py) și [receipt.json](receipt.json) verifică identitățile algebrice, contraexemplele, serializarea pe 12 niveluri, compatibilitatea Witt la $h=9$ (1.435.756 perechi AB, 212.577 duble) și circuitele de porți (dus + retur, semne HMR, restaurare, `peak_Q = 876`) pe lotul complet de 102.554 de probe (`common_shots_sha256 = 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`). Vârf RSS raportat de `guard.py`: 257.261.568 octeți (< 400 MB) în 125,3 s.
- **PROJECTED.** Nu atribuim cost global $T$ sau scor întregului arbore; rutarea cuvintelor (Astra), împărțirea polinomială `gcd/quot/mod`, transformarea $H$ și conversia la fază rămân explicit necunoscute (`null`).
- **CERTIFIED.** Exclusiv arhiva oficială `#76` ($Q=889$, 306,231705418 B, zero erori pe 307.200 probe). Nu s-a rulat certificarea, niciun `.kmb` și niciun build.

---

## 1. Identități falsificabile, legea de conservare și contraexemple

Fie o tăietură publică fără prefixe imbricate a arborelui binar pe 35 de sloturi, cu $b \in \{1, \dots, 35\}$ noduri nevide ordonate după prefixele binare $p_0 < p_1 < \dots < p_{b-1}$ de lungimi $h_i \ge 4$, capete de slot $0 \le e_0 < e_1 < \dots < e_{b-2} \le 33$ ($e_{b-1}=34$ fix) și grade pozitive $r_i = e_i - e_{i-1}$ ($\sum_{i=0}^{b-1} r_i = 35$, $e_{-1}=-1$). Pentru fiecare nod nevid $i$, primii $h_i$ biți ai coeficientului subdominant $D_i[r_i - 1]$ sunt determinați de $(r_i \bmod 2) \cdot p_i$, eliberând exact $\sum_{i=0}^{b-1} h_i$ biți din cei 840 de biți ai polinoamelor $(N, D)$.

### 1.1 Identitatea de conservare FODEF (anulare exactă a termenului $b$)

Împărțim fiecare prefix $p_i$ în $q_i = \lfloor p_i / 2^{h_i - 4} \rfloor \in \{0, \dots, 15\}$ (4 biți superiori, $u=4$) și $w_i = p_i \bmod 2^{h_i - 4}$ ($h_i - 4$ biți inferiori). Stocăm $w_i$ direct în primii $h_i - 4$ biți eliberați ai lui $D_i[r_i - 1]$, astfel încât fiecare nod păstrează exact **$24 r_i - 4$ biți** (aliniat la blocuri de 4 biți, independent de $h_i$!) și eliberează exact **4 biți** către zona de metadate ($4b$ biți eliberați în total). Codificăm $(q_0, \dots, q_{b-1})$ și $(e_0, \dots, e_{b-2})$ prin două structuri Elias–Fano separate cu parametri ficși ($u=4$, $\ell_c = 2$):

- $H_{\text{pref}}$: vector binar unar pur cu $b$ biți `1` și exact 15 biți `0` (separatori între cele 16 coșuri `0..15`), lungime $b + 15$;
- $H_{\text{cuts}}$: vector binar unar pur pentru $\lfloor e_i / 4 \rfloor \in \{0, \dots, 8\}$ cu $b - 1$ biți `1` și 8 biți `0` (+ 1 zero terminator la forma de 861 biți), lungime $b + 8$ (în FODEF-861) sau $b + 7$ (în FODEF-866);
- $L_{\text{cuts}}$: tablou de lățime fixă de $b - 1$ intrări a câte 2 biți ($e_i \bmod 4$), lungime $2b - 2$.

**Identitatea exactă (valabilă pentru orice $b \in \{1..35\}$ și orice tăietură publică uniformă sau mixtă cu $h_i \ge 4$):**

$$Q_{\text{FODEF-861}} = \underbrace{(b + 15)}_{H_{\text{pref}}} + \underbrace{(b + 8)}_{H_{\text{cuts}}} + \underbrace{(2b - 2)}_{L_{\text{cuts}}} + \underbrace{(840 - 4b)}_{\text{payload cu } w_i} = \mathbf{861\text{ biți exact}}$$

$$Q_{\text{FODEF-866}} = \underbrace{6}_{b-1} + \underbrace{(b + 15)}_{H_{\text{pref}}} + \underbrace{(b + 7)}_{H_{\text{cuts}}} + \underbrace{(2b - 2)}_{L_{\text{cuts}}} + \underbrace{(840 - 4b)}_{\text{payload cu } w_i} = \mathbf{866\text{ biți exact}}$$

**Legea de conservare la scindare locală ($h_i \ge 4 \to h_i + 1$):** când nodul $i$ se scindează efectiv în doi copii nevidi ($m > 0, n > 0$), ambii copii rămân în același coș superior $q_i$: $H_{\text{pref}}$ primește $+1$ bit (`1` în coșul $q_i$), $H_{\text{cuts}}$ primește $+1$ bit (`1` pentru noua tăietură $e_L = s_i + m - 1$), $L_{\text{cuts}}$ primește $+2$ biți ($e_L \bmod 4$), total **$+4$ biți**, compensați exact de cei **4 biți eliberați** din noul coeficient subdominant $D_L[m-1]$ (net $0$ biți!). Când $m=0$ sau $n=0$, niciunul dintre $H_{\text{pref}}, H_{\text{cuts}}, L_{\text{cuts}}, b-1$ nu se modifică, iar bitul suplimentar $0/1$ al lui $w_i$ intră exact în bitul eliberat suplimentar din $D_i[r_i-1]$.

**Niveluri timpurii ($h=0..3$) și dezcalculare terminală ($h=12$):**
- $h=0$: **840 biți** (+0, 36 ancile curate).
- $h=1$: $r_0 \in \{0..35\}$ pe 6 biți $\implies$ **846 biți** (+6, 30 ancile curate).
- $h=2$: hartă `occ[0..3]` (4 biți) + EF($\ell_c=3$) pe tăieturi ($4b$ biți) minus $2b$ eliberați $\implies 844 + 2b \le \mathbf{852}$ biți (+12, 24 ancile curate), sau 3 tăieturi directe pe 6 biți = **858 biți** (+18, 18 ancile curate, aliniat la cuvânt).
- $h=3$: hartă `occ[0..7]` (8 biți) + aceeași pereche $H_{\text{cuts}} (b+8) + L_{\text{cuts}} (2b-2)$ minus $3b$ eliberați $\implies$ **854 biți exact** (+14, 22 ancile curate; sau **856 biți** cu `bm1` pe 3 biți, 20 ancile curate).
- $h=12 \to$ perechi brute: pe toate cele 102.554 de probe am verificat identitatea $B[t] = [x_{t+1} \neq 0]$ pentru $t = 0..33$, prin care întregul antet FODEF se dezcalculează determinist la $|0\rangle$, lăsând cele 840 de perechi ordonate brute și 36 de ancile curate pentru faza R2.

### 1.2 Patru contraexemple și limite inferioare falsificabile (verificate în `check.py`)

1. **Contraexemplu la FODEF-860 fără zero terminator (dovedește optimalitatea lui 861).** Dacă eliminăm al 9-lea zero din $H_{\text{cuts}}$ (lăsând 15 zerouri în $H_{\text{pref}}$ și 8 în $H_{\text{cuts}}$, total 860 biți), atunci la $h=5$ starea $A$ ($b=1$, $q=(15)$, primii și ultimii biți ai payload-ului egali cu `1`) produce prefixul `0^15 1 1` și sufixul `0^8 1`, identice bit-cu-bit cu starea $B$ ($b=2$, $q=(15,15)$, $e_0=32$). Coliziune verificată explicit (17 biți prefix, 9 biți sufix identici).
2. **Limită inferioară pentru scheme aliniate la cuvânt neadaptative ($|M_{\text{deg}}| \ge 34$).** La $h=6$, $2^6 = 64 \ge 35$ și $2^{12-6} = 64 \ge 35$, deci toate $2^{34} = 17.179.869.184$ compozițiile de 35 sloturi sunt instanțe DQI legale. Orice metadată externă decodată înainte de citirea lui $D$ cere cel puțin 34 de biți. Codul unar pur $B[0..33]$ cu prefixe în slot ($840+34=874$ biți) atinge această limită, dar lasă doar 2 ancile curate la $Q=876$: materializarea unui singur grad pe 6 biți atinge $874+6=880 > 876$.
3. **Obstrucția de fuziune a istoricului la liste înlănțuite în slot (Word-Aligned adaptiv).** O schemă aliniată la cuvânt care stochează `bucket_occ` + `tag_i` în primii $h$ biți ai lui $D[e_i]$ scade static sub 874 biți (până la 856 la $h=9$, 848 la $h=10$, 844 la $h=11$, 840 la $h=12$), însă o parcurgere reversibilă dreapta-stânga cu un singur contor `rem` **nu este injectivă**: la $h=9$, prefixul `p=32` cu rădăcinile distincte $\{256, 257, 258, 260\} \subset \mathbb{F}_{2^{12}}$ (modul `0x1053`) produce coeficientul interior $d_2 = \texttt{0x70e}$, ai cărui primi 3 biți sunt `011` ($=3$). Astfel, ambele stări $(rem=0, \text{frontieră } tag=3)$ și $(rem=3, \text{interior } d_2=\texttt{0x70e})$ tranziționează în exact aceeași stare $(rem'=2, D)$, impunând stocarea istoricului sau `pebbling` Bennett ($O(\log b)$ pietre $\approx 36$ biți).
4. **Martor exact pentru fluxul intercalat Rice-Pair ($u=4, \ell_r=2$, 863 biți).** Codul intercalat $\text{Rec}(i)=(0^{\Delta q_i}1, w_i, 0^{\lfloor(r_i-1)/4\rfloor}1, (r_i-1)\bmod 4)$ satisface identitatea exactă $L_{\text{meta}} - \sum h_i = q_{b-1} + \sum \lfloor(r_i-1)/4\rfloor \le 23$ și scade monotonic ($\Delta Q \in \{0,-1\}$) la orice scindare; martorul legal $k=1, x=4095$ (34 zerouri + 4095) atinge exact 23 biți la fiecare $h=4..12$. Totuși, intercalarea bitilor unari cu biții binari face ca automatul de parsare să fuzioneze traiectorii la frontierele dintre înregistrări, motiv pentru care FODEF separă strict vectorii unari puri ($H_{\text{pref}}, H_{\text{cuts}}$) de tabloul fix ($L_{\text{cuts}}$).

---

## 2. Registre de intrare/ieșire, layout și restaurare

**Layout Y-866 (forma activă de 866 biți, `mem[0..865]`, 10 ancile curate `anc[0..9]` până la $Q=876$):**
- `mem[0..5]`: `bm1 = b - 1` (6 biți, valori $0..34$, poziție fixă).
- `mem[6 .. 21 + bm1]`: $H_{\text{pref}}$ ($b+15$ biți, 15 zerouri, $b$ de `1`, start fix la wire `6` crescător).
- `mem[22 + bm1 .. 857 - 3*bm1]`: `Payload` ($840 - 4b$ biți, aliniat la 4 biți/nod, conținând $w_i$ în $D[e_i]$).
- `mem[858 - 3*bm1 .. 857 - bm1]`: $L_{\text{cuts}}$ ($2(b-1)$ biți, `L_cuts[j]` la `857 - bm1 - 2*j` și `856 - bm1 - 2*j`).
- `mem[858 - bm1 .. 865]`: $H_{\text{cuts}}$ ($b+7$ biți, 8 zerouri, $b-1$ de `1`, start fix la wire `865` descrescător).

**Layout FODEF-861 (forma de repaus de 861 biți, `mem[0..860]`, 15 ancile curate):** elimină `bm1` (6 biți), mută $H_{\text{pref}}$ la `0..b+14` și adaugă un al 9-lea zero terminator la finalul lui $H_{\text{cuts}}$ (`860` descrescător, lungime $b+8$).

**Contracte și restaurare pentru fiecare circuit izolat (toate verificate dus + retur):**
- **Circuit A (`read_b`, FODEF-861 $\to$ `b`):** Intrare: `mem[0..860]` + 6 ținte curate `b_out` + 9 ancile (total 876). Folosește un contor `z` pe 4 biți și 1 bit `active` cu auto-oprire (la al 9-lea zero, `z=9` și `active=0` necondiționat, deci `z` se curăță cu 2 porți `X` fără baleiaj invers!). Returul este adjunctul exact. `mem[0..860]` și toate cele 15 ancile revin identic la starea inițială.
- **Circuit B1 (`access_q(i)`) și B2 (`test_same_bucket(i)`):** Intrare: `mem[0..865]` + țintă curată `q_out` (4 biți) sau `sb_out` (1 bit). Auto-invers (XOR pur). Pentru $i \le 15$ baleiază prefixul `0..i+15` dus-întors; pentru $i \ge 16$ face un singur baleiaj `0..49` cu flag rulant `in_f` (întors la 0 la $v=34$) și curățare de 0 T (`z=15` necondiționat).
- **Circuit C1 (`access_e(i)`) și C2 (`access_deg(i)`):** Intrare: `mem[0..865]` + 10 ancile; alocă și returnează `(e_out[6], exists[1])` respectiv `(r_out[6], exists[1])`, unde paritatea $r_i \bmod 2$ este direct `r_out[0]`. `access_deg` folosește o conductă în 3 faze (faza 1: împrumutul `brw = [lo_i < lo_{i-1}]` în `r_hi[0]` prin iterație unară sawtooth de 5 ancile; faza 2: extindere `-brw mod 16` prin 3 `CX` și un singur baleiaj $H_{\text{cuts}}$ cu `z=8` curățat cu 1 `X`; faza 3: diferența mod 4 prin sawtooth de 4 ancile). Returul dezcalculează exact toate țintele și ancilele la `0`.
- **Circuit D (`local_split_update(i)` / `local_join_update(i)`):** Intrare: `mem[0..865]` (unde Astra a eliberat 1 bit curat $|0\rangle$ la `22+bm1` și 3 biți curați $|0\rangle$ la `857-3*bm1..855-3*bm1` exact când `split_flag=1`, lăsând payload-ul viu intact când `split_flag=0`), plus `split_flag` (1 bit) în Etapa 1, apoi `e_L` (6 biți, noua tăietură $s_i+m-1$) în Etapa 2, și incrementarea lui `bm1` (+1 controlat) în Etapa 3. Returul (`local_join_update`) este adjunctul exact (Etapa $3^{-1}, 2^{-1}, 1^{-1}$), care restabilește exact starea pre-scindare și cei 4 biți eliberați la $|0\rangle$.
- **Fire murdare restaurate:** **zero fire din zona de payload** nu sunt atinse nici măcar temporar (`payload_dirty_wires_used = 0`). Când numărul de ancile curate libere scade la 0–2 în porți multi-controlate interne, `mcx_xor` împrumută exclusiv fire disjuncte din registrele de metadate/ancile (`bm1`, `z`, `r_hi`, `e_L`) prin lema Barenco 7.2 și le restaurează bit-cu-bit imediat după poartă.

---

## 3. Lățime, costuri verificate în ambele sensuri și necunoscute explicite

Modelul de preț din [BRIEF.md](../BRIEF.md): `CCX = CSWAP = CCZ = 1 T`; `X, CX, SWAP, HMR, Z_IF, CZ_IF = 0 T`. Toate circuitele de mai jos au fost verificate bit-cu-bit pe **102.400 probe ponderate + 154 dirijate (102.554 total)** cu **0 erori** și **0 erori de semn HMR**, toate la **`peak_Q = 876`** (incluzând toate controalele și ancilele).

### 3.1 Măsurători verificate pe toate cele 102.554 de probe (dus și retur)

| Circuit izolat (pe FODEF-861/866) | Indicii testați (102.554 probe) | `T_fwd` | `T_inv` | `HMR` / sens | `peak_Q` | Observații |
|---|---:|---:|---:|---:|---:|---|
| **A.** `read_b` (861 $\leftrightarrow$ 866, $h=9$) | global | **472** | **472** | 360 | **876** | 0 baleiaj invers; 15 ancile max |
| **B1.** `access_q(i)` ($h=9$) | $i=0,1,15,17,34$ | **170–1.211** | **170–1.211** | 45–101 | **876** | Auto-invers |
| **B2.** `test_same_bucket(i)` ($h=9$) | $i=0,1,15,17,33$ | **173–492** | **173–492** | 124–342 | **876** | Auto-invers, integral HMR |
| **C1.** `access_e(i) + exists` ($h=9$) | $i=0,1,17,34$ | **1.073–1.348** | **1.073–1.348** | 93–114 | **876** | 1 baleiaj $H_{\text{cuts}}$ + sawtooth |
| **C2.** `access_deg(i) + exists` ($h=9$) | $i=0,1,17,34$ | **1.360–2.709** | **1.360–2.709** | 97–177 | **876** | Include paritatea $r_i[0]$ |
| **D.** `local_split_update(i)` / `join` ($h=5\to 6$) | $i=0$ (39.311 scindări) | **4.262** | **4.262** | 742 | **876** | S1=1.607, S2=2.649, S3=6 |
| **D.** `local_split_update(i)` / `join` ($h=5\to 6$) | $i=1$ (24.591 scindări) | **5.193** | **5.193** | 863 | **876** | S1=1.656, S2=3.531, S3=6 |
| **D.** `local_split_update(i)` / `join` ($h=5\to 6$) | $i=5$ (24.461 scindări) | **4.977** | **4.977** | 803 | **876** | S1=1.852, S2=3.119, S3=6 |
| **D.** `local_split_update(i)` / `join` ($h=5\to 6$) | $i=15$ (24.379 scindări) | **4.437** | **4.437** | 653 | **876** | S1=2.342, S2=2.089, S3=6 |

### 3.2 Cost cumulat exact nod-cu-nod pe tranzițiile $h = 4 \to 12$ (tabel complet $i=0..34$ verificat pe 154 probe dirijate)

| Tranziție | Noduri acces / scindare | `access_deg` (un sens) | `access_q` (un sens) | `split_update` (un sens) | `same_bkt` (un sens) |
|---|---:|---:|---:|---:|---:|
| $h=4 \to 5$ | 16 / 16 | 39.590 | 11.285 | 76.487 | 5.213 |
| $h=5 \to 6$ | 32 / 32 | 72.271 | 30.661 | 140.135 | 13.085 |
| $h=6 \to 7$ .. $11 \to 12$ (fiecare $\times 6$) | 35 / 34 | 77.363 | 34.294 | 147.106 | 14.069 |
| **Total $h=4 \to 12$ (un sens)** | **258 / 252** | **576.039** | **247.710** | **1.099.258** | **102.712** |

*Notă de contabilitate:* `access_deg` și `access_q` trebuie dezcalculate după utilizare ($2\times$ dacă nu sunt fuzionate în același pas); `local_split_update` se plătește $1\times$ la dus și `local_join_update` $1\times$ la retur (total **2.198.516 T** doar actualizarea metadatelor pe $h=4..12$).

### 3.3 Necunoscute explicite (neincluse în prețul de mai sus)
- **Rutarea cuvintelor (Astra):** compactarea/extinderea payload-ului de $840 - 4b$ biți și livrarea celor 4 biți eliberați la frontierele `22+bm1` și `857-3*bm1`.
- **Aritmetica polinomială de scindare/reunire:** `T = Tr(α_j X) mod D`, `B = NT mod D`, `L = gcd(D, B)`, `R = D/L`, `U = (N+B)/R`, `V = B/L` în loc, plus restaurarea lui $D_i[r_i-1]$ din $(q_i, w_i, r_i \bmod 2)$.
- **Nivelurile timpurii $h=0 \to 4$ și dezcalcularea terminală $h=12 \to$ fază R2** (la nivel de porți complete, nu doar identitate algebrică).
- **Transformarea $H$ și inversa ei** (singurul program cunoscut la nivel de cuvinte costă 3.215.440 T/sens PROJECTED).

---

## 4. Primul pas lipsă

Deoarece bucla separată nod-cu-nod plătește deplasarea cozilor $H_{\text{pref}}$, $H_{\text{cuts}}$, $L_{\text{cuts}}$ de 34 de ori per nivel ($\approx 147\text{k T/nivel}$), **primul pas lipsă** pentru a face metadatele arborelui competitive cu pragul de 317k T este o **actualizare fuzionată pe nivel (un singur baleiaj `rank/select` per nivel)** în care o singură trecere peste `H_pref`/`H_cuts`/`L_cuts` actualizează toate nodurile scindate fără a repeta de 34 de ori testele `bm1 == v` și deplasările de 100 de biți (țintă: $\le 5\text{–}10\text{k T/nivel}$ în loc de 147k T), urmată de cuplarea interfeței de 4 biți eliberați cu rutarea de cuvinte a lui Astra și cu un singur pas polinomial reversibil complet în $Q \le 876$.

---

## 5. Surse primare verificate

1. **Thomas M. Cover**, *"Enumerative source encoding"*, IEEE Transactions on Information Theory, Vol. IT-19, No. 1, pp. 73–77, Jan. 1973. URL primar: <https://doi.org/10.1109/TIT.1973.1054929>.
   - *Rezultat utilizat:* formula de indexare lexicografică $i_S(x) = \sum_{j=1}^n x_j n_S(x_1,\dots,x_{j-1},0)$ cu coeficienți binomiali pentru secvențe de pondere fixă.
   - *Ce am verificat în text/referință:* este exact mecanismul din [R5 tree.cpp](../../pair_council_05/chair/tree.cpp) (`binom[1<<h][b] * binom[34][b-1]`), care explică de ce antetul Kraft R5 necesită aritmetică cu întregi mari pe 448 biți și nu admite acces local ieftin.
2. **Peter Elias**, *"Efficient storage and retrieval by content and address of static files"*, Journal of the ACM (JACM), Vol. 21, No. 2, pp. 246–260, April 1974. URL primar: <https://doi.org/10.1145/321812.321820>.
   - *Rezultat utilizat:* descompunerea Elias–Fano a unei secvențe monotone în biți inferiori ficși (`L`) și biți superiori în vector unar pur (`H`), cu spațiu $\approx n(\log_2(u/n) + 2)$ și acces prin `select_1(H, i) - i`.
   - *Ce am verificat:* separarea strictă `(H, L)` este baza directă a FODEF-861/866 și elimină complet fuziunile de istoric ale fluxurilor intercalate; anularea termenului liniar $b$ rezultă din alegerea $u = \ell_c + 2$ ($u=4, \ell_c=2$).
3. **Guy Jacobson**, *"Space-efficient static trees and graphs"*, Proc. 30th IEEE FOCS, pp. 549–554, 1989. URL primar: <https://doi.org/10.1109/SFCS.1989.63533>.
   - *Rezultat utilizat:* navigarea structurilor compacte prin primitivele `rank` și `select` pe vectori binari unari fără pointeri expliciți.
   - *Ce am verificat:* formularea `rank`/`select` pe bitvectori puri permite implementarea reversibilă prin contorizare bijectivă (fără fuziuni de stare).
4. **Rajeev Raman, Venkatesh Raman, S. Srinivasa Rao**, *"Succinct indexable dictionaries with applications to encoding $k$-ary trees, prefix sums and multisets"*, ACM Transactions on Algorithms (TALG), Vol. 3, No. 4, Article 43, 2007. URL primar: <https://doi.org/10.1145/1290672.1290680>.
   - *Rezultat utilizat:* limita informațională $\mathcal{B}(n,m) = \lceil \log_2 \binom{m}{n} \rceil$ pentru sume prefix și dicționare indexabile.
   - *Ce am verificat:* explică de ce o structură externă doar pe tăieturi ($B[0..33]$) nu poate coborî sub 32–34 biți fără a valorifica surplusul $\log_2(b!)$ al prefixelor sortate.
5. **Craig Gidney**, *"Halving the cost of quantum addition"*, Quantum 2, 74 (2018), arXiv:1709.06648. URL primar: <https://arxiv.org/abs/1709.06648> (DOI: <https://doi.org/10.22331/q-2018-06-18-74>).
   - *Rezultat utilizat:* construcția `temporary logical-AND` cu dezcalculare asistată de măsurare (`HMR` + corecție Clifford `CZ_IF`, 0 T la dezcalculare).
   - *Ce am verificat:* implementată și verificată exact prin `remove_and` (inclusiv verificarea algebrică a tuturor parităților HMR) în incrementoarele controlate, comparatoare și lanțurile `mcx_xor` din `check.py`.
6. **Ryan Babbush, Craig Gidney, Dominic W. Berry, Nathan Wiebe, Jarrod McClean, Alexandru Paler, Austin Fowler, Hartmut Neven**, *"Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity"*, Physical Review X 8, 041015 (2018), arXiv:1805.03662. URL primar: <https://arxiv.org/abs/1805.03662> (DOI: <https://doi.org/10.1103/PhysRevX.8.041015>).
   - *Rezultat utilizat:* iterația unară `sawtooth` (Fig. 5–7) cu $L-1$ operații `AND` și dezcalculare HMR în $n-1$ ancile curate.
   - *Ce am verificat:* implementată exact în `unary_iter_5anc_6bit` și varianta redusă de 4 ancile `unary_iter_4anc_6bit` pentru citirea $L_{\text{cuts}}[i]$ și $L_{\text{cuts}}[i-1]$ din `bm1`.
7. **Adriano Barenco, Charles H. Bennett, Richard Cleve, David P. DiVincenzo, Norman Margolus, Peter Shor, Tycho Sleator, John A. Smolin, Harald Weinfurter**, *"Elementary gates for quantum computation"*, Physical Review A 52, 3457 (1995), arXiv:quant-ph/9503016. URL primar: <https://arxiv.org/abs/quant-ph/9503016>.
   - *Rezultat utilizat:* Lema 7.2 — descompunerea porții $C^r X$ în $4(r-2)$ porți Toffoli folosind $r-2$ fire murdare restaurate exact.
   - *Ce am verificat:* implementată exact în ramura de rezervă a `mcx_xor` (folosind exclusiv registre disjuncte de metadate/ancile, niciodată payload) și în `ctrl_inc4` cu 1 ancilă curată (6 CCX + 1 HMR, folosind `z[0]` restaurat).

### Reproducere

Din directorul asignat `gemini_code`, cu prefixul PowerShell din [BRIEF.md](../BRIEF.md) (sub PowerShell 7.5+):

    python -I -B ..\guard.py check.py
