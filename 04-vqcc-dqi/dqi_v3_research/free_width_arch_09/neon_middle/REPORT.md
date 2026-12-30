<!-- SPDX-License-Identifier: Apache-2.0 -->
# neon_middle · Controlul reversibil al marginii dintre două blocuri la 889 Q

**Verdict · build=false, net_saving=null.** Referința certificată rămâne arhiva **#76** la **306.231.705.417,759** și **889 Q** (prag proiectat pentru sub 300 B: reducere >6.619,0653 T la Q fix). Am rezolvat controlul marginii dintre blocuri pentru salturi $h \in \{1,2\}$ (inclusiv salturile de grad 2 care traversează frontiera dintre blocuri) și opriri autentice la grad necunoscut, fără ramificare gratuită, fără istoric ascuns și cu inversă strict din partea curentă:

1. **Teoremă negativă + martor explicit (greutate 28).** Decalarea lui `jump2.py` pe paritatea schimbată după $\Delta(k)=0, e_0 \neq 0$ (rămânând pe paritatea pară) **nu este inversabilă local**, chiar și cu un bit de paritate $m \bmod 2$.
2. **Arhitectura 1 (`jump2.py` decalat cu revenire imediată la paritatea canonică).** Verificată pe cuvinte $0 \to 35$ pe toate cele **103.078** de probe (inversă strict din `(D, K)`). Pe porți la **889 Q**, doar selectoarele Pasului 1 costă **615 T** (dus) + **314 T** (retur) = **1.858 T / tăietură** dus–întors (**24.154 T** pe 13 tăieturi), panta liniară rămâne **126k T/sens** ($84k$ pentru `jump2` + $42k$ pentru revenirea `step1`), iar starea intermediară dintre Pasul 1 și Pasul 2 nu este aliniată la dreapta.
3. **Arhitectura 2 (operator unificat $U_t$ pe grad țintă $t+1$ pentru $h \in \{1,2\}$ + aliniere CSWAP in-place la exact 889 Q).** O singură convoluție cu 3 coeficienți (`interpolate3`, **42(t+1) T**, 0 auxiliare suplimentare) servește simultan pașii $t \xrightarrow{1} t+1$ și $t-1 \xrightarrow{2} t+1$ fără permutare pe ramura activă, cu selectoare la **47 T** (dus) + **36 T** (retur) = **332 T / tăietură** dus–întors și aliniere in-place **12(t+1) T** pe porți. Verificată integral pe cuvinte $0 \to 35$ pe toate **103.078** de probe (amprente `D_K` și `pk` identice cu `chain.json`) și pe porți `ExactGateSim` la **889 Q** pe tăieturile canonice $k \in \{9, 17, 25, 33\}$ pe **102.624** probe/tăietură (**100%** din cele 102.400 ponderate + **100%** din cele 14 istorice + 210 dirijate fără $h \ge 3$ pe $[9, 35)$), plus test dedicat pe porți la $k=9$ pe toate cele **664** de probe dirijate cu $h \ge 3$.

## 1. VERIFIED · Martor negativ pentru `jump2.py` pe paritate decalată

Când $\Delta(k)=\Gamma_1^2+\Gamma_0\Gamma_2=0$ și $e_0(k)\neq 0$ (51.869 cazuri ponderate pe tăieturile $9\dots 33$, amestecând opriri autentice de grad par cu salturi de grad 2 care traversează frontiera), un pas `step1(k→k+1)` schimbă paritatea. Dacă blocul următor continuă cu `jump2` pe paritatea schimbată, starea rezultată la grad par nu mai distinge local între un salt `jump2` aliniat pe paritatea pară și o intrare singulară `step1` de pe paritatea impară.

Am construit determinist două sindroame RS valide de greutate **28** (`seeds = 901201, 901202`; poziții, etichete și amprente SHA-256 salvate în [receipt.json](receipt.json)) cu indici normali $[0\dots 8, 10, 11, 12, 14]$, respectiv $[0\dots 12, 14]$:

| Martor | Operații $7 \to 12$ | Ultima operație | Observabile locale la $m=12$ (`parity, D0≠0, Q0≠0, A0(D,Q)≠0, E0≠0, E1≠0, Δ12≠0`) |
|---|---|---|---|
| $S_1$ (greutate 28) | `step1(7→8), jump2(8→10), jump2(10→12)` | `jump2(10→12)` | `(0, True, True, True, False, True, True)` |
| $S_2$ (greutate 28) | `jump2(7→9), jump2(9→11), step1(11→12)` | `step1(11→12)` | `(0, True, True, True, False, True, True)` |

Toate observabilele locale și bitul de paritate coincid la $m=12$, dar inversele locale cer operații diferite (`jump2.inverse` vs `step1.backward`). Rezultatul completează coliziunea fără grad de greutate 27 din [max_audit](../../free_width_arch_08/max_audit/REPORT.md): chiar și la grad $m$ cunoscut, păstrarea parității decalate fără biți de istoric per frontieră este local neinversabilă.

## 2. VERIFIED · Verificare pe cuvinte $0 \to 35$ pe toate cele 103.078 de probe

Ambele arhitecturi reversibile pornesc de la $(1, S)$ (istoria completă $0 \to 35$, nu doar $9 \to 35$), verifică la terminal `(D, K)` și `pk` față de `free_width_arch_07/receipts/chain.json`, și refac exact $(1, S)$ strict din `(D, K)` fără etichete de grad sau date ascunse.

- **Arhitectura 1 (reversibilă prin snap-back imediat):** la fiecare tăietură impară $k \in \{1, 3, \dots, 33\}$, Pasul 1 rulează `jump2.forward` pe $m=k$ ($\Delta(k)\neq 0 \to k+2$) și pe $m=k-1$ ($\Delta(k-1)=(A_0 e_1)^2 \neq 0 \to k+1$, partajând nucleul polinomial prin completare cu un zero la dreapta), apoi stratul disjunct $h \ge 3$ (doar pe `directed`), apoi Pasul 2 rulează `step1` de revenire (`k+1→k+2`, unde $A_0(D,Q)=Q_0^2 B_0^{(k+1)}=0$, complet disjunct de Pasul 1) și `step1` singular (`k→k+1`, cu $Q_0\neq 0$, disjunct de $Q_0=0$ din saltul decalat). Notă tehnică: la $m=2$ ($0 \to 2$ pe `directed`), `jump2.A0` și `jump2.inverse` accesează `q[2]` și necesită completare cu un zero (`A0_safe`, `inverse_safe`).
- **Arhitectura 2 (operator unificat $U_t$):** la fiecare grad țintă $t+1$ ($t=0\dots 34$), un singur operator $U_t$ execută simultan $t \xrightarrow{1} t+1$ ($e_0\neq 0$) și $t-1 \xrightarrow{2} t+1$ ($e_0=0, e_1\neq 0$), păstrând exact etalonul canonic al lui `ag.forward` (amprenta `D_K` coincide bit cu bit cu `chain.json`, fără rescalarea $1/e_0^2$ sau $a_0/e_1$ din `jump2.py`).

| Cohortă | Probe | Arch 1: `staggered_jump2` | Arch 1: `snapback_step1` | Arch 2: $h=2$ total (`cross / align` $k\ge 9$) | $h \ge 3$ | Opriri autentice (`par / impar`, $m<35$) | `chain.json` |
|---|---:|---:|---:|---:|---:|---:|---|
| `historical` | 14 | 0 | 0 | 0 (`0 / 0`) | 0 | `6 / 8` | exact (`D_K, pk`) |
| `directed` | 664 | 144 | 461 | 167 (`91 / 20`) | 823 | `319 / 299` | exact (`D_K, pk`) |
| `weighted` | 102.400 | 386 | 375 | 731 (`274 / 254`) | **0** | `51.635 / 47.947` | exact (`D_K, pk`) |

Pe toate cele **102.400** de probe ponderate și **14** istorice există **0** salturi cu $h \ge 3$: domeniul exact $h \le 2$ + opriri autentice acoperă **100%** din cohortele ponderată și istorică.

## 3. VERIFIED · Circuite pe porți la exact 889 Q (`ExactGateSim`)

Pe reprezentarea aliniată la dreapta $(\hat{A}, \hat{B}, W)$ din `align.py`/`wire_layout()`, la pasul $t$:
- **Selectoare comune `(C, J)` fără istoric:** la intrare, $c_1 = [\hat{A}_0 \neq 0][\hat{W}_0 \neq 0]$ și $J = c_2 = [\hat{A}_0 = 0][\hat{A}_1 \neq 0][\hat{B}_0 \neq 0]$, $C = c_1 \oplus c_2$ costă **47 T** (vârf 888 Q); la ieșire, $c_1 = [\hat{D}_0 \neq 0][\hat{Q}_0 \neq 0]$ și $J = c_2 = [\hat{D}_0 \neq 0][\hat{Q}_0 = 0][\hat{Q}_1 \neq 0]$ costă **36 T** (vârf 888 Q). Total: **83 T/pas/sens** (**332 T / tăietură** dus–întors).
- **Nucleu unificat fără permutare activă:** pe ambele ramuri $h=1$ ($J=0$) și $h=2$ ($J=1$), noul cofactor este identic $\hat{Q}_{\text{nou}} = \hat{A}$, iar actualizarea $\hat{D}[3\dots t+1]$ este aceeași convoluție de 3 coeficienți (`interpolate3`: **42(t+1) T**, 0 auxiliare). Pe domeniul $h \le 2$ + opriri autentice, $C=0 \implies W_0 = 0$ este invariant exact: el elimină parcarea `P0` și permite păstrarea reciprocei $u = C/a_0$ vie peste `interpolate3` (eliberând/refăcând doar bitul $J$ cu $11+12=23$ T în loc de $104$ T pentru $u$, la vârf exact **889 Q**), plus ștergeri HMR in-place pe $W_0$ (**0 T**). Costul `ut_part_b_opt` este exact **973 + 42(t+1) T**, `ut_part_a_opt` este **290 T** (dus) / **302 T** (retur), iar transferul cozii `ut_part_c_opt` (doar la primul pas $k$) este **1.198 T** în ambele sensuri.
- **Aliniere in-place pe porți (`ut_align_cswap`):** pe $C=0$, interschimbarea controlată a `[W[1]] + B` cu `A` (**12(t+1) T**, 0 auxiliare) trece direct din `steps[t]` în `steps[t+1]` pentru toate pauzele $e_0=0$ și toate opririle autentice, eliminând complet apelurile pe cuvinte `fallback` și `store_row` dintre pași din `units.py`/`remask.py`.

### Rezultate măsurate pe porți (0 erori de valoare, inversă, fază, auxiliare sau semne HMR)

| Test pe porți (`Q ≤ 889`) | Probe | Dus (T) | Retur (T) | Total (T) | Vârf Q | Perechi semn–probă HMR | Evenimente executate pe porți |
|---|---:|---:|---:|---:|---:|---:|---|
| Arch 1 selectoare Pass 1 (`k=9`) | 103.078 | 615 (`fwd`) / 314 (`rev`) | 615 / 314 | 1.858 | 889 | 52.982.092 (`28.243.372 + 24.738.720`) | `active_fwd=102.544`, `active_rev=102.505` |
| Frontiera `directed` cu $h \ge 3$ (`k=9`, `raw W0`) | 664 | 3.362 | 3.374 | 6.736 | 889 | 908.352 | 443 benzi $h \ge 3$ păstrate identic; 5 coliziuni `m=8, h=3` izolate |
| **Arch 2 bloc complet `k=9`** ($U_9+$align$+U_{10}+$align) | 102.624 | 5.024 (`3084+1940`) | 5.048 | **10.072** | **889** | 192.112.128 | `cross_h2=39`, `align_h2=25`, `inact=(81, 87)` |
| **Arch 2 bloc complet `k=17`** ($U_{17}+$align$+U_{18}+$align) | 102.624 | 5.888 (`3516+2372`) | 5.912 | **11.800** | **889** | 192.112.128 | `cross_h2=31`, `align_h2=39`, `inact=(168, 158)` |
| **Arch 2 bloc complet `k=25`** ($U_{25}+$align$+U_{26}+$align) | 102.624 | 6.752 (`3948+2804`) | 6.776 | **13.528** | **889** | 192.112.128 | `cross_h2=30`, `align_h2=15`, `inact=(1.534, 3.369)` |
| **Arch 2 bloc complet `k=33`** ($U_{33}+$align$+U_{34}+$align) | 102.624 | 7.616 (`4380+3236`) | 7.640 | **15.256** | **889** | 192.112.128 | `cross_h2=3`, `align_h2=3`, `inact=(90.302, 99.804)` |

Cele 4 tăieturi coliniare $k \in \{9, 17, 25, 33\}$ (**50.656 T** cumulat dus–întors față de **26.448 T** pentru `units` fără $h=2$ și fără aliniere; **768.448.512** perechi semn–probă în Arch 2 și **822.338.956** perechi semn–probă verificate în total; **625.304** pași $h=1$, **103** salturi $h=2$ încrucișate, **82** salturi $h=2$ aliniate și **195.503** benzi inactive/oprite aliniate direct pe porți) verifică exact legea afină:
- $U_k$: $54k + 2.598$ T (dus), $54k + 2.610$ T (retur); $U_{k+1}$: $54k + 1.454$ T (dus), $54k + 1.466$ T (retur).
- **Bloc complet $k \to k+2$ (ambele sensuri): $216k + 8.128$ T**, din care selectoare **332 T**, aliniere CSWAP **$48k + 72$ T**, nucleu unificat **$168k + 7.724$ T**.
- **Limita exactă a domeniului ($h \ge 3$):** testul dedicat pe toate cele 664 de probe `directed` la $k=9$ demonstrează că nucleul general (`park_w0=True`, `ut_part_b_raw_w0`) nu împarte niciodată la zero și păstrează identic toate cele 443 de benzi cu $h \ge 3$ în așteptare la 889 Q, dar confirmă exact cele **5** cazuri `m = 8, h = 3` unde $W_0 = e_2 \neq 0$ pe $C=0$ provoacă o coliziune pe selectorul de retur nealiniat (0 cazuri pe `weighted` și `historical`). Stratul $h \ge 3$ trebuie tratat separat și disjunct pe $(Q_0 = Q_1 = 0)$.

## 4. PROJECTED · Comparații locale izolate și costuri nerezolvate

Din legea afină exactă $216k + 8.128$ T verificată la $k \in \{9, 17, 25, 33\}$, proiecția pe toate cele 13 tăieturi impare $k = 9 \dots 33$ (26 pași dus–întors) este **164.632 T** (selectoare **4.316 T**, aliniere CSWAP **14.040 T**, nucleu **146.276 T**):

| Comparație locală izolată (ambele sensuri) | Arch 2 ($U_t+$align) | Referință runda 08 / Arch 1 | Diferență locală izolată | Observație de domeniu |
|---|---:|---:|---:|---|
| Selectoare (13 tăieturi, 26 pași) | **4.316 T** | `routed`: 22.620 T | **−18.304 T** | `Arch 2` include și $h=2$ încrucișat/aliniat |
| Selectoare (13 tăieturi) vs Arch 1 Pass 1 | **4.316 T** | Arch 1 Pass 1: 24.154 T | **−19.838 T** | Fără selectoarele Pasului 2 din Arch 1 |
| Panta liniară / tăietură / sens | **84k** (fără align) / **108k** (cu align) | `units`: 84k; Arch 1: 126k; `max_width`: 210k ($h\le 2$) / 540k | **0** pantă extra peste `units` | `units` nu execută $h=2$ și nu aliniază pe porți |
| Fereastra $9 \to 13$ vs `max_width` | **20.576 T** (`10.072` verif.) | `max_width`: 57.516 T (`unit+h2`: 35.100 T; `+stop`: 35.796 T) | **−36.940 T** (`−14.524 T` vs `unit+h2`) | `Arch 2` fără $h\in\{3,4\}$ și fără proiecția intermediară; include selectoare, intrare $k-1$ și aliniere |
| Fereastra $17 \to 21$ vs `max_width` | **24.032 T** (`11.800` verif.) | `max_width`: 66.156 T (`unit+h2`: 40.956 T; `+stop`: 41.652 T) | **−42.124 T** (`−16.924 T` vs `unit+h2`) | Idem |
| Fereastra $25 \to 29$ vs `max_width` | **27.488 T** (`13.528` verif.) | `max_width`: 74.796 T (`unit+h2`: 46.812 T; `+stop`: 47.508 T) | **−47.308 T** (`−19.324 T` vs `unit+h2`) | Idem |
| Total 13 tăieturi vs `units` ($h=1$ singur) | **164.632 T** | `units`: 85.956 T | **+78.676 T** | Prețul real măsurat al absorbției $h=2$ + opriri + aliniere pe porți (față de ~430k T la enumerare) |

**Costuri nerezolvate (exclus din orice scădere din #76):**
- Proiecțiile $E$ dintre tăieturi (38.688 T în `padded.py`, încă dependente de 6 biți de grad și `join/outof` pe cuvinte).
- Prefixul $0 \to 9$ fără control extern (23.434 T în `padded.py` doar cu control furnizat).
- Stratul rar $h \ge 3$ (0 cazuri ponderate/istorice, necesar pentru completitudine pe `directed` și pentru cele 5 cazuri `m=t-1, h=3` la $k=9$).
- Conversia reversibilă $B \leftrightarrow R$ / $T \leftrightarrow E$ pe porți, ieșirea terminală, căutarea Chien, programul global de qubiți și scorul complet #76.

**Reproducere** (din `free_width_arch_09/neon_middle`, cu prefixul CPU/1-thread din `../BRIEF.md`): `python -I -B ..\guard.py check.py`. Fișiere generate determinist: [check.py](check.py), [receipt.json](receipt.json), [handoff.json](handoff.json), [REPORT.md](REPORT.md).
