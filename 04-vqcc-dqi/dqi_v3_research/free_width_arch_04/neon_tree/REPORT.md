<!-- SPDX-License-Identifier: Apache-2.0 -->
# neon_tree • Schimbarea problemei de planificare arborescentă, auditul termenilor DP și obstrucții cantitative pentru transferurile de lungime trei

[Contractul rundei](../BRIEF.md) · [Script unic de verificare](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json)

## 1. Verdict final (dublu, strict condiționat)

Pe benchmark-ul fix structurat Reed–Solomon `[4095, 4025, 71]` peste `GF(4096)` (cel mult 35 de erori nenule distincte), cu `build: false` și `net_saving: null`, investigarea completă a spațiului celor **35.357.670** de arbori binari ordonați pe `[18, 35]` (fără a repeta căutarea fixă pe 65.536 de partiții și fără modelul cu determinant gratuit) și verificarea pe cuvinte a tuturor celor **103.078** de cazuri la ambele situri (`m=18` și `m=28`) conduc la un **verdict dual, precis cantitativ**:

1. **Plan nou condiționat (strict în regimul de produse pure cu grantul fix `retree` pentru `t >= 4`) — reparantezare echilibrată `2×2` cu `direct2(n=4)`.**
   Eliminarea interdicției `unroll=2` (impusă în runda 03 doar din cauza costului `10.764 T` al circuitului `borrow.py` cu reconstrucția lui `H`) și înlocuirea ambelor prefixe de 4 pași `[18, 22]` și `[28, 32]` din forma dezechilibrată `((m, (m+1, m+2)), m+3)` în forma echilibrată **`((m, m+1), (m+2, m+3))`**:
   - **elimină complet ambele noduri `t = 3`** (`(18, 21, 22)` și `(28, 31, 32)`);
   - micșorează ambele noduri adiacente măsurate `t = 1` de la `n = 4` la `n = 2` (`(18, 19, 21) [963 T] → (18, 19, 20) [363 T]` și `(28, 29, 31) [1.380 T] → (28, 29, 30) [696 T]`), economisind **1.284 T/sens** (**2.568 T** dus–întors = **30,57 produse echivalente/sens** de porți fizic măsurate);
   - înlocuiește cele două transferuri `direct3(t=3, n=2)` (`43 + 47 = 90` produse, `3 + 4 = 7` inverse) cu două transferuri neliniare **`direct2_n4(t=2, n=4)`** (`39 + 42 = 81` produse în tariful `gauge_tree` sau `40 + 45 = 85` produse cu împărțire executabilă explicită, și doar `2 + 3 = 5` inverse la dus / `4` la întors).
   - Comparat cu arborele fix + `direct3` literal (`93.522 T`, `302,5062 B`), acest plan nou atinge **PROJECTED `90.198 T` (`299,3767 B`, `+662,05 T` sub `300 B`)** în varianta optimizată (economisind **3.324 T** = **39,57 produse echivalente/sens**), **`90.534 T` (`299,6930 B`, `+326,05 T`)** cu împărțire explicit executabilă (`35,57` produse echivalente/sens), și chiar **`90.618 T` (`299,7721 B`, `+242,05 T`)** cu `direct2` literal (`34,57` produse echivalente/sens) — depășind pragul de 32 de produse în toate cele trei variante de produse pure, și supraviețuind chiar impunerii pragului `inplace_floor` pe `t >= 4` prin mutarea tăieturii rădăcinii la `k_root = 32` (**`90.572 T`, `299,7288 B`, `+288,05 T`**).

2. **Obstrucție cantitativă riguroasă (în orice model fizic sau global consistent — motiv pentru care planul NU este eligibil de `build`).**
   - **Însăși fragilitatea planului `2×2`**: adăugarea *doar* a celor 9 inverse nemascate (`9 × 102 = 918 T` dus–întors) ale celor două noduri `direct2_n4` împinge scorul peste `300 B` (**`91.116 T`, `300,2410 B`, `-255,95 T`**); taxarea miezului măsurat în loc `inplace_core_T` + inversa de exfoliere pe `t ∈ {2, 3}` (păstrând grantul `retree` pe `t >= 4`) mută rădăcina la `k_root = 33` și ajunge la **`91.578 T` (`300,6759 B`, `-717,95 T`)**.
   - **Sub `unroll = 2` (fără `t = 2`)**, nicio re-optimizare a arborelui nu atinge `< 300 B`: tranziția de fază a suprataxei pe `t = 3` are loc la **`+775 T/sens`** (`k_root: 28 → 33`, reducând de la 2 la 1 sit `t = 3`), cu `65 T/sens` prea târziu față de pragul de `300 B` (`+709 T/sens`). Astfel, `selective_direct3_literal` atinge **`92.250 T` (`301,3086 B`)**, varianta noastră strânsă `direct3_opt` (`39/42` produse) atinge **`91.914 T` (`300,9923 B`)**, chiar partajarea ipotetică gratuită cu pasul 3 (`f3, d1` gratuite, ignorând dezcalculul reversibil și lățimea) rămâne la **`91.242 T` (`300,3596 B`)**, iar eliminarea ambelor `t = 3` (`unroll = 3`) costă **`93.030 T` (`302,0430 B`)**.
   - **Auditul proiecțiilor inaccesibile din `retree.py`**: 11 din cele 16 noduri ale arborelui de referință `88.022 T` (`t >= 3`) sunt proiecții inaccesibile. Doar nodul rădăcină `(18, 28, 35)` (`t=10, n=14`) are un miez triunghiular măsurat în loc de **`5.142 T/sens`** (chiar cu `H, K, d_18` 100% gratuite!) față de **`3.173 T/sens`** în `retree.py` (`+3.938 T` dus–întors, depășind singur toată marja de `2.838,05 T` până la `300 B`).
   - **Consistent global (fără `H` gratuit pe niciun `t >= 2`)**: chiar sub un oracol imposibil cu exfolierea `(f_j, d_j, u_t)`, inversele și costul în loc gratuite (`oracle_free_peel_u_d`), minimul global pe toți cei `35.357.670` de arbori este **`106.500 T` (`314,7247 B`, `-15.639,95 T`)**. Cu `direct_t` consistent pe produse pure (`direct_all_opt_products`, fără inverse/în loc), minimul global este **`139.524 T` (`345,8160 B`, `-48.663,95 T`, rădăcină echilibrată `k_root = 24`)**, cu inverse **`145.440 T` (`351,3858 B`)**, iar cu miezul în loc **`165.072 T` (`369,8689 B`)**.
   - **Capacitate (`q = 889..1150`)**: **`q = 889` domină strict orice `q > 889`** în toate modelele (inclusiv cu partajarea `u`, `old_x/y` și acces afin simultan la `need <= q`), deoarece penalizarea `q^2` elimină `~715,7 T/qubit` (`7.843,3 T` la `q = 901`, `26.686,7 T` la `q = 937`), depășind economiile de `3×–6×`.

---

## 2. Auditul termenilor DP anteriori și separarea proiecțiilor inaccesibile

În bugetul de referință (`four.py`, `retree.py`), baza fixă pe sens este `28.725 T` (`25.683 T` pivoturi+rânduri pe `m = 18..34` și `3.042 T` normalizare terminală), deci `57.450 T` dus–întors. La `q = 889`, limita pentru `< 300 B` este `budget3(889, 300) = 90.860,054259 T`, lăsând cel mult **`16.705,027 T/sens`** pentru **toate cele 16 noduri de transfer combinate** (fără controale, salturi lungi, `Q→N` sau supraviețuirea scării prin `S3`).

Am verificat exact formula analitică a rangului `serial.py` pe toate cele 136 de perechi `(i, k)` din `serial.json`:
`H_all(i, k) = 852 + 24(k − i) − 12[k = 19]`, `extra_D(i, k, n) = 0` pentru `k = i + 1` și `12·max(0, n − [i = 18])` pentru `k − i >= 2`.
Am reprodus exact rezultatele `retree.json`: `83.566 T` (`unroll=1`), `88.022 T` (`unroll=2`), `93.030 T` (`unroll=3`), și `88.022 − 2(467 + 563) = 85.962 T` (`room4(889, 300) = 4.898,054259 T`).

Auditul nod cu nod al arborelui de referință `88.022 T` demască **două distorsiuni majore** ale termenilor `t >= 3` din `retree.py`:
1. **Tariful `pair(i, k, b)·42 + (rang − 889)·1`** tratează deficitul informațional de rang (`1 T` per bit lipsă din `serial.py`, o margine inferioară necesară, nu un cost realizabil) ca preț suficient pentru reconstrucția neliniară a lui `H` și `d_i`, ajungând să taxeze noduri `t = 3, 4, 5` (`467, 575, 683 T`) **mai ieftin decât un singur pas măsurat `t = 1` (`696 T`)** — motivul artificial pentru care DP-ul `retree.py` a generat o coloană vertebrală lungă de tip omidă la stânga (`t = 3..8, 10`).
2. **Sub-taxarea triunghiului în loc (`inplace_core_T`)**: chiar dacă un oracol ar furniza gratuit `H`, `K` (sau `η`) și `d_i`, aplicarea în loc `T → a·T/d_i mod z^n` în familia de porți măsurată (`triangular_nonunit` + `triangle`) costă pe sens `inplace_core_T(i, n) = (126 + 42n + 54R(n)) + (54R(n) dacă i=18 altfel 126 + 42n + 54R(n))`.

| Nod `(i, k, b)` | `t` | `n` | Statut | `retree` (T/sens) | Deficit rang (biți) | `inplace_core_T` (T/sens) | `direct_opt` (prod / T) | `direct_lit` (prod) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `(18, 19, 21)` | 1 | 4 | **MĂSURAT** | 963 | 0 | 963 | — | — |
| `(19, 20, 21)` | 1 | 2 | **MĂSURAT** | 696 | 0 | 696 | — | — |
| `(18, 21, 22)` | 3 | 2 | INACCESIBIL | 467 | 47 | 318 | 39 / 1.638 | 43 |
| `(18, 22, 23)` | 4 | 2 | INACCESIBIL | 575 | 71 | 318 | 60 / 2.520 | 68 |
| `(18, 23, 24)` | 5 | 2 | INACCESIBIL | 683 | 95 | 318 | 83 / 3.486 | 98 |
| `(18, 24, 25)` | 6 | 2 | INACCESIBIL | 791 | 119 | 318 | 110 / 4.620 | 134 |
| `(18, 25, 26)` | 7 | 2 | INACCESIBIL | 899 | 143 | 318 | 139 / 5.838 | 174 |
| `(18, 26, 28)` | 8 | 4 | INACCESIBIL | 1.367 | 191 | 834 | 202 / 8.484 | 264 |
| `(26, 27, 28)` | 1 | 2 | **MĂSURAT** | 696 | 0 | 696 | — | — |
| **`(18, 28, 35)`** | **10** | **14** | **INACCESIBIL** | **3.173** | **359** | **5.142 (`+1.969`)** | **445 / 18.690** | **627** |
| `(28, 29, 31)` | 1 | 4 | **MĂSURAT** | 1.380 | 0 | 1.380 | — | — |
| `(29, 30, 31)` | 1 | 2 | **MĂSURAT** | 696 | 0 | 696 | — | — |
| `(28, 31, 32)` | 3 | 2 | INACCESIBIL | 563 | 59 | 528 | 42 / 1.764 | 47 |
| `(28, 32, 33)` | 4 | 2 | INACCESIBIL | 671 | 83 | 528 | 63 / 2.646 | 72 |
| `(28, 33, 34)` | 5 | 2 | INACCESIBIL | 779 | 107 | 528 | 86 / 3.612 | 102 |
| `(28, 34, 35)` | 6 | 2 | INACCESIBIL | 887 | 131 | 528 | 113 / 4.746 | 138 |

Pe arborele fix `88.022 T`:
- doar impunerea pragului `inplace_core_T` pe nodul rădăcină `(18, 28, 35)` (cu `H, K, d_18` gratuite!) crește costul la **`91.960 T` (`301,0356 B`, `-1.099,95 T`)**;
- evaluarea consecventă `direct_opt` (fără inverse/în loc) pe acel arbore fix explodează la **`182.400 T` (`386,1829 B`)**, respectiv **`214.740 T` (`416,6303 B`)** cu `direct_lit`.

---

## 3. Planul nou de planificare: reparantezarea echilibrată `2×2` cu `direct2_n4` și testul de stres

### 3.1 Interfața și identitățile verificate pe toate cele 103.078 de rânduri

Pentru orice salt `t = k − i >= 1` cu pași unitari, continuantul `u_t` (`u_1 = 1`, `u_2 = f_{i+2}`, `u_s = f_{i+s} u_{s-1} + z^2 u_{s-2}`, grad `t − 1`) satisface identitatea exactă `d_k e_i + u_t = z^{2t} d_i e_k`, iar pentru `t = 3` satisfacem și identitățile de eliminare polinomială:
`f_2 a + u b = z^4 d_0`, `a = u d_1 + z^2 f_3 d_0`.

Pentru `t = 2` (`u_2 = f_2`) cu lățime de transfer **`n = 4` cuvinte** (`direct2_n4_opt`), interfața exactă la frontiera dreaptă a subarborelui stâng `[m, m+2]` primește doar `a = d_{m+2}[:8]` (8 cuvinte), `b = d_{m+1}[:6]` (6 cuvinte), cele 4 cuvinte nemodificate `T_4 = e_m[4:8]` și bitul de activare:
1. `f_2 = a / b mod z^2` (**3 produse**, 1 inversă `1/b_0`);
2. `d_0[:4] = (a[2:6] + f_2·b[1:6]) / z^2` prin interpolare Vandermonde transpusă `middle_k` (**4 produse** la `m = 18` cu `d_0[0] = 1`, **5 produse** la `m > 18`);
3. `r = 1/a mod z^8` prin recurența Frobenius în caracteristică 2 `r = a·r^2`: `r_0 = 1/a_0`, `r_1 = a_1 r_0^2` (1), `r_2 = a_2 r_0^2 + a_0 r_1^2` (2), `r_3 = a_3 r_0^2 + a_1 r_1^2` (2), apoi două parități `middle_k` pentru `r_4..r_7` (`5 + 5 = 10`) → **15 produse**, 1 inversă;
4. `η_4 = [z^4..z^7](f_2·r) = middle_k(r[3:8], f_2, 4)` (**5 produse**);
5. Aplicare `Y_4 = a[:4]·(T_4 + η_4) / d_0[:4] mod z^4`: produsul trunchiat prin Vandermonde în 7 puncte (**7 produse**, exact rangul Winograd `2n − 1 = 7`), iar împărțirea prin `d_0[:4]` costă **5/7 produse** în tariful `gauge_tree` sau **6/10 produse** (+ `0/1` inversă la dus, `0` la întors reutilizând `r[:4]`) în implementarea executabilă explicită `div_mod_z4`.

Total `direct2_n4_opt`: **`39` (exec `40`) produse + 2 inverse** la `m = 18` și **`42` (exec `45`) produse + 3 inverse dus / 2 întors** la `m = 28` — *exact același număr de produse* (sau `+4` în exec) ca `direct3_opt(t=3, n=2)`, dar cu **2 inverse mai puține** și **actualizând 4 cuvinte în loc de 2**, ceea ce micșorează cascada `t = 1` adiacentă de la `n = 4` la `n = 2`!

### 3.2 Comparația exactă pe blocurile `[18, 22]` și `[28, 32]` (și testul de stres)

| Bloc / Scenariu (PROJECTED la `q = 889`, cu `t >= 4` din `retree` dacă nu e specificat altfel) | Structură `[18, 22]` + `[28, 32]` | Rădăcină | `T` dus–întors | Scor `B` | Marjă `< 300 B` (T) | Economie vs `93.522 T` (prod eq./sens) |
|---|---|---:|---:|---:|---:|---:|
| Arbore fix `88.022 T` + `direct3` literal (`43+47`) | 2 × `t=3, n=2` | 28 | 93.522 | 302,5062 | −2.661,95 | 0,00 |
| Re-arbore `unroll=2` + `direct3` literal (`selective_direct3_literal`) | 1 × `t=3, n=2` (`m=18`) | 33 | 92.250 | 301,3086 | −1.389,95 | +15,14 |
| Re-arbore `unroll=2` + `direct3_opt` (`39/42`) | 1 × `t=3, n=2` (`m=18`) | 33 | 91.914 | 300,9923 | −1.053,95 | +19,14 |
| Re-arbore `unroll=2` + partajare ipotetică pas 3 (`f3, d1` gratuite) | 1 × `t=3, n=2` (`m=18`) | 33 | 91.242 | 300,3596 | −381,95 | +27,14 |
| Eliminare totală `t=2,3` (`retree_unroll3`) | 0 × `t=3` (cascadă 3 pași) | 33 | 93.030 | 302,0430 | −2.169,95 | +5,86 |
| **Plan nou `2×2` + `direct2_n4` literal (produse pure)** | **2 × `t=2, n=4`, 0 × `t=3`** | **28** | **90.618** | **299,7721** | **+242,05** | **+34,57** |
| **Plan nou `2×2` + `direct2_n4_exec` (div. executabilă `40+45`)** | **2 × `t=2, n=4`, 0 × `t=3`** | **28** | **90.534** | **299,6930** | **+326,05** | **+35,57** |
| **Plan nou `2×2` + `direct2_n4_opt` (`39+42`, produse pure)** | **2 × `t=2, n=4`, 0 × `t=3`** | **28** | **90.198** | **299,3767** | **+662,05** | **+39,57** |
| Plan nou `2×2` + `inplace_floor` pe `t >= 4` (`selective_direct2_and_3_plus_inplace_t4`) | `(18,20,22)` + `(32,34,35)` | 32 | 90.572 | 299,7288 | +288,05 | +35,12 |
| **STARE DE STRES 1**: Plan `2×2` opt + **doar** cele 9 inverse (`+918 T`) | 2 × `t=2, n=4` | 28 | **91.116** | **300,2410** | **−255,95** | — |
| **STARE DE STRES 2**: Re-arbore cu `inplace_core` pe `t ∈ {2,3}` (`selective_direct2_and_3_opt_inplace`) | 1 × `t=2, n=4` (`m=18`) | 33 | **91.578** | **300,6759** | **−717,95** | — |
| **STARE DE STRES 3**: Plan `2×2` fix + **doar** `inplace_core` pe rădăcina `(18,28,35)` (`+3.938 T`) | 2 × `t=2, n=4` | 28 | **94.136** | **303,0842** | **−3.275,95** | — |

Concluzia acestui tabel este impecabilă: **schimbarea problemei de planificare chiar depășește pragul de 32 de produse (`35,57–39,57` produse echivalente/sens)** în interiorul modelului de produse pure al rundei 04 — demonstrând că restricția `unroll = 2` a ascuns cel mai bun arbore local — dar **marja obținută (`+242..+662 T`) este complet anulată** de cel mai mic cost fizic real (inverse, triunghi în loc sau eliminarea granturilor inaccesibile pe `t >= 4`).

---

## 4. Scara completă de modele consistente, tranziții de fază și re-tarifare pe toate cele 4 axe

### 4.1 Teorema de contiguitate și imbricare triunghiulară (non-tree vs. arbore binar)

Deoarece transferul `T' = (a·T + K) / d_i mod z^n` este un operator Toeplitz inferior-triunghiular, coeficientul `T'[r]` depinde de toți coeficienții inferiori `T[0..r]` aflați la nivelul sursă `i`. În consecință, niciun program fără recalculare redundantă nu poate avansa perechea `j > k` de la nivelul `i` la `k` fără a avansa simultan prefixul contiguu `[k, j)`. Prin inducție asupra partiției sufixului pe niveluri curente, orice planificare de transfer fără recalculări redundante definește o ierarhie de intervale imbricate, izomorfă unui arbore binar ordonat pe `[18, 35]` (partițiile `r`-are din același nivel sursă `i` fiind exact omizile la stânga din cele `35.357.670` de forme). Inclusiv orizonturile parțiale de tipul `(18, 19, 22) + (19, 20, 21) + (19, 21, 22)` sunt deja conținute în acest spațiu DP.

### 4.2 Scara completă a modelelor DP (toți cei 35.357.670 de arbori, `q = 889`)

| Model DP (PROJECTED la `q = 889`) | `T` dus–întors | Scor `B` | Marjă `< 300 B` (T) | Rădăcină `(i, k, b)` | Distribuția salturilor `t` |
|---|---:|---:|---:|---|---|
| `retree_unroll1` (inaccesibil `t >= 2`) | 83.566 | 293,1328 | +7.294,05 | `(18, 29, 35)` | `1:3, 2:3, 3:3, 4:2, 5:2, 6:1, 7:1, 11:1` |
| `inplace_floor_fused_all_t` (doar triunghi în loc fuzionat, `H,K,d` gratuite) | 84.044 | 293,5828 | +6.816,05 | `(18, 31, 35)` | `1:4, 2:4, 3:3, 4:1, 5:1, 6:1, 9:1, 13:1` |
| `inplace_floor_all_t` (doar triunghi în loc, `H,K,d` gratuite) | 84.568 | 294,0762 | +6.292,05 | `(18, 31, 35)` | `1:3, 2:3, 3:3, 4:1, 5:1, 6:1, 7:1, 8:1, 9:1, 13:1` |
| `retree_unroll2` (referința rundei 04) | 88.022 | 297,3280 | +2.838,05 | `(18, 28, 35)` | `1:5, 3:2, 4:2, 5:2, 6:2, 7:1, 8:1, 10:1` |
| `inplace_floor_unroll2` (fără `t=2`, `H,K,d` gratuite) | 89.092 | 298,3354 | +1.768,05 | `(18, 31, 35)` | `1:6, 3:2, 4:1, 5:1, 6:1, 7:1, 8:1, 9:1, 11:1, 13:1` |
| **`oracle_free_peel_u_d`** (`f_j, d_j, u_t`, inverse, în loc GRATUITE; doar `1/a+η+apply`) | **106.500** | **314,7247** | **−15.639,95** | `(18, 29, 35)` | `1:5, 2:4, 3:3, 4:2, 7:1, 11:1` |
| **`direct_all_opt_products`** (consistent `t >= 2`, doar produse) | **139.524** | **345,8160** | **−48.663,95** | **`(18, 24, 35)`** | `1:7, 2:5, 3:2, 4:1, 6:1` |
| `direct_all_opt_no_t2` (consistent `t >= 3`, doar produse) | 143.196 | 349,2731 | −52.335,95 | `(18, 24, 35)` | `1:11, 3:3, 5:1, 6:1` |
| `direct_all_opt_with_recip` (consistent + inverse `102 T`) | 145.440 | 351,3858 | −54.579,95 | `(18, 24, 35)` | `1:7, 2:5, 3:2, 4:1, 6:1` |
| `direct_all_literal_products` (consistent literal, doar produse) | 154.392 | 359,8139 | −63.531,95 | `(18, 23, 35)` | `1:7, 2:6, 3:1, 4:1, 5:1` |
| `direct_all_opt_with_inplace` (consistent + `inplace_core` + inverse exfoliere) | 165.072 | 369,8689 | −74.211,95 | `(18, 26, 35)` | `1:9, 2:3, 3:1, 4:1, 5:1, 8:1` |
| `t1_only` (cascadă pură `t = 1`, `unroll = 16`) | 332.364 | 527,3707 | −241.503,95 | `(18, 19, 35)` | `1:16` |

Observație structurală majoră: odată ce salturile `t >= 2` sunt tarifate consecvent (`direct_all_opt_products`), arborele optim abandonează complet omida artificială de la `k_root = 28..33` și se echilibrează la **`k_root = 24`** (max `t = 6`, amortizând `direct_t` peste `n` mare), economisind **`42.876 T`** față de aplicarea `direct_opt` pe omida fixă (`182.400 T`) și **`192.840 T`** față de cascada pură (`332.364 T`), dar rămâne cu **`48.664 T`** peste `300 B`.

### 4.3 Tranzițiile de fază ale suprataxei pe `t = 3` (sub `unroll = 2`)

Baleierea exactă `extra ∈ [0, 2600]` T/sens pe toate nodurile `t = 3` (păstrând `t >= 4` din `retree.py`):
- `0 .. 709`: 2 situri `t = 3` (`(18,21,22)`, `(28,31,32)`), `k_root = 28`, trece `< 300 B` (`90.858 T` la `709`).
- `710 .. 774`: aceleași 2 situri, `k_root = 28`, dar depășește `300 B` (`90.862 T` la `710`).
- `775 .. 1729`: arborele comută la **1 singur sit `t = 3`** (`(18,21,22)`), **`k_root = 33`** (`91.122 T` la `775`, `92.250 T` la `1.339`).
- `>= 1730`: arborele elimină complet `t = 3` (`0` situri, `k_root = 33`, **`93.030 T`**).
Pragul maxim de scalare uniformă a `direct3` literal sub `unroll = 2` care rămâne sub `300 B` este **`0,6481`** (`90.860 T`, `299,9999 B`, cu `1.170` și `1.279 T/sens`).

### 4.4 Re-tarifare pe cele patru axe: tăietură rădăcină, orizont stâng, capacitate și ordine/partajare

1. **Tăietura rădăcinii (`k_root = 19..34` intern și `m_0 = 14..22` global contrafactual)**:
   - Intern pe `[18, 35]`: optimul se deplasează de la `k_root = 28` (`retree_u2`: `88.022 T`), la `k_root = 31` (`inplace_u2`: `89.092 T`), la `k_root = 33` (`sel_d3_opt`: `91.914 T`), și la `k_root = 24` (`direct_all_opt`: `139.524 T`).
   - Global pe `[0, 35]` (contrafactual cu `left_T(m_0)` din `optimistic_dp`, formarea `E` scalată exact `84(69 − m_0)` și `28.392 T` fix): în modelul **inaccesibil** `sel_d3_opt`, scăderea `m_0` la `16..14` pare să coboare sub `300 B` (`299,947 B` la `m_0 = 16`, `298,710 B` la `m_0 = 14`) *exclusiv* deoarece `retree` sub-taxează nodurile lungi din dreapta! Sub `direct_all_opt` consistent, direcția se **inversează complet**: `m_0 = 14` urcă la **`361,603 B`**, iar creșterea spre `m_0 = 22` coboară doar la **`331,532 B`** (`−33.492 T` peste `300 B`, chiar acordând gratuității `optimistic_dp` partea stângă).
2. **Orizontul stâng (`H_max = 1..16` și submulțimi de salturi)**:
   - Sub `retree_all_t`, limitarea orizontului la `H_max <= 4` nu atinge `300 B` (`90.888 T`, `300,026 B`); sub `retree_no_t2` este necesar `H_max >= 7` (`90.688 T`).
   - Sub `direct_all_opt`, optimul global (`139.524 T`) este deja atins la **`H_max = 6`**; salturile `t >= 7` nu mai sunt niciodată alese din cauza creșterii pătratice a exfolierii.
   - Submulțimi fără `t >= 4`: `{1, 2}` (`1.597` forme) dă `163.932 T`, `{1, 3}` (`277` forme) dă `151.260 T`, `{1, 2, 3}` (`37.449` forme) dă `147.708 T` în `direct_opt` (`97.900 T` chiar și în `retree`).
3. **Capacitate (`q = 889..1150`)**:
   - În toate cele 6 modele baleiate pe toate cele `262` de lățimi, **`q = 889` este minimizatorul unic**.
   - Chiar în scenariul generos `width_shared` (care acordă partajarea lui `u` `−114 T` pe `t=1, i>18` la `q >= 901`, `−270 T` la `q >= 913` și `inplace_core` gratuit ori de câte ori `rang <= q`), penalizarea bugetului global față de `889 Q` este **`7.843,3 T`** la `q = 901` (economie doar `1.368 T`, `353,323 B`), **`14.264,4 T`** la `q = 913` (economie `4.452 T`, `358,067 B`), **`26.686,7 T`** la `q = 937` (economie `8.304 T`, `370,123 B`) și **`109.829,1 T`** la `q = 1150` (`484,209 B`).
4. **Ordine și partajare adiacentă**:
   - Reordonarea internă a lui `direct3` (`direct3_opt`: `middle_k` pentru `d_1` `8→5` și `d_0@28` `4→3`, recurența Frobenius `r_2, r_3` `6→5`) reduce `90 → 81` produse/sens (`39` la `m=18`, `42` la `m=28`), lăsând un deficit de **23 de produse** până la pragul de 58.
   - Fuzionarea cu pasul 3 (`high_gate` + `f_3, d_1`): chiar ignorând faptul că `high_gate` suprascrie `d_1` în loc (distrugând calea de dezcalcul reversibil pentru `f_2, d_0`) și că reținerea `(f_2, d_0)` cere `+36..+48` biți peste cei 36 de biți curați de la `889 Q`, economia maximă (`8` produse Vandermonde/sit) lasă `81 − 16 = 65 > 58` produse (`91.242 T`, `300,360 B` chiar cu re-arbore `k_root = 33`).
   - Partajarea pe coloană vertebrală (`u_t, d_i` între `(i, k, k+1)` și `(i, k+1, k+2)`) cere `+36..+72` biți persistenți (imposibil la `889 Q`, strict deficitar în `B` la `q >= 961`).

---

## 5. Verificări pe fixturile furnizate (VERIFIED pe cuvinte)

Toate cele **103.078** de rânduri (`102.400 weighted + 14 historical + 664 directed`, exact în această ordine) la `m = 18` și `m = 28` din `four.batches4` au trecut cu `0` erori (dus, întors, identitate `Y = T` pe ramura inactivă, identitățile de eliminare `f_2 a + u b ≡ z^4 d_0 mod z^6` și `a ≡ u d_1 + z^2 f_3 d_0 mod z^4`, plus identitatea de grad 8 pentru `direct2_n4_opt` în ambele regimuri `unit_d0 ∈ {False, True}`):

| Sit | Cohortă | Rânduri | Active | `direct3_opt` SHA-256 (identic cu `direct3.json`) | `direct2_n4_opt` SHA-256 (`t=2, n=4`) | `full_Y` SHA-256 |
|---|---|---:|---:|---|---|---|
| `m=18` | `weighted` | 102.400 | 102.293 | `62fa18b5c8ba6925…4ce3d6200d5` | `61855d1c2bdc6f21…13b7bbe3610bb` | `995b5a4daeb5287f…63a13a95911f85` |
| `m=18` | `historical` | 14 | 14 | `4091e09820425d78…4ce90e39fee7e` | `104a6e5d40d8e22c…c0aff1cdcbb2` | `a243ca8732e5a589…4f1a9710b0e8dc` |
| `m=18` | `directed` | 664 | 185 | `81f96eae50651631…a0da27dddb40a` | `71bbe74117036e6d…5931628657650a` | `3a4de1dc27466cd2…1116ab292dacbfe` |
| `m=28` | `weighted` | 102.400 | 64.708 | `f6ddcf5c609868bf…a7f23f065b266` | `6a0717ab0852c617…5773862612772e` | `6e35653f57273965…4e9f1ce7fd41f77` |
| `m=28` | `historical` | 14 | 10 | `ffc91adce0784082…91777eea0ae390` | `c2d1563d64b06d51…31f41bc2d61c7` | `9a5da557c6913e02…fbe98b5ec159ac` |
| `m=28` | `directed` | 664 | 145 | `2cd2d8381e5467f0…b7b50db615160` | `b2642413260efe42…35feea762ec59` | `0129858a6fca2754…3c08993f8d6968` |

Amprentele SHA-256 complete (inclusiv `direct2_low_sha`, `direct2_high_sha`, `direct2_n4_unit_sha`) sunt înregistrate determinist în `receipt.json`. Toate câmpurile la nivel de porți (`complete_Q`, `HMR`, `charged_T`, `forward_T`, `return_T`, `peak_Q`) sunt `null`, iar `build` este `false`, `net_saving` este `null`.

**Elemente lipsă pentru un circuit complet:** realizarea pe porți a oricărui transfer `t >= 2` la `889 Q`, formarea și ștergerea coerentă a bitului de ramură, circuitele pentru salturi lungi (`h >= 2`), exportul `Q → N` și supraviețuirea scării prin `S3`, precum și auditul global de lățime, fază și HMR al întregului subarbore drept.
