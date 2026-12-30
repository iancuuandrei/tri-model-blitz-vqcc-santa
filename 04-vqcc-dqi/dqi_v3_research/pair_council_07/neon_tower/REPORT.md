<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 7 · `neon_tower` · Transferul local în loc `h6 → h9` (și `h6 → frunze`) pe `GF(64)/GF(8)`

**Concluzie executivă.** Am construit și verificat la nivel exact de porți (`X`, `CX`, `CCX`, `CSWAP`, `HMR`, `Z_IF`, `CZ_IF`, zero ramificare clasică, restaurare completă a ancilelor) o familie de circuite reversibile în loc pentru pasul critic `h=6 → h=9` pe turnul aliniat `GF(4096) → GF(64) → GF(8)` (`alpha=937`, `beta=70`, `gamma=12`, unde **`beta² + beta + 1 = 0`**):

1. **VERIFIED, grup izolat `m=2` (`h6 ↔ h9`, locator + numărător):** **174 T dus / 168 T întors** la **34 ancile curate** (`Q = 874 ≤ 876` la frontiera completă de 840 biți; sau **168 / 162 T** la 43 ancile). Verificat exhaustiv pe toate cele **2.017 perechi valide din `GF(64)`** (`6.049` cazuri cu reziduuri anulate și umplere repetată `(0,0)`) și pe toate cele **485.026 grupuri reale `m=2`** din lotul R6 de 116.993 intrări. Integrat pe întregul registru dens de 35 sloturi cu prefixe repetate (`m2_dense35_pass`), costă **7.976 T dus / 7.772 T întors la `Q = 869 ≤ 876`**, verificat pe toate **116.993 rânduri**.
2. **VERIFIED, grup izolat `m=3` (`h6 ↔ h9`, locator + numărător):** **698 T dus / 682 T întors** la **36 ancile curate** (`Q = 876 ≤ 876`; sau **665 / 646 T** la 51 ancile). Tratează unificat fără ramificare clasică toate cele 4 partiții `(3)`, `(2,1)`, `(1,2)`, `(1,1,1)`, zerourile repetate `(0,0,0)` și `(0,0,x)` și reziduurile care se anulează. Verificat exhaustiv pe toate cele **41.728 triplete valide din `GF(64)`** și pe toate cele **90.542 grupuri reale `m=3`** din lotul R6.
3. **VERIFIED, circuit complet pe registrul dens de 35 sloturi (`m = 1…35`, `Q = 869 ≤ 876`):** Exploatând compresia reversibilă Elias–Fano (`pack16`) pe cei 4 biți superiori sortați ai prefixului `p₆` (**eliberând 90 qubiți curați în interiorul frontierei de 840 biți** pentru `1.031 T`), am realizat transferul complet **`h6 ↔ frunze` (toate cele 35 poziții sortate și reziduurile `g`)** în **125.714 T dus / 125.714 T întors la `Q = 869 ≤ 876`** (zero `CSWAP`, `57.325` HMR/sens). Verificat pe toate **116.993 intrări R6** (`102.400` ponderate + `14.593` dirijate, inclusiv `m=35`, zerouri repetate, rădăcini reale `y=0` în grupuri `p₆>0`, reziduuri anulate) — `11.740.160.000` benzi HMR verificate cu zero erori. Compunerea exactă cu `roll.py` (`22.222 T`) produce bit cu bit `tower9.npy` (`147.936 T/sens`, `Q = 876`). Legătura directă cu faza (`h6 → frunze → pack16 → phase16 → unpack16 → frunze → h6`, ocolind `h=9` și economisind `44.444 T`) este verificată complet pe **102.400 probe ponderate + 40 dirijate** cu toate cele **4.095 măști independente** (`51.168` faze negative ponderate, **`13.831.884.800` coeficienți HMR**, zero erori): **`272.365 T` total, `Q = 876`**.
4. **Evaluare onestă față de plafonul de 290 B (`PROJECTED`).** **CERTIFIED** rămâne exclusiv arhiva istorică `#76` (`306,231705418 B`, `Q = 889`, `325.266,923695 T/shot`, `325.796 T` statice, 0 erori în 307.200 probe oficiale). Deși circuitul nostru rezolvă constructiv lățimea `Q ≤ 876` pe întreg pasul `h6 ↔ frunze`, costul său de `251.428 T` dus–întors consumă singur aproape tot bugetul rămas de `296.299,432 T` (fără `roll.py`, scăzând `19.215 T` fază și `1.722 T` împachetare din plafonul `317.236,432 T`), lăsând doar `44.871 T` dus–întors pentru `H` și `h0 → h6`. **Nu revendicăm un scor nou sau o justificare pentru build.**

---

## 1. Structura algebrică exactă a extensiei `GF(64)/GF(8)` în baza aliniată

În baza aliniată din [tower.py](../../pair_council_06/chair/tower.py) (`alpha=937`, `beta=70`, `gamma=12`, modul `0x1053`), verificăm exact (`receipt.json`, `VERIFIED`):

- **`GF(8) = GF(2)[alpha]`** cu `alpha³ + alpha + 1 = 0` ocupă biții `0..2`.
- **`delta₈ = beta⁸ + beta = 1`** și **`c_beta = beta · beta⁸ = 1`** — deci **`beta² + beta + 1 = 0`** (`beta ∈ GF(4) \ GF(2)`). Astfel **`GF(64) ≅ GF(8) ⊗_{GF(2)} GF(4)`** și pentru `x = v + beta·u`, `y = v' + beta·u'` (`u, v, u', v' ∈ GF(8)`):
  - Produs în `GF(64)`: `(v v' + u u') + beta·(u v' + v u' + u u')` (fără nicio constantă `c_beta ≠ 1`).
  - Conjugare `GF(64)/GF(8)`: `x⁸ = (v + u) + beta·u` (3 porți `CX`, 0 T).
  - Normă `GF(64)/GF(8)`: `N(x) = x⁹ = v² + u v + u² ∈ GF(8)` (`6 CCX`, HMR de 0 T).
  - **Inversare totalizată `x ↦ x⁶²` în `GF(64)` (`0 ↦ 0`):** `x⁻¹ = N(x)⁻¹ · x⁸`. Deoarece `inv₈(z) = z⁶` are grad boolean `≤ 2` (`3 CCX`, 0 T la desfacere HMR) și este o **involuție** (`(z⁶)⁶ = z`), obținem două regimuri verificate în [gf_gates.py](gf_gates.py):
    - `compact=False`: **21 CCX**, 12 ancile vii (`N`, `inv_N`, `out`), desfacere completă HMR de **0 CCX**.
    - `compact=True`: **27 CCX**, **9 ancile vii** (eliberăm imediat `N` din `inv_N` prin involuție HMR de 0 CCX și recalculăm `N` cu 6 CCX la ieșire).
  - **Produs biliniar simetric de rang 15 în `GF(64)`:** Prin `GF(64) = GF(4)[alpha]` de grad 3 peste `GF(4)`, interpolarea în cele 5 puncte ale lui `ℙ¹(GF(4)) = {0, 1, beta, beta+1, ∞}` produce 5 produse peste `GF(4)` (câte 3 `CCX` fiecare) → **`5 × 3 = 15 CCX`** (față de 18 cu Karatsuba peste `GF(8)`), verificat pe toate cele 4.096 perechi în [gf_gates.py](gf_gates.py).
  - **Decuplarea numărătorului `N ∈ GF(4096)[Y]`:** Deoarece `GF(4096) = GF(64) ⊕ gamma·GF(64)` iar toți coeficienții lui `D` și translațiile `beta·u` sunt în `GF(64)`, orice înmulțire sau împărțire a unui coeficient al lui `N` cu un scalar din `GF(64)` se decuplează în **două operații paralele identice pe 6 biți** (`2 × 15 = 30 CCX`).

---

## 2. Circuit local complet în loc pentru `m = 2` (`h6 ↔ h9`)

### 2.1 Identitatea algebrică unificată (fără ramificare între coliziune și scindare)

Pentru o grupă `m = 2`, `D(Y) = Y² + d₁Y + d₀ = (Y + x₁)(Y + x₂)` și `N(Y) = n₁Y + n₀`, scriem `d₁ = a₁ + beta·b₁` (`b₁ = u₁ + u₂`). Indicatorul de scindare este un singur test de 3 biți: **`split = [b₁ ≠ 0]`** (`2 CCX`).

Definim un singur cuvânt auxiliar de 6 biți **`s`**:
- dacă `split = 1` (`u₁ < u₂`): `s = x₁` (rădăcina cu `hi₃` mai mic);
- dacă `split = 0` (`u₁ = u₂ = u`, inclusiv umplerea repetată `(0, 0)`): `s = beta·u = (u, 0)`.

**Teoremă verificată (`m2_circuit.py`).** Pentru **ambele** cazuri (`split ∈ {0, 1}`, coliziuni, scindări, zerouri repetate `(0,0)` și reziduuri anulate `g₁ = g₂ ⇒ n₁ = 0`), actualizarea în loc a locatorului și numărătorului este **identică, fără ramificare**:
1. **Numărător (`(n₀, n₁)`):**
   - `n₀ ← n₀ ⊕ s · n₁` (`30 CCX`)
   - `n₀ ← n₀ / q`, unde `q = d₁` dacă `split = 1` și `q = 1` dacă `split = 0` (`30 CCX` + `12 CCX` pentru `q, q⁻¹`, desfacere HMR `0 CCX`; `inv_d1` este partajat cu calculul lui `s`!)
   - `n₁ ← n₁ ⊕ split · n₀` (`12 CCX`)
2. **Locator (`(d₀, d₁) → (w₀, w₁)`):**
   - `d₁ ← d₁ ⊕ s` (`6 CX`, `0 T`) — produce exact `w₁ = x₂` la scindare și `w₁ = (u, v₁+v₂)` la coliziune!
   - `d₀ ← d₀ ⊕ (s · d₁)` (`15 CCX`) — produce `0` la scindare și `(0, v₁ v₂)` la coliziune (fiindcă `(beta·u)(a₁ + beta·u) = u² + beta(u a₁ + u²)`, anulând exact `hi₃(d₀)` și `u²` din `lo₃(d₀)`!)
   - `d₀ ← d₀ ⊕ s` (`6 CX`, `0 T`) — produce exact `w₀ = x₁` la scindare și `w₀ = (u, v₁ v₂)` la coliziune!
3. **Calculul lui `s` fără ramificare:** Rezolvând `T² + T = c = d₀ · d₁⁻²` printr-o aplicație liniară inversabilă `T₀` peste `GF(2)` (`0 T`), produsul `x = d₁ · T₀(c)` este întotdeauna una dintre cele două rădăcini `{x₁, x₂}` chiar și în coliziune (`b₁ = 0, a₁ ≠ 0`, unde `hi₃(x) = u`!). Un comparator de 5 `CCX` pe bitul cel mai semnificativ al lui `b₁` selectează `flip`, dând `s = (hi₃(x), split·lo₃(x)) ⊕ flip·d₁`. La `(0,0)`, `inv₆₄(0) = 0 ⇒ c = x = flip = s = 0`.
4. **Desfacerea lui `s` și a lui `split` din `(w₀, w₁)`:** După actualizarea locatorului, `hi₃(s) = hi₃(w₀)` și `lo₃(s) = split · lo₃(w₀)`, deci **`s` se desface prin HMR în 0 CCX**! Iar `split = [hi₃(w₀) ≠ hi₃(w₁)]` (`2 CCX`). Inversa (`m2_inverse`) execută pașii în oglindă și desface `s` prin HMR direct din `(x, d₁, split, flip)`.

### 2.2 Încorporarea controlată de prefix în registrul dens de 35 sloturi (`m2_dense35_pass`)

Când `act = (~same[i-1]) & same[i] & (~same[i+1])` este `0`, forțarea `split ← act & [b₁ ≠ 0]` și `s ← act & s_raw` (`+5 CCX/fereastră`) transformă întregul bloc `m=2` într-o identitate exactă pe sloturile `m ≠ 2`. Împachetarea `pack16` eliberează 92 ancile curate în interiorul `Q = 869 ≤ 876`, permițând varianta rapidă `compact=False` pe toate cele 34 ferestre posibile.

| Variantă `m = 2` ([m2_circuit.py](m2_circuit.py)) | Statut | `T` dus | `T` întors | Ancile / `Q` | HMR dus / întors | Acoperire verificată |
|---|---|---:|---:|---:|---:|---|
| Izolat, `compact=True` | **VERIFIED** | **174** | **168** | 34 (`Q=874`) | 62 / 62 | 2.017 perechi (6.049 cazuri) + 485.026 grupuri R6 |
| Izolat, `compact=False` | **VERIFIED** | **168** | **162** | 43 (`Q=883`) | 59 / 59 | 2.017 perechi (6.049 cazuri) |
| Registru dens 35 sloturi (`pack16` + 34 ferestre + `unpack16`) | **VERIFIED** | **7.976** | **7.772** | **`Q=869`** | 4.306 / 4.306 | Toate **116.993** rânduri R6 (`102.400 + 14.593`), zero erori |

---

## 3. Circuit local complet în loc pentru `m = 3` (`h6 ↔ h9`)

Pentru `m = 3`, `D(Y) = Y³ + d₂Y² + d₁Y + d₀` are 4 forme de partiție posibile: `(3)`, `(2,1)`, `(1,2)` și `(1,1,1)`.

### 3.1 Reducerea recursivă unificată `m = 3 → (s₀) + m = 2` ([m3_circuit.py](m3_circuit.py))

1. **Calculul normei proiectate `F(Z) = Z³ + f₂Z² + f₁Z + f₀ ∈ GF(8)[Z]` (`84 CCX`):** `f₂ = hi₃(d₂)` este gratuit. Aplicăm plierea aditivă în 3 pași cu `eta ∈ {1, 6, 3}` (unde `c₂` este liniar în `d₂` și pasul 3 necesită doar `lo₃`, `2×12 = 24 CCX`). Intermediarii celor 2 pași inițiali se desfac imediat prin HMR (**0 CCX**), lăsând doar 6 biți vii `(f₀, f₁)` cu un vârf exact de 36 ancile.
2. **Clasificarea exactă din `(f₀, f₁, f₂)` fără ramificare:**
   - `disc = F(f₂) = f₀ + f₁ f₂` (`6 CCX`): `is_111 = [disc ≠ 0]` (`2 CCX`).
   - `is_3 = (~is_111) & [f₁ == f₂²]` (`3 CCX`).
   - În cazurile `(2,1)` și `(1,2)` (`F(Z) = (Z+u_d)²(Z+u_s)`), rădăcina simplă este exact `u_s = f₂` iar cea dublă este `u_d = √f₁ = f₁⁴` (liniar, `0 T`!). Un comparator de 3 biți decide `is_21 = (~is_111) & (~is_3) & [√f₁ < f₂]`.
   - Prefixul pivot `u_piv` este `f₂` în `(3)`, `(2,1)`, `(1,2)` și cel mai mic `k ∈ {0..5}` cu `F(k) = 0` în `(1,1,1)`.
3. **Extracția pivotului `s₀ = (u_piv, (~is_3)·v_piv)` fără coloane Taylor `J₀⁽¹⁾`:** Translatăm în loc `D(Y) ↦ E(Z) = D(Z + beta·u_piv)` (`27 CCX`, `0` ancile; auto-inversă în caracteristică 2). În `(2,1)`, `(1,2)` și `(1,1,1)`, `v_piv` este **unicul** element din `GF(8)` cu `E(v_piv) = 0` (`7 × 6 = 42 CCX`, fără a mai rezolva ecuații cubice sau coloane `J₀⁽¹⁾`!), apoi refacem `D(Y)`.
4. **Exfolierea unificată a lui `s₀` pe locator și numărător:**
   - Locator: `d₂ ← d₂ ⊕ s₀` (`= e₁`), `d₁ ← d₁ ⊕ s₀·d₂` (`= e₀`), `d₀ ← d₀ ⊕ s₀·d₁ ⊕ s₀` (`= w₀` pre-rotație în **toate cele 4 forme**!).
   - Numărător: `n₁ ← n₁ ⊕ s₀·n₂`, `n₀ ← n₀ ⊕ s₀·n₁`; eliberăm imediat `s₀` prin HMR din `(d₀, is_3)` pentru a păstra vârful `≤ 36` ancile; scalăm `n₀` cu `1/Q₁` (`Q₁ = e₀ + d₀² + e₁ d₀` când `is_3 = 0`, altfel `1`); actualizăm `n₂ ← n₂ ⊕ (~is_3)n₀` și `n₁ ← n₁ ⊕ (~is_3)(d₀ ⊕ e₁)n₀`.
5. **Finalizare `m = 2` pe sloturile `(1, 2)` și rotație condiționată:** Observația cheie este că în `(3)` polinomul rămas `Z² + c₂Z + c₁` poate fi ireductibil peste `GF(8)`, deci în loc să lăsăm `m = 2` să ghicească `u`, folosim direct `u_rem = √f₁` (identic cu `u` în `(3)` și cu `u_d` în `(2,1)/(1,2)`) când `is_111 = 0`, și solver-ul de scindare `m = 2` când `is_111 = 1` (unde `(e₀, e₁)` este garantat scindat!). În final rotim `(0,1,2) → (1,2,0)` controlat de `is_21` (`36 CSWAP`), iar `(f₀, f₁, is_111, is_3, is_21)` se desfac direct din `(u₀, u₁, u₂)` în doar **10 CCX** (`f₁` prin HMR de `0 CCX`, `f₀` cu `6 CCX`, flag-urile cu `4 CCX`).

| Variantă `m = 3` ([m3_circuit.py](m3_circuit.py)) | Statut | `T` dus | `T` întors | Ancile / `Q` | HMR dus / întors | Acoperire verificată |
|---|---|---:|---:|---:|---:|---|
| Izolat, `compact=True` | **VERIFIED** | **698** | **682** | **36 (`Q=876`)** | 249 / 241 | 134 adversariale + toate **41.728** triplete + **90.542** grupuri R6 |
| Izolat, `compact=False` | **VERIFIED** | **665** | **646** | 51 (`Q=891`) | 231 / 223 | 134 adversariale (toate cele 4 forme, zerouri, anulări) |

---

## 4. Generalizarea la registrul dens complet de 35 sloturi (`m = 1…35`, `Q = 869 ≤ 876`)

### 4.1 De ce funcționează în loc fără ramificare clasică ([full_h6_h9.py](full_h6_h9.py))

Obstacolul central din R6 ([SYNTHESIS.md §6](../../pair_council_06/synthesis/SYNTHESIS.md), [OBSTRUCTION.md](../../pair_council_06/chair/OBSTRUCTION.md)) era că la frontiera de 840 biți există doar 36 fire curate. La `h = 6`, am observat că cei 35 de prefixi `p₆` de câte 6 biți sunt **sortați** (`210` biți fizici pentru numai `log₂ C(98,35) ≈ 91,3` biți de entropie).

- **Etapa 0 (`pack16_same`, `1.031 T`, vârf `Q = 869 ≤ 876`):** Împachetăm cei 4 biți superiori `X[i][8:12]` în 50 biți marker Elias–Fano (`Online16`, `861 T`), calculând simultan `same[0..33]` (`34 × 5 = 170 T`) înainte de împachetarea fiecărui slot. Eliberăm `140 − 50 = 90` fire din cei 840 biți de date, obținând **`92` ancile curate** (`876 − 784 = 92`) și `same[0..33]` deja precalculat.
- **Etapa 1 (`locator_h6_to_leaves`, `60.089 T` dus / `60.089 T` întors):**
  - Alocăm `done[0..34]` (35 biți; rămân 57 ancile curate).
  - **Pasul `x = 0` (`243 CCX`):** Marchează `done[i] = 1` pe prefixul de coeficienți nuli inițiali din **fiecare** grupă `h = 6`. Tratează uniform atât **umplerea repetată `0, …, 0`** din grupa `p₆ = 0`, cât și o **rădăcină reală `y = 0`** (`x = gamma·p₆`) din orice grupă `p₆ > 0`, fără nicio deplasare de date!
  - **Baleiajul `x = 1…62` (diviziune sintetică dreapta–stânga în loc, `963 CCX/pas`):** Deoarece `x ∈ GF(64)*` este o constantă publică fixă, `D[i] ← D[i] ⊕ lnk[i]·(x·D[i+1])` folosește o permutare `CX` pentru `* x` și numai `6 CCX` pe muchie. Folosim patru identități booleene exacte care economisesc `8.432 T` față de forma naivă:
    1. `top[i] = act[i] ⊕ lnk[i]` (`0 CCX` suplimentare);
    2. `bot[i] = (~done[i]) ⊕ lnk[i-1]` (`0 CCX`);
    3. `(~done[i]) & (~hit[i]) = 1 ⊕ done[i] ⊕ hit[i]` (disjuncție exactă, `0 CCX` la anularea non-hit);
    4. `hit_bot[i] = hit[i] ⊕ (same[i-1] & hit[i-1])` (`1 CCX`) și `hit[i] = (done[i] & [D[i]==x]) ⊕ (same[i-1] & hit[i-1])` (HMR de `5 CCX/slot` la desfacerea lui `hit`).
  - **Pasul `x = 63` este omis complet:** După `x = 62`, singurele sloturi cu `done[i] = 0` au garantat rădăcina unică `63`, deci `done[i]` se desface prin HMR din `[D[i] ≠ 63]` (`140 CCX`).
- **Etapa 2 (`mono64 + newton64`, `21.981 + 41.616 = 63.597 T` per sens):** Conversia numărătorului `N₆ ↔ frunze` pe cele 595 perechi `(i, j)` în baza Newton peste `GF(64)` (cu multiplicare de rang 15 și inversare `GF(64)` de `21 CCX` + scalare HMR `30 CCX`). Pe zerourile repetate de umplere (`D[i] = D[j] = 0`), sursa `G[i]` este identic `0`, deci `inv₆₄(0) = 0` și verificarea HMR `0 = 0 · 0` trece exact fără ramificare.
- **Etapa 3 (`unpack16_same`, `997 T`):** Reface exact cei 840 biți de ieșire și desface `same[0..33]` prin HMR.

### 4.2 Rezultate exacte pe porți (`VERIFIED`, [receipt.json](receipt.json))

| Circuit complet pe 35 sloturi | Statut | `T` dus | `T` întors | `T` total | Vârf `Q` | HMR / sens (sau total) | Lot verificat |
|---|---|---:|---:|---:|---:|---:|---|
| **`h6 ↔ frunze` ([full_h6_h9.py](full_h6_h9.py))** | **VERIFIED** | **125.714** | **125.714** | 251.428 | **869** | 57.325 / 57.325 | **116.993** (`102.400 + 14.593`), 0 erori |
| Compunere **`h6 ↔ frunze ↔ h9`** (`+ roll.py`) | **VERIFIED** | **147.936** | **147.936** | 295.872 | **876** | 79.547 / 79.547 | **116.993** exact vs `tower9.npy`, 0 erori |
| **Cap-la-cap `h6 → frunze → pack16 → fază → unpack16 → frunze → h6`** | **VERIFIED** | 125.714 | 125.714 | **272.365** | **876** | **135.077 / shot** | **102.400 + 40**, 4.095 măști, 51.168 semne `-`, **13,83 mld HMR**, 0 erori |

Defalcarea exactă pe segmente a lui `h6 ↔ frunze` (identică la dus și la întors, `0 CSWAP`, `697.546 CX`, `105.167 X`, `125.714 CCX`, `57.325 HMR`, `139.758 CZ_IF`, `8.330 Z_IF`):
- `pack16_same`: **1.031 T** (`1.032` HMR)
- `locator_h6_to_leaves` / `locator_leaves_to_h6`: **60.089 T** (`32.685` HMR)
- `mono64`: **21.981 T** (`4.131` HMR)
- `newton64`: **41.616 T** (`18.411` HMR)
- `unpack16_same`: **997 T** (`1.066` HMR)

**Observație de fuziune (`PROJECTED`):** Păstrând `M[0..49]` împachetat direct în `phase16` (fără `unpack16` înainte de fază și `pack16` după, cu desfacerea `same[0..33]` direct din `M` și `p_lo`) s-ar economisi cel mult `1.722 T`, coborând `272.365 T` la `~270.643 T` (nu scădem această economie în cifra `VERIFIED`). Ocolirea nivelului `h=9` (`roll.py`) a economisit deja efectiv **`44.444 T`** (`2 × 22.222 T`) și este verificată cap-la-cap.

---

## 5. Estimări distincte de extindere la toate ferestrele (`PROJECTED`)

| Regim / Fereastră | Statut | `T` estimat / sens | Vârf `Q` | Observații structurale |
|---|---|---:|---:|---|
| `h=6 → h=9`, doar `m=1,2` (`m2_dense35_pass`) | **VERIFIED** | 7.976 / 7.772 | 869 | Acoperă `92,5%` din grupurile R6 (`93,8%` ponderate), dar lasă `m ≥ 3` neschimbat |
| `h=6 → h=9`, doar `m=3` (33 ferestre pe 35 sloturi cu `pack16`) | **PROJECTED** | ~24.500 | ≤ 869 | Cu `m=1,2,3` acoperă `95,9%` din grupurile R6 (`97,2%` ponderate), dar **nu elimină** nevoia circuitului general `m ≤ 35` într-un circuit coerent fără ramificare clasică |
| `h=6 → frunze`, general `m = 1…35` | **VERIFIED** | 125.714 | 869 | Complet, dar consumă `251.428 T` dus–întors (față de plafonul `296.299 T` fără `roll.py`) |
| **`h=8 → frunze` peste subcorpul `GF(16)`** (`12 = 4×3`, sufix de 4 biți) | **PROJECTED** | **~28.000** | ≤ 869 | Doar 14 puncte nenule (`~9.100 T` locator) + `≤ 405` perechi `j−i ≤ 15` cu produs `GF(16)` de rang 9 și inversare `11 CCX` (`~17.000 T` numărător) + `pack16` (`~2.000 T`). Reduce `h→frunze` de **4,5×** față de `h=6`! |
| **Extinderea metodei de aici la `h=0 → h=6` (`GF(4096)/GF(64)`)** | **PROJECTED (NEFEZABILĂ DIRECT)** | **> 2.500.000** | **> 876** | **Două bariere structurale:** (1) La `h=0` nu există biți de prefix sortați (`0` fire eliberate de `pack16` față de `90` la `h=6`), deci `done[0..34]` + `hit[0..34]` = `70 > 36` ancile; (2) `GF(4096)*` are `4.095` puncte (`65×` mai multe decât `63`), iar reducerea `mod (Y⁶⁴+Y+δu)` nu scade gradul `35 < 64`. |

**Concluzie de scalare:** Mecanismul de succes de la `h=6 → frunze` (**compresia prefixului sortat `pack16` + baleiaj sintetic dreapta–stânga + Newton în subcorp**) se scalează *în jos* spectaculos (`h=8` pe `GF(16)` coboară la `~28.000 T/sens`, comparabil cu `roll.py` la `h=9`), dar **nu** se poate copia direct în sus la `h=0 → h=6` tocmai din lipsa prefixelor sortate compresibile și din mărimea corpului `GF(4096)`.

---

## 6. Unde ar ajuta (și unde NU ajută) o ieșire specifică din `H`

Am analizat cantitativ și verificat algebric (`Suite 5` în [check.py](check.py)) cinci interfețe posibile ale lui `H`:

1. **Păstrarea lui `(N, D)` în locul momentelor `(S₀…S₃₄, D)` (ajută deja `H`):** Elimină conversia triunghiulară de 147 produse din [MATH.md §1](../../pair_council_05/astra_link/MATH.md) și se cuplează nativ cu `h6 ↔ frunze`.
2. **Momente proiectate direct din `S₀…S₆₉` (`VERIFIED`, limită exactă cu martori):**
   - Proiecția `π₉(x) = x⁸ + x` anulează exact `GF(8)` și separă toate cele **512 prefixe `h=9`**. Primele 9 momente `∑ gₓ π₉(x)ʲ` (`j = 0…8`, grad maxim `64 ≤ 69`) sunt **combinații `GF(2)`-liniare exacte din `S₀…S₆₉` (`0 T`)**, dar `j = 9` cere `S₇₂` (`72 > 69`), iar recuperarea a 35 grupuri necesită `j ≤ 69` (până la `x⁵⁵²`).
   - Pentru proiecția `π₆(x) = (x⁶⁴ + x)/δ₆` (`h=0 → h=6`), **doar `j = 0` (`S₀`) și `j = 1` (`(S₆₄+S₁)/δ₆`)** sunt accesibile liniar din `S₀…S₆₉`; `j = 2` necesită `S₁₂₈` (`128 > 69`). Dovada cu martor `k = 1` (`Sᵢ = z·xⁱ`): orice funcțională `GF(2)`-liniară în `S₀…S₆₉` este `Tr(z·P(x))` cu `deg P ≤ 69`, deci nu poate egala `Tr(z·a·(x¹²⁸+x²)/δ₆²)` pe toate `4.095` valorile nenule `x`. Astfel `H` **nu** poate extrage liniar `F(Z)` direct din `S₀…S₆₉`.
3. **Pragul exact de rentabilitate pentru `N` amânat vs `N₆` local (`VERIFIED`):**
   - Conversia locală `N₆ → frunze` costă exact **`63.597 T/sens`**, în timp ce [defer.py](../../pair_council_06/chair/defer.py) (R6, pornind din `N₀` nemodificat odată ce frunzele sunt cunoscute) costă **`89.607 T` dus / `86.583 T` întors**.
   - **Consecință decizională exactă:** Dacă o schemă `h0 → h6` transformă și numărătorul `N₀ → N₆` cu **peste `26.010 T` dus (sau `22.986 T` întors)**, atunci **păstrarea lui `N₀` intact prin întregul turn și rularea `defer.py` la frunze câștigă strict!** În schimb, dacă `H` produce direct `D₆` (sau `D₈`) și lasă `N₀` intact, partea noastră de locator `D₆ → frunze` costă numai **`62.117 T/sens` la `Q = 869`**.
4. **Ieșire `H` la frontieră cu prefixe împachetate (`750` biți `pack16`) în loc de `840` biți:** Economisește direct `1.722 T` per rundă și predă imediat `90` qubiți curați tranziției următoare (esential pentru a sparge plafonul de 36 ancile din R6).
5. **Ieșire `H` care produce direct frontiera `h = 8` (`GF(16)`) sau `h = 6` (`GF(64)`) cu multiplicitate mărginită:** Dacă `H` (sau o fuziune `H + proiecție`) ar putea livra `h = 8` (`GF(16)`), coada `h8 → frunze → fază → frunze → h8` ar coborî de la `272.365 T` (`h = 6`) la **`PROJECTED ~77.000 T`** (`2 × 28.000 + 1.722 + 19.215`), lăsând **`~240.000 T`** dus–întors pentru `H + (h0 → h8)` sub plafonul de 290 B!

---

## 7. Reproducere, fișiere și amprente SHA-256

Toate fișierele sursă sunt proprii, sub licență `Apache-2.0`, rulate exclusiv pe CPU prin `guard.py`. Comanda exactă de reproducere din PowerShell 7 (`pwsh`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\neon_tower'
$env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
```

(Notă: în Windows PowerShell 5.1, `$env:CUDA_VISIBLE_DEVICES=''` șterge variabila de mediu, declanșând `assert os.environ.get("CUDA_VISIBLE_DEVICES")==""` din `guard.py`; rulați comanda în `pwsh` 7.5+ exact ca în [replay.ps1](../../pair_council_06/replay.ps1).)

- **Execuție `guard.py` înregistrată:** `peak_RSS_bytes = 197.545.984` (`< 400.000.000`), `time_s = 319.864`, cod de ieșire `0`.
- **Referințe R6 verificate prin SHA-256 înainte de utilizare:**
  - `tower6.npy`: `0437e5fdd1f9c1eccca3b4b6a056ba16f4fa252c4bb49a2e1c908210edcd01e8`
  - `tower9.npy`: `356435b0f660551a2fe52c6e37eb7098d28c1e3f4f234ed218ff23a21bee4599`
- **Fișiere livrate și amprente SHA-256:**
  - [gf_gates.py](gf_gates.py): `1FEE3E041A019A04CB8919BFD81347C2BC9E1F324400543A08927B378E26B3CC`
  - [m2_circuit.py](m2_circuit.py): `1C78506B68701AD5457A0C5C11CB47BCC38EE3D1DF7DC5448E223E6D0819128B`
  - [m3_circuit.py](m3_circuit.py): `6A5DA699010549C08D07C9736AD137B28974D182B9B9CEA683646AAB326B0705`
  - [full_h6_h9.py](full_h6_h9.py): `772FC8736DC8E0C7537D3FF57AC612A152D9D3F553948FFC8B566444C2BA4882`
  - [check.py](check.py): `F128B4D3266532AB68B7253934B2C796FE13792A4DFAE25F0ECF796E35F72156`
  - [receipt.json](receipt.json): `711DD04ADE8B02CC4C1041752431B9B8D9ECEC82FFC372E6CE95E9C9A6C8055B`
  - [handoff.json](handoff.json) și prezentul [REPORT.md](REPORT.md).

**Surse primare consultate efectiv:** [BRIEF.md](../BRIEF.md), [RESULTS.md](../../pair_council_06/RESULTS.md), [SYNTHESIS.md](../../pair_council_06/synthesis/SYNTHESIS.md), [TAIL.md](../../pair_council_06/chair/TAIL.md), [OBSTRUCTION.md](../../pair_council_06/chair/OBSTRUCTION.md), [tower.py](../../pair_council_06/chair/tower.py), [roll.py](../../pair_council_06/chair/roll.py), [labels8.py](../../pair_council_06/chair/labels8.py), [end_to_end.py](../../pair_council_06/chair/end_to_end.py), [norm.cpp](../../pair_council_06/chair/norm.cpp), [tower.json](../../pair_council_06/receipts/tower.json), [end_tower.json](../../pair_council_06/receipts/end_tower.json), [MATH.md](../../pair_council_05/astra_link/MATH.md), [bridge.py](../../pair_council_05/astra_link/bridge.py), [BitGateSim (R5)](../../pair_council_05/gemini_geometry/check.py), [pack16.py](../../pair_council_02/chair/pack16.py).
