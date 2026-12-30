<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raport de audit lățime (`neon_width`) — Consiliul 01 · Benchmark fix `#76`

**Verdict executiv:** **NEGATIV / OBSTRUCȚIONAT PE AMBELE PISTE (`VERIFIED_NEGATIVE_BOTH_TRACKS`)**. Se recomandă păstrarea circuitului `#76` la **`Q = 889`**, fără revendicarea vreunui câștig (`net_saved_T = 0`, fără credit de build).

1. **Pista `Q = 888` (toate cele 9 etape din `source76`):**
   - `Q = 888` valorează doar **`731.3475` T-eq** la baza 889 (prag break-even **`+732.9957` T**; pentru `>= 500` T-eq net, costul suplimentar pe toate cele 9 etape trebuie să fie **`<= +231.8689` T**).
   - **5 sub-etape** ajung ieftin la `Q = 888`: **`+158.0000` mean T** (`VERIFIED` cu `phase6.phase` 12h la `F10+F8`; **`+124.0000` mean T** limită inferioară dacă `multi_qphase` 59 T intră în 21h).
   - **Flag-ul partajat (`gauge.flag` / `E`) economisește exact `0` Q** (duratele lor de viață sunt deja disjuncte la toate vârfurile 889; singura suprapunere este pe 10 linii la `endnode.py:334–345`, unde `F1` invers are vârf `866 + 21 = 887 <= 888`).
   - **Firul constant virtual economisește exact `0` Q** la un cost sub break-even (`carry = 1` pe `a = 0..3` este deja exploatat cu vârf `<= 888`; `lam = 1` în `SeqEnd.PA.forward` eșuează după `k = 0`; `A[17] = 1` / `D[35] = 1` monic nu reduce cele `865` fire persistente și eliberează o ancoră de parcare abia la **`+1,463` T** doar în `converter`).
   - **4 blocaje dure independente** blochează `Q = 888`, fiecare singur depășind pragul de break-even (`732.9957` T):
     - **`synthesis` (`33` pași, live `865 + 24 = 889`):** pe `102,400` shot-uri reale $w_k^2$, **zero** coeficienți de 12 biți ai lui $D$ sau $N$ sunt global nenuli în pașii `0..32`; scindarea `P[0]/P[1]` la 12 helperi costă **`+24,948` T**.
     - **`synthesis_return` (`33` pași, live `865 + 24 = 889`):** aceeași absență a unei ancore de 12 biți nenule + 4 gâtuiri interne separate de 24 helperi în `npclose._body`.
     - **`converter` + `converter_return` (live `865 + 24 = 889`):** singura ancoră de 12 biți nenulă (`s = D[35] = A[17]`) este amestecată in-place de `fwalk`; eliberarea ei prin normalizare monică virtuală costă **`+1,463` T**.
     - **`extract_return (a = 16..9)` (live `865 + 24 = 889`, `gauge.flag` DEJA eliberat, `E` live):** chiar cu `gauge.flag` gratuit, parcarea lui `E` pe cuvinte de 24 biți (validă algebric, `0 / 819,200` încălcări ale `E_a = 1 => W1_a = W2_a = 0`) necesită `3–4` parcări per nod pe 8 noduri = **`+1,707.5` .. `+2,275.5` T**.
   - **Cost rezidual minim cumulat pentru `Q = 888`:** **`>= +28,276.5` T** (pierdere netă `> 27,500` T-eq).

2. **Pista `Q = 900` (audit structural pe S3, S2, Chien; prag `> 10,000` T):**
   - **Nu se propune `Q = 900`.** Pe starea persistentă de `865` qubiți a `#76`, `Q = 900` oferă exact **`35` qubiți de spațiu de lucru (`< 36 = 3` cuvinte $\mathrm{GF}(2^{12})$)** — insuficient chiar și pentru un singur cuvânt persistent de 12 biți lângă orice operație copil de 24 Q (`865 + 12 + 24 = 901 > 900`).
   - Dintre cei **11 candidați structurali** auditați pe S3, S2 și Chien, **0 din 11** satisfac simultan `Q <= 900` și economii `> 10,000` T. Singurul care încape în `Q = 900` este Chien cu `W = 25` benzi `Tr(D^3)`, care economisește exact **`163` T static** (`-162.99` T dinamic la `z = 12`; limită necondiționată de arie `<= 527` T la span `128`, `<= 2,461` T chiar la limita trivială `wt >= 37`).
   - Chiar plafonul cumulat al tuturor kernelurilor wide + `hoist7` + Chien `W = 25` pe `#76` la `Q = 900` este doar **`2,347` T** (`PROJECTED`), cu **`-5,555` T** sub break-even (`7,902.38` T) și **`-7,653` T** sub pragul structural de `10,000` T.

---

## 1. Baseline exact `#76` (`CERTIFIED`) și economia scorului (`VERIFIED`)

Toate valorile baseline provin direct din arhiva certificată `#76` (`dqi_astra76_grandfusion_q889/RESULTS.json` și `evidence.zip`), verificate de `check.py` (`receipt.json`):

| Metrică | Valoare | Statut |
|---|---:|---|
| Lățime de vârf `Q` | `889` | `CERTIFIED` |
| `raw_T` | `326,113` | `CERTIFIED` |
| `static_T` | `325,796` | `CERTIFIED` |
| `mean_T` (încărcat oficial) | `325,266.923695` | `CERTIFIED` |
| `mean_score` ($S = R_0 Q^2 \bar{T}$) | `306,231,705,417.759` (`306.231705418 B`) | `CERTIFIED` |
| Constantă de scor $R_0 = S / (Q^2 \bar{T})$ | `1.1912604648115832` | `VERIFIED` |
| Preț pe 1 T la `Q = 889` ($R_0 \cdot 889^2$) | `941,478.161810` | `VERIFIED` |
| Economie echivalentă la `Q = 888` (același `mean_T`) | `731.3475` T-eq (`0.688548 B`, scor `305.543158 B`) | `VERIFIED` |
| Prag break-even cost suplimentar la `Q = 888` | `+732.9957` T | `VERIFIED` |
| Buget maxim extra T la `Q = 888` pentru `>= 500` T-eq net | `<= +231.8689` T | `VERIFIED` |
| Economie necesară la `Q = 889` pentru ținta `304.332 B` | `2,017.7902` T | `VERIFIED` |
| Economie break-even la `Q = 900` (vs. `#76`) | `7,902.3800` T (`8,099.1493` T la baza 889) | `VERIFIED` |
| Economie necesară la `Q = 900` pentru ținta `304.332 B` | `9,871.1479` T (prag `BRIEF.md`: `> 10,000` T) | `VERIFIED` |

---

## 2. Ciclul de viață exact al registrelor `source76` pe toate cele 9 etape

Inspecția completă a `evidence.zip` (`stages.json`, `full.resources.json`, `calls.json`, `inverse20.json`, `fusion_counts.json`, `scan_fusion_calls.json`, `trace_scan.json`) și a codului `source76` (`confluent_ext.py`, `endnode.py`, `npclose.py`, `polarized_gf16_kernels.py`, `terminal67.py`, `seam76.py`, `lift64.py`, `trace_scan.py`) stabilește următorul tabel exact pe toate cele **9 etape** (fiecare având vârf exact **`889`**):

| # | Etapă | Entry Q | Peak Q | Exit Q | `mean_T` (`CERTIFIED`) | `raw_static` (`CERTIFIED`) | Compoziția stării persistente | Situri exacte de vârf `889` (`VERIFIED`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | `extract` | `840` | `889` | `865` | `55,212.0000` | `55,213` | `840` S + `24` `carry` (`864`) până la `Tail.gauge_prefix` (final, `+1` -> `865`) | Doar `30 × lift64.inverse12` (`864 + 12 + 13 = 889`). `carry` eliberat pe `a=1,2`, `hoist_block5` la `a=3` (`<= 888`). |
| 2 | `terminal` | `865` | `889` | `865` | `6,323.0000` | `6,365` | `852` stare + `12` `other` + `1` `gauge.flag` (`865`) | `F8` (`endnode.py:183`, `867 + 22 = 889`) și `terminal_guard` (`zero_xor`, `867 + 22 = 889`). (`F4` e `866 + 22 = 888`.) |
| 3 | `synthesis` | `865` | `889` | `865` | `27,720.0000` | `27,720` | `852` (`N,D,heads`) + `12` `other` + `1` `gauge.flag` (`865`) | Toți cei `33` pași `Synthesis.emit_prefix` (`865 + 24 = 889`). |
| 4 | `converter` | `865` | `889` | `865` | `41,921.0000` | `42,194` | `852` (`N,D` -> `A,B`) + `12` `other` + `1` `gauge.flag` (`865`) | `~100+` situri `fwalk` (`865 + 24 = 889`: `emit_prefix`, `inverse_deferred`, `norm_paid`, etc.). |
| 5 | `chien` | `865` | `889` | `865` | `43,965.0404` | `44,286` | `852` (`36 D + 35 N`) + `12` `other` + `1` `gauge.flag` (`865`) | `10` helperi evaluare + `W = 14` benzi `Tr(D^3)` = `24` (`865 + 24 = 889`, `259` închideri). |
| 6 | `converter_return` | `865` | `889` | `865` | `47,005.7637` | `47,038` | `852` + `12` `other` + `1` `gauge.flag` (`865`) | `~100+` situri `fwalk` invers / `stream` / `reverse_pair` (`865 + 24 = 889`). |
| 7 | `synthesis_return` | `865` | `889` | `865` | `36,099.9301` | `36,102` | `852` + `12` `other` + `1` `gauge.flag` (`865`) | Toți cei `33` pași `npclose._body` (`4` gâtuiri interne de `24` helperi -> `865 + 24 = 889`). |
| 8 | `terminal_return` | `865` | `889` | `865` | `7,193.3876` | `7,222` | `852` + `12` `other` + `1` `gauge.flag` (`865`) | `dependent_opt_w3` (`868+21`), `head_ripple` `7×zero20` (`869+20`) + `sl=15` `zero24` (`868+21`), `F10+F8` (`867+22`), `endnode:333` `zero24` (`868+21`). (`F4` e `888`, `F1` e `887`.) |
| 9 | `extract_return` | `865` | `889` | `840` | `59,826.8019` | `59,973` | `a=16..9`: `840 + 24 carry + 1 E` (`865`, `gauge.flag` eliberat!). `a=8..1`: `864`. | `a=16..9`: `close_second`, `emit_prefix`, `s1_dual.finish` (`865 + 24 = 889`). `a=8..1`: `16 × lift64` (`864 + 25 = 889`). |

### 2.1. De ce flag-ul partajat (`gauge.flag` / `E`) economisește `0` Q (`VERIFIED`)

- `gauge.flag` este alocat la finalul `extract` de `Tail.gauge_prefix(b, carry)` (`flag = [carry[:12] == 0]`, `cswap(flag, carry[:12], carry[12:])`) și rămâne complet neatins pe parcursul celor 7 etape intermediare (`terminal` .. `terminal_return`), fiind eliberat în `Tail.gauge_return` (`confluent_ext.py:884`).
- `E` (`f_{2a-1}`) este alocat abia la `endnode.py:334` (`ep = one(b); b.ccx(hh, z, ep)`), la finalul `terminal_return`, imediat înainte de `F1` invers și `Tail.gauge_return`, apoi rămâne live în `extract_return` pe `a = 16..9` (`865` Q) și este eliberat la `a = 9`.
- **Singura suprapunere a celor două flag-uri** este pe liniile `endnode.py:334–345` (`866` Q persistente), unde rulează doar `F1` invers (`divide_opt_retained`, maxim `21` helperi -> vârf `866 + 21 = 887 <= 888`). **Partajarea lui `gauge.flag` cu `E` nu reduce niciun vârf de `889` (`0` Q economisiți).**

### 2.2. De ce firul constant virtual economisește `0` Q la cost viabil (`VERIFIED`)

- Pe etapele 2–9 nu există niciun fir constant între cei `865` qubiți persistenți: `carry = 1` pe `a = 0..3` este deja exploatat (`carry` este eliberat la `a = 1, 2` și reciclat ca `V1, V2` în `hoist_block5` la `a = 3`, toate cu vârf `<= 888`). Din `a = 3` până la `a = 16`, `carry` conține produsul alternant neconstant $c_a$ al pivoților.
- Virtualizarea lui `lam = 1` la intrarea în `SeqEnd.PA.forward` eșuează imediat după pasul `k = 0`: `d_1` devine neconstant și necesită `12` qubiți fizici (`+12` Q -> `876` live dacă nu reciclează chiar `carry[:12]`).
- Normalizarea monică virtuală (`D[35] = 1` la ieșirea din `synthesis`, respectiv `A[17] = 1` în `converter`) păstrează factorul de scalare `sig` (`12` Q) în viață (deci tot `865` Q live) și servește doar la eliberarea lui `sig` ca ancoră de parcare pentru `gauge.flag`, la costul de **`2 × 17 × 42 + 35 = +1,463` T** doar pentru `converter` (sau `~6,000` T pentru tot `(D, N)`), depășind deja pragul de break-even `732.9957` T.

---

## 3. Audit complet `Q = 888`: cele 5 etape ieftine vs. cele 4 blocaje dure

### 3.1. Cele 5 sub-etape ieftine care ating `Q = 888` (`VERIFIED`)

| Sub-etapă | Bază live | Situri la `889` în `#76` | Substituție exactă pentru `Q = 888` | Cost suplimentar (`mean T`) |
|---|---:|---|---|---:|
| `extract` | `864` | `30 × lift64.inverse12` (`63` T, `13h` -> `889`) | `nested_norm_inverse` (`64` T, `12h` -> `888`) | `+30.0000` |
| `extract_return (a = 8..1)` | `864` | `16 × lift64` (`14` `stack_core` + `2` `s1_dual` `a = 8, 7`) | `nested_norm_inverse` (`64` T, `12h` -> `888`) | `+16.0000` |
| `terminal` | `865` | `F8` (`867 + 22 = 889`) + `terminal_guard` (`867 + 22 = 889`) | `deferred17 -> deferred19` (`+2.0` T, `21h -> 888`) + `zero_xor -> ripple22.zero24` (`+0.5` T, `21h -> 888`) | `+2.5000` |
| `chien` | `865` | `W = 14` (`865 + 10 + 14 = 889`, `259` închideri) | `W = 13` (`865 + 10 + 13 = 888`, `244` închideri; verificat `trace_plan` + 512 probe `z=12`: `+15.002` T) | `+15.0000` |
| `terminal_return` | `865` | `dependent_opt_w3` (`868+21`), `head_ripple` `7×zero20` (`869+20`) + `sl=15` `zero24` (`868+21`), `endnode:333` `zero24` (`868+21`), `F10+F8` `invert_and_hold` (`867+22`, `291.9375` mean T) | Fără `w3` (`+2.9375`), `7×zero19` (`+3.5`), `2×zero20` (`+1.0`), `F10+F8`: `compact_inverse_twelve_61(deferred19)` (`59` T, `21h -> 888`) + `2 × (84 + 76)` `phase6.phase` (`12h`, `+87.0625` T; limită inferioară `+53.0625` T cu `59`-T `multi_qphase`) | `+94.5000` *(LB `+60.5000`)* |
| **Subtotal 5 sub-etape ieftine** | — | — | — | **`+158.0000`** *(LB `+124.0000`)* |

*(Notă: în `terminal_return`, `F4` la `endnode.py:302` are `live = 866` după eliberarea `Cm` la linia 295 -> `866 + 22 = 888` deja; `F1` la `endnode.py:340` are `live = 866` -> `866 + 21 = 887` deja. În `calls.json` s-au verificat exact `zero20 = 175 = 7 × 25` T și `zero24 = 48 = 2 × 24` T.)*

### 3.2. Teorema de obstrucție Pigeonhole și Teorema de Capacitate pentru `gauge.flag` (`VERIFIED`)

1. **Obstrucția Pigeonhole (`Tail.gauge_prefix`):**
   `carry` este un element nenul din $\mathrm{GF}(2^{24}) \setminus \{0\}$, având exact
   $$|\mathrm{carry}| = 2^{24} - 1 = 16,777,215 = 4095 \times 4097$$
   stări accesibile. Împărțirea sa în `lam = carry[:12]` (garantat nenul, $4095$ stări) și `other = carry[12:]` ($4096$ stări) are capacitatea totală
   $$|\mathrm{lam}| \times |\mathrm{other}| = 4095 \times 4096 = 16,773,120$$
   rezultând un **exces strict de `+4,095` stări**. Nicio bijecție locală reversibilă pe 24 de biți nu poate elimina `gauge.flag`.
   - **Contraexemplu empiric (`102,400` shot-uri reale $w_k^2$, `seed 0x76D310`):** `carry != 0` pe toate `102,400 / 102,400` shot-uri; `gauge.flag == 1` apare de **`18` ori**; `other == 0` cu `gauge.flag == 0` apare de **`25` ori** — în total **`43` coliziuni ambigue** în care `other == 0` nu distinge `flag = 0` de `flag = 1`.
   - Recalcularea lui `gauge.flag` după HMR necesită recalcularea produsului pivot $c_{16}$ (`~252` înmulțiri în $\mathrm{GF}(2^{24}) \approx 25,000$ T).

2. **Teorema de Capacitate pentru Parcare (`gauge.flag` în `(other, X)`):**
   Pentru a injecta reversibil cele $4095 \times 4097$ stări ale lui `carry` și o stare $x \in \mathcal{S}_X \subseteq \{0,1\}^m$ (cu fracție de stări interzise $\delta(X) = 1 - |\mathcal{S}_X|/2^m$) în `lam` ($4095$ stări) plus $12 + m$ biți (`other, X`), este necesar:
   $$4097 \cdot (1 - \delta(X)) \le 4096 \iff \delta(X) \ge \frac{1}{4097} \approx 2.440810 \times 10^{-4}.$$
   - Un singur cap nenul de 24 biți (`heads[0]`): $\delta = 2^{-24} \approx 5.9605 \times 10^{-8}$ (insuficient de `4,095×`).
   - **Toate cele 17 capete nenule de 24 biți combinate:** $\delta = 1 - (1 - 2^{-24})^{17} \approx 1.0133 \times 10^{-6}$ (**deficit de `240.88×`** față de $1/4097$!).
   - **Concluzie algebrică exactă:** Singurul tip de registru care satisface $\delta(X) \ge 1/4097$ este un **cuvânt de 12 biți garantat nenul** ($\delta = 1/4096 = 2.441406 \times 10^{-4} > 1/4097$). *(De altfel, chiar jumătățile de 12 biți ale `heads[0]` se anulează pe shot-urile reale: `head0_lo_zero = 19`, `head0_hi_zero = 25`, `head0_both_zero = 0` din `102,400`.)*

### 3.3. Cele 4 blocaje dure la `Q = 888` (`VERIFIED`)

1. **Blocajul 1 — `synthesis` (`33` pași, live `865 + 24 = 889`):**
   - Pe `102,400` shot-uri reale $w_k^2$ (`check.py`, `exp2`), am verificat numărul de anulări ale **tuturor** coeficienților lui $D$ și $N$ la fiecare pas `0..33` al sintezei, plus cele 4 intrări terminale `S66..S69`:
     - Intrări terminale (`A[0], A[2], B[0], B[2]`): se anulează de `[34, 26, 24, 26]` ori.
     - Coeficientul conducător `D[-1]` în pașii `0..32`: se anulează de la `42,133` ori (pasul 0) până la `17` ori (pasul 18) și `24` ori (pasul 32); devine nenul abia la **pasul 33** (`D[35]`, `0` anulări).
     - **Toți coeficienții lui $D$ și $N$:** `nonzero_D_slots_by_step = {33: [35]}`, `nonzero_N_slots_by_step = {}` (minimul anulărilor pe întregul vector $D$ în pașii `0..32` este `>= 14`; pe $N$ este `>= 14`).
   - **Nu există nicio ancoră de 12 biți nenulă în niciun pas `0..32` al sintezei.** Scindarea `P[0]` și `P[1]` pentru a executa `synthesis` în `12` helperi (`865 + 12 = 877`) necesită `42 × sum(2..34) = 42 × 594` = **`+24,948` T** (`34×` peste break-even).

2. **Blocajul 2 — `synthesis_return` (`33` pași, live `865 + 24 = 889`):**
   - Aceeași absență completă a unei ancore de 12 biți nenule pe pașii `0..32`.
   - Adițional, `npclose._body` (`source76/stack/code/npclose.py`) conține **4 gâtuiri interne separate** la `24` helperi: `temporary(24)`, `norm(12) + temp(12)`, `norm(12) + child(6) + narrow19(6)` și `norm(12) + child(6) + temp6(6)`.

3. **Blocajul 3 — `converter` și `converter_return` (live `865 + 24 = 889` la ~100+ situri):**
   - Singurul cuvânt de 12 biți garantat nenul la intrare este `s = D[35] = A[17]`, dar `fwalk` îl amestecă imediat in-place prin `transform(b, A, ca)` — nu poate servi ca ancoră statică de parcare.
   - Eliberarea lui `s` prin normalizare monică virtuală (`A[17] = 1`, scalarea celorlalte `17` cuvinte dus-întors) costă **`2 × 17 × 42 + 35 = +1,463` T** (de `2×` peste break-even singură, și fără a rezolva `synthesis` sau `extract_return`).

4. **Blocajul 4 — `extract_return (a = 16..9)` (live `865 + 24 = 889`, `gauge.flag` DEJA eliberat!):**
   - Aceasta este o **obstrucție complet independentă de `gauge.flag`**: la intrarea în `extract_return`, `Tail.gauge_return` a eliberat deja `gauge.flag`, dar **`E` (`f_{2a-1}`) este live**, menținând `840 + 24 carry + 1 E = 865` Q pe nodurile `a = 16..9`.
   - **Invariant `VERIFIED` pe `819,200` verificări de nod (`102,400` shot-uri × `8` noduri `a = 9..16`):**
     - `E_a == 1` apare de **`52,270` ori**, cu **`0` încălcări** pentru `W1_a != 0` și **`0` încălcări** pentru `W2_a != 0`!
     - Reciproca este falsă: `E_a == 0` cu `W1_a == 0` apare de `34,352` ori, iar `E_a == 0` cu `W2_a == 0` apare de `76,483` ori (deci `E_a` nu poate fi reconstruit gratuit doar din `[W1_a == 0]`).
   - **Parcarea lui `E` pe `(P0, X)` cu `X` de 24 biți** este algebric validă: `P0 != 0` ($2^{24}-1$ stări) și $(X, E)$ cu `E = 1 => X = 0` are $2^{24} + 1$ stări, iar $(2^{24}-1)(2^{24}+1) = 2^{48} - 1 < 2^{48}$. Un ciclu parcare + deparcare pe 24 biți costă `24 (cswap) + 23 (zero24) + 24 (cswap) = 71` T.
   - **Cost exact în `extract_return (a = 16..9)`:** în fiecare nod `a = 16..9` (`confluent_ext.py:768–805`), secvența `close_second(W2)` -> `emit_prefix(W1, carry)` -> `emit_prefix(W1, W2)` -> `s1_dual.finish` modifică succesiv `W2`, `carry` și `W1`, impunând **`4` cicluri parcare/deparcare per nod** (minim `3` chiar dacă `norm_paid` ar fi comasat):
     - La `3` parcări/nod + `+3.5` T (`7 × 0.5` pentru testul de zero pe 13 biți din `handoff`): `8 × 3 × 71 + 3.5` = **`+1,707.5` T**.
     - La `4` parcări/nod exacte: `8 × 4 × 71 + 3.5` = **`+2,275.5` T**.
   - **Concluzie:** Chiar în scenariul ipotetic în care `gauge.flag` ar dispărea cu cost `0` T, **`extract_return (a = 16..9)` singur depășește de `2.33×–3.10×` întregul buget break-even al lui `Q = 888` (`732.9957` T)**.

---

## 4. Audit separat `Q = 900` pe S3, S2 și Chien (`> 10,000` T necesari)

**Verdict: NEGATIV — NU SE PROPUNE `Q = 900`.**

### 4.1. Zidul structural al celor `35` qubiți (`900 - 865 = 35 < 36`)

Pe baza persistentă de `865` qubiți a `#76` (dovedită ireductibilă sub pragul de cost în Secțiunea 3), `Q = 900` pune la dispoziție exact **`900 - 865 = 35` qubiți de spațiu de lucru**. Deoarece $35 < 36 = 3 \times 12$, **`Q = 900` nu poate reține nici măcar un singur cuvânt persistent de 12 biți simultan cu orice operație copil în $\mathrm{GF}(2^{24})$ (`865 + 12 + 24 = 901 > 900`)**. Acest prag de 1 qubit blochează simultan checkpoint-urile de 1 cuvânt (`npclose`/`stream`/`gf24` wide) și deflația de grad 3 ($\mathrm{GF}(2^{36})$).

### 4.2. Matricea completă a celor `11` candidați structurali auditați

| # | Candidat structural | Etape | `min_Q` pe `#76` | Exces peste `900` | Economie potențială (`T`) | Trece `Q <= 900`? | Trece `> 10,000 T`? | Statut / Referință |
|---|---|---|---:|---:|---:|:---:|:---:|---|
| 1 | Checkpoint persistent de 1 cuvânt lângă copil 24 Q (`npclose`/`stream`/`gf24` wide) | S1/S2/S3 | `901` | `+1` | `~3,700` (`PROJECTED`) | NU | NU | `VERIFIED` (`865+12+24`) |
| 2 | Deflație S3 de grad 3 (locuri $\mathrm{GF}(2^{36})$) | S3 | `901` | `+1` | `-5,000` (pierdere!) | NU | NU | `VERIFIED` (vezi §4.3) |
| 3 | Deflație S3 de grad 4 (locuri $\mathrm{GF}(2^{48})$) | S3 | `913` | `+13` | `null` | NU | NU | `VERIFIED` (`865+48`) |
| 4 | Actualizări virtuale/amânate ale lui `E` în `fwalk` (`virtual63.py`) | S3 | `913` | `+13` | `~6,000` (`PROJECTED`) | NU | NU | `VERIFIED` (`865+48`) |
| 5 | Sinteză S2 împerecheată pe 2 pași (`F-DQI-07`) | S2 | `913` | `+13` | `<= -1,000` (`PROJECTED`) | NU | NU | `VERIFIED` (Winograd `r+2` strâns) |
| 6 | Tăietură părinte-copil S3 Astra (`17 -> 15`) | S3 | `925` (`973` indep.) | `+25` | `5,907` (`PROJECTED`) | NU | NU | `council/astra/ROUND1.md` |
| 7 | Bancă `28+7` `J` fresh `4×24` / `12` momente | S3 | `961` (`1,009`) | `+61` | `349` (`PROJECTED`) | NU | NU | `audit/budget.json` (2-word streamed deja în `889`) |
| 8 | **Chien `W = 25` benzi `Tr(D^3)` (`trace_plan`)** | **Chien** | **`900`** | **`0`** | **`163` static** (`162.99` din.) | **DA** | **NU** | **`VERIFIED` (vezi §4.4)** |
| 9 | Scanare directă în cadru deflatat / $W_{\text{inv}}$ S3–Chien | S3+Chien | `985..1,297` | `+85..+397` | `-148,928..-5.6M` | NU | NU | `council/chair/S3.md` |
| 10 | Turn / pliere `h = 9` în locul S3+Chien (`pair_council_07`) | S3+Chien | `>= 4,620` | `+3,720` | `null` (`neon_tower`: `269,718` T > `2×` `#76`) | NU | NU | `pair_council_07/SYNTHESIS.md` |
| 11 | Contracție Frobenius directă (ocolire S3+Chien) | S3+Chien | `9,504` | `+8,604` | `null` | NU | NU | `05_BIBLIORAFT` |

### 4.3. Refutare aritmetică a deflației S3 de grad 3 ($\mathrm{GF}(2^{36})$) (`VERIFIED`)

Chiar ignorând faptul că un copil $\mathrm{GF}(2^{36})$ cere `865 + 36 = 901 > 900` qubiți, raportat la scăderea de grad `3` (echivalentă cu `1.5` pași de grad 2 din `#76`):
- Înmulțire în $\mathrm{GF}(2^{36})$ (Toom-3 / 5 puncte peste $\mathrm{GF}(2^{12})$): **`5 × 42 = 210` T**, versus `1.5 × 99 = 148.5` T în grad 2 (**`+41.4%` mai scump**).
- Normă $N_{36/12}(a_0 + a_1 t + a_2 t^2)$ (grad 3 în $(a_0, a_1, a_2)$): **`>= 126` T**, versus `1.5 × 42 = 63` T în grad 2 (**`2×` mai scump**).
- Scalare după $1/N$: `3 × 42 = 126` T, identic cu `1.5 × 84 = 126` T.

### 4.4. Audit exact Chien `W = 12..26` și limită necondiționată la `W = 25` (`VERIFIED`)

Execuția exactă a `source76/trace_plan.py` (`plan(SCAN, lanes=W)`) + simulare pe `512` eșantioane de seturi inactive $|Z| \in \{12, 22\}$ (`check.py`, `exp4`):

| Benzi `W` | `Q` la live `865` | Închideri `Tr(D^3)` | `static_T` nescurtat | Delta vs. `W = 14` | `mean_T` dinamic (`z = 12`) | `mean_T` dinamic (`z = 22`) |
|---:|---:|---:|---:|---:|---:|---:|
| `12` | `887` | `229` | `44,057` | `+30` | `43,936.996` | `43,836.979` |
| `13` | `888` | `244` | `44,042` | `+15` | `43,921.994` (`+15.002`) | `43,821.982` (`+15.002`) |
| `14` (`#76`) | `889` | `259` | `44,027` | `0` | `43,906.992` | `43,806.980` |
| `15` | `890` | `274` | `44,012` | `-15` | `43,891.988` | `43,791.980` |
| **`25`** | **`900`** | **`422`** | **`43,864`** | **`-163`** | **`43,744.000` (`-162.992`)** | **`43,644.000` (`-162.980`)** |
| `26` | `901` | `433` | `43,853` | `-174` | `43,733.000` | `43,633.000` |

- **Limită necondiționată de arie peste toate cele `4,026!` permutări la `W = 25`:**
  Fiecare închidere pe intervalul `[lo, hi]` ocupă o bandă pe întreaga sa întindere (`span = hi - lo + 1`), iar aria totală bandă × punct este `<= 25 × 4,026 = 100,650`.
  - La întinderea minimă observată (`span = 128`, greutate minimă observată `wt = 112` pe $V_7$): cel mult $\lfloor 100,650 / 128 \rfloor = 786$ închideri -> economie `<= 786 - 259 = 527` T față de `#76`.
  - Chiar folosind limita algebrică complet trivială de interpolare Lagrange (`wt >= 37`, deoarece pentru $|S| \le 36$ există $D$ de grad $\le 35$ nenul într-un singur punct din $S$): cel mult $\lfloor 100,650 / 37 \rfloor = 2,720$ închideri -> economie `<= 2,461` T `<< 10,000` T.

### 4.5. Plafonul kernelurilor wide + `hoist7` pe `#76` la `Q = 900` (`PROJECTED`, doar ca dovadă de plafon)

Fără a propune repetarea kernelurilor wide naive, verificăm că nici măcar cumulul maxim posibil pe `#76` la `Q = 900` (`35` helperi pe etapele cu `865`, `36` helperi pe `extract` / `extract_return[a=8..1]` cu `864`) nu se apropie de break-even:
- `extract`: `hoist7` vs `hoist5` (`1,076` T) + `30 × inv12` `63 -> 57` (`180` T)
- `synthesis_return`: `33 × inv6` `19 -> 17` (`66` T; `npclose` wide cere `901`!)
- `converter` + `converter_return`: `~40 × inv12` `64 -> 57` (`280` T) + `24 × inv6` `19 -> 17` (`48` T; `stream`/`reverse_pair` wide cer `901`!)
- `chien`: `W = 25` (`163` T, `VERIFIED`)
- `terminal_return`: `7 × zero20 -> zero24` (`7` T)
- `extract_return`: `a = 16..9` `23 × inv12` (`161` T) + `a = 8..1` `16 × inv12` (`96` T) + `6 × stream_wide` (`270` T, încape la `864 + 36 = 900`)
- **Total plafon cumulat la `Q = 900`:** **`2,347` T** (`-5,555.38` T sub break-even `7,902.38` T; `-7,653.0` T sub pragul `10,000` T).

---

## 5. Reproducere și recepție (`guard.py`)

Toate calculele, verificările pe `evidence.zip`, simularea celor `102,400` shot-uri reale $w_k^2$ (`seed 0x76D310`), și planificarea `trace_plan` au fost rulate sub `..\guard.py` cu un singur proces și memorie strict sub `400,000,000` octeți:

- **RSS de vârf verificat:** `57,368,576` octeți (`54.71` MiB `<< 400` MB)
- **Timp execuție:** `39.758` s (`37.048` s intern, cod ieșire `0`)
- **Fișiere livrate în `neon_width/`:**
  - [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_width/check.py)
  - [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_width/receipt.json)
  - [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_width/handoff.json)
  - [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_width/REPORT.md)

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\s3_chien_s2_council_01\neon_width'; $env:TEMP=$env:TMP=$PWD.Path; $psi = New-Object System.Diagnostics.ProcessStartInfo 'python', '-I -B ..\guard.py check.py'; $psi.UseShellExecute = $false; $psi.WorkingDirectory = $PWD.Path; $psi.EnvironmentVariables['CUDA_VISIBLE_DEVICES'] = ''; $p = [System.Diagnostics.Process]::Start($psi); $p.WaitForExit(); exit $p.ExitCode
```
*(Notă tehnică Windows PowerShell 5.1: atribuirea `$env:CUDA_VISIBLE_DEVICES=''` șterge variabila din blocul de mediu al .NET 4.x, iar `ProcessStartInfo` pasează valoarea vidă `""` cerută de `guard.py:7` într-un singur proces, fără procese suplimentare.)*
