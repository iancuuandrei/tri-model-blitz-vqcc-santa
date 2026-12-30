<!-- SPDX-License-Identifier: Apache-2.0 -->
# Auditul static de lățime, cost, postpass și datorii HMR al lui `#76` S3 la intrare de 852 Q · `neon_places`

**Verdict (`CONDITIONAL_YES_WITH_5_SOURCE_RETARGETS`).** Ipoteza din R24 [neon_compat](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_24/neon_compat/receipt.json) că `#76` S3 + Chien + `converter_return` rulează la **exact `876` Q** (`852 + 24`) și **`41.921` / `44.286` / `47.038` T statice** atunci când `(D, N)` este furnizat pe **852 qubiți vii** este **adevărată algebric** (inclusiv eliminarea completă a celor 13 qubiți suplimentari și păstrarea exactă a algebrei emise), dar **FALSĂ pe codul sursă `#76` nemodificat** și **necesită o clarificare exactă privind semnele HMR și postpass-ul**:
1. **Cei 13 qubiți extra (`865 - 852 = 13`) sunt 100% eliminabili:** sunt exact `carry[12:]` (`12` Q) + `key['gauge'].flag` (`1` Q), simpli spectatori neatinși de S3 și Chien.
2. **Codul `#76` nemodificat NU obține `876` Q la intrare `E = 852`:** crapă imediat cu `AssertionError` în `leaf_schedule.py:12` (`assert b.num_allocated_qubits == 865`), iar odată eliminată aserțiunea, **depășește `876` Q până la `886` Q** (`+10` Q, `-384` T) prin 3 constante `889` codificate direct în `stack_core.py`, `inverse20.py:59` și `return_pass.py:37`.
3. **Retargetat pe 5 puncte din sursă, S3 + Chien încap strâns în exact `876` Q (`E + 24`),** cu exact aceeași algebră și aceleași 14+13 găleți statice ca `#76`, incluzând `-273` T din `jet_macros.joint` (care în `#76` proveneau din postpass-ul KMB `apply_jet.py`, nu din emisia brută Python de `42.194` T).
4. **Datorii de semn HMR:** `#76` S3 forward **NU** are zero semne nerezolvate înainte de scanare — lasă intenționat **`2.484` biți clasici de mască HMR** în așteptare peste Chien (toți diagonali în `(D, K)`, comutând exact cu Chien pur diagonal), și îi achită integral în `converter_return`, lăsând **exact `0` semne nerezolvate după retur**.

**CERTIFIED (exclusiv din arhiva `#76`, [expected.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/expected.json) și [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/RESULTS.json)).** Circuitul `#76` (`cb87bbce...`, manifest `559` intrări) are $Q=889$, `326.113` T brute $\to$ `325.796` T statice (`-317` T postpass), `325.266,923695` T medii taxate, scor oficial `306,231705418 B` (`0/307.200` erori oficiale). Pe S3+Chien: `converter = 41.921` (`41.921,0` taxate), `chien = 44.286` (`43.965,040407` taxate), `converter_return = 47.038` (`47.005,763743` taxate); subtotal **`133.245` T statice / `132.891,804150` T taxate**. Nu s-a citit/generat niciun KMB/KMX și nu s-a rulat niciun generator sau verificator.

---

## 1. Identitatea și eliminabilitatea celor 13 qubiți extra (`VERIFIED` din AST + `dqi_source.zip`)

Din auditul AST verificat prin SHA-256 pe `51` fișiere din `source76` + modulele de bază din `vendor/dqi_source.zip` (`confluent_ext.py:834-859`, `endnode.py:147-224`, `rolling_tail.py`, `fusion_hook.py:55-68`, `emit_finish_member.py:113`):
- La intrarea în `emit_key_prefix`: `S[0..69]` = `840` Q; `ext.prefix` alocă `carry` = `24` Q (`864` Q); `Tail.gauge_prefix(carry)` alocă `gauge.flag` = `1` Q (`865` Q).
- `SE.forward` consumă `(S66..S69, carry[:12])` în `(N_0[0..1], D_0[0..2])` (`5` cuvinte = `60` Q, eliberând toate flagurile de clasă), iar sinteza consumă `S[0..65]` în restul lui `(D, N)` $\Rightarrow$ `36 + 35 = 71` cuvinte = **`852` Q activi**.
- Restul de **`13` Q = `carry[12:]` (`12` Q) + `key['gauge'].flag` (`1` Q)** sunt **spectatori puri** peste tot segmentul `converter` $\to$ `chien` $\to$ `converter_return`: `fusion_hook.complete` pasează lui `finish_map` doar `(builder, D, N)`, iar `V.Adaptive.open_gauge` nu alocă niciun qubiț cuantic (`0` Q, doar măști clasice). Chiar testul izolat `emit_finish_member.py:113` creează explicit `865 - 12*(4*17+3) = 13` spectatori opaci și asertează nemodificarea lor. Cei `13` Q sunt **100% eliminabili fără nicio schimbare algebrică**.

---

## 2. Martorul simbolic de lățime (`876` Q strâns) și cele 5 dependențe reale din `#76` (`VERIFIED`)

Emulatorul simbolic determinist din [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_28/neon_places/check.py) (verificat la zero erori față de toate `14+13` gălețile din [intake.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/intake.json) și [levels.csv](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/levels.csv)) demonstrează că **exact `E + 24 = 876` Q** este atât realizabil, cât și **margine inferioară strânsă** fără schimbarea algebrei — atinsă simultan de **6 subsisteme independente**:
1. Temporarele $\mathbb{F}_{2^{24}}$ (`emit_prefix24`, `adjoint_consume`, `direct_cross`, `fused0`, `jet_macros.joint`): `+24` Q $\to$ `876` Q.
2. `scalar_div`: `fresh57` (`11 + 13 = +24`) și `mul_keep` (`inv 12 + tmp 12 = +24`) $\to$ `876` Q.
3. Cele `48` apeluri `inverse_twelve_deferred` (`24` dus + `24` retur) prin `orig` + `narrow19`: `12 + 6 + 6 = +24` $\to$ `876` Q.
4. Cele `16` apeluri `return_pass.stream` (`norm 12 + child 6 + z 6 = +24`) cu `_selected_parity_ccz` fără ancilă (`force_tight`) și `8` apeluri `npclose` (`+24`) $\to$ `876` Q.
5. `leaf_div` retur (`phase6.phase`: `s 12 + norm 6 + narrow19 6 = +24`) $\to$ `876` Q.
6. `Chien` (`trace_scan.py` + `dynamic55.py` + `zero_mask_scan.py`, **0** verificări hardcodate `889`/`865`): `acc 14 + ladder 10 = +24` $\to$ `876` Q.

**De ce codul `#76` nemodificat EȘUEAZĂ / DEPĂȘEȘTE `876` Q la `E = 852` (5 retargetări obligatorii):**

| ID | Fișier & linii | Cod real în `#76` | Efect la `E = 852` nemodificat | Corecție pentru `876` Q exact |
|---|---|---|---|---|
| **DEP1** | `source76/leaf_schedule.py:12,46,56` | `assert b.num_allocated_qubits==865` | **CRASH (`AssertionError`)** imediat la `leaf_div` | Înlocuire `865` cu lățimea de intrare `E = 852` (sau delta relativ) |
| **DEP2** | `source76/stack_core.py:18,104,140,146,150` | `WIDTH=889`; `assert 889<=WIDTH<=905`; `+18<=WIDTH`; `+13==WIDTH` | **Overflow `+10` Q $\to$ `886` Q** (`48`× `inv12_wide61` + `deferred17`, `-336` T) | `WIDTH=876`, relaxare `assert`, `+13<=WIDTH` (pt. regimul `877..880` Q) |
| **DEP3** | `source76/inverse20.py:59` | `spare=889-b.num_allocated_qubits` (ignoră `WIDTH`!) | **Overflow `+5` Q $\to$ `881` Q** chiar cu `WIDTH=876` (`72`× `deferred17`) | Înlocuire literal `889` cu `stack_core.WIDTH` (`876`) $\Rightarrow$ `narrow19` |
| **DEP4** | `source76/return_pass.py:37` | `if b.num_allocated_qubits < 889 and not force_tight:` | **Overflow `+1` Q $\to$ `877` Q** pe `1.200` apeluri `pairsign` (`tmp=alloc(1)`) | Literal `889` $\to$ `WIDTH` sau `b.force_tight=True` (0 ancile, `876` Q) |
| **DEP5** | `apply_jet.py` / `jet_macros.py` + harness (`post.py:78` ș.a.) | Postpass KMB `-273` T pe celulele `1..7`; aserțiuni `Q==889` | Emisia Python brută dă **`42.194` T** (`+273` T), nu `41.921` T | Inlining `jet_macros.joint` (`297` T, `+24` Q $\to$ `876` Q) în `final_cells_fused0` |

*(Notă: `r2_early.py:125` are `assert <=865`, benign la `852` Q; `post.py`, `resources55.py`, `audit_calls.py`, `select76.py`, `cache11.py` au aserțiuni de harness `Q==889`.)*

---

## 3. Corecția de postpass, inventarul de datorii HMR și reconcilierea taxării (`VERIFIED`)

1. **Atribuirea exactă a celor `-317` T din postpass-ul `#76` (`326.113 -> 325.796`):**
   - `converter`: `42.194 -> 41.921` (**`-273` T**, 100% din `apply_jet.py` înlocuind `7` celule Hermite `i=1..7` cu `jet_macros.joint`: `7 × (336 - 297) = 273` T; `0` T din `local_lower.py` sau `cache11.py`).
   - `chien`: `44.286 -> 44.286` (**`0` T**).
   - `converter_return`: `47.038 -> 47.038` (**`0` T**).
   - Restul de `44` T sunt strict în afara S3 (`terminal -42`, `extract -1`, `extract_return -1`; `local_lower.py` pe `terminal_return` a economisit `0` T în `#76`).
2. **Inventarul exact al semnelor HMR (`2.484` înainte de scanare $\to$ `0` după retur):**
   - La ieșirea din `converter` (intrarea în Chien), **rămân în așteptare `2.484` biți clasici de mască HMR**: `12` (`stack_core.debt[s]`) + `24` (`record['border']`) + `12` (`record['q']`) + `36` (`leaf`) + `768` (`lower` 8 niveluri) + `288` (`post_q`) + `36` (`post_r[0]`) + `168` (`post_r[1..7]`) + `756` (`up[1..7]`) + `48` (`cell0`) + `336` (`cells[1..7]`).
   - Fiecare bit reprezintă o fază diagonală $(-1)^{m\cdot f(D,K)}$ care **comută exact** cu Chien (pur diagonal în `|D, K⟩`: FFT reversibil $\to$ `_selected_parity_ccz` $\to$ invers FFT). În `converter_return`, toate cele `2.484` măști sunt achitate și eliberate (`scalar_debt == {}`, `0` măști vii la ieșire; controlul negativ din `check.py` prinde omiterea achitării `record['q']`). Astfel, blocul complet `S3_fwd + Chien + S3_ret` acționează ca un operator pur diagonal pe `|D, N⟩`, compatibil și cu datorii diagonale purtate din amonte.
3. **Reconcilierea exactă a taxării la `E = 852, W = 876`:**
   - `converter`: `41.921` statice, **`0` T condiționate** $\Rightarrow$ **`41.921,000000` T taxate exact**.
   - `converter_return`: `47.038` statice (`45.416` necondiționate + `1.622` condiționate; `49×19 = 931` T `narrow19`, `1×59 = 59` T `quotient59`). Economia analitică exactă din condiții este `8·(4/64)` [`npclose`] `+ 16·(19/64)` [`stream`] `+ (27 + 32/2^24 + 27/2^36)` [`multi_qphase`] `+ (600/2^24 + 600/2^72)` [`pairsign` strâns] `= 32,25003767` T $\Rightarrow$ medie analitică **`47.005,749962` T**, în acord la **`+0,802σ`** (`σ = 0,0172` T) cu replay-ul `#76` pe `307.200` shot-uri (`47.005,763743` T).
   - `chien`: `44.286` statice (`44.027` toate active), legea `11*(4026 - |Z|) - 259 + rank(H[:,Z])`, referință `#76` `43.965,040407` T.

---

## 4. Economie lățime vs. T (`PROJECTED`, `build = false`, `net_saving = null`)

Cu $R_0 = 1,1912604648115832$ și referința Chien `#76` (`43.965,040407` T), bugetele de zero-erori pe regimuri S3 la `E = 852`:

| Vârf global $Q$ | Regim optim S3 ($\le Q$) | S3+Chien statice (T) | S3+Chien taxate ref. (T) | $\Delta T$ vs `#76` S3 | Plafon total `285 B` (T) | Rămas amonte + adaptor la `285 B` (T) | Echiv. `1 Q` la `285 B` |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`876`** | `876` (exact `#76` + jet) | `133.245` | `132.891,79` | `0` | `311.766` | **`178.875`** | `711,8` T |
| **`877`** | `877` (`+lift64`, `<=`) | `133.197` | `132.843,79` | `-48` | `311.056` | `178.212` | `709,4` T |
| **`880`** | `877` (`+lift64` gratuit!) | `133.197` | `132.843,79` | `-48` | `308.939` | **`176.095`** | `702,1` T |
| **`882`** | `882` (`wide61`+`d17`) | `132.957` | `132.603,79` | `-288` | `307.539` | `174.935` | `697,4` T |
| **`886`** | `886` (nemod. `W=889`) | `132.861` | `132.507,79` | `-384` | `304.768` | `172.261` | `688,0` T |
| **`889`** | `886` (gratuit la `889`) | `132.861` | `132.507,79` | `-384` | `302.715` | `170.207` | `681,0` T |

**Verdict economic:** la `285 B`, **1 qubiț costă `681–712` T**. Lărgirea vârfului global de la `876` Q la `886` Q (`+10` Q, ce face codul `#76` nemodificat) pierde **`6.997,9` T** din plafonul de scor pentru a câștiga doar `384` T în S3 — **pierdere netă de `~6.614` T-echiv.** Deci: păstrați S3 strict la **`876` Q** dacă amontele stă $\le 876$ Q; activați **`lift64` (`877` Q, `-48` T gratuit)** dacă plafonul global este `880` Q (cu fixul `+13 <= WIDTH` în `stack_core.py`, întrucât `==` îl ratează la `880` Q); activați `wide61+deferred17` (`-384` T) doar dacă vârful global este deja $\ge 886$ Q. (Față de citirea R27 `combined_scan` de `188.559` T la `880` Q, `#76` S3+Chien economisește `~55.715` T *înainte* de costul adaptorului R28, dar moștenește cele `16` împărțiri neprotejate în $\mathbb{F}_{2^{24}}$.)

---

## 5. Cunoscut din sursă vs. necesită execuție ulterioară

- **Demonstrat static din sursă și algebră (`VERIFIED`):** identitatea și eliminabilitatea celor `13` spectatori; martorul simbolic exact `peak = E + 24 = 876` Q; cele `5` puncte de retargetare obligatorii și comportamentul exact al ablațiilor (`886 / 881 / 877` Q); atribuirea postpass (`-273` T `apply_jet.py` în `converter`, `0` în `chien` și `converter_return`); inventarul exact al celor `2.484` biți HMR înainte de scanare și `0` după retur; costurile statice și media analitică exactă a `converter_return` (`47.005,749962` T).
- **Necesită execuție ulterioară (în afara auditului static):** (1) simulare fizică de valori și faze a circuitului S3+Chien retargetat la `876` Q pe $\ge 100\text{k}$ intrări reale $w_k^2$ în orientarea inversă $z=1/x$ cu adaptorul R28 pe ambele familii $(H_h F, H_h P^*)$ și $(H_h F, H_h A^*)$ (gestionat de chair); (2) rata empirică a celor `16` pivoți $\mathbb{F}_{2^{24}}$ pe noua distribuție; (3) taxarea realizată a lui Chien și verificarea `highest_index < 699.050` pe digest-ul final; (4) integrarea completă amonte + adaptor + S3 + Chien + retururi la $Q\le 876$ / $Q\le 880$.

---

## 6. Reproducere și livrabile

Execuție unică CPU-only prin `..\guard.py` (`python -I -B ..\guard.py check.py`): `0` erori, deterministă bit-cu-bit pe 2 rulări, RSS maxim `37.404.672` octeți (`35,7 MB` $\ll 400$ MB).
- [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_28/neon_places/check.py) — audit static determinist, read-only, fără KMB/KMX și fără importuri cu efecte secundare.
- [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_28/neon_places/receipt.json) — recipisă completă (`VERIFIED` + `PROJECTED`, `build=false`, `net_saving=null`, fără timpi; SHA-256 `4A19E45B...`).
- [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_28/neon_places/handoff.json) — sumar structurat (`build=false`, `net_saving=null`, fără timpi; SHA-256 `06007DCD...`).
- [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_28/neon_places/REPORT.md) — acest raport.
