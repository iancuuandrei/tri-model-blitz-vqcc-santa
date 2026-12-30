<!-- SPDX-License-Identifier: Apache-2.0 -->
# R30 `neon_bridge` · Reutilizarea extractorului `#76` S1, bariere `285 B` și două primitive verificate pe porți (`-2.100` T la `880` Q)

**Verdict (`VERIFIED` + barieră clară + 2 primitive implementabile).** Reutilizarea directă a extractorului confluent `#76` S1 (`115.184` T statice / `115.038,80` T taxate) pentru R30 **nu** atinge ținta `285 B` (`~308.939` T la `880` Q / `302.715` T la `889` Q): nici naiv (`331.654` T, incompatibil algebric), nici prin împăturirea în coloana multipunct (`329.392` T cu R30 S3 sau `325.267` T cu `#76` S3 la lățimea intrinsecă `889` Q, adică **`+22.552` până la `+26.677` T** peste plafon). În schimb, extragem și verificăm pe porți cu **toate semnele HMR** două primitive direct integrabile în R30 la $Q \le 880$:
1. **`npdiv24_880` în coloana `sparse30` (`880` Q):** `79.598` T $\to$ **`78.442` T** (**`-1.156` T verificate**, `106.348` rânduri, `1.358.063.960` perechi semn–intrare, `0` erori).
2. **`cells_fused_876` / `cells_fused_877` pe cele 8 celule Hermite din `direct17`/`last`:** `7.416` T $\to$ **`6.480` T @ `876` Q** (**`-936` T**) și **`6.472` T @ `877` Q** (**`-944` T**, `102.413` rânduri, `199.910.176` perechi semn–intrare, `0` erori).

Împreună, cele două primitive reduc avalul R30 de la 35 de cifre naturale de la `216.615` T la **`214.515` T la `880` Q** (**`-2.100` T**), lărgind bugetul rămas pentru sursă la `285 B` de la `92.324` T la **`94.424` T** (respectiv portul mixt de la `86.016` T la **`88.116` T**).

---

## 1. Schimbarea de coordonate, pivoți simpli și tripli (`VERIFIED` pe cuvinte)

Ordinea publică `#76` derivată clean-room din [chart63.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/chart63.py) este `(0, 1, 2, 10, 15, 11, 14, 12, 13, 9, 5, 3, 8, 4, 16, 7, 6)`, iar cele 17 locuri pătratice $q_a$ sunt disjuncte de cele 8 locuri R30 S3 `(4045, 3092, 4033, 3890, 2089, 3639, 2502, 3133)`.

1. **Imposibilitatea unei hărți locale spre banda naturală $q_0^{35}$ din R30:** `#76` S1 extrage capetele expansiunii confluente Thiele pentru $U_{76} = X^2 q_0 \prod_{a=1}^{16} q_a^2$ ($N_{76} \equiv U_{76} P \pmod D$), în timp ce R30 extrage fracția continuă locală în $q_0^{35}$ ($A_{30} \equiv q_0^{35} P_{\text{sq}} \pmod{D_{\text{sq}}}$). Deoarece raportul $N_{76}/A_{30}$ depinde modulo locatorul necunoscut $D$, **nici măcar primul digit** nu admite conversie locală fără reconstrucția completă a lui $(D, N)$. Martor verificat în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/neon_bridge/check.py): două suporturi de greutate 35 cu același $t_0^{(30)} = (2669, 1814)$ au $P_0^{(76)} = (3825, 426) \ne (126, 3200)$.
2. **Împăturirea în coloană printr-o recurență transformată (punte `0` T către R30 S3):** prin simpla inversare a celor 70 de fire de sindroame (`0` T; pătrarea Frobenius este nenecesară), capetele `#76` $(P_0, \dots, P_{34})$ se împăturesc în recurența multipunct $(D_{s-1}, N_{s-1}) = (P_s D_s + q_{\text{node}(s)} N_s, D_s)$ (`63.822` T în `synthesis + synthesis_return`, cu **`15.776` T mai ieftină** decât `sparse30` `79.598` T și fără adaptor $H_h$). Ieșirea $(D^*, N^*)$ de grad 35 fără factori multipli intră direct în R30 S3+Chien (`137.017` T) cu **0 porți cuantice suplimentare**, schimbând doar câștigul clasic de scanare în $z^{70}/(M(z)U_{76}(z))$.
3. **Comportamentul pe pivoți simpli și tripli (`103.740` intrări × 3 orientări `rev`/`orig`/`rev_sq`):**

| Lot (`rev`) | Rânduri | `#76` S1 OK | R30 S3 OK | Erori congruență | Salturi $q_0^{35}$ (triple) | Salturi OK în `#76` (`rev`) |
|---|---:|---:|---:|---:|---:|---:|
| `weighted_102400` | `102.400` | `102.400` | `102.400` | `0` | `0` (`0`) | — |
| `challenge_13` (incl. `652286`, `819153`, `827126`) | `13` | `13` | `13` | `0` | `2` (`2`) | `2/2` (`2/2`) |
| `historical_14` | `14` | `14` | `14` | `0` | `0` (`0`) | — |
| `directed_664` | `664` | `590` | `590` | `0` | `134` (`54`) | `130/134` (`52/54`) |
| `synthetic_648` | `648` | `576` | `576` | `0` | `578` (`144`) | `522/578` (`126/144`) |
| `zero_1` | `1` | `0` | `0` | `0` | — | — |

- **Toate** cele `13/13` cazuri challenge (inclusiv ambele salturi triple proaspete `652286`, `819153` și ultimul pivot nul `827126`) trec cu `0` erori de amplitudine pe toate rădăcinile.
- Pe salturile $q_0^{35}$, toate eșecurile (`4` în `directed_664`, `56` în `synthetic_648`, `failed_other = 0`) provin exclusiv din **ponderile impare $m \le 15$** la `FIRST_TEST = 17`. Remarcabil, toate ponderile **pare** $m \in \{2, 4, \dots, 16\}$ (`80` în `directed_664`, `72` în `synthetic_648`) trec exact (`0` erori de congruență) prin auto-completarea naturală $P_{2b-1} = P_{2b} = 0$.
- **Bariera 2-jet a lui `#76` S1:** am construit un martor RS explicit de greutate maximă $m = 35$ (`rev`) cu $Y_0 \ne 0$ și pivot interior nul la locul dublu $q_1^2$ (`s1_slot1_zero_pivot`). Chiar coborând `first_test = 1`, polinomul sintetizat încalcă congruența (`congruence_error = 1`), deoarece un salt triplu cere un 3-jet ($q_1^3$), indisponibil în blocul 2-jet $q_1^2$.

---

## 2. Ce cheltuiește exact normalizarea `#76` S1 și testele de fuziune (`VERIFIED` + `CERTIFIED`)

**CERTIFIED (exclusiv arhiva `#76`):** `Q = 889`, `326.113` T brute $\to$ `325.796` T statice, `325.266,92` T medii taxate, scor oficial `306,2317 B` (`0/307.200` erori). Din [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/RESULTS.json), [intake.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/intake.json) și sursele `source76`:

| Componentă `#76` S1 | Dus (`extract`) | Retur (`extract_return`) | Total static T | Pondere |
|---|---:|---:|---:|---:|
| Interogări (`360×166 = 59.760` aliniate) + `hoist5` + hărți (`-1` cache) | `43.273` | `43.273` | **`86.546`** | `75,1%` |
| **Normalizare + `inv2` + `tail`** (`carry_flip`, `s1_dual`, `stream220`, `seam76`, `89×narrow19`, `3×q59`) | `9.535` | `14.125` | **`23.660`** | `20,5%` |
| Scalare intrare/ieșire (`a=4..16`, `source_fusion_native` / `next_words`) | `2.404` | `2.574` | **`4.978`** | `4,3%` |
| **Total S1 static (taxat: `115.038,80` T; primă retur `+4.614,80` T)** | **`55.212`** | **`59.972`** | **`115.184`** | **`100%`** |

Cele **3 teste de fuziune / omitere / absorbție** în `#76` S1 eșuează cantitativ:
1. **Omiterea normalizării `PA = d/n`:** imposibilă fără `+192` Q, întrucât $N(d\bar n) = N(d)N(n)$ amestecă norma necunoscută $N(d)$.
2. **Absorbția normei $\nu = N(x_a)^2$ a lui `PB = 1/x^2` în etapele următoare:** chiar la cel mai favorabil nod $a = 16$ (`0` noduri S1 aval), stocarea $\bar x_{16}^2$ economisește `~455` T în S1, dar propagarea omogenă a lui $\nu$ prin `terminal` (`PA+PB`, ambele sensuri) și `synthesis[32]` (5 cuvinte, ambele sensuri) costă `>1.000` T (pierdere netă `>+540` T).
3. **Transportul alternativ $c_{a+1} = 1/v$ (R12):** reduce inversele de retur de la 33 la 17 pe cuvinte, dar cu fluxurile HMR exacte costă `1.574` vs `1.442` T/nod (`+132` T/nod).

---

## 3. Bariera NET față de `285 B` (`PROJECTED`, `build=false`, `net_saving=null`)

`#76` S1 are un prag intrinsec de lățime de **`888–889` Q** (`840` date + `24` `carry` viu + `1` flag tail + `24` scratch în `emit_prefix24`/`hoist5`/`s1_dual`). La `285 B` ($R_0 = 1,1912604648$), cei `+9` Q față de `880` Q penalizează plafonul cu **`-6.224` T** (`302.715` vs `308.939` T):

| Traseu (`PROJECTED`, `build=false`, `net_saving=null`) | Compatibil | $Q$ | Total T (taxat/static) | Plafon `285 B` | Diferență vs `285 B` |
|---|---|---:|---:|---:|---:|
| Naiv `#76 S1 + R30 (35 cifre)` | Nu | `889` | `331.654` | `302.715` (`308.939` @ `880`) | **`+28.939`** (`+22.715` @ `880`) |
| Punte `#76 S1 + terminal + synthesis + R30 S3/Chien` | Da | `889` | `329.392` (`329.568` st.) | `302.715` | **`+26.677`** |
| Punte `#76 S1 + terminal + synthesis + #76 S3/Chien` (`#76`) | Da | `889` | `325.267` (`325.796` st.) | `302.715` | **`+22.552`** |
| Margine optimistă ipotetică (`#76` amonte la `880` Q + `#76` S3 `877` Q) | Nu | `880` | `325.219` | `308.939` | **`+16.280`** |
| **Aval R30 (`35` cifre) + primitivele noastre (`-2.100` T)** | **Da (aval)** | **`880`** | **`214.515`** (fără sursă) | `308.939` | **Rămas sursă: `94.424` T** |

Chiar ignorând bariera de lățime (`-9` Q gratis) și folosind `SERVICE_BOUND.md` (`206` T/închidere sinteză), reutilizarea directă a lui `#76` S1 nu poate atinge `285 B` fără o reducere structurală a interogărilor (`86.546` T) și a lățimii.

---

## 4. Cele două primitive verificate pe porți la $Q \le 880$ cu toate HMR (`VERIFIED`)

Nucleele clean-room au fost verificate exhaustiv pe simulatorul de planuri de biți (`Sim`):
- `narrow19`: **`19` T**, `6` Q scratch, `64/64` intrări $\mathbb{F}_{64}$ (incl. `0`), toate semnele HMR interne + control negativ prinse.
- `phase_inverse_six`: **`4` T** static (`3,9375` T mediu uniform), `4` Q scratch (+ `6` Q scalare clasică, `0` T), **`4.096/4.096`** perechi `(c, m)`.
- `inv12_64` (**`64` T**, `12` Q) și `lift64` (**`63` T**, `13` Q): **`4.096/4.096`** intrări $\mathbb{F}_{4096}$ (incl. `0`).
- `npdiv24_880`: `99 + 42 + 84 + 15 + 19 + 60 + 15 + 4 =` **`338` T** (`+24` Q scratch, zero-safe `0/0 = 0`, 3 controale negative `narrow19`/`phase6`/`quarter` prinse), înlocuind `mul_digit + pt.narrow` (`372` T $\Rightarrow$ **`-34` T/împărțire**).

| Primitivă integrată (clean-room R30) | Rânduri verificate | Baseline R30 | Nou măsurat | Economie | Vârf $Q$ | Perechi semn–intrare HMR | Erori |
|---|---:|---:|---:|---:|---:|---:|---:|
| **P1:** `sparse30` complet + `npdiv24_880` (`34` ceasuri) | `106.348` | `79.598` T (`46.261` ret.) | **`78.442` T** (`45.105` ret.) | **`-1.156` T** | **`880`** | `1.358.063.960` | `0` |
| **P2a:** `direct17`/`last` 8 celule (`cells_fused_876`) | `102.413` | `7.416` T ret. (`3.048` dus) | **`6.480` T** ret. (`3.048` dus) | **`-936` T** | **`876`** | `199.910.176` | `0` |
| **P2b:** `direct17`/`last` 8 celule (`cells_fused_877`, `lift64`) | `102.413` | `7.416` T ret. (`3.048` dus) | **`6.472` T** ret. (`3.048` dus) | **`-944` T** | **`877`** | `199.910.176` | `0` |
| **Cumulat R30 @ `880` Q (P1 + P2b)** | `106.348` / `102.413` | `87.014` T | **`84.914` T** | **`-2.100` T** | **`880`** | `1.557.974.136` | **`0`** |

- **P1 (`sparse30` + `npdiv24_880`):** verificată integral pe exact cohorta de `106.348` rânduri din [sparse30.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/receipts/sparse30.json) (`102.400` $w_k^2$ + `3` fresh incl. salturile triple `652286`, `819153` + `2` martori de coliziune + `3.943` benzi dirijate cu salturi), cu amprente identice bit-cu-bit (`input_sha = 3b72f7e0...`, `output_sha = d9399cd3...`), restaurare exactă a celor 840 de fire și zero datorii HMR restante.
- **P2 (`cells_fused_876` / `877`):** în returul celulelor Hermite (`t /= b`, `y += x*t`, `y /= b`), amână datoriile `im = HMR(1/N(b))` și `old_t = N(b)*t` ale primei împărțiri și le achită cu **0 T** în interiorul apelului `npdiv24_880` al celei de-a doua împărțiri (`earlier = (t, old_t, im)`). Verificată pe `102.400` perechi reale $w_k^2$ + `13` cazuri challenge (`102.413` rânduri), cu ambele controale negative (`earlier_im`, `earlier_u`) prinse.

---

## 5. Reproducere, proveniență și livrabile

Execuție CPU-only din directorul `neon_bridge` cu prefixul de mediu prescris și `python -I -B ..\guard.py check.py` (sub `pwsh`, unde `$env:CUDA_VISIBLE_DEVICES=''` transmite șirul vid cerut de `guard.py`): RSS maxim **`173.572.096` octeți (`165,5 MB` $\ll 400$ MB)**, **deterministă bit-cu-bit pe 2 rulări** (`receipt.json` SHA-256 `c579ce4af41e4560...`, `handoff.json` SHA-256 `78e571fea2c68194...`, `check.py` SHA-256 `1da17fea3f883c93...`). Fără GPU, rețea, KMB/KMX, emitere, verificator oficial sau scriere în alte directoare.

- [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/neon_bridge/check.py) — implementare clean-room Apache-2.0 (proveniență: corpuri/tensori/coloană [R29 max_sparse](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_29/max_sparse/check.py), celule [R28 direct17](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_28/chair/direct17.py), geometrie și nuclee `npclose`/`narrow19`/`lift64`/`scalar_inverse_phase`/`sequential` din [source76](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/README.md), Balram Srinivasan et al. & Syed Asad Ali, Apache-2.0).
- [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/neon_bridge/receipt.json) — `VERIFIED` + `PROJECTED` (`build=false`, `net_saving=null`, fără timpi).
- [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/neon_bridge/handoff.json) — predare structurată (`build=false`, `net_saving=null`, fără timpi).
- [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/neon_bridge/REPORT.md) — acest raport.
