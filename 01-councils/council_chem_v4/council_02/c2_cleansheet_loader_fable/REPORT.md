<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chem Council 2 · Seat 2 · Loader `ANGLE_k` clean-sheet (matematică + verificator)

Seat 2 (25%, Fable 5.2). Tot ce urmează se reproduce cu `python -I -B ..\guard.py check.py`
(o singură rulare; ultima a durat 107 s sub contenție de CPU, RSS de vârf 366 MB); cifrele exacte sunt în `receipt.json`.
Etichete: **CERTIFIED** = oficial 3/3 (doar #89, citat), **VERIFIED** = reprodus exact de `check.py`,
**PROJECTED** = model de cost oficial aplicat unui tabel care încă nu există.

## 0. Verdict

| Întrebare | Verdict |
|---|---|
| `< 135` CCX/loader (`< 2.025`/pass) la `J=5` pentru un tabel **incompresibil** (cel actual trece toate testele de incompresibilitate) | **NO-GO, demonstrat.** Podeaua de numărare este `137` CCX/loader chiar acordând orice portiță (involuție arbitrară, `y` ca intrare, 5 biți MSB/gauge liberi pe rând și batch) → `≥ 2.055`/pass → `≥ 200,50M`. |
| `≤ 135` CCX/loader pentru tabele **co-antrenate structurat** | **GO pe partea de circuit (VERIFIED la nivel de poartă):** 87 / 120 / 135 CCX la `J=5`; 126 / 205 / 254 / 332 CCX la `J=15` (630–1.660 CCX/pass). |
| Familii „doar clase" (rânduri identice pe clasă, fără twist) | **NO-GO riguros** sub 290 de proiectori two-body distincți (podea spectrală: 256 → `e₂ ≥ 33,8 mHa`, 128 → `≥ 294 mHa`). |
| Familia „clase × twist de semn gratuit" (A/A1) sau „bănci afine" (B), „termeni rank-one" (Q) | **NEXT-COUNCIL:** expresivitatea chimică după re-antrenare este nemăsurabilă pe CPU 1 nucleu; proiecția la rece cu ponderi înghețate este inutilizabilă (12–20 Ha). |
| Legea fan-out-ului (`J` mare) aplicată loader-ului incumbent | **NEXT-COUNCIL, test de 5 minute fără antrenare** (§6, acțiunea 1). |

## 1. Ce am citit (asimetrie respectată)

- Doar `verify.py`, `scoreinfra/{circuits,costs_prepare,dfthc_math,reference}.py` (reference.py este în lista oficială din BRIEF și e necesar pentru `e₂`),
  `submission_base_11_127_37.npz` și, strict pentru statistici de unghiuri, `chem_astra89…/release/submission.npz`. `SCHEMA.json` pentru `discovery.json`.
- Nu am citit niciun compilator anterior, `council_01/`, restul `DISCOVERY_ARCHIVE/` sau alte foldere `council_02/`. Fără GPU / WSL / kickmix / `.kmb` / upload / subdelegare.
- Abateri declarate: (a) o singură comandă `python -I -c` în afara `guard.py`, care a afișat doar versiunile numpy/scipy; (b) contextul sesiunii mele conținea un index de memorie cu titluri de o linie ale consiliilor anterioare — nu am deschis niciun fișier de memorie și nu am folosit nimic de acolo ca dovadă.

## 2. Contractul exact folosit (din `circuits.py`)

`ANGLE_k` este verificat numai pe cele două stări `(a, B_{k-1}(a))` și `(a, B_k(a))`, `a < 1.473`, 64 de shot-uri, același circuit în ambele sensuri; costul este media porților CCX/CCZ/CSWAP **executate** (o poartă condiționată contează doar când bitul de măsurare e 1). Consecințe folosite:
- uncompute prin `HMR` + `CZ` condiționat costă 0; orice lookup de **fază** de 1 bit care e formă biliniară în două one-hot-uri stocate costă 0;
- pe ramura cu toate rezultatele `HMR = 0` nu rulează nicio poartă condiționată, deci CCX-urile necondiționate trebuie să calculeze singure tabelul → măsurătorile nu coboară podeaua de numărare;
- cuvintele sunt pe 7 biți, dar tabelul cold folosește gauge-ul `cos ≥ 0` (bit6 = bit5 peste tot): 6 biți efectivi/unghi. Conjugarea liberă `CX(bit5→bit6)` reduce payload-ul la `6J` biți.

## 3. Întrebarea 1 — podea și plafon pentru un tabel incompresibil (`J=5`)

Podea (VERIFIED, aritmetică exactă; un circuit cu `T` AND-uri, `n` intrări, `m` ieșiri realizează cel mult `2^(T²+T+2nT+m(n+T+1))` funcții):

| Model | CCX/loader minim |
|---|---|
| XOR-oracle, 35 biți | 199 |
| XOR-oracle, 30 biți efectivi (gauge) | 185 |
| orice involuție pe `(a, y)`, 30 biți | 159 |
| orice involuție + 5 biți MSB liberi/rând/batch ca „sfat" al compilatorului | **137** |

Podeaua scorului pentru un tabel incompresibil, pe `J` (PROJECTED cu `λ_eff` #89; XOR-oracle / involuție / involuție+sfat), în M:
`J=4`: 237,2 / 222,5 / 208,5 · `J=5`: 227,9 / 213,0 / 200,5 · `J=8`: 217,9 / 202,2 / 191,5 · `J=10`: 215,2 / 199,1 / 188,9 · `J=15`: 212,9 / 195,9 / 186,8.
Deci la `J=5` un tabel incompresibil nu poate coborî sub 200,5M nici la podeaua absolută; sub 200M cere fie tabel compresibil, fie `J > 5`.

Plafon constructiv al acestui seat (VERIFIED la nivel de poartă pe **tabelul cold real, nemodificat**): select-swap `λ=3` cu walk pe 9 biți, două registre de 30 de biți controlate de `a₉`, `a₁₀`, descărcate prin `HMR` + `CZ` condiționat pe one-hot-uri `5+4` → **607 CCX/loader, 114 qubiți** (468,5M).

Răspuns: între `240–270` și 135 nu mai este loc pentru un tabel incompresibil — podeaua absolută e 137, iar pentru XOR-oracle 185. #89 (CERTIFIED, 254,47 CCX/loader) este la `1,37×` podeaua XOR-oracle. Tabelul #89 arată aproape nestructurat la sondele mele, deci fie loader-ul incumbent folosește un mecanism pe care nu l-am reconstruit din statistici (regula clean-sheet), fie tabelul are o structură pe care sondele nu o văd. **Nu am putut explica mecanismul.** Dacă tabelul e într-adevăr liber, incumbentul livrează ≈174 biți de tabel/CCX, față de 73 la construcția mea arbitrară.

Sonde pe #89 vs cold (VERIFIED, `table_statistics` în receipt):
- `f_k` distincte: 1.463–1.473 din 1.473 (cold: 1.415–1.473); rang GF(2) al lui `f_k` = 30 la ambele;
- clase `a mod 256` + twist afin: toate cele 1.141 rânduri two-body ne-reprezentante încalcă, la ambele;
- rang cod de bancă `93×480` (împărțire `7+4`): 93, plin, la ambele;
- abateri la #89: rang „seed" `256×180` = 180 / 164 / 164 la k = 1, 7, 14 (cold: 180 peste tot) și 1.830 coincidențe de diferențe egale la k=1 (cold 531, așteptat uniform 443);
- singura structură clară: `bit6⊕bit5` al fiecărui slot de cuvânt este **conservat pe toate cele 15 batch-uri**, ia 29 de valori, este funcție de `a>>4` și acoperă cel mult 6 blocuri de 16 adrese pe etichetă — o etichetă de 5 biți ținută gratuit în registrul de date.

În explorare (scripturi rulate prin `guard.py`, neincluse în `check.py`) am mai testat fără rezultat: diferențe XOR constante pe hash liniar de (adresă, etichetă), structură afină în interiorul unei etichete, structură pe plan de bit per loader, coordonate `(ρ, b)`, sumă/diferență aritmetică între batch-uri consecutive.

## 4. Întrebarea 2 — ce familii structurate se pot încărca ieftin (legi demonstrate + circuite)

1. **Legea fan-out-ului.** Într-un walk unar costul depinde doar de numărul de clase de adrese (`2^L − 2` CCX secvențial, `2^L − L − 1` cu one-hot-uri stocate), nu de lățimea cuvântului: CNOT-urile sunt gratuite. Deci `J` se alege cât permite plafonul de 128: `J=15`, `K=5`, 116 qubiți publici + 7 flag-uri. Costul per pass devine `5·(N_clase − 2)` în loc de `15·c`. Prețul: `Q = 370 + 7J` (475 la `J=15`).
2. **Legea registrului.** O bancă afină suplimentară (`f = V₀[l] ⊕ a_t·V₁[l]`) costă 1 CCX per bit viu (XOR controlat) = 450 CCX/pass indiferent de `J`, plus `6J` ancile; registrul se descarcă gratuit (`HMR` + `CZ` condiționat pe one-hot-urile stocate).
3. **Twist afin gratuit.** Orice funcție GF(2)-afină de biții de adresă se XOR-ează în orice bit cu 0 CCX. Pe planul MSB acesta este o simetrie exactă: `θ → θ+π` înmulțește vectorul decodat cu o matrice diagonală `±1` (VERIFIED). Pentru arborele din tabelul cold cei 75 de generatori au rang GF(2) 44, deci fiecare rând are 31 de relații de gauge exacte (2³¹ codări echivalente).
4. **Termen rank-one (nivel pătratic).** După ce walk-ul e plătit, fiecare CCX suplimentar adaugă `Z(l)·a_t·m`: o funcție booleană arbitrară de clasă (fan-in gratuit din flag-uri), ori un bit de adresă, cu un tipar arbitrar de ieșire — circa 128 + 35 biți de libertate pe CCX, față de 30–35 la un flag simplu.
5. **Mașină de stări pe `y`.** Un circuit aplicat identic în ambele sensuri poate folosi din `y` doar funcționale conservate de tranziție (la #89: cei 5 biți-etichetă). Hash-uri de clasă diferite în loadere consecutive cer două walk-uri (`f_k` trebuie să șteargă structura lui `B_{k-1}` și să scrie pe a lui `B_k`), deci partiția de clase este globală într-o familie cu un walk per loader.
6. **Reflexie aritmetică `y → c(a) − y`** (familii aditive în unghi real, fără wraparound): +30 CCX/loader pentru adunătoare la `J=5` (+90 la `J=15`); necompetitivă sub 135 și fără dovadă că ar cumpăra chimie.

Arhitecturi verificate la nivel de poartă (simulator propriu bit-sliced; toate cele 1.473 adrese × 64 shot-uri, înainte + înapoi, 0 scurgeri de fază / workspace / selecție; controale negative — un `CZ` condiționat lipsă și un `CX` lipsă — sunt respinse). Tabelele de test sunt derivate din unghiurile FeMoCo reale (reprezentant de clasă + twist pseudo-aleator).

| Arhitectură (VERIFIED) | `J` | qubiți | CCX/loader | CCX/pass | Familie de tabele | Scor PROJECTED (`λ_eff` #89) |
|---|---|---|---|---|---|---|
| #89 (CERTIFIED, pentru referință) | 5 | ≤128 | 254,47 | 3.817 | — | 267,48M |
| **A** walk unar cu fan-out lat, `L=8` | 15 | 123 | 254 | 1.270 | 256 clase × twist de semn | 200,16M |
| **A** `L=7` | 15 | 122 | 126 | 630 | 128 clase × twist | 171,62M |
| **A1** `L=8` + bancă one-body decuplată | 15 | 126 | 332 | 1.660 | idem, 76 rânduri one-body exacte | 217,54M |
| **A1** `L=7` + one-body decuplat | 15 | 126 | 205 | 1.025 | idem | 189,23M |
| **B** two-level `4+2`, 1 registru | 5 | 102 | 87 | 1.305 | 128 clase × twist | 171,99M |
| **B** two-level `4+2`, 2 registre | 5 | 128 | 120 | 1.800 | 256 clase afine (192 libere) × twist | 190,81M |
| **Q** `L=7` + 15 termeni rank-one | 5 | 95 | 135 | 2.025 | 128 clase × twist + 15 corecții biliniare | 199,36M |
| **C** select-swap arbitrar (tabel cold real) | 5 | 114 | 607 | 9.105 | orice tabel | 468,49M |

Rândurile one-body sunt toate necesare: valorile proprii `|λ_j|` ale lui `h1'` au mediana 0,133 Ha, doar 2–3 rânduri pot fi arbitrare în limita a 1–5 mHa. Decuplarea lor costă 78 CCX/loader la `J=15` (395/pass) față de 1.185/pass la `J=5`.

## 5. Întrebarea 3c — expresivitate pe unghiurile FeMoCo reale (`e₂` în formă împachetată exactă)

Evaluatorul împachetat `(2926, 2926)` cu nucleele oficiale nemodificate reproduce #89: `e₁ = 19,83205`, `e₂ = 19,92737 mHa`, `λ_eff = 46,9295153` (BRIEF: 19,8321 / 19,9274 / 46,929515).

- Tabel cold nemodificat (VERIFIED): `e₁ = 19,6466`, `e₂ = 18,9678 mHa`, `λ_eff = 46,93485`.
- **Podea spectrală riguroasă** (VERIFIED; Eckart–Young PSD pe ținta `tei + (S⊗I + I⊗S)/2`): orice tabel ale cărui rânduri two-body generează cel mult `r` proiectori liniar independenți (și orice `R·C ≤ r`) are `e₂ ≥ floor(r)`:
  `r=128`: 294,4 · `192`: 90,0 · `256`: 33,8 · `288`: 20,5 · **`290`: primul ≤ 20** · `320`: 11,7 · `407`: 3,81 · `512`: 1,14 mHa (partea negativă a țintei: 0,30 mHa).
- Proiecție la rece cu ponderi înghețate (VERIFIED, one-body exact): A1 `L=8` → `e₂ = 12.336 mHa`; A1 `L=7` → `19.633 mHa`; B cu 2 registre → `12.431 mHa`. Structura nu se poate impune post-hoc; trebuie co-antrenată.
- Podea cu ponderi optime (least-squares liber pe cuplajul `G`) pentru cadre formate din reprezentanții de clasă ai tabelului cold: 128 → 8.616 mHa, 256 → 2.469 mHa, 512 → 1.396 mHa; toate cele 1.397 rânduri ca un singur cadru → 9,70 mHa. Vectorii antrenați per `ρ` nu sunt un cadru partajat bun.
- Cadrul cold are redundanță latentă: suprapunerea cu cel mai apropiat vecin `|⟨u,u'⟩|` are mediana 0,899 (90%: 0,969); fără semne (`|u|·|u'|`) mediana 0,952.

## 6. NEXT-COUNCIL (în ordinea valorii)

1. **Test fără antrenare, la Chair / Seat 1:** costul CCX al loader-ului #89 depinde de `J·brot`? Dacă partea de walk e independentă de payload și ancilele încap în `128 − 11 − 7J`, același tabel certificat (aceleași `e₁`, `e₂`, `λ_eff`) ar da, PROJECTED: `J=6` → 252,2M · `J=7` → 236,5M · `J=8` → 230,3M · `J=10` → 216,9M · `J=15` → 200,2M. Dacă costul e proporțional cu payload-ul, legea fan-out-ului nu i se aplică și rămâne doar ruta structurată.
2. **Re-antrenare GPU pe familia A1 (`J=15`, clase × twist de semn, one-body decuplat)** cu constrângerea riguroasă „≥ 290 proiectori two-body distincți" — obligatoriu prin twist, nu prin clase. Ținte: `L=7` (205 CCX, 189,2M) și `L=8` (332 CCX, 217,5M; 200,2M dacă one-body rămâne cuplat).
3. **Etichete gratuite din gauge:** 31 de relații exacte pe rând ar permite stocarea de biți conservați în `y` fără a schimba vreun vector, dar numai dacă tipare uniforme pe slot sunt relații de gauge. În arborele actual niciunul nu este (VERIFIED: 0 la `J=5` și 0 la `J=15`), deci ar trebui reproiectată ordinea muchiilor arborelui.
4. Kickmix: circuitele mele folosesc doar `X`, `CX`, `CCX`, `HMR`, `CZ` condiționat; exportul `.kmx` și certificarea oficială rămân la seat-ul de sisteme.

## 7. Reproducere

```
$env:CUDA_VISIBLE_DEVICES='-1'; $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath '…\council_02\c2_cleansheet_loader_fable'; $env:TMP=$env:TEMP=$PWD.Path
python -I -B ..\guard.py check.py
```

`check.py` reconstruiește singur `ref_packed_cache.npz` (integralele oficiale în formă împachetată float32, ~10 s) dacă lipsește.
