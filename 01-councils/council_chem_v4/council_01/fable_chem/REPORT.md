<!-- SPDX-License-Identifier: Apache-2.0 -->
# Pista D · `fable_chem` — fizică și grade de libertate de reprezentare

Chemistry Council 1 · `dfthcsos` / FeMoCo76o113e · CPU, 1 fir, fără GPU / WSL / KMB / `guarded.npz`.

## Verdict

| Întrebare | Verdict | Pe scurt |
|---|---|---|
| (i) suport rar / localizat al `u_b^(rho)`, `word = 0` pe 40–70 % din muchii | **NO-GO** | Rândurile antrenate sunt „stele cu cozi": cozile minuscule poartă liniar densitățile de pereche. 44 % cuvinte zero ⇒ 288 mHa fără reoptimizare. După reoptimizare: 68,0 mHa (top-32) și 59,1 mHa (regiuni, 25 % zerouri), față de 14,1 mHa pentru controlul dens la efort comparabil. |
| (ii) dicționar partajat `D << R·B` | **NO-GO** | Algebric este un caz particular al modelului cu nucleu pe clici; la rânduri fixe o clică alias valorează de 4,3 ori mai puțin decât copii în plus, iar loaderele 3+8 / 4+7 nu câștigă nimic din rânduri repetate. |
| (iii) audit complet al butoanelor legale | **NO-GO** pe toate butoanele de reprezentare | λ_eff, `brot`, `J`, `B` sunt închise sau deja la optim. Rămân doar costul loaderului (55 % din T) și numărul de rânduri. Colțul nou `B ≤ 16` este foarte ieftin în modelul de cost (≈ 191 M PROJECTED la loaderul actual, dacă chimia ar trece), dar pe aceleași 1.397 de rânduri dă 285 mHa după reoptimizare. |

**Sub 243 M** se poate ajunge doar prin loader (≤ 3.192 CCX/pass pe 11/127/37) sau prin mai puține rânduri (Pistele A/B/C/E). **Sub 200 M** cere ≤ 2.041 CCX/pass pe aceeași formă (−47,6 %); niciun grad de libertate de reprezentare măsurat aici nu acoperă această diferență.

## 0. Ce s-a rulat și cât de solid este

Toate cifrele vin din trei rulări `guard.py`, fiecare cu 0 etape eșuate: `check.py` (408 s, vârf RSS 469,6 MB), `check.py smallb2 conv receipt` (543 s, 471,2 MB) și `check.py smallb2 receipt` (181 s, 452,7 MB). Detalii în `receipt.json` și `results/*.json`.

A treia rulare corectează etapa `smallb2`: prima variantă pornea refitul ponderilor din zero și nu convergea (controlul 11/127/37 ieșea 689 mHa în loc de 14,7). Cifrele din §3 sunt din varianta corectată, al cărei control reproduce 14,735 mHa.

Etichete: **CERTIFIED** = numai #86 (274.279.553,92, 3/3 săruri). **VERIFIED** = calcul exact, reproductibil prin `guard.py`, pe `dfthc_math.py` / `costs_prepare.py` nemodificate. **PROJECTED** = scor condiționat de un model de loader sau de o extrapolare.

Evaluatorul meu, verificat față de ieșirile arhivate ale verificatorului oficial (VERIFIED):

| Tabel | e₁ mHa | e₂ mHa | λ_eff | Abatere față de chitanța oficială |
|---|---:|---:|---:|---|
| #86 release (CERTIFIED) | 19,723909 | 19,945673 | 46,929074 | e₂ 1,4·10⁻¹⁷ Ha, Λ, E_gap, λ_eff identice; scor recalculat 274.279.553,9219718 |
| #83 (instantaneu 21:36) | 19,574553 | 19,755478 | 46,924985 | e₂ 3,8·10⁻¹⁷ Ha |
| #78 bază 11/127/37 | 19,646619 | 18,967807 | 46,934851 | e₂ 1,7·10⁻¹⁷ Ha |

Fișierul #83 a fost rescris de rularea vie între brief și analiză: instantaneul din `inputs/` are e₂ = 19,7555 mHa și 3.870 CCX (269,47 M în `independent_recheck.json`), nu 19,9274 / 3.892.

Apelul complet `evaluate_dfthc_vectors` **nu încape** sub plafonul de 850 MB: are nevoie simultan de trei tablouri N⁴ de 267 MB (`tei`, `h2_delta` și copia făcută de `h2_delta.ravel()`); am măsurat `MemoryError`. De aceea e₂ este calculat în formă împachetată și, independent, literal în N⁴ pe blocuri; restul mărimilor folosesc funcțiile oficiale nemodificate.

## 1. (i) Suport rar / localizat

### 1.1 Anatomia rândurilor antrenate (VERIFIED)

Baza FCIDUMP este localizată: integralele de schimb `(pq|pq)` depășesc 10 mHa doar pentru 4,3 % din perechi (mediana 0,037 mHa). Coulombul `(pp|qq)` este dens (minim 49 mHa, medie 175 mHa).

Rândurile #78 și #83 sunt deja aproape atomice:

| Mărime (1.397 rânduri 2-body) | #78 | #83 |
|---|---:|---:|
| Raport de participare, mediană | 2,79 | 2,79 |
| Masă pe componenta maximă, medie | 0,536 | 0,532 |
| Masă pe primele 16 / 32 componente, medie | 0,9887 / 0,9976 | 0,9890 / 0,9977 |
| Intrări cu \|u\| < 0,01 / < 0,03 | 56,5 % / 79,1 % | 56,7 % / 79,2 % |
| Cuvinte 2-body exact 0 | 7,3 % | 2,1 % |
| Rânduri pe orbital dominant (min / mediană / max) | 11 / 18 / 29 | 9 / 18 / 32 |

Fiecare rând este o „stea": un orbital-nucleu plus cozi mici pe ceilalți. În `X = Σ w u uᵀ` coada `t_q` intră liniar în coeficientul perechii (nucleu, q). Un rând dens furnizează astfel 75 de coeficienți de pereche; un rând k-rar doar k − 1.

### 1.2 Cozile nu pot fi tăiate (VERIFIED, exact, fără reoptimizarea rândurilor, cu refit exact al ponderilor)

| Prag \|u\| < | Intrări zero | Masă eliminată / rând | Cuvinte zero (arborele stocat) | e₂ #78 (18,968) | e₂ #83 (19,755) |
|---:|---:|---:|---:|---:|---:|
| 0,001 | 15,6 % | 2,0·10⁻⁶ | 11,2 % | 22,67 | 23,64 |
| 0,01 | 56,5 % | 8,5·10⁻⁴ | 44,1 % | 288,2 | 286,2 |
| 0,03 | 79,1 % | 6,7·10⁻³ | 69,3 % | 636,4 | 631,6 |

Poarta cade deja la 11 % cuvinte zero. Intervalul cerut de 40–70 % înseamnă 288–636 mHa.

### 1.3 Teorema acoperirii perechilor (VERIFIED, riguros)

Dacă perechea de orbitali (p,q) nu este co-suportată de niciun vector, linia (pq) din `Σ X⊗X` este identic nulă, deci `e₂² ≥ Σ ‖M_shifted[(pq),·]‖²` pe liniile neacoperite. Sortând normele liniilor:

| Țintă e₂ | 20 mHa | 15 | 13,3 | 10 | 5 |
|---|---:|---:|---:|---:|---:|
| Perechi care trebuie acoperite (din 2.926) | ≥ 2.604 | ≥ 2.682 | ≥ 2.709 | ≥ 2.765 | ≥ 2.853 |

Cel mult 322 de perechi (11 %) pot lipsi, indiferent de R, B, C. Cauza este cuplajul `(pq|rr)` al fiecărei densități de pereche slabe cu toate cele 76 de densități diagonale.

### 1.4 Tabele rare reoptimizate (VERIFIED, constructiv — margini superioare, nu podele demonstrate)

Start: rândurile #78 relaxate continuu (18,968 → 15,369 mHa în 80 de evaluări L-BFGS precondiționat pe blocuri). Fiecare variantă primește 45 de evaluări plus refit exact al ponderilor; controlul dens primește 40.

| Variantă pe (11,127,37) | Intrări zero | După tăiere + refit ponderi | După reoptimizare | Podea de rânduri (orice nucleu) | Cuvinte zero | Loader PROJECTED |
|---|---:|---:|---:|---:|---:|---:|
| Control dens | 0 % | — | **14,739** | 6,51 | 0 % | 3.888 |
| Per vector, top-64 | 15,8 % | 30,37 | 15,731 | 7,57 | 8,8 % | 3.888 |
| Per vector, top-32 | 57,9 % | 244,5 | 80,86 | 59,6 | 44,1 % | 3.872 |
| Regiuni 3 din 4 super-clustere (k = 57) | 25 % | 314,7 | 70,87 | 45,8 | 24,7 % | 3.543 |
| Regiuni 2 din 4 super-clustere (k = 38) | 50 % | 608,8 | 204,4 | 157,6 | 49,9 % | 2.941 |
| 6 grupuri bloc-locale k = 32 + 5 dense | 31,6 % | 326,8 | 96,39 | 40,8 | — | — |

Continuare cu încă ≈ 120 de evaluări (etapa `conv`):

| Tabel | Înainte | După | Podea de rânduri |
|---|---:|---:|---:|
| Control dens | 14,739 | 14,125 | 6,00 |
| Per vector, top-32 | 80,86 | 68,03 (69,36 după 60 ev., 68,13 după 120) | 49,2 |
| Regiuni 3 din 4 (≈ 65 ev.) | 70,87 | 59,07 | 37,9 |

Top-32 s-a aplatizat: ultimele 60 de evaluări au adus 1,2 mHa.

Citire: zerourile care nu costă chimic (top-64, +1,0 mHa) nu produc niciun rând mort pentru loader. Zerourile care ar ieftini loaderul (regiuni pure, 50 % cuvinte zero, 2.941 CCX ⇒ 234,2 M PROJECTED) costă de zece ori poarta. Designurile pe regiuni au acoperire completă a perechilor, deci eșecul lor vine din expresivitate (37–56 coeficienți de coadă pe rând în loc de 75), nu din zerouri structurale.

Modelul de loader folosit la proiecție: `cost_k = min_M ⌈A_k/M⌉ + 0,45·(M−1)·m_k`, cu `A_k` adresele vii ale loaderului XOR k. Reproduce #83 la 3.888,5 față de 3.870–3.892 măsurat.

### 1.5 Grupuri bloc-localizate pure (VERIFIED, riguros pentru suporturile date, orice B și C)

Dacă suportul fiecărui grup este o reuniune de cel mult t clustere de schimb, orice `(pq|rs)` care atinge mai mult de t clustere e zero în toate grupurile:

| Clustere | t | Mărime bloc k | Podea zerouri structurale |
|---:|---:|---:|---:|
| 4 | 2 | 38 | 612,3 mHa |
| 4 | 3 | 57 | 14,62 mHa |
| 8 | 2 | 19 | 955,1 mHa |
| 8 | 3 | 28,5 | 73,17 mHa |

Pentru 11 blocuri lacome de 32 de orbitali: zerouri structurale 675,7 mHa; optimul convex PSD este între 1.533 mHa (margine duală certificată) și 1.577 mHa (valoarea atinsă).

## 2. (ii) Dicționar partajat între grupuri

### 2.1 Relația algebrică exactă

Fie dicționarul `V = {v_1..v_D}`, harta `d(ρ,b)` și `D_ρ = d(ρ,·)`. Atunci `Σ X⊗X = Pᵀ Z P`, cu `P` cele D proiectoare împachetate și `Z = Σ_ρ Z_ρ`, `Z_ρ ⪰ 0`, rang ≤ min(C, |D_ρ|), suport în `D_ρ × D_ρ`. Modelul depinde doar de (V, clicile `D_ρ`, C). Consecințe:

1. **Colaps.** Dacă toate grupurile folosesc aceleași B rânduri, modelul este exact forma `(1, B, min(R·C, B))`. Partajarea totală înseamnă R = 1.
2. **Sandviș.** direct `(D/B, B, C)` ⊆ partajat `(R, B, C; D)` ⊆ nucleu liber pe D rânduri. Partajarea dă strict mai multe clici decât `R = D/B` la același C, dar niciodată mai mult decât podeaua de rânduri `e_out(V)`.
3. **Podea de rang (riguros).** Rangul lui `Σ X⊗X` este cel mult D, deci D ≤ 289 ⇒ e₂ ≥ 20,187 mHa; D = 256 ⇒ ≥ 33,77 mHa.
4. **Cost (VERIFIED pe toate factorizările pentru 9 perechi (R·C, B)).** `T_nl` depinde doar de (R·C, B); Q doar de (R·C, B, ⌈log₂ R⌉). Clicile în plus la același R·C nu costă Toffoli; costă adrese.

### 2.2 Măsurători pe FeMoCo real (VERIFIED)

Rânduri fixe (cele 1.397 relaxate, 15,367 mHa), ponderi exact optime:

| Structură | R·C | e₂ mHa | Câștig / unitate de R·C |
|---|---:|---:|---:|
| 11 blocuri, rang 37 | 407 | 15,367 | — |
| 11 blocuri, rang 40 | 440 | 14,769 | 0,0181 |
| 11 blocuri, rang 41 | 451 | 14,629 | 0,0168 |
| 11 blocuri + 1 clică alias de 127 rânduri existente | 444 | 15,213 | 0,0042 |
| 11 blocuri, rang liber (127) | — | 13,367 | — |
| Nucleu liber pe aceleași rânduri | — | 6,937 | — |

Legarea gemenilor între grupuri (forma nominală rămâne 11/127/37):

| Gemeni legați | Rânduri distincte D | Suprapunere cea mai slabă | După legare + refit | După reoptimizare (45 ev.) | Podea de rânduri |
|---:|---:|---:|---:|---:|---:|
| 254 | 1.143 | 0,894 | 189,1 | 37,33 | 18,37 |

Doar 1,7 % din rânduri au un geamăn în alt grup cu suprapunere > 0,99 (15 % peste 0,95). Rândurile diferă tocmai prin cozi, adică prin informația care contează.

### 2.3 Cum ar exploata `ANGLE_k` rândurile repetate

- Hartă liniară GF(2) (cosete): gratuită (CNOT), dar impune multiplicitate uniformă 2ʲ; chimic a picat deja (F-CHEM-10, F-CHEM-17).
- Alias la nivel de bancă: în loaderele 3+8 / 4+7 costul este `⌈A/M⌉` (decodarea tuturor băncilor adresabile) plus scrieri de rang m. Rândurile duplicate nu reduc niciunul dintre termeni. Economie ≈ 0 (PROJECTED, din modelul de mai sus).
- Hartă aritmetică `b = (a − 76) mod 127`: ≈ 25–30 CCX pe loader, deci ≈ +400 CCX/pass (PROJECTED).

## 3. (iii) Auditul complet al gradelor de libertate legale

Referință: (11,127,37), `brot` = 7, J = 5: outer 335 + inner 4.154 + Givens 1.950 = `T_nl` 6.439; Q = 118 + 287 = 405 (VERIFIED). Sensibilități la λ = 46,93: 38.013 pe CCX/pass, 19.007 pe Toffoli non-loader, 667.485 pe qubit. Scor cu loader gratuit: 122,38 M.

Buget de loader (CCX/pass) pentru ținte: 243,73 M → 3.192; 220 M → 2.567; 200 M → 2.041; 190 M → 1.778; 175 M → 1.384.

| Buton | Ce permite verificatorul | Efect exact (VERIFIED) | < 243 M | < 200 M |
|---|---|---|---|---|
| λ_eff (`H2_I`, semne, rotații de copii) | liber | Teoremă: λ_eff > 46,786180 pentru orice formă. #86 e la +0,305 %, #83 la +0,297 % | Nu (max −0,8 M) | Nu |
| `brot` = 6 | uniform | `T_nl` 6.139, Q 400; buget 3.422 / 2.257 | Închis chimic (#88: 58–61 mHa pe dicționare compacte) | Nu |
| `brot` ≥ 8 | uniform | **Capcană nouă:** pragul `75·brot` = 600 admite `k2 = 5` ⇒ Q = 697 (măsurat la B = 127; din formulă, pe toată banda B = 17–128). Scapă doar B ≥ 129 (8/143/44: Q 427, `T_nl` 6.662) | Nu | Nu |
| `brot` = 3–5 | uniform | brot 4: 5.539 / 390, buget 3.888 / 2.694; brot 3: 8.351 / 242, buget 6.554 / 4.629 | Închis: fără cozi fine (§1.2) nu există chimie | Nu |
| J | același în toate circuitele | Buget pe loader la 243,73 M: J=4 173,9 (K=19); J=5 212,8; J=6 237,2 (K=13) | Nu: J=5 rămâne optim (F-CHEM-19) | Nu |
| B (la R·C = 407) | orice | B=111: `T_nl` 6.000; 95: 5.561; 63: 4.658 și Q 386; 17–32: capcană Q 622–625 | Doar cu chimie nouă (Pista B) | Doar 28/63/24 cu loader ≤ 2.521 pe 1.840 adrese |
| R față de C la R·C fix | orice | Cost identic; doar adresele se schimbă | Prin Pista A/B (R = 9, 10) | Nu singur |
| B ≤ 16 | orice | Fără capcană dacă R·C·B ≤ 7.680 (B = 9–16): (87,16,5) are `T_nl` 3.711, Q 354, buget 5.479 / 4.163 | Nu: 285 mHa constructiv pe 88/16/5 | Nu |
| B ≤ 4 | orice | Riguros: e₂ ≥ 429 mHa (B = 4), 1.706 (B = 2), 3.665 (B = 1) | Nu | Nu |
| Rânduri moarte / alias | ponderi zero | Fără efect pe `T_nl`, Q; loaderul nu câștigă (§2.3) | Nu | Nu |
| Arbore, ordinea rândurilor, gauge de semn | liber | 0 mHa; contează doar pentru compilator | Prin Pistele C/E | Prin Pistele C/E |
| Rânduri 1-body, e₁ | buget separat de 20 mHa | 76 din 1.473 adrese | Marginal | Nu |
| Porțile Λ > 49, E_gap > 3,914898 | praguri | Nu sunt active dincolo de teorema λ_eff | — | — |
| Lățimea selecției, adrese ≥ A | fix / nesimulate | Don't-care deja folosit | — | — |

Rangul 2-body `R·min(B,C) ≤ 289` rămâne închis (20,187 mHa, reprodus exact).

### Colțul `B ≤ 16`

`SpinFreeData_V1` alege `k2 = 4` când `R·C·B ≤ 7.680`, deci nu apare capcana de la B = 17–32. Forme cu același număr de adrese ca 11/127/37 (VERIFIED, model de cost):

| Formă | Adrese | `T_nl` | Q | Buget 243,73 M | Buget 200 M | Scor la 3.892 CCX dacă chimia ar trece (PROJECTED) |
|---|---:|---:|---:|---:|---:|---:|
| 93/15/5 | 1.471 | 3.669 | 353 | 5.521 | 4.201 | 189,7 M |
| 87/16/5 | 1.468 | 3.711 | 354 | 5.479 | 4.163 | 191,0 M |
| 175/8/5 | 1.476 | 4.557 | 339 | 5.381 | 4.007 | 196,3 M |

Test constructiv (VERIFIED): aceleași 1.397 de rânduri antrenate, fiecare grup de 127 împărțit în s subgrupuri după corelația ponderilor, la R·C aproximativ egal.

| s | Formă | R·C | `T_nl` / Q | Rânduri fixe, ponderi exacte | După reoptimizare comună | Podea de rânduri după | Scor la 3.892 CCX dacă chimia ar trece (PROJECTED) |
|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 11/127/37 | 407 | 6.439 / 405 | 14,735 | — | 6,51 | 270,3 M |
| 2 | 22/64/19 | 418 | 5.138 / 390 | 790,3 | 65,70 (120 ev.) | 22,4 | 236,5 M |
| 4 | 44/32/10 | 440 | 4.082 / 629 (capcană) | 1.855 | — | — | 350,3 M |
| 8 | 88/16/5 | 440 | 3.737 / 356 | 3.012 | 285,1 (240 ev.) | 92,8 | 192,5 M |

Rândurile sunt co-adaptate la blocurile lor de 127: nucleul are nevoie de cuplaje între aproape toate rândurile unui grup, iar blocurile mici le taie. Legea de capacitate măsurată pe B = 63–127 extrapolează la 97–104 mHa pentru 87/16/5 și 93/15/5 (PROJECTED), iar 22/63/24 antrenat pe GPU a rămas la e_c = 18,22 mHa (F-CHEM-13). Cifrele „după reoptimizare" pornesc dintr-un bazin antrenat pentru B = 127; un antrenament rece pentru B = 16 nu a fost făcut.

## 4. Recomandări pentru Council 2 / V8-OMEGA

1. **Nu aloca GPU pe suport rar, regiuni, bloc-localizare sau dicționare partajate.** Sunt închise de §1–§2.
2. **Tratează cozile ca resursă de compresie, nu ca zerouri.** Cuvintele din subarborii de masă mică au rigiditate mică individual, dar sunt necesare colectiv. Locul lor este în Pista E1 (plane LSB blocate pe cuvinte moi), cu MSB-urile exacte.
3. **Păstrează `brot` = 7, J = 5, B = 127.** `brot` = 8 cu B ≤ 128 ridică Q de la 405 la 697.
4. **Colțul `B ≤ 16`: nu-l urmări.** Dacă se dorește închidere definitivă, un singur ecran continuu rece pe 87/16/5 cu poarta e_c ≤ 13 mHa este suficient; predicția mea este ≈ 100 mHa.
5. **Folosește bugetele exacte din §3** ca poartă: 3.192 CCX/pass pentru 243,73 M și 2.041 pentru 200 M pe 11/127/37; 3.091 / 1.940 pe 10/127/43; 3.200 / 2.050 pe 9/127/45.

## 5. Reproducere, conformitate, limite

- `python -I -B ..\guard.py check.py` cu variabilele din BRIEF. Intrări cu SHA-256 în `receipt.json`; instantanee byte-identice în `inputs/`.
- Numai CPU, 1 fir, vârf RSS 471,2 MB. Fără GPU, WSL, KMB, `guarded.npz`, încărcări. Scrieri doar în acest director.
- Rulările `guard.py` au stat 9–28 de minute la coadă pe mutex, peste limita de prim-plan a uneltei mele, așa că au fost lansate ca sarcini urmărite și așteptate până la final; nu a rămas nimic pornit.
- O abatere: un `python -` gol, fără script și fără calcul, a pornit o dată în afara `guard.py` dintr-o comandă de shell greșită. L-am oprit prin propriul identificator de sarcină; nu a fost oprit niciun alt proces.
- Reoptimizările sunt scurte (45–240 de evaluări pe un singur nucleu). Cifrele „după reoptimizare" sunt margini superioare; concluzia NO-GO se sprijină pe ele împreună cu §1.2, §1.3 și §1.5, care sunt exacte.
- Modelul de loader din §1.4 este calibrat pe un singur punct (#83) și nu a fost construit niciun circuit.
