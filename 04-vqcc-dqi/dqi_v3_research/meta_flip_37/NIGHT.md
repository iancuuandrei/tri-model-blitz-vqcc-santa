<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI R37 · căutarea din noaptea de 29 spre 30 decembrie 2026

**CERTIFIED** Reperul #76 are 306,231705418 B, 889 de qubiți și media de 325.266,923695 T. R36b și R36c au avut fiecare câte o eroare în cele trei serii oficiale, deci nu folosim estimarea lor la zero erori ca rezultat de plecare.

## Operare

Fereastra de căutare se închide la **08:00 EET pe 30 decembrie 2026**. După termen nu reporni aceste procese. Rularea se oprește și la apariția unui fișier local `STOP`. Supraveghetorul verifică starea aproximativ la fiecare 4 secunde. Pentru verificare manuală se pot folosi comenzile de mai jos din directorul acestui fișier.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=Join-Path $PWD 'tmp'
python -I -B guard.py chair/report.py --log
Get-Content -LiteralPath .\logs\overnight_hunt.log -Tail 6
Get-Content -LiteralPath .\results\overnight_status.json
~~~

Rezultatele sigilate ale fiecărui val sunt în [waves.jsonl](results/waves.jsonl), iar starea verificată la ultimul control se află în [summary.json](results/summary.json). [Programul de supraveghere](results/schedule.json) este legat de conversația principală. Verificarea de la 08:02 oprește sarcina recurentă și verifică închiderea. Dacă laptopul doarme sau serviciul nu este conectat, verificarea programată poate întârzia. Nu s-au schimbat setările de alimentare.

**VERIFIED** Se folosesc zece fire de calcul plus firul de control al motorului, prioritate BelowNormal și vizibilitate CUDA goală. Limita jobului este de 84.000.000 octeți de memorie privată pe proces și se verifică vârful RSS sub 100.000.000 octeți pentru motor. Pentru verificări separate, un singur nucleu prin guard.py și plafoane de memorie separate sub 400 MB. Nu se operează asupra proceselor altor proiecte.

În caz de incident verifică atât PID-ul cât și ora creării, calea executabilului și logul efectiv. Păstrează fișierele parțiale. Nu reporni după STOP, după ora-limită, la corupție, sau dacă există încă vreun executabil al rundei. Când ambele procese sunt absente, cauza a fost remediată și fereastra rămâne activă, [start.ps1](start.ps1) reia primul val neîncheiat. Logurile și rezultatele anterioare rămân pe disc. Nu executa scripturile originale din src, care sunt copii pentru proveniență. Scriptul PowerShell primit în prima copie avea sufixe de întreg incompatibile și verificatorul indica directorul extern. Supraveghetorul R37 folosește exclusiv destinațiile locale. Nu s-a schimbat nimic în proiectul de proveniență.

## Ce se măsoară

**VERIFIED** Fiecare sesiune pornește din schemele verificate ale probei respective. Ferestrele de câte 600 de secunde alternează wr12, mul12, mul24. Ultima se scurtează la termen. Un val nou schimbă sămânța și reconstruiește arhiva din schemele inițiale și recordurile promovate. Vizitele intermediare cu rang egal nu persistă între procese. [Verificatorul](verify_and_benchmark.py) recalculează toate perechile de vectori ai bazei prin înmulțire polinomială independentă. Orice produs biliniar se determină astfel exact. Un record trebuie să aibă rang strict mai mic, un fișier valid și un tabel identic. Contoarele `drop`, `shorter` și `red` includ reveniri după creșteri de rang. Nu indică scorul și nu probează unicitatea vizitelor.

**VERIFIED** Banca inițială are 50 scheme pentru pereche, 12 pentru produsul mic și 15 pentru cel mare. [Raportul](results/bank_check.json) precizează distribuția rangurilor. Nu revendicăm neizomorfismul lor. [Codul](chair/bit_proof.py) execută direct cele două funcții de paritate și acumulare ale sursei Apache-2.0 identificate în arhiva vendor din #76. Pentru fiecare pereche de bază verifică intrările, ținta cu conținut inițial arbitrar, revenirea și fiecare bit al exponentului măștii de ieșire. La un rezultat F și o mască m, exponentul este produsul scalar binar dintre m și F. Egalitatea fiecărui bit probează egalitatea semnului pentru orice mască. Acumulatorul însuși are doar CX și CCX, fără HMR intern. [Dovada locală](results/bit_proof.json) nu califică întregul decodor.

## Modificări verificate

**VERIFIED** Motorul v2 inițial este păstrat ca sursă și binar. [Istoricul](logs/releases.jsonl) identifică variantele pregătite pentru valul următor. Un executabil deja activ nu este modificat. Binarul portfolio.exe pentru două fire a fost testat la început, apoi a rămas în afara rulării de noapte după aprobarea limitei de zece fire. Primul build -O3 a depășit limita de compilare de 295 MB. Compilările variantelor de cercetare folosesc -O2 și guard_build.py. Prima variantă aug.exe a eșuat testul de acoperire al celui de-al doilea generator și nu este folosită.

**VERIFIED** În [augb](chair/augb.py), pentru fiecare u nenul sunt parcurse toate combinațiile nenule ale bazei nucleului pentru v. Parcurgerea în cod Gray schimbă o singură direcție la fiecare pas. La peste 512 candidați noi pe parcurgere se face eșantionare uniformă cu memorie limitată. Unul dintre firele duplicate inserează unul sau două produse cu ieșire inițial nulă. Dacă h și g sunt relații între noile coloane și baza extinsă, actualizarea simultană a măștilor de ieșire adaugă h înmulțit cu a și g înmulțit cu b. Ambele au tensor nul. Căutăm anulări pe clasele a, b și a XOR b și includem la cost fiecare termen auxiliar rămas activ. O parte din mutări pot crește rangul cu cel mult două. Tabelul complet și invariantele structurale se verifică înainte de acceptare. [Testul](results/augb_build.json) a acoperit cele 256 de cazuri de producție simulate pentru lățimile termenilor și patru soluții din afara bazei în exemplul mic.

**VERIFIED** [Căutarea pe ferestre](chair/bounded.cpp) lucrează pe grupuri de 10–14 produse. Pentru spațiul S al secțiunilor matriciale, o reprezentare cu r produse cere un spațiu generat de matrice de rang unu care conține S și are dimensiune cel mult r. La zero, una sau două dimensiuni suplimentare, clasele nenule posibile sunt mulțimea vidă, o clasă x, sau clasele x, y și x XOR y. Se calculează rangul reuniunii și se reconstruiesc ieșirile. Se omit ferestrele cu suma dimensiunilor primelor două moduri peste 13. Bugetul pentru perechi este de 30.000 pe fereastră. Cazurile omise și cele întrerupte nu constituie dovezi de imposibilitate. Excluderile complete sunt strict locale. Un rezultat mai scurt trebuie să treacă verificarea întregii hărți înainte de admitere. [Testele](results/cosets_build.json) includ 3.773 tensori mici comparați cu enumerarea independentă și 500 de ferestre sintetice mai mari.

**VERIFIED** Un singur fir din cele zece rulează acest algoritm în cosets.exe. Aproximativ o selecție din cinci folosește [cele 50 de scheme comune](results/lift_manifest.json). Orice candidat `lift_R*.txt` este separat și trebuie reverificat cu `python -I -B guard.py chair/lift.py --candidates`. Rezultatele directe ale blocurilor și reducerile constituentelor lor nu se adună de două ori.

## Forma comună pentru aligned166

**VERIFIED** Fie z rădăcina pătrată a primului argument. Alegem coordonatele z = z₀x + z₁y și n = n₀u + n₁v pe cele două drepte singulare ale reziduului, cu termenii încrucișați ai reziduului nuli. Scriem A = z₀²n₀, B = z₀²n₁, C = z₁²n₀, D = z₁²n₁. Raportul k = C/B aparține corpului de bază și este nenul în toate configurațiile. Cu U = ku căutăm o singură schemă pentru cele cinci cuvinte

$$
(xU,\ x^2U,\ yv,\ y^2v,\ (x+y)^2(U+v)).
$$

Primul rezultat fizic se reconstruiește din al doilea, al patrulea și al cincilea cuvânt cu factorii (A+C)/k, D+B și B. Reziduul folosește primul și al treilea cuvânt, cu scalările diagonale ale configurației. Este o proiecție de 60 de biți pe 48. Impunerea celor cinci rezultate simultan este o condiție suficientă și poate fi mai restrictivă decât optimizarea individuală a unei singure configurații.

[Transformările binare](results/transport.json) includ cele două schimbări de coordonate de rang 24 și proiecția de rang 48. [Verificarea](chair/transport.py) compară toate tabelele fizice din #68 și, separat, formulele independente din placement.json al #76. Nu presupune că #68 și #76 au aceleași configurații. Au trecut 207.360 de perechi de bază și 9.953.280 de exponenți pentru măștile elementare. Acesta este un test al produselor fără condiții asupra distribuției de intrare.

## Pragul de integrare

**VERIFIED** [Recensământul](results/expanded_census.json) are 2.931 de produse directe mul12 după jeturi, 360 în blocurile aliniate și 40 în capetele de rang 84. Pentru wr12 sunt 720 în blocuri aliniate, 60 în cele 20 de apeluri JB și 12 în cele patru apeluri ale pivotului scurt. Pentru mul24 sunt 523 de produse directe. Numărăm doar factorii identificați în aceste familii. [Scriptul](chair/expanded.py) reconciliază suma cu registrele din arhiva de referință.

**PROJECTED** Pentru 889 de qubiți, zero erori și nicio schimbare de taxare, un rang 40 pe toate cele 3.331 de poziții mul12 ar da 299,959578 B. Marja ar fi de aproximativ 43 T. Rangurile 37, 60, 96 pentru mul12, wr12, mul24 ar da 287,582906 B. Aceste scenarii nu sunt rezultate obținute.

Nu se emite .kmb și nu se lansează verificatorul oficial în această căutare. Mai întâi trebuie un candidat efectiv, o economie netă verificată de minimum 500 T, contabilizarea fazelor și lățimii exacte și testul pe distribuția reală de cel puțin 100.000 de intrări. Fără upload.

## Distanța față de familia de origine

**VERIFIED** [Demonstrația R37](DISTANCE.md) arată că orice formulă binară pentru mul12 cu cel mult 41 de produse are minimum opt coloane exterioare și o distanță de minimum trei față de spațiul produselor de intrare din schema cu șapte blocuri a lui #76. Se admit factori diferiți. Verificarea se reproduce prin `python -I -B guard.py chair/distance.py`, urmată de `python -I -B guard.py chair/exceptions37.py`. Cele două preimagini excepționale au fost testate direct. Fiecare are șapte secțiuni nenule, toate de rang trei.

**VERIFIED** Primul val mul12 a raportat 0,0% treceri între blocuri la rotunjirea motorului. Etichetele moștenite se combină prin OR și pot ajunge să marcheze toate blocurile. [Varianta relative](chair/relative.py) păstrează familia de origine inclusiv la trecerile simetrice, recalculează etichetele recunoscute la fiecare reluare din arhivă și compară formulele prin rangul exact în câtul matricilor de intrare pentru cele două ținte cu intrări de 12 biți. [Testele](results/relative_build.json) includ 256 de comparații cu eliminarea pe matricile transpuse. Etichetele de bloc orientează doar propunerile. Rangul în cât folosește toate cele 144 de coordonate. Celelalte familii din bancă au repere diferite de cel pentru care s-a demonstrat limita. `outside` numără admiteri la rangul optim cu distanță pozitivă și `deep` pe cele cu distanță de cel puțin doi. Nu sunt numere de soluții distincte sau recorduri. În ramura pentru grupuri de produse, dacă fereastra inițială nu încape în bugetul de dimensiuni se încearcă prefixe succesiv mai scurte până la zece produse.

Pentru refacerea binarului relative într-o copie de lucru goală pentru rezultatele compilării, se folosesc `python -I -B guard.py chair/build_bounded.py`, `python -I -B guard.py chair/build_geometry.py` și `python -I -B guard_build.py chair/build_relative.py relative`. Se păstrează fișierele inițiale din src, banca din seeds, scripturile, universal_bank.dat și subdirectoarele tmp, logs și results. Evită recompilarea în directorul activ. Varianta se folosește numai după verificarea hash-ului și trecerea testelor. Rularea este continuă cât timp calculatorul este disponibil, cu controale de validitate între valuri. Nu s-au numărat vizitele drept rezultate independente.
