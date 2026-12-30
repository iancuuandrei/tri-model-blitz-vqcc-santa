# InvSqrt · Costul corecției pe grupuri de biți

**Scorul cel mai bun al experimentului este 110.661,89 pe 43 de qubiți.** Referința rămâne [59.791,84 pe 36 de qubiți](../chair/fusion36/output/stages.json). La aceeași lățime de 36 de qubiți, noul circuit obține 182.242,16.

Am implementat și sinteza celor șapte funcții propuse anterior. Pe 43 de qubiți costă 120.207,89. Prima împărțire consumă 1.567 de produse la dus și la întors. Am verificat că toate cele șapte funcții apar simultan pe firele circuitului și au valorile cerute pentru fiecare dintre cele 3.133.452 de intrări.

## Măsurători

Valorile de mai jos provin din instrucțiunile KMX emise. Un produs reprezintă un echivalent Toffoli. Media analitică include condițiile determinate de măsurători. Coloanele „Dus” și „Retur” se referă doar la prima împărțire. Pentru toate cele patru circuite, scorul așteptat este Q × (prima împărțire + 987 + 241,5322792722). Ultimul termen acoperă 33 de rotații arbitrare și o poartă T.

| Circuit | Q | Dus | Retur | Împărțire | Scor așteptat | Google local |
|---|---:|---:|---:|---:|---:|---:|
| [Acumulare directă](q43/invsqrt.kmb) | 43 | 446 | 899 | 1.345 | **110.661,89** | 110.661,90 |
| [Șapte funcții](seven43/invsqrt.kmb) | 43 | 485 | 1.082 | 1.567 | 120.207,89 | 120.208,07 |
| [Acumulare directă](q36/invsqrt.kmb) | 36 | 1.324 | 2.509,75 | 3.833,75 | 182.242,16 | 182.241,94 |
| [Rețea XOR–AND extinsă](wide/invsqrt.kmb) | 146 | 376 | 474 | 850 | 303.465,71 | 303.466,25 |

Comparativ cu [experimentele anterioare](../direct/results.json), pe 36 de qubiți am economisit 582,25 produse și 20.961 de puncte. Pe 43 de qubiți, varianta cea mai bună de aici consumă 362,5 produse în plus și pierde 15.587,50 puncte. Circuitul anterior de 43 de qubiți păstra cei trei biți în timpul etapei centrale. În circuitele noi îi eliberăm și îi recuperăm direct.

| Cost la dus și la retur | 7 pași curbi | Formarea și restaurarea pantei | 11 pași liniari | Recuperarea restului |
|---|---:|---:|---:|---:|
| [43, acumulare](q43/cost.json) | 938,5 | 89 | 208,5 | 109 |
| [43, șapte funcții](seven43/cost.json) | 938,5 | 91 | 286,5 | 251 |
| [36, acumulare](q36/cost.json) | 2.880,75 | 428 | 396 | 129 |
| [146, rețea extinsă](wide/cost.json) | 466 | 88 | 198 | 98 |

La 43 de qubiți, cele două variante au exact aceeași secvență directă pentru cei șapte pași curbi. Din diferența de 222 de produse, 142 provin din recuperarea restului, 78 din adunările cu mai puține fire libere în coadă și 2 din conversia pantei. Chiar dacă recuperarea ar fi gratuită în versiunea de 36 de qubiți, cei șapte pași curbi ar depăși singuri bugetul de 382,58.

## Cum am construit circuitul

[network.py](network.py) și [gates.py](gates.py) traduc recurența în porți XOR, AND și operații de ștergere. Am păstrat divizorul d, preciziile, cuvântul D și unghiurile din [modelul anterior](../direct/chosen.json). Cele șapte lățimi, de la coloana cea mai puțin semnificativă în sus, sunt 6+6, 1+6+6, 2+6+6, 3+6+6, 2+6+6+2, 5+6+6 și 1+6+6+3.

Grupurile comunică prin 15 transporturi binare. Dacă y este rezultatul lui x + A modulo 2^w, atunci (~y) + A produce același transport ca x + A, unde complementul este pe w biți. Acest fapt permite refacerea transporturilor la retur și plata fazelor introduse de măsurători.

- Rețeaua extinsă comprimă coloanele și păstrează produsele temporare până la scrierea rezultatului. Scriem de sus în jos. Pentru a șterge produsele folosim relația dintre datele inițiale și datele actualizate. Această variantă elimină sumele parțiale pe lățimea întregului rând, dar are nevoie de 146 de qubiți la recuperare.
- [compact.py](compact.py) refolosește firele între grupuri. Când graful de produse nu încape, face adunări locale pe grup și biții de transport. Mai există sume intermediare locale în această versiune. Cei trei biți ai restului se refac printr-un acumulator modulo 8, fără repetarea celor 11 actualizări ale vechiului rest pe patru biți.
- [symmetric.py](symmetric.py) evaluează câte un bit al fiecărui termen din formulă și acumulează trei numărători modulo 8, 4 și 2. Cele șapte semnale sunt a₁, a₂, a₄, b₁, b₂, c₁ și a₂b₁. Cele trei ieșiri sunt a₁, a₂ XOR b₁ și a₄ XOR b₂ XOR c₁ XOR a₂b₁. Nu rezervăm 14 registre de câte trei biți.
- [minimal.py](minimal.py) recuperează spațiu din biții cunoscuți ai restului. La H0, cei patru biți inferiori ai intrării codifică 4. Compilatorul evaluează funcția locală a grupului inferior pe opt controale și îi sintetizează expresia booleană. Nu folosește coeficienții vechii corecții în perechi. La H−1, o poziție care conține valoarea 1 servește și drept primul transport.

Formula folosită în toate cele trei tipuri de recuperare este

    T = [M − 1 − ⌊M / 2048⌋ − 3w(w+1)/2 − h − Σ bᵢ Iᵢ] mod 8.

M este panta întreagă d*, w este prefixul pozitiv Z minus 64, h este jumătatea corecției cubice semnate și bᵢ sunt deciziile pozitive. I₀ = M, iar Iᵢ = ⌊M/2ⁱ⌋ + bitul i−1 al lui M. Vezi [formula de referință](../direct/recovery.py) și [recurența pe coloane](../direct/columns.py).

## De ce nu trece pragul în această arhitectură

**O limită inferioară nouă este 392 de produse pe 36 de qubiți**, respectiv 396 dacă expunem și cele șapte funcții la retur. Estimarea anterioară de 374, respectiv 378, număra funcțiile distincte indiferent de momentul în care erau disponibile. Acum luăm în calcul câte funcții pot traversa simultan trecerea la panta fixă.

Ipotezele sunt importante. Considerăm circuite pe date booleene cu operații afine, porți de produs și faze diagonale, ca în acest experiment. Prima împărțire are interfețe curate. Ambele sensuri expun aceleași stări ale restului și aceleași 15 transporturi. La trecerea dintre pasul 7 și pasul 8, restul de după cei șapte pași și cei 14 biți ai pantei M sunt disponibili simultan, eventual prin combinații afine. Celelalte etape rămân la 987 de produse și același preț al fazei.

Fixăm un istoric al măsurătorilor de ștergere, independent de intrare. Privim fiecare bit ca pe un vector de valori pe un eșantion de intrări. Un XOR nu crește rangul peste GF(2). Un produs poate adăuga cel mult o direcție nouă, inclusiv în cazul unui schimb controlat. Un punct de separare al circuitului poate transfera cel mult 36 de fire și constanta, deci cel mult 37 de direcții. Aceeași limită este valabilă pentru fiecare istoric și pentru media lor.

[cut.py](cut.py) calculează rangurile de două ori, eliminând coloane și separat rânduri pe 65.536 de exemple, dintre care 64.827 distincte. Un eșantion este suficient pentru această limită inferioară, fiindcă adăugarea de intrări nu poate micșora rangul.

| Set de funcții necesare | Rang |
|---|---:|
| Intrare curată | 27 |
| Ieșire curată | 31 |
| Intrare, șapte stări curbe, transporturi și M | 128 |
| Ultima stare curbată, M, stările liniare și ieșirea | 134 |
| Ultimul set plus cele șapte funcții | 138 |

La dus obținem (128 − 27) + (134 − 37) = 198. La retur obținem (134 − 31) + (128 − 37) = 194. Cu cele șapte funcții, termenul 134 devine 138 numai la retur. [Certificatul](cut.json) dă astfel scoruri minime de **58.339,16** și **58.483,16**. Limita privește familia definită mai sus. Alte reprezentări, o altă interfață, un alt traseu invers sau modificări în restul circuitului pot schimba calculul.

[Am repetat testul](slope_cut.json) cerând numai primii k biți inferiori ai pantei la trecere. Cu 12 biți, limita de bază este încă 384. Cu 11 și cele șapte funcții, este 384. Cu 10 și cele șapte funcții, scade la 382. Aceste valori nu afirmă că există circuite care ating limitele. Următorul experiment util ar calcula biții superiori ai pantei numai când sunt consumați, eventual într-o formă combinată cu restul. Pentru a păstra șanse sub 58.000 trebuie schimbate și costurile mari din prefix.

## Verificare și reproducere

- Verificatorul Google local nemodificat și vqk au acceptat fiecare din cele patru fișiere KMB pe 3.133.452 de intrări, cu un eșantion de măsurători pentru fiecare intrare și sarea implicită. Cele 64 de eșantioane standard nu au fost rulate pentru noile circuite. Nu am trimis nimic la concurs.
- [checkpoints.py](checkpoints.py) compară stările după cele șapte decizii, toate cele 15 transporturi la dus, câtul, eliberarea spațiului, întoarcerea datelor și faza. A parcurs tot domeniul pentru cele trei circuite compacte și 32.768 de exemple pentru cel extins. Pentru variantele cu șapte funcții verifică și valorile lor la retur. [Rezultate interne](checkpoints.json)
- [roundtrip.py](roundtrip.py) cere modulul Kickmix al verificatorului. Circuitele KMX și KMB sunt egale, iar recodificarea binară produce aceiași octeți. [Hashuri și scoruri](results.json)

Din directorul joint al arhivei, cu Python, NumPy și SciPy, comanda următoare reconstruiește în memorie cele patru circuite, verifică identitatea cu artefactele și recalculează costurile.

```text
python -B verify.py
```

Pentru a reface separat verificarea internă și limitele de rang, utilizați câte un fir pentru bibliotecile BLAS și OpenMP.

```text
python -B checkpoints.py
python -B cut.py
python -B slope_cut.py
```

Generatoarele minimal.py, compact.py 43, symmetric.py și network.py scriu în directoarele q36, q43, seven43 și wide. Pentru a reface testele externe în mediul cu Kickmix, utilizați verificatoarele originale instalate în proiect. Un exemplu pentru varianta compactă este

```text
vqk verify invsqrt q43/invsqrt.kmb --threads 1 --shots-per-x 1
python -B verify_submission_invsqrt.py q43/invsqrt.kmb --batch-size 6132 --max-workers 1 --shots-per-x 1
python -B roundtrip.py
```

