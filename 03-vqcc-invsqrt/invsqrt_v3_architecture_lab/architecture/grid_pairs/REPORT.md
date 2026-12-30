# InvSqrt pe 36 de qubiți · Sinteza comună a cifrelor consecutive

**Scorul așteptat al [circuitului complet](invsqrt.kmb) este 557.540.825,41.** Cea mai bună referință verificată a noastră rămâne [59.791,84](../chair/fusion36/output/stages.json). Împărțirea în perechi economisește 41,48% față de aceleași tehnici aplicate fiecărei cifre separat. Implementarea testată ratează obiectivul de 58.000 cu o diferență foarte mare.

Am păstrat coordonata H pe 17 biți și unghiurile din [experimentul anterior](../grid/tables.json). H₁₆ este o copiere cu inversare a semnului. Celelalte 16 cifre sunt tratate în opt perechi. Am ales o implementare aritmetică pentru prima pereche și sinteză booleană comună pentru următoarele șapte. Sunt implementate toate funcțiile, inclusiv operațiile de retur și semnele măsurătorilor.

## Cost pe bloc

Unitatea este produsul echivalent Toffoli. Valorile includ probabilitățile ramurilor clasice. Coloana separată folosește aceeași familie aritmetică pentru primele două cifre și aceeași metodă cu arbori pentru rest. Reprezintă suma costurilor blocurilor de comparație. Binarul livrat corespunde coloanei comune.

| Cifre | Separat | Comun la dus | Comun la întors | Total comun |
|---|---:|---:|---:|---:|
| 15, 14 | 4.804,5 | 1.865,5 | 1.267,125 | 3.132,625 |
| 13, 12 | 60.332 | 36.998 | 36.998 | 73.996 |
| 11, 10 | 241.828 | 119.688 | 119.688 | 239.376 |
| 9, 8 | 817.690 | 322.311 | 322.311 | 644.622 |
| 7, 6 | 2.192.704 | 798.433 | 798.433 | 1.596.866 |
| 5, 4 | 5.688.550 | 1.764.431 | 1.764.431 | 3.528.862 |
| 3, 2 | 9.083.206 | 2.473.015 | 2.473.015 | 4.946.030 |
| 1, 0 | 8.373.640 | 2.226.705 | 2.226.705 | 4.453.410 |
| **Total** | **26.462.754,5** | **7.743.446,5** | **7.742.848,125** | **15.486.294,625** |

[Registru de cost](cost.json) · [Măsurători ale arborilor](audit.csv) · [Perechea aritmetică](leading.json)

Celelalte porți costă 715,75. Marja de precizie dă 234,77516031 echivalenți pentru cele 33 de rotații arbitrare și o poartă T. Rezultă

    36 × (15.486.294,625 + 715,75 + 234,77516031) = 557.540.825,41.

Pentru un scor sub 58.000, toate opt perechile ar trebui să coste împreună mai puțin de 660,585951. Prima pereche aritmetică depășește singură bugetul de 4,74 ori. Chiar cu celelalte șapte perechi gratuite, aceeași primă pereche plus exteriorul ar da 146.993,41. Ultimele trei perechi reprezintă 83,48% din costul central. Asocierea cifrelor 13 și 12 crește costul cu 13.664 în această metodă.

## Cum am făcut sinteza

**Perechea 15, 14.** [lead_pair.py](lead_pair.py) trece o singură dată peste trei praguri în aceeași jumătate a celulei. Pentru σ = +1 dacă g < 0 și −1 altfel, rᵢ = T(σ·i·2¹⁶) − g, cu T din [mid.py](../grid/mid.py). Dacă Cᵢ = [rᵢ ≥ 0], avem H₁₅ = C₂ și H₁₄ = C₁ XOR C₂ XOR C₃. Primul rest este complementul lui g. Fiecare diferență între praguri folosește ±⌈q(q+1)/8⌉ și o corecție mică. Termenul pătratic intră prin patru adunări cu surse XOR. Corecția folosește două ieșiri sintetizate împreună. La al treilea pas C₂ selectează ramura validă chiar când semnul diferenței pe 15 biți ar fi ambiguu.

Pe retur măsurăm cei doi biți în baza X. Pentru două rezultate zero nu refacem niciun prag. Dacă numai semnul lui H₁₅ necesită reparare, refacem primele două praguri. Dacă este necesară repararea lui H₁₄, refacem toate trei, inclusiv semnul lui H₁₅ când acesta este cerut. Fără această optimizare costul aceleiași perechi este 3.731 de produse.

**Celelalte șapte perechi.** [data.py](data.py) recuperează H din tabelele înghețate și verifică amprenta celor 3.133.452 de rezultate. După eliminarea duplicatelor, avem 2.350.090 de intrări normalizate distincte. La fiecare pas, controlul este format din q pe 7 biți și cele 15 poziții care nu sunt ținte. O adresă poate impune mai multe tranziții ale perechii. [compile.cpp](compile.cpp) păstrează toate permutările compatibile până când trebuie aleasă una.

Orice permutare pe doi biți este afină peste GF(2). Există șase matrice inversabile și patru translații, deci exact 24 de posibilități. Putem împărți un singur control între ambele ieșiri. Dacă cei doi copii ai unui nod permit aceeași matrice, diferența dintre translații se poate aplica direct pe una sau pe ambele ținte cu un singur produs. Am testat două ordini ale adreselor. În cazul în care lipsesc temporare, ștergem și refacem doar predecesorii necesari adâncimii subarborelui. Vârful rămâne de șapte auxiliare peste cele 29 de fire ocupate.

[Prima versiune](initial.csv) costa 22.143.444 de produse pentru toți cei opt arbori comuni. Programarea optimizată a coborât la 15.499.906. Înlocuirea primului arbore cu perechea aritmetică a dus la costul din tabel. Limita precedentă de 640 privea funcțiile completate individual și sintetizate separat. Ea nu estima costul unei rețele concrete. Rezultatul actual stabilește costul acestor implementări. Alte factorizări ale funcțiilor rămân posibile.

## Ce s-a verificat

- [audit.cpp](audit.cpp) reexecută instrucțiunile fiecărui arbore pe toate cele 2²² adrese ale perechii și pe toate cele patru stări ale țintelor. Verifică separat cele 16 circuite cu o țintă, toate tranzițiile legale, egalitatea produselor la ștergere, curățarea temporarelor și identitatea circuit urmat de inversă. Fiecare ștergere a unui AND devine HMR și CZ condiționat de rezultat.
- [Verificarea pe întreg domeniul](domain.json) rulează normalizarea, perechea aritmetică, MAIN, faza și returul în simulator. Pentru cele șapte perechi mari aplică permutările obținute prin reexecutarea porților. Sunt zero erori de date sau fază pe toate cele 3.133.452 de intrări, cu un eșantion al măsurătorilor pentru fiecare x. Marja minimă este 71.635.034 unități de 2⁻⁶⁴ rotații la x = 244.456. Raportul maxim eroare/toleranță este 0,9989761.
- [Cititorul separat al KMB](readback.cpp) execută direct cele 61.758.394 de instrucțiuni, inclusiv măsurătorile, pe [256 de exemple](binary_test.json) în patru loturi. Datele, temporarele și fazele au trecut toate verificările. Acest test al binarului este eșantionat. Nu am rulat verificatorul oficial pe noul binar și nu am trimis soluția.
- [Metadate KMB](circuit.json) · 658.752.267 octeți · SHA-256 `e15ff2fc3d9022f9dc076ec6299f621cb821606a54aa25340c9f7a5552d32457`.

## Reproducere

În directorul `grid_pairs` extras din arhivă se rulează `python -B rebuild.py`. Pentru verificarea scurtă se adaugă `--quick`. Aceasta păstrează verificarea exhaustivă a arborilor și citește KMB, limitând simularea circuitului compus la 8.192 de intrări. Am folosit Python 3.13, NumPy 2.5.5, SciPy 1.18.1 și g++ 13.2 cu C++20. Păstrați aserțiunile active. Sunt necesari aproximativ 1 GB pentru binar și temporarele locale. Arhiva include și referința anterioară în directorul separat `chair/fusion36` pentru verificarea provenienței.
