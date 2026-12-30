<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · De la cele 70 de momente la fază și înapoi

**VERIFIED, simulator pe porți.** [Programul cu cele 22 de scalări combinate](chair/linked30.py) costă **1.100.715 T la 880 Q**. Toate cele 35 de cifre provin din momente. Pe 102.400 de intrări ponderate și un lot separat de 13 cazuri dificile, niciun bit de valoare, de fază sau de restaurare nu a eșuat. [Versiunea inițială](receipts/complete30.json) a costat 1.148.017 T în același simulator. Cele **47.302 T economisite** sunt diferența dintre cele două variante din această rundă.

**PROJECTED.** Pentru 285 B la 880 Q încap 308.939 T dacă toate probele trec fără penalizare. Programul depășește acest plafon cu **791.776 T**. Nu există un scor nou calificat. Testarea oficială, generarea și încărcarea rămân dezactivate.

[Rezultate agregate](RESULTS.json) · [Calculul pe ferestre](chair/DERIVATION.md) · [Verificarea sumelor](chair/consolidate.py) · [Test de zero](chair/PROJECTION.md) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Program măsurat la 880 Q

| Etapă VERIFIED | Dus | Retur | Împreună |
|---|---:|---:|---:|
| Extragere din momente | 434.262 | 449.838 | 884.100 |
| Prima coloană cu completare directă | 33.337 | 46.261 | 79.598 |
| Conversie cu ultimul pivot reparat | 43.562 | 49.484 | 93.046 |
| Scanare pe 4.025 de puncte | | | 43.971 |
| Total | 511.161 | 545.583 | **1.100.715** |

[Execuția conectată](receipts/linked30.json) primește un singur registru de 840 de biți. Testul compară cifrele la granița extracției cu un calcul independent și continuă pe aceleași fire. Nu reîncarcă valori între etape. Faza liniară inițială se verifică separat prin cele 840 de contribuții. La intrarea în scanare sunt 3.012 semne HMR restante. La sfârșitul returului rămân zero. Sunt 149.353 de semne pe intrare și 15.293.747.200 de perechi semn–intrare pe lotul ponderat. Cele 13 cazuri adaugă 1.941.589. Faza combinată pe lotul ponderat are SHA-256 `44b195cec8a1419f4e18d2b7782cde7b1c68e2d5178f624bc5d197fc2ce25460`.

[Intrarea mixtă](receipts/triple30.json) a trecut separat cu 222.923 T pentru patru coordonate brute și 31 de cifre primite. Se scad cele 6.308 T ale primelor patru pentru a identifica exact cele **216.615 T** dintre banda naturală și fază, inclusiv revenirea. În execuția din momente, extracția tuturor celor 35 de cifre înlocuiește întregul bloc de 6.308 T.

## Observații despre corectitudine

- [Extragerea uniformă](receipts/source30.json) tratează saltul triplu printr-un pivot temporar egal cu 1, două corecții între trepte și două ajustări pentru cifra înaltă a triplei. Omiterea fiecărei corecții a dat erori detectabile.
- [Fuziunea scalărilor](receipts/fusion30.json) a trecut izolat pe 106.361 de intrări, inclusiv 3.943 de benzi artificiale, cinci cazuri de control și cele 13 cazuri dificile. Aceste grupuri exercită căi diferite și pot avea intrări comune. Lotul ponderat are 102.400 de intrări.
- [Coloana](receipts/sparse30.json) a trecut izolat pe 106.348 de intrări. Am folosit algoritmul de control din [R29](../free_width_arch_29/max_sparse/check.py) și verificarea independentă pe cuvinte din [R29](../free_width_arch_29/max_frontier/check.py). Sumele de control sunt fixate în surse.
- În lotul ponderat nu apare niciun salt triplu. Lotul separat conține două asemenea salturi și exemplul pentru ultimul pivot nul din R29. Blocurile de lungime cinci sau mai mare și singularitățile anterioare ale conversiei rămân deschise. Nu am măsurat memoria clasică a unei emiteri sau scorul oficial.

## Bugete separate la același vârf

| Prag PROJECTED | Total T | De la momente la banda naturală și retur | De la momente la perechea completată și retur |
|---|---:|---:|---:|
| 280 B | 303.519 | 86.904 | 166.502 |
| 285 B | 308.939 | 92.324 | 171.922 |
| 290 B | 314.359 | 97.744 | 177.342 |
| 300 B | 325.198 | 108.583 | 188.181 |

Coloanele sunt alternative. A doua frontieră permite să formăm direct perechea și să eliminăm banda. Plafonul pentru ea presupune menținerea conversiei și scanării de 137.017 T. Dacă păstrăm în plus coloana de 79.598 T, rămân doar 92.324 T pentru întreaga extracție la 285 B. În [numărătoarea pe fiecare treaptă](chair/ledger30.py), chiar eliminarea tuturor celor 615.780 T pentru inversări de serii cu termen constant unu lasă încă 268.320 T la extracție. Un program care plătește un produs de 99 T pe fiecare coeficient ulterior și pe sens consumă deja 117.810 T.

## Testul cubic pentru Chien

**VERIFIED, rezultat algebric separat.** [Șase parități ale cubului](chair/PROJECTION.md) detectează exact zeroul pentru toate cele 4.096 de elemente. Șase este minimul pentru această familie. În modelul care materializează aceste parități separat de scara de fază și are 24 de fire temporare, limita este de 43.363 T. O implementare competitivă trebuie să recupereze informație în interiorul scării de fază, să schimbe granițele de memorie sau să exploateze restricții suplimentare ale locatorilor. Testul nu a fost adăugat în costul traseului conectat.

## Puntea cu extracția din arhivă

**VERIFIED, două operații separate.** Am reprodus [experimentul Neon](neon_bridge/REPORT.md) și am verificat că ambele fișiere JSON coincid octet cu octet. Coloana cu împărțire prin normă costă 78.442 T la 880 Q pe 106.348 de intrări. Cele opt celule Hermite costă 6.472 T la retur la 877 Q pe 102.413 intrări. Aceste măsurători provin din simulări separate, cu partea aritmetică modelată prin primitive și tarifele lor. Reducerile față de traseul de mai sus sunt de 1.156 T și 944 T.

**PROJECTED.** Dacă ambele operații se integrează fără alte costuri, segmentul de 216.615 T ar coborî la 214.515 T. Nu aplicăm această diferență scorului certificat. Folosirea directă a capetelor din #76 cu noile greutăți necesită polinomul multipunct propriu și poate eșua la ponderi impare mici. Martorul cu pivot nul de la greutatea 35 exclude și repararea exclusiv prin testarea mai devreme a opririi.

## Reproducere și limite

În directorul rundei, `./replay.ps1 -CheckOnly` controlează manifestul, sumele, bugetele, legăturile dintre amprente și calculele pe fiecare cifră. `./replay.ps1` adaugă cele două teste scurte. `./replay.ps1 -Full` regenerează rezultatele în memorie și le compară cu JSON-urile. Procesele rulează cu limita de resurse și cu accesul la GPU oprit. Fișierele din runde anterioare se citesc fără modificări.

**CERTIFIED, exclusiv arhiva #76.** 306,231705418 B la 889 Q, cu 0/307.200 erori pe eșantioanele oficiale și 0/512.000 pe cele native. Nicio estimare nouă nu a fost trimisă concursului.
