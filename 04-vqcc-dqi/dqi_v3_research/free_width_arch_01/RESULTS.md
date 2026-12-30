<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Arhitecturi cu lățime variabilă, runda 01

**Rundă încheiată.** Am reprodus independent toate cele opt investigații, trei GPT-6.3 Astra Max și cinci Gemini 4 Neon Extra. [Sinteză și demonstrația circuitului comun](chair/COUNCIL_FINAL.md) · [Registrul investigațiilor](COUNCIL.json) · [Prima asamblare](chair/ASSEMBLY.md).

**CERTIFIED, exclusiv arhiva [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 miliarde la 889 Q, 325.266,923695 T taxate pe probă, 325.796 T statice, zero erori în 307.200 de probe oficiale. Cele trei săruri oficiale se suprapun cu primele trei din cele cinci native. Nu am reluat calificarea. Ținta acestei runde este strict sub 300 miliarde. Economie globală verificată până acum, zero.

## Rezultatul asamblării finale

**VERIFIED, circuit izolat.** Am conectat transformarea Möbius a copilului drept la o reprezentare comună pentru tăieturile 17 și 18. Costul este de 30.162 T pe sens, 60.324 T în total, la 889 Q. Față de programul experimental Neon specializat la gradul 18, reducerea este de 37.116 T după ambele rotații. #76 folosește alt algoritm și nu primește această reducere.

Cele 102.400 de probe ponderate și 14 istorice au trecut, împreună cu 325 de cazuri dirijate. Am verificat 1.405.469.520 de semne HMR individuale. Pentru alte 339 de cazuri dirijate cu grad mai mic am verificat alinierea pe porți și transformarea pe cuvinte. Circuitul comun primește bitul de tăietură, numitorul, cofactorul și reziduul deja formate. [Nucleu](receipts/twin.json) · [Aliniere și circuit](receipts/align.json).

**PROJECTED.** Chiar cu prețurile optimiste M1 la copii, cel mai bun punct din [cele 262 de lățimi](receipts/council.csv) pentru noul program cu tăietura 18 este 334,963 miliarde la 889 Q. Valoarea 298,494 miliarde a modelului M1 separat cere acces gratuit la registre deja suprascrise. Nu avem un candidat pentru build. [Calculul global](receipts/council.json).

## Rezultatele de bază

- **VERIFIED pe cuvinte.** Transformarea directă primește doar cele 70 de momente. Produce locatorul monic și interpolantul valorilor x·eₓ, apoi reface toate cele 70 de momente, fără a primi pozițiile sau gradul. Au trecut 102.400 de probe din distribuția wₖ² și 14 martori istorici. Aceeași transformare a trecut pe 631 de cazuri dirijate. Am comparat ieșirea scanării cu #76 după ajustarea factorului public. [Deducție și demonstrație](chair/DERIVARE.md) · [Rezultate](receipts/direct.json).
- **VERIFIED, structură.** Sistemul de 35 de coordonate se reduce printr-o schimbare triunghiulară de bază la un scalar și două sisteme cu aceeași matrice Hankel de ordin 17. Ambele rezolvări complete sunt verificate prin referință algebrică. Pe porți, cele patru treceri ale bazei și refacerile lor costă împreună 31.584 T și încap în 840 de fire. [Registru](receipts/chart.json).
- **VERIFIED, blocuri reversibile izolate.** Primul pivot comun costă 622 T pe direcție, 92 de auxiliari, cu 90.254.496 de coeficienți HMR verificați inclusiv pe cazurile construite. Frunza Padé consumă 130 T pe direcție și 43 de auxiliari. Un pivot fără niciun pas disponibil trebuie să fie preluat de alt bloc. [Pivot](receipts/pivot.json) · [Frunză](receipts/leaf.json).
- **VERIFIED, controlul gradului.** 731 de probe au cel puțin un salt la locator, 409 la etapa de urmă și două la ambele. Alegerea tăieturii anterioare elimină toate cele 38 de eșecuri la grad 18 din vechiul test R7. Pe 154 dintre cele 631 de cazuri dirijate, această alegere nu produce progres. [Alegerea tăieturii și verificarea inversei](receipts/lifting.json).
- **VERIFIED, convenția Chien.** Cele patru conversii de măști dau aceeași fază pe toate cele 4.026 de puncte active, cu același criteriu de mască nulă. Sunt transformări liniare clasice. [Verificări pe baze de biți](receipts/scan.json).

## Prima asamblare

**VERIFIED.** Rezolvarea Hankel a fost conectată la intrarea monică și la ieșirea pregătită pentru scanare, cu refacerea integrală a celor 840 de fire de date și a celor 96 de auxiliare. Pentru D și primele 35 de momente, costul dus și întors este 4.075.674 T. Au trecut cele 102.414 cazuri locale, cu 24.928.386.912 verificări individuale ale semnelor HMR. [Test](receipts/splice.json) · [Demonstrație, prețuri și limite](chair/ASSEMBLY.md). Eliminarea a 14.706 T între cele două prototipuri nu reduce scorul lui #76. Circuitul cu enumerarea tuturor tranzițiilor este exclus pentru cost.

## Legătura dintre Padé și S3

**VERIFIED, algebră.** Am reconstruit locatorul din 34 de momente și două cuvinte folosind exact perechea numitor–cofactor din front. Am verificat cele patru coloane ale lui S3 pe toate cele 102.414 intrări locale. Amprenta K₇₆ în convenția nativă este identică. Noua completare restituie aceeași fază la nivelul valorilor ponderate de pe suport, sub conversia publică U. [Deducție și limite](chair/ASSEMBLY.md) · [Verificări de congruență](receipts/cross.json).

**VERIFIED pe porți.** Pentru 90.091 de intrări, completarea inițială Xᵃ are rădăcini multiple. Am realizat [conversia reversibilă completă](receipts/bridge.json) spre factori fără rădăcini multiple cu 8.332 T dus și întors la 887 Q, fără intrare de grad. Într-o altă implementare, [pregătirea și ștergerea biților de grad](receipts/flags.json) însumează 310 T în două blocuri izolate. Obținerea și menținerea acestor biți pe durata fuziunii rămân de tarifat.

**VERIFIED, alternativă cu cinci biți disponibili.** O nouă familie de 36 de polinoame este pregătită cu 29 CX pe sens, 0 T pentru această operație. [Căutarea și porțile](receipts/seed.json) · [Introducerea în recurență și proba de retur pe cuvinte](receipts/seeded.json). Familia are alți factori decât varianta de 310 T. Costurile și avantajele lor nu se pot combina.

**PROJECTED.** Chiar cu completarea gratuită, programul Padé cu operații separate cere 225.076 T la 906 Q. Bugetul este sub 173.910,157 T. Următoarea direcție propusă este unirea actualizării reziduului cu recurența copilului drept. [Rezultate pe modele](chair/ASSEMBLY.md).

## Criteriul de selecție

**PROJECTED**, cu zero erori și etapele rămase la mediile din arhivă. Tabelul arată câte T întregi pot fi consumate de întreaga înlocuire, inclusiv returul. [Toate cele 262 de lățimi](receipts/width.csv).

| Q global | Doar S3 | S → D,N, apoi S3 din #76 | S → D,K direct |
|---:|---:|---:|---:|
| 889 | 82.307 | 185.756 | 274.682 |
| 913 | 65.775 | 169.223 | 258.150 |
| 924 | 58.624 | 162.073 | 251.000 |
| 960 | 36.917 | 140.365 | 229.292 |
| 1.008 | 11.512 | 114.960 | 203.887 |

**PROJECTED, programe eliminate.** Varianta S3 prin momente Bézout depășește bugetul chiar înaintea împachetării. Pentru frontul Padé am optimizat împărțirile și păstrarea cofactorilor la toate lățimile. La 889 Q, 295,620 B fără costul real al frunzelor devine 301,420 B după includerea lor și 303,318 B după rezervarea spațiului, cu alte operații încă neprețuite. În intervalul 920…1.150, minimul modelului respectiv este 314,338 B. Aceste calcule privesc programele descrise. Nu sunt limite universale. [Prețuri și ipoteze](chair/COST.md) · [Tabelul dinamic](receipts/screen.csv).

**Testul de asamblare.** Frontul și noul S3 dau aparent 297,572 B dacă lăsăm deoparte conversiile. Am executat explicit porțile de la frontierele lor pe cele 102.414 exemple. Ele costă 17.046 T suplimentare, la vârf local 840 Q. Modelul ajunge la 313,621 B. Chiar ipoteza în care eliminăm complet 14.280 T de normalizare dă 300,176 B. [Comparația](receipts/joint.json). Această ipoteză nu reprezintă un câștig măsurat.

## Reproducere

În PowerShell 7 din directorul rundei, [replay.ps1](replay.ps1) cu opțiunea -CheckOnly validează manifestele și comparațiile numerice. -Full regenerează eșantionul și repetă experimentele de coordonare, inclusiv amprentele ieșirilor, excluzând din comparație doar RSS. -Members include predările marcate ca reproduse. Datele mari ale testelor se află în tmp, în afara manifestului. Dependențele locale anterioare sunt citite din același spațiu de cercetare.

Au fost repetate 20 de rezultate proprii, cu toate câmpurile deterministe identice și vârf observat sub 249 MB pe proces la aceste repetări. Reproducerile independente ale celor opt predări au rămas sub 286 MB pe proces. Testele folosesc CPU, fără GPU. Nu s-au deschis sau emis fișiere KMB, nu s-a rulat verificatorul oficial, nu a fost încărcat nimic pe Kaggle. [Rezultate structurate](RESULTS.json) · [Manifest](RESEARCH.sha256) · [Licență](LICENSE) · [Atribuții](NOTICE).
