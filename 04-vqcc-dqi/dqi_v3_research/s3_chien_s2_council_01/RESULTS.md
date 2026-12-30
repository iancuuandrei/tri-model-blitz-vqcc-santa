<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · S3, Chien și retururile din #76

**Păstrăm #76.** Nicio propunere din această rundă nu atinge 500 T net verificați pe circuit. **CERTIFIED** din arhivă, 306,231705418 miliarde la 889 Q, 325.266,923695 T taxate pe probă și 325.796 T statice. **PROJECTED** la aceeași lățime, pragul de 304,332 miliarde cere peste 2.017,7902 T taxate, iar 300 miliarde cere peste 6.619,0653. Pista independentă Q=876 a fost închisă. Scorurile publice sunt repere furnizate de utilizator. Nu am reverificat clasamentul sau defalcarea circuitului concurent.

Toate cele opt rapoarte sunt predate. Am repetat independent cele trei teste Astra Max și cele cinci Neon Extra, plus zece teste de coordonare și integrare. Fiecare dintre cele 18 comparații a reprodus toate câmpurile deterministe. [Dovada de reproducere](REPLAY.json). [Date consolidate](RESULTS.json) · [Mandat](BRIEF.md) · [Dovezi](chair/OBSTRUCTIONS.md) · [Fuziune locală](chair/BRIDGE.md) · [Manifest](RESEARCH.sha256).

## Rezultatele care schimbă decizia

| Pistă | Rezultat | Implicație |
|---|---|---|
| S3, grad 17 → 15 | **VERIFIED**. Fuziunea locală calculează o celulă Hermite cu o etapă mai devreme, înainte ca părintele să își piardă rapoartele. Două contracții și cele trei prefixe expuse au trecut pe 102.400 de probe ponderate și 14 martori istorici, la vârf local 889 Q. | **PROJECTED**. 2.326 → 2.233 T statice pe subansamblul de la dus. Diferența de 93 T nu este o economie globală măsurată. |
| S3, proiecțiile J | **VERIFIED**. Cele 12 proiecții intermediare pot fi înlocuite prin șapte sume aditive fără un pivot nou. | **PROJECTED**. Programul cu operații separate depășește bugetul optimist cu minimum 930 T, iar alocarea directă ajunge la 901 Q. [Astra](astra_fusion/REPORT.md) |
| S3, noua fază cu urmă duală | **VERIFIED** la interfața izolată. 218 → 158 T statice pe apel, dar vârful este 910 Q. Alternativa în 889 Q costă 225 T. Am retestat independent ambele familii de apeluri în scara terminalului. | La 16 apeluri cele 960 T nominale sunt inaccesibile în programul actual. După zece produse din a doua contracție sunt necesare minimum 30 de fire libere pentru orice ordine în modelul demonstrat. [Neon](neon_walk/REPORT.md) · [Verificarea lățimii](receipts/trace_width.json) |
| S3, interpolare și Hermite | **VERIFIED**. Mutarea simplă a lui q schimbă 204.688 din 204.800 de rânduri la nivelul zero. Inversa Hermite cu normă partajată costă 823 în loc de 810 T pe celulă. | Economisirea a 86 T la normă atrage un produs suplimentar de 99 T. [Neon](neon_cross/REPORT.md) · [Repetare cu coeficienți formali](receipts/jet_signs.json) |
| Chien | **VERIFIED**. Limita în modelul cu 14 acumulatoare XOR și recuperare locală este 277,982 T medii pentru un bit selectat din K, respectiv 293,442 pentru forme pătratice arbitrare în ambele cuvinte. | Plafoanele nu se adună. Identitatea nouă pe 71 de puncte costă suplimentar 769 T pe bloc complet activ în implementarea analizată. [Astra](astra_scan/REPORT.md) |
| S3 și Chien împreună | **VERIFIED**. Cele două treceri mediane ale locatorului și operația de margine au 18.128 T statice în împărțirea pe apeluri. Testul împărțirii directe găsește g₀ nul pe cel puțin un punct de scanare la 67.552 din 102.400 de intrări. | Nu credităm automat 32.160 T. Limitele punctuale presupun scanări locale independente pe domeniul algebric al fiecărei celule. Nu le aplicăm transferurilor neliniare între puncte. [Neon](neon_chien/REPORT.md) |
| S2 la retur | **VERIFIED**. Cele 33 de apeluri costă 338 față de 84 T statice, diferența fiind de 8.382 T statice sau 8.379,930104 T medii. Am observat 128.753 pivoți legali la zero în 3.379.200 de pași. | **PROJECTED**. Scările alternante pot elimina cel mult 478 T înainte de restaurare în familia testată. Norma recalculată cere minimum 15 T în modelul separat de grad doi. [Astra](astra_return/REPORT.md) |
| S1 și normele de la retur | **VERIFIED**. Toate cele 3.379.662 de tranziții S2, inclusiv martorii, confirmă resturile și condițiile de zero. Retragerea indicatorului din S1 trece pe 2²⁴ valori și toate cele trei ramuri accesibile, la vârf local 889 Q. | **PROJECTED**. Șapte apeluri ar economisi 7 T statice, 1,75 T în medie și 42 de măști. Un câștig mic, fără credit global. [Neon](neon_s2/REPORT.md) |
| Q=888 și Q=900 | **VERIFIED**. Indicatorii propuși pentru suprapunere sunt deja disjuncți la vârfurile relevante. Niciuna dintre cele 11 propuneri examinate pentru 900 Q nu îndeplinește și pragul structural de peste 10.000 T. | Un copil cu 24 de fire și încă un cuvânt de 12 peste 865 cere 901 Q. Păstrarea unui singur indicator rămâne nerezolvată global. [Neon](neon_width/REPORT.md) |

## Ce am verificat suplimentar

- [Scara de la intrare](receipts/native.json). Perechile algebrice intermediare și cele reconstruite prin carry și F10 sunt proporționale pe toate intrările, cu scară diferită pe 102.396. Pentru verificările noi de integrare am folosit reprezentarea de la F10. S-au activat 18 schimbări de carry și nicio ramură de escrow nenul.
- [Semnele noii fuziuni](receipts/lowered.json). Sunt 17.205.552 de coeficienți HMR vizibili verificați, fără diferențe. Simularea pe porți acoperă operațiile noi, cu 865 fire externe ocupate și 24 reutilizate. Aritmetica păstrată care nu a fost expandată rămâne acoperită la interfață prin relații pe cuvinte. Nu am verificat un program complet după postprocesare.
- [Combinarea țintelor într-un registru ocupat](receipts/trace_route.json). Pentru cele două familii ale fazei duale am verificat selectarea după măști clasice, transformarea liniară și restaurarea. Inclusiv 907 cazuri fără pivot pe familie. Nu este necesar un registru separat pentru combinație. Cei 45 de auxiliari din programul rapid sunt necesari după această combinare.
- [Corecțiile din xform3](receipts/lift.json). Sunt necesare 20 și 80 de porți în spațiile actuale, chiar după amestecarea celor cinci evaluări. Rezultatul se menține până la două dimensiuni suplimentare cu invarianța precizată în demonstrație. O corecție G izolată de adâncime unu cere cel puțin 18 porți și în afara acestor spații. Nu excludem un nou tensor mixt.
- [Inventarul sursei](receipts/audit.json). Cele 559 intrări din manifest coincid cu arhiva originală. În #76 sunt deja folosite multiplicarea pe șase biți la 15 CCX, inversa pe trei biți la 3 CCX fără ancile, componenta phase17 și apelul de 59 T din returul S3. [Situri arhivate](../audit/intake.json). Identitatea pătratului unei cuadratice publice este liniară pe biți. Nu îi acordăm economie suplimentară.

## Reconcilierea S3

**VERIFIED, T statice după reducerea jeturilor.** Categoriile din tabel sunt disjuncte. Coloanele urmăresc apelurile reale. Costul separat de 18.128 T al trecerilor mediane este o altă secționare a acelorași apeluri.

| Familie | Dus | Retur | Împreună |
|---|---:|---:|---:|
| Servicii de împărțire și restaurare | 12.440 | 13.424 | 25.864 |
| Transformări scalare C și E | 9.324 | 9.324 | 18.648 |
| Cele două rânduri scalare | 1.344 | 1.344 | 2.688 |
| Actualizări simultane pe trei rânduri | 5.520 | 5.520 | 11.040 |
| Interpolare încrucișată | 6.600 | 6.600 | 13.200 |
| Centru și frunză | 2.094 | 2.106 | 4.200 |
| Celule Hermite, inclusiv 0 și urma | 2.445 | 6.480 | 8.925 |
| Margine și scalari exteriori | 2.154 | 2.240 | 4.394 |
| **Total** | **41.921** | **47.038** | **88.959** |

**VERIFIED**, în medie rezultă 41.921 + 47.005,763743 = 88.926,763743 T reconstituite. Chien este reziduul de 43.965,040407 T. Asimetria de retur de 18.949,883288 T pentru ansamblu este o diferență între costuri, nu un fond de economii.

## Praguri

**PROJECTED**, la rata zero observată și același R₀. Tabelul arată cel mai mic număr întreg de T taxate de eliminat din media lui #76 pentru o inegalitate strictă. Pragul separat de construcție rămâne 500 T net verificate. La 900 Q impunem și filtrul structural de peste 10.000 T.

| Q | Sub 304,332 B | Sub 300 B | Sub 299 B | Sub 290 B |
|---:|---:|---:|---:|---:|
| 888 | 1.290 | 5.901 | 6.966 | 16.547 |
| 889 | 2.018 | 6.620 | 7.682 | 17.241 |
| 900 | 9.872 | 14.361 | 15.397 | 24.725 |

## Următorul experiment care merită buget

Aș păstra interfața în care q₀, r₀ și γ sunt încă vii și aș căuta o singură contracție care actualizează simultan capetele mai multor strămoși și ieșirile de jet. Testul decisiv este să se elimine un produs pe ramura în care un cuvânt deja format servește drept control. Extinderea separată a fuziunii pe încă un părinte adaugă cel puțin patru apeluri de 99 T în acea schemă pentru o reducere de numai 168 T a interpolării. O altă direcție admisă de dovezi este plata directă a fazei duale fără a reconstrui X și fără a stoca întregul tensor de 42 de produse. Nu există un câștig atribuit acestor idei.

## Reproducere și limite

În PowerShell 7, din acest director, folosiți [replay.ps1](replay.ps1). Opțiunea -CheckOnly verifică manifestul, arhiva și consistența rapoartelor. Fără opțiuni se execută și testele rapide. Opțiunea -Full regenerează eșantionul local și repetă testele coordonatorului, comparând toate câmpurile deterministe din recipise. Opțiunea -Members include și cele opt scripturi primite, redirecționează ieșirile în tmp/replayed și verifică toate cele 18 amprente canonice din REPLAY.json. Rapoartele originale rămân intacte. Sunt excluse numai cele trei denumiri de câmpuri pentru timp și măsura memoriei de vârf. La repetările independente, maximul observat a fost 194.576.384 de octeți pentru un proces. Directorul tmp conține numai materiale regenerabile și este exclus din manifest.

**CERTIFIED** este rezervat arhivei [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md). Cele 307.200 probe oficiale se suprapun cu primele trei săruri din cele 512.000 native. Cele 4.352 istorice sunt separate. Nu am repetat aceste calificări. Nu s-au construit circuite de competiție, nu s-a folosit GPU și nu s-a trimis nimic către Kaggle. Lucrările noi sunt sub [Apache-2.0](LICENSE), cu [atribuțiile](NOTICE) păstrate.
