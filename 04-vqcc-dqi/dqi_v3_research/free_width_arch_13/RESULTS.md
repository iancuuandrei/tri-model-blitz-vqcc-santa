<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Prima coloană directă la un singur loc pătratic

**VERIFIED, circuit parțial.** De la două coordonate ale seriei inițiale și 33 de cifre de bandă pregătite, simularea comună consumă **237.463 T la 877 Q**. Sunt incluse primele două cifre calculate pe porți, sinteza lui D*,A*, rezolvarea ponderilor, toate cele 4.095 de puncte și întoarcerea până la intrarea mixtă. Toate cele 102.400 de probe din wₖ² au trecut verificarea fiecărui bit al erorilor originale la scanare și a fiecărui semn HMR.

**PROJECTED.** Pentru un rezultat sub 300 B la acest vârf rămân strict sub **89.964,641 T** pentru restul circuitului. Sub 285 B rămân **73.593,259 T**. Transformarea celor 33 de coordonate superioare în cifre, controlul salturilor și pivoții excepționali nu sunt tarifate complet. Nu există un scor nou al întregului decodor.

[Rezultate structurate](RESULTS.json) · [Derivare](chair/TAPE.md) · [Intrare și salturi](chair/CONTROLS.md) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Ce am eliminat

Schimbăm ordinea blocurilor obținute prin interpolare la q=X²+X+2048. Sinteza livrează direct prima coloană a produsului de matrici. Ea conține un numărător cu factorul public q³⁵ pe rădăcinile nenule. Folosim la fiecare punct inversa factorului, printr-o transformare liniară. Astfel evităm etapa separată de inversare modulară a cofactorului. [Calculul numeric](chair/placed.py) pornește din momente. [Verificarea prin seria de la punctul conjugat](chair/odd.py) reconstruiește momentele din cele două polinoame.

| Porți, VERIFIED | Dus T | Retur T | Total T |
|---|---:|---:|---:|
| [Primele două cifre](receipts/head.json) | 529 | 685 | 1.214 |
| [Sinteză directă](receipts/first_column.json) | 29.444 | 39.236 | 68.680 |
| Cadru de intrare | 858 | 858 | 1.716 |
| [Rezolvitor cu semne amânate](../free_width_arch_12/chair/deferred.py) | 51.590 | 52.886 | 104.476 |
| Cadru de ieșire | 8.166 | 8.166 | 16.332 |
| Scanare | | | 45.045 |
| [Traseu mixt măsurat](receipts/mixed.json) | **90.587** | **101.831** | **237.463** |

Totalul reprezintă o singură simulare continuă. La intrarea în scanare rămân 72+816+1.632=2.520 de semne de plătit. Cele 840 de fire inițiale și toate auxiliarele revin exact. T numără CCX și CCZ în simulatorul izolat.

Dacă toate cele 35 de cifre sunt furnizate, [traseul mai scurt](receipts/twisted.json) costă 236.249 T la 877 Q. La [intrarea anterioară](../free_width_arch_12/RESULTS.md), traseul de la bandă avea 259.704 T la 879 Q. Diferența locală este de 23.455 T. Cele două benzi se calculează în moduri diferite și această diferență nu reprezintă o economie netă din scor.

## Ce a fost testat

- **VERIFIED, de la momente.** [Primele două cifre fizice](chair/head.py) utilizează o schimbare de bază pe toate cele 70 de cuvinte și recuperează intrarea brută după o fază de test. S-au verificat 103.732 de intrări și 50.206.288 de perechi semn HMR–intrare. Cele 66 de cuvinte de sus rămân în coordonate de serie. În [circuitul mixt](chair/mixed.py) aceste 66 de cuvinte trebuie deja furnizate în reprezentarea de bandă.
- **VERIFIED, traseul mixt.** Patru măști monomiale acoperă 102.944 de cazuri, dintre care 102.400 ponderate, 14 istorice de cercetare și 530 dirijate. Sunt 6.748.905.696 de verificări semn HMR–intrare. [Măștile dense](receipts/mixed_dense.json) refolosesc exclusiv cele 102.400 ponderate, cu 419.328.000 de decizii, 5.031.936.000 de coeficienți binari și 6.713.241.600 de perechi semn–intrare. Nicio diferență detectată. Amprenta fazei dense coincide cu cea de la [studiul 12](../free_width_arch_12/receipts/deferred_dense.json).
- **VERIFIED, pe cuvinte.** [Recurența generalizată](receipts/odd.json) tratează toate cele 103.078 de cazuri de referință. A tratat și 648 de intrări sintetice cu salturi impare de la 1 la 35 și cele șase cazuri suplimentare de mai jos. Inversa identifică blocurile direct din rândul secund.
- **VERIFIED, separat pe porți.** [Blocurile cu salt](receipts/blocks.json) au trecut 1.168 de vizite în 289 de configurații diferite. La r=32, h=3, avem 3.660 T la 876 Q, inclusiv revenirea. Acest bloc a trecut și pe 102.400 de cozi cu salt impus. [Recodarea cu un singur bit de stare](receipts/stream.json) pentru blocuri de lungime 1 și 3 a trecut 135.768 de cazuri la 865 Q. Adăugată separat, ar costa 7.928 T. Aceste măsurători nu includ selecția coerentă a aritmeticii și nu intră în totalul de 237.463 T.

## Cum reducem memoria necesară la intrare

**VERIFIED, pe cuvinte.** [Filtrul de trei cifre](max_tape/REPORT.md) păstrează o singură coadă și două polinoame cu simetrie la conjugare. Starea de la granițele blocurilor încape în 71 de cuvinte. Banda coincide pe toate cele 102.400 de probe ponderate. Toate cele 103.078 de intrări au fost refăcute. La cele 134 cu salt, extensia conservă datele de după separator pentru retur. Acele 134 de ieșiri nu sunt benzi de sinteză validate.

**VERIFIED, pe porți.** Pentru varianta locală de trei cifre s-au măsurat 1.064 T la dus și 1.442 T la retur la 877 Q pe 103.078 de cazuri. Extensia la pivot nul poate folosi o altă reprezentare a restului. **PROJECTED.** În modelul de rang al filtrului complet, materializarea produsului intermediar cere cel puțin 93.660 T cu 25 de fire de lucru. La tratarea transformării ca o singură trecere, valoarea de 71.484 T este o limită inferioară fără auxiliare păstrate. Prețurile nu se adună cu cele ale circuitului mixt. [Studiul 14](../free_width_arch_14/RESULTS.md) conectează direct patru cifre și măsoară separat ce rămâne din intrare.

## Unde mai există risc de eroare

1. **Intrarea.** În [lotul independent](receipts/distribution.json), șase dintre cele 1.024.000 de intrări cu etichete și valori ale erorilor au necesitat un salt de trei grade. Cele șase poziții de început sunt 9, 12, 8, 30, 25 și 14, numerotate de la 1. Toate au fost refăcute pe cuvinte. Aritmetica simplă a circuitului comun exclude și 134 din 664 de cazuri dirijate.
2. **Rezolvitorul de ieșire.** [Studiul 12](../free_width_arch_12/chair/EXCEPTIONS.md) a găsit șapte pivoți excepționali la 6.144.000 de suporturi și a construit martori pentru toate cele 2.048 de constante de urmă unu. Schimbarea numărătorului nu înlătură problema, care depinde de locator. Primul milion de suporturi folosit aici face parte din testul anterior. Ratele nu se adună.
3. **Calificarea.** Rămân de contorizat global toate instrucțiunile, controlul clasic și costul taxat. Nicio probă de cercetare nu se numără drept probă oficială.

## Buget strict rămas la 877 Q

| Scor urmărit, PROJECTED | De la toate cele 35 de cifre furnizate | Cu primele două cifre deja calculate pe porți |
|---|---:|---:|
| 300 B | 91.178,641 T | 89.964,641 T |
| 290 B | 80.264,386 T | 79.050,386 T |
| 285 B | 74.807,259 T | 73.593,259 T |
| 280 B | 69.350,132 T | 68.136,132 T |
| 275 B | 63.893,004 T | 62.679,004 T |

Limitele sunt rotunjite. Calculul presupune vârful de 877 Q pe tot ansamblul și factorul fără erori al referinței. [Programul de consolidare](chair/consolidate.py) recalculează valorile direct din fracția de scor a arhivei.

**CERTIFIED, exclusiv arhiva [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q, 325.266,923695 T taxate pe probă și zero erori la 307.200 de probe oficiale. Nu s-au construit fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a încărcat nimic.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele, costurile și domeniul. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` regenerează datele temporare și compară toate recipisele, iar `-Members` include contribuțiile marcate ca reproduse. Datele de referință ale studiilor anterioare sunt citite fără modificare.
