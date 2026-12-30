<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Pivoții excepționali trec la 889 Q

**VERIFIED, de la intrarea mixtă.** Circuitul la 889 Q costă **312.639 T** până la scanarea celor 4.095 de puncte și înapoi. Am corectat cele opt suporturi care lăsau un fir necurățat. Pentru același contract, prima soluție completă a pivoților avea 322.251 T la 939 Q. Diferența locală este de 9.612 T și 50 Q. O versiune mai lată ajunge la 291.003 T la 917 Q.

**PROJECTED.** La 889 Q, pentru sub 300 B mai încap strict sub **6.008,858 T**. La 285 B lipsesc deja **9.923,535 T** înainte de a produce cele 31 de cifre încă furnizate. Aceasta exclude folosirea segmentului actual ca atare pentru 285 B, în condițiile tarifului de referință. Nu avem un scor nou al decodorului.

[Rezultate](RESULTS.json) · [Demonstrație și implementare](chair/DERIVATION.md) · [Recipise](receipts) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Ce măsoară fiecare test

* **VERIFIED, nucleu.** Fiecare variantă a trecut 103.078 de cazuri de referință, dintre care 102.400 ponderate, 14 istorice și 664 dirijate. Separat, pe 95 de perechi de polinoame am verificat câte 35 de coloane, în total 3.325 de cazuri. Sunt acoperite toate ceasurile cu schimbare de roluri, multiplicități de la 1 la 8, opriri autentice și resturi nule obișnuite. Verificarea include starea de la mijloc, faza, fiecare semn HMR și restabilirea tuturor firelor.
* **VERIFIED, control.** [Programul de trasee](receipts/paths.json) parcurge toate cele 12.870 de trasee admisibile ale înălțimii. Pentru stocarea cu mai multe cuvinte a verificat 371.034 de condiții de zero. Exhaustivitatea se referă la traseele controlului.
* **VERIFIED, regresie conectată.** Am reluat [un martor construit și șapte suporturi identificate pe două loturi](../free_width_arch_12/chair/EXCEPTIONS.md). Cele șapte mostre rețin suportul. Pentru fiecare dintre cele opt cazuri am folosit vectorul din regresia istorică și 12w modificări independente care păstrează suportul. Cele 2.768 de probe au 86.918 apariții de rădăcini. Am comparat rezultatele cu fracții parțiale pe rădăcinile inițiale. [Prima rută](receipts/regression.json), [cea comprimată](receipts/joint_compact.json), [cea în baza Q](receipts/joint_grid.json) și [cea de 889 Q](receipts/joint_narrow.json) produc aceeași fază și inversează complet intrarea.
* **VERIFIED, test ponderat conectat.** În [varianta la 889 Q](receipts/narrow_weighted.json), pe 102.400 de probe din distribuția wₖ², am verificat 419.328.000 de selectoare, 5.031.936.000 de coeficienți binari și 8.154.316.800 de perechi semn HMR–intrare. Zero erori de valoare, fază, selecție sau curățare. [Varianta la 917 Q](receipts/grid_weighted.json) are aceleași amprente pentru intrarea mixtă, ieșirea aritmetică, suporturi, măști și fază. Este același lot de 102.400 de probe. Nu însumăm rulările ca și cum ar fi mostre independente.

## De unde vine reducerea

| Nucleu la aceeași interfață, VERIFIED | Dus T | Retur T | Total T | Vârf Q |
|---|---:|---:|---:|---:|
| [Schimbare de roluri inițială](../free_width_arch_12/neon_regular/REPORT.md) | 93.090 | 91.746 | 184.836 | 939 |
| [Un bit pe treaptă și oprire precalculată](receipts/compact.json) | 86.034 | 87.330 | 173.364 | 917 |
| [Comutări combinate](receipts/merged.json) | 82.362 | 83.658 | 166.020 | 917 |
| [Centrul în baza Q](receipts/grid.json) | 76.146 | 77.442 | **153.588** | 917 |
| [Istoric în cifrele nule](receipts/stack.json) | 93.284 | 94.580 | 187.864 | 889 |
| [Reutilizarea tuturor pozițiilor libere](receipts/queue_fold.json) | 88.644 | 89.940 | 178.584 | 889 |
| [Două cuvinte într-un singur temporar](receipts/two_words.json) | 86.964 | 88.260 | **175.224** | **889** |

În fiecare simulare conectată se adaugă 137.415 T la nucleu. Sunt incluse 5.642 T pentru primele patru cifre, 68.680 T pentru sinteză, 18.048 T pentru cele două transformări de la capete și 45.045 T pentru scanare. Rezolvitorul de 104.476 T din [studiul anterior](../free_width_arch_14/RESULTS.md) nu tratează pivoții nenuli divizibili prin Q. Față de acea versiune, costul funcției corectate crește cu 70.748 T la 889 Q sau cu 49.112 T la 917 Q. Economiile locale din tabel se aplică numai implementărilor cu același domeniu de validitate.

## Ceasurile excepționale consecutive

**VERIFIED, rezultat ulterior reprodus independent.** [Studiul blocului de determinant Q²ᵉ](neon_twostep/REPORT.md) arată că pentru C nenul divizibil exact cu Qᵉ urmează e creșteri și apoi e recuperări. În recuperare, C nu se schimbă și este o unitate modulo Q. Nici o excepție nouă și nicio oprire autentică nu pot urma imediat unei recuperări. O partiție statică în perechi repară numai patru dintre cele opt suporturi, indiferent de paritatea aleasă la aliniere.

[Cele două implementări complete](neon_twostep/receipt.json) costă 159.552 T la 937 Q și 165.096 T la 920 Q în nucleu. Sunt incluse 103.078 de cazuri de referință, 2.768 de coloane la vechile regresii și un lot separat de 1.184 de coloane dirijate. Varianta de 129.529 T la 904 Q trece cele opt regresii, dar are un contraexemplu pe porți la multiplicitatea doi. Nu o includem în bugetul traseelor complete. Am reprodus octet cu octet ambele fișiere JSON ale studiului. [Verificarea prin reconstrucție](../free_width_arch_18/receipts/geometry.json) enumeră istoriile admisibile în modelul polinomial.

## Transportul pe perechi Galois

**VERIFIED, componentă separată la 939 Q.** Am reprodus independent [experimentul Neon](neon_transport/REPORT.md), inclusiv cele două fișiere JSON identice octet cu octet. Pornind din rezolvitorul de 184.836 T, operația cu 48 de fire temporare costă 18.424 T pe trecere și reduce rezolvitorul la 179.924 T. Rutarea covariantă duce costul la 175.660 T în aceeași lățime. Verificarea include 103.078 de cazuri de referință, 3.325 de cazuri dirijate și 2.768 de cazuri de regresie.

Rutarea se suprapune parțial cu R18. [R20](../free_width_arch_20/RESULTS.md) măsoară separat ce se transferă la 889 Q, cu cel mult 24 de fire temporare la trecerea dintre cuvintele joase și înalte.

## Ce lipsește până la scor

Intrarea fizică este formată din patru coeficienți ai seriei de intrare și 31 de cifre q furnizate deja convertite. [Generarea martorilor](chair/regression.py) calculează aceste cifre pe cuvinte. Testul verifică exact circuitul de la această graniță. Trebuie încă realizate pregătirea și retragerea pe porți din cele 70 de momente, selecția coerentă a salturilor de grad la intrare și în sinteză, contabilitatea clasică, controlul de concurs și calificarea integrală.

| Buget rămas în T pentru toate operațiile lipsă, PROJECTED | 889 Q | 917 Q |
|---|---:|---:|
| 300 B | 6.008,858 | 8.482,537 |
| 290 B | −4.612,737 | −1.500,314 |
| 285 B | −9.923,535 | −6.491,739 |

Un număr negativ arată cât trebuie economisit chiar înainte de a include operațiile lipsă. [Calculul](chair/consolidate.py) aplică același factor de penalizare fără erori și presupune că vârful local rămâne vârful global. Următoarea investigație încearcă să elimine fie banda de cifre între extragere și sinteză, fie rezolvarea separată după sinteză.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au produs fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele, toate sumele și domeniile. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` regenerează în memorie și compară toate recipisele, iar `-Members` include contribuțiile marcate ca reproduse. Datele anterioare se citesc fără modificare. Toate simulările folosesc [garda CPU](guard.py).
