<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Patru cifre din intrarea brută și 31 pregătite

**VERIFIED, segment integrat.** Am conectat transformarea primelor patru coordonate t la sinteză, conversie, scanarea tuturor celor 4.095 de puncte și retur. Măsurarea pe același simulator dă **241.891 T la 877 Q**. Cele 31 de cifre superioare se află deja în formatul cerut de sinteză. Calculul lor din momente rămâne deschis.

**PROJECTED.** Pentru un rezultat sub 300 B la 877 Q rămân strict sub **85.536,641 T** pentru întregul rest al circuitului. Pentru 285 B rămân **69.165,259 T**. Aceste limite includ orice corecție pentru excepții, rutarea și curățarea. Niciun scor complet nou nu a fost stabilit.

[Rezultate](RESULTS.json) · [Demonstrație pentru primele patru cifre](chair/FRONT.md) · [Analiza grupării](chair/RANK.md) · [Recipise](receipts) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Două teste cu intrări diferite

[Primul program](chair/jet_four.py) începe cu cele 70 de momente. Execută schimbarea de bază în 177.559 de CX la dus și transformă primele patru coordonate în cifre de 24 biți. Celelalte 31 de coordonate de serie rămân intacte. Verifică o fază și inversează toată transformarea. **VERIFIED.** La 103.732 de intrări am măsurat 2.221 T la dus și 3.421 T la retur. Toate cele 218.355.860 de verificări semn HMR–intrare au trecut. Au fost testate și 63 de ocoliri la poziția 3 și 56 la poziția 4 în lotul sintetic.

[Al doilea program](chair/joint_four.py) pornește cu aceleași patru coordonate t, dar are deja celelalte 31 de cifre scrise în formatul q. Execută fizic transformarea primelor patru, folosește banda întreagă la calculul fazei și restabilește intrarea mixtă. Prima măsurătoare se suprapune cu această simulare.

| Operații în simularea comună, VERIFIED | Dus T | Retur T | Total T |
|---|---:|---:|---:|
| Primele patru cifre | 2.221 | 3.421 | 5.642 |
| Sinteza primei coloane | 29.444 | 39.236 | 68.680 |
| Pregătirea celor două părți drepte | 858 | 858 | 1.716 |
| Rezolvitorul la locul pătratic | 51.590 | 52.886 | 104.476 |
| Ieșirea triunghiulară | 8.166 | 8.166 | 16.332 |
| Scanarea | | | 45.045 |
| **Traseu complet de la intrarea mixtă** | **92.279** | **104.567** | **241.891** |

[Traseul cu numai două coordonate t](../free_width_arch_13/RESULTS.md) primea 33 de cifre pregătite și avea 237.463 T. Diferența de 4.428 T acoperă încă două cifre. Din această diferență nu extrapolăm costul celorlalte 31. Dependența de coeficienții anteriori crește cu poziția.

## Acoperire și excepții

- [Patru măști monomiale](receipts/joint_four.json). **VERIFIED.** Au trecut 102.944 de intrări, inclusiv 102.400 din wₖ², 14 istorice de cercetare și 530 dirijate. Sunt 6.915.777.920 de verificări semn HMR–intrare. La intrarea în scanare mai sunt 2.688 de semne de plătit. Toate sunt corectate la retur.
- [Măști dense independente](receipts/joint_four_dense.json). **VERIFIED.** Pe aceleași 102.400 de probe ponderate, am verificat 419.328.000 de decizii, 5.031.936.000 de coeficienți binari și 6.879.232.000 de perechi semn HMR–intrare. S-au regăsit cele 3.178.965 de incidențe ale suportului. Faza și amprenta suportului coincid cu referința. Zero diferențe de valoare, fază ori auxiliare.
- **Limită la extracție.** [Cele șase cazuri suplimentare de salt](../free_width_arch_13/receipts/distribution.json) apar la poziții mai mari decât patru. Împreună cu cele 134 de cazuri dirijate excluse din traseul mixt, ele au deja o soluție pe cuvinte și [teste pentru blocurile individuale de porți](../free_width_arch_13/chair/CONTROLS.md). Alegerea coerentă între programele de aritmetică nu este integrată.
- **Limită la ieșire.** [Testele negative](../free_width_arch_12/chair/EXCEPTIONS.md) au identificat un fir necurățat când pivotul este nenul și divizibil prin q. Sunt șapte suporturi din testul extins și un martor construit. Rămâne necesară o schimbare reversibilă de roluri sau o altă formulare demonstrată exactă.

## Cele două verificări ulterioare Astra Max

**VERIFIED, pe cuvinte.** Am rerulat cele două programe cu acces de scriere izolat. Pentru fiecare, ambele fișiere `receipt.json` și `handoff.json` s-au reprodus octet cu octet. Cele două contribuții folosesc alte granițe decât simularea cu patru coeficienți inițiali.

* [Gruparea factorilor Euler](max_foldjet/REPORT.md) ajunge la interfața din R13 cu două coordonate brute și 33 de cifre pregătite. A inversat exact cele 103.732 de intrări, inclusiv cele șase cazuri suplimentare cu salt. Amprentele a 102.944 de probe admise de circuit și ale celor 102.400 ponderate coincid cu intrările fizice R13.
* [Eliminarea par–impar](max_ratio/REPORT.md) scrie direct 17 poziții la i=15. Banda coincide pe 102.400 de probe ponderate. Transformarea inversă a refăcut toate cele 103.078 de cazuri de referință. Pentru cele 134 de cazuri dirijate cu salt, ieșirea reprezintă o extensie inversabilă.

**PROJECTED.** Pentru prima metodă, în modelul de 42 T pentru maximum 12 dimensiuni binare noi, păstrarea stărilor de intrare și ieșire în fiecare prefix impune minimum 95.928 T. Când costul transformărilor de prefix nu mai este vizibil, limita condiționată scade la 67.536 T. Pentru a doua metodă, cu 24 de biți citiți, 12 produși și prefixe taxate separat, rezultă 91.392 T pentru toate cifrele, respectiv 90.178 T după creditul de 1.214 T. Excesul față de plafonul de 89.964,641 T pentru R13 la 300 B este 213,359 T în acest model. Aceste limite nu se însumează și nu reprezintă prețuri atinse pe porți.

[Studiul 17](../free_width_arch_17/receipts/hybrid.json) verifică trecerea din momente la interfața efectivă cu patru coordonate brute, cu un program diferit pentru seria normalizată.

## Buget pentru toate operațiile lipsă

| Ținta de scor, PROJECTED | Limită T medie la 877 Q | Disponibil după segmentul măsurat |
|---|---:|---:|
| 300 B | 327.427,641 | 85.536,641 T |
| 290 B | 316.513,386 | 74.622,386 T |
| 285 B | 311.056,259 | 69.165,259 T |
| 280 B | 305.599,132 | 63.708,132 T |
| 275 B | 300.142,004 | 58.251,004 T |

Limitele sunt stricte și rotunjite. Ele presupun vârful de 877 Q pe tot traseul și factorul fără erori al referinței. [Calculul](chair/consolidate.py) pornește din scorul și media taxată din arhivă.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q, 325.266,923695 T taxate pe probă, zero erori în 307.200 de probe oficiale. Pentru cercetarea de aici nu au fost emise fișiere de concurs, nu a rulat verificatorul oficial și nu s-a încărcat nimic.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele, costurile și domeniul. `./replay.ps1` adaugă probe scurte de la momente și de la intrarea mixtă. `./replay.ps1 -Full` repetă simulările și compară exact recipisele. `-Members` include contribuțiile marcate ca reproduse. Datele generate de [studiul 13](../free_width_arch_13/RESULTS.md) și sursele anterioare sunt citite fără modificare.
