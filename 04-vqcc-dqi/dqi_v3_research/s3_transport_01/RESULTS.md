<!-- SPDX-License-Identifier: Apache-2.0 -->
# Calculul simultan al interpolărilor și faza de retur

**CERTIFIED din [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md)**. Scor 306,231705418 B la 889 Q. Media este 325.266,923695 T taxate pe execuție. Arhiva raportează zero erori observate pe 307.200 de probe oficiale, 512.000 native și 4.352 istorice. S3 are 88.959 T statice și 88.926,763743 T medii atribuite.

**VERIFIED local**. O singură coloană poate folosi celula finală cu un nivel mai devreme și economisi 93 T statice în comparația cu etapa din #76. Cele două rânduri și returul au fost testate împreună. [Varianta veche](../s3_chien_s2_council_01/chair/BRIDGE.md) conținea deja această economie la dus. Noul rezultat verifică în plus revenirea și selecțiile multiple. Nu se cumulează.

**PROJECTED**. La aceeași lățime, chiar înlocuirea fiecărei interpolări prin limita de rang pentru ambele rânduri permite cel mult 6.456 T în familia analizată. Pentru 300 B trebuie peste 6.619,065 T. Aceasta justifică studiul [fazei direct din D,N](../phase_direct_01/BRIEF.md). Nicio economie globală nouă nu a fost certificată. Fără emitere, calificare sau încărcare.

[Date consolidate](RESULTS.json) · [Consiliu](COUNCIL.json) · [Verificarea bilanțului](chair/consolidate.py) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## VERIFIED · De la informația minimă la porți

- [Demonstrația de rang](chair/DERIVATION.md) identifică întregul nucleu. Cele 11 observații au rang zece pe toate cele 103.004 intrări admise în amonte. Fiecare coordonată fixă eliminată pierde rang pe 16…32 de probe ponderate. Există și un exemplu sintetic la intrarea S3, cu pivoți regulați, în care rangul scade la cinci. Pentru toată această familie, păstrarea observațiilor necesită un supliment de exact cinci cuvinte pe rând în cazul cel mai rău.
- [Distribuirea liniară](receipts/fan.json) livrează și ultimul cuvânt necesar fără T suplimentare, prin XOR în registre ocupate. [Codificarea reversibilă](receipts/select.json) folosește în schimb zece cuvinte pe rând, cu selecție coerentă a factorului nenul. Costă 3.387 T pe ambele sensuri.
- [Calculul comun](receipts/fused.json) adaugă și proiecțiile celor trei produse B. Programele din primele două rânduri ale tabelului au aceleași intrări, aceleași ieșiri intermediare și același retur. Versiunea în lanț schimbă reprezentarea coeficienților la mijloc.

| Bloc testat la 889 Q | Dus T | Retur T | Total T | Perechi semn HMR–intrare |
|---|---:|---:|---:|---:|
| Codificare și proiecții separate | 1.752 | 2.823 | 4.575 | 120.205.668 |
| Calcul comun, coeficienți restabiliți imediat | 1.164 | 2.304 | 3.468 | 100.737.912 |
| Calcul comun, coeficienți în lanț | 1.020 | 2.160 | 3.180 | 100.737.912 |

[Simularea](chair/fused34.py) verifică valorile, fiecare semn de măsurare, proba de fază și restabilirea tuturor firelor. Au trecut 102.400 de probe ponderate, 14 istorice și 590 dirijate. Alte 74 de cazuri dirijate sunt respinse anterior în S1. Un lot separat cu 102.400 de intrări sintetice acoperă toate cele opt tipare de anulare a numitorilor. Fără protecție s-ar pierde informație în 89.600 dintre aceste cazuri.

**PROJECTED**. Câștigul local de 1.107 T este între două implementări ale noii reprezentări. La înlocuirea directă a celor trei produse din estimarea R33, chiar cu restul stocării gratuit, rămân de recuperat 1.488 T cu refacere imediată sau 1.200 T în lanț pentru a egala subansamblul din #76.

## Consiliu și limite

Am reprodus independent, octet cu octet, ambele perechi de fișiere de rezultate și predare. Am confirmat modelul executat GPT‑6.3 Astra, setarea max.

- [Coloane și celule](max_inplace/REPORT.md). **VERIFIED**. Blocul schimbat trece de la 5.151 la 5.058 T statice. S-au testat pe porți patru selecții de coloane, inclusiv toate cele șapte, care împreună adaugă 3.963 T. **PROJECTED**. Dintre cele 128 de selecții numai coloana 1 reduce costul în această schemă.
- [Legătura S2–S3](max_seam/REPORT.md). **VERIFIED pe cuvinte**. Au trecut 824.032 de comparații de bloc. La opt intrări dirijate, convenția nativă la pivot nul nu reface toate capetele inițiale. **PROJECTED**. Cu produse scalare separate de 42 T și servicii de pivot native, cel mai bun dintre cele opt blocuri adaugă minimum 656 T. Nu există verificare pe porți a acestei intervenții.
- [Limita pentru contracții comune](chair/BOUND.md). **VERIFIED matematic** pentru un strat de porți AND cu operanzi amestecați și ieșiri liniare. Limita se aplică pe întregul domeniu local. **PROJECTED**. La costurile de integrare specificate, scorul minim condiționat este 300,153522405 B. Nu este un scor măsurat sau o bornă pentru alte arhitecturi.

## Reproducere

În PowerShell, din acest director, folosește `./replay.ps1` pentru amprente, controale scurte și agregare, `./replay.ps1 -Full` pentru toate testele coordonatorului sau `./replay.ps1 -Members` pentru acestea și cele două teste Astra. Rezultatele reproduse ale membrilor sunt redirecționate în tmp. Scripturile folosesc CPU, un singur fir pe proces, buget de memorie și nu citesc circuitul de concurs.
