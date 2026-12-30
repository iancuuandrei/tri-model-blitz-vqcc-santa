<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Faza direct din D și N

**CERTIFIED din [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md)**. Scor 306,231705418 B, lățime 889 Q, 325.266,923695 T taxate pe execuție. Arhiva raportează zero erori observate pe 307.200 de probe oficiale, 512.000 native și 4.352 istorice. Scorul rundei noi nu a fost măsurat.

**VERIFIED, domeniu local**. Faza se poate exprima printr-o fracție care se simplifică inclusiv pe toate cele 99.582 de probe ponderate cu factori suplimentari. Am construit terminalul reversibil care consumă proiecțiile Z și folosește un singur cuvânt pentru inversă și unul pentru paritate. Pe 32 de proiecții, prețul fizic local a scăzut de la 32.926 la 18.860 T. Producerea coerentă a lui Z din cele 35 de cuvinte ale lui N rămâne deschisă.

**PROJECTED**. La 889 Q și cu aceeași penalizare, înlocuirea conversiei și a scanării, inclusiv restaurarea, are un buget de 126.272,739 T pentru 300 B și 115.651,144 T pentru 290 B. Referința este 132.891,804150 T. Diferența între terminale nu este o economie față de acel bloc. Fără emitere, calificare sau încărcare.

[Agregare](RESULTS.json) · [Demonstrații](chair/DERIVATION.md) · [Stocare și coliziuni](chair/PORT.md) · [Limite](chair/BOUND.md) · [Mandat](BRIEF.md) · [Extindere](EXTENSION.md) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## VERIFIED · Ce a trecut pe datele reale

[Fracția rațională](receipts/domain.json) și [corecția cu 70 de momente](receipts/opening.json) au fost confruntate cu 3.178.965 de valori în punctele active de pe 102.400 de probe ponderate. [Portul testat](receipts/active.json) pornește din D,N la nivel de cuvinte, calculează independent proiecțiile și apoi intră în simularea pe porți cu acele proiecții deja disponibile. Toate cele 3.276.800 de valori intermediare au coincis cu oracolul de suport. Toate cele patru variante au avut zero discrepanțe de fază, semne HMR sau restaurare la interfața lor.

| Proiecții | Terminal inițial T | Pe blocuri T | Q la vârf | Perechi HMR–intrare pe probele ponderate |
|---:|---:|---:|---:|---:|
| 32 | 32.926 | 18.860 | 889 | 82.329.600 |
| 16 | 7.844 | 6.182 | 889 | 43.008.000 |
| 8 | 1.982 | 1.898 | 889 | 23.347.200 |
| 4 | 562 | 562 | 889 | 13.516.800 |

[Testele independente](receipts/grouped.json) cu sarcini alternative acoperă și cele 14 cazuri istorice și 590 dirijate admise. Alte 74 de cazuri dirijate au fost oprite în amonte. Cele 13 fire exterioare rămân ocupate. La mai puține proiecții devine mai scumpă formarea fiecăreia, deci rândurile nu sunt scoruri comparabile pentru întregul circuit.

## Unde s-a pierdut informație și cum o putem recupera

[Construcția](receipts/completion.json) găsește pentru fiecare dimensiune din tabel două cazuri cu același D nativ, aceleași proiecții și aceleași cuvinte păstrate din N, dar N diferit. La opt proiecții s-a pierdut o dimensiune pe un suport chiar în recensământul ponderat. Domeniul exact și cazurile de control sunt descrise în [PORT](chair/PORT.md).

[Două evaluări](receipts/dual.json) rezolvă această coliziune la nivel algebric. Se acumulează contribuția fiecărei jumătăți în cealaltă, se evaluează faza și se reface registrul. Cele 103.012 intrări includ și cele patru perechi de coliziune. La 16 proiecții prețul verificat al celor două evaluări este 12.364 T cu refacerea lui D la mijloc sau 6.812 T cu seria păstrată. Aceste măsurători exclud adunările de pregătire și retragere. Un model care le-ar calcula printr-un strat separat de produse are [1.120 de funcții independente la 32 de proiecții](receipts/span.json) și depășește bugetul la acea dimensiune.

## Consiliu

Am reconfirmat GPT‑6.3 Astra cu setarea max și am reprodus independent cele patru perechi de fișiere de rezultate și predare, octet cu octet. Toate limitele se aplică familiilor precizate în rapoarte.

- [Cartier](max_cartier/REPORT.md). **VERIFIED**. Identitatea trece pe 103.004 intrări. **PROJECTED**. Cea mai ieftină evaluare cu operanzi păstrați ar consuma 50.148 T, dar necesită 9.578 Q. La acest preț încap maximum 1.019 Q pentru 300 B.
- [Grupuri independente de puncte](max_block/REPORT.md). **VERIFIED în modelul de citire Clifford și CCZ**. La 889 Q, limita pentru 16 puncte și funcții auxiliare ale locatorului este 506 T. Normalizarea prin subcorpuri cere cel puțin 33 T pe punct în familia studiată.
- [Schimbarea proiecțiilor](max_shear/REPORT.md). **VERIFIED**. O relație nulă suprimă un rând la h=128. Rămân cel puțin 1.085 de funcții independente în clasa cu grad boolean cel mult șapte pe D monic. Transformarea prin forfecări necesită coeficienți care încă nu sunt calculați pe porți.
- [Ferestre intercalate](max_fold/REPORT.md). **VERIFIED**. Citirea simultană a benzii 35+32 necesită minimum 960 Q în modelul său. **PROJECTED**. La 889 Q, refacerea lui N după fiecare interval aduce un minim de 131.276 T pentru masca respectivă.

[Verificarea arborelui](receipts/tree.json) și [a tuturor orientărilor](receipts/orbits.json) extinde rezultatul despre citirea completă. Sunt 945 de arbori pe șapte frunze marcate și 4.480 de orientări ale separării în arborele complet. Citirea afină a tuturor funcțiilor unei părți la separarea identificată ar cere cel puțin 1.680 de fire. Limita permite continuarea cu evaluări parțiale care intercalează cele două părți.

## Reproducere

Rulează în PowerShell `./replay.ps1` pentru amprente, controale scurte și agregare, `./replay.ps1 -Full` pentru toate testele coordonatorului sau `./replay.ps1 -Members` pentru a include testele Astra. Este necesar g++ pentru cele două verificări clasice native. Codul lucrează exclusiv pe CPU în directorul rundei, sub limită de memorie. Nu citește circuitul arhivat.
