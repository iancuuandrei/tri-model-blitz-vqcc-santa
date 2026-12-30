<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Trei teste pe aritmetica circuitului de referință

**VERIFIED.** Cele trei teste delimitează locurile în care merită schimbată reprezentarea pe mai multe etape. Fiecare rezultat se aplică numai interfeței testate.

- [Produsele aliniate](aligned/REPORT.md). Cele trei variante au trecut pe 102.400 de cazuri ponderate și 14 istorice. Fiecare a verificat 377.293.176 de coeficienți de fază. Niciun defect de valoare, fază sau auxiliare la 889 Q. Pe aceleași panouri, 61.440 T în referință și minimum 64.624 T în variantele măsurate. Costul accesului la intermediare contează.
- [Sinteză](s2_batch/REPORT.md). Cele 1.254 de produse independente costă 52.668 T pe componentele studiate. Pe grilele alternative cu grupuri de ieșiri disjuncte din model, sunt posibile cel mult 14 T economisite. Rămân deschise porțile care alimentează mai multe grupuri și recurențele care schimbă dimensiunea problemei.
- [Nucleu de rang mic](chair/outer.py). Cele 8 coordonate binare independente ale produsului exterior de ordin doi peste GF(4) cer exact 11 AND într-un singur strat pătratic, inclusiv cu forme amestecate și corecții afine. Am enumerat toate cele 10.795 de plane. Niciun produs nenul nu are rest zero modulo spațiul ieșirilor. Un rest nenul apare de cel mult trei ori. Dacă d produse independente acoperă ieșirile, spanul resturilor are dimensiune d−8. De aici d ≤ 3(2^(d−8)−1), imposibil la d între 8 și 10. Un martor cu 11 produse și versiunea de referință au trecut separat toate cele 256 de intrări. Afirmația nu privește adâncimea arbitrară, nici întregul produs la 12 biți.

**PROJECTED.** Nu există o reducere cumulabilă din aceste trei experimente. Recurența nouă, care schimbă ambele rânduri de coeficienți, este separată în [studiul 09](../free_width_arch_09/chair/stieltjes.py). Cele patru sarcini retrase pentru limita de paralelism sunt excluse.

[Snapshot](RESULTS.json) · [Dovezi](receipts/outer.json) · [Verificare locală](replay.ps1) · [Atribuiri](NOTICE)

În PowerShell, `./replay.ps1 -CheckOnly` controlează amprentele, iar `./replay.ps1 -Full` repetă toate cele trei măsurători cu protecțiile de memorie și CPU. Acest director nu emite circuite de concurs.
