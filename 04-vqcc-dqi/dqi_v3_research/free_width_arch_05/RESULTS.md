<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 05 · Numitorii succesivi

**CERTIFIED · 306,231705418 B, Q=889.** [Arhiva #76](../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne singurul rezultat certificat. Are 325.266,923695 T/shot, 325.796 T statice, zero erori în 307.200 de probe oficiale, 512.000 native și 4.352 istorice. Aceste rezultate sunt citate din arhivă. Nu am reverificat circuitul oficial în această rundă.

**Decizie.** Am obținut o recurență reversibilă care pornește din momentele brute, o implementare pe porți a primelor șapte grade și o măsurătoare care schimbă concluzia pentru 290 B. Estimarea de **289,474 B** cu cinci grade legate folosea un preț prea mic pentru legătura 5→7 din implementarea testată. După măsurare, aceeași convenție dă **295,129 B PROJECTED**. Celelalte 14 legături rămân de construit. Nu există un scor nou sau o economie netă verificată pe întregul circuit.

[Derivarea matematică](chair/DERIVARE.md) · [Rezultate structurate](RESULTS.json) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256)

## 1. Descoperirea

Pentru doi numitori consecutivi d,q și reziduul e folosim C=(1+z²qe)/d și H=eC. Dacă h este gradul următorului salt, U=e/z^(h−1) și f multiplicatorul de pas, atunci

    z^(2h) H′ = H + z^(h−1) f U².

În caracteristica doi, pătratul este liniar pe biți. Același f actualizează atât numitorii, cât și perechile din reziduu. La început d=1, q=0 și H este deja vectorul S al momentelor. Putem porni direct de la gradul zero și putem evita conversia separată a intrării la gradul 18. Pentru ferestrele de două sau patru poziții, identitatea de grup din [secțiunea 3](chair/DERIVARE.md) elimină vechiul numitor din proiecția finală. Obținerea coeficienților matricei de transfer are în continuare cost.

## 2. Ce s-a verificat

| Domeniu | Rezultat VERIFIED | Limită |
|---|---|---|
| [Toate cele 35 de grade pe cuvinte](receipts/raw35.json) | 102.400 de intrări ponderate, 14 istorice și 664 dirijate. Zero diferențe la ieșire și întoarcere. | Temporarele matematice și alegerea gradului se fac clasic. |
| [Circuitul 0→7](receipts/seven_rows.json) | 9.927 T pe sens, 889 Q, 278.310.600 verificări de semne HMR. | 102.224 dintre probele ponderate activează cele șapte trepte. Controlul este furnizat. |
| [Cele 35 de rânduri în segmente separate](receipts/absorbing.json) | Control comun verificat pe 101.669 de probe ponderate fără salturi, inclusiv 98.875 de terminări timpurii. Peste un miliard de verificări HMR. | Testul cu acest control folosește un prefix legat de cinci grade și 15 legături furnizate de referința matematică. |
| [Proiecții pe parități](receipts/parity.json) | 420, 1.260 și 1.596 T pe paritate și sens la gradele 5, 25 și 33, în 889 Q. | O paritate veche este dată pe porturile de intrare. Costul aducerii ei nu este inclus. |

În testele centrale de porți s-au verificat **2.996.477.460 perechi semn HMR și intrare** în 56 de teste locale, fără diferențe de valoare, fază sau restaurare. Loturile și variantele se suprapun. Cifra nu reprezintă execuții oficiale independente. S-au verificat toate cele 731 de probe ponderate cu salturi în algoritmul pe cuvinte. Testul de porți cu un control comun le păstrează pe ramura oprită. Mai trebuie construită ruta lor fizică.

## 3. Prețul legăturilor

Am păstrat aceleași tarife pentru etapele din afara părții frontale. Din vechiul calcul au fost înlocuiți o singură dată cei 94.896 T asociați părții stângi și conversiilor. Niciuna dintre diferențele locale de mai jos nu se scade direct din #76. Toate scorurile din tabel sunt PROJECTED.

| Ipoteze la 889 Q | T pentru partea frontală, ambele sensuri | B |
|---|---:|---:|
| Cinci grade legate, costul operațiilor pe cuvinte, acces estimat și 15 schimbări de mască | 173.766 | 288,712 |
| Cinci grade legate, prețuri de porți pentru proiecții, acces estimat și control comun | 174.576 | 289,474 |
| Cinci grade legate, aceleași proiecții și acces, plus 15 schimbări de mască | 176.646 | 291,423 |
| Șapte grade legate, celelalte 14 legături cu momente vechi furnizate gratuit | 167.814 | 283,108 |
| **Șapte grade legate, acces estimat la celelalte 14, control comun** | **180.582** | **295,129** |
| Șapte grade legate, același acces și 14 schimbări de mască | 182.514 | 296,948 |

[Calculul pentru cinci grade](receipts/ledger.json) și [recalcularea pentru șapte](receipts/stress.json) permit urmărirea fiecărei înlocuiri. Sunt incluse 6.084 T estimate pentru capete. În scenariile cu acces estimat am folosit convenția veche de 1 T pe bit de rang peste 888, pentru fiecare sens. Aceasta este o ipoteză de sensibilitate. **Nu am realizat o operație care recuperează un bit cu acel preț.** În varianta cu acces gratuit costul momentelor vechi a fost eliminat deliberat pentru a vedea câtă marjă ar putea exista. Costul obținerii controalelor, al salturilor, al lățimii globale și al interfeței finale cu S3 nu este închis.

### Testul care a schimbat verdictul

- [Primele cinci grade](receipts/five_rows.json) costă 4.281 T pe sens. Cele două rânduri suplimentare, fără legătura nouă, costă 1.485 T pe sens.
- Circuitul legat până la 7 costă 9.927 T pe sens. Diferența izolată este **4.161 T pe sens**, față de 1.158 T în estimarea cu acces.
- Diferența dus–întors este 6.006 T. Ca să coborâm sub 290 B cu celelalte ipoteze neschimbate, legătura 5→7 ar trebui să coste cel mult **1.437 T pe sens**. Acest preț ar consuma practic toată marja disponibilă.
- [Martorii de rang](receipts/project35.json) dau la gradul 5 rangul 984 pentru starea cu inversă și prefixul de momente. La gradele 25 și 33 rangul ajunge la 1.464 și 1.656. Chiar și numai cele patru corecții împreună cu starea și inversa au rang 912. Este exclusă citirea afină simultană în 889 Q, rămân deschise operațiile neliniare sau succesive.

Cu 7 grade legate sunt disponibili sub 82.958,055 T pentru celelalte 14 legături și toate operațiile lipsă la pragul 300 B. Pentru 290 B sunt disponibili sub 72.336,459 T. În scenariul de 295,129 B, rămân doar 5.174,054 T până la 300 B și lipsesc cel puțin 5.448 T pentru 290 B. Nici măcar primul prag nu este garantat.

## 4. Ce a adus consiliul

Toate cele șase contribuții au fost cerute pe GPT‑6.3 Astra Max și au fost reproduse local. Rapoartele sunt ipoteze sau probe în domeniul indicat de fiecare.

- [Continuant](astra_continuant/REPORT.md) a obținut o identitate simetrică din două rânduri vii. În modelul de programe raționale locale separate pentru vechile opt legături, martorii de derivate dau 171 de produse pe sens. Limita nu acoperă orice circuit peste câmpul finit.
- [Hankel](astra_hankel/REPORT.md) și [parități](astra_jet/REPORT.md) au identificat separat seria H, inclusiv limitele de 150 de produse pentru corecții și 176 pentru numărătorii întregi în familia biliniară studiată. Noua reprezentare păstrează direct H între avansuri.
- [Interpolare comună](astra_joint/REPORT.md) a delimitat separarea obligatorie a produselor în modelul în care ambele rezultate se recuperează la fiecare rând. Rezultatul nu exclude deplasarea unui calcul în timp.
- [Patru coeficienți](astra_feedback/REPORT.md) a măsurat 636 T pe sens în loc de 660 T la partea omogenă a vechii legături 18→25→27. Producerea separată a corecției și activării depășește bugetul.
- [Control și oprire](astra_cuts/REPORT.md) a arătat cum trece inversa printr-o oprire cu reziduu nul. Am extins testul la toate rândurile noi în segmente și am păstrat separat domeniul cu salturi.

## 5. Următoarea problemă concretă

Obiectivul imediat este să producem direct cele două proiecții la 5→7 din rândurile încă vii, fără să refacem întregul prefix. Un test trebuie să aibă aceleași porturi și aceeași ieșire ca [seven_rows.py](chair/seven_rows.py). Pragul total pentru acest prefix este 4.281+1.485+1.437=7.203 T pe sens, cu lățime de cel mult 889 Q și cu plata tuturor semnelor. Chiar și reușita la acest test trebuie urmată de celelalte legături, salturi și interfața S3.

## 6. Reproducere

[Scriptul PowerShell](replay.ps1) verifică manifestul și compară registrele. Opțiunea `-CheckOnly` controlează amprentele și consistența. `-Full` repetă cele 16 programe centrale, iar `-Members` adaugă cele șase contribuții. Se folosesc datele anterioare numai în citire, inclusiv seriile și porturile din runda 04. Am păstrat [licența](LICENSE) și [notificările](NOTICE).

Numai CPU, cu CUDA dezactivat, două cozi seriale, un fir de calcul per proces și control al memoriei. Nu am emis circuit de concurs, nu am executat verificatorul oficial și nu am încărcat nimic. Păstrăm #76. Nu este demonstrată o economie netă pe toate etapele care ar permite build.
