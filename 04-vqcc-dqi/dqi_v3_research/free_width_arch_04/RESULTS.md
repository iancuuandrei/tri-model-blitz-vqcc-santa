<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Eliminarea celor 32 de produse

**CERTIFIED · 306,231705418 B la 889 Q.** Singurul rezultat certificat rămâne [arhiva #76](../../dqi_astra76_grandfusion_q889/RESULTS.md). Media arhivată este 325.266,923695 T/shot, cu 325.796 T statice și zero erori în 307.200 de probe oficiale. Cele 512.000 de probe native și cele 4.352 de probe istorice ale arhivei au trecut separat. Nu am reverificat arhiva în această rundă.

**Verdict.** Am depășit ținta de eliminare a produselor în formule cu acces temporar la operanzi. Nu avem o economie de 32 de produse pe sens demonstrată în circuitul complet. Noul arbore elimină transferurile inițiale după trei avansuri, iar costul celor opt legături rămâne problema principală. Varianta favorabilă ajunge la **297,977654 B PROJECTED**. Nu există încă un scor nou de competiție.

[Derivare și limite](chair/DERIVARE.md) · [Rezultate structurate](RESULTS.json) · [Registrul consiliului](COUNCIL.json) · [Reproducere](replay.ps1) · [Amprente](RESEARCH.sha256)

## 1. De unde vine prețul

Am recalculat prețul întregii arhitecturi pe 889 de qubiți. Toate cifrele B în afara arhivei #76 sunt PROJECTED. T reprezintă costul dus și întors al părții variabile, în convenția de preț din [runda anterioară](../free_width_arch_03/joint.py). Restul costului este păstrat în funcția whole3. Înlocuirea a două intervenții în arborele vechi pornește de la 88.022 − 2×(467+563) = 85.962 T. Când schimbăm arborele refacem suma de la fiecare rând și nod.

| Scenariu | T în partea variabilă | B PROJECTED | Ipoteză esențială |
|---|---:|---:|---|
| Reconstrucția anterioară cu 90 M pe sens | 93.522 | 302,506 | Inverse gratuite |
| [Deplasare aritmetică](receipts/stream.json), 44 M la dus și 50 M la întors | 90.372 | 299,541 | Operanzi din momente diferite, 66 T pe inversă |
| [Două extensii succesive](receipts/chain.json) | 94.914 | 303,817 | 8.952 T suplimentari măsurați local |
| [Aceleași porturi cu inversă partajată](receipts/share.json) | 91.956 | 301,032 | 5.994 T suplimentari măsurați local |
| [Inversă transmisă prin vechiul arbore](astra_pivot/REPORT.md) | 90.822 | 299,964 | Nouă noduri la tarifele de acces estimate |
| [Același arbore cu o singură corecție de preț la rădăcină](receipts/rootcore.json) | 93.524 | 302,508 | Doar acțiunea omogenă de la rădăcină costă 4.536 T pe sens |
| [Alt arbore, după căutarea în 72.725 de forme](receipts/pricepath.json) | 88.904 | 298,158 | Opt legături cu preț estimat, control comun |
| [Arbore nou și mască pe trei biți](receipts/compact.json) | **88.712** | **297,978** | Aceleași opt legături și același control comun |
| [Aceeași variantă cu 16 schimbări de mască](receipts/mask3.json) | 90.920 | 300,056 | Ambele controale furnizate la fiecare graniță |

Nu se adună economiile din aceste variante. La orice preț pentru acces, presupunem suplimentar că restul etapelor își păstrează tariful, că putem trata salturile și gradele diferite, că putem gestiona scara prin S3 și că exportul coeficienților este compatibil cu interfața următoare. Aceste ipoteze au încă operații lipsă.

## 2. Ce s-a verificat

- **VERIFIED pe cuvinte.** [Arborele complet în noua ordine](receipts/shape.json) are zero diferențe la ieșire și la restaurare pentru 102.400 de exemple ponderate, 14 istorice și 664 dirijate. Am comparat amprentele pentru perechea finală, scară, starea normalizată și intrarea restaurată. Sunt incluse 302 salturi de grad doi pe lotul ponderat. Reconstrucția prefixului în acest test este clasică.
- **VERIFIED local la nivel de porți.** Au fost testate toate cele 17 rânduri în [nouă segmente](receipts/compact.json), cu un control furnizat și maximum 889 Q. Sunt 565.279.752 perechi semn HMR și intrare, zero erori de valoare, fază sau restaurare. Au trecut pe traseul activ comun **2.805 din 102.400** de exemple ponderate, 0 din 14 istorice și 13 din 664 dirijate. În rest s-a testat identitatea pe ramura oprită. Cele opt legături sunt calculate clasic pentru a furniza intrările segmentelor.
- **VERIFIED pe porturi cu activări diferite.** [Schimbarea măștii](receipts/mask3.json) costă 69 T pe sens. Am testat toate cele 4.096 de valori cu toate cele patru perechi de biți și cele două loturi de câte 103.078 de cazuri. Datele nu furnizează un circuit care produce și curăță controalele.
- **VERIFIED ca verificări separate.** Registrul central acoperă 35 de teste locale și 2.759.940.144 verificări de semne pe intrări, cu suprapunere între loturi și variante. Nu le interpretăm ca probe independente de concurs. Au fost reproduse cele șapte contribuții executabile acceptate. Cele două analize matematice Astra sunt separate. Continuarea unei piste Neon a fost exclusă după schimbarea preferinței utilizatorului.

## 3. Ce ar trebui să se schimbe pentru 290 B

În noul arbore, suma rândurilor măsurate este 30.672 T la dus și 30.756 T la întors după separarea pregătirilor și eliberărilor auxiliare dintre testele locale. Cu 6.084 T pentru capetele din model, baza este de 67.512 T. Transferurile celor 26 de cuvinte pornesc toate din gradul 18. Ferestrele au lungimi 2, 2, 2, 4, 4, 4, 4 și 4. Cele opt legături sunt tarifate împreună la 21.200 T în scenariul favorabil.

| Prag PROJECTED | Buget strict pentru toate cele opt legături, T | Rest după 7.752 T pentru triunghiuri | Plafon suplimentar M/sens la 42 T/M |
|---|---:|---:|---:|
| 300 B | <23.348,055 | 15.596,054 | 185 |
| 295 B | <18.037,257 | 10.285,257 | 122 |
| 290 B | <12.726,459 | 4.974,459 | 59 |

Pragurile exacte înainte de rotunjire sunt în [registrul de cost](receipts/compact.json). Chiar în ipoteza favorabilă mai trebuie economisiți cel puțin **8.474 T** pentru a coborî sub 290 B. La 300 B rămâne o marjă de numai 2.148,054 T pentru toate costurile omise. Când fiecare graniță schimbă masca, numai această operație depășește marja cu 59,946 T.

**VERIFIED, limită algebrică restrânsă.** La factorii Aₖ independenți, un produs biliniar comun tuturor ferestrelor cere cel puțin 158 de produse pentru corecții sau 166 pentru numărătorii întregi. În familia de tarife testată, chiar și cea mai bună dintre cele 72.725 de forme rămâne la 291,089800 B PROJECTED dacă se plătesc doar numărătorii și rândurile. [Demonstrația și ipotezele](chair/DERIVARE.md) delimitează clar rolul independenței. [Martorii binari](receipts/offsets.json) arată că operația simultană cu vechiul numitor și deplasarea nu încape în 889 Q în reprezentarea curentă.

**Direcția recomandată.** Folosim dependența Aₖ₊₁=fₖ₊₁Aₖ+z²Aₖ₋₁ pe întregul traseu, cu producere și consum pentru cel mult două poziții odată. Prima probă decisivă este 18→25→27, unde intră prima fereastră de patru cuvinte. Ea are 1.271 T pe sens în model și rangul simultan măsurat este 948. O construcție completă trebuie să lase inversa intactă, să acopere terminarea înainte de 25 și să se închidă la 889 Q cu toate fazele. Un succes local singur nu permite build.

## 4. Reproducere și decizie

[Scriptul PowerShell](replay.ps1) verifică manifestul, datele de intrare și consistența calculelor. Opțiunea `-CheckOnly` omite refacerea experimentelor. `-Full` regenerează sau compară intrările și repetă cele 19 programe centrale. `-Members` adaugă cele șapte contribuții acceptate, cu scrierile redirecționate în spațiul temporar. Sunt necesare arhivele locale anterioare în aceeași structură de directoare. Datele temporare se pot reface cu `-Full`.

Am folosit numai CPU, cu CUDA dezactivat, maximum două fire de calcul și limită per proces. Niciun fișier de circuit nu a fost citit sau emis, nicio verificare oficială sau încărcare externă nu a fost pornită. Cercetarea rămâne sub [Apache-2.0](LICENSE), cu [notificările păstrate](NOTICE).

**Decizie.** Păstrăm #76. Nu există o reducere netă verificată pe toate etapele pentru trecerea pragului de build.
