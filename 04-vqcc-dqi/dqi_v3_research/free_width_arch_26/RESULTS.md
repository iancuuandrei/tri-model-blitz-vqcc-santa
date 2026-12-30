<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Eliminarea rotațiilor lungi la 880 Q

**VERIFIED, de la perechea D*,P* până la fază și înapoi.** [Programul cu selecție de coeficienți](chair/short_mask.py) costă **193.299 T la 880 Q**. Comparativ cu [R25 pe același lot și cu aceleași salturi](../free_width_arch_25/receipts/three_scan.json), am eliminat **8.934 T și doi qubiți**. Pentru calculul de la momente la D*,P* și invers avem încă doar implementarea pe cuvinte.

**PROJECTED.** Pentru ținta de 285 B mai încap strict sub **115.640,036 T** la 880 Q sau 109.416,465 T dacă restul algoritmului duce vârful la 889 Q. Pentru 300 B plafoanele sunt 131.899,985 T și respectiv 125.348,858 T. La 880 Q, chiar modelul parțial de 104.544 T din [R23](../free_width_arch_23/RESULTS.md) ar lăsa numai 11.096,036 T până la 285 B. Acesta omite obținerea multiplicatorilor și alte etape. Obținerea lui D*,P* din intrarea brută rămâne problema dominantă.

[Recipisă completă](receipts/hybrid_scan.json) · [Testele structurale](receipts/hybrid.json) · [Demonstrație](chair/MASKS.md) · [Controlul sumelor](chair/consolidate.py) · [Date structurate](RESULTS.json) · [Manifest](RESEARCH.sha256) · [Reproducere](replay.ps1)

## Calculul economiei

| Circuit, VERIFIED | Nucleu pe sens | Scanare | Total cu ambele cadre | Vârf Q |
|---|---:|---:|---:|---:|
| [R25](../free_width_arch_25/receipts/three_scan.json) | 70.122 | 43.941 | 202.233 | 882 |
| [R26, refolosirea conducătorului](receipts/direct.json) | 69.384 | 43.971 | 200.787 | 880 |
| [R26, selecția coeficienților](receipts/hybrid_scan.json) | 65.640 | 43.971 | 193.299 | 880 |

La dus plătim 858 T pentru cadrul inițial, 65.640 T pentru cele două sisteme și 8.166 T pentru ieșire. La retur plătim aceleași sume. La scanare sunt 852 de fire de date, 17 acumulatoare și 11 auxiliare. Din cele 44.275 de produse se refac prin relații liniare 304. Rămân 43.971 T. Cele două fire eliminate reduc cu 30 numărul produselor recuperate față de R25. Prin urmare 2 × (70.122 − 65.640) − 30 = 8.934 T dispar din segmentul complet.

**VERIFIED.** Cele 103.737 de intrări includ 102.400 de probe din distribuția cerută, 14 istorice, 664 dirijate, 648 sintetice, șase cazuri suplimentare de intrare și cinci salturi triple independente. Am verificat 6.644.873.535 de perechi semn HMR–intrare și 5.010.497.100 de contribuții binare ale amplitudinilor. Sunt zero erori observate de valoare, fază sau curățare. [Controlul automat](chair/consolidate.py) cere egalitatea amprentelor datelor de intrare, ieșirilor, suporturilor, măștilor și fazei cu R25.

Cele trei familii a câte 42.762 de tipare au intrări și ieșiri identice cu cele din R25. În total s-au verificat 2.402.027.064 de perechi semn HMR–intrare în testele structurale ale variantei finale, separat de scanarea completă. Sunt admise opririle la toate gradele și oricâte salturi de unu, doi sau trei. Lungimile mai mari rămân deschise. [Contraexemplul de grad 15](../free_width_arch_25/receipts/holdout.json) este în continuare o intrare validă în afara domeniului acestui solver.

## Costul real al ramurilor

[Modelul Astra](../free_width_arch_25/max_action/REPORT.md) cu eliminarea factorilor publici ajunge la aceeași problemă Bézout. Maximul dinamic de **97.386 T este PROJECTED**. Tarifele sale sunt aplicate separat la fiecare succesiune de grade. Circuitul nostru execută același program pe toate intrările.

| Operații dus și întors | Model PROJECTED | Porți VERIFIED | Diferență |
|---|---:|---:|---:|
| Pregătire | 3.228 | 3.432 | 204 |
| Coeficienții numitorului | 33.432 | 36.528 | 3.096 |
| Cele două rânduri de date | 51.072 | 55.440 | 4.368 |
| Blocul diagonal | 4.758 | 16.120 | 11.362 |
| Inversele treptelor | 4.896 | 6.936 | 2.040 |
| Control, marcaje și rotații | 0 | 12.824 | 12.824 |
| Nucleu comun | 97.386 | 131.280 | 33.894 |

Am alocat dintre cele 67 de inverse ale modelului două la pregătire și 17 la blocul diagonal. Celelalte 48 apar separat. Împărțirea este o convenție de comparație. Diferența totală nu depinde de ea. Un zero în coloana modelului indică un element omis. Nicio diferență din acest tabel nu este înregistrată ca economie. Varianta cu selecție face mai multe operații liniare și mai multe plăți HMR decât prima variantă, deja incluse în simulator.

## De ce rămâne valabilă a doua poziție nulă

În [prima modificare](chair/slim.py), t indică un zero la treapta anterioară, j la cea prezentă, iar z marchează oprirea. Variantele anterioare ștergeau la ieșirea din fiecare treaptă copia conducătorului din primul rând. Aici o lăsăm acolo. După o alunecare activă, la treapta următoare copia se împarte exact la ea însăși. Cifra corespunzătoare trebuie să fie zero, deci corectăm bitul unitate prin t și negația lui z. La al doilea zero dintr-un bloc triplu, t și j sunt amândoi 1, dar z este 0. Un test pe negația lui j ar rata acea poziție.

În interpolarea capului trebuie exclusă aceeași copie. Pentru termenul de grad maxim folosim j și negația lui t. Semnul HMR al indicatorului se plătește din j și produsul jt, cu ambele controale încă disponibile. Ultimul coeficient constant nu mai are coadă sau legătură cu un alt bloc.

În poziția finală dintr-un bloc triplu folosim coeficientul c+1 din [demonstrația R25](../free_width_arch_25/chair/DERIVATION.md). Adunăm unitatea controlată în coeficient înaintea celor două produse și o retragem imediat. Astfel dispare corecția repetată pe câte 12 biți în fiecare rând. Eliberăm și refacem indicatorii de câte două poziții în jurul scalării, cu plata individuală a semnelor.

## Verificările consiliului

**VERIFIED, separat.** Am rerulat ambele programe Astra și am obținut aceleași patru fișiere JSON octet cu octet. [Aplicarea imediată a diagonalei](max_diag/REPORT.md) folosește prima variantă de 138.768 T drept bază. Nucleul scade la 133.366 T la 880 Q. Rămân 408 semne de măsurare între sensuri. Combinația cu selecția coeficienților se testează separat în [R27](../free_width_arch_27/chair/woven_diagonal.py).

**VERIFIED, toate gradele.** [Programul pentru salturi de unu până la 17](max_all/REPORT.md) are 168.022 T la 889 Q, pe 104.410 intrări de referință și toate cele 131.072 de tipare sintetice. S-au verificat 4.924.399.584 de perechi semn HMR–intrare. Sunt incluse 102.400 de probe din distribuția cerută. Costul este cu 10.042 T peste nucleul R20. Această opțiune este separată de circuitul de 880 Q.

## Reproducere și limite

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q și zero erori observate. Nu există un scor nou al întregului decodor. Nu s-au construit fișiere de concurs, nu s-a rulat verificatorul oficial și nu s-a făcut nicio încărcare.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează sumele și amprentele. `./replay.ps1 -Full` regenerează cele patru experimente din fișierul de date al R25, a cărui amprentă se verifică. Dacă datele temporare lipsesc, `../free_width_arch_25/replay.ps1 -Full` le regenerează din sursele originale ale studiului.
