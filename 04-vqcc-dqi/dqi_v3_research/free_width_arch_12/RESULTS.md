<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · 259.704 T la 879 Q de la banda de perechi și 163.477 T la 877 Q de la perechea monică

**VERIFIED, două interfețe alternative.** Am redus circuitul de la banda pregătită la fază și înapoi cu **15.272 T și 2 qubiți** față de [runda 11](../free_width_arch_11/RESULTS.md). La o a doua interfață, care începe direct cu D* monic și P* la aceeași scară, sunt necesare **58.568 T la dus, 45.045 T la scanare și 59.864 T la retur**. Ambele au trecut comparația cu toate cele 5.031.936.000 de contribuții binare ale suportului ponderat.

**PROJECTED.** Pentru 285 B rămân strict sub **49.938,369 T** dacă pregătim banda la cel mult 879 Q, sau **147.579,259 T** dacă obținem direct perechea monică la cel mult 877 Q. Sumele trebuie să acopere întregul rest al circuitului, inclusiv curățarea. Niciuna dintre cele două intrări nu are încă un circuit complet de pregătire din momente.

**Blocaj măsurat.** Pe două loturi independente cu 6.144.000 de suporturi, am identificat șapte pivoți nenuli divizibili prin polinomul pătratic fix. Toți șapte și un martor construit lasă un fir de lucru necurățat în testul local. [Demonstrația și testul negativ](chair/EXCEPTIONS.md) localizează eroarea. Noul nucleu cu schimbare de roluri o rezolvă la un cost separat, peste bugetul acestor două trasee.

[Rezultate](RESULTS.json) · [Dovezi](receipts) · [Derivare](chair/PLACE.md) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Măsurători la aceeași intrare

| Traseu, VERIFIED | Q | Sinteză | Cadre de intrare și ieșire | Nucleu | Scanare | Total T |
|---|---:|---:|---:|---:|---:|---:|
| [R11, patru grade fuzionate](../free_width_arch_11/receipts/joint_woven.json) | 881 | 92.135 | 18.048 | 119.748 | 45.045 | 274.976 |
| [Loc pătratic, inversă lată](receipts/joint_quad.json) | 889 | 91.498 | 18.048 | 106.828 | 45.045 | 261.419 |
| [Inversă îngustă](receipts/joint_small.json) | 879 | 92.135 | 18.048 | 109.708 | 45.045 | 264.936 |
| [Plăți amânate](receipts/joint_deferred.json) | **879** | **92.135** | **18.048** | **104.476** | **45.045** | **259.704** |

T desemnează o poartă CCX sau CCZ în simulator. Toate coloanele includ returul, iar scanarea apare o singură dată. Etapa de producere a benzii pe cuvinte are rol de referință. Cele trei rânduri noi au exact aceleași amprente la intrare, la mijloc și pentru faza finală. Nucleul izolat ajunge la 877 Q. Sinteza ridică vârful întregului segment la 879 Q.

În [programul cu plăți amânate](chair/deferred.py), cele patru vizite la un pivot costă 1.809 T împreună față de 2.136 T la aceeași lățime. Diferența de 327 T se aplică la 16 pivoți. Nucleul rezultat este cu 5.232 T mai ieftin și păstrează peste mijloc doar indicii a 1.632 de măsurări. Împreună cu cele 1.425 din sinteză, la intrarea în scanare există 3.057 de semne de corectat.

## Ce verifică simulările

- **VERIFIED, nucleu.** Toate cele 102.400 de probe din wₖ², 14 istorice de cercetare și 664 dirijate trec în ambele sensuri. Vechiul nucleu admitea 54 dintre cele 664 dirijate. Pe 90.078 de probe ponderate, reprezentantul K se schimbă în afara rădăcinilor nenule. Diferența este zero modulo locatorul fără umplere.
- **VERIFIED, de la bandă.** [Patru monomii](receipts/joint_deferred.json) acoperă 102.469 de intrări și 7.249.476.812 perechi semn HMR–intrare. Sunt incluse 731 de salturi duble ponderate în sinteză. Au trecut 55 de intrări dirijate, cu 22 mai multe decât înainte. Cele 609 rămase au salturi de sinteză neimplementate. [Măștile dense](receipts/deferred_dense.json) refolosesc exclusiv cele 102.400 de intrări ponderate. Fiecare dintre cele 419.328.000 de decizii și fiecare dintre cele 12 contribuții binare per decizie au trecut comparația cu erorile originale.
- **VERIFIED, de la D* monic și P*.** [Programul](chair/monic.py) ocupă inițial 840 de fire, alocă fizic unitatea de 12 biți și ajunge la 877 Q. Pe lotul de referință, [toate cele 103.078 de intrări](receipts/monic.json) trec verificarea de valoare, fază și revenire. [Măștile dense](receipts/monic_dense.json) dau aceeași fază și același suport ca la interfața cu bandă. La 102.379 din 102.400 de intrări ponderate, numitorul rezultat din bandă nu era monic. În test, calculăm perechea normalizată în afara porților, iar raportul reface toate cele 70 de momente. Aceasta este o ipoteză explicită asupra interfeței.
- **VERIFIED, limite.** [Testul independent pe suporturi](receipts/second_support.json) măsoară numai pivoții. În [testul negativ](receipts/negative.json), bitul temporar de oprire rămâne 1 chiar dacă toate cele 33 de semne locale au fost plătite. [Schimbarea rolurilor](../free_width_arch_11/max_place/REPORT.md) a trecut pe cuvinte la toți cei opt martori. Costul ei complet pe fire rămâne necunoscut.

## Intrarea din momente printr-un loc pătratic

**VERIFIED pe cuvinte.** [Transformarea Padé](max_bridge/REPORT.md) și inversa au trecut pe cele 103.078 de cazuri de referință și 648 sintetice. Se obține perechea cerută până la o scară comună. Pe martorul complet, fuziunea reduce consumul la 33.632 produse de câmp și 280 de inverse, dus-întors. **PROJECTED.** Pentru varianta cu etape separate măsurate prin rang este necesar un minim condiționat de 313.110 T. La gruparea câte patru în ambele segmente limita se relaxează la 106.554 T. Acest ultim număr nu reprezintă un circuit construit.

**VERIFIED pe cuvinte.** [Transportul scării de extracție](max_source/REPORT.md) a redus de la 33 la 17 numărul de inverse din extensie la returul acelui segment. Comparația locală folosește 16 martori de grad complet. Transformarea întreagă pe cuvinte trece toate cele 103.078 de cazuri de referință. **PROJECTED.** Proiecția cu interpolare este de 202.593 T. Limita condiționată de 152.544 T pentru familia de celule examinate nu se aplică unei alte organizări a extracției.

**VERIFIED, prima coloană.** [Gruparea câte patru](max_quads/REPORT.md) a refăcut toate cele 103.078 de cazuri de referință și 65 sintetice. Se obține A=Q³⁵P mod D până la scara comună. Pe martorul regulat sunt 15.606 produse și 280 de inverse de corp, dus-întors. [Studiul 13](../free_width_arch_13/RESULTS.md) folosește o altă recurență la intrare și implementează pe porți sinteza acestei coloane, cu factorul public transferat la scanare.

**VERIFIED pe porți.** [Reprezentarea monică pe 70 de cuvinte](neon_monic/REPORT.md) a eliminat efectiv cele 12 fire ale coeficientului suplimentar în nucleul ei. Pe cele 103.078 de intrări și 86 sintetice, nucleul separat la 866 Q cere 152.950 T. La 867 Q cere 146.806 T. Costul conține urmărirea coeficienților conducători și schimbarea de scară. Niciuna dintre variante nu reduce produsul Q²×T față de nucleul monic de 103.732 T la 877 Q.

## Ruta pentru pivoți excepționali

**VERIFIED, nucleu izolat.** Am reprodus [schimbarea reversibilă de roluri](neon_regular/REPORT.md) cu 93.090 T la dus și 91.746 T la retur, în total **184.836 T la 939 Q**. Recipisa și fișierul de predare s-au reprodus octet cu octet. Cele 103.078 de cazuri de referință și cele 3.325 de cazuri dirijate au trecut valoarea, faza și curățarea. [Runda 15](../free_width_arch_15/receipts/regression.json) reia separat toate cele opt suporturi care au eșuat, cu 2.768 de vectori de amplitudine, scanare integrală și retur. Costurile din primul tabel folosesc încă nucleele înguste.

## Praguri pentru întregul rest al circuitului

| Scor urmărit, PROJECTED | Intrarea pe bandă la 879 Q, T disponibile | Intrarea monică la 877 Q, T disponibile |
|---|---:|---:|
| 300 B | 66.235,335 | 163.950,641 |
| 290 B | 55.370,691 | 153.036,386 |
| 285 B | 49.938,369 | 147.579,259 |
| 280 B | 44.506,046 | 142.122,132 |
| 275 B | 39.073,724 | 136.665,004 |

Limitele sunt stricte și rotunjite în tabel. [Calculul](chair/consolidate.py) folosește valoarea taxată de referință, același factor de penalizare fără erori și vârful fiecărui traseu păstrat global. Programul include toate cele 4.095 de puncte. Lipsesc transformarea inițială, tratarea excepțiilor, controlul de concurs, contorizarea globală a biților clasici și calificarea integrală. Cifrele locale nu se scad dintr-un alt circuit.

**CERTIFIED, exclusiv arhiva [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q, 325.266,923695 T taxate pe probă, zero erori la 307.200 de probe oficiale. Nu s-au emis fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` verifică manifestul, amprentele, costurile și domeniul. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` rulează toate programele în ordinea dependențelor și compară exact recipisele. `-Members` include contribuțiile marcate ca reproduse. Datele anterioare se citesc fără modificare. Tot calculul este pe CPU cu limitele de memorie din [gardă](guard.py).
