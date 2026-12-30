# DQI v3 · Consiliul de cercetare, runda 1

**Verdict.** Păstrăm #76. Avem o formulă inversabilă pentru reunirea nivelurilor 17 și 15 din S3 și o reducere a corecției la 12 coeficienți. Nu există încă o implementare verificată care să economisească 500 T net. Nu am produs niciun circuit și nu am rulat verificatorul. Nu s-a făcut niciun upload.

**CERTIFIED, din arhivă.** #76 are Q=889, 325.796 T statice, media 325.266,923695 T/shot și scor 306,231705418 miliarde. Cele trei rulări oficiale cu zero erori din 307.200 de probe se suprapun cu primele trei dintre cele cinci rulări native. Acestea au zero erori din 512.000 de probe distincte. Cele 4.352 de probe istorice sunt separate. Numerele nu garantează comportamentul pe alte intrări. [Rezultat arhivat](../dqi_astra76_grandfusion_q889/RESULTS.md) · [Date numerice](../dqi_astra76_grandfusion_q889/RESULTS.json)

**VERIFIED, verificări locale.** Am comparat amprentele arhivelor source.zip și evidence.zip, rapoartele și cele 559 de intrări din manifestul sursei. Copia extrasă are 560 de fișiere incluzând manifestul. Am reconciliat toate cele 326.113 evenimente brute din ordinea apelurilor, costurile finale, totalul oficial 99.921.998.959/307.200 și prețurile nivelurilor. Identificatorul cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6 și cele 97.517 de poziții clasice sunt din arhivă. Binarul nu a fost deschis. [Inventar și amprente](audit/intake.json) · [Înregistrări statice pe nivel](audit/levels.csv) · [Reguli de lucru](COUNCIL.md)

## 1. Bugetul real

**VERIFIED.** Pentru zero erori în 102.400 de probe, R₀=1,1912604648115832 și prețul unei porți la Q=889 este 941.478,161810 unități de scor. O singură eroare la aceeași medie ridică prețul cu echivalentul a 1.493,835 T. Formula și legea de eșantionare sunt în [articolul competiției, secțiunea III.2, ecuațiile 38–43](https://arxiv.org/pdf/2610.23832#page=12). Am citit sursa oficială locală și i-am verificat amprenta, fără să o import sau să o execut.

| Țintă de scor în miliarde | PROJECTED, economie strict necesară la 889 | PROJECTED, Q maxim la media curentă |
|---|---:|---:|
| 304,332 | > 2.017,7902 T | 886 |
| 303,5 | > 2.901,5069 T | 885 |
| 301,5 | > 5.025,8260 T | 882 |
| 299 | > 7.681,2248 T | 878 |
| 290 | > 17.240,6606 T | 865 |

Ținta 304,332 este cea furnizată pentru acest proiect. Cifrele publice 82.789 T pe S3, diferența de 4.307 T și avantajul de aproximativ 900 T pe Chien sunt PROJECTED. Consiliul anterior a combinat informații cu frontiere de etapă și lățimi diferite. Nu există în dosarul inspectat un registru public măsurat în aceleași condiții. [Analiza anterioară](../../../00-alphaevolve-arena/council_dqi_v2/ROUND2_CONSENSUS_ASTRA.md)

| Etapă | VERIFIED, dus static | VERIFIED, retur static | VERIFIED, supliment mediu la retur |
|---|---:|---:|---:|
| S1 | 55.212 | 59.972 | 4.614,801885 |
| Terminal | 6.323 | 7.222 | 870,387555 |
| S2 | 27.720 | 36.102 | 8.379,930104 |
| S3 | 41.921 | 47.038 | 5.084,763743 |
| Chien | 44.286 | — | — |

Suplimentul de retur este 18.949,883288 T/shot. Mediile pe etape provin din reconstituirea gărzilor clasice. Chien este reziduul, 43.965,040407. Verificatorul măsoară direct totalul. Toate cele nouă etape ating 889 în jurnalul alocatorului.

## 2. Ce era deja integrat

- **VERIFIED.** Codul phase17 al Consiliului 5 și [implementarea #76](source76/phase17_component.py) au același arbore sintactic după scoaterea contorului și a documentației. [Generatorul](source76/stack/code/component.py) leagă efectiv funcția. Arhiva arată patru corpuri statice de 59 T, trei în S1 și unul în S3. [Verificarea independentă](audit/phase.py) a executat funcția interioară pe 4.096 de perechi și a verificat simbolic toate cele nouă măști. Cele 2.097.152 de combinații sunt corecte, cu 17 T și nouă fire suplimentare. Contractul exterior are 42+17 T. Economie suplimentară din integrare zero.
- **VERIFIED.** #76 include deja celula zero fuzionată, retururile Hermite secvențiale, numitorul virtual și simplificările de la centru, trecerile directe între baze, ordinea cu 259 de relații, scurtarea dinamică și FFT aditivă. Modificările terminale reduc numărul de apeluri față de #55. Sunt 195 de inversări înguste la 19 T. Variantele mai late din Consiliul 5 rămân condiționate de spațiu. Niciuna nu are credit suplimentar demonstrat la lățimea curentă.
- **VERIFIED.** În [fwalk_unified](source76/polarized_gf16_kernels.py), cele patru treceri scalare însumează 21.336 T. Numitorul virtual a eliminat deja 168 T din vechiul total. Dintre ele, 18.648 privesc locatorul și 2.688 numai cele două rânduri de date. Transformările comune costă separat 11.040 T. Interpolarea încrucișată costă 13.200 T. După reducerea finală, celulele Hermite cu celula zero inclusă costă 2.079+6.480+366=8.925 T. S3 totalizează 88.959 T static și 88.926,763743 T/shot la reconstituire.

## 3. Concluziile pe cinci piste

**Pista 1 · S3.** [Astra](council/astra/ROUND1.md) a obținut recurența comună pentru locator și răspuns. Dacă păstrăm cinci cuvinte ale părintelui și cerem un mesaj autonom pentru orice intrare regulată, tăietura analizată cere cel puțin 925 de qubiți. Am schimbat contractul. Refolosim cele cinci cuvinte și permitem acces la locator. [Derivarea, inversa, seriile și prețul](council/chair/S3.md) descriu rezultatul.

- **VERIFIED.** Cele 35 de cuvinte de date se împart în 28 de coeficienți și un bloc inversabil de șapte. [Eșantionul de 102.400](council/chair/stress.json) a trecut relația modulară, verificarea valorii și întoarcerea. Un coeficient folosit de o proiecție simplă a fost nul de 28 de ori. Noul calcul nu împarte prin el.
- **VERIFIED.** Corecția J a fost necesară în fiecare probă. [Două serii de șapte și cinci coeficienți](council/chair/moments.json) reproduc identic corecția. Au rang complet pe probe. Un exemplu regulat de rang șapte arată că proiecțiile nu pot înlocui în general 12 registre independente. Statutul fizic al martorului rămâne necunoscut.
- **PROJECTED.** Pentru calcularea separată a produselor, creditul optimist este de cel mult 349 T. Calcularea integrală a celor șapte rezultate locale prin straturi biliniare separate ar pierde cel puțin 449 T în programul analizat. [Buget și ipoteze](audit/budget.json). Aceste cifre nu sunt economii realizate.

**Pista 2 · Chien și scanarea fără conversie.** **VERIFIED.** Am reverificat bazele lui Neon pentru două urme simultane ale lui y⁵ și y⁹ pe toate cele 4.096 de cuvinte. Pentru ordinea #76 și planificarea analizată, șapte perechi de linii oferă 53×2=106 respectiv 28×2=56 închideri, față de 259 pe y³. Sunt numărători fără scurtare dinamică. Nu constituie o limită generală pentru alte familii. Formula cofactorului D′W=P_X⁴ modulo D a trecut pe toate cele 102.400 de intrări. La rădăcina x a lui D, expresia Bₑ(x)+√x A(x) este zero. Produsul local de dinaintea reducerii pierde informația de fază. Trebuie păstrat un mecanism de reducere sau o contracție echivalentă. [Revizuire numerică](council/chair/review_neon.json) · [Raport preliminar Neon cu rectificări](council/neon/ROUND1.md)

**Pista 3 · S2.** **VERIFIED.** Fiecare închidere cere 338 față de 84 T statice comparabile. Scara proiectivă fără tratarea normei zero a șters coeficienți necesari în 74.291 dintre cele 102.400 de probe. Scara corectată a trecut 3.379.200 de egalități locale. **PROJECTED.** Materializarea ei la fiecare pas ar consuma cel puțin 48.510 T la prețul de 42 T pe produs separat. [Demonstrație și limite](council/chair/RETUR.md) · [Martori](council/chair/zero_witnesses.json)

**Pista 4 · Lățimea globală.** **VERIFIED.** La intrare de 865 de qubiți, bugetul de 875 lasă zece auxiliari. Am reconstituit carry din capete și permutări pe 1.433.600 de tranziții. Adăugarea lui carry la capete, date terminale, normă, indicatori și constantă crește rangul binar cu 24 pe 2.818 intrări de greutate 35. Nicio proiecție binară nenulă nu se recuperează prin simplă recombinare afină în acest model. [Verificare](council/chair/carry.json). O scădere la 853 de qubiți persistenți ar mai cere reducerea spațiului de lucru la 22 pe toate etapele. La 875, marja față de ținta publică ar fi 8.408,93 T/shot suplimentare la zero erori, **PROJECTED**.

**Pista 5 · Apelurile globale.** **VERIFIED.** Cele 360 de apeluri aligned166 reprezintă 59.760 T. Pentru schimbări de coordonate arbitrare dependente doar de perechea curentă (n,d), între actualizări biliniare, cele 24 de direcții ale celui de-al doilea canal rămân independente de primele două produse disponibile. Analiza cuprinde 103.680 de perechi de coloane. [Demonstrație](council/chair/RETUR.md) · [Rezultate](council/chair/aligned.json). Deducția nu exclude actualizări comune care schimbă și durata de viață a operanzilor.

## 4. Control independent și decizie

Au participat GPT-6.3 Astra max și Gemini 4 Neon xhigh. Furnizorul Claude a respins cererea pentru Fable 5.2 xhigh înainte de execuție. Coordonatorul a tratat S2 și a verificat independent rezultatele acceptate. Nu există vot al treilea din partea lui Fable.

- Tabelul istoric de completare din arhiva interioară diferă de #76 pe greutățile 19–32. Am corectat testul Astrei în copia de lucru. La Neon, completarea cu rădăcini suplimentare din proof2 este sintetică. Perechea alternativă din 2C nu dovedește o coliziune pe două sindroame fizice. Nici afirmația că normalizarea monică ar eșua pentru orice greutate sub 35 nu rezistă. Din 99.582 de probe sub 35, coeficientul principal al locatorului completat nu s-a anulat în niciuna.
- [front.py](council/chair/front.py) a calculat S1, terminalul și S2, apoi a comparat rezultatul după normalizare cu perechea obținută direct din poziții și valori. Toate cele 102.400 de probe au coincis. Eșantionul cu sămânța 0x76D310 folosește w_k², poziții uniforme distincte și valori uniforme nenule. Este comun testelor, cu greutăți observate 19–35. Nu am folosit măști oficiale, nu am ales săruri și nu am verificat un circuit nou.
- Am rulat [cele 12 teste](tests/replay.ps1) cu Python 3.13, NumPy și psutil, fiecare pe un nucleu, CUDA ascuns. [Consumul maxim și amprentele](tests/latest.jsonl) sunt înregistrate per proces. Contorul de fire Windows include fire auxiliare inactive. Niciun caz nu a depășit 60 MB RSS în reluarea finală. Codul adăugat este Apache-2.0, cu [licența](LICENSE) și [notificările moștenite](NOTICE) păstrate.

**Următoarea decizie.** Prioritate pentru transformarea agregată S3. Folosim cele 12 proiecții drept contribuții aditive într-o reprezentare care păstrează rangul. Calculăm cel mult două cuvinte de lucru simultan și căutăm suprapunerea cu înmulțirile deja plătite pentru ieșirea joasă. Condițiile sunt restituirea exactă a operanzilor, toate semnele HMR, vârful fizic de cel mult 889, închiderea contraexemplelor și cel puțin 500 T net după reduceri. Ținta competitivă este peste 2.017,79 T. Până atunci rămân oprite generarea .kmb și rularea oficială.
