<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 6 · Transformarea reversibilă a arborelui

**Concluzie.** Aș continua cu transformarea directă (N,D) → nivelul 6 → nivelul 9, în turnul GF(4096) → GF(64) → GF(8). Ea evită căutarea repetată a fiecărei poziții. Am verificat transformarea și inversa algebric, pe toate cele 116.993 de intrări locale. Avem și circuitul complet de la nivelul 9, prin fază, înapoi la același nivel. Încă lipsesc porțile care produc primele două frontiere și o implementare competitivă a lui H. **Nu avem un scor nou sau o justificare pentru build.**

**CERTIFIED, exclusiv [arhiva #76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, Q=889, 325.266,923695 T/shot, 325.796 T statice, zero erori în 307.200 de probe oficiale. Aceasta este certificarea istorică.

[Date structurate](RESULTS.json) · [Sinteza Astra](synthesis/SYNTHESIS.md) · [Dovada despre comprimare](chair/OBSTRUCTION.md) · [Prima scindare](chair/ROOT.md) · [Transformarea și circuitul final](chair/TAIL.md) · [Reluare](replay.ps1) · [Amprente](RESEARCH.sha256)

## 1. Ce se leagă efectiv

| Etapă | Statut | Ce am măsurat |
|---|---|---|
| 70 de momente ↔ (N,D) | VERIFIED pe cuvinte în [runda 5](../pair_council_05/receipts/linked_H.json) | 102.440 de intrări comune. Prețul în porți rămâne deschis. |
| (N,D) ↔ h=6 ↔ h=9 | VERIFIED pe cuvinte în [C++](receipts/norm.json) | 116.993 de intrări, zero diferențe față de scindările binare. Stare intermediară de 840 de biți. |
| h=9 ↔ 35 perechi sortate | VERIFIED pe porți în [ambele sensuri](receipts/roll.json) | 22.222 T pe sens, Q=876. Zero erori pe 116.993 de intrări. |
| h=9 → perechi → împachetare → fază → h=9 | VERIFIED pe porți în [circuitul integrat](receipts/end_tower.json) | 65.381 T în total, Q=876. Zero erori de valoare, restaurare sau fază pe 102.400 de probe ponderate și 40 dirijate. Acest preț include rândul anterior. |

Am folosit numărul de porți CCX, CCZ și CSWAP drept cost T. Am verificat separat coeficientul fiecărui rezultat HMR în simularea pe planuri de biți. Loturile sunt locale. Au în comun aceleași 102.400 de probe wₖ² și au extensii dirijate diferite. Nu se însumează între teste și nu dovedesc o rată universală de eroare nulă.

**VERIFIED, legătura independentă.** [Astra](synthesis/graded.py) calculează resturile normalizate pe straturi de multiplicitate. [Implementarea C++](chair/norm.cpp) extrage direct coeficienții Hasse și interpolează prin Newton. Pachetele de 105 octeți coincid pe toate cele 290 de intrări comune. Pe lotul complet am verificat 2.652.327 de grupuri la h=6 și 3.273.984 la h=9, inclusiv reconstrucția părinților după recitirea pachetelor. Cele două reprezentări ale h=9 folosite de transformarea directă și de circuitul de fază au aceeași amprentă. [Testul invers](receipts/restore.json) reface toate cele 70 de momente din h=9.

## 2. De ce schimbăm prima scindare

**VERIFIED pe porți.** Am conectat [scindarea Astra](astra_split/REPORT.md) cu [rutarea Astra](astra_route/REPORT.md) și antetul R5 printr-o [rețea directă](chair/network.py). Prima scindare completă costă 2.804.710 T pe sens la Q=876 pe 102.626 de intrări, cu toate gradele 0…35, copiii goi și inversa exactă. Numai căutările repetate consumă 2.592.081 T pe sens. Chiar eliminarea lor gratuită ar lăsa 425.258 T dus–întors. Acest singur bloc ar depăși bugetul întregii probe.

**VERIFIED pe porți, operație parțială.** Din [identitatea Cartier](gemini_trace/REPORT.md) am construit [adunarea LR′ pe registru ocupat](receipts/mask.json) cu 22.528 T pe momente sau 34.876 T pe N, Q=851. Cu gradul ramurii drepte produs simultan și alegerea copilului mic, obținem [45.323 T pe sens la Q=861](receipts/small.json). Factorul mic are grad cel mult 17. Am recuperat ambii factori pe CPU folosind diferența dintre intrare și ieșire. Un circuit fără copie a intrării încă trebuie să folosească sau să desfacă această deplasare. Prețul de 45.323 T acoperă numai deplasarea și contorul.

**VERIFIED, limite exacte.** Cele 17 momente impare ale ramurii drepte au [rang 198](receipts/subspace.json) după eliminarea funcțiilor afine din D. La h=6, aceeași adunare se reduce la 844 T pe sens, fără HMR. Am recompus rezultatul până la rădăcină pe 116.993 de rânduri. Pentru a folosi acel cost trebuie produsă mai întâi frontiera locală.

## 3. Ce exclude această rundă

- **VERIFIED.** Cu F proiectat și N păstrat, nu putem reține doar câte șase biți separați din fiecare Dᵢ. Pentru D₃₃, D₃₁, D₂₇, D₁₉ și D₃ orice astfel de cod individual trebuie să deosebească toate cele 4.095 de valori nenule. O [demonstrație finită](chair/OBSTRUCTION.md) acoperă fiecare pereche de valori. Pentru aplicații afine mai apar patru poziții. Restricția privește exclusiv funcții fixe ale unui singur coeficient.
- **VERIFIED local și PROJECTED prin repetare.** [Metadatele Gemini](gemini_code/REPORT.md) încap în 861 de biți în repaus și 866 activ, cu operații locale verificate până la Q=876. Repetarea nod cu nod pentru h=4…12 ar cere 1.099.258 T pe sens numai pentru actualizări. Un control partajat pe nivel rămâne deschis.
- **PROJECTED.** [Planul diadic fix](gemini_group/REPORT.md) ar cere 326.088 T în ambele sensuri numai pentru înmulțiri. Aceasta exclude acel plan sub plafonul actual. Coliziunile în afara domeniului admis nu stabilesc o imposibilitate generală.
- **VERIFIED local.** [Faza Gemini](gemini_phase/REPORT.md) la h=11 costă 25.131 T inclusiv returul, de la un pachet diferit de 750 de biți. [Conversia întârziată a lui N](receipts/deferred.json) costă 176.190 T în ambele sensuri după ce toate pozițiile sunt cunoscute. Ambele au bugete separate.

## 4. Drumul către 290 B

**PROJECTED.** Pentru Q=876 și zero erori, plafonul este strict sub 317.236,432078 T/shot. Scăzând 65.381 T, rămân **251.855,432078 T** pentru H, cele două transformări și întregul retur. O construcție simetrică la cost întreg constant ar avea la dispoziție cel mult 125.927 T pe sens. Dacă vârful Q crește, plafonul trebuie recalculat. Modelul aritmetic direct al lui H din runda 5 are 3.215.440 T pe sens. Evaluarea densă a primelor șase plieri la ordinul 17 ar cere singură 908.460 T pe sens în modelul de produse independente. Aceste modele sunt prea scumpe și nu constituie limite inferioare.

**Următorul experiment recomandat.** Pornim cu D și N pe 840 de fire și căutăm o rescriere comună D → (F,P₁,P₂,…) în care niciodată nu păstrăm alături D întreg și F întreg. Pentru prima probă folosim un singur pas GF(64) → GF(8), pe grupuri cu coliziuni, și cerem suprascrierea reversibilă a celor șase biți locali de locator prin două cuvinte de câte trei biți. Testele trebuie să includă cazul tuturor etichetelor în aceeași grupă, două grupe maxime egale, reziduuri care se anulează și zero repetat. Folosim ca referință pachetele deja verificate. Următorul pas este să cuplăm transformarea numărătorului cu H înainte de a extrapola bugetul la GF(4096).

## 5. Reproducere și domeniu

Cercetare locală Apache-2.0, numai CPU. [Scriptul PowerShell](replay.ps1) setează mediul fără CUDA, limitează firele numerice la unul și rulează prin [guard.py](guard.py). Sunt necesare PowerShell 7.5+, g++ MinGW, Python cu NumPy și psutil și directoarele istorice în pozițiile curente. Scriptul folosește exclusiv biblioteci locale de referință și nu generează o depunere.

- Opțiunea **-CheckOnly** compară amprentele fișierelor rundei și pe cele ale dependențelor R4–R5. Manifestul exclude tmp și propria sa amprentă.
- Opțiunea **-Quick** recompilează referințele CPU în tmp și reia suitele coordonatorului pe loturi reduse, fără a înlocui probele complete.
- Fără opțiuni se refac loturile complete ale coordonatorului, probele din receipts și sumarul JSON. Pentru reproducere se recomandă o copie soră, deoarece valorile RSS pot varia și schimbă hash-urile. Rapoartele membrilor includ comenzile lor proprii. [Consolidarea](chair/consolidate.py) verifică legăturile dintre registre și costurile aditive, inclusiv faptul că faza și returul nu sunt taxate de două ori.

Cele șase contribuții și sinteza finală au fost preluate. Nu s-au încărcat binare de depunere în Python, nu s-a emis niciun KMB și nu s-a lansat verificatorul oficial. Fără upload. Condiția unui câștig net demonstrat de cel puțin 500 T față de #76 rămâne neîndeplinită.
