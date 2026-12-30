<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul DQI 7 · Transformarea directă în turn și H

**Recomandarea comună este să construim direct registrul h=9 din cele 70 de momente S.** Calea prin H explicit și perechea globală (N,D) este deja prea scumpă în ambele construcții analizate. Avem acum o referință directă care reface toate datele pe 116.993 de intrări și un circuit de la h=9 prin fază și înapoi. Între ele rămâne problema centrală a rundei următoare, implementarea reversibilă a transformării S↔h=9.

**CERTIFIED** se aplică exclusiv rezultatului arhivat [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md). Scor 306,231705418 B, Q=889, media 325.266,923695 T, 325.796 T statice, zero erori în 307.200 de probe oficiale. Nu am reluat verificarea oficială. **VERIFIED** desemnează fie un experiment pe porți, fie o identitate sau un calcul clasic, după cum este specificat. **PROJECTED** desemnează estimări și bugete condiționate. Scorul, T total și Q maxim pentru noua arhitectură sunt necunoscute. Nu avem o economie globală validată față de #76. Nu am emis KMB, rulat verificatorul oficial sau încărcat ceva pe Kaggle.

[Rezultate structurate](RESULTS.json) · [Demonstrațiile Astra](synthesis/SYNTHESIS.md) · [Consolidarea finală a circuitelor](chair/JOINT.md) · [Verificarea automată](chair/consolidate.py) · [Reproducere](replay.ps1)

## 1. Ce putem folosi pentru ținta sub 290 B

**PROJECTED.** Pentru Q=876 și zero erori, folosind coeficientul de lucru R₀=1,1912604648115832 din R6, întregul traseu trebuie să consume strict sub 317.236,432078 T. După o frontieră complet ocupată de 840 de fire rămân 36 de auxiliare curate. Am considerat două posibilități de intrare în fază.

| Registru pe care trebuie să-l producă S | De la acest registru la fază și înapoi, VERIFIED pe porți | Rămâne pentru transformarea S și inversa, PROJECTED | T pe sens dacă ambele costă identic și întreg |
|---|---:|---:|---:|
| h=9, grupare după nouă biți | 65.381 | cel mult 251.855 T întregi | 125.927 |
| h=6, grupare după șase biți, împachetare comună | 269.718 | cel mult 47.518 T întregi | 23.759 |

Acestea sunt interfețe alternative. Diferența de 204.337 T se poate folosi pentru calculul suplimentar cerut de h=9. Producerea oricărei frontiere trebuie să includă controlul gradelor, tratarea tuturor multiplicităților și întoarcerea datelor, inclusiv semnele HMR.

## 2. Calea directă verificată pe cuvinte

În coordonatele aliniate din [R6](../pair_council_06/RESULTS.md), aplicația Y=X⁸+X are exact câte opt preimagini, câte una pentru fiecare sufix din GF(8). Ea identifică cele 512 prefixe ale lui h=9. Relația Y⁸+Y=X⁶⁴+X leagă această alegere și de h=6. Un prefix ocupat poate avea suma ponderilor zero. Am folosit relații între vectori de momente pentru a păstra și aceste cazuri.

1. [Astra Joint](astra_joint/REPORT.md) și [Neon Joint](neon_joint/REPORT.md) au descris aceeași separare prin matrici Hankel și proiecții, cu baze diferite. [Referința directă](chair/DIRECT.md) folosește două funcționale de rădăcină pătrată și recuperează h=9 din S. Nu primește poziții, număr de puncte sau marcaje de grup.
2. [Gemini Dual](gemini_dual/REPORT.md) a legat numărătorii de o mulțime ordonată de momente mixte. [Astra a arătat](synthesis/SYNTHESIS.md) cum aflăm chiar din S relațiile care determină grupurile, în cel mult 43 de teste de dependență între coloane. A verificat și un format intermediar de 105 octeți în 84 de cazuri.
3. Am rescris testul comun în [C++](chair/stairs.cpp) și am verificat direct datele h=9 și toate cele 70 de momente recuperate. [Rezultat VERIFIED pe cuvinte](receipts/stairs.json), zero diferențe în 102.400 de probe din distribuția wₖ² și 14.593 de cazuri dirijate. Au trecut 17 și, respectiv, 1.636 de grupe reale cu sumă nulă. Maximele au fost de 39 și 43 de teste de dependență. Programul C++ verifică direct relațiile și formatul final. Testele formatului intermediar pe 105 octeți rămân cele 84 din Python.
4. Cele 70 de momente mixte accesibile prin schimbare liniară cer 1.896 CX pe sens, 0 T la Q=840. După ce aflăm relațiile, cel mult 26 dintre coordonatele suplimentare de pondere lipsesc din acest tabel. Am întâlnit limita de 26 pe 996 de probe ponderate. Descoperirea relațiilor necesită coloane întregi. Referința C++ a extins uneori secvența până la S₃₁₄ și a folosit matrice dense. Cele 43 de teste nu sunt o estimare de porți.

**VERIFIED, obstrucție.** [Gemini Projection](gemini_projection/REPORT.md) exclude codarea afină fixă a lui D în 210 biți sau a lui (D,N) în 630 lângă proiecția separată pe GF(64). Acest argument singur nu exclude 36 de biți suplimentari. [Astra, §4.2](synthesis/SYNTHESIS.md) demonstrează pentru momentele brute că orice rezumat afin fix al lui S trebuie să păstreze rangul binar 840 chiar dacă sunt cunoscute prefixele h=6 și h=9. Rezultatul permite o recodare neliniară sau una care depinde de prefixe.

## 3. Ce s-a unit efectiv pe porți

Cele două simulări comune pornesc din S. Partea de H se execută pe planuri de biți, apoi o referință CPU realizează transferul între perechea globală și registrul ales. Porțile de la acel registru prin fază și înapoi, transferul invers de referință și porțile H inverse închid testul. Registrele coincid și la nivel de SHA-256. Cele două jurnale folosesc aceleași probe, fără însumarea efectivelor.

| Traseu | Subtotal VERIFIED de porți taxate | Transfer rămas fără circuit |
|---|---:|---|
| [H Astra optimizat, apoi h=9](receipts/combined.json) | 1.572.049 T | (N,D)↔h=9 |
| [H Astra optimizat, apoi h=6 cu Neon](receipts/packed6.json) | 1.776.386 T | (N,D)↔h=6 |

Pe cele 102.400 de probe ponderate și 40 de cazuri dirijate, ambele teste dau zero erori de valoare, fază sau restaurare. Au existat 51.168 de faze negative în lotul ponderat. Am verificat 18.968.678.400 și, respectiv, 27.774.464.000 de coeficienți de fază HMR pe lotul ponderat. Controlul fiecărui coeficient acoperă orice combinație a rezultatelor de măsură pentru intrarea testată. Aceste teste nu certifică toate intrările posibile.

- **VERIFIED, H Astra.** [Seria cu pivot în date](astra_h/REPORT.md) costă 780.350 T pe sens. [Interpolarea proiectivă și partajarea formelor](receipts/series7.json) au coborât costul la 753.334 T pe sens, Q=876, o economie internă de 54.032 T dus–întors. Numai produsele principale din această serie costă 488.796 T pe sens.
- **VERIFIED, H Neon.** [Fuziunea Horner monică](neon_h/receipt.json) din fracția continuă la (N,D) costă 150.486 T dus și 150.416 T întors la Q=876. Cu faza de la h=9 totalul este deja 366.283 T, înainte de seria propriu-zisă și de transfer. [Reverificarea mea](receipts/monic7.json) acoperă și arborele cu tăietura 8 pe toate cele 116.993 de intrări la nivel de cuvinte. Am confirmat aceeași fracție continuă ca la tăietura 11 pe lotul comun. Cele 176 de probe ale inversării izolate de lungime 58 nu constituie o verificare pe porți a întregii serii.
- **PROJECTED, H Neon complet.** Modelul cu tăietura 8 estimează 495.686 T înainte și 495.616 T la revenire. Cu h=9 ajunge la 1.056.683 T cunoscute sau estimate, plus transferul lipsă. Corecție față de [raportul preliminar Neon](neon_h/REPORT.md), §4. BlockH și seria Astra implementează aceeași transformare S↔(N,D). În buget alegem unul singur. Niciunul nu produce gratuit reprezentarea monică U.
- **VERIFIED, transfer.** [Astra Tower](astra_tower/REPORT.md) a rezolvat la Q=876 grupurile de până la trei puncte reale, inclusiv umplerea, cu 34.856 T dus și 35.465 T întors. Pe 8.138 din 102.400 de intrări ponderate rămân grupuri mai mari. [Gemini Workspace](gemini_workspace/REPORT.md) a demonstrat calcule pentru un singur grup preformat. [Neon Tower](neon_tower/REPORT.md) a acoperit registrul întreg, toate gradele, la 125.714 T pe sens și Q=869 până la frunze. Păstrând împachetarea și amânând exact 34 de corecții HMR peste fază, [am redus](chair/JOINT.md) traseul h=6 prin fază de la 272.365 la **269.718 T**, Q=876. Această actualizare înlocuiește bugetul preliminar h=6 din sinteza Astra.

## 4. Ce componente rămân utile

- [Plierea pe trei niveluri](chair/FOLDS.md) leagă polinoamele de momentele mixte. **VERIFIED pe cuvinte**, 595 de produse variabile în partea de evaluare înainte. **PROJECTED**, 24.990 T pentru acele produse la 42 T fiecare. Sunt excluse extragerea, rutarea, memoria, inversările și returul. Stocarea densă a tuturor ieșirilor ar ajunge la 3.780 de fire.
- [Prima pliere](receipts/sites.json) a fost testată la porți în 35 de puncte consecutive, la 4.410 T și Q=876. Fiecare triplă temporară se șterge înaintea celei următoare. [Locatorul complet](receipts/locator9.json) se poate aduna prin XOR peste N cu doar 36 de auxiliare, 16.170 T pe sens, Q=876. Ieșirea este (N+F,D), unde F păstrează multiplicitățile. Nu rămân disponibile separat N și F.
- [Astra CRT](astra_crt/REPORT.md) și [calculul 62+8](chair/ANCHORS.md) verifică legătura dintre primele 62 de momente ponderate și patru resturi pătratice. **VERIFIED pe porți**, 6.076 CX și 0 T pentru preprocesarea completă, 4.678 T pe sens pentru schimbarea ponderii cu D cunoscut. Adaptorul comun la 6.904 T pe sens economisește 7.896 T dus–întors față de două conversii separate la aceleași interfețe.
- [Forma monică U](chair/RADICAL.md) permite o codare comună în 840 de biți, cu **2.720 T pe sens, Q=873**, când U este deja disponibil. Au trecut 117.521 de intrări, inclusiv toate cele 240 de perechi de coliziuni. Cele patru etichete sunt păstrate în coordonatele de urmă. Dacă sunt necesare momentele literale, expansiunea cere încă 4.977 T pe sens și lasă patru fire suplimentare ocupate. Pentru acea destinație folosim direct varianta de 7.528 T pe sens. Obținerea lui U însuși rămâne fără circuit.

## 5. Experimentul decisiv

Prioritatea este calculul reversibil al relațiilor G₁ și R₁ direct din S. Pentru 35 de prefixe distincte, R₁=X+P(Y) trebuie să recupereze toate sufixele. La coliziuni, R₁ are coeficient dominant G₂, iar algoritmul trebuie să păstreze datele pentru straturile următoare. F nu poate fi tratat ca G₁ când există repetiții. Prima probă trebuie să cuprindă profilurile 35 de prefixe distincte, 8+8+8+8+3, anulări de ponderi, zerouri de umplere și rangul zero. Păstrăm pe durata calculului informația de pondere, orice control viu și inversa explicită, la cel mult 36 de auxiliare pe frontiera ocupată. Astfel decidem dacă relațiile pot înlocui împreună H și transferul.

Condiția de build rămâne o economie netă verificată de cel puțin 500 T pentru circuitul complet, după costul lățimii și toate restaurările. Economiile locale de mai sus au baze de comparație diferite. Nu se însumează între ele și nu se scad din #76.

## 6. Reproducere și limite operaționale

Am reunit trei contribuții Astra Max și șase Neon Extra, inclusiv continuările în aceleași sesiuni. [Verificarea](chair/consolidate.py) corelează 18 jurnale de integrare cu 11 jurnale ale contribuțiilor și sintezei. [Manifestul](RESEARCH.sha256) protejează sursele, rapoartele și măsurătorile. Fișierele temporare, DLL-urile și tablourile de lucru rămân în tmp. [Licență](LICENSE) și [proveniență](NOTICE).

În PowerShell 7.5+ din acest director, folosiți una dintre comenzile următoare. Scriptul fixează mediul CPU înaintea experimentelor, limitează firele și pornește Python doar prin [guard.py](guard.py). Sunt necesare Python cu NumPy și psutil și compilatorul MinGW g++ pentru referințele CPU. Testul integral folosește tabelul local R6 tmp/tower9.npy după verificarea SHA-256. Nu regenerează materialele vechi.

    .\replay.ps1 -CheckOnly
    .\replay.ps1 -Quick
    .\replay.ps1

Prima comandă controlează manifestele și calculele din raport. A doua rulează probe mici ale integrării. A treia reface cele 18 jurnale de integrare în tmp/replayed și compară câmpurile deterministe cu cele arhivate. Probele ample au fost executate individual în cercetare. Scriptul nu relansează cercetarea independentă a membrilor. Comenzile aferente se află în rapoartele lor.

Calculele de integrare au fost exclusiv CPU. Cel mai mare RSS înregistrat în jurnalele proprii a fost de 236.752.896 de octeți. **Abatere de la perimetrul de citire.** Cei trei agenți Astra au raportat câte o consultare inițială a registrului local de memorie Codex din afara D:\tri-model-blitz. Ei au raportat că nu au folosit date de acolo și nu au scris acolo. Nu folosim această sursă drept dovadă. Toate livrabilele rundei sunt în acest director.
