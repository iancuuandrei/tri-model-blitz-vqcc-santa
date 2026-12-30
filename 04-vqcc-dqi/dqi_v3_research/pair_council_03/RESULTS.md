<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul DQI 3 · E₃₅ și E₃₄ împreună

**Decizie.** Păstrăm jumătate din momente și locatorul monic. După conversia inițială, toate operațiile de selecție încă nesintetizate lucrează numai pe poziții. Avem un circuit pentru amplitudini, actualizarea stării și corectarea fazelor interne la fiecare nivel, inclusiv ultimul. Pentru prima pereche de schimburi, circuitul costă **9.654 T pe dus și 9.655 T pe retur după desprinderea factorului pătratic**. Nu avem încă un scor nou sau o economie netă demonstrată față de campion.

[Registru consolidat](RESULTS.json) · [Demonstrația și costurile](chair/LOCATOR.md) · [Testul celor 17 blocuri](chair/locator.py) · [Rezultate pe nivel](receipts/locator.json) · [Reproducere](replay.ps1)

## Ce rămâne pentru sub 290 B

**CERTIFIED, exclusiv arhiva #76.** 306,231705418 B, Q=889, 0 erori din 307.200 de probe oficiale. Nu am relansat certificarea.

**VERIFIED, componentele cu porți.** Am verificat transformările locale și conexiunile lor pe 102.400 de probe din distribuția wₖ² și 40 de cazuri dirijate. Am comparat toate perechile, locatorii de la toate trecerile dintre etape, cei 750 de biți de la intrarea fazei și restaurarea celor 840 de biți inițiali. Zero nepotriviri și zero coeficienți HMR neplătiți din 1.286.144.000 reverificați pe lotul ponderat. Faza de 19.215 T este preluată din [testul anterior](../pair_council_02/receipts/phase16.json) pe același lot și aceeași intrare. Nu am repetat scanarea măștilor. Conversia și factorizările din test au folosit funcții clasice de valoare, fără preț atribuit. Procesul principal de test a avut un vârf RSS măsurat de 233.820.160 de octeți.

| Componentă | VERIFIED, T |
|---|---:|
| Cele 17 calcule de amplitudini și actualizările pe dus | 89.910 |
| Aceleași blocuri pe retur | 89.927 |
| Împachetarea și despachetarea | 1.722 |
| Faza preluată | 19.215 |
| **Subtotal cunoscut** | **200.774** |

Vârful componentelor cunoscute este Q=876. Cele două operații de mai jos nu au lățimea sau prețul de porți demonstrate.

1. **H** transformă cele 70 de momente în primele 35 și coeficienții locatorului D₃₅. Inversa reface cele 35 de momente superioare.
2. **Fᵣ** desparte în loc locatorul Dᵣ în Dᵣ₋₂ și coeficienții s,p ai produsului (X+a)(X+b). Sunt 17 etape impare r=35,33,…,3 și aceleași etape inverse. Factorul trebuie ales coerent, inclusiv la umplerea cu zerouri. Nu furnizăm gratuit pozițiile sau comparațiile.

**PROJECTED.** Pentru Q=876 global și zero erori, toate operațiile de mai sus, în ambele sensuri, trebuie să coste împreună strict sub **116.462,432078 T**. La Q=889 rămân sub **107.252,263129 T**. O economie locală de 500 T sau mai mult nu îndeplinește condiția de build în lipsa acestor costuri. Nu s-a emis niciun KMB, nu a rulat verificatorul oficial și nu s-a făcut niciun upload.

## Ce s-a rezolvat la nivelurile 35 și 34

**VERIFIED.** Cu m=33, intrarea circuitului de porți este formată din 35 de momente, s,p și 33 de coeficienți ai locatorului complementar C. Cele 70 de cuvinte încap în 840 de fire. Ieșirea are cele 33 de momente reziduale mici, același C și perechile (b,v),(a,u). Acesta este exact formatul din care continuă F₃₃. Verificarea separată a extinderii la cele 66 de momente cerute de contractul inițial a dat aceeași amprentă ca [referința din momente](receipts/dual.json). [Comparația celor două intrări cu C](receipts/complement.json) cuprinde 102.400 de probe ponderate și 154 dirijate.

| Operație | VERIFIED, T dus | VERIFIED, T retur |
|---|---:|---:|
| Două contracții care anulează contribuția celorlalte puncte | 1.428 | 1.428 |
| Conversia ordonată a factorului și a celor două valori | 288 | 289 |
| Două evaluări și împărțirile sau înmulțirile aferente | 5.610 | 5.610 |
| Actualizarea celor 33 de momente mici | 2.328 | 2.328 |
| **Total după F₃₅** | **9.654** | **9.655** |

[Conversia ordonată](chair/QUAD.md) păstrează inversul lui s până la plata fazei bitului de comparație. La aceleași intrări scade de la 676 la 577 T pe bloc dus și retur. Sunt **1.683 T** pe toate cele 17 blocuri față de utilizarea variantei ordonate Neon de 338 T pe sens. [Testul izolat](receipts/quad.json) include separat 51.200 de cazuri condiționate la fiecare dintre k=34 și 35, 5.676 de martori de rang și 8.191 de cazuri pentru toate diferențele posibile. Aceste loturi suplimentare nu sunt probe oficiale.

## Alternative păstrate separat

- **VERIFIED, J.** Dacă o operație dă direct toate momentele reziduale, s,p și primele două momente de intrare, [lanțul cu 16 blocuri](receipts/quad_interval.json) are un subtotal de 41.645 T. Trebuie încă implementată formarea întregului reziduu și a factorului la fiecare pas. Pe acest lanț, reducerea conversiilor este de 1.584 T.
- **VERIFIED, P.** Dacă păstrăm primele patru momente până când avem reziduul, [celălalt lanț](receipts/interval.json) totalizează 73.301 T cunoscute. [Deducția](chair/ALGEBRA.md) include o a treia interfață, care extrage patru momente viitoare din șapte coeficienți ai două polinoame. [Acea conversie](receipts/bridge.json) costă 1.877 T pe sens la Q=876 local.

Cele trei subtotaluri acoperă operații diferite. Aleg varianta de 200.774 T pentru pasul următor deoarece ea rezolvă în porți actualizarea amplitudinilor și menține aceeași reprezentare la toate nivelurile.

## Concluziile consiliului și limitele dovezilor

- [Astra](astra_joint/REPORT.md) a obținut o parametrizare comună din 66 de momente, inclusiv la pivoți singulari. Am reprodus independent rangurile 110/110 și 201/201. [Extinderea la reziduu](chair/DEGREE.md) acoperă toți cei 792 de biți în ordinea numerică. [Cu s și p adăugate](chair/QUAD_RANK.md), martorii la k=35 acoperă cel puțin 815 din 816 dimensiuni modulo formulele pătratice în sufix.
- [Neon pentru grupe](neon_bins/REPORT.md) a furnizat contraexemple la agregarea amplitudinilor și estimări pentru căutarea prin grupe. [Calculul combinatoric independent](receipts/occupancy.json) arată că prima grupă ocupată are cel puțin patru poziții în 19,4034% din cazurile de greutate 35. Acest fapt exclude aplicarea directă a unui selector care poate trata cel mult trei puncte. Nu justifică excluderea generală a grupelor.
- [Neon pentru starea comună](neon_shared/REPORT.md) a dat conversia factorului pătratic. [Adaptarea](chair/quad.py) folosește ordonarea numerică exactă și păstrează inversul pe durata comparației.
- [Neon pentru amplitudini](neon_residues/REPORT.md) a dat contracțiile și evaluările în loc. Am integrat varianta cu factor simetric și am extins-o până la m=1. Varianta cu locator complementar fără factor, doar la primul bloc, a coborât de la Q=877 la Q=876 cu un cost suplimentar de 36 T pe sens.
- [Neon pentru retur](neon_inverse/REPORT.md) a verificat martori cu 32 de minori inițiali nuli chiar după extragerea a două puncte reale. Păstrez concluziile despre metodele de extrapolare și de rambursare testate. Coliziunile pe prefix nu demonstrează că orice algoritm trebuie să stocheze simultan toate cele patru momente lipsă alături de perechi. Transformările în loc pot schimba coordonatele.
- Fable 5.2 a respins automat solicitarea de audit, etichetată „cryptanalysis”. Nu avem un audit Fable. Nu am retrimis cererea.

**VERIFIED, rezultat independent de ordine.** [Șapte momente](chair/SPECTRUM.md) exclud obținerea reziduului printr-un singur strat pătratic în ultimul cuvânt, chiar dacă pot fi alese oricare două puncte reale. Cele 487.305 egalități ale certificatului au fost verificate pe toate cele 595 de alegeri pentru fiecare dintre 117 intrări. Această limită privește ieșirea în momente. Ea lasă deschisă selecția pe locator. [Analiza informației](chair/INFORMATION.md) delimitează separat ce se poate afla din 68, 69 sau 70 de momente.

## Reproducere

În PowerShell 7.5+, din acest director, folosiți [replay.ps1](replay.ps1) cu opțiunea -Quick pentru cazurile dirijate sau fără opțiuni pentru seturile complete. Sunt necesare Python, NumPy, psutil și g++ MinGW. Scriptul compilează exclusiv biblioteci locale de calcul clasic, folosește [guard.py](guard.py) pentru limitele de memorie și setează variabila CUDA la șirul vid. Dependențele din rundele precedente sunt citite fără editare. [Manifestul](RESEARCH.sha256) identifică versiunea fiecărui fișier predat, cu excepția bibliotecilor temporare. Rapoartele membrilor descriu testele lor individuale. Scriptul de reproducere central rulează integrările și verificările independente.
