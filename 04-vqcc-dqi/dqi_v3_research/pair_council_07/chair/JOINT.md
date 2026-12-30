<!-- SPDX-License-Identifier: Apache-2.0 -->
# H, transferul în turn și faza

## 1. Ce livrează H

Cei 70 de termeni Sᵢ=Σₓgₓxⁱ ocupă 840 de fire. La portul monic cerem coeficienții în ordine crescătoare ai lui N și D, unde D=X^(35−k)∏(X+x) și N/D=Σₓgₓ/(X+x). Termenul monic al lui D e implicit. Ordinea descrescătoare se poate inversa prin redenumirea statică a firelor. Costurile următoare sunt pe probă, la interfețele indicate.

### Astra și optimizarea seriei

[Construcția Astra](../astra_h/REPORT.md) păstrează pivotul p în date și folosește C=p²g/f. La un pivot, pentru w=C(0), transformarea este C←(w²/C+w)/z. Altfel C←(C+w)/z. Ambele ramuri emit w. Un contor reversibil ține evidența gradelor și un pas de conversie leagă cele două reprezentări ale acelorași marcaje. La ieșire nu sunt necesare pozițiile etalon sau un istoric al deciziilor.

În [series7.py](series7.py), pentru un pas de multiplicare la distanță d separăm coeficienții-sursă de destinații la tăietura m a blocului de lungime n cu început o. Indicele maxim al unui coeficient al multiplicatorului este R=⌊(n−1)/d⌋. Este suficient ca o+m>R pentru ca acele surse să fie disponibile. Pentru fiecare clasă modulo d, înmulțim secvența de intrare inversată cu secvența destinațiilor din problema transpusă. Interpolarea cu R−1 puncte finite și coeficientul dominant folosește punctul la infinit numai pe clasele de lungime maximă. Programul verifică exact fiecare coeficient al tensorului triliniar înainte de a accepta programarea. Normalizăm formele proporționale și le reunim numai dacă ordinea modificată păstrează toate sursele și destinațiile. Porțile cu mai multe controale folosesc desfacere prin HMR.

**VERIFIED.** Pe sens, produsele centrale scad de la 11.947 la 11.638. La 42 T pe produs rezultă o economie de 12.978 T. Schimbarea controalelor mai economisește 14.038 T. Din 780.350 T rămân 753.334 T pe sens, cu 694.150 CCX și 59.184 CSWAP, Q=876. Cele 69.930 de măsurări pe sens au fost verificate prin coeficienții de fază pe toate cele 102.657 de intrări. [Rezultat](../receipts/series7.json). Numărăm porțile taxate, schimbările liniare CX pot fi grupate. Nu avem o valoare pentru adâncimea fizică.

### Neon și controlul compatibilității

[BlockH](../neon_h/REPORT.md) folosește o tranziție pe blocuri și produce mai întâi o fracție continuă. Fuziunea Horner monică aduce acea stare la același (N,D). Am verificat cele patru amprente comune pentru perechi, S, N și D între programe. Corectăm două detalii de interpretare din raportul preliminar Neon.

- BlockH și seria Astra sunt producători alternativi ai lui (N,D). Suma lor ar include de două ori transformarea H. Doar o continuare în sens invers ar putea folosi datele celuilalt producător. Niciunul dintre ele nu produce gratuit U monic.
- Proba mare Neon la nivel de cuvinte folosea o tăietură inițială de 11. Proiecția cea mai ieftină folosește 8. [monic7.py](monic7.py) reexecută programul cu tăietura de 8 pe toate cele 116.993 de intrări, inclusiv o inversă inițializată numai din perechea etalon. [Rezultatul](../receipts/monic7.json) confirmă întreaga fracție continuă de la ambele tăieturi pe rândurile comune și (N,D) față de circuitul Astra. Verificarea porții de inversare de serie de la rădăcină la lungimea 58 are doar 176 de probe, conform [datelor Neon](../neon_h/receipt.json).

**VERIFIED, porți.** Fuziunea monică a fracției continue costă 150.486 T înainte și 150.416 T înapoi, Q=876. Semnele și valorile au trecut pe 102.616 intrări. Varianta proiectivă cere Q=888 și lasă încă un scalar viu. **PROJECTED.** Restul seriei pe blocuri costă în model 345.200 T pe sens. Totalul de 991.302 T pentru H dus–întors este o estimare. Codul pe cuvinte folosește măști, ramuri și stocare CPU. Comanda tuturor deplasărilor și refacerea temporarelor nu au fost compilate împreună.

Chiar ignorând seria, perechea de fuziuni monice plus coada h=9 cunoscută costă 300.902+65.381=366.283 T. Este suficient pentru a respinge această compunere la Q=876 sub plafonul de 290B. Nu este o limită pentru alte reprezentări.

## 2. Păstrarea împachetării înainte și după fază

[Neon](../neon_tower/full_h6_h9.py) a livrat ambele sensuri pentru toate grupurile de la h=6, inclusiv cele de grad mare. Vârful până la frunze este Q=869. Cei 125.714 T pe sens includ 1.031 pentru împachetare și comparații, 60.089 pentru locator, 21.981 pentru schimbarea bazei numărătorului, 41.616 pentru conversia Newton și 997 pentru refacerea pozițiilor. Cu împachetarea suplimentară de 1.722 T și faza de 19.215 T se obțin 272.365 T.

În [packed6.py](packed6.py) păstrăm cele 50 de marcaje M ale celor 35 de tetrade superioare ordonate hᵢ. Marcajul de indice i+hᵢ este setat. Pozițiile folosesc încă opt fire pe slot, valorile folosesc 12. Cele 34 de indicatoare de egalitate dintre prefixele de șase biți adiacente ridică numărul de fire ocupate la 784. Le măsurăm prin HMR și păstrăm cele 34 de rezultate clasice până după fază. Ajungem la 750 de fire ocupate. [Faza](../../pair_council_02/chair/phase16.py) păstrează exact aceleași valori, astfel încât plata amânată este validă.

Pentru a reface indicatoarele inițializăm un indicator unic R de lungime 16 la poziția 0. La pasul i, pentru j=0…14, schimbăm Rⱼ cu Rⱼ₊₁ dacă Mᵢ₊ⱼ=0. Prin ordonare, indicatorul se oprește exact la hᵢ. Egalitatea celor patru biți superiori cu cei ai următoarei poziții este

    zᵢ = Mᵢ₊₁ + Σⱼ₌₁¹⁵ Rⱼ (Mᵢ₊₁₊ⱼ + Mᵢ₊₁).

Combinăm rezultatul cu egalitatea celorlalți doi biți ai prefixului. Acest indicator recalculează exact valoarea care a fost măsurată. Aplicăm Z condiționat de rezultatul HMR corespunzător și verificăm coeficientul simbolic al fiecărui rezultat independent. Pentru ultimul indicator folosim Rⱼ=M₃₄₊ⱼ(1+Σₖ₌ⱼ₊₁¹⁵ Rₖ) și ștergem de la j mic la j mare. Refacerea costă 35·15+34·17=1.103 T. Nicio decizie cuantică nu folosește valorile etalon.

**VERIFIED, porți.** 124.717+19.215+1.103+124.683=269.718 T, Q=876, 131.375 HMR pe probă, 49.188 de biți clasici în modulul de fază cu cele 34 de rezultate păstrate. Această ultimă cifră privește interfața locală. Nu este contorizarea unui fișier de concurs. Ieșirea se identifică prin ordinea statică finală a firelor. Față de traseul inițial al lui Neon recuperăm 997+1.031+1.722−1.103=2.647 T. [Jurnal](../receipts/packed6.json).

## 3. Ce s-a unit pe același lot

Cele două simulări folosesc aceleași 102.400 de probe din distribuția wₖ² și 40 de cazuri dirijate. Folosim 4.095 de măști independente pe intrare. După revenire comparăm amprentele măștilor, refacem (N,D) și verificăm H în sens invers. 51.168 de faze din lotul ponderat au semn negativ. Jurnalele includ toate semnele HMR ale etapelor tarifate. Pentru transformările pe cuvinte nu atribuim semne sau lățimi.

| Traseu | Etapă CPU între modulele de porți | T cunoscute în ambele sensuri cu faza | Coeficienți HMR verificați pe lotul ponderat |
|---|---|---:|---:|
| [Astra optimizat și h=9](../receipts/combined.json) | (N,D)↔h=9 | 1.572.049 | 18.968.678.400 |
| [Astra optimizat și Neon împachetat](../receipts/packed6.json) | (N,D)↔h=6 | 1.776.386 | 27.774.464.000 |

Valorile comune sunt verificate prin SHA-256 în [consolidate.py](consolidate.py). Subtotalurile sunt deja peste buget. În varianta directă din [DIRECT](DIRECT.md) nu se adaugă H separat. Întreaga transformare S↔h=9 trebuie realizată cu mai puțin de 251.855,432078 T pentru ambele sensuri la Q=876.
