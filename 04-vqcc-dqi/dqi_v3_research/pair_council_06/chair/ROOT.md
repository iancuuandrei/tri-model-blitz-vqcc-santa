<!-- SPDX-License-Identifier: Apache-2.0 -->
# Prima scindare și masca pe registru ocupat

Folosesc K=GF(2¹²) cu modul 0x1053, coordonate în baza polinomială, cuvinte de 12 biți și coeficienți crescători. Coeficientul monic este implicit. D are grad 35, include factorul de umplere X^(35−k) și are cele k rădăcini reale distincte nenule. N/D=Σgₓ/(X+x), gₓ=xeₓ. Cele 70 de momente inițiale sunt Sᵢ=Σgₓ xⁱ. Pentru primul bit, L conține toate rădăcinile cu bitul 11 nul, inclusiv toate zerourile, R pe cele cu bitul 11 egal cu unu. Notăm n=deg R. Copiii sunt (U,L) și (V,R), cu D=LR, N=UR+VL.

## VERIFIED · Scindare completă la prima frontieră

[Implementarea Astra](../astra_split/REPORT.md) transferă câte un factor X+x+εg, ε²=0, între cele două produse duale. Folosesc direct registrele de dinainte de ultima sa rotație. Acolo apar reverse(V) urmat de U și reverse(R) urmat de L pe cele două benzi. Niciun grad nu este furnizat pe cale clasică.

În [network.py](network.py) am compilat public câte o rută pentru fiecare n∈{0,…,35}. Toate urmează aceeași rețea, cu ordinea dorită a celor 70 de cuvinte dată prin intervalele

    [n,…,34] [35+n,…,69] [n−1,…,0] [34+n,…,35].

Intervalele fără elemente se omit. Folosesc o colorare alternantă a perechilor de intrare și ieșire în rețeaua Waksman, după descrierea din [Waks-On/Waks-Off, secțiunea 2](https://ohmygodel.com/publications/wakson-ccs2023-full.pdf#page=2). Codul de aici construiește singur comutatoarele. Cele 36 de valori admise formează o mulțime închisă la submăști. Transformarea Möbius restrânsă produce controalele din șase fire de grad și 29 de monoame neliniare. Un pivot liniar se construiește și se reface cu CX și X. Din 363 de poziții, 304 au control variabil. Costul este 304×12+29=3.677 T. Toate monoamele se șterg în ordine inversă prin HMR și CZ condiționat. Am verificat fiecare direcție a bazei de 840 de biți și vectorul nul la toate cele 36 de grade.

Transformarea n→35−n mai consumă 2 T. Apoi [rutarea Astra](../astra_route/REPORT.md) intercalează cuvintele scurtate și scrie antetul. Împreună aceste operații livrează chiar cei 851 de biți din [arborele R5](../../pair_council_05/chair/TREE.md). La frontieră, cele 25 de fire rămase sunt zero.

| Componentă | T pe sens |
|---|---:|
| Aritmetică în corp | 208.092 |
| Căutări din stânga | 1.254.173 |
| Căutări din dreapta | 1.337.908 |
| Rețea, complement, intercalare și antet | 4.537 |
| **Total până la h=1** | **2.804.710** |

[Proba integrată](../receipts/root_join.json) acoperă 102.400 de cazuri ponderate și 226 dirijate la Q=876. Am verificat 2.455.808 coeficienți HMR pe probă și pe sens până la frontieră. În test, o împărțire opțională la X+1 și citirea V(1),R(1) adaugă 857+873 T pe sens, apoi sunt inversate. Aceste citiri sunt excluse din tabel. Întregul bloc se întoarce la (N,D,0). Fără cele două căutări, ar rămâne deja 212.629 T pe sens. O îmbunătățire izolată a căutării nu aduce această implementare în buget.

## VERIFIED · Ce poate face o singură trecere

Fie M=LR′. Fracția M/D=R′/R are exact reziduuri unu pe partea dreaptă. Pentru rândurile cu n=0, M=0. Pentru partea stângă vidă, M=D′. Circuitul [mask.py](mask.py) realizează adunarea lui M la N. Păstrează D și permite producerea simultană a lui n pe șase fire.

Pun pᵢ=Σ_{x∈R} xⁱ. Avem p₀=bit₁₁(D₃₄) și p₂ᵢ=pᵢ². În coordonatele momentelor aplic întâi S₂ᵢ ← S₂ᵢ + Sᵢ², i descrescător de la 17 la 1. Inversa reface lanțul în ordine crescătoare. În acest sistem de coordonate deplasarea are doar componenta p₀ și cele 17 momente impare.

Evaluez D în jumătatea de sus prin transformările liniare ale bazei aditive R5, cu termenul monic transpus în porți X. La fiecare punct fix x, construiesc testul de zero pe 12 biți cu 11 CCX. Același indicator controlează prin CX toate coordonatele impare după vectorul public (x,x³,…,x³³). Apoi șterg fiecare produs în ordine inversă și plătesc faza cu cele două surse încă vii. Scanarea nu citește un tabel cu rădăcinile particulare ale probei.

Contorul opțional folosește încă 5 CCX pe punct, cu patru transporturi temporare și ultimul produs direct pe bitul superior. La retur, complementarea contorului înainte și după adunare transformă incrementul în decrement. [Adaptorul triunghiular R5](../../pair_council_05/chair/triangular.py) costă 6.174 T pe trecere între primele 35 de momente și N.

| Intrare și rezultat | T pe sens | Q | HMR pe sens |
|---|---:|---:|---:|
| Momente cu deplasarea p | 22.528 | 851 | 22.528 |
| N cu deplasarea M | 34.876 | 851 | 22.528 |
| Momente cu p și n | 32.768 | 861 | 30.720 |
| N cu M și n | 45.116 | 861 | 30.720 |
| N cu deplasarea copilului mic și n | 45.323 | 861 | 30.723 |

[Proba pentru mască](../receipts/mask.json) include 116.993 de intrări și fiecare direcție a circuitului. Adunarea pe N poate anula unele g. Păstrăm D ca sursă a suportului. Un consumator care ar presupune reziduuri nenule după deplasare ar trebui modificat.

## VERIFIED · Rangul binar și alegerea copilului mic

Fie v(x) vectorul de 204 de biți al momentelor impare. Pentru cele 2.048 de etichete din dreapta, v are rang 199. După eliminarea lui v(2048) prin paritatea cunoscută, v(x)+v(2048) are rang 198. [Certificatul](../receipts/subspace.json) listează cele șase relații. Pentru limita inferioară includem intrarea vidă și toate mulțimile cu un singur element. Pe acestea orice funcție afină a lui D este afină în x. Rangul funcțiilor afine este 13, iar extinderea cu deplasările drepte are rang 211. Diferența este chiar 198. Această afirmație privește coordonatele liniare fixe modulo funcții afine ale lui D.

[small.py](small.py) implementează și inversează această comprimare prin CX. Condiția n≥18 este z₅ XOR (z₄ AND (z₁ OR z₂ OR z₃)) pe domeniul admis. Adun condiționat D′ la N+M. Cei 17 coeficienți impari stocați cer 204 CCX, termenul monic un CX, decizia trei CCX. Astfel, pentru factorul mai mic A,

    N* = N + D A′/A,     A=R dacă n≤17,     A=L dacă n≥18.

Dezvoltarea (N*+N)/D la infinit dă sumele de puteri ale lui A. Cele 17 sume impare determină sumele 1…34 prin pătrare. Dacă două suporturi de maximum 17 poziții nenule au aceleași sume, diferența lor simetrică are cel mult 34 de poziții distincte. Pe acestea, primele atâtea ecuații cât dimensiunea diferenței formează o matrice Vandermonde înmulțită cu o diagonală nenulă. Prin urmare diferența este vidă. Numărul de zerouri este gradul cunoscut minus numărul pozițiilor nenule. Acest argument tratează și multiplicitatea pară sau impară a rădăcinii zero.

**Limita experimentului.** [small.cpp](small.cpp) primește din tester diferența dintre cele două stări și recuperează factorul mic, apoi pe cel mare prin împărțire exactă. În [116.993 de probe](../receipts/small.json) am întâlnit 22.012 cazuri de grad mic 17 și 13.115 cu umplere impară în acel copil. Nicio diferență față de factorii R5. Circuitul păstrează N* și D, fără o copie separată a lui N. O descriere curată din care să recitim un copil drept arbitrar de grad 17 independent de D ar cere cel puțin ⌈log₂ C(2048,17)⌉=139 biți. Un algoritm cu acces la D sau cu registre reutilizate nu are această obligație.

## VERIFIED · Schimbarea de coordonate Cartier

[Identitatea Gemini](../gemini_trace/REPORT.md) dă M²=M′D+MD′. Scriem D=A²+XB², M=E²+XS² și C(M)=EB+SA. Atunci C(M)=M pentru masca respectivă, prin injectivitatea pătrării. Pentru un numărător arbitrar J=E²+XS², păstrăm S și E₁₇ și înlocuim Eⱼ cu [X^(17+j)] (J+C(J)) pentru j=0,…,16. Blocul în E este triunghiular cu diagonala unu, deoarece B este monic de grad 17. Toate operațiile de pătrare și extragere a unei rădăcini pătrate sunt liniare peste GF(2).

[chart.py](chart.py) folosește 59 de produse de corp pentru blocul triunghiular, prin recurența C(n)=C(⌊n/2⌋)+C(⌈n/2⌉)+n−1, și 33 pentru dreptunghiul rămas. Rezultă 3.864 T pe sens la Q=840, fără HMR. [Testul](../receipts/chart.json) citește proiecția S a măștii dintr-un model clasic. Această proiecție diferă de vectorul momentelor impare. Relația triunghiulară se găsește în [sinteză, §4.1](../synthesis/SYNTHESIS.md). Păstrăm contabilitățile distincte.
