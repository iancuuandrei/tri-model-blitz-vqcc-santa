<!-- SPDX-License-Identifier: Apache-2.0 -->
# Eliminarea rotațiilor lungi

[Programul cu trei tipuri de treaptă](../../free_width_arch_25/chair/DERIVATION.md) aducea rândul C în forma XC printr-o rotație condiționată. Făcea operația opusă pe rândul transferat. Pentru a evita ambele permutări folosim în [circuitul nou](short_mask.py) o selecție pe coeficienții multiplicatorilor.

## Trei coloane, aceeași coadă

La gradul n punem \(m=n-1\). Cei doi indicatori j și x spun că primul coeficient al lui C e zero și, respectiv, că începe un bloc triplu. Pe o treaptă activă, \(x=1\) implică \(j=1\). În baza crescătoare,

\[
L(X)=1+j(1+X)+x(X+X^2).
\]

Pe cele trei tipuri rezultă \(1,X,X^2\). Când L are grad r, primii r coeficienți superiori ai lui C sunt nuli. Prin urmare gradul lui LC rămâne m. Al doilea coeficient de sus se obține din \(c_1+j(c_1+c_2)+x(c_2+c_3)\), unde indicii c sunt în ordine descrescătoare. Calculăm acest cuvânt într-un auxiliar și plătim semnul fiecărui bit măsurat prin exact cele cinci expresii din sumă.

În rândurile de date cuvântul h multiplică LC. La punctul public t folosim

\[
h+(1+t)(jh)+(t+t^2)(xh).
\]

Primul cuvânt al lui C se tratează separat. Cele m evaluări ale cozii determină restul produsului modulo \(V(X)=\prod_{t=0}^{m-1}(X+t)\). Când j este unu, termenul de grad m este produsul coeficientului de sus cu h, cunoscut din valoarea precedentă a cuvântului de date. Corecția liniară folosește \(X^m\bmod V\). Pentru numitor tratăm și gradul m+1 prin diferența dintre capete, ca în [familia R10](../../free_width_arch_10/max_shift/REPORT.md). Nu apare alt grad deoarece \(x=1\) implică \(c_1=0\).

La transpunere trebuie plătite două rezultate intermediare. Primul adună produsele scalare corespunzătoare deplasărilor 0 și 1. Al doilea le adună pe cele de la 1 și 2. Pentru fiecare coeficient dincolo de coadă aplicăm reducerea modulo V înainte de plata semnului. În particular, ultimul produs al deplasării 2 cere \(X^{m+1}\bmod V\). Compararea doar a valorii la ieșire nu ar controla acest semn.

## Polinomul numitorului în patru poziții

Pentru \(q=\beta+\alpha X\) avem nevoie de coeficienții lui qL. Schimbăm temporar \((\beta,\alpha)\) între ele numai pentru \(j+x=1\) și numim rezultatul \(u,v\). Folosim

\[
(qL)(t)=u+tv+(1+t^2)ju+(t+t^3)xv.
\]

Pentru j=x=0 obținem q. Pentru j=1,x=0 rămâne \(\beta t+\alpha t^2\). Pentru j=x=1 rămâne \(\beta t^2+\alpha t^3\). Cele două cuvinte controlate se eliberează prin HMR și se achită înainte de schimbul invers. Nu avem simultan inversele și cele două cuvinte măsurate. La coborâre întâi calculăm toate împărțirile și eliberăm inversa. La urcare aplicăm cozile înaintea inversării. Aceasta păstrează vârful de 880 Q.

La începutul unui bloc triplu, după prima treaptă perechea este acum \((C+T,C)\), cu \(T=(cX+d)C+R\) în notația R25. Coeficientul extras la a doua treaptă este c. A dispărut unitatea suplimentară de la XC. În al treilea pas se modifică numai termenul constant al câtului. La granița dintre cele două variante alegem corecția din poziția de început a blocului. Acea poziție este publică în orarul circuitului.

## Pragul exact din implementare

La o vizită înlocuim două rotații de câte \(12(n-2)\) T prin patru costuri suplimentare. Acestea sunt 12 T pentru alegerea conducătorului, 12 pentru al doilea coeficient, 24 pentru cele două date și 24 pentru multiplicatorul numitorului. Inegalitatea \(24(n-2)>72\) e satisfăcută de la n=6. La egalitate păstrăm rotațiile. La acele grade mici, comenzile provin din vechea variantă cu rotații.

Suma pentru n de la 6 până la 17 și patru vizite este \(4\sum_n (24(n-2)-72)=7.488\) T. Este diferența dintre [prima variantă](receipts/direct.json) și [varianta cu selecție](receipts/hybrid_scan.json) pe același lot de intrări și aceeași scanare. Semnele HMR suplimentare sunt incluse în măsurarea din a doua recipisă.

[Controlul independent al coeficienților](mask_proof.py) a testat 756 de evaluări ale multiplicatorului, 732 de coloane ale bazei și 84 de reduceri cu termeni superiori nenuli. Între cele două orare locale testate pragurile 5 și 6 au același minim.
