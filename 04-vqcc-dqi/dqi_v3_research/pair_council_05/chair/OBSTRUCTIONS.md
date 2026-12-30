<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ce selectoare sunt deja prea scumpe

## Extinderea martorilor lui Astra la numărător

[Astra](../astra_selector/REPORT.md) a obținut o limită pentru emisia directă, în blocuri disjuncte. O aplic stării (N,D) și folosesc rangul efectiv pentru intervale de etichete. Consider 14 grade impare r între 9 și 35. Fiecare folosește ținte explicite (a,b), la dus și la întoarcere. Nu impun nimic despre cum sunt implementate nivelurile r=7,5 sau H. Cer însă ca fiecare apel să înceapă la frontiera specificată, fără stare neliniară suplimentară de la apeluri anterioare.

Pentru fiecare r folosesc două familii de intrări. În prima pun cele mai mari r−1 etichete și y=1…4096−r. Prima poziție este y, a doua este fixă. În a doua pun o umplere zero, cele mai mari r−2 etichete și y=1…4097−r. Acum pozițiile sunt zero și y. Toate sloturile extrase înaintea apelului sunt zero. Rezultă că restul stării împachetate este constant. Polinomul P al rădăcinilor reale se obține adăugând un factor X+y unui produs fix. D este afin în y. Fixez gₓ=1/(w(x)P′(x)). Toate aceste valori sunt nenule și valide. Formula Lagrange pentru interpolarea lui 1 dă

    Σ P(X) / ((X+x) P′(x)) = 1,      N = X^(r−k).

Așadar chiar și numărătorul rămâne constant pe fiecare familie, pentru orice ponderi fixe care nu se anulează. La retur țintele sunt afine și ele. Restricțiile tuturor formelor afine ale intrării au pe reuniunea familiilor dimensiune de cel mult 2·(12+1)=26.

Fie I un bloc public. Presupun că modificările nete din cele două registre în bloc sunt exact a·[a∈I] și b·[b∈I], adunate prin XOR. Restricția primelor diferențe pe prima familie are rangul binar al numerelor din I∩[1,4096−r]. Pe a doua familie aceleași diferențe sunt zero. Restricția diferențelor celui de-al doilea registru pe a doua familie are rangul numerelor din I∩[1,4097−r]. Rangurile se adună prin triunghiularitate și disjuncția blocurilor. La rezultate HMR fixate, fiecare CCX sau CSWAP poate introduce cel mult o direcție neliniară de valoare, CCZ nu adaugă niciuna. Scădem cel mult 26 la fiecare apel.

## Blocuri consecutive

Pentru o limită b asupra lungimii unui interval, costul minim de rang pe prefixul până la j satisface

    P(0)=0,
    P(j)=min_{1≤t≤min(b,j)} P(j−t)+rang₂{j−t+1,…,j}.

Suportul final este un prefix, astfel că intersecțiile nenule rămân intervale. Permitem optimizări diferite pe cele două familii, relaxând problema. Limita în T pentru cele 28 de apeluri este 2 Σᵣ (P(4096−r)+P(4097−r)−26). [Calcul](block_bound.py) și [certificate numerice](../receipts/block_bound.json).

**VERIFIED, domeniu restrâns.** Cu b≤6 sunt cel puțin 151.376 T. Cu b≤7 rezultă 141.818 T. Pentru blocuri arbitrare de maximum cinci etichete, fiecare m etichete nenule au rang cel puțin ⌈log₂(m+1)⌉≥3m/5, iar limita lui Astra este 136.186 T.

**PROJECTED, consecințe.** La Q=876 și subtotalul AB direct de 166.618 T, bugetul rămas este strict sub 150.618,432079 T. Toate intervalele de cel mult șase etichete sunt excluse în această clasă chiar înainte de H, F₇ și F₅. Dacă fixăm F₅ Neon integrat, rămân sub 130.826,432079 T. Acum nici blocurile arbitrare de maximum cinci etichete nu încap. Intervale mai mari, blocuri care contribuie împreună abia după combinare, ieșiri simetrice, transformări directe către cofactor și stări comune mai multor niveluri cer altă demonstrație. Nu aplicăm limita unei metode generale de selecție sau unei alte interfețe.
