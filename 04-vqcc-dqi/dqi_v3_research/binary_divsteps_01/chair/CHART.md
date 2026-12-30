<!-- SPDX-License-Identifier: Apache-2.0 -->
# R36c · schimbarea globală de coordonate

**VERIFIED pe rulările native ale R36b.** Din 512.000 de probe, trei au avut eroare de valoare, zero eroare de fază. Reproducerea folosește funcția de eșantionare oficială, faza inițială și același circuit de 12 HMR pe fire curate pentru identificarea translației. Am refăcut apoi traseul în modelul anterior implementării noii inverse. Acest model localizează următoarele singularități.

| Serie | Lot, poziție | Greutate | Prima problemă |
|---|---|---:|---|
| B | 44, 142 | 34 | Primul numitor S3 de la nivelul 4 se anulează |
| D | 201, 110 | 27 | Primul numitor S3 de la nivelul 6 se anulează |
| D | 396, 146 | 31 | Pivotul S1 la poziția 1 se anulează |

**VERIFIED ca identitate.** Pentru orice element $a$ și $\phi(a)=a^{2^k}$, dacă $S_j=\sum_i e_i(\alpha^i)^j$, atunci
$$\phi(S_j)=\sum_i \phi(e_i)\big(\alpha^{2^k i}\big)^j.$$
Avem o permutare a pozițiilor modulo 4.095 deoarece 2 este inversabil modulo 4.095. Dacă $F$ este matricea binară a lui $\phi$ pe cele 12 coordonate, pun la poziția $2^k i$ masca $F^{-T}m_i$. Atunci produsul scalar binar cu $Fe_i$ este exact cel cu $e_i$ în baza inițială. Pentru o secvență de CX care calculează $F$, aceeași ordine cu direcțiile inversate calculează $F^{-T}$. La ieșire se parcurge secvența în sens invers. Niciun bit de măsură nou și nicio ramificare pe intrare.

[coordinate36.py](coordinate36.py) pornește numai de la cele 17 locuri publice ale extragerii și cele opt ale convertirii. Pentru fiecare dintre cei 11 automorfismi netriviali numără intersecția dintre mulțimea inițială și cea obținută prin transformarea inversă a coeficienților. Ordonează întâi după mărimea intersecției, apoi după numărul de CX și exponent. Nu consultă rezultate, semințe sau poziții de control. Câștigă $k=9$, exponentul 512. Cele 25 de locuri sunt disjuncte de cele vechi. Reordonarea registrelor de mască este doar o vedere a indicilor. În total sunt 449.820 CX suplimentare, cu zero cost CCX sau CCZ.

**VERIFIED izolat.** [rechart36.py](rechart36.py) verifică toate cele 4.096 de valori, cele 4.095 de poziții, cele 144 de perechi de coordonate, fiecare indice al porților și restaurarea. Cele trei eșecuri sunt regulate în modelul algebric transformat. Lotul de 102.400 de probe ponderate are zero singularități detectate de testele interfețelor S1 și S3, cu 177.049.600 verificări de semne pe pozițiile schimbate. Cele 14 controale istorice din acest lot trec. Dintre cele 664 dirijate trec 590. Restul sunt contabilizate separat de seriile de calificare. Aceste date sunt în [rezultatele schimbării](../receipts/chart.json).

**Limită.** Automorfismul mută mulțimea excepțională. Păstrează probabilitatea ei sub distribuția simetrică uniformă a pozițiilor și amplitudinilor. Nu rezultă o îmbunătățire a ratei teoretice de singularitate. Includem cele trei loturi întregi în regresie, pe lângă calificarea independentă a binarului nou.
