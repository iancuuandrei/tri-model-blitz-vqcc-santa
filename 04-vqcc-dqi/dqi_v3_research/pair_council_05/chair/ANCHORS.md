<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două reprezentări ale celor 70 de momente

**VERIFIED, algebră și valori cu datele publice DQI.** Fie D = X^(35−k) ∏(X+x) monic și d = D+X³⁵. Scriu L și R pentru polinoamele de grad sub 35 cu coeficienții S₀…S₃₄, respectiv S₃₅…S₆₉, în ordine descrescătoare. În memorie momentele sunt în ordine cronologică, D și numărătorii în ordine crescătoare a puterilor. Corpul de bază este F cu modul 0x1053, iar 2 este primitiv. Notația c=2,4,6 reprezintă cuvinte în baza polinomială, deci 6 este suma lui 2 și 4.

## Două corpuri cu aceeași bază de coeficienți

A=X³⁵+2 și B=X³⁵+4. Dacă α³⁵=c pentru c din {2,4}, avem α^4096=α c^117. Factorul c^117 are ordin 35, deci orbita Frobenius are 35 de puncte. Prin urmare A și B sunt ireductibile. Există numai 117 puteri a 35-a nenule în F. Niciuna nu este 2 sau 4. Folosesc produsele *_2 și *_4 modulo A și respectiv B. Reziduurile P=d+2 și Q=d+4 sunt întotdeauna nenule, chiar la k=0. Înmulțirea unui polinom de grad sub 35 cu un scalar fix este liniară pe biți.

Pun U=R+4L și V=R+2L. Atunci

    N = P *_2 U = Q *_4 V = Σ gₓ A(x) B(x) D/(X+x).

Într-adevăr, pentru Zₓ=Σ_{j=0}^{34} xʲ X^(34-j), avem (X+x)Zₓ=X³⁵+x³⁵. U este suma termenilor gₓ B(x) Zₓ, iar V folosește gₓ A(x). După reducere rezultatul are întotdeauna grad sub 35. Egalitatea este între cei 35 de coeficienți din F. Identificarea celor două baze de coeficienți nu confundă cele două legi de înmulțire.

**Retur din (U,D).** Calculez V=Q⁻¹ *_4 (P *_2 U), apoi L=(U+V)/6, R=U+4L. **Retur din (N,D).** Calculez U=P⁻¹ *_2 N și V=Q⁻¹ *_4 N. Pentru c fix, inversa se obține din produsul conjugatelor cu indicii 1…34 și norma în F. Lanțul de lungimi 1,2,4,8,16,17,34 cere șase produse în extensie pentru conjugate, plus aplicații liniare. Normele sunt exact ∏ A(x) și ∏ B(x) peste toate cele 35 de sloturi, inclusiv x=0. Astfel niciuna dintre aceste diviziuni nu are singularități pe promisiune. Un coeficient individual se poate anula și nu servește drept pivot universal.

## Rangul și alegerea canonică pe dus

Ecuația liniară în coeficienții necunoscuți ai lui d este

    M(f) = U *_2 f + V *_4 f,       M(d) = 2U + 4V.

Coeficientul lui X^(34-i) în M(f) este 6 Σⱼ S_{i+j} fⱼ. Înainte de trecerea peste gradul 34, factorul este U+V=6L. După trecere, 2U+4V=6R. Matricea este deci o matrice Hankel cu liniile în ordine inversă și înmulțite cu 6. Ea se descompune prin Vandermonde pe cele k poziții nenule și o diagonală cu intrările gₓ. Rangul este exact k.

Cele **k coloane din dreapta** sunt independente, fiindcă a doua matrice Vandermonde se reduce la puterile 35−k…34, iar fiecare x este nenul. Parcurg coloanele de la dreapta la stânga. La prima dependență pun la zero toate necunoscutele rămase. Rezultatul este unic și corespunde tocmai completării cu X^(35−k). Cazul k=0 dă d=0. Testul compară această procedură cu un al doilea calcul independent prin reducerea fracției de la infinit. Algoritmul de referință face schimburi de linii dependente de valori și păstrează o matrice clasică. Nu îi atribuim lățime cuantică ori preț T.

## Verificări și surse

[Implementarea](anchors.cpp), [loturile](anchors.py) și [rezultatele](../receipts/anchors.json) includ 102.400 de probe din wₖ², 40 de cazuri comune, 114 cazuri dirijate și 234 de cazuri pe toate clasele multiplicative de ordin 35 cu două familii de amplitudini. Zero neconcordanțe la rang, D canonic, U,V, norme sau restaurarea celor 70 de cuvinte. Din lotul ponderat, 99.544 au k<35. În 21, respectiv 24 de cazuri nevide coeficientul constant din U, respectiv V se anulează. [Reluarea fazei pentru U](phaseU.py) lucrează cu gₓB(x). [Varianta N](phaseN.py) lucrează cu gₓA(x)B(x). În fiecare caz aplicăm pe măștile clasice transpusa înmulțirii cu inversul factorului total de la eₓ la valoarea stocată, apoi o anulăm.

Pentru context, [Gragg și Gutknecht, §1](https://people.math.ethz.ch/~mhg/pub/mhg-published/60-GraGut94-ISNM119.pdf) discută legătura dintre momente, aproximanții Padé și blocajele recurențelor. [Giorgi, Grenet și Roche, modelul de memorie](https://arxiv.org/pdf/2002.10304#page=2) permit utilizarea zonei de ieșire în timp ce sursa rămâne accesibilă. Într-un circuit cu 840 de biți ocupați și 36 liberi, trebuie plătite și ștergerile. Identitățile de mai sus au demonstrație directă pentru această problemă. Nu facem o afirmație de prioritate.

**PROJECTED.** Pentru circuit lipsesc suprascrierea reversibilă a lui V cu soluția canonică, recuperarea sau ștergerea pivotării și o implementare în loc a inversei alese. Calculul pe CPU nu rezolvă aceste trei costuri.
