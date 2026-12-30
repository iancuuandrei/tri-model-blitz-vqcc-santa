<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cele două sisteme în coordonate de serie

Această variantă elimină deplasarea compusă cu normalizarea de grad din [prima reducere](TERMINAL.md). Ea schimbă și transformarea centrală care rămâne de construit. Se folosesc aceleași A, B, U, V, T, s. Cele două intrări active sunt J=U+TB și J=V. Ambele au grad sub 17 și sunt divizibile cu X^s. Perechea inițială pentru împărțiri este (B,C), unde C=A mod B. Avem gcd(B,C)=X^s până la un scalar. În restul demonstrației acest factor rămâne pe loc.

## Ce rezolvă pasul

Fie n=deg B. Vreau un x de grad sub n−s cu Cx=J mod B. Acesta este unic deoarece după anularea lui X^s se obține o împărțire cu numitor inversabil. În loc de x, funcția returnează

    y = (revₙ₋₁ x)/(revₙ B) mod zⁿ.

Primele s poziții sunt automat zero. Pentru C nul, n=s și J este nul. În acest caz întoarcem n zerouri, fără a încerca vreo inversare. Altfel, d=deg C<n, k=n−d, b=revₙ B, c=rev_d C. Împart J la C, obținând câtul f₀ și restul j. Scriu f=revₖ₋₁ f₀. Cu R=B mod C, rezolv recursiv Rv=j mod C pe perechea (C,R). Aceeași pereche și aceleași împărțiri ale lui B la C servesc ambele intrări.

Din Cx=J+Bv rezultă, în reprezentarea inversată,

    c y = rev_d₋₁ v + z^d (revₙ₋₁ J)/b mod zⁿ.

Pentru d=0 primul termen este nul. Primii d coeficienți ai lui y sunt chiar rezultatul recursiv y₀. Ultimii k se calculează prin

    y₁ = f/b + ((c y₀)[d:d+k])/c mod zᵏ.

A doua contribuție trebuie păstrată. Ea continuă seria trunchiată la d și poate fi nenulă chiar dacă f=0. La retur, perechea (B,C) furnizează d. Citesc y₀,y₁ și recuperez f prin aceeași formulă, înmulțind cu b după îndepărtarea contribuției a doua. Apoi recuperez j recursiv și recompun J. Nu folosesc o listă externă de ordine, grade sau alegeri de pivot.

La k=1, cu indicele 0 pentru termenul conducător în ordinea inversată, formulele pentru fiecare intrare sunt

    f=Jₙ₋₁/c₀
    j=J[:n−1]+f C[:n−1]
    yₙ₋₁=f/b₀ + Σᵢ₌₀…ₙ₋₂ Cᵢ yᵢ / c₀.

În ultima sumă C este în ordine crescătoare în X și y în ordine crescătoare în z. Un produs scalar nu poate fi șters din cost numai pentru că folosește aceleași controale ca actualizarea lui j.

## Ieșirea directă

Notăm cu Yᵤ și Yᵥ cele două serii obținute. Din definiție sunt coeficienții lui rev₁₆ α / rev₁₇ B și rev₁₆ β / rev₁₇ B modulo z¹⁷, cu α,β din [prima reducere](TERMINAL.md). Fără rotații, așez

    L=(Yᵥ₀,Yᵤ₀,…,Yᵥ₁₆,Yᵤ₁₆,T).

Pentru primii 34 de coeficienți din Z, rădăcinile pătrate ale coeficienților lui K în ordine descrescătoare, se aplică o singură înmulțire triunghiulară. Prima coloană conține coeficienții lui rev₃₅ D trecuți individual prin rădăcină pătrată. Diagonala este B₁₇, întotdeauna nenul. Termenul final este separat

    Z₃₄=T+Σᵢ₌₀…₁₆ Aᵢ₊₁ Yᵤᵢ.

În particular nu se adună un produs scalar cu Yᵥ pe ultimul fir. Acesta ar introduce chiar coeficientul lipsă de ordin 17 din împărțirea lui β.

## Verificarea și costul

[Recurența pe cuvinte](dual35.py) primește polinoamele reale din [datele terminale](terminal35.py). Verifică atât congruențele pentru cele două intrări, cât și limitele de grad după eliminarea factorului comun. Inversează apoi transformarea din D,K. Pe lotul ponderat au apărut 1.563.388 de coborâri de un grad și 356 de coborâri de două grade. Lotul dirijat ajunge la coborâri de 15 grade.

[Porțile exterioare](dual_frame35.py) testează separat intervalul de la D,P până la A,B,Jᵤ,Jᵥ,T și pe cel de la A,B,Yᵤ,Yᵥ,T până la D,K. Nicio comandă nu înlocuiește intrarea unei porți dintr-un interval. Între ele nu avem încă un circuit. La prima interfață, A mod B rămâne de calculat în nucleul comun.

**VERIFIED, pe sens.** Pregătirea măsoară 102+18×42=858 T. La ieșire avem 34 scalări, 141 produse în triunghi și 17 pe ultimul termen, plus 102 T pentru inversa împreună cu ștergerea ei. Rezultă 8.166 T. Totalul exterior este 18.048 T dus și întors. Registrele active la îmbinare ocupă 852 Q. Rămân 37 Q până la plafon.

**PROJECTED.** Pentru varianta regularizată cu cele două sisteme modulare, etapele din exterior însumează 38.204 T. Diferența de 20.156 T între intervalele măsurate nu este o economie globală. Comparația corectă adaugă mai întâi costul celor două nuclee, fiecare cu propriile cerințe de spațiu.
