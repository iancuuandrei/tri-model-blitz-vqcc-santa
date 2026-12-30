<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cât din J₃₅ poate fi liniar sau pătratic

**VERIFIED, domeniu.** Alegem pozițiile în ordine numerică. Pentru r sloturi, Jᵣ păstrează S₀,S₁ și scrie restul de 2r−4 momente R împreună cu s=a+b și p=ab. Separăm două argumente cu ipoteze diferite.

## Independența față de intrări afine

Presupun că o formă liniară binară L(R)+A(s)+B(p) este afină în S. Intrările cu zero sau un singur punct determină întreaga expresie afină. Ea trebuie să fie L aplicată primelor 2r−4 momente inițiale, prin Vandermonde. La k=r−1 se scoate un punct x cu valoarea g. Rezultă L(g·v(x))=A(x), cu v de lungime 2r−4. Variația lui g≠0 dă L(g·v(x))=0 și A(x)=0, fiindcă orice element este suma a două elemente nenule. Sunt destule alegeri ale minimului x pentru a genera ambele spații. La k=r aleg 1 și b ca prime poziții. Atunci p=b, iar b variază pe un set de mai mult de jumătate din corp, deci și B este nulă.

Ca în [argumentul pentru P](DEGREE.md), fiecare dintre cele două capete are rang afin complet și există doar doi martori de câte 12 biți păstrați identic. Rezultă cel puțin 12(2r−2) produse pe sens pentru operația izolată. La r=35 înseamnă 816. Pe 16 operații independente în ambele sensuri rezultă 14.592 de produse. Putem fixa la zero toate sloturile anterioare, deci fiecare promisiune mai mică este disponibilă. Precalculul neliniar reutilizat între pași ar cere un alt argument.

## Independența față de funcții pătratice în sufix

Extind [certificatul pentru R](DEGREE.md). Dacă L(R)+A(s)+B(p) ar fi de grad binar cel mult doi în sufix cu dependență arbitrară de prefix, aplic aceeași matrice de anulare pe fiecare familie în care toate amplitudinile sunt înmulțite cu un scalar λ nenul. Pozițiile ordonate nu se modifică. Adun două egalități pentru λ și μ. Termenii A și B dispar, iar λ+μ poate fi orice scalar. Prin rangul 66 în corp rezultă L=0. Rămâne de evaluat spațiul produs de biții lui s și p separat.

[Programul](quad_rank.py) aplică aceleași matrici de anulare pe cuvintele binare s,p. La 34 de puncte obțin rangul 11. La 35 de puncte obțin mai întâi 22. Am adăugat o familie cu y=2617/(x+1) și g′=g(x+1)⁶⁸ după eliminarea clasei ce conține x=1. Pentru i≤68 avem S′ᵢ=2617ⁱ Σg(x+1)^(68−i), o combinație liniară de momente inițiale fixe. Folosesc direct cei 12 biți ai lui S′₆₉ drept parametru și refac matricea de anulare. Rangul crește la 23. Valoarea 2617 a fost aleasă printr-o [căutare finită a unei poziții care distinge un bit superior](project.py).

Rezultă dimensiuni de cel puțin 803 și 815 pentru ieșirile R,s,p modulo funcțiile pătratice în sufix, pe familiile k=34 și 35. Aceste cifre sunt martori de rang, nu limite superioare pe ansamblul tuturor intrărilor. Testul inițial cu două familii nu a certificat toți cei 816 biți. Separat, limita afină de 816 de mai sus privește întreaga promisiune. [Rezultatele testului](../receipts/quad_rank.json) păstrează amprentele matricelor.
