<!-- SPDX-License-Identifier: Apache-2.0 -->
# Extragerea la un singur loc pătratic și prima coloană

Calculăm în GF(4096), cu q=X²+X+2048. Este ireductibil fiindcă urma absolută a lui 2048 este unu. S este seria de la infinit a celor 70 de momente, S=P/D până la precizia de intrare și m=deg D≤35. Folosim H, partea polinomială a lui q³⁵ S. Este o transformare liniară inversabilă a celor 70 de cuvinte. Numărătorul ponderat A=q³⁵P+HD are grad sub m, iar H=A/D modulo q³⁵. Amplificarea prin q³⁵ în punctele de suport este independentă de intrare.

[Studiul 12](../../free_width_arch_12/max_bridge/REPORT.md) a folosit această interpolare, extragere în coordonate conjugate și un transfer modular pentru recuperarea lui P. Aici folosim altă recurență la extragere și cerem direct A, în loc de a calcula cofactorul invers.

## Recurența pe cuvinte

Începem cu U=H, V=1, F=1, G=0. Dacă U este nenul la precizia curentă, definim e=ord_q U, h=2e+1 și d=V/(U/qᵉ) mod qᵉ⁺¹. Avem deg d≤h. Actualizăm

    U′=(V+d U/qᵉ)/qᵉ⁺¹,    V′=U/qᵉ,
    F′=dF+qᵉ⁺¹G,           G′=qᵉF.

Precizia scade cu h, socotită în cifre de 24 biți. Lungimea până la oprire este m prin argumentul de grad din studiul 12. Identitatea FV+qGU=1 se păstrează direct prin substituție. Pentru L=FU și W=GV rezultă

    d=(L/qᵉ)⁻¹ mod qᵉ⁺¹,
    qʰ L′=qᵉd+d²L+qʰW,
    W′=L.

În prima egalitate folosim FV=1 mod qᵉ⁺¹. În a doua, termenii dFV și qdGU se adună la d. Pozițiile anulate în numărător se verifică înainte de împărțire. [Implementarea pentru toate salturile](odd.py) scrie e cifre nule urmate de e+1 cifre ale lui d. Prima cifră din d este nenulă, iar celelalte pot avea orice valoare. Un sufix integral nul înseamnă oprire.

Pentru e=0, scriem d=a+bX și c=d² mod q. În coordonatele q, dacă Lᵢ=u+vX, atunci produsul d²Lᵢ are drept rest cLᵢ mod q și drept cât b²(u+v+vX). Termenul cu d independent de L dispare după împărțire. [Pasul vectorizat](placed.py) este

    L′ᵢ = c Lᵢ₊₁ + b² conjugat(Lᵢ) + Wᵢ.

Acesta evită inversările lungi ale seriilor la calculul de referință. Cele două cozi L și W sunt încă accesibile simultan în programul numeric. Nu le considerăm disponibile într-un singur registru de 840 biți.

## De ce putem elimina inversarea modulară de la sfârșit

Scriem M(d,e)=[[d,qᵉ⁺¹],[qᵉ,0]], J=diag(q,1). Atunci MJ=JMᵀ pentru orice e. Dacă produsul în ordinea citirii este T=[[D,qG],[A,qB]], produsul inversat pe blocuri este JTᵀJ⁻¹. Primul său rând este (D,qA). Aplicarea actualizării lui F,G în ordinea inversă reconstruiește direct D,A la aceeași scară. Se păstrează ordinea internă a coeficienților fiecărui bloc. La retur, e este ordinul lui G′ la q. După eliminarea lui qᵉ din G′, refacem d prin F′/F mod qᵉ⁺¹, apoi G prin împărțire exactă. Această direcție citește doar cele două polinoame. Un test separat reconstruiește H din raportul A/D și toate cele 70 de momente, inclusiv la salturi lungi.

Pentru h₀=35−m păstrăm în ambele rânduri factorul Xʰ⁰. La orice rădăcină nenulă r avem

    A*(r)/(D*)′(r) = q(r)³⁵ P(r)/D′(r).

În [scanarea densă](twisted.py) aplicăm înmulțirea liniară prin 1/(r q(r)³⁵) pe valoarea evaluată înaintea celor 12 contribuții binare, apoi inversa liniară. Factorul 1/r provine din convenția Sᵢ=Σ rⁱ⁺¹e(r). În varianta cu patru monomii, înmulțirea cu 1/q(r)³⁵ se compune direct cu măștile publice. Nu se calculează inversa unui cuvânt cuantic la fiecare punct. Niciun factor nu este zero în corpul de bază.

## Porțile pentru toate ceasurile simple

[Programul de porți](first_column.py) pornește cu banda de 35 de perechi deja scrisă. O citește de la capăt pe pini cunoscuți, fără teste de greutate sau lungime livrate de simulator. După r ceasuri, F are r+1 locuri, G are r. Într-un ceas inactiv, d=0 și starea de la intrare este (Xʳ,0). Inversăm bitul unitate din Fᵣ condiționat de d=0, deci perechea devine nulă. Aplicăm transformarea comună (dF+qG,F). La ieșire, al doilea rând este nul modulo q exact pentru ceasul inactiv. Un bit condiționat în noul coeficient de grad r+1 instalează Xʳ⁺¹. Pentru ceasurile active, F mod q este mereu nenul prin inducție din d mod q nenul.

La dus scriem dF în r+2 evaluări pe o destinație care conține qG. La retur separăm restul și câtul la q. Restul este d·(F mod q) în extensie. După corecția publică a câtului cu restul, r evaluări sunt suficiente pentru G. Restabilim d cu un produs de 99 T și o normalizare în două jumătăți, 372 T în total. Plata măsurărilor lui d folosește direct d restaurat.

- Primul ceas folosește 34 T pe sens. Celelalte folosesc câte 46 T pentru marcaje pe sens.
- La dus, 34+Σᵣ₌₁…₃₄(46+42(r+2))=29.444 T.
- La retur, 34+Σᵣ₌₁…₃₄(46+42r+372)=39.236 T.
- Cele 34×24=816 semne trec peste scanare și sunt verificate individual, la fel ca semnele locale. Vârful este 840+12+24+1=877 Q.

[Recipisa porților](../receipts/first_column.json) include și 4.608 cazuri sintetice cu toate lungimile de la 0 la 35. Pe ele se verifică sinteza singură, fiindcă o bandă arbitrară de cifre unitare nu garantează un locator cu grad maxim și rădăcini simple.
