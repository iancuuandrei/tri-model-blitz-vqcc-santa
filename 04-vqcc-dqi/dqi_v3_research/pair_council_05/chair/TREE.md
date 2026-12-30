<!-- SPDX-License-Identifier: Apache-2.0 -->
# Împărțire după biții pozițiilor, cu 851 de biți între niveluri

**VERIFIED, valori și stocare.** Avem o alternativă completă la extragerea succesivă a câte două rădăcini la nivel algebric. Intrarea este (N₁,D) din [H Astra](../astra_link/MATH.md), adică 70 de cuvinte din corp. Ieșirea reprezintă cele 35 de perechi în ordine numerică, inclusiv zerourile de umplere. La fiecare dintre cele 12 niveluri publice, întreaga stare matematică se poate scrie în **851 de biți**, fără liste auxiliare de grade sau alegeri de ramură. Prețul în T și vârful în timpul calculului rămân necunoscute.

## 1. De ce se poate schimba arborele anterior

[Neon global](../../pair_council_04/neon_global/REPORT.md) a analizat o împărțire în grade prestabilite 17 și 18. Când rădăcinile nule ajung în ambii copii, cei doi numitori nu sunt coprimi. Acea obiecție nu se aplică unei împărțiri după valoarea unui bit al poziției. Gradele copiilor devin variabile, dar **toate umplerile urmează aceeași ramură**. Trebuie rezolvate separat separarea polinoamelor și reprezentarea gradelor.

## 2. Operația pe o ramură

Într-un nod de grad r avem o fracție N/D=Σ gₓ/(X+x) cu gₓ≠0 pe punctele reale. D conține și eventualul factor de umplere Xᵐ. Păstrăm acest factor în N și D. Pentru bitul j, alegem αⱼ astfel încât Tr(αⱼx) să fie bitul j al etichetei. Produsul următor se calculează în F[X]/D, cu reziduul de grad sub r.

    T = Tr(αⱼ X) mod D,     B = N T mod D.

Conform [identității pentru numărător](PROJECTOR.md), B/D reprezintă exact punctele cu bitul unu. La fiecare punct real selectat, B(x)=N(x)=gₓD′(x)≠0. La fiecare punct real neselectat, B(x)=0. Avem și Xᵐ | B. Rezultă următoarea împărțire exactă, cu gcd monic.

    D_L = gcd(D,B),        D_R = D/D_L,
    N_L = (N+B)/D_R,       N_R = B/D_L.

Dacă B=0 atunci D_L=D. Dacă toți factorii merg la dreapta și nu există umplere, D_L=1. Omitem nodurile de grad zero. Un nod gol se interpretează drept (0,1). Inversa este exclusiv polinomială.

    D = D_L D_R,           N = N_L D_R + N_R D_L.

După ultimul bit, fiecare frunză reală are D=X+x și N=gₓ. Singura frunză care poate avea grad mai mare decât unu este cea a zerourilor, cu D=Xᵐ și N=0. Citirea copiilor de la stânga la dreapta produce exact ordinea cerută de fază. Niciun pas de despărțire nu primește rădăcini din referință.

## 3. Unde încap gradele

La o tăietură publică fixă a arborelui, prefixele binare posibile sunt disjuncte. Notez lungimile lor cu hᵢ. Pentru un nod nevid cu rᵢ sloturi, coeficientul lui X^(rᵢ−1) în Dᵢ este XOR-ul tuturor pozițiilor sale. Cei hᵢ biți superiori sunt cunoscuți exact din prefix și paritatea lui rᵢ. Îi putem omite. Dacă I este mulțimea prefixelor ocupate, datele polinomiale cer

    840 − Σ_{i∈I} hᵢ biți.

Vreau să descriu gradele și identitatea tuturor nodurilor nevide în 11+Σ hᵢ biți. Pentru b=|I|, gradele pozitive care însumează 35 au C(34,b−1) posibilități. Folosesc [inegalitatea lui Kraft pentru coduri prefix, MIT §6.1.1](https://mtlsites.mit.edu/Courses/6.050/2014/notes/chapter6.pdf#page=2). Pun pᵢ=2^(−hᵢ). Disjuncția dă Σ pᵢ≤1. Fiecare produs cu b indici diferiți apare de b! ori în dezvoltarea lui (Σ pᵢ)^b. Astfel suma necesară, înainte de cei 11 biți comuni, este cel mult

    Σ_{b=1}^{35} C(34,b−1) Σ_{|I|=b} ∏_{i∈I} pᵢ
    ≤ Σ_{b=1}^{35} C(34,b−1)/b!
    = 1602,505685840843… < 2048.

Deci lungimile cerute admit un cod prefix. Antetul și coeficienții însumează exact 851 de biți. Rezultatul este valabil inclusiv pentru o tăietură cu adâncimi diferite, dacă tăietura este publică. Nu susținem că 851 este minimul global. La adâncimea uniformă 4 ajung 10 biți suplimentari pentru acest cod. La adâncimi mari am inclus compoziții care pot fi imposibile. Estimarea este deliberat o majorare.

## 4. Codarea efectivă

[Implementarea C++](tree.cpp) folosește adâncimi uniforme h=1…12. Pentru b noduri nevide, numărul de antete este M_b=C(2ʰ,b) C(34,b−1). Alegem coduri canonice de lungime 11+hb. Începutul intervalului pentru b este sfârșitul exclusiv al celui precedent deplasat cu h poziții spre stânga. În interval, indexul este rangul combinatoric al prefixelor ocupate înmulțit cu C(34,b−1), plus rangul celor b−1 tăieturi între cele 35 de sloturi. Codul este citit fără a cunoaște b. După antet urmează, în ordinea prefixelor, Nᵢ și restul coeficienților lui Dᵢ. În fișierul de test folosim 107 octeți pe înregistrare, dintre care ultimii cinci biți sunt zero și nu sunt citiți.

[Scriptul de test](tree.py) verifică exact suma rațională și toate frontierele. Pe 102.400 de probe din wₖ² și 154 dirijate face la fiecare nivel separare, serializare, citire fără metadate externe și compararea fiecărui coeficient. La frunze compară toate perechile cu referința. La întoarcere combină exclusiv frații din starea curentă și recodează frontierele, inclusiv o verificare octet cu octet la nivelul patru. Refacerea finală se compară cu ambii polinomi inițiali. [Zero erori în registrul experimentului](../receipts/tree.json). Intrarea de test N₁ a fost calculată din momente și D prin formula triunghiulară. Tabelele clasice, matricile de comparație și operațiile condiționate de date din test nu reprezintă spațiu de lucru cuantic.

## 5. Primul test pentru o implementare în porți

**PROJECTED, doar aritmetică de recombinare.** Cu grade cunoscute m,n>0, m+n=r, separăm părțile monice. Ceilalți termeni ai celor două produse se pot interpola în r−1 puncte. La fiecare punct avem un produs pentru D și două pentru N. [Recurența de control](tree.py) maximizează suma r−1 pentru nodurile care au efectiv doi copii nevidi. Rezultă 342 cu umplere și 327 fără. La trei produse de corp per punct, prima estimare este 1.026 produse, adică 43.092 T pentru acele produse izolate cu multiplicatorul de 42 CCX. Acesta nu este un program coerent cu prețul de 43.092 T. Ar folosi gradele pentru a alege ce operații se execută. Nu include rutarea, evaluarea măștilor, scindarea, conversia de cod sau eliberarea surselor.

Înainte de o proiecție de scor este necesar un pas complet pe o singură ramură cu grad variabil. La Q=876 sunt 25 de fire libere la o frontieră de 851 de biți. Prima țintă este ca ambii copii să poată fi produși și părintele refăcut fără a aloca încă un polinom dens. Trebuie de asemenea plătită conversia ultimului nivel în cele 750 de fire ale fazei. Acest arbore este alternativ extracției pe perechi. Nu se însumează o economie din el cu subtotalul de 166.618 T.


## 6. Legătura directă cu transferul Witt

[Sinteza Astra](../synthesis/SYNTHESIS_1.md) codifică o pereche neordonată de prefixe de nouă biți A,B prin (A+B,AB) peste GF(512), cu adunarea Witt pe două componente. Acest corp servește numai la codarea prefixelor. Dacă A=B, a doua componentă este A² și nu se pierde identitatea ferestrei.

O singură stare serializată la nivelul nouă permite să lucrăm cu toate cele 14 grade AB. Folosim toate cele 35 de sloturi inițiale, inclusiv cele deja eliminate în arhitectura secvențială. Dacă un nod are d sloturi și există j poziții strict la dreapta sa, contribuția la perechea cerută pentru gradul r este

    fᵣ(j+d) − fᵣ(j),     fᵣ(z)=min(2,max(0,z−r+2)).

Limitarea la doi contează la reutilizarea aceleiași tăieturi pentru toate gradele. Pentru z>r nu trebuie numărate poziții extrase mai devreme. Pentru o contribuție egală cu unu la prefixul t, actualizarea este (s,p)←(s+t,p+st) cu s vechi. Pentru două locuri adaug (0,t²). La întoarcere parcurg nodurile invers și refac s înainte de a plăti st. Această evaluare este o funcție de antetul de grade. Nu are nevoie să evalueze D în fiecare dintre cele 512 ferestre.

[Funcția C++](tree_witt.cpp) primește doar înregistrarea de 851 de biți din acel nivel și tabla publică pentru GF(512). [Scriptul](tree_witt.py) leagă decodorul Astra de datele din arbore. Pe 102.400 de probe din wₖ² s-au verificat 1.433.600 de perechi de prefixe, dintre care 211.279 cu componente egale. Pe cele 154 dirijate s-au verificat 2.156 de perechi. Zero neconcordanțe, inclusiv la anularea tuturor acumulatoarelor. [Rezultat](../receipts/tree_witt.json).

Aceasta nu autorizează adunarea costului sufixelor din lanțul vechi. Acolo este disponibil câte un Dᵣ complet, iar aici avem polinoamele copiilor. Dacă mergem până la nivelul 12, frunzele livrează perechile direct. Transferul Witt este o probă separată că informația pentru cererile intermediare există în starea compactă. Nu trebuie calculat pentru a obține frunzele.
