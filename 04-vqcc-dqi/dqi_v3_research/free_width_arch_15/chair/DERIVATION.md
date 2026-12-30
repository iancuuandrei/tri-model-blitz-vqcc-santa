<!-- SPDX-License-Identifier: Apache-2.0 -->
# Istoricul reversibil al pivoților

## De la două decizii la un singur bit pe treaptă

Lucrăm peste GF(4096), cu polinomul public Q=X²+X+2048. În formule, Q desemnează polinomul. În tabelele de cost, Q este numărul de qubiți. Folosim [împachetarea cu surplus inversat](../../free_width_arch_12/neon_regular/REPORT.md). La ceasul m, lungimile celor două rânduri sunt m+1+r și m−r. Partea cu r coeficienți suplimentari se află în ordine inversă la capătul celuilalt rând.

Notăm prin b schimbarea de roluri la Q|C, C≠0 și prin f pasul obișnuit din stare dezechilibrată. Pe coborâre avem

    f = [r>0] ∧ ¬b
    r′ = r + b − f
    b = [r′>0] ∧ ¬f.

Ultima formulă este exactă. Dacă b=1, avem r′>0 și f=0. Dacă b=0, fie f=1, fie r=r′=0. [Circuitul](compact.py) construiește f pe un fir liber, schimbă r și șterge b cu ultima relație. La urcare inversează pașii. În centru schimbă momentul actualizării lui r ca să folosească dezechilibrul din partea interioară a treptei. Pozițiile 17 și 2 au câte o tranziție interzisă. Sunt suficiente 16 fire de istoric, 8 pentru înălțime și unul pentru oprire.

Înaintea împărțirii, calculăm tᵢ=[Xⁱ|A și Xⁱ|B] din coeficienții în baza monomială. Pe domeniul locatorului cu rădăcini simple nenule și completare cu zerouri, gcd(A,B)=λXˢ. Pe datele sintetice folosim aceeași ipoteză. Prin inducție tᵢ=[s≥i]. Trecerea de la A la A+τB nu schimbă idealul. Când C se anulează, gradul lui B și divizibilitatea cu Xˢ forțează r=0, m=s, după [argumentul pentru oprirea autentică](../../free_width_arch_12/neon_regular/REPORT.md). Prin urmare, pentru m≥3 avem

    bₘ = [C mod Q = 0] ⊕ (tₘ ⊕ tₘ₊₁).

La m=17 luăm t₁₈=0. Suprascriem markerul tₘ⊕tₘ₊₁ cu bₘ înainte de a-l înlocui cu fₘ. La retur refacem markerul. Dacă r=m−1, C este un scalar nenul și primul cuvânt de rest este deja nenul, indiferent de surplusul din al doilea. La m=1,2 folosim testul scurt anterior. Ridicarea temporară a lui C la oprire folosește valoarea de capăt nenulă din B. Validitatea testului pe sufixul de după ridicare este verificată de [testul tuturor scărilor](../../free_width_arch_12/chair/marker.py).

Plata semnelor la cele patru vizite la același pivot folosește [serviciul cu plată amânată](../../free_width_arch_12/chair/deferred.py). Rămân 16×102=1.632 de indici de măsurare peste centru la interfața izolată. Fiecare semn se stinge la recuperarea valorii corespunzătoare. În simularea conectată se adaugă 1.056 de la celelalte operații.

## Comutări între aceleași două liste

La granița exterioară dintre m+1 și m, listele sunt exact Bₘ=Cₘ₊₁ și Cₘ=Bₘ₊₁[2:]. Cele două permutări folosesc aceleași perechi de fire. Aplicăm prima pe primele două cuvinte înainte de testul pivotului și a doua după test. Pe restul de m−2 cuvinte, o singură permutare comandată de fₘ₊₁⊕bₘ produce același rezultat. Coeficientul conducător citit în test rămâne în afara acestor perechi. În centru nu intervine niciun test de date, deci putem combina întreaga permutare. [Contorizarea](merged.py) dă 4×12×Σₘ₌₃…₁₅(m−2)=4.368 T și 4×12×(35+27)=2.976 T, inclusiv ambele sensuri. Numărul de măsurări rămâne identic.

## Centrul în baza Q

[Implementarea](grid.py) păstrează coordonatele 1,X,Q,XQ,… și în centru. Pentru treptele 2…9, Qz+γ se obține introducând cele două cuvinte ale lui γ în fața lui z. Pentru treptele 10…17, eliminarea primelor două cuvinte din Qz lasă z. Coeficientul de ordin 2p−1 din x modulo Qᵖ este x₂ₚ₋₁. Același coeficient din Xx este x₂ₚ₋₂+x₂ₚ₋₁, deoarece X²=Q+X+2048. Cele două citiri formează matricea simetrică [[0,1],[1,1]]. Inversa folosește aceleași două cuvinte. Termenul final de grad 16 este neschimbat, fiindcă Q este monic. Nu rămâne nicio schimbare de bază dependentă de r la îmbinare sau la trunchiere.

Pe porți se calculează produsul întreg ca (d·QP) div Q și fereastra înaltă ca (d·P) div Q. Secționarea minimizează numărul de produse pe intervale cu cel mult trei cuvinte mascate simultan. La transpusă formăm o singură valoare temporară pentru fiecare coordonată mascată, o adunăm condiționat și corectăm toate semnele HMR prin coloana explicită a lui a+bX. Pentru indicele par j contribuția este a·yⱼ+b·yⱼ₊₁. La indicele impar se adaugă b·(yⱼ+2048yⱼ₋₁). În fereastra înaltă luăm y₀=y₁=0 și decalăm restul cu două poziții.

## Istoric în cifrele nule la 889 Q

La schimbarea de roluri b=1, cifra α este exact zero. Un zero α obișnuit rămâne permis. [Stiva](stack.py) este identificată prin h, indicele ultimului eveniment minus doi, cu 0 pentru stiva goală. Variabila d codifică momentul la care înălțimea revine la zero dacă nu mai apare nicio creștere. Pentru m≤16 avem rₘ=max(0,m−1−d). Inițial d=15, iar r₁₇=0 este cunoscut. Un pas obișnuit lasă h și d. La b=1 scriem vechile valori în opt biți ai lui α și le înlocuim prin

    h′ = m−2
    d′ = m−3−rₘ.

La m=17 rezultă direct d′=14. În rest d′=min(m−1,d)−2. Capacitatea rₘ≤m−3 la eveniment asigură d′≥0. La citire, h′=m−2 identifică exact evenimentul. Desfacem mai întâi formula, apoi refacem registrele din biții salvați. Pe prima traversare a centrului, un al doilea indice de patru biți înlănțuie în sens opus evenimentele deja citite. Aceste legături se șterg la a doua traversare. Nicio decizie de pe bandă nu este citită din simulator.

În varianta [cu mai multe cuvinte libere](queue_fold.py), înainte de m, jumătățile superioare ale cifrelor m+1…m+r sunt zero. Un pas special adaugă αₘ=0. Un pas obișnuit cu r≥2 are nevoie de r−1 zerouri la m…m+r−2. Schimbăm jumătatea superioară a lui αₘ cu poziția m+2⌊r/2⌋. Aceasta este una dintre cele două poziții care ies din interval. La r≤1 nu trebuie păstrată nicio poziție. Putem astfel ascunde surplusul de la capătul lui C în pozițiile garantate zero și executa un produs comun de lungime completă. Inversăm imediat aceste schimburi. La r=m−1, poziția m+1 ține temporar al doilea cuvânt al pivotului pe durata împărțirii. La acel apel sunt ocupate exact 852 de fire de date, 4 pentru oprire, 4 pentru h, 4 pentru d și un control. Cele 24 de fire rămase până la 889 sunt suficiente.

[Testul exhaustiv al controlului](paths.py) enumeră toate traseele de la r₁₇=0 la r₁=0 cu +1, −1 și staționare numai la 0. Verifică valorile la citire, condiția de zero la fiecare împrumut, faza și refacerea cuvintelor. Etichetele tranzițiilor sunt furnizate exclusiv în acest test izolat. Simulările aritmetice își generează deciziile din date.

## Un singur temporar pentru două cuvinte înalte

Pentru o pereche aliniată x+yX și cifra a+bX produsul are coordonatele

    ax+2048by,   (a+b)(x+y)+ax,   by.

[Programul](two_words.py) parcurge y, x+y, x în același temporar. Fiecare valoare a lui x sau y este mascată individual. Prima deschidere și două adunări condiționate costă 36 T. Ultima măsurare se plătește pentru x, valoarea reală la eliberare. Față de două poziții separate, câștigul este 4×42+24−(3×42+36)=30 T. Apar 28 de perechi pe trecere și patru treceri. Reducerea este 3.360 T în total.
