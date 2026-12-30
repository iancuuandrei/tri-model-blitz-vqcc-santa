<!-- SPDX-License-Identifier: Apache-2.0 -->
# Trei plieri cu câte două ieșiri pentru fiecare numărător

**VERIFIED, valori.** Pornim din (N,D) sau din perechea ponderată (N_M,D). Obținem direct h=9 cu trei plieri, fără variabila Taylor. Am verificat ambele intrări și inversa pe 116.993 de probe pentru fiecare. [Implementare](thin.cpp) · [Test](thin.py) · [Valori și numărători](../receipts/thin.json)

**PROJECTED, preț parțial.** În modelul de înmulțiri în GF(4096), apar 595 de produse variabil–variabil. La 42 T fiecare rezultă 24.990 T pentru aritmetica celor trei plieri pe sensul înainte. Nu includem alocarea rezultatelor, transportul între plieri, citirea coeficienților locali, împărțirile, refacerea auxiliarelor, H sau returul. Nu avem o sinteză completă de 24.990 T.

## 1. De unde vine reducerea

[Neon](../neon_joint/REPORT.md) a aplicat direct proiecția X⁸+X normei deformate R6. La o grupă nenulă de mărime opt, locatorul este predeterminat. Astfel ajunge ordinul șapte al deformării. Modelul dens propus acolo folosește 4.725 de produse, echivalente cu 198.450 T. Împreună cu observația că [opt momente locale sunt suficiente](DIRECT.md), putem elimina complet parametrul formal. Păstrăm simultan mai multe funcționale cu numitor comun.

Fie D monic de grad 35 și T unul dintre numărători, grad sub 35. Fie η nenul, Y=X(X+η). Numitorul următor este D₊(Y)=D(X)D(X+η). La un punct public y=z(z+η), calculăm

    a=T(z) D(z+η),       b=T(z+η) D(z)
    T₀(y)=(a+b)/η,       T₁(y)=(z a+(z+η)b)/η.

Aceste expresii sunt neschimbate prin z↔z+η. Sunt polinoame în y, de grad cel mult 34 pentru cele două ieșiri T. În a doua expresie termenii potențiali de grad 70 în z se anulează. Dacă T/D=Σ hₓ/(X+x), împărțind identitățile prin D₊ și verificând termen cu termen obținem

    T₀/D₊=Σ hₓ/(Y+x(x+η))
    T₁/D₊=Σ x hₓ/(Y+x(x+η)).

Demonstrația rațională se transformă în identitate polinomială înainte de evaluare. Nu împărțim niciodată prin D(z) sau D(z+η). Acest detaliu permite puncte de interpolare care sunt chiar rădăcini, precum și două rădăcini în aceeași pereche.

În fiecare pas alegem 35 de imagini distincte ale unor perechi publice. Cei 35 de coeficienți nemonici ai lui D₊ se obțin prin interpolarea valorilor D₊(y)+y³⁵. Pentru T₀ și T₁ sunt suficiente cele 35 de valori directe. Cu coeficienți publici toate aceste operații sunt liniare sau afine pe biți.

| Pas | Numărători de intrare | Numărători de ieșire | Produse variabile |
|---|---:|---:|---:|
| 1 | 1 | 2 | 35×3 = 105 |
| 2 | 2 | 4 | 35×5 = 175 |
| 3 | 4 | 8 | 35×9 = 315 |
| **Total** | | | **595** |

Prețul de două produse pentru un numărător și un punct folosește ambele ieșiri. Înmulțirea cu z, adunarea și împărțirea prin η sunt operații cu constante. Prețul unei evaluări independente a ambelor ieșiri ar supraestima munca comună.

## 2. Interfața finală

Folosim φ₀=X, ηⱼ=φⱼ(eⱼ) pentru vectorii bazei lui GF(8) și φⱼ₊₁=φⱼ²+ηⱼφⱼ. După trei pași φ₃=X⁸+X. Numărătorul de indice r, cu r între 0 și 7, corespunde ponderii

    gₓ · ∏_{j cu bitul j din r egal cu 1} φⱼ(x).

Cele opt produse de polinoame sunt monice de grade 0…7. Schimbarea la puterile lui X este triunghiulară, constantă și inversabilă. Pentru prefixul p și yₚ=φ₃(bₚ), să fie m multiplicitatea lui yₚ în F=D₊ la nivelul final. Dacă T este un canal de ieșire,

    [Z^(m−1)] T(yₚ+Z) / [Z^m] F(yₚ+Z)

dă suma ponderilor canalului în acel grup. Numitorul este nenul chiar și când m este par. După schimbarea de bază și translație rezultă cele opt momente pe sufixe. [Funcția local](pencil.cpp) folosește un gcd cu Y⁸+Y. Toate zerourile de umplere se restituie din m și gradul real al grupei. Un prefix zero cu m>8 rămâne valid.

Avem aceeași reprezentare finală ca în testul pe matrice Hankel, inclusiv 17 anulări complete ale primei sume pe lotul ponderat și 25.567 de grupe dirijate cu toate cele opt sufixe ocupate. [A doua implementare](weighted.cpp) recompune direct părintele din frontiera de nivel 9. Etichetele individuale ale intrării au fost folosite doar la pregătirea probelor și pentru comparații.

## 3. Ce s-a executat efectiv pe porți

**VERIFIED.** La prima pliere η=1. [Circuitul](sites.py) pune D(z),D(z+1) pe două cuvinte deja ocupate ale locatorului, iar N(z),N(z+1) pe două din numărător. Transformarea este o schimbare liniară inversabilă pe partea nemonică, cu porți X pentru termenul monic. În 36 de fire curate formează cele trei produse și le combină prin CX în valorile F,T₀,T₁. Un consumator ipotetic le-ar putea citi la acest punct dacă le păstrează intacte și își găsește spațiul de lucru.

În test, fiecare rezultat este comparat cu un [calcul independent pe factori](sites.cpp). După anularea CX, fiecare bit al celor trei produse este măsurat și faza se plătește din formele biliniare încă disponibile. Refacem baza și repetăm. Pentru 35 de puncte costul este 4.410 CCX și 1.260 HMR pe probă, la Q=876. Am verificat 147.411.180 de coeficienți HMR în [lotul complet](../receipts/sites.json), inclusiv situațiile în care punctul public lovește unul sau mai mulți factori.

**Limita de spațiu.** După fiecare citire starea este din nou (N,D,0). Nu rămân 35 de triple disponibile simultan. O materializare densă ar cere deja 3×35×12=1.260 de fire după prima pliere. La a treia ar cere 9×35×12=3.780. Următoarea problemă este consumul în ordine a acestor valori sau o reprezentare în care informația dependentă este suprascrisă. O modalitate de a măsura rezultatele și a plăti fazele nu păstrează valorile ca ieșire clasică.

## 4. Toți coeficienții proiectați prin XOR într-un registru ocupat

**VERIFIED, porți.** [locator9.py](locator9.py) realizează (N,D) → (N+F₍<35₎,D) pe cele 840 de fire de date cu cel mult 36 de auxiliare curate. Aici F este proiecția monică de grad 35 care păstrează multiplicitățile și umplerea. Diferă în general de polinomul fără repetiții G₁ din [sinteza Astra](../synthesis/SYNTHESIS.md).

La 35 de centre distincte modulo GF(8) folosim identitatea

    F(y) = ∏_{v∈GF(8)} D(x+v),      y=x⁸+x.

Împărțirea lui D la X⁸+X+y și evaluarea restului pe cele opt puncte este o schimbare afină inversabilă. Pozițiile superioare rețin câtul. Scriem P produsul primelor patru evaluări. Formăm două produse de câte două, formăm P și le ștergem pe primele două prin HMR. Celelalte două perechi dau c și e. Suntem la trei cuvinte curate consumate. Alegem cuvântul z de la indicele 8 din câtul stocat. Nu impunem nicio valoare inițială pentru z.

    z ← z + ce
    N ← N + L_y Pz
    z ← z + ce
    N ← N + L_y Pz

L_y este vectorul public al coeficienților de interpolare. Cele două contribuții inițiale ale lui z se anulează, iar cuvântul z este restaurat. După ștergerea lui c și e, refacem cele două produse care permit ștergerea lui P. Inversăm schimbarea de bază. Termenul monic y³⁵ este corectat prin X. Niciun factor D(x+v) nu trebuie inversat.

Cei 11 produși la fiecare din cele 35 de puncte dau 16.170 CCX pe sens. [Testul](../receipts/locator9.json) verifică ambele sensuri, inclusiv 343.959.420 de coeficienți HMR pe sens și restaurarea cuvântului împrumutat. Acest preț include interpolarea liniară în destinație. N+F este singurul registru modificat. Un consumator care pretinde că vede separat N și F ar avea nevoie de încă o construcție.
