<!-- SPDX-License-Identifier: Apache-2.0 -->
# Din momente în reflexii, inclusiv la pivot nul

**103.078 de cazuri, zero erori la nivel de cuvinte.** Conversia celor 70 de momente tratează cele 2.120 de intrări cu poli interni prin blocuri impare. Pentru pași autonomi care materializează fiecare coadă pe domeniul complet, la 42 T pe produs, limita inferioară este **202.860 T dus-întors**. Acest model depășește obiectivul de 75.000 T.

## De ce dispar corelațiile

Lucrăm în caracteristica doi. Scriem c=1+z, u=z/c², S(u)=Σ sᵢuⁱ și W=(R+1)/z. Recurența pentru Uᵢ din [mirror70.py](../chair/mirror70.py) dă Σ Uᵢ(X)zⁱ=1/(c²+Xz), deci W=1/c+S(u)/c². Astfel S(u)=c(1+cW).

Din f=W/(1+zW) rezultă Z=f/(1+f)=W/(1+cW). Aplicația T(W)=W/(1+cW) este involutivă pe unitățile numitorului. Pentru a=f(0), t=a/(1+a) și Y=(Z+t)/z, substituția dă f′=Y/(1+zY), deci Z′=T(Y). La pasul următor W′=Y. Cum 1+cZ=(1+cW)⁻¹, obținem direct

    h=1/S(0),    t=1+h,    S′=(1/S+h)/u.

Parametrul a=1 corespunde exact lui S(0)=0. Nu se calculează inversa unui asemenea pivot.

## Blocurile și inversa

Dacă S=uᵈF, F(0)≠0, scriem 1/F=H+uᵈ⁺¹S′ cu grad H≤d. Blocul ocupă 2d+1 poziții. El conține d marcaje 1 urmate de 1+H₀,…,1+H_d. Un marcaj în interiorul părții de lungime cunoscută reprezintă un coeficient Hⱼ nul. Restul identic nul dă numai marcaje. Pentru o serie finită arbitrară, ultimul H poate fi trunchiat. Permutarea seriilor îl păstrează, iar conversia în polinom îl semnalează explicit.

La dus, programul inversează doar sufixul care începe cu prima unitate. Un contor semnat numără mai întâi zerourile, apoi pozițiile rămase din H. Niciun cuvânt emis nu mai este citit. La retur se recalculează decizia din prefixul de cod încă neconsumat și se inversează aceeași serie. Nu se transmit pivoți, lungimi sau o copie a momentelor. Recalcularea și ștergerea controalelor au cost fizic încă necunoscut.

Pentru S=N/D redus, D(0)≠0, definim L=max(2 deg D, 2 deg N+1), cu L(0)=0. Punând N=uᵈA, rezultă S′=((D+HA)/uᵈ⁺¹)/A. Numărătorul și numitorul rămân coprimi. Dacă deg D>deg N, termenul dominant din D supraviețuiește. Altfel, gradul lui A fixează maximul. În ambele cazuri L′=L−2d−1. La suportul RS de mărime w avem L=2w≤70. Blocurile reale sunt deci complete și se opresc exact la 2w.

## Dintr-un bloc în polinom și înapoi

Pentru polinomul curent P de lungime virtuală n+1, `P*=zⁿP(1/z)`. Notăm J=c²ᵈH(u). Formula nouă este

    Pnou = J(P+zP*) + zᵈ⁺¹P*.
    Pnou + Pnou* = zᵈ(P+zP*).

La d=0 se obține exact reflexia cu t=1+H₀. Orice ultim pas regulat produce o sumă de ordin zero. Prin urmare, un salt final cu d>0 nu poate fi înlocuit de o succesiune de reflexii regulate care păstrează P(0)≠0. Cum P(0)≠0 se păstrează, ordinul celei de-a doua sume recuperează d. Împărțirea prin zᵈ dă `P+zP*`. Eliminăm pe rând termenii Hⱼ zʲ c²⁽ᵈ⁻ʲ⁾ ai lui J folosind cele d+1 poziții joase ale lui Pnou. Restul este `zᵈ⁺¹P*`. P(1)=1 permite omiterea ultimului coeficient. Alinierea celorlalți la dreapta în 70 de cuvinte păstrează gradul virtual prin primul nenul, chiar când coeficientul omis e zero.

Pentru un d fix se poate folosi aceeași structură de perechi ca la reflexia simplă. Pornim din `zᵈ⁺¹P*` și adunăm Hⱼ în ambele poziții j și m−j, unde m=n+2d+1. Sumele perechilor dau mereu `zᵈ(P+zP*)`. Pentru j descrescător, folosim Hⱼ încă disponibil pentru a actualiza perechile i>j cu termenul de indice i−j din `c²⁽ᵈ⁻ʲ⁾(P+zP*)`, înmulțit cu Hⱼ. În perechea j îl înlocuim prin HⱼP₀. La mijloc, dacă există, corecția este zero. Inversa parcurge j crescător. Sunt (d+1)(⌊n/2⌋+1)+d(d+1)/2 produse de corp, inclusiv d+1 scalări în loc. Acest număr exclude rutarea și obținerea inversei lui P₀.

În varianta combinată, cele 70 de poziții conțin la stânga reziduul S în ordine inversă și la dreapta P fără ultimul coeficient. H și zerourile sale de prefix sunt chiar lângă P. La întoarcere, polinomul furnizează lungimea saltului și H înainte de inversarea sufixului. Astfel dispare recitirea prefixului de cod. Programul verifică tranziția pe cuvinte și folosește temporare pentru aritmetica polinomială.

Justificarea legăturii cu decodorul folosește matricea blocului

    M = [[0,uᵈ],[uᵈ⁺¹,H]],    det M = u²ᵈ⁺¹.

În produsul ordonat al matricelor, scriem ultimul rând (uB,D). Atunci Dnou=HD+uᵈ⁺¹B, Bnou=uᵈD, iar P=cⁿD+zcⁿ⁻¹B dă formula de mai sus. La n=2w, D este monic de grad w și deg B<w. Pentru N/D=S, determinantul impune NB=u²ʷ⁻¹ mod D, care fixează unic B. În notația veche a,b din decodor, cu numărătorul brut ν, avem νb=u²ʷ⁻² mod a prin determinantul actualizărilor de grad. Normalizarea D=a/a_w, N=ν/a_w dă B=u a_w b+b_{w−1}a, exact forma inversată a lui V din convert. Cazul w=0 dă P=1.

## Implementare și cost

Pentru o unitate de lungime l, normalizăm coeficienții pozitivi cu inversa constantei. Pe seria X cu termen constant 1 aplicăm X←X·Xʳ pentru r=2,4,16 și r<l. Exponentul compus este 255 dacă se folosesc toate straturile. X²⁵⁶=1 modulo uˡ, iar straturile omise ar fi identități. Coeficientul k se actualizează descrescător numai din indici strict mai mici. Renormalizarea dă inversa. În loturile CPU, tabelele de logaritmi citesc numai coeficienții încă vii ai stratului.

O a doua factorizare scrie X=A(v)+u B(v), v=u². Se formează D=B/A, apoi A′=A⁻¹/(1+vD²) recursiv și B′=DA′. Actualizările triunghiulare separă la jumătate sursa și destinația. Un bloc transversal p×q de tip Hankel cere cel mult p+q−1 produse prin interpolare transpusă. Pentru 1+vD² se cuplează doar paritățile opuse. Programul verifică toate formele de interpolare necesare și identitatea pe serii aleatoare, fără să pretindă o implementare fizică a lor.

**Limita locală.** Pe domeniul tuturor seriilor cu F₀≠0, coeficientul k≥1 din 1/F are forma F₀⁻² Fₖ + gₖ(F₀,…,Fₖ₋₁). Cei 12(l−1) biți rezultați sunt independenți liniar modulo intrări, constante și orice funcții ale pivotului. În orice relație nenulă, alegem ultimul k utilizat. Variația lui Fₖ ar trebui să dea aceeași formă liniară pentru două valori distincte ale lui F₀, imposibil deoarece diferența celor doi factori este nenulă și acționează inversabil. Dacă fiecare operație neliniară dependentă de coadă livrează cel mult 12 biți printr-un produs de corp, sunt necesare cel puțin l−1 produse. Pentru pași autonomi, fără rezultate neliniare auxiliare transmise între cozi, suma este 2.415 pe sens pentru traseul regulat de 70 de pași. La 42 T pe produs rezultă limita de mai sus. Ea nu acoperă reprezentări implicite, pași fuzionați, promisiuni restrânse asupra intrărilor sau circuite generale la nivel de bit.

Pe traseul regulat de 70 de pași, pe sens, recurența cu tampon separat folosește 59.570 de produse. Implementarea cu exponenți 3, 5, 17 folosește 46.786, inclusiv 4.830 de normalizări, plus 70 de inversări scalare. Pentru varianta pară/impară rezultă o limită superioară de 23.080 de produse. La 42 T pe produs, acestea ar însuma 1.938.720 T dus-întors numai pentru produse. Nu rezultă un cost fizic total.

## Verificare

Programul [check.py](check.py) verifică pe întregul lot reflexiile regulate până la primul pol, concordanța polinomului terminal cu `advance` și `convert`, apoi recuperarea codului și a momentelor. [receipt.json](receipt.json) include amprentele și martorii numerotați de la zero.

| Lot | Intrări | Pol intern | Erori |
|---|---:|---:|---:|
| Ponderat | 102.400 | 1.484 | 0 |
| Dirijat | 664 | 636 | 0 |
| Istoric | 14 | 0 | 0 |

În lotul ponderat apar 1.489 de blocuri cu d=1. Rândul 1 are primul pol la indicele 15, blocul `[1,3641,2576]` și gradul final 40. Lotul dirijat acoperă toate valorile d=1,…,34. Pe rândul 1, blocul `[1,0,2]` permite trecerea de indicele 0 și atingerea gradului 4.

Identitățile Schur sunt testate direct pe 1.939 de pași din 64 de intrări. Dispunerea combinată este testată separat pe acele 64 de intrări, pe primii doi martori și pe 71 de coduri sintetice. Se verifică și 35 de trunchieri, 1.330 de serii unitare și 595 de configurații ale produsului median.

Rulare în directorul curent cu `python -I -B ..\guard.py check.py`. Vârful RSS a fost 96.604.160 octeți. Nu am construit un circuit. Comenzile reversibile, semnele HMR, faza, Q maxim și integrarea rămân deschise. [handoff.json](handoff.json) păstrează `build=false` și `net_saving=null`.
