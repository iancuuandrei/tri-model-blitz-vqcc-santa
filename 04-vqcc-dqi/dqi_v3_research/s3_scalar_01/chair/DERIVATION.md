<!-- SPDX-License-Identifier: Apache-2.0 -->
# Conversia scalară în cele 24 de fire de lucru

## Intrarea folosită

Folosesc orientarea originală, ordinea celor 17 locuri din [#76](../../../dqi_astra76_grandfusion_q889/RESULTS.md) și cele 70 de momente brute. Funcția run_76_batch din [R30](../../free_width_arch_30/neon_bridge/check.py) este un model pe cuvinte al extracției, capătului și sintezei. [Verificarea](front.py) cere, pentru fiecare intrare admisă, dispariția celor 35 de coeficienți negativi din DS și identitatea întreagă N+GD=U₇₆P, unde G și P sunt părțile polinomiale ale lui U₇₆S și DS. Am comparat amprentele momentelor și ale rezultatului K cu o [reconstrucție independentă prin fracții continue](../max_euclid/REPORT.md), separat pe cele trei loturi. Datele de fază și gradele de referință nu sunt controale ale programului de porți.

Din cele 71 de cuvinte la intrare, 36 sunt D și 35 sunt N. La fiecare rulare fixez încă 13 fire vii cu valori de date, fără a le împrumuta sau măsura. Sunt 865 de fire ocupate și cel mult 24 de ajutoare. Măsurarea începe după sinteză. Nu am retarifat primele etape din programul pe cuvinte.

## Identitatea care permite o scanare nemodificată pe suport

K are grad sub 35 și verifică D′K=N modulo D. În descompunerea pe parități

    D=A²+XB²,    N=U²+XV²,    D′=B²,

B are grad 17. Pentru fiecare intrare acceptată, B și C=A mod B sunt coprime. Împart U la B, obțin scalarul T=U₁₇/B₁₇, apoi folosesc J₁=U+TB și J₂=V. Calculez α=J₁/C și β=J₂/C modulo B. Dacă R=(U+Aα)/B și S=(V+Aβ)/B, avem

    K=(R+Xβ)²+X(S+α)²,    B²K=N+D(α²+Xβ²).

La o rădăcină nenulă x a locatorului, K(x)=x·U₇₆(x)·eₓ. Formula se aplică și rădăcinilor suplimentare cu eₓ=0. În #76, altă alegere pentru K include și produsul pătratelor celor opt locuri de conversie. L-am eliminat din K și din normalizarea de scanare. Pentru fiecare x nenul, câștigul 1/(x·U₇₆(x)) este o constantă nenulă care se aplică prin CX. [Programul de scanare](scan.py) verifică exact toate cele 4.095 de constante și folosește selecția publică a celor 4.026 de puncte din sursa arhivată.

## Cele două sisteme Hankel scurte

Derivarea de plecare este [R09](../../free_width_arch_09/chair/DUAL.md). Pentru a de grad n și c de grad d=n−k, fie J=f c+j, a=q c+r și x=J/c mod a. Dacă v=j/r mod c, atunci xc=J+av. În seria de la infinit

    x/a = v/c + f/a + j/(ac).

Ultimul termen începe abia după primele n poziții. Cele d poziții deja rezolvate ale lui v/c se continuă cu k termeni prin înmulțire triunghiulară cu forma inversată a lui c. La capăt se adaugă primele k poziții din f/a. La retur elimin același termen de continuare, refac f prin înmulțire cu forma inversată a lui a, recuperez j recursiv și recompun J. [Referința](front.py) admite toate valorile k, fără a păstra gradele ca intrări ale inversei.

Pe porți folosesc descompunerea matricei Bézout din [R10](../../free_width_arch_10/chair/SOLVER.md) în triunghi, bloc diagonal și triunghi transpus. Când k=1, sunt două scalări ale capetelor și două cozi independente de date. Pentru k=2, primul ceas împarte la Xc și al doilea continuă cu c. Nu există opriri monomiale în acest port cu gcd scalar. Un pivot de grad mai mare decât doi rămâne în afara ipotezei. Prima coloană a ultimului triunghi este dată de radicalii coeficienților lui D în ordine inversă. Ultimul coeficient se formează separat. Trecerea de la 26 la 24 de fire temporare din acest studiu permite păstrarea stării exterioare reale a lui #76.

## Cum încape controlul saltului

[scalar.py](scalar.py) folosește o inversă scalară intermediară pe 18 fire, inclusiv cele 12 de rezultat. La formarea ei în turn, păstrez norma mică doar până la ultimul său produs. Testul j indică dispariția conducătorului lui c. La un salt rotesc divizorul cu o poziție. Ultimul său cuvânt este atunci nul, iar primul devine nenul. Notez cu v factorul nefolosit în următoarea înmulțire. Acesta este divizorul sau inversa lui. Schimb condiționat v cu ultima poziție a divizorului. Acum exact [v=0] este j. Pot șterge j și utiliza toate cele 12 fire libere pentru produs. Recalculez j din v, refac schimbul și plătesc măștile HMR din factorii redeveniți disponibili. La lungime doi, o corecție de 12 CCX compensează termenul de grad mic atunci când acesta a servit temporar drept memorie.

Ceasul următor recunoaște a doua jumătate a unui salt prin conducătorul zero al deîmpărțitului. La urcare, aceeași informație este în conducătorul câtului anterior. Controlul diagonalei este recalculat local. Toate acestea sunt operații pe fire, inclusiv pe intrările fără salt.

## Două trepte, două poziții, două părți drepte

În [fused_s17.py](fused_s17.py) am păstrat ordinea necesară celor doi conducători și am amânat actualizarea pozițiilor joase până când ambii factori sunt vii. Actualizarea lor este Y←Y+HX, un produs de două matrici 2×2. La urcare folosesc transpusa în variabila H. Descompunerea Strassen folosește șapte produse în loc de opt. Verificarea binară a celor 16 perechi de coordonate, inclusiv a transpunerii, este separată de testul pe porți.

Dacă primul pas al perechii a început un salt, primul divizor necesar este Xc. Altfel este a. Selectorul z este obținut din conducătorul curent al lui a. La acest punct două marcaje ocupă două fire, deci rămân 22, deși cele două cuvinte cer 24. Calculez 22 de biți din forma u+z(u+v) cu un singur CCX pe bit. Restul de doi biți se obțin prin schimb temporar pe surse neutilizate. Pozițiile neadiacente exclud suprapunerea controalelor. Refac schimbul de doi biți și sting fiecare dintre celelalte 22 de semne din u, zu și zv.

O pereche de poziții economisește 42−22−4=16 T. Controlul suplimentar dintr-un grup costă 22 T. Sunt grupuri cu 2 până la 7 perechi, fiecare folosit de patru ori pe parcursul celor două direcții. Rezultă exact 4·Σ(16h−22)=1.200 T. Măsurarea conectată [fused_scan](../receipts/fused_scan.json) reproduce integral diferența. Nu o scădem din costul original #76.

## Ce verifică faza

Am regenerat separat suporturile și amplitudinile de intrare și am comparat toate momentele cu datele de referință. Pentru fiecare punct parcurs am verificat selectorul și cei 12 biți ai contribuției pe fiecare intrare. Probe publice nenule, diferite între puncte și identice între variante, exercită câte un CCZ final. Echivalența pe fiecare bit implică echivalența pentru oricare combinație liniară. Cele 259 de relații de urmă folosesc 14 acumulatoare, iar scara auxiliară folosește cel mult 10 fire. Toate semnele HMR se plătesc în simulare. Pentru cele 69 de puncte omise, [fused_scan.py](fused_scan.py) verifică separat inversabilitatea interpolării în X,…,X⁶⁹ și aplicarea fazei pe momente.

Acestea sunt măsurători statice ale unui simulator cu evaluare directă și măști de test. Nu am înlocuit FFT-ul, selecția clasică, reetichetarea aleatoare ori gărzi ale programului oficial. În comparațiile de scor mențin media taxată externă din #76. Costul static al probei de fază de 44.027 T nu se adună la această medie.

## Exhaustivitate și contraexemplu

[patterns.py](patterns.py) generează dinspre gcd unitar cele 2.584 de compoziții ale lui 17 cu 1 și 2. Pentru fiecare, trei familii de coeficienți dau 7.752 de cazuri. K se alege înainte de N, iar N este restul lui D′K la D. Sunt exhaustive tiparele și numai tiparele. Separat, [controls.py](controls.py) detectează o corecție omisă intenționat. Cazul dirijat 496, numerotat de la zero, trece prin partea din amonte și necesită un salt de 13. Procedura scalară pe cuvinte îl rezolvă, iar pe porți se observă o nepotrivire HMR la măsurarea 307. Nu acordăm credit de corectitudine celor 320 de cazuri dirijate cu salturi mai lungi.

## Modelul de grupare

Pentru k resturi consecutive Rⱼ cu Rⱼ₋₁=qⱼ Rⱼ+Rⱼ₊₁ și câturi liniare, orice sumă a lor ponderată prin k scalari se scrie L Rᵢ + T Rᵢ₊₁. Elimin a−1 poziții din stânga și k−a−1 din dreapta când aleg perechea centrală indexată de la unu cu i=a. Dacă l=a−1 și h=k−a−1, gradele maxime sunt max(l,h−1) și max(l−1,h), trunchiate la m−1 pentru m poziții joase.

[bounds.py](bounds.py) verifică identitatea pe 680 de triple (k,m,i), cu șapte exemple de coeficienți pe triplă. Calculează prețul minim în familia explicită de descompuneri binare a celor 17 trepte. Fiecare tăietură poate folosi produse separate, două convoluții pe rând sau o împărțire în două segmente cu șapte produse pe punct de interpolare. În modelul tarifat, formarea lui L,T în afara perechii centrale plătește o înmulțire cu un polinom liniar pe eliminare. Etapele deja măsurate din afara acestor operații sunt ținute fixe sau sunt făcute gratuite explicit în scenariu. Nu este o limită pentru circuite cu o altă bază, cost de produs diferit sau cu factorizarea comună a transformării numitorului și a celor două rânduri.
