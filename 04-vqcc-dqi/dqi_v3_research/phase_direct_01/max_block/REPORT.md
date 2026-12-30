<!-- SPDX-License-Identifier: Apache-2.0 -->
# Faza simultană pe subspații de puncte

**VERIFIED.** La 889 Q, normalizarea simultană prin subcorpuri cere **cel puțin 33 T/punct activ** în modelul de mai jos. Chiar cu funcții auxiliare arbitrare ale lui D, un bloc de 16 puncte cere **cel puțin 506 T**, adică **31,625 T/punct**. Ambele limite includ partajarea între puncte și acordă ștergerea gratuită. Nu am identificat un circuit sub 29 T/punct.

## Domeniu și identitate

Lucrez în \(F=\mathrm{GF}(4096)\), modul 0x1053. La punctul \(x_i\) scriu \(d_i=D(x_i)\), \(a_i=D'(x_i)\), \(z_i=[d_i=0]\), \(c_i=z_i\,\mathrm{inv}_0(a_i)\), cu inversa nulă la zero. Exponentul fazei este \(\sum_i\mathrm{Tr}(\mu_i N(x_i)c_i)\). Masca nenulă \(\mu_i\) include câștigul public \(1/(x_iU(x_i))\). Alegerea celor \(b\) puncte distincte și a bazelor poate depinde de toate măștile clasice.

Pentru \(k\in\{1,2,3,4,6\}\) pun \(e=4095/(2^k-1)\) și
\[
 h_i=a_i^{4095-e}\in\mathrm{GF}(2^k),\quad w_i=z_i h_i,\quad r_i=a_i^{e-1},\quad c_i=w_i r_i.
\]
Convenția \(0^0=1\) permite și \(k=1\). Verificarea exhaustivă pe toate cele 4.096 pante dă gradele booleene \((12,11),(18,5),(20,3),(21,2),(22,1)\) pentru \((w,r)\).

**Modelul limitei.** Cer identitatea pe toți coeficienții D[36], N[35]. Într-un bloc, \(m\) operații plătite pregătesc împreună funcții de D. La citire, \(E\) este spațiul lor afin, incluzând constanta 1. Faza dependentă de N folosește porți Clifford și \(t\) CCZ cu controale afine arbitrare în N și E, inclusiv amestecuri. Fixez fiecare ramură HMR corectă și permit gratuit faze dependente doar de D și curățarea. În modelul normalizat sunt accesibile simultan \(w_i,r_i\), eventual la mai multe scări, iar E conține doar combinații afine ale lor și ale lui D. Blocurile nu reutilizează rezultate neliniare între ele.

## De ce partajarea nu ajunge

**1. Gradul produsului.** Pentru \(b\le18\), cele \(b\) perechi \((d_i,a_i)\) sunt coordonate independente prin interpolare Hermite. Evaluările lui N sunt independente până la 35. Fiecare bit nenul al inversei are grad 11, cu rang 12 la gradul maxim prin Möbius. Astfel, produsul câte unui bit din fiecare \(c_i\) are grad \(23b\). Fiecare coeficient al lui N în fază este cel mult pătratic în E. După \(m\) AND-uri, o expresie de grad \(s\) în fire are grad cel mult \(m+s\) în intrări. Substituim invers fiecare AND, o singură dată pe monom datorită idempotenței. Rezultă \(m\ge21b\).

**2. CCZ cu controale mixte.** Fie R spațiul direcțiilor lui N și V suma lui R cu axele formale ale unei baze din E modulo constante. Partea cubică formală este \(\Omega=\sum_{j=1}^t\det A_j\), unde \(A_j:V\to\mathbb F_2^3\) reunește cele trei controale liniare. Ignor termenii de rang sub 3. Liniaritatea în N impune \(\Omega(R,R,V)=0\), deoarece funcțiile alese pentru E sunt liniar independente modulo constante. Rangul coeficienților lui N modulo E este cel mult rangul lui \(u\mapsto\Omega(u,-,-)\) pe R. Acesta din urmă este **cel mult t**, chiar când termenii cu doi biți din N se anulează între porți.

Demonstrație. Peste corpul funcțiilor raționale în vectorul generic \(v\), proiectez R în suma celor \(t\) plane \(\mathbb F_2(v)^3/\langle A_jv\rangle\), cu formele \(\det(A_jv,-,-)\). Imaginea este izotropă, deci are dimensiune \(\le t\). Pentru \(u(v)\) în nucleu avem \(A_ju=\lambda_jA_jv\). Derivând în direcția constantă p și folosind \(\partial_p u\in R\) după extinderea scalarilor,
\[
 0=\Omega(u,\partial_p u,q)=\sum_j\lambda_j^2\det(A_jv,A_jp,A_jq).
\]
O nouă derivare în direcția constantă g înlocuiește v cu g și păstrează \(\lambda_j^2\). Determinanții sunt acum binari. Luând rădăcina pătrată, apoi extinzând liniar la \(g=v\), rezultă \(\Omega(u,p,q)=0\). Rangul contracției se mărginește astfel prin dimensiunea imaginii izotrope. Control independent în dimensiune 3+3 pe 1.395 forme simple și 972.315 perechi distincte, cu 2.352 anulări mixte de rang final 2.

**3. Funcții auxiliare arbitrare.** Pentru \(b\le18\) fie \(\ell=\dim(E\cap\mathrm{span}\{c_{i,j}\})\), unde j indexează biții. Atunci \(t\ge12b-\ell\). Eșalonarea celor \(\ell\) combinații dă pivoți în cel puțin \(p=\lceil\ell/12\rceil\) puncte. Aleg câte un rând pentru p puncte diferite și câte un bit simplu la restul. Produsul are încă grad \(23b\). Componenta pe biții pivot și biții aleși rămâne unică în bazele termenilor de grad 23, iar repetarea unui punct pierde grad. În E produsul are grad cel mult \(2b-p\). Deci
\[
 m+t\ \ge\ 33b-\ell+\lceil\ell/12\rceil,\qquad Q\ \ge\ 865+\ell.
\]
Pentru lățime, peste jumătate dintre intrări nu au nicio rădăcină în bloc, prin limita reuniunii \(b/4096\). Pe ele cele \(\ell\) forme afine independente sunt zero. Injectivitatea stării vii pe fiecare ramură HMR, cu 13 fire externe păstrate, impune limita chiar la suprascriere. La 889 Q rămân cel mult 24 asemenea forme. Pentru \(6\le b\le18\) rezultă strict peste 29 T/punct.

## Mai multe subcorpuri și lățimea întregului circuit

Pentru \(b\le64\), în modelul normalizat cei \(12b\) biți ai lui c sunt independenți modulo E. Fixez \(A=D'\) și variez partea pară a lui D. Orice relație afină rămasă se anulează pe peste jumătate din variații fără rădăcini, deci identic. Pot izola fiecare \(z_i=1\) evitând celelalte rădăcini prin interpolare în două puncte și limita reuniunii. La acel punct, funcțiile \(1,h_2,h_3,h_4,h_6,\mathrm{inv}_0\) au rang binar cumulat \(1+2+3+4+6+12=28\), verificat exhaustiv. Prin urmare \(t\ge12\min(b,35)\) din rangul evaluării lui N. Pentru pregătire pot selecta 18 puncte deoarece fiecare \(w_i r_i\) e disponibil pătratic. Obțin \(m\ge21\min(b,18)\).

Aleg o scară disponibilă per punct. Dacă s dintre ele au \(k<6\), reziduurile r au rang \(12(s+\min(b-s,18))\). Pentru \(k=6\) aceasta este evaluarea liniară a lui A. Celelalte grade sunt distincte. La fiecare k, exponentul \(e-1\) are orbită Frobenius de lungime 12. În \(\mathrm{Tr}(\rho_i r_i)\), pentru \(A(X)=\sum_{j=0}^{17}a_jX^{2j}\), alocarea fiecărui bit \(t=k,2k,\ldots,12-k\) unui coeficient \(a_{j_t}\) produce un monom unic. Anularea implică ecuațiile Vandermonde cu baza \(x_i^{2^{k+1}}\) și exponenții \(\sum_t j_t2^{t-k}\), care acoperă 0…63 pentru \(k<6\). Rangul se adaugă celui al biților w prin aceeași izolare a rădăcinilor.

Pe intrările fără rădăcini, w dispare și r ia cel mult \(2^{216}\) valori, fiind funcție de A. Numărând stările ca mai sus și minimizând după s obțin
\[
 Q\ge865+\min\{6b,\ b+12\max(0,b-18)\}.
\]
Pentru blocuri mai mari aplic limita pe 64 de puncte. La 889 Q sunt posibile cel mult 18 puncte simultane în această familie.

**PROJECTED.** Restul #76 rămâne la 192.375,119544 T și \(Q\ge889\), cu același factor de scor. Pentru măști reziduale marginal uniforme pe 4.026 poziții, media condiționată este 4.025,01709 puncte active. La 889 Q rezultă cel puțin 132.825,564 T, peste bugetul de 126.272,739 T pentru 300 B. Comparând fiecare cost minim pe punct cu lățimea minimă a circuitului întreg, limita rămâne **306,16934 B** pentru orice amestec de blocuri normalizate. La 64 puncte chiar restul singur depășește 357 B. Fără uniformitate, pragul de 300 B cere sub 3.826,447 puncte active în medie. Singurul rezultat **CERTIFIED** este #76, 306,231705418 B.

## Contraexemplu pe datele #76

**VERIFIED.** Am refăcut orientarea originală pe 102.400/102.400 ponderate, 14/14 istorice și 590/664 dirijate. Celelalte 74 eșuează la S1, două la Y0 și 72 la pivoții impari 1…15. D are grad 35 peste tot. Pe ponderate, N are grad 33 în 24 cazuri și 34 în rest. Cele două N nule dirijate apar pe eșecuri. În cele 103.004 cazuri acceptate, din 421.801.380 evaluări rezultă 3.194.184 rădăcini nenule, toate simple, cu N nenul. În 51.958 rânduri D și N au factor X. Toate cele 70 de momente și identitatea polinomială \(N=\sum_x (N(x)/D'(x))D/(X+x)\) se refac exact, inclusiv când există factori comuni. O rădăcină simplă suplimentară cu N nul ar contribui zero. La rădăcini multiple formula poate pierde reziduul, de exemplu \(D=(X+1)^2,N=X+1\), exemplu formal în afara eșantionului.

Pentru fiecare din cele 252 cosete active \(V_4=\langle1,70,396,1068\rangle\), un singur scalar cu \(2^k\) stări și decodoare publice arbitrare pe poziție nu poate furniza toate valorile \(h_i\) cerute doar la rădăcini. Pe ponderate, dacă la x sunt observate u valori, iar la rădăcini comune x,y sunt p perechi distincte cu v valori distincte la x, trebuie minimum \(u+p-v\) stări. Celelalte \(u-v\) valori cer stări suplimentare. Am verificat 172.868 incidente comune, cu martori de mai jos. Indicii sunt doar dovezi.

| k | Pereche x,y | Stări cerute / disponibile | Perechi care infirmă decodorul |
|---|---|---|---|
| 2 | 72, 1125 | 9 / 4 | 18.311 |
| 3 | 705, 1707 | 17 / 8 | 16.714 |
| 4 | 2655, 3637 | 23 / 16 | 10.356 |
| 6 | 997, 996 | 68 / 64 | 1.691 |

**Limite.** Rămân deschise calculul direct al parității pe domeniul fizic restrâns, intercalarea operațiilor neliniare în N și reutilizarea neliniară între blocuri. Martorii privesc decodarea punctuală dintr-un scalar fără alte date locale. Nu propun construcție fizică sau economie netă.

Reproducere prin `python -I -B ..\guard.py check.py` cu prefixul și directorul alocate. Surse Apache-2.0 din arhiva locală, `neon_bridge` pentru `run_76_batch`, `trace_plan` pentru baza publică, `s3_scalar_01/chair/scan.py` pentru câștig și `RESULTS.json` pentru referința #76. Delimitarea față de `neon_chien` și `council/neon` privește calculul comun inclusiv cu mai multe rădăcini. Amprentele, gradele, rândurile respinse și martorii individuali sunt în `receipt.json`.
