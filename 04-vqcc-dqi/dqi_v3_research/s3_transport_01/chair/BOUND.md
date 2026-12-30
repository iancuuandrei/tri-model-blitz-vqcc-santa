<!-- SPDX-License-Identifier: Apache-2.0 -->
# Limita comună pentru cele două rânduri de interpolare

## VERIFIED · Model

Pentru o singură treaptă fixăm k locuri distincte rămase, \(1\le k\le7\). La fiecare loc \(m_j=X^2+X+d_j\) fixăm o pondere publică nenulă \(w_j\) în \(F=\mathrm{GF}(4096)\). Un rând trebuie să producă
\[
 P(C,Y)=\sum_j w_j [C_jY_j]_j\in F^2.
\]
În cazul comun, ieșirea este perechea \(P(C,Y),P(C,Z)\). Același C este folosit la ambele rânduri. Cerem identitatea pe întregul port, în care elementele celor trei liste variază independent. Restricția la coeficienții unui polinom de grad sub 2k dă deja toate listele C prin CRT. Sunt permise intrări și ieșiri afine pe biți, distribuire nelimitată, porți AND cu operanzi amestecați din oricare listă, cu toate produsele în același strat. Nu includem în demonstrație niște funcții de ieșire definite numai pe datele atinse în amonte.

### Un funcțional care vede toți cei 48 de biți

Fie \(K=F[X]/m_0\), \(t\in K\) o rădăcină a uneia dintre cele k pătratice. Fie \(u\) într-o extensie pătratică a lui K, în afara lui K. Pentru un rezultat \((a,b,c,d)\in F^4\) folosim
\[
 \ell(a,b,c,d)=a+tb+u(c+td).
\]
Funcționalul este injectiv pe cei 48 de biți deoarece \(1,t\) sunt independenți peste F și \(1,u\) peste K. Pentru un singur rând folosim doar primii doi termeni. Coeficienții sunt extinși după polarizare. Nu folosim \(\ell\) drept mască fizică.

Matricea contracției unui rând pe un loc peste K este, în afara ponderii,
\[
 \begin{pmatrix}1&t\\ t&d_j+t\end{pmatrix}.
\]
În baza binară a fiecărui cuvânt, fiecare scalar este înlocuit cu multiplul matricei de rang unu \(vv^\mathsf{T}\), unde v este coloana celor 12 elemente ale bazei lui F. Determinantul matricei mici este \(t^2+t+d_j\). Exact un loc pierde un rang. Rangul dintre C și Y este \(2k-1\). Pentru două rânduri, matricea devine \([M\mid uM]\) cu același rang. Polarizarea simetrică are așadar rang \(2(2k-1)\) în corpul extins.

### De ce se poate admite amestecarea operanzilor

Pentru m rânduri sunt \(n=24(1+m)k\) biți de date independenți. Familia tuturor ieșirilor polarizate are radical comun nul. Pentru orice variație nenulă a lui C putem sonda un singur loc al unui singur rând. Dacă variația lui C este nulă și unul dintre rânduri variază, sondăm C la un loc unde variația este nenulă. Niciunul dintre aceste produse în corp nu este nul.

Notăm cu B matricea celor două forme de intrare ale fiecăruia dintre cele r produse, puse pe coloane. Eliminăm mai întâi produsele fără contribuție la ieșiri. B are rang n deoarece un vector care le anulează pe toate ar fi în radicalul comun. După aplicarea lui \(\ell\), polarizarea este \(BJB^\mathsf{T}\), fiecare bloc al lui J fiind matricea de schimb de dimensiune doi înmulțită cu imaginea vectorului binar de ieșire al porții. Toate aceste imagini sunt nenule, deci J este inversabilă. Prin inegalitatea de rang pentru produs,
\[
 2(2k-1)\ \ge\ 2n-2r,\qquad
 r\ge24(1+m)k-(2k-1).
\]
În particular rezultă \(70k+1\) pentru m=2. Aceeași demonstrație peste un subcorp de ordin q cu \(d=[F:\mathrm{GF}(q)]\) dă \((4d-2)k+1\) produse pe un singur rând. [slices34.py](slices34.py) verifică schimbările de bază. Tarifele în porți pentru produsele de subcorp sunt ipoteze explicite.

Orice paritate binară nenulă a rezultatelor are rang polar \(48k\) pe corpul binar. Pe fiecare loc, cel puțin una dintre formele liniare pe rezultatul produsului este nenulă. Înmulțirea cu orice element nenul fiind bijectivă, împerecherea cu C nu are nucleu la stânga. Fiecare AND contribuie rang cel mult doi. Paritățile definesc deci un cod liniar binar de lungime r, dimensiune \(24m\) și distanță minimă de cel puțin \(24k\). Luăm și limita Griesmer \(\sum_{i=0}^{24m-1}\lceil24k/2^i\rceil\). Pentru m=2, k=1, aceasta ridică 71 la 90.

[Verificarea](joint_bound34.py) acoperă cele 16.128 de perechi de biți din cele 28 de blocuri, toate cele opt alegeri ale rădăcinii și cele 247 de submulțimi CRT nevide din cele șapte niveluri. La k de la unu până la șapte rezultă limitele de mai jos.

| Număr de locuri | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Un rând separat | 66 | 113 | 162 | 208 | 256 | 305 | 353 |
| Ambele rânduri împreună | 90 | 141 | 211 | 281 | 351 | 421 | 491 |

## PROJECTED · Buget și excepții

Aplic limitele independent la fiecare nivel și sens, păstrând cele două produse exterioare cu q la prețul de 198 T când k este nenul. Am folosit toate cele 128 de selecții ale [traseului de coloane](../max_inplace/REPORT.md), cu tarifele de acolo. Nu taxez stocare sau faze suplimentare. La costul minim admis pentru interpolări comune, soluția cea mai optimistă nu mută nicio coloană. Costă cel puțin \(2(198\cdot7+1986)=6744\) T pentru cele 13.200 T din direct_cross. Restul grupului analizat rămâne fix. Astfel, la același Q și aceeași penalizare, plafonul economiei ar fi 6.456 T și limita inferioară a scorului 300,153522405 B.

Acest calcul nu restrânge un algoritm care elimină ieșirile de interpolare, amestecă produsul exterior cu proiecțiile, unește nivelurile, păstrează starea prin scanare sau calculează direct o fază. Nu restrânge adâncimea arbitrară, alte lățimi, circuite cu condiționări clasice care schimbă costul taxat sau reprezentări care funcționează numai pe intrări accesibile. Nu am construit vreun circuit care atinge limita.
