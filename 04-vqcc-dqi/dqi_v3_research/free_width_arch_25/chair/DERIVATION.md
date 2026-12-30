<!-- SPDX-License-Identifier: Apache-2.0 -->
# Din ordinea momentelor la un bloc de trei grade

## Ce schimbă permutarea

Intrarea este \(S_j=\sum_x e_x x^j\) pentru \(1\le j\le70\). Firul de indice \(71-j\) îl folosim la poziția \(j\). Prin \(z=x^{-1}\) rezultă

\[
S_{71-j}=\sum_z \tilde e_z z^j,\qquad \tilde e_z=x^{71}e_x .
\]

Punctele sunt nenule și distincte, iar ponderile noi sunt nenule exact pe același număr de puncte. La o rădăcină, ieșirea K a [portului neponderat](../../free_width_arch_24/chair/port.py) satisface \(K(z)=z\tilde e_z=x^{70}e_x\). Înainte de aplicarea măștii punctului x, înmulțim liniar cu \(z^{70}\), apoi anulăm transformarea. Folosim același ordin public al scanării în coordonata z. Nu efectuăm o inversare a unor date cuantice. [Programul de orientare](orientation.py) construiește și locatorul inversat, numai în testul extern, pentru a verifica în toate cazurile cu date anterioare că schimbarea produsă de inversarea momentelor este cea prezisă.

Măștile de pe cele 70 de puncte omise, acum \(x=1/z\), dau 70 de coeficienți ai unui polinom \(W=\sum_{j=1}^{70} c_j X^j\). Este o bază deoarece punctele x sunt distincte și nenule. Eliminarea prin operații pe biți este verificată în [coordinates.py](coordinates.py). Faza \(\Lambda(\sum_j c_j S_j)\) se aplică pe momentele originale. În restul scanării se folosesc măștile reziduale după adunarea lui W. În [simulare](three_scan.py), sursele de măști sunt independente pentru fiecare punct, bit și intrare. Calculul celor 70 de momente din toate incidențele celor 1.337 de cazuri suplimentare se compară cu sursa brută înaintea rulării. Cazurile ponderate au generatorul de suport și amplitudini din [R10](../../free_width_arch_10/chair/dense_scan.py).

Deoarece inversarea este o permutare pe suporturi uniforme de pondere fixată, distribuția salturilor rămâne aceeași. Schimbarea rezolvă o degenerare a lotului dirijat. Nu justifică o reducere a probabilității teoretice de salt. Inversând ca intrare cazul dirijat de indice 435, numerotat de la zero, obținem un caz valid care cere un salt de 15 în noua orientare.

## De ce nu păstrăm coloana

Scriem \(D^*=A^2+XB^2\), \(s=\operatorname{ord}_X\gcd(A,B)\), \(b=B/X^s\), \(c=(A+(X+\sqrt{2048})B)/X^s\). Gradul lui b este \(m=17-s\). Coloana din [R24](../../free_width_arch_24/max_twisted/REPORT.md) folosește coeficienții Laurent de la infinit ai lui \((b^{-1}\bmod c)/c\). Dacă \(R_0=c,R_1=b,R_{i+1}=R_{i-1}\bmod R_i\) și \(u_i\) este coeficientul lui b din \(R_i\), atunci

\[
R_i u_{i+1}+R_{i+1}u_i=c,\qquad
\frac{b^{-1}\bmod c}{c}=\sum_i\frac1{R_iR_{i+1}},
\]

până la ultimul rest nenul, care este constant. Identitatea vine din împărțirea relației consecutive prin \(c R_iR_{i+1}\) și anularea termenilor comuni. Primul produs are grad \(2m+1\). Nu contribuie la niciun coeficient de ordin \(1,\ldots,2m-1\) folosit pentru matricea Hankel de ordin m. Următoarele resturi încep cu b și \((A/X^s)\bmod b\). Pentru m zero nu există sistem activ. Această cale reproduce factorizarea din [R10](../../free_width_arch_10/chair/SOLVER.md). Am numărat operațiile efective ale acesteia, fără o economie suplimentară pentru identitatea Laurent.

## O primă corecție prin rang

Fie \(H=\operatorname{Bez}(B,C)\), cu \(C=A\bmod B\), după o reducere la gradul n. La un salt de trei grade, dacă \(X^s\mid B,C\), \(s\ge1\) și \(\operatorname{ord}_X B=s\), înlocuim C prin \(P=C+B/X\). Din definiția matricii rezultă

\[
\operatorname{Bez}(B,P)=H+vv^T,\qquad v=B/X .
\]

În coordonata \(s-1\), H și cele două date J au zerouri, iar \(v_{s-1}\ne0\). Prin urmare orice soluție pentru matricea completată satisface \(v^Ty=0\) și \(Hy=J\). Modificarea consumă o singură direcție din nucleu. Gradul lui P este \(n-1\), iar \(B+XP=XC\) are grad \(n-2\). Cele două cifre următoare sunt accesibile. Reprezentanții diferă cel mult pe nucleu, lucru verificat separat la punctele reale ale martorilor.

[Corecția](repair.py) detectează două zerouri urmate de un coeficient nenul. Codul \(n-3\) se stochează pe patru biți pentru \(4\le n\le17\). La revenire egalitatea cu adresa plătește semnul măsurării și șterge adresa. Restaurarea termenilor lui C șterge indicatorul. Acest circuit presupune o singură astfel de intervenție și condițiile de mai sus. Opririle autentice rămân pe ramura standard. [Programul pe cuvinte](lift.py) verifică ecuațiile originale și returul independent.

## Un bloc de trei fără condiție pe padding

[Programul extins](triple.py) pornește din ecuația \(\operatorname{Bez}(B,C)y=J\). La \(B=qC+R\) cu \(\deg q=h\), baza

\[
M=[1,\ldots,X^{n-h-1},C,XC,\ldots,X^{h-1}C]
\]

dă \(\operatorname{Bez}(B,C)=M\operatorname{diag}(\operatorname{Bez}(C,R),J_q)M^T\), unde \((J_q)_{ij}=q_{i+j+1}\) și coeficienții în afara polinomului sunt nuli. Rezultă prin expandarea numărătorului Bézout. Fiecare dintre cele două părți drepte coboară prin \(M^{-1}\). Aplicăm \(J_q^{-1}\) pe cifrele obținute și urcăm prin \(M^{-T}\). La oprire, ambele părți rămase sunt nule și alegem zero pentru reprezentantul din nucleu. Returul execută transformarea inversă.

La \(h=3\), scriem \(q=aX^3+bX^2+cX+d\), cu \(a\ne0\). În ordinea fizică descrescătoare a rândului C, primii doi coeficienți sunt nuli.

1. Rotim la stânga tot rândul după prima poziție. Acesta reprezintă acum XC. [Pasul dublu din R10](../../free_width_arch_10/max_shift/REPORT.md) folosește coloana \(X^2 C\). Scoate \(a,b\) și formează \(T=B+(aX+b)X^2C=(cX+d)C+R\). Următoarea pereche este \((XC+T,XC)\). Rotim al doilea rând spre dreapta și obținem \((XC+T,C)\).
2. A doua coloană este XC. Câtul local are cei doi coeficienți \(0,c+1\). Rămâne \(T_2=dC+R\). Următoarea pereche este \((C+T_2,C)\).
3. A treia coloană este C. Câtul local este \(0,d+1\). Noua pereche este \((C+R,R)\). Adunarea lui R la C păstrează matricea Bézout. În pasul următor ea poate modifica numai termenul constant al câtului, care lipsește din \(J_q\).

În toate cele trei poziții primele două rânduri sunt furnizate de firele existente. Prin schimburi condiționate cu poziția anterioară, conducătorii salvați devin \(0,0,a\). Al doilea șir conține b și \(c+1\) în primele două poziții, iar al treilea element este irelevant. Pe fiecare parte dreaptă, din cifrele \(H,M,L\) în ordinea extragerii rezultă

\[
y_0=H/a,\qquad y_1=(M+b y_0)/a,\qquad
y_2=(L+b y_1+c y_0)/a .
\]

După al doilea pas fizic avem \(y_1,y_0,L\). În al treilea adunăm \((c+1)y_0\), \(b y_1\) și încă \(y_0\), scalăm și permutăm până la \(y_2,y_1,y_0\). Noua ramură cere doar o scalare pe cifră și rând. Pentru h unu sau doi se folosesc subsecvențele corespunzătoare.

## Reconstrucția indicatorilor

Secvențele biților j pe un bloc activ sunt 0, 10 și 110. Sufixul oprit are numai unu. La urcare, de la poziția i, unde \(t=j_{i-1}\), refacem

\[
z_{i-1}=t z_i,\qquad x_{i-1}=t j_i+z_{i-1}.
\]

Aici z indică oprirea și x începutul unui bloc triplu. Ultimul j indică exact o oprire. Relațiile permit plata semnelor fiecărei măsurări. Sunt valabile și pentru blocuri triple alăturate. Circuitul nu presupune cel mult un salt și nu cere un factor X comun pentru această operație. [Testul de tipare](patterns.py) generează independent B,C din restul final și din câturi. Țintele de intrare sunt produse modulo B cu două soluții alese independent. Numărul tiparelor este dat de \(N_0=1,\ N_n=1+\sum_{1\le j\le\min(3,n)}N_{n-j}\). La 17 rezultă 42.762. S-au testat trei familii de coeficienți, incluzând zerouri în pozițiile inferioare.
