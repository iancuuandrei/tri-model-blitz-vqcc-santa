<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum se recuperează orientarea din coeficienții deja stocați

**VERIFIED, pe cuvinte.** În reprezentarea de plecare există o coliziune chiar când sunt cunoscute toate cele 70 de cuvinte și registrul auxiliar de 24 de biți. O recodare a unei singure valori din fiecare împărțire proiectivă face harta bijectivă pe cuvinte. Acesta este un rezultat despre informația păstrată. Evaluarea coerentă a testului și costul complet rămân de stabilit.

## O coliziune pe două intrări legale

[collision36.py](collision36.py) fixează 70 de puncte distincte nenule. Fiecare coloană reprezintă contribuția amplitudinii unu la cuvintele de la intrarea în extragere. Determin printr-un sistem de 70 de ecuații diferența de amplitudini care schimbă doar prima valoare din al doilea nod. Aleg apoi, prin 48 de ecuații binare, partea care trebuie să aibă primele două evaluări prescrise. Sistemul are rang 48 și lasă 22 de variabile libere. Dintre primele 12 atribuiri determinate de generator, ultima împarte punctele în câte 35 pe fiecare parte. Toate amplitudinile sunt nenule și mulțimile de puncte sunt disjuncte.

În ordinea lui R36, fie $t=\kappa_0+\kappa_1=6$ și $\gamma=1/t=2023$. Ambele intrări încep cu $Y_0=\gamma$. Cealaltă evaluare $Y_1$ este zero într-un caz și $\gamma$ în celălalt. Derivatele coincid. La primul nod dublu
$$
n=(1+tY_1)/t,\qquad d=Y_1 .
$$
Se obțin $(\gamma,0)$ și $(0,\gamma)$. Schimbul condiționat dă în ambele cazuri aceeași valoare $(\gamma,0)$ și același registru auxiliar. Cele trei capete de început sunt $(6,0),(0,0),(1560,1754)$. Restul celor 64 de cuvinte sunt identice. Următorul capăt corect trebuie însă să fie $(2790,2855)$ respectiv $(3730,2576)$. Vectorii și momentele sunt în [certificatul de coliziune](../receipts/collision36.json). Reconstrucția orientată a recuperat separat toate cele 8.190 de amplitudini.

Așadar un program care păstrează exact această reprezentare și elimină orice altă informație despre orientare nu poate distinge intrările. Este necesar cel puțin un bit în plus în această reprezentare. Nu rezultă un minim global asupra lățimii.

## Valoarea care lipsește

Lucrez în extensia pătratică a corpului de bază. La un nod, interogările anterioare produc o matrice inversabilă de coeficienți care depind de prefix. Îi notez
$$
n=aY+b,\quad d=cY+e,\quad \Delta=ae+bc\ne0 .
$$
Pentru $n\ne0$, prima valoare stocată este $p=d/n$. Dacă $a\ne0$, atunci $ap+c=\Delta/n\ne0$, deci $p$ nu poate fi $c/a$. La polul $n=0$, stochez exact $p_*=c/a$. În celelalte cazuri pun $p_*=p$. Când $a=0$, nu există un pol finit, iar $c\ne0$. Testul unificat este
$$
f=[ap_*+c=0],\qquad
Y=\begin{cases}(e+bp_*)/(c+ap_*),& f=0,\\ b/a,& f=1.\end{cases}
$$
Capătul trimis consumatorilor este $p$ în cazul obișnuit și zero în cazul singular. Doar forma stocată se schimbă. Cele două intrări care se confundau au acum $(0,0)$ respectiv $(1,0)$ în a doua poziție.

Pentru a doua valoare fie $w=n'd+nd'$, $s=n$ în cazul obișnuit și $s=d$ în cel singular. Fie $\lambda$ coeficientul lui $x$ din capătul consumat, deci zero la pol. Folosesc inversa extinsă în zero, $I(0)=0$.
$$
H=I(w/s^2+\lambda),\qquad w=s^2(I(H)+\lambda).
$$
Pentru $Y$ fix, coeficientul derivatei $Y'$ în $w$ este $\Delta$, deci aplicația este bijectivă și pentru a doua valoare. Pentru retur pot și să inversez direct fiecare pas al recurenței care a produs $w$. Codul folosește această cale, reconstruind coloanele matricei din capetele anterioare decodate. Nu folosește orientarea de referință ca intrare a testului.

[sentinel36.py](sentinel36.py) verifică $Y,Y'$, orientarea și ambele capete consumate pe 103.210 intrări admise, cu 1.651.360 de vizite. [Taxonomia](../receipts/sentinel36.json) include 54.021 vizite în orientarea transpusă, 131 dintre acestea cu termen secund nenul, precum și 35.829 valori zero legitime în orientarea normală. Cele 102.400 de probe ponderate nu au întâlnit niciuna dintre cele 131 de situații active. Acestea provin din testele de coliziune, probele diagnosticate și cazurile construite.

## Cost rămas deschis

Prima coloană $(a,c)$ poate fi calculată exact pornind din $(1,0)$ și evaluând prefixul la nodul curent. Pentru toate cele 16 noduri se însumează $1+3+\dots+31=256$ pași pe această coloană. Într-o evaluare separată directă, un produs întreg pe 24 de biți la fiecare pas ar însemna **PROJECTED 25.344 T** doar pentru această parte. Coeficienții nu sunt constante publice. Ca să obținem un câștig trebuie să producem simultan valoarea și coloana din aceeași recurență sau să găsim o reprezentare în care testul e deja accesibil. Nu am tarifat această funcție ca fiind gratuită și nu am emis un circuit nou.
