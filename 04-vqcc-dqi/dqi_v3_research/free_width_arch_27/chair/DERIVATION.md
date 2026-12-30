<!-- SPDX-License-Identifier: Apache-2.0 -->
# Produsul celor două resturi

## Intrarea și recurența

Folosim inversarea celor 70 de momente din [R25](../../free_width_arch_25/chair/DERIVATION.md). Orientarea este fixă, independentă de intrare. Pentru \(q=X^2+X+2048\) luăm ca H partea polinomială a lui \(q^{35}\) înmulțit cu seria momentelor. Este o transformare liniară inversabilă. Prin F,G notăm polinoamele de grade declarate i și i−1 ale produsului direct din [R16](../../free_width_arch_16/chair/DERIVATION.md). Resturile U,V din [R13](../../free_width_arch_13/chair/TAPE.md) pornesc la H și 1. Perechea inițială este \(F=1,G=0\). Pentru o poziție activă avem

\[
 FV+qGU=1,\quad Y=UV\bmod q^L,\quad L=35-i.
\]

Păstrăm F,G,Y. Între trepte sunt \(2i+1+2L=71\) cuvinte de câte 12 biți. Atât F cât și V sunt unități la q. Dacă Y e nul, U e nul la precizia rămasă. Se aplică aceeași completare cu zerouri ca în R16. Altfel punem \(e=\operatorname{ord}_q Y\), \(h=2e+1\), \(r=e+1\), \(y=Y/q^e\), \(W=U/q^e\). Atunci

\[
 Fy=W+q^rGW^2,\qquad d=(FW)^{-1}\pmod{q^r}.
\]

Prima egalitate rezultă imediat din determinant. Pentru a doua avem \(FV=1\bmod q^r\) și \(d=V/W\bmod q^r\). Recurența originală este

\[
 F'=dF+q^rG,\quad G'=q^eF,\quad
 U'=(V+dW)/q^r,\quad V'=W.
\]

Prin înmulțire rezultă exact

\[
 q^rY'=y+dW^2,\qquad q^rF Y'=W+F'W^2.
\]

Aceste două expresii pentru același produs permit tratarea separată a capătului inferior și a celui superior. Dacă \(k=\lceil(L-e)/2\rceil\), putem înlocui W cu \(W\bmod q^k\) deoarece eroarea de pătrare începe la \(q^{2k}\). Din \(2e+1\le L\) rezultă \(k\ge r\). Nu se păstrează o copie a ambelor resturi.

## Ordinea operațiilor

În [product.py](product.py) cele e zerouri inițiale sunt separate și în celelalte locuri rămâne y. Presupunem coeficienți în baza \(1,X,q,Xq,\ldots\).

1. Primele k poziții ale lui y se înmulțesc triunghiular cu F.
2. De la mic la mare, din poziția j se adună contribuțiile \(q^{r+2j}G W_j^2\) către pozițiile ulterioare sub k. Poziția citită conține deja \(W_j\).
3. Din primele r poziții se obține d. Se formează F′ și G′. Folosim prima expresie a produsului pentru a actualiza numai pozițiile de la k în sus, încă intacte.
4. Sub k adunăm de la mare la mic contribuțiile \(F' W^2\) care ajung la poziții cel puțin r. Toate aceste contribuții au o sursă strict mai mică decât ținta. Împărțim segmentul rezultat la F și obținem cele \(k-r\) cifre inferioare ale lui Y′. Cele r poziții eliberate pentru d și cele e zerouri ocupă exact h cifre.

La întoarcere, gradul de completare se deduce din ordinele terminale la q. Pe o treaptă activă \(e=\operatorname{ord}_qG'\), \(F=G'/q^e\), \(d=F'/F\bmod q^r\), apoi \(G=(F'+dF)/q^r\). Primele r cifre ale lui W se refac din \(1/F'\bmod q^r\). Parcurgem invers operațiile 4, 3, 2, 1. Valoarea H se recuperează din perechea terminală singură. În afara demonstrației pe cuvinte, în circuitul fizic sunt de plătit deciziile pentru salturi și alocarea temporarelor.

Perechea F,G de la sfârșit este convertită prin [involuția R24](../../free_width_arch_24/chair/port.py) în D*,P*. S-au verificat toate cele 70 de momente și amprenta ordonată a datelor efectiv folosite de citirea pe porți. Costul involuției nu este inclus în cele 34 de treceri parțiale.

## Ce s-a executat pe porți

[Prima treaptă](first.py) aplică transformarea liniară de la momente. Pentru F=1 și G=0, \(qY'=H+dH^2\) cu \(d=\mathrm{inv}_0(H_0)\). Când \(H_0=0\), operația execută o deplasare și emite zero. Pentru un salt interior sunt necesari pași suplimentari. Cu \(H_j=a+bX\),

\[
 dH_j^2=\left(d(a^2+(2048+X)b^2)\bmod q\right)+q b^2\bar d .
\]

Avem 16 perechi de ieșiri întregi pentru \(j=1,\ldots,16\), apoi numai restul de la j=17. Fiecare pereche folosește produsul exterior al două perechi de scalari. Cele 14 evaluări în GF(4) și cele 11 produse binare ale [frunzei Apache-2.0](../../source76/polarized_gf16_kernels.py) dau 154 T. Rezultatul final trunchiat cere 99 T. Am verificat independent cele 576 de combinații de biți din fiecare transformare biliniară. Pentru j=0 se păstrează doar al doilea scalar al intrării până când toate contribuțiile lui \(H_1\) au fost citite. O aplicație mai devreme a corecției ar altera datele necesare. Rezultă 192+84+16×154+99 la dus și 228+126+16×154+99 la retur. Cei 24 de identificatori HMR rămași la proba de fază se achită la revenire.

[Programul celor 34 de tăieturi](spine.py) formează d și pozițiile inferioare W în generatorul de date al testului. Pe porți se execută actualizarea superioară urmată de actualizarea F,G din R16 și inversa exactă a acestor două operații. La lungime doi rezervăm tot blocul pentru calculul inferior. Subtotalurile sunt ale unor circuite separate. Lipsesc tocmai producerea repetată a intrărilor lor și plata semnelor la legarea continuă.

## Normalizarea conjugată

În [normalized_product.py](normalized_product.py), cu \(t=(X+\theta)/(X+\bar\theta)\) și \(\theta^2+\theta=2048\), avem \(q=t/(1+t)^2\). Ponderile omogene pentru F,G,U,V sunt i, i−1, −i−1 și −i. Identitățile de mai sus rămân valabile cu t în locul lui q. Scriem \(a=F(0)\) în această coordonată, \(f=F/a,\ g=aG,\ w=W/a,\ \delta=a^2d,\ b=\delta_0\). Rezultă

\[
 f y=w+t^r g w^2,\quad \delta=(fw)^{-1}\bmod t^r,
 \qquad f'=(\delta f+t^r g)/b,\quad g'=t^e b f,\quad a'=b/a .
\]
\[
 t^r Y'=y+\delta w^2,\qquad t^r fY'=w+b f'w^2 .
\]

În toate treptele active \(f_0=1\). Ambele treceri triunghiulare pe y au diagonală unitate. Inversa citește \(e\) din g′, \(b=g'_e\), \(a=b/a'\) și \(f=g'/(t^e b)\), apoi deduce \(\delta\) prin diviziune triunghiulară. Se păstrează a și numai jumătățile independente din f și g. Cu \(\rho=\bar a/a\), termenii simetrici sunt \(\rho\bar f_j\) și \(\bar\rho\,\bar g_j\). Dacă există o poziție centrală, păstrăm coeficientul nenormalizat în corpul de bază. Astfel, la orice i≥1 sunt exact \(2i+1\) cuvinte în prefix. La i=0 folosim unitatea. Reconstrucția coeficienților conjugați, modificarea scărilor și accesul la centre nu au preț fizic global.

## O tăietură fizică în noua reprezentare

La i=18 sunt 37 de cuvinte ale prefixului și 34 ale sufixului. Pentru primele nouă cifre w trebuie doar \(f_1,\ldots,f_8\) și \(g_0,\ldots,g_7\), direct accesibile în jumătățile independente. [Circuitul](lower.py) înmulțește întâi cu f în ordine descrescătoare și adună apoi în ordine crescătoare termenii \(tg w^2\). Prima operație are deplasări \(j-i\), a doua are \(j-1-2i\). La o tăietură internă o contribuție între a surse și b ținte necesită în planul de interpolare \(d(a-1)+b\) puncte, cu d=1 sau 2. Pentru d=2 pătrăm după combinarea surselor, astfel exponenții formelor de evaluare se dublează. Alegem prin programare dinamică între produsul direct și această interpolare la fiecare separare. Costul acoperă un singur calcul w și inversa sa, fără restul treptei de la gradul 18. Nu se adună cu prețurile determinate în coordonate q.

## Legarea blocului de ieșire

În [woven_diagonal.py](woven_diagonal.py) aplicăm diagonala în timp ce conducătorul este disponibil, folosind [R26 Astra](../../free_width_arch_26/max_diag/REPORT.md). Pentru gradele mari [selecția coeficienților](../../free_width_arch_26/chair/MASKS.md) citește efectiv indicatorul de început al triplei. Acesta nu mai poate găzdui temporar altă valoare. Recalculăm controlul numai pe durata diagonalei, printr-un test de zero pe conducătorul de acum două trepte, comandat de marcajul anterior. Corecția unității din al doilea termen se aplică doar dacă blocul a început sub pragul 6. Programul plătește suplimentar 662 T față de însumarea directă a celor două reduceri izolate. Toate cele 408 semne trecute peste scanare sunt achitate în circuitul de retur.
