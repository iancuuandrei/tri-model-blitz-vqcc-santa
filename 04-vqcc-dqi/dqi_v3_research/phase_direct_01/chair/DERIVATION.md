<!-- SPDX-License-Identifier: Apache-2.0 -->
# Faza direct dintr-o fracție

## VERIFIED · De la pereche la un singur bit

Fie \(F=\mathrm{GF}(4096)\). Folosesc ordinea coeficienților de la intrarea originală S3. În formulele valorilor, X este coordonata inițială, iar z este \(1/X\). Pentru un suport de puncte distincte nenule x cu amplitudini \(e_x\) notez \(w_x=xU(x)e_x\), cu U public din [portul R30](../../free_width_arch_30/neon_bridge/check.py). Are gradul 68, este monic și nu are rădăcini în \(F^*\).

Dacă \(D=F_0\prod_x(X+x)\) și \(N=F_0\sum_xw_x\prod_{y\ne x}(X+y)\), atunci
\[
 \frac ND=\sum_x\frac{w_x}{X+x},\qquad
 G=(X^{4096}+X)\frac ND .
\]
Factorul comun se simplifică înainte de evaluare. G este polinomial și coincide cu \(w_x\) pe suport și cu zero în rest. Derivata lui \(X^{4096}+X\) este 1. Condiția exactă de polinomialitate este ca \(D/\gcd(D,N)\) să dividă \(X^{4096}+X\). O rădăcină a completării nu reprezintă o nouă contribuție.

[Verificarea](domain35.py) regenerează suporturile din distribuția \(w_k^2\), reconstruiește toate cele 70 de momente și compară coeficienții identităților la toate cele 102.400 de intrări. Ambele polinoame împart același factor suplimentar la 99.582 dintre ele. Am verificat și toate cele 3.178.965 de apariții ale punctelor active. Pe încă 14 intrări istorice și 590 dirijate admise am verificat exact restul prin pătrări modulare. [Verificarea independentă](../max_cartier/REPORT.md) a recuperat separat suporturile acestor cazuri. Cele 74 respingeri în amonte sunt raportate separat.

Masca de fază fizică determină o formă liniară binară pentru fiecare punct. Orice asemenea formă este \(\operatorname{Tr}(\mu_x e_x)\) prin nedegenerarea urmei. Interpolez public \(\lambda(x)=\mu_x/(xU(x))\) pe \(F^*\). În coordonata de la infinit scriu
\[
 d=z^{35}D(1/z),\quad n=z^{34}N(1/z),\quad
 \frac nd=\sum_{j\ge0}s_jz^j,\quad s_j=\sum_x w_xx^j .
\]
Suma urmărită este \(\operatorname{Tr}\sum_j\lambda_j s_j\). Nu presupun \(D(0)\ne0\). Singurul pivot aici este \(d_0=D_{35}\ne0\).

## VERIFIED · Toate cele 70 de momente

Fie \(C=U\lambda\bmod(X^{4095}+1)\). Prin împărțire descrescătoare a termenilor de grade 4094…70 cu U obțin
\[
 C=p+U R,\qquad \deg p\le69,\qquad R=\sum_{j=2}^{4026} R_j X^j .
\]
Această descompunere este unică. Termenul de grad maxim dintr-un R nenul produce prin U un termen de grad cel puțin 70, fără a înfășura. Dimensiunile sunt 70 și 4.025. De aceea
\[
 \sum_x\mu_x e_x=\sum_{\ell=0}^{69}p_\ell S_\ell+
                    \sum_{j=2}^{4026}R_j s_j,\qquad S_\ell=\sum_x e_x x^{\ell+1}.
\]
Prima urmă se poate aplica prin Z condiționate de datele clasice înainte de S1, cu acces la momentele originale și la mască. Această posibilitate algebraică nu este o modificare a controllerului din #76. Costul emiterii clasice și ordinea de disponibilitate a măștilor în concurs rămân de integrat.

[Proba pe cuvinte](open35.py) verifică masca pe fiecare element al corpului, apoi valorile pe fiecare intrare ponderată. S-au testat toate cele 13 separări la puteri ale lui 2 pe 81 de cazuri care acoperă toate greutățile observate. Nu confundăm cei 4.025 de coeficienți cu 4.025 de puncte de scanare.

## VERIFIED · Separarea celor două calcule

Pentru \(h=2^t\) și \(b=\lfloor4026/h\rfloor+1\) aleg
\[
 A=n d^{h-1},\quad H=1/d\bmod z^b,\quad
 Z_s=\sum_{j\ge0}R_{j+hs} A_j,\quad 0\le s<b.
\]
În caracteristica doi, \(n/d=A H^h\bmod z^{4027}\). Faza rămasă este exact
\[
 \operatorname{Tr}\sum_{s=0}^{b-1} Z_s H_s^h .
\]
O versiune echivalentă înmulțește toți cei 12 factori \(d^{2^i}\). Din \(d^{4096}\equiv d_0\bmod z^{4027}\) rezultă normalizarea cu inversa lui \(d_0\) la final. Testul care omite această normalizare este în [recipisă](../receipts/opening.json).

Pentru verificarea separată a intrărilor terminalului folosesc
\[
 T_s=\sum_{j\ge0}R_{j+hs}s_j,\qquad
 Z_s=\sum_{i=0}^{b-1-s}d_i^h T_{s+i}.
\]
A doua identitate urmează din \(A=d^h(n/d)\). [Funcția CPU](tail35.cpp) primește doar D,N, R și tabelele fixe de corp. Dezvoltă fracția prin împărțire, apoi produce T pentru h=128. Pentru h=256,512,1024 sunt suficiente subsecvențele. [active35.py](active35.py) confruntă fiecare T cu suma independentă pe suportul original, apoi testează Z și pe calea produsului polinomial la prima intrare din fiecare grup. Extragerea acestor date clasice este exclusiv o metodă de a pregăti probele. Folosirea lui \(T_0\) ca răspuns în locul circuitului ar presupune că întreaga problemă este deja rezolvată.

## VERIFIED · Reciprocă în registrele lui D

În [programul pe porți](series35.py), cele b cuvinte inițiale ale lui d rămân pe aceleași fire. Cele b proiecții primite sunt puse în primele b poziții alocate anterior lui N. Celelalte poziții rămân ocupate. Sunt păstrate și 13 fire exterioare. Întâi producem \(u=d_0^{-1}\) într-un cuvânt auxiliar. Normalizăm \(f=d/d_0\), cu termenul constant 1 implicit. Pentru b=32 avem
\[
 f^{-1}\equiv f^{255},\qquad 255=(1+2)(1+4)(1+16)
 \quad\text{în } F[z]/(z^{32}).
\]
În general produsul primilor k factori de forma \(1+2^{2^i}\) este \(2^{2^k}-1\). Ne oprim când \(2^{2^k}\ge b\). Pentru fiecare \(a=2^{2^i}\), aplicăm \(f\mapsto f f^a\). La poziția j păstrăm termenul vechi și adăugăm produsele \(f_{j-ak} f_k^a\) pentru \(1\le k\le j/a\). Ambele surse au indici mai mici decât j. Ordinea descrescătoare păstrează operanzii. Cazul \(j=ak\) cere doar operații liniare. Nicio poziție suplimentară de serie nu este alocată.

[Varianta pe blocuri](middle35.py) împarte intervalul în două. Întâi transformă interiorul jumătății superioare, apoi adaugă contribuțiile din jumătatea inferioară, la final transformă interiorul celei inferioare. Grupăm indici de același rest modulo a. Pentru m poziții pe jumătate, partea transversală are forma
\[
  Y_p=\sum_{i=0}^{m-1} A_i B_{m+p-i},\quad 0\le p<m.
\]
Prin transpunere este suficientă evaluarea a \(2m-1\) produse în F. Într-adevăr, pentru indeterminatele \(w_p\), coeficientul lui \(B_k\) în \(\sum_p w_pY_p\) este coeficientul de grad \(k-1\) al produsului
\((\sum_i A_i X^{m-1-i})(\sum_p w_p X^p)\).
Tabelele verifică toate perechile bazei înaintea conversiei la forme binare. Cei doi operanzi pot folosi aceleași fire. Formele egale se reduc la CX, cele distincte la două parități independente și o singură poartă CCX. La fiecare bloc alegem între această realizare și produsele individuale.

Dacă \(c=f^{-1}\) este rezultatul normalizat, aplicăm
\[
 \operatorname{Tr}\Big(u\sum_s Z_s^{2^{12-t}}c_s\Big).
\]
Un registru de 12 fire recuperează suma cu primul termen copiat. Împreună cu u sunt exact 24 de fire de lucru. La cota maximă sunt \(71\cdot12+13+24=889\) Q. Plata HMR a sumei utilizează toți operanzii încă disponibili. Retragem transformările în ordine inversă și închidem separat masca inversei scalare. [Probele](../receipts/grouped.json) compară biții tuturor coeficienților reciprocei cu împărțirea lungă și includ un control negativ de fază.

## Limita rezultatului

Circuitul de la această interfață începe cu Z. Producerea coerentă a lui Z din N, conservarea informației care permite întoarcerea la N și fazele acelei operații sunt încă deschise. Niciun cost local nu include o valoare inventată pentru acești pași.
