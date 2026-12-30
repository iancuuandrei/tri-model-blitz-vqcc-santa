<!-- SPDX-License-Identifier: Apache-2.0 -->
# Proiecții echivalente pentru faza din D și N

**VERIFIED.** La \(h=128\), o relație nulă elimină ultimul rând. Pentru o mască de grad 4.026, rămân obligatoriu **1.085 din 1.120** funcții independente dacă cerem identitatea pe toate perechile cu \(D\) monic, liniaritate în \(n\) peste corp și grad boolean cel mult 7 în coeficienții lui \(D\). Păstrarea ultimelor patru cuvinte din \(n\) produce o coliziune între **opt intrări distincte** după S1/S2. Pe cele două măști dense testate, modelul de cascadă cu o etapă afină pentru fiecare putere Frobenius cere minimum **272 de cuvinte simultane** în oricare dintre cele 5.040 de ordini.

**CERTIFIED** rămâne #76 la 306,231705418 B, 325.266,923695 T/shot și 889 Q. **PROJECTED.** Nu propun build sau economie netă. Am verificat transformări algebrice. Lipsesc un calcul ieftin al coeficienților, programarea fizică și verificarea semnelor HMR.

## Ce permite o schimbare reversibilă

Lucrez în \(F=\mathrm{GF}(4096)\). Folosesc \(d=z^{35}D(1/z)\), \(n=z^{34}N(1/z)\), \(d_0\ne0\). Pentru masca deschisă \(R\), pun \(H=1/d\), \(W_s=H_s^h\) pentru \(0\le s<b=4096/h\) și zero în rest. Funcționala cerută este

\[
 Cn=WZ,\qquad C_a=\sum_{j\ge0}R_{j+a}H_j,\qquad
 Z_s=\sum_j R_{j+hs}[z^j](nd^{h-1}).
\]

Pe toate valorile lui \(n\), egalitatea urmelor pentru două transformări \(F\)-liniare impune egalitatea funcționalelor prin nedegenerarea urmei. Relația \(WZ=Cn\) urmează din \(n/d=(nd^{h-1})(1/d)^h\).

**Dacă \(C\ne0\)**, notez \(c=C/W_0,\ w=W/W_0\). Dacă numai \(c_0\) este nenul, fac \(n_0\gets n_0+n_1\) și \(c_1\gets c_0\). Aleg un pivot \(p>0\) cu \(c_p\ne0\). Mai trebuie două operații de rang unu, în ordine.

\[
 n_p\gets n_p+(1+c_0)n_0/c_p,\qquad
 n_0\gets n_0+\sum_{j>0}(c_j+w_j)n_j.
\]

În \(w n_{\rm nou}\), termenii \(w_j\) se anulează și primul pas dă coeficientul \(c_0\). Inversa repetă operațiile în ordine inversă. Aceasta evită tabelul de 1.120 de intrări **dacă sunt furnizate \(C,W\)**. Calculul lui \(C\) prin împărțire lungă în test este un etalon.

**Dacă \(C=0\)**, nicio permutare pe cele 35 de cuvinte cu \(D\) fix, spectatorii intacți și temporarele curate nu poate da faza constantă pentru toate \(n\). Terminalul are exact jumătate dintre semne negative. Un bit suplimentar este suficient pentru fază. Păstrez \(u=\mathrm{Tr}(Wn)\), adun la \(n_0\) valoarea \(u\eta/W_0\) cu \(\mathrm{Tr}(\eta)=1\), apoi inversez după terminal. Bitul rămâne ocupat peste terminalul care folosește deja cei 24 de temporari. Egalitatea în corp la zero ar cere 12 biți prin același argument de numărare.

Criteriul exact pentru anularea pe toate valorile lui \(n\) este \(C=0\iff D\mid R\) în variabila \(X\). Șirul \(s_j=[z^j](n/d)\) satisface \(\sum_i D_i s_{j+i}=0\), iar primele 35 de valori sunt coordonate independente prin triunghiularitate. Reducerea lui \(R\) modulo \(D\) dă criteriul. În masca din *open35* am izolat un divizor de grad 32. Pentru câtul \(G\) de grad 3.994, toate cele 35 de teste \(\gcd(G,X^{4096^k}+X)=1\), \(1\le k\le35\), au trecut. Niciun \(D\) de grad 35 nu divide această mască. O mască dirijată cu factor \(\prod_{x=1}^{35}(X+x)\) a dat \(C=0\) pe toate cele 64 de intrări sintetice corespunzătoare.

**Obstrucție polinomială.** Pe secțiunea \(d_0=1\), matricea \(L\) a unei compuneri de forfecări polinomiale are determinant 1. Dacă fiecare variabilă are grad cel mult \(h-1\) în \(L\), atunci \(WL=C\) are grad individual cel mult \(h(b-1)+h-1=4095\). Egalitatea pe corp s-ar extinde prin interpolare la închiderea algebrică. Acolo \(R\) de grad 4.026 are întotdeauna un divizor monic de grad 35, deci \(C=0\), în contradicție cu \(W_0=1\) și inversabilitatea lui \(L\). Chiar pentru o transformare liniară arbitrară în date, coloana \(v\) a inversei cu \(Cv=1\) trebuie să încalce măcar una din limitele \(\deg_{d_i}v_a\le4095-\lfloor(4026-a)/i\rfloor\), prin același argument.

## Rangul care supraviețuiește relațiilor nule

Pun \(t=\log_2 h\), \(d_0=1\), \(R_{4026}\ne0\) și \(Z'=M(d)n\). Consider toate funcțiile pe secțiunea monică, cu exponenți reduși la 0…4.095. Gradul boolean este maximul sumei ponderilor binare ale exponenților unui monom. Puterile Frobenius sunt forme liniare, iar monomii reduși de pondere cel mult \(t\) formează o bază prin independență și numărare.

Aleg \(m=\prod_{k<t}d_{i_k}^{2^k}\), \(i_0\ge2,\ i_{k>0}\ge1\). În \(WM=C\) extrag \(m d_1^{h\alpha}\), \(0\le\alpha<b\). La grad cel mult \(t\) în \(M\), cele \(t\) poziții joase consumă tot gradul. Fără reducere, singurul termen posibil din \(W_s\) este \(d_1^{h\alpha}\), deci \(s=\alpha\).

Reducerea exponenților nu schimbă concluzia. Pentru exponentul jos \(u<h\) al lui \(d_l\), partea înaltă cerută este \(hA\), cu \(A=\alpha\) dacă \(l=1\) și 0 altfel. Orice contribuție \(h\beta\) din \(W_s\) are \(l\beta<b\). O reducere la un exponent pozitiv cere în \(M\) exponentul \(u+hA+4095-h\beta\). La \(u>0\), schimbarea ponderii este \(\nu_2(u)-1+\mathrm{wt}(b+A-\beta)\). Ea este pozitivă deoarece pentru \(u\) impar avem \(l\ge2\), deci \(\beta<b/2\). La \(u=0\) o reducere posibilă cere toate cele \(t\) poziții joase. Scriptul verifică exhaustiv aceste inegalități.

Pe secțiunea monică, \(H=d^{4095}\bmod z^{4096}\). Fiecare poziție binară a monomului extras selectează un singur coeficient în factorul Frobenius corespunzător. Rezultă \([m]M_{s,a}=R_{j+hs+a}\), \(j=\sum_k2^ki_k\). Valorile \(j\) acoperă tot intervalul \([h,35(h-1)]\). Pentru fiecare \(s<b-1,\ a<35\), rândul \(j=4026-hs-a\) dă un minor triunghiular cu diagonala \(R_{4026}\). Rangul modulo funcții de grad sub \(t\) este cel puțin \(35(b-1)\). Într-o factorizare cu matrice constante \(M=M_{<t}+\sum_l f_l(d)A_l\), fiecare control scalar \(f_l\) contribuie cel mult o dimensiune. Limita se atinge fără cerința de injectivitate. Pentru \(v_s=(d_{b-1-s}/d_0)^h\) avem \(Wv=0,\ v_{b-1}=1\). Înlocuiesc \(Z\) cu \(Z+v(Z_{b-1}+y)\) pentru \(y=0\) sau un cuvânt copiat. La pasul 128, simpla omitere a rândului schimbă rezultatul în corp în toate cele 81 de probe ponderate ale măștii coordonatorului. Ultimul rând inițial folosește numai \(j\le h-70\) și are grad cel mult \(t-1\) pe secțiunea monică.

Pentru grad \(t+e\) aleg \(i_k\ge2^{\max(0,e+1-k)}\). Verificarea exhaustivă arată că orice reducere costă peste \(e\) poziții în plus. Rămân deplasări \(d_1^{h\gamma}\) cu \(\mathrm{wt}(\gamma)\le e\). Fiecare deplasare aplică o translație trunchiată pe coloana \(s\) a acelorași matrici de coeficienți. Rangul minorului împărțit la numărul de deplasări dă la \(h=128\) limitele inferioare 1.085, 181, 68, 41 și 34 pentru gradele 7…11.

## Două teste de reversibilitate și lățime

**VERIFIED.** La \(h=128\), aleg \(y=n_{31}\) și păstrez \(n_{32..34}\). Pentru rădăcinile 3…36 și 2496, minorul inițial de ordin 31 are rang 30. Am transformat un vector din nucleu în variații de amplitudine prin \(N(x)/(xU(x)D'(x))\) pe locatorul monic, exclusiv în oracol. Din 4.096 combinații, 35 au amplitudini nule. Restul de 4.061 au trecut S1/S2. Apar 2.560 valori brute \(D\), dintre care 1.052 cu coliziuni. La \(D_{35}=1946\), opt \(N\) distincte au aceeași imagine completă pe cele 35 de cuvinte. Înlocuirea lui \(n_{31}\) cu \(n_0\) ca valoare copiată repară acest locator. Determinantul completării monice este 3449. Am verificat inversa pe toate cele 4.061 de perechi. Martorul privește aceste patru coordonate fixe, fără acces la spectatori.

**VERIFIED.** Într-o cascadă liniară în date, etapa \(k\) are matrice afină în \((d_i^{2^k})_i\). Fiecare putere apare o dată, în orice ordine. La o tăietură după mulțimea \(S\), tensorul extras mai sus se factorizează prin cuvintele vii. Matricea sa are intrări \(R_{u+v}\), unde \(u=a+\sum_{k\in S}2^ki_k\), \(v=hs+\sum_{k\notin S}2^ki_k\). Am verificat toate submulțimile pe masca coordonatorului și pe cea cu 35 de rădăcini prin minori triunghiulari sau eliminare exactă. La \(h=128\) rangurile minime pe tăieturi sunt **35, 68, 136, 272, 244, 122, 61, 31**. Ordinea crescătoare le atinge pentru tensorul extras. Fiecare produs separat între o formă de date și o formă de control aduce rang cel mult unu la ambele tăieturi adiacente. Suma maximelor adiacente impune 1.175 produse înainte. Minimul de 272 la a treia tăietură persistă și la \(h=256,512,1024\).

**PROJECTED.** Cu \(D\) păstrat și 13 spectatori, o trecere cere \(13+12(36+272)=3709\) Q. Numai restul #76 de 192.375,119544 T, cu aceeași penalizare, ar costa 3.152,603 B la această lățime. La 889 Q încap 37 de cuvinte, deci o sumă de treceri separate în aceeași ordine cere minimum opt. La 42 T/produs în ambele sensuri și 18.860 T pentru terminal, limita condiționată la 128 este 117.560 T. Nu aplic această taxă ștergerii HMR. Rămân deschise intercalarea etajelor, actualizările de grad mai mare și exploatarea domeniului fizic restrâns.

## Verificare și atribuire

**VERIFIED.** Am reluat S1/S2 în orientarea originală #76 pe 102.400/102.400 ponderate, 14/14 istorice și 590/664 dirijate cu identitatea rațională completă. Două respingeri au intrări nule, 72 au pivoți S1 nuli. \(D_{35}\ne0\) peste tot. Pe ponderate, \(D(0)=0\) în 51.635 de cazuri și \(N\) are grad 33 în 24 de cazuri, 34 în rest. Pentru fază am folosit 81 ponderate stratificate, toate cele 604 istorice și dirijate admise, 64 sintetice și 256 formale. Am folosit măștile coordonatorului și *max_cartier*, masca cu 35 de rădăcini, \(X^{4026}\), \(X^2\) și masca nulă. Cele patru tăieturi dau 24.120 verificări per transformare și 4.200 verificări pe coloane, fără erori.

Reproducere cu `python -I -B ..\guard.py check.py` și prefixul CPU prescris. Surse locale Apache-2.0 pentru #76 de Syed Asad Ali și colaboratorii din *source76/NOTICE*, *neon_bridge* pentru S1/S2, *max_frontier* pentru aritmetică, *front*, *domain35*, *open35* și *max_cartier* pentru convențiile de test. Am folosit costul terminalului din *middle35* și reperul din arhiva #76. Amprentele, minorii și martorii sunt în `receipt.json`.
