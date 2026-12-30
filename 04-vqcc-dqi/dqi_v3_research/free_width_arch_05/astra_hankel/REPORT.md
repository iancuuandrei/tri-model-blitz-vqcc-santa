<!-- SPDX-License-Identifier: Apache-2.0 -->
# Opt corecții dintr-o singură serie de momente

**Verdict · fără build.** În caracteristica doi putem înlocui cele opt produse de mijloc cu proiecții pe aceeași serie calculată la gradul 18. Pentru termenul aditiv în noile coordonate obțin exact **150 M pe sens** într-un model biliniar cauzal. Proiecția citește doar numitorul curent și momente vechi. Calculul comun al termenului aditiv cu contribuția noii ferestre cere **176 M** în aceeași clasă, înainte de împărțire. Disponibilitatea momentelor vechi pe fire rămâne obstacolul decisiv. La gradul 25, chiar și primele trei momente împreună cu starea și inversa au rang afin binar **900**.

Pentru corecțiile în coordonatele inițiale, limita de **158 M**, respectiv **166 M** pentru numărătorii întregi, se menține într-un model cu numitori corelați prin recurență. Deducția de mai jos precizează ipotezele. Diferența 158 − 150 nu este o economie netă. Cele două calcule au intrări și acțiuni omogene diferite. Rămâne certificat doar #76 la **306,231705418 B**, conform contractului rundei. Nu am reverificat arhiva.

## 1. Identitatea de deplasare

Lucrăm peste GF(4096) cu serii trunchiate la 34 de coeficienți. Scriem \(E=E_0\), \(q=A_{-1}\), \(D=A_0\), \(D(0)=1\), \(t=k-18\), \(h=2t\). Notăm cu \([P]_h\) fereastra de \(n\) coeficienți începând la \(h\), văzută ca polinom modulo \(z^n\). Introducem două continuante \(F_0=1,F_1=f_1,C_0=0,C_1=1\) cu aceeași recurență ca \(A_t\) de la \(t=2\). Atunci

\[
 A_t=D F_t+z^2q C_t,\qquad
 A_t E=C_t+z^{2t}D E_t.
\]

Prima egalitate vine din valorile inițiale. Pentru a doua, eliminarea lui \(A_{t-2}\) din două ecuații consecutive dă \(z^2E_t=f_t E_{t-1}+E_{t-2}\). Urmează inducția, cu termenul 1 din prima ecuație absorbit în \(C_1\).

Seria comună este

\[
 H=\frac{E+z^2 q E^2}{D}.
\]

Ridicarea la pătrat a unei serii în caracteristica doi dublează exponenții și ridică la pătrat fiecare coeficient. Din \(D A_t^2 H=A_t(A_tE)+z^2q(A_tE)^2\) rezultă

\[
 A_t^2 H=C_t F_t+z^{2t} A_t E_t+z^{4t+2}q D E_t^2.
\]

Produsul \(C_tF_t\) are grad cel mult \(2t-1\). Ultimul termen începe cu cel puțin \(2t+2\) poziții după marginea stângă. Pentru toate ferestrele, \([A_t^2 H]_h=A_tY\). Nu trebuie să calculăm continuantele, să prezicem vreun \(f_{t+1}\) sau să păstrăm \(q\) în dreapta pentru această egalitate.

## 2. Interfața exactă și inversa

Punem \(A=A_t\), \(P=[H]_h\), \(T=[E]_h\) și definim

\[
 W=[A^2 H_{<h}]_h,\qquad
 K=[z^2 q E^2+D H_{<h}]_h.
\]

Ambele depind numai de prefix și de datele numitorilor. În particular, în \(K\), coeficienții din \(E\) cu indice cel puțin \(h\) intră abia la \(2h+2\). Substituția triunghiulară pentru \(H\) poate emite termenii lui \(K\) drept sume parțiale. La nivel de cuvinte îi memorez separat în test. Toate relațiile următoare sunt modulo \(z^n\).

| Pas | Dus | Întors |
|---|---|---|
| Schimbarea ferestrei | \(P=(T+K)/D\) | \(T=D P+K\) |
| Proiecția | \(Y=(A^2 P+W)/A\) | \(P=(A Y+W)/A^2\) |

La întors aplicăm întâi proiecția inversă. Pentru corecția originală rezultă independent

\[
 [A E_{<h}]_h=D(W/A)+A K.
\]

Acesta este testul care împiedică confundarea lui \(W\) cu deplasarea în coordonatele vechi. Pătratul este liniar peste GF(2), iar interpolarea de mai jos este liniară peste GF(4096) după formarea pătratelor. Înmulțirea a două variabile din corp se taxează cu 1 M.

## 3. Proiecția Hankel transpusă

Pentru paritatea \(p=0,1\), scriem \(b_i=H_{2(t-1-i)+p}\) pentru \(0\le i<t\) și \(u_i=A_{i+1}^2\), unde indicele lui \(A\) desemnează aici poziția unui coeficient. Obținem

\[
 W_p=\sum_{i<t} u_i b_i,\qquad
 W_{p+2}=\sum_{i<t} u_{i+1} b_i\quad(n=4).
\]

La două cuvinte sunt \(2t\) produse. La patru alegem \(t+1\) puncte distincte \(x_j\) și rezolvăm \(u_i=\sum_j c_j x_j^i\) o dată pentru ambele parități. Produsele \(c_j\sum_i b_i x_j^i\), însumate cu ponderi 1 și \(x_j\), dau ambele ieșiri pentru acea paritate. Avem \(2(t+1)\) produse. Matricea Vandermonde și inversa ei sunt fixe.

| k | h | n | W la dus sau la întors | Conversia prin D | A² și A | Total fără pregătire |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 8 | 2 | 8 | 1 | 5 | 14 |
| 23 | 10 | 2 | 10 | 1 | 5 | 16 |
| 24 | 12 | 2 | 12 | 1 | 5 | 18 |
| 25 | 14 | 4 | 16 | 6 | 16 | 38 |
| 27 | 18 | 4 | 20 | 6 | 16 | 42 |
| 29 | 22 | 4 | 24 | 6 | 16 | 46 |
| 31 | 26 | 4 | 28 | 6 | 16 | 50 |
| 33 | 30 | 4 | 32 | 6 | 16 | 54 |
| **Sumă** | | **26** | **150** | **33** | **95** | **278** |

**VERIFIED pe cuvinte.** Contorul numără operațiile efectiv evaluate pentru o traiectorie activă completă, separat pentru fiecare sens. Pentru schimbarea inițială \(E\leftrightarrow H\), implementarea directă mai face o singură dată pe sens 216 M pentru \(q E^2\) deplasat și 441 M pentru operatorul triunghiular al lui \(D\), deci **657 M**. Acest preț descrie implementarea testată. Alți algoritmi de pregătire pot avea alt cost. Nu adaug altă convoluție pentru \(K\), ale cărui sume se formează din produsele deja calculate. Dacă intrarea ar fi deja \(P\), proiecția și cele două operații cu \(A\) ar costa 245 M pe toate ferestrele. Acest caz schimbă porturile rândurilor plătite și cere în continuare prefixul lui \(H\).

**Acces anticipat, exclus din calculul cauzal.** Suprapunând primele două ferestre, putem grupa coeficienții lui \(A_4^2\) și \(A_5^2\) ca două rânduri și momentele pare și impare ca două coloane. Două produse matriciale 2×2 prin formula Strassen plus perechea rămasă costă 16 M în loc de 18 M. Testul comun trece pe 102.331 cazuri. Cele 148 M care ar rezulta pentru toate corecțiile ar cere coeficienți din \(A_5\) înainte de obținerea lui \(Y_4\). Chiar \(A_5(0)=1/Y_4(0)\). În plus, 96 dintre traiectoriile active la 22 se opresc înainte de 23.

## 4. Ce demonstrează testul de rang pe numitori corelați

### Model

Fixăm familia algebrică de traiectorii unitare regulate până la 33, cu relațiile din brief, numitorii de lungimile date și \(D(0)=1\). Limitele de mai jos privesc formule care funcționează pe întreaga familie. Nu presupunem independența coeficienților numitorilor. Nici nu afirmăm că fiecare rescalare a unei traiectorii regulate provine din eșantionul oficial.

Fie \(X\) lista tuturor coeficienților lui \(A_s\), \(-1\le s\le15\), a celor doi coeficienți din fiecare \(f_s\) și a scalarilor \(V_s=1/A_s(0)\), \(1\le s\le15\). Verific două clase **separate** de produse cu ponderi fixe în GF(4096).

- În clasa E, fiecare produs înmulțește o formă liniară în \(X\) cu una în cei 34 de coeficienți ai lui \(E\).
- În clasa H, fiecare produs înmulțește o formă liniară în pătratele componentelor lui \(X\) cu una în cei 34 de coeficienți ai lui \(H\).

Se admit combinații liniare arbitrare ale produselor, termeni afini în \(X,E,H,K\) și în pătratele lor. Constanta 1 este deja în \(X\). În clasa E, \(V_{s+1}\) ca termen liniar liber pentru un pas de legătură \(s\) se poate folosi numai după acel pas. Dăm chiar acces simultan la toate componentele lui \(X\) în factorii produselor din clasa E. Pentru limita cauzală din clasa H, până la ieșirea \(t\) putem folosi numai componente ale lui \(X\) formate până la \(t\). Ambele clase relaxează memoria și lasă libere formele fixe și accesul la momente. Ele nu acoperă produse în cascadă, schimbarea neliniară a variabilelor, amestecarea celor două clase ori codificările generale peste GF(2).

### De ce testul finit este un certificat în acest model

Pentru \(\lambda,\mu\ne0\) și \(p_s=s\bmod 2\) aplicăm

\[
 A'_s(z)=\lambda^{-s}\mu^{p_s} A_s(\lambda z),\qquad
 f'_s(z)=\lambda^{-1}\mu^{2p_s-1}f_s(\lambda z),\qquad
 E'_s(z)=\lambda^{s+1}\mu^{p_s-1}E_s(\lambda z).
\]

Înlocuirea în ambele recurențe păstrează ecuațiile, lungimile, regularitatea și \(D(0)=1\). Pentru coeficientul \(i\), exponenții lui \((\lambda,\mu)\) sunt \((i-s,p_s)\) la \(A_s\), \((i-1,2p_s-1)\) la \(f_s\), \((s,-p_s)\) la \(V_s\) și \((i+1,-1)\) la \(E,H,K\). Indicii lui \(K\) sunt globali. Pătratele dublează exponenții, produsele îi adună. Perechile distincte rămân distincte modulo 4095. Caracterele torului multiplicativ sunt liniar independente, echivalent cu inversabilitatea a două matrice Vandermonde pe elementele nenule. O relație valabilă pe toate orbitele trebuie deci să se anuleze separat în fiecare grup de exponenți.

Programul folosește 512 traiectorii reale cu nivel cel puțin 33, verifică recurențele și formează explicit coloanele fiecărui grup. Eliminarea Gaussiană exactă folosește întâi toate coloanele auxiliare, apoi pe cele vizate. Pentru un grup cu \(m\) coloane se folosesc primele \(m+4\) traiectorii din ordinea deterministă a selecției. O coloană vizată care rămâne pivot după toate auxiliarele certifică independența corespunzătoare. Nu e nevoie să eșantionăm rescalările.

| Clasă | Grupuri relevante | Coloane testate | Pivoți | Coloane vizate devenite pivoți |
|---|---:|---:|---:|---:|
| E | 84 | 14.070 | 13.940 | 4.130 |
| H | 112 | 10.450 | 10.369 | 2.822 |

În clasa E sunt vizate toate \(A_s[i] E_\ell\) cu \(s\) unul dintre cele opt praguri, \(0\le i<2s+n_s\) și \(i+\ell\ge2s\). În clasa H sunt vizate toate \(A_s[i]^2 H_\ell\) cu \(0\le i\le s+n_s/2-1\), inclusiv pentru indicii de sub diagonală. În ambele cazuri \(0\le\ell<34\). Pentru clasa E singurele coloane libere scoase din test sunt cele șapte \(V_{s+1}\) cu \(s\) prag și \(s+1\le15\). La orice ieșire ulterioară le înlocuim prin identitatea exactă

\[
 V_{s+1}=E_s[0]=\sum_{i+\ell=2s} A_s[i] E_\ell.
\]

La ieșirea \(s\), o asemenea valoare ar cere răspunsul încă necalculat. La acces anticipat, prima componentă a numărătorului ar deveni gratuită.

### Limita de 158 și 166 pentru clasa E

Transformăm tensorul de coeficienți într-o matrice cu rânduri \((s,i)\) și coloane \((t,r,\ell)\) pentru ieșirea \(r\) a pragului \(t\) și intrarea \(E_\ell\). Un produs contribuie rang cel mult unu. Pentru fiecare \(s\) reținem indicii \(i=1,\ldots,2s+n_s-1\) la corecții și adăugăm \(i=0\) la numărători. Asociem rândului coloana

\[
 (s,\max(i-2s,0),\max(2s-i,0)).
\]

În formula directă această submatrice este identitatea. Ordonăm perechile descrescător după \(\max(2s-i,0)\), apoi crescător după \(s,i\). Într-o formulă echivalentă, libertățile de sub diagonală \(i+\ell<2s\) pot apărea numai pe rânduri strict anterioare coloanei alese. Același lucru se întâmplă cu adaosul pe \(i+\ell=2s\) dintr-o inversă liberă \(V_{s+1}\) într-un bloc \(t>s\). Celelalte valori sunt impuse de pivoții certificați. Submatricea rămâne triunghiulară cu diagonala 1. Programul verifică toate perechile de indici. Rezultă un rang de cel puțin 158 sau 166, chiar dacă se partajează produsele între ferestre și se folosesc coeficienți ai altor numitori din recurență.

### De ce 150 este exact pentru W și de ce comasarea cu fereastra costă 176

Separat de \(W\), considerăm și ținta \(N=[A_t^2 H]_{2t}=A_t Y\). Aceasta include contribuția ferestrei noi, înainte de împărțirea prin \(A_t\). Limita pentru \(N\) este o deducție matematică din aceiași pivoți ai clasei H. Contorul programului măsoară implementarea separată a lui \(W\) din secțiunea 3.

La ieșirea \(t\), proiectăm tensorul pe coeficienții celui mai nou rând \(A_t[i]^2\), până la \(i=t+n/2-1\). Pornim de la \(i=1\) pentru \(W\) și de la \(i=0\) pentru \(N\). Pivoții certificați fixează toți coeficienții acestor produse cu \(H\) în orice formulă echivalentă. Niciun produs încheiat până la pragul anterior nu are parte în acest bloc. Putem astfel însuma limitele locale fără să taxăm același produs de două ori.

Pentru \(n=2\), cele două produse scalare pe parități au rang exact \(2t\) pentru \(W\), respectiv \(2(t+1)\) pentru \(N\), prin aplatizare după intrarea \(H\).

Pentru \(n=4\), fie \(d\) numărul momentelor pe paritate și \(m\) numărul coeficienților pătrați. Avem \((d,m)=(t,t+1)\) pentru \(W\) și \((d,m)=(t+2,t+2)\) pentru \(N\). Ordonăm coeficienții pătrați descrescător după indice. Ordonăm ieșirile în succesiunea \(2,0,3,1\). Fixând intrarea momentelor, obținem un spațiu \(S\) de matrice cu \(m\) rânduri și patru coloane

\[
 (P,\ zP,\ Q,\ zQ)\pmod {z^m},\qquad \deg P,\deg Q<d,
\]

unde \(P,Q\) reprezintă momentele pare și impare în ordine crescătoare. Spațiul are dimensiune \(2d\). Pentru o matrice \(R\) cu patru coloane notăm cu \(a_i\) perechea intrărilor din coloanele 1 și 3 ale rândului \(i\), cu \(b_i\) perechea din 2 și 4, rândurile începând la zero. În \(S\), perechea \(a_0\) este arbitrară, iar

\[
 \delta(R)=(b_0,\ b_1-a_0)=(0,0).
\]

Orice matrice de rang unu din \(S\) are \(a_0=0\). Într-adevăr, dacă \(a_0\ne0\), rândul 1 trebuie să fie proporțional cu rândul 0, deci \(b_1=0\), deși \(b_1=a_0\).

Presupunem că ajung cel mult \(2d+1\) matrice de rang unu pentru a genera un spațiu care conține \(S\). Spațiul generat nu poate fi chiar \(S\), fiindcă proiecția pe \(a_0\) ar fi nulă. Câtul după \(S\) are deci dimensiune unu. Rescalăm toate generatoarele exterioare lui \(S\) la aceeași clasă în cât. Au aceeași pereche \(\delta=(v,w)\).

- Dacă \(v\ne0\), proporționalitatea primelor două rânduri dă \(a_0=b_1-w\in -w+\langle v\rangle\).
- Dacă \(v=0\), atunci \(a_0=0\) sau primul rând este nenul și \(b_1=0\), ceea ce dă \(a_0=-w\).

Diferențele generatoarelor rescalate au deci proiecții pe \(a_0\) într-un spațiu de dimensiune cel mult unu. Aceste diferențe împreună cu generatoarele din \(S\) trebuie să genereze \(S\), unde \(a_0\) are două dimensiuni. Contradicție. Sunt necesare cel puțin \(2d+2\) produse.

Pentru \(W\), interpolarea din secțiunea 3 atinge limita. Pentru \(N\) se aplică aceeași interpolare în \(d+1\) puncte pe fiecare paritate, cu \(b_i=H_{2(d-1-i)+p}\) și vectorul de lungime \(d+1\) format din zero urmat de \(A_t[0]^2,\ldots,A_t[t+1]^2\). Cele două produse scalare decalate dau exact componentele \(p,p+2\).

În clasa H cauzală rezultă **150 M pentru W** și **176 M pentru N**, ca ținte alternative. Prima sumă este \(2(4+5+6)+2(8+10+12+14+16)\). A doua adaugă câte două produse la primele trei praguri și câte patru la ultimele cinci. Fără cauzalitate, aplatizarea după coeficienții pătrați ai celor opt rânduri dă doar 75 de dimensiuni independente pentru W. Nu pretind optimalitatea variantei anticipate de 148 M.

## 5. Validare, memorie și decizie

Prin comanda protejată din directorul alocat, programul a folosit datele comune cu amprenta SHA-256 `cec931139f2cd927fe5c52f01f07fcee459b13fd34d6286b7968fcd923083c4c`. Au trecut 102.400 de cazuri ponderate, 14 istorice și 664 dirijate. Sunt **689.630 de legături active**, la care am comparat \(Y\), \(P\), corecția originală și restaurarea lui \(T\), și **134.994 de legături dezactivate** pe care am păstrat \(T\) ocupat. Am verificat și restaurarea celor 34 de coeficienți inițiali pe ramura cu cel puțin o legătură activă. Nu au apărut diferențe. Cele opt testări pe același caz nu sunt probe independente. Dintre cele 103.078 de cazuri, 28.054 ajung până la gradul 33.

Pe 2.048 de traiectorii aliniate, am calculat rangul afin peste GF(2) scăzând prima probă și eliminând exact pe biți. Baza este formată din \(A_t,A_{t-1}\), cele \(34-2t\) cuvinte rămase și \(1/A_t(0)\). Controlul constant pe eșantion nu intră în rang. Am repetat cu sufixul original și apoi cu sufixul lui \(H\). Ambele variante dau aceleași ranguri. Coloanele de mai jos includ baza de 864 biți.

| k | Active | Identități | Cu întregul prefix H | Cu W | Cu K și W |
|---:|---:|---:|---:|---:|---:|
| 22 | 102.427 | 651 | 960 | 888 | 912 |
| 23 | 102.331 | 747 | 984 | 888 | 912 |
| 24 | 102.161 | 917 | 1.008 | 888 | 912 |
| 25 | 101.799 | 1.279 | 1.032 | 912 | 960 |
| 27 | 99.107 | 3.971 | 1.080 | 912 | 960 |
| 29 | 89.146 | 13.932 | 1.128 | 912 | 960 |
| 31 | 64.605 | 38.473 | 1.176 | 912 | 960 |
| 33 | 28.054 | 75.024 | 1.224 | 912 | 960 |

Cu primele trei cuvinte din \(H\) se ajunge la 900 în fiecare rând. De fapt, fiecare prefix complet mărește rangul cu exact \(12h\), așadar nici trei combinații GF independente ale prefixului nu pot rămâne citibile afin simultan cu baza. Acesta este un obstacol pentru accesul simultan. Lasă deschise producerea și consumul succesiv ori o codificare neliniară. Chiar și varianta numai cu \(W\) trece de 889 la toate cele cinci ferestre de patru cuvinte.

**PROJECTED, numai comparație cu bugetele.** La 18→25→27, calculul testat cere 38 M pe sens înainte de pregătire. La tariful ipotetic de 42 T/M, acestea ar însemna 1.596 T față de alocația de 1.271 T. Chiar cu intrarea transformată, cele 32 M ar însemna 1.344 T. În ansamblu, pentru pragul de 290 B și cu triunghiurile de 7.752 T păstrate, rămân 59 M pe sens. Cele 150 M numai pentru \(W\) depășesc acest plafon. Dacă se schimbă triunghiurile, chiar și plafonul de 151 M pe sens cu toate celelalte operații gratuite este sub cele 176 M pentru numărătorul comasat din clasa H. Nu adun acțiunea omogenă veche cu noua implementare.

**Lipsuri.** Testul clasic accesează \(H_{<h},K,D\) din stocare separată. La portul real există numai \(A_t,A_{t-1},T,c,c/A_t(0)\). Nu am implementat înlocuirea acestei stocări, compatibilitatea cu rândurile deja plătite, generarea și schimbarea controalelor, opririle și salturile, curățarea auxiliarilor, faza sau semnele HMR. Costul total în porți și vârful Q rămân necunoscute (`null` în JSON). Rezultatul este o identitate verificată și o limită restrânsă pentru un strat de produse. `build=false` și `net_saving=null`.

### Reproducere în PowerShell

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_05\astra_hankel'; $env:TMP=$env:TEMP=$PWD.Path; python -I -B ..\guard.py check.py
```

