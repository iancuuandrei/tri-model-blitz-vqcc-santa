<!-- SPDX-License-Identifier: Apache-2.0 -->
# R36 · Recuperarea unui prim pivot nul

**VERIFIED, domeniu algebric.** Toate cele patru erori native distincte din R36b și R36c au fost reproduse din sămânța circuitului respectiv. Cele două erori de extracție și cele două de conversie au o interpretare comună. La un nod dublu, o pereche de pași reprezintă o matrice polinomială. Dacă primul pivot dispare, se schimbă poziția produsului nediagonal. În loc să păstrez doar o definiție a inversei în zero, schimb și acțiunea matricei în apelurile următoare și la retur.

**Domeniu fizic.** Schimburile controlate din S2 sunt explicite și testate. Costul lor depășește bugetul. S1, terminalul și S3 sunt modele algebrice. Niciunul dintre cele două circuite măsurate nu include aceste schimbări. Nu există un scor pentru ele.

## Extragerea și sinteza

Fie $m=x^2+x+\kappa$ ireductibil și $[n:d]$ perechea care intră într-un nod dublu. În cazul obișnuit, notând cu $P,H$ cele două polinoame de grad sub doi, refacerea de la coadă la cap folosește
$$
n=m n_1+H d_1,\qquad d=m d_1+P n.
$$
La $n\bmod m=0$, presupun $d\bmod m\ne0$ și $n/m\bmod m\ne0$. Atunci
$$
P=0,\qquad H=d/(n/m)\pmod m,\qquad
n=m n_1,\qquad d=m d_1+H n_1.
$$
Prin urmare aplicarea convenției $P=0$ în prima formulă ar plasa $H$ de partea greșită. Cele două matrici sunt conjugate prin schimbarea rândurilor și coloanelor. Pentru că $m'=1$, avem $n'=n/m$ modulo $m$ în această ramură. Termenul $H$ este exact cel stocat de recurența bazată pe rădăcina pătrată a lui $n'd+nd'$. Această expresie este simetrică la schimbul lui $n,d$.

În interogările viitoare ale S1 și la terminalul zero conjug perechea prin două schimburi. La infinit, coordonatele reciproce sunt $z^{r-1}n(1/z)$ și $z^r d(1/z)$. Termenul $H n_1$ contribuie în a doua coordonată cu un factor $z^2$ sau mai mare, așa că dispare în jetul de ordin doi. În această ramură a terminalului de la infinit se pot suprima ambele contribuții ale lui $H$. Dacă numărătorul s-a terminat deja și $H=0$, cele două matrici coincid. O anulare dublă interioară nu este rezolvată prin această observație.

[Diagnosticul exact](../receipts/pivot36.json) pentru seria A din R36c confirmă prima problemă în poziția 25. Valoarea lui $H$ este $(1847,533)$. Se schimbă toate cele șase perechi ulterioare de la 27 la 32. Corectarea exclusiv a sintezei sau exclusiv a extracției și terminalului eșuează. Împreună dau o fracție exactă, un locator de grad 35 fără rădăcini multiple și restaurarea tuturor celor 33 de perechi și a stării terminale.

[Recensământul](../receipts/transpose36.json) verifică exact coeficienții identităților $DS$ și $GD+N=U P$ pe toate cele 102.400 de probe ponderate. Acolo nu a fost nevoie de nicio transpunere cu $H$ nenul. Am folosit și [128 de intrări construite](../receipts/forced36.json), câte opt la fiecare primă poziție impară, tocmai pentru a testa ramura nouă. Pentru pozițiile mici impun un prefix și determin numărătorul prin congruențe. Pentru cele mari fixez un locator cu rădăcini distincte și determin rândul inferior al produsului de matrici, apoi refac prefixul înapoi. Transform fiecare instanță în amplitudini nenule și reconstruiesc cele 70 de momente. Un factor comun a anulat o amplitudine și a redus greutatea reală de la 35 la 34. Am păstrat cazul. Toate cele 128 de cazuri trec și toate eșuează la controlul cu orientarea veche. Detaliile sunt în [forced36.py](forced36.py).

Pe seria dirijată veche, extinderea la toate pozițiile impare crește numărul de intrări acceptate de la 590 la 662 din 664. Ultimele două sunt exact vectorii cu toate cele 70 de momente nule, la indicii 630 și 631, verificabili cu [initial36.py](initial36.py). Rămân în afara traseului. Nu sunt contabilizate ca treceri.

## Schimbul fără un cuvânt suplimentar

La intrarea în perechea de sinteză, $n_1$ are $r$ coeficienți și $d_1$ are $r+1$. Presupun disponibil un bit coerent de orientare $f$, cu $f=1\Rightarrow P=0$. Operațiile de schimb de mai jos sunt controlate pe acel bit.

1. Schimb cei $r$ coeficienți ai lui $n_1$ cu partea joasă a lui $d_1$. Mut termenul superior al lui $d_1$ în prima jumătate a lui $P$ prin încă un schimb. Pe ramura activă acest cuvânt este zero.
2. Rulez pasul existent pentru $H$. Produsul vede în sursă $n_1$ completat cu un zero. Restitui termenul superior din registrul lui $P$ înainte de pasul pentru $P$.
3. După al doilea pas, pe a doua ieșire înlocuiesc în baza publică ultimul monom cu $m x^r$. Schimb doar primii $r+2$ coeficienți între ieșiri, apoi revin la baza inițială. Termenul superior păstrează astfel contribuția completă a lui $d_{1,r} m x^r$.
4. La retur inversez ordinea operațiilor. Identitatea comparației de mască se verifică abia după deplasarea capetelor amânate. Testul inițial care cerea refacerea imediată a fiecărei perechi a eșuat. Pe datele complete apar 42.419 capete amânate.

**VERIFIED, interfață S2.** [pairs36.py](pairs36.py) execută CX, CCX, CX pe fiecare bit al schimbului în paralel pe cuvinte. Nu adaugă măsurători. Au fost verificate 103.206 intrări, 3.302.592 capete consumate și 79.262.208 coeficienți de mască, plus 994.080.192 verificări de semne în nucleele fizice de inversare. [Registrul](../receipts/pairs36.json) separă intrările, efectul nerespectării termenului superior și costul pe poziții. Produsele moștenite din afara nucleului de inversare au fost verificate în modelul pe cuvinte. Nu revendic verificarea tuturor semnelor unui circuit integrat.

Schimburile costă exact $24(2r+4)$ CCX pe ambele sensuri, inclusiv 480 pentru poziția 25. Pentru $r=2,4,\dots,32$ se adună 14.592 CCX. Acesta este costul implementării concrete. Nu este o limită inferioară generală. Schimbul nu ocupă un cuvânt de lucru suplimentar, dar presupune un bit de control în fiecare apel, a cărui producere și durată de viață trebuie rezolvate. Cu cele 24 de fire de lucru deja consumate și 865 ocupate, un bit nou ar ridica vârful local la 890 dacă este purtat separat. Extinderea propagării capetelor de la opt la 16 poziții, corecțiile S1, capetele și S3 sunt în afara prețului. Acest traseu nu justifică un nou build.

## Cele două date din S3

Lucrez cu $D=x A^2+G^2$, $B=G+\tau A$, unde $\tau$ anulează termenul de grad 17. Fie $m$ locul curent și $Q=mQ_1$ produsul locurilor rămase. Pentru fiecare dintre cele două date $T$ urmăresc identitatea exactă $A X+B Y=Q T$.

În cazul obișnuit $A=m C+r B$ și $B=m E+u C$. Aleg $h=T/C\bmod m$, $T_1=(T+h C)/m$. Soluția copilului satisface $C X_1+E Y_1=Q_1T_1$. Reconstrucția este
$$
X=m X_1+u Y_1+Q_1h,\qquad Y=m Y_1+r X.
$$

Dacă $B=0\bmod m$ și $E=B/m$ este unitate modulo $m$, folosesc în schimb
$$
A=m C+u E,\quad B=m E,\quad
u=A/E\bmod m,\quad h=T/E\bmod m,\quad T_1=(T+hE)/m.
$$
Atunci
$$
X=m X_1,\qquad Y=mY_1+u X_1+Q_1 h .
$$
Substituția dă direct $AX+BY=m^2(CX_1+EY_1)+m Q_1 h E=Q T$. La retur, $X_1=X/m$, apoi $h=(Y+uX_1)/Q_1\bmod m$ determină exact $Y_1$. Nu este nevoie să memorez $h$ ca intrare a testului de retur.

Pentru $N=N_e^2+x N_o^2$, scalarul $H$ anulează termenul de grad 17 al lui $N_e+HA$. Folosesc $T_0=N_e+HA$ și $T_1=N_o$ ca cele două date. Din soluții formez $K_e=X_0+\tau Y_0+HQ+xY_1$, $K_o=X_1+\tau Y_1+Y_0$ și $K=K_e^2+xK_o^2$. Verific prin împărțire
$$
A^2 K=Q^2 N\pmod D.
$$
Pentru returul din $K$ refac la fiecare loc reziduurile celor doi $Y$ prin sistemul cu determinant $G^2+xA^2=D$. Coeficienții superiori sunt $Y_{1,16}=K_{e,17}$ și $Y_{0,16}=K_{o,16}+\tau Y_{1,16}$. Interpolarea și recuperarea lui $H$ permit inversarea completă a celor două rânduri. [Testul independent](dual36.py) verifică atât identitatea de mai sus cât și egalitatea fiecărui coeficient restituit din $D,K$. Au trecut [103.208 intrări](../receipts/dual36.json). Cele două cazuri care cer orientarea nouă sunt la nivelurile 4 și 6 din R36b.

[Verificarea măștilor](witness36.py) reface amplitudinile și măștile originale prin distribuția publică. Impune identitatea amprentelor măștii și a celor 70 de momente cu cele din diagnosticul nativ. Pentru fiecare poziție nenulă aplică regula $K(x)/(Q(x)^2 x U(x))$ pe rădăcinile simple ale lui $D$, respectiv zero în afara lor. La sfârșit anulează translația și automorfismul. Rezultatul este [16.380 de amplitudini verificate](../receipts/witness36.json). Semnele originale sunt reproduse în toate cele patru cazuri. Modificarea unui singur bit activ din fiecare mască schimbă semnul de fiecare dată.

## Alte două degenerări S3

[bridge36.py](bridge36.py) verifică încă două identități pe date polinomiale construite. Pentru al doilea pivot nul scriu $A=r B+m^2F$, $U=B$, $J$ egal cu următorul loc. Pentru un zero dublu în $B$ scriu $B=m^2F$, $U=A$, iar $J$ este produsul următoarelor două locuri. Presupun că $F$ este unitate modulo $J$ și că gradele dominante cerute în test sunt complete. Pun $Q=mJR$, $s=U/F\bmod J$, $L=(U+sF)/J$, $h=T/U\bmod m$, $(T+Uh)/m=Lt+V$ cu $\deg V<\deg L$. Din rezolvarea mai mică $Lu+Fv=RV$ formez
$$
a=u+Rt,\quad b=Jv+sa,\quad j=m(ma+JRh).
$$
Rezultatul este $(X,Y)=(b,j+rb)$ în primul caz și $(j,b)$ în al doilea. La retur recuperez $h$ din $j/m$ modulo $m$, apoi $a,v$ și $t=\lfloor(La+Fv)/(LR)\rfloor$. [Cele 1.664 de controale](../receipts/bridge36.json) verifică identitatea și returul față de împărțirea modulară independentă. Sunt cazuri sintetice, nu frecvențe sub distribuția probei. Nu acoperă orice succesiune de singularități și nu exprimă o economie în porți.
