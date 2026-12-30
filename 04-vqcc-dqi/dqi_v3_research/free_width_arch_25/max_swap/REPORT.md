<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 · Inversarea cu păstrarea scării

**VERIFIED pe cuvinte.** Pot suprascrie $b$ și recupera exact atât $b$, cât și completarea. Perechea activă ocupă 37 de cuvinte inclusiv în forma din care citesc liniar cele 33 de momente Hankel. Cu 35 de cuvinte pentru date sunt **864 biți persistenți**. Pentru produsul reversibil demonstrat am folosit încă 34 de cuvinte de destinație, în total **1.272 biți** înaintea auxiliarelor. Pragul de 105.000 T la 889 Q rămâne deschis.

## Cum dispare eticheta de grad

Păstrez $C=X^s c$, cu $C_{18}=B_{17}=\alpha\ne0$, și pun $b=B/X^s$. Aleg $G=b$, cu o excepție. Dacă $s>0$ și $b(0)=0$, iau $G=b+2c$, unde 2 denumește elementul din baza binară. Atunci $G(0)\ne0$. În toate cazurile $\gcd(C,G)=1$. La retur, coeficientul dominant $\alpha$ indică $s=17-\deg G$, iar $2\alpha$ indică $s=18-\deg G$ și corecția.

Aplic blocurile [R13](../../free_width_arch_13/chair/TAPE.md) și [R16](../../free_width_arch_16/chair/DERIVATION.md). Pe $(F,G)$ cu grade declarate $(n,n-1)$ iau $e=\mathrm{ord}_q G,\ h=2e+1,\ f=G/q^e,\ a=F/f\bmod q^{e+1},\ g=(F+af)/q^{e+1}$. Cele $2n+1$ cuvinte devin $e$ perechi nule, $e+1$ perechi pentru $a$ și $2(n-h)+1$ cuvinte pentru $(f,g)$. Rămâne scalarul $\lambda$. Unitatea la $q$ a primului rând și cel puțin unul dintre termenii dominanți se păstrează. Astfel $G=0$ înainte de capăt ar contrazice coprimalitatea.

Dacă produsul blocurilor are rândurile $(U,qV),(W,qZ)$, intrarea este $(\lambda U,\lambda W)$ și $UZ+VW=q^{n-1}$. Inversez ordinea blocurilor. În noua ordine înmulțesc fiecare $a$ alternativ cu $\lambda^2,\lambda^{-2}$ și pornesc sinteza cu $\lambda^{(-1)^n}$. Mutarea diagonalei $(\lambda,\lambda^{-1})$ prin produsul transpus din R16 dă $(\lambda U,V/\lambda)$. La $n=18$ obțin $R=q^{17}/G\bmod C$ și aceeași operație readuce $G$. Mai mult, $R\bmod c=r$. Am verificat și varianta de grad $d=18-s$, cu $s$ explicit, care aplică încă $s$ înmulțiri cu $q\bmod c$. Din $y=qv+ct$ refac $t=y/c\bmod q$ și apoi $v$.

## Transport și scanare

Pot înlocui sinteza cu suprascrierea benzii prin $\lambda$ și $Y=R/C\bmod q^{18}$. Fiecare bloc transformă seria $H$ de precizie $m$ în $q^e/(a+q^{e+1}H)$ la precizia $m+h$. La retur, ordinul la $q$ dă $e$, iar inversarea după scoaterea lui $q^e$ separă exact $a$ și $H$. Folosesc $q=t$, $X=\theta+t+t^2+t^4+\cdots$ și puterile 3, 5, 17 din [R17](../../free_width_arch_17/RESULTS.md).

Pentru [produsul R24](../../free_width_arch_24/max_twisted/REPORT.md) citesc coeficientul lui $Xq^{16}$ din $X^jY$. Diferența $R-r=cw$ are $\deg w<s$, deci după prefixul nul al datelor contribuția ei nu ajunge la gradul 33. Rotez fiecare ieșire la dreapta cu $s$ după refacerea lui $D^*$. Prefixele libere dispar sub [forma R10](../../free_width_arch_10/chair/NO_PROJECTION.md). La retur rotesc invers înainte de a suprascrie locatorul.

**VERIFIED.** Cele 102.400 de probe ponderate, 14 istorice și 664 dirijate au dat aceleași amprente pentru $r$ și $K$ proiectat ca R24. Am verificat prin divizibilitate reprezentantul efectiv pe întregul suport, ștergerea ambelor registre, revenirea exactă la $(D^*,P^*)$ și relația cu cele 70 de momente. Marcajul a intervenit de 11 ori în lotul ponderat. Cele 67 de cazuri suplimentare valide includ cei opt martori R12 și cazul $q\mid B$ din R24. Cele 180 de benzi artificiale acoperă toate pozițiile blocurilor impare admise.

**Obstacol la scanare.** Pentru $C=X^{16}(X^2+7X+1)$, $K=1$, $s=16$ și $\lambda=5$, atât $b=X+2151$ cât și $b=X+2727$ sunt valide, cu suporturi disjuncte. La punctul 1, pe 1.152 de suporturi valide de grad 35 care conțin punctul, rangul afin al lui $(C,R,K)$ a fost 864 cu scară variabilă. Prin urmare niciun test de anulare a unor funcții afine ale acestor fire nu poate separa punctul. Pe ultimele 2.048 de probe ponderate, accesul afin simultan la această stare și $D^*(1),D^*(2),D^*(3)$ cere 900 de fire, iar cu $B$ întreg cere 1.068. Rămân deschise selectoarele neliniare.

**PROJECTED.** La tarifele R24, o schimbare $G\leftrightarrow R$ cere $431M+17E+19I$, adică **21.723 T** în model. Patru schimbări și produsele pe date cer 103.860 T înainte de accesul la momente. Cu două dezvoltări R24 în spațiu suplimentar se ajunge la 116.916 T, cu patru la 129.972 T. Varianta explicită cu seria pe aceleași fire cere 409.134 T în model dus și întors. Lipsesc comenzile coerente, permutările, auxiliarele, semnele HMR, cadrele și scanarea. Fără scor global.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Reproducere sub prefixul CPU prescris prin `python -I -B ..\guard.py check.py`. [Aritmetica R11](../../free_width_arch_11/chair/fold.py) și [cadrul R09](../../free_width_arch_09/chair/DUAL.md) sunt Apache-2.0.
