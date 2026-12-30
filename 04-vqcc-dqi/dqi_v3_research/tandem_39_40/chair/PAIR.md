<!-- SPDX-License-Identifier: Apache-2.0 -->
# R40 · Un scalar și două cuvinte

**VERIFIED, rang biliniar binar separat.** Aplicația $(s,(x,y))\mapsto(sx,sy)$ are rang exact 18 pentru $\mathbb F_{16}$ și 12 pentru $\mathbb F_8$. Un termen admis are forma $a_i(s)b_i(x,y)c_i$, cu $a_i,b_i$ forme liniare binare și $c_i$ un vector binar. Factorii de pe a doua intrare pot amesteca arbitrar cele două cuvinte. Rezultatul nu acoperă înmulțiri ale unor sume care amestecă ambele intrări, circuite cu mai multe niveluri de produse, polarizare cu termeni auxiliari ori reutilizarea unui termen din altă etapă.

## Reducerea la 20 de cazuri

Scriem $d$ pentru grad și $M_s$ pentru acțiunea lui $s$ pe cele două cuvinte. Pentru $s\ne0$, matricea $M_s$ are rang $2d$. Presupunem o soluție cu $r=17$ când $d=4$ sau $r=11$ când $d=3$. Putem completa orice soluție mai scurtă cu produse având $a_i\ne0$ și $b_i=0$. Considerăm toți $a_i$ nenuli.

Notăm $w_s$ numărul de produse active și $H=2^{d-1}$. Avem $w_0=0$, $w_s\ge2d$ la $s\ne0$, $\sum_s w_s=Hr$. Funcția $w_s\bmod2$ este o formă liniară. Pentru fiecare paritate, începem de la minimul compatibil și distribuim excedentul în perechi. Multiplicitatea unei forme nenule $a$ este
$$
m_a=\frac{2}{H}\sum_{a(s)=1}w_s-r .
$$
Eliminăm cazurile fără multiplicități întregi nenegative.

Pentru $w_s=2d$, factorii activi dau o factorizare pătrată în baze. Rezultă $b_i M_s^{-1} c_i=1$ pentru fiecare termen activ. Pentru un $i$ fix acest număr este o formă liniară în coordonatele lui $1/s$. Trebuie să existe aceeași formă care dă 1 pentru toate secțiunile strânse unde $a_i(s)=1$. Pentru gradul trei niciunul dintre cele 7 profiluri nu trece. Pentru gradul patru sunt 365.670 de distribuții, 18.510 integrale și 960 care trec. Acțiunile $s\mapsto h s^{2^k}$, cu $h\ne0$, se compensează prin transformări liniare inversabile ale intrării și ieșirii. Rămân 20 de orbite.

## Două contracții și o proiecție

Pentru fiecare orbită [certificatul](../results/pencil_specs.json) alege o bază normalizată $(1,t,u,v)$. Grupăm măștile după valorile pe primii doi vectori. Grupul 00 conține cinci măști, cu multiplicități 2, 2, 1 pentru activările 10, 01, 11 pe $u,v$. Celelalte trei grupuri au câte patru măști. Fie $P,Q,C$ sumele celor patru matrice de rang unu pe fiecare grup 10, 01, 11. Avem
$$
P+C=I,\qquad Q+C=M_t,\qquad P+Q=I+M_t.
$$
Toate sumele au rang 8, deci fiecare termen de grup are rang 4. Din $\operatorname{rk}(I+C)=4$ rezultă că spațiul fix al lui $C$ are dimensiune 4 și este imaginea $S$ a lui $C$. Prin urmare $C^2=C$. Analog, $M_t^{-1}C$ este proiecție. Astfel $C M_t^{-1} C=C$ și $\ker C=(1+t^{-1})S$.

Spațiul $S$ conține doi vectori liniar independenți peste corpul mare. Altfel ar fi o dreaptă peste acel corp, invariantă la scalari, incompatibilă cu suma directă $S\oplus(1+t^{-1})S$. O schimbare din $\mathrm{GL}_2(16)$ comută cu toți scalarii și aduce acești doi vectori la $e_1,e_2$. Enumerăm cele 651 de subspații binare de dimensiune patru care îi conțin, adică planele binare în câtul de dimensiune șase. Pentru fiecare $t$ folosit, condiția de complementaritate și acțiunea grupului lasă șase reprezentanți. Verificarea alternativă reconstruiește direct mulțimea tuturor subspațiilor admisibile din fiecare listă de șase.

## Compatibilitatea activărilor

O matrice de grup $D$ are o factorizare de rang complet $LR$. Toate descompunerile în patru termeni se scriu $L B B^{-1} R$ pentru $B$ inversabil de ordin patru. Submulțimile de $k$ termeni dau $L E R$, unde $E$ este o proiecție de rang $k$. Pentru $u$ și $v$, cele două proiecții trebuie să comute deoarece provin din aceeași bază. Rangul produsului lor este numărul de termeni activați simultan.

Există 1, 120, 560, 120, 1 proiecții de rang 0, 1, 2, 3, 4. După alegerea celor trei proiecții pentru $u$, reziduul lui $M_u$ trebuie să aibă rang cel mult trei, deoarece doar trei termeni din grupul 00 sunt activi. Similar pentru $v$. Înainte de ultima alegere, rangul reziduului nu poate depăși $3+k$. După adăugarea întregii matrice rămase, limita este $3+4-k$. Aceste filtre sunt necesare prin subaditivitate.

Din 120 de cazuri, numai trei admit reziduuri suficient de mici pentru $u$. Sunt 12, 9 și 12 soluții, respectiv aceleași numere pentru $v$. Niciuna dintre cele $12^2+9^2+12^2=369$ perechi nu permite proiecții compatibile în toate cele trei grupuri. Aceasta exclude 17. Două multiplicări obișnuite dau limita superioară de 18 prin două extensii pătratice succesive cu câte trei produse. Pentru gradul trei se folosesc cele trei produse diagonale și trei produse ale sumelor câte două, per multiplicare.

## Control și consecință

[Prima implementare](pencil40.cpp) enumeră idempotenții prin toate matricele de ordin patru. [Verificarea independentă](replay40.py) enumeră toate paritățile, recalculează cele 960 de profiluri, desface orbitele și reface spațiile, apoi [al doilea nucleu](replay40.cpp) folosește toate perechile complementare imagine–nucleu, eliminarea binară în paralel pe coloane și intersecția spațiilor fixe. În prima afișare a rezultatului alternativ, o variabilă de buclă suprascria numai câmpul de sumar pentru gradul trei. Reluarea integrală verifică explicit cele 7 profiluri, 7 integrale și 0 rămase. [Rezultat](../results/independent40.json).

Din directorul rundei, cu CUDA dezactivată, variabilele OMP, MKL, NUMEXPR și OPENBLAS pentru număr de fire fixate la 1 și directoarele temporare în tmp, comanda este `python -I -B guard.py chair/replay40.py`. Folosește [datele de intrare](../tmp/pencils.dat), certificatul bazelor și [tabelul primei implementări](../results/pencil_out.txt).

**VERIFIED, implicație limitată.** Dacă o construcție peste gradul 12 tratează independent șapte perechi de grad trei, are nevoie de cel puțin $7\cdot12=84$ produse. Pentru cinci perechi de grad doi și trei de grad patru, limita este $5\cdot6+3\cdot18=84$. Pentru gradul doi, simpla medie a activărilor dă șase. Cele două calcule presupun păstrarea ieșirilor locale complete și factorizarea independentă. Nu constituie o limită pentru cuplaje între blocuri sau pentru proiecții parțiale. Nu acordăm economii de circuit acestui rezultat.
