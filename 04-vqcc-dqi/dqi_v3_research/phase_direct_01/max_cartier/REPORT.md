<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contracția Cartier din D și N

**Verdict.** La opt secțiuni, contracția folosește un singur prefix reciproc pentru toate ramurile. Formula dă **50.148 T PROJECTED**, dar programarea care păstrează operanzii pentru HMR cere **9.578 Q**. La acest cost, pragul de 300 B permite cel mult **1.019 Q**. Niciuna dintre schemele testate nu justifică un build.

**CERTIFIED** rămâne exclusiv #76, cu 306,231705418 B, 325.266,923695 T/shot și 889 Q. Blocul studiat consumă 132.891,804150 T. Toate proiecțiile păstrează celelalte 192.375,119544 T și factorul de eroare al reperului.

## VERIFIED · Domeniul și verificarea

Scriu $q=4096$, $w_x=xU(x)e_x$, $A=\prod_x(X+x)$ și $R=\sum_x w_x A/(X+x)$. Pe fiecare intrare acceptată am verificat **toți coeficienții** identităților $D=FA$, $N=FR$ cu același $F$. Martorii independenți reproduc toate cele 70 de momente. `run_76_batch` a primit numai momentele originale. Am regenerat erorile ponderate după convenția de eșantionare locală și am recuperat separat cele istorice și dirijate prin Berlekamp–Massey.

| Lot | Acceptate / total | $D(0)=0$ între acceptate | Erori de contracție la 8 secțiuni |
|---|---:|---:|---:|
| Ponderat | 102.400 / 102.400 | 51.635 | 0 |
| Istoric | 14 / 14 | 6 | 0 |
| Dirijat | 590 / 664 | 317 | 0 |

În toate cele 103.078 de rânduri $D_{35}\ne0$. Pe lotul ponderat $N$ are grad 33 în 24 de cazuri și 34 în rest. Fiecare completare normalizată observată a fost testată la toate cele 4.096 de puncte. Niciuna nu are o rădăcină nenulă în corp. Dintre cele 74 de respingeri ale sursei, 72 au rest nenul la împărțirea $(X^q+X)N/D$. Celelalte două sunt intrări nule marcate la primul pivot, cu fracția corectă. Niciuna dintre cele 74 nu intră în totalul acceptat. La grad mai mic al lui $D$, dezvoltarea s-ar raporta la gradul efectiv. Formula fixă de mai jos presupune $D_{35}\ne0$.

În general, câtul $G$ este polinomial exact când $D/\gcd(D,N)$ divide $X^q+X$. Reducerea precedă orice evaluare. De exemplu, la $D=(X+1)^{35}$ și $N=(X+1)^{34}$ reziduul este 1 deși $D'(1)=0$. Pentru perechile validate,

$$
 N/D=\sum_{j\ge0}s_j X^{-1-j},\qquad s_j=\sum_x w_x x^j,\qquad
 G=\sum_{j=0}^{4095}s_j X^{4095-j}+s_0 .
$$

Corecția $s_0$ anulează termenul constant deoarece $s_{4095}=s_0$ pentru poli nenuli. Un pol la zero ar lăsa reziduul său în $G(0)$. Pentru o mască arbitrară $\operatorname{Tr}(\mu_x e_x)$ interpolăm public $C(x)=\mu_x/(xU(x))$ pe elementele nenule ale corpului. Bitul fazei este $\operatorname{Tr}\sum c_j s_j$. Putem muta liber o contribuție între $c_0$ și $c_{4095}$.

## VERIFIED · Secțiunile comune și rangul

În coordonata locală $t=1/X$ scriu $d=t^{35}D(1/t)$ și $n=t^{34}N(1/t)$. Atunci $n/d=\sum s_jt^j$. La pasul cu numitor $d^{[k]}$ ($[k]$ ridică numai coeficienții la puterea $k$), înmulțesc numărătorul cu $d^{[k]}$ și separ indicii pari și impari. Numitorul următor este $d^{[2k]}$. După $\log_2 k$ runde, toate cele $k$ secțiuni sunt feliile $i\bmod k$ din același $L_k=nd^{k-1}$. Pentru $m=q/k$ și $h=1/d\bmod t^m$ rezultă

$$
 \sum c_js_j=L_k^\top M_k h^{[k]},\qquad
 (M_k)_{ij}=c_{i+kj},\quad c_{\ge q}=0 .
$$

Testul pe toate cele 103.004 perechi acceptate folosește o mască cu 4.095 de funcționale nenule, 4.096 de coeficienți nenuli și rang 280, evaluată prin sume parțiale. O altă mască cu 4.095 de funcționale aleatoare nenule a trecut prin matricea generală la $k=4,8,16,32$ pe 732 de rânduri, cu verificarea celor 2.998.272 de coeficienți ai câtului. Toate cele 13 tăieturi au trecut pe 44 dintre aceste rânduri. Șase runde explicite de secționare au coincis în 79.380 de comparații de cuvinte.

| $k$ | Rangul matricei $(c_{i+kj})_{i<k}$ | Rangul lui $M_k$ | Minim demonstrat după orice corecție liniară |
|---:|---:|---:|---:|
| 4 | 4 | 140 | 140 |
| 8 | 8 | 280 | 280 |
| 16 | 16 | 256 | 237 |
| 32 | 32 | 128 | 122 |
| 64 | 64 | 64 | 62 |

Ultima coloană privește martorul aleator fixat. Orice corecție cu cele 70 de momente adaugă $\Delta C=P/U\bmod(X^{4095}+1)$, $\deg P\le69$. La $k\le8$ filtrez coloanele cu $U^{[k]}$ și păstrez $70\le j<m-35$. Corecția dispare deoarece $\deg(PU^{k-1})\le68k+1$ și nu există înfășurare. La $k\ge16$ filtrez rândurile cu $U$ și păstrez un dreptunghi cu $i\ge70$, $i+kj\le4094$. Ambele filtre elimină și libertatea $c_0,c_{4095}$. Rangul submatricei filtrate este o limită inferioară, fiind obținută prin transformări liniare.

Pentru măști uniforme independente, coeficienții filtrați sunt coordonate aleatoare uniforme fiindcă $U$ este o unitate pe grup. Pentru o combinație nenulă de pe latura scurtă, indicele maxim nenul se deplasează strict pe latura lungă. Astfel, într-un bloc $a\times b$, $a\le b$, probabilitatea de pierdere a rangului este cel mult $(q^a-1)q^{-b}/(q-1)$ prin reuniune peste drepte. Această ipoteză probabilistică nu este necesară pentru martorul determinist.

## PROJECTED · Contracția în fază și costul

Relația $h=dh^2$ produce $h_{2i+b}=\sum_j d_{2j+b}h_{i-j}^2$. Pentru $i=r,\dots,2r-1$ pun $a=\min(18,2r)$. Produsul scalar cu orice vector $v$ de lungime $r$ devine produsul scalar dintre coeficienții
$(\sum_{j<a}d_{2j+b}Z^{a-1-j})(\sum_{\ell<r}v_\ell Z^\ell)$ și $h_{r-a+1+u}^2$ la indicele $u$, cu zero la indicii negativi. Evaluarea și interpolarea transpusă cer $r+a-1$ produse pe paritate. Rezultă $1+2(2+5+11+23+33+49+81+145)=699$ produse pentru $h_{1..511}$ și 5 pentru $h_0=d_0^{4094}$.

Pentru $k=8$, păstrez $L_2,L_4$ cu 70 și 140 de produse. Înlocuiesc producerea lui $L_8$ cu 280 de urme triple, proiectând $M_8 h^{[8]}$ prin transpusa interpolării. Alternativ pot elimina jumătatea superioară a lui $h$ prin 290 de urme triple. În a treia variantă refolosesc $a=d^3$ în $L_4=na$ și în $L_{16}=L_4a^4$. Toate trei au trecut testul transpus la nivel de cuvinte pe 64 de rânduri.

| Varianta cu operanzii păstrați | Termeni la 42 T | T bloc | Q total | B circuit întreg |
|---|---:|---:|---:|---:|
| Fără registrul $L_8$ | 1.194 | 50.148 | 9.578 | 26.503,89 |
| Fără $h_{256..511}$ | 1.194 | 50.148 | 9.866 | 28.121,73 |
| Reutilizare $d^3$, fără $L_{16}$ | 1.220 | 51.240 | 6.938 | 13.969,46 |

În prima linie $Q=865+12(210+511+5)+1$, ultimul bit fiind pentru forma mascată. O urmă triplă folosește tensorul de 42 de termeni cu CCZ. Șterg în ordine inversă prin HMR. Fiecare bit măsurat cere corectarea formei pătratice corespunzătoare prin CZ sau Z pe operanzii încă disponibili. Am verificat tensorul pe cele 144 de perechi de bază și pe cei 1.728 de coeficienți de semn, plus matricile de interpolare. Costurile sunt estimări algebrice. Nicio variantă nu a ajuns la simulare fizică sau calificare.

## VERIFIED · Limita pentru treceri complete

Pe 12.800 de rânduri ponderate, rangurile afine binare pentru $(D,N,L_k,h)$ sunt **10.356 / 10.356** la $k=8$ și **10.644 / 10.644** la $k=16$. Pe perechi formale independente, urma unei cuplări de rang $r$ are rang binar $12r$ prin nedegenerarea urmei.

Consider treceri disjuncte care păstrează 13 spectatori, permit citirea afină a lui $(D,N)$ la frontieră, transmit cel mult $W=Q-865$ biți de rang biliniar pe trecere și refac integral una dintre laturi. De exemplu, o trecere care folosește un singur lot de $W$ proiecții binare ale primei laturi în produse cu a doua are rang cel mult $W$, prin factorizarea prin acel lot. Cele $s$ cuvinte ale ei pot fi citite succesiv. Într-o ramură clasică fixă, o poartă taxată introduce cel mult o funcție nouă în spațiul afin, inclusiv la CSWAP, iar HMR nu introduce niciuna. Chiar cu $W$ biți reutilizabili, fiecare trecere cere cel puțin $12s-W$ porți. Rezultă

$$
 T\ge\lceil 12r/W\rceil\max(0,12s-W).
$$

**PROJECTED.** Pentru martorul de rang, minimizarea costului total în miliarde $1{,}191260465\,Q^2(192375{,}119544+T)/10^9$ la toate lățimile relevante dă **324,450 B** la $k=8$ și **303,160 B** la $k=16$ ca limite inferioare în această familie. La 889 Q, minimele respective doar pentru bloc sunt 467.040 și 362.712 T. Rămân deschise evaluarea intercalată a proiecțiilor ambelor laturi și folosirea unor relații neliniare între ele. Rezultatul nu stabilește o limită generală pentru decodor sau o medie oficială.

## Reproducere și atribuire

`python -I -B ..\guard.py check.py` din acest director cu prefixul CPU din `../BRIEF.md` scrie `receipt.json` și `handoff.json`. Surse locale Apache-2.0 pentru #76, Syed Asad Ali și colaboratorii din `source76/NOTICE`, tensorul `source76/tower_terms.json` și reconstrucția în orientarea originală din `free_width_arch_30/neon_bridge/check.py`. Eșantionarea urmează `council/chair/projective.py` și `free_width_arch_10/chair/dense_scan.py`. Referințele de cost sunt arhiva #76 și `s3_chien_s2_council_01/RESULTS.json`.
