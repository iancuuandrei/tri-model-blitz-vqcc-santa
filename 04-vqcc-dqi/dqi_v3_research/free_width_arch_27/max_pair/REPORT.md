<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două blocuri la același loc pătratic

**Prima pereche din cele 70 de momente costă 5.755 T la dus și 6.430 T la retur, cu vârf de 876 Q.** Față de aplicarea pe cifre a aceluiași cubic, costul local scade de la 15.715 la 12.185 T. Gruparea adaugă 126.984 CX. Economia de 3.530 T privește exclusiv acest port.

## O singură formare a sursei

Pun $T=U/F$. Din $FV+qGU=1$ rezultă $Y=T+qFGT^2$. Fie produsul matricilor [R13](../../free_width_arch_13/chair/TAPE.md) în ordinea citirii $M=\left(\begin{smallmatrix}A&qB\\C&qD\end{smallmatrix}\right)$, cu determinant $q^r$. În caracteristica doi termenii încrucișați se reduc la determinant.

$q^{2r-1}Y_2=q^{r-1}Y+ABU^2+CDV^2.$

Cu $F_2=AF+qCG$, $G_2=BF+qDG$, eliminarea lui $V$ dă

$$q^r U_2=F_2T+C/F,\qquad q^{r-1}V_2=G_2T+D/F.$$

Pentru ordinele $e,z$ și pivoții $a,b$ avem $r=2(e+z+1)$, $C=q^e b$, $D=q^{e+z}$. Rezultă

$$q^{2r-1}Y_2=q^{r-1}T+F_2G_2T^2+q^{2e+z}b/F^2.$$

Formez $T$ crescător. Pentru al doilea pivot citesc începutul lui $q^{2e+1}Y_1=T+q^{-e}FF_1T^2$. Scriu ieșirea descrescător peste $T_j$, $j\ge r$. Ultima sursă posibilă este $\lfloor(j+r-1)/2\rfloor<j$. La retur, după înlăturarea [completării](../../free_width_arch_16/chair/right.py), un grad impar cere întâi un bloc singur. Desfac coloana prin ordinele la $q$ și recuperez $T\bmod q^r=C/(FF_2)$. Nu salvez pivoți sau marcaje între sensuri. Păstrarea lui $T$ între blocuri ar cere translația $q^rT_2=T+C/(FF_2)$, cu o împărțire de serie încă neevaluată pe porți.

## Circuitul primei perechi

Aici $T=H$ și $q^3Y_2=qH+b+K H^2$, unde $K=aq+a^2b$. Termenul $b$ cade sub prag. Pentru $2\le j\le17$, cifra $H_j$ modifică pozițiile $2j-1$ până la $2j+1$, tăiate la 34. Scriu $K=K_0(X^2)+XK_1(X^2)$. Procesez indicii 10–17, 6–9, 4–5, 3 și 2. Pentru surse $[l,s)$ disjuncte de ținte trebuie $s\le2l-1$. Din 2, patru intervale ajung cel mult la 17 exclusiv, deci cinci sunt necesare în această familie.

Fiecare rând cere $2m+1$ evaluări pentru $m$ cifre. Cele 74 de produse costă 3.108 T pe sens. Coeficientul lui $X^2$ ocupă temporar locul lui $a_0$. Formarea și refacerea controalelor adaugă 210 T pe sens.

Cu $u=(ab)^{-1}\bmod q$ (zero la zero) și $v=a_1(H_1)_1$, adaug în $(H_2,H_3)$ cifrele lui $aH_1^2$, apoi $\bar b\,u_1^2$ și $b v^2$ în pozițiile respective. Refacerea lui $H_1$ și corecțiile costă 1.744 T pe sens. Pivoții, revenirea și transferul coloanei adaugă împreună 2.061 T tur-retur.

## Verificare și limite

Pe 103.737 de intrări, inclusiv 102.400 ponderate, 14 istorice și 664 dirijate, am verificat 1.579.236 de perechi, dintre care 146 cu salt. Amprentele momentelor și coloanei terminale, precum și histogramele, coincid cu [R27](../chair/product.py). Pe porți, 103.653 de intrări încep cu doi pași simpli sau cu oprire. Pentru celelalte 84 am testat extensia algebrică și returul. Salturile lor sunt rezolvate doar pe cuvinte. Din 1.518 măsurări HMR, 84 rămân de plătit la proba de fază. Toate cele 157.472.766 de perechi semn–intrare au trecut. Toți biții au fost restaurați.

[Prima cifră R27](../chair/first.py) și [tăietura 1](../chair/spine.py) însumează 8.928 T cu următorul pivot și cifrele joase deja primite. Cele 34 de tăieturi costă 110.764 T, respectiv 116.520 T incluzând prima cifră. Aceste sume omit legăturile inferioare. Pentru interior rămân de sintetizat produsele cu $FG,F_2G_2$, corecția cu $1/F^2$, pivoții și rutarea coerentă. Involuția terminală și scanarea lipsesc. Nu extrapolez un scor.

[Cod](check.py) · [Măsurători](receipt.json) · [Predare](handoff.json). Apache-2.0. Alte primitive locale folosite sunt [orientarea R25](../../free_width_arch_25/chair/DERIVATION.md), [aritmetica și simulatorul importate în R23](../../free_width_arch_23/neon_local/check.py), [normele R11](../../free_width_arch_11/max_pair24/check.py) și [evaluarea R03](../../free_width_arch_03/astra_gauge/check.py).
