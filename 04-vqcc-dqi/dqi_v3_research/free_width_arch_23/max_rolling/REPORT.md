<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două cifre dintr-o singură parcurgere

**Rezultat local la 888 Q.** Pentru $(F_4,G_4,h_4,h_5)\mapsto(F_5,G_5,h_5+Q_5/F_5\bmod q)$ am măsurat **10.110 T la dus și 10.194 T la retur**. Două proiecții separate pe exact același port costă 14.958 T pe sens. Diferența locală este 9.612 T dus și întors. Am inclus actualizarea perechii și refacerea împărțirilor. Numărul de CX crește de la 1.495.718 la 2.411.036.

## Proiecția

În grila $1,X,q,Xq,\ldots$ pun $W=Q/F$, $r_0=F$, $r_1=qG\bmod F$. Resturile lui Euclid satisfac $r_{j+1}=r_{j-1}+v_jr_j$. Coeficienții lui $qG$ în resturi încep cu $c_0=0,c_1=1$ și dau $r_jc_{j+1}+r_{j+1}c_j=F$. Împart prin $Fr_jr_{j+1}$ și însumez. La ultimul rest constant $r_s$, $c_s/r_s=Q$ prin limita de grad. Așadar

$$W=\sum_{j=0}^{s-1}1/(r_jr_{j+1}).$$

Pentru $F$ constant suma e vidă. Un rest interior b divizibil cu q are vecinii unitari $a,c=a+vb$. Combin cele două fracții în $v/(ac)$ înaintea reducerii modulo q. Câturile ocupă locurile eliberate în deîmpărțit. La prima împărțire $qG=tF+r_1$ înlocuiesc $t\bmod q$ cu $r_1\bmod q$ folosind $F\bmod q$. Rămân $2i+1$ cuvinte pentru pereche și câturi. Adun termenii în h și inversez împărțirile. Proiecția cerută se recuperează și separat prin $Q\bmod q=(F\bmod q)(W\bmod q)$.

Pentru $z=ab$, citesc $u+vX+q(s+tX)$ prin valoarea $u+v\theta$ și derivata $v+s+t\theta$, unde $q(\theta)=0$. Aplic $y_1\gets y_1+z' y_0^2$, apoi $y_0\gets y_0+1/z_0$, apoi repet prima operație. Diferența în derivată este exact $z'/z_0^2$.

## Deplasarea

Din [determinant](../BRIEF.md) rezultă $qW_{i+1}=W_i+h_i+1/(F_iF_{i+1})$. Prima cifră $y_0=h_i+W_i\bmod q$ determină pivotul. În a doua adaug doar cifra de ordin unu a ultimei fracții. Scriu $f=F_i\bmod q$, $g=G_i\bmod q$, $t=f^2y_0$, $d=1/t$. Cum $(F_iF_{i+1})'\equiv d_1 f^2+fg\pmod q$, corecția este coeficientul lui X din $y_0$, plus $fgy_0^2+d_1f^2y_0^2$. Calculez ultimul termen la scara $f^2$ drept $d_1t^2$, cu $d_1=t_1/N(t)$ din norma deja disponibilă. Proiecția dublă costă 8.094 T, pivotul cu deplasarea 1.350 T la dus și 1.434 T la retur, actualizarea perechii 666 T. Vârful este de 852 de biți de date și 36 auxiliari.

La o primă cifră nulă extind precizia în locurile cozii. Pe indicii pozitivi transformarea $y\mapsto y+zy^2$ este triunghiulară dacă păstrez $y_0$. Conjugarea translației lui $y_0$ prin ea adaugă $1/z$, deoarece $1/z+z(1/z)^2=0$. Salturile, opririle și cazurile de grad redus au verificare pe cuvinte.

## Limita unei recurențe care citește doar reziduurile

La i=18 fixez sufixul și variez 36 de coeficienți inițiali ai lui H. Pentru pași simpli $d_j^{-1}=[q^j]F_j^2H$ deoarece $\deg(F_j A_j)<2j$. Deci $\delta d_j=d_j^2[q^j]F_j^2\delta H$. Pe intrarea ponderată 99.582 (index de la zero), reziduurile $F,G\bmod q$ au rang diferențial 4. Cu următoarele două cifre $d$, rangul urcă la 8. Cu toate cele 17 ajunge la 36 peste GF(4096). Reziduurile următoare depind numai de cele curente și de d. Prin gradul de transcendență, o recurență algebrică generică ce citește numai aceste reziduuri ar cere **minimum 4 cuvinte suplimentare pentru doi pași, 32 pentru 17 pași**. Limita nu acoperă circuite booleene arbitrare pe un set finit.

## Verificare

[Programul](check.py) a refăcut toate cele 70 de momente din perechea completată, fără bandă, grad sau marcaje, pe 102.400 de cazuri ponderate, 664 dirijate, 14 istorice, 648 sintetice și 6 suplimentare. Amprentele momentelor și benzilor coincid cu [R13](../../free_width_arch_13/receipts/odd.json).

Porțile presupun cinci cifre simple, grade complete și resturi unitare la ambele proiecții. Portul comun cuprinde 102.648 de intrări, dintre care 102.198 ponderate, 437 dirijate și 13 istorice. Celelalte 202 de intrări ponderate au verificare pe cuvinte. S-au verificat 423.730.944 de perechi semn–intrare pentru deplasare și 686.099.232 pentru repetare. Zero erori de valoare, fază sau curățare. [Recipisa](receipt.json) separă măsurarea de formulele pentru alte grade. [Predarea](handoff.json) exclude selecția coerentă și scorul global.

Codul de verificare folosește [aritmetica și simulatorul R11](../../free_width_arch_11/chair/fold.py), [normele și HMR](../../free_width_arch_11/max_pair24/check.py), [produsul R12](../../free_width_arch_12/chair/digit.py), [grila R13](../../free_width_arch_13/chair/TAPE.md), [generatoarele R14](../../free_width_arch_14/max_foldjet/check.py) și [completarea R16](../../free_width_arch_16/chair/DERIVATION.md).
