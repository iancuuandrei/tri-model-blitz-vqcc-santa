<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 cu un singur pivot la q și o coloană Hankel

**VERIFIED pe cuvinte.** O singură inversare la locul pătratic ajunge pentru toate cele 17 cifre. Rămâne un sistem central în corpul de bază. Pe 384 dintre cele 102.400 de intrări ponderate am întâlnit un minor principal nul. În 19 cazuri s-a anulat chiar primul. Cele 93 de cazuri dirijate cu salt cer blocuri de trei. **Nu am obținut un S3 pe porți la 105.000 T.**

## Unde cedează coborârea omogenă

Scriu $k=\sqrt{2048}$, $q=X^2+X+2048$, $C=A+(X+k)B$, $D^*=C^2+qB^2$. Cum $D^*$ se descompune complet, $C$ e unitate la $q$. Gradul lui $C$ este 18, cu același coeficient dominant $b$ ca $B$. Pentru suportul $\{1,\ldots,33,109,2357\}$ am verificat $B\bmod q=0$ și $C\bmod q=1009+452X$. Căutarea impune $\sum_r1/(\theta+r)=0$ la $\theta^2+\theta=2048$, adică $D'(\theta)=0$.

În produsul $Cu+Bv$ cu lungimi $(17,18)$, pentru acest suport, condiția $(C,B)M\equiv0\pmod q$ obligă primul rând al matricei polinomiale $M$ să fie divizibil prin $q$. Pentru a trimite lungimile $(16,17)$ în cele inițiale, gradele acelui rând sunt cel mult $(1,0)$. Rezultă un rând nul. Aceeași obstrucție apare la $(18,18)\to(17,17)$, cu grade $(1,1)$. Chiar pe 34 de coordonate, cu restricția $v_{17}=u_{16}$ și două coloane noi de lungime 16, ambele limite sunt 1. Obstrucția e independentă de forma centrală în această clasă polinomială.

## Reprezentarea testată

Pun $s=\mathrm{ord}_X\gcd(B,C)$, $c=C/X^s$, $b_0=B/X^s$, $d=18-s$, $Q=q^{17}$ și $\lambda(f)=[X^{33}](f\bmod Q)$. În parametrul conjugat din R14, $\widehat C=(1+t)^{18}C(\theta+t/(1+t))$. Relația $u=\widehat C u^2$ ridică inversa de la precizia 1 la 2, 3, 5, 9 și 17. Prin interpolare transpusă, cele două parități cer $1+2+5+11+23=42$ produse în extensie. Întorc rezultatul cu ponderea $-18$, obținând $\gamma=C^{-1}\bmod Q$.

Construiesc doar momentele $t_j=\lambda(X^j B\gamma)+[j=34]$. Pentru $i,j<d$, $T_{ij}=t_{i+j}$ este coeficientul lui $X^{-1}$ din $X^{i+j}(b_0/Q\bmod c)/c$. Descompunerea fracției $X^{i+j}b_0/(Qc)$ dă exact corecția din colț, deoarece ambii coeficienți dominanți sunt $b$. Forma este nesingulară deoarece înmulțirea cu $b_0/Q$ este inversabilă modulo $c$, iar forma $[X^{-1}]fg/c$ are antidiagonala constantă $1/b$ și zerouri deasupra. Ultima coloană scalată $Tr=e_{d-1}/b$ verifică $b_0r=Q\bmod c$.

La gradul normal $n$, pentru polinomul monic ortogonal $P$, calculez $\ell_i=\sum_j P_j^2 t_{2j+i}$. Primul $\ell_{h-1}=H\ne0$ certifică blocul următor de lungime $h$. Matricea pe $P,XP,\ldots,X^{h-1}P$ are antidiagonala $H$ și zerouri înaintea ei. Dacă $n+h=d$, rezultă $r=P/(bH)$. Altfel formez $P_{\rm nou}=aP+(H/H_{\rm vechi})P_{\rm vechi}$. Polinomul monic $a$ de grad $h$ se obține triunghiular din ortogonalitatea față de acel bloc. La început termenul vechi lipsește.

În final folosesc $\sigma_j=\lambda(X^j r\gamma)$. Matricea $(\sigma_{s+i+j})_{i,j<d-1}$ este colțul superior al inversei lui $\mathrm{Bez}(c,b_0)$ prin aceeași identitate de resturi. Aici $r/Q\bmod c=b_0^{-1}\bmod c$. Deoarece $\mathrm{Bez}(c,b_0)=\mathrm{diag}(\mathrm{Bez}(A/X^s,b_0),0)+b_0b_0^T$, complementul Schur dă exact inversa dorită pentru ambele intrări. Prefixele de $s$ zerouri se păstrează.

## Verificări și praguri

- **VERIFIED.** Pe 14 istorice, 664 dirijate și 102.400 ponderate, am obținut exact $K$ canonic, am recuperat $P^*$ numai din $(D^*,K)$ și am verificat anularea ambelor registre de date la nivel de cuvinte. Am verificat separat $C\gamma=1\bmod Q$, $Tr$ și congruența lui $r$. Lotul suplimentar are 4.445 de coloane, din 45 de suporturi valide și 82 de perechi artificiale. Acoperă cei opt martori R12 și toate lungimile inițiale 1…18.
- **VERIFIED exclusiv pentru scanarea R10.** Din noul $(D^*,K)$ ponderat, scanarea fizică separată a verificat toate cele 5.031.936.000 de contribuții binare și 4.612.608.000 de perechi semn HMR–intrare. Zero erori sau auxiliare murdare. Cei 45.045 T la 863 Q aparțin doar scanării.
- **PROJECTED.** Cu $M,E$ înmulțiri în corpul de bază și în extensie, iar $I$ inversări în corpul de bază, generarea lui $\sigma$ cere în modelul de produse $701M+42E+19I$, inclusiv maximum $596M+18I$ în centru. Pentru transport folosesc pe sens $2\cdot33M$ pentru Hankel și $4\cdot34M$ pentru $SJS^T$. La prețurile ipotetice $(42,99,102)$, două generări dau 88.044 T, patru dau 159.120 T, înaintea comenzilor, deplasărilor și curățării auxiliarelor. Prima variantă presupune păstrarea rezultatului peste scanare sau ștergere ieftină. A doua îl recalculează și inversează explicit calculul. Cu patru generări, pentru ținta de 105.000 T încap cel mult 22.008 T pe generare, față de 35.538 în model.
- **Limita spațiului.** Pe ultimele 2.048 de probe ponderate, accesul afin simultan la $(D^*,K)$ și la cele 33 de cuvinte $\sigma$ cere minimum 1.248 de fire, iar cu $r$ în locul lor cere 1.068. La 889 Q rămân de rezolvat regenerarea compactă, controlul blocurilor și toate semnele HMR ale S3. Fără scor global.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Reproducere cu prefixul CPU stabilit, prin `python -I -B ..\guard.py check.py`.

Sursele Apache-2.0 consultate sunt [R09](../../free_width_arch_09/chair/DUAL.md) pentru port și triunghi, [R10](../../free_width_arch_10/chair/no_projection.py) pentru produsul independent, [scanarea densă](../../free_width_arch_10/chair/dense_scan.py), [R11](../../free_width_arch_11/chair/fold.py) pentru aritmetică și date, [R12](../../free_width_arch_12/chair/EXCEPTIONS.md) pentru martori și [PLACE](../../free_width_arch_12/chair/PLACE.md) pentru tarife, [R14](../../free_width_arch_14/max_foldjet/check.py) pentru parametrul conjugat și testul de rang.
