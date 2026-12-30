<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două proiecții în locul jumătății superioare a celor două produse cu F

**La i=8 am economisit local 3.627 T (8,30%) la același vârf de 879 Q.** Am comparat propriile implementări ale pasului simplu R27 cu ferestre de 14 și 7 cifre. Portul comun \((F,G,Y)\leftrightarrow(dF+qG,F,(Y+dW^2)/q)\) ocupă 852 Q. Am inclus pivotul, transferul, proba externă de fază și restaurarea. Nu am furnizat valori d sau W.

Pe porți au intrat toate cele 103.651 de cazuri cu pas simplu activ aici, inclusiv 102.400 ponderate, 14 istorice și 618 dirijate. Celelalte 86 au verificare pe cuvinte. Ambele circuite au trecut fără erori de valoare, fază sau curățare. Fereastra redusă are 5.271 HMR și 546.344.421 perechi semn–intrare verificate, cu 216 semne de plătit după probă și zero la final. Numărul de CX crește de la 2.946.397 la 3.180.044.

**43.683 T → 40.056 T dus-întors.** Cifrele din tabel sunt în T. Proba externă nu consumă T.

| Operație | 14 dus | 14 retur | 7 dus | 7 retur |
|---|---:|---:|---:|---:|
| Produs cu F | 4.872 | 8.610 | 2.121 | 3.990 |
| Împărțire cu F | 7.950 | 7.950 | 3.330 | 3.330 |
| Corecție qG | 1.932 | 1.932 | 1.008 | 1.008 |
| Corecție F′ la indici pozitivi | 2.016 | 2.016 | 1.176 | 1.176 |
| Corecție F′ din cifra zero | 1.029 | 1.029 | 1.029 | 1.029 |
| Pivot principal | 453 | 720 | 453 | 720 |
| Transfer F,G | 420 | 708 | 420 | 708 |
| Transportul prin d | 1.023 | 1.023 | 546 | 546 |
| P și pivot provizoriu | 0 | 0 | 4.953 | 4.953 |
| R | 0 | 0 | 3.780 | 3.780 |
| **Total T** | **19.695** | **23.988** | **18.816** | **21.240** |

Cele două diagonale din această implementare costă împreună cel puțin **168.096 T** pentru pașii simpli 1…32, chiar dacă ignor costul proiecțiilor și reduc fiecare fereastră până la \(b=\lceil L/4\rceil\). Suma este \(160(99+366)+128(366+366)\), cu 47.716 T peste bugetul orientativ de 120.380 T. Limita se referă la primitivele alese. Varianta integral aditivă rămâne verificată pe cuvinte, fără circuit la 880 Q.


## Cum se reduce fereastra

În orientarea cu momente inversate, \(q=X^2+X+2048\). Fie \(n=L-e,\ r=e+1,\ k=\lceil n/2\rceil,\ A=q^rG,\ z=q^rY'=y+dW^2\) și \(b=\max(r,\lceil k/2\rceil)\). Păstrez \(W_{\rm jos} = W\bmod q^b\). Notez cu \([\,]_{b:k}\) cifrele b…k−1, mutate la origine. Din \(W=Fy+AW^2\) și \(2b\ge k\) rezultă

\[
P=[Fy]_{b:k},\quad R=[AW_{\rm jos}^2]_{b:k},\qquad
z\equiv y+dW_{\rm jos}^2+q^{2b}dP^2+q^{2b}dR^2 \pmod{q^n}.
\]

Aplic termenul P înaintea ferestrei joase, iar R când am \(W_{\rm jos}\). La i=8, P citește doar cifrele 3…13 ale lui y, iar R doar 1…6 ale lui W. Cifra zero poate ține pivotul provizoriu \((F^2y)^{-1}\bmod q\), calculat și anulat complet. Cele două interpolări au câte 30 de noduri. La fiecare calculez un produs scalar, îl ridic liniar la pătrat și înmulțesc separat cu cele două cuvinte ale lui d. Rezultă 126 T pe nod. Pentru salturi lungi, termenul \(dW_{\rm jos}^2\) poate trece de poziția \(2b\).

## Eliminarea completă la nivel de cuvinte

Scriu \(J_C(T)=\sum_{s\ge0}C^{2^s-1}T^{2^s}\bmod q^k\). Prin anulare, \(J_C(T)+CJ_C(T)^2=T\). La dus \(W=J_A(Fy)\). La retur, din \(Fz=W+F'W^2\), aleg ramura prin \(w_0=1/F'\bmod q^r,\ T=Fz+w_0+F'w_0^2,\ W=w_0+J_{F'}(T)\). Refac \(y=z+dW^2\). La dus \(q^r\mid A\), iar la retur \(q^r\mid T\). Rămân cel mult cinci termeni. Calculul folosește produse scurte imbricate, fără împărțire cu F pe fereastra lungă. Implementarea numerică reutilizează prefixele, fără a evalua spațiul lor pe porți.

Cu d fixat, partea liniară pe variațiile din \(q^r\) este \(I+N\). Deoarece d și F sunt unități, N duce ordinul j la \(\min(2j,n)\). Rangul binar este \(24(k-r)\). La n=35 și r=1, ordinele 1, 2, 4, 8, 16, 32, 35 dau indice de nilpotență 6 și ordinul lui \(I+N\) egal cu 8. O schimbare fixă de bază nu îl poate reduce la adunări involutive care comută. Într-o parcurgere descrescătoare care scrie \([l,t)\) numai din pozițiile sub l trebuie \(2l\ge t\), altfel chiar l influențează o destinație din interval. Cele șase intervale folosite ating limita acestui model. Am verificat 11.044 de ordine în 306 configurații.


## Verificare și proveniență

[Programul](check.py) compară cele două formule la dus și la retur pe toate cele 103.737 de intrări, cu opririle și salturile impare reconstruite din perechea finală. Amprentele momentelor originale și refăcute, \(F,G\) și \(D^*,P^*\) coincid cu [R27](../receipts/product.json). [Recipisa](receipt.json) include operațiile, semnele și amprentele. [Predarea](handoff.json) separă rezultatul local de selecția coerentă, restul pașilor, involuția finală și faza completă, care nu sunt asamblate.

Clean-room Apache-2.0. Date și convenții din [R25](../../free_width_arch_25/chair/DERIVATION.md) și [R27](../chair/product.py). Simulatorul și transformările liniare R01, proba de fază R03, normele R11, tensorul R12 și produsul de mijloc sunt cele expuse de [R23](../../free_width_arch_23/neon_local/check.py). Recurența este din [R13](../../free_width_arch_13/chair/TAPE.md), transferul din [R16](../../free_width_arch_16/chair/right.py) și tensorul pentru transport din [R27](../chair/first.py). `build=false`, `net_saving=null`.

