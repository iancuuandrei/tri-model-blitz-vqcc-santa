<!-- SPDX-License-Identifier: Apache-2.0 -->
# Diagonala la trecerea pivotului

**VERIFIED.** La portul de 71 de cuvinte, `paired_gates(s,w,reverse)` reduce diagonala de la **16.120 la 12.598 T** dus-întors, cu **880 Q** la vârf. Nucleul local ajunge la **133.366 T** (66.378 la dus și 66.988 la retur). Cele două apeluri folosesc același simulator. Peste proba de fază rămân 408 identificatori clasici de măsurare, fără niciun qubit auxiliar ocupat. `solve_gates(s,w,reverse)` închide toate semnele la fiecare apel. Această variantă a trecut pe 1.044 de tipare la 134.590 T și 880 Q.

## De unde vine reducerea

După ultima operație a pasului i din [slim](../chair/slim.py), conducătorul fizic curent este deja a. Abia pasul următor îl va muta. Cifrele extrase rămân în afara cozilor viitoare. Pot deci aplica imediat la coborâre linia i din blocul central, iar la retur aplic inversa înaintea pasului simetric de urcare. Pentru un cât aX³+bX²+cX+d obțin, în succesiune, H/a, (M+b·y₀)/a, (L+b·y₁+c·y₀)/a. Al doilea coeficient fizic are c+1, corectat printr-un CX. Schimburile readuc ordinea cerută de transpusă. Pe un sufix oprit toate cifrele respective sunt zero.

Bitul t indică poziția anterioară cu deplasare, p pe cea dinaintea ei. La coborâre ascund pt în x, începutul triplei curente, deoarece tx=0. Recuperez pt prin t(x+pt). La urcare citesc p cu un pas mai devreme și îl păstrez în locul lui x. Pentru k≥3 folosesc j′=j+z și z′=z+x, unde z semnalează oprirea. Atunci x=j′z′, iar tz′=tz. Schimbarea lui j intervine doar la oprire, unde coeficienții sub conducător și datele active sunt nule. La k<3 bitul x este zero și păstrez j. Ultimul j trece direct între cele două traversări.

După înmulțirile de retur Z=aY, fiecare semn al lui Y se plătește din Z/a. Calculez inversa normei cu 18 biți auxiliari. Descompun cele două produse din conjugata înmulțită cu inversa normei în 30 de termeni binari de rang unu. Un singur bit suplimentar ajunge pentru fiecare termen. Plătesc prin CZ contribuțiile la Y și prin Z pe cele ale inversei măsurate la dus. Măsor bitul și achit semnul prin CZ pe cele două forme liniare care l-au produs.

Pe fiecare sens sunt 372 T pentru măști, 2.604 T pentru produsele dintre cifre, 744 T pentru schimburi, 1.428 T pentru scalări și 1.122 T pentru inverse. Marcajele diagonalei mai cer 30 T la dus și 28 T la retur. Din cei **5.402 T** eliminați local față de `slim`, diagonala explică **3.522 T**. Separat, păstrarea ultimului j economisește 44 T. Măsurarea inversei lui c₀ la primele trei din cele patru vizite și plata la vizita imediat următoare elimină încă 51 × 36 = 1.836 T. Numai ultima vizită reface norma pentru ștergere. În cele 408 semne amânate peste fază intră câte 17 × 12 din diagonale și din inversele lui c₀.

## Verificare și limită

Varianta cuplată a trecut pe 146.499 de intrări și 2.372.809.323 de perechi semn HMR–intrare. Am folosit toate cele 42.762 de tipare cu coeficienții din familia 2, inclusiv 6.943 de tipare cu triple consecutive și toate cele 18 opriri. Amprentele coincid cu cele din `slim`. Cu adaptoarele de intrare și ieșire am verificat 102.400 de cazuri ponderate, 1.332 auxiliare (inclusiv 664 dirijate) și cei cinci martori din `further.json`. Amprentele coincid cu R25 `three_scan`. Acest traseu costă 151.414 T dus-întors cu probă de fază. Testul primitivului acoperă toate cele 4.096 de valori ale pivotului, cu zero admis numai pe cifre nule. Au trecut valorile, refacerea completă, faza, fiecare semn HMR și eliberarea auxiliarelor. Loturile de referință furnizează intrări și ținte de test. Programul porților este fix. Vârful RSS a fost de 127.807.488 octeți.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Aritmetica și simulatorul Apache-2.0 sunt identificate prin amprente în recipisă. Reproducere în acest director cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`.

**PROJECTED.** Salturile peste trei grade, pregătirea din momente și integrarea scanării dense rămân în afara acestui test. Fără scor global. build=false și net_saving=null.
