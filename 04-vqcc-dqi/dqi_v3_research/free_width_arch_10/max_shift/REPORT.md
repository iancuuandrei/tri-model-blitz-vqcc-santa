<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Salt dublu în 17 pași fără permutările cozilor

**VERIFIED.** Cele două circuite folosesc aceiași 852 de pini de date ca `carry17`. Am eliminat ambele rotații condiționate și schimbul celor două cozi. Am păstrat operațiile pe capete de câte un cuvânt și permutarea celor două cifre din blocul diagonal.

| Nucleu local | T pe sens | T dus-întors | Q maxim | Reducere locală dus-întors |
|---|---:|---:|---:|---:|
| Martorul carry17 | 66.191 | 132.382 | 878 | — |
| solve_fixed, fără adunări condiționate pe coadă | 65.674 | 131.348 | 889 | 1.034 |
| solve_gates, o adunare condiționată pe poziție | 60.868 | 121.736 | 889 | 10.646 |

Recomand `solve_gates(s,w,reverse)` pentru cost. În acest circuit rămân 135 de adunări condiționate pe cuvinte la gradele 3…17 pe fiecare traversare și una pe capul de grad 2. `solve_fixed(s,w,reverse)` elimină termenul proporțional cu lungimea. Citirea celei de-a treia cifre și corecțiile între blocuri costă mai mult decât aceste adunări.

## Cele două convenții

Coeficienții lui B și C sunt b₀,b₁,… și c₀,c₁,… în ordine descrescătoare, pe k+1 și k poziții. La începutul unui bloc activ, j=[c₀=0] și P=(1+j)C+jXC. Cu x=c₀+jc₁, φᵢ=(1+j)cᵢ+jcᵢ₊₁, calculez α=b₀/x, β=(b₁+αφ₁)/x și T=B+(αX+β)P. Coloana datelor este P. Identitatea H(C+T,T)=H(C,T) pentru matricea Bézout permite să adun mereu T în C.

În varianta ieftină obțin U=C+T și V=T+jU. Numai ultima adunare este controlată. La salt, T=γC+R unde R=B mod C. Perechea următoare este ((γ+1)C+R,C), cu primul coeficient al lui U zero. Încă un pas elimină γ+1 și dă (C+R,R). Cifrele α,β din blocul diagonal rămân aceleași.

În varianta fără adunarea condiționată pe coadă, la salt extrag v=b₂+βc₂+αc₃=γx. Prin adunarea lui v în c₁, apoi a noului c₁ în v și scalarea controlată a lui c₁ cu 1/x obțin γ+1 și x. Coada folosește direct multiplicatorul αX²+βX+γ+1. La frontieră am U=(0,γ+1,coeficienții lui R) și V=C+R. La pasul următor anulez multiplicatorul cozii cu indicatorul anterior. Registrul nou conține R, iar V+R=C. Ultimele două grade cer doar operații pe capete.

A doua coloană fizică este acum C+R. Dacă R≠0, atunci R este coloana neînmulțită cu X din baza canonică a blocului următor. Ea se află la distanța 1 sau 2, chiar dacă blocul următor este tot dublu. Scriu matricea coloanelor fizice ca M′=ML. L adaugă cifra celui de-al doilea pas la cifra coloanei R. Aplic adunările de la ultimul bloc spre primul înainte de diagonală, apoi transpusa în ordine inversă. La retur inversez ambele hărți. Pentru B=X³+1, C=X și J=X, omiterea legăturilor dă (1,1,1) în loc de (0,0,1) în ordine crescătoare.

## Interpolarea și controlul

Pentru m poziții joase interpolez în m puncte distincte r. Interpolantul este restul produsului modulo ∏ᵣ(X+r). Obțin trunchierea prin XOR cu resturile termenilor de grade m și m+1 față de același modul. La date, coeficientul superior este produsul dintre j și capul anterior împărțirii. Pentru produsul ieftin al numitorului coeficienții de grade m+1 și m sunt jb₀ și b₁+(1+j)(b₁+αφ₁). În varianta cu γ calculat dinainte sunt jαφ₁ și αφ₂+jβφ₁. Diferențele dintre capete înainte și după fiecare produs furnizează aceste valori. La transpunere plătesc și semnul produsului dintre ultimul coeficient al sursei și forma liniară a corecției. La m=2, punctele 0 și 1 confundă X² cu X dacă se omite corecția.

Zᵢ este testul de zero al capului lui C înaintea pasului i. Oprirea este ZᵢZᵢ₊₁, iar la ultimul pas doar Z₁₆. Pe coborâre o detectez prin testarea simultană a primelor două cuvinte. Pe sufixul oprit, capul monomului trece între registre și datele rămân nule. Păstrez primii zece biți Z. Pentru restul refac indicatorii din cifrele câturilor și achit măsurările la urcare. Niciun grad sau indicator de salt nu intră pe port.

## Verificare și limită

Fiecare circuit trece pe 102.468 de intrări admise, dintre care 14 istorice, 54 dirijate și toate cele 102.400 ponderate cu 356 de salturi duble. Cele 20.292 de coloane suplimentare acoperă 6.764 de tipare, toate cele 18 opriri și 83.778 de salturi duble. Am comparat amprentele ambelor porturi cu martorul și am verificat returul complet, cu probă de fază între sensuri. Zero erori de valoare, fază ori auxiliare pe 2.359.692.720 perechi semn–intrare pentru solve_fixed și 1.923.158.160 pentru solve_gates. Cele trei exemple pe tipar nu epuizează valorile din corp. Vârful RSS a fost de 143.466.496 de octeți.

**PROJECTED.** Cele 610 intrări dirijate cu salturi mai lungi rămân în afara portului admis. Pregătirea benzii, scanarea și calificarea întregului circuit rămân separate. Fără scor global, build=false și net_saving=null.

Reproducere în acest director cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`. [Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Simulatorul și operațiile de corp provin din experimentele Apache-2.0 importate prin carry17.
