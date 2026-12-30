<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două rânduri E la 889 Q

**VERIFIED.** Cele 13 perechi testate separat costă împreună **76.856 T** dus–întors, față de **80.028 T** în [runda 06](../../free_width_arch_06/receipts/recent.json), la aceleași porturi `rows_E`. Reducerea locală este de **3.172 T**, câte 110 T la dus și 134 T la retur pentru fiecare pereche.

| Cost intern în T | Dus | Retur |
|---|---:|---:|
| Runda 06 | 84m + 1.302 | 84m + 1.326 |
| Circuitul testat | 84m + 1.192 | 84m + 1.192 |
| Suma la m impar de la 9 la 33 | 38.428 | 38.428 |

Pentru perechile de grade de intrare (9,11), (17,19), (25,27), sumele locale în ambele sensuri sunt **8.128, 10.816, 13.504 T**. Se economisesc 488 T la fiecare grup de două blocuri E separate. Fiecare bloc primește controlul propriu `level ≥ m+2`, A, B, patru coeficienți E și pachetul c/A₀. Produce Dₘ₊₂, Dₘ₊₁ și c/Dₘ₊₂[0]. Doar testul deschide și închide pachetul inițial cu 69 și 39 T.

## Ce elimină operații

1. Scriem x,y,w,z pentru E și a,b,J,K pentru primii patru coeficienți ai lui Dₘ₊₁. Pe activ, a=1/x, b=a²y și h=bx=ay. După scalarea lui w,z calculăm P=aw+Jx și R=az+Kx. Numărătorul cozii devine **(P+h², R+hP)**, fiindcă h²=by și hP=bw+Jy. Ambele sensuri folosesc patru produse după scalare. La retur eliminăm h² înaintea lui hP. Pe ramura oprită folosim c·x=0 pentru h și pentru ambii termeni cu J,K.
2. Fie W,Z cele două valori noi după împărțirea triunghiulară prin A. Două măsurători lasă **24 de semne HMR** peste granița dintre rânduri. Pentru vechiul c·y folosim (c·x)²b. Pentru ultimul termen al împărțirii, partea oprită (1+c)Z se plătește imediat. Plata A₀(cZ) folosește chiar masca produsă de pivotul următor. La retur, cW alimentează ambele produse cu A₀ și A₁. Un singur schimb pe ramura oprită servește celor două scalări și plăților lor. Interpolarea păstrează m+1, apoi m+2 produse. Comasarea schimbărilor de bază consecutive și paritățile în cod Gray reduc operațiile CX.
3. În GF(8) cu polinom 0xB, pentru biții x,y,z de la mic la mare, calculăm a=xy, b=c(a+z), u=(b+y)(x+c)+a, v=(b+x+c)(y+c)+a+c. Biții **(v,b,u)** dau inversa mascată cu patru CCX. În turnul de norme, un pachet intern costă **67 T** la formare și **37 T** la ștergere. Tabelele de 16 și 8.192 de perechi valoare–control au trecut integral, inclusiv cazul zero.

În ambele sensuri, cele două interpolări cu pregătirea și refacerea coeficienților costă 84m+462 T, pachetele interne 208 T, cei doi pivoți 108 T, iar diagonala și transferul cozii 264 T. La dus rămân 138 T pentru împărțire și 12 T pentru schimbul final pe ramura oprită. La retur înmulțirea triunghiulară costă 150 T.

## Verificare și limită

La fiecare grad, [testul pe porți](check.py) verifică pe toate cele 103.078 de probe starea intermediară, cele 71 de cuvinte, controlul, pachetul pe firele 853–864, auxiliarele și faza la revenire. Amprentele intrării, ieșirii și controlului coincid cu runda 06. [Rezultatele](receipt.json) includ **774.528.092** perechi semn–probă verificate în cele 13 teste, inclusiv operațiile de test ale pachetului. Zero erori. Punctele intermediare citesc doar pentru comparație, iar inversa pornește din ieșirea fizică.

**PROJECTED.** Înlocuind exact aceste perechi o singură dată, subtotalul regulat trece de la 148.858 la **145.686 T**. Proiecția, B↔R, selecția coerentă, salturile, rutarea și ieșirea completă rămân în afara măsurării. [Predare](handoff.json) cu `build=false` și `net_saving=null`. Reproducere din acest director cu `python -I -B ..\guard.py check.py` și mediul din BRIEF.
