<!-- SPDX-License-Identifier: Apache-2.0 -->
# O singură inversă pentru două fluxuri

**VERIFIED, algebră și valori.** În locul celor două module distincte din [derivarea de bază](ANCHORS.md), folosim A²=(X³⁵+2)²=X⁷⁰+4. Scriu S=Σ Sᵢ X^(69−i), V=S mod A=R+2L, P=D mod A și N₂=D Σ gₓA(x)²/(X+x).

Deoarece (X+x)Σ xⁱ X^(69−i)=X⁷⁰+x⁷⁰, obținem

    DS = N₂ mod A²,       N₂ = P *_2 V.

Prima identitate implică a doua prin reducere, deoarece gradul lui N₂ este sub 35. Altfel spus, după calculul lui D, numărătorul se obține din V cu un singur produs în corpul definit de A. Returul folosește

    D² S = D N₂ mod A².

Pun Y=X² și descompun D N₂=E(Y)+X O(Y). Produsul are grad cel mult 69. În K₄=F[Y]/(Y³⁵+4), polinomul Q(Y)=4+Σᵢ dᵢ² Yⁱ corespunde lui D², cu dᵢ coeficienții nemonici ai lui D. Este nenul, deoarece A nu divide D. Atunci

    S = (Q⁻¹ *_4 E)(X²) + X (Q⁻¹ *_4 O)(X²).

Este aceeași inversă în ambele produse. Puterile impare corespund momentelor cu indice par fiindcă ordinea este inversată în S. Inelul modulo A² are elemente nilpotente. Singura inversă de extensie folosită se calculează în corpul K₄.

[Programul C++](confluent.cpp) verifică două calcule distincte ale numărătorului, explicit fracția prin împărțire sintetică la fiecare rădăcină, norma ∏ A(x)² și toate cele 70 de cuvinte recuperate. [Experimentul](confluent.py) documentează separat [cele patru loturi locale](../receipts/confluent.json). Fiecare comparație este cu exact aceleași momente și aceiași locatori ca la cele două module distincte.

**PROJECTED.** Pentru ilustrarea diferenței aritmetice, cu interpolări de lungime 69, conjugate de lungime 34 în șase produse și 70 de produse scalare pentru normă și scalare, calculul de retur descris cere (6+1+2)·69+70=691 produse de corp de bază și o inversă scalară. Varianta cu două inverse separate are 2·((6+1)·69+70)=1.106 produse și două inverse scalare în aceeași contabilitate. Aceste expresii nu sunt prețuri de circuit. Nu includ stocarea, refacerea, partajarea între inverse sau sinteza reversibilă. Nu adunăm vreo economie în T. Ponderea A(x)² este diferită de cea folosită la testul de fază N. Varianta cu un singur invers nu are test de fază integrat.

**Legătura cu Astra.** Din [criteriul de grad al măștilor](../astra_link/MATH.md), o mască de grad binar cel mult 11 ar cere un G de grad cel mult 2046 cu P₀=G A² modulo X^4095+1, unde deg P₀≤69. Membrul drept are grad cel mult 2116. Egalitatea trebuie să fie polinomială, deci G=0. Același argument funcționează pentru orice pondere polinomială fără zerouri pe suport, de grad între 70 și 2048 inclusiv. Simplitatea împărțirii de corp și gradul binar redus sunt două criterii diferite. Prioritatea pentru compunerea lanțului rămâne N₁, ponderea constantă.
