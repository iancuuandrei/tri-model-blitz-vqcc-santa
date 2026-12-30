<!-- SPDX-License-Identifier: Apache-2.0 -->
# Pasul comun prin pătratul factorului

Am integrat [descompunerea Astra](../astra_division/REPORT.md) cu selectoarele clasice calculate din D, cu actualizările pe m cuvinte, cu F₃ redus de [Astra Max](../astra_domain/REPORT.md) și cu împachetarea din runda 3. [Programul](q2chain.py) testează două interfețe de selecție pe aceleași stări, verificând identitatea ieșirilor la fiecare dintre cele 34 de tranziții.

## Două interfețe de selecție

- **SP** primește prin XOR s=a+b și p=ab pentru toate nivelurile de la 35 la 5. Folosește pătratul factorului la r≥11 și [blocurile variabile](BLOCKS.md) la r=9,7,5.
- **AB** primește pozițiile ordonate a,b pentru r≥9, printr-o [referință separată](ordered.cpp). Folosește s,p la r=7,5. Cele două variante folosesc același circuit complet la r=3, unde nu punem niciun selector extern.

În ambele cazuri, selecția este o operație asupra unui locator intact și a două cuvinte de câte 12 biți. Țintele sunt curate la primul apel. La întoarcere, aceleași ținte conțin perechea sau factorul. Apelul le anulează numai după refacerea lui D. Costul circuitului din interiorul acestor apeluri rămâne deschis. Folosirea lui AB schimbă funcția cerută selectorului. Diferența dintre subtotaluri nu este o economie garantată pentru circuitul complet.

## Calculul comun

Fie m=r−2, n=r−4, q=X²+sX+p și C=qE+R₀+R₁X. Din D=qC rezultă

    D = (X⁴+s²X²+p²)E + q(R₀+R₁X).

Prin despărțirea coeficienților pari de cei impari se poate calcula direct E și restul de grad unu. Ambele împărțiri utilizează aceiași coeficienți s² și p², obținuți liniar. Cele două cuvinte inferioare pot fi eliberate prin HMR cu formulele

    D₀ = pR₀ + p²E₀
    D₁ = sR₀ + pR₁ + p²E₁.

La ieșire avem acum E și R în locul lui C. Funcționala de momente ℒ(Xʲ)=Sⱼ dă Pⱼ=ℒ(XʲE). Cele două contracții necesare pentru amplitudini devin

    M₀ = P₂ + pP₀ + sP₁ + R₀S₀ + R₁S₁
    M₁ = P₃ + pP₁ + sP₂ + R₀S₁ + R₁S₂.

Calculul lui P₀…P₃ folosește interpolarea comună la n puncte și coeficienții dominanți. Cele două valori mari sunt scrise peste pozițiile de moment eliberate. P₀,P₁ sunt temporare și se rambursează din momente rămase vii. La retur, două actualizări cu s ale celor două destinații mari păstrează dependența de vechiul Sₙ₊₂. Toți pașii și formulele de plată sunt în [implementarea sursă](../astra_division/check.py). Verificarea de integrare apelează direct operațiile pe registre ale clasei Fused. Nu folosește funcția de test care primea perechea dintr-un tabel.

La AB înmulțim a și b pentru a crea p. Dacă rămân cel puțin 48 de fire disponibile, îl păstrăm peste transferurile de 36 de fire. În rest plătim măsurarea din a,b și îl reconstruim. În varianta SP folosim cele 12 fire suplimentare disponibile în momentul refacerii lui D pentru un bloc de interpolare mai mare. La niciun pas nu cerem simultan locatorul, cofactorul și o copie suplimentară a datelor.

## Verificarea ieșirii

Cele două valori asociate pozițiilor alese sunt inițial uC(a) și vC(b). Ele se normalizează cu restul liniar, deoarece C(a)=R₀+aR₁ și C(b)=R₀+bR₁. Folosim metoda de [evaluare cu un singur rest](REMAINDER.md). Refacem C după normalizare și actualizăm numai cele m momente rămase. La nivelul următor există exact aceleași cuvinte ca în lanțul de referință. Pentru fiecare sens și nivel comparăm valorile SP, AB și registrele de la frontierele rundei 3. La ieșirea din ultimul nivel comparăm markerii și amplitudinile pentru fază. La întoarcere reconstruim toate cele 70 de momente.

[Rezultatul de integrare](../receipts/q2chain.json) include prețul pe nivel, HMR, lățimile și amprentele. Înlocuirea comună cu q² acoperă deja împărțirea și o parte a calculului amplitudinilor. Prețurile separate ale acelor pași nu se mai adună. Testele AB și SP sunt alternative pe un lot comun. Numerele de probe sau de semne nu se însumează.
