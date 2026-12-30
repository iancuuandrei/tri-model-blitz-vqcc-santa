<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 scalar la infinit pentru #76

**Verdict.** Fracția continuă livrează direct polinomul pentru Chien. În modelul de mai jos, chiar cu teste de pivot și inversări gratuite, conversia completă cere cel puțin **98.532 T dus și întors**. Depășește ambele praguri. Nu recomand integrarea acestei variante.

**VERIFIED.** Cu orientarea originală au trecut 102.400/102.400 probe ponderate, 14/14 istorice și 590/664 dirijate. Celelalte 74 au eșuat înainte de S3 în reluarea #76. Pe toate cele 103.004 intrări admise, gcd este scalar, ambele polinoame se refac exact, iar restul lui D′K+N la D este zero. Pe lotul ponderat apar 409 probe cu un pas dublu. Dintre probele dirijate admise, 320 cer salturi de 3 până la 13. Separat am testat câte o bandă algebrică pentru fiecare dintre cele 65.536 de compoziții ale lui 17, inclusiv saltul 17.

## Reducerea în loc

Lucrez în corpul cu 4.096 elemente, modulo 0x1053. Scriu X=t², D=A²+XB², N=U²+XV² și d(t)=A(X)+tB(X). Pun γ=A₁₇/B₁₇, T=U₁₇/B₁₇, F₀=B, F₁=A+γB. La fiecare pas Fᵢ₋₁=qᵢFᵢ+Fᵢ₊₁ împart la Fᵢ și resturile curente ale lui U+TB și V. Rețin cifrele lor în gᵢ(t)=uᵢ(X)+t vᵢ(X). Pentru kᵢ=deg qᵢ fiecare cifră are kᵢ cuvinte pe rând. Ultimul rest nenul este λ, scalar nenul.

În [check.py](check.py), cele 71 de cuvinte au poziții fixe. La gradul m, deîmpărțitul H are m+1 poziții și divizorul E are m. Pun v=m−k. După împărțire, H conține restul sub v și câtul în pozițiile v…m. E are k−1 zerouri peste v. Schimb simultan primele m poziții din H și E. Astfel Hₘ păstrează conducătorul câtului, Hᵥ este nenul și Hᵥ₊₁…Hₘ₋₁ sunt zero. Următoarea pereche este (H[0…v], E[0…v−1]). Salvez cifrele ambelor rânduri de date în pozițiile v…m−1.

La retur parcurg m crescător. Hₘ nenul declanșează pasul, iar v este ultima poziție nenulă din H sub m. Refac schimbul și desfac împărțirea. La ieșirea spre scanare operez numai asupra numitorului. Verific apoi refacerea benzii din D, cu k neatins, și restituirea întregii intrări după inversa pe cifre. Gruparea coloanelor în simulator folosește exclusiv starea curentă. Dezvoltarea densă independentă servește drept referință.

## Baza de ieșire și scările

Pun P₀=1, P₁=t+γ, Pᵢ₊₁=qᵢPᵢ+Pᵢ₋₁. Prin inducție Fᵢ≡BPᵢ modulo d. Prin urmare

    k(t) = T + Σ gᵢ(t) Pᵢ(t),       K(X) = k(t)².

Gradul lui k este cel mult 34. Avem Bk≡U+tV modulo d, deci D′K≡N modulo D. Nu urmează un sistem transpus sau un triunghi final. La x nenul schimb numai câștigul public din 1/(x U₇₆(x) M(x)) în 1/(x U₇₆(x)), unde M este produsul celor opt pătratice de conversie ridicat la pătrat. Identitatea dintre cele două citiri trece pe toate cele 4.095 de puncte și pe toți cei 12 biți de bază. Cei 35 de coeficienți negativi verificați nuli ai lui D·S implică prin Vandermonde că D dispare pe suport. Atunci ⌊D·S⌋ este suma termenilor x eₓ D/(X+x), iar N≡U₇₆⌊D·S⌋ modulo D dă zero inclusiv la rădăcinile suplimentare, acolo unde amplitudinea este nulă. Egalitatea contribuțiilor binare implică egalitatea fazelor pentru orice mască.

Cu αᵢ=lc(qᵢ), α₀=1, c₀=c₁=1, cᵢ₊₁=cᵢαᵢ, folosesc pᵢ=Pᵢ/cᵢ și cifrele cᵢgᵢ. Rezultă

    pᵢ₊₁ = (X^kᵢ + eᵢ(X)) pᵢ + bᵢ pᵢ₋₁,
    eᵢ = qᵢ/αᵢ + X^kᵢ,              bᵢ = 1/(αᵢ₋₁αᵢ).

În banda de 36 de cuvinte intră γ, cele 17 cifre e în ordine crescătoare pe bloc și 18 cuvinte h. Pun h₀=b₁. La începutul blocului i, indexat de la 1, pun bᵢ₊₁, iar la ultimul început pun λ. Restul pozițiilor h sunt zero. Acestea codifică toate salturile. Pe poziția lui αᵢ formez cᵢ₊₁ după scalarea cifrelor cu cᵢ. În ordine inversă înlocuiesc cᵢ₊₁ cu bᵢ=cᵢ₋₁/cᵢ₊₁, apoi rotesc pozițiile nenule, incluzând λ. Operația pe cᵢ₊₁ este o involuție cu cᵢ₋₁ fix. La pași unitari, pentru γ și λ fixate există 4.096¹⁷·4.095¹⁷>2⁴⁰⁷ benzi distincte chiar fixând N=0. Refacerea generală cere toți cei 408 biți ai câturilor sau o codificare echivalentă.

## Porți verificate numai pentru ieșire

Baza este 1 urmat de tʲpᵢ, 0≤j<2kᵢ. O coloană Horner înmulțește cu t și adaugă un scalar. În interiorul unui bloc deplasarea este gratuită. La capăt, relația monică de mai sus injectează coeficienții e în blocul curent și b în primul loc din blocul precedent. La trecerea din cifre spre K inversez coloanele. Două cuvinte temporare rețin următoarele două capete, prin rotații la h≠0. Primele valori lipsă sunt zero. Pentru rotațiile interne folosesc 11 biți împrumutați din e₁₇. Conjugarea unui singur AND prin zece CCX adună în acești biți produsele prefixelor negate. Două aplicări refac întregul cuvânt. Fiecare schimb folosește bitul împrumutat în ambele stări, astfel încât rămâne doar efectul indicatorului h≠0.

**VERIFIED pe 168.540 de coloane.** Pe sens obțin 578×42 T în produse, 23.808 T în schimburi și 21.568 T în teste. Totalul ieșirii este **69.652 + 69.652 = 139.304 T** la **852+13+24=889 Q**, cu zero HMR. Circuitul identic pentru toate coloanele reface datele, banda și cele 24 de fire. Această măsurare nu include reducerea Euclid, normalizarea benzii ori refacerea lui D la nivel de porți.

## Limita în modelul explicit

**PROJECTED.** Pe ramura regulată generică, la pasul Horner m=1…34 fie a=⌊(m−1)/2⌋. Matricea de înmulțire cu t păstrează γ pe bucla 0→0. Pentru fiecare i≤a, muchia 2i→2i−1 și drumul de deplasare înapoi au produs eᵢ. Muchia 2i→max(0,2i−3) și drumul înapoi au produs bᵢ. Produsele pe cicluri sunt invariante la orice rescalare diagonală fixă a bazei. Există cel puțin 4.096ᵃ⁺¹·4.095ᵃ>4.096²ᵃ matrici distincte. Un program liniar fix cu r multiplicatori scalari variabili poate da cel mult 4.096ʳ matrici, inclusiv cu prelucrarea gratuită a coeficienților. Aceeași numărătoare se aplică inverselor. Rezultă minimum 2a+1 produse pe coloană, exact **578** pe sens, atinse de forma monică pe pași simpli.

La gradul m cu un pivot simplu, cele trei cozi de coborâre și cea de restaurare cer cel puțin 4(m−1) produse în actualizări biliniare directe. La coborâre, cele 3(m−1) ieșiri sunt independente ca forme biliniare prin coeficientul constant al câtului și cele două cifre de date. Restaurarea este o trecere separată. Alte 3×17 produse corespund lui A↔F₁ și lui U→U+TB. Rezultă **2×42×(578+544+51)=98.532 T**. Chiar scoțând ultimii 51 de termeni rămân 94.248 T. Limita privește coloane separate, aceeași bază la fiecare pas, actualizări directe pe pivot și înmulțirea de 42 T. Nu acoperă fuziuni între pași, baze variabile în timp, alte circuite binare sau restrângerea la perechi speciale generate de #76.

Surse locale Apache-2.0. R09 DUAL și TERMINAL pentru descompunerea par–impar, R10 SOLVER pentru comparație, R24 neon_compat pentru M, R30 neon_bridge pentru aritmetică, tensor și reluarea #76 verificată prin SHA-256. Datele provin din primele 70 de coloane R06. Fără build, scor nou sau economie netă. Cazurile cu gcd nescalar rămân în afara domeniului.
