<!-- SPDX-License-Identifier: Apache-2.0 -->
# Libertatea la zero și o singură matrice Sylvester

**VERIFIED pe cuvinte.** În [experimentul fără proiecție](no_projection.py) cele 103.078 de intrări au aceleași valori pe suport și recuperează exact P. În 90.078 din cele 102.400 de probe ponderate, K diferă de reprezentantul anterior. Egalitatea testată este modulo locatorul adevărat. Traseul fizic din [joint_carry.py](joint_carry.py) folosește în continuare reprezentantul cu prefix nul.

## De ce nu avem nevoie de proiecție la ieșire

Scriu D*=XʰD, m=35−h, s=⌊h/2⌋. În [interfața duală](../../free_width_arch_09/chair/DUAL.md) pun d=rev₃₅ sqrt_coeff(D*). Atunci deg d=m și d₀ este nenul. Fie L șirul celor 34 de coeficienți intercalați, urmat de T. Consider o perturbare E doar pe pozițiile 0,…,2s−1. La ieșire se modifică cele 34 de cuvinte superioare din rădăcina pe coeficienți a lui K prin produsul dE. La ultimul cuvânt programul contractă numai pozițiile impare ale lui L.

Avem deg(dE)≤m+2s−1≤34. Egalitatea la 34 este posibilă doar pentru h par, iar atunci contribuția este dₘE₂ₛ₋₁. Poziția 2s−1 este impară, deci programul o include exact. Prin urmare diferența completă este rev₃₄(dE) înaintea ridicării coeficienților la pătrat. După pătrat, diferența dintre polinoame este multiplu de D. La fiecare punct nenul al suportului valoarea este neschimbată. La m=0 nu există puncte marcate.

La retur cele două jumătăți ale lui E aparțin nucleului lui H=Bez(B,A). Într-adevăr, ambii polinomi au factorul Xˢ, iar polinomul bivariabil care definește H are factorul XˢYˢ. Reconstrucția datelor cu H ignoră aceste două prefixe. Transformarea triunghiulară exterioară cu D* se inversează exact înainte de aplicarea lui H, inclusiv pe un K schimbat. Aceasta explică de ce [observația despre matricea Hankel](../neon_factor/REPORT.md) rămâne corectă pentru ieșirea canonică, iar o ieșire suficientă pentru scanare permite o hartă mai simplă. Demonstrația stabilește funcția de calcul. Pentru un circuit reversibil mai trebuie asigurată curățarea fiecărui fir auxiliar.

## Fereastră fixă fără grade

Pentru seria 1/D*(X) la infinit, notez uⱼ coeficientul lui X⁻ʲ⁻¹. Primii u₁,…,u₃₄ sunt nuli cu excepția lui u₃₄=1/D*₃₅. Identitatea 1/D*=D*(1/D*)² în caracteristica doi dă

    u₂ᵣ   = Σⱼ₌₀¹⁷ D*₂ⱼ₊₁ uᵣ₊ⱼ²
    u₂ᵣ₊₁ = Σⱼ₌₀¹⁷ D*₂ⱼ   uᵣ₊ⱼ².

O fereastră de 34 de termeni care începe la r produce exact fereastra de 34 care începe la 2r. După 11 actualizări obținem u₂₀₄₈,…,u₂₀₈₁. Primii 33 sunt chiar termenii σ din calculul cu X²⁰⁴⁸ mod D*. Termenii polinomiali ai împărțirii nu contribuie la puteri negative. La o rădăcină nenulă x, x²⁰⁴⁸=√x. La zero, numărătorul acoperă toate ordinele de completare. Astfel σⱼ=Σₓ √x·xʲ/(D*)′(x) pe rădăcinile nenule. Folosim direct cele două produse de mijloc ale lui σ cu rândurile inversate. Niciun s nu intră în calculul direct. Comparăm separat cu șase pătrate modulare și o împărțire triunghiulară.

Pentru a vedea efectul asupra unei părți drepte U, pun yⱼ=Σₓ √x·xʲ U(x)/(D*)′(x). La rădăcină avem A(x)=√x B(x) și (D*)′(x)=B(x)². Calculul lui H y prin coeficienții formei bivariabile dă U pentru o intrare admisibilă. Concret, pentru variabila Z avem

    (H y)(Z) = A(Z) Σₓ √x U(x)/[B(x)(Z+x)] + B(Z) Σₓ x U(x)/[B(x)(Z+x)].

Grupând numărătorii ca A(Z)B(x)+B(Z)A(x), aceeași formulă se obține direct din definiția lui H. Pentru demonstrația identității cu U se poate scrie fiecare sumă ca partea strict proprie a unei fracții. Prima sumă corespunde lui A(X)U(X)/D*(X), a doua lui X B(X)U(X)/D*(X). Ambele fracții sunt strict proprii deoarece deg U<17. Nu există pol la zero în prima deoarece ord(AU)≥h, iar în a doua deoarece 1+ord(BU)≥h. Pentru h impar, ord A≥s+1. Pentru h par, ord A≥s. Prin urmare combinarea dă (A²+Z B²)U/D*=U. Același argument se aplică și pentru V.

## O factorizare comună

Pentru două polinoame A,B de grad cel mult n, n=17, introduc matricea Sylvester S de dimensiune 2n cu coloane intercalate B,A,XB,XA,…,Xⁿ⁻¹B,Xⁿ⁻¹A. Notez cu J inversarea celor 2n poziții. Atunci

    S J Sᵀ = [[0,H],[H,0]],    H=Bez(B,A).

Într-adevăr, polinomul bivariabil al produsului este

    (B(X)A(Y)+A(X)B(Y)) Σᵢ₌₀ⁿ⁻¹ Xⁱ Yⁿ⁻¹⁻ⁱ = (Xⁿ+Yⁿ) H(X,Y).

La retur, o aplicare transpusă, o inversare și o aplicare directă dau ambele părți drepte. Schimbarea jumătăților este publică. Identitatea este valabilă și pe matrice singulare. Pentru s=0 o putem inversa direct. La s>0 trebuie implementată o extensie reversibilă pe subspațiul atins. Niciun cost de calcul pe cuvinte nu a fost inclus drept economie de circuit.

[Program](no_projection.py) · [Rezultate](../receipts/no_projection.json) · [Sursa formulei Hankel](../neon_factor/REPORT.md)
