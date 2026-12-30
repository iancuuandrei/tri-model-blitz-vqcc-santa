<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două sisteme Bézout printr-un singur rând Sylvester

**VERIFIED pe cuvinte.** [Programul](fold.py) tratează toate cele 103.078 de cazuri, inclusiv 356 de salturi duble ponderate și diferențe de grad până la 15 în lotul dirijat. Primește numai D* și P*. [Recipisa](../receipts/fold.json) consemnează și egalitatea rezultatului la toate tăieturile interioare pentru cele 14 cazuri istorice și 664 dirijate.

## Forma alternantă

Scriu n=17, R₀=B, R₁=A mod B, H=Bez(B,A). Matricea S are coloanele B,R₁,XB,XR₁,…,Xⁿ⁻¹B,Xⁿ⁻¹R₁. Prin J notez inversarea celor 2n cuvinte. Atunci

    M = S J Sᵀ = [[0,H],[H,0]].

[Demonstrația polinomială](../../free_width_arch_10/chair/NO_PROJECTION.md) nu cere factori primi între ei. Dacă gcd(B,R₁)=Xˢ până la un scalar, imaginea lui S cuprinde toate polinoamele de grad sub 2n divizibile cu Xˢ. Într-adevăr, nucleul are exact s dimensiuni. Elementele lui sunt perechile (R₁/Xˢ,B/Xˢ)·w pentru deg w<s. Orice două asemenea elemente au produs alternant nul, deoarece acesta este coeficientul lui Xⁿ⁻¹ din determinantul celor două perechi. Formula include cazul R₁=0.

Fie L o aplicație liniară inversabilă de 2n cuvinte care ridică la o pereche orice element din imaginea lui S, adică S L S=S. Atunci

    M (Lᵀ J L) M = M.

Pentru demonstrație scriu L S=I+E. Avem S E=0 și Eᵀ J E=0 prin proprietatea nucleului. În S J (I+E)ᵀ J (I+E) J Sᵀ, termenii cu E se anulează, inclusiv termenul pătratic. Rezultă soluția pentru perechea de intrări W=(U,V) din imaginea lui M. Ordinea ieșirilor este (Yᵥ,Yᵤ). Un alt reprezentant în nucleu este permis. Inversa exactă pe toată starea de 34 de cuvinte este L⁻¹ J L⁻ᵀ. În plus, pe stările testate, H aplicat separat fiecărei ieșiri reface independent datele inițiale.

## Calculul cifrelor din capătul superior

Notăm resturile succesive Rᵢ de grade rᵢ, cu r₀=n, Rᵢ₋₁=qᵢRᵢ+Rᵢ₊₁ și Rₘ=λXˢ ultimul nenul. Punem r₋₁=n, Rₘ₊₁=0 și rₘ₊₁=rₘ₊₂=0 ca lungimi auxiliare. Pentru fiecare i de la 0 la m extragem blocul Tᵢ de coeficienți în pozițiile [rᵢ₊₁,rᵢ₋₁). Dacă (a,b,c)=(rᵢ₋₁,rᵢ,rᵢ₊₁), împărțim segmentul superior [b+c,b+a) la Rᵢ, folosind termenul dominant nenul. Mai rămâne un singur produs trunchiat pe pozițiile [c,c+b). La final avem

    W = Σᵢ Rᵢ Tᵢ

pentru intrările divizibile cu Xˢ. Ultimele s poziții rămase sunt nule pe aceste intrări. Ca să obținem o transformare pătrată, le dăm lui Tₘ₊₁ ca multiplicator formal al restului nul. Lungimile blocurilor însumează 2n prin telescopare. Transformarea în cifre este inversabilă prin operații triunghiulare și are o extensie la intrări arbitrare.

## De ce putem porni din ambele capete

Orice pereche de resturi consecutive se obține din (B,R₁) printr-o matrice de determinant unu. Păstrăm coeficienții multiplicatorilor modulo Xⁿ. Înmulțirea cu această matrice păstrează coeficientul lui Xⁿ⁻¹ al determinantului și, deci, forma J. Fiecare termen Rᵢ Tᵢ admite în perechea inițială multiplicatori de grad sub n. Gradul multiplicatorilor lui Rᵢ este cel mult n−rᵢ₋₁, iar deg Tᵢ<rᵢ₋₁. Trunchierea după schimbarea perechii centrale păstrează astfel produsul alternant final.

La o tăietură j între două resturi, parcurgem blocurile mari de la 0 la j. Inițial U₋₁=0, U₀=T₀. În ordine descrescătoare a gradelor se aplică

    Uᵢ = Tᵢ + qᵢ Uᵢ₋₁ + Uᵢ₋₂ mod Xⁿ.

Coeficienții lui Tᵢ și Uᵢ₋₂ ocupă intervale disjuncte. Uᵢ începe la rᵢ₊₁. Din partea opusă, cu Vₘ₊₁=Tₘ₊₁ și Vₘ₊₂=0, folosim

    Vᵢ = Tᵢ + qᵢ Vᵢ₊₁ + Vᵢ₊₂.

Aici Vᵢ are lungime rᵢ₋₁. În perechea centrală, Uⱼ completează Vⱼ₊₂, iar Uⱼ₋₁ completează Vⱼ₊₁, fără a suprapune fire. Se aplică J și se parcurg transpus cele două serii de operații în ordine inversă. Fiecare pas al transformării multiplicatorilor este o convoluție aditivă, fără diviziune. Pentru 17 pași obișnuiți, tăietura 8 cere în model 305 produse și scalări pe o traversare a rândului. Aici intră 34 scalări, 16 operații în capul blocurilor, 168 produse în cozi și 43+44 în transformările dinspre capete. Aceste numere nu includ lucrul asupra numitorului.

## Opririle în circuitul fix

[Varianta pentru pași simpli](ghost.py) tratează toate cele 18 opriri fără transfer extern de grad. În rutina triunghiulară, după λXˢ se introduc divizori monomiali λXᵏ, la k=s−1,…,0. Cifrele de cât ale numitorului sunt nule acolo. În recurența multiplicatorilor, fiecare cât nul continuă resturile formale prin alternanța 0,λXˢ,0,λXˢ,… . Pentru p între s și 2s−2 mutăm cifra din poziția p în poziția 2(p−s)+(p mod 2), în ordine crescătoare. Destinația este sub p, a fost deja eliberată sau era nulă, iar restul formal ales este λXˢ cu puterea Xᵖ⁻ˢ. Pozițiile goale selectează restul nul. La întoarcere inversăm această permutare.

[Porțile](fold_gates.py) calculează oprirea exclusiv din cei doi conducători de cât vecini. Am folosit aceleași inverse pentru diviziunile de capăt și actualizările numitorului. [Recipisa fizică](../receipts/fold_gates.json) acoperă 102.044 probe ponderate, 14 istorice, 54 dirijate și 54 sintetice, la 876 Q. Costul este 53.472 T pe sens. Salturile duble rămân pe cuvinte în această metodă. Nu am însumat prețul ei cu intervențiile asupra celuilalt nucleu.
