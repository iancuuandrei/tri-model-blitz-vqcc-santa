<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru reduceri și prima coloană direct din 70 de momente

**VERIFIED pe cuvinte.** [Programul](check.py) produce o scară comună a perechii `X^(35−m) (D,A)`, cu A = Q³⁵P mod D. Dispare inversarea modulară a lui G. Au trecut 102.400 de probe ponderate, 664 dirijate și 14 istorice. În toate am refăcut exact banda și momentele. O inversă independentă a refăcut momentele numai din coloana finală. [Recipisă](receipt.json) · [Predare](handoff.json).

Pe martorul regulat, drumul complet înainte de terminal cere **15.606 M + 280 I** cu interpolare. [max_bridge](../max_bridge/REPORT.md) raporta 33.632 M + 280 I până la `P*`. Acum livrez `A*`, iar factorul public trece în măști. Diferența în produse nu este un preț în porți.

**PROJECTED.** Normalizarea separată a celor opt grupe impune în modelul de mai jos minimum **148.302 T la 877 Q** și **142.716 T la 889 Q**. Ambele depășesc țintele. `build=false`, `net_saving=null`.

## Prima coloană, fără rotația benzii

Folosesc locul din [max_bridge](../max_bridge/REPORT.md). Pentru Q = X² + X + 2048, urma absolută a lui 2048 este 1. Notez rădăcinile θ, θ̄ = θ + 1 și t = (X+θ)/(X+θ̄). Atunci Q = t/(1+t)². Din f = P/D dat la infinit formez liniar H = partea polinomială a lui Q³⁵f. Seria S = H(X(t))/(1+t) mod t³⁵ coincide cu Â/D̂ pentru omogenizarea Ũ = (1+t)ᵏU(X(t)) de grade m−1 și m.

La e = ord S, ℓ = e+1 și h = 2e+1 extrag ℓ coeficienți din U = 1/(S/tᵉ). Completez conjugat în oglindă pentru d̂ de grad declarat h. Coada este (U+d̂)/t^ℓ. Scriu în cele h poziții consumate (Uₑ,…,U₀,0ᵉ). Cum U₀ e nenul, numărul zerourilor finale redă e.

Un capăt pe 6 biți separă codul de locurile nefolosite. La sinteză trec întâi prin cele 35−m locuri goale. Fiecare mută o unitate și dă (Xʲ,0). Apoi citesc fiecare cifră de la dreapta și înmulțesc la stânga

    (F,L)ᵀ ← M(d) (F,L)ᵀ,     M(d) = [[d, Q^ℓ], [Q^e, 0]].

Obțin prima coloană a lui M₁…Mᵣ cu completarea deja aplicată, după principiul din [REVERSAL](../../free_width_arch_09/chair/REVERSAL.md). Ordinul lui `D*` la X șterge capătul. La retur, L nou nul identifică pașii goi. Altfel ord_Q al lui L nou redă e deoarece F e unitate la Q. Recuperez F, apoi d modulo Q^ℓ și vechiul L prin împărțire exactă. Pentru gradul j al lui F, partea înaltă a produsului folosește j+h evaluări ale lui d și (F−F(0))/X.

## O singură inversare lungă pentru patru reduceri

La poziții divizibile cu patru calculez în loc primele valori ale cifrelor simple

    a = 1/s₀,    b = 1/(a²s₁ + ā),    c = 1/(b²a²(s₂ + a s₁²) + b̄).

La pivot nul refac prefixul și aplic un pas general. Altfel, pentru d₁ = a + ā t și analog d₂,d₃, primele două elemente de sus ale produsului sunt F și tG, unde

    G = d₁d₂+t = l + g t + l̄ t²,           l = ab, g = 1+Tr(a b̄)
    F = d₃G+td₁ = f + h t + h̄ t² + f̄ t³,   f = cl, h = a + cg + c̄l.

Transformarea (a,b,c,0) ↔ (h,l,f,g) se desface prin c = f/l, a = h + cg + c̄l, b = l/a. Verific stingerea lui g. Fie B₃ elementul inferior al primei coloane, omogenizat. Pun V = (F S + B₃)/t³. Pentru S₃ = V/W, determinantul dă FW + tGV = 1. La V nul mă opresc după trei cifre. Altfel, cu e = ord V, al patrulea pas, inclusiv un salt, folosește

    U = 1/(S₃/tᵉ) = (1/(V/tᵉ) + t^(e+1) G)/F.

La retur recuperez V/tᵉ prin inversarea lui FU + t^(e+1)G. O cifră începută la 3 mod 4 și precedată de trei celule nenule închide grupul. Un salt anterior ar fi lăsat un zero la capăt. Trei cifre simple aliniate rămân singure doar la oprire.

## Marginea reversibilă în trei cuvinte

Înainte de suprascriere aleg liniar J de grad < 6 astfel încât S = J(X(t))/(1+t) + t³T. Cu Fₓ cubicul în X corespunzător lui F,

    V = F T + w(X(t))/(1+t)⁴,     w = (Fₓ J) div Q³.

Într-adevăr, FₓJ plus elementul inferior în X este divizibil prin Q³, iar acel element are grad ≤ 2. Pentru w contează numai gradele 6,7,8 ale produsului. Păstrez coeficienții 1 și 2 ai lui Fₓ, desfac cei trei pași și în locul eliberat de g scriu coeficientul 3. Acesta este λ(a)+λ(c)+λ(a)λ(b)λ(c), cu λ partea în θ. Pentru produsul triplu împrumut o coordonată din a și o restaurez prin patru produse. Cu prefixul refăcut adun cele șase produse ale marginii, apoi refac cadrul și șterg cele trei cuvinte.

Pentru înmulțirea lungă și împărțirea triunghiulară scriu Fₓ = a+bX+(c+dX)Q. Fie (u,v) perechea anterioară și v₂ a doua coordonată de două poziții mai jos. Din X² = Q+X+2048 rezultă corecția

    (cu + (2048d+b)v + d v₂, cu + (c+d)(u+v)).

Diagonala cere trei produse, prima subdiagonală trei și a doua unul. La n≥2 rezultă 7n−5 produse, plus inversa diagonalei la împărțire. Schimbările între t și puterile lui Q sunt XOR. Inversa lungă aplică unității normalizate puterile 3, 5, 17 din [max_adapt](../../free_width_arch_10/max_adapt/REPORT.md), în ordine opusă la retur.

## Verificări și contor de corp

Numai momentele intră în algoritm. Comparatorul verifică scara și restul lui Q³⁵`P*` la `D*`. Inversa independentă pornește cu R = `A*`, extrage z = R/`D*` mod Q și repetă R ← (R+z`D*`)/Q de 35 de ori. Cifrele z reconstruiesc H, apoi H/Q³⁵ la infinit dă momentele. La r nenul din suport avem `A*`(r)/(`D*`)′(r) = Q(r)³⁵P(r)/D′(r). Am verificat transpusa măștii de înmulțire cu Q(r)⁻³⁵ pe toți cei 4.095 de r nenuli și pe toate cele 144 de poziții binare ale fiecărei matrice.

- Ponderat, 3.178.965 de pași simpli la Q și 757.078 de grupe complete. La infinit apar 731 de salturi duble. SHA-256 al momentelor inițiale și refăcute este `98f2f9be82100bf156490fb2367851cfd6c512fe8dbe907c7a1d8e88ece2eea7`.
- Dirijat, salturile la Q de 3, 5 și 7 apar de 57, 39 și 50 de ori. Pe 65 de intrări noi cu 35 de rădăcini distincte impun i = 0…3 cifre inițiale egale cu 1 prin A ≡ D·Cᵢ mod Qᵏ, unde Cᵢ ia pe rând valorile 0, 1, 1/(1+Q), 1+Q. Aleg liber următorul coeficient pentru ordin exact k și valori nenule pe suport. Obțin un salt 2(k−i)+1. Sunt acoperite toate lungimile impare 1…35 și 16 salturi chiar în poziția a patra.

M numără un produs variabil în GF(4096), inclusiv scalările. I numără inversa unui element de bază. Pe primele 1.856 dintre cele 2.818 probe ponderate regulate de grad 35, începând la indicele 99.582, am executat interpolarea coloanei în ambele sensuri. Loturile complete folosesc produsul direct. Aritmetica extensiei urmează [max_place](../../free_width_arch_11/max_place/REPORT.md).

| Etapă | Dus, M + I | Retur, M + I |
|---|---:|---:|
| Prefixe și reconstrucția cadrului | 1.037 + 107 | 1.037 + 107 |
| Cele două triunghiuri | 1.960 + 8 | 1.960 + 8 |
| Marginea și cuvântul împrumutat | 112 + 0 | 112 + 0 |
| Normalizări și puteri | 3.912 + 8 | 3.912 + 8 |
| Coloana cu interpolare | 731 + 0 | 833 + 34 |
| **Total cu interpolare** | **7.752 + 123** | **7.854 + 157** |
| Total cu produs direct | 8.313 + 123 | 8.415 + 157 |

## Unde se depășește bugetul

Pe cele 1.856 de intrări am măsurat rangurile binare ale registrelor întregi și am confruntat 33 de stări la retur. Pentru X → Y pun b = rang[1,X,Y] − rang[1,X]. Dacă permit s fire suplimentare cu rezultate neliniare arbitrare, rămân cel puțin max(0,b−s) dimensiuni noi. Ca în [max_direct](../../free_width_arch_11/max_direct/REPORT.md), presupun cel mult 12 dimensiuni noi la minimum 42 T pe operație și fără informație clasică suplimentară despre intrare. Însumez 42·⌈max(0,b−s)/12⌉. Ultimele două coloane acordă gratuit toate firele libere la fiecare intrare de etapă.

| Registre intermediare cerute, în plus față de fiecare grup și fiecare pas al coloanei | s=0 | 877 Q | 889 Q |
|---|---:|---:|---:|
| Niciunul | 84.378 | 76.398 | 72.828 |
| V și 1/V | 137.466 | 126.798 | 121.884 |
| Și normalizarea primelor două grupe | 147.210 | 136.206 | 131.124 |
| Și normalizarea primelor trei | 151.074 | 139.902 | **134.736** |
| Și normalizarea primelor patru | 154.266 | **142.926** | 137.676 |
| Și normalizarea tuturor celor opt | 160.314 | **148.302** | **142.716** |

Pragul cade la a treia normalizare pentru 889 Q și la a patra pentru 877 Q. Limitele presupun exact tăieturile indicate. Pentru a le evita merită testată scrierea directă a coeficienților scalați. Cu Z = V/tᵉ, z = Z₀, rezultă U/U₀ = ((Z/z)⁻¹ + z t^(e+1)G)/(F/F₀). Rămâne de produs z primul și de absorbit scalarea în triunghiuri fără păstrarea întregului V.

La margine, 840 de fire de date plus trei cuvinte și cursorul de 6 biți dau 882 înaintea auxiliarelor de câmp. Coloana folosește 852 plus doi indici de 6 biți. Nu am tarifat ramificarea coerentă, rutarea, porțile de câmp, ștergerile, semnele HMR sau integrarea cu terminalul. Nu revendic un vârf fizic ori un scor.

Aritmetica și hărțile provin din [fold.py](../../free_width_arch_11/chair/fold.py). Reproducere în directorul alocat, cu prefixul CPU din [mandat](../BRIEF.md) și `python -I -B ..\guard.py check.py`.


