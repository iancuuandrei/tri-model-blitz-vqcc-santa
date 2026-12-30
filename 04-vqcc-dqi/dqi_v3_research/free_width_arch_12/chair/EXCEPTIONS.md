<!-- SPDX-License-Identifier: Apache-2.0 -->
# Când restul nul nu înseamnă oprire

**VERIFIED.** Pentru toate cele 2.048 de valori δ cu Tr(δ)=1 în GF(4096), există un suport valid cu șase etichete care produce C≠0 și C mod (X²+X+δ)=0 la m=17. Așadar nicio alegere fixă a lui δ din această familie nu justifică deducerea opririi numai din cele două cuvinte ale restului.

## Construcția

Scriem produsul monic al celor șase factori X+rᵢ în ordine descrescătoare, cu coeficienții 1,e₁,…,e₆. După înmulțirea cu X²⁹ și separarea D*=A²+XB², avem

    A = X¹⁵(√e₁ X² + √e₃ X + √e₅)
    B = X¹⁴(X³ + √e₂ X² + √e₄ X + √e₆)
    C = A+√e₁ B = X¹⁴(√a X² + √b X + √c),

unde a=e₃+e₁e₂, b=e₅+e₁e₄ și c=e₁e₆. Pentru rădăcinile λrᵢ, cele trei valori devin λ³a, λ⁵b și λ⁷c. Alegem λ²=a/b, cu a,b,c nenule. După scoaterea coeficientului dominant, polinomul rămas este X²+X+√(ac/b²). Distincția și nenulitatea rădăcinilor se păstrează.

[Programul](exceptional.py) enumeră cinci etichete dintr-un generator determinist, apoi toate cele 4.090 admise pentru ultima. După 26 de loturi avem martori pentru toate cele 2.048 de constante de urmă unu. Fiecare caz este verificat reconstruind D* prin înmulțire și C din coeficienții pari și impari, separat de formula de generare. [Amprenta ordonată și martorul](../receipts/exceptional.json) permit reproducerea.

La δ=2048, rădăcinile sunt 925, 1479, 248, 320, 3014 și 1889. Ponderile de eroare 1…6 sunt un exemplu. Alegerea oricărei alte ponderi nenule pe fiecare punct lasă D* și traseul pivoților neschimbate.

## Probe independente din distribuția reală

Pentru a măsura evenimentul de pivot, [primul lot](../receipts/exceptional.json) și [al doilea](../receipts/second_support.json) folosesc semințe noi și aceeași distribuție wₖ² ca generatorul din studiu. Condiționat de k, extragem k etichete nenule uniforme și refacem întregul eșantion dacă există repetiții. Alegerea este uniformă fără înlocuire. Valorile nenule ale erorilor nu pot schimba C, astfel le-am eliminat prin marginalizare. Determinarea lui C mod q se face prin Horner și împărțire descrescătoare în baza monomială, independent de interpolarea de pe fire.

| Lot VERIFIED | Suporturi | C nenul divizibil prin q |
|---|---:|---:|
| Prima sămânță | 1.024.000 | 0 |
| A doua sămânță | 5.120.000 | 7 |
| Împreună | 6.144.000 | 7 |

Sunt aproximativ **1,14 evenimente la un milion** în aceste două loturi. Aceste măsurători privesc exclusiv pivoții. Nu sunt teste de fază pe milioane de execuții și nu sunt săruri oficiale. Nu se amestecă eșantioanele cu martorii construiți.

## Care fir rămâne necurățat

[Reproducerea pe porți](negative.py) folosește un martor construit și toate cele șapte cazuri noi, de greutăți 29,31,31,32,33,34,34. La m=17,10,14,15,7,8,17,14, e detectează un rest zero. Corecția încearcă să anuleze e prin semnătura monomială B₀=kₘBₘ. Aceasta lipsește. Simulatorul confirmă că, după exact 47 T și plata celor 33 de semne HMR, firul temporar este încă 1 la eliberare în toate cele opt cazuri. Testul interceptează exclusiv această stare și lasă orice altă eroare să eșueze. [Recipisă negativă](../receipts/negative.json).

**VERIFIED pe cuvinte.** Pe aceiași opt martori, [schimbarea rolurilor](../../free_width_arch_11/max_place/check.py) a dat toate ponderile corecte pe suport și a refăcut starea. Când q divide C, B este o unitate modulo q, fiindcă factorul comun divide Xˢ. Împărțirea folosește deci B ca pivot și C/q ca rest. Următoarele lungimi ale rândurilor se schimbă. Reordonarea din codul de referință depinde de date. [Implementarea ulterioară](../neon_regular/REPORT.md) transformă această regulă într-un circuit fix. Nucleul complet ajunge la 184.836 T și 939 Q, inclusiv istoricul, faza și inversa. [Testul integrat](../../free_width_arch_15/receipts/regression.json) confirmă corecția pe cele opt suporturi. Frecvența mică a evenimentului nu reduce prețul circuitului.
