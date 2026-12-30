<!-- SPDX-License-Identifier: Apache-2.0 -->
# O mască pe numărător și un test exact pentru două poziții

**VERIFIED, algebră și valori.** [Gemini spectral](../gemini_spectral/REPORT.md) a arătat cum să obținem un idempotent pe tot inelul, inclusiv în prezența rădăcinii multiple zero. Dacă vrem să descompunem direct **numărătorul**, putem folosi o identitate mai slabă care nu necesită ridicarea suplimentară la puterea 64.

## Restricția la numărător

Scriu D=XᵐP unde P are rădăcini reale distincte și P(0)≠0. Prin construcție Xᵐ divide N. Fie T orice polinom care ia numai valorile 0 și 1 pe rădăcinile lui P. Atunci, în F[X]/D,

    B = TN mod D,          TB=B,          (1+T)B=0.

Într-adevăr P divide T²+T. Produsul (T²+T)N este deci divizibil cu D. Impunerea condiției T²=T pe întregul inel este inutilă pentru această operație. Mai mult, pentru orice x real,

    T(X) D(X)/(X+x) = T(x) D(X)/(X+x) mod D.

Rezultă B/D = Σ_{x selectat} gₓ w(x)/(X+x). Dacă avem deja q pentru două poziții, atunci B=γC și N′=(N+B)/q. Aceasta este legătura exactă cu [recurența pe numărător](NUMERATOR.md). Obținerea lui B în loc și restaurarea lui rămân de plătit.

## Identificarea fără fals pozitiv

Scriu Mᵢ pentru coeficientul lui X^(r−1) în Xⁱ B mod D. Este tocmai momentul de ordin i al submulțimii selectate. Definim

    Δ = M₀M₂ + M₁²,      σ = M₀M₃ + M₁M₂,       π = M₁M₃ + M₂².

- B=0 indică suport real vid în fereastră.
- Pentru un singur x avem M₀≠0 și (M₀X+M₁)B=0 mod D. Aceste condiții sunt și suficiente. x=M₁/M₀.
- Pentru exact două puncte reale, Δ=uv(a+b)²≠0. Cerem suplimentar **(ΔX²+σX+π)B=0 mod D**. Atunci s=σ/Δ și p=π/Δ. Coeficienții lui γ se citesc direct din B și D, prin γ₁=B_{r−1} și γ₀=B_{r−2}+(D_{r−1}+s)γ₁.

Ultimul test decide exact, deoarece polinomul minim care anulează B prin înmulțire modulo D este D/gcd(B,D), produsul factorilor pozițiilor selectate. Un polinom de grad doi cu termen dominant nenul nu poate anula trei puncte distincte. Pentru testul efectiv sunt suficiente B, XB și X²B modulo D. Nu folosim un algoritm de gcd pentru verdict.

## Experiment pe prima fereastră numerică

[Implementarea](projector.cpp) construiește dualele binare ale biților 8…11 prin urmă, verifică fiecare mască la toate cele 4.096 de etichete și formează T=∏_{j=8}^{11}(1+Tr(αⱼ X)) mod D. Alege astfel pozițiile nenule 1…255. T(0)=1 nu afectează fracția. Numărătorul folosește w(x)=(x³⁵+2)(x³⁵+4). Se compară rezultatul cu suma de fracții pe suportul original, prin împărțire sintetică independentă. [Script](projector.py) și [măsurători](../receipts/projector.json).

| VERIFIED pe lotul ponderat | Probe |
|---|---:|
| Fereastră cu 0 puncte reale | 14.048 |
| Exact un punct real | 28.487 |
| Exact două puncte reale | 28.338 |
| Cel puțin trei, Δ nenul | 31.520 |
| Cel puțin trei, Δ nul | 7 |
| Total | 102.400 |

T²≠T ca element al inelului în 90.193 de cazuri, exact cele cu două sau mai multe zerouri de umplere. Pe N avem T²N=TN întotdeauna. Zero neconcordanțe la numărător, momente sau încadrarea suportului, inclusiv pe încă 154 de cazuri dirijate. Doar 769 dintre cele 2.856 de intrări cu k=35 au exact două puncte în fereastră. Frecvența mare a ferestrelor cu două puncte pe lotul agregat nu dă un selector canonic general. Nu există ieșire anticipată, preț T, lățime cuantică ori test HMR atribuite acestui experiment.
