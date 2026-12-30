<!-- SPDX-License-Identifier: Apache-2.0 -->
# Din h9 la prima relație, fără istoric de pivotare

**Schiță.** Păstrez cele 35 de cuvinte de locator h9. Pe cele 35 de cuvinte de numărător B fac B ↦ B ⊕ cod(G₁). La revenire obțin exact B. Codul constă în coeficienții submonici ai produsului pe prefixe distincte nenule, în ordinea de la termenul dominant spre constantă, completați cu zerouri. Marchez existența grupei reale de prefix zero în complementul imaginii lui X⁸+X din primul coeficient. Nu folosesc ponderile ca marcaj.

Pentru prefixul i de la 1 la 35 pun aᵢ=yᵢ dacă începe o grupă, 0 altfel. Pe primele i cuvinte aplic Bⱼ ← Bⱼ+aᵢ Bⱼ₋₁ descrescător de la i la 2, apoi adun aᵢ în B₁. Din zero obțin coeficienții produsului ∏(1+aᵢt). Partea liniară în B a fiecărui pas se inversează crescător, ca la împărțirea sintetică. Aplic întâi aceste inverse de la 35 la 2 fără injecția în B₁, apoi transformarea afină înainte. Astfel partea liniară totală este identitatea chiar cu B arbitrar. Urmează verificarea pe porți și bilanțul.

Sursele locale sunt [contractul](../BRIEF.md), [R7](../../pair_council_07/RESULTS.md), [sinteza §§1,2,4](../../pair_council_07/synthesis/SYNTHESIS.md), [DIRECT §§1,2,6](../../pair_council_07/chair/DIRECT.md) și [stairs](../../pair_council_07/chair/stairs.cpp).