<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 8 · Aproximant cu două componente și reducere pe fibre

**Schiță de lucru.** Din S construiesc câturile qᵢ ale fracției continue a lui Σ Sᵢ/Xⁱ⁺¹. Un bloc de grad h ocupă h perechi. Primul element nenul al coloanei de marcaje dă începutul datelor, umplerea se pune în față. Pe o fibră Y=y, două registre A,B inițializate cu 1,0 se actualizează prin (qᵢ A+B,A), în inelul X⁸=X+y. Nu se materializează coeficienții globali D,N sau o bază Gauss.

Norma lui A evaluată la puncte publice dă F cu multiplicități reale, fără umplere. Divizorul comun cu Z⁵¹²+Z⁶⁴+Z⁸+Z dă G₁, apoi repetăm cu F/G₁ pentru G₂. Cofactorul ∏_{0≠v∈GF(8)}A(X+v) pe o fibră singleton este un multiplu nenul al lui 1+(X+x)⁷. Raportul coeficienților de ordine 6 și 7 dă x. Pe fibre multiple amândoi sunt zero. Rezultă C=G₂·P cu P restul raportului modulo G₁/G₂. La multiplicitate exactă m, gcd(A,X⁸+X+y) dă Dₘ. Numărătorul local este Dₘ′/(B·A′) modulo Dₘ din determinantul unu. A′ se calculează înainte de reducere.

**Limite.** T și Q pentru traseul întreg rămân necunoscute. Un punct public se poate calcula cu două cuvinte și 12 auxiliare prin acumularea Horner în bandă, schimbul condiționat și un produs. Urmează verificările. Sursele de plecare sunt [cerința](../BRIEF.md), [R7](../../pair_council_07/RESULTS.md), [sinteza §1,2,4](../../pair_council_07/synthesis/SYNTHESIS.md), [referința](../../pair_council_07/chair/DIRECT.md) și [codul ei](../../pair_council_07/chair/stairs.cpp).
