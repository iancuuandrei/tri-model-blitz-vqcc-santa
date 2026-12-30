<!-- SPDX-License-Identifier: Apache-2.0 -->
# Proiecția a patru coeficienți cu o inversare ponderată

Această cale separată pornește din [extragerea în ferestre de două grade](../../free_width_arch_08/chair/DOUA_GRADE.md). O singură funcție de forma Ψ(B)=η/(w B) mod P rezolvă două operații de la granițele ferestrelor. Dacă B,η,w sunt unități în inel, Ψ este o involuție.

La o tăietură n=2k cu grad atins m, P=revₘ A, B=revₘ₋₁ b. Scriu P=X^ℓ G, G(0)≠0. Pentru m>0, V este inversa lui B modulo P, iar C este porțiunea de reziduu e inversată la lungimea declarată 2(k−m). Înmulțirea relației de fracție continuă cu P la ordinul n dă

    P revₙ₋₁(S[:n]) = Xⁿ V + Xᵐ C + W
    W = (Xⁿ V + Xᵐ C) mod P.

Cei patru coeficienți de sus ai lui W, completați cu zero dacă e cazul, sunt corecțiile necesare. O înmulțire doar cu Xⁿ ar pierde informația din factorul X^ℓ. Aleg η=Xⁿ+G când ℓ>0, respectiv η=Xⁿ la ℓ=0. Este o unitate atât modulo X^ℓ, cât și modulo G. Pentru w=1 și Z=Ψ(B), calculez T=Z+(XᵐC mod P). Din T modulo X^ℓ obțin v=T/G mod X^ℓ. Atunci W=T+Gv și coeficienții săi inferiori până la ℓ sunt zero. Pot stoca v în acele poziții fără pierdere. Pentru m=0 nu există apel în inel.

La ieșirea cu suport real, η=1 și w=P′. Nu mai este necesară completarea prin G. Polinomul P are rădăcini simple nenule, iar Ψ dă direct al doilea rând pentru scanare. Verificarea se face pe suport, nu prin egalitatea unor completări polinomiale de grade diferite.

[Referința](unified.py) și [împachetarea](packed.py) separă explicit cele două costuri. Patru produse de intrare și cinci produse de interpolare la 42 T fiecare, plus 102 T pentru inversa locală, dau 480 T pe sens și punct. La 13 poziții și în ambele sensuri rezultă 12.480 T. Au fost testate și defectele la zero. Calculul Ψ din modulul numeric păstrează temporare și nu are preț fizic. Cele 52 de treceri și două ieșiri nu se deduc din acest tarif. Nicio economie din această cale nu se adună cu cea din sinteza pe bandă.
