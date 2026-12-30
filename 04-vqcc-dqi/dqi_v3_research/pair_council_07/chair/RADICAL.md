<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum păstrăm cele patru etichete în 840 de fire

## 1. O coordonată monică din ponderi

Lucrăm peste K=GF(2¹²). Folosim λ(f)=Σ gₓ f(x), Sⱼ=λ(Xʲ) și aceeași bază 0x1053. Fie H matricea Hankel de ordin 35 a momentelor și k rangul ei. Alegem U=X³⁵+Σᵢ₌₀³⁴ uᵢ Xⁱ cu

    H u = (√S₂ⱼ + S₃₅₊ⱼ)ⱼ,      uᵢ=0 pentru i≥k.

Prin descompunerea Vandermonde din [DIRECT](DIRECT.md), U(x)² gₓ=1 în toate pozițiile reale. Pentru orice f avem λ(U f)=√λ(f²). Interfața (S₀…S₃₄,U) determină toate intrările prin recurența

    S₃₅₊ⱼ = √S₂ⱼ + Σᵢ₌₀³⁴ uᵢ Sᵢ₊ⱼ,    j=0…34.

La fiecare pas toate sursele sunt deja disponibile. [radical.cpp](radical.cpp) formează U pe CPU și reface S. Acest cost rămâne **PROJECTED, necunoscut** pe porți. U diferă prin convenție de reprezentantul de grad <k din DIRECT, deși coincide pe punctele reale.

## 2. Unde se pierd patru biți

Punem M=X⁸+X+3331 și Tⱼ=λ(M Xʲ). Factorii pătratici și transformarea liniară a primelor 27 de momente sunt în [ANCHORS](ANCHORS.md). Pentru f=Xⁱ cu 0≤i<8 scriem U f=M Qᵢ+Rᵢ. Prin S și T aplicate unui polinom înțelegem funcționalele definite de momentele respective. Rezultă

    T(Qᵢ) = S(Rᵢ) + √S(f² mod M) + √T(floor(f²/M)).

Fiecare Qᵢ este monic de grad 27+i. Termenii cu T de grad <27, inclusiv ultimul radical, sunt disponibili. Cei opt termeni rămași se obțin din cele opt momente S de la capătul inferior. Identificăm restricția lui S la grade <8 cu patru valori ξ în corpurile K[τ] unde τ²=τ+b. Pentru restul f avem S(f)=Σ Tr(ξ f(τ)). Explicit, ξ=Σₓ gₓ M(x)/(x+τ), deoarece M′=1. În fiecare componentă cele două contribuții din S devin o singură aplicație binară liniară pentru r=U(τ) fix.

    ξ → η = rξ + √ξ.

Dacă r=0, rădăcina pătrată rămâne bijectivă. Altfel, pentru z=r√ξ, rη=z²+z. Aceasta pierde direcția {0,1}. Păstrăm bitul t=z[0] pe componenta constantă. B=2048 are urmă absolută unu în K, deci β=Bτ are urmă absolută unu în extensia de grad doi. Extinderea pe 25 de biți (z,h)→(z²+z+hβ,t) este bijectivă. Pentru r=0 folosim identitatea în locul acestei extinderi, cu un indicator calculat reversibil.

**VERIFIED.** [radical.py](radical.py) livrează (T₀…T₃₄,U,patru etichete) pe 844 de fire la 7.528 T pe sens și Q=876. Am inclus 48 de construcții suplimentare de rang plin. Alegând U=X^(35−2|I|) ∏_{i∈I} qᵢ și ponderi gₓ=1/U(x)² putem impune orice submulțime de factori cu r=0. [Testul](../receipts/radical.json) acoperă toate cele 16 combinații pe un total de 117.041 de rânduri.

## 3. De ce nu putem păstra pur și simplu trei etichete

Pentru o diferență nenulă de etichete I, fie d=|I|. Construim un polinom P monic de grad 72 cu 72−2d factori liniari nenuli distincți și cei d factori pătratici qᵢ din I. Impunem P₇₁≠0. Punem U=√(P′/P₇₁), monic de grad 35. Pe rădăcini folosim gₓ=P₇₁/P′(x). Cele 72−2d puncte reale se împart în două mulțimi de câte 36−d, completate cu d−1 puncte comune la care U nu se anulează. Fiecare suport real are exact 35 de poziții.

Prin interpolare Lagrange, suma lui gₓ f(x) peste toate cele 72 de rădăcini este zero pentru deg f≤70. Pentru f=M Xʲ cu j<35, rădăcinile pătratice nu contribuie. Ambele intrări au aceleași T și același U. Pe cele opt momente de început, diferența dintre cele două funcționale este exact suma contribuțiilor conjugate de la factorii aleși. În coordonatele duale obținem Δξ=1/r² în acele componente, deci Δz=1.

**VERIFIED.** [tag_witness.py](tag_witness.py) dă [480 de intrări](../receipts/tag_witness.json) care acoperă toate cele 240 de perechi ordonate de etichete distincte. Există deci o coliziune pentru fiecare posibilă identificare a două etichete, inclusiv printr-o codare neliniară fixă numai a etichetelor. Valoarea comună (T,U) poate varia între perechi. Proba nu exclude o recodare comună a datelor.

## 4. O recodare comună care păstrează toate cele 36 de auxiliare la frontieră

Alegem r*=r dacă r≠0, altfel 1. Definim z=r*√ξ și

    J(z)=z²+z+β z[0].

Urma absolută a lui J(z) este z[0]. Dacă J(z)=0, atunci z[0]=0 și z²+z=0, deci z=0. Prin liniaritate binară, J este inversabilă pe 24 de biți. Acest lucru rămâne adevărat și pentru r=0. Un bit de urmă poate fi citit prin CX din J. Pentru r=0 bitul de urmă face parte din z, iar la expansiune indicatorul corect este zero.

Ieșirea este (T₀…T₂₆, patru cuvinte J, U). Ea are 27·12+4·24+35·12=840 de biți. Ultimele opt momente ponderate au fost înlocuite prin coordonate invertibile care păstrează informația de ramură. Prin J⁻¹, scalarea inversă și ridicarea la pătrat recuperăm ξ. Pentru expansiune la ieșirea din §2, aplicăm J⁻¹, schema condiționată pe 25 de biți, împărțirea la r* și corecția triunghiulară.

**VERIFIED.** [compact.py](compact.py) a trecut în ambele sensuri pe [117.521 de intrări](../receipts/compact.json). Am calculat independent ξ din poziții numai în etalonul de verificare. Toate cele 240 de perechi de coliziuni se separă în cele 840 de fire. Schimbarea la forma codificată costă **2.720 T pe sens la Q=873**. Expansiunea opțională costă încă 4.977 T pe sens la Q=876. Dacă se cer momentele explicite, traseul direct de 7.528 T din §2 este mai ieftin cu 169 T pe sens. Beneficiul formei J este frontiera de 840 de fire pentru un consumator care lucrează direct pe ea.

[Sinteza Astra, §5.1](../synthesis/SYNTHESIS.md) dovedește că din U și cele 35 de momente T complete putem extinde T până la ordinul 61 fără a citi etichetele. Implementarea unui consumator care obține aceleași valori direct din J rămâne deschisă.
