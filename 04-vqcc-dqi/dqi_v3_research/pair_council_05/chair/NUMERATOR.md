<!-- SPDX-License-Identifier: Apache-2.0 -->
# Extragerea perechii direct din numărător

**Domeniu.** Starea are r cuvinte pentru numărătorul N și r pentru coeficienții subdominanti ai locatorului monic D. Fixez într-un întreg parcurs o familie de ponderi w(x) nenule pe pozițiile reale. Valoarea care circulă este gₓ w(x), unde gₓ=x eₓ. Un slot de umplere are poziție și valoare zero. Definiția exactă este

    N/D = Σ gₓ w(x)/(X+x),         deg N < r.

D conține toți factorii de umplere. La o poziție repetată 0, N conține cel puțin aceeași putere a lui X. Nu anulăm factorii între N și D.

## Ce înlocuiește pasul de momente

Fie a,b pozițiile extrase în ordine numerică și u,v valorile lor ponderate. Scriu

    q = X²+sX+p,      s=a+b,   p=ab,
    D = q C,          C = q E + R,       R=R₀+R₁X,
    N = q F + T,      T = T₀+T₁X,        γ=(bu+av)+(u+v)X.

Dacă N′/C este fracția punctelor care rămân, atunci **N = q N′ + γ C**. Așadar

    T = γR mod q,
    N′ = F + γ E + (u+v)R₁.

Ultimul termen este coeficientul lui X² în γR, deoarece q este monic. La r=3, E=0 și R=C=X+c, deci N′=F+u+v. Ultima stare la r=1 are un singur numărător constant, chiar valoarea ultimului punct.

Definim U=uC(a), V=vC(b). Polinomul (X+b)R(X) este congruent cu (X+b)R(a) modulo q și analog pentru al doilea termen. Urmează

    T₁ = U+V,         T₀ = bU+aV.

Am reutilizat convertorul pentru (s,p,M₀,M₁) din runda 4 cu (M₀,M₁)=(T₁,T₀). Schimbăm rolurile celor două registre de amplitudine la ieșire. Este o permutare fixă a firelor. Pentru o poziție reală, C nu se anulează acolo. Pentru umplere, amplitudinea este zero. Dacă a=b=0, γ=0, T₀=T₁=0 și F=N′, inclusiv când C este divizibil cu X². Formula nu cere ca q și C să fie prime între ele.

## Fire și porți

1. Selectorul pe D produce (s,p) sau (a,b) prin XOR. La r≥5 este încă o referință de valori. La r=3 folosim circuitul complet al rundei 4.
2. Descompunerea pe parități a lui D=q²E+qR eliberează două cuvinte. Starea E,R stă în locul lui C. La r=5, E=X+e, iar p² se adaugă liniar în D₁ înainte de plata semnului HMR. D₀=pR₀+p²e. D₁+p²=sR₀+pR₁.
3. Împărțirea lui N la q lasă T în două cuvinte, urmat de F. Convertorul și evaluările lui R dau u,v.
4. Folosim un cuvânt de lucru pentru γ₀=bu+av și temporar u←u+v. Calculăm corecția în F, refacem u și plătim măsurarea lui γ₀ pe cei doi termeni biliniari. Pentru ℓ=r−4 pozitiv, E este monic de grad ℓ. Produsul lui γ cu partea variabilă a lui E folosește ℓ evaluări și coeficientul dominant, distribuite direct în F. γX^ℓ este liniar. Adăugăm un produs pentru (u+v)R₁.
5. Refacem C prin qE+R. La retur ordinea este inversată cu refacerea tuturor termenilor vechi. A doua chemare a selectorului primește exact D refăcut și curăță țintele. Comparația cu momentul inițial se face după refacerea lui H.

[Implementarea](numerator.py) reutilizează primitivele reversibile [Astra din runda 4](../../pair_council_04/astra_division/check.py). Funcția charge calculează separat prețul fiecărui nivel și sens, inclusiv normalizările și operațiile pentru refacerea lui p. Pentru γE și corecții folosim ℓ+4 produse de corp la r≥5. Fiecare produs taxat are 42 CCX. La r=3 nu se aplică acest termen. HMR se verifică prin coeficientul fiecărui rezultat posibil de măsurare înainte de reutilizarea firului.

## Două comparații diferite

**Interfața directă.** [Programul](numerator_chain.py) cere de la H perechea (N,D), cu w(x)=(x³⁵+2)(x³⁵+4). Ambele apeluri H sunt [modele de valori](numerator.cpp). Ponderile sunt corectate în măștile fazei prin [recalculare](phaseN.py). Pentru control independent, la fiecare frontieră construim fracția prin inserare, N←(X+x)N+gₓw(x)D și D←(X+x)D. Acest control nu furnizează nicio intrare selectorului sau aritmeticii.

**Interfața compatibilă.** [Programul](compatible_chain.py) cere exact H din runda 4, cu w(x)=1 și cu aceeași fază. Plătim explicit cele două schimbări de coordonate, la intrare și la ieșire. Singurele funcții netaxate au aceleași intrări și ieșiri ca în runda 4. Astfel diferența dintre cele două subtotaluri este o economie locală pe interfață identică. Nu este diferența față de #76.

## Schimbarea de coordonate fără fire auxiliare

Fie dᵢ coeficientul lui X^(35−i) din D, cu d₀=1. Coeficientul lui X^(34−i) din numărătorul fără ponderi suplimentare este Σ_{j=0}^i d_{i−j} Sⱼ. Într-un bloc de lungime n=s+t împărțim cuvintele în A de lungime s și B de lungime t. Triunghiul de jos se execută întâi pe B, apoi blocul dreptunghiular adună Σⱼ Aⱼ d_{s+h−j} în Bₕ, apoi se actualizează A. La întoarcere parcurgem operațiile invers.

Scriu Z(Y)=Σⱼ AⱼY^(s−1−j) și funcționala Λ(Yⁱ)=d_{i+1}. Destinația h cere Λ(ZYʰ). Toate cele t polinoame au grad sub n−1. Cu n−1 puncte distincte α și baza Lagrange ℒα, produsul Z(α)Λ(ℒα) se distribuie în toate ieșirile cu ponderi αʰ. Fiecare formă liniară se obține temporar pe una dintre intrări, apoi se anulează prin CX. Sursele, destinațiile și coeficienții lui D sunt disjuncți pentru fiecare produs. [Codul](triangular.py) verifică vectorii de bază pentru fiecare lungime. Pentru context despre legătura dintre produsul median și transpunere, vezi [Lebreton și Schost, p. 3](https://cs.uwaterloo.ca/~eschost/publications/RelaxMiddle.pdf#page=3).

Cu s=⌊n/2⌋ avem C(1)=0 și C(n)=C(s)+C(n−s)+n−1. Rezultă C(35)=147 produse, adică 6.174 T pe sens și 12.348 T pentru pereche, la 840 de fire și fără HMR. Nu se adaugă conversia dacă H furnizează direct numărătorul.
