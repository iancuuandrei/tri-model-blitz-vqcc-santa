<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două grade într-o singură transformare reversibilă

[Implementare pe cuvinte](jump2.py) · [Rezultate](../receipts/jump2.json)

Se folosesc coeficienți crescători în z și aritmetică în caracteristica doi. A și B au lungimi m+1 și m. E conține reziduul rămas, de lungime cel puțin patru. Folosim a=A₀≠0, e=E₀ și f=E₁. Un coeficient inexistent se citește ca zero. Definim

    Γ = AE/(1+z²BE) mod z⁴ = r+s z+t z²+u z³
    Δ = s²+rt,   J = st+ru,   K = t²+su.

Numitorul seriei are termen constant 1. Se calculează Γ printr-o singură corecție trunchiată, deoarece (z²BE)² dispare modulo z⁴. Dacă Δ=0, această formulă nu decide pasul următor. Se revine la recurența completă. În particular, Δ=0 nu dovedește sfârșitul.

## Sensul direct

Pentru Δ nenul se folosesc aceiași coeficienți indiferent de e.

    H = (a/Δ)² (Δ + J z + K z²)
    g = (r+s z)/a²
    L = HΓ mod z²
    D = HA + z²LB
    Q = gA + z²e²B
    z⁴ A E' = DE + L.

Relațiile de minori sunt Δt+Js+Kr=0 și Δu+Jt+Ks=0. De aici rezultă HΓ=L mod z⁴, deci DE+L=(1+z²BE)(HΓ+L) are cele patru poziții inițiale zero. În plus Q₀=e, Q₁=f. Folosind r=ae, anularea termenilor de grad zero și unu, apoi identitatea K r²+Jrs+Δs²=Δ², obținem

    e² H+gL=z².

Matricea care acționează asupra perechii A,B are așadar determinant z⁴. De asemenea L=DQ mod z², deoarece Q=gA mod z², D=HA mod z² și A²=a² mod z².

La e≠0, al doilea pivot după un pas unitar este Δ/(a r²). Comparativ cu doi pași obișnuiți, D și E' au scara suplimentară 1/e², iar Q are scara e². La e=0, Δ=a²f². Dacă f≠0 se face exact saltul de două grade, cu scara suplimentară a/f pentru D,E' și f/a pentru Q. Această ultimă proprietate se poate obține și direct prin substituție. Este suficientă o singură ramură cu Δ≠0. Formula nu cere inversa lui e.

## Sensul invers

Punctul de plecare este exclusiv (D,Q,E'). Fie d=D₀ și R=DQ mod z⁴. Recuperăm L=R mod z² și e=Q₀, apoi

    A = (e²D + LQ)/z²
    g = (AQ mod z²)/a²
    H₀ + H₁z = (AD mod z²)/a²
    H₂ = ((eD₂+dQ₂)² + R₁R₃)/a²
    B = (gD+HQ)/z⁴
    E = (z⁴AE' + L)/D.

Pentru H₂, anulăm coeficientul de ordin doi al lui gD+HQ. După înmulțirea cu a² rezultă a²eH₂ = a(eD₂+dQ₂) + A₁L₁. Substituțiile a=e²D₂+edQ₂+L₁f și A₁=e²D₃+edQ₃+L₁Q₂ permit extragerea formală a lui e. Aceasta este o identitate de funcții raționale în variabile formale, cu numitorii a și Δ. După anularea simbolică, se specializează și la e=0. Implementarea nu împarte numeric prin e.

## Alegerea dinspre ieșire

Într-o fereastră k→k+2 alegem transformarea când m=k și Δ≠0. Dinspre dreapta testăm m'=k+2 și

    a = e²D₂ + f²D₀ + e(fD₁+Q₂D₀) ≠ 0.

Pe ramura nouă valoarea este chiar vechiul A₀. Pe o ramură care ajunge la k+2 după un ultim salt de cel puțin trei, e=f=0. Dacă ajunge după un pas unitar precedat de un salt care depășește k, expresia este Q₀² ori coeficientul zero al cofactorului de dinaintea pasului unitar, deci este zero. Dacă gradul k+2 nu a fost atins, programul inversează doar pașii efectuați. Amprentele alegerilor înainte și după sunt comparate exclusiv în bancul de probe.

La ieșire D se poate schimba prin scalare. Pe traiectoriile cu perechea scalată reciproc, (D' B) în coordonate X rămâne invariant la scalare. Testul verifică reprezentantul pentru Chien după normalizare, recuperarea din cei 71 de coeficienți finali și refacerea celor 70 de momente. Pentru a izola această recurență se întreține seria E completă, inclusiv în porțiunile neconsumate. Programul rămâne o referință algebrică. Nu justifică vreun tarif T, Q fizic sau economie globală.
