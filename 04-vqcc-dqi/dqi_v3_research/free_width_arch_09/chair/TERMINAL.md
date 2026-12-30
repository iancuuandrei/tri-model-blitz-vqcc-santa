<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ieșire ponderată la ordin fix, inclusiv pentru rădăcina zero multiplă

Se pornește din ieșirea [sintezei cu blocuri inversate](REVERSAL.md). În această notă D și P sunt cele două polinoame deja înmulțite cu X^h. Astfel deg D=35 și ord D=h. Rădăcinile nenule sunt simple. Nu presupun că D′ ar fi unitate modulo D. Scopul este reprezentantul K de grad sub 35 care verifică D′K=P pe rădăcinile nenule și păstrează o inversă calculabilă din D,K.

## Reducerea fără o inversă singulară

Separ coeficienții pari și impari și le aplic rădăcina pătrată în corp. Aceasta este liniară pe biți.

    D = A² + X B²,       P = U² + X V²,       D′=B²
    deg B=17,   deg A≤17,   deg U≤17,   deg V≤16.

Pun s=⌊h/2⌋. Atunci X^s divide toate cele patru rânduri. Mai mult, gcd(A,B)=X^s până la un scalar. Într-adevăr, fiecare rădăcină comună nenulă ar fi o rădăcină multiplă a lui D, iar ordinul la zero este determinat de paritatea celor două părți. Scriu a=A/X^s și b=B/X^s. Aleg η=1 dacă a(0)=0 și 0 altfel și definesc C=a+ηb. Atunci C(0)≠0, gcd(C,b)=1 și deci gcd(C,B)=1. Aceasta include h=35. Alegerea lui η se poate reface din D.

Operația comună rămasă are **același modul B de grad exact 17** pentru orice h. Sunt două împărțiri cu același divizor C.

    α* = U/C mod B,          β* = V/C mod B,          T=U₁₇/B₁₇.

C este unitate inclusiv pe factorul X^s din B. Prin urmare X^s divide ambele resturi. Scriu α=α*/X^s, β=β*/X^s, cu grade sub 17−s. Din Cα*=(A+ηB)α și relația analogă pentru β, rezultă două împărțiri polinomiale exacte

    R=(U+Aα)/B,              S=(V+Aβ)/B.

Formez K=(R+Xβ)²+X(S+α)². Prin dezvoltare directă,

    B²K=P+D(α²+Xβ²).

Aceasta este o identitate polinomială, deci inclusiv pe factorul multiplu de la zero. În particular P se reface din D,K prin reducerea B²K modulo D. La h impar, K are termenul constant zero. La h par, gradul lui K este cel mult 34−2s. Interfața de scanare folosește un reprezentant ales de această formulă. Nu este necesar ca el să fie multiplu de X^h. Egalitatea cu vechiul reprezentant se testează modulo D/X^h, iar la suportul vid se impune K=0.

## Ieșirea triunghiulară

Definim θ=rev₁₇(A)/rev₁₇(B) mod z¹⁷, cu rev în lungime declarată. Nu este nevoie să formăm U și V din nou după cele două împărțiri. Împărțirea lungă dă

    R=T+quo(Aα,B),            S=quo(Aβ,B).

În ordine descrescătoare, împachetez trei componente în exact 35 de cuvinte

    L=(β₁₆,α₁₆,β₁₅,α₁₅,…,β₀,α₀,T).

Fie Zᵢ rădăcina pătrată a coeficientului K₃₄₋ᵢ. Împletind cele două împărțiri și folosind numai părțile de sus ale produselor se obține

    Z(z) = (1+z θ(z²)) L(z) mod z³⁵.

Diagonala este 1. Perechea (D,K) furnizează deci un retur direct. Inversez acest triunghi, recuperez T,α,β și le deplasez pentru a obține α*,β*. Atunci rândul V este restul lui Cβ* la B, iar U este restul lui Cα* la B plus TB. Niciun coeficient din apelul inițial nu trece separat prin fază.

## Limite fizice și verificări

- [Programul numeric](terminal35.py) verifică relația polinomială completă, împărțirea de grad 17, egalitatea pe suport cu ieșirea canonică, inversa și dezvoltarea seriei brute. Datele intermediare sunt păstrate numai pentru reproducerea testelor separate.
- [Cadrele de intrare și ieșire](frame35.py) măsoară independent transformările de ambele părți ale împărțirii comune. În mijloc sunt 852 de fire de date și șase de control, cinci pentru s și unul pentru η. Cele 31 de fire rămase până la 889 sunt bugetul pentru diviziunea propriu-zisă în această reprezentare. Inversa pregătirii primește inclusiv cele șase fire reale.
- [Triunghiul](terminal_sweep.py) primește L gata format. Suprascrie temporar 17 poziții din A cu θ, aplică transformarea lui L, reface A și pătratele, testează o fază pe ieșire și execută returul. Folosește ordinea de factorizare a triunghiurilor din [primul studiu](../../free_width_arch_01/chair/chart.py). Aici intrarea este numărătorul și se tratează explicit factorul comun de la zero.
- Segmentul din mijloc trebuie încă implementat. O identitate pe cuvinte sau o inversă Euclid cu registre suplimentare nu măsoară această operație în cele 31 de fire. Prețurile segmentelor de test nu constituie un scor al decodorului.
