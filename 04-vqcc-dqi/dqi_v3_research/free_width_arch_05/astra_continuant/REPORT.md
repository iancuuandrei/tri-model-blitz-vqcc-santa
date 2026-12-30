<!-- SPDX-License-Identifier: Apache-2.0 -->
# Fereastra unui continuant din două rânduri adiacente

**Verdict.** Păstrăm #76, singurul scor certificat de 306,231705418 B. Am obținut o formulă din cele două rânduri curente și o limită pentru formule raționale locale. Cu opt apeluri separate și cu toate inversele scalare gratuite, sunt necesare **cel puțin 171 M pe sens**. Chiar la tariful favorabil de 42 T/M, pragul de 290 B lasă doar 151 M pe sens. O construcție care reutilizează rezultate neliniare între apeluri rămâne deschisă.

**La 18→25→27**, calculul separat al corecției η cere cel puțin 15 M în acest model. Cu cele două triunghiuri existente, 15×42 + 660 = **1.290 T pe sens**, cu 19 T peste alocarea de 1.271 T. Pentru calculul fuzionat local limita este 19 M, deci această ultimă comparație nu exclude o implementare fuzionată a nodului. Programul direct testat consumă 479 M și șapte inverse suplimentare pe sens.

[Cod](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json) · [Contract](../BRIEF.md) · [Tarifele anterioare](../../free_width_arch_04/chair/DERIVARE.md)

## Identitatea verificată

Folosesc exclusiv ramura cu pași unitari a problemei RS din BRIEF. Pun t=k−18, r=t−1, h=2t, m=h+n, a=A[0] și notez prin [F]ᵢ coeficientul lui zⁱ. În calculele cu serii se păstrează doar precizia necesară. La intrare există A, B, cuvântul mascat c/a și T la dus sau Y la întors. Pe ramura activă c=1. La c=0 păstrez cuvintele ocupate.

Produsul în ordine descrescătoare al matricelor de pas este

    M = ∏ ( (fⱼ, z²), (1, 0) ) = ( (u, z²w), (v, z²x) ).
    det M = z²ᵗ,        det(z⁻ᵗ M) = 1.
    (A,B)ᵀ = M (D,q)ᵀ,        A x + B w = z²ʳ D.

A doua egalitate cu determinantul unu este în inelul Laurent. Folosesc direct varianta polinomială, fără împărțiri prin z într-un registru. Prin inducție, deg w ≤ r, deg x ≤ r−1. Mai mult,

    A E + w = zʰ D Eₜ,       B E + x = z²ʳ D Eₜ₋₁.

La primul pas w=1 și x=0. Pasul următor înlocuiește (w,x) cu (fw+z²x,w). Relația pentru E rezultă din ecuația unui pas și din A x + B w = z²ʳ D. În particular, X=w/A coincide cu E până la indicele h−1 inclusiv. Cu η=X[h:h+n] și L=D/A mod zⁿ rezultă

    T = η + L Y mod zⁿ,        Y = (T+η) / L mod zⁿ.

## Un sistem simetric de ordin t, fără vechii numitori

Definim matricea infinită K prin coeficienții în s și z ai expresiei

    K(s,z) = (s B(s) A(z) + z B(z) A(s)) / (s+z).
    Kᵢⱼ = ∑_{p=0}^i Aₚ Bᵢ₊ⱼ₋ₚ + ∑_{p=0}^{i−1} Bₚ Aᵢ₊ⱼ₋ₚ.

Pentru producere sunt suficiente K₀ⱼ=aBⱼ și Kᵢⱼ=Kᵢ₋₁,ⱼ₊₁ + Aᵢ Bⱼ + Bᵢ₋₁ Aⱼ₊₁. Elementele diagonale sunt exact [A B]₂ᵢ. Notăm cu Kₜ blocul principal de ordin t, cu eᵣ ultimul vector unitar și cu μ vectorul Kₜ⁻¹ eᵣ. Atunci

    μᵢ = Eᵣ₋ᵢ,                       0 ≤ i ≤ r,
    Dⱼ = ∑_{i=0}^r Kᵢ,ᵣ₊ⱼ μᵢ,        0 ≤ j < n.

**Demonstrație.** Dacă β=B/A și Pₐ este matricea Toeplitz inferior triunghiulară a convoluției cu A, atunci K=Pₐ (βᵢ₊ⱼ) Pₐᵀ. Aceasta rezultă din seria (s β(s)+z β(z))/(s+z). Pentru vectorul μᵢ=Eᵣ₋ᵢ, matricea Pₐᵀ de ordin t dă exact coeficienții lui w în ordine inversă. Înmulțirea cu rândul ℓ al matricei Hankel dă [β w]ᵣ₊ℓ. Dar β w=x+z²ʳ D/A, iar gradul lui x este sub r. Primele r poziții dispar. Convoluția din stânga cu A transformă restul în D. Prin D₀=1 avem sistemul anunțat, inclusiv cele n−1 poziții suplimentare.

Pentru nesingularitate scriem A=fB+z²C. Cei doi termeni cu f₁ se anulează în caracteristica doi și rămâne

    K(A,B)(s,z)= f₀ B(s) B(z) + s z K(B,C)(s,z).

Primul pivot este aB₀. Complementul Schur este blocul de ordin cu unu mai mic al perechii precedente. Toate constantele sunt nenule pe ramura cu pași unitari. Eliminarea clasică ar recompune treptat porțiuni din numitorii vechi. Programul bordează inversa, fără a forma acele rânduri sau multiplicatorii f. Dacă H este inversa curentă și b,d extind blocul simetric, calculăm v=Hb și p=d+∑Hᵢᵢ bᵢ². Toți termenii încrucișați dispar. Ultima coloană nouă este (v,1)ᵀ/p și actualizăm H cu vvᵀ/p numai când mai urmează o bordare. Inversa de ordin t nu se formează integral.

## Extragerea ferestrei

Scriem P pentru polinomul cu primii t coeficienți recuperați, în ordine crescătoare. În A P = w+zᵗU ne trebuie U=(A P)[t:2t+n]. Astfel X=P+zᵗU/A. Cu R=1/A până la t+n poziții avem

    R₀ = 1/a,        Rⱼ = ∑_{i=0}^{⌊j/2⌋} Aⱼ₋₂ᵢ Rᵢ²,     j>0,
    η = (U R)[t:t+n].

Recurența vine din R=A R². Nu calculăm E[t:h], w sau toate fracțiile de pas în intervenția testată. Din B sunt suficienți m−2 coeficienți, din A sunt suficienți m. La k=25 avem t=7, h=14 și n=4. Sistemul folosește un bloc 7×7 cu încă trei coloane, iar U și R au câte 11 coeficienți. La fiecare sens pregătirea pornește din nou din rândurile curente.

## Limită pentru un program rațional local

Fixez o singură graniță activă, cu toate gradele anterioare unitare, și permit relațiile dintre A și B. Ipoteza este că un program rațional peste un corp de caracteristică doi dă identitatea pe ramura regulată D₀=1 și toate operațiile lui sunt regulate la punctul martor. Îi permit gratuit adunările, aplicațiile liniare peste corp, puterile Frobenius și inversele scalare. Număr numai produsele M dintre doi scalari variabili. Nu acopăr un program valabil numai ca tabelă pe GF(4096), ramificări în funcție de biți, codări neliniare arbitrare sau o implementare care își schimbă interfața. Pozițiile superioare nefolosite ale celor două rânduri pot fi menținute fixe.

### Ecuația de normalizare

Fie aᵢ=Aᵢ(0). Descompunerea Schur demonstrată sus dă

    det Kₜ = ∏_{i=1}^t aᵢ aᵢ₋₁ = a₀ aₜ (∏_{i=1}^{t−1}aᵢ)².
    a det Kₜ = a₀ (∏_{i=1}^t aᵢ)².

Pe deschisul regulat, două rânduri arbitrare se descompun rațional. Se citește f=A/B mod z², apoi C=(A+fB)/z² și se repetă. Aceasta justifică varietatea folosită în demonstrație. Variabilele vechi D,q și cele 2t intrări din f sunt coordonate înainte de normalizare. Relația a₀=1 impune o singură ecuație. Termenii lui E se pot alege prin recurența inversă, deci și f și fereastra sunt libere în această parametrizare. Argumentul privește identitatea formală a pasului, fără a impune promisiuni combinatorii suplimentare asupra pozițiilor RS.

În caracteristica doi derivata unui pătrat este zero. Pe a₀=1, gradientul și matricea derivatelor secunde lui a₀ se obțin din cele ale lui a det Kₜ împărțite la a det Kₜ. Pentru claritate, Z=Kₜ⁻¹, z=diag Z, G are rândurile ∇[A B]₂ᵢ, iar g=∇a/a. Cu ⊙ pentru înmulțirea element cu element,

    p = ∇a₀ = g + Gᵀz,
    C₀ = ∇²a₀ = ppᵀ + ggᵀ + Gᵀ(Z⊙Z)G + ∑ᵢ zᵢ ∇²[A B]₂ᵢ.

În urma derivării determinantului, perechile simetrice din afara diagonalei se anulează. La derivarea diagonalei inversei, dZ=Z(dK)Z dă din nou doar pătratele. Coeficientul lui dB₂ᵣ din p este nenul. Fie P o bază a nucleului lui pᵀ și C=Pᵀ C₀ P.

### Derivatele secunde ale ferestrei

Calculez martorul independent de programul de bordare. Iau m coeficienți A, m−2 coeficienți B și n coeficienți T sau Y. Sistemul pătrat pentru X până la m este

    [A X]ᵢ = 0,                 t ≤ i < m,
    [B X]ᵢ = 0,                 r ≤ i < 2r,
    [B X]₂ᵣ = 1/a.

Primele ecuații dau X=w/A cu deg w≤r, iar ultimele fixează w prin sistemul Hankel inversabil de mai sus. Avem η=X[h:h+n] și L=(B X)[2r:2r+n]. Acesta definește o extensie rațională F la intrări arbitrare regulate. Codul derivă de două ori sistemul cu matrice liniară, apoi aplică relațiile dintre T și Y. Verifică valoarea, compunerea jacobienilor și compunerea matricelor hessiene celor două sensuri. Numai martorul folosește X complet.

Dacă o altă formulă coincide cu F doar pe a₀=1, fiecare diferență este local un multiplu al lui a₀+1. După restricția pe tangentă, matricea ei hessiană pe coordonata i este deci

    Wᵢ + λᵢ C,        Wᵢ = Pᵀ (∇² Fᵢ) P,

pentru scalari necunoscuți λᵢ. Nu fixez acești scalari la zero. În circuit, fiecare produs introduce în matricile hessiene finale cel mult o matrice nouă de forma du dvᵀ+dv duᵀ, de rang cel mult doi. Derivata a doua a inversei scalare este zero în caracteristica doi, deci propagă numai matricile hessiene anterioare. Același argument este valabil pentru un șir arbitrar de produse intercalate cu operațiile gratuite. Rangul stivei verticale a tuturor matricelor hessiene restrânse nu poate depăși 2M. Acesta este un argument de complexitate multiplicativă locală, fără independența presupusă între numitorii succesivi.

### Eliminarea parametrilor necunoscuți

Trebuie o bornă de sus pentru dimensiunea nucleului comun pentru orice λ. Încep cu spațiul tangent S și păstrez numai vectorii x din S pentru care Wᵢ x aparține lui C S la fiecare i. Repet până la stabilizare. Un vector din nucleul căutat nu se pierde, fiindcă Wᵢ x=λᵢ Cx.

Pe spațiul rezultat aleg rânduri independente din C S și schimb coordonatele în (y,z), astfel încât pe acele rânduri Cx=y și Wᵢ x=Jᵢy+Mᵢz. Din Jᵢy+Mᵢz=λᵢy rezultă că

    Jᵢ(Jⱼy+Mⱼz) + Jⱼ(Jᵢy+Mᵢz)

aparține sumei imaginilor lui Mᵢ și Mⱼ. Intersectez cu aceste condiții liniare și repet propagarea. La blocaj adaug o singură condiție liniară nenulă pe y. Pentru orice λ fix, aceasta poate micșora nucleul adevărat cu cel mult o dimensiune. Repet până când C S=0. Dimensiunea finală a nucleului comun lui C și tuturor Wᵢ, plus numărul de condiții adăugate, este o bornă superioară uniformă. În recipisă, reductions păstrează evoluția dimensiunilor. Toate calculele de rang folosesc eliminare exactă în corpul de 4096 de elemente.

## VERIFIED · Ranguri și costul programului pe cuvinte

Martorul este același la toate granițele, indicele 74.291 în ordinea băncii, de la zero. În ambele sensuri, după restrângerea la D₀=1, stiva atinge rangul întregii tangente pentru orice λ. Nu am avut nevoie de condiții auxiliare la acțiunea completă. La k=25 dimensiunile au fost 37 → 21 → 17 → 0. Ultima trecere folosește comutatorii. Pentru η singură au fost 37 → 28 → 25 → 9 → 8 → 7, cu o condiție adăugată. De aici rezultă rangul minim 37−(7+1)=29 și cel puțin 15 produse. Aceste valori sunt limite inferioare. Nu presupun că există programe care le ating.

| k | n | Rang dus și întors, separat | Minim M pe sens | Rang numai η | Minim M pentru η | Dimensiune bloc K | Program M pe sens | Inverse în plus |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22 | 2 | 19 | 10 | 15 | 8 | 14 | 116 | 4 |
| 23 | 2 | 23 | 12 | 19 | 10 | 20 | 182 | 5 |
| 24 | 2 | 27 | 14 | 23 | 12 | 27 | 269 | 6 |
| 25 | 4 | 37 | 19 | 29 | 15 | 49 | 479 | 7 |
| 27 | 4 | 45 | 23 | 37 | 19 | 72 | 810 | 9 |
| 29 | 4 | 53 | 27 | 45 | 23 | 99 | 1.275 | 11 |
| 31 | 4 | 61 | 31 | 53 | 27 | 130 | 1.898 | 13 |
| 33 | 4 | 69 | 35 | 61 | 31 | 165 | 2.703 | 15 |
| **Suma apelurilor** | **26** | | **171** | | **145** | **576** | **7.732** | **70** |

**De ce se poate aduna în acest model.** Fiecare apel primește din nou numai registrele indicate și se numără propriile produse, cu aceeași stare de ieșire pentru rânduri și pentru inversa mascată. Nicio poartă neliniară dintr-un rând plătit nu este inclusă în aceste apeluri. Nu presupun independența statistică sau algebrică a celor opt A. Dacă se poate modifica programul rândurilor și transporta o stare utilă între momente, suma de 171 nu este o bornă pentru acel circuit. Cele 166 M din runda 04 priveau un produs biliniar comun cu numitori independenți. Cele două limite au domenii diferite.

**Obstacol mai îngust pentru formarea matricei.** Blocul simetric extins are t(t+1)/2+t(n−1) forme bilineare independente pe A,B formale. Pentru i≤j, termenul Aᵢ Bⱼ este extremal între termenii de pe aceeași antidiagonală. În ordinea crescătoare a lui i, îl găsim pentru prima oară la acea intrare. Termenii cu indicele mare la A din a doua sumă nu pot anula acest pivot. Programul verifică rangul și prin eliminare. Numai pentru o etapă care emite separat întregul bloc ca hartă biliniară pe argumente libere rezultă 49 M la k=25 și 576 M în total. În această ipoteză 49×42=2.058 T depășesc deja alocarea de 1.271 T pe sens. Această limită nu se adună cu celelalte.

**Contorizare directă la k=25.** Construirea blocului prin antidiagonale folosește 124 M. Bordarea folosește 91 M pentru produsele matrice–vector, 21 pentru pivoți, 21 pentru scalări și 35 pentru actualizări. Urmează 21 pentru D, 77 pentru U, 35 pentru termenii de paritate și 38 pentru fereastră. Pregătirea totalizează 463 M. Acțiunea în fiecare sens adaugă n²=16 M. Numărătorul din cod taxează fiecare înmulțire între scalari variabili, inclusiv operațiile intermediare. Accesul la 1/a este acordat la intrare. Cele șapte inversări de pivot sunt în plus.

## VERIFIED · Loturi și dezactivare

| k | Ponderate active | Istorice active | Dirijate active | Dezactivate | Din care T nenul |
|---:|---:|---:|---:|---:|---:|
| 22 | 102.252 | 14 | 161 | 651 | 589 |
| 23 | 102.179 | 14 | 138 | 747 | 677 |
| 24 | 102.027 | 14 | 120 | 917 | 841 |
| 25 | 101.683 | 14 | 102 | 1.279 | 1.206 |
| 27 | 99.025 | 14 | 68 | 3.971 | 3.899 |
| 29 | 89.091 | 13 | 42 | 13.932 | 13.850 |
| 31 | 64.565 | 10 | 30 | 38.473 | 38.352 |
| 33 | 28.021 | 5 | 28 | 75.024 | 74.940 |

Am verificat la fiecare loc 102.400 de probe ponderate, 14 istorice și 664 dirijate. Sunt 689.630 de perechi active probă–loc și 134.994 dezactivate, cu suprapunere între granițe. Zero diferențe la ieșire sau restaurare. La activare am verificat și μ, D[:n] și relațiile triunghiulare separat. Pe probele dezactivate am păstrat T, fără a interpreta Y fictiv. Condiția level≥k arată că s-a ajuns la graniță pe pași unitari. Nu garantează și consumul întregului segment următor.

## PROJECTED · Decizie de implementare

La baza de 67.512 T pentru rânduri și capete, pragul de 290 B permite strict sub 12.726,458979 T pentru legături în ambele sensuri. Calculele următoare sunt scenarii alternative.

- **Apeluri locale complete.** 2×171×42=14.364 T, adică 1.637,541021 T peste prag. Dacă toate celelalte costuri suplimentare ar fi zero, trebuie evitate cel puțin 39 de produse cumulat sau 20 pe sens la o economie simetrică. Limita lasă deschise alocarea de 21.200 T și pragul de 300 B.
- **Corecție η calculată separat.** Cu tariful anterior 12+42n+96R(n) pentru triunghiuri, avem 192 T la n=2 și 660 T la n=4 pe sens. Rezultă 7.752+2×145×42=19.932 T. Calculul presupune reapelarea independentă a corecției în fiecare sens, fără refolosirea produselor ei în triunghiuri. Nu include prețul obținerii lui D.
- **Programul testat.** 2×7.732×42=649.488 T numai pentru produsele variabile, plus 140 de inverse neprețuite. Nu este o propunere de circuit.

Păstrez cele 865 fire de intrare și plafonul de 24 fire curate ca cerință, fără a le considera realizate. Programul numeric folosește tablouri temporare. Nu oferă programare reversibilă în două cuvinte auxiliare, costul schimbării și producerii controalelor, tratamentul salturilor sau terminării precoce, menținerea inversei între segmente, curățarea, semnele HMR ori fazele. Totalurile de porți și Q rămân nule în JSON. Nu am rulat verificatorul competiției și nu revendic un scor nou. **build=false, net_saving=null.**

Reproducerea se face din acest director cu prefixul obligatoriu al consiliului, apoi cu comanda protejată din BRIEF. Intrarea comună are SHA-256 cec931139f2cd927fe5c52f01f07fcee459b13fd34d6286b7968fcd923083c4c. Rezultatele JSON nu conțin durate sau măsurători de memorie.
