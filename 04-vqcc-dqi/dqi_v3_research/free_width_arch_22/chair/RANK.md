<!-- SPDX-License-Identifier: Apache-2.0 -->
# Rangul biliniar binar al produsului exterior de dimensiune n × 2 peste GF(4)

**VERIFIED, demonstrație pentru modelul biliniar.** Fie K=GF(4), cu conjugarea σ(a)=a² și Tr(a)=a+σ(a). Pentru intrările independente x în Kⁿ și y în K² vrem toate cele 2n produse xⱼyₖ. Permitem adunări binare și aplicații liniare gratuite. Fiecare poartă tarifată este produsul unei forme binare în x cu o formă binară în y. Atunci numărul minim de porți este

    R(n,2) = 4n + ⌈3n/2⌉ = 11⌊n/2⌋ + 6(n mod 2).

Cazul n=2 folosește martorul existent în [arhiva #76](../../source76/polarized_gf16_kernels.py). Cazul n=1 folosește două înmulțiri Karatsuba. Gruparea în perechi dă limita superioară. Următoarea demonstrație permite amestecarea tuturor rândurilor și a celor două coloane în aceeași operație biliniară.

## Cele două matrice asociate unei porți

Orice formă liniară binară se scrie prin urmă. O poartă de tipul Tr(lᵀx)Tr(rᵀy) corespunde perechii de matrice

    A = l rᵀ,     B = l σ(r)ᵀ,
    Tr(lᵀx)Tr(rᵀy) = Tr(xᵀ A y + xᵀ B σ(y)).

Reprezentarea este injectivă. Dacă forma este nulă pentru toate x,y, nedegenerarea urmei dă Ay+Bσ(y)=0. Pe un vector de bază rezultă A=B. Pe un multiplu al aceluiași vector cu un element din afara GF(2) rezultă A=B=0, coloană cu coloană.

Ieșirile cer toate perechile (A,0) cu A arbitrară, un spațiu binar de dimensiune 4n. Notăm cu k dimensiunea binară a spațiului generat de toate matricele B ale porților. Teorema rangului aplicată proiecției pe B dă cel puțin 4n+k porți. Vom arăta 2k≥3n.

## Ridicarea direcțiilor coloanelor

Alegem k matrice Bⱼ din porți, liniar independente peste GF(2). Eliminăm porțile identic nule. Normalizăm fiecare direcție în K și scriem

    Bⱼ = [aⱼ lⱼ, bⱼ lⱼ],     (aⱼ,bⱼ) = (1,bⱼ) sau (0,1).
    Tⱼ = [aⱼ lⱼ, σ(bⱼ) lⱼ].

Matricea A corespunzătoare este un multiplu nenul al lui Tⱼ peste K. Fie L matricea cu coloanele lⱼ. Orice coloană a oricărei B este în imaginea lui L. Aceeași proprietate se transmite fiecărei A deoarece, pentru fiecare poartă, A și B au același spațiu al coloanelor. Avem deci rang_K L=n. Notăm U=ker_K L și u=dim_GF(2)(U ∩ GF(2)ᵏ). Vectorii binari independenți rămân independenți după extensia scalarilor, de unde

    dim_K L σ(U) ≤ k−n−u.

Într-adevăr, cei u vectori binari aparțin și lui σ(U), și nucleului lui L.

Pentru orice altă poartă scriem B=Σ εⱼ Bⱼ cu ε binar. Produsele vectoriale din parantezele de mai jos sunt pe coordonate.

* Dacă a doua coloană a lui B este c ori prima, alegem reprezentantul T=[L(εa),σ(c)L(εa)] al direcției sale A. Atunci v=ε(b+ca) aparține lui U. Diferența T+Σ εⱼTⱼ este [0,Lσ(v)]. Toate aceste diferențe generează peste K un spațiu de dimensiune cel mult k−n−u.
* Dacă prima coloană a lui B este nulă, avem εa în U ∩ GF(2)ᵏ. Alegem T=[0,L(εb)]. Diferența T+Σ εⱼTⱼ este [0,L(ε(b+σ(b)))]. La aⱼ=0 avem bⱼ=1 și bⱼ+σ(bⱼ)=0. Diferența depinde deci liniar doar de εa. Dimensiunea suplimentară peste K este cel mult u.

În total, dimensiunea peste K a tuturor direcțiilor A este cel mult k+(k−n−u)+u=2k−n. Pentru acoperirea tuturor matricelor A este necesar 2n≤2k−n. Aceasta încheie demonstrația.

## Aplicarea la coeficientul central

Funcționala triplă Tr(Σᵢⱼ xᵢ yⱼ Zᵢⱼ) permite permutarea argumentelor, prin împerecherea nedegenerată a urmei. Același minim se aplică produsului Zᵀx cu două ieșiri peste K. [Implementarea](dual.py) transpune martorul pentru două rânduri și îl combină cu cele 14 hărți de evaluare ale lui GF(4096) peste GF(4). În modelul care execută separat cele 14 produse matriciale fără restricții locale pe date, costul la doi coeficienți este 14×11=154 T.

Rezultatul de rang nu impune separarea celor 14 locuri. Nu acoperă produse între forme care amestecă ambele intrări, circuite cu mai multe straturi neliniare, tensori comuni între diferite locuri, relațiile dintre locator și momente sau economia de memorie în circuitul complet.
