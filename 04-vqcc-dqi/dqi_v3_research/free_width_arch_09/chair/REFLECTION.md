<!-- SPDX-License-Identifier: Apache-2.0 -->
# De la reflexii la un singur program pe momente

Folosesc aritmetica în caracteristica doi și convenția că ordinul seriei nule este lungimea disponibilă. Toate polinoamele au lungime declarată, inclusiv atunci când un coeficient extrem e zero. Verificarea se referă exclusiv la instanța publică DQI.

## Autocorelații și un singur termen pentru normalizare

Fie L(Xⁱ)=Sᵢ. Aleg U₀=1, U₁=X, Uᵢ₊₂=XUᵢ₊₁+Uᵢ. Scriu r₀=1, rᵢ₊₁=1+L(Uᵢ), r₋ᵢ=rᵢ. Schimbarea afină este triunghiulară, cu diagonală 1. În coordonata X=z+1/z avem X Uᵢ₋₁(X)=zⁱ+z⁻ⁱ prin recurență.

Fie p cu suport pe 0,…,n, p(1)=1 și gᵢ=Σⱼ pⱼ rᵢ₋ⱼ zero pentru i între 1 și n. Forma pătratică Σᵢ pᵢgᵢ pierde toți termenii în afara diagonalei și este (Σ pᵢ)²=1. Rezultă p₀g₀=1, deci niciunul dintre acești doi termeni nu se anulează. Notez p*=zⁿp(1/z), V=p+zp*, vⱼ=gₙ₊₁₊ⱼ+g₋ⱼ. Corelațiile lui V se anulează pe pozițiile 1,…,n și sunt egale cu vⱼ pe pozițiile −j și n+1+j.

La v₀≠0 actualizarea este q=p+tV cu t=gₙ₊₁/v₀. Termenul t nu poate fi 1. Extind vechiul p cu un zero la dreapta. Fiecare pereche opusă a,b primește aceeași corecție t(a+b), păstrând suma și permițând inversarea. Din perechea extremă citesc vechiul p₀=q₀+qₙ₊₁ și t=qₙ₊₁/p₀. În [circuitul simplu](mirror_gates.py), o mască HMR pe t poate aștepta până când valoarea lui t reapare la retur. Acest circuit testează exclusiv forfecarea simplă.

## Acoperirea unui pivot nul

Dacă primul v nenul este vℓ, cu 2ℓ+1 în limita disponibilă, aleg H palindromic de grad declarat 2ℓ și calculez

    Hᵢ = (gₙ₊₁₊ᵢ + Σₐ<ᵢ Hₐ vℓ₊ᵢ₋ₐ) / vℓ,    0 ≤ i ≤ ℓ
    q  = z^ℓ p + H V.

De la stânga, pozițiile 1,…,ℓ ale lui z^ℓ p au corelațiile g₁₋ℓ,…,g₀. Sunt egale cu gₙ₊ℓ,…,gₙ₊₁ deoarece v₀,…,vℓ₋₁ dispar. Prin simetria lui HV, sunt anulate de aceleași ecuații ca la dreapta. Pe pozițiile ℓ+1,…,ℓ+n ambele corelații sunt nule. Într-adevăr orice termen al lui V care trece de intervalul zero ajunge la un vⱼ cu j<ℓ. Pozițiile n+1+ℓ+i pentru i=0,…,ℓ dau exact sistemul triunghiular de mai sus. Normalizarea este păstrată deoarece V(1)=0. La ℓ>0, H₀=g₀/vℓ este nenul.

La retur, reflexia lui q se face față de lungimea nouă. Suma q+q* este z^ℓ V, cu ordin exact ℓ. Obțin V prin deplasare. Primele ℓ+1 poziții din q, corectate cu p₀=V₀ la poziția ℓ, dau H modulo z^(ℓ+1) printr-o împărțire triunghiulară. Simetria fixează ceilalți coeficienți. Din q+HV citesc p. Niciun istoric al alegerilor nu este necesar.

[Programul complet pe cuvinte](lookahead.py) compară cele două sensuri, reface momentele originale și verifică amprentele pentru ieșirea normalizată. [Rezultatele](../receipts/lookahead.json) disting lungimea unui salt de numărul intrărilor cu cel puțin un salt.

## Schimbarea de variabilă

Pun x=z/(1+z)², F=(p+zp*)/(1+z)ⁿ⁺¹ și G=(p+p*)/(1+z)ⁿ. Sunt polinoame în x. Se poate verifica prin inducție de la (1,0) prin actualizarea de mai jos. Orice H palindromic de lungime 2ℓ+1 se scrie unic

    H(z) = z^ℓ + Σᵢ₌₀…ℓ dᵢ zⁱ(1+z)^(2ℓ−2i).

Coeficienții de grade 0,…,ℓ formează un sistem triunghiular cu diagonală 1. Înlocuind q și q* în definiții obțin

    F' = d F + x^(ℓ+1) G
    G' = x^ℓ F.

La ℓ=0, d₀=1+t. La ℓ>0, d₀=H₀. Aceste formule elimină transformarea în autocorelații din calculul efectiv. [A doua derivare](RECIPROCAL.md) lucrează direct cu intrarea originală.

## Ieșirea

La n=2m scriu z⁻ᵐp=U(X)+zV₀(X) în baza 1,z peste corpul funcțiilor în X. Desfacerea este liniară și se face de la extremități spre centru. Atunci D=U+V₀ are D(0)=1, F=xᵐD(1/x), G=xᵐ⁻¹V₀(1/x). Pentru perechea normalizată prin scalări reciproce A,B din programul de control, D=A/A(0) și X V₀=A(0)B+B(0)A. Așadar X D' V₀ = A' B mod D. Pe suportul cu puncte distincte nenule, X D' V₀ este o unitate. Aplicarea funcției V₀↦1/(X D' V₀) mod D de două ori este identitatea. Cazul fără puncte are rândul al doilea gol.

[Comparația cu perechea canonică](mirror70.py) verifică exact coeficienții, inclusiv cazurile în care recurența exclusiv cu pași simpli se oprise prea devreme. Prețul unei inversări modulare fizice nu este inclus în calculul forfecărilor.
