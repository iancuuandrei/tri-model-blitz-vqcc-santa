<!-- SPDX-License-Identifier: Apache-2.0 -->
# Un singur locator și jumătate din momente pe toată durata extragerii

Acest proiect leagă [calculul amplitudinilor propus de Neon](../neon_residues/REPORT.md), [factorul pătratic propus de Neon](../neon_shared/REPORT.md) și [corecția prin inversul păstrat](QUAD.md). Rezultatul este o descompunere în care selecția ulterioară conversiei inițiale lucrează exclusiv pe locator. Testele folosesc o implementare clasică pentru operațiile lipsă. Prețurile de porți se referă doar la blocurile executate ca porți.

## 1. H și Fᵣ sunt exact operațiile rămase

**VERIFIED, algebră.** La r locuri active, k dintre ele reale, ținem r momente mici și coeficienții unui polinom monic cu r rădăcini numărate cu multiplicitate

    Dᵣ(X) = X^(r−k) ∏ₓ (X+x).

Termenul monic nu ocupă niciun fir. Conversia inițială H înlocuiește S₃₅…S₆₉ cu cei 35 de coeficienți ai lui D₃₅. În sens invers, din S₀…S₃₄ și D₃₅ obținem toate momentele lipsă prin recurența lui D₃₅. Zerourile suplimentare ale locatorului nu influențează relația. Astfel H este injectivă pe promisiune. [Referința CPU](locator.cpp) folosește H prin [reducere rațională](ALGEBRA.md), fără acces la poziții.

Operația Fᵣ primește doar Dᵣ și livrează în aceleași r cuvinte

    s=a+b,   p=ab,    C=Dᵣ₋₂,   unde Dᵣ = (X²+sX+p) C.

a și b sunt cele mai mici două rădăcini în ordine numerică, inclusiv multiplicitatea lui zero. Fᵣ este injectivă, deoarece produsul reface Dᵣ. Nu pretindem că înmulțirea elimină gratis ultimii doi coeficienți folosiți ca factori. Nici selectorul coerent, nici eliberarea spațiului la inversare nu sunt implementate. În test, căutarea clasică sare peste adresele mai mici sau egale cu ultima poziție reală deja produsă, dacă există. Începerea căutării de la zero dă aceleași poziții. Această accelerare a referinței nu dă nicio reducere în T.

## 2. Blocul de porți după Fᵣ

Pun m=r−2. Inputul este (S₀…Sₘ₊₁,s,p,C₀…Cₘ₋₁), adică 2r cuvinte. Outputul are tot 2r cuvinte, în ordinea (S′₀…S′ₘ₋₁,C₀…Cₘ₋₁,b,v,a,u).

### Două momente ponderate în m+1 produse

C anulează toate punctele rămase. Putem scrie direct peste Sₘ,Sₘ₊₁ valorile

    Tⱼ = Sₘ₊ⱼ + Σᵢ₌₀ᵐ⁻¹ Cᵢ Sᵢ₊ⱼ = u C(a) aʲ + v C(b) bʲ,   j=0,1.

Fie A=C+Xᵐ, E=∏ᵢ(X+αᵢ) pentru m puncte fixe distincte din subcorpul de ordin 64, Lᵢ baza de interpolare și ℒ(Xʲ)=Sⱼ. Pun bᵢ=A(αᵢ)ℒ(Lᵢ). Atunci

    ℒ(A)  = Σᵢ bᵢ
    ℒ(XA) = Aₘ₋₁ ℒ(E) + Σᵢ αᵢ bᵢ.

În a doua egalitate scăderea lui Aₘ₋₁E reduce gradul sub m și nu modifică evaluările. Prima operație adaugă produsul Aₘ₋₁ℒ(E) în Sₘ₊₁ pentru că acesta citește încă Sₘ. Restul nu mai citesc Sₘ. Fiecare produs bᵢ este distribuit ambelor ținte prin conjugări cu CX. Sunt 42(m+1) T. În [implementare](locator.py) verific tabelul tuturor coeficienților biliniari pentru fiecare m, ordinea citirilor și rezultatul pe starea întreagă.

### Factorul și cele două valori reale

Aplicăm [conversia](quad.py) asupra lui s,p,T₀,T₁, obținând pozițiile și valorile temporare uC(a),vC(b). Un punct real selectat nu se află între rădăcinile lui C. Pentru un slot nul, valoarea sa este zero indiferent dacă C(0) este zero. Împărțirea în loc cu invers totalizat este deci sigură pe toate cazurile, inclusiv două zerouri de umplere.

Urmează evaluarea prin împărțire sintetică a lui C la X+a, apoi a câtului A₁ la X+b. Registrele cele mai joase conțin C(a) și A₁(b). Identitatea C(b)=C(a)+(a+b)A₁(b) permite a doua împărțire de amplitudine. Se inversează toate modificările coeficienților lui C. Costul este 4(m−1) produse de corp și două transferuri de câte 117 T. La m=1 evaluările sunt XOR cu termenul constant al lui C.

### Actualizarea și închiderea recurenței

Adunăm uaʲ și vbʲ în cele m momente mici. Pentru m=33 reutilizăm programul de 1.164 T per nod al agentului. Pentru m≤31 folosim câte un produs pe exponent pozitiv din arborele binar. Pătrările repetate ale poziției sunt liniare. Ordinea adaugă biți de exponent strict crescători. Cum j≤30 are cel mult patru biți nenuli, orice drum până la frunză are cel mult trei cuvinte temporare. Produsele interne se rambursează prin semne HMR pe factori vii. La m=1 sunt necesare numai CX.

După aceasta avem exact starea (S′₀…S′ₘ₋₁,Dₘ) pentru pasul următor. După r=3 rămân S′₀ și D₁(X)=X+x. Coeficientul constant este chiar poziția, iar S′₀ este valoarea. O permutare fixă de fire încheie extragerea. Nu apelăm alte schimburi mici pe această cale.

## 3. Lățime și preț disjunct

Pe primele blocuri 840 de fire sunt ocupate și 36 sunt temporare. După șase sloturi împachetăm pozițiile în 16 grupe. După i poziții împachetate baza este de 855−3i fire. Vectorul de markeri plus biții păstrați și valorile au 750 de fire la fază. La fiecare pas, firele rezervate pozițiilor deja împachetate sunt inaccesibile blocului de aritmetică.

| VERIFIED, operații acoperite | Înainte, T | Înapoi, T |
|---|---:|---:|
| Contracțiile pentru T₀,T₁ | 12.852 | 12.852 |
| Conversiile ordonate | 4.896 | 4.913 |
| Evaluarea lui C și cele două transferuri | 49.674 | 49.674 |
| Actualizările pe m cuvinte | 22.488 | 22.488 |
| Blocuri pe 17 niveluri | 89.910 | 89.927 |
| Împachetarea | 861 | 861 |

Adăugăm o singură dată faza de 19.215 T deja verificată pe aceeași stare de 750 de fire în runda 2. Subtotalul este 200.774 T. Costul de la r=35, 9.654 T pe dus și 9.655 T pe retur după F₃₅, este deja inclus. Nu adăugăm și vechile actualizări de 9.216 T, transferurile ultimelor trei schimburi sau prețurile celorlalte două variante P și J.

**PROJECTED.** Pentru Q=876 și zero erori, toate operațiile H, F₃₅, F₃₃,…, F₃ și inversele lor trebuie să coste împreună mai puțin de 116.462,432078 T pentru a coborî sub 290 B. La Q=889 rămân sub 107.252,263129 T. Aceasta este condiția de competitivitate. Nu este încă o estimare de cost pentru aceste operații.

## 4. Ce putem testa separat

[Referința de nivel 35](complement.py) testează și o variantă care primește doar primele 37 de momente și C, fără s,p. Ea calculează patru contracții și folosește E₂ îngust. Costul pe sens ajunge la 10.841 T cu 876 de fire, comparativ cu 10.805 T la 877 în calculul inițial al agentului. În ambele variante [ieșirea comună](../receipts/complement.json) se extinde la aceleași 66 de momente reziduale și două perechi. Extinderea este numai o verificare clasică. Lanțul principal nu are nevoie de ea între pași.

**Decizie de cercetare.** Următorul experiment util primește exclusiv polinomul monic Dᵣ cu rădăcini simple nenule și eventual o putere a lui X. Trebuie să producă în loc C,s,p, să păstreze ordinea numerică a perechilor și să plătească faza la ștergerea deciziilor. Aceasta separă problema de toate valorile g. Măsurarea H rămâne obligatorie înainte de a atribui vreun scor.
