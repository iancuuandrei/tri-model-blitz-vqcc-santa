<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_stream · Cât trecut trebuie să traverseze o tăietură

**Verdict.** Un generator autonom cu cele două cuvinte libere nu ajunge nici pentru două legături consecutive. Limita se aplică la fiecare grad inițial impar între 5 și 25, chiar pe trasee admisibile fără salturi. Disting două moduri de a partaja calculul. În ambele ofer gratuit primii doi coeficienți din fiecare numitor, adică J = (A₀,A₁,B₀,B₁).

| Informația necesară în plus față de J | 7→11 | 7→13 | 11→29 | 17→29 |
|---|---:|---:|---:|---:|
| Rezumat fixat înainte de bloc, apoi tot blocul brut vizibil | 59 biți | 119 | 215 | **347** |
| Transport succesiv, chiar cu toți f din bloc furnizați | 29 biți | 66 | **209** | 135 |

În primul model rezumatul poate fi orice funcție a trecutului, inclusiv produsul unor calcule făcute când momentele și f erau vii. După tăietură, algoritmul generează f la timpul lor și nu mai primește informație din rândurile vechi. În al doilea model număr împreună rezumatul și toți biții primiți ulterior din trecut, inclusiv orice acces la alți coeficienți din A sau B. Momentul brut corespunzător fiecărei corecții poate fi folosit după producerea ei. Limita acoperă și un bloc reversibil dacă, pentru transcriptul fixat și ieșirile cunoscute, starea privată finală permite recuperarea blocului brut. În acest caz se numără starea finală în locul celei inițiale.

Cu 24 de biți transportați la fiecare tăietură, un program cu citiri programate fix în al doilea model mai cere **cel puțin 202 biți** de acces la trecut. Ferestrele disjuncte 7→13 și 13→29 cer 66−24 și 184−24. La citiri întregi rezultă 4+14 = **18 cuvinte**. Acest calcul lasă ultimele trei legături fără taxă. Un singur cuvânt recitit la fiecare legătură este insuficient.

## Identitatea pentru un bloc

Luăm m→b, h=b−m, L=2h, T = S[2m:2b]. Notăm prin V/A convergenta după m pași și prin G=U/F convergenta izolată a multiplicatorilor următori, modulo zᴸ. Dacă W este numărătorul anterior, atunci VB+WA=z^(2m−2). Convergenta nouă este (VF+z²WU)/(AF+z²BU). Adunând V/A și eliminând primele 2m poziții obținem pentru trecutul u

    Tᵤ(G) = rᵤ + G / (A² + z²ABG) mod zᴸ
    rᵤ = [V/A]_(2m,L).

G determină toți f din bloc, extrăgând repetat primele două poziții din 1/G. Pentru un trecut fix aplicația G→T este injectivă. Diferența între două ieșiri este diferența intrărilor împărțită la (A+z²BG)(A+z²BG′), o unitate. V și G apar numai în demonstrație și în testul cu referință.

J se actualizează din f modulo z². Împreună determină X pe fiecare legătură. Dacă C=fA+z²B, prima pereche este f/C₀². Pentru a doua pereche avem H[2:4] = H_urm[0:2] + (C₁/C₀)² H[0:2]. Apoi X[2:4] = H[2:4] + [AB]_(0,2) X₀². Astfel orice generator de δ reconstituie T=X+δ, în ordine.

## Câte intrări legale folosim

Pun q=4096. Există W=binom(4095,35)·4095³⁵ alegeri cu 35 de poziții și ponderi nenule. Pentru suport fix, determinantul Hankel de ordin i este o sumă de monoame distincte în ponderi cu coeficienți Vandermonde la pătrat. Cel de ordin 35 este nenul, iar la i mai mic fracția de zerouri este cel mult i/4095 prin limita de grad pe grila ponderilor. Pivoții nenuli dau trasee ordinare, deci rămân cel puțin P=W·3500/4095 alegeri.

Pentru n=2b, dacă două suporturi au împreună cel puțin n noduri, egalitatea prefixelor dă n ecuații independente. Alegem n coloane Vandermonde independente. După fixarea celorlalte 70−n ponderi nenule, cele n ponderi rămase au cel mult o soluție. Cu mai puțin de n noduri în reuniune rămâne doar diagonala. Numărul perechilor este deci cel mult W+W²/4095ⁿ. Cauchy–Schwarz dă cel puțin N = ⌈P²/(W+W²/4095ⁿ)⌉ prefixe distincte, fiecare extensibil la 35 de pași ordinari.

## 1. Rezumat fix, cu tot T disponibil

Cu Q=qᴸ și R=Q/2+Q/q, cel puțin M=⌈(N−q^(2m)R)/(Q−R)⌉ istorii au peste R continuări T. Două asemenea istorii cu același J și același rezumat împart peste 2Q/q valori T. Pe fiecare T comun se obțin aceiași f, fiindcă T și δ determină X și H și apoi f succesiv. Rezultă peste 2Q/q valori G distincte cu Tᵤ(G)=Tᵥ(G).

După eliminarea numitorilor obținem un polinom de grad cel mult doi în G modulo zᴸ. Dacă ar avea vreun coeficient nenul, prima putere a lui z cu contribuție nenulă ar restrânge G₀ la cel mult două valori. Prin urmare toți coeficienții se anulează. Termenul liber impune rᵤ=rᵥ, apoi coeficienții lui G și G² impun egalitatea lui A² și z²AB modulo zᴸ. Astfel A′=A+zʰα și B′=B+zʰβ. Pentru d=m−h≥0 avem deg α≤d, deg β≤d−1 și

    α (B/A) + β = 0 mod z^(h−2).

Seria B/A are fracția continuă dată de f în ordine inversă prin simetria continuantului. Toți minorii Hankel principali de colț până la m sunt nenuli, deoarece multiplicatorii inversați păstrează termenii liberi nenuli. Primele min(d,h−2) ecuații fixează coeficienți din β. Celelalte dau rânduri Hankel independente pe α în ordine inversă, până la d+1 rânduri. Dimensiunea nucleului este k=max(0,2m+3−3h), inclusiv pentru d<0 când ambele diferențe sunt zero. Un rezumat și J acoperă cel mult qᵏ istorii dintre cele M. Trebuie deci cel puțin ⌈log₂(M/q^(4+k))⌉ biți când M>0. La 17→29 rămâne o singură dimensiune, iar limita este 347 biți.

## 2. Transport cu citiri succesive

Grupăm prefixele după (J,G,T). Dacă există cel mult C perechi ordonate cu aceeași cheie, sunt cel puțin N²/C chei distincte. J și G au cel mult q^(4+L) valori împreună. Un transcript de s biți, împreună cu J și G, determină T prin recuperarea succesivă descrisă mai sus. Rezultă 2ˢ ≥ N²/(C q^(4+L)).

**Parteneri.** Pentru A fix și B fix până la gradul m−2, există cel mult D=(m²+1)/2 alegeri ale ultimului coeficient al lui B. Într-adevăr, pentru determinanții Hankel Δᵢ ai lui B/A, Δ₀=1, pivotul Δᵢ₊₁/Δᵢ este 1/(dᵢdᵢ₊₁), unde dᵢ sunt termenii liberi ai numitorilor în ordinea inversă. Aceasta rezultă prin ortogonalizarea monică a puterilor, cu norma egală cu prima discrepanță X₀. Din d₀=1, dₘ=A₀ și m impar obținem

    A₀ Δₘ ∏(Δᵢ² pentru i impar < m) = ∏(Δᵢ² pentru i par < m).

În coeficientul necunoscut, deg Δᵢ≤i, iar deg Δₘ=m deoarece matricea termenilor liniari este antitriunghiulară cu antidiagonala 1/A₀. Dacă există o soluție ordinară, niciun factor nu este polinomul zero. Gradele celor două părți au parități opuse, deci relația este netrivială, de grad cel mult D. Cum A,B recuperează unic pașii prin împărțire inversă, fixarea a p coeficienți inițiali din A și l≤m−1 din B lasă cel mult D q^(2m−p−l) istorii.

**Continuări comune.** Notăm w=ord(A+A′), t=ord(B+B′), ambele ≥2, ord(0)=∞. Dacă G₀ este o soluție, scriem G=G₀+Y, E=A+z²BG₀ și analog E′. Identitatea diferențelor dă

    Y [(E+E′)² + z²(BE+B′E′)Y] = 0 mod zᴸ.

Pentru Y(a+bY)=0, cu ordine i,j ale lui a,b, sunt cel mult min(qᴸ, 2 q^min(i,⌊(L+j)/2⌋)) soluții. Fără anulare trebuie ord Y≥max(L−i,⌈(L−j)/2⌉). La anulare în afara acestei clase, ord Y=i−j și Y=a/b mod z^(L−i), cu i<(L+j)/2.

- Dacă w<t+2, i=2w. Fixăm p=w, l=max(2,w−1) și folosim cel mult min(qᴸ,2q^(2w)) continuări, pentru fiecare w de la 2 la m.
- Dacă w≥t+2 și t finit, j=t+2. Fixăm p=t+2, l=t și folosim cel mult min(qᴸ,2q^⌊(L+t+2)/2⌋) continuări, pentru t de la 2 la m−1.

În C adunăm produsele dintre parteneri și continuări pentru cel mult q^(2m) istorii, plus diagonala q^(2m+L). [Programul](check.py) calculează toate limitele cu întregi. O limită zero în [recipisă](receipt.json) este neconcludentă.

## Verificare și limită

Pe 103.078 probe s-au verificat la nivel de cuvinte 1.606.384 ferestre active, 145.942 ferestre inactive păstrate și 1.506.721 recuperări din J și doi multiplicatori. Identitatea de bloc a trecut pe 101.995, 88.732, 88.732 și 2.794 trasee pentru 7→17, 11→29, 17→29 și 29→35. Ferestrele se suprapun. Pe 64 de trasee s-au verificat 14.144 pivoți inversați și 832 de normalizări. Zero diferențe. Aceste teste folosesc referința, inclusiv momente consumate pentru comparație. După corectarea numărării ponderilor nenule am recalculat limitele întregi și am păstrat verificările pe bandă, cu amprentele confirmate.

Rămân deschise codificarea comună a trecutului cu T înainte de tăietură, circuitele cu acces direct la ambii numitori și costul produselor ori al refacerii coeficienților. Biții de informație nu dau un tarif T. Limita nu tranșează 5→7 izolat. Păstrez registrul de costuri. Nu am evaluat Q, numărul de porți T sau economia netă. Decizia este build=false. Singurul scor certificat rămâne #76, 306,231705418 B.
