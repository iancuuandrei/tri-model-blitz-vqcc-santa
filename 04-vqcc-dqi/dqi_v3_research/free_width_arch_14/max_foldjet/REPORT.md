<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru reduceri direct în banda mixtă R13

**VERIFIED pe cuvinte.** Din 70 de momente obțin exact `(S₀,S₁,q₂,…,q₃₄)`, cu indicii de la zero. Cele 103.732 de intrări au revenit integral din această bandă, fără lungime, pivoți sau istoric furnizat. Amprentele SHA-256 coincid exact cu intrările fizice R13 pentru [102.944 de cazuri mixte](../../free_width_arch_13/receipts/mixed.json) și [102.400 de cazuri ponderate](../../free_width_arch_13/receipts/mixed_dense.json).

**PROJECTED.** Am eliminat registrele lungi pentru Z, normalizare, inversă și revenirea la scară. În modelul de 42 T pentru maximum 12 dimensiuni binare noi, pregătirea și retragerea vizibilă a prefixului la fiecare grupă impun **95.928 T** dus-întors la 877 Q, peste plafonul de 89.964 T. Costul fizic rămâne necunoscut. `build=false`, `net_saving=null`.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json)

## Scrierea directă

Folosesc q = X²+X+2048, t = (X+θ)/(X+θ̄), S = H(X(t))/(1+t) din [R13](../../free_width_arch_13/chair/TAPE.md). Pentru primele trei cifre simple din [R12](../../free_width_arch_12/max_quads/REPORT.md), dᵢ = uᵢ+ūᵢt, G = d₁d₂+t și F = d₃G+td₁. Scriu S = L+t³P, cu L de grad sub trei.

    a = tG             b = (tG L) div t³
    c = F              d = (F L) div t³
    W = aP+b           Z = cP+d            ad+bc = 1

Termenii coloanei inferioare au grad sub trei și dispar din câturi. Când Z este unitate, caut U = W/Z. Din determinant, cU+a = 1/Z. Pun z = Z₀, r = Z/z și înscriu direct pe pozițiile lui P

    T = (P + ac P² + bd)/z² = U r².
    T₀ = 1/(c₀z),     r = zc T + za r².

Prima formulă vine din WZ. Cum a₀=0, fiecare Tᵢ cu i>0 depinde de Pᵢ cu diagonală 1/z² și de poziții inferioare. Parcurg descrescător. Inversa citește z = 1/(c₀T₀), P₀ = (z+d₀)/c₀ și continuă crescător. La precizia n sunt necesari doar K = ⌊(n−1)/2⌋ factori.

    1/r = ∏ (1+λⱼ tʲ) mod t^(K+1),
    U   = T ∏ (1+λⱼ² t^(2j)) mod tⁿ,       1 ≤ j ≤ K.

Pentru λⱼ transform prefixul 1…j al lui T în loc. Calculez zc T, apoi propag crescător pătratele din za r². În reziduul r elimin termenul i prin înmulțire cu 1+λᵢtⁱ, unde λᵢ este termenul i curent. Păstrez λᵢ în poziția anulată. Ambele transformări sunt triunghiulare inversabile. Aplic factorii de la j mare la mic. Scrierile încep la 2j, deci pot recalcula același λⱼ pentru ștergere. La retur inversez ordinea și împart crescător.

## O poziție comună

Pentru o grupă l…h cu 2l>h, prefixul 1…h rămâne fix. Îl convertesc o dată în λ. Pentru fiecare j aplic întâi deplasarea pe sursele de după h. Restaurarea temporară a primelor min(h,n−1−2j) poziții ajunge pentru contribuțiile din prefix. Copiez pivotul dacă propria poziție intră în restaurare și îl șterg la refacerea prefixului.

**Permit și 2l=h.** Singura scriere suprapusă este ΔTₕ = λₗ² T₀. Coordonata λₕ depinde de Tₕ cu diagonală zc₀. Cum zc₀T₀=1, schimbarea cerută este exact **λₕ ← λₕ + λₗ²**, liniară pe biți. O fac ultima la dus și prima la retur.

Minimizez C(l−1)+max(0,2(n−2l)−3) pentru ⌈h/2⌉≤l≤h, cu C(0)=0. Termenul plătește numai rangul celor n−2l poziții modificate în modelul de 42 T. La n=32 obțin [15,15], [7,14], [3,6], [1,2].

## Salturi și validare

Testez pe rând coeficienții numitorului. La e=ord Z pozitiv anulez prin XOR prefixul R = d/c mod tᵉ. Pentru P=R+tᵉX aplic pe X matricea (tᵉa, b+aR, c, (d+cR)/tᵉ), tot de determinant unu. Dacă întregul numitor disponibil este zero, închei după trei cifre. Când primele trei nu sunt toate simple, aplic un singur pas cu matricea (0,1,1,0) după zerourile inițiale.

Las e zerouri, convertesc primele e+1 valori din U la baza q de grad declarat 2e+1 și adun completarea conjugată la coadă. La începuturile excepționale refac cele două valori inițiale prin inversa [perechii R13](../../free_width_arch_13/chair/CONTROLS.md). La retur citesc granițele din bandă.

- Amprentele benzii q coincid cu [R13](../../free_width_arch_13/receipts/odd.json) pe 102.400 de cazuri ponderate, 664 dirijate, 14 istorice, 648 sintetice cu salturi impare 1…35 și [șase cazuri independente](../../free_width_arch_13/receipts/distribution.json).
- Pe loturi, simulatorul evaluează prefixele în comun și extrage independent factorii la retur din z(cU+a) la precizie K+1. Pe 1.856 de intrări ponderate regulate de la indicele 99.582 am executat ambele programe explicite și am regăsit la retur toate cele 338, respectiv 337 de stări. Programul grupat trece și pe cele șase cazuri independente și 16 probe locale la fiecare precizie 1…35.

## Contor și tăieturi la 877 Q

Pentru n=32,28,…,4 număr numai etajele factorilor cu za și zc disponibile. E este un produs pe 24 de biți. Pătrările sunt liniare. Pentru fiecare traversare a prefixului de lungime j adun 1+min(i,3), max(0,min(3,j−2i)) și max(0,j−2i) produse pentru i=1…j, în ordinea primelor trei coloane. Inversa diagonalei este deja T₀.

| Pe sens | zc | za | Eliminări | Deplasări | Total E |
|---|---:|---:|---:|---:|---:|
| Pivot cu recalculare | 5.216 | 1.372 | 2.352 | 744 | 9.684 |
| 21 de grupe, 13 suprapuneri | 3.012 | 750 | 1.262 | 731 | 5.755 |

În a doua linie copiez și șterg 43 de pivoți pe rând, cu 24 de fire temporare. Nu am încadrat fizic restul controalelor în cele 13 fire rămase.

Rangul [1,X] este 841 la fiecare tăietură X pe eșantionul regulat. Pentru X→Y calculez b = max(0,rang[1,X,Y]−841−37), acordând toate firele libere la fiecare intrare. Cu valori deterministe pe fire și fără memorie clasică suplimentară dependentă de date, un CCX adaugă cel mult o dimensiune binară. Însumez b în primul model și 42⌈b/12⌉ în al doilea.

| Tăieturi păstrate în conversie, dus și retur | Biți, minim T | Model R12, minim T |
|---|---:|---:|
| Pivot cu recalculare, toate stările listate | 91.734 | 323.148 |
| Program grupat, toate stările listate | 65.322 | 230.412 |
| Intrarea și ieșirea din fiecare prefix plus granițele grupelor | 27.268 | **95.928** |
| Doar începutul prefixelor în λ și granițele de patru cifre | 21.684 | **76.104** |
| Numai T și rezultatele grupelor cu suprapunere | 19.236 | **67.536** |
| Numai granițele după patru cifre și finalul | 7.446 | 26.124 |

Limita de 76.104 T depășește ținta de 73.593 T. Cea de 67.536 T ascunde pregătirea și ștergerea tuturor prefixelor. Pentru a o exploata trebuie aplicat produsul grupei fără a expune acele stări.

[Traseul R13](../../free_width_arch_13/RESULTS.md) de 237.463 T începe la această interfață. Rămân netarifate selecția coerentă, matricile de control, curățarea fizică, semnele HMR și excepțiile terminale. Reproducere cu prefixul CPU prescris și `python -I -B ..\guard.py check.py`. Aritmetica și hărțile de citire provin din [fold.py](../../free_width_arch_11/chair/fold.py).
