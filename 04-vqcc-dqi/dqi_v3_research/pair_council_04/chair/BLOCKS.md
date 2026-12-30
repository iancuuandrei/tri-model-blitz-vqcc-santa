<!-- SPDX-License-Identifier: Apache-2.0 -->
# Refacerea polinomului pe blocuri cu lățime variabilă

**Origine.** [Neon](../neon_partition/REPORT.md) a realizat o reînmulțire pe trei coeficienți cu un singur cuvânt temporar. Am generalizat interpolarea la lungimi alese după spațiul disponibil, am introdus o ordine de plată HMR pentru blocurile mai lungi și am reutilizat această operație pentru a reface C după [restul comun](REMAINDER.md). [Codul nou](wide4.py) generează și testează matricile de interpolare proprii, în baza fixă a câmpului.

## Aceeași transformare cu două intrări diferite

Pentru n coeficienți variabili ai unui polinom monic B, intrarea este un tablou de n+2 cuvinte

    W = [L₀,L₁,B₀,…,Bₙ₋₁].

Rezultatul este polinomul L₀+L₁X+(X²+sX+p)B(X), fără termenul monic. La refacerea lui D, L₀=L₁=0 și B=C. La refacerea lui C, primele două cuvinte sunt restul liniar, iar B este câtul de grad m−2. Al doilea caz folosește ținte inițiale arbitrare. Niciuna nu este presupusă zero.

## Interpolarea

Împărțim coeficienții variabili ai lui B în grupuri de b elemente consecutive, începând de la termenul constant. La poziția j, notăm Uᵢ=W[j+2+i] pentru 0≤i<b și U(X)=ΣUᵢXⁱ. Avem de adunat coeficienții Z₀…Z_b ai lui Z=(p+sX)U în W[j]…W[j+b].

Alegem b puncte fixe distincte α în subcorpul de ordin 64. Dacă E este produsul factorilor X+α, iar Lα sunt polinoamele de interpolare aferente,

    Z = Σα (p+αs) U(α) Lα + s U_b₋₁ E.

Ultimul termen folosește coeficientul dominant. Sunt b+1 produse, fiecare cu 42 CCX. Toate transformările de bază sunt conjugări prin CX. Codul verifică independent cele două rânduri ale produsului pentru fiecare dintre cei b vectori de bază, inclusiv la blocul final mai scurt.

## Cum se plătesc măsurătorile

Primele două destinații W[j], W[j+1] sunt disjuncte de toate sursele.

- La b=1 nu există suprapunere.
- La b=2 produsul dominant intră la sfârșit direct în U₀. El citește U₁.
- La b=3 depunem la sfârșit Z₃=sU₂ direct în U₁. Un singur temporar conține Z₂=sU₁+pU₂ în termenii inițiali. După actualizare, U₁′=U₁+sU₂ și Z₂=sU₁′+(p+s²)U₂. Ridicarea la pătrat este liniară pe biți. Depunem Z₂ în U₀, apoi plătim semnul fiecărui bit măsurat prin CZ pe factorii încă vii.
- La b≥4 ținem separat Z₂…Z_b în b−1 cuvinte. Pentru i=2,…,b în ordine crescătoare, depunem Zᵢ în Uᵢ₋₂. Sursele Uᵢ₋₁ și, când i<b, Uᵢ sunt încă intacte. Așadar HMR se rambursează imediat prin expresia sUᵢ₋₁+pUᵢ. La i=b există numai primul produs. Nu extrapolăm artificiul de la b=3 la blocurile mari.

La capăt, coeficientul monic implicit din B produce două adunări liniare p,s. Blocurile se procesează în ordine crescătoare. Destinațiile deja modificate nu sunt citite ca surse în blocuri viitoare.

## Adaptarea la lățime

Pentru r=m+2 și i=35−r, starea vie are L=840 de biți dacă i<6, apoi L=855−3i. Punem A=⌊(876−L)/12⌋. Dacă după rezervarea operanzilor rămân w cuvinte temporare, alegem b maxim egal cu max(3,w+1), trunchiat la câți coeficienți mai sunt de procesat.

| Utilizare | Coeficienți variabili | Cuvinte temporare disponibile |
|---|---:|---:|
| Refacerea locatorului, s,p încă vii separat | m | A−2 |
| Refacerea lui C pe dus, p calculat din a,b | m−2 | A−1 |
| Refacerea lui C la retur, s,p în starea activă | m−2 | A |

La m=1, C se evaluează direct cu XOR, fără împărțire secundară. La m>1, prețul unei reînmulțiri cu n coeficienți variabili este 42·(n+⌈n/b⌉). La r=35, cele trei limite sunt 3, 3 și 4. Valorile mai mari devin disponibile numai după împachetarea efectivă a pozițiilor.

| Module în ambele sensuri | Blocuri de două, T | Blocuri variabile, T |
|---|---:|---:|
| Împărțirea inițială a lui D, 16 niveluri | 17.136 | 17.136 |
| Refacerea lui D, 16 niveluri | 19.152 | 15.792 |
| Evaluarea lui C și scalările, 17 niveluri | 79.188 | 73.518 |

Diferența este de 9.030 T pe aceeași interfață, din care 3.360 T la refacerea lui D și 5.670 T la evaluările cofactorului. Prețurile Neon pentru 17 împărțiri nu se adună la aceste poziții. F₃ este deja integral înregistrat separat. [Registrul execuției](../receipts/chain_wide.json) prezintă nivelurile în ambele sensuri, lățimile și numărul de măsurători.
