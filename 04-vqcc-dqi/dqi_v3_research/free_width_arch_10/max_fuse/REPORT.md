<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru pivoți succesivi în nucleul dual

**VERIFIED, porți.** Pentru toți pașii activi de un grad și orice oprire la un monom, nucleul costă **46.668 T pe sens** cu refacerea completă a numitorului. Am legat direct pregătirea, nucleul și ieșirea din runda 09. Traseul de la `(D*,P*)` la `(D*,K)` și returul costă **111.384 T** la **888 Q**. Proba de fază este externă tarifului. Sunt 852 de fire de date.

Aceeași succesiune de porți a trecut pe 102.044 de cazuri ponderate, 54 dirijate și 14 istorice. Alte 966 de cazuri de referință au salturi mai lungi și au trecut numai pe cuvinte. Testul suplimentar al porților are 4.419 coloane, inclusiv toate cele 18 opriri și cele 4.095 de scări nenule. Am verificat individual 1.502.087.100 de perechi semn HMR–intrare. Am găsit zero erori de valoare, fază sau curățare în domeniul testat.

## De la seria duală la eliminarea simetrică

Pentru fiecare dintre intrările J folosesc matricea H(B,C) a coeficienților în X,Y ai lui (B(X)C(Y)+C(X)B(Y))/(X+Y). Dacă x=H(B,1)y, rezultă revₙ₋₁ x = (revₙ B)y mod zⁿ. Descompunerea H(B,C) = C(X)H(B,1)+B(X)H(C,1) ca polinoame arată că H(B,C)y=J implică Cx=J mod B. Alegerea primelor s poziții din y nule impune deg x<n−s. Astfel obțin direct seria cerută pentru fiecare rând.

Din B=qC+R rezultă

    H(B,C) = H(C,R) + C(X) C(Y) (q(X)+q(Y))/(X+Y).

La un pas de un grad, coloanele 1,…,Xⁿ⁻²,C dau schimbarea de bază M și H(B,C) = M diag(H(C,R),q₁) Mᵀ, unde q₁ este coeficientul lui X din câtul local. Coborârea aplică M⁻¹, diagonala împarte cifra salvată la q₁, iar urcarea aplică M⁻ᵀ. Returul folosește Mᵀ, înmulțirea cu q₁ și M.

## Pasul fuzionat

Notăm R₀=B, R₁=C=A mod B și Rᵢ₋₁=qᵢRᵢ+Rᵢ₊₁ în caracteristica doi. Pentru deg R₀=n și patru coborâri ordinare punem m=n−4. Pentru fiecare intrare, împărțirile succesive produc scalarii a,b,c,d, în ordine descrescătoare. Pentru calculul cifrelor este suficient să actualizez pozițiile de la m în sus. Suma care trebuie adăugată pe cele m poziții joase este

    a R₁ + b R₂ + c R₃ + d R₄ = (q₂ a + b + d) R₂ + (a + c + q₃ d) R₃.

Aplic două convoluții trunchiate pentru fiecare rând. Fiecare cere m+1 produse prin interpolare. Cele patru produse din coeficienții parantezelor sunt plătite. La urcare transpun exact aceeași hartă în variabilele a,b,c,d. Pentru fiecare rest R, cele două forme sunt ⟨R,y⟩ și ⟨XR,y⟩, trunchiate la m. Măsurarea registrelor temporare de câte 12 biți își plătește semnele direct din factorii disponibili.

La pasul 3 calculez din R₄ numai coeficientul m și păstrez R₂ sub m. După scalarea celui de-al patrulea cap pot folosi încă R₂ și R₃ simultan, apoi termin R₄. La urcare refac întâi porțiunea joasă din R₂. Această separare costă un produs suplimentar pe traversare. Cele două cifre ale fiecărui q ocupă chiar locurile eliberate de numitor.

Dacă C=0, primul rând este λXⁿ și ambele resturi de date sunt nule. Mut λ pe poziția conducătoare a rândului al doilea. Ies un cât nul, un rest nul și λXⁿ⁻¹. Cifra conducătoare nulă a câtului permite inversarea mutării și înlocuirea temporară a divizorului diagonal cu 1. Nu se furnizează gradul de oprire. Dacă un bloc cuprinde oprirea, monomii introduși au toate pozițiile sub m nule. Pentru C nenul cu grad sub n−1 această regulă nu este o împărțire corectă.

## Contabilitate măsurată

| Operații într-un sens | T |
|---|---:|
| A → C și C → A | 1.716 |
| Numitor la coborâre, cu marcaje, inversă, capete și coadă | 10.880 |
| Cele două rânduri la coborâre, direct și fuzionat | 9.828 |
| Diagonală, ambele rânduri | 3.536 |
| Numitor la urcare, cu toate mutațiile refăcute | 10.880 |
| Cele două rânduri la urcare, transpus | 9.828 |
| **Nucleu** | **46.668** |
| Cadrele exterioare | 9.024 |

Pentru m egal cu 13, 9 și 5 economisesc 2(4m−2(m+1)−4)−1 produse pe traversare, adică 39, 23 și respectiv 7. Pentru ultimele cinci grade folosesc pași individuali. În controlul pe aceleași intrări, cu toți cei 17 pași separați, nucleul măsoară 52.464 T pe sens la 877 Q. Diferența locală este **11.592 T dus-întors**. În modelul anterior cu pragul de 816 produse înaintea costului capetelor, actualizările celor două rânduri, inclusiv formarea parantezelor, consumă 400 de produse, iar cozile numitorului 308, cu refacere. Restul taxelor apar în tabel.

## Limita pentru o singură convoluție

La pivot obișnuit, cele patru cifre pot produce doi multiplicatori liniari arbitrari, deoarece coeficienții conducători ai lui q₂ și q₃ sunt nenuli. Pentru un rând separat, tensorul generic trunchiat are rang exact 2m+2 la lungimile folosite. Notăm cu S deplasarea nilpotentă. Secțiunile în resturile joase sunt matricele [u,Su,v,Sv], un spațiu de dimensiune 2m. Dacă 2m+1 matrice de rang unu l-ar acoperi, imaginile lor prin [x,y,z,w] ↦ (y+Sx,w+Sz) ar încăpea într-o dreaptă.

Dacă perechea directoare a dreptei are componente dependente, o combinație nenulă a perechilor de coloane ar trebui să fie [t,St] la fiecare generator. Rangul unu impune t în ker S, imposibil pentru toate u,v. Dacă cele două componente sunt independente, orice generator cu imagine nenulă are direcția coloanelor în planul lor. Ceilalți au direcția în ker S. Aceste spații generează cel mult trei dimensiuni, iar m≥5. Acest argument se aplică și transpusei.

**Chiar și partajând produsele celor două rânduri**, limita inferioară este 3m în modelul biliniar generic. Fixez la zero cifrele exterioare a,d în ambele rânduri. Aleg drept coeficienți constanți matricea `[[p,q],[r,p]]`. În spațiul V cu baza p,q,r, înlocuiesc fiecare coeficient h cu operatorul u ↦ h∧u de la V la Λ²V. Un produs biliniar între o formă în p,q,r și una în datele joase contribuie cu rang cel mult 2. Pentru fiecare poziție, harta

    (u,v) ↦ (p∧u + q∧v, r∧u + p∧v)

are rang 6. Anularea primei componente impune u=αp+βq, v=βp+γq, iar a doua impune α=β=γ=0. Pe m poziții, 6m/2 > 2(m+1). Prin transpunerea tensorului aceeași limită ține pentru cele două rânduri la urcare.

Dacă includ și actualizarea amânată a numitorului la coborâre, fixez coeficientul lui X din q₃ la 1 și scot termenii liniari cunoscuți. Rămâne matricea `[[p,q],[r,t],[0,h]]` cu h termenul constant al lui q₃. În dimensiune 5 folosesc acum Λ³V → Λ⁴V. Un produs contribuie cu rang cel mult 4. Fiecare poziție dă rang 14 din 15. Într-adevăr, nucleul stâng cere p∧u+r∧v=0 și q∧u+t∧v+h∧w=0. Prima ecuație pune u,v în planul p,r, a doua forțează u=v=0 și lasă w multiplu de h. Rezultă cel puțin ⌈14m/4⌉ produse. Limitele presupun operanzi independenți în acest strat și nu exclud alte coordonate sau circuite pe biți.

## Salturi arbitrare și reproducere

Pe cuvinte, pentru un salt k=n−e, cu e=deg C, folosesc baza 1,…,Xᵉ⁻¹,C,…,Xᵏ⁻¹C. Blocul de jos este cel pentru C,R, iar blocul nou are intrările qᵢ₊ⱼ₊₁, nule peste gradul k. Inversarea ordinii coloanelor îl face triunghiular. Pentru a aduna corecțiile joase într-un bloc, rescriu Bp+Cr+Cf pe perechea C,R. Noii multiplicatori sunt (qp+r+f,p), unde f este câtul curent al rândului. Apoi aplic două convoluții cu perechea finală. Urcarea citește din numitor k−1 zerouri urmate de câtul cu prima cifră nenulă și transpune recurența. Aceste temporare pe cuvinte nu au un cost fizic măsurat.

Toate cele 103.078 de cazuri refac numitorul și `P*` și coincid cu amprentele pentru L și `(D*,K)`. Cele 356 de salturi de două grade din lotul ponderat și salturile până la 15 din cel dirijat sunt incluse aici. În probele sintetice am acoperit toate salturile 1…17. Fișierul cu L este citit numai pentru comparație.

**PROJECTED.** Dacă păstrăm scanarea din referință și tariful acestui nucleu, rămân strict sub 46.467,425 T pentru toate celelalte operații lipsă la 285 B. Lipsesc tratarea coerentă a salturilor peste un grad, pregătirea benzii și integrarea completă cu scanarea. Nu revendic scor sau economie netă.

Reproducere în directorul alocat, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`. Vârful RSS a fost de 124.317.696 de octeți. [Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Simulatorul, aritmetica de corp și cadrele exterioare provin din experimentele Apache-2.0 importate prin dual35 și dual_frame35.

