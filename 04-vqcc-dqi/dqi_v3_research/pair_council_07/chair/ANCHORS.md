<!-- SPDX-License-Identifier: Apache-2.0 -->
# Aceeași pondere pentru H, proiecția pe nouă biți și fază

## 1. Opt restricții finite

Punem M(X)=X⁸+X+3331, în baza polinomială 0x1053. Identitatea Y=X⁸+X din [proiecția directă](DIRECT.md) implică faptul că M este constant pe fiecare prefix de nouă biți. X²+X=T dă X⁸+X=T⁴+T²+T. Am verificat pe toate cele 4.096 de elemente că

    M(X)=∏ (X²+X+b),     b∈{2048,2985,3246,3847}.

Fiecare b are urmă absolută unu. Toți factorii sunt ireductibili și distincți, iar M(x) nu se anulează nici la zero. Se poate lucra cu ponderile gₓM(x) chiar dacă se schimbă baza de coordonate la jumătatea calculului.

Pentru R(X)=N/D=Σ Sᵢ X^(−1−i), scriem

    M R = E + N_M/D
    E=Σ_{j=0}^7 Sⱼ X^(7−j)+S₀,      N_M ≡ E D mod M
    Tᵢ=Sᵢ₊₈+Sᵢ₊₁+3331 Sᵢ.

În particular N_M are reziduurile gₓM(x). Pe S complet sunt disponibile primele 62 de cuvinte T. Transformarea S→(S₀…S₇,T₀…T₆₁) este triunghiulară, reversibilă pe orice intrare și folosește 6.076 CX, fără T. E este o simplă permutare și o adunare în aceste opt cuvinte. [Circuitul](shift_moments.py) verifică și inversa.

## 2. H în 62 de pași și patru actualizări pătratice

**VERIFIED, cuvinte.** [close.cpp](close.cpp) prelucrează cele 62 de momente și cele patru resturi ale lui E. Pentru a înțelege prima parte, scriem z=1/X și t(z)=Σ Tᵢ zⁱ. După l simboluri avem două rânduri A și B de perechi (d,n) cu dt+n=0 mod zˡ. Gradul ponderat al unui rând este max(deg d,1+deg n). Gradele a,b însumează l+1. Rândurile se inițializează cu (1,0) și (0,1). Primul numitor are constanta 1, al doilea are constanta 0. Determinantul zˡ impune discrepanța 1 la B.

Punem h=[zˡ] (A_d t+A_n). Dacă h≠0 și a<b, noile rânduri sunt A+hB și zA/h. Altfel sunt A+hB și zB. Actualizările păstrează normalizarea și cresc cu exact unu suma gradelor. La citire inversă a pachetului brut se calculează succesiv Tₗ=h+[zˡ] (A_d t_<ₗ+A_n), apoi se reface aceeași actualizare. Cele 62 de cuvinte h plus opt cuvinte E ocupă 840 de biți. Matricile de lucru din calculul clasic nu sunt incluse.

La l=62 trecem fiecare rând de grad a la X prin D_A=Xᵃd_A(1/X), N_A=X^(a−1)n_A(1/X). Determinantul devine 1. Un cuplu de grad cel mult 35 este combinație cu multiplicatori de grade cel mult 35−a, respectiv 35−b. Când min(a,b)≥28 avem nouă coeficienți liberi deoarece a+b=63. Cele patru resturi dau opt ecuații în acești nouă coeficienți.

**De ce funcționează și la rang redus.** Fie (D*,N*) fracția adevărată redusă de grad k și (P,Q) un candidat cu deg P≤35 și deg Q≤34. Potrivirea la infinit implică deg(PN*+QD*)≤k−28. Restricțiile finite impun divizibilitatea prin M. Pentru k≤35 avem un polinom de grad sub opt divizibil printr-unul de grad opt, deci este zero. Candidații sunt exact multiplii fracției reduse. Spațiul lor are dimensiune 36−k, deci în cazul celor nouă coeficienți rangul matricii este k−27. Când min(a,b)<28, numai un rând este utilizabil. Acesta generează fracția, iar gradul minim este cel real.

### Conversia directă

În locul reducerii unei matrici 8×9, programul aplică succesiv fiecare factor q. Așezăm rândul de grad mai mic întâi. α,β sunt resturile lui N_A+E D_A și N_B+E D_B în K[X]/q. Nu se pot anula simultan, deoarece determinantul este produsul factorilor anteriori, coprim cu q. Dacă α=0 înmulțim B cu q. Altfel înlocuim B cu B+(β/α)A și A cu qA. Diferența de grad este întotdeauna impară, astfel că înmulțirea lui A cu un coeficient cel mult liniar în actualizarea lui B nu depășește gradul lui B. La sfârșit suma gradelor este 71 și normalizarea rândului mic restituie (N_M,D) după adăugarea zerourilor.

[Verificarea](../receipts/close.json) acoperă 116.993 de intrări. Am confruntat rangurile, fracția, inversa pachetului și inversa perechii canonice. Pentru această ultimă inversă se calculează E=N_M/D în cele patru corpuri pătratice, apoi T din dezvoltarea la infinit și se desface transformarea liniară. Toate gradele 0…35 apar în probe. [Astra CRT](../astra_crt/REPORT.md) demonstrează că h este chiar simbolul proiectiv înainte de intercalare și dă două cazuri admise care exclud ștergerea gradului dintr-o versiune intercalată a pachetului.

## 3. Circuitul pentru o schimbare a ponderii

**VERIFIED, porți.** Pentru D deja disponibil și N de grad sub 35, [unit.py](unit.py) calculează în loc N_M=M N mod D și inversa. Fie Q=floor(MN/D)=E. Primii 27 de coeficienți crescători ai lui N și ultimii opt sunt două blocuri.

1. Cei opt coeficienți superiori devin Q printr-o adunare și inversa unui produs triunghiular unitar, cu 17 produse de corp.
2. Actualizăm cei 27 inferiori în J=floor(N_M/M). Adunăm partea relevantă a lui Q·(D/M) dezvoltată la infinit. Cei 34 de coeficienți necesari ai lui D/M sunt o schimbare afină temporară pe D. Un produs de mijloc prin interpolare transpusă consumă 34 de înmulțiri.
3. Schimbăm Q în QD mod M prin cele patru înmulțiri de extensie, cu 634 T fiecare. Obținem N_M=MJ+(QD mod M) printr-o transformare Clifford.

Costul este (17+34)×42+4×634=4.678 T pe sens, Q=872. [Proba](../receipts/unit.json) include 824 de rezultate HMR pe sens și pe intrare. [Transpunerea](../receipts/transpose.json) produce direct (T₀…T₃₄,D) din (S₀…S₃₄,D), la același preț și aceeași lățime. Matricea Gram în baza (1,τ), τ²=τ+b, este [[0,1],[1,1]]. Conjugarea prin această matrice permite reutilizarea înmulțirii de extensie în sensul transpus.

### Pivotul din extensie

La înmulțirea (c+dτ)(x+yτ), dacă c este zero, conjugăm ambele elemente și apoi rezultatul. Primul devine (c+d)+dτ. Pivotul este acum nenul, deoarece D este coprim cu toate cele patru pătratice. Calculăm t=d/c în loc. În această ordine efectuăm

    x ← x + b t y
    y ← (1+t+b t²) y
    y ← y + t x
    (x,y,t) ← (cx,cy,ct).

Factorul din a doua linie este norma lui 1+tτ. Aplicația t→t+bt² are nucleu de dimensiune unu. Salvăm un bit pe care 1/b îl are nenul și completăm transformarea pe 13 fire printr-o coloană din afara imaginii. Restituim t și bitul după operație. [Circuitul](unit.py) verifică fiecare semn de măsurare înainte de reutilizarea firului. Cazurile c=0 real întâlnite la cele patru noduri au fost 47, 46, 57, 57.

## 4. Fuzionarea celor două schimbări de coordonate

Când intrarea este (S₀…S₃₄,D), avem direct E și T₀…T₂₆ prin CX. Partea polinomială J a lui N_M/M este și partea polinomială a produsului (D/M)·Σ TᵢX^(−1−i). Aceasta este o conversie triunghiulară pe doar 27 de cuvinte. Costă 104 de produse în locul transformărilor separate. Cei opt coeficienți E urmează circuitul de resturi din pasul 3 de mai sus.

| Aceleași intrări și ieșiri | T pe sens | T ambele sensuri | Q |
|---|---:|---:|---:|
| Adaptor R5, apoi înmulțire modulo D | 10.852 | 21.704 | 872 |
| [Conversie comună](fused.py) | 6.904 | 13.808 | 872 |

[Rezultatul local](../receipts/fused.json) este o diferență verificată de **7.896 T** pe 116.993 de intrări. Nu se scade din H care produce deja N și nici din #76. Pentru H care furnizează N direct, înmulțirea separată de 4.678 T este suficientă dacă e necesară această pondere.

La frontiera h=9, M(x) este aceeași constantă nenulă pentru toate sufixele unui prefix. Coeficienții numărătorului local se înmulțesc cu această constantă, iar locatorul rămâne identic. [Testul ponderat](../receipts/weighted.json) trece de la S prin H de valori, cele două norme, circuitul h9 și toate inversele. Transpusa multiplicatorului invers din bancul clasic mai cere 593.948 XOR-uri în ambele sensuri și nu schimbă T. Toate măștile originale sunt restaurate. Cele 65.381 T verificate în această execuție acoperă numai partea de la h=9 la fază și înapoi.
