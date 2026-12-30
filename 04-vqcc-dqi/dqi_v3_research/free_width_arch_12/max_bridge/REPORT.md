<!-- SPDX-License-Identifier: Apache-2.0 -->
# Din 70 de momente la `D*` și `P*` printr-un singur loc pătratic

**VERIFIED pe cuvinte.** Conversia din momente și inversa au trecut pe 102.400 de cazuri ponderate, 664 dirijate și 14 istorice. În toate cazurile, perechea coincide cu referința până la un singur scalar comun. Am refăcut exact ambele registre intermediare și cele 70 de momente. Pe lotul ponderat scara diferă de 102.375 de ori. Amprenta SHA-256 a momentelor, identică la retur, este `98f2f9be82100bf156490fb2367851cfd6c512fe8dbe907c7a1d8e88ece2eea7`.

**PROJECTED.** Nu ating 132.794 T la 889 Q. Limita condiționată pentru varianta implementată este 313.110 T. Prețul fizic rămâne necunoscut. [Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). `build=false`, `net_saving=null`.

## Datele de interpolare

Lucrez numai pe instanța publică DQI. Scriu f = P/D = Σ sᵢ X⁻ⁱ⁻¹, cu D de grad m, rădăcini simple nenule, deg P < m. Scara inițială e arbitrară. Aleg Q = X² + X + 2048. Urma absolută a lui 2048 este unu. În corpul pătratic, θ și θ̄ = θ + 1 sunt rădăcinile lui Q. Pun

    H = partea polinomială a lui Q³⁵ f,      A = Q³⁵ P + H D
    t = (X+θ)/(X+θ̄),      X = (θ+θ̄ t)/(1+t),      Q = t/(1+t)²
    S = H(X(t))/(1+t) mod t³⁵.

H folosește exact cele 70 de momente. Aplicația la S e liniară și inversabilă. Dacă seria e nulă, conjugarea dă două rădăcini de multiplicitate cel puțin 35 în H, iar deg H < 70. În coordonatele omogene Û = (1+t)ᵏ U(X(t)) de grad declarat k, coeficienții opuși sunt conjugați. Cu gradele m și m−1, S = Â/D̂ la precizia cerută. Q nu divide D. A este restul produsului Q³⁵P la împărțirea prin D.

## Două reduceri cu o singură inversare lungă

Dacă e = ord S și x = S/tᵉ, completez primii e+1 coeficienți ai lui 1/x prin conjugare în ordine opusă. Obțin d̂ de grad declarat h = 2e+1. Pasul este

    S₁ = (1/x+d̂)/t^(e+1),      M(d) = [[d, Q^(e+1)], [Qᵉ, 0]].

În X, pentru perechea curentă (B,C), pun J = C/Qᵉ și obțin (J,(B+dJ)/Q^(e+1)). Primul polinom rămâne unitate la Q. Gradul ponderat max(deg B, 1+deg C) scade exact cu h. Dacă C atinge limita, J o atinge pe cea nouă. Altfel dJ are grad mai mic decât B. Coprimalitatea se păstrează, deci procesul se oprește la o constantă nenulă și zero. Un pas activ încape în precizia rămasă, inclusiv când m < 35.

Pentru e = 0 notez x₀ = S₀, a = 1/x₀, r = ā x₀. Calculez direct, în ordine descrescătoare, valorile

    Wᵢ = Sᵢ₊₁ + r Sᵢ,        S₁ = a W / S.

Dacă W e nul, rămâne un singur pas. Altfel aleg b = ord W, z = W/tᵇ. Inversa necesară celui de-al doilea pas este chiar

    U = 1/(S₁/tᵇ) = (x₀²/z + x₀ t^(b+1))/(1+r t).

Rezultă o inversare lungă, două triunghiuri cu câte un coeficient și completarea prin conjugare. La retur refac U din cifra a doua și coadă, apoi z = x₀²/((1+r t)U + x₀ t^(b+1)). Refac S crescător din W și x₀. Dacă primul e este pozitiv, aplic cei doi pași separat. Ambele ramuri acceptă un salt arbitrar în poziția a doua.

## Rescrierea și numărătorul

Produsul în ordine de citire este [[D,QG],[A,QB]], după alegerea scării comune. Păstrez numai primul rând. De la (F,G) trec imediat la (dF+Q^(e+1)G, QᵉF). Împărțirea fixă la Q^(e+1) separă produsul din coadă și înmulțirea triunghiulară pe pozițiile lui d. La retur ordinul la Q al celui de-al doilea polinom redă e. Toate lungimile h sunt impare, deci paritatea lui m descoperă un eventual ultim pas nepereche. Nicio listă de câturi nu se inversează.

Pentru m > 0, determinantul dă AG + DB = Qᵐ⁻¹. Prin urmare

    P = G⁻¹ Q^(-(35−m+1)) mod D.

La grad 35 rămâne o singură împărțire prin Q. Nu este necesară aplicarea lui Q⁻³⁵ la A. Inversarea modulară se face printr-un transfer normalizat. Pornesc cu (B,C) = (D,G) și (J,L) = (1,0). Dacă c este coeficientul dominant al lui C,

    B' = C/c,     q = B div B',     C' = c (B + q B')
    J' = q J + c L,                 L' = J/c.

Invarianții sunt BJ + CL = D, GL = B mod D și GJ = C mod D. La sfârșit B = 1, C = 0, J = D și GL = 1 mod D. La retur citesc gradul anterior din L'. Dacă J avea grad zero, c = 1/lc(L'). Altfel c = lc(J')/lc(L') deoarece J păstrează coeficientul dominant al lui D după primul pas. Refac J, q = J' div J, apoi L, B și C. Câtul se consumă la același pas. Pentru împărțirea prin Q folosesc v ← (v + D ((v/D) mod Q))/Q. Inversa este Qv mod D.

La m = 0 returnez (X³⁵,0). Altfel înmulțesc ambele polinoame cu X³⁵⁻ᵐ. La orice rădăcină nenulă, factorul comun și scara se simplifică în `P*/(D*)′`. Înmulțirea cu același scalar păstrează și congruența `P* = (D*)′ K mod D*`. Coeficientul dominant rămâne nenul. Ordinul lui `D*` la X recuperează completarea. Nu cer inversabilitatea derivatei la zero și nu introduc nicio rădăcină nouă pe domeniul scanat.

## Verificări și cost

Pe lotul ponderat am identificat toate cele 731 de salturi duble ale momentelor prin împărțirile obișnuite D/P, separat de algoritm. În locul pătratic, toate cele 3.178.965 de grade au fost simple. Transferul modular a avut 761 de salturi duble. Lotul dirijat acoperă gradele 0…35, salturile inițiale 1…35 și, la Q, 57 de salturi de 3, 39 de 5 și 50 de 7.

Am construit încă 648 de intrări cu rădăcini distincte α = 1…m. Aleg greutăți Q(α)⁻ᵏ/D′(α) cu D monic. Pentru k = 35−e obțin A proporțional cu Qᵉ, iar pentru k = 36−m+e obțin G proporțional cu Qᵉ. Astfel forțez toate salturile impare 1…35 atât la început, cât și la sfârșit. Conversia primește numai momentele acestor intrări.

Pe proba ponderată 99.582, indexată de la zero, M este produsul variabil în GF(4096), inclusiv scalările, iar I este inversarea unui element de bază. Ambele variante dau aceleași stări după fiecare pereche pe 1.856 de cazuri de grad complet. Număr operațiile algebrice ale formulelor directe. Schimbările publice de bază și pătrările sunt liniare pe biți.

| Etapă | Dus, M + I | Retur, M + I |
|---|---:|---:|
| Reducere în perechi | 10.503 + 35 | 10.503 + 35 |
| Rescrierea lui D,G | 1.292 + 0 | 1.394 + 34 |
| Inversarea modulară | 4.896 + 70 | 4.896 + 104 |
| Împărțirea prin Q | 76 + 1 | 72 + 1 |
| **Total în perechi** | **16.767 + 106** | **16.865 + 174** |
| Total cu pași separați | 24.117 + 106 | 24.215 + 174 |

Economia de 14.700 M provine din reducere. Rămân **33.632 M + 280 I** dus-întors. Registrele de date au 71 de cuvinte, iar cele două perechi din transfer ocupă 72 înainte de eliminarea unității implicite. La 72 de cuvinte rămân 25 de fire. Copiile NumPy sunt ale simulatorului. Nu am stabilit încadrarea auxiliarelor de câmp, a selecției coerente, a rutării și a corecțiilor de semn HMR. Nu există verificare pe porți sau scor complet.

## Ce merită testat în continuare

Pe primele 1.856 dintre cele 2.806 probe ponderate regulate în ambele segmente, măsor rangul binar al fiecărei stări întregi. La o tăietură X → Y, numărul de dimensiuni noi este rang[1,X,Y] − rang[1,X]. La retur scad rang[1,Y]. Rotunjesc în sus fiecare diferență împărțită la 12. Presupun operații neliniare cu cel mult 12 dimensiuni noi, minimum 42 T fiecare și fără rezultate neliniare păstrate între tăieturi.

În acest model, doar conversia la D,G cere 155.778 T cu pașii separați și 104.370 T cu pașii grupați câte doi. Cu transferul modular local ajung la 313.110 T. Chiar dacă grupez patru pași doar în transfer, limita rămâne 157.290 T. Pe ambele segmente grupate câte patru obțin **106.554 T**. Am grupat ultimele trei împărțiri cu pasul prin Q. Valoarea este o limită inferioară pe stări deja calculate. Costul unei implementări rămâne deschis.

Testul următor poate începe cu patru pași simpli. În coordonatele t, notez F₀ = 1, F₁ = d̂₁, Fⱼ = d̂ⱼ Fⱼ₋₁ + t Fⱼ₋₂. Pentru 3 coeficienți inițiali construiesc F₃,F₂. Pun V = (F₃ S)[3:] și U = (1/V + t F₂)/F₃. Din determinant, U = 1/S₃. O singură inversare lungă ajunge astfel până la al patrulea pas. Pentru transferul modular, înmulțesc patru matrici [[0,1/c],[c,q]]. Aplic produsul perechii sursă și inversa transpusei perechii destinație. Testul decisiv este suprascrierea celor două capete fără păstrarea matricilor, cu aceleași stări și curățare completă la 889 Q.

Aritmetica și hărțile de citire provin din [fold.py](../../free_width_arch_11/chair/fold.py) prin interfața indicată în [mandat](../BRIEF.md). Am preluat alegerea lui Q și costul extensiei din [max_place](../../free_width_arch_11/max_place/REPORT.md), puterile 3, 5, 17 din [max_adapt](../../free_width_arch_10/max_adapt/REPORT.md), modelul de rang din [max_direct](../../free_width_arch_11/max_direct/REPORT.md) și convenția de ieșire din [REVERSAL](../../free_width_arch_09/chair/REVERSAL.md). Transformarea conjugată, fuziunea și transferul normalizat sunt derivate aici. Reproducere în directorul alocat, cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`.
