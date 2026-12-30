<!-- SPDX-License-Identifier: Apache-2.0 -->
# Banda la locul pătratic, din 70 de momente

**VERIFIED.** Filtrul pe trei cifre dă banda exactă pe toate cele 102.400 de probe ponderate. Returul pe cuvinte reface toate cele 103.078 de intrări, cu o extensie explicită pentru salturi. Primele trei cifre au trecut și simularea pe porți din momente brute, cu **2.506 T dus-întors la 877 Q**.

**PROJECTED.** Nu am atins 74.000 sau 91.000 T pentru banda completă. Păstrarea produsului intermediar cere cel puțin **93.660 T** în modelul de rang cu 25 de fire auxiliare. [Cod](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Fără construcție sau scor global. `build=false`, `net_saving=null`.

## Un singur rând activ

În F cu 4.096 elemente aleg θ² + θ = 2048, θ̄ = θ + 1 și E = F[θ]. Pun t = (X+θ)/(X+θ̄), deci q = X² + X + 2048 = t/(1+t)². Din funcționala momentelor ℒ(Xʲ) = sⱼ calculez direct

    Y₀[j] = ℒ((X+θ)^(34−j) (X+θ̄)^(35+j)),    0 ≤ j < 35.

Pentru evaluarea în α, partea polinomială a lui q³⁵/(X+α) este (q³⁵+q(α)³⁵)/(X+α). Împărțirea la 1+t dă formula de mai sus modulo t³⁵. Evaluările în 70 de puncte distincte generează spațiul dual. Verific inversabilitatea matricei de 70×70 peste F.

Pun F₋₁ = 0, F₀ = 1, Y₋₁ = 1, Dⱼ = dⱼ + d̄ⱼt. Pentru fiecare pivot activ,

    Fⱼ₊₁ = Dⱼ Fⱼ + t Fⱼ₋₁                     dⱼ = 1/(Fⱼ[0] Yⱼ[0])
    t Yⱼ₊₁ = Dⱼ Yⱼ + Yⱼ₋₁                     Fⱼ Yⱼ₋₁ + t Fⱼ₋₁ Yⱼ = 1.

Ultima relație se păstrează prin substituție. Rezultă t Fⱼ Yⱼ₊₁ = 1 + Fⱼ₊₁ Yⱼ și t pⱼ₊₁ = Dⱼ + Dⱼ² pⱼ + t pⱼ₋₁ pentru pⱼ = Fⱼ Yⱼ. Aceasta este recurența din [placed.py](../chair/placed.py) cu pⱼ = Pⱼ(X(t))/(1+t).

Păstrez Fᵢ, Fᵢ₋₁ și Yᵢ modulo t^(35−i). În Fₖ coeficienții opuși la gradul declarat k sunt conjugați. Coeficientul central, când există, este în F. Încap exact (i+1)+i+2(35−i) = **71 de cuvinte F**, inclusiv unitatea inițială. La 877 Q rămân 25 de fire de lucru. Acesta este spațiul stării la granițele blocurilor. Temporarele tuturor operațiilor pe porți rămân de încadrat.

## Blocul de trei cifre

Scriu B = Fᵢ, A = Fᵢ₊₁, C = Fᵢ₊₂, J = Fᵢ₊₃ și Y = Yᵢ = s + vt + wt² + … . Extind prefixul succesiv după fiecare cifră.

    a = A[0] = 1/s,                                          d = a/B[0]
    η = a v + A[1] s,             c = C[0] = B[0]/η,         e = c/a
    ζ = c w + C[1] v + C[2] s,    j = J[0] = B[0]/ζ,         f = j/c

Cu E₁ = e + ēt, din recurență obțin

    t² B Yᵢ₊₂ = C Y + E₁
    t³ B Yᵢ₊₃ = J Y + L,         L = (f + f̄t) E₁ + t.

La dus elimin primele trei poziții ale lui J Y, apoi rezolv triunghiular cu B. La retur refac Y prin substituție cu J din L + t³ B Yᵢ₊₃. Nu construiesc W. Inversez numai scalari.

**Suprascrierea.** Coeficientul exterior nou intră în locul valorii consumate. Adun interiorul produsului cu cifra peste polinomul mai vechi. La retur, raportul coeficienților de la poziția zero dă cifra. Anulez produsul și elimin factorul t. Din J,C pot astfel recupera A,B, păstrând j,c în locurile eliberate. Capul consumat este L/J modulo t³. Pe 2.048 de probe ponderate de lungime 35, `include_products` pornește numai cu noul prefix și vechea coadă, reconstruiește capul și verifică suprascrierea descrescătoare a cozii urmată de rezolvarea crescătoare.

Ultimele două poziții se consumă direct folosind B[0], B[1] și Fᵢ₋₁[0]. Apoi desfac prefixul până la unitate. La primul pivot nul consum pașii valizi și păstrez restul Y începând cu zero. Dacă restul este nul am o oprire normală. Altfel păstrez datele după separator ca extensie reversibilă. La retur citesc lungimea din prima cifră nulă.

## Verificări

Variantele cu perechi și triple primesc numai momentele. Am inversat independent ambele rânduri înaintea comparației cu referința. Banda coincide pe 102.400 de intrări ponderate, 14 istorice și 530 din 664 dirijate. Cele 134 cu salt au primul zero la pozițiile 0, 1 sau 2, în 49, 35 și respectiv 50 de cazuri. Extensia reface integral și aceste intrări. SHA-256 al benzii ponderate este `a1c1ebf90c98b5db2072bad45e6e80c3c818cc4886a4b7d130e4ee08b42eeade`.

La prima deschidere pe porți folosesc primii doi coeficienți ai lui (1/Y₀ + D₀)/t, anume d²v + d̄ și d²(w + d v²). Rezultă

    d = 1/s,    e = 1/(d² v + d̄),    f = 1/((de)² (w + d v²) + ē).

Adun d v² înaintea scalărilor. Inversez prin norme succesive pe 12, 6 și 3 biți. La dus păstrez identificatorii măsurărilor. La retur, norma folosită pentru d reface și ambele scalări. Inversa lui zero este zero. Pe durata înmulțirilor substitui unitatea pentru un pivot nul și apoi curăț marcajul. La un salt, această extensie locală poate diferi de restul din programul pe cuvinte.

| Cifre | Dus | Retur | Vârf | Semne la mijloc | Perechi semn–intrare |
|---|---:|---:|---:|---:|---:|
| Două | 529 T | 697 T | 877 Q | 108 | 46.178.944 |
| Trei | 1.064 T | 1.442 T | 877 Q | 198 | 84.936.272 |

Ambele simulări pornesc din toate cele 70 de momente. După cifrele extrase rămâne coada inițială a lui Y₀. Am verificat pe 103.078 de cazuri toate cele 840 de fire la mijloc, faza, fiecare semn HMR, auxiliarii și returul complet. Zero erori. Vârful include 37 de fire de lucru la intrare. Restul extracției nu a fost simulat pe porți.

## Cost și obstacol

Pe proba ponderată 99.582 de la zero, triplele execută 3.895 produse E pe sens și 111, respectiv 46 de inverse. La 99 T pe produs și 228 T pe inversă, referința directă ajunge la **807.006 T**. Perechile ajung la 1.082.943 T. Estimarea aritmetică include operații cu unitatea și omite testul separat de compactare, rutarea și curățarea.

Pe primele 2.048 de intrări ponderate de lungime 35 măsor rang[1,X,Z] − rang[1,X] între stările X și Z. La retur scad rang[1,Z]. Pentru fiecare sens și trecere presupun minimum 42 T pe primitivă neliniară cu cel mult 12 dimensiuni noi. Scad opțional până la 25 sau 37 de dimensiuni transportate, apoi împart la 12 și rotunjesc în sus.

Cu perechi, numai cele 17 treceri cer 101.346 T. Cele 11 treceri cu triple ating fiecare rangul maxim permis și cer împreună 65.562 T. Cu ultimele două cifre și desfacerea prefixului ca o singură trecere, limita fără auxiliare păstrate devine **71.484 T**. Aceasta este o limită inferioară, nu un preț realizat.

Când introduc și starea cu J,C și produsul T = (J Y + L)/t³ înaintea rezolvării B U = T, primul bloc are T = U. Pe celelalte zece blocuri fiecare coordonată binară a cozii contribuie din nou. Limita urcă la **97.524 T** fără auxiliare păstrate, **93.660 T** cu 25 de biți și **91.728 T** chiar cu 37. Concluzia privește strict implementările care vizitează aceste stări în ambele sensuri, în modelul de rang indicat.

**Testul următor.** La i = 15 scriu Y = Yₗ + t³ V și Z = partea de la t³ în sus a lui J Yₗ, deplasată în jos. Relația B² U = B J V + B Z modulo t¹⁷, cu U = Y₁₈, separă rezolvarea în două sisteme triunghiulare de 9 și 8 poziții deoarece B² are numai exponenți pari. Testul urmărește suprascrierea celor 17 poziții fără produsul intermediar integral, cu prefixul refăcut, 25 de fire de lucru și toate semnele HMR plătite.

## Proveniență și reproducere

Alegerea locului și t provin din [max_bridge](../../free_width_arch_12/max_bridge/REPORT.md). Identitatea P,W și referința sunt din [placed.py](../chair/placed.py). Am derivat aici funcționala directă, filtrul, suprascrierea și combinarea normelor. [deferred.py](../../free_width_arch_12/chair/deferred.py) furnizează simulatorul, aritmetica și hărțile prin [fold.py](../../free_width_arch_11/chair/fold.py). Tensorul de 99 T este din [digit.py](../../free_width_arch_12/chair/digit.py). Operațiile de normă și semn sunt din [max_pair24](../../free_width_arch_11/max_pair24/check.py). Modelul de rang urmează [max_direct](../../free_width_arch_11/max_direct/REPORT.md). Surse locale Apache-2.0. Rulare în directorul alocat cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`.
