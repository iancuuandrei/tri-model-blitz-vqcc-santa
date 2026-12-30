<!-- SPDX-License-Identifier: Apache-2.0 -->
# max_window · O proiecție de opt cuvinte pentru patru rânduri

**Verdict · fără build.** Proiecția și returul din ieșirile reale sunt exacte pe cuvinte, cu bitul de activare furnizat. Costul produselor depășește toate cele trei praguri. Chiar și cu inverse gratuite, martorii de rang exclud familiile de intermediari precizate mai jos. Referința CERTIFIED rămâne #76 la 306,231705418 B și 889 Q.

| Fereastră | Active / ocolite | Dus, M + I | Retur, M + I | Numai M, T cumulat | Prag strict, T | Minim în familia testată, T |
|---|---:|---:|---:|---:|---:|---:|
| 9→13 | 102.104 / 974 | 260 + 13 | 268 + 12 | 22.176 | <14.184 | 14.196 |
| 17→21 | 101.880 / 1.198 | 571 + 21 | 579 + 20 | 48.300 | <19.368 | 19.404 |
| 25→29 | 88.732 / 14.346 | 1.010 + 29 | 1.018 + 28 | 85.176 | <24.552 | 24.612 |

**VERIFIED.** M numără produsele variabile în GF(4096), I inversele scalare. Pe fiecare fereastră am testat 102.400 de probe ponderate, 14 istorice și 664 dirijate. Zero diferențe la proiecție, cei patru pivoți, toate cele 71 de cuvinte, control, pachet și restaurare. Au trecut inclusiv 22, 28 și 15 cazuri active cu ultimul coeficient al lui A nul. Pe ramura oprită rămân (1,S) și pachetul zero. Nu se folosește derivata lui A.

## De la A,B,T la patru pivoți

Scriu [P]ᵢ pentru perechea de coeficienți de la 2i și 2i+1, în z. Numărătorii V,W ai celor două rânduri inițiale satisfac AW+BV=z^(2m−2). Ei urmează aceeași recurență ca numitorii, cu V₀=0 și V₁=1. Împărțirile în ordinea gradului descrescător în 1/z extrag fₘ,…,f₂ din A,B. Pornind cu U₀=1, U₁=fₘ, calculez Uᵢ=fₘ₊₁₋ᵢ Uᵢ₋₁+z²Uᵢ₋₂. Obțin V=Uₘ₋₁ deoarece inversarea ordinii matricelor simetrice de pas în 1/z transpune produsul. Nu primesc V sau momente consumate.

    K = 1/A mod z^(2m+8)             K₀ este pachetul activ
    δ = (V K)[2m:2m+8]               C = B K mod z⁶
    X = T + δ                        Xᵢ = [X]ᵢ, Cᵢ = [C]ᵢ

K este seria reciprocă locală. Din AS=V mod z^(2m) rezultă X=E/A. Fie dₜ=Dₘ₊ₜ=Pₜ A+z² Gₜ B și vₜ=Pₜ V+z² Gₜ W. Atunci vₜ/dₜ+V/A=z^(2m) Gₜ/(A dₜ). Pentru t=0…3, pivotul cere inversa modulo z² a primelor două poziții din dₜ²(S+vₜ/dₜ)/z^(2m+2t). Produsul Pₜ Gₜ are grad sub 2t, deci dispare la extracție. Rezultă

    Yₜ = [dₜ² X + z² Gₜ² C]ₜ = Σᵢ₌₀…ₜ dₜ,ᵢ² Xₜ₋ᵢ + Zₜ
    fₘ₊ₜ₊₁ = (L, L² Yₜ,₁),  L=1/Yₜ,₀
    dₜ₊₁ = fₘ₊ₜ₊₁ dₜ + z² dₜ₋₁.

Pentru p=fₘ₊₂ și q=fₘ₊₃ avem G₀,…,G₃ = 0,1,p,qp+z². Folosesc același p în două perechi consecutive.

    Rᵢ = p₀² Cᵢ + p₁² Cᵢ₋₁,   i=1,2
    Z₀ = 0,   Z₁ = C₀,   Z₂ = R₁,   Z₃ = C₀ + q₀² R₂ + q₁² R₁

Două produse de mijloc de rang 3 și patru produse directe costă **10 M** pe sens. Formarea lui qp și aplicarea separată a lui G₂,G₃ ar costa 3+4+6=13 M. Suma cu X folosește 20 M. Rândul d₂ apare numai în recurență. Nu există un port la m+2, un al doilea acces la istoric sau o altă proiecție a momentelor.

**Retur.** Exclusiv din D,Q și pachetul final împart succesiv dₜ₊₁ prin dₜ, obținând cele patru câturi și regăsind A,B. Refac V,K,δ,C la același cost. Yₜ,₀=dₜ,₀/dₜ₊₁,₀ și Yₜ,₁=fₘ₊ₜ₊₁,₁ Yₜ,₀². Rezolv triunghiul pentru X în ordine crescătoare, împărțind fiecare pereche prin dₜ,₀². T=X+δ. Singurele inverse de rând necesare sunt ale termenilor constanți.

## Proiecția rară și adjunctul

K=A K². După h coeficienți cunoscuți completez până la n≤2h. La paritatea e folosesc coeficienții Aₑ,Aₑ₊₂,… și pătratele coeficienților lui K. Pentru w ieșiri cu ultimul indice k ajung r=1+min(⌊(m−e)/2⌋,⌊k/2⌋) termeni din A. Transpun interpolarea unui produs de lungimi r și w. Inversez ordinea primului operand, aplic transpusa interpolării pe banda celui de-al doilea, înmulțesc punct cu punct și aplic transpusa evaluării. Costul este r+w−1 M, cu zerouri implicite la margine. Programarea din check.py minimizează suma peste toate aceste extinderi succesive.

| m | Coborâre + V | K | δ și C | K,δ,C împreună | Ordine alternativă (AV)K² și C |
|---|---:|---:|---:|---:|---:|
| 9 | 59 + 42 | 48 | 16 + 11 | 75 | 80 |
| 17 | 183 + 150 | 87 | 24 + 11 | 122 | 135 |
| 25 | 371 + 322 | 126 | 32 + 11 | 169 | 190 |

Pe sens, coborârea și V costă m²+3m−7 M. La împărțire produsul f₀ d₁ necesar pantei este și evaluarea la zero a produsului cu coada. La gradul 2 restul este deja 1. Ordinea alternativă, verificată pe toate activele, oprește K la m+4 coeficienți, apoi plătește 2m pentru AV și 2(m+3) pentru cele două parități ale lui δ.

**Limită biliniară locală.** Dacă K și perechea (V,B) sunt argumente independente, cele două câturi cer împreună exact m+18 M. Cele m+7 componente Kₘ₊₁,…,K₂ₘ₊₇ produc diagonale independente în aplicația V→δ. Aleg m+7 produse cu forme independente pe aceste coordonate și le anulez prin alegerea lor ca funcții liniare ale lui K₀,…,K₅. C rămâne neschimbat. Pentru C aleg cinci produse independente pe primele cinci ieșiri și le elimin din ultima prin combinații cu acestea. Antidiagonala completă de ordin 6 rămâne, deci mai trebuie șase produse. Transpunerea atinge m+7 și 11. Argumentul privește acest modul cu intrări libere, fără a impune independența pe traiectoriile DQI.

**Adjunct cu rânduri și pivoți fixați.** Pentru măști λ₀,…,λ₃ aplic întâi transpusa sumelor cu X, apoi R̄₁=λ₂+q₁²λ₃, R̄₂=q₀²λ₃. Înmulțesc fiecare componentă a lui (R̄₁,R̄₂) cu (p₁²,p₀²) și adaug λ₁+λ₃ la C̄₀. Transpun cele două benzi ale câturilor către (V,B) sau către K. Pe fiecare probă activă verific ambele egalități în corp

    ⟨λ,Y⟩ + ⟨X̄,T⟩ = ⟨V̄,V⟩ + ⟨B̄,B⟩ = ⟨K̄,K⟩.

Costul unei laturi este m+48 M, al ambelor cu partea comună calculată o dată este 2m+66 M. Aceste verificări sunt independente de returul adaptiv. Nu acord credit pentru ștergeri HMR.

## Ce exclude martorul de rang

Pe primele 5.120 active ponderate din fiecare fereastră acord gratuit constanta, toate 1/Dᵢ,₀ pentru i=1…m+4 și primii coeficienți ai celor patru câturi noi. Inclusiv sufixul ocupat, portul inițial cu aceste valori are rang binar 1.057, 1.153 și 1.249. Adaug prefixul de destinație și următoarele cuvinte, chiar dacă sunt formate în momente diferite.

- **9** · D₁…D₇, D₁₀,D₁₁, X,C, f₂…f₉, U₂…U₈, K₁…K₁₂.
- **17** · D₁…D₁₅, D₁₈,D₁₉, X,C.
- **25** · D₁…D₂₀ și primele patru cuvinte din D₂₁.

Rangurile finale sunt **3.085, 3.925 și 4.765**. Toate coloanele sunt independente, deci schimbarea celor două prefixe de port păstrează calculul pentru retur. Operațiile afine binare, inclusiv pătratele, nu cresc rangul. Dacă restul neliniarităților sunt produse de corp, fiecare adaugă cel mult 12 dimensiuni. Sunt necesare cel puțin **169, 231 și 293 M pe sens** în familiile indicate. Limita nu exclude alte funcții intermediare sau circuite generale pe biți. Separat, păstrarea simultană prin citiri afine a portului, pachetului și oricăror trei cuvinte independente din lista suplimentară ar cere cel puțin 864+36=900 biți. Prototipul folosește temporare.

**PROJECTED.** Pentru patru rânduri plătesc 4m+14 M la dus și 4m+18 M la retur, plus 4 și 8 M pentru pivoți. Cu 42 T/M, fără preț pentru I și excluzând deschiderea/închiderea artificială de 69+39 T, rămân cel mult **107, 151 și 194 M cumulat pentru V și K**, inclusiv coborârea. Programul consumă aici 298, 840 și 1.638 M. Pragurile includ o singură dată reperele locale și minimele pentru schimbările separate. Nu sunt îmbinări măsurate. Lipsesc selecția coerentă, salturile, porțile, curățarea, fazele și lățimea globală. Scor și economie netă necunoscute.

Reproducere din directorul alocat cu prefixul impus și `python -I -B ..\guard.py check.py`. [Cod](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json)
