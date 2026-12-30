<!-- SPDX-License-Identifier: Apache-2.0 -->
# Sinteza rundei cu lățime variabilă

**CERTIFIED.** [#76](../../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne la 306,231705418 miliarde. **VERIFIED.** Am reprodus toate cele opt predări și am testat legăturile dintre ele. Am obținut un circuit comun pentru două grade consecutive la 889 Q. **PROJECTED.** Chiar cu prețuri optimiste la celelalte operații, varianta de front care folosește acest bloc depășește 300 miliarde. Nu există un scor nou calificat sau o reducere de scăzut din #76.

## 1. De la două programe cu grad fix la o singură transformare

În F[z]/(zᴸ) cu F de ordin 4096 scriem D(0)=1 și Q pentru cofactorul stâng. Q din formulele algebrice desemnează polinomul, iar lățimile circuitelor sunt exprimate în qubiți. Preluăm E și vrem Fᵣ=D·E/(1+z²QE) în aceleași fire. Operația inversă împarte mai întâi la D, apoi aplică aceeași involuție. Din [Astra](../astra_lift/REPORT.md) preluăm forma reziduului, din [Neon](../neon_blocks/REPORT.md) primitivele Toeplitz și din [analiza tăieturilor](../neon_cuts/REPORT.md) condițiile de anulare a prefixului. Construcția comună din [twin.py](twin.py) folosește următoarea identitate în locul evaluării explicite a seriei Catalan.

Pentru x de lungime n și coeficient R punem

    M_R(x) = x/(1+z²Rx),       T_R(x) = x+z²Rx².
    y=M_R(x),                  R₁=T_x(R)=R+z²xR².
    T_{R₁}(y) = x.

Ultima egalitate rezultă direct din y=x/(1+z²Rx). T este triunghiulară cu diagonala unu, pentru că poziția i primește produse numai de la xₖ cu 2k≤i−2. Prin urmare se poate inversa schimbând ordinea blocurilor. Nu există pivot de testat în funcție de valorile lui x₀ sau R₀.

### Pasul care schimbă numai partea de grad mare

Fie x=A+B cu deg A<b, B divizibil cu zᵇ și h=⌊(n−1)/2⌋≤b. Scriem p=M_R(A) mod zʰ. Avem 2h+2≥n, deci în expresiile înmulțite cu z² putem înlocui y² prin p². Rezultă

    y mod zⁿ = A + (1+z⁴(Rp)²) B + z² T_A(R) p².

Dorim acum numai pozițiile b,…,n−1. Facem trei operații.

1. Înmulțim B în loc cu factorul unitar 1+z⁴(Rp)². Sunt necesare doar k=max(0,⌊(n−b−3)/2⌋) poziții din Rp. Pentru benzile alese, k≤4. Până la patru poziții, M_R(A) și T_R(A) coincid. Calculăm temporar acest prefix, formăm cele k produse de convoluție, actualizăm B de sus în jos, plătim toate măștile HMR și refacem prefixul.
2. Înlocuim R cu T_A(R) pe primele n−2 poziții și aplicăm inversa triunghiulară pe h poziții ale lui A pentru a obține p. Adunăm pozițiile cerute din z² T_A(R) p². Refacem întâi A, apoi R.
3. Repetăm pe prefixul de lungime b. Programarea dinamică pentru această familie a ales limitele 35 → 25 → 13 → 6 → 2. Ultimele două poziții sunt neschimbate.

Cei 18 coeficienți inițiali sunt extinși temporar cu 15 cuvinte deja ocupate ale numitorului. Pentru R=Q*+z¹⁸V avem M_U∘M_V=M_{U+V}. După refacerea celor 15 cuvinte, eliminăm contribuția lor cu M_{z¹⁸V}. Deoarece 40≥35, această corecție este exact y↦y+z²⁰Vy². Cuvintele împrumutate nu trebuie să fie zero.

## 2. Cum încape tăietura în 70 de cuvinte

**VERIFIED, algebră și porți de aliniere pentru toate cele 19 tăieturi.** Fie m ultimul grad normal cel mult 18 și j=18−m. Dacă următorul convergent are grad t≥19, diferența dintre cele două fracții succesive începe la X^(−m−t), deoarece determinantul lor este constant nenul. Cu S₀ în dreptul lui X⁻¹, după eliminarea primelor 2m momente rămân cel puțin t−m−1≥j zerouri în E. Pentru un convergent terminal exact, E este nul. Pentru m=0 folosim D=1, Q=0. În acest caz identitatea nu reduce problema.

Rezultă E=zʲx și Fᵣ=zʲy. Putem scrie y=D·M_{Q*}(x) cu Q*=zʲQ. În ordinea fizică [Q, E, Dₘ,…,D₁] rotim la dreapta cu j primele 18 cuvinte, care conțin Q și primele j zerouri ale lui E. Capacitatea este exact

    18 + (34+j) + (18−j) = 70 de cuvinte.

Cu cinci biți de grad furnizați, rotația pentru toate j are 972 T pe sens și vârf 845 Q. [align.py](align.py) a verificat la nivel de cuvinte și formula, și inversa, iar pe porți rotațiile, pentru toate cele 102.414 intrări locale și 664 dirijate. Acesta este un contraexemplu la extrapolarea unei cerințe de 18 cuvinte suplimentare la toate reprezentările. Cele două coliziuni publicate de Neon pentru reprezentări fără etichetă rămân valabile.

**VERIFIED, transformare completă E↔Fᵣ pentru 17 și 18.** Cu j din {0,1}, un singur bit furnizat controlează rotația. Ultimul cuvânt comun este D₁₈ când j=0 și x₃₄ când j=1. Numai contribuțiile către acest cuvânt sunt mascate. Controlul este păstrat. Lățimea maximă măsurată este 840+1+48=889 Q. Cele patru cuvinte libere se reutilizează. [Recipisa nucleului](../receipts/twin.json) · [Recipisa cu rotații](../receipts/align.json).

| Operație | T pe sens |
|---|---:|
| Aliniere la intrare și ieșire | 408 |
| Factorul pe banda superioară | 2.574 |
| Pregătire temporară T și T⁻¹ | 7.644 |
| Actualizările de grad mare | 4.044 |
| Refacerea registrelor temporare | 7.644 |
| Corecția celor 15 cuvinte împrumutate | 1.188 |
| Înmulțirea sau împărțirea prin D | 6.660 |
| **Total** | **30.162** |

Rezultatul dus și întors este **60.324 T**. Programele Neon cu patru cuvinte de lucru, specializate separat pentru m=18 și m=17, aveau 97.440 și 109.200 T. Diferența față de primul este **37.116 T** după includerea rotațiilor, respectiv 37.932 T dacă intrarea este deja aliniată. Este o reducere între prototipuri de front. #76 folosește alt algoritm.

În programul conectat s-au verificat 102.376 intrări pentru m=18 și 38 pentru m=17. Acestea cuprind 102.400 de probe din distribuția wₖ² și 14 martori istorici. Au mai trecut 325 de probe dirijate. Pe cele 102.739 de intrări au fost verificate separat 1.405.469.520 de semne HMR. S-au verificat revenirea pe toate firele, curățarea auxiliarelor și păstrarea unei faze martor. Zero diferențe. Alte 2.048 de cazuri sintetice au fost verificate pe nucleul deja aliniat. Nu adunăm de două ori probele comune.

**Limită de domeniu.** Celelalte 339 cazuri din setul dirijat extins, dintre care 314 din setul inițial de 631, au m≤16. Pentru acestea sunt verificate rotația pe porți și transformarea pe cuvinte. Circuitul comun pentru E↔Fᵣ nu le include. El primește Q, E și bitul de tăietură în coordonatele descrise. Producerea, păstrarea și ștergerea controlului la nivelul întregului front sunt încă deschise.

## 3. Ce se păstrează din celelalte direcții

- **Produse de mijloc.** [Neon](../neon_dual/REPORT.md) a verificat C₀=1 și C₁=D₁. Cele două produse de mijloc pe operanzi generici au nevoie de suma rangurilor în modelul biliniar prezentat. Pentru produsul scurt de prefix la m=18, implementarea peste subcorp costă 1.110 în loc de 1.470 T pe sens. În calculele de preț scădem acest cost numai acolo unde produsul este prezent. Argumentele despre ferestre suprapuse privesc strategiile de stocare descrise, iar comparația asimptotică strictă nu implică o diferență strictă la orice lungime finită.
- **Horner.** [Schimbarea de bază](../neon_gram/REPORT.md) are 26.544 T față de 31.584 T în baza inițială. [Am conectat-o efectiv](horner.py) la [rezolvarea Astra](../astra_trace/REPORT.md). Sunt necesare 1.428 T pe sens pentru reducere și restaurare, plus 4.536 T pentru a transforma soluțiile în momente. Rezultatul este 4.079.124 T, cu 3.450 T peste [varianta precedentă](../receipts/splice.json) pentru aceleași intrări și ieșiri. [Verificarea legăturii](../receipts/horner.json) folosește toate cele 102.414 intrări, la 936 Q. Nu acordăm economiei izolate de 5.040 T credit în combinația cu această rezolvare.
- **Geometrie.** [Analiza duală](../neon_geometry/REPORT.md) furnizează o formulă pentru inversa rădăcinii valorii pe suport și un pivot de 286 T pe sens. Cele 34 de exemple cu discriminant nul împiedică prelungirea rațională generică numai cu divizori din prima eliminare. Exemplele nu sunt instanțe fizice cu locator fără rădăcini multiple. Nu rezultă imposibilitatea oricărei factorizări unice pe domeniul finit. Pasul Frobenius cu ieșire separată are 1.260 Q, peste intervalul rundei.
- **Astra.** Interfața monică, codificarea în 34 de momente și două cuvinte și cele două familii de completare sunt descrise în [prima asamblare](ASSEMBLY.md). Rămân verificate în domeniile lor. Nu adunăm avantajele variantelor care ocupă aceleași registre în moduri incompatibile.

## 4. Decizia pentru întregul scor

**PROJECTED.** [Calculul reproductibil](council.py) folosește R₀=1,1912604648115832, zero erori și 132.891,804150 T pentru S3 plus scanarea neschimbate. Valoarea arhivată a acestor etape este o ipoteză favorabilă. Conversia completă la interfața nativă nu a fost sintetizată. [Tabelul pentru toate cele 262 de lățimi](../receipts/council.csv) · [Rezultate](../receipts/council.json).

| Program, în ipotezele lui | Q | T pentru front | Scor proiectat, miliarde |
|---|---:|---:|---:|
| M1 cu acces gratuit la prefix și cofactor, tăietura 14 | 889 | 184.156 | 298,494 |
| Rădăcină 18+17 cu noul circuit, subarbori M1 | 889 | 222.892 | 334,963 |
| Rădăcină 18+17 cu noul circuit, subarbori din modelul Möbius Neon | 889 | 228.184 | 339,945 |
| Numai rădăcina cu tarifele de transfer Astra, produsul scurt și circuitul nou | 906 | 226.236 | 351,166 |

Prima linie este o ipoteză de diagnostic. Cere stocarea cofactorului de 14 cuvinte în patru locuri libere și folosește date suprascrise. Nu este candidat la build. În a doua linie, suma la 889 Q este 118.552 T pentru copii, 44.016 pentru restul rădăcinii și 60.324 pentru E↔Fᵣ. Am înlocuit integral prețul C plus împărțirea la C la rădăcină. Nu taxăm încă o dată înmulțirea finală cu D. A patra linie folosește o altă descompunere, fără copii, cu selecția și normalizarea încă incomplet tarifate.

Cu a doua descompunere, întregul front trebuie să coste strict sub 185.756,054 T la 889 Q. Rămân strict sub **23.188,054 T** pentru blocul nou la ținta de 300 miliarde și sub **12.566,459 T** la 290 miliarde. Sunt cele mai favorabile plafoane din intervalul 889…1.150. Dacă eliminăm complet pregătirea și refacerea temporară din programul testat, încă plătim 29.748 T. Rezultă că îmbunătățirea acestor două treceri singure nu este suficientă.

**Decizie.** Păstrăm alinierea și identitatea cu cele două transformări triunghiulare. Într-o continuare, prima întrebare trebuie să fie dacă se pot obține direct coeficienții copilului drept din D, Q și E fără a materializa toate momentele Fᵣ. Criteriul este o reducere totală de cel puțin 37.136 T la 889 Q față de a doua linie, înainte de costurile omise. Niciuna dintre limitele de aici nu exclude o altă arhitectură. Nu s-au construit fișiere KMB, nu s-a apelat verificatorul competiției și nu a avut loc vreun upload.
