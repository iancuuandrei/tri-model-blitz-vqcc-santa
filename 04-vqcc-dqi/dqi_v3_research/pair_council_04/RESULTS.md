<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul DQI 4 · Factorizarea Fᵣ

**Rezultat.** Avem F₃ integral, în ambele sensuri. Pentru r=35,33,…,5 am redus operația care lipsește la un selector care scrie prin XOR două cuvinte de câte 12 biți din locator. Am realizat și verificat restul aritmeticii pe toate cele 17 niveluri. La intrarea în primul selector sunt 12 fire curate în afara celor două cuvinte de ieșire.

[Registru consolidat](RESULTS.json) · [Lanțul cu pătratul factorului](chair/SQUARE.md) · [Implementare](chair/q2chain.py) · [Înregistrări pe nivel](receipts/q2chain.json) · [Reproducere](replay.ps1)

**CERTIFIED, exclusiv arhiva #76.** Q=889, 306,231705418 B, 0 erori din 307.200 de probe oficiale. Nu avem un scor nou. Nu am relansat certificarea.

## Condiția concretă pentru sub 290 B

Am ales SP ca reper pentru comparații, deoarece păstrează contractul inițial s,p. În varianta AB primim direct rădăcinile ordonate la gradele mari. Ambele variante dau aceleași ieșiri la fiecare nivel.

| Contract la r≥5 | VERIFIED, subtotal T | PROJECTED, buget întreg rămas la Q=876 | PROJECTED, buget întreg rămas la Q=889 |
|---|---:|---:|---:|
| SP, s=a+b și p=ab pentru toate gradele | 184.614 | 132.622 | 123.412 |
| AB, a,b de la 35 la 9 și s,p la 7 și 5 | 182.794 | 134.442 | 125.232 |

Pentru E₃₅ și E₃₄ împreună, costurile SP sunt 8.394 T pe dus și 8.731 T pe retur după izolarea prețului selectorului. În AB sunt 8.307 și 8.853 T. Pentru toate nivelurile, cele două variante au verificat separat 1.742.438.400, respectiv 1.584.332.800 de coeficienți HMR pe lotul ponderat.

În bugetul rămas trebuie să încapă conversia inițială H a celor 70 de momente în primele 35 și locatorul D₃₅, selecția celor doi termeni în 16 etape și toate inversele lor. Ambele versiuni păstrează un vârf de 876 de qubiți doar pentru operațiile cunoscute. Restricția pentru AB este ca alegerea perechilor explicite să nu adauge în total 1.820 T sau mai mult față de selectoarele simetrice, dacă H și Q rămân identice și dorim să păstrăm avantajul de preț. Pragul este de 65 T în medie pe cele 28 de apeluri care schimbă tipul ieșirii.

### Ce este taxat

La fiecare nivel folosim r momente mici și cei r coeficienți nemonici ai lui Dᵣ. Locatorul are rădăcini nenule distincte și, eventual, zerouri de umplere în stânga. Selectăm cele mai mici două rădăcini a,b în ordine numerică. Refacem starea cu r−2 momente și locatorul complementar C, plus cele două perechi. La r=3, F₃ însuși este acum un circuit. La r≥5, operațiile asupra coeficienților, cofactorului și amplitudinilor, împachetarea și returul sunt taxate. Căutarea celor două rădăcini pe CPU furnizează doar cuvintele cerute prin XOR. La inversare se folosește din nou locatorul reconstruit, iar țintele trebuie să revină la zero. Costul cuantic al căutării și al ștergerii sale rămâne deschis.

**VERIFIED, domeniu.** Fiecare reluare folosește același lot de 102.400 de probe din wₖ² și 40 de cazuri dirijate. Am comparat amprentele coeficienților la toate cele 17 niveluri, pozițiile și amplitudinile, starea de 750 de fire a fazei și restaurarea celor 840 de fire inițiale. Zero erori de valoare, restaurare sau HMR în modulele executate. Am reutilizat [faza verificată anterior](../pair_council_02/receipts/phase16.json) pe aceeași intrare, cu prețul de 19.215 T. Nu am repetat scanarea măștilor. H și selectoarele lipsă au fost simulate clasic, fără preț atribuit. Nu adunăm loturi sau verificări de semne care se suprapun.

## Progres pe exact aceeași interfață

| Variantă SP | Subtotal T | Reducere față de rândul anterior |
|---|---:|---:|
| Aritmetica din runda 3, F₃ inițial și împărțirile din runda 4 | 238.812 | — |
| [Evaluări transpuse și actualizări scurte](receipts/chain_selector.json) | 219.684 | 19.128 |
| [Un singur rest liniar](receipts/chain_remainder.json) | 213.540 | 6.144 |
| [Blocuri dimensionate după numărul de fire libere](receipts/chain_wide.json) | 204.510 | 9.030 |
| [Pătratul factorului și F₃ optimizat](receipts/q2chain.json) | **184.614** | **19.896** |

**VERIFIED, economie locală de 54.198 T.** Primul rând reunește 200.774 T pentru componentele cunoscute din runda 3, 1.750 T pentru primul F₃ și 36.288 T pentru împărțiri și refaceri. Este o sumă de componente disjuncte. Rândurile următoare sunt rulări integrate. Prețurile cu acoperire mai mică de [202.524 T](receipts/chain4.json) și [183.396 T](receipts/chain_transposed.json) exclud aceste împărțiri și refaceri. Economia nu reprezintă o comparație cu întregul circuit #76.

## Cum am ajuns aici

1. [Circuitul inițial F₃](chair/F3.md) obține maximul cubicii printr-o transformare Fourier liniară pe trei elemente și păstrează cazurile cu zerouri multiple. [Varianta Astra Max](astra_domain/REPORT.md) folosește o proiecție de normă pentru ramura cubică și transporturi plătite prin HMR la comparație. Costul a scăzut de la 854/896 T la **797/839 T**. Am integrat această variantă la r=3. Lotul izolat are 118.821 de rânduri și 50.790.400 de coeficienți HMR verificați pe partea ponderată.
2. [Împărțirea inițială](chair/DIVISION.md) folosește trei produse pentru două poziții, apoi șterge coeficienții mici prin HMR. [Evaluările transpuse](chair/TRANSPOSE.md) folosesc perechea urmă pentru a transforma actualizările de puteri în sume ponderate, direct în coeficienții cofactorului.
3. [Restul comun](chair/REMAINDER.md) folosește faptul că evaluările lui C la a și b depind numai de C mod q, unde q=X²+sX+p. [Blocurile variabile](chair/BLOCKS.md) extind calculul Neon pe trei coeficienți, folosind numai temporarele efectiv disponibile.
4. [Pasul Astra](astra_division/REPORT.md) scrie direct D=q²E+qR. În caracteristica doi q²=X⁴+s²X²+p². Separăm indicii pari și impari și calculăm contracțiile de amplitudine fără construirea intermediară a lui C. [Integrarea](chair/SQUARE.md) folosește blocuri diferite la SP și AB. Conversia și refacerea de la nivelurile mai mici sunt incluse o singură dată.

## Ce excludem și ce rămâne deschis

[Martorii cu o rădăcină mobilă](chair/DEGREE.md) dau la r=35 un rang de 398 modulo gradul zece. Sunt 408 direcții independente modulo formele afine. Am folosit și [secțiuni ale subcorpului de ordin 64](receipts/planes64.json) pentru biții superiori. [Demonstrația Astra Max](astra_domain/REPORT.md) restrânge și mai mult situația. Orice funcție neconstantă exclusiv a perechii alese necesită grad binar cel puțin cinci în locator. Am reprodus certificatul de rang 12.951/12.951. Prin combinare, cele 408 direcții rămân independente modulo grad patru. Încercarea de a extinde certificatul cu încă un grad pe două alfabete nu a fost concludentă. Acest rezultat privește promisiunea și ordinea numerică fixată.

Consecința practică este că nu putem măsura pur și simplu codul rădăcinilor și compensa semnele utilizând doar operații Z și CZ condiționate de rezultat pe coeficienții lui D refăcut. Mai multe date intermediare neliniare pot schimba concluzia. Prima pistă pe care aș păstra-o pentru selectorul mare este codarea mixtă propusă de Astra. Ea menține cele două cuvinte superioare ale lui D împreună cu C și recuperează s,p printr-o conversie de 42 T în fiecare sens. Pasul dificil este obținerea lui C în loc la cele două cuvinte superioare fixate. Nu adaug un câștig ipotetic din această schimbare.

[Neon pentru subspații](neon_partition/REPORT.md) a verificat separarea prin pliere trunchiată și a propus plata prin HMR a blocurilor de trei coeficienți. Am folosit ideea plății în registrul aritmetic. Plierea directă la fiecare pas depășește bugetul proiectat chiar în varianta cu subcorp, înaintea lui H și a desfacerii ordinii. Nu excludem o selecție comună amortizată între niveluri.

Fable 5.2 a respins automat cererea, etichetată „cryptanalysis”. La cererea utilizatorului, o a doua instanță GPT‑6.3 Astra Max a preluat analiza de coerență. Rezultatele sale pentru F₃ și grad sunt incluse.

## Reproducere și limite

[Scriptul PowerShell](replay.ps1) rulează testele centrale cu Python, NumPy, psutil și compilatorul MinGW g++. Modul -Quick rulează probe dirijate cu rapoartele locale existente. Rularea completă recompilează referințele clasice și reexecută variantele pe lotul comun. [Controlul limitelor](guard.py) restricționează memoria și afinitatea CPU. Toate dependențele rundelor anterioare sunt citite fără editare. Nu s-au folosit GPU-ul, verificatorul oficial sau un fișier KMB. Nu s-a încărcat nimic pe Kaggle. Condiția de build rămâne închisă, fiindcă nu există încă un bilanț integral al porților și al lățimii pentru H și alegerea rădăcinilor.
