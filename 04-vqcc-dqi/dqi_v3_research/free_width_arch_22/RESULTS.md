<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Pivotul direct din locator și momente

**VERIFIED pe cuvinte.** [Programul](chair/central.py) transformă cele 70 de momente direct în cifrele în baza q și reconstruiește toate momentele din cifre. La calculul pivotului nu formează coloana numărătorului. Toate cele 103.732 de intrări au revenit exact. Pe cele 102.944 de intrări admise la interfața mixtă din R14, inclusiv 102.400 ponderate, amprentele coincid cu cele ale circuitului fizic.

**VERIFIED pe porți izolate.** La fiecare poziție am dat simulatorului locatorul de prefix și momentele necesare. Pentru o pereche de coeficienți, noua operație folosește 154 T față de 168 T în implementarea separată. Pe cele 35 de poziții, suma proiecțiilor este **48.636 T** față de **52.920 T**. Diferența locală este 4.284 T. Ultima proiecție, în forma explicită testată, cere **1.284 Q**. Aceasta împiedică folosirea ei ca atare în circuitul de 889 Q.

[Rezultate](RESULTS.json) · [Dovada rangului](chair/RANK.md) · [Programul de verificare](chair/consolidate.py) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## Identitatea în coordonata t

Folosesc [convențiile R13](../free_width_arch_13/chair/TAPE.md). Fie θ²+θ+2048=0, q=X²+X+2048 și t=(X+θ)/(X+θ̄). S este seria lui H(X(t))/(1+t). După i poziții active, F și A în coordonata t au grade declarate i și i−1, coeficienți opuși conjugați și FS+A nul modulo tⁱ. Extind Zⱼ=Sⱼ pentru j≥0 și Z₋ⱼ₋₁=conjugat(Sⱼ). Atunci

    Cᵢ,ₖ = Σⱼ₌₀…ᵢ Fⱼ² Zᵢ₊ₖ₋₂ⱼ = [tⁱ⁺ᵏ](F²S+FA).

Într-adevăr, FA are grad declarat 2i−1. Coeficientul său de ordin i+k este conjugatul coeficientului de ordin i−1−k. La ordinul mic putem înlocui FA prin F²S. Schimbând j în i−j obținem exact termenii cu indice negativ din sumă. Pentru k≥i acei termeni lipsesc.

Dacă primul C nenul are indicele e, pasul are lungimea 2e+1. Inversez seria de la Cᵢ,ₑ până la Cᵢ,₂ₑ la precizia e+1 și completez cifra d prin reflexie conjugată. În coordonatele t, perechea F,G devine dF+tᵉ⁺¹G, tᵉF. O coadă integral nulă termină calculul. La retur, inversarea aceleiași serii restituie C. Necunoscuta Sᵢ₊ₖ are coeficientul F₀² nenul. Fiecare poziție se recuperează astfel din cele anterioare, inclusiv după oprire. Algoritmul pe cuvinte are acces simultan la momentele deja consumate și la F,G.

## De la două produse în extensie la o înmulțire matricială

În baza q scriem F=Σⱼ(aⱼ+bⱼX)qʲ și H=Σᵣ Hᵣqʳ. Pentru coeficientul de ordin i din F²H+FA, produsul FA dispare prin grad. Cu v=i−2j și H₋₁=0 obținem contribuția

    aⱼ² Hᵥ + bⱼ² ((2048+θ) Hᵥ + conjugat(Hᵥ₋₁)).

Folosim X²=q+X+2048. Cele două componente ale expresiei sunt produsul unei matrice cu patru elemente din GF(4096) cu vectorul (aⱼ²,bⱼ²). Matricea depinde liniar de cele două momente în baza q. Schimbările de bază sunt incluse în formele binare. Pentru ultimul coeficient fără pereche rămân două înmulțiri de câte 42 T.

| Proiecții izolate, VERIFIED | T pe pereche | Suma pe poziții |
|---|---:|---:|
| [Produse separate](receipts/paired.json) | 168 | 52.920 |
| [Transpusa peste GF(8)](chair/outer.py) | 7 × 23 = 161 | 50.778 |
| [Transpusa peste GF(4)](chair/dual.py) | 14 × 11 = 154 | 48.636 |

[Martorul din #68](../../dqi_astra68_kernel_forge_aligned_depth2/kernel68.py) și [cel din #76](../source76/polarized_gf16_kernels.py) calculează produse exterioare. Am transpus tensorii prin forma de urmă și am verificat toate cele 1.152 de perechi de vectori de bază ale aplicației finale și cele 288 pentru cazul fără pereche. Pentru GF(4), rangul biliniar binar la n rânduri și două coloane este 4n+⌈3n/2⌉ în modelul din [demonstrație](chair/RANK.md). Împărțirea pe cele 14 locuri independente rămâne o ipoteză a acestui calcul.

## Teste și spațiu de lucru

**VERIFIED.** Cele 103.732 de intrări cuprind 14 istorice, 664 dirijate, șase cazuri suplimentare, 648 sintetice și 102.400 ponderate. Pe lotul sintetic apar toate lungimile impare de la 1 la 35. Pe lotul ponderat s-au activat 3.178.965 de pași simpli și 99.582 de opriri înainte de capăt. Direcția inversă nu primește lungimile sau gradul.

[Simulatorul](chair/paired.py) aplică o fază pe cei 24 de biți calculați, măsoară registrul și plătește fiecare semn cu formele binare inițiale. Au fost 3.301.456 de instanțe ale proiecției Cᵢ,₀ și 79.234.944 de verificări semn HMR–intrare pentru fiecare dintre cele trei variante. Se verifică valoarea, faza, restabilirea datelor și a firelor auxiliare. Costul proiecției este fix pentru fiecare i. Lotul de teste verifică doar pozițiile vizitate de fiecare intrare.

Cu F și H de prefix furnizate, lățimea măsurată la i este 36(i+1)+24. La i=23 sunt 888 Q, iar la i=34 sunt 1.284 Q. Chiar și la treptele mici lipsesc din acest calcul celelalte registre vii. Spațiul pentru sufixul necitit, generarea și actualizarea perechii, controlul coerent al salturilor și fereastra suplimentară la salt sunt deschise.

## Comprimarea printr-o jumătate de serie

**VERIFIED, pe cuvinte.** [Programul Astra Max](max_mirror/REPORT.md) păstrează jumătățile independente ale lui F și A. Împreună cu sufixul ocupă 71 de cuvinte la granițele actualizărilor. Am reprodus independent cele două fișiere JSON octet cu octet. Cele 103.732 de intrări au trecut în ambele sensuri. Gruparea în perechi reduce refacerea coloanei de la 14.841 la 8.041 de instrucțiuni de corp pentru 35 de pași simpli, pe un sens. Calculul discrepanțelor este separat. Doar translațiile cer 25.680 de acumulări de produse și câte 46.080 de scalări și împărțiri de bază. Aceste contoare nu măsoară porți.

**PROJECTED.** Nu scădem 4.284 T din #76 sau R20. [Studiul 23](../free_width_arch_23/BRIEF.md) investighează recuperarea proiecției fără prefixul de momente stocat simultan. Nu avem o cifră globală nouă.

## Recuperarea în timpul sintezei

**VERIFIED, reproducere independentă.** [Varianta cu discrepanțe centrale](neon_splice/REPORT.md) primește secvența de discrepanțe deja formată. Pe cele 102.944 de intrări cu pași simpli produce F,G și revine la intrare cu 78.312 T la 888 Q. Față de cele 80.184 T din același test, economia locală este de 1.872 T. La mijloc rămân 1.656 de măsurători de compensat. Toate cele 1.019.145.600 de perechi semn–intrare s-au închis corect la retur. Au trecut separat și 63 de salturi triple. Am reprodus identic [recipisa](neon_splice/receipt.json) și [rezumatul](neon_splice/handoff.json).

**PROJECTED.** Producerea discrepanțelor din momente și selectarea coerentă a salturilor nu sunt incluse. Nu adunăm această economie la programele care pornesc din alte stări.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au construit fișiere de concurs și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele și costurile. `./replay.ps1 -Full` regenerează cele trei rezultate și le compară cu recipisele.
