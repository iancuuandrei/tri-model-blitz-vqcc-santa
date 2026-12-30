<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raportul direct la i = 15

**VERIFIED pe cuvinte.** Scriu rezultatul final direct în fiecare dintre cele 17 poziții, fără registrul T = JV + Z. Toate cele 102.400 de probe ponderate reproduc banda R13. Returul reface 70 din 70 de momente pe toate cele 103.078 de intrări.

**PROJECTED.** Pentru aceeași ordine extinsă la cele 11 blocuri, limita condiționată este **104.580 T numai pentru cozi** la 12 biți noi citiți pe operație. La 24 de biți citiți și 12 produși, cu prefix și final taxate separat, rezultă **91.392 T**. O singură etapă de produse cu scalari din F cere separat **97.272 T** cu prefix și final. Nu am încadrat auxiliarele în 877 Q. `build=false`, `net_saving=null`.

## Eliminarea

În E = F[θ], F = GF(4096), θ² + θ = 2048, iau B = F₁₅ și Y = Yₗ + t³ V. Recurența pe trei cifre din [R13](../../free_width_arch_13/max_tape/REPORT.md) produce J = F₁₈, C = F₁₇. Z este partea lui JYₗ de la t³ în sus, deplasată în jos. La retur desfac J,C, obțin B și L, apoi Yₗ = L/J modulo t³. L este continuantul ultimelor două cifre. Returul primește numai banda.

Pun s = t², BJ = A(s) + tH(s), V = x(s) + ty(s), U = u(s) + tv(s). Din BU + JV = Z iau partea pară după înmulțire cu B și partea impară după înmulțire cu J.

    B² u = A x + s H y + (BZ)par     mod s⁹
    A  v = J² y + H u + (JZ)impar    mod s⁸

B² și J² se citesc în s. Pentru reziduul R = BU + JV + Z, matricea care duce părțile lui R în (par(BR), impar(JR)) are determinant A, cu A₀ = B₀J₀ ≠ 0. Ultima ecuație pară are pivot B₀. Nu apare nicio condiție nouă.

Scriu u peste x cât timp y rămâne intact. Scriu v peste y folosind u. Repet împărțirea până la o singură poziție. Ordinea este 0,16,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15. Returul o parcurge invers. După normalizare, b = B/B₀, j = J/J₀, z = Z/B₀, λ = J₀/B₀. Ecuația bU = λjV + z se propagă cu același λ. Pentru A+tH = bj, termenii încrucișați sunt sλHy și Hu. La frunză scriu λw + z. Sunt suficiente două inverse scalare de control pe sens.

## Verificare și cost

[Programul](check.py) intră numai cu momente. Folosește blocul normalizat la i = 15 și identitățile R13 în rest. Blocul complet rulează pe toate cazurile ponderate, 14 istorice și 370 dirijate. Dintre cazurile dirijate rămase, 252 se încheie înaintea blocului. La începutul blocului se opresc 13, după prima cifră 14 și după a doua 15. Primul zero separă restul. Cele 134 cu rest ulterior nenul sunt extensii reversibile, fără pretenția de a decoda saltul.

Pe 12 prefixe ponderate reale verific originea și cele 408 direcții binare ale cozii, coeficient cu coeficient, în ambele variante și cu interpolare. Testez interpolarea și pe 2.048 de blocuri complete. Evaluez pe puncte distincte din F când lungimea produsului după eliminarea capetelor inutile este sub numărul perechilor directe. Aleg rândurile cerute din inversa Vandermonde publică.

| i = 15, dus și întors | Produse E | Inverse E | T raport cu Z dat | T bloc întreg |
|---|---:|---:|---:|---:|
| Direct | 1.798 | 44 | 163.380 | 188.034 |
| Normalizat | 1.519 | 14 | 128.919 | 153.573 |
| Normalizat cu interpolare | 945 | 14 | 78.033 | 96.747 |

Contoarele pe proba ponderată 99.582 (de la zero) includ prefixul, capul și Z în ultima coloană. Convenția R13 acordă 99 T/produs E, 228 T/inversă E și zero pătratelor și hărților liniare publice. Sunt estimări aritmetice.

Suprascrierea privește coada. La granițe sunt 71 de cuvinte F. Pentru tablourile logice ale recursiei directe, W(1) = 1 și W(n) = 2n + maxₘ(m + W(m)), unde m ia lungimile fiice. Număr Z, BJ, seria pătrată a ramurii și termenii liberi recursivi. Rezultă 93 cuvinte E, respectiv 126 cu cele două copii normalizate și Z scalat în loc. Exclud prefixul, coada, temporarele scalare, evaluarea și copiile simulatorului. Programul numeric păstrează termeni liberi dependenți de coadă. La 877 Q rămân doar 25 de biți peste 852. Nu raportez porți, semne HMR sau scor.

## Ce rămâne scump fără registrul T

Cer egalitatea pentru orice coadă la prefixele reale testate. Aceasta depășește corectitudinea pe perechile prefix–coadă din eșantion.

**Ordinea recursivă.** La fiecare graniță între înlocuiri admit pozițiile vechi și finale, prefix independent de coadă și 25 de biți auxiliari arbitrari. Într-un grup permit orice adâncime. Mₚ este partea liniară a grupului relativ la coada mixtă w pentru prefixul p. Suprapun diferențele Mₚ + M₀ pentru P prefixe. Rangul r peste E dă 24r biți independenți.

Cu operații afine binare fixe gratuite, calculul are forma Cw + fₚ(Gw, aₚ(w)). C este fixă, aₚ reprezintă cei 25 de biți, iar G colectează componentele liniare directe din w citite de operațiile neliniare. Contribuțiile operațiilor anterioare intră în fₚ. Pe nucleul lui G diferențele depind împreună de maximum 25P biți. Deci rang G ≥ 24r − 25P, inclusiv pentru aₚ neliniar.

La i = 15, grupurile consecutive de 5,4,4,4 poziții pe cinci prefixe au ranguri 17,15,14,16. La maximum 12 biți noi citiți pe operație de minimum 42 T obțin 24+20+18+22 = 84 operații pe sens, **7.056 T** împreună. Aleg grupuri disjuncte prin programare dinamică. Verific independent toate cele 112 grupuri prin ecuațiile mixte direct în B,J și rangul în F.

Cu 24 de biți citiți, limita de citire scade la 52.332 T. Impun și o limită la ieșire. Primele două prefixe au termeni constanți diferiți ai raportului, deci diferența operatorilor pe n poziții are rang binar 24n. În ieșirea afină fixă, auxiliarele intră prin cel mult 25 de coloane comune. La 12 biți produși trebuie minimum ⌈(24n−25)/12⌉ operații. Iau maximul cu citirea pe fiecare sens și bloc, apoi taxez separat prefixul și finalul. Rezultă **90.178 T** după creditul de 1.214 T pentru deschidere, cu **213,359 T** peste bugetul de 89.964,641 T. Dacă operațiile se suprapun cu prefixul, suma nu este justificată.

**Un singur strat.** Presupun o matrice fixă plus matrici fixe de rang unu peste F, fiecare scalată cu un cuvânt arbitrar din prefix. Fie h dimensiunea diferențelor seriilor J/B pe primele 96 de prefixe și d = 2n. Aleg h diferențe independente. Pe spațiul lor, funcționalele scalare ale produselor trebuie să separe punctele. Aleg o bază de h dintre ele. Un vector al bazei duale are termen constant nenul, deoarece acesta variază. Acel vector anulează h−1 funcționale alese, iar înmulțirea cu seria lui este inversabilă, de rang d. Trebuie cel puțin d+h−1 produse. La retur folosesc B/J. La i = 15 obțin h = d = 34, deci 67 pe sens.

Cozile cer 1.414 produse. Pentru prefix și final separat, fără ajutor din coadă, măsor rangul binar nou pe 2.048 de probe, scad 25 de biți la fiecare intrare și rotunjesc în sus la 12 biți. Adaug 769 și 133 operații. În modelul de citire și scriere, suma este (1.274 + 769 + 133) × 42 = 91.392 T. În modelul cu un singur strat, totalul de 97.272 T depășește bugetul de 91.178,641 T pentru toate cifrele. Limitele nu se adună. Merită testată o recodare comună a prefixului și a pozițiilor încă nerezolvate, care iese din ipotezele ambelor modele.

[Recipisă și martori](receipt.json) · [Predare](handoff.json). Aritmetica, harta momentelor, comprimarea și cohortele vin din [max_tape](../../free_width_arch_13/max_tape/check.py) și ajutoarele Apache-2.0. [R13](../../free_width_arch_13/RESULTS.md) dă bugetele. Eliminarea par–impar, normalizarea și certificatele sunt derivate aici. Rulare cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`.
