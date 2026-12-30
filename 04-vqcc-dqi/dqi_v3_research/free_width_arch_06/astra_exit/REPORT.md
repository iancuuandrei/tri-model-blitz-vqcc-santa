<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ieșirea din H și intrarea în S3

**Verdict.** 295,128741 B este o proiecție incompletă. Cei 6.084 T acoperă normalizarea perechii logice cu păstrarea scării. Conversia cofactorului în numărător lipsește. Cu celelalte prețuri din runda 05 fixate și cu acești 6.084 T scoși integral, rămân **sub 636,459 T** dus–întors până la 290 B. O conversie separată exactă în formatul S3 are nevoie de **cel puțin 654 T** în modelul de mai jos, chiar cu scară de ieșire aleasă liber. O fuziune cu S3 sau cu rândurile finale poate schimba ipotezele. Păstrăm #76 la **306,231705418 B CERTIFIED**, fără build sau economie netă declarată.

## 1. Ce se află pe fire

La gradul terminal k, inversăm ordinea coeficienților folosind gradele k și k−1. De acum înainte A,B sunt în X, la infinit. Cu t termenul liber al primului rând în z, D monic, N/D = Σ wₓ/(X+x), wₓ=x eₓ, avem

    A=tD,   B=Q/t,   NQ ≡ 1 mod D,   C=tN,   CB ≡ 1 mod A.
    C(x)=A′(x)wₓ,   B(x)=1/(A′(x)wₓ)   la rădăcinile fizice.

Relația determinantului se obține din [recurența normalizată](../../free_width_arch_02/chair/DERIVARE.md) prin inversarea coeficienților. La k=0 perechea este (1,0). [Normalizarea anterioară](../../free_width_arch_03/astra_gauge/check.py#L565) produce t,D,Q pe cadrul logic intercalat. [Recipisa locală](../../free_width_arch_03/astra_gauge/receipt.json) are 3.042 T pe sens, 882 Q. Calculează inversa scalară și 70 de scalări. La t=1 normalizarea este identitatea. Numai 21 din cele 102.400 de probe ponderate au t=1. În [ultimul segment](../../free_width_arch_05/chair/absorbing.py#L82) pachetul mascat este deja închis la dus și refăcut la retur.

**Aliniere nouă.** La un pas obișnuit, în numerotarea [rows35](../../free_width_arch_05/chair/rows35.py#L11), indicii rândului curent sunt (2k−1,2k) urmați de rândul de acum două grade. Rândul precedent rămâne pe loc. Prin inducție, dacă citim mereu listele de la 35 în ordinea crescătoare a lui X, obținem direct (A,B) pentru k impar și (B,A) pentru k par, fiecare cu zerouri sus. Pentru k=0 rămâne unitatea în a doua listă. Se poate schimba condiționat câte o pereche la indicii 0…34, cu paritatea furnizată. Astfel obținem listele în X fără deplasare variabilă. Scara rămâne la gradul variabil k. Cuvântul fizic 69 nu o păstrează la opriri sub 35. Regula privește ruta fără salturi. Nu produce cadrul intercalat normalizat sau completarea cerută de S3.

## 2. Conversie reversibilă directă, fără normalizare separată

Fie F completarea monică de grad 35−k din [geometria nativă](../../council/chair/projective.py), fără factori multipli. Pregătim direct **(FA,FC)**. Pornim cu (a,b,u,v)=(A,B,F,0) și repetăm cât timp b≠0

    f = cât(a,b)
    (a,b,u,v) ← (b, a+fb, fu+v, u).

Față de [transferul anterior](../../free_width_arch_01/astra_lift/REPORT.md), se păstrează exact scările din H. În X, chiar și la salt de grad h, [relația din H](../../free_width_arch_05/chair/DERIVARE.md) a=f d+z^(h+1)q, b=z^(h−1)d devine (a,b)=(f d+q,d), cu f inversat la grad h. Așadar (A,B) este prima coloană a produsului matricelor simetrice de pas cu linii (f,1),(1,0), pornind din (1,0). Ultimul rest nenul este **exact 1**. A doua coloană începe cu C, prin determinant și unicitatea inversului de grad sub k. Treptele din dreapta aplică transpusa produsului la (F,0). Rezultă (FA,FC) cu aceeași scară t în ambele polinoame. Inversa pornește din (FA,FC,1,0), produce chiar (A,B) în dreapta și lasă F drept ultimul rest. Gradul acestuia determină k. La retur nu sunt furnizate separat t, k, f, momente sau istoric.

[Formula S3](../../free_width_arch_01/chair/DERIVARE.md) dă (FA)′ K ≡ P² FC mod FA. Astfel K(x)=P²(x)wₓ pe suport, iar K este nul pe completare. Factorul t dispare din raport și rămâne în coeficientul dominant al locatorului. Cele 36+35 de cuvinte folosesc chiar formatul de 852 de biți din [S3](../../free_width_arch_01/astra_s3/REPORT.md). Astfel nu cerem o copie suplimentară de 12 biți în cele 13 fire de mediu. Alocarea globală rămâne de verificat. U și P sunt polinoamele publice din convenția #76. Pe masca punctului se aplică transpusa înmulțirii publice cu G/(xP²) în loc de G/(xUP²). Pentru comparația cu #76 folosim K₇₆=UK mod FA. Înlocuirea lui F prin X^(35−k) ar avea rădăcină multiplă la k≤33.

**Limită de cost.** Trecerea descrisă este pe cuvinte. La k=35 cu 35 de câturi liniare, chiar tariful favorabil de un produs de corp pe fiecare coeficient inferior din cele două actualizări separate dă 35×34=1.190 produse pe sens, 99.960 T dus–întors. Tariful celulelor complete separate din transferul anterior dă 132.216 T, fără promisiunea că încap. Sunt prețuri pentru acel algoritm. În implementarea numerică se folosesc temporare, dimensiuni și selecție clasice.

## 3. Ce se păstrează la schimbarea scării

Testul A(x)=0 este independent de t. La fel sunt perechea normalizată (D,Q), produsul AB și polinomul W de grad sub k definit prin W²=(AB)′. În caracteristica doi derivata are numai puteri pare. Pe suport,

    W(x)² = A′(x)B(x) = 1/wₓ.

Produsul AB este și simetric, deci W se poate defini direct pe cele două liste fizice, înainte de schimbul după paritate. Pentru o mască mₓ în convenția w, contribuția la exponentul fazei este [A(x)=0]·⟨mₓ,1/W(x)²⟩ peste biți. Testul rădăcinii cere identificarea lui A. Inversarea valorii rămâne necesară în această formulă. Perechea completă cu schimbarea (A,B)→(uA,B/u) păstrează informația. Dacă normalizăm fiecare rând independent o putem pierde. De exemplu, la k=1 avem A=(X+x)/wₓ și B=1 pentru orice wₓ nenul.

La k>0, chiar folosind aceeași completare în ambele rânduri, înlocuirea directă a lui C prin B este exactă numai dacă **B=C=1**. Din B=C rezultă B²≡1 mod A. Toate rădăcinile sunt simple și gradul lui B este sub k. Criteriul pentru Q=N este analog. În sens invers, la k=35, S3 aplicat lui B ca ieșire presupusă ar da A′B/P², adică 1/(P²wₓ) la rădăcini. O mască publică liniară nu efectuează inversarea.

Chiar și o funcție neliniară locală a lui (k,t,A(x),B(x)) poate eșua. La x=2084, două intrări legale au aceeași citire (2,1,0,1). Cealaltă rădăcină este 4062, respectiv 4035. Ponderile (wₓ,w₂) sunt (79,4027), respectiv (6,4041). Bitul inferior al lui wₓ diferă. Este necesară informație din restul locatorului sau din alte date.

## 4. De ce o conversie separată nu încape la 290 B în acest scenariu

Fixăm 35 de poziții active distincte. Un polinom de grad sub 35 și valorile sale în aceste puncte sunt legate printr-o bijecție binară liniară. Pentru D,t și scara de ieșire α fixate, perechea celor 35 de cuvinte B și a celor 35 de cuvinte de numărător cerute de S3 este echivalentă prin astfel de bijecții cu

    (wᵢ, 1/wᵢ) pentru i=1…35.

Aceasta include factorii publici nenuli la rădăcini. Fixăm un traseu al măsurărilor HMR și cerem operație exactă pe domeniul promis. Pe valori de bază, X, CX și permutările fixe nu măresc rangul afin. Fiecare CCX ori schimb controlat de biți introduce cel mult o funcție binară nouă. Ștergerile și corecțiile de fază nu introduc funcții de valoare suplimentare. La intrarea în fiecare sens, din 889 de fire, 36×12 sunt coeficienți constanți ai locatorului în submulțimea fixată. Acordăm gratuit celelalte 457, inclusiv 37 de funcții arbitrare. Dacă rangul comun este R, obținem minimum R−457 T pe sens.

**Martor pentru α=t sau α fix.** Pe primele 35 de puncte active din ordinea arhivată, 1.024 de alegeri de ponderi au aceleași A=D, t=1 și toate treptele unitare. La 35 de pași, scalarea tuturor ponderilor cu t înlocuiește t prin 1, prin alternanța scărilor. Testul verifică din nou toate treptele. Rangul afin al lui (B,C) este **840**, deci minimum 383 T pe sens, **766 T** împreună. Orice ieșire liniară în B la acest locator, inclusiv W ori un S3 aplicat direct lui B, este insuficientă pentru toate măștile liniare ale ponderilor.

**Chiar dacă α depinde arbitrar de ponderi.** Notăm q=4096, m=q−1. Fiecare minor Hankel inițial de ordin i este un polinom nenul de grad i în ponderi. Dezvoltarea Cauchy–Binet dă câte un monom distinct cu coeficient Vandermonde la pătrat. Minorul de ordin 35 este mereu nenul. Fiecare minor de ordin i se anulează pe cel mult fracția i/m a grilei ponderilor nenule, prin limita de grad pentru un polinom nenul pe o grilă. Dacă minorii inițiali sunt nenuli, fiecare pivot Hankel dat de raportul a doi minori succesivi este nenul. Scăzând suma acestor fracții pentru i=1…34 rămân cel puțin (m−595)m³⁴ alegeri cu toate treptele unitare. Fixăm acum valorile cele mai frecvente ale perechii (t,α). Rămân cel puțin **3500·4095³²** cazuri.

Pentru o singură pereche (w,1/w) intersectată cu h ecuații binare afine independente în 24 de biți, fie s numărul de puncte rămase. Folosim două limite.

* Fiecare pereche neordonată de puncte distincte are alt XOR. Suma a două ponderi și suma inverselor determină și produsul lor, deci ambele rădăcini ale ecuației de grad doi. Rezultă s(s−1)/2 ≤ 2^(24−h)−1.
* Pentru caracterul aditiv χ dat de urma absolută, suma Σ_{w≠0}χ(a w+b/w) are modul cel mult 515 când (a,b)≠(0,0). Dacă b=0 modulul este 1. Altfel, în pătratul sumei separăm termenii egali și scriem ponderile distincte ca dz și d(z+1). Cu T(y)=Σ_{z≠0,1}χ(y/(z²+z)), pătratul este m+Σ_{d≠0}χ(ad)T(b/d). Ortogonalitatea dă Σ_y T(y)²=2q(q−2), deoarece fiecare valoare are două preimagini. Cum T(0)=q−2, Cauchy–Schwarz dă limita m+√(m(q²−4)) pentru pătrat. Prin dezvoltarea indicatorului celor h ecuații, 2^h s ≤ m+(2^h−1)515.

Fie c(h) minimul întreg al acestor plafoane și al lui m. Pentru un subspațiu afin de codimensiune r ordonăm cele 35 de perechi și grupăm ecuațiile eșalonate după perechea primului pivot. Fixând perechile de la ultima la prima se păstrează h ecuații independente pe blocul curent. Astfel limita pentru i blocuri este maximul c(h)·L(i−1,r−h) cu L(0,0)=1. [Calculul întreg](check.py#L32) dă L(35,57)=362·512⁷·4095²⁷ < 3500·4095³². Prin urmare R≥840−56=784 și trebuie cel puțin **327 T pe sens**.

Limita presupune două frontiere de date explicite, o singură conversie exactă a tuturor intrărilor, fără informații clasice suplimentare despre ponderi. Nu se aplică unei operații integrate care schimbă frontierele, unui scaner cu fază neliniară sau acceptării unor erori. Nu este o limită asupra scorului concursului.

## 5. Rezultate și buget disjunct

**VERIFIED, cuvinte.** [Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Am verificat cadrul cu scară și D,Q față de [raw35](../../free_width_arch_05/receipts/raw35.json), inclusiv scara proprie fiecărui traseu. Toate cele 103.078 de cazuri au trecut prin conversie, întoarcere, reconstrucția celor 70 de momente și congruența S3. Amprenta fizică la 35 coincide cu [absorbing](../../free_width_arch_05/receipts/absorbing.json), inclusiv datele ocupate ale cazurilor oprite la intrare. Pentru aceste cazuri conversia folosește ieșirea matematică a rutei cu salturi.

| Lot | Cazuri | Cu salt | k par fără salt | B=C, k>0 | Q=N, k>0 |
|---|---:|---:|---:|---:|---:|
| Ponderat | 102.400 | 731 | 51.271 | 0 | 0 |
| Istoric | 14 | 0 | 6 | 0 | 0 |
| Dirijat | 664 | 631 | 17 | 39 | 38 |

Pe 102.414 probe locale am comparat locatorul nativ și am regăsit [amprenta integrală K₇₆](../../free_width_arch_01/receipts/cross.json) după aplicarea lui U. Numărătorul nativ a fost comparat direct și pe 1.614 dintre ele. Pe 98.875 de probe ponderate fără salturi, o citire fixă a scării la poziția 69 ar da zero în locul valorii nenule.

**PROJECTED la 889 Q.** [Modelul de bază](../../free_width_arch_05/receipts/stress.json) are 96.714+65.016+12.768=174.498 T înaintea ieșirii, inclusiv tariful ipotetic de acces. Păstrăm 88.926,763743 T pentru S3 și 43.965,040407 T pentru scanare numai dacă sunt compatibile. Toate plafoanele de mai jos sunt stricte și includ ambele sensuri.

| Operații de înlocuit împreună | Sub 290 B | Sub 300 B |
|---|---:|---:|
| Întreaga ieșire în formatul S3 | 636,459 T | 11.258,054 T |
| Ieșire și S3 | 89.563,223 T | 100.184,818 T |
| Ieșire, S3 și scanare | 133.528,263 T | 144.149,858 T |

Pentru ieșirea separată, limita de 654 T dă minimum **290,016514 B** în acest calcul condiționat. Dacă păstrăm normalizarea de 6.084 T și adăugăm conversia separată, același argument pe cadrul (t,D,Q) dă minimum **295,744468 B**. Nu însumăm cele două scenarii. Pentru 300 B rămân sub 5.174,054 T peste normalizarea deja inclusă. Testul relevant în continuare este o trecere comună de la (A,B) la locator și K care să respecte al doilea plafon.

Reproducerea folosește prefixul din mandat și apoi `python -I -B ..\guard.py check.py`. Nu sunt închise controalele, salturile pe porți, cele 14 legături, lățimea globală, faza și semnele HMR. Nu am rulat verificatorul competiției.
