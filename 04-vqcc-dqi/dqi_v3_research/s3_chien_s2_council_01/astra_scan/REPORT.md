<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chien #76 · limita relațiilor spectrale în 14 acumulatoare

**Decizie. Păstrăm #76.** Am găsit o închidere la 71 de puncte care folosește ambele cuvinte cuantice și o închidere la 107 puncte cu ponderi variabile. Prima cere operații suplimentare la emitere. A doua atinge suportul minim în interfața cu o singură paritate a valorii. Niciuna nu justifică o construcție completă. Rezultatul util este excluderea de mai jos.

| Familie analizată | Limită superioară a economiei medii nete față de #76 |
|---|---:|
| Orice funcție booleană locală a lui D și a bitului selectat din K, 14 acumulatoare | 277,982 T |
| Orice formă pătratică locală în cele 24 de coordonate D și K, 14 acumulatoare | 293,442 T |
| Prima familie cu 19 acumulatoare, chiar dacă restul ar încăpea în 5 qubiți | 467,548 T |

Limitele sunt rotunjite în sus. **VERIFIED** pentru algebra și contabilitatea din modelul precizat aici. Comparația medie folosește același flux de măști și reziduul Chien din arhivă. Pentru prima linie există și o limită de **497 T pe orice mască**, fără ipoteză probabilistică. Nicio sumă din tabel nu este o economie realizată.

## 1. Contract și domeniu

Apelul este `trace_scan.install → run → dynamic55.Shortener.cell`. Am consultat și `adaptive_gauge64.emit_scan` și `narrow_field130._selected_parity_ccz` din arhiva de surse. Lucrăm în F = GF(4096), modul 0x1053. La poziția x, d = D(x), k = K(x), cu grade cel mult 35 și 34. Cele 36 și 35 de cuvinte intră și ies neschimbate prin vederile FFT. Masca clasică, după scalarea inversabilă, dă b = Tr(μk). La o mască activă, faza are exponentul binar [d = 0]·b. Cele 69 de omisiuni și pivotul sunt deja incluse. Pe 4.026 de poziții, pentru z măști nule,

    T76 = 11(4026 − z) − 259 + ρ,     ρ = rang H[:,Z] ≤ min(z,259).

Am refăcut planul sursă. Are 259 rânduri, suport minim 112, suma lungimilor între capete 52.862 și cel mult 14 rânduri pe o tăietură. Mediul are 865 qubiți vii. Rămân 14 acumulatoare și 10 fire pentru test. Cei 44.286 T fizici includ ramura neexecutată la închidere. Cu toate măștile active costul este 44.027 T. Media 43.965,04040690104 T este reziduul reconstituit din arhivă. Statutul **CERTIFIED** privește exclusiv vechiul circuit complet.

**Modelul exclus.** O trecere în orice ordine prin puncte distincte. Fixăm ramura clasică, inclusiv rezultatele HMR. Între puncte se transportă cel mult W biți cuantici de combinații XOR ale unor funcții locale deja disponibile. Permitem selecții clasice, operații liniare arbitrare, mai multe funcții la un punct, ponderi variabile, eliminări de rânduri și corecții afine gratuite. La închidere se obțin liniar biți care sunt funcții locale exacte modulo termeni afini. Aceștia pot servi în orice circuit local cu porțile sursei. Cerem faza locală și restituirea datelor la fiecare pas. Relațiile trebuie să țină identic pentru polinoamele de gradele indicate. Mai jos tratez separat cazul monic.

Rămân deschise acumularea neliniară între celule, interacțiunile plătite între două evaluări diferite, recuperarea unui reziduu nelocal valid numai după impunerea altor controale cuantice, o schimbare a măștilor de intrare și o promisiune mai îngustă asupra stării fizice. Nu rezultă o limită pentru toate circuitele Chien.

## 2. Schimbarea structurală de la 71 de puncte

Pentru n puncte distincte fie λᵢ = 1 / ∏_{j≠i}(xᵢ + xⱼ). Prin coeficientul dominant din interpolarea Lagrange, ∑ λᵢ xᵢ^s = 0 pentru s ≤ n−2 și 1 pentru s = n−1. Cu n = 71, grad(DK) ≤ 69 dă

    ⊕ᵢ Tr(λᵢ D(xᵢ) K(xᵢ)) = 0.

Aceasta este o identitate între puncte care folosește întregul K. La o mască activă scriem e = μ/λ, w = d/e și κⱼ = Tr(2^j μk), unde 2^j desemnează vectorul bazei polinomiale. Ambele schimbări de coordonate sunt binare inversabile. Atunci κ₀ = b, iar q = Tr(λdk) = ⊕ⱼ wⱼκⱼ.

- **Emitere.** Un AND produce w₀κ₀. Îl copiem în acumulator, adăugăm direct prin 11 CCX celelalte produse și folosim (1 + w₀)κ₀ în fază. Cele 11 coordonate negative rămase cer 9 AND și un CCZ cu acest bit. Cost local 22 T.
- **Închidere.** Acumulatorul este exact q. Folosim q + κ₀ drept ultim factor. Pe subspațiul w₁ = … = w₁₁ = 0 este exact (1 + w₀)κ₀. Cost 10 T. Eliminăm cei nouă intermediari în ordine inversă. Scoatem κ₀, măsurăm q prin HMR și, pe rezultatul 1, aplicăm cele 12 CZ între wⱼ și κⱼ. Semnul rezidual este m·(q + ⊕ wⱼκⱼ) = 0 pentru orice m. La emitere corecția ultimului AND are un singur CZ. Inversăm ambele baze.
- **PROJECTED.** Pe bloc activ, 70·22 + 10 = 1.550 T față de 781 fără nicio relație, o pierdere de 769 T. Un acumulator și zece fire locale dau 876 Q la Chien, cu celelalte etape la 889. Nu am compilat selecția clasică a bazelor. Pentru 70 de puncte testul e fals deja la D = X³⁵, K = 2089 X³⁴. Suma binară este 1.

### De ce este scumpă orice relație atât de scurtă

La secțiunea 4 arăt că un rând pătratic cu mai puțin de 104 poziții poate conține doar termeni Tr(λdk) modulo funcții afine. Pentru λ nenul polarizarea are rang binar 24 prin nedegenerarea împerecherii prin urmă. La o celulă fără bit recuperat, t operații plătite lasă un subspațiu afin de codimensiune cel mult t pe care toate semnalele accesibile sunt afine. Se fixează succesiv câte un control al fiecărui AND pe subspațiul curent. Un control deja constant nu costă o restricție. Un CCZ nu generează o valoare. Un subspațiu pe care forma este afină trebuie să fie izotrop și are dimensiune cel mult 12. Rezultă t ≥ 12 chiar și pentru accesul la q doar ca XOR al mai multor semnale emise. Un test local de 11 T fără aport extern nu îl poate emite gratuit.

## 3. Martorul strâns pentru interfața cu un bit

Punem n = 107 și folosim aceeași interpolare pentru D³ de grad ≤105. Pe primele 107 poziții efective sunt 89 valori λ distincte. Polarizarea lui Tr(λd³) are rang 10 la 45 de poziții și 12 la 62. Am construit baze simplectice proprii pentru fiecare punct. În baza w, cu pⱼ = (1 + w₂ⱼ)(1 + w₂ⱼ₊₁), formula este

    Tr(λd³) = (r mod 2) ⊕ L(w) ⊕ p₀ ⊕ … ⊕ pᵣ₋₁,   r = 5 sau 6.

La emitere folosim r produse și 12−2r controale simple. Cele 12−r controale rezultate necesită încă 10−r AND și un CCZ cu paritatea selectată. La închidere se schimbă acumulatorul cu ultimul fir de pereche și se adaugă corecția afină și primele r−1 produse. Obținem exact pᵣ₋₁ pe toate intrările. Fiecare ștergere, inclusiv a perechii recuperate, are coeficient HMR egal cu valoarea firului plus produsul celor două controale restaurate. Fiecare coeficient este zero, deci semnele se anulează pentru toate combinațiile de rezultate. Baza și masca se inversează.

**PROJECTED.** Blocul activ costă 1.176 T. Repetarea pe blocuri disjuncte dă 37 închideri, 44.249 T cu toate măștile active, cu 222 T mai mult decât #76. La 106 puncte, D = 24 X³⁵ face suma binară 1. Avantajul martorului este că atinge suportul minim chiar pe o mulțime arbitrară de 107 puncte.

## 4. Limita spectrală

Un bit arbitrar în prima interfață se scrie unic A(d) + b B(d) cu polinoame reduse de grade ≤4095. Gradul boolean al unei puteri d^e este greutatea binară a lui e. Într-adevăr, fiecare conjugat Frobenius este liniar, iar puterile reduse sunt independente peste F. Până la fiecare grad, numărul lor este exact dimensiunea spațiului funcțiilor booleene de acel grad cu valori în F. Termenul cu b adaugă un grad. Pentru două cuvinte folosim produsele celor două baze.

Într-o relație nulă modulo afine alegem un coeficient neliniar nenul la o poziție. Scriem e = ∑_{j∈S} 2^j. După înlocuirea lui D(X) = ∑ aᵢ Xⁱ, fiecare alegere a indicilor iⱼ în 0…35 dă o ecuație

    ∑ₓ cₓ x^(∑ⱼ iⱼ 2^j) = 0.

Atribuirea fiecărui bit către un aᵢ se citește unic din exponenții monomului în coeficienți. Ei nu depășesc 4095. Nu există anulări cu alte puteri ale lui d. Pentru K folosim separat indicii 0…34. La b = Tr(μk), orice conjugat al lui k are coeficient nenul dacă μ ≠ 0, astfel încât îl putem alege pe cel mai constrângător. La masca nulă rămâne numai A. Putem roti simultan biții exponenților prin Frobenius, transformând și coeficienții fără să schimbăm suportul.

Dacă obținem L exponenți consecutivi începând la zero, Vandermonde impune cel puțin L+1 poziții distincte. Adăugarea bitului j cu indici 0…h extinde intervalul 0…u la 0…u+h·2^j când 2^j ≤ u+1. Verificarea tuturor celor 4.095 de puteri nenule și a tuturor alegerilor conjugatului lui K dă următoarele limite.

| Gradul r al bitului recuperat | Suport minim necesar | Credit maxim local |
|---:|---:|---:|
| 2 | 107 | 1 T |
| 3 | 247 | 2 T |
| 4 | 527 | 3 T |
| 5 | 1.087 | 4 T |
| 6 | 2.207 | 5 T |
| ≥7 | imposibil pe 4.026 de puncte | 0 T |

În interfața cu ambele cuvinte, pentru grade pătratice, două puteri distincte cer cel puțin 104 puncte. Singura excepție mai scurtă are același indice Frobenius în D și K. Exponenții acoperă 0…69. Condiția ca valoarea să fie binară leagă coeficienții prin pătrare, deci partea neliniară este exact Tr(λdk). Sunt necesare cel puțin 71 de puncte.

### Cazul a șase perechi de biți opuși

Pentru {j,j+6}, după rotație avem momente x^a (x⁶⁴)^b cu a,b ≤ h, h = 35 pentru D și h = 34 pentru celelalte cazuri. Demonstrăm că 3h+1 evaluări sunt independente. Fixăm ținta t, punem u = 1/(x+t) pentru celelalte poziții și completăm cu puncte distincte până la 3h în planul afin peste GF(64).

Aceste puncte se pot împărți în h triple necoliniare. Pentru 3s puncte păstrăm invariantul că o dreaptă conține cel mult 2s. Inițial 64 ≤ 2h. Alegem două puncte de pe dreapta cea mai populată și unul exterior. Dacă maximul este ≤ 2s−2, invariantul rămâne valabil. Altfel, o altă dreaptă conține cel mult s+2, suficient la s ≥ 4. Pentru s = 3 și maxim 6, cealaltă dreaptă are cel mult 4. Pentru maxim 5, orice altă dreaptă de 5 conține toate cele patru puncte exterioare și pierde unul. La șase puncte, dacă patru sunt coliniare repartizăm câte două cu un exterior. Dacă maximul e trei, luăm două exterioare și un punct de pe dreaptă care nu este pe linia celor două exterioare. Restul este o triplă validă. Cazul maximului doi este imediat.

Pe fiecare triplă rezolvăm u⁶⁵ = a + bu + cu⁶⁴. Determinantul este nenul fiindcă un raport al diferențelor nu aparține lui GF(64). Factorul 1 + a(x+t)⁶⁵ + b(x+t)⁶⁴ + c(x+t) se anulează pe triplă și valorează 1 la t. Produsul celor h factori are bigrad cel mult (h,h). El izolează ținta. Suportul oricărei dependențe este deci cel puțin 3h+2. Codul verifică 12 construcții, inclusiv 64 de puncte coliniare.

## 5. De la relații la costul întregii treceri

La fiecare poziție ținem formal spațiul funcțiilor locale disponibile modulo afine. Fiecare bit recuperat prin XOR este un rând de relație între pozițiile anterioare și funcția sa locală. Alegem la fiecare capăt drept o bază independentă a biților recuperați. Pentru o tăietură, proiecțiile pe prefix ale relațiilor care se închid mai târziu se obțin din starea transmisă prin cele W fire. Au rang cel mult W. Această afirmație folosește reprezentările formale transmise prin actualizările liniare, inclusiv schimbările de bază dinamice.

Ordonăm rândurile după capătul drept. În fiecare rând nou anulăm dependențele de la primul său punct folosind rânduri precedente cu același început. Capetele drepte rămân independente, inclusiv când mai multe se închid împreună. La un asemenea capăt folosim drept bază locală chiar funcțiile obținute după reducere. Proiecțiile rândurilor care traversează o tăietură sunt acum independente prin primul punct nenul. Reducerea poate adăuga rânduri închise înainte de tăietură, așa că rangul se citește **modulo rândurile închise**. Nici o combinație nenulă de rânduri traversante nu este egală pe prefix cu o combinație de rânduri închise, prin aceeași independență a începuturilor. Astfel cel mult W rânduri traversează fiecare tăietură. Pentru N′ puncte, suma distanțelor dintre capete este ≤ W(N′−1).

Fără biți recuperați, o fază cu t operații plătite are grad ≤ t+2. Pornim de la o fază CZ sau de la un CCZ plătit și substituim înapoi porțile binare. Fiecare produs mărește gradul cu cel mult unu după reducerea booleană. Un CSWAP folosește un singur produs comun. La HMR fixat, faza suplimentară este liniară în bitul șters și corecția CZ este pătratică. Suma fazelor nu mărește maximul. Înlocuirea unui bit primit de grad r adaugă cel mult r−1, indiferent de reutilizări. Faza locală cerută are grad 13. De aici rezultă creditul maxim din tabel.

Fie A = 4026−z, k numărul de puncte inactive la care se plătește ceva și p suma supracosturilor peste 11 T la active și peste zero la inactive. Avem p ≥ k. Un punct inactiv fără operații plătite este o actualizare liniară și se contractă. Pentru funcțiile unui singur bit selectat, fiecare unitate de credit consumă cel puțin 106 tăieturi. Cu N′ = A+k, economia față de #76 este cel mult

    floor(W·max(A−1,0)/106) − 259 + min(z,259).

Am scăzut p și am folosit W < 106. La W = 14 maximul pe toate cele 4.027 de valori z este 497. Pe cohorta de referință rezultă E[z] ≤ (44027−43965,04040690104)/10 = 6,19595931 din formula exactă a lui #76. Înlocuirea părții întregi cu valoarea reală și folosirea lui ρ ≤ z dau limita medie din prima linie a tabelului. Formula liniară fără partea întreagă se folosește până la z = 4025 inclusiv. La z = 4026 numărul exact de închideri este zero, iar ρ ≤ 259 păstrează aceeași majorare liniară a economiei. Cel puțin 20 de acumulatoare ar fi necesare ca această limită medie să permită 500 T. Ar rămâne cel mult patru qubiți locali la Q = 889.

### Extinderea la orice formă pătratică în D și K

Fie R numărul rândurilor independente și S numărul celor de lungime între capete sub 103. Atunci

    103R − 33S ≤ 14(N′−1).

Un rând scurt are cel puțin 70 de poziții nenule după prima. Toate sunt de forma Tr(λdk) modulo afine. În orice fereastră de 70 de puncte se pot închide cel mult 14 rânduri fiindcă fiecare trebuie să fi trecut prin tăietura de intrare. După începutul unui rând scurt rămân cel mult 102 poziții, care încap în două ferestre. Cel puțin 70−28 = 42 de poziții nenule nu primesc niciun bit recuperat. Secțiunea 2 arată că fiecare dintre ele plătește cel puțin un T suplimentar. O asemenea poziție se poate număra la cel mult 14 rânduri, prin tăietura imediat dinainte. Astfel 42S ≤ 14p și

    103(R−p) ≤ 14(A−1) − 78p.

Pentru trecerea goală creditul este zero. Pe celelalte treceri, după scăderea închiderilor lui #76 rezultă limita de 293,442 T. Aceasta include combinații de rânduri scurte și lungi, fără ipoteza că rândurile sunt disjuncte.

## 6. Promisiunea monică și testele locale

Dacă D₃₅ e fix, absorbim D₃₅ x³⁵ printr-o translație locală. Rămân două grade ≤34. La interfața cu un bit selectat bugetul devine 103 tăieturi per T. Pentru grad r între 2 și 6 avem cel puțin 34(2ʳ−1)+1 tăieturi. Se alege un conjugat K distinct de biții lui D, cu excepția gradului 13 unde D singur este suficient. Pentru cel puțin trei biți distincți rotim după cel mai mare spațiu ciclic. Toate celelalte spații sunt ≤5, deci intervalele se suprapun. Cazul a doi biți opuși este demonstrat separat. Pentru două cuvinte și funcții pătratice, rândul scurt admite acum minimum 70 puncte, iar argumentul devine 103R−34S ≤ 14(N′−1), 41S ≤ 14p. Rezultă tot limita medie de 293,442 T pentru fiecare dintre aceste două modele monice.

Există o extensie condiționată la locatori complet despicați. Presupunem că relațiile de grad boolean ≤6 trebuie să fie adevărate pentru **toate** alegerile a 35 de rădăcini distincte nenule ale locatorului monic și valori K arbitrare nenule pe rădăcini. La rădăcini fixe interpolarea este liniară în aceste 35 de valori. Gradul individual în fiecare valoare este ≤ 2048+1024+512+256+128+64 = 4032, mai mic decât cele 4095 posibilități. Putem extinde întâi la orice K. Apoi coeficienții lui D sunt multiliniari în rădăcini. Gradul individual ≤4032 este sub cele 4061 posibilități chiar după excluderea celorlalte 34 rădăcini. Interpolarea succesivă dă identitate formală. Funcțiile simetrice elementare sunt algebric independente, deoarece monoamele lor dominante în ordine lexicografică sunt produsele primelor j variabile și separă produsele distincte de coeficienți. Relația se extinde la orice D monic. Pentru această observație păstrăm cerința de fază exactă pe toată celula. Nu am presupus că #76 produce efectiv fiecare stare monică pe toate ramurile singulare.

**VERIFIED, la nivel de cuvinte și semne.** `check.py` a rulat prin `python -I -B ..\guard.py check.py` în directorul atribuit, cu mediul din mandat. Ultima rulare a avut RSS maxim 58.011.648 octeți. Rezultatele complete și amprentele sunt în `receipt.json`.

- 107 baze × 4.096 intrări × emitere/închidere × ambele parități, 1.753.088 comparații de fază. Toți cei 8.765.440 de coeficienți HMR verificați sunt zero. Rutarea simbolică a parității și inversa au trecut pe 4.096 măști.
- Pentru blocul de 71 am verificat 4.095 măști nenule, două roluri × 4.096 cuvinte w cu κ simbolic pe 12 biți și 512 perechi independente de polinoame D,K cu măști variabile. Corecția HMR finală pe 12 termeni a trecut. Verificarea prin bază acoperă 33.554.432 perechi normalizate cu rol inclus.
- Eșantionul local wₖ² cu sămânța 0x76D310 din `council/chair/projective.py` a dat 102.400 locatori monici. Pe blocul de 107, 83.046 poziții au fost rădăcini, dintre care 742 la închidere. Zero diferențe pentru identitatea de câmp și cea binară.
- Am verificat și toate cele 14 valori Df din textul `audit/ranks76.json` al arhivei, opt cazuri S1 și șase S3. Cele două manifeste din sursă acoperă 12. Perechile (batch, lane) suplimentare sunt (4,255) și (101,98). Toate cele 14 au trecut și comparația scalară independentă. Am testat locatorii de la ieșirea modelului de cuvinte. Nu am reluat etapele precedente, măștile istorice ori circuitul integral.

**Consecință.** O nouă căutare de ponderi, spectre locale sau algoritmi de eliminare în aceleași 14 fire nu poate trece pragul în modelele de mai sus. O direcție în afara lor este să păstrăm un termen între două puncte care devine produsul necesar numai pe subspațiul controalelor finale și să-i demonstrăm separat ștergerea. Nu am o asemenea schemă calificată. Nu am produs un circuit, nu am accesat fișiere de circuit și nu am rulat verificatorul oficial.

