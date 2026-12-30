<!-- SPDX-License-Identifier: Apache-2.0 -->
# Asamblarea predărilor

## 1. Nucleul Hankel și interfața monică

**VERIFIED.** Am reprodus [experimentul Astra](../astra_trace/REPORT.md) cu registrul de 70 de cuvinte și 96 de biți suplimentari. Fișierele originale ale autorului au rămas intacte. Verificarea a regăsit [rezultatele](../astra_trace/receipt.json) pe 102.400 de probe din distribuția wₖ² și 14 martori istorici. Suplimentar, pentru fiecare dintre cele 153 de tranziții între grade au trecut 34 de coloane unitate și două intrări mixte, în total 5.508 probe dirijate ale nucleului. Acestea testează tranzițiile separat. Nu acoperă toate secvențele posibile de salturi.

Am conectat apoi algoritmul de deplasare direct la un numărător asociat locatorului monic și la ieșirea din baza J în [splice.py](splice.py). Circuitul primește fie D monic cu N₀, fie D monic cu primele 35 de momente. A doua variantă include construcția și ștergerea lui N₀. În ambele, cele 35 de cuvinte finale conțin K₀ în convenția x·eₓ. Un marker de fază liniară separă sensurile. Generarea lui D și scanarea tuturor punctelor rămân în afara circuitului.

### Care conversii se anulează

Fie μ(z) seria rădăcinilor pătrate ale primelor 35 de momente. În notația din [derivare](DERIVARE.md), scriem L(t)=tA(t²)+B₀(t²) cu A monic de grad 17. Steaua inversează ordinea coeficienților folosind gradul fixat, 17 pentru A și B₀, 35 pentru L și 34 pentru N₀. În F[z]/(z³⁵) avem

    L*(z) = A*(z²) + z B₀*(z²)
    (√coef N₀)*(z) = L*(z) μ(z)
    dual(z) = (1 + z B₀*(z²)/A*(z²)) μ(z).

Așadar produsul A*(z²) dual(z) este exact numărătorul inversat, după aplicarea rădăcinii pe coeficienți. Termenul constant H=μ₀ se păstrează separat. Îl scoatem din componenta pară adunând H·A. În același pas producem b=B₀+γA, unde γ este coeficientul de grad 17 al lui B₀. Acumulăm ambele produse prin aceeași primitivă de margine din #76. Sursa este indicată în [joint.py](joint.py) și [NOTICE](../NOTICE).

Cele două numărătoare reduse sunt deja resturile cerute de algoritmul Astra. Pe fiecare rând, circuitul înlocuiește progresiv partea de grad mare a restului cu soluția, în ordine descrescătoare. Pe ieșire mutăm H în față și inversăm ordinea celor 17 perechi. Transformarea b→h₁…h₁₇, aplicarea lui J și refacerea lui B₀ închid blocul. La întoarcere se inversează aceste transformări și se execută operațiile pe date în timpul refacerii generatorilor. Selecția folosește fanioane calculate pe fire, inclusiv în cele 409 traiectorii cu salturi. Nicio decizie de grad din referința numerică nu intră în circuit.

### Registrul exact al porților

**VERIFIED pentru acest modul**, cu referințe generate independent de traseul de porți. [Recipisă](../receipts/splice.json).

| Operație | T pe sens | T dus și întors |
|---|---:|---:|
| Din D și momente în D și N₀, doar pentru această intrare | 6.174 | 12.348 |
| Separarea simultană cu H și γ | 1.173 | 2.346 |
| Deplasările celor două rânduri și generatorilor, inclusiv contoare și refacere | 2.020.326 | 4.040.652 |
| Din b în cele 17 momente proprii | 2.268 | 4.536 |
| J pe cele 35 de cuvinte | 5.418 | 10.836 |
| Refacerea lui B₀ | 2.478 | 4.956 |
| **Total pentru intrarea D,N₀** | **2.031.663** | **4.063.326** |
| **Total pentru intrarea D și primele momente** | **2.037.837** | **4.075.674** |

Apelarea separată a transformărilor din [chart.py](chart.py) și a celor două rezolvări din [check.py](../astra_trace/check.py) are un registru însumat de 31.584+2×2.029.398=4.090.380 T. Păstrând aceleași intrări din momente se elimină **14.706 T locale**. Comparația cu 4.063.326 direct ar atribui pe nedrept prețul de 12.348 T al construirii și restaurării numărătorului unei optimizări. Diferența locală nu este o economie față de #76.

Vârful este 936 Q. Fiecare dintre cele 243.408 de semne HMR pe probă a fost verificat separat. Au rezultat 24.928.386.912 verificări și zero erori de valoare, de fază sau de curățare pe aceleași 102.414 probe locale. Repetarea asupra acelorași intrări confirmă reproductibilitatea. Nu mărește eșantionul independent. Rețeaua liniară comprimată a multiplicatorului fusese comparată cu porțile explicite pe toate cele 144 de perechi de vectori de bază. Nu s-a evaluat întregul flux clasic de măști.

### Ce ar trebui schimbat pentru un rezultat competitiv

**PROJECTED, condiționat de model.** Cu frontul separat din [screen.csv](../receipts/screen.csv) care livrează D,N₀ și cu frontierele măsurate la 22.674 T, pentru operațiile dintre ele rămân strict sub 47.743,301 T la 936 Q. Acesta este cel mai generos plafon dintre lățimile 936…1.150. Dacă se schimbă și lățimea nucleului, maximul în intervalul 889…1.150 este 62.728,818 T la 889 Q.

Pe traseul cu 17 pași de grad unu, presupunem actualizări biliniare generice separate pe pași, la 42 T pe produs de corp. Dăm gratuit generatorii, inversele, semnalizarea și toate controalele. Fiecare rând folosește un cuvânt x și 16 actualizări joase cu factori normalizați. Suprascrierea propriei poziții adaugă x·p/r. Când tratăm cei 17 factori drept intrări libere, cele două rânduri au împreună 34 de monomii distincte xⱼcᵢ. Prin independența formelor, rangul necesar este cel puțin 34, inclusiv dacă se partajează produse între rânduri în pasul respectiv. Pentru 17 pași în ambele sensuri, tariful este cel puțin **48.552 T**. La 936 Q depășirea este deja 808,699 T. Cel mai mare Q la care trece doar acest test este 931. În modelul separat care taxează și refacerea generatorilor, doar părțile joase cer 88.704 T la ambele sensuri și depășesc chiar plafonul de la 889 Q.

Concluzia privește actualizările generice separate și aceste frontiere. O reprezentare în care poziția diagonală rămâne scalată, relații algebrice între factori, calcule comune între pași sau un front diferit schimbă ipotezele. Păstrăm împachetarea și egalitatea dintre intrări pentru evaluarea acestor alternative. Respingem circuitul cu parcurgerea tuturor perechilor de grade.


## 2. Aceeași pereche Padé pentru front și S3

Am reprodus independent [fuziunea cu cofactor](../astra_lift/REPORT.md) și [codificarea dualului S3](../astra_s3/REPORT.md). La o verificare preliminară, comparația numărătorului fizic a eșuat. Lipsea din formulă chiar factorul de completare din #76. Comparația corectată verifică întregul numărător modulo locatorul său, cu factorul și scara terminalului. Toate rulările finale au trecut.

**VERIFIED, algebră.** Scriem L(t)=B(X)+tA(X), X=t², λ=A₁₇ nenul, β=B₁₇. Alegem C cu BC≡1 mod A și grad C<17. Din cele 36 de cuvinte ale lui L construim

    d = A/λ,      q = λB + βA,      n = q⁻¹ mod d = C/λ.
    sᵢ = [X^−i] n/d,    i=1…34.

Termenii de grad 17 din q se anulează. Date fiind numai s, λ și β, obținem din convergentul de ordin 17 numitorul monic d și cofactorul q pentru care nq≡1 mod d. Gradul este exact 17 deoarece n și d sunt prime între ele. Dacă două fracții proprii cu numitori de grad cel mult 17 au 34 de momente identice, diferența lor are ordin cel puțin 35 la infinit și numitor de grad cel mult 34. Numărătorul diferenței trebuie să fie zero. Nu cerem nesingularitatea minorilor intermediari.

Reconstrucția este A=λd, B=q/λ+βd. Perechea (d,q) este exact orientarea cerută de fuziunea Padé. În [cross.py](cross.py) construim n prin trecerea de inversare din frontul Astra, trecem prin cele patru coloane ale lui S3 și refacem L fără intrarea originală. Apoi produsele Bézout restituie ambele sarcini. Acest test extinde verificarea pentru ieșirea din coordonatele compacte de la 1.038 de instanțe native la toate cele 102.414 locale, cu un algoritm diferit de eliminarea gaussiană a celor patru coloane. [Recipisă](../receipts/cross.json).

În convenția terminalului #76 amprenta K₇₆ este 7087d4bccdcd295a2d1fd57295b33a8cdd309cb537d18a90d7417aead4fd0285. În convenția monică nouă, polinomul evaluat are factorul P². Pe suportul fizic am verificat congruența U·K_nou≡K₇₆ modulo locatorul fără completare. În total sunt 3.179.405 poziții fizice cu multiplicitatea probelor, verificate prin congruențe polinomiale. Polinoamele cu completări diferite pot avea coeficienți diferiți. Compensarea publică U la scanare și evaluarea fazei finale pe toate firele rămân de integrat.

Această legătură elimină nevoia de a furniza L ca intrare auxiliară a inversei algebrice. Calculul lui s și refacerea pe porți, controlul gradului și corecțiile de fază ale recurenței nu au preț verificat.

## 3. Transformarea gradului lipsă în completare fără rădăcini multiple

Notăm a=35−k. Frontul cu completarea Xᵃ dă D=Xᵃd₀ și N=Xᵃn₀. În 90.091 dintre cele 102.414 intrări locale, a≥2. Atunci D și D′ au un factor comun. Această situație apare chiar dacă toate momentele au fost refăcute corect. Înlocuim Xᵃ în ambele polinoame cu același Fₐ monic de grad a, fără factori multipli, fără rădăcini în corpul de bază nenul și fără factori comuni cu locurile publice. Funcția N/D rămâne identică. Pe orice rădăcină fizică, raportul N/D′ este de asemenea neschimbat. La rădăcinile adăugate raportul este zero.

### 3.1. Circuit complet pentru conversia perechii deja formate

**VERIFIED pe porți.** [bridge.py](bridge.py) pornește numai de la 70 de cuvinte, cu coeficientul monic implicit. Completarea binară folosește X pentru bitul 0 și câte un produs Gᵣ de r/2 cuadratice distincte X²+X+d cu urmă absolută a lui d egală cu unu, pentru r=32,16,8,4,2. Toate blocurile sunt disjuncte. Constantele sunt în [recipisă](../receipts/bridge.json).

La fiecare r în ordine descrescătoare, primele r cuvinte ale lui D sunt nule exact când restul gradului de completat este cel puțin r. Sub acest control, pentru fiecare cuvânt de intrare de grad i≥r distribuim contribuția coeficienților inferiori ai lui Gᵣ la gradele i−r…i−1. Parcurgerea lui i este crescătoare. Sursele mai mari rămân nemodificate până la utilizare. O conjugare cu CX distribuie fiecare bit printr-un singur CCX. Termenul monic implicit cere doar CX. Ștergem controlul testând restul lui D la prima cuadratică proprie blocului, pe două cuvinte existente. Acea cuadratică nu poate divide locatorul fizic sau alt bloc. La retur ordinea este inversată și rolul testelor se schimbă.

| Porți taxate | T pe sens |
|---|---:|
| Testele de prefix, inclusiv refacerea grupelor | 1.339 |
| Actualizarea ambelor polinoame | 2.712 |
| Cinci teste de divizibilitate | 115 |
| **Total** | **4.166** |

Vârful este 887 Q, cu 47 de auxiliare peste cele 840 de date. Ambele sensuri costă 8.332 T. Au trecut 102.400 de probe ponderate, 14 martori istorici și 631 de probe dirijate cu toate cele 36 de grade, inclusiv k=0. Cele 267.917.000 verificări individuale HMR includ ambele sensuri. Toate diferențele de valoare, fază și conținut auxiliar sunt zero. Acesta este un circuit pentru schimbarea completării. Nu realizează simultan frontul și S3.

### 3.2. Pregătirea la baza recurenței

La sfârșitul calculului fracției continue putem porni de la perechea (Fₐ,0). Fiecare revenire dintr-un cât b execută (U,V)↦(bU+V,U) urmată de normalizare. Operația este omogenă în ambele argumente și factorul comun monic nu schimbă normalizarea. Întreaga cale propagă Fₐ. Același argument se aplică transferului dintre copiii de la rădăcină. Nu mai este necesară schimbarea completării după ce produsul a fost calculat. Într-un circuit, poziția și dimensiunea copilului terminal trebuie determinate coerent.

**VERIFIED, familie rară.** Pentru a=0 sau 1 folosim 1 și X. Pentru restul am găsit Fₐ=Xᵃ+u(a)X+v(a) în reprezentarea GF(4096) cu modul 0x1053. Fiecare bit activ din a contribuie prin XOR la (u,v).

| Greutatea bitului | u | v |
|---:|---:|---:|
| 2 | 1 | 2055 |
| 4 | 6 | 20 |
| 8 | 13 | 3107 |
| 16 | 577 | 771 |
| 32 | 2 | 45 |

Pentru a par pozitiv, F′ₐ=u(a)≠0. Pentru a impar peste unu, Fₐ+XF′ₐ=v(a)≠0. [Căutarea](seed.py) verifică determinist fiecare polinom în toate cele 4.096 de puncte și la toate cele opt locuri publice. Cu cei cinci biți ai lui ⌊a/2⌋ disponibili și poziția monică pregătită, adunarea celor două cuvinte folosește 29 CX pe sens, 0 T, 0 HMR, la 845 Q locale. Prețul nu include extragerea sau ștergerea celor cinci biți. [Test de porți](../receipts/seed.json).

**VERIFIED pe cuvinte.** [seeded.py](seeded.py) pornește de la cele 70 de momente, introduce Fₐ înainte de întoarcerea din fracția continuă a copilului drept, execută transferul cu cofactor, reface momentele în ordinea inițială din D,N și verifică S3 compact. La cele 102.414 intrări s-au recuperat exact 102.376 de tăieturi la 18 și 38 la 17. În 154 din cele 631 de teste dirijate tăietura este nulă și referința rezolvă direct problema întreagă. Această cale alternativă nu are implementare coerentă. Am confirmat aceeași convenție a ieșirilor la pozițiile fizice. [Recipisă](../receipts/seeded.json).

### 3.3. Completarea care permite ștergerea registrelor de grad

**VERIFIED pe două circuite izolate.** Cu familia binară din 3.1 putem pregăti Fₐ la baza recurenței și apoi șterge toți cei șase biți ai lui a folosind D final. În [flags.py](flags.py) dezvoltăm bit cu bit coeficienții inferiori ai lui Fₐ prin forma algebrică normală pe cele 36 de măști valide. Toate submăștile unei măști valide sunt valide. Evaluăm o dată fiecare dintre cele 36−1−6=29 de monomii neliniare și plătim semnul prin CZ înainte de a elibera produsul. Pentru ștergere, testăm D(0)=0 și divizibilitatea prin prima cuadratică din fiecare dintre cele cinci blocuri. Cele șase rezultate sunt exact biții lui a.

- Pregătirea cu cei șase biți furnizați costă 29 T pe sens, vârf 850 Q.
- Ștergerea lor din D costă 11+5×23=126 T pe sens, vârf 868 Q.
- Cele două componente însumează 310 T dus și întors. Toate cele 30.707.410 verificări individuale HMR au trecut. Inversa Padé pornită numai din ieșirea completată a restituit momentele. [Recipisă](../receipts/flags.json).

**PROJECTED.** Pentru a înlocui varianta de 8.332 T prin componentele de 310 T trebuie ca furnizarea, păstrarea și rutarea registrului de grad prin recurență să coste împreună sub 8.022 T suplimentare, la aceeași lățime, cu aceeași reprezentare la frontieră și aceleași celelalte costuri. Acest prag compară două programe noi. Nicio sumă de aici nu se scade din #76. Completarea rară din 3.2 și citirea biților din 3.3 folosesc factori diferiți și nu pot fi contabilizate împreună.

## 4. Filtrul de cost după primele trei predări

**PROJECTED.** În modelul de fuziuni separate al frontului, cel mai bun arbore la 906 Q cere 225.076 T pentru un buget de 173.910,156 T. Tariful include doar celulele de transfer, cele două aplicații distincte ale numitorului și frunzele. Din cei 225.076 T, 114.840 sunt fuziunile, 101.136 cele două aplicații și 9.100 frunzele. Acest model oferă deja gratuit completarea. Noua pregătire nu închide deficitul.

În S3 separat, o singură etapă de produse mixte presupune că niciun rezultat mixt nu intră în următorul produs, iar calculul controalelor pure este separat. Programul costă cel puțin 96.450 T la 889 Q. Modelul care păstrează locatorul accesibil liniar și reface integral cofactorii la fiecare grupă depășește bugetul chiar acordând gratuit returul. Cel mai bun punct din cele 92 analizate este la 945 Q cu cinci grupe. Aceste calcule nu exclud o recurență cu stare comună care rescrie generatorii odată cu datele.

Următoarea condiție pentru integrare este un program care actualizează reziduul și cofactorul în aceeași trecere și menține biții de grad în spațiul deja disponibil. Pe traseul cu 906 Q ar trebui economisite peste 51.165,84 T în modelul anterior înainte de adăugarea operațiilor lipsă. Rezultatele se verifică împreună prin [assembly_check.py](assembly_check.py).
