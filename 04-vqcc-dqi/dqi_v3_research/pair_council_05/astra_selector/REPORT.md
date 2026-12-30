<!-- SPDX-License-Identifier: Apache-2.0 -->
# Fᵣ cu un singur contor reversibil

**VERIFIED local.** Am construit XOR-ul cerut la toate cele 16 grade, cu AB la 35,…,9 și SP la 7,5. Costă **1.349.664 T pe sens**, cu vârf local **Q = 876**. Fiecare nivel a trecut pe aceleași 102.400 de probe din wₖ² și 154 dirijate. Zero erori de valoare, restaurare sau fază în domeniul testat. Cel mai scump selector AB, la r = 35, costă 127.995 T pe apel. Este o soluție de referință pentru corectitudine.

**PROJECTED în lanțul R4.** Cele 32 de apeluri adaugă 2.699.328 T. Cu cei 182.794 T importați din R4, subtotalul ajunge la **2.882.122 T înainte de H și H⁻¹**. La r = 35, cu aritmetica AB deja inclusă în subtotalul R4, nivelul ar costa 127.995+8.307 = 136.302 T pe dus și 127.995+8.853 = 136.848 T pe retur. Nu adaug aceste valori din nou. La Q = 876 plafonul comun pentru H, H⁻¹ și cele 32 de apeluri este strict sub 134.442,432078 T. Numai cele 28 de apeluri AB, în clasa cu blocuri directe de până la cinci etichete, cer cel puțin **136.186 T**. Pentru actualizări individuale limita este 227.444 T.

**Prima operație încă neimplementată în lanțul ales este H**, înlocuirea în loc a celor 35 de momente superioare cu coeficienții nemonici ai lui D₃₅. Lipsește și H⁻¹. Chiar rezolvarea lor nu închide deficitul. În varianta mixtă, următorul pas de implementat ar fi comanda comună și actualizarea celor două cuvinte superioare ale lui C. Demonstrația pentru A = B = 0 de mai jos arată că toate cele 396 de coordonate ale lui C la r = 35 sunt independente modulo gradul cinci.

**CERTIFIED.** Rămâne numai arhiva anterioară #76, conform [raportului R4](../../pair_council_04/RESULTS.md). Nu am efectuat o certificare sau un build.

**Rezultat pentru interfața AB din R4.** Selectorul folosește numai D și două ținte XOR, în ambele sensuri. La r = 35, 33 și 31 rămân exact 12 fire curate peste cele 24 de ieșire. La r = 35 împart aceste 12 fire în șapte pentru contor și cinci pentru produse temporare. Nu folosesc valorile g, momentele, pozițiile anterioare sau o listă de rădăcini. Curăț contorul din coeficienții mici ai lui D, fără o nouă căutare a rădăcinilor.

**Prețul elimină această soluție pentru pragul de 290 B.** Chiar dacă s-ar partaja porți între etichete, există o limită pentru întreaga clasă care actualizează separat contribuțiile fiecărei poziții în AB. Limita acoperă inclusiv blocuri de până la cinci poziții. O ieșire care amestecă mai multe blocuri sau depinde de C poate scăpa de ipoteza ei.

[Programul selectorului](check.py) · [Testele](run_checks.py) · [Martorii](witness.py) · [Conexiunea cu R4](bridge.py) · [Registrul](receipt.json) · [Interfața](handoff.json)

## Cum localizez perechea

Scriu D = X^(r−k) ∏(X+x) în ordine crescătoare a coeficienților. Pentru o etichetă publică t din 4095,…,1, h = [D(t)=0] este un bit cuantic. În această ordine b este a (r−1)-a rădăcină nenulă, iar a este a r-a. O poziție neatinsă contribuie zero. Nu trebuie să decid separat dacă există una, două sau mai multe poziții de umplere.

Pun m = ⌈log₂(r−1)⌉, z = 2^m−(r−1) și inițializez prin X un contor de m+1 biți la z. Fie c valoarea lui înainte de eticheta t. La fiecare pas efectuez

    u ← u XOR t·(h AND c_m)
    v ← v XOR t·(h AND c_0 AND … AND c_{m−1})
    c ← c+h                       (adunare de întregi)

Înmulțirea etichetei publice cu un bit selectează t sau zero. Primul produs devine 1 doar la a r-a întâlnire. Al doilea este transportul în c_m, deci apare doar la a (r−1)-a. Când k ≤ r−2 ambele ținte rămân intacte. La k = r−1 doar v se schimbă. La k = r ambele se schimbă, inclusiv pentru etichete alăturate, foarte mari sau egale cu limita câmpului. La toate apelurile c ≤ 2^m+1.

**Fără indicatori suplimentari.** Pentru u aleg un bit nenul al constantei t. Conjug CCX în acel bit cu CX din el spre ceilalți biți activi ai lui t, înainte și după. Pentru v aplic CX din c_m spre fiecare bit activ al lui t înainte și după CCX care schimbă c_m. Fiecare grup scrie numai diferența, chiar pe ținte arbitrare. Variabilele a,b din simulatorul unei iterații sunt aceste diferențe, fără alocare fizică.

### Curățarea contorului

După ultima etichetă am c = z+k. Restitui baza monomială a lui D. Aplic c ← c XOR z și notez vⱼ = (z+j) XOR z. Pentru j = 1,…,r, în această ordine, transpun stările 0 și vⱼ dacă D_(r−j) este nenul.

Pentru j < k contorul se află încă în vₖ, în afara transpoziției. Pentru j = k > 0 coeficientul este produsul rădăcinilor nenule și trec în zero. La toți j > k coeficientul de comandă este zero. Dacă k = 0 toate comenzile sunt zero. Acest argument admite anularea oricâtor alți coeficienți. Transpozițiile sunt permutări pe întregul registru, chiar și în afara promisiunii.

O transpoziție folosește un pivot nenul din vⱼ. Scot prin CX ceilalți biți activi ai vectorului. Inversez pivotul pentru «ceilalți m biți sunt zero» și încă o dată pentru «ceilalți m biți sunt zero și cei 12 biți ai coeficientului sunt zero». Revin prin aceleași CX. Primul indicator se află deja pe drumul celui de-al doilea produs.

### Firele și semnele HMR

La un pas de căutare formez un lanț de L = m+10 produse succesive. Cele 12 intrări complementate ale lui D(t) dau h la produsul 11. Urmează primii m−1 biți ai contorului. Ultimul control disponibil, c_(m−1), dă prin CCX transportul în c_m. Pe returul lanțului adun transportul în fiecare bit inferior prin CX după ultima utilizare a valorii vechi. La o transpoziție folosesc aceeași lungime, începând cu cei m biți nepivot complementați și terminând cu cei 12 ai coeficientului, tot complementați.

O configurație reține pe cel mult K fire anumite produse ale lanțului. Pun sau scot produsul i numai cu predecesorul viu. Prima poziție are cei doi operanzi originali. Funcția `path` face o căutare în lățime în acest graf mic, de la mulțimea vidă până la o configurație cu ultimul produs viu. Parcurg drumul și înapoi. Orice muchie folosește o singură dată CCX și o singură dată HMR cu CZ condiționat de rezultat. Dacă firul măsurat are valoarea f, semnul independent este (−1)^(b·f) pentru rezultatul clasic b. Corecția folosește cei doi factori vii și același b. Simulatorul verifică f XOR (stânga AND dreapta) = 0 înainte de reutilizare. Este necesar un singur rezultat HMR simultan. Nicio decizie clasică nu citește o valoare din superpoziție.

Pentru o lungime de drum P, un pas costă P+2 T, o transpoziție P+1 T. Un apel AB are exact (4095+r)P + 8190+r T și (4095+r)P măsurători. Drumul minim din graf privește exclusiv planificarea acestui lanț. La întoarcere rulez aceeași translație XOR, cu auxiliare curate, pe perechea deja existentă.

Pentru r = 7 și 5 aleg SP. Cele 24 de fire temporare suplimentare de la aceste grade primesc a,b prin AB. Adun s prin CX și p prin cele 42 de produse binare ale multiplicatorului din R2, apoi execut din nou AB pentru a șterge copia. Am taxat ambele apeluri. Nu susțin că acest montaj SP cu 24 de auxiliare suplimentare încape la r = 35.

## Evaluarea lui D este un circuit liniar în loc

Folosesc W₀ = X și Wᵢ₊₁ = (Wᵢ²+Wᵢ)/(Wᵢ²+Wᵢ)(2^(i+1)), unde argumentul 2^(i+1) este eticheta de bază. Inductiv Wᵢ este liniar peste GF(2), are ca nucleu exact etichetele de la 0 la 2^i−1 și ia valoarea 1 în 2^i. Baza Nⱼ = ∏ Wᵢ pentru biții i activi ai lui j este triunghiulară în baza monomială, cu diagonală nenulă. Conversia și inversa folosesc doar CX și X. Coeficientul conducător este cunoscut static, deci nu ocupă niciun fir.

Pe un bloc cu prefix p și i+1 biți inferiori liberi scriu polinomul în această bază ca U + Wᵢ V, cu V stocat peste U în ordinea indicilor. În jumătatea joasă Wᵢ are valoarea fixă g = Wᵢ(p), în cea înaltă g+1. Efectuez succesiv

    U ← U+gV, U ← U+V, recursie pe jumătatea înaltă,
    U ← U+V, recursie pe jumătatea joasă, U ← U+gV.

Dacă V este vid nu modific U. Fiecare produs cu o constantă este o matrice binară fixă între cuvinte distincte. La frunză primul cuvânt este D(t). În simulator referințele la blocurile vechi refolosesc rezultatele CX care se anulează. Nu se alocă un al doilea polinom în circuit. Am verificat transformarea prin toate coloanele binare până la gradul 35 inclusiv și fiecare etichetă nenulă.

## Limita pentru emisie directă pe blocuri

Fie două familii de intrări pentru fiecare r. În prima pun k = r, aleg cele mai mari r−1 etichete drept sufix fix și las y în 1,…,4096−r. Obțin a = y, iar b este fix. În a doua pun k = r−1, o poziție zero și cele mai mari r−2 etichete fixe. Atunci a = 0 și b = y pentru y în 1,…,4097−r. Toate sloturile extrase înaintea nivelului r pot fi zerouri.

Pe fiecare familie coeficienții lui D sunt afini în cei 12 biți ai lui y. Chiar și momentele mici pot fi afine simultan. Aleg pentru rădăcinile reale g(x) = 1/P′(x), unde P este produsul fără umplere. Interpolarea Lagrange dă S₀…S_(k−2) = 0, S_(k−1) = 1 și Sₖ = suma rădăcinilor. Atât ajunge pentru aceste două familii. La retur țintele AB sunt afine și ele. Rezultă un rang de cel mult 26 pentru restricțiile tuturor funcțiilor afine ale registrelor de intrare pe reuniunea familiilor.

Presupun că fiecare bloc public I cu cel mult d etichete adaugă direct u ← u XOR a·[a∈I] și v ← v XOR b·[b∈I]. Diferențele dintre fire înainte și după bloc sunt în spațiul generat de intrări și produsele binare efectuate, chiar dacă nu apar ca fire separate. Pe a doua familie diferențele de pe u sunt zero. Pe prima familie, pentru m etichete mobile în I, diferențele de pe u au rang cel puțin ⌈log₂(m+1)⌉ deoarece trebuie să reprezinte m vectori nenuli distincți. Blocurile au suporturi disjuncte în y. Analog pentru v pe a doua familie. Rangurile se adună prin triunghiularitate.

Fixez rezultatele HMR. X, CX și SWAP nu cresc spațiul modulo funcții afine. CCX și CSWAP introduc fiecare cel mult un produs binar, iar fazele diagonale nu măresc rangul valorilor. Pentru d = 1 rezultă cel puțin (4096−r)+(4097−r)−26 = 8167−2r T pe apel. Pentru d ≤ 5 avem ⌈log₂(m+1)⌉ ≥ 3m/5, deci cel puțin ⌈3(8193−2r)/5⌉−26 T. Aceeași demonstrație pe familia k = r−2 cu două zerouri și o etichetă mobilă adaugă 4098−r−13 direcții la d = 1 dacă se produc și toate testele h. Ultimul moment în plus este afin deoarece polinomul omogen complet de grad doi devine y²+c·y+d cu c,d constante.

Suma pe niveluri se aplică apelurilor separate care încep și termină la interfața R4, fără alte date neliniare păstrate. O codare care amestecă blocurile, un calcul comun cu H, un registru intermediar neliniar sau o altă reprezentare a ieșirilor trebuie analizate separat.


## Ce se poate face dacă păstrez A și B

Fie m′ = r−2, A = D_(r−1), B = D_(r−2). În coordonatele mixte din [R4](../../pair_council_04/astra_domain/REPORT.md), alături de A,B trebuie să apară cei m′ coeficienți nemonici ai lui C = D/q, q = X²+sX+p. Mai întâi exclud o implementare tentantă. Pe cuvintele inferioare ale lui D, cu A = B = 0, transformarea cerută conține drumul

    X^r+X^(r−3) → X^r+X^(r−5) → X^r+X^(r−7).

Am reatașat X^r pentru a interpreta din nou aceeași stare ca intrare. Pentru r ≥ 7, primele două polinoame au cel puțin două zerouri, iar X³+1 și X⁵+1 se descompun complet cu rădăcini simple. Împărțirea prin X² deplasează coeficientul nenul la fiecare pas. Prin urmare transformarea datelor în loc nu este o involuție. Un XOR obișnuit către o țintă disjunctă nu are această problemă.

### Martori la A = B = 0 pentru r = 35 și 33

**VERIFIED prin eliminare finită și demonstrație.** Pentru orice combinație binară nenulă a celor 12(r−2) biți ai lui C, gradul binar minim în locator este cel puțin șase, chiar dacă fixez A și B. Rezultatul se aplică și în prezența momentelor mici restaurate. Certificatul este separat de verificarea circuitului.

Pornesc cu D(λ) = (X⁵+λ)Q, cu Q monic de grad r−5, ambii coeficienți superiori nemonici zero, rădăcini nenule distincte și disjuncte de toate rădăcinile mobile. Fie K = GF(64). Iau λ în μK, μ o putere a cincea nenulă. Ridicarea la puterea cinci permută K* deoarece 5 și 63 sunt coprime. Fiecare λ nenul are cinci rădăcini distincte în corpul mare, iar λ = 0 furnizează cinci zerouri permise. Coeficienții lui D sunt afini în cei șase biți ai lui λ. XOR-ul pe cele 64 de intrări al unui polinom de grad ≤ 5 este zero. Folosesc drept rând suma XOR a fiecărei familii de ieșiri.

Programul [witness.py](witness.py) închide ultimele două rădăcini fixe printr-o ecuație pătratică pentru a impune A = B = 0, verifică ambele împărțiri, apoi face eliminare binară. În registru, ER înseamnă restul R și coeficienții nemonici ai lui E din C = qE+R. Sunt ranguri ale rândurilor efectiv produse, fără extrapolare.

| r | Cuburi cu X⁵ | s,p | C | E,R | s,p,E,R |
|---|---:|---:|---:|---:|---:|
| 35 | 1.001 | 23 | 395 | 371 | 371 |
| 33 | 1.020 | 23 | 371 | 347 | 347 |

**Direcția lipsă are o explicație.** Notez cu ℓ bitul 11 al etichetei. Bitul ℓ(s) este 1 exact când există o singură rădăcină sub 2048, numărând zerourile. Scriu rădăcinile mobile ca κwζⁱ pentru w ∈ K, cu κ⁵ = μ și ζ de ordin cinci. Cei cinci biți ℓ ai acestora depind liniar de w și au paritate zero. Fiecare configurație apare de un număr par de ori deoarece rangul este cel mult patru în șase biți. Suma XOR a lui ℓ(s) este deci zero pe fiecare cub cu X⁵. Această paritate se citește liniar și în C_(m′−1) = s și în E_(r−6) = s² prin inversa pătrării.

**Un singur cub cu X¹³ completează rangul.** Fie η de ordin 13. Ordinul lui 2 modulo 13 este 12, deci 1,…,η¹¹ sunt o bază binară a corpului. Aplicația

    x ↦ (ℓ(x), ℓ(xη), …, ℓ(xη¹²))

este injectivă. Dacă x ≠ 0, primii 12 multipli constituie o bază și o funcțională nenulă nu poate fi zero pe toți. Imaginea este exact codul de lungime 13 cu paritate pară, deoarece suma celor 13 puteri este zero. Cele 13 cuvinte cu o singură poziție zero sunt o singură orbită de rotație. Aleg y cu un asemenea cuvânt și iau λ în y¹³K. Toate valorile nenule sunt puteri de ordin 13 deoarece gcd(13,63)=1. Printre acești 64 de parametri, exact λ = y¹³ are o singură rădăcină mobilă sub 2048. La zero sunt 13 poziții de umplere.

Mai trebuie un Q cu r−13 rădăcini fixe, toate peste 2047, disjuncte de familia mobilă și cu primii doi coeficienți nemonici zero. Urmează o construcție pentru a justifica existența complet pe promisiune.

* Rădăcinile mobile nenule ocupă 13 dintre cele 65 de drepte peste K, anume yηⁱK fără zero. Pe cel mult o dreaptă ℓ se anulează identic, deoarece două drepte distincte generează corpul. Aleg două drepte rămase L și L′, cu ℓ nenulă pe ambele.
* În L′ aleg v ≠ 0 astfel încât v GF(4) stă în nucleul lui ℓ. Ajung două condiții liniare pe șase biți, înmulțind v cu o bază a lui GF(4). Cele 32 de puncte înalte din L′ oferă opt clase disjuncte de câte patru. Polinomul unei clase este X⁴+v³X+constantă. Pentru r = 33 iau cinci clase, pentru r = 35 iau patru.
* La r = 35 lipsesc șase puncte. Pe V = L ∩ ker ℓ forma F(x,y)=ℓ(√(xy)) este alternantă de rang patru. Pe L este nedegenerată deoarece pentru x ≠ 0 aplicația y ↦ √(xy) permută L. Pe hiperplanul V radicalul are dimensiune cel mult unu și cel puțin unu deoarece dimensiunea este impară. Aleg în V patru vectori independenți x,y,z,w cu F(x,y)=1, F(z,w)=0, folosind o pereche simplectică, un vector din a doua pereche și un generator al radicalului. Pun d = √(x²+xy+y²+z²+zw+w²). Atunci ℓ(d)=1. Cele șase puncte d+{x,y,x+y,z,w,z+w} sunt înalte, distincte și aparțin lui L. Suma lor este zero. Suma produselor pe perechi înainte de translație este d², iar translația adaugă 15d², deci o anulează.

Astfel, cubul cu X¹³ are suma XOR a lui ℓ(s) egală cu unu și adaugă o direcție în fiecare dintre ultimele patru coloane ale tabelului. Acest pas este demonstrat algebric, separat de rândurile calculate cu X⁵. Rezultă rangul complet 24 pentru s,p și **396 pentru C la r = 35, respectiv 372 la r = 33**. În coordonatele cu pătratul factorului rămân **372 și 348**. Aceste ultime ranguri sunt exacte. Dacă n = r−4, atunci E_(n−1)=0, E_(n−3)=D_(r−3), iar E_(n−2)=s² și E_(n−4)=D_(r−4)+s⁴+p². Primele două cuvinte sunt afine și ultimele două fac redundanți s,p modulo formele afine. Rubrica din registru «dimensions_after_obvious_relations» este plafonul inițial înainte de folosirea tuturor acestor relații.

Dacă o expresie de grad ≤ 5 în D și momentele restaurate dă o ieșire independentă de amplitudini, fixez suportul și variez o singură amplitudine. Diferența față de valoarea dorită are grad ≤ 5 în 12 biți și este zero în toate cele 4.095 de puncte nenule. Prin suma pe cubul complet este zero și la origine. Repet pentru toate amplitudinile și obțin aceeași expresie cu momentele zero. Acesta este un argument de extensie algebrică. În concluzie, accesul la acești spectatori nu ocolește martorii. Se exclude și o plată HMR exclusiv prin Z și CZ pe locatorul restaurat și pe auxiliare de grad cel mult doi pentru orice paritate nenulă a lui C. Recalcularea intercalată nu este exclusă.


## Construcție alternativă în coordonate mixte

**PROJECTED pentru implementarea pe porți.** Identitățile și planificarea de mai jos dau o transformare la A,B fixe la frontieră. Simulatorul ponderat de mai sus execută AB la gradele mari. Nu atribui variantei mixte măsurătorile AB.

Copiez prin CX A și B în cele 24 de fire de ieșire U,V. Pentru o întâlnire cu t dintre ultimele două rădăcini aplic în ordine

    U ← U+t
    V ← V+tU                 (cu U deja actualizat).

După b și apoi a rezultă U = A+s, V = B+sA+s²+p. Acestea sunt exact C_(m′−1), C_(m′−2). La zero nu este nevoie de operație. Aceeași transformare pornită de la U=V=0 și urmată de V ← V+U² dă s,p pe o țintă curată.

**Comanda comună.** La coborâre e = h AND c_m după propagarea transportului selectează ambele întâlniri. În drumul oglindit, chiar după scoaterea produsului h AND c₀, h este încă viu și s-a eliberat un fir. Formez e acolo, aplic CX din e către biții lui t în U, apoi 12 CCX cu e și forme liniare în U pentru V ← V+e·tU. Matricea înmulțirii cu t este fixă și inversabilă. Pot schimba baza lui U și reveni prin CX. Șterg e prin HMR și CZ pe h,c_m. Nu cer un fir suplimentar și nici nu plătesc vechea comandă pentru a. Costul crește cu 12 T pe etichetă față de AB.

**În ordine inversă.** Din D refăcut încarc z+k prin aceleași transpoziții de curățare în ordine inversă, apoi translația cu z. Complementez contorul pe m+1 biți, astfel încât incrementarea scade valoarea logică. Parcurg etichetele crescător schimbând ordinea copiilor în evaluarea liniară. Înainte de incrementare, h AND complementul bitului superior fizic marchează atât a cât și b. Refolosesc firul liber imediat înainte de formarea produsului h AND c₀. Aplic V ← V+tU, apoi U ← U+t sub această comandă și îi plătesc semnul. La sfârșit contorul fizic este complementul constantei z și se șterge prin X. U,V revin la A,B și dispar prin CX.

**Transformarea celorlalți coeficienți.** După parcurgere, cei 12 biți suplimentari primesc p = B+V+AU+U². Suma s = A+U este o formă liniară. În ordine descrescătoare j = m′−3,…,0 înlocuiesc D_(j+2) cu

    Cⱼ = D_(j+2) + s C_(j+1) + p C_(j+2).

Încep cu U,V vii. La fiecare pas ambii coeficienți din dreapta sunt deja disponibili. Formez s pe U numai pentru primul produs și restabilesc U înaintea celui de-al doilea. Sting D₀ prin pC₀, D₁ prin sC₀+pC₁ și p prin aceeași formulă cu A,B,U,V. Reordonarea firelor livrează (C,A,B). La retur inversez întâi aceste operații, astfel încât D să fie complet înainte de parcurgerea crescătoare. Sunt 2m′+1 produse de câmp pe sens, fără HMR în această porțiune. Ocup cel mult 36 de fire peste registrele de intrare și eliberez toate cele 36 la ieșire.

La r = 35 rezultă 127.995 + 12×4.095 + 42×67 = **179.949 T pe sens** pentru acest F mixt, înainte de amplitudini. Dacă se dorește (s,p,C), substituția triunghiulară în A,B mai costă 42 T. Acest preț ar înlocui selectorul și împărțirea prin q. Nu se adună integral la q² din R4 care a fuzionat împărțirea cu contracțiile. Varianta aleasă pentru bilanțul principal păstrează q² fără nicio suprapunere.

### XOR simetric și pentru ținte arbitrare în 12 fire

Tot **PROJECTED**, două parcurgeri dau și XOR-ul SP strict la gradele mari. La urcare fac u ← u+b prin transportul superior, iar la a fac v ← v+a·u. La urcare a apare înainte de b. Indicatorul lui a este h AND complementul bitului superior fizic după incrementarea contorului complementat. La coborâre omit scrierea lui b și la a fac mai întâi v ← v+a·u, apoi u ← u+a. Indicatorul este h AND bitul superior înainte de incrementare. Sunt aceleași momente de alocare a unui fir pentru comandă. Cele două contribuții la v sunt a·u_inițial și a·(u_inițial+b), deci XOR-ul este p indiferent de ținte. La r = 35 prețul proiectat este 2×(127.995+12×4.095) = 354.270 T pe apel. La r = 7 și 5 folosește mai puține porți montajul cu două cuvinte temporare din simulator.


## Ce am verificat și cum se leagă de R4

[Registrul](receipt.json) conține separat fiecare nivel, drumul de produse, amprentele, distribuția lui k și prețurile. Am construit coeficienții din sufixe exclusiv în producătorul de date al testului. Amprenta locatorului pentru cele 102.440 de intrări comune coincide la fiecare grad cu [frontiera din R3](../../pair_council_03/receipts/locator.json), folosită de [R4](../../pair_council_04/chair/q2chain.py). Cele 114 cazuri dirijate suplimentare din [dual.py](../../pair_council_03/chair/dual.py) includ etichete adiacente jos și sus și ponderi Lagrange. Toate greutățile locale 0,…,r au fost reprezentate la fiecare r. Amprenta SHA-256 a lotului comun de poziții și valori este 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c.

* La fiecare grad am testat exhaustiv pasul de contor și transpoziția elementară pe toate combinațiile dintre cuvântul de 12 biți și contor, inclusiv 524.288 de combinații la r = 35. Pentru evaluarea liniară am comparat 1.769.040 de coloane binare cu înmulțirea în baza polinomială.
* Pe lotul întreg, controlul și plata HMR depind exclusiv de D. Am simulat o singură dată subexpresiile identice pentru dus, retur și ștergerea copiei AB la SP. Am verificat țintele zero, cele cu perechea sau factorul și ținte necurate. Nu însumez reluările identice. Rezultă **112.568.524.800 de coeficienți HMR ponderați verificați**. Numărul de operații fizice HMR este 1.201.828 pe sens. Pe cele 154 de cazuri dirijate am reluat separat nucleul cu două stări inițiale suplimentare ale țintelor.
* [bridge.py](bridge.py) oferă semnătura lui oracle din [square_chunk](../../pair_council_04/chair/q2chain.py) pentru r ≥ 9. Pentru r = 7 și 5, small_sp(value,target,back) operează pe tablourile împachetate la locul apelului choice_xor din [split4.py](../../pair_council_04/chair/split4.py) și [wide4.py](../../pair_council_04/chair/wide4.py). Registrul calls se adună separat, exact o dată, la aritmetica R4. Am testat nucleul op_pair pe frontierele respective. Adaptorul și lanțul complet cu adaptorul nu au fost executate. Niciun fișier anterior nu a fost modificat.
* Reproducerea folosește din directorul alocat mediul obligatoriu din [mandat](../BRIEF.md) și comanda de mai jos. Rularea a ieșit cu cod 0. Guard a raportat 142.229.504 octeți RSS de vârf și 479,96 s. Am păstrat sursa verificată, inclusiv avertismentul Python despre secvența de escape din textul introductiv al comenzii Windows. Avertismentul nu modifică execuția.

    python -I -B ..\guard.py check.py

