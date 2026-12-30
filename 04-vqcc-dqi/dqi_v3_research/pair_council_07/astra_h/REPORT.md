<!-- SPDX-License-Identifier: Apache-2.0 -->
# H cu pivot în date și o singură scară proiectivă

**VERIFIED, operația locală H.** Am obținut **780.350 T pe sens la Q=876** pentru S↔(N,D) și **786.524 T pe sens** pentru S↔(S₀…₃₄,D). Am verificat pe planuri de biți ambele sensuri, inclusiv restaurarea auxiliarelor și fiecare coeficient de fază HMR, pe **102.657 de intrări**. Zero diferențe. [Jurnalul testului](receipt.json) și [interfața pentru integrare](handoff.json) separă cele două ieșiri.

**PROJECTED, comparația cu R5.** Pe cele 102.440 de intrări comune coincid SHA-256 pentru perechi, S, N și D. Față de [modelul de 3.215.440 T din R5](../../pair_council_05/receipts/linked_H.json), diferența la portul (N,D) este **2.435.090 T pe sens**, un raport de 4,12051. Valoarea R5 este proiecția publicată, fără o nouă simulare a ei. Costul curent numără porțile taxate ale programului binar, cu schimbările liniare CX grupate. Nu am produs un circuit în format de concurs.

**Buget.** H singur costă **1.560.700 T dus–întors** la portul pentru turn. Plafonul pentru H, ambele transferuri și inversele lor este strict sub 251.855,432078 T. Această construcție nu se încadrează nici cu transferuri gratuite. Nu propun build și nu atribui scor. Eliminarea completă a conversiei dintre A și B ar economisi 17.100 T pe sens. Numai produsele principale din seria de la §5 costă 501.774 T. Pentru acest plan, o optimizare limitată la marcaje sau la scalari nu poate acoperi diferența.

| Operație | T la dus | T la retur | HMR pe sens |
|---|---:|---:|---:|
| Rotație și activare | 31.650 | 31.650 | 0 |
| Inversul activat în serie | 10.608 | 10.608 | 0 |
| Coeficientul de capăt | 47.544 | 47.544 | 5.076 |
| Produse pe blocuri | 501.774 | 501.774 | 38.136 |
| Marcajele seriei | 28.481 | 28.481 | 2.278 |
| A↔B | 17.100 | 17.100 | 1.260 |
| Marcajele eliminării | 28.481 | 28.481 | 2.278 |
| Scalarii eliminării | 23.940 | 23.940 | 840 |
| Adunările controlate de grade | 69.586 | 69.586 | 7.140 |
| Schimburile la pivot | 21.186 | 21.186 | 0 |
| **H până la (N,D)** | **780.350** | **780.350** | **57.008** |
| Adaptor opțional pentru momente mici | 6.174 | 6.174 | 0 |

La portul pentru turn, 721.166 CCX și 59.184 CSWAP pe sens. Seria până la A cere 620.057 T, iar eliminarea B↔(N,D) costă 143.193 T. Cele 11.947 produse principale se împart în 6.615, 4.093 și 1.239 la d=2,4,16. Testul verifică 11.675.238.400 coeficienți HMR pe rândurile ponderate în ambele sensuri și 11.704.540.512 pe întregul lot. În lotul ponderat, 769 de rânduri au un bloc de grad peste 1, iar două au câte două. Lotul suplimentar atinge fiecare prim grad 1…35, intrarea nulă și până la 17 blocuri lungi într-un rând. Toate aceste situații plătesc același circuit.

Timpul măsurat de guard a fost 331,481 s cu un procesor logic, RSS maxim 157.765.632 octeți. Numărul de CX și adâncimea nu au fost măsurate.

## 1. Contract și porturi

Lucrez în K=GF(4096), baza 0x1053, caracteristică doi. Toate buclele programului au limite publice. Variabilele de eroare x,g sunt folosite exclusiv la construcția probelor și a referințelor. Intrarea circuitului constă din cele 70 de cuvinte S, fiecare de 12 biți.

Cu z=1/X, pun f=1+D₃₄z+…+D₀z³⁵, g=N₃₄+…+N₀z³⁴. Atunci

    C = Σ_{i=0}^{69} Sᵢ zⁱ = g/f mod z⁷⁰.

Aici g este un polinom, iar gₓ desemnează reziduul de la poziția x. La k poziții nenule reale, D=X^(35−k)∏(X+x) și N=Σgₓ D/(X+x). După întoarcerea coeficienților, gradele efective sunt k și cel mult k−1. Nu există factor comun rămas în f,g, fiindcă N(x)=gₓD′(x)≠0 la o poziție reală.

Programul construiește H prin două drumuri către aceeași stare B. Literele A și B de aici denumesc numai stări interne.

    S ── serie ──> A ── conversie ──> B <── eliminare ── (N,D)
                                                           ↕
                                                      (S₀…₃₄,D)

* La dreapta, primele 35 de cuvinte din program sunt N₃₄,…,N₀. Ultimele 35 sunt D₀,…,D₃₄. Inversarea statică a primei liste dă exact interfața ascendentă cerută pentru [transferul în turn](../../pair_council_06/synthesis/SYNTHESIS.md). Coeficientul monic nu se transmite.
* A are 840 de fire și contorul Kc de șase biți. B are în plus p pe 12 biți. În B p este nenul și Kc=k pe domeniul admis. Ambele vin din calcul. La interfețele publice rămân doar cele 840 de fire de date.
* Dusul folosește seria, conversia și eliminarea în sens invers. Returul folosește eliminarea, conversia inversă și seria inversă. Fiecare operație plătește controalele și recuperarea temporarelor din datele vii. Nu se citesc jurnalul celuilalt sens, pozițiile, k ori numărătorul de referință.
* Portul alternativ cu momente mici folosește transformarea triunghiulară verificată în R5. În acest raport îl taxez o singură dată pe direcție când este ales. Pentru transferul R6 prin (N,D) se oprește înainte de adaptor.

## 2. Identitatea care leagă cele două drumuri

La pasul public t, înaintea emiterii unui cuvânt, avem f(0)=p≠0, g(0)=a, Kc suma gradelor blocurilor deja începute și

    δ = 1+t−2 Kc,         C = p² g/f,         w = C(0) = p a.

Inițial p=1 și Kc=0. Pivotăm dacă 2 Kc≤t și a≠0. Prin p≠0, testul poate folosi w în loc de a. Fără pivot, f rămâne, emitem p a în A și facem

    λ = a/p,       g ← (g+λ f)/z,       C ← (C+w)/z.

La pivot, se schimbă f cu g, inclusiv p cu a. Se emite tot w=p a în A, cu valorile dinaintea schimbului. Regula între valorile vechi și cele noi este

    λ = p/a,       f' = g,       g' = (f+λ g)/z,       p'=a,
    C' = (w²/C+w)/z,              Kc' = t+1−Kc.

Identitatea se obține substituind în (p')²g'/f'. Schimbul și eliminarea sunt aceeași operație pe ambele ramuri după ce alegem ordinea. Firul W[t] va conține λ în starea B. În niciun pas nu împart toate cuvintele dintr-un polinom la pivot. Fiecare pereche potrivită execută o singură adunare a produsului λ·fⱼ în gⱼ.

**De ce funcționează la orice grad.** Consider o graniță între blocuri, cu Kc=s și t=2s. Dacă gradul rămas este r=k−s>0, f are grad r, g are grad r−h pentru un h∈[1,r]. Primele h−1 constante sunt zero, apoi la t=2s+h−1 apare primul pivot. Kc devine s+h, δ devine 1−h. Urmează exact h pași fără pivot, inclusiv când unele constante sunt nule. Aceștia termină împărțirea polinomială în ordinea de la z=0. La granița următoare f are grad r−h, g are grad cel mult r−h−1. Eliminarea păstrează coprimalitatea, deoarece f(0)≠0, iar împărțirea exactă prin z a celui de-al doilea polinom nu introduce factori comuni. La r−h=0, g este zero. Dacă era deja r=0, toate constantele rămase sunt zero, iar p rămâne viu până la conversie.

**Suprascrierea în eliminare.** Stochez g₀,… începând la W[t], f₁,… de la W[69] către stânga. Gradele cu locuri de umplere sunt F=35−Kc și G=34−t+Kc, cu F+G=69−t. Până la epuizarea suportului, gradele efective sunt cel mult F și G. După epuizare sufixul este zero și nu mai există pivot. La schimb inversez toate perechile W[t+j] și W[70−j] pentru 1≤j≤⌊(69−t)/2⌋. O porțiune mediană nepereche își schimbă și ea orientarea corect. Coeficientul W[t] se schimbă cu p. Împart numai W[t] la p actual, obțin λ. Aplic adunarea numai când

    j ≤ min(F,G)   ⇔   t+j−34 ≤ Kc ≤ 35−j.

Fără schimb, dacă G<F atunci a=0, deci nu există termeni noi în porțiunea mediană. Cu schimb, f este polinomul mai scurt. La ieșire începerea la t+1 realizează exact divizarea prin z. În sens invers recuperez mai întâi Kc anterior și W[t] din înregistrare. Refac adunările, înmulțesc λ cu p și refac schimbul. Predicatele de schimb coincid înainte și după schimb, deoarece ambele constante schimbate sunt nenule pe ramura activă.

## 3. Cum dispare ambiguitatea contorului

Un bloc de grad h început la indicele de pereche s emite natural

    0^(h−1), w, q₁,…,qₕ,      w≠0.

Înregistrarea după rutare este

    (w,q₁), (0,q₂), …, (0,qₕ).

Aceeași regulă se aplică valorilor λ de pe celălalt drum. La codarea fiecărui W[t] execut trei pași reversibili. Nu se memorează bitul de pivotare peste acești pași.

1. Dacă 2 Kc<t, copiez prin XOR W[t] în W[2 Kc] la un început posibil de bloc. Pentru 2 Kc>t+1 schimb W[t] cu W[2(t−Kc)+1]. Cazurile sunt disjuncte. Se omit adresele imposibile public. În primul caz, dacă W[t]≠0, ținta era unul dintre zerourile care preced pivotul. În al doilea caz, al j-lea q pentru j<h ocupă poziția sa impară definitivă, lăsând în W[t] un zero. Această țintă era zero fie de la începutul blocului, fie prin mutarea precedentă.
2. Numai dacă W[t] este acum nenul, aplic reflexia Kc←t+1−Kc modulo 64. Mai poate fi nenul ultimul qₕ, dar atunci 2 Kc=t+1 și reflexia nu schimbă nimic. Testul de nenul se șterge din același W[t].
3. Cu noul Kc, pentru i=2(t+1−Kc)<t, adun W[i] în W[t]. La pivot cu h>1 aceasta șterge copia veche. La continuare W[i] este următorul marker zero din același bloc. Pivotul h=1 și ultimul q nu cer mutări.

La retur aplic 3, 2, 1. În special, reflexia se decide din W[t] **după** refacerea copiei. Nu cer să recuperez ramura doar din λ și δ nou. Un contraexemplu pentru acea cerință mai puternică exista deja în [sinteza R5](../../pair_council_05/synthesis/SYNTHESIS_1.md). Controlul fiecărei adrese se obține coborând un arbore binar pe cei șase biți, cu câte un AND per prefix intern necesar. După copilul 1, bitul părintelui schimbă prin XOR controlul pentru copilul 0. Un HMR se plătește cu produsul dintre controlul părintelui și complementul bitului.

## 4. Conversia dintre A și B

Pornește cu p=1 într-un cuvânt separat. La fiecare pereche (u,v) din A execut

    u ← u/p
    dacă u≠0 schimb (u,p)
    u ← u/p
    v ← v/p².

La un marker nenul, u inițial este p_vechi·a. După schimb, p devine a și u devine p_vechi. Valoarea finală a lui u este λ=p_vechi/a. La un marker nul, u rămâne nul și p este neschimbat. Toate pozițiile impare sunt constante de pași fără schimb și folosesc p actual. De aceea v/p² produce exact λ. La ieșire p și contorul sunt cele ale eliminării. Reciproc, înmulțesc u,v cu p,p², schimb dacă u≠0 și înmulțesc u cu noul p. Recuperez toate marcajele și p=1.

Ultimele două împărțiri ale unei perechi și prima împărțire a perechii următoare au același divizor de bază. Le grupez în 36 de apeluri pe cele 105 ținte. O inversare în loc a lui p se face la începutul grupului și una la sfârșit. Aceste normalizări au număr liniar în lungimea intrării.

## 5. Seria fără scalarea sufixului

Este suficientă o singură inversare de serie pentru o pereche de pași t=2s și t+1. Pentru Kc>s nu poate fi pivot în pereche. Pentru Kc≤s luăm primul dintre cele două cuvinte care este nenul. Dacă primul e zero, rotesc controlat sufixul la stânga cu o poziție. Ultima poziție devine zero și este exclusă din aritmetică. Dacă ambele sunt zero, inversul totalizat este zero și întreaga operație este identitatea. Deciziile se pot șterge după rotația inversă, deoarece primii doi coeficienți ai unei serii inversate în această convenție sunt neschimbați.

Pentru prefix activ cu termen constant a≠0, trebuie realizat C←a²/C, cu lungimea L rămasă. Rezerv b=1/a pentru această unică inversare de serie. Când nu există pivot pun b=0. Pentru d=2,4,16 aplic pe coeficienții încă nenormalizați

    Cᵢ ← Cᵢ + bᵈ Σ_{j≥1, dj≤i} Cⱼᵈ C_{i−dj}.

Factorul formal înmulțit la fiecare pas este 1+bᵈ(C+a)ᵈ. Pentru b=1/a, el este (C/a)ᵈ și constanta a rămâne fixă. Prin compunere, C/a se ridică la 3·5·17=255. În caracteristică doi o serie unitară este 1 la puterea 256 modulo z⁷⁰. Rezultatul este exact a²/C, cu aceeași diagonală la termenul constant și la primul termen liniar. Această operație este involutivă, astfel încât la retur putem folosi același algoritm după desfacerea celor două marcaje. Pentru d≥L nu există termeni noi.

**Termenul de la capăt.** Pentru lungimea publică n=70−t, calculez separat ieșirea de indice n−1 înaintea blocului 0…n−2. O activez numai dacă nu s-a rotit. Suma se formează într-un cuvânt, se înmulțește controlat cu bᵈ și se măsoară abia când toate sursele necesare corecției sunt intacte. Evitarea acestei trunchieri ar suprascrie markerul zero al pivotului impar.

### Produsul pe blocuri

Într-un interval de lungime l cu originea u aleg o tăietură m strict mai mare decât R=⌊(l−1)/d⌋. Execut întâi dreapta, apoi contribuția din stânga în dreapta, apoi stânga. Orice indice global j din factorul Frobenius al unei contribuții în acest interval satisface j≤R<m. Toate aceste cuvinte sunt astfel intacte. Al doilea operand vine din intervalul stâng. Nu este necesar ca cei doi operanzi să fie disjuncți între ei, deoarece primul se înmulțește întâi cu bᵈ într-un temporar separat. Ambele surse sunt disjuncte de destinații.

Pentru o clasă de rest modulo d scriu x₀,…,x_{a−1} în stânga și y₀,…,y_{c−1} în dreapta. Contribuția este

    yᵢ += Σ_{v=0}^{a−1} xᵥ bᵈ C_{a+i−v}ᵈ,     0 ≤ i < c.

Cum a+c−1≤R folosesc R puncte α, cu polinoame Lagrange Lα de grad sub R. O singură dată pe α pentru toate clasele pregătesc

    rα = bᵈ Σ_{j=1}^R [X^(j−1)] Lα · Cⱼᵈ.

Pentru fiecare clasă adun rα·Σᵥ xᵥ α^(a−1−v) în ieșiri cu ponderile αⁱ. Identitatea rezultă interpolând X^(a−1−v+i). Codul aplică Frobenius după combinarea cuvintelor Cⱼ. În consecință coeficienții formei dinaintea lui Frobenius sunt rădăcinile de ordin d ale ponderilor Lagrange, obținute prin puterea 4096/d. Am verificat tensorul fiecărui bloc folosit, inclusiv cazurile cu o singură ieșire. Pentru blocuri mici, același planificator compară și costul pregătirii directe a lui bᵈ Cⱼᵈ o dată pentru mai multe ținte. Nicio alegere de plan nu depinde de valorile intrării.

**Schimbarea de ordin.** Un nod de lungime l are cel mult (1+d)⌊(l−1)/d⌋ produse, cel mult 1,5 l. Tăietura echilibrată este permisă la fiecare d. O etapă costă astfel O(n log n) produse la lungimea n, inclusiv termenul separat de la capăt. Pentru extensia la lungime variabilă, d=2,4,16,256,… până la atingerea preciziei dă O(log log n) etape. Suma pe pozițiile de perechi este O(n² log n log log n) produse de corp, față de ordinul cubic al enumerării separate a fiecărui termen din R5. Afirmația de ordin presupune destule puncte de interpolare în corp și compară produsele, fără a evalua numărul de CX. Pentru instanța fixă sunt suficiente trei etape. Nu folosesc o afirmație despre grade nelimitate la corp fix.

## 6. Resurse la nivel de biți

* [Nucleul de porți](gates.py) rezervă 840 de fire de date și cel mult 36 de fire reutilizabile. Un fir eliberat este verificat la zero. Schimbările binare de bază realizabile prin CX sunt simulate prin forme liniare grupate. Pentru o pereche de forme nenule distincte, independența peste GF(2) permite aducerea pe două fire printr-o schimbare inversabilă de bază. O direcție nenulă de ieșire se realizează prin conjugarea unei singure ținte. Nu se rezervă un cuvânt cu toate evaluările simultan. În cazul a două forme egale este suficient un CX.
* [Constantele](field.py) importă tensorul local de 42 CCX pentru produsul din K și lanțul de norme din [R2](../../pair_council_02/chair/retain.py). Testul verifică bazele pentru produsele de dimensiune 3, 6 și 12. Pentru termenul de capăt unde cele două intrări pot fi același cuvânt, am verificat că fiecare dintre cele 42 de forme este distinctă de transformata sa prin fiecare Frobenius folosit.
* Pentru p↔p⁻¹ în loc, obțin norma m și inversa n în două cuvinte de câte șase biți. Desfac cele două componente ale conjugatului. Pentru fiecare componentă x calculez y=n x și anulez x prin m y. Apoi anulez m folosind n și n prin norma rezultatului. Costul este 15+30+4·15+30+15=150 CCX cu 18 temporari. La zero toate produsele sunt zero. Împreună cu p pe 12 biți și contorul pe șase biți, atinge Q=876. În seria activată folosesc altă inversare, prin norma mascată, la 156 CCX pe apel XOR.
* La transferul scalar, după obținerea rezultatului într-un temporar, schimb registrul cu temporarul și măsor vechiul cuvânt. Corecția fiecărui rezultat HMR se obține din produsul cu factorul reciproc, după ce acesta a fost refăcut pe firele vii. La ștergerea unui produs obișnuit, sursele sunt încă vii, iar fiecare coeficient este o formă pătratică, deci corectabil prin Z și CZ condiționate clasic. Păstrez valoarea măsurată numai în simulator pentru comparație. Valoarea anterioară măsurării rămâne exclusiv în instrumentul de verificare. Rezultatul HMR controlează corecția Clifford.
* Un test cu r controale folosește un lanț de r−2 biți curați și 2r−3 CCX pentru r≥2. La eliminare, intervalele indicilor potriviți sunt imbricate. Păstrez un singur bit, îl actualizez când se elimină capetele și îl șterg din ultimul interval. Toate schimburile controlate se numără pe biți. Nu folosesc CCZ.

## 7. Verificare și reproducere

Fișierele [check.py](check.py), [program.py](program.py), [gates.py](gates.py) și [field.py](field.py) reproduc circuitul pe planuri de biți și testele. Comanda unică din PowerShell este

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\astra_h'; $env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
~~~

Scriptul ia exact primele 102.440 de rânduri din [dual.inputs()](../../pair_council_03/chair/dual.py), dintre care 102.400 ponderate și 40 dirijate. Folosește [ponderile și tensorul R2](../../pair_council_02/chair/check.py). Adaugă 217 teste, între care fiecare grad 0…35 cu reziduuri Lagrange, toate valorile primului salt pentru suport de grad 35, reziduuri egale, perechi care coincid pe prefixe lungi și probe cu sămânță fixă. Lotul suplimentar nu este o estimare de probabilitate. Pachetele cu toate valorile x,g servesc numai la construcția S și a rezultatului așteptat. Testul verifică independent cele patru amprente comune din [R5](../../pair_council_05/receipts/linked_H.json).

La dus, programul verifică k după ultima codare, păstrează o amprentă a lui A și o referință de simulator a stării B, consumă starea efectivă prin eliminarea inversă, verifică N,D, apoi execută adaptorul. La retur creează un alt circuit din cele 70 de cuvinte (S₀…₃₄,D), cu toate auxiliarele proaspete. Verifică mai întâi N,D și cele 858 de fire de la întâlnire, apoi amprenta lui A de pe lotul comun și toate momentele la sfârșit. Comparațiile sunt exterioare circuitului. Niciuna nu alimentează porțile. Pentru a repeta testul trebuie păstrate modulele și datele locale din rundele anterioare la pozițiile lor. RSS și durata din JSON pot varia.

**Proveniență.** Punctele de plecare sunt [recursia lui H din R5](../../pair_council_05/astra_link/MATH.md), [programul R5](../../pair_council_05/astra_link/bridge.py), [reprezentarea cu perechi în oglindă](../../pair_council_05/gemini_hankel/check.py), [convenția R6 pentru numărătoare](../../pair_council_06/chair/TAIL.md), [rezultatele și bugetul R6](../../pair_council_06/RESULTS.md) și [limita comprimării pe un singur coeficient](../../pair_council_06/chair/OBSTRUCTION.md). Nicio valoare memorată a unei frontiere h=6 sau h=9 nu este operand. Nu afirm prioritate bibliografică. Aritmetica, programul de suprascriere și verificarea locală de aici se limitează la instanța publică din [mandat](../BRIEF.md).

**Delimitarea accesului.** În primul apel, înainte să citesc restricția de căi din mandat, am interogat și registrul general al memoriei Codex din profilul Windows. Nu am folosit rezultate din el pentru cercetare. Toate fișierele create sau modificate sunt în astra_h. După citirea mandatului, inspecția de proiect a rămas în arborele tri-model-blitz. Fără GPU, agenți suplimentari, KMB, verificator oficial, instalări sau publicare.


