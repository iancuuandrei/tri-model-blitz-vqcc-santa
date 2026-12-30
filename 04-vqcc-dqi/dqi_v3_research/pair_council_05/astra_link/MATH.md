<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două rezultate pentru H

Folosesc corpul cu modul 0x1053. Pozițiile reale sunt distincte și nenule. Fiecare are greutate g nenulă. Pozițiile lipsă au poziția și greutatea zero.

## 1. Un program fix pentru H în exact 70 de cuvinte de date

Scriu

    F(X) = Σ Sᵢ X^(-1-i) = N(X) / D(X)
    D = X^(35-k) ∏ (X+x)
    N = Σ g D/(X+x).

La intrare sunt disponibile doar primele 70 de cuvinte din serie. La ieșirea intermediară vreau D monic de grad 35 și N de grad sub 35. Toți coeficienții dominanți monici sunt impliciți. La fiecare punct real N(x)=gD′(x)≠0. Prin urmare gradul redus este k. Pentru x=0 nu e nevoie de evaluarea acestei formule. Factorul comun X^(35−k) se păstrează în ambele polinoame.

### Recursia de valori

La capacitate n, o serie strict proprie de grad redus t≤n este dată până la X^(-2n). Dacă primele n cuvinte sunt zero, atunci seria este nulă. Într-adevăr un numărător nenul de grad l și un numitor monic de grad t ar da un prim coeficient nenul la h=t−l≤n. În cazul nul las cele 2n cuvinte zero, interpretate ca N=0 și D=Xⁿ.

Altfel fie a coeficientul lui X^(-h), primul nenul. Cu umplere până la n, scriu N=aE pentru E monic de grad n−h. Atunci

    a/F = D/E = Q + P/E,     Q monic de grad h,   deg P<n−h.

Dacă E are grad zero, P=0. Gradul redus al lui P/E este t−h. Motivul este gcd(E,P)=gcd(E,D), inclusiv toate zerourile de umplere. Recursia determină deci chiar E,P cu umplerea inițială.

Pun z=1/X și c(z)=F/(a zʰ). Termenul constant este unu. Din 2n momente cunosc c până la gradul 2n−h inclusiv. În inversa 1/c, primele h cuvinte după constanta unu sunt q₁,…,qₕ din Q=Xʰ+q₁X^(h−1)+…+qₕ. Rămân exact 2(n−h) cuvinte, seria lui P/E. Fiecare pas este reversibil, deoarece inversarea în inelul trunchiat al seriilor cu termen constant unu este involutivă și a rămâne viu.

### Împachetarea marchează începuturile fără o stivă de decizii

Programul [bridge.py](bridge.py) iterează un cursor public j=0,…,34 și n=35−j. La coborâre, pe sufixul de 2n cuvinte se scriu primele h perechi în ordinea

    (0,q₁), …, (0,qₕ₋₁), (a,qₕ).

Pentru h=1 se scrie doar ultima pereche. Seria copilului rămâne continuă în sufixul următor. Cursorul este activ la j=0 sau dacă primul cuvânt al perechii anterioare este nenul. Astfel exact h−1 poziții interne sunt inactive, iar următorul cursor activ este j+h. Un copil nul lasă zero în fiecare pereche și dezactivează tot restul. La urcare, j=34,…,0, prima componentă a unui copil devine numărătorul său în ordine descrescătoare. Testul citește perechea **anterioară**, încă intactă. La un salt intern ea conține zero. Rezultatul unui pas activ are aceleași h−1 zerouri urmate de a pe primele componente. Această invariantă servește și la inversare.

Mai exact, la coborâre registrul de șase biți h este inițial zero. La cursor activ fac XOR cu indicele 1…n al primului nenul din primele n cuvinte consecutive. La cursor inactiv sau fără pivot rezultatul este zero. După transformare repet testul pe n cuvinte din doi în doi, începând cu primul. Se anulează h. La urcare ambele teste folosesc prima coloană a perechilor. Dacă o intrare în afara promisiunii are primul bloc nul și al doilea nenul, un cursor activ fără pivot intercalează cele două blocuri de lungime n, păstrând toți markerii nuli. La cursor inactiv nu schimbă nimic. Astfel există o extensie coerentă și pe asemenea cuvinte.

### Coborârea pe registre

1. La fiecare pas rotesc sufixul la stânga cu h−1, folosind o rotație fixă la dreapta și șase rotații binare controlate de biții lui h. Când h=0 rotația fixă se desface la sfârșit. Primul cuvânt la h>0 este a. Împart toate celelalte 2n−1 cuvinte la a sub controlul h≠0, inclusiv zerourile mutate la capăt.
2. Lucrez cu 1+Σ cᵢzⁱ. Pentru p=1,2,4, în această ordine, pun d=2ᵖ și aplic ridicarea la puterea 1+d. Pentru i descrescător de la 2n−1 la d, formez în temporarul de 12 biți Δ=Σ_{j≥1, dj≤i} cⱼᵈ c_{i−dj}, cu c₀=1. Îl adun în cᵢ numai dacă 1≤h≤2n−i și îl desfac. Toți indicii citiți sunt sub i. Nicio intrare folosită de Δ nu s-a modificat înainte de desfacere.
3. Produsul exponenților este 3·5·17=255. În caracteristică doi c²⁵⁶=1 modulo z⁷⁰. Precizia necesară este cel mult z⁷⁰. Rezultatul este 1/c, cu zerourile terminale lăsate intacte. Rotez la loc și intercalez primele două blocuri de lungime h prin permutări controlate testate pe fiecare lungime publică posibilă. Testele au toate preț, și pe intrările cu h=1.

### Urcarea pe registre

La început primele h perechi conțin codul de mai sus, iar copilul are perechile (Pᵢ,Eᵢ), cu indici descrescători ai gradului. Eᵢ este coeficientul de ordin i sub termenul dominant, Pᵢ corespunde gradului n−h−i. Fac schimb în perechile cu indice i>h numai dacă h>0. Rotez coloana întâi la stânga cu h. Apar

    coloana 1       E₁,…,Eₙ₋ₕ, 0,…,0, a
    coloana 2       y₁,…,yₙ = q₁,…,qₕ, P₁,…,Pₙ₋ₕ.

Pentru j=n−1,…,1 pregătesc z=[h≥j] yⱼ într-un cuvânt temporar, apoi adun z Eᵢ în y_{j+i} pentru 1≤i≤n−j. Eᵢ peste grad este zero și poziția lui a nu este citită. Refac temporarul din yⱼ, încă intact. La h>0 adun și Eᵢ la yᵢ pentru i<n. Rezultatul este exact Q E+P, inclusiv termenii în care unul dintre polinoame contribuie cu unu. Înmulțesc controlat coloana întâi fără ultima poziție cu a, apoi o rotesc înapoi. Obțin N=aE și D=QE+P în cele două coloane. La h=0 toate modificările au efect net zero. Inversa folosește pașii în ordine inversă și schimbă înmulțirile cu împărțirile. Nu cere niciun jurnal de ramificații.

### Ultima conversie dacă se cere H standard

Fie dᵢ=D_{35−i}. Din N/D obțin Sⱼ=N_{34−j}+Σ_{i=1}^j dᵢ S_{j−i} pentru j=0,…,34. Acesta e un sistem triunghiular unitar. Într-un bloc de lungime l împart la m=⌊l/2⌋, rezolv stânga, adun în dreapta contribuția din stânga, apoi rezolv dreapta. Pentru transferul de la stânga la dreapta adun în componenta i suma Σⱼ Sⱼ d_{m+i−j}, cu j=0,…,m−1 și i=0,…,l−m−1, indici locali pentru S.

Pentru α în l−1 puncte distincte, Lα polinomul lui Lagrange, calculez produsele

    (Σⱼ Sⱼ α^(m−1−j)) · (Σₜ [Xᵗ]Lα d_{t+1})

și le distribui cu ponderi αⁱ la ieșiri. Interpolarea lui X^(m−1−j+i) verifică formula. Sursele și țintele sunt disjuncte. O schimbare de bază binară inversabilă expune fiecare formă de rang 12, iar α⁰=1 permite distribuția prin conjugări cu CX. Numărul de produse f(l)=f(m)+f(l−m)+l−1, f(1)=0, dă f(35)=147, f(33)=135 și f(5)=8. Nu se rezervă niciun cuvânt suplimentar. Funcția transpose_plan verifică tensorul fiecărui bloc folosit de H.

La ieșire permutarea statică a perechilor intercalate pune mai întâi S₀…S₃₄ și apoi D₀…D₃₄. Pentru interfața cu numărător se inversează doar ordinea separată a fiecărei coloane, fără conversia triunghiulară.

### Resursele programului și statutul probei

- Cele 70 de cuvinte ocupă firele 0…839. Rezerv 840…845 pentru h. Restul 846…875 sunt reutilizate între macrooperații. Niciun spectator ocupat nu intră în suma firelor curate.
- Pentru index, B₀ este bitul activ, Bᵢ=Bᵢ₋₁·[cuvântul i=0]. Adun i controlat de Bᵢ₋₁⊕Bᵢ în h. Păstrez doar ultimul B al fiecărui bloc de șase și desfac intermediarii. Recalculez blocurile în ordine inversă pentru a anula capetele. Sunt cel mult 12 biți pentru indicatori și 11 pentru lanțul AND al celor 13 controale. Un X cu k≥2 controale cere 2k−3 CCX și k−2 biți curați prin calcul, comutare și desfacere. Comparațiile pe h folosesc descompunerea intervalului în prefixe binare disjuncte.
- Pentru a aduna inversul totalizat într-un registru de 12 biți folosesc tensorii N,T,Z,W,H din [Retain](../../pair_council_02/chair/retain.py). Dimensiunile sunt 6+3+3+6+12=30. Desfac W,Z,T,N după producerea inversului, deci rămân 12 vii. Costul este 2(15+6+3+12)+30=102 T. După transferuri șterg inversul tot cu 102 T. La transfer se folosesc acești 12 biți, controlul și un produs de 12 biți. Calculez temporarul cu un factor, schimb condiționat ținta cu temporarul și factorul cu inversul său, refac temporarul la zero prin al doilea produs, apoi refac factorii. Două produse și trei schimburi controlate costă 120 T pe cuvânt. La control inactiv chiar un divizor zero este sigur.
- Produsele peste cuvinte independente folosesc 42 CCX. La același cuvânt cu Frobenius, o pereche de forme binare egale dă CX, iar două forme distincte, nenule, sunt independente și cer un singur CCX după schimbarea de bază. Verificarea primitivă enumeră toate cele 4096 de intrări pentru fiecare asemenea putere. Contorul folosește doar coincidențe de forme stabilite înainte de execuție.
- Tot H este coerent, cu zero HMR. Este un program explicit pe macrooperații reversibile, cu numărare prin descompuneri constructive. Simularea lui H e pe cuvinte, iar cele două tabele de logaritmi sunt strict o metodă CPU de evaluare a produselor. Nicio adresare dependentă de date nu intră în circuit. Nu revendic reluare binară ponderată pentru H.

Chiar dacă toți ceilalți pași ar fi gratuiți, cele 35² transferuri de normalizare ale coborârii costă 147.000 T pe sens. Aceasta exclude întreaga schemă concretă la bugetul indicat. Nu este o limită pentru metode care evită normalizarea repetată sau schimbă costul transferului.


## 2. Cât de greu este să se închidă faza HMR

Rezultatele de mai jos privesc exclusiv funcțiile pe intrările admise. Nu presupun că o stare nevalidă ar fi prelucrată în vreun fel anume. Lucrez peste F₂ pentru gradele binare. Pentru vectori de biți din F folosesc echivalent măști de forma Tr(c x). Urma absolută induce o împerechere nedegenerată. Într-adevăr polinomul urmei are grad 2048 și nu se anulează pe toate elementele corpului, iar înmulțirea cu un scalar nenul le permută.

### Teorema pentru orice numărător ponderat

Fie w o funcție fixată și nenulă pe toate pozițiile posibile. Păstrez N_w=Σ g w(x) D/(X+x) și D. O mască a celor 70 de momente este dată de

    P(X)=Σ₀⁶⁹ cᵢ Xⁱ,    f=Tr(Σ₀⁶⁹ cᵢ Sᵢ).

Fie G polinomul unic de grad cel mult 4094 care reprezintă P/w pe F*. Luăm gradul polinomului zero egal cu −∞.

**Pentru 1≤d≤11, f are grad binar cel mult d pe starea (N_w,D) dacă și numai dacă deg G ≤ 2ᵈ−2.**

**Suficiență.** Dezvolt N_w/D la infinit cu z=1/X. În coeficienții numitorului dⱼ=D_{35−j} pun c(z)=1+Σⱼ dⱼ zʲ. Modulo z^(i+1), inversa lui c este produsul factorilor c(z)^(2ᵏ) pentru 2ᵏ≤i. Fiecare factor este afin pe biți prin Frobenius. Ca să obțin un termen de grad binar l trebuie să iau termeni neconstanți din cel puțin l factori, deci exponentul lui z este cel puțin 1+2+…+2^(l−1)=2ˡ−1. Coeficientul de ordin i din 1/c are grad cel mult ⌊log₂(i+1)⌋. Înmulțirea cu un coeficient din N_w mai adaugă cel mult unu. Acum f este urma combinației cu coeficienții lui G din momentele ponderate de w. Pentru deg G≤2ᵈ−2 gradul este cel mult d.

**Necesitate.** La un suport fix de k puncte, amplitudinile nenule sunt independente. Un polinom de grad ≤11 în 12 biți care se anulează la toate valorile nenule se anulează și la zero, prin suma XOR pe cele 4096 de valori. În particular pot extinde identitățile în fiecare amplitudine la zero. În cele două familii următoare e suficientă aceeași extensie în parametrul z al numărătorului, la z=0. Pentru z≠0 toate amplitudinile construite sunt reale, nenule.

- La k=1 iau D=X³⁴(X+x) și N_w=z X³⁴. Rezultă f=Tr(z G(x)). Intrarea depinde afin de perechea binară de cuvinte (z,x).
- La k=2, fixez arbitrar y≠0 și aleg D=X³³(X+x)(X+y), N_w=z X³³. Cele două greutăți ponderate gₓw(x),gᵧw(y) sunt z/(x+y). Pe x≠0,y obțin f=Tr(z Jᵧ(x)) unde

      Jᵧ(X)=(G(X)+G(y))/(X+y).

Pentru orice diferență în z între zero și un vector al bazei binare, gradul scade cu cel puțin unu. Prin dualitatea urmei, toate coordonatele lui G în prima familie și ale lui Jᵧ în a doua admit un polinom de grad binar ≤d−1 în x pe domeniul respectiv. Oricare asemenea polinom se scrie în corp prin puteri cu exponenți de greutate binară ≤d−1. Fiecare formă liniară este o sumă de puteri Frobenius, iar transporturile ciclice modulo 4095 nu cresc greutatea. Cel mai mare exponent permis este cel mult 4092, deoarece d−1≤10.

În prima familie, 4095 de argumente nenule determină G de grad ≤4094. În a doua, Jᵧ are grad ≤4093 și este determinat de cele 4094 de argumente nenule diferite de y. Așadar coeficientul lui X^b, b=2ᵈ−1, lipsește din ambele polinoame, fiindcă b are d biți nenuli. Dacă G=Σ gⱼ Xʲ, a doua anulare dă

    0 = [Xᵇ]Jᵧ = Σ_{j>b} gⱼ y^(j−1−b),    pentru toate y≠0.

Gradul sumei este sub 4095. Toți gⱼ cu j>b sunt zero. Prima anulare dă și g_b=0. Aceasta încheie demonstrația.

**Consecințe pentru cele două ponderi din consiliu.**

- Pentru w=1 și P≠0 de grad i, gradul exact este 1+⌊log₂(i+1)⌋. La i=0 masca este liniară neconstantă. Pentru d=1…7, rangurile celor 840 de coordonate modulo polinoame de grad ≤d sunt, în ordine, 828, 804, 756, 660, 468, 84, 0. Toate cele 420 de direcții din S₃₅…S₆₉ sunt independente modulo grad 5.
- Pentru A=X³⁵+2, B=X³⁵+4 și w=AB, condiția la d=11 ar implica deg G≤2046. Cum wG=P pe F* și ambele au grad sub 4095, egalitatea ar fi polinomială. Dar deg w=70 și deg P≤69. Rămâne numai masca nulă. **Toate cele 840 de direcții sunt independente modulo gradul 11.** Pentru w=A sau B separat rămân 420 independente, deoarece multiplii de grad ≤69 ai unui polinom monic de grad 35 au dimensiunea 35 peste F.
- Partea de necesitate rămâne valabilă la tăietura q² și după extragerea primei perechi. Martorii au k≤2, deci perechea este (0,0), q=X², R=0, E=D/X⁴, iar N_w are cel puțin factorul X³³. Împărțirea la q doar mută două poziții, ambele amplitudini și corecția sunt zero. Pe aceste subfamilii toate noile fire sunt în continuare afine în (z,x) la y fix.

[Programul de martori](witness.py) verifică și un minor independent pentru ponderile A,B,AB. Cu Y=X³⁵, Y¹¹⁷=1 pe F*, inversa lui Y+c are coeficienții c^(116−j)/(1+c^117). Pentru AB folosesc (1/A+1/B)/6. Cele 70 de linii de la exponentul 2065 până la 2134 din reprezentările reduse Xⁱ/w trebuie toate să fie zero pentru un grad binar ≤11. Ele dau rangul 70 peste F la produsul AB.

### Tăieturile care păstrează momentele mici

Consider mai întâi un număr r de rădăcini reale distincte. Prin Vandermonde, pentru D fix momentele mici formează coordonate liniare inversabile ale amplitudinilor. Dacă o funcție pătratică a registrelor vii explică o mască a momentelor mari, egalitatea se extinde la toate amplitudinile, inclusiv zero, prin argumentul XOR de mai sus. La diferența între valoarea zero și z ori un vector canonic al momentelor mici, dependența de celelalte registre ar trebui să fie afină. Testarea tuturor z reduce condiția prin urmă la o egalitate în F.

Pun hⱼ=[zʲ]1/∏(1+xz). Pentru vectorul canonic al ultimului moment mic, valorile mari S_r,S_{r+1},… sunt h₁,h₂,… . La deplasarea unei singure rădăcini x, notând K restul, avem

    hⱼ(x,K)=Σ_{i=0}^j xⁱ h_{j−i}(K).

Intrările D și, la pereche fixă, E,R sunt afine în x. O combinație Σ cⱼ hⱼ ar trebui deci să fie afină în x. Sunt peste 4000 de argumente admise, iar gradul polinomului care reprezintă o funcție afină este cel mult 2048, deci identitatea e polinomială. Dacă cel mai mare indice L cu c_L≠0 nu este putere de doi, termenul dominant e interzis. Dacă L≥4 este putere de doi, coeficientul lui x^(L−1) este c_L h₁(K)+c_{L−1}. Două alegeri ale lui K cu sumă diferită îl împiedică să fie mereu zero. Rămân doar L=1,2.

Pentru vectorul penultimului moment mic, răspunsul la poziția j este h_{j+1}+d₁ hⱼ. La j=2 apare d₃+d₁d₂. Variația a două rădăcini x,y cu restul fix produce termenii x²y+xy². O formă afină în coeficienții lui D, sau ai lui E,R la pereche fixă, poate avea termeni micști doar de tip x^(2ᵏ)y^(2ᵏ). Alternativ, însumez două diferențe mixte cu pași (1,1) și (2,1/2), având același produs. Acestea anulează orice formă afină și dau 2+1/2 nenul pe termenii interziși. Astfel c₂=0.

La ieșirea standard (S₀…S₃₄,D), singurul cuvânt rămas S₃₅=Σ DᵢSᵢ este într-adevăr pătratic. **Rangul exact al celor 420 de coordonate înalte modulo grad doi este 408**.

La ieșirea din odd_even, D=q²E+qR, q=X²+sX+p. Coeficientul lui S₀ în S₃₅ este D₀=pR₀+p²E₀. Pentru o pereche fixă (1,2) sau (1,3), diferențele cofactorilor C cu toate celelalte 33 de rădăcini mai mari generează întregul spațiu al polinoamelor de grad <33. Într-adevăr, aleg 33 de etichete distincte 100…132. Produsele care omit câte una formează o bază prin evaluare pe aceste etichete. Înmulțirea fiecăruia cu X+x și schimbarea lui x între două valori mari dă orice multiplu al produsului prin diferență. Pentru fiecare diferență prescrisă se poate alege o pereche disjunctă de etichetele mici.

Obțin astfel ΔC=1 prin sumarea unor perechi de suporturi. Rezultă ΔR₀=1, ΔR₁=ΔE=0, pentru ambele perechi selectate. Diferența în D₀ este p și se schimbă la schimbarea lui b. Nicio formă afină în (R,E) și în firele perechii nu poate face aceasta. Sunt acoperite SP, AB și AB cu p păstrat. **Rangul devine 420**.

După contractions rămân S₀…S₃₂,M₀,M₁. Cele două contracții M sunt unitriunghiulare în S₃₃,S₃₄ la cofactor fix. Pot pune M=0 prin extensia în amplitudini. Aceasta anulează ambele amplitudini selectate, pentru că a,b sunt distincte, iar C(a),C(b) nenule. Se aplică argumentul de la r=33 pentru C și S₃₃…S₆₉. La ultima coloană C₀=R₀+pE₀ aleg în loc ΔC=q pentru fiecare pereche, deci ΔE₀=1 și ΔR=0. Diferența se schimbă din nou cu p. **Rangul este 444/444.** Aceeași restricție funcționează cu amplitudinile convertite și cu R,E încă vii.

### Ce înseamnă pentru măsurători

Dacă un grup de fire se măsoară simultan prin HMR și se plătește numai cu faze Z și CZ condiționate clasic pe firele vii descrise, fiecare paritate care poate rezulta trebuie să fie cel mult pătratică, până la o constantă globală. Acesta e motivul pentru care testez toate combinațiile liniare. Nici o schimbare liniară a bazei biților măsurați nu reduce rangurile. Rezultatul nu exclude auxiliare neliniare, corecții cu T sau măsurători intercalate cu alte transformări. De exemplu, cu o copie completă a lui D încă lângă toate cele 70 de momente, recurența ar plăti fiecare moment în ordine descrescătoare din cele 35 anterioare. Acea coexistență brută ar cere 1260 de fire.

În sensul opus, o funcție neconstantă doar a suportului nu poate avea grad ≤11 în momente. Există două suporturi, unul obținut din celălalt prin adăugarea unei singure poziții, pe care funcția diferă. Variația celor 12 biți ai amplitudinii acelei poziții lasă momentele afine și funcția egală cu un test nenul sau complementul său. Pentru masca unui coeficient D_{35−j} se obține chiar grad cel puțin 12j. Pe j poziții variabile, coeficientul este produsul etichetelor înmulțit cu produsul celor j teste nenule. Se poate alege ultima etichetă astfel încât masca să dea unu, deoarece lipsesc cel mult 35 de etichete și există 2048 de valori admise de o formă liniară nenulă. Pentru o combinație de coeficienți aleg j maxim, iar termenii cu indici mai mici nu ating gradul 12j. În particular D₀ cere grad cel puțin 420. Nu folosesc această limită ca preț în T.


## 3. Gradul exact în interfața inițială cu momente mici

Pentru o mască f ce folosește măcar un moment înalt, fie 34+L indicele maxim cu c_{34+L}≠0, unde 1≤L≤35. Pe starea (S₀…S₃₄,D), gradul binar minim al lui f este exact

    2 + ⌊log₂ L⌋.

Aceasta întărește analiza de grad doi de mai sus. Rangurile celor 420 de direcții înalte modulo gradele 1,2,…,7 sunt, respectiv, 420, 408, 384, 336, 240, 48, 0.

**Majorare.** În recurența S_{34+L}, coeficientul lui S_{34−t} este Σ_{i=0}^{L−1} d_{i+t+1} h_{L−1−i}, cu dⱼ=0 pentru j>35. Rezultă prin desfacerea recurenței sau prin produs de serii. Limita 1+⌊log₂ L⌋ asupra gradului acestui coeficient urmează din produsul Frobenius pentru h. Un bit al momentului mic mai adaugă unu.

**Minorare.** Pun m=⌊log₂ L⌋ și presupun grad cel mult m+1. Pentru suport complet extind la amplitudini zero și iau diferențe față de câte un moment mic ca în secțiunea anterioară. Astfel toți coeficienții lui P mod D ar avea grad binar cel mult m în D. Într-adevăr, P și restul au aceleași valori pe suport, iar coeficienții restului dau combinația căutată în coordonatele momentelor mici. Diferențele prin întreaga bază a urmei recuperează fiecare coeficient din corp.

Fixez K monic cu 33 de rădăcini distincte nenule. Scriu D=K·J, J=(X+x)(X+y)=X²+uX+v. Dacă P=KQ+T, deg T<33, atunci

    P mod D = T + K (Q mod J).

Rezultă că termenul constant al lui Q mod J este reprezentabil printr-un polinom binar de grad ≤m în (u,v). Pot alege K astfel încât coeficientul lui X^(2ᵐ+1) din Q să fie nenul. Fixez 32 de rădăcini și variez ultima dintre cele 33. Prin împărțire la infinit, acel coeficient este un polinom în ultima rădăcină de grad L−2ᵐ, cu termen dominant c_{34+L}. Sunt mult mai multe opțiuni admise decât rădăcini posibile ale acelui polinom.

Pentru j≥1 termenul constant al lui X^(j+1) mod J este v h_{j−1}(x,y), unde h₀=1, h₁=u și hᵢ=u h_{i−1}+v h_{i−2}. Ca polinom în (u,v), această expresie este omogenă de greutate j+1 cu greutățile 1,2. Include v u^(j−1) cu coeficient unu. Astfel în termenul constant al lui Q mod J apare cu coeficient nenul monomul v u^(2ᵐ−1). Niciun alt grad din Q nu îi poate schimba coeficientul.

Trebuie justificat că perechile admise disting acest monom de polinoame de grad binar mai mic. Într-o rădăcină mobilă, cealaltă fiind fixă, polinomul explicit are grad obișnuit cel mult L≤35, iar presupusul polinom binar de grad ≤m se scrie prin puteri de greutate ≤m≤5, deci grad obișnuit ≤3968. Cele cel puțin 4061 de argumente admise ale primei rădăcini dau identitate polinomială în ea. Apoi același argument o extinde pe a doua la întregul corp. Acest pas folosește numai o identitate între polinoame.

Acum restrâng u și v **independent** la subcorpul GF(64). Orice pătratică monică peste acest subcorp se descompune în GF(4096), inclusiv când are o rădăcină dublă. Prin extinderea tocmai demonstrată putem folosi toate valorile. Exponenții expresiei explicite sunt mai mici de 64 în fiecare variabilă. Expresia binară presupusă, redusă la același tabel de polinoame cu exponenți cel mult 63, are numai monoame cu suma greutăților binare ≤m, prin Frobenius și transport modulo 63. Însă v u^(2ᵐ−1) are greutate m+1. Unicitatea interpolării în cele două variabile dă contradicția.

La starea intermediară q² aceeași minorare se păstrează dacă fixez primele două rădăcini la 1 și 2 în K. Aleg x,y mai mari decât ele, iar pe această familie R,E sunt afine în D la q fix. Limita pentru L=1 se întărește la trei prin martorul separat din secțiunea 2. Nu pretind aceeași majorare generală la q variabil.

