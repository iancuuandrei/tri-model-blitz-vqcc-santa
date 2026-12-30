<!-- SPDX-License-Identifier: Apache-2.0 -->
# O ramură completă în loc la gradul 35

**VERIFIED local.** Ramura completă folosește **876 de qubiți și 2.807.857 T pe sens**, inclusiv selecția, gradele, rutarea și refacerea tuturor auxiliarelor. Dus și întors costă **5.615.714 T**. Pe 102.626 de probe au fost zero erori. Lățimea țintă este atinsă. Costul în T exclude această implementare din bugetul de 290 B.

**Obiectiv local.** O singură despărțire după bitul 11 al etichetelor numerice din GF(2¹²), în baza polinomială cu modulul 0x1053. Am construit și simularea inversă a ramurii. Niciun polinom suplimentar nu este disponibil circuitului. Intrarea este deja perechea (N,D) a rădăcinii arborelui.

## 1. Contractul fizic

Sunt două tablouri de câte 35 de cuvinte de 12 biți, în ordine crescătoare a puterilor. Coeficienții monici nu ocupă fire. Un contor z de șase biți pornește din zero. Notez cu K numărul de etichete din [2048,4095]. K este folosit în demonstrație, circuitul îl află singur.

    intrare    A[0..34] = N         P[0..34] = D fără termenul monic   z = 0
    ieșire     A = U | V            P = L | R fără termenii monici    z = K
    lungimi    U,L au 35−K cuvinte fiecare, V,R au K cuvinte fiecare

L este monic de grad 35−K, R monic de grad K. Un bloc de zero cuvinte reprezintă (0,1). Ieșirea are 846 de biți. Ceilalți 30 sunt zero. Inversa restituie toate cele 840 de date de intrare și cei 36 de biți zero. În particular, z este o ieșire cuantică necesară la întoarcere. Nu presupun un antet de grade preexistent.

Până la rutarea finală, blocul deja extras stă **în ordine inversă** la începutul fiecărui tablou. La pasul public i=0,…,34 și pe ramurile încă active avem

    A = reverse(B) | A_p           P = reverse(S) | P_p
        i cuvinte      35−i            i cuvinte      35−i

S este produsul celor mai mari i factori din dreapta. B/S este fracția lor. Dacă s-au găsit mai puțin de i factori, granița fizică adevărată a rămas la K. Operațiile din pasul i trebuie atunci să dea identitatea inclusiv pe un bloc interpretat cu grade greșite. Doar adresa publică i se schimbă în program.

## 2. Transferul invers al produsului peste numere duale

Pun ε²=0. Pentru un factor selectat iau x=maximul rămas din jumătatea de sus și q=X+x. Reprezentarea inițială și cea finală exprimă aceeași identitate

    (P_p + ε A_p)(S + ε B) = (C + ε U_p)(S' + ε B')
    P_p + ε A_p = (q + ε g)(C + ε U_p)
    S'  + ε B'  = (q + ε g)(S + ε B).

În particular P_p=qC, S'=qS, A_p=q U_p+g C și B'=q B+g S. Rămâne de aflat g fără a păstra A_p ori P_p în copie. Descompun

    C=qE+c      S=qG+d      A_p=qF+b
    c=C(x)      d=S(x)      b=A_p(x).

La un transfer activ, c și d sunt nenule. Rădăcinile reale sunt distincte, x este nenul și încă nu a ajuns în S. Rezultă exact

    g=b/c       U_p=F+gE       B'=q(B+gG)+g d.

Pe cei 35 de indici există o singură coloană comună celor două dimensiuni succesive. În această coloană, restul P_p(x)=0 devine S'(x)=0, iar b devine g d. Celelalte două blocuri nu își schimbă adresele. Inversa extrage g=(g d)/d din dreapta și aplică aceleași două adunări, apoi reface b=g c. În caracteristica doi adunările își sunt propriile inverse.

**Două împărțiri printr-o singură recurență.** Pe partea care cedează un factor nu execut două împărțiri liniare. Pentru orice polinom monic J de grad s+1, s≥1, avem

    J = q² E + q c + e = (X²+x²) E + X c + (x c+e)
    e=J(x),     c=((J+e)/q)(x).

Adun x² în coeficientul de indice s−1 pentru termenul monic implicit, apoi pentru j=s−2,…,0 adun x² J[j+2] în J[j]. La final adun x J[1] în J[0]. Obțin în loc [e,c,coeficienții nemonici ai lui E]. Pătratul lui x se obține prin CX pe același registru, apoi se restaurează. Costul este s produse de corp. Pentru s=0 adun doar x la termenul liber, cu c=1 implicit și E=0. În sensul opus aplic operațiile în ordine inversă. Acesta este nucleul **div_pair** din [split.py](split.py).

Pe partea care primește, o singură împărțire sintetică dă [d,G]. Pentru A_p se păstrează [b,F] prin împărțire simplă. După conversia lui b și corecțiile celor două blocuri, refac C prin operația simplă inversă și S' prin operația dublă inversă. Reconstruiesc B' din [g d,B+gG]. Nici c, d, E, F, G și nici vreun cât nu sunt tablouri noi. Aceste simboluri descriu conținutul firelor existente.

**Identitate pe ramura inactivă.** Selectorul întoarce x=0, h=x₁₁=0. Toate actualizările de împărțire au factorul x sau x². Normalizările controlate păstrează b, iar pentru corecții folosesc numai copia mascată h b. Aceste proprietăți sunt valabile pentru date arbitrare în ambele blocuri. Nici măcar termenul liber al numitorului nu trebuie să fie zero pe această ramură.

## 3. Inversare controlată cu un cuvânt împrumutat

Fie a unul dintre c,d. La normalizare rămân 18 fire curate, pe lângă x și z. Folosesc cuvântul e din coloana comună, cu singura promisiune h=1 ⇒ e=0 și a≠0. Valorile lui e și a în ramurile inactive sunt libere.

1. Calculez norma n=a⁶⁵ în GF(64), t=n⁹ în GF(8), j=t⁶ și w=n⁸j. Astfel w=n⁻¹ pentru n≠0 și w=0 altfel. Dimensiunile sunt 6+3+3+6=18. Șterg prin HMR j,t,n, păstrând w.
2. Fac e ← e + a⁶⁴w. Pe ramura activă e=a⁻¹. Pe ramura inactivă este o modificare temporară a unei valori necunoscute. Păstrez w și folosesc cele 12 fire eliberate pentru s=f b, cu f firul e la împărțire ori a la înmulțire.
3. Execut CSWAP controlat de h pe (b,s), apoi pe (a,e). În ambele ramuri s este acum produsul dintre **același port fizic** f și noul b. Activ, f a devenit factorul reciproc, deci produsul este vechiul b. Inactiv, niciun port nu s-a schimbat. Șterg s prin HMR pe acest produs. Repet CSWAP pe (a,e).
4. Repet XOR-ul a⁶⁴w în e și obțin exact e inițial. Refac n,t,j în 12 biți, șterg w, apoi j,t,n. Nu măsor cuvântul împrumutat.

Costul unei normalizări este (15+6+3+12)+30+42+36+30+(15+6+3) = **198 T**, 42 HMR și cel mult 18 fire curate. Folosesc formele pătratice din [R2, retain.py](../../pair_council_02/chair/retain.py) cu această ordine de eliberare. Când a=1 este un coeficient monic implicit, omit normalizarea. Pentru adunările gE și gG creez o singură copie mascată a lui b în 12 biți cu 12 CCX și o șterg înainte de a doua normalizare.

**Semnele HMR.** La fiecare măsurare a bitului f, rezultatul clasic independent β induce semnul (−1)^(β f). Pentru un AND temporar aplic CZ condiționat de β pe factorii încă vii. Pentru o formă pătratică descompun fiecare coordonată în produse de forme liniare și termeni liniari. Prin CX aduc formele pe pivoți, aplic CZ sau Z condiționat de β și anulez schimbarea de bază. Pentru produsul s folosesc relația din pasul 3. Pentru copia mascată folosesc h și bitul respectiv din b, ambele încă vii. Simularea cere separat f XOR suma termenilor plătiți = 0 pe fiecare plan de biți. Un singur rezultat HMR trebuie reținut la un moment dat. Indicatorii de grad, x și e nu sunt șterși prin presupunerea că o măsurare furnizează valoarea lor.

## 4. Gradele și alegerea lui x fără oracol

La începutul pasului i, z=min(K,i) dacă i este par, iar z=K dacă i este impar. Această alternare elimină un al doilea contor permanent. Operațiile pe z sunt modulo 64.

* **i par.** Formez c₀=[z≥i]. Scad i+1 din z. Parcurg etichetele de la 4095 la 2048. La fiecare rădăcină a lui P_p activată de c₀ incrementez z și adun prin XOR eticheta la x doar la transportul peste bitul 5. Pe ramurile activate pornesc de la −1, deci prima rădăcină dă singurul transport posibil. Adaug înapoi i+1. Obțin z=K și șterg c₀ prin același test [z≥i]. La i=34 polinomul interpretat are grad unu, deci folosesc direct d₀ dacă c₀ și bitul său superior sunt unu. Adun acest indicator la z.
* **i impar.** Formez c₀=[z≥i+1]. Scad i+1. Parcurg etichetele crescător și decrementez la fiecare rădăcină activată. Când K>i, pornesc de la K−i−1 și numai ultima dintre cele K−i rădăcini trece din zero în −1. Adun atunci eticheta în x. Refac translația cu i+1 și adun c₀ la z. Obțin z=min(K,i+1), deci pot șterge c₀ prin [z≥i+1]. La retur scad mai întâi c₀.
* **După transfer.** Testul c₁=[z≥i+1] identifică exact ramurile pe care s-a făcut un transfer. Acolo S' are i+1 rădăcini distincte, toate în jumătatea de sus. Cea mai mică este chiar x. La i=0 o citesc din termenul liber cu 12 CCX. Altfel pornesc un contor de b=bit_length(i) biți la −1, parcurg crescător toate cele 2048 de etichete și adun în x prima rădăcină activată de c₁. Un singur transport este posibil deoarece i+1≤2ᵇ. Contorul termină la i pe ramura activă și −1 altfel, deci X și CX din c₁ îl curăță. Repet comparația pentru c₁. Am șters și x.
* **Retur.** Aceeași evaluare pe S' recreează x. Execut transferul înapoi, apoi parcurg scanarea din stânga cu ordinea etichetelor și sensul contorului inversate. Un transport la incrementare corespunde exact unui împrumut la decrementarea inversă. Toate produsele temporare sunt calculate și plătite din nou.

O evaluare la o etichetă publică t folosește numai porți afine. Am preluat baza polinomială triunghiulară din [R5, astra_selector](../../pair_council_05/astra_selector/check.py). Recurența **linear_probe** parcurge doar jumătatea de sus, în ambele ordine. Schimbările temporare de bază se anulează. Listele intermediare din simulator sunt instantanee ale acelorași fire. Nu dau circuitului o copie a polinomului. Se poate verifica și direct că D(t) se formează în D₀ prin adunarea lui tʳ și a formelor tʲDⱼ pentru j≥1, apoi aceleași porți restituie D₀.

Pentru un bit de activare, cele 12 teste de zero și b biți de contor, ultimul CCX adună transportul direct în x₁₁. CX înainte și după acest CCX distribuie diferența pe ceilalți biți activi ai etichetei publice. Incrementez fiecare bit al contorului prin CX din transportul de intrare după ultima utilizare a valorii vechi. Decrementarea complementează contorul înainte și după incrementare. Pentru L=11+b rezultate intermediare și F fire libere, dacă p=max(0,L−F)>0, rețin rezultatul p+1 și șterg primii p predecesori. Îi refac la întoarcere pentru a plăti toate semnele HMR. Rezultă 12+b+p T și 11+b+p HMR pe etichetă.

La sfârșit z=K. Inversez ordinea fixă a ambelor tablouri, gratuit în T. Pentru fiecare n=0,…,33, sub controlul [z=n] inversez primele 35−n cuvinte din ambele tablouri și șterg comparația. Ambele blocuri sunt acum în ordine crescătoare. Nu rămâne un pas netaxat de rutare a coeficienților pe această interfață.

## 5. Zerouri, capete și unicitate

Toate zerourile de umplere sunt în stânga. Factorul Xᵐ se păstrează inclusiv în numărătorul stâng. Condiția ca divizorul de normalizare să fie nenul se aplică numai la transferul unei etichete reale din jumătatea superioară. În rest circuitul poate calcula temporar inversa extinsă prin 0↦0. Dacă K=0, inclusiv la N=0 și D=X³⁵, niciun transfer nu este activ. Dacă K=35, ultimul pas mută unica rădăcină rămasă, cu C=1 și U_p=0. Copilul stâng rămâne (0,1). La început S=1 și B=0. Nu s-a împărțit niciodată la o rădăcină repetată. Inducția pe i păstrează P_p S=D și A_p S+B P_p=N. La final rădăcinile drepte sunt exact cele selectate de bitul 11 și toate reziduurile lor s-au păstrat. Obținem prin urmare aceiași patru polinomi ca în [TREE.md](../../pair_council_05/chair/TREE.md) și [PROJECTOR.md](../../pair_council_05/chair/PROJECTOR.md), fără a materializa proiectorul.

## 6. Bugetul registrului și al porților

În tot circuitul sunt taxate toate etichetele și toate cele 35 de poziții, indiferent de gradul real. Toate comparațiile și toate modificările contoarelor sunt coerente. Un X, CX ori SWAP necontrolat este gratuit în metrica T din mandat. Nicio comandă nu depinde de citirea clasică a unei date cuantice.

| Moment | Date | z | x | Alte fire cuantice | Total maxim |
|---|---:|---:|---:|---:|---:|
| La intrare înainte de z | 840 | 0 | 0 | 0 | 840 |
| Scanarea stângă | 840 | 6 | 12 | 1 activare + 17 AND | 876 |
| Normalizare | 840 | 6 | 12 | 18 în turn sau 6 + 12 | 876 |
| Copia mascată a reziduului | 840 | 6 | 12 | 12 | 870 |
| Scanarea dreaptă, b=6 | 840 | 6 | 12 | 1 activare + 6 contor + 11 AND | 876 |
| Rutare | 840 | 6 | 0 | 1 activare + 4 AND | 851 |
| Ieșire | 840 | 6 | 0 | 0 | 846 |

La scanarea dreaptă, b mai mic eliberează fire pentru lanțul de AND, fără depășirea celor 18. Comparația se execută în afara lanțului. Cele patru fire suplimentare sunt suficiente pentru o egalitate pe șase biți. Testul de prag descompune [t,64) în intervale binare disjuncte. O comparație pe un prefix de lungime j costă max(0,j−1) T. Incrementarea necontrolată a unui sufix de j biți costă max(0,j−2) T. Aritmetica din simulator folosește un singur registru clasic pentru fiecare rezultat de măsurare înainte de reciclare.

Pentru transferul i, scriu u=34−i, v=i, a=max(0,u−1)+max(0,v−1). Cele două operații duble pe numitori cer u+v produse, cele două operații pe numărători încă u+v. Operațiile simple pe numitori cer a produse și cele două corecții încă a. Totalul aritmetic este

    Tᵢ = 42 [2(u+v)+2a] + 198 ([u>0]+[v>0]) + 12.

La cele 33 de poziții interioare rezultă 5.952 T, iar la capete 5.838 T. În total sunt 4.624 produse de 42 CCX în recurențe și corecții, 68 de normalizări și 35 de copii mascate. Împărțirea directă la pătratul lui q economisește 42×(33×32+2×33) = 47.124 T pe sens față de două împărțiri liniare succesive în aceeași schemă.

| Partea ramurii de grad 35 | T dus | T întors | HMR pe sens |
|---|---:|---:|---:|
| Alegere în P_p și grade | 1.254.173 | 1.254.173 | 1.184.385 |
| Transferul algebric | 208.092 | 208.092 | 3.276 |
| Ștergere sau recreare din S' | 1.337.908 | 1.337.908 | 1.268.078 |
| Rutare finală | 7.684 | 7.684 | 272 |
| **Total** | **2.807.857** | **2.807.857** | **2.456.011** |

**Limita economică a construcției.** Chiar eliminând întreaga selecție și rutare, aritmetica ambelor sensuri cere 416.184 T. Depășește cu 98.947,568 T plafonul de 317.236,432 T al întregului program la Q=876 și zero erori, indicat în [mandat](../BRIEF.md). Această constatare privește recurența executată de 35 de ori, fără a da o limită generală pentru alte circuite. Următoarea reducere utilă ar trebui să mute mai mulți factori împreună sau să reducă și aritmetica pe factor. O scanare mai ieftină singură nu închide diferența.

Pentru integrarea într-un arbore lipsește încă accesul la doi părinți de grade cuantice la nivelul următor, cu rutare și antet al frontierei. Aici dimensiunea totală a **unui** părinte este publică. Nu am convertit convenția z la codul canonic de 851 de biți. Nu am taxat H, H⁻¹, alte niveluri, împachetarea sau faza concursului. Nu adun costul acestei ramuri cu lanțul vechi de extracție, nu estimez scorul competiției și nu extind certificarea arhivei #76.


## 7. Ce rămâne din identitate pentru un bloc de factori

**PROJECTED, doar algebră.** Dacă q este produsul monic al unui bloc de etichete care trec la dreapta și este disponibil în calcul, formulele de transfer nu se limitează la un factor. Notez prin rem și quo restul și câtul la q. Cu P_p=qC, C=qE+c, S=qG+d și A_p=qF+b, clasele c și d sunt unități în F[X]/q prin disjuncția suporturilor. Aleg reprezentantul δ de grad sub gradul lui q al lui b c⁻¹ modulo q. Atunci

    U_p = F + δ E + quo(δ c)
    B'  = q [B + δ G + quo(δ d)] + rem(δ d)
    S'  = q S.

Este suficient să dezvoltăm q U_p+δ C și q B+δ S. La retur, rem(B') d⁻¹ modulo q dă exact δ. De asemenea, J=q²E+q c+e păstrează separarea parităților deoarece q² conține numai puteri pare. Când q este liniar, ambii termeni quo dispar. Pentru un bloc de grad mai mare, eliminarea acelor termeni ar fi o eroare.

Acest calcul indică exact de ce o generalizare neprețuită nu poate fi introdusă în tabel. Trebuie obținut și șters coerent q, iar înmulțirea în loc cu o unitate modulo q de grad variabil trebuie programată cu ancilele disponibile. Normalizarea prin 198 T este implementată numai pentru clase reprezentate de un singur element din GF(4096).

## 8. Probe și reproducere

**VERIFIED local.** [check.py](check.py) rulează [circuitul](split.py) pe planuri de biți. S-au executat ambele sensuri pe aceleași registre pentru 102.626 de intrări. Am comparat toate cuvintele copiilor cu produsul independent al factorilor X+x+εg, format prin înmulțiri cu tabele logaritmice. Pozițiile și ponderile din lot sunt accesibile generatorului intrării și referinței de test. Circuitul primește numai A și P. La fiecare pas verific z. La sfârșitul returului verific toate cele 70 de cuvinte inițiale, z și spațiul temporar. Am obținut **zero neconcordanțe**.

| Lot | Intrări | Cu umplere |
|---|---:|---:|
| wₖ², rândurile 0…102399 | 102.400 | 99.544 |
| Dirijate comune | 40 | 35 |
| Dirijate suplimentare din R3 | 114 | 96 |
| Două probe noi pentru fiecare K=0,…,35 | 72 | 35 |

Sursa primelor trei loturi este [dual.py, inputs()](../../pair_council_03/chair/dual.py). SHA-256 pentru primele 102.440 de rânduri este 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c. Cele 72 de rânduri suplimentare includ etichetele de frontieră 2048 și 4095, ponderi egale, suport plin sau toată partea stângă umplută cu zerouri. Lotul ponderat singur a acoperit grade drepte 4…28.

Am testat separat cele 144 de produse de vectori de bază pentru multiplicator, toate cele 4.096 de intrări ale turnului de inversare și 1.769.472 de coloane binare ale evaluării liniare, cu ambele ordini incluse. Pentru fiecare dintre cele șapte programe de transport am parcurs toate stările locale de activare, cuvânt evaluat și contor la incrementare și decrementare. Sunt până la 524.288 de stări pe sens pentru un program. În execuția completă, cele 102.400 de probe ponderate singure au verificat **502.991.052.800 de coeficienți de fază HMR** între dus și întors. Numărul reprezintă verificări pe exemple, nu porți suplimentare. Nu s-au observat semne neplătite.

[receipt.json](receipt.json) păstrează cele 106 etape pe sens, histogramele gradelor, amprentele intrărilor și ale surselor. Funcția independent_cost recalculează T din lungimile blocurilor și ale comparațiilor și îl confruntă cu fiecare etapă. SHA-256 al registrului acestei rulări este b8819f0ea676f1fb149ce3124ced19cf6acff1546f85b9341efa179d3e7e76de. Durata și memoria din fișier pot varia la reluare. [handoff.json](handoff.json) conține contractul de integrare.

Rularea finală sub guard a durat 240,459 s, cu un singur procesor logic și vârf RSS 142.258.176 octeți. Într-o încercare anterioară, referințele circulare din generatorul de evaluări au păstrat tablourile între scanări, iar alocarea a eșuat sub limita procesului. Generatorul eliberează acum referința recursivă la finalul fiecărei parcurgeri. Rularea reușită a pornit de la zero cu același guard. Importul modulului R5 pentru evaluare emite un avertisment Python despre o secvență de escape în textul introductiv al modulului. Codul său nu a fost modificat.

Comanda din directorul alocat este

    $env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_06\astra_split'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py

S-au folosit numai sursele locale indicate și algebra demonstrată aici. Nu a fost folosit un verificator oficial. Rezultatul este o simulare locală a porților pentru despărțirea unei ramuri.

