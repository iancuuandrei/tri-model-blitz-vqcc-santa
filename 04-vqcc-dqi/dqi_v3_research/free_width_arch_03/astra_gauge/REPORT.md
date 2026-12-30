<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două rânduri cu scări reciproce și un singur reziduu

Cercetare originală strict pentru benchmarkul DQI cu codul Reed–Solomon [4095,4025,71] peste GF(4096), în caracteristica doi, cel mult 35 de erori nenule pe poziții distincte. Datele au coeficienții în ordinea crescătoare a puterilor lui z. Singurul reper certificat preluat din mandat este #76, 306,231705418 miliarde, la 889 Q și 325.266,92369466147 T. Fără build.

**Verdict.** Scările reciproce reduc nucleul coeficienților mari de la 867 la **459 de produse pe sens** pe traseul normal complet. Cu pivoturi, măști și normalizarea finală, rândurile ar costa 29.082 T pe sens în modelul de mai jos. La includerea prefixului consumat, chiar îmbinându-l cu sufixul într-un singur produs generic, obțin **92.016 T dus–întors și 301,088298 miliarde PROJECTED**. Lipsesc cel puțin 14 produse pe sens până la 300 miliarde, înaintea costurilor rămase. Păstrez #76.

**VERIFIED pe porți.** Nouă trepte consecutive refac efectiv rândurile și întregul reziduu prin 18→23→27 pe ramura cu nouă salturi unitare. Circuitul cu un bit de selecție furnizat folosește 889 Q. Conversia finală a scării, testată separat, folosește 882 Q. Varianta cu fiecare reziduu rescris în întregime este prea scumpă. Prețul mic al transferului pe blocuri este o proiecție.

## Rezultatul algebric

Introduc un cuvânt t nenul și aleg t=1 la intrare. Păstrez exact 71 de cuvinte la frontiera algebrică, incluzând această scară.

    d=tD,    q=Q/t,     e=tE
    d₀=t,    numărul de cuvinte = (m+1)+m+(70−2m).

Pentru e nenul am h=1+ord e, u=e/z^(h−1), x=u₀=tρ și a=1/x. Fie w=1/u modulo z^(h+1) și f=w/d modulo z^(h+1). Atunci

    d' = d f + z^(h+1) q                 q' = z^(h−1) d
    e' = ((d' u + 1)/z^(h+1)) / d      t' = d'₀ = a.

Se păstrează doar 70−2m−2h poziții din e'. Într-adevăr, taρ=1 și f=(a/t)α. Prin substituție se obțin d'=aA, q'=B/a, e'=aV și anularea primelor h+1 poziții din d'u+1. Scara rândului vechi apare la exponentul −1. Astfel, chiar termenul care anterior cerea o înmulțire pentru fiecare poziție a lui Q se adună acum cu coeficient unu. Același t determină reziduul și schimbarea de scară de la pasul următor.

Dacă e=0, starea este terminală. Promisiunea de grad dă h≤35−m. La m=0 folosesc d=1 și q vid. Nu există împărțiri prin ultimul coeficient al lui d sau prin q₀. Pentru salturi lungi, primele h−1 poziții nule se regăsesc în q'. Nu apare o serie F separată. La un salt terminal lung capul poate reprezenta întregul cât final.

### Retur și frontiere

Citesc h=1+ord q', d=q'/z^(h−1), apoi f=d'/d mod z^(h+1). Recuperez

    q=(d'+df)/z^(h+1)
    e=z^(h−1) (1+z^(h+1) d e')/d' mod z^(70−2m).

Aceste relații recuperează și t=d₀. Pentru ieșirea terminală intercalată, ultima pereche nenulă determină gradul. Identitatea Bézout exclude doi coeficienți superiori nuli simultan pentru un grad pozitiv. Cazul complet nul are grad zero. Desfac până la primul grad ≤18. Atunci t=1 și se poate elibera. La ieșirea normalizată împart explicit d[1:] prin t și înmulțesc q cu t, inclusiv pozițiile completate cu zero. Păstrez t pe durata operației centrale și aplic inversa la întoarcere. Nu presupun că o valoare t dependentă de date se poate șterge gratuit înainte de operația centrală.

Pe un bloc de lungime k între i și i+k rezultă, direct din formula normalizată,

    d_i e_(i+k) = ⌊d_(i+k) e_i / z^(2k)⌋ mod z^(70−2i−2k).

Numărătorul de grad sub k care dispare prin trunchiere este înmulțit cu t_i t_(i+k). Această identitate oferă un control independent la 18→23 și 23→27. Copiile folosite de test nu sunt registre ale circuitului.

## Pasul ordinar

Din x=e₀ și y=e₁ rezultă a=1/x și b=a²y, cele două poziții mici ale lui d'. Scriu L=a/t, M=(b+Ld₁)/t și X=d₁+d₂z+…+dₘz^(m−1). În q trebuie adunată partea de la gradul unu a produsului (L+Mz)X. Este un produs de grad cel mult m. Folosesc m+1 puncte distincte, inclusiv zero. Acumularea în m ținte ocupate cere o singură înmulțire de corp pentru fiecare punct. Formele liniare de evaluare se construiesc temporar în surse și se desfac. Direcția de interpolare se adaugă prin conjugarea unei singure ținte cu operații liniare reversibile.

**Recuperarea capului.** Pentru bitul de activare c furnizat, formez u=c/t, L=ua, b←b+Ld₁ și M=ub. La prima treaptă t=1 și se pot masca direct a și b după corecție. Toate punctele nenule au pondere zero pe termenul constant al interpolării. După aceste m puncte șterg M folosind b încă modificat. La zero produsul este Ld₁. Prin aceeași acumulare refac b și termin corecțiile din q. Apoi pot șterge L și u. Rândul d vechi rămâne întreg, disponibil pentru împărțirea reziduului și pentru q' prin simpla schimbare a ordinii porturilor pe ramura activă.

În modelul biliniar cu X arbitrar, perechea L,M independentă și m≥2, m+1 este exact rangul acestui nucleu de m ieșiri. Felia M este identitatea de ordin m, iar felia L este deplasarea nilpotentă nenulă. Cu numai m produse, identitatea ar obliga formele pe X și vectorii de ieșire să dea două baze inverse după rescalare. Cealaltă felie ar fi diagonalizabilă în aceste baze, imposibil pentru o deplasare nilpotentă nenulă. Limita privește nucleul cu capul deja furnizat.

### Pivot, mască și reziduu

Calculez inversa în turnul pătratic peste GF(64). Un cuvânt și conjugatul lui dau norma pe șase biți. După folosire elimin norma și inversa ei. La plata semnului refac doar turnul mic. Formarea lui 1/x și ștergerea prin măsurare a registrului reciproc costă împreună 66+36=102 T. Pentru c/t maschez inversa normei pe șase biți la ambele parcurgeri, deci 114 T. După formarea lui a și b schimb perechile sub controlul c. Perechea rămasă în auxiliare este chiar reciproca de ordin doi a perechii curente, inclusiv pe ramura inactivă, cu convenția inv(0)=0. Se plătesc exact semnele HMR. Inversarea perechii se aplică numai la pivot nenul pe ramura activă.

Pentru e=x+yz+z²T, întâi înmulțesc în loc T cu d', adaug x d'_(j+2)+y d'_(j+1) la poziția j, apoi împart în loc prin d. Recitesc x=c/a și y=b x² din capul nou. Aceste valori sunt nule la dezactivare. Aplic un produs de mijloc pe rândul d' pentru întregul termen aditiv, fără o copie a vechiului e. Pentru fiecare dintre cele două transformări triunghiulare aleg diagonala unu la dezactivare și maschez coeficienții strict inferiori. Sensul invers începe cu înmulțirea prin d și folosește rândul nou până după restaurarea întregului T. Păstrez în vârf 840 de fire de date, 12 pentru t, bitul c și cel mult 36 de auxiliare.


## Ce s-a verificat

**VERIFIED, cuvinte.** Toate cele 103.078 de cazuri au parcurs formula de avans până la terminal și apoi inversa până la tăietura inițială. Nicio diferență în D,Q,E, în grad sau la restaurarea lui t=1. Inversa citește numai ieșirea normalizată și scara terminală. Nici momentele originale, nici istoricul salturilor nu sunt argumente ale ei. Prin comparație cu recurența normalizată au fost verificate în plus toate salturile lungi și pașii activi de la m=18 și m=23. La frontierele ordinare am verificat relația de bloc separat pe toate pozițiile cozii. Nu consider loturile drept o enumerare a domeniului.

| Lot | Cazuri | h=1 | h>1 | 18→23 ordinar | 18→23→27 ordinar | t final ≠ 1 |
|---|---:|---:|---:|---:|---:|---:|
| Ponderat | 102.400 | 1.335.199 | 302 | 102.179 | 99.025 | 102.367 |
| Istoric | 14 | 188 | 0 | 14 | 14 | 14 |
| Dirijat | 664 | 3.220 | 324 | 138 | 68 | 451 |

În lotul ponderat 38 de intrări au m<18. În lotul dirijat 158 pornesc la m=0, 192 nu avansează și saltul maxim este 35. Aceste proprietăți se pot suprapune. Au existat 306 pași ponderați activi cu q₀=0 și 305 cu dₘ=0.

Amprentele SHA-256 ale celor 70 de cuvinte în ordinea cazurilor, uint16 little-endian, coincid cu referința comună pentru intrarea în tăietură și ieșirea D,Q. Pentru lotul local ponderat plus istoric și pentru cele 664 de cazuri dirijate am obținut, în această ordine, următoarele amprente la ieșire.

    4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174
    eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852

Recipisa păstrează și amprentele fiecărui lot, ale scării și ale porturilor fizice.

**VERIFIED, porți.** Am aplicat același circuit pe toate coloanele, apoi o fază liniară martor, apoi circuitul de întoarcere. Pentru fiecare măsurătoare se verifică fiecare semn pe fiecare coloană. Am verificat valorile la ambele frontiere, bitul de control, faza, restabilirea tuturor intrărilor și curățarea auxiliarelor.

| Circuit | T dus | T întors | Vârf Q | HMR pe sens | Perechi semn–intrare |
|---|---:|---:|---:|---:|---:|
| Nouă trepte, toate pozițiile reziduului | 127.470 | 127.470 | 889 | 27.048 | 5.576.107.488 |
| Conversie terminală D,Q, cu t păstrat | 3.042 | 3.042 | 882 | 888 | 183.066.528 |

Rezultă **5.759.174.016** verificări de semn în cele două teste, cu zero erori. Într-un test separat am parcurs toate valorile de corp la intrarea pivotului, inclusiv zero pe ramura inactivă. Acele verificări nu intră în total.

Bitul c semnifică m=18 la intrare și nouă salturi consecutive de lungime unu. Au fost 99.107 activări și 3.971 treceri identice. Acesta este un subdomeniu al cazului t=5 cu pivot inițial nenul. O intrare care poate înainta numai cinci poziții rămâne și ea nemodificată în acest circuit. La dezactivare păstrez **toate firele fizice** în ordinea inițială. La activare intrarea următoare citește direct noile registre (e₀,e₁,q), apoi vechiul d și sufixul actualizat. Permutările de porturi între cele nouă trepte sunt fixe. La ieșire, un consumator comun al celor două ramuri ar trebui să rezolve această diferență de ordine. Nu am tarifat obținerea, transportul suplimentar sau ștergerea selecției de traseu. Nu se economisesc porți pe ramura inactivă.

Primele cinci trepte au costat 82.986 T pe sens, din care 6.276 T pentru pivoturi și rânduri. Toate cele nouă au costat 12.192 T pentru pivoturi și rânduri și 115.278 T pentru reziduuri. Astfel, chiar și primele cinci trepte în ambele sensuri depășesc bugetul întregii înlocuiri. Acest rezultat infirmă varianta fizică măsurată cu refacerea completă a reziduului la fiecare pas.

### Salturi mai lungi

**PROJECTED pe cuvinte.** Dau separat o schemă literală de calcul pentru h>1. Fie n=70−2(m+h), C(l,d)=Σ_(i=0…l−1)(1+min(i,d)), R=m+h când m>0 și R=0 când m=0. R tarifează un produs de polinoame prin evaluare, d[1:] cu f. Implementarea numerică de comparație dezvoltă coeficienții. Pentru capul 1/u formez direct inversa scalară, apoi calculez poziția i>0 cu i produse și o rescalare. Folosesc aceeași inversă a lui d₀ la cap și la împărțirea lungă. La retur împart o singură dată seria de lungime n+h+1 prin d', cu primul termen obținut direct.

    dus     R + C(h+1,m) + Σ_(i=1…h)(i+1)
              + Σ_(j=0…n−1)(1+min(h+1+j,m+h)) + C(n,m)
    întors  R + C(h+1,m) + C(n,m) + C(n+h+1,m+h) − 1.

Se adaugă câte două inverse scalare pe sens. Cele 302 de apariții ponderate dau cumulat 163.511 produse și 604 inverse pe sens. Cele 324 dirijate dau 254.062 și 648. Recipisa desface tariful și frecvențele după (m,h). Sumele evaluează un algoritm clasic pe cazurile întâlnite. Nu convertesc o medie în preț de circuit și nu pretind acoperirea pe porți a acestor salturi.

## Costul întregului traseu normal

**PROJECTED.** Pentru m=18…34 am însumat 459 de produse a câte 42 T în nucleul de interpolare. Se adaugă pe sens 17×168 T pentru pivot, 66 T la m=18 și 16×240 T pentru ceilalți coeficienți de cap. La m=18 cei 66 T sunt două măști de 12 biți și o înmulțire. Mai târziu cei 240 T sunt 114 T pentru inversa mascată și trei produse. Punctul zero din interpolare include deja restaurarea lui b. Cele nouă prețuri măsurate corespund formulei. Celelalte opt sunt extrapolări ale aceluiași program de rânduri.

    459×42 + 17×168 + 66 + 16×240 = 26.040 T pe sens
    26.040 + (70×42 + 102) = 29.082 T pe sens.

Nu trebuie împachetat vechiul Q la intrare deoarece t=1. La ieșire se plătesc explicit toate cele 70 de scalări, indiferent de grad. În vechiul model rândurile și frontierele costau (867+51)×42=38.556 T pe sens. Diferența de 9.474 T pe sens este între două tarife de componente. Nu se scade din #76. Costul nou al reziduului trebuie încă evaluat.

### Tarif cu prefix și sufix combinate

La un transfer i→k cu n=2(b−k)>0 poziții de livrat și s=2(k−i) poziții consumate, tarifez în aceeași operație contribuția prefixului și a sufixului. Scriu p=min(k,s+n−1). Pentru această evaluare d' și vechiul e sunt argumente generice, independente, disponibile simultan.

    Y_r = Σ_(j=0…p) d'_j e_(s+r−j)        0≤r<n,  e_l=0 la l<0.

**Rangul biliniar generic este n+p.** Pentru limita superioară, iau vectorul de n+p poziții e_(s−p)…e_(s+n−1), completat la stânga cu zerouri când este nevoie. Contractarea lui cu produsul dintre d' inversat în ordinea coeficienților și un vector dual de lungime n dă exact forma trilineară a lui Y. Un produs de lungimi p+1 și n se evaluează în n+p puncte. Prin transpunere rezultă același număr de produse pentru Y. Pentru limita inferioară, fiecare poziție d'_0…d'_p apare pe o diagonală distinctă nenulă, deci formele pe primul argument trebuie să genereze dualul. Anulez p dintre ele, independente modulo funcționala d'₀, fixând d'₀=1. Pe ultimele n intrări din e rămâne o matrice triunghiulară inversabilă de rang n. Mai trebuie cel puțin n produse. Acest argument privește algoritmi biliniari pentru date generice. Pe datele reale relațiile dintre d', e și cât pot reduce prețul. Nu extind limita la algoritmi care le exploatează.

Pentru împărțirea prin d aplic simetric tariful înmulțirii, n+min(i,n−1). La i=18 diagonala este cunoscută, deci folosesc numai J(n,18)=n−2+min(n−1,18). Dacă n=0 costul este zero. Raportul ipotetic cu prefix gratuit folosește s=0 la numărător. Vechiul ecran folosește J la ambele operații. Niciuna dintre formulele de rang nu asigură singură rescrierea în loc.

Pentru fiecare interval (a,b] adun perechile i→i+1, cu a≤i<b−1, limitate la b. Dacă b<35 adaug perechea a→b cu limita 35. Minimizarea după ultimul interval prin programare dinamică acoperă toate cele 65.536 de partiții fixe. Cele trei minime sunt 299, 359 și 403 produse pe sens. O partiție optimă comună are capete 23, 27, 30, 32, 34, 35. La tariful combinat contribuțiile ei sunt 165, 118, 68, 34, 18, 0. Există șapte minimizatori. Este permisă aici citirea simultană gratuită a vechilor și noilor coeficienți. Implementarea măsurată evită această ipoteză prin trepte individuale, cu costul observat mai sus.

### Buget și limitarea dată de t

Modelul de ansamblu la 889 Q păstrează 62.220 T pentru stânga, 28.392 T pentru cofactor, 4.284 T pentru formarea lui E și 132.891,804150 T pentru S3 și scanare. Creditez gratuit conversia Q→N. Plafonul pentru întreaga înlocuire dus–întors este strict sub 90.860,054259 T pentru 300 miliarde și 80.238,458979 T pentru 290 miliarde. Pentru alte lățimi am recalculat prețul din funcția comună. Niciun cost din circuitul măsurat al reziduului nu se adună la un tarif alternativ al aceluiași reziduu.

| Model PROJECTED | Înlocuire T dus–întors | Total la 889 Q, miliarde | Total la 901 Q, miliarde |
|---|---:|---:|---:|
| Ecranul precedent | 102.228 | 310,702673 | 318,578573 |
| Scări reciproce cu vechile diagonale unitare ipotetice | 83.280 | 292,863544 | 300,254598 |
| Diagonale variabile, prefix gratuit | 88.320 | 297,608594 | 305,128613 |
| **Diagonale variabile, prefix și sufix combinate** | **92.016** | **301,088298** | **308,702890** |
| Toate reziduurile refăcute literal, extrapolare | 336.264 | 531,042456 | 544,906933 |

Pentru ultima linie, fie C₁(n) numărul de produse la tăierile binare, C₁(0)=C₁(1)=0 și C₁(n)=n−1+min_(0<i<n)(C₁(i)+C₁(n−i)). Dacă n=2(34−m)>0, cele două transformări costă fiecare 126+42n+54C₁(n) T și termenul suplimentar costă 42(min(n,m+1)+2) T. Dacă n=0 operația pe coadă dispare. Această formulă reproduce suma celor nouă trepte simulate. În sumă pe toate cele 17 trepte cu rânduri rezultă 165.090 T pe sens înainte de conversia terminală.

În toate cele 262 de lățimi testate între 889 și 1.150, minimul fiecărui scenariu apare la 889 Q. Vârful de 889 Q măsurat include deja t în lanțul de nouă trepte. Pentru a menține această lățime în restul aplicației ar trebui să existe loc și pentru t pe durata S3. Dacă păstrarea lui t impune încă 12 fire peste 889, plafonul la 300 miliarde scade la 83.016,731806 T. Nu am verificat încărcarea simultană în S3 și nu afirm un vârf global.

La 889 Q, cu prefix și sufix combinate, lipsesc 1.155,945741 T până la 300 miliarde și 11.777,541021 T până la 290 miliarde, adică minimum 14 și 141 de produse pe sens la tariful simetric de 42 T. Rezultatul negativ este delimitat la programul de rânduri tarifat mai sus și cele două acțiuni generice separate de el. O formulă care folosește relația dintre d' și H, ori aceleași produse simultan pentru rând și reziduu, iese din acest model.

**Decizie.** Scările reciproce și folosirea punctului zero sunt reutilizabile. Lipsesc un transfer ieftin în loc pentru blocuri, selecția coerentă și ștergerea etichetelor, salturile lungi pe porți, conversia Q→N, integrarea scării cu S3 și validarea globală. Costul net rămâne necunoscut. Fără build.

## Reproducere

În directorul acestei contribuții se folosește numai comanda autorizată, cu prefixul obligatoriu din mandat. Programul citește biblioteca locală Apache-2.0 a consiliului pentru câmp, simulator și operații liniare, cu creditele Syed Asad Ali / Matt Liston / Arena pentru primitivele preluate prin bibliotecă. Recipisa și predarea JSON sunt deterministe. Amprenta programului este inclusă în recipisă. Nu s-au rulat verificările oficiale și nu s-a pregătit o trimitere.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_03\astra_gauge'; python -I -B ..\guard.py check.py
~~~
