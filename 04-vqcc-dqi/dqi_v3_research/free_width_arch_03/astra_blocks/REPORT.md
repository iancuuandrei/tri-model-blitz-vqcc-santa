<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru avansuri obișnuite cu aceleași produse pentru rânduri și reziduu

**Verdict.** Am găsit un bloc reversibil pe cuvinte care evită rândurile lungi intermediare. Prima linie a unei matrice scurte alimentează numitorul și toată coada. Din cele două resturi finale, o singură recurență corectează rândul vecin și șterge evaluările auxiliare. Pragurile 22, 26, 30, 34, 35 costă **1.064 produse pe sens**, cu 153 sub optimul vechi de 1.217 în modelul favorabil. Proiecția la 889 Q este **89.376 T în ambele sensuri, 298,602795 B**. Rămân doar 1.484,054 T până la 300 B. Doar 18 produse suplimentare pe sens epuizează marja.

**Fără build.** La prima trecere 18→22 am măsurat rang afin 876 pentru datele păstrate simultan. La 889 Q rămân 13 fire pentru restul calculului. Cu încă 43 de fire disjuncte și aceleași prețuri aș ajunge la 919 Q și 315,123955 B. Taxarea separată a termenului de la marginea prefixului dă deja 307,460222 B la 889 Q. Niciuna dintre aceste proiecții nu schimbă #76, 306,231705418 B, singurul reper certificat.

**Acoperire.** Prima metodă de ștergere și planul care începe cu 18→23→27 au trecut în ambele sensuri pe toate cele 103.078 de cazuri. Pentru recurența comună și planul optim am verificat 8.192 ponderate, 14 istorice și toate cele 664 dirijate. Sunt verificări de cuvinte. Nu am măsurat porți sau faze.

## 1. Un bloc pe două reprezentări ale acelorași rânduri

Domeniul este DQI Reed–Solomon [4095,4025,71] peste GF(4096), cu cel mult 35 de erori nenule în poziții distincte. Datele de lucru sunt D fără constanta 1, Q și E, în 70 de cuvinte. Poziția m este o dimensiune cunoscută în testul pe procesor. Nu intră în calcul N, P, momentele originale sau istoricul pașilor. Convenția pentru Q este cea a cofactorului normalizat. În interiorul unui bloc obișnuit păstrez și forma cu scară separată Q=λR, R(0)=1, λ=Q(0). Sensul celălalt al circuitului va avea de plătit și el normalizarea.

Pentru calculele pe polinoame întorc ordinea, cu X=1/z, d=X^m D(1/X), q=X^(m−1) Q(1/X). Gradele nominale sunt fixe, inclusiv atunci când un coeficient extrem e nul. Dacă ρ=E₀≠0 și c=D₁+E₁/ρ, matricea unei trepte devine

    [ X+c  ρ ]
    [ 1/ρ  0 ].

Pentru t trepte obișnuite, 2≤t≤5, scriu M=[[v,u],[x,y]] pentru produsul în ordinea aplicării. Determinantul este 1. Gradele celor patru intrări sunt cel mult t,t−1,t−1,t−2. Polinomul v este monic, iar coeficientul dominant al lui u este primul ρ. În coordonate z, u reprezintă numărătorul scurt din relația AE=u mod z^(2t). Nu construiesc seria F. Cer ca blocul să se termine înainte de 35 și să pornească de la pragul curent cu Q(0)≠0. Orice refuz al blocului folosește pașii scalari exacți, inclusiv la m=0, salturi lungi și terminări.

Pun k=2t−1 și n=m−k. Fixez g monic cu rădăcinile distincte reprezentate prin întregii 1…n din corp. Împart

    d=g d₀+dₗ,     q=g q₀+qₗ,       deg dₗ, deg qₗ < n.
    G=zⁿg(1/z),    H=E mod z^(2t),   T=E div z^(2t).

Celula scurtă primește d₀,q₀ și H₀=G H mod z^(2t). Schimbul e bijectiv. G are constanta 1. Împărțirea prin g, evaluarea resturilor, deplasările, interpolarea și înmulțirea prin G sunt liniare fixe pe ramura precizată.

**De ce funcționează reducerea.** Scriu D₀ și Q₀ pentru polinoamele reciproce ale câturilor d₀ și q₀, nu pentru coeficienți în acest paragraf. Avem D=G D₀ mod z^(2t) și Q=G Q₀ mod z^(2t−1). După i trepte cu aceleași controale, Aᵢ=G Aᵢ₀ mod z^(2t), fiindcă al doilea rând intră în primul cu un factor z². Cele două discrepanțe de la 2i și 2i+1 se citesc din AᵢE după tăierea primelor 2i poziții și împărțirea prin D inițial. La celula scurtă, Aᵢ₀H₀ coincide pe acest prefix cu AᵢE. Primul coeficient ρ coincide, al doilea diferă cu G₁ρ. Coeficienții de grad unu ai lui Aᵢ și Aᵢ₀ diferă cu G₁, deci cele două modificări se anulează în c. Inducția dă aceleași decizii și aceeași matrice M.

## 2. Aceeași înmulțire pentru numitor și reziduu

Scriu

    (a₀,b₀)ᵀ = M (d₀,q₀)ᵀ,       (f,h)ᵀ = M (dₗ,qₗ)ᵀ,
    f=g sₐ+aₗ,                   h=g sᵦ+bₗ.
    a=g(a₀+sₐ)+aₗ,               b=g(b₀+sᵦ)+bₗ.

În această secțiune h este un polinom. Singurele rânduri actualizate succesiv sunt cele scurte, de la k la k+t. Rândurile lungi trec direct prin M. În punctele lui g scriu dᵢ=dₗ(ξᵢ), rᵢ=qₗ(ξᵢ)/λ, aᵢ=aₗ(ξᵢ), pᵢ=bₗ(ξᵢ)/μ, μ=1/ρₜ. Pentru uᵢ≠0,

    aᵢ=vᵢ dᵢ+(λ uᵢ) rᵢ,        pᵢ=(dᵢ+yᵢ aᵢ)/(μ uᵢ).

Înlocuiesc rᵢ prin aᵢ, păstrez dᵢ până după transportul reziduului și abia apoi înlocuiesc dᵢ prin pᵢ. Pentru uᵢ=0 păstrez rᵢ, citesc aᵢ=vᵢdᵢ și folosesc pᵢ=(xᵢdᵢ+yᵢλrᵢ)/μ. Atunci vᵢ yᵢ=1. Inversa redă dᵢ=yᵢaᵢ+uᵢμpᵢ, apoi rᵢ fie prin prima relație, fie prin a doua relație a ramurii speciale. Alegerea locală și măștile nu sunt gratuite într-un circuit.

**Pozițiile care se suprapun.** Cele n valori ale lui aₗ dau f numai modulo g. Coeficientul lui X^(n+t−1) în f este cel al lui X^(n−1) în dₗ. Înainte de suprascrierea lui r păstrez τ=f(ξ) la încă t−1 puncte distincte n+1…n+t−1. La aceste puncte sₐ(ξ)=(τ+aₗ(ξ))/g(ξ). Termenul dominant cunoscut și aceste t−1 valori determină sₐ. Pentru rădăcinile lui g produsele făcute pentru aᵢ contribuie atât la aₗ cât și la sₐ. Nu există o a doua înmulțire v dₗ+u qₗ pentru reziduu.

Cadrul de mijloc conține a₀ fără termenul monic, b₀ cu scara separată, dᵢ, aᵢ sau rᵢ, T și τ. Sunt 2(k+t)+2n+70−2(m+t)=70 de cuvinte de bază plus t−1 temporare. Din a₀,b₀ inversa celulei scurte reface d₀,q₀,H₀. Se decodează H prin împărțire cu G. D rezultă din d₀ și dₗ. A rezultă din a₀, sₐ și aₗ. Dacă f* este reciprocul de grad nominal n+t−1, atunci

    A = G A₀ + z^(2t) f*,
    D V = ⌊G A₀ E / z^(2t)⌋ + f* E   mod z^L,   L=70−2(m+t).

Aceasta e legătura dintre produsul mare și toate discrepanțele. În implementare folosesc forma echivalentă

    K = ⌊A H/z^(2t)⌋,    V=(A T+K)/D,    T=(D V+K)/A     mod z^L.

Termenul K rămâne același în ambele sensuri. Toți cei L coeficienți sunt actualizați, inclusiv ultimul. Numitorii de serii au constanta 1. Pentru m=18, t=5 am k=9, n=9, L=24. Pentru 23→27 am k=7, n=16, L=16. Între ele se restituie exact formatul de 70 de cuvinte, apoi se schimbă g. Nu transfer vechiul D sau o listă de coeficienți între blocuri.

## 3. Două metode de refacere a frontierei

**Varianta verificată pe lotul integral.** Pentru că dₗ=y f+u h, rezultă sᵦ=⌊y sₐ/u⌋ în X. Termenii cu aₗ și dₗ au grad sub cel al lui gu, iar u are coeficient dominant nenul. După calculul lui pᵢ introduc cele două corecții în a₀,b₀. La ieșire R_d,R_q sunt părțile polinomiale ale lui M⁻¹(aₗ,bₗ)ᵀ/g. Din M⁻¹(f,h)ᵀ=(dₗ,qₗ)ᵀ și gradele resturilor rezultă

    (sₐ,sᵦ)ᵀ=M(R_d,R_q)ᵀ,       τ=aₗ(ξ)+g(ξ) [v(ξ)R_d(ξ)+u(ξ)R_q(ξ)].

Astfel se șterg τ din datele de ieșire. La întoarcere împărțirea prin g dă câturile corectate și resturile. Corecțiile în cele două câturi încep la z^(2t). Din primele 2t poziții ale fiecărui cât se pot desprinde în ordine inversă t trepte, cu ρ=1/B(0), c=A₁+ρB₁ și vechiul Q=(A+(1+cz)ρB)/(ρz²). Fiecare desprindere pierde cel mult două poziții. Reapar M și apoi τ. Reconstitui dᵢ, scot sₐ și sᵦ, iar acum am din nou a₀,b₀. Pentru o poziție excepțională rᵢ am nevoie de λ numai după această operație. După refacerea lui T și a valorilor rᵢ șterg din nou τ cu formula de la intrare. Pentru a decide și Q(0) anterior folosesc 2t+1 poziții din rândurile adevărate, înainte de schimbarea bazei.

**Varianta cu calcul comun.** Acum rⱼ notează un polinom întreg, restul numitorului după j trepte aplicate perechii (dₗ,qₗ). La ieșire am rₜ=aₗ și rₜ₋₁=bₗ/μ. Notez prin hⱼ coeficientul lui X^(n−1) în rⱼ și prin γⱼ raportul ρⱼ/ρⱼ₋₁. Pentru j≥2,

    rⱼ=(X+cⱼ)rⱼ₋₁ + γⱼ rⱼ₋₂ + g hⱼ₋₁.

Ultimul termen anulează coeficientul de grad n. Cu t poziții mari la intrare, formula inversată dă t−1 poziții din rₜ₋₂, apoi t−2 din rₜ₋₃, până la una din r₀. Reapar toate h₀,…,hₜ₋₁. Câturile Pⱼ ale numitorilor prin g satisfac

    P₀=0,   P₁=h₀,    Pⱼ=(X+cⱼ)Pⱼ₋₁ + γⱼ Pⱼ₋₂ + hⱼ₋₁.

În același calcul obțin Pₜ=sₐ pentru ștergerea extensiei și Pₜ₋₁=sᵦ/μ pentru corectarea rândului vecin cu scara separată. Primul coeficient al acestui rând rămâne μ. Pe retur, ambele corecții se obțin direct din resturi și comenzile citite din cele două câturi noi. Întreaga operație folosește aceeași stare de mijloc. Această variantă înlocuiește împărțirea prin u și calculul separat R_d,R_q. Ea e implementată în funcția `twin`.

## 4. Ce se verifică efectiv

În primul experiment am aplicat planul 23, 27, 30, 32, 34, 35 celor 102.400 de cazuri ponderate, 14 istorice și 664 dirijate, inclusiv cele 33 suplimentare. La fiecare prag am confruntat starea integrală, inclusiv coada, cu pași de referință aplicați separat. La ultima stare gradul se determină din ultima pereche nenulă, iar returul își alege blocurile din rândurile curente. Compararea cu tăietura inițială se face după retur. Toate comparațiile au trecut, inclusiv cele pentru ștergerea extensiei în ambele sensuri. Momentele de la stânga tăieturii sunt în afara returului verificat.

| Porțiune | Blocuri active în cele 102.414 locale | Blocuri active în cele 664 dirijate |
|---|---:|---:|
| 18→23 | 102.163 | 120 |
| 23→27 | 99.135 | 133 |
| 27→30 | 79.192 | 140 |
| 30→32 | 47.112 | 124 |
| 32→34 | 12.311 | 71 |

Pe lotul local au fost șterse 923.864 de cuvinte suplimentare la dus. Au apărut 1.456 anulări ale lui u în punctele de evaluare din 1.453 de activări. În lotul dirijat apare încă una. Acest caz are ramură explicită. Pentru salturi neunitare și blocuri refuzate se folosește recurența scalară. Pe cele 102.400 ponderate, 1.263.599 trepte sunt grupate și 71.902 se execută separat, dintre care 302 de grad doi. În lotul dirijat apare inclusiv saltul 35. Terminarea, refuzul și gruparea sunt decizii clasice în test. Nu am atribuit unui control cuantic nul o reducere de preț pe traseul normal complet.

Pentru calculul comun al lui Pₜ și Pₜ₋₁ am repetat verificările înainte și înapoi cu pragurile 22, 26, 30, 34, 35. Eșantionul local conține pozițiile ponderate 0:98304:16 și 100352:102400, cu capătul din dreapta exclus, plus cele 14 istorice. În cele 8.206 coloane au fost 8.188, 8.109, 6.747 și 2.560 activări la cele patru blocuri, cu 96 de anulări în puncte. În cele 664 dirijate au fost 141, 138, 130, 66 activări și două anulări. Am repetat metoda comună și la pragurile inițiale pe istorice și dirijate, pentru a acoperi t=2,3,4,5. Nicio diferență. Aceste retestări refolosesc datele.

Amprentele SHA-256 sunt pe cazuri în ordine, cuvinte uint16 little-endian, D₁,Q₀,…,Dₘ,Qₘ₋₁, apoi E. Recipisa păstrează și amprentele intrărilor, fiecărui prag și returului.

| Ieșire | SHA-256 |
|---|---|
| Ponderate și istorice, metoda inițială | `4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174` |
| Dirijate, ambele metode | `eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852` |
| 8.206 locale, recurența comună la patru avansuri | `60cb39ecd666726ae0d42434ea59a6fda1bcdf067df7be84452d9eb0bf2436c9` |

## 5. Tariful comparabil

**PROJECTED.** Pentru secțiunea care livrează părintele păstrez în exterior 62.220 T pentru stânga, 28.392 T pentru refacerea lui Q, 4.284 T pentru formarea lui E și 132.891,804150 T pentru S3 și scanare la 889 Q. Nu adaug îmbinarea veche. Acord trecerea finală Q→N gratuit, ca în modelul comun. La alte lățimi recalculez copilul stâng. Ambele sensuri costă împreună 84 T per produs taxat simetric. Plafonul strict este 90.860,054259 T la 300 B și 80.238,458979 T la 290 B.

Pentru o treaptă obișnuită la i folosesc 2i−1 produse de rând, cu scara cofactorului separată. Pe întregul traseu adaug 17+34 pentru schimbarea scării la intrare și ieșire. În interiorul unui bloc lung înlocuiesc exact suma rândurilor mari. La trecerea de la m la b=m+t, noul tarif de rând pe sens este

    Σ(2i−1, k≤i<k+t) + 4n + 2(t−1) + t(t−1) + (t−1)².

Primul termen este pentru rândurile scurte. Cele două formule în fiecare punct folosesc câte două produse cu coeficienții furnizați. Extensia mai cere două produse pe punct. Prefixele inverse cer 2(1+…+t−1) produse. Pentru cele două corecții împreună sunt necesare în model (j−1)+(j−2) produse la fiecare j de la 2 la t. Acestea însumează (t−1)². Scalările sunt incluse în coeficienții furnizați la evaluări. Pregătirea acestor coeficienți și inversările lor rămân de plătit.

Pentru metoda inițială termenii t(t−1)+(t−1)² sunt înlocuiți de F(p) pentru sᵦ și F(p−1)+2F(p)+F(p+1)+2p pentru refacerea extensiei, cu p=t−1 și F(l)=max(0,2l−1). Acestea sunt tarife de interpolare pentru produse trunchiate cu coeficienți pregătiți. La t=4 cele 31 de produse separate devin 21 în calculul comun. Există patru asemenea blocuri în planul optim.

La ambele variante păstrez tariful colegial pentru perechile de acțiuni triunghiulare J(l,d)=l−2+min(l−1,d) când l>1 și d>0, altfel 0. La fiecare pas interior i→i+1 se ia l=2(b−i−1) și gradele i,i+1. Pentru transferul lung se ia l=70−2b și gradele m,b. Gradul redus al rândurilor scurte nu schimbă J deoarece k=2t−1. Aceasta păstrează același preț pentru transport în comparația la praguri identice. Prețul omite K și citirea simultană neliniară a operanzilor. La 18→23 sunt 85 produse pe sens doar pentru cele două acțiuni lungi. Nu echivalez acest tarif cu vechiul circuit de 11.850 T pe sens pentru primele opt cuvinte, care include citirea și restaurările.

| Interval | Rânduri scurte | Perechi la puncte | Extensie | Prefix și corecții | Transfer scurt și lung | Total pe sens |
|---|---:|---:|---:|---:|---:|---:|
| 18→22 | 64 | 44 | 6 | 21 | 118 | 253 |
| 22→26 | 64 | 60 | 6 | 21 | 96 | 247 |
| 26→30 | 64 | 76 | 6 | 21 | 64 | 231 |
| 30→34 | 64 | 92 | 6 | 21 | 32 | 215 |
| 34→35 | 67 | 0 | 0 | 0 | 0 | 67 |
| Schimbări de scară la capete | | | | | | 51 |
| **Total** | | | | | | **1.064** |

La ancoră, 18→23 scade de la 336 la 326 produse, iar 23→27 de la 280 la 243. În același plan 30→32 și 32→34 devin cu câte cinci produse mai scumpe. Programarea dinamică ia minimul peste fiecare ultim bloc admis. Din 26.784 de partiții cu avansuri de cel mult cinci și o ultimă treaptă individuală, unica optimă este 22, 26, 30, 34, 35. Cu t≤3 minimul este 1.135 produse. Familia veche permitea și alte lungimi, cu optim global 1.217.

| Traseu normal complet, 889 Q, PROJECTED | Produse pe sens | T dus și întors | Total B |
|---|---:|---:|---:|
| astra_join, perechi consecutive | 1.370 | 115.080 | 322,802550 |
| Model anterior pe blocuri, propriul optim | 1.217 | 102.228 | 310,702673 |
| Model anterior pe blocuri, 22, 26, 30, 34, 35 | 1.228 | 103.152 | 311,572598 |
| Prima ștergere, 23, 27, 30, 32, 34, 35 | 1.186 | 99.624 | 308,251064 |
| Calcul comun, 23, 27, 30, 32, 34, 35 | 1.150 | 96.600 | 305,404034 |
| Prima ștergere, 22, 26, 30, 34, 35 | 1.104 | 92.736 | 301,766162 |
| **Calcul comun, 22, 26, 30, 34, 35** | **1.064** | **89.376** | **298,602795** |

Diferența pe aceleași praguri este 164 de produse pe sens. Schimbarea pragurilor singură ar fi costat 11 produse suplimentare în modelul vechi. Câștigul aritmetic dintre cele două optime este astfel 153. La 290 B mai lipsesc 9.137,541 T chiar în scenariul favorabil.

**Medii condiționate de date.** Pentru 102.400 ponderate am refăcut profilele și am verificat prețurile anterioare până la ultima fracțiune raportată. Pentru recurența comună la ancoră am aplicat diferența de tarif la numărul de activări măsurat cu prima metodă, după eliminarea celor 14 istorice. Nu am extrapolat frecvențele din cele 8.192 de cazuri. Fiecare variantă cu blocuri din tabel folosește pragurile 23, 27, 30, 32, 34, 35.

| Model pe traseele efective | T dus și întors | Total B la 889 Q |
|---|---:|---:|
| astra_join | 92.684,389 | 301,717572 |
| Blocuri anterioare | 80.259,565 | 290,019871 |
| Prima ștergere | 77.432,926 | 287,358652 |
| Calcul comun | 75.205,000 | 285,261108 |

Pe ramurile de rezervă am taxat fiecare salt i→j prin 2i−g produse de rând, cu g lungimea saltului anterior, plus J(70−2j,i)+J(70−2j,j). Aceasta acoperă în model și salturile lungi. Pe ponderate sumele rezervelor sunt 4.070.294 produse de rând și 2.555.659 pentru transfer, pe sens, înainte de împărțirea la numărul de cazuri. Calculele capetelor la salturi lungi și selecția coerentă nu au tarif. Media permite omiterea gratuită a operațiilor inactive și nu reprezintă un preț de circuit.

## 6. Obstrucție limitată și costurile rămase

**Citire afină simultană.** Pe primele 2.048 de stări eligibile din fiecare experiment am concatenat cadrul de mijloc în ordinea a₀ fără 1, b₀ cu scara separată, dᵢ, aᵢ sau rᵢ, T, τ. Am scăzut prima stare prin XOR și am făcut eliminare exactă peste GF(2). La 18→23 rangurile pentru 70, 71, 72, 73, 74 de cuvinte sunt 840, 852, 864, 876, 888. La 18→22 am 840, 852, 864, 876 pentru primele 70…73. Matricele și ordinea eșantioanelor sunt identificate prin SHA în recipisă. Dacă toate aceste citiri sunt simultan afine din q fire, rangul este cel mult q, indiferent cum au fost pregătite firele. Rezultă exact 888, respectiv 876 fire necesare pentru acest acces. Citirile succesive, temporarele împrumutate din date și alte codificări rămân posibile.

Pentru 1.064 produse pe sens am verificat toate cele 262 de lățimi de la 889 la 1.150 prin funcțiile bugetului comun. Numai 889, 890, 891 lasă prețul sub 300 B. Prin urmare orice realizare care păstrează cele 73 de cuvinte ale primului bloc vizibile afin și mai cere cel puțin 16 fire disjuncte simultan depășește 300 B în acest model. Referința cu 43 de fire separate este o ipoteză de lucru. La 919 Q proiecția este 315,123955 B. Aceasta este o obstrucție pentru acest mod de acces și acest tarif. Nu este o limită generală pentru alte circuite.

**Sensibilitate la operațiile omise.** Pentru b=m+t, K=⌊AH/z^(2t)⌋ are grad sub b. Dacă u este deja disponibil, evaluările lui (A H+u)/z^(2t) în b puncte nenule îl dau cu b produse, înainte de costul scrierii și ștergerii. Tarifarea separată a lui K la cele patru blocuri cere 22+26+30+34=112 produse pe sens. O a doua taxare a aritmeticii celor două recurențe pentru o eventuală restaurare ar adăuga 4×21=84 produse. Am refăcut minimizarea și pentru aceste ipoteze.

| Scenariu, PROJECTED la 889 Q | Produse pe sens | T dus și întors | Total B |
|---|---:|---:|---:|
| Calcul comun în modelul anterior | 1.064 | 89.376 | 298,602795 |
| Cu a doua trecere de restaurare | 1.148 | 96.432 | 305,245865 |
| Cu K facturat separat | 1.176 | 98.784 | 307,460222 |
| Cu ambele | 1.260 | 105.840 | 314,103292 |

Aceste adaosuri sunt scenarii, fără pretenția unor limite inferioare. Inversa explicită a blocului și ștergerea lui τ sunt deja incluse în prima linie. A doua trecere simulează costul suplimentar al curățării intermediarilor de calcul. Codul pe loturi decodează operanzi, controlează ramuri și păstrează tablouri auxiliare. Dimensiunile de 70, 73 sau 74 de cuvinte descriu reprezentările matematice. Lipsesc un program de scriere pe fire, generarea și curățarea comenzilor M, împărțirile scalare, citirea lui H și D din celula scurtă, selecția tăieturii, tratarea coerentă a excepțiilor, măștile, semnele HMR, conversia Q→N și integrarea. Costul cuantic efectiv, vârful și economia netă rămân necunoscute.

## 7. Reproducere

Programul local `check.py` folosește funcțiile comune Apache-2.0 din `../joint.py` și aritmetica rundelor anterioare prin acest modul. `receipt.json` separă verificările de proiecții. În PROJECTED, secțiunea full_normal descrie ștergerea inițială, iar shared_border descrie calculul comun. `handoff.json` păstrează interfața. Am rulat testul integral și suplimentul în două execuții succesive sub gardă. A doua a reutilizat înregistrarea primei pentru analiza diferențelor. Intrarea finală de mai jos reface ambele etape, fără să necesite fișiere de rezultate existente. Timpii și resursele sunt lăsate exclusiv în ieșirea execuției. Nu am rulat verificările oficiale.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_03\astra_blocks'; python -I -B ..\guard.py check.py
~~~

