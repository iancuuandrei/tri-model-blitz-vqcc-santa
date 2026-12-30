<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul DQI 5 · Sinteza Astra 1

**Verdict.** Ieșirea directă a lui H în numărătorul neponderat N₁ și locatorul D este compatibilă cu toate componentele necesare. Referința asamblată costă **2.656.074 T înainte de H**. Cu programul reversibil al lui H, reluat pe cuvinte, costul devine **9.086.954 T proiectate**. Niciuna dintre aceste sume nu este un scor oficial.

Am încercat o singură arhitectură nouă pentru cele 14 grade AB. Ea adună **un singur cod al perechii de prefixe** din numărul de rădăcini întâlnite, apoi cheamă [circuitul celor două sufixe](../chair/suffix.py). Nu emite poziția a sau b la fiecare bloc. Folosesc doi coeficienți Witt de câte 9 biți, cu transportul care păstrează și cazul a două prefixe identice.

**Rezultatul principal este o excludere mai largă decât cea pentru emisii individuale.** Cu F₅ Neon și sufixele fixate, mai sunt strict sub 21.130,432078 T pentru prefixe, selectorul de la gradul 7 și ambele sensuri ale lui H. La 876 de fire obțin următoarele limite pentru toate cele 28 de treceri AB.

| Ce este disponibil la frontierele blocurilor | Cel mult câte ferestre de 8 etichete pe bloc | Limită inferioară doar pentru prefixe |
|---|---:|---:|
| Orice rezumat al istoricului suficient pentru continuare, în condițiile §4 | 1 | 55.160 T |
| Același model | 3 | **21.388 T** |
| Contor și suma Witt propusă | 11 | **22.538 T** |
| Contor și suma Witt propusă | 12 | 20.856 T |

Chiar și ultima linie este exclusă cu H separat. Numai producerea celor 420 de direcții neliniare din D depășește cele 274,432078 T rămase. Limitele nu se însumează între ele sau cu vechea limită de emisie. O procedură care întreține din H o stare comună mai multor niveluri, ori citește în rezumat date despre zona încă nevizitată, iese din ipotezele demonstrației.

**VERIFIED, calcul propriu.** [Programul](check.py) și [registrul](receipt.json) verifică toate cele 131.328 de perechi de prefixe, inclusiv 512 duble, 1.645.420 de tranziții de ferestre în 1.610 cazuri, minorul de rang pentru A², rangurile de separare și recurențele de cost. Am reconciliat registrele existente fără a relansa simulările mari. Vârful raportat de guard.py a fost 46.006.272 de octeți. Proba nouă este algebrică și combinatorică. Nu este o reluare binară a circuitului propus.

**PROJECTED.** Pentru varianta literală în care plătesc numărarea din D, conversia în cele două prefixe, sufixele, F₇ Astra și F₅ Neon, obțin un plafon constructiv de **2.588.030 T fără H**. Este cu 68.044 T sub referința asamblată, pe hârtie. Chiar și cu H gratuit ar depăși ținta cu mult. Nu propun build.

**CERTIFIED.** Rămâne numai arhiva #76, Q=889, 306,231705418 miliarde, zero erori la 307.200 de probe. Nu am rulat certificarea.

## 1. Controlul predărilor

Am pornit de la [rezultatele coordonatorului](../RESULTS.json), [frontierele asamblate](../receipts/join.json) și [registrele R4](../../pair_council_04/receipts/q2chain.json). La Q=876 și R₀=1,1912604648115832, plafonul exclusiv este 290·10⁹/(R₀·876²)=317.236,432078 T, cu zero erori. Schimbarea vârfului impune recalcularea plafonului. Toate testele ponderate comune au aceeași amprentă a perechilor, 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c. Nu adun cazurile, semnele HMR sau prețurile verificate în comun.

### Numărătorul, H și costurile pe interfețe egale

Fie D=X^(r−k)∏(X+x) monic și N_w=D Σ gₓw(x)/(X+x), w nenul pe pozițiile reale. D și N păstrează ambele factorul X^(r−k). Coeficienții nemonici ai lui D și toți ai lui N sunt stocați în puteri crescătoare. În [rational](../chair/numerator.py) la r≥5 scriu D=qC, C=qE+R, N=qF+T, q=X²+sX+p. Pentru a,b și valorile ponderate u,v, pun γ=bu+av+(u+v)X. Atunci

    N = qN′ + γC
    N′ = F + γ E + (u+v) R₁
    T₁ = u C(a) + v C(b)
    T₀ = b u C(a) + a v C(b).

Se rezolvă prin convertorul vechi cu rolurile amplitudinilor schimbate. Pentru a=b=0 avem γ=T=0, fără condiția C(0)≠0. Pentru a=0<b avem u=0, iar C(b)≠0. La r=3, E=0, R=C și R₁=1. Normalizarea prin derivată din [Gemini Fusion](../gemini_fusion/REPORT.md) necesită termenul de corecție pentru s=0 dacă vrem chiar C(0). El nu produce o a doua economie peste această descompunere.

| Interfață | SP | AB | Acoperire |
|---|---:|---:|---|
| R4 cu momente mici L,D | 184.614 | 182.794 | ambele sensuri, împachetarea și faza incluse |
| R5 cu același L,D | 180.450 | 178.966 | include 2 × 6.174 pentru trecerea L ↔ N₁ |
| R5 cu N_w,D direct | 168.102 | 166.618 | exclude H al ponderii corespunzătoare și selectorii de la r≥5 |

Pe aceeași intrare câștigul local în AB este 3.828 T. Diferența de 16.176 T între primul și ultimul rând include 12.348 T atribuite schimbării interfeței. Compozițiile de 166.233 T și 165.798 T aleg alte contracte ale selectorului la gradele mari. Nu le combin cu registrele celor 28 de apeluri AB. Ponderea (x³⁵+2)(x³⁵+4) a testului direct cere altă bancă de măști față de w=1. Testul compatibil verifică tocmai corpul aritmetic cu w=1.

- **Astra Link, Neon Global și Gemini Hankel.** [Programul H](../astra_link/REPORT.md) livrează N₁,D la 3.215.440 T pe sens, proiectat în 840+36 fire. Pentru L,D se mai plătesc 6.174 T pe sens. [Neon Global](../../pair_council_04/neon_global/REPORT.md) obținea 7.350 T sau 7.098 T pe sens la alte frunze ale recursiei. [Gemini Hankel](../gemini_hankel/REPORT.md) și [adaptorul coordonatorului](../chair/triangular.py) confirmă f(1)=0, f(l)=f(⌊l/2⌋)+f(⌈l/2⌉)+l−1, f(35)=147 produse, la Q=840. Ω în ordinea seriei la infinit este N₁ cu ordinea coeficienților inversată. Conversiile sunt alternative. Dacă H livrează direct N₁ nu trebuie niciuna.
- **Gemini Hankel.** Hărțile cu fracții continue și perechi de capete opuse se potrivesc la nivel de valori pe 40 de cazuri speciale și 1.000 de poziții din lotul ponderat. Cele 150 de secvențe arbitrare verifică bijecția de serii, nu decodarea fizică a unor intrări în afara promisiunii. Recensământul pentru schema qd normală dă 100.291/102.400 blocaje și 747/2.856 la k=35, dintre care 20 cu minor inițial nul. Cele 1.190 de perechi fixe nu rezolvă comanda de ramură. Inversa din cod reține tablourile de istoric. Am întărit contraexemplul în check.py. La pozițiile (1,2) cu g=(1/3,1/3) și (1,3) cu g=(1,3) se obțin la t=2 același α₂=3, același δ₃=0, însă δ₂=−1 și +1, cu ramuri opuse. Nici măcar (α₂,δ₃) nu ajunge. Istoria completă poate distinge intrările. Estimarea 617.334 T în două sensuri taxează ipoteze despre fiecare pereche și include adaptorul. Nu este o limită universală dovedită asupra tuturor programelor cu 70 de cuvinte.
- **Ponderi.** În [ANCHORS](../chair/ANCHORS.md), A=X³⁵+2 și B=X³⁵+4 dau două corpuri, iar în [CONFLUENT](../chair/CONFLUENT.md) A²=X⁷⁰+4 dă un inel cu nilpotenți. Cu V=R+2L, P=D mod A, avem N_{A²}=PV mod A și D² S=D N_{A²} mod A². Separarea par/impar folosește o singură inversă în corpul lui Y³⁵+4. Cele 691 față de 1.106 produse sunt operații de referință, fără costul suprascrierii lui D, al istoriei sau al fazei pentru această pondere.
- **Gradul măștilor.** Din [criteriul Astra](../astra_link/MATH.md), pentru masca cu polinom P₀ de grad ≤69, gradul binar în N_w,D este ≤d, 1≤d≤11, exact când reprezentantul redus G=P₀/w pe corpul nenul are grad ≤2ᵈ−2. Cu w=1 obținem gradul exact 1+⌊log₂(i+1)⌋ pentru ultimul indice i. În special 828 de coordonate sunt independente modulo afine. Cu w=A² sau AB, o soluție la d=11 ar implica P₀=Gw polinomial, pentru că 2116<4095, deci P₀=0. Am verificat pentru A² și un minor de rang 70 peste corp la coeficienții 2065…2134 ai celor 70 de funcții Xⁱ/A². Rezultă 840 de direcții modulo grad 11. O singură inversă de extensie nu înseamnă fază HMR ieftină. Pentru varianta analizată rămân la N₁.

### Ce este deja plătit în selecție

[Neon Quintic](../../pair_council_04/neon_quintic/REPORT.md) furnizează F₅ în loc în 9.945/9.973 T. [Integrarea](../chair/quintic.py) costă 11.223/11.210 T, cu aceleași amprente ale fluxului F₅, și înlocuiește 1.278/1.363 T. Creșterea netă este 19.792 T. Concret, 22.433−2.641=19.792. La retur au dispărut 126 T din aritmetica veche. Același pas înlocuiește ambele selecții de la r=5.

[Astra Selector](../astra_selector/REPORT.md) costă 1.349.664 T pe sens incluzând 114.832 la r=5 și 123.088 la r=7. În referința unită rămân 1.234.832 pe sens, dintre care 1.111.744 la r≥9. Circuitul cu contor servește la ambele sensuri și lasă D intact. La r=35 P=29 este lungimea drumului de produse din graf, iar (4095+35)P+8190+35=127.995 T.

    73.406 + 73.997 + 19.215 = 166.618
    166.618 + 19.792 = 186.410
    186.410 + 2 × 1.234.832 = 2.656.074
    2.656.074 + 2 × 3.215.440 = 9.086.954.

**VERIFIED la coordonator.** [join.json](../receipts/join.json) leagă amprentele pe 102.400+40 cazuri, inclusiv H pe cuvinte în ambele sensuri. Simularea asamblată într-un singur proces include faza, 128 de cazuri ponderate și 114 dirijate. Păstrez distinctă proba de porți a selectorilor și a lui F₅ de proba pe cuvinte pentru H. Nu multiplic loturile reutilizate.

[Neon Partition](../../pair_council_04/neon_partition/REPORT.md) furnizează împărțiri și refaceri deja înlocuite prin q². Cei 34.986 T nu se adună. Argumentele de lățime pentru un polinom pliat și o fibră independentă se aplică acelei reprezentări. Nici cele 14.196 T din Neon Global, nici prețurile de fază GROUP64 cu ordonare diferită nu se scad din total. Într-un arbore monic cu separare fixă 17+18, gcd-ul copiilor la k≤17 este X^min(17,18−k), în particular X¹⁷ la k=0. [Gemini Fusion](../gemini_fusion/REPORT.md) reia gruparea Neon la 165.662+1.636+32.928=200.226 T pe acoperirea R4 SP. Reducerile de 756/588 T pentru evaluări mici cer vechea stare cu C, diferită de cea care reține R,E pentru corecția lui N′. Variantele de scalare la 24 și 30 fire costă 147 și 132 T în acea implementare, iar Neon Global are 129 T la 30 fire. Nu substitui vreo scalare fără verificarea contractului și a operanzilor vii.

## 2. Ce transmit geometria și spectrul

[Geometria Gemini](../gemini_geometry/REPORT.md) produce translația controlată D(X)↦D(X+cδ) în 6(r−1) T pentru un bit c și δ fix. În baza invariantă Y²+Y, Y=X/δ, se schimbă (r−1)/2 cuvinte a câte 12 biți. Testul unui punct fix are 11 T. Selectorul de 856 T presupune că ambele etichete sunt în prima fereastră de 16. Registrul raportează 9.281 asemenea intrări din cele 10.405 testate. Fereastra numerică 0…15 nu este literalmente subcorpul GF(16) în baza actuală, fiindcă include 1 și pe 2, acesta din urmă de ordin 4095. O schimbare de bază poate modifica ordinea.

[Sufixele coordonatorului](../receipts/suffix.json) elimină ipoteza prefixului comun. La r=35 sunt 11.617 perechi cu prefixe diferite în lotul de 102.554 de intrări. Cele trei translații folosesc deplasările u, u+v și v, cu cost total de 95.256 T pe toate cele 28 de treceri. Rămân 14.440 pentru inițializări, vizite și restaurări, adică 109.696 T în total. În prima fereastră se caută prima rădăcină. În a doua se caută a doua numai dacă prefixele coincid. La deplasarea unui zero, testele pe primii doi coeficienți disting o apariție de cel puțin două. Sufixele necesită prefixele ordonate în ținte, nu un factor nedecodat.

Am reverificat toate profilurile DP de [emisie directă](../chair/OBSTRUCTIONS.md) pentru lățimile 1…9, inclusiv amprentele. Pentru 28 de apeluri AB fără stare neliniară suplimentară am 151.376 T la intervale de cel mult șase etichete și 141.818 la șapte. Primul preț depășește singur 150.618,432078. La cinci etichete în blocuri neconsecutive, 136.186 depășește bugetul rămas după F₅. Demonstrația trece la N_w prin g=1/(wP′), P fiind produsul real, așa că N_w=X^(r−k). Pentru **prefixe** emise separat, 2Σᵣ(⌊(4096−r)/8⌋+⌊(4097−r)/8⌋−26)=27.768. Rezultă 323.874 T, cu 6.637,567922 T peste plafon înainte de H și selectorul de la r=7.

[Gemini Spectral](../gemini_spectral/REPORT.md) și [testele sale](../gemini_spectral/receipt.json) dau cinci repere pentru transferul nou.

1. Un contor în caracteristica doi dă numai paritatea. Pentru ridicarea scalară în Z/64Z, polinomul de grad șase verificat pe 64 de valori este minimal deoarece a șasea diferență finită este 32 modulo 64. Cele 215 orbite numără exponenți de greutate până la șase, fără să impună un număr universal de porți. Am nevoie doar de adunarea Witt de lungime doi **după** calculul rangului.
2. Drumul către o rădăcină de multiplicitate impară nu păstrează ordinea. A încălcat GROUP16 la 468 din 500 de cazuri și poate pierde toate cele 17 perechi {2j,2j+1}. În particular nu pot înlocui informația de rang prin paritate.
3. Proiectorul binar T=Tr(αX)^64 modulo D se anulează pe întregul factor de umplere. Rangul înmulțirii este numărul rădăcinilor reale selectate. Urma dă numai paritatea. Pentru exact două elemente reale determinantul de extragere 1/(C(a)C(b)) este nenul. Această concluzie necesită ipoteza de cardinalitate. În [testul cu numărător mascat](../chair/projector.cpp), din cele 31.527 de cazuri ponderate cu mai mult de două elemente, 31.520 au determinantul de momente nenul. Acolo se verifică relația de recurență pe întregul polinom. Un determinant nenul singur nu clasifică perechea.
4. Martorii pentru ordini totale sunt limite pentru gradul funcției vectoriale, fără concluzie că fiecare bit sau fiecare mască are acel grad. Certificatul exterior la r=2 dă cel puțin grad cinci pentru o rădăcină aleasă arbitrar. La r=35, pentru ieșirile aflate doar în D, rămân și rangurile de la [Astra Selector](../astra_selector/REPORT.md), între care 396/396 pentru C modulo grad cinci pe felia cu primii doi coeficienți subdominanți nuli.
5. Cele 16 clase ale urmei relative spre GF(16) încap informațional, dar pot pune toate cele 35 de rădăcini în același coș. Baza și etichetele s-ar schimba. Nici ipoteza de unică rădăcină, nici costul de fază nu rezultă din numărul de biți.

### Corecții care afectează interpretarea

- Cu m=r−k și P real, g=1/w dă N_w=XᵐP′. Avem D′=XᵐP′+(m mod 2)X^(m−1)P. **N_w=D′ este fals în general la m impar.** De exemplu D=X³⁴(X+1) are m par și egalitatea ține. Pentru D=X³⁵ avem N=0 și D′=X³⁴. Pentru un martor nevid, D=X(X+1), N=X și D′=1. Transferul limitelor de grad rămâne valid până la grad 11 prin extinderea în amplitudini. Un polinom de grad sub 12 pe 12 biți care se anulează la toate valorile nenule se anulează și la zero prin suma XOR. Repet pentru fiecare amplitudine și obțin N=0 la D fix. Aceasta este o identitate polinomială, fără introducerea de simboluri fizice cu amplitudine zero.
- La testarea prin reuniuni, limita 479 din geometrie privește acoperirile la dreapta pentru minimul necompletat. Pentru probe OR numai pe poziții reale se obține chiar o condiție neordonată. Dacă o coloană este acoperită de cel mult 34 de altele, extind celelalte la 34 fără ea. Adăugarea coloanei păstrează răspunsurile, dar schimbă prima ieșire din zero în reală. Dacă sunt permise probe ce includ și poziția zero, comparația la 33 și 34 păstrează zero în ambele suporturi, impunând parametrul 33 pentru acest argument. Egalitatea a două limite inferioare nu dovedește egalitatea optimelor. Limita în grad obișnuit ≥|P| pentru un polinom ce detectează intersecția prin anulare nu se traduce în același grad binar.
- Hiperovala cu 18 puncte în AG(3,16) separă **planele** de drepte. Toate cele 4.368 de plane au intersecție pară, dar dreapta 4+4·GF(16) întâlnește mulțimea dată numai în 4. Am verificat-o explicit în baza 0x1053. Exemplul nu infirmă toate testele cu drepte.
- Pentru fibra din coșul zero, n locuri permit Σ_{j=0}^n C(255,j) alegeri, incluzând poziții reale și umplerea. Celelalte coșuri au C(256,n) alegeri. Maximul corectat are log₂=259,120955, față de 259,120822 pentru 35 distincte. Rotunjirea rămâne 260, deci 400 de biți lângă polinomul de 140 sau 310 lângă 50 de marcaje. Aceasta nu este o descriere a unui circuit de compresie.


## 3. Arhitectura aleasă · Transferul celor două prefixe prin adunare Witt

### Ecuația

Păstrez N₁,D la fiecare selector cu r≥9, folosesc [cele două ferestre de sufix](../chair/suffix.py), iar mai jos păstrez F₇ Astra, F₅ Neon și F₃ R4. Pozițiile ordonate sunt a,b. Prefixele lor de nouă biți sunt A=⌊a/8⌋ și B=⌊b/8⌋. În această secțiune A și B sunt numere de fereastră, distincte de polinoamele de ponderare ale lui H.

Folosesc un corp separat K de 512 elemente numai pentru codul prefixelor. Construiesc GF(8) cu modulul binar 1011 și K=GF(8)[t]/(t³+t+2), unde 2 denotă simbolul cu cifre binare 010. Cubica nu are rădăcină în GF(8). Cele trei cifre de 3 biți din numărul ferestrei dau coeficienții în baza 1,t,t², începând de la cifra inferioară. Nu presupun că K este subcorp în GF(4096).

În W₂(K) scriu [u]=(u,0) și folosesc

    (s,p)+(h,g)=(s+h,p+g+sh)
    −[u]=(u,u²),           2[u]=(0,u²).

Pentru t=511,…,1, Jₜ este numărul rădăcinilor reale în ferestrele t…511. Definim Fₜ=max(0,Jₜ−(r−2)). Acesta ia valorile 0,1,2 și este tocmai suma întreagă [A≥t]+[B≥t], deoarece dintre cele r locuri numai primele două sunt păstrate. Toate zerourile de umplere sunt în fereastra 0.

    Γ  =  Σ_{t=1}^{511} Fₜ ([t]−[t−1])  =  [A]+[B]  =  (A+B, AB).

Diferența din paranteză folosește etichetele întregi consecutive, apoi operațiile în inel. Egalitatea este telescopică. Într-un interval fără rădăcini situat între A și B, Fₜ=1. Registrul poate deci avansa fără nicio rădăcină nouă. Acesta este motivul pentru care nu aplic pur și simplu limita de 27.768 T de la emisia separată. Codul rămâne injectiv pe perechi neordonate și când A=B≠0, când dă (0,A²). În contrast, o sumă în caracteristica doi a aceluiași vector pentru fiecare prefix ar da zero pentru toate perechile duble.

La un pas t, fie δ=t⊕(t−1) și e=[Jₜ=r−1], f=[Jₜ=r]. Actualizarea efectivă în K, cu s vechi, este

    p ← p + e δ (s+(t−1)) + f δ²
    s ← s + e δ.

La retur desfac întâi s, apoi p. Pentru un bloc [l,h] compun aceste actualizări cu Jₜ=J_{h+1}+Σ_{u=t}^h nᵤ, unde nᵤ e populația ferestrei. Aceasta fixează inclusiv valorile nete cerute unui viitor transfer pe un bloc mare. Nu cer să fie produse individual toate nᵤ sau sumele interioare.

### Realizare explicită a cazului cu ferestre individuale

Las intacte 12r fire pentru N₁ și folosesc evaluările Clifford reversibile în 12r fire ale lui D. Rezerv doar cele două secțiuni superioare de câte 9 biți din viitoarele ținte. Cei șase biți inferiori sunt temporar disponibili și revin la zero înainte de sufix. La primele trei grade rămân 18 fire curate.

- Pun m=⌈log₂(r−1)⌉, z=2ᵐ−(r−1), c=z+J. Folosesc m+1 biți pentru c. Număr descrescător rădăcinile nenule cu lanțul [Astra](../astra_selector/check.py), fără comanda A care scria o rădăcină. Transportul în bitul m rămâne. Pentru Kₚ=min(m+10,876−L−18−m−1) biți de lucru, lungimea drumului de produse este P=path(m+10,Kₚ). În această formulă P denotă lungimea listei. La r=35 am m=6, Kₚ=11 și P=21.
- După fiecare fereastră, bitul superior cₘ este e+f. Se formează e=cₘ(1+c₀) cu un CCX și se plătește HMR din aceiași factori după pas. Înmulțirea lui s cu δ fix este liniară inversabilă. Cei nouă biți controlați și acest CCX costă 10 T. Toate celelalte deplasări ale pasului sunt Clifford. Fiecare actualizare pornește după curățarea temporarelor de numărare.
- Trec și prin etichetele 7…1 fără a actualiza Γ. Astfel contorul se termină la z+k și se curăță prin cele r transpoziții comandate de coeficienții mici ai lui D. La retur refac acel contor prin transpozițiile în ordine inversă, apoi cobor valoarea lui prin complement, incrementare și complement. Pentru t crescător desfac actualizarea **înainte** de a scădea populația ferestrei t. Aceste etape refac și la retur aceleași valori intermediare. Nu se citesc clasic gradele sau populațiile.
- După curățarea contorului decodez Γ în A,B pe aceleași 18 fire. Selectorul compus cere ținte curate la dus și perechea validă la retur. Nu revendic XOR cu ținte arbitrare pentru decodorul neliniar. Contractul este suficient pentru rational și pentru suffix, care nu schimbă prefixele. După sufix, starea este exact N₁,D,a,b. Se reintră la formarea lui p=ab în **GF(4096)**. Nu se folosește produsul prefixelor din K drept produs al rădăcinilor. La retur din rational se anulează mai întâi sufixele, după care se codifică din nou prefixele și se desface transferul.

**PROJECTED pe acest program.** Costul pe apel pentru prefixe este cel mult (4095+r)(P+1)+511·10+302 T. La r=35 sunt 96.272 T, plus 6.116 T pentru sufix. În total, pentru prefixe în ambele sensuri, rezultă cel mult 2.045.748 T. Adaug o singură dată 186.410 pentru aritmetică, împachetare, fază, F₃ și F₅, 109.696 pentru sufixe și 246.176 pentru cele două chemări Astra la r=7. Rezultă 2.588.030 T fără H, respectiv 9.018.910 cu H Astra. Costul este o descompunere constructivă pe macrooperații. Chiar și cele 28·511·10 T ale acumulării individuale depășesc bugetul rămas. Testul relevant privește deci transferurile fuzionate din §4.

### Decodorul în 18 fire auxiliare, cost constructiv ≤302 T pe sens

În K de dimensiune impară folosesc H(v)=v+v⁴+v¹⁶+v⁶⁴+v²⁵⁶. Avem H²+H=v+Tr(v), Tr H(v)=Tr(v) și H este o permutare liniară. Ultima proprietate urmează deoarece nucleul este inclus în {0,1} și H(1)=1. Pentru s≠0, v=p/s² are urmă zero, iar a₀=sH(v) este una dintre rădăcini. Pentru s=0 folosesc a₀=√p. Dacă s≠0 aleg a₀ sau a₀+s după bitul cel mai înalt al lui s în a₀. Emit mai întâi rădăcina cu acel bit zero. Pentru s=0 nu schimb nimic.

1. Calculez h=s⁻¹ totalizat, folosind norma n=s⁷³ în GF(8). Pun t=s⁷², a=n⁶, h=ta. Produsul în K folosește cinci evaluări de polinoame de grad doi și câte șase CCX pentru fiecare produs în GF(8). Pentru t costul este cel mult 30 T. Din st obțin n prin coordonata constantă cu trei produse, deoarece [st]₀=s₀t₀+2(s₁t₂+s₂t₁). Calculez a în 3 T, apoi înlocuiesc fiecare cifră tᵢ cu atᵢ în câte 6 T. Măsurarea vechii cifre se plătește cu n și cifra nouă. Vârful este 9+3+3+3 biți. Șterg a din n, apoi n din s, cu un produs temporar de 6 T pentru termenul cubic din normă. În total ≤75 T.
2. Pentru claritate, norma lui x=x₀+x₁t+x₂t² are expresia x₀³+2x₁³+4x₂³+x₀x₂²+x₀x₁²+2x₁x₂²+2x₀x₁x₂. Este determinantul înmulțirii cu x. La eliminarea lui h, refac n din s în cel mult 39 T, a din n în 3 T, iar t din h prin trei transferuri de câte 6 T. Măsurătorile se plătesc succesiv din a și t pentru vechile cifre ale lui h, din n pentru a, din st pentru n și din s pentru t. În total ≤60 T. La zero toate aceste transferuri au operandul util zero.
3. Cu d,u inverse totalizate și j=0 sau 1, înlocuiesc x cu y=(u+[d=0])^(2ʲ) x. Un test de zero pe 9 biți costă 8 T, prin lanț cu HMR. Adun indicatorul la u, calculez y în 9 biți (≤30 T) și schimb registrele. După prima măsurare a registrului vechi folosesc bitul eliberat pentru b=[du]₀, unde u are acum indicatorul adăugat. Aceasta costă ≤9 T printr-o formă biliniară binară. Fiecare semn se plătește din x=d^(2ʲ)y+y+by. Primul rezultat de măsură se păstrează până când b devine viu. Șterg b din d,u și anulez indicatorul în u prin al doilea test. Total ≤55 T. Aplic întâi cu (s,h,1) pentru v, apoi cu (h,s,0) pentru a₀ după transformarea liniară.
4. Între cele două operații, aplic H și, la s=0, corecția √·∘H⁻¹. Eliminarea binară a dat 23 de adunări controlate, plus 8 T pentru indicator. La sortare, Tⱼ indică faptul că biții de la 8 la j ai lui s sunt zero. Indicatorul schimbului este a₀[8]+Σ_{j=1}^8 Tⱼ(a₀[j]+a₀[j−1])+T₀a₀[0]. Cu 8 produse de prefix, 9 pentru indicator și 9 pentru adunarea condiționată a lui s, rezultă 26 T. După sortare se poate plăti indicatorul prin Tr(hA), deoarece înainte de sortare Tr(ha₀)=0 și Tr(1)=1. La s=0 ambele sunt zero. La inversare interschimb cele două metode de a obține indicatorul.
5. Prețul maxim este 75+60+2·55+8+23+26=302 T. Inversa folosește aceleași costuri, inversează transformarea liniară, iar pentru cele două diviziuni interschimbă d și u în ordine inversă. Am verificat funcțiile, identitățile de plată și codificarea în ambele sensuri. Nu pretind verificare HMR individuală a unui flux binar nou.


## 4. De ce nici eliminarea emisiilor pe bloc nu ajunge

### Ipoteza exactă și trecerea de la rang la T

Fixez un nivel r din 9,11,…,35. Împart cele 511 ferestre nenule de prefix în intervale publice disjuncte, eventual de lungimi diferite. O fereastră are opt etichete. Le parcurg de sus în jos. La sfârșitul fiecărui interval cer un **rezumat al istoricului**. El poate fi orice cod binar cu următoarele două proprietăți.

1. Este o funcție numai a rădăcinilor din intervalele deja parcurse. Este prezent pe fire la acea frontieră, sau se obține din ele și din intrări prin forme afine. Nu îi cer să conțină pozițiile, contorul sau o anumită codificare.
2. Două istorii cu același rezumat, pentru orice continuare comună legală, dau aceleași două prefixe finale. Starea de control nu primește anticipat k sau o funcție neliniară a părții nevizitate. D și N pot fi utilizate în lucru. O scurtătură globală din ele care ar distinge două istorii după ce rezumatul le-a confundat încalcă explicit această ipoteză.

Consider și returul când vizitează aceleași frontiere sau o altă familie de rezumate cu aceste proprietăți. Pentru o inversă care nu trece prin astfel de stări limita nu se dublează automat. Apelurile se închid separat pe interfața indicată. Fixând rezultatele HMR, spațiul funcțiilor de valoare pe toate firele întâlnite, la toate momentele, este generat de intrările afine și cel mult un produs binar nou pentru fiecare CCX ori CSWAP. CCZ și corecțiile diagonale nu măresc acest spațiu. Prin urmare rangul ieșirilor intermediare **împreună**, modulo intrările afine, este o limită în T. Nu este necesar ca aceste funcții să fie simultan vii. Ordinea temporală inversă nu schimbă rangul reuniunii.

### Separarea continuărilor

Pentru un interval I=[l,h] cu l≥16, iau istorii cu nimic mai sus și cu n=0,…,min(8|I|,r) rădăcini în I. În acest test particular aleg poziții distincte fixe pentru fiecare n. Dacă n₁<n₂, continuarea comună cu r−n₂ poziții în 8…127 produce la n₂ un suport plin cu primul prefix nenul. La n₁ există cel puțin o umplere și primul prefix este zero. Cele două istorii trebuie deci distinse la sfârșitul lui I. Pentru a face testul de rang pot acum pune toate continuările vide deoarece rezumatul nu depinde de ele.

Rezultă cel puțin 1+min(8|I|,r) stări distincte la această tăietură. Pe aceleași intrări toate rezumatele anterioare sunt constante. Câștigul de rang modulo funcțiile anterioare și constanta este cel puțin

    gᵣ(I) = ⌈log₂(1+min(8|I|,r))⌉.

Pentru l<16 pun costul zero. Nu am cerut nici măcar ca circuitul să afle sau să emită vreo etichetă în I. Acesta este argumentul care permite trecerea de la o limită de emisie la una de stare.

### De ce scădem numai cinci direcții la intrare

Fixez toate pozițiile deja extrase la zero, posibil pentru orice k≤r. Pe suporturi pline din 8…127, toate rezumatele taxate mai sus sunt constante, iar gradele și marcajele anterioare sunt fixe. Diferențele stărilor (N,D) pe această subfamilie au rang 24r−5.

- La D fix, N variază în toate cele 12r direcții. Polinoamele D/(X+x) formează o bază prin evaluarea pe suport, w(x) este nenul, iar diferențele dintre două valori nenule acoperă tot corpul.
- Pun V={0,…,127} de dimensiune binară șapte. Pentru K produsul a r−2 factori ficși dintre 8…127, cele patru alegeri (x,y), (x+u,y), (x,y+v), (x+u,y+v) dau prin XOR polinomul uvK. Aici u,v∈V sunt nenule. Se aleg x,y în V evitând pozițiile 0…7, rădăcinile lui K și coliziunile. Chiar la a doua alegere sunt interzise cel mult 2(8+33+2)=86<128 valori. Produsele uv generează F deoarece puterile monomiale 0…6 pe fiecare factor acoperă exponenții 0…11.
- Omit succesiv un punct din r−1 etichete fixe. Cele r−1 polinoame K sunt o bază a gradelor sub r−1. Am obținut 12(r−1) direcții. Variația unei singure etichete mai dă șapte în coeficientul subdominant. El nu poate da mai multe, fiind XOR-ul unor elemente din V. La r=35, check.py reproduce explicit cele 408+7 direcții ale locatorului.

Astfel, modulo constante, funcțiile afine ale intrării care pot coincide cu o combinație a rezumatelor au dimensiune cel mult cinci. La retur permit încă 18 direcții pentru cele două prefixe cunoscute după anularea sufixelor, deci scad 23. Nu presupun că sunt independente. Pentru fiecare r reducerea totală permisă este de 28. O tăietură care păstrează auxiliari neliniari suplimentari de la alt apel cere altă analiză.

### Limita întărită pentru transferul Witt

În programul concret, la fiecare frontieră de bloc sunt expuse c și Γ. Fie Bmax=⌊(4097−r)/8⌋. Folosesc numai intervalele cu l≥16 și h<Bmax. Pentru fiecare j=0,…,r−1 aleg j rădăcini fixe mai mari decât întregul bloc. Compar cu aceeași istorie și încă o rădăcină cu prefix y∈I. Toate rezumatele anterioare coincid în fiecare pereche de comparație. Prin urmare rangul rândurilor de diferențe este un câștig de rang modulo trecut.

- Pentru 0≤j≤r−3 schimbarea contorului este (z+j) XOR (z+j+1), iar Γ rămâne zero. Aceste măști generează toți cei m biți inferiori. Intervalul de numărare trece prin transporturile de lungime 0…m−1. Am verificat și rangul întreg explicit la fiecare r.
- Pentru j=r−2, schimbarea include bitul de sus al contorului. Modulo primii m biți ea este (1,v,(l−1)v), v=y XOR (l−1).
- Pentru j=r−1, aleg prefixul celei mai mici rădăcini fixe B oriunde în h+1…Bmax. Este posibil prin alegerea etichetei 8B și a celor mai mari r−2 poziții. Înainte de adăugarea lui y, suma după I este [B]−[l−1]. Adăugarea lui y schimbă suma în inel cu [y]−[l−1]. Diferența **binară** a celor două stări este deci (0,v,Bv) modulo cei m biți inferiori. Termenul Bv include transportul din prima coordonată.
- Prin diferența acestor ultime rânduri la y fix obțin (0,0,(B+B₀)v). Pun V_I=span₂{y XOR (l−1)} pentru y∈I și U_h=span₂{B XOR (h+1)} pentru B∈[h+1,Bmax]. Toate produsele de baze din V_I și U_h sunt în spațiul ultimei coordonate. Proiecția rândurilor pe a doua coordonată mai dă dim V_I, iar bitul superior al contorului încă unu.

Așadar un cost sigur pentru I este

    wᵣ(I) = m + 1 + dim V_I + dim span₂(V_I · U_h).

În afara zonei indicate pun zero. Funcția weight_tables calculează produsele în K. Diferențele consecutive y XOR (y−1) generează același V_I prin telescopare. Am verificat suplimentar rangul pe rândurile explicite pentru intervale de control de la r=9 și 35.

Pentru fiecare dintre g și w, separat, permit până la b ferestre pe bloc și optimizez inclusiv alinierea. Pentru j=1,…,511 folosesc

    P(0)=0
    P(j)=min_{1≤t≤min(b,j)} P(j−t)+cost([j−t+1,j]).
    LB(b)=Σ_{r=9,11,…,35} (2Pᵣ(511)−28).

| b | Rezumat arbitrar | Contor și Γ |
|---:|---:|---:|
| 1 | 55.160 | 201.558 |
| 2 | 32.324 | 111.022 |
| 3 | 21.388 | 76.334 |
| 4 | 16.444 | 59.038 |
| 8 | 8.016 | 30.830 |
| 11 | 5.724 | 22.538 |
| 12 | 5.184 | 20.856 |
| 13 | 4.772 | 19.186 |
| 16 | 3.800 | 15.576 |

**Condiție de respingere.** Cu aritmetica N₁ AB, F₅ și sufixele actuale, cer

    T_prefixe + T_selectare7 + T_H + T_H⁻¹ < 21.130,432078.

Un rezumat suficient reînceput separat la fiecare nivel, cu blocuri de până la trei ferestre, eșuează deja cu 257,567922 T înainte de H și selecția la 7. Transferul Witt cu până la 11 ferestre eșuează cu 1.407,567922 T în aceleași condiții.

Mai mult, în N₁,D la H separat, fiecare sens cere cel puțin 828 T în modelul de rang. Cele 840 de coordonate S sunt independente modulo constante, prin variația ponderii unei singure poziții și interpolarea unui polinom de grad ≤69. Și N₁,D au 840 de direcții, prin același argument de bază ca pentru etichetele mici, folosind acum tot corpul. Dintre combinațiile din S, numai cele 12 direcții ale lui S₀ sunt afine în N₁,D, prin §1. Intersecția are aceeași dimensiune în ambele sensuri. Rezultă 840−12=828 pentru fiecare. La 12 ferestre depășirea minimă este 20.856+1.656−21.130,432078=1.381,567922 T. La 13 mai rămân doar 288,432078 T pentru selecția la 7 și costul ambelor sensuri ale lui H peste limitele de rang. Niciuna dintre limitele mici de la 13 sau 16 nu este un algoritm de atingere a acelui preț.

## 5. Legătura cu starea comună din arbore

[Arborele coordonatorului](../chair/tree.cpp) schimbă exact ipoteza folosită în §4. La un nod, pentru masca binară T=Tr(αX) a bitului următor, pune B=NT mod D. Atunci

    D₀ = gcd(D,B),   D₁ = D/D₀
    N₀ = (N+B)/D₁,  N₁ = B/D₀
    D = D₀D₁,        N = N₀D₁ + N₁D₀.

Indicii 0,1 de aici marchează copiii. La orice rădăcină reală N(x)≠0, deci testul prin gcd alege exact copilul din stânga. La umplere Xᵐ divide atât N, cât și B, deci toate zerourile merg în stânga. Este și explicația compatibilității cu proiectorul spectral. T singur poate să nu fie idempotent pe componenta nilpotentă. Totuși NT²=NT modulo D, deoarece N anulează acea componentă. Ridicarea la 64 este necesară pentru idempotentul binar tratat separat în acea soluție, nu pentru această multiplicare cu N. În particular nu apare singularitatea despărțirii cu umplere în ambii copii din Neon Global.

La o frontieră publică fără prefixe care se conțin unele pe altele, fie lᵢ lungimile prefixelor ocupate. Pentru fiecare nod, prefixul coeficientului subdominant este prefixul etichetei dacă gradul este impar și zero dacă gradul este par. Astfel se eliberează Σlᵢ biți. Pentru b noduri nevide compozițiile pozitive ale lui 35 sunt C(34,b−1). Deoarece Σ 2^(−lᵢ)≤1 pe frontiera publică întreagă, suma produselor de câte b ponderi distincte este cel mult 1/b!. Costul Kraft fără partea fixă este deci cel mult Σ C(34,b−1)/b! ≤1602,507 < 2048. Cei 11 biți suplimentari ajung pentru un cod de lungime 11+Σlᵢ. [Programul coordonatorului](../chair/tree.py) și [registrul](../receipts/tree.json) confirmă serializarea canonică la cele 12 adâncimi uniforme, pe 102.400+154 de intrări și la retur. **851 reprezintă biții de date de la tăieturi**. La 876 ar rămâne 25 de fire la acele tăieturi, fără dovada că se poate opera împărțirea, gcd-ul și accesul la cod în acel spațiu.

În limbajul transferului ales, dacă sunt date gradele dₜ ale nodurilor de la adâncimea nouă, atunci Jₜ=Σ_{u≥t} dᵤ pentru t>0. Putem chiar obține Γ **direct din cele două grade la care se ating primele două locuri**, prin [A]+[B], fără a expune toate Γ intermediare. Mai precis, pentru un nod ce acoperă prefixele [l,h], dacă în exteriorul lui la dreapta sunt j locuri și în el sunt d, numărul de locuri selectate din nod este

    max(0,j+d−r+2) − max(0,j−r+2).

Rezultatul este 0, 1 sau 2 inclusiv pentru zerouri și copii goi. La coborâre j trece neschimbat în dreapta și devine j+d_dreapta în stânga. Aceasta este interfața care leagă același transfer de gradele arborelui. O singură stare de grade actualizată de-a lungul arborelui nu reîncepe din D la fiecare apel. Nici limita de 21.388 T, nici cea pentru Γ materializat după fiecare bloc nu i se aplică automat.

**Decizie.** Resping implementarea separată a transferului, chiar fuzionată în blocuri de până la 12 ferestre cu starea Witt explicită. Pentru reutilizare, primul test lipsă este actualizarea coerentă a gradelor și a sarcinii de 0, 1 sau 2 locuri direct în codul arborelui, inclusiv anularea în sens invers. La lățimea țintă nu încape încă un D dens. Operațiile de împărțire trebuie taxate, iar suffix.py cere un locator unic, nu o colecție de polinoame. Dacă se dorește revenirea la același subtotal și la sufixele existente, trebuie prețuită și refacerea acelui D. Dacă arborele produce direct frunzele, costul înlocuiește componentele de extracție și selecție, iar conectarea la fază și returul trebuie recalculate. Nu proiectez un preț global pentru această operație lipsă.

### Reproducere și limite

[check.py](check.py) rulează local prin comanda de mai jos, cu mediul din [mandat](../BRIEF.md). [receipt.json](receipt.json) identifică intrările citite de calcul. După calcul, coordonatorul a completat RESULTS.json cu prefix_tree. Am verificat separat noua secțiune și registrul arborelui. Amprenta anterioară a centralizatorului rămâne în receipt.json pentru a identifica exact intrarea de la rulare. Subtotalurile utilizate sunt aceleași. [handoff.json](handoff.json) separă costurile propunerii și limitele de rang. Nu revendic prioritate bibliografică și nu folosesc rezumatele de literatură drept probe în locul calculelor.

    python -I -B ..\guard.py check.py

