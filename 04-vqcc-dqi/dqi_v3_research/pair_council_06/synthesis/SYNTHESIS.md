<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 6 · De la perechea (N,D) la frontiera de nivel 9 prin norme deformate

**VERIFIED local, la nivel de polinoame.** O singură transformare, aplicată de două ori în turnul corpului, duce perechea inițială direct la frontiera folosită de circuitul de fază. Am înlocuit căutările repetate printre 2.048 de etichete cu plieri aditive și extragerea unor coeficienți Taylor. Singurul corp în care încerc individual toate valorile de etichetă este GF(8). Transformarea păstrează și reziduurile când mai multe etichete au aceeași proiecție, inclusiv dacă suma lor în corp se anulează.

**Rezultatul de spațiu** este un pachet intermediar nesortat de exact **840 de biți**. Se poate reciti fără lista prefixelor și fără tabel auxiliar de grade. În 307 probe am verificat pachetul, cele două frontiere și returul. Pe cele 290 de intrări comune am comparat direct cu toate cuvintele stocate de coordonator. Zero diferențe. [Probe și amprente](receipt.json) · [Plierea](transfer.py) · [Pachetul](graded.py) · [Verificarea](check.py).

**VERIFIED la nivel de porți, §4.3.** Pe frontiera deja formată la nivelul 6 am implementat operația conjugată adunării lui LR′ în N cu 844 T pe sens la Q=876. Am verificat 116.993 de rânduri și 144 de probe suplimentare.

**Limita principală.** Cei 840 de biți măsoară starea între operații. Vârful Q cu toate controalele și costul T în fiecare sens al transformării sunt necunoscute. Un calcul direct care materializează coloanele Taylor depășește lățimea. Nici modelul de produse pentru ordinul maxim nu este competitiv. Nu revendic un circuit global, un scor nou sau prioritate bibliografică.

## 1. Ce se unește efectiv

Folosesc corpul K=GF(4096) în baza polinomială 0x1053 și baza aliniată curentă din [tower.py](../chair/tower.py). Pentru un pas, q este 64, apoi 8. Scriu fiecare etichetă x=v+γu în GF(q²), cu u,v în B=GF(q), și δ=γ^q+γ. Valorile g rămân în K inclusiv la pasul q=8. În reprezentarea polinomială a lui K avem

| Pas | γ | δ | Coordonata u | Coordonata v |
|---|---:|---:|---|---|
| 4096 → 64 | 12 | 937 | cei șase biți superiori | cei șase biți inferiori |
| 64 → 8 | 70 | 1 | următorii trei biți | ultimii trei biți |

Coordonatele sunt cele ale bazei aliniate. Am verificat u=(x^q+x)/δ, v=x+γu pe toate cele 4.096+64 de elemente. Bitul 11 al reprezentării inițiale coincide cu cel al coordonatei în turn pe toate cele 4.096 de etichete. Ceilalți biți nu trebuie identificați cu biții bazei vechi. Verificarea folosește baza cu γ=12 și amprentele ei din [tower.json](../receipts/tower.json).

La fiecare grup u de m etichete vreau polinoamele locale

    Dᵤ(Y) + εNᵤ(Y) = ∏_{i:uᵢ=u} (Y+vᵢ+εgᵢ),      ε²=0.

Iată parcursul folosit în [test](check.py).

1. Intră D+εN monic, cu D=X^(35−k)∏(X+x) și N/D=Σgₓ/(X+x). La nivelul 6 ordonez grupurile după u. În fiecare dintre cele m sloturi stochez prefixul de șase biți și un coeficient nemonic al lui Dᵤ pe șase biți. Al doilea tablou conține Nᵤ pe 12 biți.
2. Reaplic aceeași transformare locală grupurilor de la nivelul 6. La nivelul 9 am nouă biți de prefix repetați în fiecare slot, trei biți ai locatorului în GF(8) și 12 biți ai numărătorului. Puterile sunt în ordine crescătoare. Aceasta este chiar interfața din [tower.cpp](../chair/tower.cpp) consumată de [roll.py](../chair/roll.py).
3. La retur, prefixele consecutive identice refac grupurile fără date dinaintea despărțirii. Translația Y←X+γu se inversează prin aceeași adunare. Înmulțesc polinoamele duale ale grupurilor și recuperez ambii părinți, apoi (N,D). Identitatea este (L+εU)(R+εV)=LR+ε(UR+VL).
4. Am verificat și intrarea de la nivelul 1. Din aceiași copii de nivel 6, separ după bitul superior și recompun polinoamele fiecărei jumătăți. Le serializez și recitesc în pachetul R5 de 851 de biți. Aplic plierea separat fiecărui copil recitit. Grupurile rezultate sunt disjuncte și deja în ordinea corectă între cele două jumătăți. Se obțin exact aceleași cuvinte la h=6 și h=9 ca pe drumul direct. Într-un program care pornește direct din (N,D), această verificare de compatibilitate nu cere executarea rădăcinii scumpe.

## 2. De ce plierea păstrează aici și informația din fibre

În [gemini_trace, §2.4 și W6](../gemini_trace/REPORT.md), plierea simplă pierde alegerea etichetei dintr-o pereche care se proiectează la același punct. Extind plierea cu un parametru formal t independent de ε. Cheia este citirea termenilor inițiali la **multiplicitatea reală a fiecărei fibre**.

### 2.1 Calculul fără etichetele de intrare

Pun s=1+δt. Plec de la polinomul

    P(X,t)=s^r [D(X/s)+εδ N(X/s)].

Aceasta este o formulă polinomială. Coeficientul de indice i se înmulțește cu s^(r−i), iar în partea duală și cu δ. Pentru grade fixe, fiecare coeficient al unei puteri a lui t se obține liniar peste GF(2), prin paritatea coeficienților binomiali.

Pentru baza b₀,…,b_{d−1} a lui B în K, d=log₂ q, iau ψ₀(X)=X, ηⱼ=ψⱼ(bⱼ), ψⱼ₊₁=ψⱼ²+ηⱼψⱼ. Polinomul final este X^q+X, fiind monic, de grad q, cu toate rădăcinile din B. Pentru fiecare η, scriu P=A(W)+X B₁(W), W=X²+ηX. Produsul P(X)P(X+η) dă noul polinom în W

    A² + η A B₁ + W B₁².

Dacă A=A₀+εA₁ și B₁=C₀+εC₁, partea duală devine η(A₀C₁+A₁C₀). Aceasta este operația din [fold](transfer.py). O aplic de șase sau trei ori. La sfârșit înlocuiesc W cu δZ și înmulțesc cu δ^(−r). Toate operațiile se pot face trunchiat în t. Indicii de la această etapă sunt grade polinomiale, fără acces la suportul de referință.

Pentru demonstrație, factorizez doar simbolic polinomul inițial. După normalizare, rezultatul J=J₀+εJ₁ este

    J(Z,t) = ∏ᵢ [ Z + uᵢ + t xᵢ + t^q xᵢ^q + ε(1+δt)gᵢ ].

Într-adevăr (sxᵢ+εδs gᵢ)^q=s^q xᵢ^q, iar δ^q=δ. Termenul ε dispare din puterea q și rămâne din termenul liniar al proiecției. Factorul δ inițial asigură exact gᵢ la ordinul zero în t. Termenul t^q nu se aruncă în program, inclusiv când ordinul depășește 8 la o pliere recursivă.

### 2.2 Citirea coeficienților diagonali

F(Z)=J₀(Z,0)=∏ᵤ(Z+u)^mᵤ. Pentru u ocupat, m=mᵤ, notez cᵤ=∏_{w≠u}(u+w)^mʷ, unde mʷ denotă multiplicitatea lui w. Echivalent, cᵤ este coeficientul lui H^m în F(u+H). Este nenul, chiar la m par.

    [t^m]     J₀(u+t(Y+γu),t) = cᵤ Dᵤ(Y)
    [t^(m−1)] J₁(u+t(Y+γu),t) = cᵤ Nᵤ(Y).

Fiecare factor din grup începe cu t(Y+vᵢ), iar fiecare factor exterior începe cu u+w nenul. O contribuție în ε ia gᵢ în locul unuia dintre cei m factori proprii. Dacă îl ia din exterior, ordinul este cel puțin m. De aici rezultă cele două formule inclusiv când coeficientul căutat al lui Nᵤ se anulează. Nu se divide prin F′(u). Pentru m>1 acea derivată ar fi zero.

În [diagonal](transfer.py) citesc mai întâi coeficienții din J(u+tY,t), apoi translatez cu γu. În construcția compactă de mai jos absorb translația într-o substituție globală. Aceste două implementări sunt comparate pe drumuri diferite.

### 2.3 Scăderea ordinului maxim

Este suficient ordinul h egal cu **a doua cea mai mare multiplicitate**, sau zero dacă există un singur grup. În această secțiune h este ordinul Taylor, independent de adâncimea din arbore. Grupele de m≤h se extrag din coloanele 0…h ale lui J₀ și 0…h−1 ale lui J₁. Dacă există o grupă mai mare, este unică. Recompun în coordonata părinte produsul E+εW al tuturor celorlalte grupe și recuperez grupa omisă prin

    C = D/E,        V = (N + W C)/E.

Ambele împărțiri sunt exacte, E este monic. Urmează aceeași translație locală. La egalitate pe primul loc se pot extrage toate grupele. La un singur grup E=1. Rezultă h≤⌊r/2⌋, deci **17 la rădăcină**, chiar dacă toate cele 35 de poziții au același prefix. Construcția presupune încă acces la părintele original pentru împărțirea exactă.

Umplerea repetată Xᵐ rămâne în grupa zero, cu reziduuri nule. O rădăcină reală cu sufix zero într-un prefix nenul își păstrează g. Grupurile vide nu emit cuvinte și reprezintă (0,1). Aceste reguli se aplică și când unul dintre cei doi copii de la h=1 este vid.

## 3. Un pachet intermediar care ocupă exact 840 de biți

Păstrarea tuturor coloanelor lui J ar fi prea largă. Folosesc următoarea identitate de divizibilitate din [graded.py](graded.py). Definim F₀=F și

    Gⱼ = gcd(Fⱼ₋₁, Z^q+Z),      Fⱼ=Fⱼ₋₁/Gⱼ,      j≥1.

Astfel Gⱼ este produsul simplu al lui Z+u pentru grupele cu mᵤ≥j, iar Fⱼ are exponenții max(0,mᵤ−j). Rezultă Gⱼ₊₁ | Gⱼ, fiecare Gⱼ este fără pătrate și Σ deg Gⱼ=r. Aceste polinoame se recalculează din F. Se oprește reprezentarea când Fⱼ=1.

Scriu J̃(Z,t)=J((1+γt)Z,t), Aⱼ=[tʲ]J̃₀ și Bⱼ=[t^(j−1)]J̃₁. Cu H=Z+u, termenii proprii ai unui factor în jurul lui u încep cu H+t vᵢ+εgᵢ. Termenii tH, t^q și εt nu pot contribui la gradele totale minime. Coeficientul Aⱼ conține cel puțin mᵤ−j factori H dacă mᵤ≥j. La Bⱼ o alegere în ε și cele j−1 puteri de t consumă tot cel mult j factori. Deci **Fⱼ divide simultan Aⱼ și Bⱼ**.

În inelul modulo Gⱼ pun C₀=1 și Cⱼ=Cⱼ₋₁ Gⱼ′ mod Gⱼ. Reducerea valorii precedente este validă datorită incluziunii grupelor. La o rădăcină u a lui Gⱼ,

    Cⱼ(u) = ∏_{w≠u}(u+w)^min(j,mʷ) ≠ 0.

Acesta este tocmai raportul dintre produsul exterior cᵤ și valoarea părții exterioare eliminate cu Fⱼ. Rezultă cele două **resturi normalizate**

    Pⱼ = (Aⱼ/Fⱼ) Cⱼ^(q−2) mod Gⱼ
    Tⱼ = (Bⱼ/Fⱼ) Cⱼ^(q−2) mod Gⱼ.

La fiecare u de multiplicitate m≥j ele furnizează [Y^(m−j)]Dᵤ și [Y^(m−j)]Nᵤ. Puterea q−2 inversează Cⱼ punct cu punct în B. Ea este aplicată numai normalizatorului, nu amplitudinilor. Pⱼ este peste B prin unicitatea interpolării în punctele distincte din B. Tⱼ este peste K. Pentru j>h rămas, Gⱼ este liniar și înregistrez cei doi coeficienți recâștigați prin împărțire exactă.

| Segment | Număr de coeficienți | Biți la q=64 |
|---|---:|---:|
| F fără termenul monic | r | 210 |
| Toate Pⱼ, fiecare pe deg Gⱼ cuvinte | r | 210 |
| Toate Tⱼ, aceeași convenție | r | 420 |
| **Total la r=35** | **3r** | **840** |

[send6](graded.py) scrie exact 105 octeți și îi recitește înainte de a produce nodurile. Nu se transmite nicio listă a multiplicităților. În pasul q=8 rămân cei șase biți de prefix ai părintelui în fiecare slot, la care se adaugă 3+3+12 biți. Tot 24 de biți pe slot.

Pentru a desface F peste GF(64), aplic aceeași transformare cu q=8 numai pe numitorul F. Acest polinom poate avea **și rădăcini nenule multiple**. În GF(8) citesc ordinul de anulare la fiecare dintre cele opt constante prin coeficienții Taylor, inclusiv pentru polinoamele de sufix rămase. Aceasta furnizează etichetele ordonate. Pⱼ și Tⱼ se evaluează pe ele. Indicii de lungime variabilă, gcd-ul și accesul la resturi sunt încă operații de referință.

## 4. Masca Cartier în cele trei reprezentări

Pentru a evita confuzia între Q ca lățime și masca polinomială, o notez aici cu M=LR′. Pe rădăcinile reale M/D=R′/R este suma fracțiilor cu reziduu 1 din dreapta. Masca schimbă gₓ în gₓ+[bit₁₁(x)=1]. Unele valori modificate pot deveni zero. Transferul prin norme folosește etichetele din D și rămâne valid în acest caz. O operație ulterioară care ar cere gₓ≠0 trebuie reevaluată.

### 4.1 Momentele și coordonatele Cartier au un adaptor triunghiular

Fie pᵢ=Σ_{x∈dreapta} xⁱ. Avem p₀=bit₁₁(D₃₄) și p₂ᵢ=pᵢ². [mask.py](../chair/mask.py) calculează în 2.048 de puncte fiecare indicator o singură dată. Încarcă prin CX 17 momente impare și folosește paritatea și Frobenius pentru restul. [Registrul](../receipts/mask.json) include 116.993 de cazuri, cu zero semne neplătite și restaurare exactă.

| Port ocupat | Fără grad, T pe sens | Cu grad, T pe sens |
|---|---:|---:|
| Primele 35 de momente | 22.528 | 32.768 |
| N în baza monomială | 34.876 | 45.116 |
| Q maxim | 851 | 861 |

Diferența între rândurile de cost este 2×6.174 T pentru adaptoare. Pe portul N rezultatul conține **N+M**, iar D este păstrat. Nu apare un registru curat M și încă nu s-au obținut factorii.

[chart.py](../chair/chart.py) și [chart.json](../receipts/chart.json) verifică, separat, o schimbare reversibilă de coordonate de 3.864 T pe sens, Q=840. XOR-ul dintre cele două schimbări folosește în acel test o referință de valori. S=√M′ are 17 coeficienți. Legătura cu p₁,p₃,…,p₃₃ se vede din dezvoltarea lui M/D la infinit. Cu dⱼ=D₃₅₋ⱼ, d₀=1, avem

    S₁₆₋ⱼ² = Σ_{a=0}^j (d₂ₐ p₂₍ⱼ₋ₐ₎₊₁ + d₂ₐ₊₁ pⱼ₋ₐ²),    j=0,…,16.

Primul termen la a=0 este p₂ⱼ₊₁, iar toate celelalte depind de momente impare anterioare și de p₀. De exemplu S₁₆²=p₁+d₁p₀. Schimbarea este triunghiulară, dependentă de D, deci nu se poate înlocui pur și simplu intrarea din chart cu cele 17 momente. Nu adun sau scad 3.864 T în factura lui mask.

### 4.2 Ce devine masca după transfer

Bitul 11 este constant pe o grupă u de la nivelul 6. Notez acest bit prin bᵤ. Direct din produsul dual obțin o relație de comutare

    (D,N+M)  →  pentru fiecare u,  (Dᵤ, Nᵤ+bᵤDᵤ′).

Toate umplerile apar la bᵤ=0. În pachetul compact, la o rădăcină u a lui Gⱼ, schimbarea cerută pentru Tⱼ(u) este bᵤ ((mᵤ−j+1) mod 2) Pⱼ₋₁(u), unde P₀=1. Paritatea se exprimă și fără lista mᵤ, ca Σ_{ℓ≥j}(1+Gℓ(u)^(q−1)). Fiecare termen testează mᵤ≥ℓ în B. Aceasta este o identitate, fără preț atribuit evaluării sale în inelul cât.

### 4.3 Circuit nou pentru masca de pe portul local h=6

**VERIFIED, porți.** După ce grupa este disponibilă în reprezentarea lui [tower.cpp](../chair/tower.cpp), pot efectua exact schimbarea numărătorului descrisă mai sus cu **844 T pe sens, Q=876, fără HMR**. Este un port diferit de intrarea (N,D). Nu scad diferența de cost dintr-un program care încă are de construit frontiera.

În slotul i, scriu xᵢ pentru cuvântul de locator, aᵢ pentru cei șase biți inferiori ai săi, bᵢ pentru bitul 11 și jᵢ pentru indicele local al coeficientului. Vreau hᵢ=bᵢ[jᵢ par]. Pun h₀=b₀. Dacă eᵢ compară numai biții 6…10 din xᵢ și xᵢ₊₁, atunci

    hᵢ₊₁ = bᵢ₊₁ XOR hᵢ eᵢ.

Într-adevăr hᵢ=1 implică bᵢ=1 și, prin ordinea prefixelor, bᵢ₊₁=1. În acest caz eᵢ testează întreaga egalitate. Dacă hᵢ=0 și bᵢ₊₁=1, următorul slot fie începe grupa, fie urmează unui indice impar. În ambele situații hᵢ₊₁=1. Adun în cei șase biți inferiori ai numărătorului de la i

    hᵢ · 1  XOR  (bᵢ₊₁ XOR hᵢ₊₁) · (aᵢ₊₁ XOR 1).

La ultimul slot adun doar h₃₄ · 1. Termenul cu 1 tratează implicit coeficientul monic la sfârșitul grupei. În interior rămâne aᵢ₊₁ pentru indicele par activ. Restul biților lui N rămân intacți, deoarece coeficienții locali ai lui D sunt în subcorpul GF(64).

[check.py, gates](check.py) folosește firele 0…839 pentru date și 840…873 pentru h₁…h₃₄. Pentru i=0…31, un X cu șase controale costă 9 CCX cu patru fire curate încă disponibile până la 875. Pentru ultimele două frontiere folosesc patru fire împrumutate din N, cu 16 CCX. Execut o scară de patru produse, schimb ținta și anulez scara. Repet omitând primul produs. Cele două contribuții diferă exact prin produsul celor șase controale, iar ambele scări restituie separat toate firele împrumutate. Aceasta rămâne adevărat și când N a fost deja actualizat. După actualizări refac în ordine inversă toți indicatorii h. Rezultă

    2(32×9 + 2×16) + 34×6 = 844 CCX.

Am simulat în ambele sensuri cele 748 X, 851 CX și 844 CCX pe 102.400+14.593 frontiere și încă 144 de payloaduri cu tăieturi dirijate. Am comparat cu derivarea directă după indicii locali, inclusiv restaurarea celor 36 de fire. Pe 24 de rânduri am recombinat și înainte și după mască până la (N,D) și am verificat explicit N+LR′. Pe aceleași 24 de rânduri am verificat relația triunghiulară din §4.1. Vectorul S diferă de vectorul momentelor impare în toate cele 24 de exemple.

## 5. Celelalte componente și domeniile lor

**Rezultate verificate în registrele autorilor.** Am controlat amprentele și egalitățile de compunere, fără să relansez aceste simulări de porți.

- [astra_split](../astra_split/REPORT.md), [astra_route](../astra_route/REPORT.md), [network.py](../chair/network.py) și [root_join.py](../chair/root_join.py) furnizează rădăcina completă. Din 2.807.857 T scot rutarea veche de 7.684 T și introduc rețeaua directă cu antet de 4.537 T. Rezultă **2.804.710 T pe sens**, Q=876 pe 102.626 intrări. Ambele sensuri și citirea opțională au rubrici separate în [root_join.json](../receipts/root_join.json). La h=1, împărțirea nativă la X+1 de 857 T și citirea de 873 T sunt opționale. Parcurgerea veche nu se adună cu prețul unei transformări directe care pornește din (N,D).
- [tower.json](../receipts/tower.json) și [restore.json](../receipts/restore.json) confirmă capetele. SHA-256 al pachetului h=1 coincide pe cele 102.626 de intrări ale rădăcinii. Cele două tablouri h=6 și h=9 au amprente identice la construcție și reconstrucție pe 116.993 de rânduri. Pentru h=9 am verificat și legătura cu [roll.json](../receipts/roll.json), apoi ambele amprente ale fluxurilor de porți cu [end_tower.json](../receipts/end_tower.json). Reconstrucția dintre capete este clasică.
- [labels8.py](../chair/labels8.py), [tail8.py](../chair/tail8.py), [roll.py](../chair/roll.py) și [end_to_end.py](../chair/end_to_end.py) primesc exact forma locală de nivel 9. Circuitul cu bază aliniată cere 22.222 T la coborâre, 1.722 T pentru ambele împachetări, 19.215 T pentru fază și 22.222 T la întoarcere. Totalul este **65.381 T, Q=876**, pe 102.400+40 cazuri. Amprenta h=9 leagă datele extinse, iar testul prin fază are acest lot mai mic.
- [gemini_phase](../gemini_phase/REPORT.md) a verificat identitățile pe ferestre de 2, 4, 8 și 16 puncte. Circuitul său de **25.131 T** începe la **nivelul 11, pe 750 de biți Elias–Fano**, cu câte 2.958 T în jurul fazei de 19.215 T. [Probele](../gemini_phase/receipt.json) includ 102.400+40+114 cazuri. Lipsesc trecerea din h=9 la acea frontieră și conversia de format. Costurile celor două faze nu se însumează. Limitele de acces pentru tabele de numărători netranslatați și pentru scheme bilineare cu structură independentă de măști nu sunt limite pentru orice circuit. Pe fereastra aliniată de opt elemente identitatea se specializează la (Y⁸+Y)Nᵤ/Dᵤ. După anularea umplerilor, acesta este un polinom de grad sub 8 și dă la fiecare sufix gₓ sau zero pentru absență, deoarece derivata lui Y⁸+Y este 1.
- [gemini_group](../gemini_group/REPORT.md) și [registrul său](../gemini_group/receipt.json) verifică produsul dual ciclic pe 35 de sloturi, 3.048 de tranziții pe 254 de cazuri și un multiplicator controlat cu constantă de 12 T și 12 ancile. Cei 2.836 T reprezintă răsucirea frecvențelor, cu spațiu de lucru. Modelele diadice pe toate cele 12 niveluri cer 326.088 sau 338.940 T dus–întors numai pentru aritmetică. Ele nu acoperă saltul prin două extensii de corp. Neinjectivitatea produsului fără promisiune este reală. Dacă L=R=X+a, perechea U,V intră doar prin U+V și există 4.096 de preimagini. Intervertirea unor copii arbitrar etichetați produce de asemenea coliziuni. Martorii nu impun prin ei înșiși un tampon de 420 sau 840 de biți. Pe domeniul de aici bitul prescrie copilul fiecărei rădăcini, toate zerourile apar în stânga și gcd(L,R)=1. Prin urmare D fixează L,R, iar N fixează U,V prin reducere modulo L și R. Inversa este unică. Obstacolul de grad boolean doi la r=2 privește doar acea regulă de plată HMR.
- [defer.py](../chair/defer.py) realizează conversia întârziată a lui N prin Newton după ce **toate pozițiile ordonate** sunt disponibile. [deferred.json](../receipts/deferred.json) dă 89.607 T la dus și 86.583 T la întoarcere, total **176.190 T**, Q=876. Cele 595 de normalizări de 117 T dau 69.615 T pe sens. Pozițiile și faza sunt excluse. Circuitul de la h=9 primește deja numărători locali, deci conversia amânată nu se mai aplică pe acest drum.


## 6. Martori, buget și prima operație deschisă

**Două teste falsificabile la grad 35.** [witnesses](transfer_check.py) calculează în ambele cazuri coloanele direct din D,N. Nu presupune că h este mic doar fiindcă prefixele sunt de obicei rare.

1. Aleg 19 zerouri și 16 rădăcini reale γ+v cu γ=12 și toate g=1. Într-un caz coordonatele lui v sunt 0…15, în al doilea 16…31. Sunt două clase ale aceluiași subspațiu aditiv de dimensiune patru. Polinoamele lor diferă prin termenul constant. Coloanele lui J₀ până la ordinul 15 și cele ale lui J₁ până la 15 coincid. La ordinul 16 al lui J₀ diferența măsurată în baza 0x1053 este 1799 Z¹⁹. Frontierele sunt distincte.
2. Aleg 18 zerouri și 17 rădăcini reale distincte xᵢ=γ+vᵢ cu vᵢ de coordonate 0…16. Mențin D identic și schimb reziduurile prin Δgᵢ=1/∏_{k≠i}(xᵢ+xₖ). Aleg gᵢ inițial 1 dacă Δgᵢ≠1, respectiv 2 altfel, deci niciun reziduu nu devine zero. Interpolarea constantei 1 dă ΔN=X¹⁸. Pe fibra comună, la primele 16 ordine ale lui J₁ diferența este zero, iar la ordinul 16 este Z¹⁸. Astfel numai coloanele J₀ și J₁ până la t¹⁵ nu pot deosebi cele două seturi de reziduuri, chiar cu toți coeficienții lui J₀ cunoscuți. Este o limită pentru acest rezumat, fără a exclude o metodă care mai citește N sau altă informație.

**Observație asupra lotului.** Am citit doar prefixele din datele h=6 existente pe 102.400 de cazuri ponderate. A doua multiplicitate a avut valorile 1,2,3,4,5,6 de respectiv 50, 53.162, 44.796, 4.191, 196 și 5 ori. Aceste frecvențe nu justifică un circuit cu oprire dependentă de stare. Testele dirijate au atins h=17.

**PROJECTED, un singur model aritmetic.** La un pas de pliere, pentru coloanele de ordin cel mult h ale numitorului și h−1 ale numărătorului, produsul A₀C₀ poate fi evaluat în 2h+1 puncte în t. Fiecare dintre A₀C₁ și A₁C₀ cere 2h puncte. În cealaltă variabilă, gradele produselor sunt sub r, deci r evaluări ajung. Cu interpolări liniare și produse izolate de 42 CCX, apar 6×35×(6h+1) produse pentru prima extensie de grad total 35.

| Ordin fix presupus | Produse izolate | Echivalent T la dus, doar plierile |
|---:|---:|---:|
| 0, doar F | 210 | 8.820 |
| 1 | 1.470 | 61.740 |
| 2 | 2.730 | 114.660 |
| 3 | 3.990 | 167.580 |
| 17 | 21.630 | 908.460 |

Aceste valori privesc o evaluare a coloanelor la ordin dat. Dacă se execută întâi un apel separat pentru F și apoi unul complet, primul trebuie taxat și el. Lipsesc alegerea ordinului, gruparea, gcd, normalizările, împărțirile, lucrul în GF(8), rutarea, restaurarea, inversele și H. Tabelul nu este o limită inferioară și nici un circuit. La Q=876 și zero erori, după coada de 65.381 T, rămân sub 251.855,432 T pentru **întregul** drum dinaintea ei, incluzând H și ambele sensuri. Numai plierile la h=17 în acest model depășesc plafonul.

**Prima operație deschisă.** Din cei 840 de biți inițiali, trebuie obținut F fără a mai păstra un D complet și fără pierderea informației care determină resturile Pⱼ,Tⱼ. O copie separată a lui F peste GF(64) cere 210 biți și duce deja la 1.050 înainte de controale. Pachetul din §3 dovedește posibilitatea stocării capătului, dar bucla clasică lucrează cu mai multe coloane și citește părintele pentru fibra dominantă. Lipsesc o secvență reversibilă de suprascriere în cei 36 de biți liberi, tratarea coerentă a gradelor intermediare și anularea produselor temporare. Nu am estimat Q sau T la returul întregului transfer. Pe portul R5 la h=1 ar rămâne numai 25 de fire curate.

## 7. Reproducere și delimitarea probelor

- [transfer_check.py](transfer_check.py) a selectat fiecare al 1.600-lea rând ponderat începând de la zero, cele 40+114 probe dirijate, cele 72 de capete ale coordonatorului și 17 cazuri proprii. Pe 307 intrări s-au verificat 5.136 de grupe h=6, 5.923 de grupe h=9 și toate cele 47.384 de valori ale polinomului local pe opt sufixe. Au existat 243 intrări cu umplere, 50 cu copilul drept vid și 4 cu cel stâng vid. Toate gradele drepte 0…35 apar. Verificarea de fază proprie este o verificare de valori locale. Rularea porților pentru măștile fazei aparține coordonatorului.
- [transfer_receipt.json](transfer_receipt.json) este proba acestei rulări, realizată cu driverul original sub numele check.py, păstrat acum octet cu octet ca transfer_check.py. Guard a raportat 59,886 s și 83.763.200 octeți RSS. Amprenta pachetelor compacte pentru cele 290 de intrări comune este 0e4e72182ee4805fd1d0a8247f65371489e3524d51ca3bebafba662c93507f89.
- [check.py](check.py) verifică amprentele testului salvat și ale dependențelor lui, inclusiv corespondența fișierului redenumit. În lipsa unei probe valide recalculează transferul. Apoi validează registrele noi mask și chart și rulează circuitul h=6, pe ambele sensuri. Guard a raportat pentru acest ultim test 7,854 s și 56.348.672 octeți RSS. [receipt.json](receipt.json) include rezultatele și limitele separate ale ambelor teste. Nu am lansat programe compilate sau teste oficiale.
- Pentru testul la nivel de porți este necesar tabloul local de nivel 6 cu SHA-256 0437e5fdd1f9c1eccca3b4b6a056ba16f4fa252c4bb49a2e1c908210edcd01e8. Comanda este cea din [mandat](../BRIEF.md), din directorul synthesis.

    $env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_06\synthesis'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py

Sinteza se bazează pe codul local indicat, pe [arborele R5](../../pair_council_05/chair/TREE.md) și pe demonstrațiile de aici. Nu import afirmații bibliografice din rezumatele altor membri. Statutul CERTIFIED rămâne exclusiv cel al arhivei istorice #76.
