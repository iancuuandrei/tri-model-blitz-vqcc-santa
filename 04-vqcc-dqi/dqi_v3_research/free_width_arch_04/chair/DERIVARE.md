<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două coloane noi după trei avansuri unitare

[Raport](../RESULTS.md) · [Contract](../BRIEF.md) · [Deducția de bază](../../free_width_arch_03/chair/RECIPROCAL.md)

## Domeniu și convenții

Folosim aritmetică în corpul cu 4.096 de elemente. Numerotăm coeficienții de la zero, iar x[i:j] se oprește înainte de j. Scriem J(x)=x mod z². Înmulțirea a două perechi este în inelul trunchiat, cu termen constant nenul când inversăm o pereche. Un produs M este o înmulțire între elemente variabile din corp. Ridicarea la pătrat și înmulțirea cu o constantă fixă sunt liniare peste corpul binar. Echivalarea 1 M cu 42 T în afara simulatorului este PROJECTED.

La gradele m=18 și m=28 intrarea are două polinoame d și q plus reziduul E. Împreună ocupă 71 de cuvinte. Condiția c indică trei avansuri unitare consecutive la gradul respectiv. În circuitele locale primim c, iar c=0 cere identitate pe date ocupate. Un salt peste un grad sau sfârșitul reziduului nu este o eroare de formulă. Tratarea lui prin operațiile complete ale decodorului rămâne separată.

Fie a, b, c₃ noii numitori și P, S, Y reziduurile succesive. Scriem g=f₂, h=f₃. Deosebim c₃ de bitul de activare. Mapa locală respectă

    b = g a + z² d                  c₃ = h b + z² a
    z² d P = a E + 1               z² a S = b P + 1
    z² b Y = c₃ S + 1.

Înlocuim b în a doua relație a reziduurilor. Apare z²dP+1=aE. După simplificarea lui a care este inversabil la origine, rezultă z²S=gP+E. Același argument la încă un pas dă z²Y=hS+P. Aceste identități nu implică nicio alegere de rădăcină.

## Deplasarea cu două poziții

[Implementare](stream.py) · [Rezultate](../receipts/stream.json)

Pe lângă primele șase cuvinte H ale lui E, definim T=E[6:8], G=E[4:6], V=P[2:4], W=P[4:6] și R=S[2:4]. Când scriem Y mai jos ne interesează J(Y). Pentru un polinom liniar f și o pereche X definim

    shift(f,X,r) = ( f₀ X₀ + f₁ r, f₀ X₁ + f₁ X₀ ).

Avem nevoie de două poziții consecutive ale produsului dintre un polinom de grad unu și (r,X₀,X₁). O interpolare transpusă în trei puncte le dă cu trei produse variabile. Pentru inversă scoatem termenul f₁ r și rezolvăm sistemul triunghiular în ordinea X₀, X₁, cu patru produse și o inversă scalară. Prin extragerea coeficienților de mai sus,

    Z = (a E)[6:8] + (d P[:4])[4:6]
    W = Z / J(d)
    R = shift(g,W,P₃) + G
    Y = shift(h,R,S₁) + V.

Împărțirea prin J(d) costă un singur produs când d₀=1 la m=18. La m=28 costă trei produse și o inversă. Nu taxăm la acest nivel obținerea lui g sau h, nici păstrarea operanzilor între momente diferite. Aceste concesii contează pentru verdict.

| Calcul pe cuvinte · VERIFIED numai număr de operații în program | m=18 dus | m=18 întors | m=28 dus | m=28 întors |
|---|---:|---:|---:|---:|
| Contribuția din aE, fără termenul triunghiular separat la întors | 9 | 7 | 9 | 7 |
| Contribuția din dP | 5 | 5 | 5 | 5 |
| Împărțire sau înmulțire cu J(d) | 1 | 1 | 3 | 3 |
| Cele două deplasări | 6 | 8 | 6 | 8 |
| Recuperarea finală prin J(a) | 0 | 3 | 0 | 3 |
| Total M | 21 | 24 | 23 | 26 |
| Inverse scalare suplimentare | 0 | 3 | 1 | 3 |

Metoda anterioară calcula totul la ieșirea copilului stâng. Folosea 90 M pe sens și câte șapte inverse. Formula cu acces pe parcurs economisește aritmetic 46 M la dus și 40 M la întors. Ea schimbă interfața. G se poate pierde înainte de formarea lui g, iar V înainte de formarea lui h. Câștigul de 86 M nu poate fi dedus din costul certificat.

## Circuit de control cu aceleași registre

[Cod](chain.py) · [Măsurători](../receipts/chain.json) · [Intrări](live.py)

Am aplicat aceleași trei avansuri pe prefixe de șase și de opt poziții. Primul circuit lasă perechea T intactă. Al doilea produce Y. Ambele actualizează toate pozițiile polinoamelor și trec mai departe sufixul nefolosit. La m=18 profităm de primul coeficient 1 al lui d pentru a păstra temporar un cuvânt. La m=28 această ipoteză nu este disponibilă. În ambele cazuri există 852 de qubiți de date, un control și cel mult 36 de qubiți auxiliari curați.

| VERIFIED la câte 103.078 de intrări | T prefix 6 pe sens | T prefix 8 pe sens | Diferență pe sens | Perechi semn HMR și intrare pentru prefix 8 |
|---|---:|---:|---:|---:|
| m=18 | 5.166 | 7.362 | 2.196 | 269.652.048 |
| m=28 | 7.017 | 9.297 | 2.280 | 321.603.360 |

Am comparat valorile de pe toate cele 71 de cuvinte cu recurența independentă și ieșirea relevantă cu reperul rundei trecute. La întoarcere am verificat restaurarea, inclusiv bitul de activare, toate semnele HMR, păstrarea unei faze martor și eliberarea spațiului auxiliar. Sunt 591.255.408 verificări de semn în circuitele cu prefix extins, respectiv 954.914.592 cu cele de control incluse. Testarea HMR folosește bit cu bit dependența de fiecare semn de măsurare. Cifrele nu reprezintă execuții oficiale.

În arbore se scad exact prețurile celor două noduri țintă, o dată pe sens, iar restul de 85.962 T include deja operațiile pe prefixul de șase. Costul suplimentar măsurat este 2×(2.196+2.280)=8.952 T. O reordonare a aceluiași arbore are alt preț și se evaluează separat. Proiecția acestei implementări în arborele ales este 303,816701 B, inclusiv ipotezele favorabile pentru celelalte nouă noduri lungi.

## Ce verifică datele

[Fișiere de referință](fixtures.py) · [Ferestre intermediare](stream_data.py) · [Prețuri](pricing.py)

Testele folosesc aceeași colecție de 102.400 de intrări ponderate, 14 istorice și 664 dirijate la fiecare dintre cele două locuri. Nu dublăm numărul intrărilor independente. Fiecare formulă este comparată cu traiectoriile generate de pași compleți. În testul cu prefix de șase poziții, datele ignorate ale ramurilor inactive rămân ocupate. Comparația nu implică faptul că un circuit a ales corect c.

La ieșire avem acces direct numai la c₃, b și T împreună cu activarea. [Varianta separată](middle4.py) folosește 81 de produse pe sens. O [implementare independentă](../astra_front/REPORT.md) oferă un circuit de 19.836 T dus și întors. Limita inferioară biliniară din acel raport se aplică descompunerii specificate și variabilelor tratate ca independente. Formula mutată peste pași are alte intrări.


## Deplasarea corecțiilor înainte de suprascriere

[Două poziții](retime.py) · [O singură poziție](split.py) · [Inserție fizică](hot.py)

Scriem A=J(a), B=J(b), D=J(d), p=J(P), s=J(S). În inelul trunchiat, Bp=1, J(c₃)s=1. Prin urmare 1/g=A p și 1/h=B s. Termenul G din R poate intra în Z sub forma (A G)(D p). După împărțire prin D și înmulțire prin g rămâne exact G. În mod analog, adăugăm (B V)s în R înainte de înmulțirea prin h. Acesta este un calcul pe cuvinte cu acces la rezultate intermediare. Numărul de produse crește la 56 și 62. Chiar cu inverse gratuite rezultă 4.956 T, peste buget.

Pe câte 2.048 de exemple active, la al doilea punct din ambele intervenții și la primul din intervenția m=28, starea, perechea veche și multiplicatorul de două cuvinte au rang afin binar 900. Dacă cerem încă un scalar invers, rangul ajunge la 912. Pentru m=18 la primul punct rangurile sunt 888 și 900. Nu putem păstra toate aceste valori citibile afin în 889 Q. Acest argument lasă deschise citirea succesivă și codificarea neliniară.

Poziția z este specială fiindcă z²=0 în inel. Introducem doar termenul superior din fiecare corecție înainte de înmulțire. Adunăm în T₁ produsul G₁ (d₀ P₀). La ieșirea din primul pas am obținut W cu termenul suplimentar z G₁/g₀. În al doilea pas adunăm în poziția superioară a acestei perechi produsul V₁ (a₀ S₀). După scalare rămâne termenul z V₁/h₀ necesar înainte de a treia deplasare. Pe traseul formulei scurte transportăm separat doar G₀, apoi V₀. Rămân de asigurat fazele lor. Rangul cu un singur cuvânt vechi și multiplicator este 876 sau 888. Includerea inversei ridică valorile la 888 sau 900.

**VERIFIED, fără acces fictiv pentru inserția superioară.** Fie L rândul nou și U reziduul de după cele două cuvinte consumate. La fiecare punct, primul coeficient al numărătorului este

    N₀ = L₀ U₀ + (L₁ / L₀)² + L₂ / L₀.

Bitul c maschează L₀ și inversa sa. Folosim un singur cuvânt auxiliar pentru N₀. La c=0 fiecare termen e zero. Cu N₀ disponibil, adunăm produsul N₀ U_ultim la poziția superioară a perechii încă neatinse. Măsurăm cuvântul temporar și plătim semnele HMR prin cele trei produse. Fiecare inserție cere 168 T în plus în numărătorul testat. În total sunt 1.344 T în locul tarifului de 336 T pentru cele opt produse optimiste. Cele patru nuclee locale cu control furnizat ating 889 Q și trec 138.536.832 verificări de semn. Acesta este prețul unei implementări explicite, fără plata transportului inferior și fără un circuit comun cu toate pivoturile.

## Reutilizarea inverselor

[Propunerea Astra](../astra_pivot/REPORT.md) · [Repetare cu toate cuvintele](share.py) · [Mască la trei biți](mask3.py) · [Integrare](compact.py)

Fie c activarea, N norma în extensia pătratică și bara conjugarea. Pentru x din câmpul cu 4.096 elemente, pachetul păstrat este v=c/x cu 1/0 extins la 0 doar pentru operațiile mascate. Relația N(v)=c/N(x) permite închiderea auxiliarului după formarea lui v. Dintr-un rând în altul, aceeași inversă servește mai întâi drept inversa numărătorului și apoi drept inversa divizorului. Pe ramura oprită cele două operații triunghiulare se anulează una pe alta. Pachetul ocupă 12 fire și lasă 24 curate.

Am verificat propunerea pe cuvintele complete ale ambelor polinoame, la aceleași porturi și cu aceleași amprente ale ieșirilor ca în chain.py. Față de costul cumulat de 24.366 T al segmentelor scurte, s-au măsurat 30.360 T. Diferența de 5.994 T include pregătirile, eliberările și toate semnele. Sunt 351.289.824 de verificări HMR la maximum 889 Q. Recalcularea independentă a tarifului comun pentru vechiul arbore este în [audit](../astra_ledger/REPORT.md).

**Calcul nou.** Pentru x, formăm n=N(x), b=N(n), r=1/b. Păstrăm numai t=c r, obținut cu trei CCX. În extensia pe șase biți obținem w=conjugat(n) t. Eliberăm restul auxiliarilor și formăm v=conjugat(x) w. Avem w=N(v), deci îl putem șterge. Pregătirea costă 15+6+3+3+12+30=69 T. Eliberarea măsoară întâi v și reface numai cele 39 T care preced ultimul produs cu conjugatul. Pentru un alt control c′ pe același scalar,

    v′ = v + (c + c′) / x.

Aplicăm conjugatul direct asupra lui v cu masca c+c′ și eliberăm w din factorii lui. Ambele controale sunt furnizate și revin intacte. Verificarea exhaustivă pentru fiecare x și cele patru combinații ale celor doi biți, plus cele două loturi de 103.078 de cazuri, dă 69 T pe sens și vârf de 887 Q pentru schimbare. Sunt 21.363.840 verificări HMR împreună cu proba de pregătire și eliberare. Formarea coerentă a celor doi biți nu este inclusă. Într-un șir de 17 pași, masca mai mică economisește 192 T în total. În modelul cu opt transferuri, 16 schimbări distincte la acest tarif ar adăuga 2.208 T, adică 300,056438 B PROJECTED chiar înainte de generarea controalelor.

## Schimbarea arborelui

[Tarife și căutare](pricepath.py) · [Testul vechii rădăcini](rootcore.py) · [Argument de rang pentru o familie restrânsă](../astra_root/REPORT.md)

Prețul de 90.822 T pentru vechiul arbore cu pachet continuu acoperea rădăcina (18,28,35) cu doar 3.185 T pe sens. Am implementat separat acțiunea omogenă de 14 cuvinte T ↦ a T / d, cu ambii operanzi și inversa mascată furnizate la intrare. Pentru d₀=1, prețul acestei perechi de triunghiuri este 12+42n+96R(n), cu R(1)=0 și R(n)=n−1+minⱼ(R(j)+R(n−j)). La n=14 obținem 4.536 T pe sens în 889 Q, cu 138.536.832 de semne pe intrări, fără erori. Nu am inclus termenul aditiv, iar vechiul d este dat pe porturi din bugetul nominal. Doar această substituție ridică proiecția la 302,508047 B. Rezultatul privește circuitul ales.

Pentru fiecare interval (i,b] alegem un prag k. Dacă k=i+1, tarifăm rândul împreună cu sufixul de 2(b−k) cuvinte. Cerem pentru această variantă 2(b−k)≤i, astfel încât rândul să aibă suficienți coeficienți. Altfel cerem k−i≥4 și însumăm subarborii plus prețul nodului. Este o enumerare prin programare dinamică a 72.725 de forme admise. Am rulat trei scenarii, cu tarifele vechi ajustate, cu înlocuirea la rădăcină dacă acțiunea omogenă e mai scumpă și cu această ajustare la toate nodurile lungi. Toate aleg aceleași opt legături care pornesc la gradul 18. Tarifele de 21.200 T în total includ deja o aproximație de acces de un T pe bit de rang peste spațiul disponibil. Aceasta nu este o implementare.

**VERIFIED la nivel de cuvinte.** [Programul](shape.py) reconstruiește exact prefixele prin recurența inversă pentru noua ordine. Toate cele 103.078 de intrări produc aceeași pereche finală și se restaurează. Pe lotul ponderat s-au întâlnit 1.335.199 salturi de un grad și 302 de două grade. 129.127 de transferuri au avut o porțiune de reziduu rămasă în stânga. La ultima legătură, dinspre 33 spre 35, pe 74.294 de intrări ponderate gradul din stânga a fost sub 33. Aceste situații nu sunt acoperite de simpla activare comună a circuitelor de mai jos.

**VERIFIED la nivel de porți în segmente separate.** [Nouă segmente](nine.py) · [Cu inversa de 69 T](../receipts/compact.json)

| Segment | T dus în rânduri | T întors în rânduri | Perechi semn HMR și intrare |
|---|---:|---:|---:|
| 18 → 22 | 7.917 | 7.911 | 170.078.700 |
| 22 → 23 | 1.320 | 1.320 | 26.594.124 |
| 23 → 24 | 1.362 | 1.362 | 26.594.124 |
| 24 → 25 | 1.404 | 1.404 | 26.594.124 |
| 25 → 27 | 3.402 | 3.414 | 62.465.268 |
| 27 → 29 | 3.570 | 3.582 | 62.465.268 |
| 29 → 31 | 3.738 | 3.750 | 62.465.268 |
| 31 → 33 | 3.906 | 3.918 | 62.465.268 |
| 33 → 35 | 4.053 | 4.095 | 65.557.608 |
| Total | 30.672 | 30.756 | 565.279.752 |

Toate probele locale ating cel mult 889 Q. În testele separate, intrările după fiecare legătură se generează matematic și inversa de intrare se formează și se eliberează local. Cele opt perechi suplimentare de 69+39 T sunt incluse în simulări. Tabelul arată costul rândurilor și exclude 864 T pentru acele capete, așa cum ar fi posibil dacă fiecare legătură ar păstra inversa. Numai 2.805 intrări ponderate, zero istorice și 13 dirijate activează toate cele 17 rânduri. Pentru restul probelor, testul comun verifică identitatea pe ramura oprită. Nicio sumă a verificărilor locale nu înlocuiește verificarea circuitului concatenat.

## Limita pentru opt produse de polinoame independente

[Mărturii de rang binar](offsets.py) · [Limita înmulțirilor bilineare](limits.py) · [Date](../receipts/limits.json)

Fie k gradul după subarborele stâng, h=2(k−18) și n lățimea ferestrei noi. Notăm cu Aₖ numitorul curent și cu E reziduul de la gradul 18. În cazul ordinar, toate cele opt legături cer produsul de mijloc

    Yₖ[r] = Σⱼ Aₖ[h+r−j] E[j],  0 ≤ r < n.

Dacă luăm numai j<h, obținem corecția. Dacă luăm j<h+n, obținem întregul numărător. În această analiză admitem forme liniare comune asupra lui E și combinarea operațiilor între toate ferestrele, dar tratăm coeficienții din numitorii Aₖ drept variabile independente. Vedem ieșirile ca matrice de aplicații liniare pe E. Fiecare coeficient Aₖ[l] utilizat are cel puțin o poziție proprie (k,r,j) pentru care l=h+r−j. Doi coeficienți diferiți nu ocupă niciodată aceeași poziție. Imaginea liniară are deci dimensiunea egală cu numărul coeficienților utilizați. Un produs biliniar între forme în A și E aduce cel mult o dimensiune.

| k | h | n | Rang minim corecție | Rang minim numărător | Q minim citire afină simultană a vechiului d util și a deplasării, cu starea și inversa |
|---:|---:|---:|---:|---:|---:|
| 22 | 8 | 2 | 9 | 10 | 900 |
| 23 | 10 | 2 | 11 | 12 | 900 |
| 24 | 12 | 2 | 13 | 14 | 900 |
| 25 | 14 | 4 | 17 | 18 | 948 |
| 27 | 18 | 4 | 21 | 22 | 948 |
| 29 | 22 | 4 | 25 | 26 | 948 |
| 31 | 26 | 4 | 29 | 30 | 948 |
| 33 | 30 | 4 | 33 | 34 | 948 |
| Total | | 26 | 158 | 166 | |

Ultima coloană provine din eșantioane reale, spre deosebire de ipoteza formală de independență folosită pentru cele două coloane anterioare. O singură poziție a corecției, cu starea și inversa, are rang 876. Două poziții au rang 888. La n=4, cele patru poziții fără vechiul d au deja rang 912. Acestea sunt obstacole pentru acces simultan afin, nu pentru o producție neliniară succesivă.

La tariful de 42 T/M pe sens, modelul cu numărători independenți are nevoie de cel puțin 13.944 T dus–întors în acest arbore. Bugetul pentru 290 B este sub 12.726,459 T. Reoptimizarea aceluiași model cu împărțirea, accesul, controlul și curățarea echivalate la zero dă 291,089800 B PROJECTED pe cele 72.725 de forme. Limita presupune prețurile de rând folosite în căutare. Nu este o limită pentru codul DQI.

Următoarea întrebare concretă este dacă putem emite corecția câte una sau două poziții, folosind relația Aₖ₊₁=fₖ₊₁ Aₖ+z² Aₖ₋₁ în momentul în care fₖ₊₁ există. Bugetul trebuie să includă prețul legării celor două rânduri, ștergerea, ramurile de terminare și controlul. Dacă păstrăm cele două triunghiuri testate și tarifăm toate ferestrele prin aceeași formulă, rămân cel mult 59 de produse pe sens pentru toate corecțiile la pragul 290 B.
