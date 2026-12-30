# InvSqrt pe 36 de qubiți cu un singur bit de transport

## Verdict

Cel mai bun circuit complet verificat rămâne [fusion36](../chair/fusion36/output/invsqrt.kmb). Are un scor așteptat de **59.791,84**. Pentru a trece sub 58.000 trebuie să economisim peste **49,7733 produse echivalente** la 36 de qubiți. Am verificat hashul și cele trei rezultate oficiale locale existente. Media lor este 59.791,8385.

Am schimbat rotunjirea corecției pentru a face posibilă scrierea directă a celor 12 biți inferiori ai numărătorului. Rămâne un singur bit de transport către cei 8 biți superiori. Incrementarea controlată și returul ei costă împreună **14,5** produse la 36 de qubiți. Formarea celor 12 biți și obținerea transportului trebuie să coste împreună **sub 73,278256812** produse, în ambele sensuri. Acesta e un buget. Nu există încă un circuit complet pentru această reprezentare.

[Rezultatele calculate](results.json) separă măsurătorile, limitele și ipotezele. Am păstrat circuitul de referință intact. Nu am făcut o trimitere către concurs.

## Ce schimbăm în matematică

Pentru intrările obișnuite normalizăm cu n = 4^k x și alegem q = floor(sqrt(n)/8), d = 2q + 1 și centrul 4d. Pentru x din {1, 2, 3} păstrăm recodificarea specială și compensarea unghiului. Cele două împărțiri liniare produc o coordonată semnată P pe 19 biți. În P includem codul pentru scările mari. Aproximația continuă care motivează această alegere este

~~~text
g = n − 16 d²
p ≈ −2²¹ g / d²
U* = 2²⁷ ((1 − p/2²⁵)^(−1/2) − 1)
   = 2p + 3p²/2²⁶ + 5p³/2⁵² + ...
~~~

Am ales unitatea 3 pentru termenul neliniar. Scriem U = 2P + 3W(floor(P/64)). W are 8.192 de valori întregi. În loc să rotunjim fiecare celulă independent, impunem simultan toleranța, saltul maxim de o unitate între vecini și o condiție de paritate la capetele blocurilor. [Prima selecție](trits.py) și [selecția pe blocuri](seams.py) folosesc intervalele admise pentru un set fix de unghiuri. După selecție refacem optimizarea celor 33 de unghiuri și verificăm erorile cu întregi pe toate intrările.

Fie P = 2048H + L, unde 0 ≤ L < 2048. Noua operație aritmetică este

~~~text
D = 2L + 3W(32H + floor(L/64))
Z = D mod 4096
c = floor(D / 4096)
U = 4096(H + c) + Z
~~~

Deoarece W este între 0 și 1019, c este un bit. Formula are valoare practică doar dacă putem distruge L când scriem Z și totuși să reconstruim L la retur.

### De ce este reversibilă

Fixăm H. Cele 32 de celule ale blocului emit câte 64 de numere în progresie de pas 2. Saltul lui W este cel mult 1, deci celulele vecine fie sunt separate, fie se suprapun pe parități opuse. După reducerea modulo 4096, o coliziune poate apărea doar între prima și ultima celulă. Diferența maximă între corecții este 3 × 31 = 93, mai mică decât lățimea 128 a unei celule.

Dacă Δ = W(ultima) − W(prima), avem coliziuni exact când Δ este pozitiv și par. [Programarea dinamică](seams.py) păstrează pentru fiecare bloc capetele și cel mai mic cost al modificărilor interne. Am schimbat 62 de valori față de prima tabelă și am eliminat toate cele 777 de coliziuni pe cuvintele fizice, dintre care 482 erau pe valori P accesibile. Sunt 524.288 de cuvinte posibile și 447.843 de valori distincte atinse.

Am verificat și că același comparator poate furniza c înainte și după incrementare. Pentru fiecare g din {H, H+c} luăm adresa formată din g modulo 256 și Z modulo 2. Există pentru fiecare din cele 512 adrese un prag T cu

~~~text
c = [floor(Z/2) < T(g mod 256, Z mod 2)].
~~~

[Verificarea](bridge12.py) construiește pragul minim care depășește toate cazurile cu c = 1 și îl verifică față de toate cazurile cu c = 0. Tabela este o specificație numerică. Costul ei în porți rămâne deschis.

## Ce am măsurat

| Element | Rezultat | Domeniu |
|---|---:|---|
| Referința completă | 59.791,84 | Trei rezultate locale PASS pentru același KMB |
| [Noua reprezentare](bridge12.json) | 0 erori de fază și de restaurare | 3.133.452 de intrări în simularea hibridă |
| Eroare maximă raportată la toleranță | 0,9997072551 | Pragul este 1 |
| Rezerva minimă de fază | 31.116.963 | Unități de 2⁻⁶⁴ ture, la x = 400.980 |
| [Incrementarea, inclusiv returul](bridge12.json) | 14,5 la Q36 sau 15 la Q35 | Toate cele 512 combinații ale octetului și transportului |
| [Împărțirea finală la Q35](replay35.json) | 483 cu bitul păstrat sau 586,5 cu eliberare | 3.133.452 de intrări pentru fiecare variantă |

Am emis operațiile pentru normalizare, cele două împărțiri liniare, codul de scară, incrementare, ultima împărțire, aplicarea fazelor și returul Q36. Simularea hibridă a folosit o istorie pseudoaleatorie de măsurători pe intrare. Conversia L ↔ Z și selectorul de transport sunt evaluate numeric. Verificarea tuturor intrărilor confirmă semantica pentru traseele simulate. Certificarea oficială a noului circuit încă lipsește.

### Bugetul complet pentru 36 de qubiți

| Componentă | Produse echivalente |
|---|---:|
| Normalizare, radical și centrare | 182,75 |
| Cele două împărțiri liniare, inclusiv resturi | 514,50 |
| Codificarea scării | 19,00 |
| Ultima împărțire | 415,25 |
| Recodificarea finală, rutarea și restaurarea | 151,50 |
| Incrementarea cu transport | 14,50 |
| Sinteza fazei și poarta T directă | 240,3328543 |
| **Buget strict rămas pentru Z și c** | **< 73,2782568** |

Scorul ar fi 36 × (1283 + 14,5 + 240,3328543 + costul lipsă). Nu tratăm operațiile evaluate numeric drept gratuite.

## Ce cost minim implică separarea operațiilor

Limitele de aici presupun circuite binare XOR/AND, operații separate la interfețele indicate, fără produse păstrate între blocuri și fără folosirea divizorului ori a scării drept informație auxiliară. Sunt valabile pentru coordonata aleasă. O recurență care folosește starea internă a împărțirii poate schimba aceste limite.

[Calculul rangului](rank12.py) folosește doar cele 447.843 de valori accesibile. Am ales două subcuburi pe 17 biți. Pentru fiecare coeficient din forma normală algebrică de grad cel puțin 14 am eliminat simbolic toate intrările lipsă. Rezultă nouă direcții independente pentru perechea (Z,c) și opt pentru Z. Primele 12 produse nu pot genera grad 14. Fiecare produs ulterior adaugă cel mult o direcție. Astfel, producerea comună a lui Z și c cere minimum 21 de produse. La retur, creșterea rangului necesară pentru refacerea lui P cere cel puțin 11 produse.

La intrarea în retur, c se reconstituie din H+c și Z. Un subcub complet de dimensiune 10 cu XOR impar certifică grad cel puțin 10 și minimum 9 produse. [Martorii](bridge12.json) includ baza și pozițiile libere. Pentru interfața care produce c odată cu Z, limita este **21 + 11 + 9 = 41**. Dacă producem Z singur și calculăm separat c în fiecare direcție, limita este **20 + 11 + 9 + 9 = 49**. Niciuna nu este o estimare de cost realizabil.

[Experimentul modular](kernel.py) testează calculul primilor m biți prin înmulțire cu inversul lui 3 modulo 2^m, cinci rânduri de sumare și conversia înapoi. Cu corecția reziduală și selectorii în blocuri independente, minimele sunt 51, 63, 77, 91, 105 și 119 pentru m între 2 și 7. De la 4 biți în sus, această descompunere depășește bugetul. Vechea scriere în 17 etape costa [cel puțin 252 de produse](witness.json) numai pentru transfer, dacă fiecare funcție era sintetizată individual.

## Ce se întâmplă la 35 de qubiți

Proiecția de [57.835,64](../rethink_width/budget_summary.json) presupunea o corecție cu un cost apropiat de cea veche și costuri încă neconfirmate pentru calculul centrului și ieșire. Reutilizarea directă a vechii curbe cu noile împărțiri și unghiurile vechi dă [2.742.167 de erori](center.json). Acest test respinge transplantul direct. Alte corecții rămân posibile.

Am implementat și trecerea de la 23 la 22 de biți. [Calculul restului](head35.json) consumă 153,75 de produse și păstrează un bit de cât. Dacă îl păstrăm prin restul împărțirii, totalul devine 483. Dacă îl măsurăm și îl refacem prin clasificatorul testat, totalul este 586,5. Ambele trec pe întregul domeniu cu noua corecție.

Presupunând 184,75 pentru normalizare și 151,5 pentru ieșire, varianta de 483 lasă sub 38,560003 pentru Z și c. Cu limita de 41, rezultă cel puțin 58.085,40 în acest scenariu. Ar trebui ca normalizarea și ieșirea să coste împreună sub 333,810003 chiar dacă atingem exact limita de 41. Costurile acestor două blocuri provin dintr-un prototip Q35 și respectiv din implementarea Q36. Nu avem o limită generală pentru Q35.

### Varianta care intră direct în restul centrat

Am verificat o reprezentare care elimină registrul U ca etapă separată. Alegem Q₀(v), unde v = q − 128, astfel încât B(v) = 32768 − Q₀(v)d să aibă modul minim dintre centrele valide. Există două alegeri pentru 65 de divizori înainte de restricția Q₀ ≤ 127 și pentru 64 după ea. B încape pe 9 biți semnați, între −212 și 230.

~~~text
R₁₂ = 4096(H + B(v) + c) + Z
r = R₁₂ mod 2²¹
semn = r₂₀ XOR ((B₇ XOR B₈) AND (r₂₀ XOR B₈))
~~~

[Semnul și cele 19 rânduri de împărțire](fuse.json) au fost simulate în porți pe întregul domeniu. Semnul costă un singur AND cu ștergere prin măsurare atunci când B₇ și B₈ sunt disponibile. Cuvintele de fază coincid bit cu bit cu varianta Q36. Păstrând aceleași ipoteze despre normalizare și ieșire, bugetul pentru toată conversia directă este sub 241,810003. [Generarea lui B și adunarea prin tabele](stream.json) costă 6.875,375 în cel mai ieftin dintre cele cinci programe testate, chiar înainte de a plăti Z și furnizarea transportului la retur. Am verificat acest program pe toate cele 65.536 de combinații ale lui H, v și c.

## Ce aș implementa în continuare

Aș păstra varianta de 36 de qubiți și aș folosi ultimii pași ai celei de-a doua împărțiri ca să producă împreună Z și c. Așa putem reutiliza produsele intermediare înainte de a șterge restul împărțirii. Criteriul de acceptare este ca întreaga conversie, inclusiv refacerea transportului la retur, să adauge sub 73,278256812 produse față de bugetul deja măsurat, cu aceeași marjă de fază. Pista de [reducere a rutării](../rethink_readout/REPORT.md) a economisit doar 1,5 produse în varianta verificată cu umplere cu zerouri.

## Reproducere

În directorul rethink_rate, cu Python, NumPy și SciPy, rulați comenzile de mai jos. Prima recalculează bugetele și verifică hashul referinței, datele arhivate și injectivitatea. Celelalte refac simulările principale. Rulați fără opțiunea de dezactivare a aserțiunilor. Datele intermediare de aproximativ 69 MB sunt reconstruite la prima rulare.

~~~text
python -B summary.py
python -B trits.py
python -B bridge12.py
python -B rank12.py
python -B fuse.py
python -B stream.py
python -B center.py
python -B short_head.py
python -B handover.py
python -B replay35.py
python -B summary.py
~~~

Pentru experimentul modular inițial se pot rula separat outside.py, kernel.py, sweep.py, window.py, mixed.py și witness.py. Opțiunea --quick pe bridge12.py restrânge reluarea circuitului la 8.192 de intrări. Arhiva include intervalele deja calculate în next/atlas.npz și rapoartele celor două analize Neon ca anexe. Singurul KMB inclus este referința verificată.

