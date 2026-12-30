<!-- SPDX-License-Identifier: Apache-2.0 -->
# Arbori cu scări reciproce și calculul comun

[Contractul rundei](../BRIEF.md) · [Rezultate generale](../RESULTS.md)

Păstrăm ipoteza cel mult 35 de poziții distincte cu ponderi nenule. Folosim z la origine și calcule în corpul cu 4.096 de elemente. Q este cofactorul, iar lățimea unui circuit apare în qubiți. Un pas de grad h consumă 2h poziții de reziduu. La gradul m, perechea normalizată D,Q are D(0)=1 și reziduul E are 70−2m coeficienți.

## 1. Un cuvânt suplimentar elimină un șir de înmulțiri

[Construcția Astra](../astra_gauge/REPORT.md) · [Recipisă](../astra_gauge/receipt.json)

Notăm scara nenulă cu t și păstrăm d=tD, q=Q/t, e=tE. La intrare t=1. Avem 71 de cuvinte cu tot cu d₀=t. Dacă e este nenul, punem h=1+ord e, u=e/z^(h−1), a=1/u₀. Atunci putem scrie

    f = 1/(d u) mod z^(h+1)
    d' = f d + z^(h+1) q
    q' = z^(h−1) d
    e' = ((d' u + 1)/z^(h+1)) / d.

Noua scară este a. Pe împărțirile de serii termenul constant al divizorului este nenul. Primele h+1 poziții din d'u+1 se anulează. Substituind variabilele normalizate se obține (aA,B/a,aV), în notația [recurenței de bază](../../free_width_arch_02/chair/DERIVARE.md). La retur, h este unu plus ordinul lui q', d se obține prin deplasare și f se reface din d'/d. Formula pentru e urmează din ultima ecuație. La terminare păstrăm scara t în timp ce revenim la D,Q. Supraviețuirea acestui cuvânt în operația centrală a circuitului competiției nu este demonstrată.

La h=1, f=L+Mz. Rândul q intră în suma pentru d' cu coeficient unu, iar vechiul d devine q' doar prin reetichetare. Pentru X=d₁+d₂z+…+dₘz^(m−1) sunt suficiente m+1 produse pentru părțile mari din fX prin interpolare. Produsul în punctul zero ajută și la refacerea coeficientului mic. Suma pe m=18…34 este 459, comparativ cu 867 în reprezentarea anterioară. Diferența privește strict nucleul celor două rânduri. Numărul de porți al pivotului, scările și reziduurile se adaugă separat.

## 2. Un pivot care mută și norma

[Implementare](pivot_scale.py) · [Verificări](../receipts/pivot_scale.json)

Pentru controlul c, ramura activă x≠0 transformă (x,y) în (a,b)=(1/x,y/x²), iar c=0 păstrează datele. Alegerea lui c rămâne exterioară. Inversa la zero se extinde cu zero pentru aritmetica dezactivată. Starea x=0, c=1 nu e admisă. Un test inițial în afara domeniului la x=0 și y nenul a produs o diferență HMR, motiv pentru care implementarea verifică precondiția explicit. Salturile lungi sunt dezactivate în circuitul local și tratate separat de recurența pe cuvinte.

În extensia pătratică peste corpul de ordin 64, fie n=N(x), r=1/n. Construim a prin produsul dintre conjugatul lui x și r. Calculăm și b. Schimbăm simultan x cu a, y cu b și n cu r sub același control. Invariantul N(1/x)=1/N(x) garantează că n și r sunt din nou norma valorii curente și inversa ei. Pentru plata semnelor putem exprima vechea valoare x prin conjugatul celei noi și r. Rămâne de plătit inversa pe șase biți și norma inițială. Evităm a doua formare a normei de ordin 12.

| Operații | VERIFIED T pe sens |
|---|---:|
| Norma, inversa mică și cele două produse cu conjugatul | 66 |
| Produs cu pătratul | 42 |
| Schimburi controlate pe 12+12+6 biți | 30 |
| Refacerea termenilor de ordin trei la corecția HMR | 9 |
| **Total** | **147** |

Față de 168 T economisim 21 T la această operație. Pe cele 17 poziții ordinare, proiecția economisește 714 T dus–întors în ramura cu scări reciproce. Am verificat pe porți 1.335.501 de apeluri provenite din 102.400 de probe ponderate. Dintre ele, 1.335.199 sunt active și 302 sunt salturi mai lungi cu trecere identică. Sunt incluse separat 188 de apeluri istorice, 3.736 dirijate și 8.192 de perechi de control cu fiecare valoare a lui x. În total am verificat 129.371.232 de perechi semn HMR–intrare. Vârful local de 889 Q include 852 de fire de date, un control și 36 de auxiliare.

## 3. Un arbore cu actualizări la fiecare nod intern

[Algoritmul](gauge_tree.py) · [Recipisa](../receipts/gauge_tree.json)

La un nod (i,b] alegem i<k<b. Rezolvăm întâi actualizările până la pragul k. Doar prefixul se modifică. Gradul normal de intrare m poate fi mai mic decât i, iar gradul de ieșire p poate fi sub k. Dacă p=m nu avem transfer. Altfel, notăm d și a numitorii cu scară înainte și după subarborele stâng. Scriem H pentru primele 2(k−m) poziții vechi, V pentru cele 2(k−p) poziții rămase în subarborele stâng și T pentru următoarele n=2(b−k) cuvinte încă intacte.

La un pas, d'e+z^(h−1)=z^(2h)d e'. Prin compunere, a e plus un polinom de grad sub p−m este divizibil cu z^(2(p−m)). Împărțirea părții mari dă exact elementele noi ale sufixului. Scriem ⌊P/z^j⌋ pentru eliminarea primelor j poziții.

    K = ⌊a H/z^(2(k−m))⌋ + ⌊d V/z^(2(k−p))⌋
    T' = (a T + K)/d mod z^n
    T  = (d T' + K)/a mod z^n.

Dacă V este vid al doilea termen dispare. K nu depinde de T. În cod recuperăm d și H numai din ieșirea subarborelui stâng, aplicând inversa până la primul grad cel mult i. Nu păstrăm o copie a lor din tur. Refacerea temporară a acestor valori în Python are un preț cuantic necunoscut.

După transfer continuăm cu subarborele drept. La întoarcere desfacem întâi dreapta, apoi transferul și în final stânga. O frunză consumă exact saltul necesar sau păstrează intrarea. Așa sunt tratate și gradele care lipsesc. La rădăcină gradul terminal se citește din ultima pereche nenulă după normalizare.

**VERIFIED pe cuvinte.** Toate cele 102.400 de probe ponderate, 14 istorice și 664 dirijate au trecut atât la dus, cât și la întors. Am verificat amprentele pentru pereche, scara reținută și starea întreagă față de recurența cu scări reciproce. Pe lotul ponderat s-au executat 1.477.776 de transferuri. În 145.093 a rămas o porțiune V, iar 408 au pornit sub pragul nominal. Termenul K a avut cel puțin o poziție nenulă în fiecare dintre cele 1.477.776 de transferuri.

### Optimizarea formei

Pe traseul normal m=i și p=k, fiecare nod produce n=2(b−k) coeficienți. Folosim tariful combinat din analiza Astra pentru produsul cu prefixul consumat și partea nouă. Acesta taxează n+min(k,2(b−i)−1) produse. Împărțirea are tariful n+min(i,n−1) dacă i>18. Pentru i=18 diagonala este 1 și formula scade cu două produse. Este un model de rang pentru argumente generice. Nu li se acordă automat o implementare în loc.

Dacă p(i,k,b) este suma celor două tarife, minimizăm

    C(i,i+1)=0
    C(i,b)=min_k C(i,k)+C(k,b)+p(i,k,b).

Programarea dinamică numără exact 35.357.670 de arbori binari ordonați pentru cele 17 frunze și găsește patru minimizatori. În planul testat, prima despărțire este la 30. Pentru blocurile fixe comparabile erau 403 produse pe sens. Minimului recursiv îi corespund **257**. Sunt două calcule din aceeași familie cu scări reciproce. Modelul de 299 de produse din runda anterioară presupunea diagonale unitare și nu taxa integral termenul de frontieră.

| Componentă pe sens | T în model |
|---|---:|
| Actualizarea rândurilor și pivoturile cu normă păstrată | 25.683 |
| Normalizarea terminală cu păstrarea scării | 3.042 |
| Transferurile, 257 × 42 | 10.794 |
| **Total pe sens** | **39.519** |

**PROJECTED.** Pentru q=889, dacă prețul de 79.038 T ar fi realizabil, cele 94.896 T ale frontului rămas și 132.891,804150 T ale etapelor finale ar duce la **288,869794 B**. Aceasta acordă gratuit refacerea tuturor operanzilor, selecția coerentă, realinierea pe salturi lungi, implementarea în loc a tarifelor de rang, transferul scării prin S3 și conversia finală Q→N. Numai 1.200,459 T mai încap până la 290 B. Acesta este un test de buget, fără scor nou validat.

În arborele ales se desfac în total 58 de ordine în interiorul etapelor de recuperare pe fiecare sens pe traseul normal. Dacă prețul de recuperare ar fi de un produs de câmp pe ordin, reoptimizarea formei ar da 293,140 B. La două produse rezultă 296,857 B, iar la trei rezultă 300,179 B. Aceste tarife de sensibilitate sunt ipoteze.

## 4. Primul nod cu rânduri și reziduu pe porți

[Cod](connected.py) · [Rezultate](../receipts/connected.json)

La nodul 18→19→20 transformăm efectiv cele două rânduri, primele patru cuvinte ale reziduului și scara. Nu atingem momentele dincolo de acest interval. Circuitul primește bitul de activare pentru m=18 și două avansuri consecutive de unu. Valoarea intermediară la 19 și cea la 20 au fost comparate cu recurența independentă normalizată. Verificarea de fază se face la fiecare semn HMR și cu o fază liniară martor înainte de întoarcere.

| Componentă | VERIFIED T pe sens |
|---|---:|
| Primul pivot și primul rând | 147 + 864 |
| Numărătorul reziduului cu termenul vechi | 432 |
| Împărțirea prin d, cu d₀=1 | 54 |
| Al doilea pivot și al doilea rând | 147 + 1.080 |
| **Total** | **2.724** |

Vârful măsurat este de 889 Q. Sunt 102.329 de probe ponderate active și 71 dezactivate, dintre care 38 au tăietura 17, 19 au primul pivot nul și 14 au al doilea pivot nul. Cele 14 istorice sunt active, iar dintre cazurile dirijate sunt active 214. Am verificat 69.268.416 semne pe intrări, fără erori. Nu am tarifat obținerea bitului, convergența porturilor între ramuri sau tratarea celorlalte ramuri în circuite separate.

Prețul real pentru schimbarea celor două poziții interne este 486 T pe sens, iar modelul de rang folosește 6×42=252 T. Înlocuirea acestei singure componente adaugă 468 T în total. În arborele ales rămân 732,459 T până la 290 B. Acest calcul și testele de cost al accesului de mai jos sunt scenarii separate.

### Pivotul și reziduul folosesc efectiv aceleași valori

[Implementare comună](fusion.py) · [Rezultate](../receipts/fusion.json)

Pentru rădăcina cu scara inițială unu putem folosi temporar chiar d₀ ca al doilea registru al pivotului. Cu controlul c, calculăm X=c/x, Y=X²y, folosind extensia inversării cu valoarea zero la intrarea nulă pe ramura inactivă. Schimbăm sub control (x,y) cu (X,Y). Pe ramura activă avem acum pivotul transformat pe primele fire și valorile vechi în X,Y. La dezactivare X,Y rămân nule.

Interpolarea inițială nu citește d₀, iar împărțirea inițială a cozii folosește doar d₁ pentru cele două poziții. De aceea X,Y pot rămâne vii la formarea numărătorului și în corecția produsului cu prefixul consumat. După folosire avem încă X=c/x și Y=X²y în raport cu valorile curente ale celorlalte două fire. Putem plăti măsurările în ordinea Y, X și restabili d₀=1. Inversa pregătește X,Y la începutul porțiunii corespunzătoare, reface coada, desface interpolarea și abia apoi inversează schimbul.

**VERIFIED.** Cele două trepte costă 2.601 T pe sens, cu același vârf de 889 Q. Părțile de pivot și de transport care intră în primul pas însumează 114+42+24+150+126+54=510 T, față de 147+486=633 T anterior. Am verificat 59.372.928 de semne HMR pe toate cele 103.078 de cazuri. Amprentele intrării, ale ambelor ieșiri intermediare și ale selecției coincid. Economia reală în acest modul este 246 T dus–întors. Ea nu se propagă automat la celelalte noduri, unde d₀ nu este cunoscut.

**PROJECTED.** Pentru arborele ales, înlocuirea celor 147+252 T pe sens din tarif cu cele 510 T măsurate conduce la 79.260 T în ambele sensuri și 289,078802 B la 889 Q. Rămân 978,459 T până la 290 B. Acesta este un scenariu cu celelalte noduri și controale încă evaluate optimist.

## 5. O limită pentru citirea simultană, aplicabilă tuturor arborilor testați

[Martori de rang](../receipts/tree_ranks.json) · [Algoritm](tree_ranks.py)

Am selectat din lotul ponderat 2.500 de intrări valide cu tăietură la 18 și toate avansurile unitare până la 35. Fie Zⱼ starea cu scară obținută prin rezolvarea directă până la j. La un nod (i,b] cu tăietura la k, după rezolvarea stângii trebuie să fie accesibile rândurile noi de grad k și restul momentelor încă neprelucrate. Pentru fiecare poziție absolută de la 2k în sus, valoarea netransformată aparține unei stări Zⱼ, cu 18≤j≤i. Asta se vede prin inducție pe arbore. Intrarea în copilul drept primește sufixul actualizat la tăietura curentă. Intrarea în copilul stâng nu schimbă ce se află dincolo de limita lui.

Pentru fiecare dintre cele 136 de alegeri (i,k) am calculat rangul binar al reuniunii următoare, după eliminarea constantei prin XOR cu primul exemplu.

1. Cele 2k+1 cuvinte ale perechii cu scară la k.
2. **Toate** variantele posibile ale sufixului în stările Z₁₈…Zᵢ, luate împreună.
3. Cele 2(k−i) cuvinte ale lui eᵢ care ar trebui recitite din prefixul consumat.

**VERIFIED.** Reuniunile ating rangul complet, după eliminarea unui cuvânt constant la k=19. Rangul maxim al unei reuniuni este 2.412. Prin independența fiecărei submulțimi, orice combinație realizabilă de sufixe dintr-un arbore are rang cel puțin

    852 + 24(k−i) − 12 [k=19].

Dacă toate aceste date ar fi accesibile simultan prin funcții afine fixe din q fire, rangul lor nu ar putea depăși q. Pentru k−i≥2 rezultă minimum 900 de fire. La q=889 supraviețuiește numai arborele în care fiecare copil stâng are o frunză. Tariful său este 1.011 produse de transfer pe sens. Optimizând din nou în întreaga plajă 889…1.150, minimul în această clasă devine **319,324969 B PROJECTED** la 900 Q. Nu este o limită pentru citirea succesivă, pentru operații neliniare sau pentru o altă reprezentare a datelor.

## 6. Citirea succesivă și ce trebuie evitat

[Calcul](serial.py) · [Date](../receipts/serial.json)

Fixăm un traseu al măsurărilor HMR. Un program pe valori de bază care pornește cu q biți și aplică X, CNOT, Toffoli și resetări după HMR poate produce, în total, un spațiu de funcții modulo constante de dimensiune cel mult q plus numărul de Toffoli. X și CNOT nu extind spațiul, iar o poartă Toffoli poate adăuga cel mult funcția produs a celor două controale. Corecțiile de fază condiționate de rezultatele fixate nu adaugă funcții de valoare.

Ipoteza este că un subprogram **separat** expune succesiv coeficienții vechi ca valori, iar produsele care aplică efectiv tranziția sunt tarifate distinct. Dacă o înmulțire furnizează simultan și coeficientul lipsă, debitul nu se poate adăuga a doua oară. Pentru fiecare nod acordăm gratuit q biți inițiali, inclusiv orice valori păstrate de la un nod precedent. Taxăm numai diferența pozitivă dintre rangul reuniunii cerute și q. Pentru dᵢ adăugăm doar rangul suplimentar al primilor min(i+1,2(b−k)) coeficienți care participă la împărțire. Reoptimizăm arborele după noul debit.

| Ipoteză de acces separată | Debit pe sens în arborele optim | T înlocuire dus–întors | Scor PROJECTED |
|---|---:|---:|---:|
| Vechiul prefix H este reconstruit explicit | 697 | 80.684 | 290,419 B |
| Sunt reconstruite H și porțiunea utilă din dᵢ | 1.189 | 81.500 | 291,188 B |

Sunt limite condiționate de model, nu prețuri atinse pe porți. Nu se aplică unei operații care produce direct K sau care fuzionează accesul cu aritmetica. Aceasta este diferența dintre recuperarea separată a fiecărei intrări și calculul comun cerut.

## 7. Eliminarea completă a suprascrierii momentelor viitoare

[Alternativă pe cuvinte](raw.py) · [Dovezi](../receipts/raw.json)

Întoarcem ordinea coeficienților folosind X=1/z. La gradul m, fie D și Q polinoamele normalizate în X și N numărătorul. D este monic și NQ=1 modulo D. Partea din seria N/D corespunzătoare momentelor începând la indicele 2m este dată de restul lui X^(2m)N modulo D, împărțit prin D. Cu t scara curentă, definim

    R = t (X^(2m) Q⁻¹ mod D)
    ξ = coeficienții lui R în ordine inversă, completați la m poziții
    e = d S[2m:] + ξ   modulo z^(70−2m).

La m=0 termenul ξ este nul. Nu împărțim niciodată prin coeficientul constant al lui D în X. Sunt suficiente primele două poziții ale lui ξ pentru un pas ordinar, iar la un salt h avem nevoie de 2h poziții pentru transformare. La retur refacem întâi d,q și prefixul lui e, apoi împărțim prin d după adunarea lui ξ. Nu există transfer între două trepte. La terminare trebuie curățat sufixul brut, care fusese nenul în toate cele 99.582 de cazuri ponderate cu grad final sub 35.

**VERIFIED pe cuvinte.** Am refăcut toate ieșirile și scările terminale pe cele 103.078 de cazuri și am recuperat la retur întreaga stare inițială a acestei alternative. La cele 1.335.199 de avansuri unitare ponderate, perechea corecțiilor a fost nenulă de fiecare dată.

**PROJECTED.** Aici folosim direct momentele mari dinaintea calculului lui E, astfel încât eliminăm și tariful vechi de 4.284 T pentru formarea lui E. Pe ruta normală, după rânduri și cele 49 de produse locale rămâne loc pentru cel mult 399 de produse pe sens la 300 B și 273 la 290 B. Ultima țintă cere aproximativ 16 produse pe pivot pentru calculul lui ξ și celelalte omisiuni. Implementarea numerică a lui ξ construiește întregul rest. Numai deplasările Horner din această referință ar folosi 23.800 de produse pe sens în programul literal. Nu constituie o propunere de circuit competitivă.

## 8. Transferul 18→20→21 pe aceleași porturi

[Patru registre ocupate](borrow.py) · [Pași succesivi](cascade.py) · [Date ale comparației](../receipts/cascade.json)

Este primul nod cu un copil stâng de două avansuri. El necesită utilizarea celor patru cuvinte H consumate la stânga. La 889 Q nu le putem citi pe toate simultan prin funcții afine ale stării de lucru. Am construit și verificat două alternative pentru aceleași intrări și ieșiri, cu un bit de activare furnizat pentru tăietura 18 și trei avansuri unitare.

**Prima variantă.** Împrumutăm patru cuvinte ocupate din sufix, cu valoare inițială W. Le înlocuim prin W+H. Este suficient să recalculăm temporar cele două rânduri doar din cele cinci poziții mici ale fiecăruia, împreună cu primul coeficient constant. Ceea ce omitem din vechiul numitor începe la z⁶, iar cofactorul vechi intră cu factor z². Prin urmare obținem exact a₀…a₅ din numitorul de la gradul 20. Acestea sunt toate pozițiile care pot influența cele două cuvinte noi ale reziduului.

Înmulțim cele două poziții noi prin a și adăugăm partea corespunzătoare din a(W+H). Desfacem cele două transformări scurte, restaurăm W și calculăm din nou capul lui a. Adăugăm contribuția din aW, care anulează termenul nedorit. Desfacem iar transformările scurte, împărțim prin d și executăm avansurile complete ale rândurilor. Inversa folosește ordinea opusă. Cele patru treceri scurte costă singure 6.036 T pe sens.

**A doua variantă.** După primul avans, cât timp X și Y din secțiunea 4 sunt încă disponibile, actualizăm patru poziții viitoare în loc de două. Al doilea avans actualizează cele două rămase. Abia apoi executăm al treilea avans. Am schimbat parantezarea de la ((18,19),20) la (18,(19,20)). Aceasta evită reconstruirea separată a lui H. Folosim numărul gradului înainte de fiecare avans ca etichetă a frunzelor.

| Circuit | VERIFIED T pe sens | Vârf | Semne HMR verificate |
|---|---:|---:|---:|
| [Împrumut din sufix](../receipts/borrow.json) | 10.764 | 889 Q | 373.554.672 |
| [Pași succesivi](../receipts/cascade.json) | 5.166 | 889 Q | 158.327.808 |

Cele două programe au aceleași amprente pentru datele de intrare și selecție, ieșirea de grad 20 cu reziduul de două poziții și ieșirea de grad 21. Sunt active 102.293 de probe ponderate, 14 istorice și 185 dirijate. Celelalte 107 probe ponderate și 479 dirijate trec nemodificate. Am verificat toate semnele HMR, faza externă și restabilirea tuturor registrelor. În ambele cazuri lipsesc formarea și ștergerea controlului și implementarea celorlalte ramuri.

**PROJECTED.** Pentru aceeași interfață, tariful ideal al arborelui inițial era de 4.095 T pe sens. Înlocuim o singură dată toate cele trei rânduri și cele două transferuri interne. Cu prima implementare obținem 92.376 T în total și 301,427 B. Cu a doua rezultă 81.180 T și **290,886 B**. Nu mai adăugăm costul nodului cu două trepte din secțiunea 4.

## 9. Reoptimizare după măsurarea transferurilor

[Programare dinamică](retree.py) · [Tabelul complet](../receipts/retree.json)

Pentru un nod al cărui copil stâng are un singur avans, n=2(b−i−1) este dimensiunea sufixului. Scriem R(n) pentru numărul de produse la aplicarea în loc a părții strict triunghiulare în programul măsurat. R(1)=0, iar R(n)=n−1+min_j(R(j)+R(n−j)) pentru 1≤j<n. Controlul costă 12 T în plus la un produs de 42 T în această rețea. Peste prețul de bază al rândurilor adăugăm pe sens

    i=18       33 + 12 + 42n + 108 R(n) + 42(min(n,i+1)+1)
    i>18       2(126 + 42n + 54 R(n)) + 42(min(n,i+1)+2).

Cei 33 T din prima formulă sunt diferența dintre 180 T pentru pachetul păstrat și 147 T pentru pivotul independent. Aceste expresii reproduc exact cele 2.601 și 5.166 T la porturile măsurate. Valorile celorlalte dimensiuni sunt extrapolate din aceeași structură. Pentru subarborii mai mari am păstrat tariful ideal și am analizat separat debitul pentru refacerea operandului.

| Ipoteză, PROJECTED la 889 Q | T înlocuire dus–întors | Scor global |
|---|---:|---:|
| Transferurile de un pas tarifate, acces gratuit la celelalte | 80.868 | 290,593 B |
| La fel, cu recuperare separată H și d | 83.566 | 293,133 B |
| Pași succesivi pentru copiii stângi de până la două avansuri, recuperare separată pentru rest | 88.022 | **297,328 B** |
| Pași succesivi și pentru trei avansuri, recuperare separată pentru rest | 93.030 | **302,043 B** |

Primele două rânduri reoptimizează toate formele pe toate cele 262 de lățimi. În fiecare dintre cele două forme alese rămân 13 noduri fără operații fizice complete. În următoarele două rânduri restrângem formele la 889 Q. Când nu folosim o operație de grupare pentru lungimile 2…p, eliminăm despărțirile cu un copil stâng de acele lungimi. Actualizarea succesivă pe regiunea extinsă este deja disponibilă prin alegerea frunzelor stângi individuale.

**Ținta următoare.** În forma de 88.022 T există două intervenții după exact trei avansuri, 18→21→22 și 28→31→32. Restul arborelui păstrează ipoteze favorabile. Pentru ambele intervenții împreună mai sunt disponibili sub 2.838,055 T dus–întors peste tarifele deja incluse. Cu un adaos egal pe fiecare intervenție și sens, reoptimizarea acceptă cel mult 709 T în plus. La 709 rezultă 90.858 T, la 710 rezultă 90.862 T. Prețurile totale corespunzătoare pe sens în arborele ales sunt cel mult 1.176 și 1.272 T dacă repartizăm adaosul egal. O soluție cu alte proporții se compară cu bugetul comun. Aceste valori sunt ținte condiționate. Orice alt cost lipsă reduce marja.

## 10. Candidatul direct pentru trei avansuri

[Implementare pe cuvinte](direct3.py) · [Rezultate](../receipts/direct3.json)

La un nod cu trei avansuri unitare și două poziții noi, notăm dⱼ numitorul cu scară după j pași. Pentru j=2,3 avem dⱼ=fⱼ dⱼ₋₁+z² dⱼ₋₂ cu fⱼ liniar. La ieșirea din stânga sunt disponibile a=d₃ și b=d₂. Procedăm în ordinea următoare.

1. f₃=a/b modulo z². Calculăm primele patru poziții ale lui d₁=(a+f₃b)/z².
2. f₂=b/d₁ modulo z². Recuperăm numai primele două poziții ale lui d₀=(b+f₂d₁)/z². La m=18 poziția constantă este deja cunoscută.
3. Prin compunerea celor trei matrici, termenul scurt care satisface aH=u modulo z⁶ este u=f₃ f₂+z². În particular f₁ nu este necesar.
4. Pentru actualizarea a două poziții avem nevoie de η, coeficienții 6 și 7 din u/a. Deoarece u are grad cel mult doi, sunt necesari doar coeficienții 4…7 din 1/a. Dacă r=1/a, atunci r=a r². După calculul lui r₀…r₃, cele două parități ale lui r₄…r₇ sunt produse de mijloc cu argument comun. Două evaluări transpuse de câte cinci produse și încă una de patru produse livrează η.
5. Aplicăm direct T' = a(T+η)/d₀ modulo z². La întoarcere T=d₀T'/a+η modulo z². Pentru demonstrație, din u/a=H+z⁶η modulo z⁸ obținem ⌊aH/z⁶⌋=aη modulo z².

Aceasta este o realizare neliniară a transferului, fără recuperarea celor șase poziții ale lui H. Folosește matricile finale și se aplică numai la trei avansuri unitare. La celelalte intrări se înregistrează neaplicabilitatea, fără a declara un circuit de selecție. Metoda a fost comparată cu rezultate generate independent prin cele trei trepte complete.

**PROJECTED.** Chiar cu inversele gratuite, metoda separată cere 43 de produse pentru intervenția de la m=18 și 47 la m=28. În planul de 88.022 T cele două locuri însumau deja 467+563=1.030 T pe sens. Înlocuind exact aceste contribuții cu 90×42=3.780 T pe sens ajungem la 93.522 T, adică 302,506 B. Ar trebui eliminate cel puțin 32 dintre cele 90 de produse pe sens pentru acel plan, înainte de costurile omise. Candidatul este valoros ca formulă de comparație și ca program de test, fără eligibilitate de build.
