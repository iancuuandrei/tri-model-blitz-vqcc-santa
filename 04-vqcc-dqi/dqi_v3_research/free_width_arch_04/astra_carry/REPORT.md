<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două corecții înainte de pierderea operanzilor

Studiu local pentru RS [4095,4025,71] în GF(4096), cu cel mult 35 de erori distincte nenule. Folosesc numai cele două tăieturi cu trei avansuri unitare. Bitul de activitate este furnizat. Circuitul începe imediat după primul pivot și primul rând mare și se termină înainte de al treilea pivot, când perechea viitoare este deja actualizată. Verificarea pe porți și încadrarea se consemnează în fișierele JSON.

În inelul perechilor modulo z² notez prin Dⱼ capul lui dⱼ și prin δ(v) perechea (v,0). Scriu H=(h,s,U), e₁=(X,Z,V), e₂=(B,W), e₃=Y, cu câte două poziții în fiecare literă. Din dⱼ eⱼ₋₁ + 1 = z² dⱼ₋₁ eⱼ și din recurența rândurilor rezultă z² eⱼ = fⱼ eⱼ₋₁ + eⱼ₋₂ la j=2,3. Așadar

    W = f₂ V + δ(M₂ Z₁) + U
    Y = f₃ W + δ(M₃ B₁) + Z

unde Mⱼ este coeficientul z din fⱼ. U și Z ocupă aceleași fire în momente diferite. Pentru a le elimina din partea dreaptă, folosesc f₂⁻¹=D₁X, f₃⁻¹=D₂B modulo z². Transferul începe în timpul primei înmulțiri triunghiulare.

1. După diagonala U' = D₁U și înainte ca perechea s să fie suprascrisă, injectez U' P în perechea mare, unde P=[z²,z³](d₁ H)=D₀X. Împărțirea comună prin d₀ produce V* = V + D₁XU.
2. Formez R = D₂V* + D₁δ(M₂ Z₁). În a doua înmulțire triunghiulară, p=D₂ Z devine p+C=D₁ B. În același timp R primește p(p+C), astfel că împărțirea prin D₁ produce W* = W + D₂ B Z.
3. Cu γ=B₁/B₀ + d₂[1]/d₂[0], aplic Y = (W* + B₁(γ + γ² z))/(B D₂). În caracteristica doi, pătratul este liniar. Numărul de inversări, măștile, curățarea și returul fac parte din măsurătoarea locală.

Punctul vulnerabil al tarifului ideal este simultaneitatea. În prima intervenție, P nu e încă pe fire când U' este disponibil. În a doua, p dispare chiar când p+C devine disponibil. Programul verifică o refacere punctuală a lui P și o corecție comună a lui p, fără copii păstrate peste pivoturi. Orice estimare globală este condiționată. Nu este un build.

## Port și probe

La intrare d₁ are m+2 cuvinte, d₀ are m+1, apoi sunt s, U, T și restul până la 71 de cuvinte. La ieșire d₂ se citește în fostele poziții ale lui s urmate de pozițiile lui d₀. d₁ rămâne pe loc. B și Y ocupă fostele poziții ale lui U și T. Etichetele nu implică mutări. La dezactivare sunt păstrate toate firele în pozițiile inițiale. Nu se cere nicio valoare a lui H, f₂, f₃, B sau Y la portul drept. Această fereastră trebuie înlocuită integral pentru a compara costurile.

Cele 40 de coloane ale probelor nu precizează toate pozițiile înalte de la portul stâng. Pentru pregătirea independentă a intrării, aleg b[6:8] și d₁[6:8], apoi calculez d₁[:6] din (a+f₃b)/z² și d₀[:6] din (b+f₂d₁)/z². În prima completare cele două perechi provin din H[:2] și H[2:4], în a doua din a[3:5] și b[2:4]. Acestea sunt completări ale portului trunchiat, nu rândurile istorice integrale. Restul pozițiilor ocupate folosesc alte cuvinte ale aceleiași probe. Nicio alegere a lor nu intră în rezultatul transferului. Într-adevăr, compunerea celor trei identități dⱼ eⱼ₋₁ + 1 = z² dⱼ₋₁ eⱼ fixează ieșirea prin d₀Y = [z⁶,z⁷](a(H+z⁶T)). Mai mult, a e₀ = f₃f₂+z² modulo z⁶ fixează cele două pivoturi interioare prin anularea succesivă a coeficienților mici. Programul verifică ambele completări pe cuvinte și prima pe porți, inclusiv toate ieșirile înalte modificate de f₂. Calculul online la portul stâng nu folosește regulile de pregătire ca operații gratuite asupra portului drept.

## Coexistență și sens invers

* La prima înmulțire triunghiulară aleg separările 4+2, apoi 2+2. Cele 11 produse strict subdiagonale ale aplicației pe șase cuvinte rămân cele ale programului obișnuit. După actualizarea diagonalei U, mai există s, D₁U și inversul activat x=c/d₁[0]. În acest moment P nu a fost încă scris. P₀ și P₁ se prezic pe rând, cu o mască pentru produsul cu U'. Pentru P₀ folosesc (d₁[1]x)². Pentru P₁ plătesc inclusiv refacerea valorii d₁[1]x² la ștergere. Între cele două porțiuni triunghiulare eliberez și refac masca diagonalei.
* Înainte de al doilea pivot împart V* prin X. Aceasta produce chiar D₂V*. În timpul interpolării sunt ocupate toate cele trei cuvinte auxiliare cu inversul activat, L₂ și M₂. După evaluările nenule șterg L₂ prin HMR și folosesc spațiul eliberat pentru M₂Z₁. Cele două produse cu D₁ adună perechea cerută, după care șterg M₂Z₁ și refac L₂ pentru evaluarea de la zero. Cele patru produse noi includ refacerea lui L₂. Nu presupun un al patrulea cuvânt curat.
* Pentru al doilea transport scriu p=(e,f), C=(r,s). Perechea adăugată este (e²+er, f(e+r)+e(f+s)). Păstrez r într-un singur registru. În coeficientul al doilea adun întâi f(e+r), actualizez f cu s și adun e(f+s). Abia apoi actualizez e. La dezactivare r și s sunt zero, cei doi termeni ef se anulează și pătratul este controlat separat. Noua operație include actualizarea inițială p↦p+C. Împărțirile independente prin D₁ folosesc aceeași inversă și aceeași mască a diagonalei.
* Corecția finală se descompune în două părți pentru γ. După a doua parte păstrez inversul lui B₀ pentru prima împărțire. Repet calculul inversului lui d₂[0] la cealaltă împărțire. Al treilea pivot va consuma B abia după această operație.
* La retur se înmulțește întâi prin D₂, apoi prin B, se scot ambele părți ale corecției și se inversează în ordine opusă operațiile descrise mai sus. Nu se păstrează o copie a perechilor intermediare. În test, după un martor de fază pe ieșire se compară cu intrarea toate cele 852 de fire și controlul, faza, semnele HMR și auxiliarele.



## De ce 58 de produse sunt insuficiente în această descompunere

**PROJECTED pe cuvinte.** Iau ca ipoteză optimistă gratuitatea inverselor, măștilor, refacerii operanzilor și ștergerii auxiliarelor. În plus, presupun că perechile necesare fiecărei înmulțiri separate sunt vizibile simultan. Este o altă descompunere a aceleiași recurențe, fără prețul fizic al predicției. Pun Q=D₁B și

    J = V* + ZQ
    W* = G(f₂, J, Z₁)
    Y = G(f₃, W*, B₁)
    G(L+Mz, t, h) = (L t₀ + M h, L t₁ + M t₀).

Identitatea pentru W* decurge din f₂ ZQ = D₂ B Z. Verificarea pe cuvinte acoperă J și ambele aplicări în ambele sensuri. Numai pentru compararea tarifelor consider cele două produse de corecție U'P și ZQ drept aplicații separate, câte trei înmulțiri de corp prin Karatsuba. Extinderea primului transfer de la 4 la 6 poziții cere încă 6 produse strict subdiagonale de fiecare parte, 2 pentru diagonala numărătorului, 2 pentru extinderea termenului cu prefix și încă 2 pentru diagonala numitorului la m=28. Totalul este 16 sau 18.

La dus, pentru G sunt suficiente trei produse. Cu v=(L+M)t₀ obțin (v+M(h+t₀), v+L(t₁+t₀)). La întors, pentru (r,s)=G(f,t,h), calculez t₀=(r+Mh)/L apoi t₁=(s+Mt₀)/L, adică patru produse și un invers gratuit.

| Produse de corp în calculul separat | m=18 | m=28 | Ambele |
|---|---:|---:|---:|
| Dus | 16+3+3+3+3 | 18+3+3+3+3 | 58 |
| Întors | 16+3+4+3+4 | 18+3+4+3+4 | 62 |

Prin urmare 32 de produse față de 90 dispar în sensul direct numai în acest calcul optimist. La retur dispar 28. Cele 120 de produse cumulate la 42 T înseamnă **5.040 T**, deja cu 141,945741 T peste buget. Repetarea numărului 58 la întors ar da 4.872 T și o marjă de 26,054259 T, dar această repetare nu este justificată de formula cu trei produse.

### Limită precisă pentru inversa izolată

Consider produse în care un argument depinde arbitrar de L,M și celălalt este o funcție liniară binară fixă a datelor (h,r,s) și a rezultatelor **anterioare**. Permit Frobenius, ieșiri liniare fixe, calcul gratuit numai din parametri și termeni aditivi separați. Prin diferențe față de datele nule pot elimina termenii independenți de date. Primitiva izolată trebuie să funcționeze pentru toate perechile L≠0, M și toate datele. Această ipoteză nu este o obligație asupra unui circuit care exploatează direct relații între porturile RS.

Cu i=1/L, v=M/L, inversa este

    (i r + v h, i s + i v r + v² h).

Demonstrez că nici trei produse succesive nu ajung în modelul precizat. Scriu fiecare produs ca pⱼ = aⱼ(i,v) · (Aⱼ(h,r,s) + suma Bⱼₖ pₖ pentru k<j), cu A și B aplicații liniare binare fixe, și notez prin Cⱼ contribuția liniară directă a lui pⱼ la ieșire. Iau diferențe la modificarea parametrilor, astfel încât contribuția directă a datelor dispare.

1. Dacă r≠0, pentru o intrare fixată, diferențele la variația parametrului generează 24 de dimensiuni binare. La v=0, diferențele în i dau toate perechile (a r,a s). Diferența în i la un v arbitrar, adunată cu cea de la v=0, dă (0,a v r) pentru orice a≠0 fixat și orice v. Cele două familii generează împreună întregul port. Dacă r=0 dar (h,s) este nenul, există în continuare o diferență nenulă variind v sau i. De aceea (A₁,A₂,A₃) trebuie să fie injectivă și, cu doar trei produse, bijectivă între spații binare de 36 de dimensiuni.
2. Pe K=ker A₁ ∩ ker A₂, de dimensiune 12, variază numai produsul trei. Toate diferențele sunt în imaginea fixă a lui C₃, de dimensiune cel mult 12. Urmează r=0. Dacă h și s sunt ambele nenule, variația lui i la v fix generează verticala (0,t), iar variația lui v acoperă orice primă coordonată, imposibil. Dacă h≠0 și s=0 obținem toate perechile (t,t²/h). Aceste subspații de dimensiune 12 sunt diferite pentru fiecare h nenul. O singură imagine fixă nu le poate conține pe toate. Prin liniaritate, K este exact spațiul cu numai s liber. Imaginea lui C₃ este deci verticala. Mai mult, A₃ restrânsă la K este bijectivă. Pentru i fixat, acțiunea asupra lui s nu variază cu v, deci întreaga aplicație C₃ compusă cu înmulțirea prin a₃(i,v) este independentă de v.
3. Fixez i și restrâng la s=0, A₁(h,r,0)=0. Acest subspațiu are 12 dimensiuni. Variația lui v față de zero dă (v h, i v r + v² h). Deoarece p₁ este nul și operatorul final asupra lui p₃ este fixat, toate aceste diferențe trebuie să încapă în imaginea unei singure aplicații din cuvântul p₂ către ieșire. Pentru h nenul obținem graficul (t, i r t/h + t²/h). Două perechi distincte cu h nenul dau grafice distincte deoarece funcțiile t și t² sunt independente peste corp. Pentru h=0, r≠0 se obține verticala. Singurul subspațiu posibil de 12 dimensiuni este h=0 cu r liber. Așadar A₁ citește doar h, iar imaginea variației lui p₂ este verticală. Cum și C₃ este verticală, componenta întâi a lui C₂ trebuie să fie nulă. Prima ieșire ar depinde de parametri numai prin p₁, care nu citește r. Aceasta contrazice termenul i r.

Rezultă un minim exact de patru produse în acest model pentru inversa izolată. Pentru G la dus, argumentul de injectivitate aplicat celor trei cuvinte de date impune cel puțin trei, iar formula anterioară le realizează. Limita inversei nu se extinde la un produs între două expresii care depind amândouă de date, la alte coordonate sau la un circuit comun celor două intervenții.

### Limită cu extinderea fizică deja cunoscută

Dacă păstrăm exact structura primei extinderi din cascade, aceasta costă pe sens (1.779−963)+(2.280−1.380)=1.716 T. Rămân sub 733,028 T pe sens la o alocare simetrică, cel mult 17 produse de 42 T. Chiar acordând trei produse pentru fiecare G la dus și întors, cele patru G ocupă 12 produse pe sens. Numai două corecții autonome de câte trei produse peste aceste patru G ar duce la 2×(1.716+18×42)=4.944 T. Un program care plătește toate cele patru corecții de câte trei produse ar ajunge la 5.448 T. Aceste comparații sunt alternative și nu se cumulează cu prețul măsurat al porților.



### Ce poate ocoli limita

Există chiar o identitate pentru două inverse împreună care explică de ce separarea contează. În acest paragraf indicii 2 și 3 se referă la cele două G, iⱼ=1/Lⱼ, vⱼ=Mⱼ/Lⱼ, a=i₂i₃, b=i₂v₃, ρ=v₂+v₃. Din Y refacem J prin

    s = a Y₀ + b B₁
    t = v₂ Z₁
    J₀ = s + t
    J₁ = a Y₁ + ρ s + v₂ t.

Dacă a, b, ρ, v₂ sunt date simultan, aceste șase produse evită două apeluri izolate de câte patru. Însă a și b necesită deja câte un produs din factorii separați i₂, i₃ și v₃. În plus, B₁ și Z₁ ocupă succesiv aceeași pereche, iar M₂ și M₃ sunt șterse în rânduri diferite. Identitatea singură nu justifică un credit. Concret, pentru a recupera două produse ar trebui explicat și măsurat unde se formează împreună acești factori și ce supraviețuiește pe fire peste al doilea pivot. Aceasta este o identitate algebrică, nu o altă măsurătoare din program.


## Rezultatele verificării

**VERIFIED, cuvinte și porți.** Pentru fiecare tăietură ordinea a fost 102.400 ponderate, 14 istorice, 664 dirijate. Cele două calcule pe cuvinte au fost comparate cu Y din fișier și cu ecuația directă, iar circuitul a verificat stările după fiecare dintre primele două actualizări și înainte de pivotul trei. La retur a controlat aceleași două stări și întreaga intrare, inclusiv la dezactivare.

| m | Active ponderate | Active istorice | Active dirijate | Total activ | Identitate |
|---|---:|---:|---:|---:|---:|
| 18 | 102.293 | 14 | 185 | 102.492 | 586 |
| 28 | 64.708 | 10 | 145 | 64.863 | 38.215 |

Am verificat două substituții greșite care ar acorda reutilizări gratuite. După primul transport, în loc de D₁U ar fi disponibil [z⁴,z⁵](d₁ H). Dacă îl folosim în produsul cu P obținem corecția greșită în toate cele 167.001 de cazuri ponderate active cumulate. După al doilea transport, înlocuirea lui p(p+C) cu (p+C)² greșește tot de 167.001 ori. Sunt contraexemple pentru aceste două substituții. Nu exclud alte reprezentări. La probele dirijate al doilea test greșește de 183 din 185 de ori la m=18 și de 145 din 145 la m=28.

**Contabilizare.** Din prețul de 88.022 T scot o singură dată 2×(467+563), rămânând 85.962 T. Pentru fiecare tăietură înlocuiesc integral prima actualizare de 4 poziții, al doilea pivot cu rândul aferent și a doua actualizare de 2 poziții. Primul pivot și al treilea pivot, cu rândurile lor, rămân în baza comună. La m=18, 963 T pentru prima actualizare reprezintă tariful incremental care include diferența de 33 T pentru pachetul pivotului vechi. Noul program începe cu pivotul independent deja plătit în bază și taxează separat refacerea lui x. Nu se păstrează reducerea vechii fuziuni în paralel.


| Operație, T pe sens | m=18 | m=28 |
|---|---:|---:|
| Prima înmulțire, cu predicția lui P | 1.848 | 1.848 |
| Prima împărțire | 594 | 972 |
| Pregătirea D₂V* | 264 | 264 |
| Pivotul doi | 147 | 147 |
| Rândul doi, cu injecția din M₂ | 1.248 | 1.668 |
| Al doilea numărător cu p(p+C) | 612 | 612 |
| Două împărțiri prin D₁ | 402 | 402 |
| Transformarea dinaintea pivotului trei | 894 | 894 |
| **VERIFIED, fereastră fizică** | **6.009** | **6.807** |
| Partea din baza veche înlocuită | 2.886 | 3.723 |
| **PROJECTED, adaos pe sens** | **3.123** | **3.084** |

Prima predicție adaugă 528 T și o a doua mască de 12 T. Rândul al doilea adaugă 168 T pentru cele patru produse peste 1.080 sau 1.500 T. În al doilea numărător înlocuiesc exact cei 126 T ai transportului comun cu 306 T, deci adaug 180 T. A doua împărțire suplimentară costă 138 T peste 264 T datorită inversei și măștii comune. Fiecare dintre aceste diferențe este inclusă în tabel.

Circuitul folosește cel mult **889 Q**, cu vârful atins la ambele tăieturi. În fiecare sens sunt 1.344 de semne HMR la m=18 și 1.488 la m=28. În total am verificat **583.833.792** perechi semn–intrare. Nu au apărut erori de valoare, fază sau auxiliare. Amprentele intrărilor, intermediarilor, ieșirilor și rezultatelor Y sunt în receipt.json.

**Verdict.** Recurența online funcționează, dar nu este competitivă. Cele două ferestre au împreună 12.816 T măsurate în fiecare sens. După înlocuirea costurilor vechi, adaosul total proiectat este 2×(3.123+3.084)=**12.414 T**, cu 7.515,945741 T peste buget. Chiar extinderea succesivă simplă, evaluată pe aceleași porturi, ar adăuga numai 8.952 T. Cu restul ipotezelor neschimbat, modelul recurenței propuse dă 98.376 T în sectorul înlocuit și **307,076099 B** global. Proiecția optimistă separată cu 58+62 produse ar da 300,133639 B. Nu se cumulează niciuna dintre aceste variante.

Rămân în afara verificării generarea și ștergerea controlului, celelalte ramuri, realinierea pe salturi și celelalte noduri lungi ale arborelui. Singurul reper certificat rămâne arhiva 76 la 306,231705418 B și 889 Q. Nu propun build și nu atribui o economie netă. Pentru reluare din acest director se folosește exclusiv python -I -B ..\guard.py check.py.

