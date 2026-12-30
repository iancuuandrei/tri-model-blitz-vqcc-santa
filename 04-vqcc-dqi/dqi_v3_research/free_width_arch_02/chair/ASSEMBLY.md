<!-- SPDX-License-Identifier: Apache-2.0 -->
# Calcul direct fără seria intermediară · sinteza consiliului

[Rezultat general](../RESULTS.md) · [Deducția de bază](DERIVARE.md) · [Contract](../BRIEF.md)

## 1. Cum se leagă cele opt rezultate

În notația de la origine, m este tăietura stângă, r=35−m, iar Q este un polinom. Lățimea fizică se exprimă separat în qubiți. Pentru momentele valide, rezultatul drept minimal (u,v) satisface

    A = Dv + z²Qu,        AE = u mod z^(2r),        v(0)=1.

La un avans intermediar t, numărătorul are grad sub t și v are grad cel mult t. Reziduul următor este V, cu

    AE + u = z^(2t) D V mod z^(2r).                       (1)

Această identitate admite mai multe reprezentări. La returul din rezultatul final folosim E=u/A și recuperăm muchiile intermediare din cofactorul adiacent. [Testul de legătură](bind_all.py) pornește separat de la convergenții întregii intrări de 70 de momente. Îi desface în sens invers până la prima tăietură de cel mult 18, apoi verifică amprentele exportate de fiecare experiment în ordinea, lungimea și completarea lui. Am separat cele 102.400 de probe ponderate de cele 14 istorice când formatele le păstrează separat.

| Contribuție | Ce s-a putut reutiliza sau verifica | Limitarea importantă |
|---|---|---|
| [Astra · recurență omogenă](../astra_carry/REPORT.md) | VERIFIED, câte două amprente identice pe cele trei loturi comune. Pasul normalizat m=18, h=1 costă 14.226 T pe sens la 888 Q. | Salt furnizat. Cele două transformări triunghiulare repetate separat costă deja 151.488,197 T în medie, PROJECTED. |
| [Astra · îmbinare](../astra_join/REPORT.md) | VERIFIED, din 13.518.128 de cuvinte intermediare la 642.099 de perechi de salturi rămân două pe pereche. Se evită 12.233.930 de cuvinte calculate în lotul ponderat. | PROJECTED 92.684,389 T pe partea comună, înainte de costurile capetelor și ale controlului. O reducere a cuvintelor procesate nu se traduce automat în T. |
| [Astra · celule](../astra_cell/REPORT.md) | VERIFIED, două celule conectate au fost folosite efectiv drept intrare pentru recurența compactă. [Test](two.py) | 6.062 T pe sens la 889 Q acoperă cele două celule. Continuarea, recuperarea frontierei și alinierea rămân pe cuvinte. |
| [Neon · ordine deficitare](../neon_defects/REPORT.md) | VERIFIED, primii r coeficienți ai reziduului decid oprirea pe promisiunea de grad. Sunt incluse 339 de cazuri dirijate cu m<17. | Cele patru circuite izolate verifică operații locale. Ele nu constituie selecția coerentă a întregului traseu. |
| [Neon · Schur](../neon_schur/REPORT.md) | VERIFIED, 99.582 din 102.400 de blocuri drepte au rang deficitar. Ipoteza inversabilității integrale ar fi incorectă. | Rangul afin simultan pentru D,Q și ambii generatori este 1.224. Nucleul 2×2 folosește temporar valori echivalente cu F₀…F₂. |
| [Neon · arbore](../neon_tree/REPORT.md) | VERIFIED, compoziția trunchiată reproduce u,v și rezultatul părinte. Treapta locală lasă datele intacte la E₀=0 și costă 658+646 T la 883 Q. | Intrările locale ating trei coeficienți echivalenți cu F. Cazurile dirijate fără tăietură pot ajunge la 36 de poziții ale seriei inițiale, deja prezentă. |
| [Neon · paritate](../neon_parity/REPORT.md) | VERIFIED, închiderea prin paritate la r₂=8 costă 4.116 T dus și întors la 876 Q. | La rădăcină, m=18, etapa cu Ω costă singură 19.656 T și 1.056 Q. Proiecția de 294,539 B presupune stocarea gratuită a lui Ω. |
| [Neon · baze de aproximanți](../neon_module/REPORT.md) | VERIFIED, trei metode de calcul fără F. Acțiunea factorului A/D pe 16 poziții costă 24.276 T dus și întors la 888 Q, cu maximum trei coeficienți A simultan. | Acțiunea multiplicativă nu aduce termenul dependent de prefixul deja consumat. Prețul omite și transportul cofactorului. |

Cele opt analize au fost reluate individual cu [member_replay.py](member_replay.py), care scrie rezultatele noi separat și verifică egalitatea câmpurilor deterministe. [Dovezile comune](../receipts/bind_all.json) includ rezultatul (N,A) în ordinea arhivei, perechea (u,v) în două formate și starea finală cu cofactor. Aceste verificări compară ieșirile declarate pe aceleași date. Nu certifică un circuit integrat.

### Legătura celor două celule Astra cu recurența compactă

[Implementare](two.py) · [Recipisă](../receipts/two.json)

Prima celulă produce un ordin între 0 și 2. A doua se activează doar dacă prima a ajuns la 2. Distingem gradul prin datele returnate. Dacă a doua celulă a produs un salt, compunem fracțiile prin matricea primei celule. Pentru gradul cumulat 2 și prima celulă completă, cele două discrepanțe inițiale din al doilea bloc sunt nule. Transferul de la discrepanța locală la cea globală înmulțește seria cu D/A=1+v₁z+O(z²). Următoarele două poziții devin h₂ și w₂+v₁h₂. La gradul cumulat 3 rămâne doar o pereche (0,w₂), neschimbată de același factor. Aceasta închide cazurile în care a doua celulă nu poate avansa până la 4.

Pe cele 102.414 probe locale, numerele la gradele 0,1,2,3,4 au fost 0, 14, 9, 41, 102.350. Pe cele 664 dirijate au fost 408, 32, 25, 24, 175. Din perechea finală am reconstruit independent cele opt cuvinte livrate de circuit. Inversa pe porți a refăcut toate datele. Am verificat 231.719.344 de perechi semn HMR–intrare. Controlul continuării și calculul din interiorul recurenței compacte rămân clasice.

## 2. O reprezentare intermediară reversibilă în 70 de cuvinte

[Cod](exchange.py) · [Dovezi](../receipts/exchange.json) · [Varianta cu citiri simultane](blocks.py)

Luăm două grade normale m și m+t, cu t>0. Scriem E=H+z^(2t)T, unde H conține exact 2t coeficienți. Din (1) rezultă

    V = (A T + ⌊A H / z^(2t)⌋) / D mod z^(70−2m−2t).        (2)

Paranteza cu parte întreagă elimină coeficienții mici. Într-un registru actualizat distructiv, H și D ar fi deja suprascrise la momentul formării noului A. A le solicita simultan cu întreaga pereche nouă și cu vechea coadă impune o condiție de rang. Pentru t=5 și m=18 avem 46 de cuvinte ale perechii noi, 34 ale vechiului E și 18 ale vechiului D fără constanta 1. Pe 2.048 de stări valide am măsurat rang afin binar 1.176 din 1.176. Rezultă o limită pentru citirea simultană prin aplicații afine fixe. [Matricea identificată prin amprentă](../receipts/blocks.json).

### Schimbarea coordonatelor

Notăm s=ord H, p=t−s−1, K=2t−s=t+p+1. Primul avans are lungimea s+1, deci p≥0. Definim U=u/z^s și X=H/z^s. Din AH=u modulo z^(2t) avem

    X₀ = U₀ ≠ 0,         grad U ≤ p,          A X = U mod z^K.

Când 2p≤m păstrăm D și întregul E. Doar cele m poziții din Q sunt înlocuite prin următoarele trei fragmente. Intervalele sunt semi-deschise.

    Q[0:p]     |     U[1:p+1]     |     A[K:m+s+2]
       p                   p                m−2p

La m=18, t=5, s=0 rezultă Q₀…Q₃, U₁…U₄ și A₁₀…A₁₉. Întreaga stare rămâne în 70 de cuvinte. Dimensiunile ramurii sunt date. Pentru starea codificată am verificat un rang afin de 840 pe un eșantion de 2.048 de rânduri. Acest rang nu taxează decodarea.

**Inversa explicită.** Din H extragem X₀ și restabilim termenul U₀. Apoi

1. A mod z^K = U/X mod z^K. Acest prefix și segmentul păstrat dau A mod z^(m+s+2).
2. v = (A+z^(s+2)Q U)/D mod z^(t+1). Pentru această trunchiere sunt necesari exact primii p coeficienți ai lui Q, deoarece t+1−(s+2)=p.
3. Q = ((A+Dv)/z^(s+2))/U mod z^m. Numărătorul se anulează în primele s+2 poziții și toți ceilalți coeficienți necesari au fost deja obținuți.
4. Dacă sunt necesare ultimele p poziții din A, se obțin din Dv+z^(s+2)Q U.

Toate împărțirile folosesc D₀=1 ori X₀=U₀≠0. Formula rămâne valabilă când Q₀, coeficientul de vârf din D sau cel din A este zero. Nu se presupune că D și U sunt coprime. Identitatea recuperează Q complet, deci reprezentarea e injectivă pe ramura precizată.

**Tăieturi mici și salturi lungi.** Între două praguri succesive distanța este cel mult cinci. Primul grad normal nou depășește pragul anterior. Rezultă p≤4. Dacă 2p>m, desprindem doar primul salt, pentru care p=0. Gradul obținut este cel puțin 19. Restul intervalului satisface condiția. Au existat 83 de astfel de separări în setul dirijat. Dacă nu se avansează, starea rămâne intactă.

**Retur.** De la perechea terminală, ultimul grad rezultă din ultima poziție nenulă din numitor și cofactor. Desfacem doar prefixul până la pragul anterior prin inversa [recurenței de bază](DERIVARE.md), fără a atinge coada lungă. Astfel reapar m,D,Q,H. Regenerăm coordonatele intermediare, înmulțim V cu D, adăugăm termenul cu H și împărțim prin A pentru a reface T. Niciun salt nu este preluat din tur. Am comparat amprentele inițiale și finale cu cele ale recurenței simple pe ambele loturi. Totuși testul Python păstrează temporare, inclusiv tablourile decodate. Nici prepararea reversibilă a celor m poziții, nici selecția coerentă a lui t nu sunt gratuite.

## 3. Transfer fizic către blocul următor

[Citirea](opening.py) · [Circuitul compus](bridge.py) · [Dovezi](../receipts/bridge.json)

Considerăm ramura m=18, t=5, s=0. În această secțiune X înseamnă numai cele cinci poziții mici ale lui H. Scriem H=X+z⁵Y și A=P+z⁵J+z¹⁰K₀. Blocurile P,X,Y,J au câte cinci coeficienți, P₀=1. Pentru transferul primelor opt cuvinte sunt necesare numai cele opt poziții mici din K₀, deja prezente în codul intermediar.

Din A H=U modulo z¹⁰ și grad U<5 obținem

    P = U/X mod z⁵,
    J = (P Y + ⌊P X/z⁵⌋)/X mod z⁵.

Citirea înlocuiește U₁…U₄ prin P₁…P₄ și Y prin J. În ramura activă X₀≠0. Pe ramura inactivă înlocuim intern diagonala cu 1 și anulăm termenii nediagonali. Inclusiv când X₀ este nul, circuitul dezactivat păstrează toate datele. Eticheta c este un bit furnizat, păstrat exact. El intră în vârful de 883 Q. Nu includem în preț calcularea lui c.

**Termenul care traversează granița.** Partea mare din A H se descompune exact în

    ⌊A H/z¹⁰⌋ = K₀ H + J Y + ⌊P Y/z⁵⌋ + ⌊J X/z⁵⌋.

Formula provine din înmulțirea blocurilor. Produsul P X are grad cel mult opt. Problema este produsul J Y, deoarece J și Y se află pe aceleași cinci poziții la momente diferite.

Împrumutăm cele cinci cuvinte ocupate W=(D₁,…,D₅). După citirea lui J, înmulțim în loc primele opt poziții ale lui T cu A, adăugăm partea mare din J X și înlocuim W prin W+J. Revenim la Y și adăugăm (W+J)Y, K₀ H și partea mare din P Y. Refacem J, restaurăm W și revenim la Y. Adunăm W Y. Cele două contribuții dependente de vechiul W se anulează în caracteristica doi și rămâne J Y. Restaurăm U și împărțim prin D. Sensul invers respectă ordinea inversă a transformărilor. Funcția de referință din test folosește pași individuali pe un prefix de 18 cuvinte, fără descompunerea pe blocuri.

| Operații din circuit | VERIFIED T pe sens |
|---|---:|
| P în locul lui U, apoi restaurare | 972 |
| Patru schimburi Y ↔ J | 6.240 |
| Înmulțire prin A și împărțire prin D | 1.836 |
| Părțile mari din J X și P Y | 864 |
| Cele două produse cu W împrumutat | 972 |
| Produs K₀ H | 810 |
| Factorii de scalare controlați și ștergerea lor | 156 |
| **Total** | **11.850** |

**VERIFIED.** 883 Q includ 840 de fire de date, c și temporarele. Sunt active 37 de porturi de câte 12 biți din date. În fiecare sens sunt 2.736 HMR. Pe cele 103.078 de cazuri rezultă 564.042.816 verificări de semn. Am verificat și ieșirea, faza externă intercalată între cele două sensuri și valoarea firelor după întoarcere. Din cele 102.400 de cazuri ponderate trec nemodificate 38 cu m=17, 19 cu m=18 și E₀=0 și 100 cu avans sub cinci și E₀≠0. Toate aceste intrări necesită tratare separată în solverul complet. Același circuit are 14 activări istorice și 155 dirijate.

Cei opt coeficienți actualizați sunt suficienți pentru a decide și calcula prefixul blocului următor până la pragul 27. Celelalte 16 poziții ale lui T sunt încă în vechea reprezentare. Mai sunt necesare un circuit pentru schimbarea coordonatelor inițiale, o metodă de a aduce numitorul și cofactorul la gradul 23, actualizarea cozii îndepărtate și controlul ramurilor. Nu revendicăm o trecere cuantică între două stări complete de grad 18 și 23.

## 4. Ce permite scorul

[Model de preț](price2.py) · [Partiții fixe](blocks.py) · [Înlocuirea costului](reprice.py) · [Enumerare independentă](frontier.py)

Lucrăm cu lățimea fizică q și R₀=1,1912604648115832. Toate prețurile globale de mai jos sunt **PROJECTED**, cu ipoteza zero erori. La q=889, contribuția fixată este 132.891,804150 T pentru S3 și scanare, 62.220 T pentru copilul stâng, 28.392 T pentru cofactor și 4.284 T pentru formarea lui E. Nu mai adăugăm îmbinarea de 11.340 T acolo unde algoritmul produce părintele. Acordăm gratuit exportul din cofactor în numărătorul cerut de interfața veche. Bugetul rămas pentru ambele sensuri este

    C(g) = 10⁹ g / (R₀ q²) − 132.891,804150 − 94.896.

La g=300 rezultă C=90.860,054 T, iar la g=290 rezultă C=80.238,459 T. Dacă soluția livrează doar copilul drept, scădem îmbinarea din aceste două limite. La alte lățimi am recalculat prețul copilului stâng în modelul anterior.

**Tariful analizat.** Pentru l coeficienți și un multiplicator unitar de grad d se taxează separat partea strict triunghiulară prin J(l,d)=l−2+min(l−1,d) produse la l≥2 și d>0, zero altfel. Este tariful de rang pentru date și controale generice independente, explicat în [analiza de îmbinare](../astra_join/REPORT.md). Nu presupunem realizabilitate cu scriere în loc la acest preț. Taxăm 42 T pe produs în fiecare sens. La un salt i→j dintr-un bloc cu capăt b taxăm J(2(b−j),i)+J(2(b−j),j). După un bloc care a avansat de la a la k, cu b<35, mai taxăm J(70−2k,a)+J(70−2k,k) pentru întreaga coadă. La b=35 prefixul cuprinde deja tot restul. Pe un traseu complet, actualizarea celor doi polinomi costă separat Σ(2i−1)=867 produse pe sens pentru i=18…34 și schimbările de scară încă 17+34=51.

**Două convenții diferite.** Media după profilul gradelor omite gratuit operațiile aferente pozițiilor inaccesibile pe fiecare intrare. Ea este un experiment aritmetic. Într-un circuit coerent, un control cu valoarea zero nu scutește automat costul unei porți. Al doilea calcul taxează traseul normal complet. Nici acesta nu include toate costurile rutării sau ale celorlalte ramuri. Nu este o limită generală pentru alte familii de circuite.

| Model PROJECTED | Fără înlocuire | Credit scos integral | Circuit măsurat | Total nou pe partea variabilă | Scor nou ipotetic |
|---|---:|---:|---:|---:|---:|
| Medie după profil | 80.259,565 T | 7.140,308 T | 23.700 T | 96.819,257 T | 305,610 B |
| Traseu normal | 102.228 T | 7.140 T | 23.700 T | 118.788 T | 326,294 B |

Am scăzut întregul preț al primei cozi chiar dacă am construit doar primele opt poziții și doar ramura ordinară. Transferul folosește deja operațiile de citire. Adăugarea celorlalte 4.404 T separat ar dubla costuri. [Recipisă](../receipts/reprice.json).

### Enumerarea tuturor împărțirilor

**VERIFIED, calcul combinatoric.** Pentru 17 avansuri unitare sunt 16 granițe interne, deci 65.536 de partiții. Pentru o partiție cu b blocuri se taxează 17−b actualizări interne de coadă și b−1 actualizări la granițele blocurilor. În orice partiție sunt 16 perechi de operații triunghiulare. Când permitem gratuit k astfel de perechi, pentru o partiție fixă este optim să scoatem cele mai scumpe k. Am enumerat toate partițiile și am comparat lățimile 889…1.150. Modelul alege 889 Q pentru toate valorile k. Cu k=0 există zece partiții optime pe traseul normal. Una este și cea testată pe profilurile reale.

| Perechi acordate gratuit | Cost minim rămas, PROJECTED | Scor ipotetic, PROJECTED |
|---:|---:|---:|
| 0 | 102.228 T | 310,703 B |
| 1 | 95.088 T | 303,981 B |
| 2 | 89.544 T | 298,761 B |
| 5 | 81.648 T | 291,327 B |
| 6 | 80.136 T | 289,904 B |

Perechile gratuite sunt ipoteze de calcul. Prima trecere sub 290 B ar lăsa numai 102,459 T pentru toate omisiunile. [Toate cele 17 rânduri](../receipts/frontier.json).

**Consecința pentru proiectare.** În modelul de bază sunt 1.217 produse pe sens, dintre care 918 țin de cele două rânduri polinomiale și de frontiere, iar 299 de transport. La 300 B rămâne loc pentru cel mult 163 de produse de transport. La 290 B rămân 37. Câștigul minim cerut este de 136, respectiv 262 de produse pe sens, înainte de costuri suplimentare. Un obiectiv concret este găsirea unei descompuneri comune pentru actualizarea rândului și acțiunea lui în (2), incluzând termenul cu H și întoarcerea. Pentru evaluare avem nevoie și de programul de scriere și de ștergere.

## 5. Limite de utilizare

Am evaluat exclusiv instanța structurată DQI. Lucrăm cu intrări pe promisiunea de grad. Acoperirea loturilor nu reprezintă o enumerare a tuturor intrărilor. Cele 65.536 de cazuri exhaustive sunt partiții ale unui model de cost, fără semnificație statistică pentru rata de eroare. Nu există un circuit complet cu control coerent, cost net verificat sau vârf global măsurat. Nu se trece la build.
