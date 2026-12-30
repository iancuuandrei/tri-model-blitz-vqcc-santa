<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra Wires · Transferul a opt cuvinte cu un singur produs pentru cap

**Verdict.** Se păstrează #76 la **306,231705418 B**, 889 Q și 325.266,923695 T taxate. Noua operație fizică economisește **2.988 T pe sens** pe contractul identic al punții precedente. Vârful local crește de la 883 la 889 Q. Nu avem o economie globală verificată. Chiar și proiecția favorabilă pentru intrarea compactă rămâne la **305,404034 B**, cu 5.739,946 T peste bugetul de 300 B. Fără build.

Domeniul este exclusiv instanța structurată DQI, RS[4095,4025,71] peste GF(4096), cu cel mult 35 de erori nenule în poziții distincte. Toate verificările sunt locale.

## Rezultate pe porți · VERIFIED

| Contract | T dus | T întors | Vârf local Q | HMR pe sens | Semne HMR verificate, ambele sensuri |
|---|---:|---:|---:|---:|---:|
| Aceleași intrări și ieșiri ca în bridge.py din runda 02 | 8.862 | 8.862 | 889 | 1.860 | 383.450.160 |
| Din perechea compactă la prefixul lui A și opt cuvinte noi | 9.576 | 9.576 | 889 | 1.932 | 398.293.392 |

Prima cale include două schimburi Y↔J pe sens, față de patru în experimentul de 11.850 T. Deschiderea și închiderea costă câte 2.202 T. A doua cale construiește direct coeficienții din u,v și Q, cu 5.118 T pe sens. Ambele includ același transfer de **4.458 T**. Sunt două contracte alternative testate pe aceleași date.

La toate cele 103.078 de intrări am comparat biții celor 70 de cuvinte și bitul c în punctele de joncțiune, la ieșire și după întoarcere. Au fost zero erori de valoare, de fază externă sau de semn HMR și zero temporare murdare. Cel mult 12 rezultate HMR erau simultan neplătite. Cele 889 de fire includ 840 de date, c, trei cuvinte curate pentru prefixul lui Y și un cuvânt de mască. Prepararea separată atinge 883 Q. Momentele de vârf nu se suprapun.

| Lot | Intrări | Active | Alt m | m=18, E₀=0 | m=18, E₀≠0, avans sub 5 |
|---|---:|---:|---:|---:|---:|
| Ponderat wₖ² | 102.400 | 102.243 | 38 | 19 | 100 |
| Istoric | 14 | 14 | 0 | 0 | 0 |
| Dirijat | 664 | 155 | 379 | 39 | 91 |
| Total | 103.078 | 102.412 | 417 | 58 | 191 |

Pe cele 666 de intrări dezactivate circuitul execută toate porțile și conservă starea. Costul este integral. Aceste intrări cer alte operații în rezolvarea completă. Orice traseu intern care atinge gradul 23 pornind de la 18 cu E₀≠0 este acceptat, inclusiv cu salturi interioare. Bitul c și alinierea sunt furnizate. Amprentele intrării, ieșirii și selecției pentru cele 37 de porturi istorice coincid în toate cele trei loturi cu recipisa punții precedente. Referința pentru cele opt poziții folosește pași normalizați succesivi pe 18 poziții din E. Restul de 16 cuvinte de coadă continuă să reprezinte T vechi.

## Reprezentarea cu coeficienții lui A

Lucrez în caracteristica doi. Intervalele sunt semi-deschise și coeficienții sunt în ordinea crescătoare a puterilor lui z. La trecerea de la gradul m la m+t notez E=H+z^(2t)T și s=ord H. Pun x=t−s, p=x−1, b=min(m,p), K=t+x, u=z^s U și H=z^s(X+z^x Y). Lungimile lui X,U sunt x, iar Y are t cuvinte. Din A=Dv+z^(s+2)QU, AH=u modulo z^(2t) și A₀=D₀=v₀=1 rezultă

    U = A X mod z^x,                         X₀ = U₀ ≠ 0
    Y = ⌊A X / z^x⌋ / A mod z^t
    D V = A T + ⌊A (X + z^x Y) / z^K⌋.

Pornesc de la perechea compactă u,v cu termenul constant al lui v implicit. Păstrez, în această ordine,

    D[1:] | Q[:b] | A[1:t+1+m−b] | s zerouri | X | T.

Sunt m+b+t+m−b+s+x+70−2m−2t=70 de cuvinte. Se recuperează U din X și prefixul lui A. Calculul lui v=(A+z^(s+2)QU)/D modulo z^(t+1) cere cel mult b termeni din Q. Dacă m>b atunci ultimul termen disponibil din A este A_(m+s+1). Se recuperează integral Q prin împărțirea lui (A+Dv)/z^(s+2) prin U modulo z^m. Când m=b avem deja întregul Q. Se reconstruiește partea lipsă a lui A înainte de calculul lui Y. Acest detaliu permite m<2p, inclusiv m=0, fără desfacerea primului salt. Nici Q₀ și nici coeficienții de vârf nu sunt divizori. Pentru trecerea inversă a cozii se folosește aceeași parte mare din produs și se împarte prin A. Pe o ramură fără avans reprezentarea rămâne intactă.

## Prepararea fizică la m=18, t=5, s=0

Intrarea ocupă D[1:19], Q[:4], v[1:6], Q[4:18], u[:5], T[:24]. Este necesară perechea compactă de grad 5, de pildă în convenția din compact.py, precum și un bit de ramură c. Valorile acestei perechi pentru teste provin din u=AH mod z^5 și v=(A+z²Qu)/D mod z^6, folosind numai rezultatul de referință pe cap. Circuitul nu citește A, H sau acei operanzi de referință. Produce A₁…A₁₉ și X în locul lui v[1:6], Q[4:18] și u.

1. Înmulțesc în loc Q[4:18] cu u, trunchiat la 14 coeficienți. Diagonala este u₀ dacă c=1, respectiv 1 altfel. Într-o împărțire recursivă la poziția i, numai ultimele min(i,4) surse și primele min(14−i,4) destinații se pot influența la nivelul de sus. Aceeași regulă se aplică recursiv. Algoritmul caută minimul acestei familii de tăieturi. Nu acordă tariful de rang al unui produs în afara locului.
2. Cât timp v este intact adun termenii din Dv de la 6 la 19 în Q[4:18]. Formez apoi coeficienții de la 1 la 5 ai lui Dv în v[1:6].
3. Produsul complet Q[:4]u are opt coeficienți. O singură interpolare îi scrie direct în v[2:6] și Q[4:8]. Partea mică și transportul în partea mare sunt două ieșiri ale acelorași opt înmulțiri de câmp. Acum avem A₁…A₁₉ în ordine. Niciun coeficient vechi din Q[4:18] nu mai este citit.
4. Împart u prin A modulo z⁵ pe loc pentru a obține X. Conversia inversă reface u înainte de a avea nevoie de el. Dinspre reprezentarea precedentă, rutina opening.run produce exact aceleași 70 de cuvinte la mijloc, inclusiv pe toate intrările dezactivate aliniate în test.

## Un singur produs pentru întregul cap

Scriu [f]ᵢ pentru un coeficient și M(a,b,k,n) pentru cei n coeficienți ai produsului ab începând la k. Notez L=Y[:3], R=Y[3:5] și W=(D₁₇,D₁₈), două cuvinte deja ocupate. Operațiile asupra lui W au loc după sau înaintea acțiunii lui D, niciodată simultan cu ea.

1. Aplic A lui T[:8] în ramura activă. Aloc trei cuvinte curate pentru L. Înlocuiesc W prin AW mod z². Adun M(A,X,5,5) în cele cinci poziții și împart întregul grup prin A modulo z⁵. Rezultatul este (L,R+W), întrucât A⁻¹z³(AW mod z²)=z³W mod z⁵.
2. Adun controlat M(A,X+z⁵L+z⁸(R+W),10,8) în țintă. Sunt 17 produse controlate. Aceleași coloane de interpolare însumează KH, JY și părțile mari ale lui PY și JX în notația punții precedente. A rămâne vizibil în timpul întregii operații.
3. Restaurez W fără a recalcula primele trei cuvinte. Înmulțesc R+W prin A modulo z², adun M(A,X+z⁵L,8,2), apoi împart prin A modulo z². Identitatea [A(X+z⁵Y)]₈,₉=0 garantează că s-a refăcut W. Adun controlat M(A,W,2,8), adică exact contribuția lui z⁸W din pasul precedent. În caracteristica doi aceasta se anulează.
4. Șterg L în ordine descrescătoare prin HMR. Pentru fiecare i, semnul se reface din Yᵢ=Σⱼ A_(5+i−j) Hⱼ cu 0≤j<5+i. La plată toate aceste fire încă există. Se plătesc explicit produsele de biți prin CZ condiționate de rezultatul măsurării. Simularea verifică separat fiecare semn pe fiecare intrare. Împart ținta prin D. La retur înmulțesc întâi prin D, repet aceeași adunare și împart prin A.

Calculul temporarelor din pașii 1 și 3 este necondiționat și se anulează inclusiv pe intrări arbitrare cu c=0. Nu depinde de inversabilitatea vreunui pivot de date. Toate scrierile persistente sunt controlate. Pozițiile 8…23 ale lui T rămân intacte. Numărul de porți este același pentru toate intrările. Faza liniară externă de probă se aplică după tur pe fiecare al șaptelea bit, inclusiv pe c. Verificarea HMR folosește fiecare coeficient al fazei de măsurare, independent de această probă.

## Cost și extindere

**VERIFIED, detaliu pe sens.** În prepararea din perechea compactă, înmulțirea trunchiată a celor 14 cuvinte costă 2.478 T, din 14 scalări de 42 T și 35 de produse controlate de 54 T. Formarea și ștergerea scalarilor cer 156 T. Partea mare din Dv costă 972 T, cea mică 432 T, termenii liniari controlați din D încă 216 T. Produsul comun Q[:4]u costă 432 T și conversia u→X încă 432 T. Totalul este 5.118 T.

În transfer, aplicarea lui A și împărțirea prin D costă câte 918 T. Pregătirea celor două cuvinte din D costă 42 T, produsul cu X costă 378 T și rezolvarea pentru Y costă 336 T. Produsul întregului cap costă 918 T, restaurarea cuvintelor împrumutate 462 T și anularea contribuției lor 486 T. Ștergerea prin HMR a prefixului lui Y nu adaugă T. Rezultă 29 de produse de 42 T și 60 de produse controlate de 54 T, în total 4.458 T.

**VERIFIED pe cuvinte.** Am parcurs pragurile 23, 27, 30, 32, 34, 35 începând de la ultima tăietură de cel mult 18. Pe loturile ponderat și istoric au fost 396.083 de avansuri, dintre care 180 cu întârziere inițială. Pe cele 664 de intrări dirijate au fost 1.276 de avansuri, 281 cu întârziere, t maxim 35 și s maxim 34. Toate cele 83 de avansuri dirijate cu m<2p au folosit aceeași formulă, fără divizarea blocului. Am inversat local codarea și coada pentru fiecare avans. Am verificat apoi refacerea punctului de plecare din starea terminală prin inversa normalizată din sweep.py, fără istoric. Cofactorul B în acest traseu provine din parcurgerea de referință a capului. Nu s-a construit seria Fᵣ.

SHA-256 pentru starea terminală canonică (D,Q) cu umplere în 70 de cuvinte, pe cazuri, uint16 little endian, coincide cu reperul sweep în ambele teste.

- Cele 102.414 cazuri locale au `4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174`.
- Cele 664 dirijate au `eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852`.

**PROJECTED, familie delimitată.** Pentru l cuvinte curate la începutul lui Y și r=t−l ocupate la final, înlocuiesc cele două cuvinte W prin r și puterea 3 prin l. Se aplică A lui W modulo z^r. Produsul pentru întregul cap folosește X și cele t cuvinte noi, iar anularea erorii folosește M(A,W,r,n). Pentru r>0 refacerea lui W folosește M(A,X+z^x L,x+l,r). Dacă r=0 dispar toate operațiile asupra lui W. Pentru s>0 trebuie să fie disponibile și cele K+n−1 poziții neconstante cerute din A, până la gradul efectiv. Cele care depășesc prefixul codificat necesită decodare. Nu există un test pe porți pentru aceste alte dimensiuni.

Pe calea normală s=0, S(k) este costul în produse al împărțirii triunghiulare recursive din acest model. S(0)=S(1)=0, iar S(k)=k−1+minᵢ(S(i)+S(k−i)) pentru 1≤i<k. Pentru r>0 se plătesc 2(2t−1)+S(t)+3S(r) produse simple și 2S(n)+(2t+n−1)+(r+n−1) controlate. Pentru r=0 rămân 2t−1+S(t), respectiv 2S(n)+2t+n−1. Cu o mască întreagă la fiecare evaluare, vârful transferului este 841+12(l+1).

Pentru t=5 și n=8, enumerarea celor șase valori l=0…5 dă 5.502, 5.070, 4.764, 4.458, 4.278 și 3.468 T pe sens în model. Ultimele două ar cere local 901 și 913 Q. La 889 Q minimul în această familie este realizat de circuitul măsurat. Enumerarea privește exclusiv o împărțire în prefix curat și sufix ocupat, cu operațiile anterioare fixate. Nu se deduce o limită generală pentru alte circuite.

| Praguri succesive | t | n | Preparare T pe sens | Transfer T pe sens | Statut |
|---|---:|---:|---:|---:|---|
| 18→23→27 | 5 | 8 | 5.118 | 4.458 | VERIFIED |
| 23→27→30 | 4 | 6 | 5.808 | 3.012 | PROJECTED |
| 27→30→32 | 3 | 4 | 6.066 | 1.362 | PROJECTED |
| 30→32→34 | 2 | 4 | 5.082 | 1.086 | PROJECTED |
| 32→34→35 | 2 | 2 | 5.406 | 546 | PROJECTED |

Suma de 75.888 T în ambele sensuri acoperă exclusiv cele cinci preparări și prefixele imediat următoare, fiecare pornind cu intrarea cerută. Lipsesc obținerea perechilor compacte, transportul dintre reprezentări și pasul final. La fiecare prag, restul cozii și cofactorul adiacent trebuie să fie gata când sunt folosite.

## Diferența față de obiectiv · PROJECTED

La 889 Q păstrez în afara înlocuirii 62.220 T pentru etapa stângă, 28.392 T pentru Q, 4.284 T pentru formarea lui E și 132.891,804150 T pentru S3 și scanare. Presupun gratuit exportul Q→N. Conform funcțiilor budget3 și whole3, pragurile stricte ale părții variabile sunt 90.860,054259 T pentru 300 B și 80.238,458979 T pentru 290 B. Modelul normal anterior costă 102.228 T și depășește cele două praguri cu echivalentul a cel puțin 136 și 262 de produse pe sens.

- Pe contractul istoric scad toate cele 7.140 T rezervate primei cozi și adaug 2×8.862 T. Rezultă 112.812 T și 320,667278 B. Am creditat aici toate cele 24 de cuvinte pentru o operație care livrează opt.
- Pentru intrarea compactă scad în plus toate cele 17.640 T rezervate rândurilor și scalărilor de la 18 la 22, inclusiv operații pe care circuitul încă nu le face. Adaug o singură dată 2×9.576 T. Rezultă 96.600 T și 305,404034 B. Rămân de eliminat strict mai mult decât diferențele față de prag, de aproximativ 5.739,946 T pentru 300 B și 16.361,541 T pentru 290 B. La 42 T pe produs în fiecare sens înseamnă cel puțin **69**, respectiv **195** de produse pe sens.

Aceste calcule sunt ipoteze de înlocuire în tariful anterior. Cele două variante și suma izolată de 75.888 T nu se adună. Lipsesc circuitul care produce u,v din cap, controlul ramurilor și ștergerea lui, A₂₀…A₂₃, B complet, cele 16 cuvinte rămase, tratarea salturilor, legarea de pasul următor și exportul final. Costurile excepțiilor dincolo de trecerea identică, lățimea globală și economia netă rămân necunoscute.

## Reproducere

În directorul astra_wires, cu mediul CPU cerut de BRIEF.md, comanda este `python -I -B ..\guard.py check.py`. Fișierele receipt.json și handoff.json sunt rescrise determinist. Recipisa păstrează amprentele loturilor, amprentele stărilor întregi pe porturi, selecțiile și operațiile pe sens. Timpul și memoria apar numai în consola de rulare. Datele anterioare sunt citite prin joint.py. Biblioteca de porți provine din pivot.py și chart.py ale primei runde, iar operațiile de control, deschiderea și referința scurtă provin din unit.py, opening.py și bridge.py ale rundei a doua. Niciun verificator oficial nu a fost rulat.
