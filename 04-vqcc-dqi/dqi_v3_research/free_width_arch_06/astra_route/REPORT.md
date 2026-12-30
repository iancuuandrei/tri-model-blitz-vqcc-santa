<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_route · Ferestre H cu origini locale

**Verdict · fără build.** Am verificat două traversări complete pe cuvinte. Pentru ruta H cu prețul cel mai mic, numărul de multiplicatori recuperați pe calea unitară scade la 41, cu cel mult 13 într-un nod. Refacerea separată a transferurilor și a proiecțiilor depășește bugetul chiar într-o relaxare a modelului. Rămâne certificat doar #76, 306,231705418 B.

## Schimbarea de arbore

Un nod (i,k,b] consumă mai întâi (i,k], transformă cele 2(b−k) cuvinte următoare, apoi consumă (k,b]. Toate cele 34 de tăieturi sunt prezente. Nodurile necomasate ale primei rute sunt

    (0,5,14)  (5,9,14)  (0,14,35)  (14,19,24)  (14,24,35)  (24,29,35).

Ruta cu prefix închis la 7 înlocuiește primele două prin (0,7,14) și (7,10,14). În rest, (i,i+1,b] actualizează fereastra chiar la pivot. Lista exactă și prețurile sunt în [receipt.json](receipt.json). După transformarea de la tăietura 13 stările coincid, deci am executat partea comună 14…35 o singură dată pe fiecare lot, inclusiv la întoarcere. Nu am însumat probele comune.

### Un singur pas fără istoric

Fie d,q rândurile vechi, A=f d+z²q, a=A₀, u=1/a, H=x+zy+z²T, R=a e. Pentru un pas reușit, f=a²(x+zy). Din e=dH+z²q e² rezultă

    R = u A + z²(a d)T + z²(u q)(R²+1),    R₀=1,   R₁=u A₁.
    H′[2j−2:2j] = T[2j−2:2j] + (x,y)Rⱼ²,   j=1…b−k.

Rⱼ citește din T doar până la j−2. La dus putem calcula mai întâi R și injecta toate perechile. La retur refacem T în ordine crescătoare. În origine folosim direct f Hⱼ². La dus folosim x,y,q înainte să le suprascriem. La retur le refacem din A,d. Formula reduce produsele în modelul aritmetic. Păstrarea operanzilor în timpul actualizării lui A rămâne de implementat pe fire.

### Ferestre lungi și salturi

Fie l≤i gradul real la intrare, m≤k gradul după stânga, t=m−l, s=2(k−m), r=b−k. La m≤i, nodul H→H lasă datele pe loc. Altfel, D,Q sunt rândurile de la l și (F,z²V) prima linie a transferului spre A,B. Cu X=X_m, folosim

    H_l + FV/A² = z^(2t) X + z^(4t+2) DQ X².
    H_m = X + z² AB X².

Adunăm [FV/A²]_(2t+s,2r) la fereastra neatinsă. Atașăm cele s cuvinte rămase în stânga. Rezolvăm triunghiular Y=X+z^(2t+2) DQ X², apoi formăm H_m. Returul inversează cele două operații și adună aceeași fereastră. Primele s cuvinte rămân intacte deoarece ord X≥s/2. Termenul cu DQ nu poate fi omis în general când r>t+1. Pentru X→X, opțiune evaluată separat, deplasarea este V/(D A).

Recuperarea pornește numai din A,B. Pentru h=1+ord B, d=B/z^(h−1), f=A/d mod z^(h+1), q=(A+fd)/z^(h+1). Acumulatorul pornit din (1,0) devine (F f+z^(h+1)V,z^(h−1)F). Coborâm până la grad ≤i. Pe calea unitară, p=2 max(0,r−t−1) coeficienți din D,Q ajung. La fiecare pas invers se pierd două poziții, deci citesc cel mult 2t+p coeficienți din fiecare rând pentru recuperare, limitați și de lungimea rândului. La i=0, F=A și D=1, Q=0. Ajung t−1 pași pentru V. Pentru proiecția H mai trebuie A[:t+r] și pentru ieșire A,B până la 2r−2. La o întrerupere folosesc perechea vie completă, fără acces la vechile S, f sau V.

## VERIFIED · cuvinte

[check.py](check.py) a refăcut pentru fiecare arbore amprentele arhivate ale ieșirii normalizate și intrarea integrală, pe 102.400 probe ponderate, 14 istorice și 664 dirijate. Zero diferențe. Banda a servit exclusiv comparațiilor. Am verificat separat identitatea pe 103.078 copii ocupate cu control zero. Acest control este o selecție clasică.

Pe lotul ponderat, prima rută a dat 3.177.503 pași unitari și 731 de salturi. Din cele 34×102.400 noduri, 2.573.858 au fost comasate la pivot, 614.449 au folosit transferul de grup și 293.293 au lăsat datele intacte. În 599.970 din transferuri a ajuns recuperarea scurtă, iar în 14.479 am folosit rândurile vii complete. Termenul cu DQ a modificat efectiv 173 de ferestre ponderate și 32 dirijate. Aceste frecvențe nu reduc factura statică.

La ieșire păstrăm λ=D₀, scalăm Dⱼ cu 1/λ pentru j≥1 și Qⱼ cu λ. Am verificat ambele înmulțiri pe toate loturile. Gradul se deduce din ieșire. Conversia directă densă ar cere 70 de produse pe sens plus inversa dacă lipsește. Nu am tarifat separat conversia, alegerea gradului sau S3 peste convenția de 6.084 T a capetelor.

## PROJECTED · cost și limită

Pentru fiecare interval și coordonată de intrare minimizăm suma copiilor și a nodului peste toate tăieturile și coordonatele copilului drept. La o frunză H și X coincid pe perechea consumată. Tariful păstrează rândurile simple, adică 85.110−2×17×213=77.868 T dus–întors. Cu capetele rezultă 83.952 T, deci rămân strict sub **45.591,229 T/sens** pentru toate nodurile. Un produs de câmp costă ipotetic 42 T. Pentru R păstrăm 84r la origine și 213 T pentru prima pereche la i>0. Pentru perechea X păstrăm 435 T. La X cu t=1 refolosim DA=AB. Folosim produse directe sau interpolare, împărțire recursivă sau inversa U=1/K=K U² urmată de produsul de mijloc. Inversele scalare suplimentare, copiile, spațiul și restaurările sunt gratuite în acest model optimist.

| Obiectiv pe drumul unitar | f recuperați, total / maxim | Perechi transformate | T model / sens, numai noduri |
|---|---:|---:|---:|
| Minim H, valori verificate | 41 / 13 | 128 | 76.647 |
| H cu prefix închis la 7 | 42 / 13 | 129 | 77.109 |
| Minim H/X, numai calcul de cost | 35 / 9 | 142 | 75.795 |
| H/X cu maxim 4 recuperări pe nod | 24 / 4 | 180 | 83.559 |
| Fără recuperări | 0 / 0 | 595 | 163.962 |
| Minim de perechi | 561 / 33 | 34 | 828.198 |

Doar recuperarea rândurilor și a continuanților în prima rută costă 5.166+12.432+9.450=27.048 T/sens. Vechea schemă ar fi refăcut 266 de multiplicatori pentru cele 14 legături prin aceeași metodă. Tariful ei publicat folosea în schimb o ipoteză de acces.

**Obstrucție limitată la module bilineare separate.** Reoptimizăm inclusiv H/X cu coeficienți independenți la porturile fiecărui produs, fără partajare între module. Gratuitățile includ acum și extragerea lui f, reacția DQ și scalările auxiliare din R. Numărăm cel puțin n produse pentru n ieșiri distincte ale convoluției de rând, g+2 la înmulțirea continuantului de grad g≥1 cu f și 2t la FV pentru t>1. Ieșirile au monomiale disjuncte. Același argument se aplică produselor AB și AB X² și cuvintelor noi din K U². În diviziunea recursivă, un bloc cu lungimi l,r și nucleu de grad d are cel puțin min(d,l+r−1) diagonale independente. În proiecția de mijloc, cele l+r−1 diagonale dau limita, realizabilă prin transpunerea înmulțirii. Păstrăm la R, peste prima pereche, doar r−1 ieșiri din (a d)T și 2(r−1) injecții.

Minimul relaxat este **48.864 T/sens**, adică 181.680 T frontal, cu 6.545,541 T peste prag. Dacă eliminăm doar prețul acumulării continuantului din această relaxare, minimul coboară la 41.865. Un algoritm care combină aceste produse cu recuperarea rândului rămâne deschis. Limita nu acoperă circuite generale sau partajarea între noduri.

### Recalculare fără suprapuneri

- **5→7.** Modelul R dă 3.735 T la 5 și 7.029 T la 7. Incrementul propriu este 7.029−3.735−1.485=1.809 T/sens. Echivalentul față de vechiul prefix de 4.281 este 1.263 T, fiindcă primii cinci au fost și ei modificați. Înlocuind integral cei 9.927 T măsurați și păstrând cele 14 ipoteze vechi obținem 174.786 T frontal, cu doar 348,459 T liberi.
- **Celelalte 14.** În ruta cu prefix închis scoatem o singură dată 32.508+6.384 T/sens. Introducem 77.109−3.543−14×213=70.584 T/sens, după excluderea ferestrelor prefixului și a pantelor deja plătite. Cu prefixul măsurat rezultă 243.966 T frontal. Cu ambele înlocuiri rezultă 238.170 T. Ruta H fără restricția de prefix se recalculează direct la 83.952+2×76.647=237.246 T.

**Lățime.** 71×12+1+12=865 Q lasă două cuvinte curate. La (0,14,35], materializarea separată din program a lui V și U=1/A cere 14+34 cuvinte suplimentare chiar reutilizând pachetul pentru U₀. Aceasta este cerința acelei implementări. Nu am construit programarea pe două cuvinte, porțile de control, salturile fizice, semnele HMR sau interfața terminală. Totalurile de porți și Q rămân nedeterminate (null) în [handoff.json](handoff.json). Reproducerea folosește exclusiv comanda protejată din brief.
