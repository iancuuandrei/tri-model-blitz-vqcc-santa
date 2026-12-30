<!-- SPDX-License-Identifier: Apache-2.0 -->
# H în loc și legătura cu primul F₃₅

**Verdict.** Am o transformare reversibilă constructivă în 70 de cuvinte și 36 de biți curați, inclusiv pentru salturi de ordin arbitrar. Produce direct (N₁,D), unde N₁=D Σ g/(X+x), sau exact (S₀…S₃₄,D) prin încă 147 de produse. Inversa citește numai ieșirea aleasă. **Programul este prea scump.** Numai cele 1225 de transferuri scalare ale coborârii costă 147.000 T pe sens. Nu îl recomand pentru build.

Rezultatul util pentru o altă implementare a lui H este un criteriu exact de grad. În coordonatele (N_w,D), fie P polinomul măștii celor 70 de momente și G reprezentantul de grad <4095 al lui P/w pe pozițiile nenule. Pentru orice d între 1 și 11, masca are grad binar ≤d dacă și numai dacă deg G≤2ᵈ−2. La ponderea (X³⁵+2)(X³⁵+4) a coordonatorului, **nicio paritate nenulă din cei 840 de biți de moment nu are grad ≤11**, chiar cu perechea și starea q² din primul nivel. La w=1 am gradul exact 1+⌊log₂(i+1)⌋ pentru o mască având ultimul moment Sᵢ. Pentru interfața standard (S₀…S₃₄,D), dacă i≥35 gradul exact este 2+⌊log₂(i−34)⌋.

[Demonstrații și program de fire](MATH.md) · [Construcția H](bridge.py) · [Martori](witness.py) · [Test](check.py) · [Rezultate](receipt.json) · [Predare](handoff.json)

## Contabilitate separată

| Operație | T dus | T retur | Vârf Q |
|---|---:|---:|---:|
| H până la N₁,D | 3.215.440 | 3.215.440 | 876 |
| Conversie suplimentară N₁ ↔ momente mici la D păstrat | 6.174 | 6.174 | 840 la acest pas |
| H standard complet | 3.221.614 | 3.221.614 | 876 |

**VERIFIED, domeniu local.** Programul fix pe cuvinte a verificat ambele reprezentări și restaurarea celor 70 de momente pe 323 de cazuri valide, inclusiv fiecare k de la 0 la 35, etichete consecutive mari și mici, ponderi Lagrange, toate salturile inițiale 1…35 și două familii cu D=X³⁵+t. Alte 37 de șiruri arbitrare au verificat inversarea programului în afara promisiunii. Zero erori. Vârful raportat de guard.py a fost 23.629.824 de octeți. Am verificat tensorii locali, toate cele 4096 de intrări ale inversului și ale produselor într-un singur registru, precum și rangurile de fază. H folosește zero măsurători. Nu am reluat H la nivel de bit pe 100.000 de intrări ponderate.

Principalul consum pe sens este de 1.801.800 T pentru cele trei ridicări la putere pe seriile normalizate, fără controalele care limitează trunchierea. Recompunerea produselor Q E costă 299.880 T numai pentru convoluții. Sumele complete pe categorii sunt în registrul JSON.

**PROJECTED, compunere.** La Q=876 și R₀=1,1912604648115832, plafonul exclusiv este 317.236,432078 T. Estimarea pentru H de mai sus rezultă din programul fix de macrooperații. Pentru interfața N₁ import o singură dată subtotalurile comunicate de coordonator pe 114 cazuri dirijate, 168.102 T SP sau 166.618 T AB. Rămân respectiv 149.134,432078 și 150.618,432078 T pentru o implementare alternativă a lui H în ambele sensuri și toate cele 32 de invocări ale selectorilor. Programul meu duce subtotalurile la 6.598.982 și 6.597.498 T **înainte de selectori**. Nu am reexecutat verificarea lui pe cohorta ponderată. Nu deduc că alte căi de calcul al locatorului ar depăși bugetul.

**CERTIFIED.** Nicio certificare nouă. Nu am accesat verificatorul sau KMB.

## Specificația de integrare

1. **Intrare.** 840 de fire în 70 de cuvinte de câte 12 biți în ordinea S₀…S₆₉. Firele 840…845 conțin indicele unui salt, iar 846…875 sunt temporare. La limita fiecărui cursor și la ieșire toate cele 36 sunt zero. Coloanele de perechi după Lower.walk() sunt N₃₄,D₃₄,…,N₀,D₀ cu termenul monic al lui D implicit. Permutarea fixă spre numărător citește firele cu indicii de cuvânt 68,66,…,0 și apoi 69,67,…,1.
2. **Interfața directă recomandată.** Apelez [rational din blocul coordonatorului](../chair/numerator.py) cu r=35, back=False și exact N₁[0:35] urmat de D[0:35] în ordinea crescătoare a puterilor. Ponderea este w=1. Greutățile de la fază rămân g=xe. Se păstrează măștile de fază pentru g, fără factorul AB(X). Aici AB(X) denumește produsul celor două polinoame din [ANCHORS](../chair/ANCHORS.md), independent de alegerea selectorului SP ori AB. Funcțiile toN și fromN din [numerator.cpp](../chair/numerator.cpp) implementează ponderea AB(X), deci nu se pot conecta fără adaptare la N₁. Formula de schimb este N_AB=(AB·N₁) mod D, cu inversă deoarece AB este nenul la toate rădăcinile, inclusiv zero. Această operație nu este necesară în fluxul ales și nu primește preț zero.
3. **Prima selecție și q².** La intrarea în selector, D rămâne intact, două cuvinte curate devin s,p în SP sau a,b în AB și mai rămân 12 biți. În AB aceștia permit p=ab. Pun q=X²+sX+p, C=D/q=qE+R₀+R₁X. [odd_even din R4](../../pair_council_04/astra_division/check.py) lasă R₀,R₁,E₀…E₃₀ pe vechile poziții d[2:] și eliberează d[0:2]. Împart N₁=qF+Y₀+Y₁X fără termen monic. Pentru U=uC(a), V=vC(b), avem Y₁=U+V și Y₀=bU+aV, inclusiv la zerouri. Convertorul R4 primește perechea și N[1],N[0]. În SP citesc ieșirea ca b,U,a,V, iar în AB ca a,b,V,U. Permutarea schimbă rolurile amplitudinilor. La r=35 se plătește ștergerea lui p în AB înainte de normalizare. Restul liniar furnizează C(a),C(b).
4. **Ieșire.** Fie γ=(u+v)X+bu+av. Din N₁=qN′+γC rezultă N′=F+γE+(u+v)R₁. Astfel primele 33 de cuvinte active devin N′, apoi b,v,a,u și C₀…C₃₂. În ordinea lanțului se pun N′,C înaintea perechilor. Nu se adaugă simultan contracțiile R4 și actualizările momentelor. Când k≤33, a=b=u=v=0 și N₁ este multiplu de X². Când k=34, a=u=0 și b este real. În cazul plin cele două rădăcini reale sunt simple. Nu presupun un minor inițial nenul sau lipsa rădăcinilor adiacente.
5. **Retur.** Aduc înapoi perechile în ordinea cerută de rational(...,back=True), care reface N₁,D și elimină perechea numai după recompunerea lui D. Reintercalez coeficienții în ordine descrescătoare și execut Lower.walk(True). Niciun coeficient salvat de la intrare nu e necesar.
6. **Interfața standard opțională.** Dacă se păstrează [square_chunk din R4](../../pair_council_04/chair/q2chain.py), apelez Lower.low pe pozițiile pare **înainte** de permutarea finală. Citesc indicii de cuvânt 0,2,…,68 pentru momente și 69,67,…,1 pentru D. La retur aplic întâi Lower.low(...,True). Subtotalurile de referință rămân 184.614 T SP și 182.794 T AB. Cele 6.174 T pe sens se adaugă conversiei H către N₁, o singură dată.

La r=35 analiza directă a blocului cu numărător dă 7.872/7.705 T SP și 7.785/7.911 T AB. Aceste valori înlocuiesc 8.394/8.731 și respectiv 8.307/8.853 T. Pentru control, termenii din formula charge a coordonatorului dau 175/171 produse în SP și 176/179 în AB, plus normalizările de 234 T și conversia de 288/289 sau 159 T. Economiile de 1.548 și 1.464 T pe primul nivel sunt deja conținute în diferența de subtotaluri. Nu sunt economii suplimentare ale lui H.

## Ce exclude demonstrația

| Fire disponibile pentru plata fazei | Fire încercate la ștergere simultană | Rang exact modulo gradul doi |
|---|---|---:|
| Momentele mici și D | S₃₅…S₆₉ | 408 din 420 |
| Momentele mici, perechea, R,E | S₃₅…S₆₉ | 420 din 420 |
| S₀…S₃₂, M₀,M₁, perechea, R,E | S₃₃…S₆₉ | 444 din 444 |
| N₁,D | S₀…S₆₉ | 804 din 840 |
| N_AB,D | S₀…S₆₉ | 840 din 840 |

Prima linie permite plata lui S₃₅ prin recurență și Z,CZ controlate clasic. Această posibilitate dispare după odd_even. Limita privește numai registrele indicate. Nu exclude operații cu T, ștergeri intercalate sau păstrarea unei stări auxiliare neliniare. Proba pentru N_AB folosește un punct și două puncte reale, unde perechea selectată este întotdeauna dublul zero. Nu cere analiză statistică a greutăților.

**Primul pas rămas.** Pentru varianta executabilă competitivă trebuie înlocuită coborârea care normalizează întregul sufix la fiecare cursor. Nici continuarea actuală nu primește automat un preț acceptabil. Lipsesc și selectorii cuantici, integrarea completă și reluarea binară ponderată a lui H. Pentru reproducerea calculului local se folosește numai comanda din [mandat](../BRIEF.md), după configurarea mediului indicat acolo.

    python -I -B ..\guard.py check.py

