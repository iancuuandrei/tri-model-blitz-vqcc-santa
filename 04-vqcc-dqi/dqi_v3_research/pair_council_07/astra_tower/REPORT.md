<!-- SPDX-License-Identifier: Apache-2.0 -->
# h6 → h9 pentru grupuri de două și trei poziții

**VERIFIED, domeniu local.** [Circuitul comun](tower7.py) convertește exact fiecare grup h6 de cel mult trei poziții reale, cu oricâte zerouri de umplere în față. Grupurile mai mari rămân identice cu h6. Costul este **34.856 T la dus și 35.465 T la întors, Q=876**. Suma de 70.321 T privește această transformare parțială.

Au trecut toate cele 116.993 de intrări locale în ambele sensuri pentru contractul parțial. Pe 94.262 dintre cele 102.400 de probe ponderate rezultatul este h9 integral. Celelalte 8.138 păstrează grupuri cu cel puțin patru poziții reale. Prima diferență apare în rândul 22 (numerotare de la zero), sloturile 8…11. Cuvintele de locator rămân (506,502,448,461), iar h9 cere (449,478,480,498). Numărătorul rămâne (3410,3634,3665,3160) în loc de (2389,1415,3123,3257). Astfel pachetul nu se poate lega direct de coada R6 pe întregul domeniu. Niciun scor nou.

## Măsurători la nivel de porți

| Transformare | T dus | T întors | Q maxim | HMR dus | HMR întors |
|---|---:|---:|---:|---:|---:|
| O fereastră interioară de două sloturi | 211 | 226 | 876 | 101 | 92 |
| Toate cele 34 de ferestre de două | 6.560 | 7.070 | 876 | 2.820 | 2.514 |
| O fereastră interioară de trei sloturi | 1.041 | 1.059 | 876 | 433 | 409 |
| Toate cele 33 de ferestre de trei | 33.467 | 34.061 | 876 | 13.403 | 12.611 |
| Trecerea comună cu marcarea umplerii | 34.856 | 35.465 | 876 | 14.552 | 13.751 |
| Port diferit cu 17 blocuri publice, până la perechi | 2.788 | 3.247 | 876 | 1.156 | 1.054 |

Toate controalele sunt taxate, inclusiv comparațiile la limitele grupurilor. Ferestrele individuale au ambii vecini. Cele două baleieri separate s-au verificat în succesiune, fără marcaj de umplere. Trecerea comună reutilizează pătratica pe perechea finală din fiecare triplă. Chiar cu marcajul suplimentar, ea economisește 10.837 T dus-întors față de suma baleierilor separate și acoperă în plus grupurile cu umplere lungă. Ultimul rând presupune o intrare diferită, descrisă mai jos.

Pe trecerea comună am verificat 1.702.482.136 coeficienți de fază HMR la dus și 1.608.770.743 la întors. Pe fiecare probă am verificat toți cei 840 de biți și restaurarea auxiliarelor. Zero diferențe față de oracolul parțial, zero erori de restaurare, zero semne necompensate. Aceste verificări privesc fazele corecțiilor HMR locale.

* Lotul R6 cuprinde 102.400 ponderate și 14.593 dirijate. Pe cele dirijate, 2.528 au numai grade reale ≤3. În 2.785 rezultatul coincide cu h9, inclusiv coincidențe pe grupuri mai mari lăsate intacte.
* Pe subsetul ponderat, ferestrele de lungime brută doi au 61.582 de coincidențe de proiecție și 9.564 de coeficienți superiori nuli ai numărătorului, inclusiv umplerea. Cele 87.458 de triple brute produc unu, doi sau trei copii în 12.800, 25.773 și 48.885 de cazuri.
* Am verificat separat toate cele 2.080 și 43.681 de configurații locale de suport pentru gradele doi și trei, inclusiv toate lungimile de umplere posibile. Pentru fiecare configurație am ales un vector de reziduuri, fără pretenția de enumerare a tuturor amplitudinilor. [Testele suplimentare](check.py) conțin 775 de pachete întregi pentru lungimile 0…35, două grupe maxime egale, coeficienți interiori nuli, anulări 1+2+3=0 și diferențe de bază în reziduuri. Amprentele porților coincid cu trecerea comună pe lotul mare.
* Costul este static. Distribuția observată nu elimină nicio ramură din program.

## Ce calculează porțile

Folosesc baza numerică [R6](../../pair_council_06/chair/tower.py) cu modul inițial 0x1053. În coordonatele aliniate, β este 8 (70 în baza inițială), β⁸=β+1 și c=β²+β=1. În fiecare dintre cele 35 de poziții, primul cuvânt de 12 biți conține prefixul h6 repetat și șase biți din locator. Al doilea conține 12 biți din numărător. Coeficienții sunt în ordinea crescătoare a puterilor, cu termenul monic implicit. Un singur slot îndeplinește deja contractul h9. Un grup vid nu emite niciun slot.

### Două poziții

Scriu D=Y²+sY+p și N=tY+b. Operatorul S este o secțiune binară liniară a lui z↦z²+z pe imagine, fixată prin bitul inferior zero. Am sintetizat-o prin eliminare pe șase coloane. Pentru s≠0, candidații sunt

    z = S(p/s²),     x = s z,     y = x+s.

În acest câmp diferența și suma coincid. Scriu π pentru cei trei biți superiori locali. Proiecțiile sunt distincte exact la π(s)≠0. Aleg candidatul cu proiecție minimă prin bitul superior nenul al lui π(s). Dacă proiecțiile coincid, păstrez doar L=βπ(x). Altfel L este chiar rădăcina cu proiecție minimă. Cu e indicatorul ferestrei active, d=e·s și h=e·[π(s)≠0], circuitul formează z din p și inv(d)², cu inv(0)=0. L este zero pe ramurile inactive.

Înainte de rescrierea locatorului execut

    b ← b + L t
    b ← b / (1 + h(s+1))
    t ← t + h b .

La proiecții distincte obțin gₓ și gᵧ deoarece N(x)=gₓs. La coincidență obțin N(Y+L), iar numitorul devine Y²+sY+P, cu P=low(p)+c·π(x)² în GF(8). Al doilea cuvânt de locator local devine s+L în ambele cazuri. Primul devine L pentru două proiecții sau L+P pentru o singură proiecție. Perechea repetată (0,0) are p=s=b=t=0 și trece fără împărțire utilă. O poziție cu sufix zero într-un prefix nenul rămâne o poziție reală, chiar dacă L=0. Dacă gₓ=gᵧ atunci t=0 și b conține în continuare informația necesară.

După schimbul controlat, temporarul care conține e·p se șterge prin HMR folosind L²+dL+(e+h)P. În această expresie P se citește din cei trei biți inferiori ai primului cuvânt nou, iar L se obține din biții noi mascați cu h și e. La inversă, h se deduce din diferența prefixelor h9, s se reface prin XOR cu L, apoi se reface p, iar recalcularea rădăcinii anulează L. Creșterea costului la retur provine în special din produsul dL realizat efectiv. Inversul scalarului folosește norma a²+ab+c b² a lui a+βb, inversul în GF(8) și conjugatul. Același invers este folosit la locator și la numărător.

### Trei poziții

Pentru D=Y³+sY²+pY+r, translația cu s dă Z³+A Z+B, unde A=p+s², B=r+s p. Dacă B=0, polinomul translatat are o rădăcină repetată. Singura repetiție admisă este umplerea cu zero, deci minimul inițial este zero. Dacă B≠0, calculez

    W = B (1 + S(A³/B²)),    U³ = W,    V = A/U .

W este o soluție nenulă a lui W²+B W+A³=0. Când A=0, alegerea 1+S(0)=1 păstrează W=B. Pentru a vedea de ce W este cub, fie ω de ordin trei în GF(4). Cele trei rădăcini translate au sumă zero. Transformarea liniară care le scrie U+V, ωU+ω²V, ω²U+ωV este inversabilă pe două dintre ele. Dezvoltarea produsului dă UV=A și U³+V³=B. Cele două soluții pentru W sunt deci cuburi, inclusiv în cazul în care una este zero.

În baza aliniată fixez η=20 de ordin nouă și ω=η³=8. Dacă W este cub nenul, W⁷∈{1,ω,ω²}. Funcția afină binară ρ trimite aceste trei valori la 1,η,η². Aleg U=W⁵ρ(W⁷). Atunci U³=W¹⁵W⁷=W deoarece W²¹=1. Pentru W=0, formula dă U=0. Circuitul nu folosește un tabel de rădăcini indexat prin coeficienții de intrare. W⁵ se calculează în trei coordonate peste GF(4). Diagonala este liniară, iar cele trei produse încrucișate costă nouă CCX. W⁷ se obține ca Tr₆₄/₄(W²·W⁵), tot cu nouă CCX, deoarece W⁷ aparține lui GF(4) pentru cuburile selectate. **Pe ferestre inactive forțez W=0.** Reprezentarea a trei cuvinte arbitrare ca polinom nu garantează că W este cub. Fără mascare, identitatea HMR W=U³ a eșuat pe ferestre inactive în testul de dezvoltare.

Două comparații cuantice aleg minimul x al celor trei rădăcini după translația înapoi cu s. Fiecare bit de transport folosește maj(a,b,c)=c+(a+c)(b+c), cu b negat pentru comparația strictă. Copiez minimul mascat, desfac permutările și șterg transporturile. Elimin factorul Y+x prin s₁=s+x, p₁=p+x s₁, r=x p₁. Cele trei sloturi rămân x, p₁, s₁. La retur refac r,p,s și recalculez minimul pentru a-l anula.

Pentru N=b+uY+tY² și Q=Y²+s₁Y+p₁, operațiile active sunt

    u ← u+x t
    b ← (b+x u)/Q(x)
    u ← u+b(s₁+x)
    t ← t+b .

Rezultă b=gₓ și numărătorul (N+gₓQ)/(Y+x) al părții rămase. Pentru Q(x)=0, două zerouri de umplere coincid, iar sursa de împărțit este zero. Inv(0)=0 păstrează inclusiv ecuația de corecție a fazei. Acum reutilizez exact transformarea de două sloturi pe cât.

Dacă prima poziție se proiectează la fel ca a doua, reunesc o rădăcină locală a cu primul copil din cât, de grad unu sau doi. În acea fibră se aplică

    Dnou=(Y+a)E,       Nnou=gₐ E + (Y+a)M .

E și M sunt localizate deja. Pentru a șterge a, evaluez la 0…6 în GF(8) noul locator mascat. Dacă nu există rădăcină până la j inclusiv, adun j XOR (j+1) în minim. Suma se reduce la indicele primei rădăcini, inclusiv când este 7. Dacă reunirea e inactivă, polinomul testat este nul, iar minimul este zero. La retur aceleași teste refac a înaintea diviziunii. Toate deciziile depind de fire, fără salturi clasice. Nu se presupune că suma reziduurilor este nenulă.

### Controlul ferestrelor și umplerea lungă

Pe fiecare muchie păstrez egalitatea celor șase biți de prefix cât timp este necesară. La un capăt public j, e marchează întâi un grup de exact trei sloturi care se termină la j. După izolarea minimului, fac XOR în e cu predicatul disjunct „exact două”. Astfel o singură instanță a transformării pătratice deservește ambele cazuri. Refac e înainte de reunire. Când se execută aritmetica se păstrează cel mult patru egalități și un singur control de grup. În sens invers procesez tot capetele în ordine crescătoare, fiindcă grupurile active sunt disjuncte și păstrează prefixul de șase biți.

Un vârf de 36 de fire suplimentare apare la scalarea pe pereche. Se suprapun cinci controale de fereastră, h, câte șase fire pentru d, inv(d) și L, două măști de câte trei biți și temporarul de șase biți al transferului. Un alt vârf apare în selecția cubică din [cubic.py](cubic.py). Se păstrează cinci controale de fereastră, șase fire pentru minim, 12 pentru U,V, un bit de activare și două lanțuri de transport de câte șase. Costul dominant al trecerii comune este izolarea minimului cubic, cu 13.695 T la dus și 14.190 T la retur.

Pentru părintele zero folosesc temporar codul 63 în prefixe. În ordinea publică i=0…31, inversez toți cei șase biți ai prefixului i dacă se îndeplinește condiția `(Dᵢ=0) ∧ (prefix[i+3]=0) ∧ (i=0 ∨ prefix[i−1]=63)`. Cum prefixele originale sunt ordonate, în prezența testului i+3 orice 63 anterior provine din marcaj. Astfel marcajul se oprește la primul coeficient nenul sau cu trei poziții înainte de sfârșitul grupului. Primul coeficient după umplere este produsul rădăcinilor reale nenule din părintele zero. Un zero interior accidental nu repornește marcarea. Rămâne un separator cu prefix zero înaintea oricărui grup real 63. Sloturile marcate au D=N=0 și se transformă identic chiar dacă sunt două sau trei. Desfac testele în ordine inversă. Ori de câte ori i+3 avea prefix zero și i nu era marcaj din cauza coeficientului nenul inițial, cel puțin patru poziții reale rămân și grupul a fost lăsat intact. Altfel i+3 blochează testul sau marcajul se desface pe un zero nemodificat. Același argument funcționează la retur. Prețul celor două treceri este 2(11+31·17)=1.076 T pe sens.

## Unde ar ajuta o ieșire diferită din H

**VERIFIED pentru consumator, PROJECTED pentru integrare.** Definim o ieșire de 840 de biți cu slotul 0 singur și blocurile publice (1,2), (3,4), …, (33,34) în ordinea globală a etichetelor din baza aliniată. Se taie și la fiecare schimbare de prefix h6. În interiorul fiecărui segment astfel obținut cer coeficienții locali ai **ambelor** polinoame. Pentru două rădăcini locale x,y cer (xy,x+y) și (gₓ y+gᵧ x,gₓ+gᵧ). Pentru o singură rădăcină cer coordonata locală și g. Prefixul rămâne repetat. Chiar dacă trei sau mai multe poziții au același prefix, producătorul trebuie să separe blocurile la aceste limite publice și să distribuie reziduurile corect. Aici se află costul încă necunoscut.

[Metoda fixed_blocks](tower7.py) citește numai acest pachet. Ea folosește secțiunea S, compară toate cele șase coordonate binare, apoi aplică transformarea numărătorului și în cazul a două proiecții egale. Rezultatul este lista sortată de etichete și g, exact intrarea împachetării R6. Pe 116.993 de pachete am obținut la ieșire amprenta SHA-256 `0841aa7275ba58a7596de5d8c4761914bc7232e21c86cacb9524e84e8dce863c`, identică cu [Tower din R6](../../pair_council_06/receipts/roll.json). Am verificat inversa, 704.110 perechi cu prefix comun și 188.727 perechi cu zero repetat. Am obținut pachetele de test din oracolul h9 independent, după verificarea amprentelor. Nu am rulat un producător din momente.

Dacă se cere explicit h9, putem compune cu inversa de 22.222 T din R6. Rezultă 25.010 T spre h9 și 25.469 T la retur, exclusiv de la noul port. Dacă se dorește direct faza, [împachetarea și faza R6](../../pair_council_06/chair/end_to_end.py) însumează 1.722+19.215=20.937 T cu restaurarea. Cu cele 6.035 T locale ar rezulta 26.972 T prin compunere, Q=876. Bugetul rămas pentru producător în ambele sensuri ar fi strict sub 290.264,432078 T. Este un calcul de compatibilitate. [H din R5](../../pair_council_05/astra_link/MATH.md) livrează altă reprezentare. Nu deduc nicio reducere realizată din costul său.

## Ce rămâne pentru toate gradele

**PROJECTED, model separat pentru toate cele 595 de interacțiuni de poziții.** Dacă un algoritm necunoscut transformă doar D în etichete sortate și păstrează N de la h6, atunci adaptarea [Newton R6](../../pair_council_06/chair/roll.py) la GF(64) dă următoarea estimare pe sens. Nu atribui acestui prim algoritm un cost zero.

* La fiecare pereche i<j testez egalitatea prefixelor de șase biți. Ordinea permite testul numai la capete. Calcularea predicatului costă 5 CCX, ștergerea sa în această schemă încă 4 CCX cu HMR pentru ultimul produs.
* Pentru monom ↔ Newton formez scalarul local mascat la 6 T și actualizez prin două produse de 15 T, câte unul pentru fiecare jumătate GF(64) a lui N. Cu testul costă 45 T.
* Pentru Newton ↔ reziduuri, scalarul diferență sau 1 pe inactiv costă 6 T. Inversul și ștergerea prin normă costă 30 T. Transferul celor două jumătăți costă 30 T cu HMR, iar adunarea condiționată costă 12 T. Cu testul costă 87 T. Pe ramuri active, diferența poate fi zero numai la zerouri repetate. Acolo sursa de scalat este zero.

Pentru toate distanțele pe o singură frontieră, totalul estimat este 595·(45+87)=**78.540 T pe sens**. Lățimea constructivă pentru aceste operații este 840+1+6+6+6=859 înainte de operațiile de coadă. La vârf sunt active predicatul, scalarul, inversul și șase temporare pentru normă ori transfer. Calculul predicatului se încadrează în acest spațiu. Acesta este un model pe macrooperații. Execuția pe porți de mai sus nu îl certifică. Dacă se cere explicit ieșirea h9, inversa R6 mai cere 22.222 T pe sens după desfacerea în perechi. În acest model ar rezulta 100.762 T pe sens înainte de coada h9, plus locatorul necunoscut. Legarea directă a perechilor la împachetare și fază ar lăsa sub 139.219,432078 T pentru H, producerea h6 și locator, în ambele sensuri la Q=876. Aceste calcule descriu o cale separată de circuitul local.

Nu există oprire cu preț ponderat în funcție de numărul grupurilor observate. Prima fereastră neacoperită apare la grad patru, chiar în lotul ponderat. Dacă se implementează izolarea coerentă a minimului la grade mai mari, blocul de trei poate reutiliza ultimul cât de grad trei. Pe drumul înapoi trebuie știută și ordinea de reunire a tuturor fibrelor traversate. Costul acestor operații rămâne necunoscut.

## Reproducere și proveniență

Testul complet se reproduce în PowerShell cu această comandă. Rularea verificată a avut un vârf RSS de 162.054.144 octeți sub programul de limitare al rundei.

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\astra_tower'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py
```

[check.py](check.py) verifică mai întâi baza și SHA-256 ale sarcinii utile din cele două tabele R6 față de [tower.json](../../pair_council_06/receipts/tower.json). Numai oracolul de test citește tabelele externe. La dus, transformarea comună nu citește h9. Circuitul pornește din câte o singură stare de 840 de fire. În sens invers testul pornește din starea-țintă independentă, verificată egală cu ieșirea circuitului direct. [bitops.py](bitops.py) simulează biții pe planuri paralele. La alocare se verifică absența suprapunerilor și valoarea zero, la ieșire se verifică pozițiile și conținutul tuturor celor 36 de fire curate. Pentru fiecare măsurătoare se verifică separat XOR-ul valorii eliminate cu toate contribuțiile Z și CZ condiționate de acel rezultat. Un singur coeficient nenul pe o singură probă oprește testul. Astfel, pentru cazurile verificate, corecția este valabilă pentru orice șir de rezultate HMR. Simularea nu a reluat faza externă pe cele 4.095 de măști.

Operează numai X, CX, SWAP, CCX, CSWAP, HMR și corecții condiționate Z, CZ. Nu există CCZ în programele locale. T numără CCX + CSWAP. Tensorul de înmulțire în GF(64) este construit în baza aliniată prin evaluarea a două polinoame de grad doi peste GF(4) în cele patru puncte finite și la infinit. Cele cinci produse în GF(4) folosesc câte trei CCX. Reducerea la coordonatele aliniate, evaluările și interpolarea sunt liniare. Am verificat tensorul pe toate perechile de vectori ai bazei. Am folosit construcția în cinci puncte din [retain.py](../../pair_council_02/chair/retain.py) și convenția de control HMR din [R6](../../pair_council_06/chair/roll.py). Amprentele programelor de porți, numărul de operații, probele și RSS se găsesc în [receipt.json](receipt.json). [handoff.json](handoff.json) separă porturile și costurile necunoscute.

Am consultat [BRIEF](../BRIEF.md), [rezultatele R6](../../pair_council_06/RESULTS.md), [sinteza §§1–3 și 6](../../pair_council_06/synthesis/SYNTHESIS.md), [interfața cozii](../../pair_council_06/chair/TAIL.md), [verificarea de coordonate](../../pair_council_06/chair/tower.cpp), [obstrucția coeficienților](../../pair_council_06/chair/OBSTRUCTION.md), [H](../../pair_council_05/astra_link/MATH.md) și [programul H](../../pair_council_05/astra_link/bridge.py). Formulele locale folosesc împreună mai mulți coeficienți. Nu presupun comprimarea independentă exclusă în R6. Nu am generat o depunere și nu am folosit verificatorul oficial.

