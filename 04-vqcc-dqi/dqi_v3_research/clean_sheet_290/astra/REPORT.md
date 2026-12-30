# Astra · Suport ordonat și ștergerea interpolantului

**Verdict.** Resping revenirea gratuită prin măsurarea ultimului bit de interpolant. Chiar cu sindromul disponibil, sunt necesari cel puțin **408 biți dependenți doar de suport** pentru o asemenea corecție fără T. Limita privește interfața precisă din §3. Nu am un circuit complet sub 290 de miliarde.

## 1. O singură reprezentare între intrare și ieșire

**VERIFIED, algebră.** Scriu U pentru suportul de k ≤ 35 puncte nenule x = 2^j în F, reprezentate ca întregi pe 12 biți în baza polinomială 0x1053. Ordonez acești întregi și adaug la început 35−k zerouri. Pentru eticheta de rang i, de la 0, stochez partea joasă L_i pe 6 biți și un marcaj în H la poziția i + partea înaltă. H are 98 de biți și exact 35 de marcaje. Este codificarea Elias–Fano din Vigna §4, adaptată aici cu santinele zero. Alături păstrez 35 de coeficienți ai interpolantului P de grad < k, P(x)=e_x pe U, completat cu coeficienți nuli. Pentru U vid, P=0. H, L și P ocupă 98 + 210 + 420 = **728 de biți**. Măștile de 49.140 de biți rămân clasice.

Identitatea care definește conversia din S este H₃₅ = V diag(e_x x) Vᵀ, cu V_ix=x^i și H₃₅[i,j]=S_{i+j}. Rangul este k, iar blocul inițial k×k e inversabil. Rezolvarea cu termen liber (S_k,…,S_{2k−1}) dă coeficienții submonici ai polinomului rădăcinilor, prin recurența momentelor. Acesta e un mod matematic de a defini U, apoi P prin interpolare. Nu presupun niciun pivot intermediar nenul. La ieșire, S_i=Σ_{x∈U} P(x)x^{i+1}. Astfel conversia este injectivă pe promisiune. Existența unei permutări extinse nu îi dă un cost mic.

**PROJECTED, durată de viață.** Cele 840 de fire de intrare ar deveni (H,L,P) și 112 zerouri. Scanarea de mai jos împrumută 43 dintre ele și le curăță. Planul de retur era să reconstruiesc S în spațiul eliberat treptat și să achit ultimele măsurări ale lui P din S și informație despre U. §3 exclude tocmai finalul gratuit al acestui plan. Nu am o sinteză reversibilă a conversiei inițiale sau a reconstrucției complete.

## 2. Scanare cu actualizarea rangului inclusă

**VERIFIED, identități locale.** R este un registru de 36 de biți cu un singur 1, inițial la 0. Pentru t de la 0 la 97 parcurg descrescător indicii i din [0,34] pentru care h=t−i aparține lui [0,63]. Programul este fix.

1. Calculez f = H_t AND R_i pe un bit curat. Sub acest control, decodific L_i printr-un arbore binar de adâncime 6. Un nod cu bitul p și decizia d produce q=p AND d, apoi p XOR= q. După cei doi fii refac p și șterg q prin HMR cu CZ(p,d) condiționat de rezultat.
2. La frunza l punctul x=64h+l este constant. Pentru x≠0 aplic produsul dintre controlul frunzei și paritatea M_{log₂ x} · P(x) ca fază prin CZ condiționate clasic. Logaritmul este indicele discret în enumerarea câmpului, cunoscut la proiectare. Evaluarea lui P în acest punct este liniară binar. Pentru x=0 omit faza.
3. Aplic R_i XOR= f și R_{i+1} XOR= f. **Acum f = H_t AND R_{i+1}**. Dacă H_t=1, succesorul era liber la acest pas, deoarece rangurile mai mari au fost deja procesate descrescător. Dacă H_t=0, ambele părți sunt nule. Pot șterge f prin HMR cu CZ(H_t,R_{i+1}) condiționat. La sfârșit X pe R_35 curăță tot registrul de rang.

**PROJECTED, componentă.** Sunt 35×64 perechi (i,h), fiecare cu 1+63 CCX, în total **143.360 T** cu curățare. Vârful local este 728+36+1+6=**771**. Un singur bit clasic temporar reutilizat ajunge pentru corecții. Nu estimez numărul mare de CZ gratuite în metrică drept timp de execuție. Cu R₀ din mandat, la Q global 840 rămân strict sub 201.650,805417 T pentru **ambele** conversii și orice alte operații. La Q=889 rămân sub 164.666,263129 T. Aceste valori sunt bugete, nu economii.

## 3. Un singur bit șters cere 408 direcții independente

**VERIFIED, deducție și certificat de rang.** Presupun că ultima măsurare relevantă este o paritate binară nenulă z(P), eventual plus o formă afină în S și o funcție a suportului. După măsurare, firele sunt combinații afine ale lui S și a h biți D(U) arbitrari care depind doar de suport. Fixez măștile, rezultatele anterioare și aceleași rezultate ulterioare în cele două ramuri. Diferența XOR a fazelor ulterioare trebuie să fie chiar bitul măsurat. În absența porților taxate, fiecare fază ulterioară are grad cel mult doi în (S,D), chiar dacă permite alte HMR, resetări și controale clasice.

Aleg B={1,…,35} în reprezentarea binară a câmpului. Polinoamele R_b(X)=∏_{x∈B∖{b}}(X+x) formează o bază peste F prin evaluarea diagonală pe B. Există deci b pentru care funcționala binară c ↦ z(c R_b) este nenulă. Fixez A=B∖{b} și variez suportul U=A∪{y} cu y între 36 și 4095. Toate aceste intrări au greutate 35. Pentru x∈A variez amplitudinea între două valori nenule cu diferența δ. Prin Lagrange,

    ΔP = δ / R_b'(x) · [ R_b(X)/(X+x) + R_b(X)/(x+y) ].

Prima fracție din paranteză este polinomială, independentă de y. Aplicând z și variind δ obțin, modulo constante, toate cele 12 funcționale binare ale lui 1/(x+y). Într-adevăr, înmulțirile cu scalari ale unei funcționale nenule dau dualul întregului câmp. În check.py eliminarea binară pe 4.060 de valori y dă rang **433** pentru coloanele 1, cei 12 biți ai lui y și cei 35×12 biți ai inverselor 1/(x+y) pentru x∈B. Rezultă 34×12=**408** direcții independente chiar modulo funcțiile afine ale lui y.

În schimb, diferența unei faze pătratice în (S,D) la schimbarea amplitudinii fixe este afină în (S,D). Singura contribuție variabilă din S este liniară în amplitudinea liberă e_y, pentru fiecare y fix. Ca să fie independentă de toate valorile nenule e_y, ea trebuie să dispară. Rămân cel mult h direcții modulo constante. Așadar **h≥408**. Acest rezultat acoperă orice bază binară fixă pentru P și orice codificare a suportului. Nici toți cei 308 biți (H,L) nu ajung. Cu S restaurat fizic, Q=889 lasă cel mult 49. Dacă păstrez în plus întreg locatorul monic, el este afin în y pe această familie, deci nu reduce cele 408 direcții suplimentare.

**VERIFIED, extensie la corecții plătite.** Fie t numărul total de CCX/CSWAP cuantice și c numărul de CCZ cuantice în cele două continuări luate împreună. Atunci

    h + 3(t+c) ≥ 408.

Demonstrație. Separ cele 34 de amplitudini fixe ca vector a de 408 biți de perechea variabilă (y,e_y). Fiecare fir inițial este suma unei forme în a și a unei funcții de pereche. Fiecare poartă care scrie o valoare neliniară introduce un singur produs, inclusiv CSWAP prin control AND diferență. Fixez simultan părțile liniare în a ale celor doi operanzi ai fiecărui produs, în ambele continuări. Pe cea mai mare clasă rămân cel puțin 4095^34 / 2^{2t} alegeri valide. Diferențele dintre ele generează cel puțin 408−2t dimensiuni deoarece 4095^34 > 2^407. Pe această clasă fiecare produs depinde numai de (y,e_y), prin inducție.

Diferențele de faze de grad cel mult doi contribuie acum prin D, prin cele t produse și prin forme liniare în e_y cu coeficienți dependenți de y. Pentru fiecare CCZ mai pot fixa în prealabil cele trei forme în a, pierzând cel mult 3c dimensiuni și anulând diferența respectivă. Lucrez modulo constante și toate formele liniare în e_y cu coeficienți dependenți de y. Acestea nu anulează nicio direcție neconstantă dependentă doar de y. Formula Lagrange injectează diferențele rămase în acest cât. Deci 408−2t−3c ≤ h+t. La h=49, suma costurilor celor două continuări este cel puțin 120 T, media cel puțin 60 T. Nu se poate înmulți această limită cu 420 dacă se partajează corecțiile.

## 4. Verificare independentă prin grad și lățime

**VERIFIED, pe promisiunea completă.** Orice funcție z(P)+g(U) cu z nenul necesită grad boolean cel puțin **373** în S. Fixez un punct x cu două amplitudini nenule care diferă prin δ și permit altor r puncte u să aibă amplitudini arbitrare, inclusiv zero. Diferența interpolantului este δ înmulțit cu produsul, pentru fiecare u prezent, al factorului (X+u)/(x+u). Coeficientul interacțiunii celor r indicatori de prezență este astfel

    δ (X+x)^r / ∏_u (x+u).

Pentru r=31,32,33,34, reuniunea indicilor cu coeficient binomial impar acoperă 0,…,34. Puterile (X+x)^r cu x nenul generează deci tot spațiul polinoamelor de grad <35, prin independența monomilor în x de grad ≤34 pe 4095 puncte. Pot alege r, x și δ astfel încât z să vadă coeficientul. Un indicator de prezență are grad 12 pe amplitudine. Diferența are grad 12r, iar diferențierea în amplitudinea lui x a eliminat g și a scăzut gradul cu cel puțin unu. Cum S este liniar în amplitudini, urmează limita 12·31+1. Dacă rămâne numai S, una dintre cele două ramuri cere cel puțin **371 T** prin limita gradului din Häner, lema 1. Fiecare termen de fază are grad cel mult T+2, inclusiv CCZ taxat.

Consecință de lățime. Cei 420 de biți P sunt independenți modulo S și orice funcții de suport. Cele 840 de coordonate S sunt independente modulo suport prin variarea unui singur simbol și rangul Vandermonde. H are rang afin 97, fiind posibil orice model cu 35 de marcaje în 98 poziții. Chiar și 35 de etichete distincte în același bloc de 64 încap. Fixând părțile înalte distincte și nenule, cei 210 biți joși variază independent. Pentru acces afin simultan la S,H,L,P trebuie deci **840+97+210+420=1567** fire. La Q=889, cât timp (H,L,P) rămân integral accesibile afin, cel mult 162 combinații independente din S pot fi deja disponibile afin.

## 5. Domeniu și oprire

**VERIFIED, test local.** `python -B check.py` reproduce rangul, toate cele 2.240 de tranziții posibile cu marcaj, 38 de cazuri de la greutatea 0 la 35 și două extreme de grupare incluse în total. În 7 cazuri verifică direct fiecare dintre cele 143.360 de identități pentru semnele HMR ale scanării. Intrările pornesc de la suport și amplitudini cunoscute. Testul verifică reprezentarea, faza și momentele reconstruite, fără a implementa extragerea din S. Nu este eșantionul w_k² și nu certifică un circuit.

**Confruntare după derivare.** În raportul anterior din dqi_v3_research, §3, restricțiile privesc un mesaj local, coordonate ale unor produse sau starea unor fire auxiliare. Partea II a biblioraftului, F-DQI-01…11, tratează în special ordinea scanării, nuclee aritmetice, decodoare cu ramificare, spațiu și erori rare. Aici se schimbă reprezentarea întregului suport și durata de viață. Contribuțiile acestei note sunt actualizarea rangului cu aceeași poartă care activează scanarea, familia de poli pentru un singur bit șters și limitele de grad și lățime. Nu revendic prioritate în literatură. **CERTIFIED, exclusiv din arhivă**, #76 rămâne la Q=889, media 325.266,92369466147 T și scorul 306.231.705.417,759.

**Condiție de redeschidere.** Un retur care păstrează o funcție mixtă a valorilor și pozițiilor, sau modifică baza valorilor în funcție de suport înaintea ultimei măsurări, iese din ipoteza §3. Trebuie încă dovedite conversiile în ambele sensuri, costul tuturor semnelor și vârful fizic în bugetul §2. Nicio economie netă nu este validată. Nu am produs sau citit circuite .kmb și nu am executat verificatorul.

