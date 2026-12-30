<!-- SPDX-License-Identifier: Apache-2.0 -->
# Fᵣ · Datele de ramură și ștergerea selectorului

**VERIFIED, circuit local.** F₃ costă **797 T pe dus și 839 T pe retur la Q=876**. Economia față de [F₃ din același consiliu](../receipts/three_factor.json) este de **114 T** pe perechea de apeluri. Nu am relansat lanțul. Pentru toate gradele, am demonstrat că **nicio funcție neconstantă doar a perechii alese nu are grad binar ≤4 în locator**. Am verificat și o reprezentare care folosește cofactorul și de aceea scapă de ipoteza demonstrației.

[Program](check.py) · [Rezultate pe porți și certificat de rang](receipt.json)

## Circuitul pentru F₃

Păstrez interfața și tratarea zerourilor din [F₃](../chair/F3.md). Schimb calculul ramurii cubice, inversul și cele patru comparații. [Implementarea](check.py) expune clasa `DomainF3` cu aceleași metode de intrare și ieșire ca `F3`. Nu modific lanțul din directorul coordonatorului.

**Inversul din aceeași ramură.** Pentru cubul z folosesc v=z⁴⁵⁵, η=2⁴⁵⁵, ω=η³ și C(ωʲ)=η^(−j) pe cele trei valori nenule. Extind C afin pe cei doi biți ai lui v. La z=0 factorul C(0) este înmulțit cu zero. Definind N(x)=x⁶⁵, obțin

    t = z¹⁵² C(v)
    w = N(z)² C(v)
    h = t⁶⁴ w.

Pentru z nenul, z¹³⁶⁵=1 și C(v)⁹=1. Rezultă t³=z și t⁶⁵w = z^(152·65+130) C(v)⁶⁶ = z⁴⁵⁵ C(v)³ = 1. Astfel h este inversul lui t totalizat. Pentru q=0 rămân t=u=0, inclusiv atunci când P este nenul. Cei trei candidați egali dau maximul corect d. Recalcularea normalizării pentru a plăti z rămâne inclusă. În noua etapă de curățare dispar cele 9 T pentru refacerea celor două forme mici ale vechiului invers.

**Doi biți pentru v.** Fie K corpul de 64 de elemente. Pentru R=z⁷, N(R)=v aparține subcorpului de patru elemente. Urma K/4 o lasă neschimbată, fiind o extensie de grad trei. Dacă R=U+cV în baza pătratică folosită de [retain.py](../../pair_council_02/chair/retain.py), atunci

    Tr_K/4 N(R) = Tr_K/4 (U²+(c²+c)V²) + Tr_K/4 (UV).

Primul termen este liniar. Pentru al doilea descompun U în trei coordonate peste GF(4) și înmulțesc fiecare coordonată cu urma lui V înmulțit cu vectorul corespunzător al bazei. Trei produse de GF(4) cer 9 CCX. Proiecția alege exact v pe promisiune. Când șterg v, plătesc forma calculată efectiv din R.

**Înmulțirea prin C(v).** Scriu C(v)=C₀+A(v₀+βv₁), cu constante în K. Aleg baze binare din perechi (b,βb). Produsul fiecărei perechi cu v₀+βv₁ folosește trei CCX prin Karatsuba. Sunt 18 CCX pentru t și 9 pentru w. Pregătirea lui N(z) și înmulțirea care dă h folosesc 15 și 30 CCX. Toți factorii supraviețuiesc până la plata HMR în ordine inversă.

**Comparații.** Păstrez h₀ transporturi inferioare pe fire curate, unde h₀=6 la prima comparație și 5 la a doua. Restul folosesc fire de intrare restaurate prin inversarea majorității. La ieșire, după complementarea lui y, transportul la poziția j este xⱼ+(xⱼ+cⱼ)(xⱼ+yⱼ). Șterg transporturile curate prin HMR cât timp cei trei operanzi sunt disponibili. Indicatorul ultimei comparații este plătit înainte de anularea primului schimb. Pentru primul indicator anulez întâi schimbul, apoi îl plătesc. În ambele cazuri corecția folosește chiar formula transportului superior. Costul este 17+18+17+16 T pentru comparații și 36 T pentru cele două schimburi și XOR-ul controlat.

**Contabilitate.** La ambele sensuri, ramura cubică și câtul trec de la 273 la 249 T, maximul de la 128 la 104 T și curățarea de la 168 la 159 T. Rămân neschimbate normalizarea de 201 T și capetele de 42+42 sau 84+84 T. La comparație sunt 759 fire de bază, 110 temporare ocupate și șapte pentru indicatori și transporturi. Pe dus sunt 773 CCX, 24 CSWAP și 254 HMR. Pe retur sunt 815 CCX, 24 CSWAP și 242 HMR.

**Control.** Aceleași 118.821 de intrări ca în [testul coordonatorului](../chair/three_factor.py), cu aceeași amprentă, includ 102.400 ponderate, 40 dirijate și 16.381 suplimentare. Am verificat rezultatul, restaurarea, auxiliarele și fiecare semn HMR, inclusiv 50.790.400 de coeficienți pe lotul ponderat. Zero erori. Am verificat separat proiecția pe 4.096 intrări, cele două produse de secțiune pe 16.384 și 256 de combinații și identitatea inversului pe toate cele 1.366 de cuburi, inclusiv zero.

## Limita care nu depinde de codarea perechii

**VERIFIED, demonstrație pentru fiecare r impar între 3 și 35.** Fie E(a,b) orice șir binar care identifică perechea ordonată. Admit coduri neliniare, lungime arbitrară și biți redundanți. Pentru o paritate f a acestui șir, gradul pe promisiune este cel mai mic grad binar al unui polinom în D care îi dă valoarea pe toate intrările admise. Rezultatul următor se aplică și unei funcții scalare arbitrare f(a,b).

Dacă gradul este cel mult d, 1 ≤ d ≤ 10, pun L = 2^(12−d). Atunci f e **constantă** pe toate perechile cu b ≤ L−2. Într-adevăr, pentru a<b≤L−2 fixez rădăcinile a,b, încă r−3 rădăcini distincte mai mari decât b și variez ultima rădăcină z în subspațiul binar

    U = { jL, jL+(L−1) | 0 ≤ j < 2^d }.

Aleg rădăcinile suplimentare în afara lui U. Există cel puțin 32 de asemenea etichete deasupra lui b. Singura intersecție permisă cu a,b este zero. Cel mai mic element nenul din U este L−1. Prin urmare z=0 dă (0,a), iar fiecare alt z dă (a,b), inclusiv când a=0. Coeficienții lui D sunt afini în z, deoarece doar un factor se schimbă. Suma XOR a unui polinom de grad ≤d pe un cub de dimensiune d+1 este zero, deci f(a,b)=f(0,a)=f(0,0).

Numesc R_d dimensiunea spațiului generat de biții lui E modulo funcțiile de grad ≤d în D. Pe submulțimea de mai sus toate paritățile din nucleu sunt constante. Așadar cele 1+binom(L−1,2) coduri diferite încap într-un spațiu afin de dimensiune R_d. În particular, R₂ ≥ 19 și R₁₀ ≥ 2. Această limită privește orice cod injectiv al perechii. Nu presupune ieșirile s,p ale martorilor din [degree11.py](../chair/degree11.py).

Momentele mici deja restaurate nu schimbă concluzia. Pentru suport fix, sunt liniare în amplitudinile nenule. Într-o amplitudine variabilă, diferența dintre polinom și f are grad ≤10 și se anulează pe toate valorile nenule. Se anulează și la zero prin suma XOR pe cei 12 biți. Repet pentru fiecare amplitudine și evaluez la toate momentele zero. Este o prelungire algebrică. Nu am presupus o intrare fizică cu etichete reale de amplitudine zero. Cele 35−r poziții anterioare pot fi toate zerouri de umplere.

## Nicio funcție neconstantă doar a perechii nu are grad ≤4

**VERIFIED, demonstrație cu certificat finit.** Presupun gradul cel mult patru și scad constanta f(0,0). Aleg două rădăcini distincte din 0…254. Oricare ar fi celelalte rădăcini valide, a doua minimă rămâne cel mult 254. Deci f este zero prin cubul de mai sus.

Extind argumentele celorlalte r−2 rădăcini pe rând la întregul corp, inclusiv coliziunile. Cu restul fix, lipsesc cel mult r−1 valori din 4.096. Un polinom nenul de grad binar ≤4 pe n biți are cel puțin 2^(n−4) valori nenule. Fixând variabilele din afara unui monom de grad maxim, pe fiecare cub rămas suma XOR este unu. Aici n=12, deci cel mult 34 de lipsuri nu permit excepții. Extind apoi separat cele două etichete mici la A={0,…,255}. Pe cei opt biți lipsesc cel mult două valori la fiecare pas, iar distanța minimă este 16. Extinderea privește polinomul presupus, fără a evalua selectorul la rădăcini nepermise.

**Lema de interpolare.** Fixez r−2 factori. Pentru ultimele două rădăcini x,y am G(S,P) de grad cel mult patru, fiindcă D este afin în S=x+y și P=xy. Dacă G este zero pentru orice x și pentru y∈A, atunci G este zero pe tot spațiul celor 24 de biți.

Pentru probă, scriu G peste GF(4096) în monoame SⁱPʲ cu wt(i)+wt(j)≤4. Orice bit liniar este o combinație de puteri Frobenius, iar transportul în exponenți nu crește numărul de biți. Sunt 12.951 de monoame. Pun Y=y și P=SY+Y². Pentru fiecare Y din A, S ia toate cele 4.096 de valori. Coloana unui monom devine

    Σ_{k submască a lui j} S^(i+k) Y^(2j−k).

Reduc exponenții pozitivi modulo 4095 în intervalul 1…4095. Exponentul zero rămâne zero. Programul verifică faptul că niciun exponent redus nu atinge 4095 în acest tabel. În grupa g=i+2j modulo 4095, exponentul u al lui S fixează univoc exponentul v=g−u modulo 4095 al lui Y. Pot deci face eliminare binară pe coloanele acelei grupe, cu pivoții u în ordine descrescătoare după (wt(u),u). Nu se pierde nicio coloană.

Rămân de separat grupele cu același pivot u. Pentru fiecare u, programul verifică în corp independența vectorilor (Yᵛ) pe cele 256 de valori Y. Cel mai mare tabel are 24 de coloane. Rotirea simultană a exponenților este Frobenius și păstrează rangul. Dacă o combinație ar da zero, consider cel mai mare pivot prezent. Independența la acel pivot obligă toți coeficienții aferenți să fie zero, contradicție. Rangul exact este **12.951 din 12.951**. Funcția `interpolation` și câmpul `VERIFIED.interpolation` dau certificatul reproductibil.

Aplic lema de două ori pe trei rădăcini și țin ceilalți r−3 factori fixați arbitrar. Mai întâi fixez o rădăcină mică și eliberez a doua rădăcină mică împreună cu cea de-a treia. Apoi fixez o rădăcină deja liberă și repet pentru celelalte două. Obțin zero peste tot.

**Consecința pentru HMR.** Sunt 1+binom(4098−r,2) perechi posibile, chiar luând celelalte r−2 etichete ca un sufix fix la capătul superior. Orice cod injectiv are deci cel puțin **23 de dimensiuni independente modulo gradul patru**. Dacă după recompunere mai avem numai D, spectatorii și codul E(a,b), măsurarea simultană a codului și corecții Z,CZ pe D și spectatori nu se pot închide pentru toate măștile HMR. Două rezultate care diferă într-un singur bit cer exact semnul acelei funcții, până la o constantă globală. Chiar și auxiliarele de grad doi în intrările restaurate ar ridica gradul acestor corecții doar la patru.

Argumentul acoperă și ștergerea succesivă doar cu X, CX, SWAP, HMR și faze Clifford diagonale condiționate clasic. Fixez rezultatele anterioare și consider ultima măsurare care elimină o paritate neconstantă din E modulo funcțiile afine ale registrelor finale. După ea, firele sunt afine în registrele finale. Compar cele două continuări pentru acel rezultat, cu aceleași rezultate ulterioare. Fazele de dinainte se reduc, iar diferența corecțiilor ulterioare are grad cel mult doi. Aceasta contrazice lema. Nu se aplică în general dacă rămân alte date neliniare, dacă se intercalează produse sau dacă identificatorul depinde de C.

## Reprezentarea care iese din ipoteză

Fie m=r−2, Cₘ=1 și Cⱼ=0 pentru j<0. Folosesc în loc de s,p **cele două cuvinte superioare nemonice originale** A=Dᵣ₋₁, B=Dᵣ₋₂ alături de C. Substituția triunghiulară este

    s = A + Cₘ₋₁
    p = B + Cₘ₋₂ + s Cₘ₋₁.

Pe dus actualizez A și apoi B, iar pe retur le actualizez în ordine inversă. Nu apare nicio inversare de corp sau comparație. Identitățile provin din primii doi coeficienți ai produsului (X²+sX+p)C. Acoperă m=1, perechea (0,0) și exact o rădăcină nulă. Sunt injective la C fix. Această stare amestecă selecția cu C, deci nu contrazice demonstrația pentru E(a,b).

Dacă D a fost refăcut integral, o copie a lui A,B se poate stinge prin CX. **Prima operație lipsă** este înlocuirea reversibilă a celor r−2 coeficienți inferiori ai lui D cu C, la A,B fixe, inclusiv curățarea alegerilor. Păstrarea unei copii a lui C până după refacerea lui D mută problema pe ștergerea lui C. Într-adevăr, chiar s=A+Cₘ₋₁ ar deveni ieftin dacă acea ștergere ar fi gratuită. Acest schimb de coordonate nu constituie o factorizare ieftină.

**VERIFIED pentru schimbul de coordonate.** Am executat ambele sensuri pentru fiecare dintre cele 17 grade, fiecare pe 102.400 de suporturi ponderate și 112 dirijate. Am comparat A,B ale produsului cu s,p din etichete și am verificat restaurarea. Zero erori. Fiecare sens folosește 42 CCX, zero auxiliare, zero HMR și un vârf de 840 de fire în lanț. Aceasta este o interfață alternativă. Nu adaug prețul ei la F₃ sau la lanțul curent.

**PROJECTED.** Nu atribui preț selectorilor la r≥5, conversiei H sau inverselor lipsă. Nu revendic scor, certificare sau economie globală. Testul s-a încheiat cu cod 0, vârf RSS 85.491.712 octeți și 53,322 s în secțiunea controlată. Din acest director, în mediul din [mandat](../BRIEF.md), comanda este

    python -I -B ..\guard.py check.py

