<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 la scară terminală. Cofactorul dual și două produse Hankel

**Nu recomand build.** În modelul cu un singur nivel de produse mixte, pragul minim este 313,314668 miliarde. Recalcularea completă pe grupe are un prag de 311,947658 miliarde. Aceste limite privesc programele descrise mai jos. Identitatea nouă cu patru coloane permite rescrierea locatorului în 36 de cuvinte, dar implementarea reversibilă comună rămâne deschisă.

Studiu de algebră și cost, fără circuit sau credit de build. Datele de intrare sunt cele 36 de cuvinte D și 35 de cuvinte N în scara efectivă a terminalului #76, plus 13 fire de mediu. Ieșirea este (D,K₇₆), cu D′K₇₆ ≡ P²N (mod D). Mediul rămâne viu. Returul primește numai (D,K₇₆).

## Coordonate

Scriu X=t², L(t)=B(X)+tA(X), Y(t)=sqrt_coeff(N), L=sqrt_coeff(D), λ=A₁₇≠0, β=B₁₇ și H=P(t²). P este produsul celor opt cuadratice publice în X. Rădăcina fiecărui coeficient și ridicarea la pătrat sunt transformări liniare binare. Nu normalizez intrarea furnizată. Se cere W cu K₇₆=sq_coeff(W) și AW ≡ HY (mod L).

Dacă D este fără factori multipli, gcd(A,B)=1. Pentru R=E(X)+tC(X), cu E,C de grad sub 17 și AE+BC=1, avem (LR)′=1 și LR=t+Z². Inversa derivatei este R modulo L. Nu impun ca L sau R să fie monic. R se scalează cu inversa scării lui L. Locatorul ponderat R_H = HR mod L satisface la rândul său (L R_H)′=H, fiindcă termenul de corecție al împărțirii este par în t. Într-adevăr R/L=C/A+1/(AL), iar gradul lui H/(AL) este −37, deci [HR/L]₊=[PC/A]₊ în X.

## Împachetarea într-o singură trecere

Se iau h=Y₃₄/λ și Y=Ah+y₀(X)+t y₁(X), cu ambele y de grad sub 17. Fie sᵢ=[X⁻ⁱ] C/A. Pentru fiecare dintre cele două rânduri se calculează fⱼ,ᵢ=Σₖ sᵢ₊ₖ yⱼ,ₖ pentru 1≤i≤17 și 0≤k<17. Aceiași 33 de coeficienți definesc ambele blocuri Hankel. Fⱼ=Σᵢ fⱼ,ᵢ X⁻ⁱ reprezintă primii 17 termeni negativi ai lui C yⱼ/A.

Pentru fiecare rând, v=[A Fⱼ]₊ și u=[B Fⱼ]₊ dau exact Au+Bv=yⱼ. Într-adevăr v=C yⱼ mod A, iar u=E yⱼ+B[C yⱼ/A]₊, deoarece yⱼ/A nu are parte polinomială. Aceasta este și inversa fără recurență pe cofactori a celor două produse Hankel.

Pun ηⱼ=[P Fⱼ]₊, rⱼ=[X⁻¹]P Fⱼ. Se folosesc 16+1 cuvinte pe rând. Împreună formează η=η₀+tη₁ și r=r₀+t r₁. Schimbarea este publică și triunghiulară, cu diagonală 1. Perechea ponderată U=P u+Bηⱼ, V=P v+Aηⱼ verifică AU+BV=P yⱼ. Are grad cel mult 16 pe fiecare componentă, cu termeni de vârf βrⱼ și λrⱼ. Aceasta rezultă separând părțile pozitive și negative ale lui B Fⱼ, respectiv A Fⱼ. Termenul omis prin trunchierea lui Fⱼ începe la X⁻¹⁸ și nu afectează niciunul dintre coeficienții folosiți.

Prin urmare, dacă κ=[t³¹](Aη mod H), ieșirea exactă este

    W = (Lη mod H) + H · (h + κ + (β + λt) r).

κ este transportul de la înmulțirea cu t a restului lui Aη. Nu necesită toată copia acestui rest. Este [X⁻¹] Aη₁/P, o singură formă biliniară de rang cel mult 16, deoarece η₁ are 16 coordonate. Cele 32 de cuvinte joase corespund direct celulelor Hermite #76. Cele trei de sus sunt h+κ+βr₀, λr₀+βr₁, λr₁. Inversa recuperează η prin înmulțirea cu L⁻¹ mod H, apoi r₁, r₀, h în această ordine. Folosește obligatoriu β, λ și κ. Nu împarte prin A la rădăcinile lui P.

## Ce se poate păstra în locul lui L

### Un registru de 36 de cuvinte pentru R și informația care se pierde

Din (LR)′=1 rezultă că R este fără factori multipli, de grad impar j=35−2d, 1≤d≤17. Pentru orice polinom fără factori multipli M, dacă T=(M′)⁻¹ mod M de grad sub gradul lui M, atunci (MT)′+1 este un pătrat divizibil cu M. Este deci divizibil cu M² și se anulează din motive de grad. În particular T este chiar dualul redus. Aplicând la R se obține

    L = T + R Q(t²),       T = (R′)⁻¹ mod R,       Q_d = λ/R_j.

Într-adevăr L mod R este T, iar derivata câtului se anulează prin compararea celor două identități. La j=1, T este constanta 1/R₁. Date R și λ, cele d cuvinte Q₀,…,Q_{d−1} sunt independente pe domeniul algebric al locatoarelor fără factori multipli. Orice alegere produce un L de grad 35 care verifică (LR)′=1. Rezultă exact 4096^d preimagini pe acest domeniu, înainte de restricția locurilor publice sau a rădăcinilor fizice. Când d>1, nici păstrarea lui Q₀ și a scării nu este suficientă.

O codificare fără bit de grad rezervat pune R în pozițiile 0…j, Q₀,Q₁,… în 34,32,…,j+1 și λ în 35. Restul pozițiilor sunt zero. Prima valoare nenulă din 33,31,…,1 marchează exact j. Decodificarea cere dualul lui R. Nu presupun gratuită nici găsirea marcajului în superpoziție, nici refacerea lui T. Cele 17 perechi explicite din test acoperă toate diferențele de grad. La d≥2 au comune inclusiv Q₀ și λ. Sunt martori algebrici, fără pretenția că toate rădăcinile sunt fizice.

### Același produs Hankel pentru locator și sarcină

Se poate înlocui codificarea cu grad variabil prin 34 coeficienți s₁…s₃₄ și două cuvinte λ,β. Dacă J=(sᵢ₊ₖ) cu i=1…17 și k=0…16, notez a,b cei 17 coeficienți inferiori ai lui A,B și e₀, e₁₆ vectorii extremi. Pun p=(s₁…s₁₇) și v=(s₁₈…s₃₄). Cele patru coloane se transformă împreună astfel

    J · [ a | b+e₀ | y₀ | y₁ ] = [ λv | p+βv+e₁₆/λ | f₀ | f₁ ].

Prima coloană provine din anularea termenilor negativi ai lui A·C/A. A doua folosește BC/A=E+1/A, al cărui prim termen negativ este X⁻¹⁷/λ, și J e₀=p. Identitatea Au+Bv=y din secțiunea anterioară demonstrează nesingularitatea lui J și când un minor propriu se anulează. Intrarea în coordonate valorifică și cuvântul s₃₄. La ieșire din coordonate, două dintre cele patru coloane ale rezolvării cu J pot reface L chiar dacă gradul lui R a sărit. Verificarea inversă construiește matricea doar din cele 34 de s refăcute și primește λ,β,f₀,f₁. Nu citește L, R sau vreo urmă de pivot.

Aceasta este o identitate utilă pentru o viitoare implementare care își actualizează chiar controalele. Nu o folosesc pentru a pretinde că aplicarea lui J își poate produce singură coeficienții. Testul de intrare determină s din cofactor ca să poată evalua simultan toate cele patru coloane, iar testul de ieșire face eliminare gaussiană cu pivoți aleși clasic. Un circuit încă trebuie să construiască sau să consume treptat acele controale. Pentru o scanare nemodificată trebuie refăcut L înaintea celulelor finale.

## Limite demonstrabile ale unei singure etape de produse mixte

Fixez locatorul, permit orice sarcină de 35 de cuvinte și consider aplicațiile liniare pe sarcină, în baza cu rădăcini pe coeficienți. Lucrez cu dimensiunea afină binară a **familiei de matrici**, adică rangul după ce adun primul eșantion la fiecare dintre celelalte. Fiecare coeficient din corp ocupă 12 biți. Reprezentarea sa ca bloc binar de înmulțire este liniară și injectivă. Aceste ranguri sunt independente de schimbările liniare publice de bază. Nu presupun că fiecare coloană de bază este fizic realizabilă pentru fiecare D la scara sa terminală.

| Familie | Limită superioară în biți | Rang realizat | Nr. locatoare native |
|---|---:|---:|---:|
| L | 432 | 432 | 1.536 |
| (L,C) | 636 | 636 | 1.536 |
| (L,R) sau (L,R_H) | 840 | 840 | 1.536 |
| (L,s₁…s₃₃) | 828 | 828 | 1.536 |
| (L,s₁…s₃₄) | 840 | 840 | 1.536 |
| N → K₇₆ | 7.344 | 7.344 | 7.808 |
| K₇₆ → N | 14.292 | 14.292 | 14.464 |

**Sensul direct.** Coloana dată de t²ʲ are reprezentantul U=H Xʲ R mod L. Există V cu AU+LV=H Xʲ. Cum R/L=C/A+1/(AL), pentru j≤17 corecția H Xʲ/(AL) are grad cel mult −3. Câtul eliminat din H Xʲ R este par în t. În particular (LU)′=H Xʲ. Un U de grad 34 ar da un termen de grad 68 în această derivată, pe când membrul drept are grad cel mult 66. Deci U are cel mult 34 de cuvinte și coloana următoare, când există, este exact tU. Rezultă o limită de 18×34×12 biți. Nu am presupus R monic sau de grad fix.

**Retur.** Folosesc baza publică 1,t,…,t³¹,H,tH,t²H, validă fiindcă H e monic de grad 32. Primele 32 de coloane au cel mult 32×35 de cuvinte. Ultimele trei sunt A, B și tB+(β/λ)L. Primele două au împreună numai 36 de coeficienți la puteri pare, ultima are cel mult 35 de cuvinte. Rezultă (32×35+36+35)×12. Programul construiește coloana inițială a inversei independent, ca (A+L·(A/L mod H))/H, și aplică deplasarea redusă modulo L. Nu inversează o matrice aproximată numeric.

Fiecare limită este atinsă pe un eșantion finit, deci este exactă pe domeniul precizat. Eșantioanele pornesc de la ultimul rând ponderat, în ordine descrescătoare. Aceasta împiedică factorii de umplere din primele grupuri de greutate mică să reducă artificial rangul. Recipisa include amprenta fiecărei matrice de biți împachetate înainte de eliminarea prin XOR.

### Fără ștergeri, bariera de rang este chiar mai puternică

Consider porți pe date care devin permutări afine când se fixează controalele pure din L și biții clasici independenți de intrare. Cer ca **dependența finală de sarcină, pe toate firele rămase**, să fie afină în biții formali de control inclusiv dacă aceștia se fixează independent. Aceasta este proprietatea unei singure etape de produse mixte fără reutilizarea produselor drept operanzi ai altor produse. La intrări valide, toate ancilele de ieșire și locatorul restaurat au dependență nulă de sarcină.

Spațiile de la limitele superioare de mai sus sunt liniare și conțin matricea zero. Rangul afin complet arată că există o sumă XOR impară de aplicații valide care este zero. Dacă fixez fiecare control formal la suma sa impară pe acele intrări, dependența întregii ieșiri de cei 420 de biți ai sarcinii dispare. Fără resetări, o compunere de permutări nu poate avea această proprietate, nici pentru controale formale. Dacă admit ștergeri pe câte un bit, fiecare poate pierde cel mult o dimensiune. Sunt necesare cel puțin 420 de ștergeri care pot depinde de sarcină în acest model. Pentru cele două blocuri J fără capăt, aceeași dovadă dă 408. Aceasta nu este o factură pentru corecția semnelor HMR. Un program în care dependența de controalele formale nu mai este afină pe toate firele finale iese din această ipoteză.

### Cost în modelul separat

Permit controale neliniare arbitrare, transmise și succesiv. Un produs mixt multiplică o funcție doar de locator, de 12 biți, cu o formă liniară publică a sarcinii. Permit orice transformări binare liniare publice de intrare și ieșire. Un produs adaugă maximum 12 dimensiuni afine familiei. Pentru rang r sunt necesare cel puțin ⌈r/12⌉ produse. În calculul separat al controalelor, o poartă CCX sau CSWAP poate crea cel mult o nouă funcție binară independentă modulo funcțiile afine existente. Permit toate cele Q−865 fire libere încărcate inițial cu funcții oricât de complicate în fiecare sens. Rămân de plătit cel puțin r−432−(Q−865) asemenea porți. Produsele mixte nu plătesc simultan generarea controalelor pure în acest model.

La Q=889, cu 42 T pe produs mixt, rezultă 612×42+6.888=32.592 T la dus și 1.191×42+13.836=63.858 T la retur. Totalul de **96.450 T** este cu 14.142,302 T peste plafon. Chiar cu același cost minim pentru controale și tot restul gratuit, prețul mediu pe produs ar trebui să fie sub 34,156239 T. La toate cele 92 lățimi, s-a adăugat partea fixă 236.340,159951 T și s-a calculat R₀ Q² T. Cel mai bun prag inferior al modelului este **313,314668 miliarde la 889 Q**. Nu este un scor simulat. Nu este o limită pentru circuite cu mai multe niveluri de produse dependente de sarcină, produse binare parțiale amestecate cu calculul controalelor sau circuite care folosesc exclusiv o promisiune mai îngustă asupra lui N.

## Costul materializării cofactorilor

Am separat în continuare două programe de modelul precedent. Nu adun costurile celor trei programe.

**L rămâne accesibil liniar.** Pe lângă 13 fire de mediu, diferențele stărilor pentru sarcini arbitrare la locator fix ocupă cel puțin 420 dimensiuni binare. Aceasta rezultă chiar din injectivitate, pentru că sunt 2⁴²⁰ sarcini posibile. Orice ieșire liniară care depinde numai de locator anulează acest spațiu. Dacă la un moment dat cer formele ambelor argumente recuperabile prin operații afine, rangul lor se adaugă la 433, chiar dacă am împletit registrele. Din tabel rezultă minimum 1.069 Q pentru L și C, 1.273 Q pentru L și R ori R_H, respectiv 1.261 Q pentru L și s₁…s₃₃. Nu sunt limite informaționale pentru decodificări neliniare. Registrul care înlocuiește complet L din secțiunea anterioară este un contraexemplu la o asemenea extindere.

**Recalculare pe grupe.** Consider programele care păstrează accesul liniar la L, împart cele 396 dimensiuni noi ale generatorului J în grupe de forme pure disponibile simultan în cadrul grupei și pornesc pentru fiecare grupă o nouă coborâre euclidiană completă, urmată de o reconstrucție completă a cofactorului. Sunt necesare cel puțin ⌈396/(Q−865)⌉ asemenea grupe. Pentru un pas obișnuit din n în m=n−1, tarifez numai m produse pentru actualizarea restului și m pentru înmulțirea cofactorului copilului cu câtul liniar. Acesta este un tarif optimist pentru programul separat. Într-un apel se plătesc 2×Σₘ₌₁¹⁶ m=272 produse la 42 T. Am dat gratuit pivoții, inversările, toate cele 409 rânduri cu salt, aplicarea pe date, restaurările și întreg returul. Chiar așa, cel mai bun dintre cele 92 praguri este **311,947658 miliarde la 945 Q**, cu cinci grupe și 56.891,855 T. Nu se aplică unei recurențe care transferă stare între grupe, oprește reconstrucția anticipat sau operează cu locatorul rescris.

**Păstrarea recurenței euclidiene comune și folosirea noii împachetări.** Pentru acest al treilea program am folosit tariful explicit din experimentul euclid17 și prețurile celulelor din #76. Sunt tarife pe operații separate. Pentru margine, h cere o diviziune de vârf și 17 actualizări, iar transformarea celor trei cuvinte după κ are două scalări și două adunări cu produs. Fiecare diviziune se taxează aici drept un produs. Pentru κ permit distribuirea gratuită din celule. Nu includ diferența specială a celulei zero, restaurările suplimentare, salturile coerente ori fazele noi.

| Operații disjuncte pe rând normal | Dus T | Retur T |
|---|---:|---:|
| Recurența euclid17 pentru cele două rânduri și locator | 41.412 | 41.412 |
| h și y₀ | 756 | 756 |
| Transformarea marginii r, h | 168 | 168 |
| Opt celule Hermite, la 297 și 726 T | 2.376 | 5.808 |
| **Total** | **44.712** | **48.144** |

Rezultă 92.856 T pe traseul normal. Dacă dau integral gratuit cele 409 rânduri cu salt, rezultă 92.485,120 T pe distribuția locală și 309,581820 miliarde la 889 Q. Acesta este un filtru de cost al recurenței separate cu împachetarea nouă. Nu atribui acest preț unei viitoare implementări comune a celor patru coloane.

## Verificări și domeniu

- Am pornit de fiecare dată de la (D,N) fizic. Am refăcut K₇₆ prin coordonate Hankel și împachetarea ponderată, l-am comparat cu produsul direct prin R_H, am verificat relația modulară în ambele baze și am refăcut N din (D,K₇₆) prin inversă la locurile publice și produse Bézout. A doua inversă directă a folosit coloana inițială a matricei de retur. Toate comparațiile au trecut pe cele 102.400 de probe ponderate și cei 14 martori istorici. Aceștia sunt 14 rânduri distincte, fără o nouă calificare pe probe oficiale.
- Amprenta SHA-256 a ieșirii în scara #76 este `7087d4bccdcd295a2d1fd57295b33a8cdd309cb537d18a90d7417aead4fd0285`. La R apar 23 de grade 31 în eșantionul ponderat, la R_H sunt 29. Restul au grad 33. Pe recurența completă apar 409 cazuri cu un pivot lipsă. Cei 14 martori istorici au grad 33 în ambele reprezentări și niciun pivot lipsă. Codificarea fără registru de grad și inversa au trecut pe toate 102.414.
- Am testat toate cele 35 de coloane pentru fiecare dintre cei 34 de locatori din cele 17 perechi și pentru L=1+t(X+5)P(X), unde A are în comun cu P toți factorii săi. Totalul este 1.225 de probe. Separat am folosit câte un exemplu cu umplerea reală pentru fiecare greutate 0…35, înmulțind locatorul cu o scară nenulă. Am verificat că L este unitate la fiecare loc public prin norma lui L² și că (LR)′=1. Nu înlocuiesc umplerea fără factori multipli cu o putere repetată a lui X.
- Identitatea cu patru coloane și inversa fără L la intrare au trecut pe 1.038 de rânduri native, inclusiv cei 14 martori, și pe cele 1.225 de probe de bază. Eliminarea de referință a necesitat patru schimburi de rânduri la probele native și 9.800 la cele construite. Aceste schimburi depind de date.
- Reproducerea folosește exclusiv `python -I -B ..\guard.py check.py` din acest director, cu mediul din mandat. Procesul final a raportat 286.314.496 octeți RSS la vârf și un singur nucleu. Timpii și memoria lipsesc intenționat din recipisa deterministă. Sunt patru fișiere de predat, fără scrieri în alte directoare.

**Decizie.** Am obținut o împachetare ponderată fără împărțire auxiliară prin A la locurile publice, o reprezentare fără ambiguități a dualului scurt și identitatea cu patru coloane. Niciuna nu justifică un build în forma măsurată. Rămâne deschisă realizarea comună în care coeficienții generatorului și registrele pe care acționează se schimbă pe parcursul aceleiași recurențe. Costurile circuitului, curățarea spațiului auxiliar și semnele HMR nu au fost verificate pe porți.


## Proveniență

Lucrare originală sub Apache-2.0. Aritmetica și probele vin din interfața comună a consiliului, conform BRIEF. Mențin atribuirile din NOTICE al etapei precedente pentru Syed Asad Ali și colaboratori, James Barlow și echipa compilatorului. Implementarea folosește exclusiv funcțiile aritmetice partajate și datele permise. Niciun apel către un generator sau verificator de competiție.

