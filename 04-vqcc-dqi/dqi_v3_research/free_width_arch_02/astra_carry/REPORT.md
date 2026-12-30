<!-- SPDX-License-Identifier: Apache-2.0 -->
# Un singur reziduu și doi continuanți

**Domeniu.** Codul Reed–Solomon fix din mandat, în caracteristica doi. Folosesc coeficienți crescători în z și completare superioară cu zero. Singurul rezultat certificat rămâne #76, 889 Q, 325266,92369466147 T, 306,231705418 miliarde. Nu propun build și nu atribui economii arhivei.

**Decizie.** Recurența funcționează cu un singur reziduu. Programul care rescrie toată coada după fiecare cât depășește bugetul. Numai cele două transformări triunghiulare pe coadă costă în medie proiectată 151.488,197 T dus–întors față de plafonul de 79.520,054 T la 889 Q. Primul pas obișnuit a fost verificat pe porți la 14.226 T pe sens și 888 Q. Ștergerea gradului terminal, verificată separat, costă 2.396 T pe sens la 889 Q.

## Recurența locală

La gradul j păstrez j cuvinte din D cu D₀=1 implicit, j cuvinte din Q și L=2(35−j) cuvinte din E. C este definit prin DC+z²QE=1 la precizia L. Nu îl scriu în registru. Pentru primul pivot nenul a=E[h−1], pun R=E/z^(h−1). Dacă E=0, opresc. Cer h≤L/2, ipoteză verificată pe intrările admise. Dacă primul coeficient nenul cade în a doua jumătate, nu există fracție proprie de dimensiunea cerută pentru acea coadă.

    g = a/(DR) mod z^(h+1)
    D' = gD + a z^(h+1) Q
    Q' = z^(h−1) D/a
    E' = ((D'E + a z^(h−1))/z^(2h)) / D mod z^(L−2h)

Într-adevăr C=1/D mod z^(h+1). Pasul euclidian pe (C,zE) ia capul lui C/R, adică g/a. Relația D'R=a mod z^(h+1) justifică deplasarea. Alegând C'=R/a și E'=(a C + gR)/z^(h+1) obținem D'C'+z²Q'E'=1 la precizia rămasă. Formula cu D'E elimină C și este valabilă inclusiv la Q₀=0 și m=0. Nu există o etapă de conversie la F. Pivotul coincide cu primul termen nenul al seriei locale, iar g recodifică datele necesare unui singur cât.

Pentru justificarea preciziei putem prelungi arbitrar E cu termeni superiori și lucra în serii formale. Matricea M=[[g,z^(h+1)/a],[a z^(h−1),0]] duce [D,z²Q] la [D′,z²Q′] prin înmulțire la dreapta și coloana (C′,E′) la (C,E) prin înmulțire la stânga. Determinantul este z^(2h). Notând prima coloană a produsului cu (v,u) și folosind DC+z²QE=1 obținem D_final E_inițial = u + z^(2k) D_inițial E_final mod z^(2r), unde k este suma salturilor din dreapta. Prima coloană a produsului în coordonate X=1/z dă continuanții. La oprire E_final=0 sau precizia este epuizată. După export avem D_final=D_inițial v+z² Q_inițial u și fracția cerută. În X fiecare matrice de pas este [[G,1/a],[a,0]] cu G=X^h g(1/X) monic. Determinantul unu asigură coprimalitatea, iar v monic și u propriu au gradul minim. Două astfel de fracții de ordin cel mult r care coincid la 2r momente sunt egale prin înmulțire în cruce.

## Inversă fără istoric

La terminal, cele 70 de poziții conțin D[1..35] și Q[0..34], fiecare completat cu zerouri. Gradul se citește ca max(deg D,1+deg Q). Dacă ambii coeficienți de la extremitate ar fi nuli pentru grad pozitiv, în X ambii continuanți ar fi divizibili cu X, imposibil la determinant unu. Pentru fiecare j>18 citim h=1+ord_z Q', a=1/Q'[h−1], D=a Q'/z^(h−1). Împărțirea monică în X a lui d' la d dă G și rest a q. Niciun cât anterior nu intră în operație.

* Pentru restaurare locală pornim cu E'=0 la precizia terminală și refacem E=(a z^(h−1)+z^(2h) D E')/D'. Se oprește la primul j≤18 fiindcă tăietura este ultimul indice normal din acel interval.
* Pentru export pornim în X cu (v,u)=(1,0) și actualizăm (v,u)←(Gv+u/a, av). Copilul crește în cele 2h poziții eliberate. Cele două parcurgeri sunt alternative. Inversa ieșirii exportate este direct E=u/(Dv+z²Qu) la precizia 2r, cu dimensiunea m definită de interfață.

## Implementarea omogenă

În bucla înainte țin D=d/t, Q=q/t, E=e/s cu t=d₀. Scriu A=e[h−1], c=tA, B=c^h și R₀=e/z^(h−1). Pentru h>1 rezolv mai întâi R₀Y=A și apoi d·g=tY până la gradul h. În ambele sisteme țin coeficientul i înmulțit cu c^i. Astfel, pentru primul sistem, ponderile de recurență la distanța k sunt t c^(k−1) [z^k]R₀. În al doilea sunt A c^(k−1) dₖ. La final înmulțesc fiecare rezultat cu c^(h−i) pentru a forma G=B g. Temporarele sunt un cap de h+1 coeficienți recodat și câtul de h+1 coeficienți, fără produsul dR₀. La h=1 calculez direct G=(c,t e₁+A d₁), cu d₁=0 dacă j=0. Acest al doilea cuvânt coincide cu al doilea moment local înmulțit cu ts. Câmpul explicit_F_words din recipisă numără doar cuvintele unei conversii separate. La h=1, echivalența locală privește două cuvinte, pivotul existent și acest coeficient al câtului. Aici G este în z și are scară, distinct de polinomul monic în X folosit la export.

    d' = s G d + B A z^(h+1) q
    t' = s B t
    q' = s² t c^(h−1) z^(h−1) d

Pentru l=L−2h>0 rescriu descrescător sufixul lui e cu H=[d'e] de la indicele 2h. Apoi calculez crescător Wᵢ=t^i Hᵢ+Σⱼ₌₁ⁱ dⱼ t^(j−1) Wᵢ₋ⱼ și rescalez descrescător e'ᵢ=t^(l−1−i) Wᵢ. Atunci s'=t's t^(l−1). Pentru l=0 iau s'=1. Aceasta este pseudodiviziune fără inversări în avans. Normalizarea terminală și exportul folosesc inverse. Scările t,s adaugă două cuvinte la starea persistentă, înainte de temporare. Simularea pe cuvinte nu constituie o rețea de porți pentru ștergerea lor.

## Circuitul pentru un salt public

Folosesc varianta normalizată a recurenței, care șterge scara la fiecare pas. La intrare ordinea fizică este d=D[1..j], q=Q[0..j−1], apoi E=(0^(h−1),a,b,T), unde b are h cuvinte și T are l=L−2h. La ieșire sunt, în aceeași ordine a firelor, Q′[h..], D′[h+1..], Q′[:h], D′[1..h], E′. Fiecare specializare presupune j și h publice. Rutarea condiționată lipsește.

1. Copiez b₂…bₕ în cele h−1 poziții zero. O inversă scalară de 66 T furnizează simultan factorii a și 1/a. Scriu q←a q și b←b/a. La fiecare rescalare calculez produsul într-un cuvânt curat, schimb locurile și plătesc semnul măsurătorii cu produsul invers. Astfel niciun registru vechi nu este dat gratuit.
2. Inversez seria unitară 1+zb în loc. În caracteristica doi, trecerile cu k=1,2,4,8,… ridică seria curentă la 1+2^k. După ultima trecere exponentul este 2^(2k)−1, suficient fiindcă seria ridicată la 2^(2k) este unu modulo z^(h+1). Pentru h=1 nu este necesară nicio trecere. Actualizez descrescător astfel încât toate sursele sunt încă vechi. Când două surse coincid, copiez temporar una prin CX. Acum b conține β=D′[1..h].
3. Transform temporar β în g[1..h] prin XOR cu coeficienții disponibili ai lui d, apoi împărțire triunghiulară la D. Adaug în q partea peste h din gD și refac β. Sunt disponibile simultan D′=(1,β,q) și D=(1,d).
4. Înmulțesc T în loc cu D′. Refac b₁ original ca aβ₁ într-un cuvânt de lucru, folosesc cele h−1 copii și adaug [D′ R] de la h+1 printr-un produs de mijloc. Plătesc măsurătoarea cu aβ₁. Împart rezultatul în loc la D. Aceste operații includ atât citirea vechiului prefix, cât și scrierea sufixului. Un produs de mijloc folosește până la 36 auxiliare pe lângă cuvântul temporar.
5. Pentru ștergerea copiilor, inversez din nou seria unitară, aplic produsele cu a și restabilesc β prin încă o inversare. Transformarea (a,d)↔(1/a,d/a) produce cofactorul, iar o a doua inversă scalară șterge pivotul vechi. Returul parcurge transformările în ordinea inversă.

Pentru un pas de grad unu, β₁=E₁/a și g₁=D₁+β₁. D′₂…D′ⱼ₊₁ sunt suma dintre aQ, D₂…Dⱼ₊₁ și g₁D₁…g₁Dⱼ. E₀ este chiar primul coeficient al seriei locale, iar a g₁ ar da al doilea. Nu construiesc acel produs ca moment. În saltul general valoarea a și cele h cuvinte din g determină fereastra de 2h momente, dintre care h−1 sunt nule. Aceasta este informația unui singur cât. Nu există tablou de momente transformate, nici coadă C separată. La un salt terminal h=r informația unui singur cât poate cuprinde toate datele active, direct în forma rezultatului cerut.

## Contabilizarea exportului

În modelul normalizat presupun j,h cunoscute și t=35−j−h poziții de copil după pas, inclusiv completarea. Aplic involuția de la punctul 5 pentru a citi a și D. Împart capul lui D′ la D pentru g, folosesc produsul de mijloc pentru q și împart q și u la a. Cu v₀=1 adaug partea de ordin peste h din gv în zona lui u/a și transform g[1..h] triunghiular în capul lui gv. La final scalez v[1..t] cu a, refolosind a și zerourile de la Q′ pentru începutul numărătorului. Recalculez inversa scalară la grupuri separate ca să nu o țin în timpul operațiilor Toeplitz. Acest export are tarif pe operații și verificare pe cuvinte. Nu am sintetizat porțile întregului export.

În prețul pe traiectorie, pentru o trecere triunghiulară de lungime n, cu m subdiagonale, aplic minimul programării dinamice din biblioteca Neon pentru toate tăieturile binare. La o tăietură în a și b poziții, matricea dreptunghiulară dintre blocuri are costul mai mic dintre numărul termenilor activi și p+min(q,d)−1 produse, după eliminarea pozițiilor inactive. Aici p și q sunt numărul de ieșiri și surse, d numărul de diagonale active. Acesta este un tarif al programului separat ales. Fiecare produs de corp se taxează cu 42 T. Prețul pasului include inversarea valorii pivotului, toate rescalările, reconstrucția prefixului și ambele treceri pe sufix. Căutarea poziției pivotului, rutarea și controlul terminării rămân necunoscute.


## Ce date dispar la gruparea pașilor

**VERIFIED, obstacol pentru citirea afină fixă.** Consider o variantă amânată care rezolvă numai primele opt grade din dreapta la m=18, până la un indice normal 26. Nu modifică încă E[16..33]. Starea conține 26 de cuvinte ale fiecărui continuant normalizat și cele 18 cuvinte vechi de coadă. Pentru a aplica o singură ridicare la capătul blocului, formula telescopică cere

    E_nou = [D_26 E_vechi] de la 16 / D_18 mod z^18.

Numărătorul parțial u are grad sub 8 și dispare din această fereastră. La înmulțire pot participa toate cele 16 cuvinte deja consumate din E, iar la împărțire doar primele 17 subdiagonale ale lui D_18. Analizez implementarea care pretinde citirea tuturor acestor cuvinte simultan prin funcții afine fixe pe biți. Testul reține exclusiv pentru măsurare primele 3.072 de rânduri ponderate selectate de cod la acest indice. Coeficienții au fost injectați liniar în celule de 16 biți, ultimii patru fiind zero. Eliminarea binară pe diferențele față de primul rând dă următoarele ranguri.

| Citire simultană | Cuvinte | Rang afin |
|---|---:|---:|
| Starea după bloc, înainte de actualizarea cozii | 70 | 840 |
| Starea plus E[0..15] vechi | 86 | 1.032 |
| Starea plus D_18[1..17] vechi | 87 | 1.044 |
| Toate | 103 | **1.236** |

Chiar dacă starea codificată inițial se produce neliniar, orice citire afină din w biți are rang afin cel mult w. Exemplul finit exclude această cerință simultană în tot intervalul 889…1.150. Deficitul este de 347 de biți la 889 și 86 la 1.150. Citirea succesivă, o formulă care nu folosește toți operanzii sau regenerarea neliniară schimbă ipoteza. În pasul individual citirile sunt succesive, iar Q′, cu scara potrivită, recuperează D.

## Ce s-a verificat

**VERIFIED, pe cuvinte.** Toate cele 102.400 de probe ponderate, 14 istorice și 631 dirijate au restituit exact (D,Q,E) din terminalul completat. Separat, am exportat (D,Q,u,v), am comparat u și v cu referința permisă și am recuperat E numai din ieșire. Zero diferențe. Referința care formează F se apelează numai după cele două recuperări. În cele 631 dirijate apar toate tăieturile 0…18, toate gradele terminale 0…35, 154 de cazuri m=0 rezolvate prin aceeași recurență și 172 fără copil activ. În cohorta ponderată sunt 1.335.501 de tranziții, dintre care 302 cu h=2. Tăietura este 17 pe 38 de rânduri și 18 pe restul.

La avansul omogen, t terminal diferă de 1 pe 102.380 din 102.400 de probe ponderate. Pentru s terminal numărul este 99.564, iar pe 2.818 tranziții către precizia zero s anterior este diferit de 1. Resetarea lui s la 1 când dispar datele și normalizarea lui d,q sunt operații numerice. Două cuvinte de scară duc datele persistente la 864 Q. După încă șase biți de grad rămân 19 fire la Q=889. Nu atribui acestui algoritm un preț de circuit reversibil. Circuitul normalizat de mai sus elimină explicit pivotul scalar în fiecare pas public.

**VERIFIED, un singur pas normalizat la dimensiuni publice.** Testez direct perechea D′,Q′ și întregul E′, apoi introduc o fază liniară martor, execut inversa, compar toate firele și verific fiecare semn HMR separat. Lățimea include cele 840 de fire ale datelor. Fiecare linie din tabel descrie un program separat.

| j | h | Ponderate | Istorice | Dirijate | T pe sens | Q maxim | HMR pe sens și rând |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 1 | 102.343 | 14 | 245 | 14.226 | 888 | 3.498 |
| 18 | 2 | 19 | 0 | 5 | 13.680 | 888 | 3.546 |
| 17 | 2 | 38 | 0 | 4 | 14.352 | 888 | 3.714 |
| 16 | 8 | 0 | 0 | 1 | 14.520 | 888 | 3.162 |
| 0 | 35 | 0 | 0 | 1 | 59.418 | 882 | 510 |

În testul pașilor s-au verificat **718.293.120 de semne HMR**, fără erori de valoare, fază sau auxiliare. Din probele dirijate 256 au un pas testat pe porți, 172 nu cer tranziție și 203 cu tranziție activă au doar verificarea pe cuvinte a acesteia. Niciun rând ponderat sau istoric nu lipsește din testul primului pas. Poziția pivotului h și gradul j sunt publice în fiecare test. Cei 888 Q nu includ registre de ramificare. Chiar și numai șase biți suplimentari de grad păstrați pe durata vârfului ar duce la 894 Q.

Pentru j=18, h=1, pe sens, plătesc 864 T pentru normalizare, 756 pentru partea înaltă a lui D′, 5.418 pentru înmulțirea cozii, 882 pentru recitirea prefixului, 5.418 pentru împărțirea cozii și 888 pentru scrierea lui Q′ și ștergerea pivotului. Totalul de 14.226 T include 456 SWAP de biți, 1.447.096 CX și 73.163 CZ condiționate de măsurători la prețul modelului.



### Ștergerea gradului terminal

**VERIFIED, circuit separat.** În perechea completată (D,Q), testez în ordine descrescătoare dacă toate perechile (Dᵢ,Qᵢ₋₁) de la indicele i la 35 sunt nule. Fie Zᵢ indicatorul acestui eveniment. Pe registrul de șase biți adun prin XOR 35, apoi i XOR (i−1) sub controlul Zᵢ. Pentru gradul j exact indicatoarele cu i>j sunt unu. Suma se reduce la j. Același circuit șterge j sau îl produce din zero, fără niciun istoric.

Țin 16 indicatoare la capătul înalt, până la Z₂₀. Refac în sens invers primele 15 calcule, păstrând numai Z₂₀. Calculez și eliberez cele 19 indicatoare joase și reconstruiesc primele 15 pentru a putea curăța întregul lanț înalt. Primul test costă 23 T, iar fiecare conjuncție cu indicatorul anterior costă 24 T. Prețul pe sens este 2 × (383 + 359 + 456) = **2.396 T**. Vârful este 840 + 6 + 20 + 23 = **889 Q**, incluzând registrul de grad.

Am inițializat gradul de control din ordinul minim al perechii de referință plus m. Pe toate cele 103.045 de intrări, circuitul l-a șters cu păstrarea perechii, apoi l-a refăcut exact după inserarea fazei martor. Cei 2.296 de biți HMR pe sens și rând au dat **473.182.640 verificări** fără diferențe. Împreună cu testele de salt sunt 1.191.475.760 de verificări de semn în module separate. Acest test rezolvă ștergerea gradului la terminalul deja aliniat. Obținerea acelui aranjament pe trasee de lungimi diferite și controlul salturilor rămân de implementat.

## Rezultatul pentru buget

**PROJECTED.** Pentru fiecare dintre cele 102.400 de trasee ponderate adun tarifele de pas la (j,h) întâlnite, în ambele sensuri. Numărul mediu de pași este 13,042002. Într-un sens fiecare din cele două treceri triunghiulare atinge în medie 255,50875 poziții de sufix, cu multiplicitate. Acord gratuit alegerea traseului. Acesta este un model favorabil pentru programul separat. Media unor programe alese după date nu este o măsurătoare a unei rețele controlate.

| Operații disjuncte | Media proiectată dus–întors în T |
|---|---:|
| Înmulțirea și împărțirea sufixului | 151.488,197 |
| Produsul cu prefixul consumat | 20.710,193 |
| Restul pasului, inclusiv scrierea continuanților și scara | 85.810,427 |
| **Avansul la terminal** | **258.008,816** |
| Exportul perechii normalizate cu refacerea stângii | 118.626,658 |
| **Înlocuirea conversiei și copilului drept** | **376.635,474** |

Subtotalurile sunt rotunjite separat. Pe calea completă cu 17 salturi unitare de la j=18, avansul și exportul însumează 453.552 T în ambele sensuri. Chiar și ignorând exportul, avansul mediu în această familie depășește cu 72.252,762 T plafonul de 185.756,054 T al întregului front la 889 Q. Acesta este un test al familiei de programe care actualizează întregul E la fiecare salt. Nu exclude o reprezentare care combină actualizările.

În comparația cu interfața cerută păstrez prețurile din mandat pentru stânga, celelalte operații de la rădăcină și S3 plus scanare. Nu scad din nou vechea fuziune. La 889 Q sunt 62.220 + 44.016 + 376.635,474 = 482.871,474 T proiectate pentru front. Adaug 132.891,804150 T și folosesc R₀=1,1912604648115832. Am evaluat toate cele 262 de lățimi întregi din 889…1.150. Minimul proiecției este **579,728 miliarde la 889 Q**. La 1.150 Q este 941,117 miliarde. Dacă dau gratuit toate operațiile programului candidat în afară de cele două treceri triunghiulare pe sufix, minimul este încă 367,756 miliarde la 889 Q. Plafonul pentru 290 miliarde este de 68.898,459 T la 889 Q.

Costurile totale pe porți, rutarea coerentă, faza întregului program, contractul S3 și economia netă rămân necunoscute. Citirea separată a gradului nu intră în proiecția favorabilă. Nu am rulat verificatorul competiției, nu am accesat ori generat KMB și nu am făcut operații externe.

## Reproducere

În directorul alocat, cu mediul PowerShell din mandat, singura comandă de cercetare este `python -I -B ..\guard.py check.py`. Codul scrie recipisa deterministă și predarea JSON. Seturile și operațiile de corp provin din biblioteca comună. Testele de porți folosesc simulatorul pe planuri de biți și primitivele Toeplitz Neon sub Apache-2.0, cu creditele Syed Asad Ali / Matt Liston / Arena pentru aritmetica din source76. Amprentele surselor importate, ale intrărilor și ale ieșirilor sunt în recipisă.


