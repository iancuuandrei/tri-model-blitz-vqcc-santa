<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum folosim doi numitori consecutivi

[Rezultatul rundei](../RESULTS.md) · [Dovezi numerice](../RESULTS.json) · [Contract și notații inițiale](../BRIEF.md)

## 1. De la împărțirea cozii la adunarea unei serii

Toate seriile sunt în GF(4096), în ordinea crescătoare a puterilor lui z. Prin [P]ᵢ,ₙ înțelegem cele n poziții ale lui P care încep la i. O înmulțire variabilă în corp este M. Pătratul este liniar peste GF(2). Folosim litere mici d, q, e pentru un numitor, rândul anterior și reziduul cu scară reciprocă din [recurența precedentă](../../free_width_arch_03/chair/RECIPROCAL.md). La gradul m, aceste obiecte ocupă m+1, m și 70−2m cuvinte.

Pentru e nenul, fie h=1+ord_z e și U=e/z^(h−1). Un avans are forma

    f = 1/(d U) mod z^(h+1)
    a = f d + z^(h+1) q            b = z^(h−1) d
    z^(h+1) d e′ = a U + 1.

Termenul liber al lui d este nenul. Zeroul terminal nu intră în această diviziune. Cu X=e/d obținem

    z^(2h) X′ = X + z^(h−1)/(d a).                                  (1)

Astfel o singură adunare deplasată actualizează coada. Pentru perechea sau grupul consumat, X=z^(h−1) U/d. Din X obținem f prin inversa lui d²(X/z^(h−1)) la precizia h+1.

La retur h=1+ord_z b, d=b/z^(h−1), f=a/d mod z^(h+1), iar q=(a+fd)/z^(h+1). Ecuația (1) reface X. În programul [xwalk.py](xwalk.py) am extins operația la toate nodurile, inclusiv salturi și tăieturi diferite de 18. [Recipisa](../receipts/xwalk.json) verifică valorile și restaurarea. Evaluarea lui 1/(d a) are cost neliniar.

## 2. Schimbarea de coordonate care permite pornirea direct din momente

Folosesc al doilea reziduu C=(1+z² q e)/d și produsul

    H = e C = (e+z² q e²)/d = X + z² d q X².                         (2)

Acesta este punctul comun cu [analiza Hankel](../astra_hankel/REPORT.md) și [analiza pe parități](../astra_jet/REPORT.md). La origine, d=1 și q=0, deci H este exact vectorul S al celor 70 de momente. La ieșire e=0 implică H=0. La orice altă tăietură, e=dH+z² q e² este un sistem strict triunghiular în necunoscutele e. Coeficientul lui e² folosit pentru poziția i provine din poziții de cel mult (i−2)/2. Nu apare nicio alegere de rădăcină.

Prin substituție, C′=(1+z² b e′)/a=U, iar z^(h+1)e′=f U+C. Rezultă

    z^(2h) H′ = H + z^(h−1) f U².                                    (3)

Pentru un pas unitar, f=L+Mz și H=(x,y,…). Avem

    L=1/(d₀² x)               M=y/(d₀² x²)
    a₀=1/(d₀ x)               a₁=M d₀+L d₁
    H′[0:2] = H[2:4] + (x,y) (d₁/d₀ + y/x)².                           (4)

Fiecare pereche suplimentară de indice j≥1 primește (x,y) (eⱼ/(d₀ x))², aplicată la pozițiile 2j și 2j+1 înainte de eliminarea primelor două cuvinte. Pentru coordonata X, în plus față de (4) trebuie adăugat x²(d q mod z²) la perechea următoare. Cele două reprezentări au aceleași prime două poziții, dar au cozi diferite. Eliminarea acestui termen explică diferența reproductibilă dintre [xpair.py](xpair.py) și [hpair.py](hpair.py).

## 3. Identitatea de grup, inclusiv când un salt traversează tăietura

Notăm cu D,Q rândurile de la intrarea grupului și cu A,B rândurile curente, după un avans total de t grade. Produsul ordonat al matricelor de pas are prima linie (F,z²V). Identitățile sunt

    A = F D + z² V Q,         deg F ≤ t,        deg V ≤ t−1
    z^(2t) X′ = X + V/(D A).

Dacă coborâm printr-un pas de grad h, coeficienții acumulatorului pornesc din F=1, V=0 și sunt înlocuiți simultan cu (F f + z^(h+1) V, z^(h−1) F). Regăsim F și V din cele două rânduri curente. Cu (2) și anularea termenilor încrucișați la pătrat,

    H + F V/A² = z^(2t) X′ + z^(4t+2) D Q (X′)².                      (5)

Pentru un nod (i,k,b], fie l gradul efectiv de intrare și m cel de după copilul stâng. Definim t=m−l, s=2(k−m), n=2(b−k). Când nu există avans, transferul este identitatea. Când există, primele s poziții ale lui H′ au fost deja calculate în stânga. O nouă treaptă care ar fi încăput în acel copil a fost consumată, deci ord_z X′≥s/2. Acest fapt rămâne adevărat și când s>0.

Pentru n≤4, termenul final al lui (5) începe, după deplasarea cu 2t, cel mai devreme la s+2t+2≥s+4. Dacă T este fereastra încă neatinsă, atunci

    Z = T + [FV/A²]_(2t+s,n) = [X′]_(s,n).

La n=2, [H′]_(s,n)=Z. La n=4, adăugăm doar în perechea superioară a lui Z perechea [AB]_(0,2) înmulțită cu pătratul lui X′[s/2]. Când s=0 acest scalar este Z₀. Când s>0 el este H′[s/2] din partea deja calculată. În ambele cazuri, inversa face mai întâi aceeași corecție a perechii superioare, apoi același XOR al deplasării. Vechii D,Q nu mai figurează în expresia finală pentru aceste ferestre. Programul de referință îi regenerează la coborârea după F,V și nu atribuie cost zero acestei traversări.

Pentru singura fereastră de șase poziții din vechiul arbore, s=0. La t=1 termenul z⁴ D Q (X′)² mai contribuie la ultimele două poziții. [hwalk.py](hwalk.py) îl include explicit. [raw35.py](raw35.py) pornește din gradul zero cu nodurile de patru poziții (0,k,k+2] la toate valorile impare k=1…33 și cu noduri de două poziții în interior. Astfel evităm pregătirea separată a lui H la gradul 18. La originea fiecărui nod mare avem D=1, Q=0, F=A. Fereastra adunată este o proiecție a lui V/A.

**VERIFIED, calcul pe cuvinte.** Algoritmii X, H la 18 și H de la 0 au aceeași amprentă finală normalizată pentru (D,Q) pe fiecare dintre cele trei loturi. Ultimul algoritm reconstruiește direct cele 70 de momente inițiale din starea de ieșire. Pentru lotul ponderat a efectuat 3.177.503 avansuri unitare și 731 de grad doi. În 129.118 transferuri a rămas un subinterval în stânga. Tăieturile inițiale diferite pot duce la scări nenormalizate diferite, așa că verificăm egalitatea după normalizare și păstrăm scara fiecărui traseu în propria inversă. [Date pentru toate gradele](../receipts/raw35.json)

## 4. Circuitele locale și ce se află pe fire

Un rând ocupă 71×12 biți cuantici de date plus un control c. La interior, inversa mascată u=c/d₀ ocupă încă 12. Rămân 24 de fire pentru operații până la 889 Q. Inversa lui zero este extinsă cu valoarea zero numai în implementarea controlată și în verificarea răspunsului terminal nul.

În [xgate.py](xgate.py) păstrăm pe ramura inactivă x în locul lui u și y în locul pachetului de ieșire t. În timpul interpolării ambii multiplicatori sunt zero pe acea ramură. Pe traseul activ formăm t=d₀ x, a₀=1/t, M=a₀² y, L=u a₀. Interpolarea rândului superior folosește L și M. Temporar a₀=d₀L poate fi măsurat și faza plătită din d₀,L. Locul lui permite trecerea de la M la d₀ M înaintea termenului L d₁. După restaurarea termenului liber, t devine inversa purtată. Costul interior este 42(m+1)+363 T pe sens, cu inițializarea și eliberarea externă contabilizate separat.

În [hpair.py](hpair.py) folosim c/x la pivot și îl folosim din nou la formarea pantei din (4). Prețul interior pentru două ieșiri suplimentare este 42(m+1)+576 T pe sens. În coordonatele X există încă cinci produse și o mască, 222 T pe sens. Comparând cu rândurile vechii arhitecturi pe 25, 27, 29, 31, 33, rezultă 2.520 T mai puțin în total pentru H. Diferența privește numai operațiile locale cu interfețele respective.

### Prefixul legat direct din momente

La m=0, q este vid și d=1. Înainte de schimbul controlat, registrul temporar conține cei doi coeficienți ai lui f. Produsele f eⱼ² se însumează în ordine descrescătoare a destinațiilor, astfel încât nicio sursă să nu fie consumată prea devreme. Pentru gradele următoare calculăm temporar Wⱼ=eⱼ/d₀+(dⱼ/d₀)x, considerând dⱼ=0 în afara rândului. Apoi r=(c/x) Wⱼ+u dⱼ produce exact eⱼ/(d₀ x) pe ramura activă. Facem adunările r²(x,y) din (3), plătim semnele HMR ale lui r și refacem intrările temporare.

La gradul 7, termenul din e₁² are nevoie de o înmulțire suplimentară. [seven_rows.py](seven_rows.py) utilizează temporar cuvântul ocupat c/x. Dacă îi adăugăm u q₀ între două utilizări ca factor al aceluiași e₁², contribuția datelor inițiale se anulează. Apoi îl restabilim. La nicio treaptă din prefix nu este furnizată o copie a momentelor deja consumate.

| Prefix închis, c furnizat | T pe sens | Q maxim | Probe ponderate active | Perechi semn HMR și intrare |
|---|---:|---:|---:|---:|
| [0→3](../receipts/prefix.json) | 1.491 | 889 | 102.338 | 65.557.608 |
| [0→5](../receipts/five_rows.json) | 4.281 | 889 | 102.280 | 144.721.512 |
| [0→7](../receipts/seven_rows.json) | 9.927 | 889 | 102.224 | 278.310.600 |

Fiecare rând din tabel este o simulare distinctă cu 103.078 de cazuri. Pe ramura inactivă cerem identitate pe date ocupate. La trecerea de la 5 la 7, cele două rânduri suplimentare costă 1.485 T pe sens. Diferența 9.927−4.281−1.485=4.161 T este costul suplimentar al legăturii în acea implementare. Nu este o limită inferioară.

### Opririle timpurii

[Observația despre control](../astra_cuts/REPORT.md) se extinde la acest pivot. Dacă reziduul întreg este zero, f devine zero în porțile mascate. Datele nu se schimbă, iar pachetul devine zero. La întoarcere, coeficientul vechi al numitorului este încă disponibil în registrul fizic. Cazul a=0, b≠0 al capului de reziduu indică o altă ramură. Un control de oprire nu poate substitui o treaptă de grad mai mare.

În [absorbing.py](absorbing.py) fiecare segment primește același bit de admisibilitate pentru traseele fără salturi și se compară cu recurența independentă. Se verifică amprentele aceluiași pachet la intrarea și ieșirea segmentelor vecine. 101.669 de probe ponderate sunt active, dintre care 98.875 se termină înainte de gradul 35. Au trecut și toate cele 14 istorice și 33 din 664 de probe dirijate pe ramura activă. Au fost verificate 1.007.484.372 de perechi semn–intrare. Cele 15 legături matematice dintre aceste segmente sunt pregătite extern. Testul nu construiește controlul și nici nu plătește circuitul pentru salturi. Rezultatul unui test pe segmente separate nu se însumează cu prefixul 0→7 ca o economie.

## 5. Cât costă o proiecție și de ce accesul încă lipsește

Pentru o graniță regulată la m impar, fie S vectorul brut și A,B perechea vie. În cazul t=m și n=4 avem

    X_m[0:4] = T + [A² S[:2m]]_(2m,4) / J₄(A²),

unde J₄ înseamnă reducerea modulo z⁴. Produsul A V are grad sub 2m. Fiecare paritate cere două diagonale consecutive ale unui produs de lungime m. [project35.py](project35.py) verifică transformarea pe perechile de vectori ai bazei și pe intrările reale care ating granița. În varianta aritmetică se plătesc m+1 produse pe paritate, cu o excepție la m=1.

În [parity.py](parity.py), pentru **o paritate furnizată**, se pot acumula w₀,w₁ în exact două cuvinte. În evaluarea Vandermonde, constantele sunt înlocuite prin rădăcinile lor pătrate înainte de ridicarea întregii combinații la pătrat. Cu t=c/A₀, contribuțiile sunt

    δ₀=t² w₀                    δ₁=t² w₁ + A₁² t⁴ w₀.

După folosirea lui w₁ îi ștergem semnele din produsele diagonale originale. Pe firele eliberate calculăm t⁴ w₀. Costul pentru fiecare paritate este 42(m+5) T, măsurat la m=5,25,33. Cu ambele parități și încă 222 T pentru folosirea intrării X în loc de H pe rândul următor, tariful unor operații distincte devine 84(m+5)+222 T pe sens. Nu avem o implementare care aduce gratuit operanzii pe acele porturi.

Pe un eșantion de 2.048 de traiectorii reale fără salturi, rangul afin binar al stării, inversei și prefixului brut este 864+24m pentru m=3,5,…,33. La 33 rangul este 1.656. Numai cele patru corecții împreună cu starea și inversa au rang 912. Aceasta exclude citirea afină simultană la 889 Q. Nu exclude operații succesive sau codificări neliniare. Fiecare probă fizică de paritate înlocuiește poziții de date prin valorile cerute. Chiar dacă proba izolată încape în 889 Q, programul complet nu are voie să piardă acele poziții.

## 6. Cum se calculează scenariile

[Registru pentru cinci grade](../receipts/ledger.json) · [Recalculare cu șapte grade](../receipts/stress.json)

Refacem prețul de la gradul zero, așa că scoatem din formula veche exact 62.220+28.392+4.284=94.896 T înainte de a introduce noua parte frontală. Costul celorlalte componente rămâne același ca în arhitectura studiată. Prețul de 6.084 T al capetelor rămâne o ipoteză. Compatibilitatea cu etapa centrală nu este demonstrată.

Pentru șapte grade, suma celor 35 de rânduri și a primelor trei legături, fără închiderea artificială a fiecărui segment, este 96.714 T dus și întors. Adăugăm 6.084 T și obținem 102.798 T. Pentru celelalte 14 legături, tarifele de proiecție condiționate însumează 65.016 T. Convenția de sensibilitate moștenită adaugă câte 1 T pentru fiecare bit de rang peste 888, la fiecare legătură și în fiecare sens, adică 12.768 T. Acest tarif este o ipoteză numerică. Nu există o regulă fizică prin care un fir absent se înlocuiește cu o poartă.

Aceste convenții explică limita testului. Algoritmul care reface coeficienții din cele două rânduri curente este corect la nivel de cuvinte. Cel care obține prețul mic cere momente vechi pe care nu știm să le furnizăm suficient de ieftin. Contabilitatea nu atribuie simultan primului algoritm costul celui de-al doilea. Numai termenii de forma L dⱼ cu j≥2 din recalcularea explicită a tuturor rândurilor celor 15 legături după prefixul de cinci ar însuma 3.125 de produse pe sens pe traseul unitar. Acesta este un exemplu de program lent, fără pretenția de a limita alte implementări.
