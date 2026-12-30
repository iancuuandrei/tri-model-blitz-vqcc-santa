<!-- SPDX-License-Identifier: Apache-2.0 -->
# Fᵣ cu selector XOR și împărțire comună pe parități

**VERIFIED pentru porțile de după selecție și de dinaintea ștergerii ei.** Pentru toate cele 17 valori impare de la 35 la 3, varianta care primește primele două rădăcini ordonate costă **35.448 T dus și retur**. Două împărțiri sintetice cu aceeași ștergere HMR a resturilor ar costa 48.552 T. Economie de **13.104 T** pe aceeași interfață. Cu selector simetric direct sunt **32.802 T**. Niciunul dintre prețuri nu conține selectorul.

| Interfață XOR | Fᵣ însumate | Inverse însumate | Semne HMR pe o intrare, ambele sensuri | Subtotal cu componentele anterioare, PROJECTED |
|---|---:|---:|---:|---:|
| s,p | 17.136 | 15.666 | 1.920 | 233.576 |
| a,b | 17.808 | 17.640 | 1.620 | 231.819 |

**PROJECTED pentru Q=876 și zero erori.** Cu înlocuirile din §3 și §4, subtotalul ajunge la **185.409 T** dacă selectorul dă a,b și **189.350 T** dacă dă s,p. Condiția exactă pentru ținta sub 290 B este

\[
 T(H)+T(H^{-1})+2\sum_{r=3,5,\ldots,35} S_r^z
 < \begin{cases}
  131\,827{,}432078 & z=(a,b),\\
  127\,886{,}432078 & z=(s,p).
 \end{cases}
\]

La același H, avantajul de 3.941 T al interfeței a,b dispare dacă cele 34 de apeluri ale selectorului explicit costă cu cel puțin atât mai mult, în total, decât cele simetrice. Nu am un preț pentru aceste apeluri sau pentru H.

**Prima operație lipsă.** Definim \(U_r^z:(D,Y)\mapsto(D,Y\oplus z(D))\), cu \(z=(a,b)\) sau \(z=(s,p)\), fără fază și fără rest. Sunt 24 de fire pentru Y. Cer două apeluri la fiecare r. Primul primește D intact și Y nul. Al doilea primește D deja reconstruit și Y încă viu. Acesta din urmă curăță Y. Prețul necunoscut este \(S_r^z\) pe apel, inclusiv pregătirea internă din D, comparațiile, ordinea și toate dezalocările. Un circuit care cere altă intrare trebuie să plătească și acea conversie. Semnul unei simple măsurări a lui Y nu este rambursat de reconstrucția lui D.

Cu \(i=35-r\), baza vie L este 840 pentru \(i<6\), apoi \(855-3i\). La ambele apeluri selectorul mai are \(876-L-24\) fire curate, adică **12 la r=35, 33 și 31**, până la 93 la r=3. Niciun moment nu servește drept fir murdar. Cei doi acumulatori se mută în locul eliberat prin ștergerea a două cuvinte din D. Toate permutările de fire sunt fixe. Nu cer informații clasice despre date.

## 1. Împărțirea descrescătoare

Fie \(m=r-2\), \(q=X^2+sX+p\), \(D=qC\), \(C_m=1\). Elimin mai întâi termenii monici din capătul superior. Lucrez pe perechile \(j=m-2,m-4,\ldots,1\), cu \(x=d_{j+2},y=d_{j+3}\). Fac trei acumulări în această ordine.

    d[j+2], d[j+1] ⊕= s·y       (acum x = Cⱼ, y = Cⱼ₊₁)
    d[j+1]         ⊕= (p+s)(x+y)
    d[j], d[j+1]   ⊕= p·x       (omit ținta d[1] la j=1)

Distribuirea aceluiași produs la două destinații se face prin conjugare CX. Produsele se extind în câte 42 CCX. Cuvintele d[0],d[1] rămân cele inițiale. Le șterg bit cu bit prin HMR și corecții Z sau CZ condiționate pe \(pC_0\) și \(sC_0+pC_1\), cu \(C_1=1\) la m=1. În acest caz las și contribuția monică p pe d[1]. Costul este \(3(m-1)/2\) produse.

Pentru a,b calculez p cu încă 42 T în 12 fire și s prin CX. Șterg p pe a,b vii. Excepția m=1 la dus folosește direct \(D_0=D_1C_0+sC_0^2\), \(D_1=sC_0+ab\). Pătrarea este liniară pe biți. Acest caz folosește tot selectorul. Reperul cu două treceri Ruffini pe a,b are \(2m-1\) produse la dus după HMR și \(2m+1\) la retur.

**Limită restrânsă.** În modelul formal cu s,p și C independente, luăm un program care rezolvă C descrescător și propagă numai produse de forme liniare în s,p cu forme liniare în coeficienții deja rezolvați. Între obținerea lui \(C_j\) și a lui \(C_{j-1}\) trebuie cel puțin un produs pentru \(sC_j\). Dacă este unic, forma sa în s,p e proporțională cu s, fiindcă \(pC_j\) nu apare în această țintă. Două intervale consecutive cu un singur produs nu ar putea livra \(pC_j\) la \(C_{j-2}\). Din cele m−1 intervale, cel puțin jumătate cer încă un produs. Ating limita. Argumentul nu acoperă folosirea coeficienților nerezolvați, identitățile speciale pe promisiune sau factorizarea intercalată cu selectorul.

## 2. Reconstrucția prin interpolare și HMR

Inițializez d cu două zerouri urmate de C. Îl parcurg de jos în sus în blocuri de B coeficienți, ultimul eventual mai scurt. Pentru un bloc \(A=\sum_{i<B} c_iX^i\), adaug \((p+sX)A\) în B+1 ținte, dintre care ultimele se suprapun peste surse. Aleg B puncte fixe distincte, \(G=\prod(X+\alpha)\) și bazele Lagrange \(L_\alpha\). Identitatea exactă este

\[
 (p+sX)A = \sum_\alpha (p+s\alpha)A(\alpha)L_\alpha+s c_{B-1}G .
\]

Copiez primii B−2 coeficienți în ținte curate. Cele B produse finite actualizează țintele 0…B−1 fără să atingă sursele. Înainte de ultimul produs, șterg sursele vechi \(c_i\), în ordine crescătoare până la B−3. Pentru fiecare bit HMR plătesc forma

\[
 c_i = d^{\rm prov}_{i+2}+s c_{i+1}+p c_{i+2}+G_{i+2}s c_{B-1}.
\]

Toți termenii sunt încă vii, iar coeficienții lui G sunt constanți. Acum produsul de la infinit poate modifica inclusiv \(c_{B-2}\). Blocul unitar folosește două produse. La sfârșit adaug contribuțiile monice. Cu \(W=24\) la s,p și 36 la a,b, iau \(B=2+\lfloor(876-L-W)/12\rfloor\). Prețul este \(m+\lceil m/B\rceil\) produse, plus formarea lui p la a,b. Copierea temporară și înlocuirea firelor sunt explicite în [tile](check.py).

## 3. Restul liniar înlocuiește evaluarea dublă

La a,b, după contracțiile cunoscute avem \(M_0=U+V,\ M_1=aU+bV\). Formez \(V=(M_1+aM_0)/s\) în M₁, apoi \(U=M_0+V\). Costă 42+117=159 T pe sens. La s=0 ambele valori sunt nule. Aceasta înlocuiește 288 și 289 T pe nivel, economisind 4.403 T. La s,p păstrez conversia anterioară cu ordonare numerică. Sloturile nule sunt la stânga, chiar și la \(D=X^r\). Cu un singur zero, \(a=0<b,\ p=0\).

Pentru m≥3 scriu \(C=qE+R_0+XR_1\). Împărțirea de la §1 actualizează acum și d[1] și adaugă \(pE_0,sE_0\) în cele două resturi. Obțin succesiv în R₀ valorile \(C(a), C(b), R_0\), adăugând \(aR_1,sR_1,bR_1\). Între adunări fac cele două transferuri de 117 T. Reconstruiesc C prin §2, pornind cu R în loc de zerouri. La m=1 folosesc doar CX pentru cele două evaluări. Valorile de transfer sunt zero dacă divizorul este zero, deoarece rădăcinile reale selectate sunt simple.

La s,p împart înaintea conversiei și refac C după transferuri. La întoarcere împart cu p format din a,b și refac C după conversia inversă. La a,b păstrez p între F și împărțirea lui C peste contracția de 24 fire, respectiv în ordinea inversă la retur. Când r≥5 elimin astfel ștergerea prematură și o recalculare a lui p, 16×42 T în total. Pe durata transferurilor îl păstrez numai când sunt disponibile 48 de fire temporare. Restul circuitului folosește exact lățimile din [registru](receipt.json).

**PROJECTED.** Scot o singură dată din 200.774 prețurile \(17(288+289)+2\cdot49.674\), rămânând 91.617 T. Cu F și inversele de mai sus, s,p dă \(91.617+32.802+41.340+40.979=206.738\). La a,b am \(91.617+35.448+38.685+39.357-672=204.435\).

## 4. Contopirea cu cele două contracții

Se poate sări chiar peste starea intermediară cu C înainte de transferuri. Pentru r≥11 pun \(n=r-4=2h+1\). În caracteristica doi

\[
 D=q^2 E+qR,\qquad q^2=X^4+s^2 X^2+p^2 .
\]

Separ coeficienții pari și impari peste \(Y=X^2\). Cele două câturi au h+1 și h cuvinte explicite, iar cel impar este monic. Pătrările se fac prin CX. Aplic perechile din §1, păstrând și restul de indice 1 al fiecărei parități. La N cuvinte explicite costă \(3\lfloor N/2\rfloor+(N\bmod 2)\) produse. Obțin \(R_0+sR_1,R_1\) la indicii 2 și 3, deci încă un produs dă R₀. Cele două semne pe cuvintele joase se plătesc din

    D₀ = pR₀ + p²E₀
    D₁ = sR₀ + pR₁ + p²E₁.

La retur, trei produse refac qR, apoi §2 în fiecare paritate reface D. Costul este \(3+n+\lceil h/B\rceil+\lceil(h+1)/B\rceil\) produse. Pe calea a,b se adaugă formarea lui p o dată la dus și HMR pe p la retur.

### Cele două momente de ieșire

Scriu \(\mathcal L(X^i)=S_i,\ P_j=\mathcal L(X^jE)\). Îmi trebuie

    M₀ = P₂ + pP₀ + sP₁ + R₀S₀ + R₁S₁
    M₁ = P₃ + pP₁ + sP₂ + R₀S₁ + R₁S₂.

Folosesc două cuvinte temporare pentru P₀,P₁ și scriu P₂,P₃ în \(S_{n+2},S_{n+3}\). La a,b, după ștergerea lui D₀,D₁, p și aceste două temporare ocupă exact 36 de fire peste bază. Pentru \(A=E+X^n\) folosesc n puncte finite și G de grad n din §2. Produsul \(A(\alpha)\mathcal L(L_\alpha)\) intră în toate cele patru ținte cu ponderi \(1,\alpha,\alpha^2,\alpha^3\). Pentru partea de grad mare fie \(A/G=e_0/X+e_1/X^2+e_2/X^3+\cdots\) și \(t_j=\mathcal L(X^jG)\). Corecțiile sunt

    0, e₀t₀, e₁t₀+e₀t₁, e₂t₀+e₁t₁+e₀t₂.

Primul calcul e \(e_0t_2\), cât timp \(S_{n+2}\) e intact. Celelalte patru produse sunt \(e_0t_0,e_1t_1,(e_0+e_1)(t_0+t_1),e_2t_0\). Pentru fiecare pereche de actualizări \((x l+y m,x m+y h)\) folosesc trei produse, începând cu \(y(m+h)\) înainte să modific h, apoi \((x+y)m\) pe ambele ținte și \(x(l+m)\). Cost total la dus **n+11 produse**. Șterg P₀,P₁ prin HMR cu semne date de \(S_{n+j}+\sum E_i S_{i+j}\) pentru j=0,1. Toate aceste momente au rămas intacte.

La retur scot termenii cu R. Notez cele două cuvinte mari H₀,H₁. Fac \(H_1\gets H_1+sH_0\) înainte și după evaluările finite și cele patru produse de coadă. Între ele, P₀,P₁ se formează din nou și H₀ pierde \(P_2+S_{n+2}\). Astfel H₁ a pierdut suplimentar \(s(P_2+S_{n+2})\). Acum pot inversa exact cele trei produse cu p,s, apoi termenul \(e_0t_2\). Șterg din nou P₀,P₁. Returul costă **n+13 produse**.

**Înlocuirea exactă.** La aceste 13 niveluri scot F și inversa, contracțiile în ambele sensuri și doar prima împărțire și ultima reconstrucție din §3. La a,b elimin din subtotalul înlocuit creditul deja acordat pentru p. Păstrez conversiile, transferurile cu R, constituirea lui C după transferuri și împărțirea lui C înaintea transferurilor de pe retur. La r≤9 păstrez §3. La s,p folosesc în §4 aceeași mărime de bloc ca pentru a,b, fără calculul lui p. Nu schimb H.

## 5. Dovezi și limite

**VERIFIED, §1–3.** Pe 102.400 de probe din distribuția wₖ² și 190 de cazuri dirijate, am testat ambele sensuri și ambele interfețe, inclusiv 36 de suporturi cu etichetele cele mai mari și familii Hankel singulare. Am comparat toate cele 34 de amprente, cu zero erori de valoare, restaurare sau HMR. [Registrul porților](receipt.json) include vârful local Q=876. Guard a măsurat 89.059.328 octeți RSS. La r=3 cu selector, perechea F și inversa reprezintă 126 T la a,b și 84 T la s,p. Se poate înlocui separat împreună cu cele două apeluri aferente.

**VERIFIED, §4 pe a,b.** [Registrul separat](quadratic.json) acoperă în ambele sensuri cele 13 niveluri de la r=11 la 35. Pe același lot am verificat toți coeficienții din R,E, ambele momente, restul momentelor neschimbat, restaurarea și toate cele 169.574.400 de semne HMR pe probele ponderate. Vârful local este Q=876. Guard a măsurat 120.688.640 octeți RSS. Cele două trasee de test împart operații. Numerele de semne nu se însumează. La r=35, noul bloc costă 3.780 T la dus și 3.948 T la retur în loc de 10.626 T cumulat. Pe 13 niveluri economisește 19.026 T la a,b. Pentru s,p am recalculat prețul aceleiași secvențe de porți, eliminând formarea și ștergerea lui p, pentru o economie proiectată de 17.388 T.

Fiecare HMR măsoară un bit t determinat de restul registrelor. Pentru fiecare rezultat clasic z, amplitudinea se înmulțește cu \(2^{-1/2}(-1)^{zt}\). Funcția t este explicit liniară sau pătratică pe firele rămase în toate ștergerile noi. Aplic Z și CZ condiționate de z, inclusiv termenii liniari proveniți din coeficienții monici. Rezultatul este uniform și coeficientul fiecărui z se anulează independent. Nu folosesc o probabilitate favorabilă pentru ramurile cu zerouri.

[check.py](check.py) reutilizează doar aritmetica, conversia ordonată și probele locale din [consiliul 2](../../pair_council_02/chair/check.py) și [consiliul 3](../../pair_council_03/chair/locator.py). Compar cozile monice și perechile cu [cele 34 de amprente anterioare](../../pair_council_03/receipts/locator.json). Fiecare caz provine dintr-un suport ordonat. În teste inserez numai răspunsul XOR la selecție după ce verific D complet în ambele sensuri. Cele două teste s-au executat local, în lansări separate sub guard. Punctul de intrare le rulează succesiv pentru reproducere. Nu am rulat verificatorul, nu am emis KMB și nu revendic un scor.

Reproducere în mediul din [mandat](../BRIEF.md), din directorul alocat.

    python -I -B ..\guard.py check.py
