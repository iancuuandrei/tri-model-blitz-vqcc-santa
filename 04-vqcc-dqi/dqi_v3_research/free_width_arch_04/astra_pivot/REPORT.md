<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra pivot • Inversa trece la pasul următor

**Verdict.** Cele două subcircuite verificate încap la 889 Q, dar singure depășesc bugetul comun cu 1.095,946 T. Menținerea aceleiași inverse de la un pivot la următorul prin întregul arbore dă **299,964173 B PROJECTED**, cu numai **38,054 T** rezervă. Nouă transferuri lungi ar trebui să lucreze fiecare cu doar 24 de fire curate. Nu avem implementarea lor. Verdictul de build este negativ.

**Domeniu.** Numai DQI RS structurat [4095,4025,71], corpul GF(4096) de caracteristică doi, cel mult 35 de erori nenule în poziții distincte. Folosesc aceeași tăietură la m = 18 sau 28 și un control c pentru întreaga secvență de trei avansuri unitare. La c = 0 toate cuvintele rămân ocupate și trebuie restabilite. Controlul, salturile și restul arborelui sunt exterioare circuitului. Singurul reper certificat rămâne arhiva #76, 306,231705418 B la 889 Q.

## Alegerea interfeței

Intervenția se mută în cele trei avansuri precedente. La **stânga** intră d, q, e = H || T cu lungimi m+1, m, 8. La **dreapta** ies a = d₃, b = d₂, Y cu lungimi m+4, m+3, 2. Rămân intacte celelalte 71 − (2m+9) cuvinte și bitul c. La întoarcere parcurgem traseul invers. Soluția nu este apelabilă separat după ce s-au consumat deja cele șase cuvinte. Nu se cere nicio copie a lui H la dreapta. Fiecare avans consumă două cuvinte și actualizează întregul rest local, de lungime 6, 4, apoi 2.

La un avans, x și y sunt primele două cuvinte ale reziduului. Scriu a₀ = 1/x, a₁ = y/x², f = a/d mod z², A = fd + z²q. Actualizarea satisface z²d E' = A E + 1. Prin substituție, z²Eⱼ = fⱼEⱼ₋₁ + Eⱼ₋₂ pentru j = 2,3 și z⁶d₀E₃ = d₃E₀ + f₃f₂ + z². Coeficienții 6 și 7 dau exact transferul cerut. Cele două recurențe scurte singure ar necesita recitirea reziduului precedent. Implementarea folosește triunghiurile curente, plătește transportul cuvintelor consumate și nu citește un astfel de reziduu. Astfel raporturile, cele două rânduri și produsul f₃f₂ din formula de la dreapta nu se mai reconstruiesc separat.

## Inverse și stocare

Pentru fiecare scalar pregătesc v = c/x, cu inversa lui zero extinsă la zero. În extensia pătratică peste GF(64) calculez n = N(x), r = 1/n și w = c r. Plătesc semnele HMR ale lui r și n înainte de a produce v = conjugat(x) w. Identitatea N(v) = w permite apoi ștergerea lui w. Costul este 15 + 21 + 6 + 30 = 72 T. Vârful este 24 de fire cu tot cu rezultat. La eliberare măsor întâi v, recalculez n, r, w în 24 de fire, plătesc proiecția conjugat(x) w și curăț. Costul este 42 T. În ambele sensuri încape simultan o altă inversă de 12 biți.

Într-un pas obișnuit păstrez u = c/d[0] și t = c/a₀ după pivot. Pentru rândul înalt calculez L = u a₀. Fac t ← t + a₀. Acum a₀ = d[0]L + (1+c)t. Măsurarea lui a₀ se poate plăti exact și firul său găzduiește M = u(a₁ + Ld[1]). Interpolarea cu m+1 produse actualizează q, inclusiv refacerea lui a₁ prin punctul zero. După plata lui M refac d[0]L și eliberez L. Pe ramura inactivă, cuvântul original a₀ trece temporar prin t, apoi prin u, până la restabilirea după numărător. În sens invers ordinea schimburilor se răstoarnă. Diagonala este 1 pe acea ramură.

Pentru d[0] = 1 la primul pas de la 18 pot muta condiționat vechiul y în d[0] și îl recuperez înainte de împărțire. Aceste două schimburi costă 24 T și acoperă inclusiv cazul cu d[0] arbitrar când c = 0.

Numărătorul are subdiagonalele D + c(A + D), unde D este rândul divizor. Împărțirea folosește direct D. Dacă c = 0, cele două transformări sunt inverse, iar termenul consumat este zero deoarece folosește t și t²a₁ mascate. Se economisește un control de 12 T la fiecare cuplare. La sfârșitul pasului eliberez u și transmit t următorului rând ca inversă a noului divizor. La m = 18 sunt necesare trei inverse mascate pentru întregul subarbore, la m = 28 patru, inclusiv cea de la intrare. Nu există inverse suplimentare de plătit pentru transferul celor două cuvinte.

## Probe și contabilitate

Fișierele comune precizează doar primele 8 și 6 poziții ale celor două rânduri finale. Aleg prelungirea cu zero a fiecărui prefix, cobor trei pași pentru pregătirea datelor de la stânga și determin H din aH = u mod z⁶. Valorile de referință din fișier sunt folosite exclusiv pentru comparații. Niciun coeficient superior necunoscut nu poate modifica d₁[:4], d₀[:2], u, H sau Y, prin limitele de grad din recurență. Simularea pe porți verifică un reprezentant pentru fiecare intrare, fără pretenția de a fi testat fiecare prelungire posibilă. Pe ramura inactivă cuvintele de umplere provin din porturile furnizate.

Verificarea compară toate cele 852 fire și controlul după fiecare pas, înainte și înapoi. Testul include toate semnele HMR, o fază liniară martor, eliberarea spațiului auxiliar și vârful local. Rezultatele pe intrări și tarifele de extrapolare sunt separate în receipt.json. Pentru scor scad o singură dată prețul celor trei rânduri și al celor două noduri interne din fiecare subarbore înlocuit. În scenariul extins pot aplica același algoritm unor noduri unitare disjuncte. Niciun preț nu se cumulează cu eliminarea încă o dată a tarifelor 467 și 563.

Programul de reproducere este python -I -B ..\guard.py check.py din directorul acestei piste. Nu există un build complet.

## Scenariul cu un singur pachet transmis prin arbore

Se poate continua aceeași convenție până la ultimul pivot. Fiecare frunză începând de la 19 primește c/d[0]. Fiecare frunză până la 33 transmite c/A[0]. La un nod lung inversa trece neschimbată, deoarece numărătorul transferului este chiar rândul curent și actualizăm numai reziduul. Pentru fiecare astfel de nod reduc lățimea disponibilă de la 889 la 877 Q în formula de acces separat. Scad din spațiul de lucru 12 biți, astfel că rămân 24 de fire curate lângă cele 852 de date, c și pachet. Aceasta este o ipoteză explicită pentru nouă noduri încă neimplementate. Este nevoie de un control comun pentru traseul ordinar.

Între două transferuri lungi, pivotul izolat transmite inversa prin același mecanism de parcare. La ultima frunză folosesc în schimb un pivot nemascat în 24 de auxiliare cu schimb sub control și fără inversă reținută la ieșire. La dezactivare, chiar dacă pivotul este zero, componenta măsurată rămâne produsul corect cu pătratul inversei extinse. Ambele variante se pot verifica separat la al doilea pivot activ din ambele loturi. Probele auxiliare închid porturile prin pregătirea și plata câte unui pachet, astfel că tariful lor include 114 T suplimentari față de registrul pe întreaga traversare. Nicio probă nu impune validitatea unui al patrulea pivot al datelor comune.

În tabelul global se păstrează o singură dată fiecare dintre cele 17 rânduri, cele nouă noduri lungi și normalizarea de 3.042 T pe sens. Prețurile calculate în două moduri, prin diferențe și prin însumarea directă, trebuie să coincidă. Proiecția extinsă este condiționată de menținerea pachetului la trecerea prin nodurile lungi și de costurile presupuse ale acestora.

## Cost pe nod și direcția inversă

Pentru n > 0 notez R(n) numărul de produse stricte ale unui triunghi. Pentru n = 6, 4, 2 acesta este 11, 5, 1. Un cuplaj cu p surse și q destinații costă p + q − 1 produse prin interpolarea transpusă. Alegem împărțirea recursivă care minimizează suma celor două costuri interne și a cuplajului. În prețul de mai jos j este gradul de intrare și fiecare formulă include rândul înalt.

La j > 18, cu pachet primit și transmis, operațiile costă pe sens, înainte de diferența de inversare,

    inversă, pregătire și plată             114
    pătratul și două schimburi               66
    rândul, cu refacerea lui a₀              42(j+1) + 180
    numărător                                42n + 54R(n) + 12
    termen consumat                          42(n+2)
    împărțire                                42n + 42R(n) + 24

În sens invers numărătorul mai cere un schimb de 12 T. La dus, informația de pe ramura inactivă intră în t prin XOR înainte de măsurarea coeficientului a₀. Plata semnului folosește doar o fază controlată. La întors trebuie să realocăm efectiv acea valoare. De aici rezultă diferențele de 24 și 36 T pe cele două intervenții. Dacă pasul începe fără pachet și j > 18 se adaugă 114 T. Dacă nu transmite pachetul, se pot scădea 12 T din împărțire. Pasul de la 18 are tratamentul separat descris mai sus.

Pe o frunză izolată interioară avem 114 + 66 + 180 = 360 T peste 42(j+1), fiindcă nu există numărător și împărțire de reziduu. La ultima frunză avem 168 + 126 = 294 T în aceeași convenție, fără o nouă inversă de transmis. La agregare, pentru fiecare pachet interior pregătirea de 72 T și plata de 42 T sunt înregistrate o singură dată. Convenția repartizează întregul pachet frunzei care îl transmite la dus. La ultimul pas, cei 168 T includ inversa nemascată în ambele faze, produsul și cele două schimburi.

## Rezultate locale pe porți

| Intrare | Active / 103.078 | Dus T | Întors T | Bază anterioară pe sens | Supliment dus / întors | Vârf Q |
|---|---:|---:|---:|---:|---:|---:|
| 18 | 102.492 | 6.684 | 6.708 | 5.166 | 1.518 / 1.542 | 889 |
| 28 | 64.863 | 8.466 | 8.502 | 7.017 | 1.449 / 1.485 | 889 |

Pe m = 18 sunt active 102.293, 14 și 185 intrări în lotul ponderat, cel istoric și cel dirijat. La m = 28 sunt active 64.708, 10 și 145. Sunt verificate 160.801.680 și 190.488.144 perechi semn HMR–intrare. Totalul celor două circuite este **351.289.824**, independent de probele suplimentare de frunză. Toate valorile intermediare și revenirile, faza și curățarea coincid.

Suplimentul de 5.994 T depășește bugetul de 4.898,054259 T cu 1.095,945741 T. La 889 Q, rezultă 91.956 T și **301,031809 B PROJECTED**. Aplicarea aceleiași operații și la nodul separat 26→27→28 scade încă 153 T la dus și 141 T la întors. Rezultă 91.662 T și **300,755014 B PROJECTED**. Aceste calcule includ chiar operațiile cu inversa, recuperarea coeficienților de rând, interacțiunile cu reziduul și schimburile controlate. Ele arată că intervențiile luate singure nu ating pragul.

## De unde provin cei 38,054 T

Pentru cele două probe suplimentare de frunză, fiecare configurată pe toate cele 103.078 intrări la fiecare tăietură, am folosit al doilea pivot existent. Cu porturile închise explicit, costurile la gradul 19 sunt 1.314 T pentru varianta interioară și 1.248 T pentru varianta finală. La gradul 29 sunt 1.734 și 1.668 T pe sens. Vârful este 889 Q. Amprentele fizice coincid între variante. Toate cele **131.115.216** perechi semn–intrare suplimentare au trecut. Aceste măsurători validează operațiile locale, nu trecerea între ele printr-un nod lung.

Pornesc de la scenariul de 91.662 T, care include deja intervențiile, precum și schimbarea de la 26. Ajustările de mai jos sunt pe sens.

| Modificare | T |
|---|---:|
| Mențin inversa după împărțirile de la 20, 26, 30 | +36 |
| Nu mai refac două pachete la 26 și 28 | −228 |
| Frunzele interioare 21…25, 27, 31…33, câte 27 T | −243 |
| Ultima frunză, la 34 | −93 |
| Cele nouă noduri lungi, cu 12 Q mai puțin fiecare | +108 |
| **Diferență pe sens** | **−420** |

La un nod lung (i,k,b), pun n = 2(b−k). Tariful vechi folosește un rang de acces R = 852 + 24(k−i) + 12(min(i+1,n) − [i=18]). Înlocuiesc max(0,R−889) prin max(0,R−877), păstrând același tarif al produselor. Această ajustare taxează pierderea de spațiu în ipoteza de acces separat. Ea nu demonstrează că produsele și refacerea operanzilor se pot executa cu 24 de fire. În comparație, păstrarea numai a inverselor în interiorul fiecărui subarbore nu impune nicio ipoteză nouă de lățime asupra acestor noduri.

Rezultă **45.375 T la dus și 45.447 T la retur**, așadar 90.822 T. Înlocuirea față de cei 85.962 T ficși devine 4.860 T. În unități de 84 T dus–întors este echivalentă cu 57,857 produse pe sens. Diferența față de 90 este echivalentul a 32,143 produse în modelul extins. Nu este o eliminare locală demonstrată a 32 de înmulțiri. Comparația include și schimbările disjuncte din restul arborelui.

**Limita concluziei.** Dacă fiecare nod lung mai cere doar 3 T pe sens, cele 54 T suplimentare depășesc deja marja. Lipsesc și construirea și ștergerea controlului comun, traseele cu salturi și alte tăieturi, lucrul cu scara la capăt și verificarea de fază a compunerii complete. Nu deduc nicio economie certificată. Toate amprentele pe intrări, ieșiri, etape și sursă, precum și registrele T pe sens sunt în receipt.json. Handoff-ul se referă la cele două subcircuite măsurate integral. Tariful transmisiei prin întregul arbore este în PROJECTED.carried_across_tree.
