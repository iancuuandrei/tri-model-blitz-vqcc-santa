<!-- SPDX-License-Identifier: Apache-2.0 -->
# Proiecțiile sufixului și recuperarea în aceleași registre

## VERIFIED · Domeniul și nucleul

Folosesc locurile exacte din [arhiva #76](../../../dqi_astra76_grandfusion_q889/RESULTS.json). Un cuvânt este în \(F=\mathrm{GF}(4096)\). Scriu \(m_i=X^2+X+d_i\), \(\Delta_{ij}=d_i+d_j\), \(P=\prod_{j=3}^7m_j\), \(F_0=m_0m_1\) și \([f]_j=f\bmod m_j\). Greutățile \(\beta_{3j}\) sunt inversele produselor \(\prod_{\ell=3,\ell\ne j}^7\Delta_{j\ell}\). Un rând conține perechile \(\eta_4,\ldots,\eta_7,z_3\) cu \(z_3=\beta_{33}[B_3\eta_3]_3\). Ultima înlocuire este bijectivă pe pivotul admis. Sunt zece cuvinte pe rând.

Fixez \(A=A_3\), \(B=B_3\). La fiecare loc \(j\ge3\), cel puțin unul dintre \([A]_j,[B]_j\) este nenul. Într-adevăr la j pivotul lui B este nenul, iar trecerile spre 3 au determinant \(\Delta_{ij}^2\ne0\). Pentru \(\eta\) interpolat prin CRT definesc \(U=A\eta\bmod P\), \(V=B\eta\bmod P\). Cele 11 observații ale lui M sunt resturile lui U împărțite prin P la 0,1,2, cele ale lui V împărțite prin P la 0,1 și \(\sigma=V_9\). Toate împărțirile la aceste cinci proiecții sunt prin constante publice nenule.

Pentru nucleul lui M, anularea acestor coordonate impune și este impusă de
\[
 U=F_0m_2u,\quad V=F_0v,\qquad \deg u<4,\quad\deg v<5,\qquad
 Bm_2u+Av=0\pmod P .
\]
Pentru reciprocă se rezolvă la fiecare loc cu oricare dintre A și B nenul. Ultima congruență asigură cealaltă egalitate. Astfel nucleul este izomorf cu cel al unei matrice cu 10 rânduri și 9 coloane. Rangul lui M depășește cu unu rangul acestei matrice.

- [Recensământul](../receipts/coordinates.json) folosește toate cele 103.004 intrări admise în amonte. Rangul lui M este 10 la fiecare. Relația nenulă unică între linii are coeficient nul exact la coordonatele care nu pot fi șterse. Fiecare dintre cele 11 alegeri fixe a eșuat pe cel puțin 16 și cel mult 32 de intrări ponderate. Cele două ștergeri ale componentelor joase Y au eșuat și pe câte 344 de intrări dirijate. S-au testat toate direcțiile formale ale datelor la fiecare control real. Scăderea rangului nu este o eroare observată la #76.
- [Coliziunea construită](../receipts/kernel.json) fixează același D regulat pe toate nivelurile S3. Pentru N nul și pentru un N nenul, M, capetele anterioare, valorile terminale și marginea coincid, dar ieșirile K diferă. Este un exemplu la interfața convertorului. Nu revendic atingerea lui prin S1 și S2.
- [Cei șase martori](../receipts/supplement.json) au rangurile 5…10. La rang 5 aleg A multiplu al lui P, cu B inversabil la toate locurile. Doar cele cinci coordonate din V rămân. Pentru aceiași coeficienți și date anterioare, variațiile ieșirii K după rădăcina Frobenius au rang 10. Cel puțin \(4096^5\) stări distincte trebuie să însoțească o valoare M pentru un singur rând, deci minimum 60 de biți. Limita privește păstrarea numai a lui M și a unui supliment, pentru sarcini arbitrare și coeficienți fixați.

## VERIFIED · Cinci cuvinte suficiente și o schimbare liniară a destinațiilor

Păstrez \(z_3,\eta_4,V_8\). În nucleul comun se anulează \(\eta_3,\eta_4\), deci \(m_3m_4\) divide atât u cât și v. Primul are grad sub 4. Termenul de grad 4 al celui de-al doilea este exact \(V_8\). Rezultă u=v=0. Aceasta închide și demonstrația limitei de cinci cuvinte.

Pentru fiecare j, \(P/m_j\) este monic de grad 8 cu termen nul la gradul 7, fiind produsul a patru pătratice cu coeficient liniar 1. Din interpolare rezultă
\[
 (V_8,V_9)=\sum_{j=3}^7 \beta_{3j}[B\eta_j]_j .
\]
[fan34.py](fan34.py) adaugă și coordonata joasă în locul proiecției Y de la 2, nefolosită ulterior. Se păstrează [injecția ancorei și a urmei](../../s3_scalar_02/chair/TRANSPORT.md). Cu aceleași 5.619 T locale pentru ambele sensuri și ambele rânduri, toate semnele se închid. Se obțin sume XOR în registre ocupate. Pentru inversa pe cuvinte scad locurile 3 și 4. Cele trei rânduri Cauchy la 0,1,2 pentru U și cele două la 0,1 împreună cu rândul constant pentru V sunt inversabile pe locurile 5,6,7. O combinație a rândurilor se reduce la un numărător de grad cel mult doi cu trei zerouri distincte. Se refac separat cele două produse și se alege un factor nenul.

## VERIFIED · Coordonate reversibile cu protecție la zero

În [select34.py](select34.py) starea este cea de după restaurarea lui B₃. A₄ ocupă zece cuvinte. B₃ ocupă unsprezece. Urmează r₃, z₃ pe cele două rânduri, cele 16 cuvinte ale sufixului și încă 28 de cuvinte. Testul alocă 13 biți externi ocupați, pentru 865 fire vii și maximum 24 temporare.

La locul j din 5,6,7 notez \(a=\Delta_{3j}[A_4]_j,\ b=[B_3]_j,\ p=[B_3]_3\). Perechea p nu este nulă. Dacă b=0 atunci \(a=[A_3]_j\ne0\). Înlocuiesc \(\eta_j\) prin \(W_j\eta_j\) în ambele rânduri, unde \(W_j=b\) dacă b este nenul și \(W_j=a\) altfel. Pe b nul, rotația condiționată \((b,a,p)\mapsto(a,p,0)\) mută eticheta în p. Pe b nenul nu se schimbă nimic. Acum indicatorul poate fi stins și toate cele 24 de fire refolosite. Inversa detectează p nul și desface rotația. Cele șase produse ocupă registrele proprii, iar perechile \(z_3,\eta_4\) sunt păstrate.

În [fused34.py](fused34.py) țintele ocupate pentru cele trei perechi V sunt trecute întâi prin inversa matricei Cauchy. Produsul ales se transmite direct în destinație și se anulează condiționat când b era nul. Astfel efectul este \(b\eta_j\) inclusiv când b=0. Un indicator calculat înaintea înmulțirii este măsurat. Plata are loc imediat ce aceeași condiție este recalculată, inclusiv peste proba de fază. Debitele pentru date sunt plătite folosind inversa comună a celor două rânduri. Se verifică fiecare coeficient de semn pe fiecare intrare.

- În versiunea cu restituire imediată, toate controalele sunt în baza inițială la proba de fază. Etalonul separat și fuziunea produc aceeași amprentă a tuturor datelor.
- În versiunea în lanț, perechea W curentă devine p pentru locul următor. Se setează o singură dată coordonatele simultane ale lui A₄ și B₃ și se parcurge lanțul invers la retur. Coeficienții nu sunt în baza inițială la mijloc. Această versiune nu se substituie direct primei variante.

Testele folosesc cele 102.400 de intrări ponderate, 14 istorice și 590 dirijate admise. Alte 74 dirijate se opresc în S1. Niciun factor opțional B nu se anulează în aceste date. De aceea există și un lot separat cu 12.800 de cazuri pe fiecare dintre cele opt tipare de anulare. Este o probă la interfața locală, fără pretenție de distribuție. Omiterea corecției strică 56 dintre 64 de probe de control. Modificarea unui coeficient de mască este detectată.

## PROJECTED · Înlocuire în estimarea anterioară

Calculul aritmetic din [runda anterioară](../../s3_scalar_02/receipts/response.json) era de \(4\cdot2214=8856\) T pentru patru traversări, față de 9.648 T în #76. Cele trei perechi ale lui B la locurile 5,6,7 costau deja \(4\cdot3\cdot99=1188\) T în acel calcul. Restul costă 7.668 T. Înlocuind doar aceste perechi obținem 11.136 T cu refacerea imediată sau 10.848 T cu starea în lanț. Am acordat restului stocare gratuită. Variantele ar trebui să absoarbă alte operații de peste 1.488 sau 1.200 T pentru a câștiga pe acest perimetru. Este o condiție în modelul de înlocuire, nu o bornă universală.
