<!-- SPDX-License-Identifier: Apache-2.0 -->
# Interpolarea la patru niveluri cu registre împrumutate

**VERIFIED, domeniu local.** [Programul complet al transferului](echo33.py) actualizează cele opt capete pătratice ale celor două coloane la nivelurile 0…3. Pe cele 103.004 intrări admise în amonte am verificat toți biții rezultatului local, proba de fază, toate semnele HMR și restabilirea tuturor registrelor. În cele 24.435 T măsurate local intră 471 T pentru refacerea și reintrarea sursei B₃. Prețul comparabil pentru interpolări este 23.964 T, față de 9.648 T în [#76](../../audit/levels.csv). Acest experiment nu a generat circuitul de concurs.

## Ce a verificat Astra

[Rezultatul algebric](../max_pencil/REPORT.md) și [codul](../max_pencil/check.py) au fost reproduse independent cu aceleași fișiere de predare și de rezultate, octet cu octet. Pentru două până la șapte niveluri, recurența a produs aceleași valori ca interpolările din #76. S-au verificat capetele și inversa care recuperează D,N din locuri, inclusiv egalitatea polinomială \(D'K=P_0^2N\bmod D\). Sunt incluse 364 de intrări cu cel puțin un coeficient superior intermediar nul.

**PROJECTED.** Pentru patru niveluri, formula brută a agentului ar economisi 828 T în absența constrângerilor de stocare și de fază. Păstrarea împreună a valorilor proiecției V într-un singur rând ajunge la minimum 937 Q în modelul considerat de agent. Fragmentarea în pachete publice cu acțiuni separate lasă cel mult 96 T înainte de plata fazelor. Ipotezele exacte sunt în [certificatul său](../max_pencil/receipt.json). Rezultatele de mai jos schimbă ordinea reducerii și permit recitirea datelor.

## Corecția de urmă intră în produsul de la sursă

Folosesc notația din raportul Astra. Pentru \(m_j=X^2+X+d_j\), scriu \([u]_j\) pentru restul lui u la împărțirea prin \(m_j\). Dacă r și t sunt liniare, atunci
\[
 [rt]_p + [rt]_j = (d_p+d_j)\,r_1t_1.
\]
Pe un rând la s=3 notăm \(w_{pj}=\beta_{3j}/(d_p+d_j)\) și \(t_j=[B_3\eta_j]_j\). Pentru \(p=0,1,2\) identitatea este
\[
 [r_3\sum_j w_{pj}t_j]_p + (r_3)_1\sum_j\beta_{3j}(t_j)_1
 = \sum_j w_{pj}[r_3t_j]_j.
\]
Astfel corecția din termenul constant apare automat dacă înmulțim în algebra fiecărei surse, înaintea distribuirii spre ținte. Omiterea corecției fără această schimbare alterează 102.975 dintre cele 103.004 rezultate în testul negativ Astra.

## Cum se încorporează capul celui de-al patrulea nivel

Înainte de a reda sursa \(B_3\) obținem \(z_3=h_3+[q_3U_3]_3=\beta_{33}[B_3\eta_3]_3\). Pentru j=4…7 vrem să adăugăm \(\alpha_j z_3\) fiecărui \(t_j\) astfel încât contribuția locului 3 să fie inclusă în cele patru produse ale sufixului. Rezolvăm
\[
 \sum_{j=4}^7 w_{pj}\alpha_j=1/(d_p+d_3)\quad(p=0,1,2),
 \qquad \sum_{j=4}^7\beta_{3j}\alpha_j=1 .
\]
Matricea este inversabilă. După împărțirea fiecărei coloane la \(\beta_{3j}\), o dependență între rânduri ar fi o funcție rațională cu trei poli distincți și termen constant, nulă în patru puncte. Numărătorul are grad cel mult trei, deci este nul și toate ponderile dispar. În baza arhivei, \(\alpha=(2974,2543,1694,3417)\).

[Prima probă pe porți](transport33.py) folosește un singur registru de 24 de fire pentru fiecare \(t_j\), distribuie proiecțiile, adaugă corecțiile, apoi anulează contribuția lui \(z_3\) înaintea HMR și plătește semnele din coeficienții vii ai lui B₃ și din \(\eta_j\). Controalele sunt restaurate. Am verificat 5.184 de perechi de biți din bază pentru produsele folosite. Dacă omit anularea injecției, plata măsurării 72 eșuează. Pe ambele rânduri și sensuri, inclusiv sursa, sunt 5.619 T. Această operație livrează proiecțiile adunate prin XOR la valori vechi. Intrarea nivelului următor are nevoie de efectul proiecțiilor fără contribuția acestor valori.

## O înmulțire simultană pentru toate locurile dintr-un pas

În următoarele niveluri, p înmulțiri ale lui r se pot efectua împreună cu corecția de urmă, pentru un total de \(2p+1\) produse scalare. Fie J matricea diagonală pe blocuri cu acțiunea lui X modulo fiecare dintre cele p locuri și e vectorul care injectează câte un termen constant în toate locurile. Operatorul dorit este
\[
 r_0[I\mid0]+r_1[J\mid e].
\]
Pentru \(2p+1\) puncte publice distincte t luăm coloanele \(c_t=((J+tI)^{-1}e,1)\). Acestea satisfac \([J\mid e]c_t=t[I\mid0]c_t\). Inversabilitatea matricei C a coloanelor rezultă prin înmulțirea unei combinații raționale a rândurilor cu produsul celor p pătratice. Polinomul de grad cel mult 2p are \(2p+1\) zerouri. Fiecare rest liniar trebuie să fie zero separat prin coprimalitate. [Programul](echo33.py) verifică și inversa pe toate coloanele. Aplicăm \(C^{-1}\), înmulțim punctual cu \(r_0+t r_1\) și distribuim pe direcțiile \([I\mid0]c_t\). Pentru q, punem ultima coordonată la zero și alegem prețul mai bun dintre această formulă și produsele separate.

## Recuperarea registrelor împrumutate

La intrare sunt cele zece cuvinte ale lui A₄, cele unsprezece poziții ale lui B₃ cu perechea q₃ în locul restului, r₃, capetele h₃, cele 16 cuvinte ale sufixului celor două rânduri, h₀…h₂, r₀…r₂, q₀…q₂, cele două valori terminale și cele două valori de la margine. Rezultă exact 71 de cuvinte. Testul lasă alte 13 fire de date neatinse. Produsul în loc care convertește q₃ în restul lui B₃ păstrează o datorie de 24 de semne peste proba de fază. Reintrarea folosește inversa pe turn cu spațiu limitat din [R11](../../free_width_arch_11/max_pair24/check.py) și o plătește când q₃ reapare.

Pentru un rând, d este grupul de 13 cuvinte ocupate împrumutate temporar de la celălalt rând, iar W este contribuția proiecțiilor necesare. Folosim numai 11 componente din calculul celor 13, deoarece ultima pereche din Y nu intră în pașii inferiori. Pentru controale fixe, actualizarea capetelor este de forma \(Fh+LW\). Executăm succesiv
\[
 d\gets d+W,\qquad h\gets Fh+Ld,\qquad
 d\gets d+W,\qquad h\gets h+Ld .
\]
În a doua operație parcurgem nivelurile de sus în jos fără a suprascrie capetele. La întoarcere retragem dependențele în ordine inversă și scriem fiecare cap după ultima sa utilizare. În ultima operație omitem toate contribuțiile capetelor de intrare și obținem numai Ld. La retur ordinea tuturor operațiilor se inversează. Sloturile împrumutate apar în aceleași stări ca la intrare. Dacă omit ultima operație, aceste sloturi sunt refăcute, dar toate cele 103.004 rezultate sunt greșite.

| Componentă VERIFIED | T pe rând și sens |
|---|---:|
| Calculul lui z₃ | 495 |
| Două parcurgeri pentru W | 2.376 |
| Actualizare cu datele de intrare | 1.560 |
| Anularea contribuției datelor vechi | 1.560 |
| Total fără refacerea sursei | 5.991 |

[Rezultatul conectat](../receipts/echo.json) acoperă 103.519.020 de perechi măsurare–intrare. Am folosit aceleași locuri ca referința, inclusiv coeficienții superiori nuli. Restul S3 și scanarea nu sunt incluse în blocul de porți. Verificarea ecuației lui K pentru această intervenție este pe cuvinte.

## Ce arată rangurile

[Controlul independent al rangurilor](response33.py) fixează coeficienții reali ai fiecărui cadru și variază formal intrările rândului pe o bază. Cele trei perechi X, cele două perechi Y necesare și urma formează 11 valori de rang zece în funcție de cele opt cuvinte \(\eta_4,\ldots,\eta_7\) și perechea \(z_3\). Aplicația L are rang șase și pe variația celor opt cuvinte ale sufixului. Toate aceste ranguri sunt aceleași pe cele 103.004 cadre admise.

Pentru primele patru cadre ponderate, stivuirea celor trei diferențe \(L_1+L_0,L_2+L_0,L_3+L_0\) are rang 11. Dacă o direcție fixă de date împrumutate e ar putea fi compensată prin aceeași operație liniară publică indiferent de cadru, atunci toate cele trei diferențe ar anula e. Rezultă \(e=0\). Afirmația exclude mascarea printr-o direcție liniară fixă independentă de cadru. Nu cere un al doilea calcul complet pentru orice algoritm. În particular, lasă deschise codificările dependente de starea sursei și transformarea sufixului în propriile registre.

[Estimarea pentru 2…7 niveluri](../receipts/response.json) include și un scenariu cu acces gratuit la proiecții și fără plata curățării lor. Pentru patru niveluri, acesta dă 2.214 T pe rând și sens, adică 792 T economie aritmetică brută pe patru treceri. Nu este numărătoarea pe porți și nu se cumulează cu estimarea Astra de 828 T.
