<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 scalar II · Produse comune, faze și schimbarea coordonatelor

**VERIFIED** desemnează fie demonstrațiile de mai jos, fie testele pe domeniul declarat. Un cost static este suma porților taxabile din programul de test. **PROJECTED** desemnează scenariile de înlocuire parțială și costurile condiționate. **CERTIFIED** se aplică numai rezultatului complet din [arhiva #76](../../../dqi_astra76_grandfusion_q889/RESULTS.md).

## Ce comparăm

Punctul de plecare este [prima rundă scalară](../../s3_scalar_01/chair/DERIVATION.md). Lucrăm cu reprezentarea originală a celor 70 de momente. Folosim D de grad 35 și N de grad sub 35, obținute prin modelul pe cuvinte al sintezei. Pentru fiecare intrare admisă calculăm pe coeficienți relația \(D' K = N\bmod D\). Scanarea folosește un câștig public \(1/(xU_{76}(x))\), deja verificat în prima rundă. Restul circuitului din #76 intră în proiecțiile de scor la media taxată din arhivă.

În \(F=\mathrm{GF}(4096)\), scriem \(D=A^2+XB^2\), \(N=U^2+XV^2\), \(C=A\bmod B\), \(J_0=U\bmod B\), \(J_1=V\). Inversa este bine definită pentru perechile coprime cu gradul lui B egal cu 17. Fiecare sistem scurt primește J și întoarce primele 17 momente ale lui \(x/B\) la infinit, cu \(Cx = J\bmod B\). Algoritmul formează după aceea K, verifică valorile și parcurge invers toți pașii. Intrarea ocupă 852 de qubiți. Alte 13 fire de date rămân vii, iar simulatorul permite maximum 24 de fire de lucru. Toate testele fizice includ controlul coerent, restabilirea și verificarea separată a fiecărei faze HMR.

## 1. Un singur produs pentru coeficientul superior și rest

Într-o treaptă scriem \(g=\sum_{i<m}g_i X^i\), \(q=q_0+q_1 X\). Coeficientul \(q_1g_{m-1}\) apare deja înaintea formării lui \(q_0\). Selectăm m puncte distincte în subcorpul de ordin 16, inclusiv 0. Scriem \(V_m(X)=\prod_p(X+p)=X^m+v(X)\). Din cele m evaluări ale produsului qg obținem

\[
(qg\bmod V_m)=(qg\bmod X^m)+q_1g_{m-1}v .
\]

Distribuim prin CX coeficientul superior și la adresele ponderate cu v. În direcția opusă distribuirea are loc după produsul trunchiat. Corecția trebuie să fie deja făcută înainte ca o altă operație să citească partea afectată. La m=1, v este zero. Pe cele 15 lungimi 2…16, patru treceri elimină exact \(4\cdot15\cdot42=2.520\) T. În cod, [correction](lift33.py) și [trunc](lift33.py) implementează cele două faze fără qubiți auxiliari.

## 2. Un factor liniar și două constante

La coborârea inițială și la urcarea de retur actualizăm simultan cele trei rânduri cu \(qg,h_0g,h_1g\). Capetele \(h_0,h_1\) sunt scalari. Pentru punctele alese, evaluarea lui g servește celor trei produse. Adaptăm [descompunerea polarizată din #76](../../source76/polarized_gf16_kernels.py), păstrând cele cinci evaluări deasupra subcorpului de ordin 16. Fiecare produs cere 25 de termeni amestecați. Partea pătratică proprie lui g se calculează o dată pe punct cu 20 de termeni. Pentru q, termenii proprii se distribuie tuturor punctelor prin 80 de porți. Pentru o constantă, cele cinci forme ale fiecărui loc sunt generate modulo termeni liniari de patru produse de forme independente. [scalar_self](lift33.py) le găsește prin eliminare în spațiul coeficienților pătratici. Astfel, la fiecare capăt constant sunt suficiente 20 de porți pe întregul rând.

Tariful devine \(95m+120\), față de \(126m\) pentru produsele separate cu aceeași corecție. Alegem metoda comună pentru \(m\ge4\). Economia suplimentară este \(2\sum_{m=4}^{16}(31m-120)=4.940\) T. Folosirea aceluiași tarif în #76 ar fi nejustificată. Acolo cei doi factori suplimentari sunt polinoame liniare la locuri pătratice.

[Verificarea pe baza pătratică](basis33.py) compară V, produsul trunchiat și cele trei rânduri cu formulele directe pe coeficienți. Fiecare rețea are un singur strat logic de produse ale unor forme liniare. Nicio destinație neliniară nu devine control în rețea. Rezultă că evaluările pe zero, vectorii unitate și sumele a doi vectori unitate determină toate componentele. S-au testat 205.696 de combinații pe cele 16 lungimi. Afirmația de exhaustivitate privește aceste transformări separate.

## 3. Scadența fazei și operația transpusă

Fie o înmulțire în loc \(y=d x\), cu d nenul. Măsurarea lui x produce un semn care se poate plăti din \(x=d^{-1}y\). Dacă y s-a schimbat între timp prin adunarea lui r, plata omite \(d^{-1}r\). Am observat o astfel de eroare în prima ordonare încercată. [Programul corectat](delay33.py) emite întâi înmulțirile care cer doar d. Formează apoi inversa și achită toate semnele lor înainte de a scrie în vreun rezultat. Astfel dispar trei mutări de marcaj pe fiecare dintre cele 16 lungimi relevante. Economia este \(3\cdot16\cdot46=2.208\) T.

Pe trecerile transpuse folosim gruparea [cu șapte produse](../../s3_scalar_01/chair/fused_s17.py) între doi pași consecutivi. Pentru a citi vechiul divizor fără restul de interpolare, la fiecare astfel de pereche folosim produsul lung pe rândul numitorului la a doua treaptă. Pentru h perechi de poziții, diferența rămâne \(16h-22-42\) T. Numai h=5,6,7 aduc un câștig strict pozitiv. Totalul pe două treceri este 192 T. [Programarea dinamică](budget33.py) verifică maximul pentru perechi disjuncte în această familie.

Cele patru reduceri se pot însuma pe primul scalar, 156.452−2.520−4.940−2.208−192=146.592 T. [Controalele negative](../receipts/delay_controls.json) includ o omisiune intenționată de plată și o intrare dirijată admisă în amonte care solicită un salt de 13 grade.

## 4. Schimbarea de coordonate pe sistemele de grad 17

Pentru \(A,B\) de grad cel mult n, definim matricea Z prin

\[
 \sum_{i,j<n} Z_{ij} X^i Y^j =
 \frac{A(X)B(Y)+B(X)A(Y)}{X+Y}.
\]

Scriem \(y_j=[Y^{-1-j}]x(Y)/B(Y)\). Coeficientul lui \(Y^{-1}\) în produsul părții drepte cu \(x(Y)/B(Y)\) este \(A(X)x(X)+B(X)\lfloor A x/B\rfloor(X)\), exact J. Deci \(Zy=J\). Adunarea unui multiplu scalar al lui B la A păstrează Z.

Fie \(T_n\) matricea pe coloane de coeficienți a translației \(X\mapsto X+t\), cu t fixat la 2, și \(R_n\) inversarea celor n+1 coeficienți. Translația în ambele variabile păstrează \(X+Y\). Pentru inversare, \(X^{-1}+Y^{-1}=(X+Y)/(XY)\) și în numărător apar factorii \(X^n Y^n\). Rezultă, pentru oricare dintre cele două transformări L,

\[
 Z(L_n A,L_n B) = L_{n-1} Z(A,B) L_{n-1}^{\mathsf T}.
\]

Luăm \(L_n=R_n^z T_n\), unde \(z=[B(t)\ne0]\). Dacă B(t) este nenul, coeficientul superior nou este B(t) și termenul constant nou este vechiul coeficient superior, nenul. Altfel evităm inversarea ordinii și păstrăm termenul constant zero. Astfel după ambele ramuri coeficientul superior este nenul, iar testul pe noul termen constant recuperează z. Nu păstrăm un marcaj extern.

La intrare aplicăm \(L_{16}\) asupra fiecărei părți drepte. La ieșire înmulțim soluția transformată cu \(L_{16}^{\mathsf T}\), apoi revenim la A și B. La retur ordinea este inversată. [Verificarea pe baza biliniară](covariance33.py) controlează toate cele 324 de perechi de monoame pentru fiecare ramură. [Circuitul](triple33.py) aplică de patru ori două teste de zero cu câte 11 porți și câte 34 de schimburi condiționate de câte 12 biți. Sunt 1.720 T, inclusiv refacerea controlului.

[Pe lotul ponderat](../receipts/chart.json), în 25 de cazuri folosim numai translația. Toți pașii celor 590 de cazuri dirijate admise au devenit simpli. În schimb apare un salt triplu la [intrarea ponderată 11.756](../receipts/limits.json), cu indice de la zero și șapte grade rămase. Am păstrat aceeași translație. Varianta cu cel mult două trepte eșuează la plata HMR 1.731 pe această intrare.

## 5. Codificarea saltului triplu

Un salt de lungime d înseamnă că divizorul c are d−1 zerouri inițiale în ordine descrescătoare. Facem prima împărțire cu \(X^{d-1}c\). Economisim pasul de deplasare completă al restului la următoarea treaptă printr-un schimb condiționat. La un salt triplu deplasăm și coada cu încă o poziție. Dinspre intrare, condițiile sunt \(j=[c_0=0]\), \(b=j[c_1=0]\). Dinspre copil se refac din poziția zero a rândului următor și prima poziție a celeilalte cozi. [Implementarea](triple33.py) folosește numai valori fizice în ambele direcții.

Cele două marcaje ocupă fire necesare produsului în loc. În ramurile cu j activ, ultima poziție a divizorului rotit este zero. Cu b activ, ultimele două sunt zero. Mutăm factorul nenul p care nu este folosit la pasul curent pe ultima poziție dacă j, apoi pe penultima dacă b. Acum \(j=[p=0]\) și \(b=j[\text{ultima}=0]\). Putem anula ambele marcaje, utiliza toate cele 12 fire și reface indicatorii înainte de readucerea factorului. Testul cu 13 controale încape în 10 fire auxiliare prin retragerea și refacerea primului AND. La lungimile doi și trei separăm cele două scalări, astfel încât corecția să folosească permanent coeficientul autentic.

În centrul recurenței, pentru câtul \(\alpha X^3+\beta X^2+\gamma X+\delta\), ordinea obținută a coeficienților superiori pe bandă este \(0,0,\alpha\). Dacă cifrele descrescătoare sunt H,M,L, eliminarea antitriunghiulară dă

\[
 h=H/\alpha,\qquad m=(M+\beta h)/\alpha,\qquad
 l=(L+\gamma h+\beta m)/\alpha .
\]

Când cele două poziții precedente sunt zero, adăugăm și termenul \(\beta m\) și efectuăm al doilea schimb de cifre. La retur desfacem întâi schimburile. [Testul de structură](patterns33.py) construiește de jos în sus cele 19.513 compoziții ale lui 17 cu pași 1, 2 sau 3, cu câte trei alegeri de coeficienți. Verificarea lui K pornește dintr-un polinom ales înaintea lui N. Toate cele 58.539 de coloane au trecut. Sunt exhaustive tiparele de grade, iar coeficienții sunt eșantionați.

[Contraexemplul sintetic](limits33.py) pornește de la \(B=X^{17}+1,A=X^{13}\) în baza transformată. Polinoamele sunt coprime și alegem \(N=D'\), deci \(K=1\). Primul salt este de patru grade și apare o diferență HMR la poziția 213. Nu afirmăm că perechea provine din eșantionul oficial. Demonstrează limita procedurii pe perechi algebrice generale.


## 6. Intrarea comună și ieșirea duală

La intrarea scalară împărțim \(A_{17}\) și \(U_{17}\) la același \(B_{17}\). [Implementarea](edge33.py) păstrează o singură inversă pentru ambele câturi. Înmulțirea celor două câturi cu cele 17 poziții din B folosește nucleul cu două rânduri din [coupled.py](../../source76/coupled.py) și descompunerea în 14 locuri peste corpul de ordin 4. Tariful este \(14(5\cdot17+2)=1.218\) T. Produsele independente ar fi costat \(34\cdot42=1.428\) T. La ieșire, normalizarea lui A se desface înaintea transformării triunghiulare. Coeficientul \(B_{17}\) rămâne viu, deci aceeași inversă servește și aici ambelor operații. Sunt două inversări în minus pe sens și o economie de \(2(2\cdot102+210)=828\) T. Economia privește implementarea scalară proprie. #76 conține deja nucleul cu două rânduri.

Acest model costă 145.764 T. La [proba negativă](../receipts/edge_controls.json) cu un salt de 13 grade, semnul eronat apare acum la poziția 253 din cauza schimbării ordinii măsurărilor. Testul separat pentru salturi triple păstrează intrarea veche. Schimbarea de coordonate se află între cele două operații, deci nu transferăm automat reducerea între variante.

## 7. Legătura cu gruparea Astra

Am reprodus independent [programul cu bază mobilă](../max_panel/REPORT.md). Pentru un panou de k pași obișnuiți la ordin n sunt m=n−k puncte în partea de evaluare. La pasul i fie \(M=n-i\), \(h=k-i\), iar \(L=\min(M,2h)\) la coborâre și \(L=\min(M,k-1)\) la urcare. Ne trebuie L termeni din \(q_0g_i+q_1g_{i+1}\) în ordine descrescătoare și h termeni pentru fiecare rând suplimentar. Atunci când \(L=M\), distribuirea coeficientului superior din secțiunea 1 se poate credita în model. Când \(L<M\), termenul suplimentar \(g_L\) este independent. Nu se poate elimina doar prin aceeași formulă.

Pe una dintre cele două vizite admitem și calculul comun al primilor h termeni. El folosește datele \(g_0,\dots,g_{h-1}\), cu \(g_h\) pus provizoriu la zero. În restul produsului includem obligatoriu \(q_1g_h\) la poziția h−1. Dacă \(d=L-h\), al doilea produs se facturează cu d+1 evaluări când \(L=M\), cu d+2 când \(L<M\) și d pozitiv, respectiv cu un singur produs când d este zero. Pe cele zece forme care aduc un câștig în partițiile selectate, [testul fizic local](prefix33.py) reproduce exact aceste prețuri, inclusiv câte 42 T pentru coeficientul superior deja inclus în operația de normalizare. S-au testat 152.206 intrări de bază și câte 102.400 de probe din banda de momente ca operanzi suplimentari. Aceste probe exercită aplicația pătratică izolată. Generarea controalelor intermediare și simultaneitatea operanzilor în panoul complet sunt încă ipoteze.

[Contabilitatea](combined33.py) reface toate cele patru tarife ale lui Astra înainte de a reoptimiza partițiile. În modelul de un T pentru fiecare bit suplimentar independent la două treceri, estimarea scade de la 82.920 la 81.679 T. Din diferență, 828 T sunt verificate la capete și 413 T depind de programarea grupurilor. Modelul acordă cost nul pregătirii transpunerii, alegerii pivoților, închiderii semnelor, inverselor și centrului. Dacă păstrăm numai cele două scalări ale fiecărui pas simplu din centru, prețul crește cu \(2\cdot 2\cdot 17\cdot 42=2.856\) T. Chiar cu formarea gratuită a tuturor factorilor din panouri, modelul ajunge la 82.634 T. Acestea sunt scenarii **PROJECTED** condiționate de programul dat. Nu sunt limite pentru algoritmi diferiți.

## 8. Ramura la infinit în ultimul nivel pătratic al lui #76

[Neon](../neon_leaf/REPORT.md) a redus capătul la ecuația omogenă de grad doi \(y=b\tau+c h\), cu \(\deg c,\deg h\le1\). Metoda evaluează y și b în rădăcina lui c și obține \(\tau\) prin împărțire. Pentru \(c_1=0\), \(c_0\ne0\), rădăcina proiectivă este la infinit. Din \(a=Qc+rb\) și condiția de grad \(\max(\deg a,1+\deg b)=3\) rezultă \(b_2\ne0\). Prin urmare \(\tau=y_2/b_2\) este definit. Inversarea simultană a ordinii coeficienților lui y, b, c și h, în lungimile 3, 3, 2 și 2, păstrează exact ecuația. În noua orientare rădăcina este zero. La ieșire refacem h înainte de a folosi coeficientul de ordin unu la restul centrului.

În [circuitul protejat](pole33.py) punem \(z=[c_1=0]\), \(v=\operatorname{inv0}(c_1)+z\) și \(x=c_0v\). Când z este unu, x păstrează exact vechiul \(c_0\). Numai în ferestrele de calcul schimbăm x cu \(c_1\) la z activ. Coeficientul de împărțire în acele ferestre este acum \(e=c_1\) pe ramura finită și \(e=c_0\) la infinit. Înainte de operațiile care ocupă toate cele 24 de fire temporare, restabilim poziția lui \(c_1\), eliberăm controlul și îl recuperăm local după operație. Pentru inversa \(u=1/e\), plata primei inverse se face din \(v=u+z(u+1)\), o relație de grad doi pe firele vii. La ultima plată, numărătorul fazei de cât este zero la infinit. Adăugăm produsul z cu vechiul \(c_0\) și verificăm separat fiecare coeficient al măștii. Omiterea acestui produs este detectată pe un caz real.

[Proba reală](../receipts/pole.json) acoperă toate cele 28 de anulări ale lui \(c_1\). [Proba sintetică independentă](stress33.py) fixează mai întâi \(\tau,h\), apoi construiește intrarea y prin produsul direct. Include 25.600 de rădăcini la infinit, tot atâtea forțate la zero, la unu și alte 25.600 finite. Verificarea fizică include cele șapte cadre exterioare de centru, cu 1.666 T pe sens în ambele variante. Le eliminăm din comparația blocului înlocuit. Corecția costă 484 T în total, sub tariful de 644 T estimat prin analogie cu R29. Diferența finală față de #76 este \(2.242+484-2.594=+132\) T. Soluția nu acoperă alte anulări în cadrul anterior, inclusiv \([b]_{Q_7}=0\).

## 9. Verificare independentă a distribuției și a limitelor

[Lotul independent](fresh33.py) a fost generat cu sămânța locală 0xD017BEEF după fixarea translației la t=2. Frecvențele sunt pătratele componentelor vectorului propriu principal al matricei tridiagonale din [modelul de eșantionare](../../council/chair/projective.py). Pozițiile distincte se obțin prin respingerea unei coloane întregi când conține repetiții. Amplitudinile independente sunt nenule și uniforme. Din aceste date calculăm 70 de momente și reconstruim intrarea cu modelul lui #76. Pe toate cele 3.180.348 de rădăcini generate verificăm direct \(D(x)=0\), \(K(x)=xU_{76}(x)e_x\). Verificarea pe porți folosește o probă de fază intermediară. Testul de scanare a tuturor celor 4.026 de puncte este efectuat separat pe lotul original. Niciunul dintre loturi nu stabilește probabilitate nulă a erorii.
