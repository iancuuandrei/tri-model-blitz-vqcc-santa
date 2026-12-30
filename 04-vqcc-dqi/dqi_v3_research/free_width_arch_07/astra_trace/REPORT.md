<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_trace · 7→9 prin funcționala de reziduu

**Verdict · fără build.** Proiecția este exactă. În modelul cu produse de corp la 42 T, sistemul explicit cere cel puțin **6.300 T** dus–întors, inclusiv pivoții. Lanțurile de conjugate cu proiecție la final cer cel puțin **6.156 T** dacă păstrăm rândurile E de 3.804 T. Ținta este strict sub 6.120 T. Limitele sunt separate și au ipoteze diferite.

## VERIFIED · 103.078 de cazuri

Controlul c este furnizat pentru drumul regulat. Am verificat 102.209 active, dintre care 28 cu \(A_7=0\), și 869 cu datele ocupate conservate. Zero diferențe pentru X, E, ambii pivoți, Q, D, pachete, sufix și returul pornit exclusiv din ieșiri. Amprenta celor 71 de cuvinte de ieșire coincide cu cea din runda 06. Din cazurile active, 14.631 au modul ireductibil. Pe acestea am testat ambele geometrii ale conjugatelor. Primul exemplu este intrarea 2, cu \(\delta=(850,84,1195,2797)\).

### O singură ecuație și feedback din Q

Scriu \(a=y^7 A(1/y), b=y^6 B(1/y), k=A_0\). Numărătorul vechi v ar verifica \(bv=1\bmod a\) prin determinantul convergenților. Fracția \(v/a\) la infinit dă cele 14 momente consumate, fiindcă \(AS=V\bmod z^{14}\). Pentru a continua fracția fără a forma v, rezolv

\[
       bU=y^{14}\pmod a,\quad \deg U<7,\qquad
       \delta_j=[y^{-1}]\,y^j U/a,\qquad X=T+\delta .
\]

Într-adevăr, \(y^{14}v/a\) și \(U/a\) diferă cu un polinom. Dacă \(u=(U_6,U_5,U_4,U_3)\), atunci \(E=AT+u\bmod z^4\). Nu este necesară separabilitatea lui a.

Pun \(Y=A_0^2 X_{0,1}\), \(f=Y^{-1}\bmod z^2\), \(Q=fA+z^2B\). Din \(z^2AE'=QE+1\) rezultă \(z^2 QE'=Q^2 X+Q/A\). Astfel următorul pivot folosește direct cei doi coeficienți deja produși

\[
 H=Q_0^2 X_{2,3}+Q_1^2 X_{0,1}+B/A\bmod z^2,\quad
 g=H^{-1}\bmod z^2,\quad D=gQ+z^2A .
\]

Aici H desemnează doar perechea \(QE'\bmod z^2\). Pachetul nou este \(Y_0H_0/k\). La retur, împărțirile \(D/Q,Q/A\bmod z^2\) dau g și f. Cozile dau A și B. Inversăm formulele pentru Y și H în această ordine și refacem \(\delta\) din A,B. Costul după accesul la \(\delta\) este **32 M + 2 I** la dus și **34 M + 2 I** la retur. M înseamnă produs variabil în GF(4096), I inversare scalară. Interpolarea rândurilor cere 9 și 10 M la dus, 8 și 7 la retur, unde termenul liber este deja cunoscut.

### Sistemul explicit în algebra cât

Fie \(a/k=y^7+m\) și J înmulțirea cu y modulo a. Matricea \(L_b=[b,Jb,\ldots,J^6b]\) are liniile în ordinea gradelor descrescătoare. Termenul drept este \(m^2\bmod a\). Nu se fac schimburi de linii. Pentru fiecare \(i=1,\ldots,7\) există \(p_i\) de grad \(i-1\) cu \(p_i b=a_{7-i}\bmod a\), unde \(a_j=y^j D_j(1/y)\). Pornim cu \(p_0=0,p_1=1\) și coborâm prin aceeași recurență în câturi ca pentru rânduri. Primele i imagini au gradele 6 până la \(7-i\), deci fiecare minor principal inițial este inversabil. Aceasta justifică ordinea prin algebră, fără acces la istoric.

Normalizarea, coloanele și termenul drept costă \(7+42+42=91\) M. Eliminarea cu termen liber costă \(28+112\) M și 7 I. Sunt suficiente patru necunoscute la substituția inversă, deci încă 6 M. Obțin \(\delta\) în **247 M + 7 I** pe sens, inclusiv împărțirea scurtă de 10 M. Alternativ, direct la E ajung în **244 M + 7 I** cu 7 produse prin interpolare. Traseul cu X și pivoți costă **279 M + 9 I** la dus și **281 M + 9 I** la retur.

Pe primele 3.072 active ponderate am calculat rangul binar al semnalelor, inclusiv constanta și sufixul. Acord gratuit ambele pachete, \(1/Q_0,f_0,g_0\) și cele șapte inverse de eliminare. Rangurile sunt identice în ambele sensuri.

| Intrare | Cu inverse | Cu \(L_b\) | Cu m | Cu termenul drept | Cu ieșirea |
|---:|---:|---:|---:|---:|---:|
| 865 | 997 | 1.501 | 1.585 | 1.669 | 1.897 |

Cu transformări afine binare gratuite și numai M în plus, fiecare produs adaugă cel mult 12 dimensiuni. Rezultă \((1897-997)/12=75\) M pe sens pentru oricine formează aceste semnale, chiar succesiv. Nu cer u, X sau stările duale din runda 06. Separat, cei 28 de minori ai perechii \((a,b)\) duc rangul de la 997 la 1.333. Ei sunt echivalenți liniar cu matricea Bézout completă, prin înmulțirea nucleului cu \(x+y\).

## VERIFIED · limita pentru urmă fără ultimul produs complet

Fixez gratuit un a ireductibil. Scriu \(F=\mathrm{GF}(q), q=4096,\ K=F[y]/a,\ \alpha=y\bmod a,\ z=b(\alpha)\). Prin descompunere în fracții simple,

\[
 \delta_j=\operatorname{Tr}_{K/F}\left(\frac{\alpha^{14+j}}{a'(\alpha)z}\right).
\]

Cele patru forme sunt independente prin nedegenerarea urmei și gradul lui \(\alpha\). Aceeași proprietate rămâne după înmulțirea triunghiulară cu A pentru E. Pentru \(W=\prod_{i=1}^{6} z^{q^i}\), avem \(1/z=W/N(z)\). Cu toate aplicațiile liniare dependente de a gratuite, programul testat consumă \(3\cdot13+7+4=50\) M și 1 I. Cele trei produse în K folosesc câte 13 puncte. Norma este coeficientul constant din \(zW\). Acest tarif este valabil doar cu a public.

**Modelul limitei.** Blocuri uniforme pe tot K, transformări F-liniare gratuite, două dublări complete \(x\mapsto x x^\sigma\) cu \(\sigma\) generator Frobenius relativ, apoi produse de forme liniare în prima și a doua dublare, cu patru ieșiri liniare. A doua dublare primește prima valoare, care parcurge K deoarece \(\gcd(q^i+1,q^7-1)=1\) pentru \(1\le i<7\). Nu impun independența celor doi operanzi în ultimul bloc. Nu presupun că toate valorile z apar pe banda regulată.

**O dublare cere cel puțin 10 M.** Polarizarea elimină pătratele aditive. În coordonatele conjugate \(x_i=x^{\sigma^i}\), considerate după extensia scalarilor, cele șapte forme alternante de ieșire ocupă muchiile \(e_i=(i,i+1)\) modulo 7. Schimbarea de coordonate este inversabilă prin separabilitate. Un produs de două forme F-liniare dă o formă decompozabilă. Pentru un produs cu polarizare nenulă, toate coordonatele ei \(P_{ij}\), \(i\ne j\), sunt nenule. Într-adevăr ele sunt minorii a două șiruri de conjugate, iar anularea unuia ar fixa raportul celor două elemente printr-un automorfism generator, deci raportul ar fi în F.

Dacă ar ajunge cel mult nouă produse, iau o bază dintre polarizările lor și proiectez în afara celor șapte muchii. Imaginile a două elemente ale bazei nu pot fi proporționale. Pentru \(d_i=(i+3,i+5)\), relația Plücker
\[
 P_{e_i}P_{d_i}=P_{i,i+3}P_{i+1,i+5}+P_{i,i+5}P_{i+1,i+3}
\]
recuperează orice muchie din rest. Spațiul proiectat are deci dimensiune exact doi, iar baza are nouă elemente. În coordonatele omogene ale dreptei proiective toate intrările exterioare sunt liniare, iar fiecare muchie este un raport de grad 2 peste grad 1. Pentru rang nouă, toate cele șapte numitoare trebuie să aibă poli distincți, fără simplificare. Altfel, pe lângă cele două forme liniare, fiecare pol distinct adaugă cel mult o dimensiune.

Relația pe indicii \(i,i+1,i+2,i+4\) dă
\[
 P_{e_i}P_{d_{i-1}} + P_{i,i+2}P_{i+1,i+4} + P_{i,i+4}P_{e_{i+1}}=0.
\]
După eliminarea numitorilor are grad cel mult 4 și nouă zerouri distincte, deci este identică. Numai primul termen are polul lui \(P_{e_i}\), contradicție.

**Ultimul bloc cere cel puțin 8 M.** Pentru fiecare dintre cei șase pași ciclici, împerecherea celor șase conjugate rămase este unică, fiind un drum după eliminarea nodului 0. Sunt trei alegeri ale perechii lăsate la final. Notez prima dublare u și a doua \(v=u u^\sigma\), după renumerotare. Pentru o ieșire scalară, matricea produselor \(u_i v_j=u_i u_j u_{j+1}\) are 49 de poziții și 42 de monomiale distincte. Singurele dubluri sunt pe diagonalele \(i-j=2,6\). Independența celorlalte monomiale se verifică în coordonate F înainte de extensie, fiindcă gradul este sub q.

În 12 dintre cele 18 alegeri, orice componentă nenulă a țintei are suport posibil pe diagonalele 2,6. În celelalte șase, suportul posibil este 2,4,6. Fiecare diagonală nenulă este completă prin conjugare. După permutare ciclică în pasul progresiei, ecuația pentru nucleu este o recurență de ordin cel mult 1 sau 2. Rangul este deci cel puțin 6 sau 5. Fiecare produs scalar separat în u și v dă o matrice de rang unu. Pentru patru ieșiri independente, o combinație nenulă poate elimina trei produse, deci avem nevoie de cel puțin 9 sau 8. Prin urmare lanțul cere **29 sau 28 M** înainte de normă și scalare, chiar dacă W nu se materializează.

Dacă se cere W complet, eliminăm șase produse în loc de trei. Mai trebuie 7 M într-un bloc biliniar separat pentru normă, deoarece \(z_i W_j\) cu \(i\ne j\) au monomiale distincte, iar diagonala care dă norma este completă prin conjugare. Cu patru scalări explicite se ajunge la 43 sau 42 M pe sens.

## PROJECTED · limite de utilizare

La 42 T/M, cu rândurile E păstrate, \(3804+84\cdot28=6156\) T. Cu programul propriu de feedback și W complet, \(42(32+34+2\cdot42)=6300\) T chiar ignorând inversările. Limita binară a sistemului explicit dă separat \(42\cdot150=6300\) T. Nu se însumează. Rămân deschise combinațiile între blocuri, alte factorizări și circuitele binare generale. Porțile, semnele HMR, lățimea globală, scorul și economia netă rămân necunoscute. Reproducerea folosește comanda din BRIEF pentru check.py.

