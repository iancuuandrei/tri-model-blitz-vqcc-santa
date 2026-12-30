<!-- SPDX-License-Identifier: Apache-2.0 -->
# Pragul 7→9 și informația care trebuie păstrată

**Verdict · fără build.** Pentru blocurile din runda 06 cu patru schimbări B↔R curate, obțin **cel puțin 6.188 T** dus–întors în modelul de mai jos. Păstrez ținta cerută **<6.120 T**. Pentru fuziunea directă demonstrez numai **281 + 249 = 530 T**. Există deci loc între limită și țintă. Nu am un circuit în acest interval.

## Ce comparăm

Am verificat [registrele anterioare](../../free_width_arch_06/receipts/recent.json) și am reconstituit independent cele patru amprente de port. Proiecția costă pe sens \(4·42+12+(5+7+3)·54=990\) T. Pivoții costă 1.890 și 1.914 T. Din 6.000 T brute scad cele două perechi locale de test \(2(69+39)\). Rămân **5.784 T**. Pe ambele laturi T și E am regăsit rangurile liniare 864 separat și 948 împreună. Rangul anterior adaugă \(4·84\), de unde 6.120. Prefixul închis conține deja o pereche globală de 108 T. Pragul închis cerut este 14.226 + 6.120 = **20.346 T**.

Fixez rezultatele HMR, permit operații afine binare gratuite și cel mult un nou produs binar pe T. Ștergerile și corecțiile de fază nu dau funcții de date noi. Fiecare sens începe doar cu portul specificat, c furnizat, pachetul și auxiliare curate. Limitele întărite cer exactitate pe toate traiectoriile unitare admise, fără citirea cozii. Orice prefix de 18 momente este realizabil printr-un sistem Vandermonde pe 18 poziții distincte nenule, eliminând ponderile zero. Fiecare schimbare separată trebuie să lase restul portului intact și auxiliarele curate. Nicio limită asupra tuturor circuitelor cuantice sau asupra scorului oficial.

## Ce s-ar pierde

[Programul](check.py) reconstruiește numărătorul V din A,B prin inversarea ordinii câturilor. Obține doar coeficienții 14…17 din V/A pentru corecție, apoi aplică doi pivoți. Returul pleacă din D,Q, recuperează două resturi și extrage T din fracția la gradul 9. **103.078 cazuri fără diferențe** pe cuvinte, inclusiv pachete, 102.209 active, 869 ocolite și 28 active cu A₇ nul. Limitele nu taxează această implementare de referință.

* Pentru fiecare dintre cele 28 de cazuri am încercat toate modificările \(V\gets V+tA\) în z. Se schimbă doar S₀ în seria calculată. Am filtrat prin câturile unitare, restul final 1 și ambii pivoți. **22 de semințe, 39 de alternative**. La indicele 618, S₀ este 2.857 sau 3.505. A, T, E și S₇…S₁₃ coincid. D₀ este 1.558 sau 3.612 și pachetul 3.418 sau 373. Înlocuirea lui B numai cu ultimele șapte momente pierde informație. Corecția cu S₀ separă perechea. [Recipisa](receipt.json) include două realizări cu câte 18 poziții. Cozile pot diferi.
* Există și două intrări cu aceleași 19 cuvinte fizice locale, una activă și alta cu S₀ brut nul, care cer ieșiri diferite. Controlul și pachetul le disting. **59** de traiectorii au nivel 7 sau 8. Pe toate 59 prefixul cu control la 7 schimbă datele pe care testul local cu control la 9 le primește brute. Pentru concatenare trebuie control comun compatibil sau redirecționare cu cost inclus.
* Pe primele 2.304 cazuri reunite cu toate ocolirile și defectele, 3.193 probe distincte prin indice, rangul binar incluzând constanta, c, coada și pachetul este 866 la fiecare capăt și 1.106 reunit. Rezultă **240 T/sens** chiar acordând coada. Pentru vectorii locali fizici U,Y avem \(cU+cY=U+Y\) deoarece la c=0 datele coincid. Rangul reunit cu oricare copie mascată integral sau cu ambele este 1.322. Cine le materializează, chiar succesiv, cere **456 T/sens**, cu un singur supliment de 216. Pe ramura activă singură suplimentul dispare.

## Martor independent prin cuburi afine

Pentru r biți de ieșire independenți modulo intrare și k produse binare, o combinație nenulă folosește doar primele \(k-r+1\) produse. Elimin ultimele r−1 coloane printr-o combinație liniară. După t produse, gradul boolean este cel mult t+1. Într-un monom substitui porțile în ordine inversă, reducând duplicatele prin idempotență. Fiecare pas adaugă cel mult un factor.

Pe linii afine în GF(4096), aleg hiperplane binare de 2.048 puncte cu toți pivoții valizi. XOR-ul valorilor pe un astfel de cub anulează orice grad sub 11. La dus variez T pe perechi reale, începând cu defectele. La retur construiesc în X=1/z

\[
 \chi=(X+\alpha)(X+\beta),\qquad D=(X+\alpha)P(\chi),\quad Q=H(\chi),\qquad H(0)=1.
\]

P,H au gradul 4, coeficientul dominant din P este fix. La împărțiri unitare factorii liniari alternează între multipli de \(X+\alpha\) și \(X+\beta\). Restul constant este 1 prin evaluarea rândurilor pare la α. Verific direct fiecare pas. La schimbări folosesc gradul 3 în P,H, A fix, variez B sau V și țin T sau E fix după caz. Pentru A fix, R este liniar în V, inclusiv cu repararea defectului.

Rangurile XOR sunt **240 în ambele sensuri** pe 352 și 298 cuburi și **84 la fiecare schimbare**. Fiecare combinație nenulă cere grad cel puțin 11 undeva. Rezultă \(k\ge r+9\), adică 249 T/sens și 93 T/schimbare, respectiv **6.156 T** numai prin cuburi.

## Întărire prin direcții de variație

Dacă o funcție folosește t produse, partea sa neliniară depinde de cel mult 2t forme liniare ale intrării, câte două din operanzii fiecărei porți. Într-un subspațiu de direcții de dimensiune n>2t există o direcție comună de nucleu, cu diferență constantă pe toate perechile valide. Dacă pentru fiecare mască de ieșire nenulă exclud asemenea direcții pe un subspațiu de dimensiune n, atunci \(k\ge r-1+\lceil n/2\rceil\).

Scriu măștile binare ca urme absolute de forme liniare peste corp. Pentru orice mască nenulă pe \(1/(u^2+u)\), fiecare valoare binară apare de cel puțin **1.984** ori la \(u\ne0,1\). Transformata Walsh exactă a histogramei în [algebra](check.py) are maxim absolut 126 în afara constantei.

**Schimbări, n=36.** Aleg A monic de forma de mai sus, cu P cubic având rădăcini distincte \(r_i=(s_i+\alpha)(s_i+\beta)\) nenule și A₇ nenul. Fixez A și aleg sᵢ astfel încât rădăcinile lui A să fie simple și nenule. Cele trei valori \(x_i=H(r_i)\) sunt coordonate afine libere cu H(0)=1. Pot reprezenta B sau V. Prin \(BV=1\bmod A\), perechea opusă are valorile \(1/x_i\). Transformarea V→R este liniară inversabilă la A fix. Orice mască nenulă pe ieșire poate fi făcută de forma
\(\mathrm{Tr}(b+\sum_i b_i/x_i)\) cu toți \(b_i\ne0\).

* Pentru B, coeficientul provine din aplicarea măștii la \(\chi(\chi+r_j)(\chi+r_k)\) împărțit la valoarea în \(r_i\). Termenul independent de \(r_j,r_k\) folosește \(\chi^3\). Coeficienții săi în X sunt independenți ca polinoame în α,β prin dezvoltarea celor două cuburi.
* Pentru R, scriu \(F(X)=\sum_{j=0}^6 b'_j X^{7+j}\) din mască. Reziduurile fracției V/A la \(s_i,s'_i=s_i+\alpha+\beta\) dau numărătorul \(F(s_i)(s'_i+\alpha)+F(s'_i)(s_i+\alpha)\). Acesta e nenul ca polinom în \(s_i,s'_i,\alpha\), fiindcă F e neconstant.
* Existența simultană se verifică prin grad. Produsul G al coeficienților conducători necesari pseudoîmpărțirilor are grad cel mult \(1+3+7+17+41+99+239=407\) în date, prin recurența \(d_{i+1}=2d_i+d_{i-1}\). Este nenul prin construcția cu câturi alternante. Parametrizarea prin rădăcini acoperă P peste închiderea algebrică. După substituție, gradul lui G este cel mult \(7·407\). Cu cei trei numărători de grad ≤15, condițiile de rădăcini distincte, α≠β și A₇ nenul, gradul total rămâne sub 3.000. Un polinom nenul de grad sub 4.096 nu se anulează pe toată grila.

La o deplasare nenulă a celor trei coordonate aleg un indice schimbat. Fixez celelalte două astfel încât produsul celor două G să rămână nenul ca polinom în acea coordonată. Pierd cel mult 814 valori. Diferența în coordonata aleasă se reduce prin scalare la testul Walsh, deci rămâne neconstantă. Pentru ambele capete se poate alege același T, respectiv E, evitând cel mult două valori la fiecare pivot. Rezultă **84−1+18=101 T** la fiecare dintre cele patru schimbări.

**Fuziune la dus, n=84.** Variez cei trei coeficienți liberi din fiecare dintre P și H și T₀, păstrând A monic. Pentru orice deplasare nenulă pot lua capete valide cu \(e=E_0=T_0+\delta_0\) diferit, unde \(\delta_j=[V/A]_{14+j}\) în z. Pentru deplasarea numai în T₀ este imediat. Altfel \(\delta_0\) are un pol la o rădăcină comună generică r a lui P,H, prin formula de reziduuri anterioară cu \(F=X^{14}\). Acest numărător e nenul și la α,β fixe distincte, cu termen conducător \((\alpha+\beta)s^{14}\). Perechea deplasată nu mai are generic rădăcină comună. Într-adevăr, impun P(r)=H(r)=0 pentru r generic. Cel puțin o deplasare e nenulă în r, iar la celelalte rădăcini ale lui P deplasat pot varia încă H. Polul nu se anulează. Matricea înmulțirii cu B modulo A are intrări de grad ≤7. Determinantul are grad ≤49, iar numărătorul lui δ₀ are grad ≤42+14. Cu ambii G și o condiție liniară de mască ajung la grad ≤920.

Pentru detaliul separării scriu masca pe D,Q,p ca \(d,q,b\), cu \(p=1/D_0\). Din pivoți,
\[
 Q=z^2B+A/e+zA(E_1/e^2+A_1/e),\qquad
 p=(T_2+\delta_2)/e+E_1^2/e^2+e B_0,\qquad
 [T_3]D=zQ/p^2 .
\]
Dacă d vede altceva decât D₀, aleg \(d(zQ)\ne0\). Este posibil prin variația lui e și T₁, căci A acoperă liniar toate pozițiile. Specializarea β=α conține \((X+\alpha)^7\) cu toți coeficienții binomiali impari, deci una dintre formele pe zA și z²A este generic nenulă. Aleg α≠β evitând zerourile înainte de a fixa subspațiul pentru mască. Cele două rădăcini în T₂ ale lui p diferă pentru T₁ generic prin coeficienții \(1/e\) ai lui T₁². Astfel diferența coeficienților lui T₃ are un pol neanulat. Dacă d vede doar D₀, deplasarea suplimentară a lui T₂ cu diferența rădăcinilor schimbă între ele cele două numitoare. Rămâne testul Walsh cu factor nenul proporțional cu diferența celor doi e, plus o constantă. Dacă d=0 și b≠0, coeficientul diferenței în T₂ e nenul. Pentru q singur folosesc coeficientul \(q(zA)/e^2\) din T₁, cu poli distincți în T₀, sau direct testul Walsh în T₀ pentru Q₀. În toate cazurile există perechi valide cu diferență neconstantă. Rezultă **240−1+42=281 T**.

## PROJECTED · extinderea la 285 B

Cu 889 Q, zero erori, factorul arhivat și Chien neschimbat, după prefixul de 14.226 T rămân **<244.524,425 T**. Dacă o trecere fuzionată costă \(g_7+s(m-7)\) în ambele sensuri, criteriul este \(14g_7+182s+U<244.524,42508194\), cu U pentru toate celelalte costuri, inclusiv ieșirea. Cu S3 vechi + 6.084 + 654 și nimic în plus, la s=324 trebuie \(g_7<6.420,833\). La g₇=6.120 trebuie \(s<347,141\). Aceste cifre sunt rotunjite.

Cu schimbările separate, întăresc numai gradul 7. Minimul cumulat urcă la 13.508 T, cu 68 T peste limita precedentă. Rămân **<99.808,425 T** inclusiv ieșirea. Dacă toate neliniaritățile schimbărilor sunt produse de corp la 42 T/M, primele trei produse au grad ≤8 și contribuție nulă pe cuburi. Trebuie cel puțin 10 M pe schimbare la 7, deci 1.132 M pe toate trecerile cu restul la rang. Rămân **<65.772,425 T**, insuficient chiar pentru S3 vechi singur. Aceeași restricție scalară dă minimum 23 M/sens pentru fuziunea directă. Nu adun această limită cu cea binară.

[Recipisă](receipt.json) · [Predare](handoff.json) · [Reproducere](check.py) prin comanda din [BRIEF](../BRIEF.md). Porți, HMR, faze, lățime globală, rutare și scor nou rămân deschise.
