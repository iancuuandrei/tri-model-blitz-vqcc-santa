<!-- SPDX-License-Identifier: Apache-2.0 -->
# A doua analiză Gemini 4 Neon Extra

[Registrul](../FOLLOWUP.json) consemnează modelul efectiv pentru toate cele patru contribuții. Analizele au fost doar teoretice. Mai jos delimitez ce am putut reproduce separat.

## 1. S2 prin evaluări și un singur reziduu

**VERIFIED pe valorile interfeței, pe nucleele fizice de inversare și pe coeficienții măștilor.** Doi participanți au propus independent recuperarea orientării la întoarcere. Pentru perechea din [analiza pivoților](PIVOTS.md) iau $f=f_{\rm brut}[H\ne0]$. La rădăcina $\alpha$ a locului $m$, testul este
$$
f=[n(\alpha)=0][d(\alpha)\ne0].
$$
Dacă $H=0$, ambele reziduuri sunt zero. Pe ramura obișnuită cu $H\ne0$ și al doilea pivot regulat, $n(\alpha)=H(\alpha)d_1(\alpha)\ne0$. La transpunere $n(\alpha)=0$, $d(\alpha)=H(\alpha)n_1(\alpha)\ne0$. Testul nu rezolvă o degenerare suplimentară la al doilea pivot.

Propunerea pentru S2 schimbă între ele doar cele două capete, obținând $R=(1+f)H$, $W=P+fH$. Primul pas de sinteză rămâne $n=m n_1+R d_1$. Pentru al doilea, introduc $V=f W$ și folosesc
$$
m(d+m d_1)=(mW+(m+1)V)n,\qquad
d(\alpha)=W(\alpha)\left(n(\alpha)+f n'(\alpha)\right).
$$
Prima identitate se folosește în $r+1$ puncte distincte ale corpului de bază unde $m$ este inversabil. Reziduul din a doua completează $r+3$ coordonate. Vederea simultană a valorii și derivatei este inversabilă pe primele patru cuvinte ale lui $n$, fiind echivalentă cu reducerea modulo $m^2$. Noul test [folded36.py](folded36.py) verifică identitatea pe toți coeficienții și separat la locul pătratic, inclusiv în sens invers.

La retur folosesc numai perechea de ieșire pentru a obține $f$. După împărțire, înaintea propagării finale, capetele amânate pot fi zero. Pentru masca veche a lui $W$, prima contribuție este $fW_{\rm local}$, iar cealaltă este $P$ readus după propagare. XOR-ul lor trebuie să coincidă bit cu bit cu $W$ consumat pe sensul înainte. Faza măsurării lui $V$ se poate plăti cât timp $W$ este încă prezent, prin CZ cu control clasic pentru fiecare bit selectat. [Rezultatele](../receipts/folded36.json) confirmă testul lui $f$ în 1.651.296 de perechi pe 103.206 intrări, 42.419 capete amânate, 79.262.208 coeficienți de mască și 994.080.192 verificări de semne în nucleele inverse. Înlocuirea intenționată a termenului de corecție cu un capăt obișnuit strică 130 de activări în setul de control.

**PROJECTED pentru integrarea cu un control disponibil.** Pe sensul înainte, costul peste nucleul existent este $24+24+48+99-84=111$ T. Pe retur este $24+24+48=96$ T. Suma de 207 T pe pereche înseamnă 3.312 T pentru toate cele 16 poziții, sau 3.297 T păstrând schimbul direct de 192 T pentru poziția scurtă. Cu capetele permutate deja la intrare și ieșire ar rămâne 2.544 T în S2, dar costul permutării și identificării ramurii se mută în alte componente.

**Limită fizică.** Un selector păstrat separat duce la $865+1+24=890$ de qubiți în apelul de împărțire. Nu am adăugat generarea sau ștergerea selectorului în cele 3.312 T. Sugestia de a-l reconstrui la retur și a-l măsura din nou presupune că același bit este reprodus în S1 la plata semnului. Verificarea de aici nu certifică acea programare. La fel, schimbul între capete propus pentru stocare confundă $(0,H)$ transpus cu $(H,0)$ aflat la începutul cozii. Nu adopt o afirmație de cost minim pentru alte reprezentări. [Recodarea prin valoarea lipsă](ENCODING.md) oferă o alternativă bijectivă la nivel de cuvinte.

## 2. S3 la retur

**VERIFIED algebric.** Odată cunoscute $Y_0,Y_1$, cele două date originale se pot calcula direct din partea pară și partea impară ale lui $K$ prin
$$
N_e=(A(K_e+xY_1)+G Y_0)/Q,\quad
N_o=(A(K_o+Y_0)+G Y_1)/Q.
$$
Sunt aceleași identități care apar la împachetarea din [dual36.py](dual36.py). Numitorul este public. Evaluarea ieftină propusă cu un registru nou pentru rezultat nu explică suprascrierea celor 35 de cuvinte inițiale, nici plata tuturor măștilor deja produse. Stocarea separată a unui rând de 17 cuvinte ar cere încă 204 qubiți. Din analiza curentă nu rezultă o limită generală pentru programele care suprascriu intrarea.

## 3. Rezultatul de rang și o familie nouă

Revizia independentă a confirmat argumentul din [ORBITS.md](ORBITS.md) pentru două orbite netriviale ale aceleiași acțiuni. Dacă se consideră și o acțiune trivială pe prima intrare, raportul proiectiv este infinit. Aceasta, la fel ca raporturile zero și minus unu, este în afara ipotezei. Verificatorul nou confirmă cele 4.096 de cazuri de înmulțire cu 2 în reprezentarea 0x1053 și toate cele 4.096 de forme de urmă. Nu presupune că generatorul folosește automat aceeași reprezentare.

**VERIFIED, minimul exact este 45 într-o altă familie restrânsă.** Consider produse binare simetrice cu aceleași controale $\mathrm{Tr}(ax)$ și $\mathrm{Tr}(ay)$ pe ambele intrări și cu mulțimea indicilor $a$ închisă la ridicare la pătrat. Coeficienții de ieșire sunt complet liberi. Un suport de acest fel este o reuniune de orbite. Pentru a decide dacă funcționează, ridic fiecare vector binar $u_a$ la coordonatele triunghiulare ale lui $u_a u_a^\top$ și cer ca toate cele 12 felii ale produsului să fie în spațiul generat. Condiția este necesară și suficientă pentru suportul respectiv.

Cele 335 de orbite de lungime 12 și cele 16 orbite mai scurte acoperă toți cei 4.095 de indici nenuli. La cel mult 47 de termeni pot apărea maximum trei orbite lungi. Am enumerat toate cele 6.266.176 de mulțimi de zero până la trei orbite lungi. Am oferit inițial gratuit întreg spațiul celor 16 orbite scurte, de rang 28. Au trecut doar 22 de triplete. Pentru fiecare am testat ulterior completările scurte în ordinea crescătoare a costului, oprind doar când nu mai puteau îmbunătăți soluția cunoscută. [Testul până la 41](../receipts/frob36.json) nu găsește martor. [Extinderea până la 47](../receipts/frobdetail36.json) oferă o realizare cu 45 de termeni, din reprezentanții 39, 2123, 2322, 196 și 937. Programul Python reconstruiește separat coeficienții și verifică toate cele 144 de perechi de bază. Cele 45 de ponderi de ieșire sunt nenule.

**VERIFIED, trei orbite simetrice complete și încă cinci produse arbitrare.** [Al treilea program](frobex36.cpp) verifică toate cele 6.209.895 de triplete de orbite lungi, fără a le adăuga vreun termen mai scurt. Notez $S$ spațiul celor 36 de coloane, iar $M$ spațiul celor 12 felii cerute. Deficitul este $\dim(S+M)-\dim S$. În [recensământ](../receipts/frobex36.json) numai două triplete au deficit cinci, 14 au deficit șase, restul cel puțin șapte. La deficit exact cinci, dacă s-ar putea adăuga doar cinci coloane, fiecare ar trebui să fie în $S+M$. Toate matricile din acest spațiu sunt simetrice. În particular, un produs biliniar nenul de rang unu din el ar avea obligatoriu aceleași controale pe ambele intrări. Pentru fiecare din cele două triplete am verificat toate cele 4.095 de forme. Niciuna nu adaugă o nouă coloană din $S+M$ în afara lui $S$. Prin urmare nici cinci produse biliniare suplimentare, chiar alese arbitrar și fără cerință de simetrie, nu ajung după cele trei orbite.

Aceste limite nu se aplică descompunerilor complet libere. Reperul cu 42 de produse rămâne un control pozitiv exterior familiei stabile.
