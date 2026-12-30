<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ultima împărțire fără condiția de nenulitate a primului rest

[Programul de porți](last.py) tratează explicit pivotul care a eșuat pe [ultimul eșantion R28](../../free_width_arch_28/receipts/fixed_order.json), poziția 827.126, greutate 31. Păstrăm neschimbată ordinea publică de acolo. Indicatorul intern citește restul unui polinom din circuit. Nicio poartă nu primește indicele exemplului sau greutatea.

## Invariantul

La începutul nivelului de grad n, polinoamele a și b sunt prime între ele și \(\max(\deg a,1+\deg b)=n\). La început \(D=Xa^2+v^2\) nu are factori multipli, deci a și v sunt prime între ele. Înlocuirea lui v prin \(b=v+\gamma a\) păstrează proprietatea. La un nivel regulat, \(a=Qc+rb,\ b=Qe+qc\), unde Q are grad doi, iar r și q au grad cel mult unu. Un divizor comun al lui c și e ar divide b și a. Dacă atât \(\deg c<n-2\), cât și \(1+\deg e<n-2\), substituția ar contrazice invariantul la n.

Ajungem la \(n=3\). Notăm cu \([u]\) restul modulo \(Q=X^2+X+\delta\). Pentru \([b]\ne0\), \(r=[a]/[b]\), \(c=(a+rb)/Q\). Gradul lui c este cel mult unu. Dacă \([c]=0\), atunci \(c=0\) și a este un multiplu al lui b. Acest lucru este imposibil pentru b neconstant. Pentru b constant, a ar avea grad cel mult unu, contrazicând gradul declarat. La frunză e este o constantă nenulă, căci dacă \(e=0\), relația \(b=qc\) și coprimalitatea ar impune c constant și ar încălca din nou invariantul.

## O formulă inversă independentă

Pentru o coloană y de grad cel mult doi, notăm ieșirile de la nivelul final prin restul T de grad sub doi și scalarul \(\tau\). Valoarea care urcă în acumularea anterioară este \(\sigma\). Tripletul este caracterizat de

\[
 p=[bT],\qquad \sigma=[X]p,\qquad
 y=b\tau+\frac{ap+b[aT]}{Q}.
\]

Aici \([X]p\) este coeficientul lui X. Numărătorul fracției este divizibil exact cu Q. Pentru cazul regulat, scriem \(y=tQ+hc\), \(\tau_0=t/e\). Rezultă \(y=b\tau_0+(h+q\tau_0)c\). Algoritmul formează \(p=h+q\tau_0\) și \(\tau=\tau_0+r_1 p_1\). Cum \(rp=[aT]+Qr_1p_1\), substituția dă tocmai formula de mai sus.

În plus, aplicația \((T,\tau)\mapsto y\) este injectivă. Dacă y este nul, atunci \(ap=b(Q\tau+[aT])\). Prin coprimalitate există un polinom l cu \(p=bl\) și \(Q\tau+[aT]=al\). Întrucât fie a are grad trei, fie b are grad doi, limitele de grad impun \(l=0\). Din \(p=0\) și \(Q\tau+[aT]=0\) rezultă \(\tau=0\), apoi \([aT]=[bT]=0\), deci \(T=0\). Ambele spații au dimensiune trei.

## Ramura care lipsea

Dacă \([b]=0\), avem \(b=\beta Q\). Cazul \(\beta=0\) ar obliga a să fie constant, imposibil. De asemenea \([a]\ne0\). În formula de mai sus \(p=0\), deci

\[
 \tau=y_2/\beta,\qquad T=[y]/(\beta [a]),\qquad \sigma=0.
\]

Acest caz poate folosi aceleași împărțiri ca traseul regulat. Cu un bit suplimentar \(f=1_{[b]=0}\) facem următoarele operații.

1. Reprezentăm rândurile prin rest și evaluările împărțite la Q în punctele 0 și 1, în măsura în care există poziții de coadă. La \(f=1\), cuvântul de coadă al lui b conține deja \(\beta\). La fiecare y adunăm \([y]_0/\delta\) în \(y(0)/\delta\), obținând \(y_2\). Schimbăm restul lui a cu cele două cuvinte de coadă într-o bază de evaluare comună.
2. Cât timp se operează cu primul pivot, injectăm condiționat \(\beta\) în restul nul al lui b. Adunăm același termen imediat după folosire. Rămâne un capăt r reversibil, fără efect asupra rezultatului excepțional. Anulăm controlat multiplicandul la actualizarea cozii. Astfel c devine \([a]\).
3. La al doilea pivot, restul real al lui b este din nou zero, deci q devine zero. Capetele se împart prin \([a]\). Cu actualizarea cozii dezactivată, e este \(\beta\). Frunza produce exact \(y_2/\beta\). La contribuția ultimului nivel în \(\sigma\), controlul f anulează numai termenul care ar fi provenit din \([bT]\), deci nivelurile anterioare văd zero.
4. La întoarcerea din frunză injectăm din nou \(\beta\) la primul pivot. Ultima împărțire transformă capetele în \([y]/(\beta[a])\). Restabilim ambele rânduri și ștergem f din restul lui b. Pentru \(f=0\) se păstrează operațiile regulate. La returul complet se aplică operațiile inverse în aceleași coordonate și se închid toate semnele HMR.

[Verificarea izolată](terminal.py) alege T și \(\tau\) aleator, construiește y din formula inversă, apoi verifică circuitul direct, faza și returul complet. Sunt 25.600 de exemple pentru fiecare dintre cele patru forme ale lui b, inclusiv 25.600 cu \(b=\beta Q\). Cele șapte niveluri anterioare primesc valori arbitrare pentru capete și acumulări. Două cuvinte suplimentare au date arbitrare și sunt păstrate.

## Domeniul demonstrației

Rezultatul este local la n=3 și presupune invariantul de la intrare. Nu acoperă împărțirile la primele șapte niveluri sau formarea benzii. În [proba pe 13 exemple](../receipts/last.json), pentru calculul extern al lui K la ultimul martor se folosește ordinea veche din R24. Ambele ordini au același produs M și soluția modulară este unică. Acest calcul servește exclusiv comparației de rezultat. Circuitul execută pe toate intrările aceeași ordine și aceleași porți.
