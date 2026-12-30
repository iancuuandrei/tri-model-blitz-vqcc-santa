<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două câturi consecutive cu un singur reziduu lung

**Rezultat verificat pe cuvinte.** Am obținut direct numitorul și cofactorul părintelui în cele 70 de cuvinte de date. Inversa a refăcut tăietura, reziduul și toate momentele pe 102.400 de probe ponderate, 14 istorice și 631 dirijate, fără istoric de câturi. Pe cele 642.099 de perechi de salturi din lotul ponderat am folosit doar două poziții din fiecare reziduu intermediar.

**Decizie de preț.** Modelul favorabil cu produse separate pentru fiecare rând și coadă dă **301,717572 miliarde** pentru circuitul întreg, cu **1.824,335 T** peste buget la 889 qubiți. Chiar cu prelucrarea celor două poziții intermediare gratuită, depășirea este 770,891 T. Păstrez identitatea și inversa, fără propunere de build. Singurul rezultat certificat rămâne #76 la 306,231705418 miliarde.

**Domeniu.** Consider numai cele 70 de momente ale problemei Reed–Solomon [4095,4025,71] peste GF(4096), în caracteristica doi. Interfața de ieșire este $(A,Q_{\rm p})$ în ordinea crescătoare a puterilor lui $z$, cu $A_0=1$ implicit și cu zerouri la gradele mari. $Q_{\rm p}$ este cofactorul părintelui. În toată lucrarea, Q fără indice în formulele de polinoame este un cofactor. Lățimea se exprimă separat în qubiți.

## 1. Ce se poate elimina

La un indice normal $i$ notez cu $D,N,Q,P$ cei patru coeficienți matriciali, în convenția din contract, și cu $E$ reziduul de lungime $L=70-2i$. Definițiile folosite în demonstrație sunt

    D S + N = z^(2i) E
    Q S + P = z^(2i−2) C
    N Q + D P = z^(2i−2)
    D C + z² Q E = 1.

În calcul intră numai D fără termenul constant, Q și E. Nu reconstruiesc N, P sau C. Pentru $i=0$ iau $D=1,\ E=S,\ Q=N=0,\ C=1$ și folosesc direct formula specială pentru numărător de mai jos.

**Lemă de trecere.** Fie $j=i+d$ un alt indice normal al aceleiași serii, cu $D_j=A$ și $E_j=V$. Pentru o serie întreagă sau trunchiată la 70 de poziții, cu $\deg N_i<i$ și $\deg D_i\le i$, avem

    U = (D N_j + A N)/z^(2i),        deg U < d
    D V = (A E + U)/z^(2d) mod z^(70−2j).

Numărătorul din definiția lui U este divizibil prin $z^{2i}$ deoarece ambele fracții sunt corecte pe acel prefix. Gradul său este sub $i+j$. Adunând cele două relații pentru reziduuri, ponderate cu D și A, se obține a doua egalitate. Dacă $E=H+z^{2d}T$ cu $\deg H<2d$, rezultă

    V = [A T + partea de la gradul 2d din A H] / D  mod z^(70−2j).

U dispare la extragerea coeficienților de grad mare. La ultimul indice normal, U este tocmai numărătorul drept necompletat. Formula explică de ce putem sări peste formarea lui. Dificultatea practică este să avem acces la D, A și H peste aceleași poziții. Mai jos rezolv această suprapunere pentru un salt oarecare și pentru două salturi consecutive de grad unu.

### Un salt de grad h

Dacă $E\ne0$, fie $h=1+\operatorname{ord}_z E$, $x=E/z^{h-1}$, $t=x_0\ne0$ și $\nu=h+1$. Calculez numai capetele

    y = (x/t) mod z^ν,       c = 1/y mod z^ν,       b = c/D mod z^ν.

Toate au termenul constant unu. Următoarele două rânduri și noul reziduu sunt

    A = b D + z^ν t Q,        Q' = z^(h−1) D/t
    V = [(A x + t)/z^ν] / D,   lungime 70−2(i+h).

Într-adevăr $Ax+t$ are primele $\nu$ poziții nule. În demonstrație putem alege $N'=bN+z^\nu tP$ și $P'=z^{h-1}N/t$. Atunci $N'Q'+AP'=z^{2(i+h)-2}$ și $V=(b x+t C)/z^\nu$. La $i=0$ se iau $N'=t z^{h-1}, P'=0$. Câtul inversat, normalizat, este b, deoarece $F/z^{h-1}=Dx/(1+z^\nu Qx)$ are același cap ca $Dx$.

Pentru o intrare admisibilă de ordin minim $k\le35$, diferența față de fracția finală are numărător de grad sub $i+k$. Prin urmare $h\le k-i$ când reziduul este nenul. Între i și $i+h$ nu există alt indice normal. Dacă $i+a$ ar fi unul, cu $0<a<h$, numărătorul diferenței între cele două aproximări ar avea simultan grad sub $2i+a$ și ordin cel puțin $\min(2i+2a,2i+h-1)\ge 2i+a$. Ar fi aceeași fracție, incompatibilă cu două ordine minime diferite. La $E=0$ opresc. Nu împart niciodată la $Q_0$ sau la $D_i$.

## 2. Unde se află fiecare cuvânt

Pentru $i>0$ fie $g=1+\operatorname{ord}_z Q$ și $\rho=Q_{g-1}$. Rândul precedent R este reprezentat prin $g-1$ zerouri, apoi $\rho$, apoi ultimele $i-g$ cuvinte ale lui Q împărțite la $\rho$. Pentru $i=0$ rândul este vid. Conversia dintre R și Q se face explicit la frontiere. După un salt, R nou conține $h-1$ zerouri, $1/t$ și exact $D_1,\ldots,D_i$. Acest ultim segment poate fi doar reetichetat.

La intrare se ocupă $i+i+70-2i=70$ cuvinte. Pentru un salt, scot din E doar $2h$ poziții și las T pe loc. Permutarea din funcția **wiring** are următoarea schemă, în care u sunt coeficienții din x înainte de împărțirea la t.

    [D₁…Dᵢ | R | 0^(h−1) | t | u₁…uₕ | T]
    [u₁ | 0^(h−1) | R | u₂…uₕ | t | D₁…Dᵢ | T]

1. Împart u la t. În caracteristica doi $c_1=y_1$. Calculez $c_2,\ldots,c_h$ în cele $h-1$ zerouri folosind $c_a=y_a+\sum_{v=1}^{a-1}y_v c_{a-v}$. Nu este nevoie de încă h cuvinte.
2. În R formez $tQ$ prin $\rho\mapsto t\rho$, apoi scalez partea de după pivot cu această valoare. Înlocuiesc temporar c cu b prin împărțire triunghiulară, adun partea lui $bD$ de la gradul $\nu$ peste R și refac c. Primele $i+h$ cuvinte sunt deja A fără termenul constant.
3. Scriu $x=t y+z^\nu T$. Înmulțesc T cu A în ordine descrescătoare a surselor. Adun $t\lfloor A y/z^\nu\rfloor$, unde paranteza înseamnă eliminarea coeficienților mici. Împart apoi la D în ordine crescătoare. Capetele c și y sunt încă prezente.
4. Folosesc $y=1/c\bmod z^\nu$ în sens descrescător ca să șterg $y_2,\ldots,y_h$. Inversez t. Se obține $[A_1,\ldots,A_{i+h},R',V]$. Cele $h-1$ poziții redevenite zero sunt chiar începutul lui R nou.

Inversa citește h ca poziția primului coeficient nenul din R nou, numărată de la 1. Recuperează t, reface y, înmulțește V cu D, scoate suma de la punctul 3 și împarte la A. Pe urmă scade partea mare din $bD$. **Abia acum** poate citi g din $tQ$ pentru a reface vechiul R. Șterge $c_2,\ldots,c_h$, reface u și inversează permutarea. Acești pași sunt incluși în **cell**.

Pentru ieșirea completată cu zerouri, $k=\max(\deg_z A,1+\deg_z Q_{\rm p})$ cu gradul polinomului zero considerat −1. Dacă ambii coeficienți de sus ar fi zero la $k>0$, identitatea de determinant la gradul $2k-2$ ar fi imposibilă. La întoarcere pornesc doar din cele 70 de cuvinte finale și mă opresc la primul $i\le18$. Este exact tăietura inițială. Apoi pot continua până la $i=0$ pentru verificarea celor 70 de momente.

## 3. Două salturi cu un singur calcul pe coada lungă

În această secțiune A este numitorul intermediar, B cel de după al doilea salt. La un i par din 18…32, dacă $h_1=h_2=1$, parcurg prima celulă pe **doar primele $2i+4$ cuvinte**. Din reziduul intermediar formez numai $s=E'_0$ și $p=E'_1$. În cele două poziții pun temporar

    w = s/t,     b = A₁ + p/s,     B = (1+bz) A + z² w D.

A și D sunt simultan accesibile deoarece noul rând precedent este $[1/t,D_1,\ldots,D_i]$. În **two_step**, funcția **add_B** adună contribuțiile celor trei termeni ai lui B direct la destinație. Nu memorez B separat. Pentru $H=E\bmod z^4$ și $c=A_1$ ajunge să reconstruiesc la utilizare câte o componentă din

    H/t = (1, c, w + A₂ + c², w (b+D₁) + A₃ + c³).

Formula se obține comparând gradele 2 și 3 în $D E'=(A E+t)/z^2$. Acum aplic pe $T=E\operatorname{div} z^4$ o singură dată

    T ↦ [B T + partea de la gradul 4 din B H] / D.

Refac $(s,p)$ și execut a doua celulă pe prefix, de data aceasta fără coadă. La întoarcere scot mai întâi celula a doua de pe prefix, înmulțesc coada cu D, scot contribuția lui H, împart la B și desfac prima celulă de pe prefix. La niciun moment nu am nevoie simultan de cei trei numitori ca rânduri de coeficienți.

**Rutare din date.** La dus testez $E_0=t\ne0$ și $w=E_2/t+D_2+(D_1+c)D_1+tQ_0+c^2\ne0$, cu $c=E_1/t$. La întors, pentru j par cel puțin 20, testez dacă ultimul salt este unu. Atunci A este deja în rândul precedent și testul pentru penultimul salt este $B_2+A_2+(B_1+A_1)A_1=sQ'_0\ne0$. Regula de paritate fixează aceleași perechi în ambele sensuri. Toate celelalte cazuri folosesc celula de la §2, inclusiv $m=0$. Niciun bit cu decizia de asociere nu este primit din tur.

**Ce rămâne din F.** Pentru $i>0$ folosesc t și cei h coeficienți neconstanți ai lui b, echivalenți cu primele $h+1$ poziții ale lui $F/z^{h-1}$, după cele $h-1$ zerouri cunoscute. Sunt coeficienții unui singur cât normalizat. Dacă ultimul salt epuizează toate pozițiile, acest cap și zerourile determină chiar toată problema locală, fără o trecere separată. La $i=0$ seria este deja S. Nu formez o serie F la rădăcină, o serie C, o pereche dreaptă sau o bandă de câturi. Încă actualizez tot reziduul rămas **la ieșirea fiecărui bloc**. Eliminarea reziduului intermediar este dovedită aici pentru perechi de salturi unitare.


## 4. Ce tarifăm și de ce

**PROJECTED.** Folosesc 42 T pe produs în corp, câte o facturare pe sens, cu forme liniare gratuite. Este un filtru pentru implementări care separă produsele biliniare pe rânduri și pe coadă, cu intrări formale generice. Nu transform frecvențele clasice în costul unui selector coerent. Dau gratuit inversele scalare, algebra capetelor în afara produselor indicate, contribuția lui H, orice măști și accesul la controale. În particular, în formula cu B factorizat dau gratuit coeficienții lui B la intrarea în înmulțirea cozii. **add_B** nu are o implementare la acest tarif. Nici prețurile mai mici ale unor circuite care ar partaja produsele între rând și coadă nu sunt excluse.

### Coeficienții mari înainte de coadă

La saltul $i\to i+h$ consider separat din A pozițiile $h+1,\ldots,h+i$. Controalele sunt coeficienții lui b și $\gamma=t\rho$, iar datele sunt $D_1,\ldots,D_i$ și cele $i-g$ cuvinte după pivotul din R. Ignor termenii liniari și poziția care primește direct $\gamma$. Pentru fiecare $D_j$ există produsul distinct $b_hD_j$ în poziția corespunzătoare. Fiecare dintre celelalte $i-g$ date este înmulțită cu $\gamma$ în poziția proprie. Secțiunile tensorului după date sunt independente, întâi prin proiecția pe $b_h$, apoi prin proiecția pe $\gamma$. Rezultă rang de cel puțin $2i-g$ pentru acest nucleu generic. La $h=1$ exact atâtea produse sunt suficiente pentru acea parte. Reversul este taxat simetric. La $i=0$ costul acestei părți este zero.

La intrarea și ieșirea din reprezentarea cu R taxez separat câte $i-g$ produse pentru scalări, la gradul respectiv. Când E este deja zero pot păstra direct Q. Dacă interfața ar furniza și ar consuma R, această cheltuială ar lipsi. Nu fac simultan această presupunere și presupunerea că ieșirea este Q normalizat.

### Coada. Două modele distincte

Pentru o coadă de lungime l, pun $n=\max(0,l-1)$. Un factor unitar de grad d are $k=\min(n,d)$ poziții neconstante relevante. Pentru convoluția strict inferioară, cu date și controale independente, folosesc

    J(n,k) = n+k−1, dacă n,k sunt pozitive, altfel 0.

Demonstrația se aplică și unui subspațiu de controale de dimensiune k care conține un element cu primul coeficient nenul. În orice descompunere biliniară, formele pe controale trebuie să genereze dualul spațiului, pentru că prima coloană a matricei de convoluție expune controlul întreg. Aleg $k-1$ forme independente modulo funcționala primului coeficient. Le anulez stabilind primul coeficient la unu. Aplicația rămasă pe cele n date este triunghiulară inversabilă de rang n. Sunt necesare încă n produse. Este o limită în această familie biliniară cu forme pe intrările originale. O recurență care folosește ținte deja modificate poate avea altă structură.

- **Două produse triunghiulare.** La un salt simplu se taxează separat factorii A și D de grade $i+h$ și i la $l=70-2(i+h)$. Împărțirea este tarifată ca programul invers al înmulțirii. La un bloc dublu se iau B și D de grade $i+2$ și i doar la $l=70-2(i+2)$, plus două produse pe primele două poziții intermediare. Scenariul cu prefix gratuit elimină inclusiv aceste două produse. Prețurile de rang nu includ o schemă de scriere pe loc. Numărul de produse al celor două triunghiuri literale pentru programul fără asociere este în recipisă separat.
- **Un raport furnizat gratuit, fără asociere.** Aici înlocuiesc ambele produse printr-o singură înmulțire generică cu $W=A/D=b+z^{h+1}tQ/D$. La D fix, partea neconstantă a lui W are un spațiu liniar de dimensiune cel puțin $\min(h,n)+\min(i-g+1,\max(0,n-h-g+1))$ pentru $i>0$. Prima parte vine din b, a doua din Q la poziții disjuncte. Pentru $i=0$ păstrez doar primul termen. Aplic J cu această dimensiune în ambele sensuri, favorabil. Dacă și returul trebuie scris ca un singur produs biliniar cu $W^{-1}$ primit ca intrare, cele n poziții neconstante ale inversei generează întregul spațiu. La ceilalți parametri fixați, coeficientul de ordin a este monic de grad a în $b_1$, iar $n<4096$. Recipisa include separat și această taxare asimetrică. Niciuna dintre variante nu produce raportul în mod gratuit într-un circuit cunoscut.

### Credite disjuncte

La 889 qubiți păstrez cei 62.220 T ai copilului stâng din modelul optimist. Din cei 44.016 T ai celorlalte operații de la rădăcină păstrez calculul lui E, $51\times84=4.284$ T, și recalcularea cofactorului, 28.392 T. Acord integral cei $135\times84=11.340$ T ai fuziunii vechi, deși ieșirea este acum cofactorul, iar trecerea la N rămâne necompilată. Înlocuiesc și cei 60.324 T pentru trecerea prin F și cei 56.332 T pentru copilul drept. Cele trei operații costau împreună 127.996 T în vechiul model. Niciuna nu poate fi dedusă din arhiva #76.

Păstrez 132.891,804150 T pentru S3 și scanare. Pentru fiecare dintre cele 262 de lățimi între 889 și 1.150, **screen** recalculează prețul stâng din **shared.entry_budget** și aplică $1{,}1912604648115832\,q^2 T/10^9$ cu zero erori. Maximul bugetului este la 889 qubiți. Pentru blocul studiat rămân strict sub **90.860,054259 T** la 300 miliarde și **80.238,458979 T** la 290 miliarde. Dacă o altă interfață ar oferi gratuit și recalcularea cofactorului stâng, primul plafon ar urca la 119.252,054259 T. Acest credit suplimentar nu este acordat în comparația principală.


### Rezultatul filtrului pe traseele ponderate

| Ipoteză la 889 qubiți | T pentru bloc, ambele sensuri | T pentru front | Total proiectat în miliarde |
|---|---:|---:|---:|
| Câte două operații triunghiulare la fiecare salt | 129.721,492 | 224.617,492 | 336,587195 |
| Un singur raport furnizat gratuit la fiecare salt | 93.014,745 | 187.910,745 | 302,028595 |
| **Blocurile de doi pași din §3** | **92.684,389** | **187.580,389** | **301,717572** |
| Aceleași blocuri, cu prefixul de două poziții gratuit | 91.630,946 | 186.526,946 | 300,725777 |
| Aceleași blocuri, cu ambele conversii R gratuite | 88.732,722 | 183.628,722 | 297,997163 |

În linia principală, coeficienții mari consumă 51.936,906 T și scalările de la cele două frontiere consumă 3.951,668 T. Ultima linie schimbă ambele interfețe și lasă numai 2.127,333 T pentru lucrările omise. Nu are o realizare la această lățime demonstrată aici. Pentru traseul complet 18→35 cu toate salturile unitare, tariful blocurilor este 115.080 T. În medie, la lățimile 906, 936 și 1.150, linia principală ajunge la 312,79, 329,12 și respectiv 475,90 miliarde. Toate minimele modelelor comparate sunt la 889. Nu adun liniile tabelului și nu prezint o diferență între modele ca economie certificată.

## 5. Limita accesului simultan la coeficienți

**Lemă algebrică, fără extrapolare statistică.** La prima tăietură $i=18$, consider domeniul formal al celulei, cu numitorii monici în X și coeficienți generici în GF(4096). Pot cere chiar ca A și D să fie prime între ele în reprezentarea monică în X. Pentru fiecare D fix, mai mult de jumătate dintre polinoamele A monice de grad 19 sunt admise. Într-adevăr, fiecare dintre cei cel mult 18 factori ireductibili distincți ai lui D exclude cel mult o fracție $1/4096$. O funcție afină binară constantă pe toate aceste valori este atunci constantă pe întregul spațiu al lui A. Celelalte date sunt arbitrare, cu restricția că pivoturile sunt nenule. Această ipoteză nu cere ca întregul sufix să provină de la un suport fizic. Cele două calcule de rang de mai jos sunt demonstrații pe domeniul formal, nu măsurători ale rangului lotului ponderat.

**Perechea.** În mijlocul blocului din §3 avem 19 cuvinte din A, 18 din D, cele trei scalare $1/t,w,b$ și 30 din T. Sunt 70 de cuvinte cu anvelopă afină binară de dimensiune 840. Dacă vrem să citim simultan și B prin forme afine fixe pe biți, $B_1=A_1+b$ este gratuit, dar $B_2,\ldots,B_{20}$ adaugă 19 cuvinte întregi. În orice relație afină binară, înlocuiesc b cu $b+1$ și adun relațiile. Diferența în pozițiile 2…20 este exact $A_1,\ldots,A_{19}$. Nicio formă binară nenulă pe acest segment nu poate fi constantă la D fix. Rezultă un minim de **1.068 qubiți** pentru acest acces simultan. Calculul pe cuvinte accesează B prin produse, de aceea nu se supune cerinței de citire afină.

**Raportul unui singur pas.** La același i și $h=1$, cele 70 de poziții după calculul lui A sunt A, D, pivotul și 32 de cuvinte din T. Înmulțirea generică a cozii ar folosi $W_1,\ldots,W_{31}$ pentru $W=A/D$. Primul este $A_1+D_1$. Pentru a verifica independența celorlalte 30, fixez $D=1+\alpha z$ și extind orice relație afină la toate valorile lui A prin argumentul de mai sus. Schimbarea lui $A_1$ cu u modifică $W_j$ cu $u\alpha^{j-1}$. Orice formă liniară binară pe un cuvânt se scrie $\operatorname{Tr}(\lambda x)$. Prin nedegenerarea urmei, pentru fiecare $\alpha$ rezultă o identitate polinomială în $\alpha$ de grad cel mult 30. Ea este nulă pe întregul corp, deci coeficienții aferenți lui $W_2,\ldots,W_{31}$ sunt toți nuli. Citirea simultană afină a cadrului și raportului cere **1.200 qubiți**.

Aceste limite admit generarea succesivă a coeficienților, citirea neliniară, alte codificări care renunță la o parte din cadrul inițial și programe comune care combină actualizările. Ele arată concret ce presupun modelele în care un rând sau un raport este disponibil gratuit în paralel.


## 6. Interfața de grad și limitele implementării

În test, lungimea m a pachetului de intrare și gruparea traseelor în funcție de coeficienți sunt clasice. Inversa obține m din ieșire. La tur, concatenarea brută cu tăietură variabilă nu este însoțită de o demonstrație că m poate fi citit din ea. Un circuit trebuie să ruteze și să șteargă acest control.

Există o posibilitate de codificare matematică fără etichetă externă. Este o observație separată, nefolosită în teste sau în tarif. Pentru $j=18-m$, primele j poziții din E sunt zero prin alegerea tăieturii. Pun următoarele j poziții în coeficienții de sub termenul dominant al unui polinom monic G de grad j în X. Rămân 34 de poziții din E. Dacă $d=X^mD(1/X)$ și $q=X^{m-1}Q(1/X)$, stochez $Gd$ monic de grad 18 și $Gq$ de grad sub 18, alături de cele 34 de poziții. Identitatea Bézout dă $\gcd(d,q)=1$, deci cel mai mare divizor comun monic al celor două polinoame este G. La $m=0$ iau $d=1,q=0$ și concluzia rămâne valabilă. Astfel se pot recupera m, E, d și q. Observația dovedește doar injectivitatea acestei alte interfețe. Nu oferă gratuit un algoritm reversibil de extragere a divizorului comun.

Cele 70 de cuvinte reprezintă starea algebrică persistentă, adică 840 de biți. Permutările din interiorul celulei sunt explicite, iar înlocuirea între completarea cu zerouri și cadrul cu sufix zero este o reordonare. Expresiile scalare, copiile de loturi NumPy, indicii de grupare și valorile de referință nu constituie o simulare a firelor auxiliare. Lipsesc sinteza produselor în loc, inversele și curățarea lor, selecția coerentă a pivoturilor, schimbarea gradului, permutările controlate și verificarea fiecărui semn HMR. Costurile cuantice reale pe sensuri, vârful în qubiți, HMR și economia netă rămân necunoscute. Ieșirea nu rezolvă conversia în N, convenția S3 sau completarea fără rădăcini multiple. Nu există build.


## 7. Verificări și reproducere

**VERIFIED, cuvinte.** Pe fiecare coloană am comparat A și cofactorul cu convergentul din cele 70 de momente. Separat, perechea dreaptă de referință a verificat $A=Dv+z^2Qu$ și $AE=u\bmod z^{2r}$. Aceste referințe nu intră în **sweep** sau în **recover**. Am comparat toate cuvintele refăcute de inversă, gradul m și apoi toate cele 70 de momente. Datele de referință și adresele tăieturilor servesc exclusiv pregătirii și verificării loturilor. Intrarea locală are SHA-256 `70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`.

| Lot | Coloane | Tăieturi | Salturi de grad unu | Salturi mai mari |
|---|---:|---|---:|---:|
| Ponderat | 102.400 | 102.362 la 18 și 38 la 17 | 1.335.199 | 302 de grad 2 |
| Istoric | 14 | toate la 18 | 188 | 0 |
| Dirijat | 631 | toate cele 19 tăieturi | 3.090 | 312 |

În lotul ponderat s-au întâlnit 30 de valori $Q_0=0$, 26 de valori $D_i=0$ și 57 de reziduuri active cu primul coeficient nul. Au fost 2.671.304 cuvinte de cap de tip $(t,b_1,\ldots,b_h)$ numărate pe întregul traseu la dus, cel mult trei simultan. În lotul dirijat au fost 154 de tăieturi la zero, 172 de reziduuri nule incluzând cazul complet nul și 214 de reziduuri active cu primul coeficient nul. Capetele pentru tăieturile pozitive au avut cel mult nouă cuvinte. Niciun lot nu a avut un singur salt inițial de la $m>0$ până la 35. Fără a extinde aceste eșantioane, am testat separat trei stări sintetice pentru fiecare dintre cele 630 de forme posibile $(i,h)$ ale celulei, în total 1.890 de teste locale, inclusiv gradele de salt lipsă din setul dirijat.

În toate cele 103.045 de cazuri diferențele la ieșire, la întoarcere și la verificarea pozițiilor care trebuiau să redevină zero au fost nule. Am verificat 642.099 de perechi în lotul ponderat, 90 în cel istoric și 1.359 în cel dirijat. Câmpul **skipped_intermediate_words** din recipisă numără volumul brut al trecerilor lungi omise, $\sum(68-2i)$ pe perechi. Trebuie scăzute cele două poziții calculate local per pereche pentru a obține numărul de coeficienți necalculați. În lotul ponderat sunt 13.518.128 poziții brute, dintre care am calculat 1.284.198 pe prefix. Au rămas **12.233.930 coeficienți intermediari necalculați**. Asta nu este o estimare de porți economisite.

Pe încă 200 de stări sintetice am comparat direct blocul dublu cu două celule consecutive, am inversat blocul și am forțat separat 200 de refuzuri corecte ale grupării pe fiecare sens. Amprenta SHA-256 a perechilor finale ponderate a coincis în rulările cu și fără grupare. Valoarea este `1253008be6d5d9568f3b83095b364d7b64adf635124816fd35c5a246e939fa28`. În rularea finală, controlul extern de resurse a raportat 80.752.640 octeți RSS la vârf. Nu au fost simulate porți sau faze.

**Reproducere.** Fișierul **check.py** este singurul program principal. Folosește utilitarele locale Apache-2.0 din **shared.py** și codul de aritmetică al consiliului, cu creditele Syed Asad Ali, Matt Liston și Arena. Rezultatele deterministe sunt în **receipt.json**, iar contractul de predare în **handoff.json**. Nu am apelat verificatorul competiției, nu am accesat sau produs KMB și nu am transferat date.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\astra_join'; $env:TMP=$env:TEMP=$PWD.Path; python -I -B ..\guard.py check.py
~~~

