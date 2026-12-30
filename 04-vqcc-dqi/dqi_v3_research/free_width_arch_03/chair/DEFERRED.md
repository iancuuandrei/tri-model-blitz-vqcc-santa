<!-- SPDX-License-Identifier: Apache-2.0 -->
# Amânarea coeficienților care nu influențează alegerea salturilor

[Verdictul rundei](../RESULTS.md) · [A doua construcție, cu scări reciproce](RECIPROCAL.md)

## 1. O singură matrice pentru două rânduri și reziduu

[Cod](strips.py) · [Date](../receipts/strips.json)

La un avans de grad h, în notația [recurenței de bază](../../free_width_arch_02/chair/DERIVARE.md), transformarea coloanei (D,zQ) este

    W_h = [[α, ρ z^h], [z^h/ρ, 0]],       det W_h = z^(2h).

Prin compunere, o creștere totală t dă o matrice W de grad cel mult t, de determinant z^(2t). Scriem (A,zB)=W(D,zQ) și u=W₁₂/z. Rezultă

    A E + u = z^(2t) D V,                 deg u < t,

cu trunchiere la lungimea lui E. Pentru a decide avansurile până la un prag de cel mult r grade noi, putem omite temporar coeficienții peste d=2r−1 din D și pe cei de la d în sus din Q. Diferența în coloana normalizată e divizibilă prin z^(d+1). Prima linie după orice număr de pași cu aceleași controale diferă deci printr-un multiplu de z^(2r). Din identitatea de mai sus, după i grade, primii 2(r−i) coeficienți ai reziduului coincid. Aceasta justifică inductiv aceleași controale pentru capetele scurte și lungi. Dacă d≥m aplicăm direct pasul obișnuit, fără amânare.

Pentru d<m, punem k=m−d. Păstrăm la sfârșitul celor două rânduri k coeficienți X,Y din coloana inițială, în loc de a-i modifica la fiecare pas. La sfârșitul blocului trebuie adăugat z^(d+1) W(X,Y) la perechea scurtă. Primele t poziții ale acestui produs se suprapun peste rezultatul scurt, iar următoarele k înlocuiesc X,Y. La întoarcere, matricea cu ordinea coeficienților inversată la gradul t are determinant 1. Adjuncta ei permite refacerea celor k cuvinte din fiecare rând printr-un produs trunchiat, apoi eliminăm cele t corecții.

**Recuperarea matricei.** Primele 2t poziții din A și B sunt suficiente pentru desprinderea succesivă a pașilor. Din h=1+ord B și ρ=1/B_(h−1) obținem D=ρ B/z^(h−1). Pentru refacerea lui α e suficient A/D modulo z^(h+1). Din (A+Dα)/(ρz^(h+1)) rezultă primele 2(t−h) poziții ale vechiului Q. Întreaga construcție folosește un prefix din rezultat. În cazul limită d=2t−1, coeficientul B_(2t−1) rămâne intact fiindcă linia a doua a lui W se anulează la origine. Am verificat că aceleași patru polinoame sunt obținute înainte și după scrierea zonelor suprapuse.

**Legătura cu reziduul.** Din A,B și W refacem D,zQ prin adjunctă, eliminând primele 2t poziții nule. Prefixul vechi de 2t poziții este H=u/A modulo z^(2t). Pentru T=E div z^(2t), produsul cu prima linie și actualizarea reziduului folosesc aceeași matrice.

    V=(A T + ⌊A H/z^(2t)⌋)/D
    T=(D V + ⌊A H/z^(2t)⌋)/A.

Este o reutilizare algebrică demonstrată. Prețul obținerii operanzilor care depind neliniar de W trebuie adăugat într-un circuit. Nu există un tabel de câturi primit de la tur.

**VERIFIED.** La pragurile 22,27,31,35 am verificat 102.400 de cazuri ponderate, 14 istorice și 664 dirijate. Pe cele 102.414 de cazuri locale am aplicat 347.657 de blocuri cu coeficienți amânați. Dintre ele, 85 au avut coeficientul de vârf al primei intrări a matricei egal cu zero. Am obținut amprentele canonice ale ambelor capete și am refăcut toate cuvintele la întoarcere. Starea de frontieră ocupă 70 de cuvinte. Temporarele aritmetice din cod sunt clasice.

## 2. Evaluare ciclică și corecția obținută exclusiv din rezultat

[Cod](cyclic.py) · [Date](../receipts/cyclic.json)

Când k divide 4.095 și k≥2t, folosim cele k rădăcini distincte ale lui z^k+1. Pentru o pereche de lungime k notată X, scriem

    W X = L + z^t H,                grad L < t.

Înmulțirea punctuală prin z^(−t) W are determinant unu și produce după interpolare C=H+z^(k−t)L. Avem nevoie atât de H, cât și de L. Definim

    R = adj(W) (C mod z^t) mod z^t.

Întrucât k≥2t, pozițiile mici din C coincid cu cele din H. Identitatea det W=z^(2t) implică adj(W)L=z^t(adj(W)H+z^t X). Partea stângă are grad sub 2t. Rezultă R=adj(W)L/z^t și **W R=z^t L exact**. Refacem deci L din primele t poziții ale lui C. Aceleași produse îl adaugă la rândurile scurte și îl scot din ultimele t poziții ale lui C. Registrele sursă nu se suprapun cu aceste două destinații. La retur efectuăm corecția înaintea operației punctuale inverse.

O matrice de determinant unu cu rânduri (a,b),(c,d) și c nenul se aplică prin trei forfecări cu factori (d+1)/c, c și (a+1)/c. Când c=0, adunăm prima linie la a doua pentru a obține un pivot nenul a și compensăm la ieșire. În lotul local am întâlnit 1.451 de pivoți nuli la 6.795.555 de acțiuni punctuale, repartizați pe 1.448 de blocuri. Am tratat inclusiv cele două apariții dirijate. Toate ieșirile au coincis cu recurența independentă.

## 3. Măsurători la 18→22

[Acțiunea completă asupra zonelor amânate](physical.py) · [Recipisă](../receipts/physical.json) · [Factorizarea punctuală](point.py) · [Recipisă](../receipts/point.json)

La k=9 și t=4 am implementat pe porți transformările liniare de coordonate la intrare și ieșire pe două serii de câte nouă poziții, nouă acțiuni de matrice și corecția de mai sus. Pentru matricea punctuală folosim direct patru produse ca să obținem perechea nouă în 24 de fire temporare. După schimb, măsurăm vechea pereche în baza X. Semnele se plătesc prin cele patru produse din adjunctă, deoarece determinantul punctual este 1. Nu se face o împărțire prin c. Pentru R construim câte un cuvânt, adunăm contribuția lui în cele două destinații și îl ștergem prin HMR.

**VERIFIED.** Acțiunile punctuale costă 1.512 T pe sens. Corecția costă 2.484 T pe sens. Totalul de 3.996 T acoperă trecerea pe zonele amânate. Am verificat 61.846.800 de semne pe intrări, fără erori de valori, faze sau temporare. Circuitul include cele 840 de fire de date, 15 cuvinte suplimentare de coeficienți, un bit și 24 auxiliare. Rezultă 1.045 Q. Coeficienții sunt furnizați. Prepararea lor lipsește. La dezactivare este furnizată z^t I. Au fost 102.311 activări ponderate, 14 istorice și 180 dirijate. Dintre activările ponderate, 208 includ o evaluare cu c nul.

**VERIFIED pe porturi diferite.** Acțiunea punctuală prin trei forfecări costă 138 T pe sens, inclusiv 12 T pentru corecția condiționată. Cu un singur pachet de trei factori și un bit furnizate în avans, rezultă 877 Q. Am testat-o pe cele nouă puncte din fiecare caz. Nu are HMR. Dacă toate cele nouă pachete sunt stocate simultan, rezultă 1.173 Q. Nici pregătirea succesivă, nici corecția ciclică nu sunt incluse în prețul de 138 T.

**VERIFIED pentru citiri afine.** Pe câte 2.048 de stări valide ale celor cinci blocuri, citirea simultană a stării și a matricei are rang 1.008 la t=4 și 960 la t=3. La un singur punct, fiecare dintre cele trei poziții testate are rang 888 împreună cu starea. La două puncte date, rangul este 936. Cuvântul B₀ este deja egal cu primul coeficient nenul posibil al intrării W₂₁. Un registru duplicat poate fi evitat. Aceste rezultate nu stabilesc vârful unei implementări care citește succesiv. [Calcul](ranks.py) · [Martori](../receipts/ranks.json).

## 4. În ce moment se pierde avantajul

[Tarife](../receipts/screen.json) · [Reevaluare cu operațiile măsurate](../receipts/reprice.json)

**PROJECTED.** În reprezentarea de preț cu rândul anterior scalat, evităm 2kt produse când amânăm k coeficienți pe t pași. Pentru două convoluții independente pe coloane, scăzând termenii liniari, folosim tariful de 4(k+t)−6 produse. Construcția coeficienților matricei peste capete furnizate folosește 2(t−1)² produse în schema cu rând anterior scalat. Acest preț nu include conversia la forma cu determinant unu, spațiul, ștergerea, selecția sau generarea controalelor.

- Cu matricea furnizată și produse în registre noi, minimul modelului este 82.488 T, respectiv 292,118 B.
- Taxând o preparare pe sens în reprezentarea scalată, rezultă 89.712 T și 298,919 B. Cu două preparări ajungem la 95.004 T și 303,901 B.
- Trei produse pe punct cu corecția complet gratuită dau 79.128 T și 288,955 B. Acest calcul omite tocmai contribuția care recuperează L.
- Cu rețeaua de corecție explicită, costul ei pe sens este 42(4t²−t−2)+12t. Chiar la tariful ipotetic de 126 T pe punct, cu controale gratuite, reoptimizarea ajunge la 302,930 B. Cu 138 T pe punct obținem 304,692 B, iar cu 168 T pe punct obținem 308,500 B. La alte dimensiuni tarifele sunt extrapolate din aceeași structură de circuit.

Această recalculare păstrează optimist 889 Q. Nu acordăm economii în bugetul real. O variantă utilă trebuie să facă mai ieftină atât acțiunea punctuală, cât și corecția, în timp ce își produce coeficienții în spațiul disponibil.
