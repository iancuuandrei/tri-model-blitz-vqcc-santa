<!-- SPDX-License-Identifier: Apache-2.0 -->
# R38 · Determinarea rangului la cel mult două direcții suplimentare

Pentru o fereastră de $k\le14$ produse, alegem un mod de ieșire. Fie $S$ spațiul matricilor obținute prin toate contracțiile pe acest mod și $d=\dim S$. Un tensor are o descompunere cu cel mult $r$ produse exact atunci când S este inclus într-un spațiu generat de cel mult $r$ matrice de rang unu. Coordonatele secțiunilor inițiale în această bază sunt măștile de ieșire. Putem lucra în spațiile factorilor de intrare prin proiecții liniare care fixează tensorul. Algoritmul folosește măști pe cel mult 14 coordonate pentru fiecare mod și matrici cu cel mult 14 linii de câte 14 biți.

Căutăm $r<k$. Când $d\ge k-3$, sunt suficiente cazurile cu $h=r-d\le2$. O fereastră de rang matricial $d=k$ este imposibil de scurtat. Pentru $d<k-3$ putem căuta în continuare o soluție cu $h\le2$, dar un eșec al acestei căutări rămâne UNKNOWN. Dacă bugetul de lucru expiră, răspunsul rămâne UNKNOWN pentru orice d.

## Clasele care contează

Notăm cu R anvelopa liniară a matricilor de rang unu din S și cu $g=d-\dim R$ numărul de direcții lipsă. Enumerăm cele $2^d-1$ secțiuni nenule în cod Gray. Într-o clasă nenulă $q$ modulo S, notăm cu $A_q$ mulțimea matricilor de rang unu. Definim
$$
D_q=R+\operatorname{span}\{P+Q:P,Q\in A_q\}.
$$
Diferențele au rang cel mult doi și orice diferență de rang unu este deja în R. O matrice binară de rang doi are exact trei descompuneri neordonate în două produse. Într-adevăr, primul factor trebuie să formeze o bază ordonată a spațiului coloanelor. Avem șase alegeri cu ordinea inclusă și coeficienții din dreapta sunt unici. Enumerarea acestor perechi pentru fiecare secțiune de rang doi din afara lui R descoperă deci toate clasele cu $D_q\ne R$ și o bază pentru contribuția lor. Dacă unul dintre cei doi termeni ar aparține lui S, ambii ar aparține lui R, ceea ce ar contrazice alegerea secțiunii.

## De ce ajung cel mult trei clase

Un spațiu generat de produse care îl conține pe S are în cât, pentru $h=0,1,2$, cel mult 0, 1 sau 3 clase nenule. Într-un plan binar acestea sunt $p,q,p+q$. Alegem câte un reprezentant de rang unu din fiecare clasă ocupată. După eliminarea diferențelor din aceeași clasă, singura relație posibilă între reprezentanți este suma celor trei, când există toți trei. De aici rezultă următoarele teste.

1. Dacă $g=0$, o bază a lui R dă răspunsul. La $g=1$, trebuie și ajunge o secțiune din afara lui R cu rang cel mult $h+1$. Se adaugă descompunerea ei la baza lui R.
2. Pentru $g>0$ și $h=1$ este necesară și suficientă o clasă cu $D_q=S$. Pentru $h=2$, secțiunile de rang cel mult doi trebuie să genereze cel puțin $d-1$ dimensiuni, iar cele de rang cel mult trei trebuie să genereze toate cele d.
3. Dacă o singură clasă productivă are $\dim D_p=d-1$, fixăm $P\in A_p$. Căutăm $M\in S\setminus D_p$ de rang cel mult trei cu $\operatorname{rank}(M+P)\le2$. Dacă o soluție folosește doar o clasă productivă, ea are nevoie de o relație între trei clase. Putem înlocui reprezentantul ei din $A_p$ prin P, deoarece diferența aparține lui $D_p$. Invers, anvelopa produselor folosite pentru $D_p$ împreună cu P costă d dimensiuni, iar descompunerea lui $M+P$ adaugă cel mult două.
4. Pentru două sau trei clase productive încercăm perechile p, q. Luăm $D=D_p+D_q+D_{p+q}$, folosind R pentru o clasă neproductivă sau absentă. Dacă D are dimensiune d, avem soluție. Dacă are mai puțin de $d-1$, o singură relație nu ajunge. La $d-1$ și trei clase productive, suma reprezentanților trebuie să fie în afara lui D. Dacă a treia clasă nu e în index, încercăm toate matricile M de rang cel mult trei din $S\setminus D$ și verificăm dacă $M+P+Q$ are rang unu. Acest test acoperă inclusiv clasele cu exact un reprezentant de rang unu.
5. Clasele sunt parcurse în ordinea descrescătoare a dimensiunii lor suplimentare. Pentru trei clase productive e suficientă perechea primelor două. Dacă dimensiunile lor suplimentare sunt $f_1\ge f_2$ și $f_1+2f_2<g-1$, niciun al treilea termen posibil din sufix nu mai ajunge. Orice ieșire din lipsă de buget este separată de o excludere.

Toate soluțiile sunt reconstruite în coordonatele originale prin eliminare binară și verificate separat ca tensori. Condiția asupra lui d este locală. A scurta o fereastră dintr-o stare cu produse adăugate anterior poate readuce doar costul inițial.

În [implementare](plane.cpp), codurile pozitive 1–8 indică o bază internă, o secțiune de rang doi, una de rang trei, o clasă, o clasă plus un reziduu, suma spațiilor de diferențe, trei clase productive cu relație sau două clase plus un al treilea reprezentant. Codul intern −9 indică expirarea bugetului. Rezultatul public PROVED indică doar imposibilitatea unei scurtări stricte a ferestrei date.
