<!-- SPDX-License-Identifier: Apache-2.0 -->
# R38 · Extensii și testul de paritate

**VERIFIED, domeniu local.** O fereastră are $k\le14$ produse, iar întrebarea este dacă există o scriere a aceluiași tensor cu cel mult $r=k-1$ produse. Un răspuns afirmativ nu afirmă minimalitatea lungimii găsite. O excludere este locală. Nu restrângem factorii la simetrie sau la lista termenilor inițiali. Putem proiecta fiecare factor pe spațiul inițial al modului său, deoarece tensorul este deja în produsul acelor spații.

## Trei dimensiuni în cât

Se folosesc notațiile din [PLANE.md](PLANE.md). Pentru $d=k-4$ o anvelopă W generată de produse care conține spațiul S al secțiunilor are nevoie de cel mult trei dimensiuni în afara lui S. Dacă produsele din S îl generează, am terminat. În caz contrar, orice W fezabil conține un produs P în afara lui S. Este suficient câte un P pe clasă nenulă, fiindcă $S+\langle P\rangle$ depinde doar de clasă. Căutăm prin [algoritmul pentru două dimensiuni](plane.cpp) o anvelopă a acestui spațiu mărit. La ieșire reconstruim numai secțiunile inițiale.

Dacă $g=d-\dim R>4$, unde R este spațiul generat de produsele din S, putem restrânge enumerarea. Pentru $t=\dim(W/S)\le3$, numărul de clase nenule ocupate este cel mult $2^t-1$. Relațiile dintre reprezentanți aduc cel mult $2^t-1-t\le4$ direcții în S. Prin urmare o pereche de produse dintr-o clasă are sumă în $S\setminus R$. Suma are rang doi. Cele trei descompuneri neordonate ale unei matrici binare de rang doi dau toate clasele necesare. Pentru $g\le4$ enumerăm în schimb toate produsele din spațiile comprimate dacă suma dimensiunilor este cel mult 14. Celelalte cazuri sau un buget incomplet dau UNKNOWN. Vezi [extension.inc](extension.inc).

## Patru dimensiuni în cât

[Enumerarea separată](four_space.inc) se aplică la $k=d+5$ și dimensiunea câtului ambiant $4\le m\le10$. O soluție cu mai puține direcții în cât se extinde la patru adăugând produse cu imagini independente, deoarece toate matricile elementare sunt produse. Enumerăm subspațiile de dimensiune patru în formă eșalonată redusă, cu toate alegerile de pivoți și biți liberi. Pentru fiecare, reunim produsele celor 16 clase, inclusiv clasa zero. Preimaginea planului are dimensiune $d+4$, deci este generată de produse exact atunci când reuniunea atinge acest rang. Verificarea numărului brut de produse este numai o condiție necesară. Eliminarea binară verifică independența și reconstruiește toate măștile în coordonate originale. Ieșirea la buget produce UNKNOWN.

## De la paritate la un certificat

Fixăm modul A de dimensiune $a$, secțiunile $M_x$ după contracția în x și rangurile matriciale $\rho(x)$. O soluție de lungime cel mult r se poate completa până la r prin coloane nenule pe A și matrice nule pe celelalte două moduri. Fie $m_u$ multiplicitatea coloanei u nenule pe A. Notăm $H=2^{a-1}$ și $\chi_u(x)=(-1)^{u\cdot x}$. Pentru o soluție avem

$$
w(x)=\sum_{u\cdot x=1}m_u\ \ge \rho(x),\qquad \sum_x w(x)=rH,\qquad
w(x)\bmod 2=p\cdot x,\quad p=\bigoplus_{m_u\ \mathrm{impar}}u.
$$

Încercăm toți p. Rotunjim fiecare rang în sus la prima valoare cu paritatea prescrisă și notăm rezultatul L. Excesul $e=w-L$ este nenegativ și par, cu sumă $s=rH-\sum L$. Pentru transformata Walsh nenormalizată și $u\ne0$ avem $\widehat e(u)=-Hm_u-\widehat L(u)$. Inegalitatea $|\widehat e(u)|\le s$ dă intervale întregi pentru fiecare multiplicitate. Suma acestor intervale trebuie să conțină r.

Pentru două coloane prezente, diferite, integrăm funcția nenegativă $e(1+\chi_u)(1+\chi_v)$ pe tot spațiul. Rezultă

$$
2H+\widehat L(u)+\widehat L(v)+\widehat L(u+v)\le s.
$$

Această condiție rămâne necesară și la multiplicități multiple. Eliminăm repetat orice coloană a cărei capacitate împreună cu capacitățile tuturor vecinilor compatibili nu ajunge la r. Dacă era obligatorie, ipoteza p cade.

## Reconstrucție sau excludere

În [rescue.cpp](rescue.cpp), pentru $s\le6$ distribuim toate unitățile din $s/2$ printre secțiunile nenule și reconstruim multiplicitățile prin transformata Walsh. Pentru s mai mare enumerăm multiplicitățile în intervalele de mai sus, verificăm suma XOR și reconstruim ponderile. Ramura care mai cere o singură coloană își cunoaște deja masca din paritate.

Pentru un profil admisibil alegem câte o coloană u și încercăm toate matricile P de rang cel mult unu compatibile cu $M_x\gets M_x+P$ și $w(x)\gets w(x)-1$ unde $u\cdot x=1$. Dacă o secțiune are $w(x)=\rho(x)$, ambii factori trebuie să aparțină spațiilor coloanelor și liniilor ei, deoarece o sumă de exact $\rho(x)$ produse care atinge rangul $\rho(x)$ are ambii factori colectiv independenți. Când există o astfel de secțiune, enumerarea poate porni din aceste spații. Dacă lipsesc, încercăm și matricea nulă. Pentru o secțiune cu rezervă de cel puțin două unități testul de rang este automat satisfăcut după o singură eliminare. La epuizarea coloanelor toate matricile reziduale trebuie să fie zero. O soluție se verifică în baza inițială. Un mod e suficient pentru o excludere numai dacă întregul său arbore relevant a fost parcurs sau un certificat direct se aplică. La epuizarea resurselor putem încerca alt mod, iar lipsa unui verdict complet rămâne UNKNOWN.

## Două teste auxiliare

* **Proiecție.** Dacă o contracție pe A dă $b c^\top\ne0$, proiectăm B modulo b. Acum contracția pe A este nulă. Într-o scriere concurentă exista cel puțin o coloană A activă în contracția inițială. Putem proiecta A pe nucleul contracției de-a lungul acestei coloane, păstrând tensorul deja proiectat pe B și eliminând cel puțin un termen. Aceeași proprietate se aplică pentru C modulo c. Dacă după proiecție sunt necesare peste $r-1$ produse, formula inițială cu r produse este imposibilă. Cazul comprimat $4\times4\times4$ cu rang patru în fiecare contracție nenulă folosește [lema de nouă produse](../bound/PROOF.md).
* **Limita Hamming.** Dacă $a=6$, toate cele 63 de ranguri nenule sunt cel puțin cinci și $r\le13$, coloanele ar da un cod binar de dimensiune șase la distanță minimă $\delta\ge5$. Media ponderilor nenule este $32r/63<7$. Alegem un cuvânt de pondere minimă, deci $\delta=5$ sau 6. Eliminăm coordonatele suportului său. Pentru orice alt cuvânt independent, suma ponderilor lui și a sumei sale cu primul este $\delta$ plus de două ori ponderea rămasă, deci aceasta este cel puțin $\lceil\delta/2\rceil\ge3$. Nucleul are exact o dimensiune. Rămâne un cod de dimensiune cinci și lungime cel mult opt. Completat cu zerouri până la lungime opt, ar cere $32(1+8)>256$ vectori în bile disjuncte de rază unu.

Codurile de ieșire din jurnalul secundar indică epuizarea ipotezelor de paritate (1), lema de ordin patru (2), absența profilurilor de ponderi (3), epuizarea reconstrucțiilor (4), o soluție construită (5), eliminarea tuturor termenilor izolați (6), epuizarea planurilor (7), succes pe un plan (8) sau limita Hamming (9). În sumar se adaugă 10 pentru o proiecție prealabilă. Codul 0 nu este o dovadă.
