<!-- SPDX-License-Identifier: Apache-2.0 -->
# Înmulțirea binară la cel mult 39 de porți cu simetrie la puterea a patra

**VERIFIED, domeniu restrâns.** Consider tensorul produsului din $K=\mathbb F_{4096}$, cu termenii
$$w\,\operatorname{Tr}_{K/2}(Ax)\operatorname{Tr}_{K/2}(Ay).$$
Cer stabilitatea sub $(A,w)\mapsto(A^4,w^4)$, deci inclusiv ponderile sunt legate prin această acțiune. [Programul](lifts36.py) nu găsește o soluție de cel mult 39 de termeni în această familie. Condiția asupra ieșirilor este relevantă fiindcă ordinul grupului este par. Nu am presupus că orice alegere de ponderi se poate simetriza.

## Reprezentarea în două coordonate

Fie $F=\mathbb F_{64}$, cu polinom $x^6+x+1$. [Controlul](control36.py) construiește explicit izomorfismul în reprezentarea competiției, cu rădăcina 197 și $\eta=530$ astfel încât $\eta^2+\eta=\delta$, $\eta^{64}=\eta+1$. S-a verificat tabla celor 4.096 de produse de bază din $F$. Notez $\tau=\delta+\delta^2$, deci $\eta^4=\eta+\tau$.

Dacă $x=x_0+\eta x_1$, $A=(a+b)+\eta a$ și $w=(u+v)+\eta v$, controlul este $[a,x_0]+[b,x_1]$ unde $[p,z]=\mathrm{Tr}_{F/2}(p z)$. Conjugarea de ordin doi păstrează $a,v$ și adună $a$ la $b$, respectiv $v$ la $u$. Scriu $L(p,q,w)$ pentru aplicația $(x,y)\mapsto w[p,x][q,y]$ pe $F$. Suma termenilor unei perechi conjugate se verifică prin trei sisteme.

1. Restricția la $x_0,y_0$ cere $\sum L(a,a,v)=M_F$.
2. Componenta reală mixtă cere $\sum (L(a,b,v)+L(a,a,u))=0$. Componenta în $\eta$ decurge din pasul precedent.
3. Componenta reală a lui $x_1 y_1$ este
$$\sum\left(L(b,b,v)+L(a,b,u)+L(b,a,u)+L(a,a,u)\right)+S=\delta M_F.$$
Aici $S$ colectează termenii fixați de conjugarea de ordin doi. Componenta în $\eta$ se obține adunând prima ecuație și cele două ecuații mixte.

## Acoperirea orbitelor

Sub ridicarea la puterea a patra, lungimile posibile în $K$ sunt 1, 2, 3 și 6. În cazul simetric, indicii de intrare repetați se pot grupa prin însumarea ieșirilor. Orbitele de lungime 1 și 3 se află în $F$ și contribuie numai la $S$. O orbită lungă generează trei perechi conjugate, o orbită de lungime doi generează una. Pentru o pereche trecerea la următorul termen schimbă $a,v$ în $a^4,v^4$ și $b,u$ în $b^4+\tau a^4,u^4+\tau v^4$. Într-o orbită de lungime doi, putem scrie $b=e a+b_0$ și $u=e v+u_0$ unde $e^4+e=\tau+1$, iar $a,v,b_0,u_0$ sunt în $\mathbb F_4$. Alegerea celui de-al doilea membru al unei perechi ca reprezentant permite fixarea unui bit al lui $b$.

Pe $F$, cei 63 de indici nenuli formează 20 de orbite de trei și trei puncte fixe. Sunt necesari cel puțin 14 indici distincți în prima ecuație. Într-adevăr, controalele dau un cod binar de dimensiune șase și distanță cel puțin șase. Proiectând în afara suportului unui cuvânt de greutate minimă $d$, codul rezidual are dimensiune redusă cu unu și distanță cel puțin $\lceil d/2\rceil$ deoarece se poate adăuga acel cuvânt pentru a reduce la jumătate greutatea pe suportul său. Iterând se obține lungimea minimă $6+3+2+1+1+1=14$. Când numărul orbitelor distincte de trei este sub patru, cel mult 12 indici distincți sunt disponibili.

[subfield36.py](subfield36.py) testează condiția liniară pe toate proiecțiile admisibile. [liftprofile36.py](liftprofile36.py) include atât repetarea unei clase proiectate cât și proiectarea unei orbite lungi pe un punct fix. Pentru un $a$ fix nenul din $\mathbb F_4$ există două orbite distincte de lungime doi, deoarece cele patru posibilități pentru $b_0$ formează perechi care diferă prin $a$. La lungimi mai mari admit și alegeri redundante. Acestea măresc domeniul de căutare.

## Verificarea celei de-a treia ecuații

Sistemul inițial este liniar în $v$ pentru controale proiectate fixate. Fiecare soluție dă un sistem afin pentru $b,u$. Pe nucleul acestuia, ultima ecuație are grad binar cel mult doi. Valorile în origine, pe baza canonică și pe sumele de câte două elemente de bază determină toți coeficienții. Programul enumeră apoi întregul tabel. O proiecție liniară de 64 de biți filtrează candidații. Ea poate produce coincidențe false, dar o egalitate adevărată are obligatoriu aceeași imagine. Fiecare coincidență este verificată pe cei 216 biți originali.

Termenii rămași au buget impar între unu și nouă. Până la cinci se enumeră direct. Pentru șapte se descompune bugetul în șase și unu, iar pentru nouă în șase și trei. Orice combinație de orbite de lungime unu sau trei încape în aceste partiții, deoarece sunt disponibile cel mult trei orbite distincte de lungime unu. Grupul de șase se descompune în două grupuri de trei.

**VERIFIED.** [Recensământul complet](../receipts/lifts36.json) are 2.712 familii, 24.960 de sisteme mixte și 181.723.476 de completări verificate. [Controlul pozitiv](../receipts/control36.json) pornește din soluția de 45 a studiului precedent. Toate ecuațiile sale trec, inclusiv filtrul final cu nouă termeni de subcorp, după care se refac cele 144 de produse ale vectorilor de bază. Nicio limită asupra circuitelor nesimetrice generale nu rezultă de aici.

## Extindere la două controale diferite

Am păstrat aceeași proiecție $a$ pe $F$ în cele două intrări, dar am permis $b$ pe partea stângă și $b+c$ pe partea dreaptă. Pentru comparabilitate, restrâng subfamilia la șase orbite de lungime șase cu ambii indici de lungime șase, cel mult una de lungime doi cu ambii indici de lungime doi și restul termenilor din subcorp. Toate proiecțiile perechilor nefixate sunt nenule. Ponderile de ieșire continuă să respecte ridicarea la puterea a patra.

Al doilea sistem mixt diferă de primul prin condiția liniară $\sum L(a,c,v)=0$. Când orientarea reprezentantului se schimbă în cadrul perechii conjugate, $c$ nu se modifică. La ridicarea la puterea a patra se transformă exact în $c^4$. Corecția părții reale a ecuației finale este
$$\sum\left(L(b,c,v)+L(a,c,u)\right).$$
Pentru o soluție fixă a sistemului în $c$ această corecție este afină peste spațiul soluțiilor anterioare. Astfel [asym36.py](asym36.py) poate parcurge ajustările prin schimbarea unei singure coordonate libere la fiecare pas. La bugetul final de un produs, proiecția modulo spațiul generat de toate completările de un produs este doar un test necesar. La trei produse se testează toate sumele de contribuții din subcorp.

**VERIFIED, domeniul specificat.** [Recensământul asimetric](../receipts/asym36.json) are 7.505 sisteme. În 4.590 dintre ele, a doua ecuație mixtă obligă $c=0$. În total 1.250.823.488 de completări au fost testate și niciuna nu a trecut filtrul necesar. Această căutare se suprapune parțial cu cea simetrică. Totalurile nu se adună. Rămân neexaminate proiecțiile diferite pe cele două intrări și ponderile fără simetrie impusă.
