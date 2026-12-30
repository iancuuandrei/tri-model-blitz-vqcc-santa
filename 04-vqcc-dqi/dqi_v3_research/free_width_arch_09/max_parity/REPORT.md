<!-- SPDX-License-Identifier: Apache-2.0 -->
# Sinteză și extracție în aceleași 70 de cuvinte

**103.078 de cazuri corecte dus-întors.** Am eliminat W și banda de câturi. Doi pivoți simpli împart aceeași actualizare a cozii. Pe un traseu de 70 de ceasuri simple, numărul termenilor cu coeficient variabil din cele două operații triunghiulare scade de la 30.450 la 14.928 pe sens.

**Ținta de sub 190.000 T rămâne deschisă.** Pentru fiecare dintre cele trei reprezentări fixe testate, păstrarea tuturor frontierelor pare cere cel puțin **194.040 T** în modelul în care orice operație neliniară livrează cel mult 12 biți și costă minimum 42 T. Deducția folosește toate cele 49 de poziții auxiliare. O cale de a evita ipoteza este să trecem direct peste o frontieră. Mai jos dau o reprezentare reversibilă a unui interval și o familie de coliziuni pe care o rezolvă.

## Cum dispare al doilea reziduu

Scriu F,G în ordine crescătoare și P pentru cele L=70−n cuvinte rămase. La n par, ultimul 1 din F este implicit. La n impar, ultimul 1 din G este implicit. Astfel F,G ocupă împreună n cuvinte. Starea de început este F=1, G=0, P=S. Coeficienții sunt în corpul cu 4096 de elemente al instanței publice DQI.

Pentru ℓ=ord(P), k=ℓ+1, h=2ℓ+1, iau d=(P/x^ℓ)⁻¹ mod x^k. Notez D=dF+x^kG și Q=x^ℓF. Invarianta utilă este

    F²W = FG + xG²P.

Inițial ambele părți sunt nule. Înlocuind W în formula filtrului din [parity.py](../chair/parity.py) obțin

    x^h F² P' = D²P + x^ℓ FD.                                    (1)

Într-adevăr h+1=2k, iar termenii în dF și x^kG nu au produs încrucișat la pătrat. Citită invers, (1) dă D²W'=DQ+xQ²P' deoarece W'=P. Inducția folosește numai precizia rămasă. Rezultă și W=G/F+x(G/F)²P, deci W₀=G₀/F₀ chiar dacă G₀=0.

La fiecare tăietură Pⱼ este coeficientul x^(n+j) din F²S, iar Wⱼ cel de grad n−1+j din G²S. Relațiile se păstrează prin G'=x^ℓF și D²=d²F²+x^(2ℓ+2)G². Programul citește S numai la inițializare. Nu recitește momente consumate și nu formează W.

## Un singur salt, inclusiv ℓ=34

1. Cele ℓ zerouri inițiale și un cuvânt auxiliar curat dau k locuri. Acolo transform 1 în d prin împărțire triunghiulară la primele k cuvinte ale lui y=P/x^ℓ. Este numai pivotul local, de lungime k.
2. Adun partea de la gradul k din dF peste G, apoi înmulțesc chiar zona lui d cu F modulo x^k. Cele două zone formează acum D.
3. Aplic y ← D²y + FD modulo x^(L−ℓ). Primii k coeficienți se anulează prin (1). Împart restul la F² și obțin P'. Cele k zerouri refac cele ℓ locuri pentru Q și cuvântul auxiliar curat.

La retur ℓ=ord(Q) deoarece F₀≠0. Recuperez F din Q. Cu cele ℓ zerouri și auxiliarul pun la loc prefixul nul, înmulțesc restul cu F², adun FD și împart la D². Inversez pasul 2, înmulțesc d cu y modulo x^k și adun 1. Toate cele k locuri sunt din nou zero. Înmulțirea triunghiulară parcurge indicii în ordine descrescătoare, iar împărțirea în ordine crescătoare. Pentru pătrate, coeficienții pari și impari formează două șiruri independente.

## Două ceasuri, o singură parcurgere a fiecărui triunghi

În derivare pun R=P/F². Ecuația (1) devine x^h R'=R+x^ℓ/(FD). Pentru două salturi consecutive cu ordine a,b, r=a+b+1, notez J primul numitor, v al doilea pivot și D=vJ+x^r F. Atunci

    x^(2r) R'' = R + x^a/(FJ) + x^(2a+1+b)/(JD)
               = R + x^a v/(FD).

J dispare exact. În cod fuzionez a=b=0 la n=2m. După ce verific P₀≠0, pun u=1/P₀. Dacă u²P₁+G₀/F₀ este nenul, notez cu v inversul lui. Cu J=uF+xG și D=vJ+xF, ecuația efectivă este

    x² F² P'' = D² P + vFD.                                       (2)

- Păstrez F. În cele m poziții ale lui G fac succesiv G ← G+uF[1:], G ← vG+F[:-1]. Acolo se află acum D[1:m+1]. Primul auxiliar trece de la u la uF₀ și la D₀=v uF₀. Al doilea păstrează v. Vârful lui D este 1.
- Aplic (2) direct peste P. Produsele vFᵢ pot fi distribuite pe rând peste coeficienții lui D. Primele două cuvinte se anulează. Împart coada la F² fără să refac J.
- În cele m poziții ale lui F obțin J[1:] prin (F[:-1]+D[1:m+1])/v. În cele două locuri eliberate pun D₀ și J₀=D₀/v. La ieșire am D,J,P''.

O pereche se încheie doar la t par. La întoarcere, dacă termenul constant al celui de-al doilea rând este nenul, ultimul salt a fost simplu. Atunci v=D₀/J₀, iar F₀=D₁+vJ₁, cu J₁=0 dacă lipsește. Acesta este termenul constant al rândului secund de la t−1. Este nenul exact când și penultimul salt a fost simplu. Testul identifică perechea fără niciun istoric. Toate celelalte cazuri folosesc (1). O coadă complet nulă oprește avansul. La ieșire, după n=2m, întorc ordinea în fiecare rând stocat și completez la 35+35 cu zerouri. Aceste două rânduri sunt D[1:] și V în convenția terminală a referinței. La retur m este lungimea până la ultimul nenul din primul rând, deoarece F₀≠0.

Numărul de cuvinte de date este 70. În ramura cunoscută folosesc un cuvânt persistent suplimentar pentru (1), două pentru (2). La nivel de operații pe cuvinte, încă două poziții de 12 biți permit un operand scalat și un temporar, în limita celor 49 de biți. Un produs acumulat sau o scalare inversabilă este aici o operație abstractă. Copiile NumPy din [check.py](check.py) vectorizează cazurile. Nu am alocat firele primitivei, selectorii coerenți ori fazele HMR. Acest calcul nu certifică Q=889.

## Cum se poate sări o frontieră de două ceasuri

Următoarea construcție este algebrică. Ea explică de ce un interval mai mare poate elimina chiar frontiera care cere un rang mare. Consider două tăieturi **atinse**, a=2m și b=a+2r. Pentru salturile dintre ele iau produsul cronologic la stânga al matricelor

    M(d,ℓ) = [[d, x^(ℓ+1)], [x^ℓ, 0]].

Prima linie a produsului este (A,xB). A este monic de grad r, iar deg B<r. Dacă parcurg salturile invers, același algoritm aplicat la (1,0) produce tocmai (A,B). Într-adevăr M diag(x,1)=diag(x,1) Mᵀ. Așadar din perechea de la b pot desface succesiv ultimul salt și acumula (A,B) în locurile eliberate. Nu transmit o bandă de câturi. Între cele două tăieturi am

    F_b = A F_a + x B G_a,
    x^(2r) R_b = R_a + B/(F_a F_b).

A doua relație rezultă prin compunere. Dacă o matrice parțială are liniile (A,xB),(C,L), atunci AL+xBC=x^t după t ceasuri. Pentru pasul următor B'=dB+x^ℓ L, de unde B'F_curent+B F_nou=x^(t+ℓ) F_a. Împărțirea la produsul celor trei numitori dă anularea dorită. Într-o fereastră dreaptă de u coeficienți corecția este numai banda de grade 2r până la 2r+u−1 din B/(F_a F_b).

### De ce reprezentarea brută pierde informație

Pentru orice g diferit de 0 și 1 iau

    S_g = (g⁻¹ + g⁻¹ x + (g⁻¹+1)x²)/(1+x³) mod x^70.

Sunt trei puncte distincte nenule. Corpul conține rădăcinile cubice ale unității, iar numărătorul nu se anulează în niciuna dintre ele. Primele șase câturi sunt

    g, 1/g, 1, 1/g, g²/(g+1), (g+1)/g.

Se verifică direct F₂=1+x, G₂=g, F₆=1+x³ și G₆=(g+x+x²)/(g+1). Pentru intervalul [2,6] am B=1+x, A=1+(g+1)x+x². Coada de la 6 este zero. Tripletul (F₂,F₆,B) este identic pentru toate cele 4.094 de valori, deși primul moment g⁻¹ este diferit.

### Repararea în același spațiu

Fie H=cmmdc(F_a,B) monic, h=deg H. H divide F_b. La F_a și B fixate, aplicația liniară pe părțile variabile pierde exact h dimensiuni peste corp, înainte de restricțiile de admisibilitate. Nucleul are variațiile ΔG_a=(F_a/H)U și ΔA=x(B/H)U, cu deg U<h. Rezultă din coprimalitatea lui F_a/H cu xB/H și limitele de grad.

Pun J=G_a div x^(m−h) și înlocuiesc F_b cu T=F_b+J. Rețin (F_a,B,T) pe m+r+(m+r)=b cuvinte, omisiunea fiind numai coeficienții monici. La retur

1. Recalculez H din F_a,B. Obțin J=T mod H și F_b=T+J.
2. Scriu C=F_a/H. Dacă deg C>0, calculez G_a mod C ca (F_b/H)·(x B/H)⁻¹ mod C. Inversa există deoarece F_a(0)≠0 și C este coprim cu B/H.
3. Partea înaltă a lui G_a este x^(m−h)J. O adun la reziduul de la pasul 2 modulo C și obțin partea joasă de grad sub m−h. Dacă C=1, G_a=J în întregime. În final A=(F_b+xBG_a)/F_a exact.

În exemplul de mai sus h=1 și restul lui T la 1+x este tocmai g. Testul a verificat exhaustiv cele 4.094 de valori, cu o singură stare brută și 4.094 de stări reparate. Pentru h=0, J=0. Acest argument certifică bijecția pe cuvinte. Nu am tarifat transformarea dependentă de H, inversarea modulară sau calculul benzii din fracție. Programul principal utilizează (1) și (2).

## Ce ar costa rescrierea la fiecare frontieră pară

Din 1.856 de intrări sintetice cu 35 de puncte distincte nenule și ponderi nenule, generate cu sămânța 904273, 1.819 au parcurs toate perechile obișnuite. Am ales la fiecare tăietură primele 1.728 de cazuri rămase până la capătul perechii curente. Amprentele intrărilor și ale perechilor se găsesc în fișierul de rezultate.

Pentru fiecare n=0,2,…,68, formăm matricea binară cu o linie pe exemplu și coloanele [1 | X | Y], unde X,Y sunt cele 840 de coordonate înainte și după pereche. Se încearcă separat trei reprezentări ale cozii, P, E=P/F și R=P/F². Prima este cea rulată de algoritm. În toate trei F,G sunt aceleași. La capete diferă cel mult ordinea firelor.

Dacă rangul este ρ, coloanele [1 | X] acoperă cel mult 841 de dimensiuni. Cei 49 de biți auxiliari pot aduce încă 49 de coloane arbitrare. O operație afină peste GF(2) nu extinde spațiul generat. O primitivă neliniară cu cel mult 12 biți de ieșire îl extinde cu cel mult 12. Astfel fiecare sens cere cel puțin ⌈(ρ−841−49)/12⌉ asemenea primitive pe acel interval. La retur schimb X și Y și aplic exact aceeași inegalitate. Pot însuma limitele atunci când fiecare pereche are la capete reprezentarea fixată, inclusiv după orice schimbare afină inversabilă de coordonate. Exemplarele pot fi diferite între tăieturi, întrucât programul este fix.

**Rangul a fost 1.681 în toate cele 105 matrice.** Din 840 de dimensiuni noi rămân 791 după creditarea auxiliarilor. Rezultă 66 de primitive pe pereche și sens, 4.620 în total și cel puțin 194.040 T cu tariful de 42 T. La nivel de biți rămân 55.370 de dimensiuni noi în ambele sensuri. Un cost sub 190.000 T cu aceleași frontiere ar necesita o medie sub 3,432 T pe dimensiune nouă.

Aceasta este o limită **condiționată**. O mască, un produs într-un subcorp ori o primitivă care furnizează mai multe ieșiri pentru același preț poate invalida tariful. Demonstrația nu acoperă trecerea între reprezentări diferite de la un interval la altul, omiterea unei frontiere sau o memorie clasică suplimentară dependentă de intrare. Nu rezultă o limită fizică de 190.000 T.

## Verificare și cost local

Programul a refăcut exact 102.400 de intrări ponderate, 14 istorice și 664 dirijate. Amprentele momentelor și ale suportului coincid cu referințele pentru toate cele trei loturi. Pe lotul ponderat s-au executat 3.175.987 de perechi, 1.489 de pași simpli separați și 1.489 de salturi de lungime 3. Lotul dirijat acoperă fiecare lungime impară până la 69. Contoarele ramurilor coincid la dus și la întors.

Separat, toate cele 678 de cazuri istorice și dirijate plus 1.600 de intrări ponderate, la pas de 64, au fost comparate cu ambele extracții din [transfer.py](../chair/transfer.py) și [parity.py](../chair/parity.py), precum și cu ieșirea normalizată din [stieltjes.py](../chair/stieltjes.py). Aceste etaloane se execută după întoarcere și nu intră în calculul candidatului.

Pentru L cuvinte și q coeficienți variabili ai polinomului, o trecere cu pas 2 are Σᵢ<q max(0,L−2i) termeni. Suma se reduce cu 15.522 de termeni pe sens când fuzionez perechi consecutive pe traseul complet simplu. Contorul exclude FD sau vFD, scalările din afara triunghiurilor, inversările și selecția. Nu este o economie netă în T.

[Programul](check.py) se rulează din dosarul atribuit cu `python -I -B ..\guard.py check.py`, după prefixul de mediu din mandat. [Rezultatele](receipt.json) separă dimensiunile măsurate de proiecția la 42 T. [Predarea](handoff.json) păstrează build=false și net_saving=null. Inversarea ponderată de la ieșire, scanarea, rutarea coerentă și verificarea fazei rămân deschise.

