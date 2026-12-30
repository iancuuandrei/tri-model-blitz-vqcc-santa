<!-- SPDX-License-Identifier: Apache-2.0 -->
# Câtă informație trebuie păstrată la o separare completă

## VERIFIED · De la separarea la opt la orice arbore binar

Folosesc [notația fazei](DERIVATION.md). În calculele următoare am fixat masca din [domain35.py](domain35.py). Un singur martor este suficient pentru o metodă care trebuie să funcționeze cu orice mască. Rezultatele despre acest martor nu sunt medii de concurs. Sunt admise toate corecțiile publice cu cele 70 de momente.

În dezvoltarea
\[
  \frac{n}{d}\equiv d_0^{-1}\cdot n\prod_{i=0}^{11}d^{2^i}\pmod {z^{4096}}
\]
factorul scalar \(d_0^{-1}\) este lăsat în afara arborelui. O frunză este n, cu indicii 0…34. Celelalte douăsprezece sunt puterile lui d cu indicii \(2^i e_i\), unde \(0\le e_i\le35\). La separarea frunzelor, pentru fiecare adresă a posibilă pe o parte și b pe cealaltă, cuplarea este \(R_{a+b}\), cu zero dincolo de capăt. Acesta este un model algebric al unei contracții complete a fiecărei ramuri. Nu este necesar ca un circuit oarecare să construiască această reprezentare.

Păstrez șapte frunze, anume n și puterile 1,2,4,8,16,32 ale lui d. Celorlalte le fixez indicele formal zero în minorul tensorului. În orice arbore binar există o muchie care împarte aceste șapte frunze în trei și patru. Într-adevăr, după suprimarea vârfurilor de grad doi, merg spre componenta cu mai mult de jumătate dintre frunze atât timp cât există una. La oprire sunt trei componente cu cel mult trei frunze fiecare. Una are exact trei. [tree35.py](tree35.py) verifică și toate cele 945 de forme etichetate prin inserția succesivă a frunzelor, găsind 315 cu o asemenea muchie și 630 cu două.

### Minor comun tuturor corecțiilor

Sunt 35 de împărțiri neordonate. Pe partea cu n, adresele sunt consecutive începând de la zero, deoarece lățimea inițială este 35 și fiecare pas nou este cel mult 32. Pe cealaltă parte alegem 140 de adrese distincte. O mutare publică de mască de forma \(\Delta R=p/U\bmod(X^{4095}+1)\), \(\deg p\le69\), este invizibilă prin unul dintre următoarele două filtre.

* Dacă pe partea lui n sunt cel puțin 210 adrese, convoluez pe acea parte cu U și selectez indicii 70…209. Gradul relevant total rămâne sub 4095. Nicio poziție de la 0 sau 4095 nu intervine. Termenul p dispare.
* Singurul caz rămas are n, d și \(d^2\) pe aceeași parte. Aici rămân 140 de adrese. Pe partea cealaltă avem multiplii lui 4 până la 2100. Notăm cu J produsul lui X și al celor 17 factori pătratici distincți din U. \(J^2/U\) este chiar prima pătratică. Filtrul \(J^4\) are pasul 4, iar \(p J^4/U\) are grad cel mult 141. Putem începe de la deplasarea 144. Păstrăm 140 de coloane.

Toți cei 35 de minori filtrați au rang 140, cu amprente în [recipisă](../receipts/tree.json). Operațiile de filtrare nu cresc rangul. La separarea formală, un rând întreg care transmite toate valorile necesare prin combinații liniare cere astfel cel puțin 140 de cuvinte. Pentru comparație, [cazul ordonat](../receipts/frontier.json) la pasul 8 are rang 280 pentru orice corecție. Matricea de rang 280 are 504 coloane după deschiderea liniară. Filtrul \(J^8\) furnizează certificatul independent, de 280 pe 441.

## VERIFIED · Aceleași puteri ale lui d și acces afin pe biți

Chiar dacă toate puterile sunt ale aceluiași d, putem întreba dacă, la o tăietură a acelui arbore, toate funcțiile de coeficienți ale unei părți sunt disponibile la un moment dat prin citire afină binară. În această întrebare nu identificăm două familii de funcții doar pentru că ele dau aceeași fază după înmulțirea cu cealaltă parte. Folosim domeniul complet \(d_0\ne0\), celelalte coordonate ale lui d și n arbitrare.

O atribuire de indici pe o parte S produce monomul \(\prod_{i\in S}d_{e_i}^{2^i}\), eventual înmulțit și cu \(n_j\). Biții exponenților identifică atribuirea. O dependență afină binară între coordonatele ieșirilor este o sumă de urme cu ponderi în F. În polinomul urmei, ridicarea la puterea \(2^r\) rotește biții exponenților modulo 12. Nu se pierde unicitatea polinomului funcțional. Pe coordonata nenulă \(d_0\) exponenții folosiți sunt sub 4095. Pe toate celelalte coordonate sunt sub 4096. Monomurile au greutate binară cel puțin trei, deci nu pot proveni din termenii afini.

- Când n este pe această parte, exponentul lui \(n_j\) identifică rotația. Sunt 2.240 asemenea alegeri de parte pentru cele 13 frunze.
- Când n lipsește și masca indicilor puterilor nu are perioadă proprie, indicatorul biților exponenților identifică rotația. Sunt 2.200 asemenea alegeri.
- Pentru cele 40 de măști periodice, o rotație ar putea confunda două atribuiri. [orbit35.py](orbit35.py) alege pentru fiecare adresă folosită o atribuire al cărei indice după orice rotație stabilizatoare nenulă depășește 4095. Acei termeni nu contribuie. Cazul filtrului \(J^4\) folosește adrese protejate începând de la 64, inclusiv cele necesare la filtrare. Cei 40 de minori au rang 140. [Recipisa](../receipts/orbits.json) conține amprentele atribuirilor și ale minorilor.

Pentru a vedea efectul, alegem 140 de coloane independente ale matricei de cuplare pe adresele protejate. Filtrele de pe partea monomurilor sunt combinații de ecuații, iar cele de pe partea cealaltă sunt combinații de coloane. Într-o combinație afină binară nulă citim coeficienții monomurilor selectate, înaintea oricărei rotații. Doar termenul de rotație zero poate contribui. Sistemul de rang 140 anulează toate cele 140 de ponderi ale urmelor. Rezultă independența celor 1.680 de coordonate binare modulo funcții afine ale intrării. Un registru de Q biți oferă cel mult Q direcții afine neconstante pe o ramură clasică fixă.

**PROJECTED**. Chiar cu un cost nul al întregului bloc, la costul rămas din #76 ar încăpea maximum 1.144 Q pentru 300 B. Limita de 1.680 privește citirea completă a funcțiilor unei ramuri. Nu exclude citirea succesivă, o reprezentare neliniară cu consumator neliniar, o altă identitate a fazei sau restrângerea la perechile efectiv accesibile.

## VERIFIED · Ponderea producătorului de proiecții

La \(h\ge128\), \(b=\lfloor4026/h\rfloor+1\le32\), cele \(35b\) funcții care înmulțesc coeficienții lui n în Z sunt
\[
 C_{s,i}(d)=\sum_j R_{hs+i+j}[z^j]d^{h-1}.
\]
Adresele \(a=hs+i\) sunt distincte. Pentru masca fixată, coeficientul 4094 al lui \(U\lambda\bmod(X^{4095}+1)\) este nenul și neschimbat de corecții. Deci orice reprezentant corectat are ultimul termen la un indice \(m\ge4026\). Cea mai mare adresă folosită este 4002 la h=128. Pentru fiecare a aleg în \(d^{h-1}\) un monom de adresă \(m-a\). Toate adresele necesare se obțin prin alegerea unui indice 0…35 la fiecare putere a lui 2. Coeficientul lui în rândul de adresă \(a'\) este \(R_{m-a+a'}\), zero pentru \(a'>a\), cu diagonală nenulă. Indicatorul celor t biți consecutivi ai lui \(h-1\) nu are perioadă proprie pentru t=7…10. Prin același argument al urmei rezultă \(12\cdot35b\) forme binare independente modulo forme afine.

**PROJECTED, model restrâns.** Dacă fiecare sens aplică un strat de produse scalare între funcții pregătite numai din d și forme liniare publice din n, cu distribuire publică, rezultă cel puțin \(35b\) produse pe sens. Fiecare produs primește tariful de 42 T în acest model. Separat, pregătirea funcțiilor de control consumă minimum \(12\cdot35b\) porți neliniare, deoarece o poartă adaugă cel mult o direcție în spațiul afin. La b=32, chiar dacă aceste funcții se plătesc o singură dată, suma cu terminalul verificat este \(94.080+13.440+18.860=126.380\) T. Această sumă depășește plafonul de 300 B cu 107,261 T. Dacă este necesară explicit aceeași familie de controale în ambele sensuri, cel mult 889 de direcții pot fi disponibile la începutul celui de-al doilea, chiar acordând toate firele pentru aceasta. În acel model suma minimă devine 138.931 T. [Date și ipoteze](../receipts/span.json). Nu aplicăm acest calcul unei succesiuni de straturi intercalate, unui retur diferit sau unei reprezentări care păstrează doar faza.
