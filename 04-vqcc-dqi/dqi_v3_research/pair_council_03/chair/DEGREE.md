<!-- SPDX-License-Identifier: Apache-2.0 -->
# Limita de grad pentru cei 792 de biți reziduali

**VERIFIED, domeniu.** Fixăm ordinea numerică a pozițiilor și convenția cu umplere în stânga. Pentru k=35 admitem orice calcul din S₀…S₆₈. Fiecare coeficient al unei funcții binare pătratice în cei 12 biți ai lui S₆₉ poate depinde arbitrar de aceste 69 de cuvinte. Nicio combinație liniară binară fixă nenulă din cei 792 de biți ai lui R nu este astfel de funcție pe toate intrările promise. La k=34 același lucru este valabil cu S₀…S₆₆ ca prefix și ultimele trei cuvinte ca variabile. Nu cer un anumit algoritm de calcul al locatorului.

## Certificate independente

Am pornit de la cele două familii ale [lui Astra](../astra_joint/REPORT.md), care fixează prefixul și dau un sufix afin în t. [Codul nou](degree.py) reconstruiește corpul, clasele de rădăcini, toate momentele și matricele de rang fără a importa rezultatele sau codul agentului. Am reprodus rangul 110 din 110 pentru ecuația proiectivă de grad unu la k=34 și 201 din 201 pentru cea de grad doi la k=35.

Pentru extensia la toate cuvintele R notez M matricea evaluărilor lui 1, ale celor 12 biți ai lui t și ale celor 66 de produse între biți distincți. Obțin prin eliminare binară o bază C pentru nucleul stâng al lui M. Confirm CM=0 și rang C=numărul de clase minus rang M. Dacă Y este tabloul de 66 de cuvinte al reziduului pe fiecare clasă, calculez CY în corpul cu 4096 de elemente. Am introdus câte o transformare suplimentară a punctelor x, păstrând g și refăcând ordonarea numerică înainte de eliminarea primelor sloturi. Condiția asupra prefixului și anularea sufixului prin C sunt verificate pentru fiecare familie.

| Greutate | Transformare aplicată punctelor de bază | Clase | Rang cumulat al rândurilor CY în corp |
|---|---|---:|---:|
| 34 | x | 120 | 65 |
| 34 | 2x | 120 | 66 |
| 35 | x | 117 | 50 |
| 35 | x+1 | 116 | 66 |

La k=34, punctele de bază rezolvă (X²+X+2876)¹⁷ + t(X³²+X²)=0 și g=1/[(X³²+X²)(X²+X+2876)¹⁶]. La k=35 folosesc X³⁵+t=0 cu g=x⁻³⁴. La translația cu 1 elimin clasa care ar conține originea. Rangurile pentru k=34 și 35 se obțin separat. Nu am concatenat clase cu prefix diferit înainte de anularea prin C.

**De ce rangul 66 dă 792 de biți.** Pentru fiecare familie putem înmulți toate amplitudinile g cu orice scalar λ nenul din corp, păstrând pozițiile. În fiecare familie astfel scalată, prefixul rămâne constant pe t și sufixul rămâne afin în t. Dacă o formă liniară binară L ar fi pătratică în sufix cu orice dependență de prefix, atunci L(λv)=0 pentru fiecare rând v din CY și fiecare λ. Liniaritatea binară ar da anulare pe întregul spațiu generat peste corp. Acesta are rang 66, deci L ar fi nulă. Sunt suficiente cele 12 scalări ale unei baze binare. Aceasta este o deducție din rang, nu o numărătoare de probe ponderate. [Amprentele matricelor](../receipts/degree.json) permit refacerea experimentului.

**Implicație.** În modelul de circuite booleene cu HMR corectat, un produs binar adaugă cel mult o dimensiune nouă modulo funcțiile de grad cel mult doi în sufix cu coeficienți arbitrari din prefix. Un CSWAP are un singur produs. Rezultatul impune cel puțin 792 de produse independente modulo acest spațiu pentru P₃₅ cu ieșirile specificate. Aceasta exclude obținerea tuturor ieșirilor printr-o singură rundă paralelă de produse după prelucrarea prefixului. Limita nu exclude circuite cu mai multe runde de produse, ordini dependente de date sau alte reprezentări.

## Un prag pentru ambele sensuri, la toate cele 16 blocuri

La orice r=35,33,…,5 aleg toate perechile anterioare nule. Rămâne întreaga promisiune de cel mult r puncte. Dacă o formă liniară binară din R ar fi afină în S, intrarea vidă elimină constanta. Un singur punct nu este extras. Deoarece toate momentele cu un punct generează prin Vandermonde întregul spațiu de intrare, formula afină este în mod necesar aceeași formă din primele 2r−4 momente ale lui S.

Aleg acum r−1 puncte. Se extrage doar minimul x, cu orice g≠0. Prin variația lui x și a celor r−2 puncte superioare arbitrare rezultă că forma trebuie să se anuleze pe g(1,x,…,x^(2r−5)) pentru fiecare asemenea x. Avem mult mai mult de 2r−4 valori x distincte. Din nou Vandermonde implică forma nulă.

Astfel, modulo funcțiile afine din intrare, ieșirile lui Pᵣ adaugă 12(2r−4) dimensiuni. Cele patru momente păstrate sunt independente afine. Ambele capete ale grafului funcției au rang afin complet, deci dimensiunea suplimentară este aceeași la inversare. Pentru implementări separate care respectă interfețele, suma este de cel puțin 6.912 produse pe sens sau 13.824 dus și retur. Este o limită inferioară, nu un algoritm. Nu o adun la prețul terminațiilor decât pentru această descompunere fixă și nu adun separat limitele din [analiza de proiecție](INFORMATION.md).
