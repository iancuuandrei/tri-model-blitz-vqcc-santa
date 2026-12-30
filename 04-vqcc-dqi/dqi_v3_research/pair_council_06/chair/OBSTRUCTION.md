<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cât din locator trebuie păstrat când scriem F

**VERIFIED, demonstrație finită.** Considerăm schema în care păstrăm N intact, scriem polinomul proiectat F și reținem separat câte o funcție fixă fᵢ(Dᵢ) din fiecare coeficient al lui D. Fiecare funcție poate fi diferită. Nu permitem informație suplimentară despre D care să depindă de mai mulți coeficienți.

| Coeficienți în ordine crescătoare | Clasă de funcții | Necesar individual |
|---|---|---:|
| D₃₃, D₃₁, D₂₇, D₁₉, D₃ | arbitrare, inclusiv neliniare | 12 biți |
| D₃₂, D₂₉, D₂₃, D₂₈ | afine peste GF(2) | 12 biți |

În special, ideea de a elibera 210 fire prin păstrarea oricăror șase biți separați din fiecare cuvânt pierde informație. Chiar și un tabel arbitrar de 11 biți eșuează la fiecare dintre primele cinci poziții. Rezultatul permite în continuare o transformare care combină mai multe cuvinte, o alocare neuniformă sau o suprascriere comună cu N. Polinoamele Pⱼ din [sinteză](../synthesis/SYNTHESIS.md) combină informație din mai mulți coeficienți.

## Două intrări legitime care diferă într-un singur cuvânt

Lucrăm în K=GF(4096) și B=GF(64), în turnul fix din [tower.py](tower.py). Proiecția superioară este π(x)=(x⁶⁴+x)/δ, cu nucleu B. F este produsul factorilor Z+π(x), inclusiv umplerea. Pentru r=2ᵏ, alegem un subspațiu binar V de dimensiune k și polinomul aditiv monic

    A(X)=∏_{v∈V}(X+v).

Pentru d∈B și x∈K punem p=A(x), h=A(d). Presupunem h≠0, p∉{0,h}. Cele două mulțimi de poziții sunt x+V și x+d+V. Au proiecții identice, sunt disjuncte și evită zero. Definim

    D  = X^(35−r) (A(X)+p)
    D* = X^(35−r) (A(X)+p+h)
    N  = N* = X^(35−r).

Sunt intrări admise. Toate rădăcinile nenule sunt simple, iar pentru fiecare dintre ele alegem g=1/A′(x), nenul, deoarece derivata unui polinom aditiv separabil este o constantă nenulă. Fracția astfel obținută este exact N/D. Greutatea fizică e=g/x rămâne nenulă. F coincide, N coincide și singurul coeficient modificat este D₃₅₋ᵣ. Argumentul funcționează și dacă stocăm separat greutatea suportului ori multiplicitățile proiectate.

## Certificatul pentru toate perechile nenule

Construim V dintr-un subspațiu W de dimensiune k−1. Fie T polinomul aditiv al lui W, I imaginea lui T, z∈I nenul. Atunci A=T(T+z), adică produsul celor două valori polinomiale, are exact 2ᵏ rădăcini. Alegem d∈B cu b=T(d)≠0 și rezolvăm z=b+h/b. Este suficient ca z să fie nenul și să aparțină lui I. Pentru fiecare y∈I putem realiza p=y(y+z).

[cosets.cpp](cosets.cpp) și [cover.py](cover.py) verifică exact această condiție. Înmulțirea tuturor pozițiilor cu a∈B* schimbă perechea (h,p) în (aʳh,aʳp). Fiindcă r este putere de doi, aʳ parcurge B* în întregime. Se verifică explicit că B* este subgrupul generat de 2⁶⁵. Prin urmare 2⁰,…,2⁶⁴ reprezintă toate clasele posibile ale lui h. Pentru fiecare dintre aceste 65 de diferențe au fost acoperite toate cele 4.094 de valori p permise. Rezultă 4.095 × 4.094 perechi ordonate pe fiecare poziție.

Lista subspațiilor candidate este generată determinist. Acoperirea se verifică prin marcarea fiecărei perechi obținute, fără inferență statistică. Numărul de subspații încercate a fost 1, 2, 6, 35 și 131. Imposibilitatea de a colapsa oricare două simboluri nenule implică 12 biți pe cuvânt.

**Control independent la r=2.** Pentru rădăcinile x,y și x+d,y+d, notăm s=x+y=d+h/d. Un produs p este realizabil dacă Tr(p/s²)=0. Pentru fiecare h≠0, [obstruction.py](obstruction.py) găsește și verifică o sumă nulă formată dintr-un număr impar de valori 1/s². Toate urmele nu pot fi simultan 1. Aceasta acoperă orice p în cazul de grad doi.

## Patru poziții suplimentare, numai pentru coduri afine

Pentru r=m·2ᵏ și m impar care divide 63, luăm grupul U al celor m rădăcini ale unității din B. Alegem T cu nucleu de dimensiune k, un element a nenul cu aU⊂T(K) și b≠0 cu bU⊂T(B), a+b≠0. Polinoamele T(X)ᵐ+aᵐ și T(X)ᵐ+(a+b)ᵐ au rădăcini simple nenule, două câte două legate prin translații din B pe fiecare preimagine. Alegem din nou N=X^(35−r), iar g este inversul derivatei polinomului fără umplere în rădăcina respectivă.

[oddtest.py](oddtest.py) acoperă toate diferențele nenule aᵐ+(a+b)ᵐ după scalare, pentru r=3,6,12,7. O aplicație afină care ar pierde o direcție în nucleul părții sale liniare ar confunda cele două intrări corespunzătoare. În acest caz am verificat diferențele, fără să cerem toate perechile de valori.

[Rezultatele testelor finite](../receipts/obstruction.json) nu includ un cost în porți. Sunt contraexemple pentru o anumită clasă de reprezentări.
