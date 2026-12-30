<!-- SPDX-License-Identifier: Apache-2.0 -->
# Martori de grad pentru selecția canonică

**VERIFIED, domeniu.** Consider funcția Fᵣ cu r impar, 3≤r≤35, pe toți locatorii admiși, fără informații neliniare suplimentare. Pozițiile se ordonează după întregul pe 12 biți. Un polinom de grad d pe biți este acceptat dacă reprezintă funcția pe această promisiune, fără alte cerințe în exterior.

Pentru F₃₅ există exact 408 coordonate binare independente modulo formele afine ale intrării. Dintre ele, cel puțin 398 rămân independente modulo toate polinoamele de grad cel mult 10. Mai precis, orice mască în afara unui subspațiu de dimensiune 22 necesită grad de cel puțin 11. Această limită presupune că se emit și coeficienții cofactorului. Dacă se cer numai s și p, demonstrația de mai jos impune 24 de dimensiuni neliniare, dintre care cel puțin 14 de grad peste 10.

## Un punct mobil și r−1 puncte fixe

Fixez punctele a<b și încă r−3 puncte peste b, cu produsul factorilor lor egal cu Q(X). Las o rădăcină z să descrie un subspațiu afin de dimensiune 11 care nu întâlnește punctele fixe. Polinomul (X+z)(X+a)(X+b)Q(X) este afin în z. Rezultatul este

    w = min(z,b)
    s = a+w
    p = aw
    C = (X+z+b+w)Q.

Aceste formule se păstrează și când z<a. Pe un cub afin de dimensiune d suma XOR a oricărui polinom de grad <d este nulă. Într-adevăr, fiecare monom în coordonatele cubului omite măcar o variabilă, iar cele două valori ale ei contribuie egal. Pun Δ=⊕ min(z,b) pe cub. Pentru d≥2 obțin martorul de ieșire

    (Δ, aΔ, ΔQ₀, …, ΔQᵣ₋₃).

Există o relație universală s+Cᵣ₋₃=Dᵣ₋₁. Eliminăm așadar ultimul cuvânt al martorului la calculele de rang. Într-un cub de dimensiune 11 mai apare o limită intrinsecă. Bitul j al lui min(z,b), în numerotare de la zero, depinde doar de biții j…11 ai lui z. Pentru j≥2 aceștia sunt cel mult 10 variabile, deci contribuția de grad 11 este nulă. Numai doi biți ai lui Δ pot fi nenuli. Rangul maxim al acestei familii este 12(r−1)−10.

[Programul](degree11.py) construiește familii de martori în corpul cu modul 0x1053. A găsit 398 de cuburi care cresc rangul pentru cel puțin unul dintre niveluri. La toate cele 17 niveluri a atins exact limita calculată mai sus. Pentru control, pe trei cuburi și patru niveluri a însumat direct toate cele 2.048 de intrări și ieșiri, adică 24.576 de evaluări. [Registrul](../receipts/degree11.json) include datele necesare reproducerii și amprentele rândurilor independente. Este o dovadă prin martori de rang. Universalitatea vine din faptul că acești martori fac parte din promisiune.

## Restul celor zece direcții

Pentru j=1,…,9 aleg z≡2ʲ modulo 2ʲ⁺¹, a=1 și b=2ʲ⁺¹. Avem un cub de dimensiune 11−j și o singură valoare z mai mică decât b. Rezultă Δ=3·2ʲ în notație numerică. Fiecare dintre cele nouă cuburi adaugă un bit mai înalt. În particular, aceste rânduri sunt martori de neafinitate.

Ultimul bit cere o altă familie. La gradul trei folosesc patru triple de rădăcini

    (0,2939,3214), (0,1,1971), (0,2036,2037), (0,1970,2036).

Suma coeficienților de intrare este zero în corp. XOR-ul bitului 11 al lui s este unu. Înmulțirea celor patru cubice cu același produs de r−3 factori cu rădăcini începând de la 4064 păstrează relația de intrare și selecția. Aceasta completează rangul la 12(r−1) modulo funcțiile afine. Singurele măști afine universale sunt cele obținute prin combinații liniare ale cuvântului s+Cᵣ₋₃. Nu susținem că toate cele zece dimensiuni suplimentare au grad 11.

## Implicații pentru porți

Fixând rezultatele independente HMR într-un circuit exact al benchmarkului, la fiecare nivel de produse binare gradul cel mult se dublează. Trei niveluri dau cel mult grad 8. Avem nevoie de cel puțin patru niveluri de produse. Un CSWAP introduce un singur produs, controlul înmulțit cu diferența țintelor. Fiecare produs poate adăuga cel mult o dimensiune modulo forme afine.

În absența altor registre neliniare, plata exclusiv prin Z și CZ condiționate de rezultat poate exprima numai funcții pătratice ale coeficienților locatorului. Limita interzice o astfel de plată universală pentru indicatorii acoperiți. Nu limitează toate schemele de plată cu decizii păstrate, alte ordini sau stări parțial transformate. Nu adunăm aceste limite de rang la prețul unei implementări care a realizat deja funcția.

## Extinderea pe subcorp și certificatul Astra Max

Pentru a acoperi și paritățile superioare ale lui s, [testul cu două rădăcini mobile](planes64.py) ia D=X(X+x)(X+y)Q, cu Q fix compus din r−3 rădăcini mari, x,y distincte și nenule sub 4064. Perechea este (0,min(x,y)), iar s=min(x,y). Pentru un scalar fix λ nenul, x și y provin din λ·GF(64). Atunci x+y și xy trăiesc în λ·GF(64) și λ²·GF(64). Cei 12 biți ai celor două coordonate determină afin D. Eliminăm peste corpul binar toate monoamele de grad limitat din acești 12 biți și testăm dacă proiecțiile rămase ale lui s sunt independente. Fiecare scară are propria matrice de eliminare.

[Registrul](../receipts/planes64.json) dă ranguri de martori 8, 10 și 12 pentru s modulo gradele 5, 4 și 3. Nu interpretăm primele două valori ca ranguri maxime pe promisiune. Împreună cu martorii de grad 11, cea de-a treia acoperă deja toate componentele neliniare modulo grad trei.

Mai puternic, demonstrația [Astra Max](../astra_domain/REPORT.md) arată că orice funcție neconstantă exclusiv a perechii ordonate are grad cel puțin cinci pe promisiune. Putem combina direct cele două rezultate. Dacă o mască a întregii ieșiri (s,p,C) ar avea grad cel mult patru, ar trebui să anuleze fiecare martor de grad 11. Nucleul acelor rânduri are dimensiune exact 22. Conține cei 12 biți ai lui s+Cᵣ₋₃ și biții 2…11 ai lui s. Aceste 22 de forme sunt independente, deci generează tot nucleul. Eliminând cuvântul afin, ar rămâne o funcție doar de s. Orice combinație nenulă din biții rămași ia ambele valori, de exemplu la a=0, b variabil și celelalte rădăcini suficient de mari. Se aplică certificatul Astra.

Așadar toate cele 12(r−1) direcții independente modulo forme afine sunt independente și modulo gradul patru. În particular, cele 24 de coordonate s,p nu pot fi șterse prin HMR cu faze Clifford dependente numai de locatorul refăcut. Argumentul nu se aplică automat unei codificări dependente de cofactor sau unei secvențe cu produse intercalate. Verificarea suplimentară de interpolare se află în [raise_degree.py](raise_degree.py).

**VERIFIED, limită a certificatului.** Am reprodus integral rangul 12.951/12.951 la gradul patru. Încercările cu același criteriu de pivoți la gradul cinci, pe 128 și 256 de valori, nu au certificat rang complet. Acest calcul este neconcludent pentru existența unei funcții de grad cinci. [Registrul](../receipts/raise_degree.json) păstrează ambele rezultate.
