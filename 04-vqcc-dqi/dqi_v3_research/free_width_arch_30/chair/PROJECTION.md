<!-- SPDX-License-Identifier: Apache-2.0 -->
# Un test de zero pe șase coordonate

**VERIFIED, identitate pentru corpul public.** Folosesc reprezentarea binară a lui GF(4096) cu polinom 0x1053. Dacă y este una dintre cele 4.096 de valori, ridic y la cub și calculez paritatea biților selectați de fiecare dintre măștile zecimale

    92, 173, 284, 537, 1076, 2053.

Toate cele șase parități sunt zero exact când y=0. [Calculul reproductibil](projection30.py) a verificat exhaustiv echivalența și independența părților pătratice. Cele șase dimensiuni ale nucleului proiecției au ca bază vectorii 2, 56, 968, 1176, 2396 și 23. Niciunul dintre cei 63 de vectori nenuli generați nu aparține celor 1.365 de cuburi nenule. Nucleul nu se aplică direct lui y.

## Cum am găsit nucleul

Pentru o putere e las admisibile valorile v pentru care g·v nu este în imaginea puterii pe grupul multiplicativ, unde g este un reprezentant fix. Plec de la subspațiul generat de 1. După adăugarea unui vector v, actualizez mulțimea candidaților prin intersecția ei cu translația prin v. Aceasta testează întregul coset. Impun pivotul binar superior strict crescător și zerouri la pozițiile pivoților vechi. Caut astfel o singură dată fiecare subspațiu în forma redusă aleasă.

Pentru e=3 orice ancoră necubică poate fi adusă în clasa lui 2 prin pătrare, apoi la 2 prin scalare cu un cub. Am găsit nouă subspații normalizate de dimensiune șase care conțin 2. Aceeași căutare se oprește la primul martor pentru e=5,9,65. Puterile 3 și 33 au aceeași imagine deoarece au același cel mai mare divizor comun cu 4095. Puterea 17 este o permutare.

Fiecare coordonată binară a lui y^(1+2^k) are grad cel mult doi deoarece Frobenius este liniar. Dacă o proiecție pe r coordonate detectează zeroul, produsul completărilor lor este indicatorul lui y=0. Pe 12 variabile binare, termenul de grad 12 din acest indicator are coeficient unu. Prin urmare 2r≥12. Pentru o putere care permută corpul, proiecția liniară trebuie să aibă nucleu nul. Rezultă exact 6, 6, 6, 12, 6 și 6 coordonate pentru e=3,5,9,17,33,65.

## Cât se poate refolosi între puncte

**VERIFIED, limită condiționată.** Consider un locator generic D cu 36 de coeficienți liberi, o proiecție binară fixă de rang pătratic r, oricare 4.025 de puncte distincte nenule și o scară standard separată de r−1 porți taxate pentru faza fiecărui test. Presupun că toate coordonatele proiectate sunt produse explicit înainte de utilizare. Păstrez datele de intrare și cel mult W fire cu valori eventual neliniare la tăieturi. La început cuvintele sunt independente sau afine în intrare. Număr separat porțile de proiecție și cele ale scării, fără reduceri dependente de măști. Măsurarea de ștergere cu corecții diagonale nu furnizează o nouă valoare coerentă.

Într-un grup de m puncte, pentru e=1+2^k și k<6, o relație binară afină între ieșiri ar impune

    Σₓ Tr(cₓ D(x)^e) = formă afină.

Aici cₓ sunt combinații de funcționale de proiecție scrise în baza duală a urmei. Polarizez față de doi coeficienți distincți a,b ai lui D. Obțin două contribuții, cu exponenți a+2^k b și b+2^k a. După mutarea Frobenius de pe primul operand prin dualitate, exponenții liniarizați ai celuilalt operand sunt k și 12−k. Sunt distincți, deci ambii coeficienți sunt nuli. Rezultă pentru fiecare asemenea j

    Σₓ cₓ x^j = 0.

Pentru cub, apar toți j de la 1 la 104. Dacă m≤104, primele m ecuații sunt o matrice Vandermonde înmulțită cu o diagonală nenulă. Prin urmare toți cₓ sunt zero. Grupul are exact 6m contribuții independente modulo forme afine. Pentru orice exponent testat, inclusiv 65, putem folosi și argumentul mai simplu cu 36 de puncte. Prin interpolare, cele 36 de valori D(x) sunt variabile independente. La fiecare punct verific direct rangul pătratic al proiecției.

La fiecare grup ulterior cel mult W direcții neliniare sunt deja disponibile. O poartă CCX sau CSWAP poate adăuga cel mult o direcție în spațiul binar al funcțiilor de intrare modulo afine. Numărul minim de porți în model, incluzând scara separată, este așadar

    (2r−1)·4025 − W·(ceil(4025/m)−1).

Pentru cub și W=24 obținem 44.275−38×24=43.363 T. La W=28 limita este 43.211 T. Pentru 65 și W=24 obținem 41.611 T. Aceste limite admit chiar pregătirea gratuită a tuturor datelor liniare. Ipotezele ar trebui reevaluate dacă produsul următoarei proiecții este și o treaptă din scara curentă, dacă se suprascrie o parte din D sau dacă se lucrează doar pe familia de locatori admisibili.

## Verificarea separată a rangului pe toate punctele

[Datele](../receipts/projection30.json) includ și limite mai slabe fără tăieturi. Extind scalarii și folosesc baza dată de conjugatele Frobenius ale fiecărui coeficient. Pentru k<6 monomiile cu doi coeficienți distincți rămân independente pentru fiecare rotație h. În transformata multiplicativă pe cele 4.095 de puncte, fiecare exponent j din mulțimea de mai sus contribuie la frecvența j·2^h mod 4095, cu coloana conjugată de ordin h a funcționalelor. Un șir de l ordine consecutive la aceeași frecvență dă cel puțin min(l,6) direcții prin independența coloanelor Moore. Pentru k=6 cele șase funcționale recuperează norma întreagă. Păstrez o singură copie a fiecărei perechi de ordine conjugate, cu h între 0 și 5. Folosesc șase coordonate pe punct în această limită și elimin cel mult 70×6 dimensiuni la ștergerea a 70 de puncte.

Am verificat independent cubul pe un exemplu de ordine a punctelor. Pentru exponenții diagonali a=b, polarizarea lui Tr(c·y³) este nulă numai dacă c=0. Prin argumentul anterior, pe coeficienți liberi această familie are deci același rang modulo funcții afine ca proiecțiile unui polinom arbitrar de grad cel mult 105. Pentru primele puteri ale lui 2, începând cu 1, eliminarea binară pe cele 1.272 de coloane dă rang 636 pe 106 puncte, 1.152 pe 192 și 1.254 pe 256, 4.025 și 4.095 de puncte. Acesta este un exemplu de ordine. Limita pe grupuri de 104 puncte de mai sus rămâne independentă de ordine.

Acest studiu privește producerea explicită a tuturor coordonatelor unui test pătratic. Nu relansează căutarea peste permutările închiderilor cu o singură urmă. Nicio cifră din această secțiune nu este un cost fizic măsurat sau o reducere de scor.
