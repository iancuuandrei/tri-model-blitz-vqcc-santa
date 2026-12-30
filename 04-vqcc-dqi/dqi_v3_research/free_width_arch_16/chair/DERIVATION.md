<!-- SPDX-License-Identifier: Apache-2.0 -->
# Coloana în ordine directă și amplitudinea reciprocă

## Produsul și ordinea blocurilor

Folosesc aceleași momente și același Q=X²+X+2048 ireductibil ca în [R13](../../free_width_arch_13/chair/TAPE.md). Fie D un locator de grad m, cu rădăcini simple nenule, iar A numărătorul ponderat la aceeași scară. La fiecare rădăcină r,

    A(r) = Q(r)³⁵ r e(r) D′(r).

Un bloc are lungime 2j+1, 0≤j≤17, și un polinom d nenul modulo Q. Notez

    M(d,j) = [[d, Q^(j+1)], [Q^j, 0]],    J = diag(Q,1).

Fie produsul în ordinea citirii T=M₁…Mₖ=[[D,QG],[A,QB]]. Atunci det T=Qᵐ. Egalitatea MJ=JMᵀ arată că primul rând din T se citește drept prima coloană din produsul în ordine inversă, după anularea lui Q. Astfel, dacă aplicăm blocurile pe vectorul (1,0) în ordinea sosirii, obținem exact (D,G). Din determinant rezultă

    D B + A G = Q^(m−1),     m>0.

Nu este necesară nicio normalizare monică. Relația include scara produsă de blocuri. Pentru m=0 nu avem rădăcini, iar convenția de pornire rămâne (1,0).

## Cele 35 de poziții, inclusiv zerourile

După ultima cifră activă aplicăm același ceas simplu pentru fiecare zero din sufix. Când d=0 transformarea este (F,G)↦(QG,F). Pentru h=35−m, rezultatul final (U,V) este

    h=2k       (Qᵏ D, Qᵏ G)
    h=2k+1     (Qᵏ⁺¹ G, Qᵏ D).

Ordinul lui D la Q este zero prin recurență. Deci 2 min(ord_Q U, ord_Q V) + [ord_Q U > ord_Q V] = h, cu ordin infinit pentru polinomul zero. Se recuperează h inclusiv la m=0. [Inversa pe cuvinte](reciprocal.py) primește doar cele două polinoame. Înlătură factorii de completare, folosește eliminarea din R13 pe (XʰD,XʰG), inversează ordinea blocurilor întregi și reconstruiește momentele din prima coloană. La verificarea tuturor salturilor, gruparea și împărțirile lungi sunt operații pe cuvinte. Nu intră în costul porților.

Pentru **cifre simple urmate de zerouri**, [circuitul](right.py) folosește prima cifră și unitatea în pozițiile cerute prin simpla alegere a registrelor. La m≥1 rămâne transformarea (F,G,d)↦(dF+QG,F). La întoarcere împărțim restul primului polinom modulo Q prin al doilea modulo Q. Dacă împărțitorul este nul la Q, suntem deja în sufixul inactiv și atât d cât și restul sunt nule. Extensia inversării cu valoarea zero la zero este corectă aici. În particular, produsele intermediare măsurate pe această ramură sunt nule, fapt verificat și la nivelul tuturor semnelor HMR. Un zero interior care deschide un bloc mai lung cere aritmetica blocului respectiv.

Cele două sume sunt 42 Σₘ₌₁…₃₄(m+2)=27.846 T și Σₘ₌₁…₃₄(42m+372)=37.638 T. Nu este necesar firul de marcaj. Vârful este 840+12+24=876 Q. Simularea fizică păstrează 816 semne peste proba de fază. Măsurarea include întregul retur.

## O formulă fără paritatea gradului pentru valoarea reciprocă

Indiferent de paritatea lui h, avem UV=Qʰ DG. Evaluăm derivata formală în r. Termenii cu factorul D(r) dispar și rezultă

    (UV)′(r) = Q(r)ʰ D′(r)G(r)
    r Q(r) (UV)′(r) = 1/e(r).

Ultima egalitate folosește h+m=35 și formula determinantului. Paritatea rămâne relevantă la selectarea locatorului, care este U la h par și V la h impar. Orice evaluare directă trebuie să ia în calcul această alegere.

În caracteristica doi scriem U=U₀²+XU₁², V=V₀²+XV₁². Atunci (UV)′=(U₁V₀+U₀V₁)². Cele două produse au împreună un rezultat de cel mult 35 de coeficienți. [Testul independent](reciprocal.py) verifică pătratul față de produsul polinomial întreg și, cu D*=XʰD și A*=XʰA,

    Q (UV)′ A* = Q³⁵ (D*)′    mod D.

Pe lotul ponderat se regenerează separat rădăcinile și amplitudinile de intrare și se compară 1/e(r) la fiecare incidență. Această etapă verifică valoarea matematică. Nu atribuie preț zero formării celor două produse sau inversării finale.

## Ce poate face o celulă izolată

[Prototipul](cells.py) primește d și valoarea y=1/e ori d și doi factori u,v cu uv=1/e. Datele intră pe registre distincte. Faza cerută pentru masca publică λ≠0 este [d=0] Tr(λ/y) sau [d=0] Tr(λ/(uv)). În testele de intrare nulă folosim inversa extinsă cu zero.

După înmulțirea liniară cu 1/λ, descompunem y/λ=a+bθ peste GF(64), θ²+θ=δ. Cu N=a²+ab+δb² este suficient Tr₆(b/N). Calculăm N cu 15 CCX și 1/N cu 21 CCX, apoi o schimbare liniară în baza duală permite 6 CCZ. Dacă y este deja disponibil, păstrăm lanțul de 11 CCX al selectorului și îl curățăm prin HMR. Total 53 T. Cu doi factori, produsul separat costă 42 T. În acest program selectorul apare și dispare cu 22 CCX pentru economie de spațiu. Total 106 T. Fiecare dintre cele 12 măști de coordonate este testată. Fiecare incidență reală este testată cu o singură coordonată publică, aleasă după intervalul de puncte. Nu se pretinde un test exhaustiv al tuturor perechilor de valori.

## Limită condiționată pentru evaluarea separată

Considerăm o celulă care trebuie să funcționeze pentru orice d din GF(4096) și una sau două intrări yᵢ nenule independente. Pe această mulțime, orice reprezentare polinomială se reduce unic la grad sub 4096 în d și sub 4095 în fiecare yᵢ. Pentru o mască nenulă, faza are reprezentarea

    (1+d⁴⁰⁹⁵) Σⱼ₌₀…₁₁ λ^(2ʲ) ∏ᵢ yᵢ^(4095−2ʲ).

Fiecare exponent 4095−2ʲ are greutate binară 11. Cele 12 monoame sunt distincte și au coeficienți nenuli. O expresie liniară binară în coordonatele corpului este o sumă de puteri Frobenius. Înmulțind asemenea forme, numărul de biți unu din exponenții rezultați este cel mult numărul de factori. Reducerea ciclică a exponenților modulo 4095 păstrează această limită prin transporturi binare, inclusiv la d unde un multiplu pozitiv are reprezentantul 4095. Unicitatea impune deci grade binare cel puțin 12+11=23 și 12+22=34. Prelungirea aleasă la factori nuli nu poate scădea gradul pe domeniul cerut. [Recipisa](../receipts/cells.json) verifică suplimentar rangul 12 al termenilor de grad 11 ai inversei scalare.

Pentru porțile X, CX, SWAP, CCX, CSWAP, Z, CZ, CCZ și HMR cu rezultate fixate, fiecare CCX ori CSWAP introduce cel mult un produs binar în valori. O expresie cu a produse are grad cel mult a+1. Pentru demonstrație, privim rezultatele produselor ca variabile auxiliare binare în expresia finală. Eliminăm ultima variabilă prin înlocuirea ei cu produsul a două forme afine în variabilele anterioare. După reducerea pătratelor binare, o variabilă apare cel mult o dată pe monom și această înlocuire mărește gradul cu cel mult unu. Repetăm pentru toate produsele. Un termen CZ adaugă un produs la expresia de fază. Un CCZ adaugă două, dar consumă deja o unitate T. Măsurarea HMR adaugă o contribuție liniară pentru rezultatul fixat. Faza are astfel grad cel mult T+2.

Rezultă minimum 21 și 32 T pe celulă, în ipotezele expuse. Pentru 4.095 de măști nenule și celule fără nicio partajare, limitele devin 85.995 T și 131.040 T. Aceste calcule nu limitează un circuit care folosește corelațiile dintre polinoame, un singur calcul comun sau un domeniu local mai mic.
