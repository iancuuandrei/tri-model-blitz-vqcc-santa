<!-- SPDX-License-Identifier: Apache-2.0 -->
# De la momente direct la nivelul 9

**VERIFIED, algebră și valori.** [Programul C++](pencil.cpp) primește doar cele 70 de momente și constantele corpului. Produce exact cele 35 de perechi de cuvinte ale frontierei aliniate h=9 din R6. Nu primește suportul, gradele ori lista grupurilor și nu produce un registru separat (N,D). În baza monomială, la rang plin, unul dintre vectorii interni conține coeficienții submonici ai lui D până la un XOR cu un vector public. Observația din [sinteza Astra, §1](../synthesis/SYNTHESIS.md) delimitează exact ce se evită. După intrarea în această frontieră putem folosi direct circuitul de fază R6. Memoria de lucru a metodei clasice depășește cele 36 de fire disponibile. Nu avem un preț cuantic pentru partea de algebră liniară.

## 1. Proiecția potrivită pentru ambele trepte ale turnului

K este corpul cu modul 0x1053, B=GF(8) este subcorpul generat de 937 și folosim [baza R6](../../pair_council_06/chair/tower.py). Pentru un prefix p de nouă biți notăm cu bₚ elementul corpului care are coordonatele p urmate de trei zerouri. Toate pozițiile grupei sunt bₚ+v, cu v∈B.

    y(x) = x⁸+x,        y(x)⁸+y(x) = x⁶⁴+x.

Prima aplicație este liniară pe biți, cu nucleul B. Valorile ei etichetează exact cele 512 prefixe. A doua expresie restituie proiecția pe cele șase coordonate superioare înainte de împărțirea prin δ. Această ordine permite trecerea directă la h=9. [Astra Joint](../astra_joint/REPORT.md) a obținut independent funcționalele de mai jos și tratează mai întâi h=6, apoi h=9 prin nucleele matricelor de proiecție.

Scriem λ(f)=Σ gₓ f(x), Sⱼ=λ(Xʲ), k cardinalul real. H=(Sᵢ₊ⱼ) pentru 0≤i,j<35 are rang k. Primele k coloane sunt independente, minorul principal de ordin k este nesingular. Ambele afirmații rezultă din H=V diag(g) Vᵀ, cu Vᵢₓ=xⁱ. Referința folosește pivotare pe linii și se oprește la prima coloană dependentă. Acceptă k=0 și minori intermediari singulari.

## 2. Cele șapte momente suplimentare

Din aceeași factorizare rezolvăm două sisteme. Coeficienții cu indici de la k în sus sunt fixați la zero.

    H u = (√S₂ᵢ)ᵢ,     H v = (√S₂ᵢ₊₁)ᵢ.
    U(x) = 1/√gₓ,      V₁(x) = √(x/gₓ).

În ultima linie U și V₁ au coeficienții u și v. Este suficientă independența coloanelor Vandermonde pentru a deduce valorile în puncte. Pentru Rⱼ=Σgₓ f(x)xʲ, secvența cu f înlocuit de f² are termenii

    R*₂ᵢ   = (Σⱼ uⱼ Rᵢ₊ⱼ)²
    R*₂ᵢ₊₁ = (Σⱼ vⱼ Rᵢ₊ⱼ)².

Pornim de la f=X și pătrăm de trei ori. La fiecare trecere primele valori sunt deja în S. Referința calculează la capăt câte 1, 3 și 7 produse scalare. Numai șapte momente noi distincte, S₇₀…S₇₆, sunt necesare pentru λ(yXⁱ) la i≤68. Aceleași valori se pot obține o singură dată în ordine crescătoare din formula de mai sus cu f=1 și momentul de ordin 2i sau 2i+1. Cerința de șapte se referă la completarea matricii întregi pentru k=35. La k mai mic, numărul poate scădea.

## 3. Recurența vectorială care rezistă la anulări

În restricția pe primele k linii și coloane, notăm cu Hₖ minorul și cu Yₖ matricea Hankel (λ(yXⁱ⁺ʲ)). Definim

    w₀ = (Sᵢ) pentru 0≤i<k
    wⱼ₊₁ = Yₖ Hₖ⁻¹ wⱼ,      wⱼ[i] = Σₓ gₓ xⁱ y(x)ʲ.

Ultima egalitate rezultă direct din diagonalizarea simultană prin Vandermonde. Primele k−8 linii pozitive ale operației sunt simple adunări la distanțele 1 și 8. Trebuie rezolvate doar ultimele opt linii. Pentru k<8 se produc până la opt valori wⱼ[i] folosind aceleași k surse. Nu introducem poziții de umplere în matricea de rang k.

Prima dependență între vectori dă un polinom monic f de grad d. Dacă Σ cⱼwⱼ=0, atunci pentru fiecare punct x avem gₓ Σ cⱼ y(x)ʲ=0. Cum toate gₓ reale sunt nenule, f este exact produsul factorilor Z+yₚ pentru prefixele ocupate distincte. Un grup cu Σg=0 este identificat la fel ca oricare altul. Căutarea în referință e pe cele 512 valori publice yₚ. Nu se parcurg 4.095 de candidați x.

Pentru fiecare rădăcină yₚ a lui f folosim polinomul

    Lₚ(Z) = [f(Z)/(Z+yₚ)] / f′(yₚ).

Aplicat vectorilor wⱼ, acesta izolează primele opt momente pe acel prefix. Translația x→x+bₚ produce tᵢ=Σgₓ vⁱ. Toate etichetele de proiecție sunt distincte în f, deci divizorul este nenul chiar dacă mai multe poziții se proiectează la același yₚ.

## 4. Recuperarea polinoamelor locale și a umplerii

Punem A=Z⁸+Z și

    W(Z)=Σ_{i=0}^7 tᵢ Z^(7−i) + t₀.

Acesta este A(Z) Σ gₓ/(Z+v). În fiecare dintre cele opt puncte din B, W ia valoarea gₓ la un sufix ocupat, respectiv zero la unul liber, deoarece A′=1. Calculul folosește L=gcd(A,W), apoi Dₚ=A/L și Nₚ=W/L. Nu trebuie calculată o derivată la un punct multiplu. Punem 35−k zerouri la început, echivalent cu înmulțirea ambelor polinoame din grupa zero cu Z^(35−k). Inclusiv o grupă formată doar din umplere are reprezentarea corectă.

La retur folosim coeficienții locali pentru a dezvolta Nₚ/Dₚ la infinit pe opt termeni, apoi anulăm translația. Factorul comun de umplere se simplifică și cu mulți indici de grad zero. Din aceste date restituim λ(Xᵃyʲ), 0≤a<8, a+8j<70. Schimbarea liniară în baza obișnuită are diagonală unu. Termenii cu j′ submască proprie a lui j apar la indicele a+8j−7(j−j′). Programul [common.py](common.py) folosește exclusiv **1.896 CX pe sens, 0 T, Q=840**, și inversează ordinea la revenire.

## 5. Rezultate și limite

- [Proba completă de valori](../receipts/pencil.json) cuprinde 102.400 de probe din distribuția wₖ² și 14.593 de cazuri dirijate. Frontiera și toate cele 70 de momente coincid cu [referința R6](../../pair_council_06/receipts/restore.json). Am observat 17 grupuri cu sumă nulă în lotul ponderat și 1.636 în cel dirijat. Au existat inclusiv grupuri cu toate cele opt sufixe ocupate.
- [Testul comun cu faza](../receipts/phase.json) regenerează S și folosește proiecția de mai sus înainte de a executa porțile h=9, împachetarea, faza, despachetarea și revenirea. Din frontiera restituită, fără copia inițială, recuperează cele 70 de momente prin funcția separată after7. Din 102.400+40 de intrări au rezultat zero erori. Numai partea de la h=9 până la fază și retur costă 65.381 T la Q=876.
- Prima dependență, pivotările, cele opt sisteme, separarea prefixelor și aritmetica polinomială în grupe rămân operații clasice. Matricile, vectorii Krylov și copia de test nu au un plan reversibil de stocare în 876 de fire. În particular, 840 de biți la intrare și ieșire nu demonstrează lățimea unei implementări intermediare.

## 6. Verificarea comună prin relații pe straturi

[Varianta C++](stairs.cpp) combină cele două funcționale din §2, alegerea monomialelor de la [Gemini Dual](../gemini_dual/REPORT.md) și [demonstrația Astra, §2](../synthesis/SYNTHESIS.md). Aici vom nota Z=X⁸+X. Această referință extinde momentele la cerere prin

    S₂ᵢ = (Σⱼ uⱼ Sᵢ₊ⱼ)²,       S₂ᵢ₊₁ = (Σⱼ vⱼ Sᵢ₊ⱼ)².

Pentru orice țintă de ordin cel puțin 70, toate sursele sunt de ordin strict mai mic. Coloana de indice (a,b) este v(a,b)[i]=λ(X^(i+a) Zᵇ), pentru 0≤i<k. Se formează adunând Sᵢ₊ₐ₊ᵦ₊₇ⱼ pentru submăștile j ale lui b. Este o variantă de verificare diferită de cea care folosește H⁻¹ în repetate rânduri. În cazul extrem ea a extins secvența până la S₃₁₄. Nu pretindem că toate aceste momente sunt simultan accesibile în implementarea cuantică.

Pentru a=0…7, căutăm prima coloană dependentă față de toate coloanele independente precedente. Definim m_y drept numărul de puncte reale pe fibra y. Pe fiecare fibră, polinoamele de grade <a au dimensiunea min(a,m_y). În spațiul cât, Xᵃ are o direcție nouă exact când m_y>a. Z este scalar pe fiecare fibră. De aici rezultă că primul polinom monic din relația de ordin a este

    Gₐ₊₁(Z) = ∏_{m_y>a} (Z+y).

În total păstrăm k coloane independente și efectuăm cel mult opt teste finale de dependență. Reținem numai primul scalar al fiecărei coloane pentru recuperarea ponderilor, odată ce relațiile sunt cunoscute. Cel mult 26 dintre acești scalari lipsesc din tabelul format prin cei 1.896 de CX.

În relația Rₘ(X,Z) la a=m, termenul dominant în X este XᵐGₘ₊₁(Z). Pentru m=m_y îl putem normaliza la y, deoarece Gₘ₊₁(y)≠0. Rₘ(X,y) se anulează în m puncte distincte și are exact grad m, deci obținem locatorul local. La m=8 folosim direct X⁸+X+y. Pentru fiecare a scădem contribuțiile grupelor deja determinate prin recurență și rezolvăm sistemul Vandermonde numai pe grupele cu m_y>a. Numărătorul local rezultă din primele m momente și locator. Translatăm ambele polinoame în centru, refacem umplerea și apelăm inversa din §4.

**VERIFIED, cuvinte.** [stairs.py](stairs.py) a comparat rezultatele cu tabelul independent R6 și a refăcut toate cele 70 de momente pe [116.993 de intrări](../receipts/stairs.json), inclusiv toate cele 1.653 de grupe reale cu sumă nulă. Maximul observat a fost 39 de teste pe lotul ponderat și 43 pe lotul dirijat. Au existat 996 de intrări ponderate pentru care lipseau toate cele 26 de coordonate suplimentare. Nu putem omite această situație.

Această versiune evaluează G₁ în cele 512 etichete publice. Referința Python Astra lucrează pe straturi prin gcd și CRT și verifică distinct codarea proprie pe 105 octeți în 84 de cazuri. Trecerea prin acel pachet intermediar nu este inclusă în cele 116.993 de probe C++. Ambele ajung la același format h=9. Testele de rang, pivotarea, algebra pe cuvinte, stocarea și rutarea rămân de sintetizat reversibil.
