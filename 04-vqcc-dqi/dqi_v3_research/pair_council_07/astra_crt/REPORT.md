<!-- SPDX-License-Identifier: Apache-2.0 -->
# H · de la cele 62 de discrepanțe la 35 de resturi pătratice

**Emisia naturală este exact hₜ.** Am legat [seria proiectivă](../astra_h/REPORT.md) de [portul coordonatorului](../chair/close.cpp) și am construit două recurențe de valori. Prima consumă direct pachetul (h,E), cu patru valori proiective și fără refacerea celor două rânduri Padé. A doua pornește liniar din S, folosește 35 de pătratice și elimină întreaga inversare de serii. Costul ei dominant devine inversarea în extensia pătratică.

**La t=62 nu este sigur să ștergem contorul după intercalare.** Dau mai jos două intrări admise cu E identic și cu toate cele 62 de cuvinte intercalate identice. Dimensiunile finale sunt diferite. Pachetul brut (h,E) de 840 de biți din [close.py](../chair/close.py) rămâne injectiv.

**Limita de implementare.** Demonstrațiile și testele din acest director privesc operații pe cuvinte. Nu am proiectat un program complet pe Q=876 pentru niciuna dintre variante. Nu atribui scor. [Predare](handoff.json) · [Probe](receipt.json) · [Test](check.py).

## 1. Identificarea exactă

Notez cu K corpul de 4096 de elemente din mandat, cu z=1/X și cu T seria de 62 de coeficienți Tᵢ=Sᵢ₊₈+Sᵢ₊₁+3331 Sᵢ. Pentru M=X⁸+X+3331 și R=Σgₓ/(X+x), partea polinomială a lui M R este E=Σⱼ₌₀⁷ Sⱼ X^(7−j)+S₀. Partea strict proprie este N_M/D, cu N_M=ΣgₓM(x) D/(X+x). Avem T=X N_M/D la precizia disponibilă și N_M≡ED mod M. Toate valorile M(x) pe K sunt nenule.

În notația din [funcțiile value și change](../chair/close.cpp), după t pași pun

    U = (A_d T + A_n) / zᵗ,        V = (B_d T + B_n) / zᵗ,
    C = U/V,                      a+b = t+1.

Inițial U=T și V=1. La fiecare pas V(0)=1, hₜ=U(0)=C(0). Așadar testul hₜ≠0 și a<b este exact cel din H proiectiv, 2a≤t și C(0)≠0. La un pas fără schimb V'=V. La pivot V'=U/hₜ. În ambele cazuri U'=(U+hₜV)/z. Rezultă

    fără pivot      C'=(C+hₜ)/z,           a'=a
    cu pivot        C'=(hₜ²/C+hₜ)/z,        a'=t+1−a.

Acestea sunt chiar cele două reguli pentru seria cu scara p² din H. Ele sunt exacte la orice t<62, inclusiv de-a lungul unui șir de zerouri. La retur, deciziile se pot reconstitui din h înaintea inversării. Pasul înscrie C=hₜ+zC' fără pivot, respectiv C=hₜ²/(hₜ+zC') la pivot.

**Consecința de fuziune.** Când h este deja calculat, se poate continua direct cu §3. Nu are rost o nouă inversare de serie pentru a obține emisia lui H proiectiv. Din T brut încă trebuie calculat h. Afirmația de egalitate a celor două emisii nu rezolvă acel calcul.

### De ce doar marcajele nu dau gratuit h din T

Pentru T₀≠0 se obține h₂=T₂+T₁²/T₀. Fixez pozițiile 1 și 2 și amplitudinile ponderate g₁M(1)=u, g₂M(2)=1, cu u=2,3,4,5. Cele patru intrări au aceleași poziții de pivot 0 și 2 și același grad. Suma XOR a celor patru S este nulă, deci și a lui (T,E). Dar h₂=5u/(u+1), iar suma celor patru valori este nenulă. Nicio aplicație afină aleasă doar prin profilul pivotărilor nu realizează conversia. Este o excludere limitată la această clasă.

## 2. Ultimul bloc poate fi incomplet

Numesc A* înregistrarea intercalată din [route](../astra_h/program.py), ca să o disting de rândul A al lui Padé. Un bloc pornit la t=2s cu primul nenul după h−1 zerouri pune pivotul în 2s și coeficienții următori în 2s+1, 2s+3, … . La pasul 62 nu este garantat că s-au emis toți cei h coeficienți ulteriori. Cu a₆₂ cunoscut, inversa face întâi operațiile din controlul nou, aplică reflexia dacă valoarea restabilită este nenulă, apoi desface operațiile controlului vechi. Asta recuperează h în ordine naturală și șterge a până la zero.

**Contraexemplu cu E inclus.** În baza 0x1053 aleg

    D_c(X)=(X+208)³⁵+c,       N(X)=X+1,       c∈{3391,2528}.

Pentru fiecare c există exact 35 de rădăcini distincte x în K, toate diferite de 0 și 1. Testul le enumeră numai pentru a construi martorii. Aleg gₓ=(x+1)/(x+208)³⁴. Reziduurile sunt nenule și N/D_c este fracția inițială, deoarece derivata este (X+208)³⁴. Primele 68 de momente coincid. Într-adevăr diferența fracțiilor este (3391+2528)(X+1)/(D₃₃₉₁ D₂₅₂₈) și începe la X^−69. În ambele cazuri E=0.

| c | S₆₈,S₆₉ | h₆₀,h₆₁ | a₆₂,b₆₂ | A*₆₀,A*₆₁ |
|---|---|---|---|---|
| 3391 | 3391, 3391 | 1247, 0 | 31, 32 | 1247, 0 |
| 2528 | 2528, 2528 | 0, 1247 | 32, 31 | 1247, 0 |

Și primele 60 de valori A* sunt identice. Nici k real nu ajută, deoarece este 35 pentru ambele. Se poate transmite h brut fără metadate ori A* cu a₆₂ pe șase biți. Testul exclude eliminarea completă a informației de grad din a doua opțiune. Nu demonstrează că ar fi necesari toți cei șase biți.

Fără E există chiar o familie de opt coliziuni. Iau D=X³⁵+1 și N_M=X^(35−j), pentru j=28…35. Atunci T are un singur 1, la j−1, și h=T. După intercalare rămâne (1,0,…,0) pentru toate j, deși a₆₂=j.

## 3. Fuziunea celor 62 de pași cu cele patru resturi

[hybrid.py](hybrid.py) folosește pentru fiecare qᵢ=X²+X+bᵢ, bᵢ∈{2048,2985,3246,3847}, elementul τᵢ=X mod qᵢ. Fiecare rest se calculează în corpul Lᵢ=K[τᵢ]. Permit și ∞, cu 1/0=∞ și 1/∞=0. Multiplicarea prin constante nenule și adunarea constantelor păstrează ∞.

În coordonata X, pornesc cu perechea (J,H)=(N_M,D) având limite de grad G=34 și F=35. Pe parcurs țin F=35−a, G=34−t+a, δ=F−G, p coeficientul lui X^F în H. Scara inițială este p=1. Dacă G<0, J trebuie să fie zero. În fiecare pas, din hₜ calculez

    fără pivot    λ=hₜ/p²,       p'=p
    cu pivot      λ=p²/hₜ,       p'=hₜ/p.

Operațiile pe polinoame care ar corespunde eliminării sunt

    fără pivot    H'=H,     J'=J+λ X^(G−F) H
    cu pivot      H'=J,     J'=H+λ X^(F−G) J.

La G<F fără pivot, λ=0 și operația este identitatea pe polinoame. Nu se formează puteri negative. La pivot F'=G și G'=F−1. Fără pivot F'=F și G'=G−1. Fiecare matrice polinomială este unimodulară, deci gcd(J,H)=X^(35−k) se păstrează.

**Evit cele două rânduri mari.** În cele patru sloturi de resturi pornesc cu Zᵢ=τᵢ E(τᵢ). Invariantul este Zᵢ=τᵢ^(F−G) J(τᵢ)/H(τᵢ). Din identitățile de mai sus rezultă actualizările

    fără pivot    Zᵢ' = τᵢ (Zᵢ+λ)
    cu pivot      Zᵢ' = τᵢ (1/Zᵢ+λ).

La pasul 62 rămân F=35−a și G=a−28, cu F+G=7. În fiecare slot am acum J/H=τᵢ^(G−F) Zᵢ. Recuperez perechea mică aplicând algoritmul de la §4 doar pe cele patru pătratice, cu limitele inițiale (G,F) și coeficientul superior p al lui H. Pentru G<0, rezultă J=0 și H=p X^F. Cele patru simboluri sunt în acest caz redundante. La G≥0 sunt G+1+F=8 coeficienți după omiterea lui p. Refac apoi (N_M,D) aplicând cele 62 de schimburi și adunări în sens invers.

**Returul.** Din (N_M,D) fac eliminarea pe perechea de polinoame. Emit hₜ=p·[X^G]J și obțin λ. Doar la terminare evaluez perechea mică la cele patru τᵢ. Aplic pe Z actualizările inverse, adică împart prin τᵢ, adun λ și inversez numai la pivot. După încă o împărțire prin τᵢ la capăt, CRT liniar recuperează E. În programul de valori, traseul pașilor e memorat pentru comoditate. Un port reversibil pentru λ și grad se obține prin aceeași rutare ca în §2, fiindcă λ și h au același test de nenul. Costul integrării controalelor și al stocării simultane nu este inclus în test.

## 4. Alternativa fără seria proiectivă

### 4.1 Intrare liniară comună

Folosesc 35 de qᵢ=X²+X+bᵢ distincte. Primele patru sunt cele ale lui M, iar celelalte sunt primele 31 de constante suplimentare de urmă absolută 1, în ordine crescătoare. Lista, testată explicit, este în [receipt.json](receipt.json). În K, X²+X are nucleu de ordin 2 și imaginea sa este hiperplanul de urmă zero. Deci qᵢ sunt ireductibile. Pun P=∏qᵢ=M V, de grad 70. În continuare J=N_P, H=D sunt polinoamele de la intrarea drumului dinspre coeficienți.

    W = partea polinomială a lui P R,         W mod qᵢ = J/H mod qᵢ.

În particular Wⱼ=Σₗ₌₀^(69−j) P_{j+1+l} Sₗ. Aceasta este o schimbare triunghiulară inversabilă după întoarcerea indicilor, fiindcă P este monic. CRT spre 35 de resturi și returul sunt de asemenea liniare. Așadar conversia folosește numai CX și permutări publice, fără T. La retur refac W prin CRT, apoi primele 70 de momente din W/P.

Fuziunea cu portul nou înainte de calculul discrepanțelor este

    W = V E + partea polinomială a lui V N_M/D.

Al doilea termen se obține liniar din T₀…T₆₁. Cele 31 de qᵢ din V nu văd contribuția VE. Cele patru din M primesc ambele contribuții. Am verificat egalitatea celor două hărți liniare pe toată baza canonică de 70 de vectori peste K. Aici se poate înlocui efectiv drumul scump T→h.

### 4.2 Eliminarea în sensul coeficienți → pivoți

[anchors.py](anchors.py) păstrează limitele u pentru J și v pentru H. La început (u,v)=(34,35), iar la pasul t, dacă r este numărul de împărțiri ale lui H,

    u=34−2(t−r),       v=35−2r,       u+v=69−2t.

Limitele nu sunt niciodată egale. Notez L polinomul cu limita mai mare și B pe celălalt. H este L exact când 2r≤t. Aceeași paritate explică de ce ramura balanced_linear din [qstep](../chair/close.cpp) nu poate fi atinsă dintr-o pereche cu suma 63, urmată de actualizări de câte două grade.

* **Pivot finit.** Dacă B mod qᵢ este nenul, emit ηᵢ=L/B mod qᵢ, ridicat la polinomul η₀+η₁X. Înlocuiesc L prin (L+ηᵢ B)/qᵢ și scad 2 din limita sa. Împărțirea este exactă. Întrucât diferența limitelor este cel puțin 1, produsul ηᵢ B încape chiar dacă η₁≠0. La ηᵢ=0 se divide direct L.
* **Pol.** Dacă B mod qᵢ este zero, emit ∞, împart B la qᵢ și scad 2 din limita sa. Nu pot fi ambii divizibili. Inițial gcd(J,H)=X^(35−k), din simplitatea rădăcinilor reale și P(x)≠0. Fiecare adunare păstrează gcd, iar divizarea unuia cu qᵢ nu schimbă gcd, deoarece celălalt este nenul modulo qᵢ.

La pivot finit, orientarea se schimbă exact când diferența inițială a limitelor este unu. La pol, orientarea se păstrează. Rezultă o evoluție a gradelor inclusă în date. Pot păstra fie valoarea în P¹(Lᵢ), cu un bit Fᵢ pentru ∞, fie un cuvânt de doi coeficienți, zero la pol, și un bit dᵢ care indică împărțirea lui H. Atunci

    dᵢ=[2r≤t] XOR Fᵢ,        r'=r+dᵢ.

A doua convenție permite revenire locală. Pornesc cu r' și dᵢ, scad dᵢ și obțin Fᵢ prin aceeași formulă. În prima convenție pot regenera dᵢ din toate simbolurile anterioare. Acesta este drumul de referință din teste. Nu am tarifat o refacere reversibilă a acestui istoric.

### 4.3 Eliminarea în sensul resturi → aceiași pivoți

La început L/B=H/J, deci inversez cele 35 de resturi finite J/H, admițând 0↔∞. Fie Yⱼ=L/B la o pătratică încă neconsumată. Valoarea curentă Yᵢ este exact ηᵢ, inclusiv cazul ∞. Pentru j>i notez cᵢⱼ=bᵢ+bⱼ≠0. Fiindcă qᵢ mod qⱼ=cᵢⱼ, actualizarea devine

    finit     Uⱼ = (Yⱼ + η₀ + η₁ τⱼ)/cᵢⱼ
    pol       Uⱼ = cᵢⱼ Yⱼ
    Yⱼ' = 1/Uⱼ când se schimbă orientarea, altfel Uⱼ.

Se transferă cei doi coeficienți ai polinomului ηᵢ, nu o identificare arbitrară între corpurile Lᵢ și Lⱼ. În reprezentarea pe coeficienți, adunarea lui η este un XOR. Multiplicarea prin cᵢⱼ este o operație liniară publică. Termenul costisitor este trecerea la inversul proiectiv.

La retur folosesc mai întâi aceeași inversare când orientarea s-a schimbat. Apoi, pentru pivot finit, recuperez Yⱼ=cᵢⱼUⱼ+η₀+η₁τⱼ, iar pentru pol Yⱼ=Uⱼ/cᵢⱼ. Valorile de la pașii anteriori sunt intacte în prefix. La sfârșit inversez cele 35 de valori și aplic CRT invers și harta triunghiulară inversă.

**Martor pentru necesitatea polului.** Pozițiile (294,295,1416,1417) cu g=(3132,3132,1239,1239) dau toate cele 35 de resturi inițiale J/H finite și nenule. Primele două sunt același scalar 967. Primul pivot este 3324. După adunare, împărțire și schimb de orientare, al doilea este ∞. Construcția este J=X³¹, H=X³¹(X²+X+2)(X²+X+939), iar partea redusă a lui H este q₀q₁+3324. A înlocui ∞ cu zero fără altă informație ar confunda cele două operații de grad.

### 4.4 De ce se poate recupera perechea monică

La fiecare pas cel puțin unul dintre coeficienții din cele două grade-limită este nenul. Inițial cel din H este 1. La divizarea exactă prin q monic, coeficientul superior se păstrează la limita deplasată. La pivot finit cu diferență de grade 1, înaintea divizării, singura modificare a celor două valori superioare este

    l ← l + η₁ b,

unde b este coeficientul superior al polinomului scurt. Aceasta este o adunare reversibilă. La diferență mai mare nu se modifică niciunul. Pentru o limită negativă polinomul este zero și coeficientul se ia zero.

După 35 de pași, u+v=−1. Un singur polinom poate fi nenul. Din gcd rezultă că este un multiplu scalar al lui X^(35−k). Din invariantul coeficienților superiori rezultă formula **max(u,v)=35−k**. Inclusiv k se recuperează din informația deja emisă. Dacă una dintre limite devine negativă mai devreme, toate operațiile rămase împart un polinom zero și emit ∞.

Pornesc cu valoarea 1 pe polinomul terminal nenul și 0 pe celălalt. Rulez numai cele două valori superioare în ordine inversă. Fie λ valoarea astfel obținută în H la gradul 35. Ea nu poate fi zero pe domeniul admis. Aleg ca scalar terminal 1/λ, apoi reconstruiesc polinoamele. La fiecare pas invers înmulțesc componenta care fusese împărțită cu qᵢ. La un pivot finit adun și ηᵢ înmulțit cu cealaltă componentă. Rezultă exact H monic și J, cu umplerea inițială intactă. Pentru subproblema de patru pași din §3, suma limitelor pornește de la 7, se termină tot la −1, iar scalarul terminal este p/λ.

**Suprascriere la un pas finit.** Fie L' rezultatul divizării lui L. Cât timp ηᵢ rămâne viu, adun câtul lui ηᵢ B prin qᵢ în L'. Apoi transform cele două cuvinte ale lui ηᵢ în ηᵢ B mod qᵢ folosind operatorul de unitate din [unit.py](../chair/unit.py). Este legal deoarece B mod qᵢ≠0. Recompunerea câtului și restului prin qᵢ public este liniară. Inversa desface liniar polinomul, divide restul la B mod qᵢ și șterge contribuția din cât. La pol, două cuvinte nule permit înmulțirea liniară a lui B' cu qᵢ. Alocarea când limitele devin negative, selectarea coerentă a polinomului și închiderea controlului la ieșire nu sunt sintetizate.

### 4.5 Cum ajunge rezultatul la portul N_M

Pentru a elimina V de grad 62 din N_P=V N_M mod D, grupez cele 31 de pătratice suplimentare în două produse U de grad h=30 și 32. Pentru fiecare aplic invers operatorul N→U N mod D. Nu sunt necesare rădăcini. Justific generalizarea la h>17, unde simpla parte polinomială a lui D/U nu mai furnizează neapărat toți coeficienții necesari.

Scriu U*=zʰU(1/z), D*=z³⁵D(1/z), γ=D*/U*=1+γ₁z+… . Coeficienții γ₁…γ₃₄ sunt o funcție afină triunghiulară inversabilă de D₃₄…D₁. Pentru N de grad sub 35, pun Y=⌊U N/D⌋, cu h coeficienți. Cei h coeficienți superiori ai lui N în ordine descrescătoare se transformă în Y în ordine descrescătoare prin împărțire de serii la γ modulo zʰ. Pentru R=35−h, cu Yⱼ în ordine crescătoare, obțin

    [Xⁱ] ⌊(U N mod D)/U⌋ = Nᵢ + Σⱼ Yⱼ γ_{R+j−i},     0≤i<R,
    (U N mod D) mod U = Y D mod U.

Prima formulă folosește exclusiv γ₁…γ₃₄ și un produs de mijloc de rang 34. A doua folosește h/2 înmulțiri în corpurile Lᵢ prin unitățile D mod qᵢ, după CRT. Recompunerea finală este liniară. Am testat ambele direcții pentru ambele produse de ponderi, inclusiv comparația cu N_M obținut independent din pozițiile de referință.

## 5. PROJECTED · costuri pe operații și spațiu

Toate subtotalurile de mai jos sunt pe sens. Pentru inversele locale se folosesc aceleași produse, cu timpii de ștergere adaptați sensului. Aceste cifre nu constituie prețul unui circuit integrat.

| Porțiune | T dus | T retur | Delimitare |
|---|---:|---:|---|
| (T,E)→resturi inițiale ale lui P | 0 | 0 | Liniar, matrice inversabilă |
| Produsele pe blocuri ale seriei Astra la 62 | 371.616 | 371.616 | Planul din astra_h, fără ultimele poziții |
| Ultimele poziții ale aceleiași serii | 37.758 | 37.758 | Calcul separat la rotația impară |
| Cele patru resturi urmărite pe 62 de pași | 176.824 | 176.824 | Doar operațiile pe puncte, cu λ și schimbul disponibile |
| Varianta cu 35 de q, actualizările pe puncte | 467.390 | 467.390 | 35 inversări la intrare și 595 perechi, cu indicatoarele disponibile |
| N_P↔N_M la D cunoscut | 32.926 | 32.926 | Două unități de grad 30 și 32, port separat |

**Seria.** Pentru exact schema de blocuri din [astra_h/field.py](../astra_h/field.py), la lungimile 62,60,…,2 obțin 4.966, 3.030 și 852 de produse de 42 CCX pentru d=2,4,16. Separat, la capăt se taxează 42(⌊(n−1)/d⌋+2) dacă n>d. Totalul parțial este 409.374 T. Nu includ generarea inversului mascat, rotațiile, marcajele, conversia scalarilor sau eliminarea. [Varianta ulterioară a coordonatorului](../receipts/series7.json) are alt plan la 70. Nu îi atribui costuri extrapolate la 62.

**Una dintre descompunerile posibile ale inversării proiective.** Pentru y=u+vτ, norma ν=u²+uv+bv² costă 42 CCX, conjugarea u←u+v este liniară. Folosesc [inversarea în loc de 150 CCX și 18 temporari](../astra_h/gates.py) pentru un singur cuvânt de 12 biți. Un punct se păstrează în doi coeficienți și un marcaj de pol. La ∞ ambii coeficienți sunt zero.

1. Fără control, formez ν în 12 biți, conjug coeficienții și inversez ν. Înmulțesc ambele componente cu inversul, la 42 CCX fiecare, măsurând vechile valori. Inversez din nou pentru a plăti semnele HMR ca produse cu norma inițială. A treia inversare îmi dă norma valorii noi, pe care o pot măsura și plăti pătratic din cei doi coeficienți noi. Pentru vectorul zero toate aceste transferuri sunt între zerouri. Costul este 42+3·150+84=576 T. Comutarea polului la ambii coeficienți zero cere încă 45 CCX printr-un test cu 24 de controale.
2. Sub bitul c, folosesc m=1+c(ν+1). Formarea lui m necesită 42+12 T, cu ștergerea normei prin HMR și corecții pătratice. Conjugarea controlată costă 12 T. După transferuri și a treia inversare, m este 1+c(normă_nouă+1). Îl anulez prin încă 54 T. Testul pentru comutarea polului are 25 de controale și costă 47 T. Totalul este 54+12+450+84+54+47=701 T, cu cel mult 30 de biți curați în plus față de punct și comanda primită. Acest preț include și cazul c=0. Nu este o limită inferioară.
3. Pentru §3, în plus față de inversare, adunarea lui λ în componenta joasă doar la punctele finite costă 12 T. Înmulțirea prin τ este liniară. Taxez 62·4·713 T. Pentru §4, adunarea celor două cuvinte ale pivotului dacă ținta este finită costă 24 T. La un pivot infinit ambii coeficienți de adunat sunt zero. Aleg între cele două scalări publice cᵢⱼ și 1/cᵢⱼ cu încă 24 T, prin pregătirea liniară a uneia într-un temporar, CSWAP controlat și corecția HMR a cuvântului vechi sau transformat. Acesta este o funcție de grad cel mult doi în bitul ramurii și ieșirea curentă. Taxez 35·621+595·(701+48) T. Schimbul de orientare și comanda de ramură sunt date acestei subrutine, nu sunt intrări gratuite ale lui H.

**Reconstrucția coeficienților.** La m pătratice rămase, limita mai mică este cel mult m−1. Dacă ambele polinoame sunt active și adresele cunoscute, pentru a aduna câtul lui η B ajung m+1 produse în K prin interpolare și proiecție liniară. Suma acestor plafoane este 665 produse, adică 27.930 T. Mai trebuie înmulțirea restului prin B mod q, cazurile de zero, selectarea lungimilor, scala terminală, ștergerea marcajelor și mutările. La inversarea numai a celor două valori superioare apar cel mult 35 de adunări de produse, plus inversarea finală, fără prețul controalelor. Nu le-am adunat artificial într-un total de circuit.

**Schimbarea ponderii.** Folosesc f(1)=0 și f(n)=f(⌊n/2⌋)+f(⌈n/2⌉)+n−1 din adaptorul [fused.py](../chair/fused.py), deci f(30)=119 și f(32)=129. Cele patru operații pe resturi din [măsurarea coordonatorului](../receipts/unit.json) costă 2.536 T pe sens. În [unit.py](../chair/unit.py) doar hărțile liniare depind de b pentru o pătratică ireductibilă de această formă. Extinderea de la §4.5 ar folosi 42·(119+129+2·34)+31·634=32.926 T. Pentru cele două dimensiuni noi am verificat valorile, nu porțile sau HMR.

**Spațiu.** (h,E) brut are 840 de biți. (A*,E,a) are 846. Pentru fuziunea în mers cu patru puncte proiective, 62·12+4·25+6+12=862 de biți înaintea auxiliarelor de aritmetică. O rezervă suplimentară de 30 nu încape la Q=876. În varianta integrală, 35 de simboluri de 25 de biți ocupă 875, iar cu un contor de șase biți ajung la 881. Există o împachetare exactă în repaus pe 842 de biți pentru reprezentarea prin Fᵢ. Împart cele 35 de simboluri în două grupuri de 17 și 18. Pentru fiecare stochez un bit care spune dacă există vreun pol. Dacă da, schimb primul pol cu prima poziție și îi folosesc cei 24 de biți nuli pentru întreaga mască a polilor **în ordinea inițială**. La citire, masca spune ce schimb să desfac după restaurarea cuvântului zero. Funcționează și când toate valorile sunt poli. Acest cod nu oferă acces gratuit la o poziție, nu comprimă direct biții dᵢ și nu demonstrează un vârf de 876.

**Verdict.** Ambele familii concrete de mai sus depășesc bugetul chiar pe subtotaluri. Pentru Q=876, numai jumătate din plafonul de 251.855,432078 T ar acorda 125.927 T întregi pe sens dacă celelalte transferuri ar fi gratuite. În alternativa completă, cele 595 de inversări condiționate individual sunt următoarea problemă. Înlocuirea lor printr-o transformare comună pe grupuri ar trebui să păstreze polii și să recupereze orientarea la fiecare schimb. Nu revendic un plafon universal pentru alți algoritmi.

## 6. VERIFIED · probele efective

[check.py](check.py) a trecut pe **117 intrări deterministe**, acoperind toate k=0…35, toate a₆₂=0…35 și de la zero până la 35 de poli. Sunt teste locale pe cuvinte. Am comparat emisia Padé și cea proiectivă, inversa din h, intercalarea cu grad și inversa, (h,E)↔(N_M,D), drumul prin 35 de resturi în ambele sensuri și schimbarea ponderii. Am verificat fiecare rezultat cu polinoamele de referință. Zero erori. Nu am reutilizat probele mari ale coordonatorului ca măsurători ale acestor algoritmi.

Pentru martorul afin din §1, h₂ ia valorile 6, 2094, 4, 3129, cu XOR 1045. [receipt.json](receipt.json) include și cele două tablouri complete S,h,E,A* din §2, parametrii martorului cu pol și amprentele fișierelor folosite. Rularea scurtă a consumat 23,462 s în guard, cu un CPU logic și RSS maxim raportat de guard de 24.485.888 de octeți. Fișierele create aici sunt în astra_crt. astra_h a rămas nemodificat.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\astra_crt'; $env:TEMP=$env:TMP=$PWD.Path
python -I -B ..\guard.py check.py
~~~

[Operațiile de corp și Padé](localfield.py) · [Fuziunea cu patru resturi](hybrid.py) · [Pașii cu 35 de pătratice](anchors.py) · [Contractul testat de coordonator](../receipts/close.json) · [Mandatul](../BRIEF.md).

