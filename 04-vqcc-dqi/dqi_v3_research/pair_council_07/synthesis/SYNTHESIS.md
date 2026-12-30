<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 7 · Sinteza Astra · De la momente la fibrele lui X⁸+X

**Verdict.** Aș continua cu proiecția directă Y=X⁸+X. Ea reprezintă h=9. Cele trei formulări prin Hankel, plierile fără Taylor și momentele pe straturi calculează aceeași familie de fracții. Am folosit această legătură pentru o construcție din S care descoperă multiplicitățile, locatorii și numărătorii, apoi produce un pachet de 840 de biți. Testele acoperă 84 de intrări, 1.440 de fibre reale și 45 de anulări. Funcționează și returul pornind numai din h=9, prin h=6, până la S. **Sunt probe pe cuvinte.** T și Q ale transformării reversibile complete rămân necunoscute.

**Limita de cost.** [Lanțul mixt al coordonatorului](../receipts/combined.json) costă deja 1.572.049 T pe operațiile compilate. H și coada sunt pe porți, iar ambele transferuri sunt calcule clasice. Cel mai avansat drum cu toate porțile de la h=6 pornește dintr-un pachet primit și consumă 272.365 T prin fază și retur. Acesta lasă **strict sub 44.871,432078 T** pentru S↔h=6. Fără scor sau recomandare de build.

**Două rezultate suplimentare.** Demonstrez că nici măcar un bit al celor 70 de momente nu poate fi eliminat printr-o aplicație afină fixă, chiar dacă am transmite gratuit toate prefixele h=6 și h=9. Pentru portul cu U monic arăt cum cele 35 de momente ponderate determină toate cele 62 folosite la completarea CRT și de ce distanța dintre etichetele de patru biți limitează intersecția suporturilor.

[Algebră](algebra.py) · [Test independent](check.py) · [Rezultate proprii](receipt.json) · [Predare](handoff.json)

## 1. Ce calculează în comun cele trei construcții Hankel

Lucrez în K=GF(4096) cu modulul 0x1053, λ(f)=Σₓgₓ f(x), gₓ=xeₓ nenul, Sᵢ=λ(Xⁱ), k≤35 poziții reale distincte nenule. Păstrez cele 35−k zerouri de umplere. În [baza R6](../../pair_council_06/chair/tower.py), u aparține GF(64), w,v aparțin GF(8), iar γ=12, β=70, δ=937 în baza polinomială.

    x = γu + βw + v,     ψ(X)=X⁸+X,     y=ψ(x)=ψ(γu)+w,
    ψ(y)=δu,              ρ(y)=γu+βw,    v=x+ρ(y).

Așadar y dă exact cei nouă biți de prefix. Imaginea este un spațiu de dimensiune trei peste GF(8), de cardinal 512. Nu este un subcorp. Coeficienții unui polinom monic cu aceste rădăcini nu ocupă în general doar nouă biți.

Pun Wᵢₓ=xⁱ, H=W diag(g) Wᵀ, L=W diag(gx) Wᵀ pe minorul de ordin k. Rangul Hankel de ordin 35 este k, deoarece primele k coloane sunt independente. Nu se presupune că minorii principali mai mici sunt nenuli. A=H⁻¹L înmulțește polinoamele pe suport cu X. Transpusul Aᵀ=LH⁻¹ deplasează funcționalele.

| Sursă | Formă exactă | Calcul în referință |
|---|---|---|
| [Astra Joint](../astra_joint/REPORT.md) | Pentru π=(X⁶⁴+X)/δ, creionul este δH(π(A)+aI). Prima coloană dependentă dă polinomul C care anulează exteriorul fibrei. Baza este C, XC,…,X^(m−1)C. | Două sisteme Hankel și rangurile pe fiecare prefix |
| [Neon Joint](../neon_joint/REPORT.md) | Bază arbitrară B a aceluiași nucleu. R=BᵀHB, J=BᵀH(A+γaI)B, l=BᵀHe₀. | Operatorul de ordin k și nucleele sale |
| [Coordonator](../chair/pencil.cpp) | w_b=(ψ(A)ᵀ)ᵇ H e₀, deci w_b[i]=λ(XⁱYᵇ). Prima dependență dă polinomul simplu G₁ al valorilor y ocupate. | Factorizarea comună, opt coloane marginale și eliminarea |

A este similară peste K cu diag(x). Pentru proiecția pe GF(64) valorile proprii sunt acolo, dar matricea schimbării de bază poate cere K. Spațiile proprii distincte sunt ortogonale pentru H. Restricția la fiecare este nesingulară, fiind congruentă cu diagonala ponderilor nenule din fibră. Pentru ambele alegeri ale bazei,

    det(ZR+J+ε l lᵀ)/det R = D_local(Z) + εN_local(Z),   ε²=0.

În baza lui Astra, reziduul de rang unu este (gC)²/(gC²)=g. În baza Neon, dezvoltarea lui lᵀ(ZR+J)⁻¹l dă exact momentele locale. În forma coordonatorului, o relație Σᵦc_b w_b=0 este echivalentă prin Vandermonde cu Σᵦc_b yₓᵇ=0 la fiecare x real. Niciuna nu împarte prin suma greutăților.

**Ce înseamnă evitarea locatorului.** În baza monomială, ultima coloană din A conține coeficienții submonici ai locatorului redus. În [Ladder::build](../chair/pencil.cpp), pentru k≥8, prima rezolvare la i=k−8 dă restul lui Xᵏ+X^(k−7), deci același locator redus plus un vector unitar. La k=35 coincide după acest XOR cu D sub termenul monic. Programul evită producerea separată a perechii canonice (N,D). Forma de stocare aleasă poate totuși expune întregul D.

**VERIFIED, domenii diferite.** [Astra](../astra_joint/receipt.json) a verificat 309 intrări pe cuvinte și separat S₇₁ din portul (B,V), 1.470 T pe sens, Q=852. [Neon](../neon_joint/receipt.json) are 30 de rânduri din tabele, 447 grupe h=6 și 519 grupe h=9, plus martorii proprii. [Pencil](../receipts/pencil.json) are 116.993 de intrări locale. Pentru grupele reale h=9 apar 17 anulări în lotul ponderat și 1.636 în cel dirijat. [Phase](../receipts/phase.json) a reluat efectiv coada pe 102.440 dintre ele. Niciunul dintre aceste numere nu este o măsurare pe porți a drumului S→h=9.

## 2. Construcție comună nouă, fără oracol de straturi

[Programul](algebra.py) pornește numai din S. Folosește coloanele Krylov ale coordonatorului, ordinea de monomiale din [Gemini Dual](../gemini_dual/REPORT.md) și identitatea de deplasare din §1. În loc să presupun disponibile F, Pⱼ, D sau multiplicitățile, le înlocuiesc prin primele relații dintre coloane. Aici m_y numără **numai punctele reale**. Zerourile de umplere sunt adăugate explicit la §2.4.

### 2.1 Cel mult 43 de teste de dependență

Pentru a=0…7, b≥0 definesc

    v(a,b)[i] = λ(X^(i+a) Yᵇ),       0≤i<k.
    G_j(Z) = ∏_{y:m_y≥j}(Z+y),        d_j=deg G_j,      G₉=1.

Pentru fiecare a introduc coloanele în ordinea b=0,1,… până la prima dependență față de toate coloanele deja păstrate. Păstrez relația monică. Oprirea întregii proceduri la o linie de lungime zero este sigură. La k=0 nu există coloane.

**Demonstrație.** Aplicația de la valorile unei funcții pe suport la vectorul de k momente este W diag(g), inversabilă. Prin interpolare în y, spațiul generat de liniile de ordin <a se descompune independent pe fiecare fibră, unde este generat de 1,X,…,X^(a−1). Dimensiunea este min(a,m_y). În cât, Xᵃ are o direcție nouă exact la m_y>a. Multiplicarea prin Y este scalarul y pe această direcție. Prin urmare prima dependență de pe linia a apare la b=d_{a+1} și partea sa de grad a în X are coeficientul G_{a+1}(Z). Rezultă Σ d_j=k, deci k coloane independente plus cel mult opt teste finale. Acestea sunt teste de vectori de lungime k cu eliminare, nu 43 de porți.

Calculul începe prin v(0,0)=H e₀ și deplasarea v(0,b+1)=((Aᵀ)⁸+Aᵀ)v(0,b). O aplicare Aᵀ mută valorile la stânga și adaugă la capăt produsul S[k:2k]·(H⁻¹v). Pentru k<8 extind fiecare coloană până la opt valori. Calculul pe cuvinte nu are nevoie de S₇₀…S₇₆. În schimb folosește sisteme cu H, deci nu deduc de aici un câștig în porți față de [square_shift](../chair/pencil.cpp). După primul rând nu mai trebuie niciun pas nou al operatorului. Pentru i+a≥max(k,8) folosesc

    v(a,b)[i] = w_{b+1}[i+a−8] + w_b[i+a−7].

Ambii indici sunt în porțiunea cunoscută. Singura coloană suplimentară posibilă w_{d₁+1} rezultă din G₁. Cele șapte linii suplimentare folosesc deplasări și sume, apoi eliminări pe aceleași coloane.

### 2.2 Locatorii pe multiplicitate exactă

Notez relația detectată la a=m prin

    R_m(X,Z)=Xᵐ G_{m+1}(Z) + Σ_{i<m} Xⁱ C_{m,i}(Z).
    K_m(Z)=G_m/G_{m+1}.

La m=8 folosesc R₈=X⁸+X+Z, fără o linie suplimentară. La un y de multiplicitate exactă m, coeficientul dominant G_{m+1}(y) este nenul și R_m(X,y) se anulează în cele m poziții distincte din fibră. Deci în K[Z]/K_m,

    D_m(X)=R_m(X,Z)/G_{m+1}(Z).

Aceasta construiește monic locatorul **netranslatat**, fără factorizarea lui G₁, fără gcd separat la fiecare prefix și fără cele 512 teste de apartenență ale referinței directe. K_m=1 desemnează un strat vid. Pot exista cel mult șapte valori diferite ale multiplicității, deoarece 1+…+8=36.

### 2.3 Exact k momente scalare suplimentare față de relații

Din fiecare coloană independentă păstrez primul cuvânt L_{a,b}=λ(XᵃYᵇ). Cele k cuvinte sunt coordonate independente ale funcționalei la suport fix. Pentru stratul m păstrez r_{m,a}(y)=Σ_{x:yₓ=y}gₓxᵃ. La m≤a, r_{m,a} este deja prezis de recurența lui D_m din rândurile anterioare. Elimin contribuțiile cunoscute,

    σ_b = L_{a,b} + Σ_{m≤a} Tr_{K[Z]/K_m}( Zᵇ r_{m,a} ),     b<d_{a+1}.

Urma se calculează ca termenul de grad deg K_m−1 din produsul cu K′_m redus modulo K_m. Pentru G=G_{a+1}, polinomul

    r_a = [G(Z) Σ_b σ_b Z^(−1−b)]_{≥0} / G′(Z) mod G

are valorile căutate pe toate fibrele încă active. Aceasta rezultă prin înmulțirea dezvoltării Σ_y r_a(y)/(Z+y) cu G. Restricția la K_m dă r_{m,a} pentru m>a. Formula permite oricâte momente inițiale nule. Numărătorul N_m este partea polinomială din D_m(X) Σ_{a<m} r_{m,a} X^(−1−a). Returul independent prin urme însumează la toate cele 70 de ordine recurențele locale.

**Relația cu cele 70 de coordonate liniare.** [common.py](../chair/common.py) produce gratuit în T exact L_{a,b} cu a+8b<70, adică lungimile (9,9,9,9,9,9,8,8), la 1.896 CX pe sens. În scară se folosesc primele d_{a+1} din fiecare linie. Numărul de intrări ale scării care depășesc acest tabel este Σₐ max(0,d_{a+1}−lₐ)≤26. Dacă d₁≥9, cel puțin nouă intrări sunt deja incluse. Dacă d₁<9 sunt incluse toate. Cazul a 35 de fibre distincte atinge 26. Aceasta măsoară cuvintele necesare tangentei după ce relațiile sunt cunoscute. Coloanele complete pentru descoperirea relațiilor rămân scumpe. Pragul m≤7 din modelul Padé cu opt canale independente al [Neon Joint](../neon_joint/REPORT.md) privește canale fără relația X⁸=X+Y.

### 2.4 Din straturi la 105 octeți și apoi la h=9

Pentru fiecare dintre cele 64 de valori publice u iau b=ψ(γu). Trimit Z la W+b și calculez

    K_{m,u}(W)=gcd(K_m(W+b), W⁸+W).

Fiecare factor separă exact al doilea prefix w al fibrelor din (u,m). În acest inel translatez D_m,N_m prin X←V+γu+βW. Pentru fiecare j fac CRT pe factorii cu m≥j pentru coeficienții de indice m−j. Produsul acestor factori este G_{u,j}. Rezultă P_{u,j} în GF(8)[W] și T_{u,j} în K[W], de grade sub deg G_{u,j}. Apartenența lui P la GF(8) rezultă din unicitatea interpolării în punctele distincte w cu valori de locator în GF(8).

La u=0, dacă m₀ este numărul punctelor reale cu y=0, adaug factorul W și valori locale nule exact pe nivelurile m₀<j≤m₀+35−k. Aceasta înmulțește ambii polinomi ai grupei zero cu V^(35−k) fără să strice grupa cu v=0 real la prefix nenul. F_u=∏ⱼG_{u,j} cuprinde toate multiplicitățile.

În fiecare slot scriu **6 biți u, 3 biți din F_u, 3 biți din șirul P, 12 biți din șirul T**. Ordinea este crescătoare în u, apoi în puterile lui F_u, respectiv în j și puterile din P,T. Termenul monic este implicit. Sunt exact 840 de biți, fără tabel de grade. read_compact citește numai octeții, testează cele opt constante la fiecare u activ și emite formatul sortat h=9. Calea inversă citește numai h=9, recompune h=6 prin produs dual și dezvoltă fracțiile până la cele 70 de momente.

**VERIFIED local.** [Rezultate](receipt.json) pe toate rangurile 0…35, 8+8+8+8+3, toate cele șapte multiplicități simultan, prefix zero cu puncte reale și umplere, reziduuri Lagrange, exemple reponderate și perechea din [tag_witness](../receipts/tag_witness.json). Cele 84 de cazuri au trecut prin ambele inverse, comparate cu produse independente din poziții numai în test. Hash SHA-256 al concatenării pachetelor intermediare și finale în ordinea testului este e388c55de22603884c4839f592c4c78886018bc5fcfa93ba9d222d4a74586d67.

**Limita.** Matricea H⁻¹ densă singură poate ocupa 14.700 de biți. Codul păstrează și coloane, relații, coeficienți ai straturilor și indici clasici. Numărul de teste este o limită pe execuția de referință. Nu este o limită de număr de porți pentru control în superpoziție. Nu am proiectat suprascrierea coerentă în 36 de fire, calculele gcd, CRT, pivoții, rutarea și refacerea istoricului.

## 3. Plierea fără Taylor și relația cu momentele mixte

Pentru o pliere W=X(X+η), notez l=D(x), h=D(x+η), a=T(x)h, b=T(x+η)l. [thin.cpp](../chair/thin.cpp) interpolează din cele 35 de noduri publice D_nou=lh și două canale (a+b)/η, (xa+(x+η)b)/η. Dintr-un termen r/(X+s) obținem

    (1/(x+s)+1/(x+η+s))/η = 1/(W+s(s+η)),
    (x/(x+s)+(x+η)/(x+η+s))/η = s/(W+s(s+η)).

Rezultă canalele cu greutăți r și sr. Egalitățile se înmulțesc întâi cu numitorii ca identități polinomiale. Nodurile publice pot coincide cu rădăcini. Nu se împarte prin D(x). Gradul noului numitor este 35 cu termen monic cunoscut, al fiecărui canal cel mult 34. Interpolarea cu 35 de noduri este suficientă. Produsele polinoamelor aditive anterioare formează o bază monică de grade 0…7, iar schimbarea către Xᵃ e triunghiulară și fixă.

**Legătura exactă cu §2.** Fie F(Z)=Z^(35−k)∏ₓ(Z+yₓ) numitorul cu toate multiplicitățile, inclusiv umplerea. După conversia de bază rezultă opt polinoame Jₐ cu

    Jₐ/F = Σₓ gₓ xᵃ/(Z+yₓ) = Σ_{b≥0} L_{a,b} Z^(−1−b),    0≤a<8.
    C = gcd(F,J₀,…,J₇),        G₁ = F/C,
    r_a = (Jₐ/C) · (G₁′)⁻¹ mod G₁.

Ultimele două egalități elimină toate multiplicitățile deodată. Pe fiecare fibră reală de m≤8 puncte, Vandermonde pe primele m puteri arată că vectorul celor opt reziduuri nu poate fi nul. Prin urmare gcd-ul comun scoate exact multiplicitatea din F minus unu, iar pe o fibră pur artificială scoate totul. La k=0 rezultă G₁=1 și nu execut inversarea. Pentru a reconstrui și dimensiunile reale din r_a se pot folosi coloanele de la §2, obținând toate puterile suplimentare prin X⁸=X+Z. Alternativ, se citesc canalele prin Hasse și gcd-ul local din [pencil.cpp](../chair/pencil.cpp). [thin_check](check.py) verifică relația gcd și toate reziduurile folosind canale construite independent din puncte numai în test.

**Costuri care nu trebuie adunate.**

- [Cele trei plieri](../receipts/thin.json) folosesc 35·(3+5+9)=595 produse izolate, echivalentul proiectat de 24.990 T pentru evaluarea directă la 42 T/produs. Ambele porturi de intrare, cu N și cu N_M, au trecut pe 116.993 de rânduri fiecare, inclusiv recompoziția clasică. Returul este o altă operație. Prețul ei în porți rămâne necunoscut. Nouă tablouri dense de 35×12 ar ocupa 3.780 de biți. Testele Hasse, normalizarea, multiplicarea de polinoame la întoarcere și rutarea nu sunt incluse.
- [sites.py](../chair/sites.py) calculează succesiv cele 35 de triple ale primei plieri și le șterge imediat. [4.410 T, Q=876 și 1.260 HMR](../receipts/sites.json) includ calculul și recuperarea temporarelor pentru această probă. Triplele consumă toate cele 36 de fire disponibile. Nu a fost plătit un consumator care să acumuleze plierea următoare. Cele 105 produse fac parte din cele 595.
- [locator9.py](../chair/locator9.py) a realizat o operație completă diferită. Pentru un nod y, F(y)=∏_{v∈GF(8)}D(ρ(y)+v). Două utilizări ale unui cuvânt împrumutat anulează contribuția lui inițială. Interpolarea adună coeficienții submonici în N. [16.170 T pe sens](../receipts/locator9.json), Q=876, 2.940 HMR pe sens, 116.993 intrări. Ieșirea este (D,N XOR F), fără un F disponibil separat. Nu se poate folosi ca (F,N) sau (F,P,T).
- [Plierea Neon](../neon_joint/REPORT.md) justifică ordinul 7 la ambele componente. La m=8 într-o fibră nenulă, locatorul tradus este V⁸+V, iar umplerea în grupa zero se poate recupera prin împărțire exactă. Numai plierile din modelul ales dau 4.725 produse, 198.450 T pe sens proiectat. Înlocuirea lor prin cele 595 de produse privește două implementări aritmetice, fără o economie verificată pe circuitul complet. Reprezentarea densă de 1.257 biți pentru forma nesortată directă este un exemplu de stocare, nu o limită de informație. §2.4 folosește din nou structura în două subcorpuri.

**Despre Gemini Dual.** [Receipt-ul](../gemini_dual/receipt.json) separă 818 verificări pentru A, 434 pentru B, 32 pentru C. Maximele 7.907 și 8.483 produse estimate pentru A la dus și retur spre 35 de momente sunt maxime observate separat. Nu constituie un plafon dovedit pe toate partițiile sau costul unei anumite probe dus–întors. B a fost măsurat pe 128 dintre cele 512 probe ponderate. A pornește cu S,D și baza (F,P), B cu N,D și baza, iar C are doar S_low și baza. Rezultatul de la §2 construiește relațiile necesare din S, dar plătește prin eliminarea densă. În formularea bazei din teorema 5 trebuie păstrată relația G₁ însăși. Reducerea întregului generator de indice zero modulo G₁ ar da zero. Pentru K[X]/D cu umplere, proiecția simplă poate păstra o parte nilpotentă. Puterea 64 o elimină la proiecțiile în subcorpuri. Direct la Y=X⁸+X, y⁶⁴ nu este mereu y. Am separat umplerea înaintea algebrei reduse.

## 4. Trei limite de reprezentare

### 4.1 Verificare critică a demonstrației Gemini Projection

**Verdict favorabil pentru cele două praguri cerute**, la o singură aplicație afină fixă. Pe fibra a 35 de prefixe u distincte nenule din GF(64), vᵢ∈GF(64) dau exact 2²¹⁰ locatori diferiți. Toți au rang 35 și admit N=1. La o codare afină de 210 biți injectivitatea ar impune o bijecție pe această fibră. Fiecare caracter binar nenul al ieșirii ar trebui să fie echilibrat pe ea.

Scriu B=GF(64). Un caracter al coeficienților este urma absolută a unei forme Σ cⱼDⱼ. Înaintea urmei B→GF(2), coeficientul lui v₁…v₃₅ este Tr_{K/B}(c₀). Dacă e nenul, scriu forma multiafină v₁Q+R. Suma caracterului împărțită la 64 este suma semnelor pe Q=0. Numărul acelor zerouri este impar. Într-adevăr, pentru Q=v₂A+C, doar A≠0 contribuie impar după însumarea în v₂. Numărul total de alegeri rămase este par până la cazul liniar, care are o soluție. Inducția folosește exact coeficientul maxim nenul. Suma nu poate fi zero. Deci toate rândurile aplicației anulează direcțiile constante din B. O constantă afină schimbă cel mult semnul.

Am refăcut independent cei doi locatori de grad 35 din [obstruction_suite.py](../gemini_projection/obstruction_suite.py) folosind rădăcinile quinticelor și apoi cele șapte rădăcini ale unității. [Martorul efectiv](receipt.json) are 70 de puncte distincte nenule, aceleași proiecții, diferența constantă 70∈B* și SHA-256 6569afacc2e1e6ab1c195e0b01ba17699bfe3f7192792e9d1d3670175b6bf131. Coincide cu [recipisa Gemini](../gemini_projection/receipt.json). Fibra pe care se forțează echilibrarea și cea a martorului pot fi diferite, fiindcă L este fix. Argumentul nu acoperă alegerea unei alte matrici L în funcție de F.

La ieșire comună, pe un D fix de grad plin, fiecare diferență în N se poate realiza prin două valori valide. Se evită cel mult 70 de hiperplane proprii peste K, iar 70<4096. Deci rangul pe N este 420. Trecerea la cât prin imaginea acestei părți lasă cel mult 210 biți pentru D. La două suporturi diferite, aceleași 70 de excluderi, câte 35 pe fiecare, permit realizarea diferenței în N cerute de egalitatea în cât. Rezultă rang minim **cel puțin 211 pentru L(D), respectiv 631 pentru L(D,N)**. Nu rezultă 247 sau 667, pragurile care ar exclude inclusiv cele 36 de fire auxiliare. Nici 414 nu a fost stabilit la gradul 35.

**Extensie.** Argumentul cu hiperplane se păstrează dacă înlocuim N cu N_M, cu S_low sau cu cele 35 de cuvinte submonice din U de la §5. În primele cazuri, la D fix, corespondența cu reziduurile este liniară inversabilă. Pentru U monic la rang 35, valorile U(x)=1/√gₓ sunt arbitrare nenule. Interpolarea cu termen monic fix este afină bijectivă între valorile în puncte și coeficienții submonici. Mulțimea interzisă rămâne o reuniune de 35 de hiperplane.

### 4.2 Un rezultat mai puternic pentru momentele brute

**Teoremă.** Pentru orice Δ nenul din K⁷⁰ există două intrări legitime cu S+S*=Δ, fiecare de rang 35, cu **aceleași prefixe h=6 și h=9**, toate cele 35 de prefixe h=6 fiind distincte și nenule. În particular orice rezumat afin fix al momentelor, pus alături de aceste prefixe sau de F, trebuie să aibă rang binar **840**. Aceasta se aplică și după orice schimbare liniară inversabilă, inclusiv cele 70 de momente mixte.

**Demonstrație.** Fie Λ(Xʲ)=Δⱼ pentru j<70. Aleg 35 de variabile aᵢ și cele 70 de noduri aᵢ, aᵢ+1. Deplasarea 1 aparține GF(8). Notez P produsul celor 70 de factori X+x. Pentru fiecare nod x, polinomul în variabilele aᵢ

    Bₓ = Λ(P(X)/(X+x))

este nenul formal. Pentru perechea i care conține x, cofactorul este

    (X+aᵢ+e) ∏_{j≠i} (X²+X+aⱼ²+aⱼ),    e∈{0,1}.

Substituția formală tⱼ←aⱼ²+aⱼ este injectivă prin monoamele dominante. Dacă Bₓ ar fi identic zero, extragerea coeficienților în aᵢ și tⱼ ar da Λ((X²+X)ʳ)=Λ(X(X²+X)ʳ)=0 pentru r=0…34. Aceste 70 de polinoame sunt monice de grade distincte 0…69. Contradicție.

Înmulțesc toți Bₓ cu factorii de evitare H(aᵢ), H(aᵢ)+H(aⱼ) pentru i<j, unde H(T)=T⁶⁴+T. Produsul este nenul formal. Gradul individual în fiecare aᵢ este cel mult

    2·1 + 68·2 + 35·64 = 2.378 < 4.096.

Prin interpolare succesivă pe K acesta are o evaluare nenulă. Rezultă 70 de noduri distincte, nenule și grupate în perechi cu aceleași prefixe. Aleg gₓ=Bₓ/P′(x) nenul. Formula Lagrange aplicată lui Λ dă Σₓgₓ xʲ=Δⱼ. Despart perechile între două intrări și iau eₓ=gₓ/x. Orice direcție nenulă din nucleul unei codări afine produce astfel o coliziune.

[raw_witness](check.py) verifică direct toate cele 70 de direcții canonice pe cuvinte și zece diferențe generale. Prin scalare, primele acoperă cele 840 de direcții canonice pe biți. Proba universală de mai sus este necesară, verificarea axelor nu ar fi suficientă. Nu exclud o rescriere neliniară, o aplicație aleasă după prefixe sau metadate care disting între două sufixe din aceeași fibră.

### 4.3 Două nuclee de ridicare la pătrat

Dacă A₀ și B₀ sunt soluțiile minimale cu g A₀(x)²=1 și g B₀(x)²=x, perechea determină X A₀²+B₀², dar nu selectează care dintre rădăcinile sale simple sunt reale. [Astra Joint §4](../astra_joint/REPORT.md) atinge exact binom(69,35) alegeri la k=35. Păstrarea literală a ambelor polinoame cere încă 66 biți în cazul extrem, peste 36 disponibili. Această limită diferă de cele afine de mai sus. Portul ancorat (B,V) și portul monic (S_low,U) păstrează numai câte un polinom de acest tip.

## 5. Ponderarea, U monic și completarea 62+8

Fie M=X⁸+X+c, c=3331, produsul celor patru pătratice ireductibile qᵢ=X²+X+bᵢ cu bᵢ=2048,2985,3246,3847. M nu are rădăcini în K. Pun Tⱼ=λ(M Xʲ). În particular la h=9 fiecare fibră are factor constant y+c. La h=6, factorul poate varia în interiorul părintelui.

### 5.1 De ce 35 de momente ponderate dau exact segmentul folosit de CRT

În [radical.cpp](../chair/radical.cpp), U este monic de grad 35, iar coeficienții submonici rezolvă H·u=(√S₂ⱼ+S₃₅₊ⱼ)ⱼ cu coloanele libere nule. Pe suport gU(x)²=1. Primele 35 de momente și U determină toate momentele inițiale prin

    S₃₅₊ⱼ = √S₂ⱼ + Σ_{i<35} Uᵢ Sᵢ₊ⱼ,      0≤j≤34.

**Legătură cu close.cpp.** Chiar după ce portul a fost schimbat de [radical.py](../chair/radical.py), putem reconstrui cele 62 de momente ponderate fără a citi etichetele de patru biți. Deoarece λ(M Xʲ U)²=λ(M²X²ʲ),

    T₃₅₊ⱼ = √(T₂ⱼ₊₈ + T₂ⱼ₊₁ + c T₂ⱼ) + Σ_{i<35} Uᵢ Tᵢ₊ⱼ,    j=0…26.

La toate cele 27 de actualizări, indicele maxim citit este strict mai mic decât ținta. La j=27, T₆₂ intră și sub radical. Aici se oprește argumentul triunghiular. [grow](algebra.py) a trecut pe toate cele 84 de intrări, inclusiv ambele rânduri din exemplul comun cu etichete distincte. O păstrare simultană a celor 62 de cuvinte cu U ar fi deja prea largă. Formula descrie accesul algebric, fără o sinteză a suprascrierii.

### 5.2 Cât de departe trebuie să fie două suporturi cu aceleași U și T_low

La U fix, două intrări cu T₀…T₃₄ egale au T₀…T₆₁ egale. Pe diferență, cele 70 de momente ΔS satisfac recurența lui M la toate cele 62 de poziții. În corpul de descompunere al lui M există deci o reprezentare unică

    ΔSⱼ = Σ_{M(θ)=0} c_θ θʲ,     j=0…69.

Rădăcinile sunt simple, deoarece M′=1. Aplicând prima identitate din §5.1 pe diferență și ridicând la pătrat, Vandermonde pe θ² dă c_θ² U(θ)²=c_θ. Așadar coeficientul este zero ori 1/U(θ)². Rădăcinile active vin în perechi conjugate. La U(θ)=0 soluția este zero.

**Legătura cu cei patru biți fizici.** Schimbarea transpusă CRT și matricea Gram din [radical.py](../chair/radical.py) trec de la funcționala de opt cuvinte la cele patru componente de urmă. În componenta activă, U(θ)√c_θ este 1. Este tocmai direcția nenulă din nucleul lui t↦t²+t, separată prin bitul constantei. Dacă U mod qᵢ=0 circuitul folosește identitatea. Numărul de perechi active este astfel greutatea Hamming w a diferenței dintre etichete.

Fie l mărimea diferenței simetrice a suporturilor reale. La U fix un punct comun are același g și se reduce. Reprezentarea prin l puncte reale și cea prin 2w puncte exterioare dau împreună 70 de momente nule pe l+2w puncte distincte. Pentru o coliziune netrivială rezultă

    l+2w ≥ 71.    La două ranguri 35, l este par, deci l+2w ≥ 72.
    În particular, la rang 35, |suport₁ ∩ suport₂| ≤ w−1.

La două ranguri cel mult 31 coliziunea este imposibilă chiar la w=4. Dacă un rang este ≤27, niciun alt rang permis nu poate produce coliziunea.

Construcția [tag_witness.py](../chair/tag_witness.py) atinge limita la rang plin. Pentru fiecare diferență cu greutate w folosește 72−2w rădăcini reale diferite, adaugă w pătratice și completează ambele suporturi cu aceleași w−1 puncte. Derivata polinomului de grad 72, normalizată și trecută prin radical, dă U. [Recipisa](../receipts/tag_witness.json) confirmă 240 de perechi ordonate, 480 de rânduri, inclusiv porțile la 7.528 T pe sens. Am verificat independent pentru perechea (0,1) că suporturile sunt disjuncte și că ΔS satisface chiar q₀ la toate cele 68 de ecuații posibile.

Concluzia exactă este că nicio funcție fixă numai a etichetei nu o poate scurta la trei biți. Cele 240 de perechi pot avea valori diferite ale lui (U,T_low). Nu rezultă că există 16 preimagini pentru același (U,T_low) sau că orice cod comun trebuie să aibă 844 de biți. Numai baza ieșirii are SHA separat în [radical.json](../receipts/radical.json). Cele patru etichete sunt vii și lasă 32 de fire curate, deci nu se poate lega direct o coadă care cere toate cele 36.

### 5.3 H, CRT și ponderile care se pot lăsa până la fază

Fie R=N/D. Partea polinomială a lui MR este E=Σ_{j=0}⁷ Sⱼ X^(7−j)+S₀. Partea strict proprie este N_M/D, cu N_M congruent cu ED modulo M. Transformarea S↔(S₀…S₇,T₀…T₆₁) este triunghiulară, executată la 6.076 CX pe sens, 0 T, Q=840 în [shift_moments.py](../chair/shift_moments.py). [close.cpp](../chair/close.cpp) combină condițiile la infinit cu cele patru resturi pătratice. [Cele 116.993 de rânduri](../receipts/close.json) au verificat pachetul brut de 840 biți și inversa. Cele două rânduri Padé, completările și alegerea gradelor rulează pe CPU.

[Astra CRT](../astra_crt/REPORT.md) stabilește exact că discrepanța brută hₜ coincide cu emisia proiectivă a seriei din [Astra H](../astra_h/REPORT.md). Pentru raportul curent C, pasul fără pivot este (C+hₜ)/z, iar pivotul dă (hₜ²/C+hₜ)/z. Se poate continua de la (h,E) prin cele patru valori proiective fără să se refacă rândurile Padé mari. Acest lucru nu calculează gratuit h din T. Doi locatori (X+208)³⁵+c cu c=3391,2528 și N=X+1 dau același E și aceeași înregistrare intercalată la 62, cu a₆₂=31, respectiv 32. Se păstrează h brut sau informația necesară pentru a inversa intercalarea. Un punct la infinit trebuie distins de zero.

[117 probe CRT](../astra_crt/receipt.json) au acoperit toate k și a₆₂. În modelul declarat, porțiunea de serie la 62 din planul Astra inițial costă 409.374 T pe sens. Cele patru resturi urmărite pe 62 de pași mai cer 176.824 T pe sens, deci subtotalul este 586.198 T înainte de tratarea controalelor, scală și reîmbinare. Nu extrapolez planul proiectiv nou la lungimea 62. Pachetul hibrid are 862 de biți înainte de aritmetica ce poate cere încă 30. Alternativa integrală cu 35 de pătratice cere 467.390 T pe sens pentru operațiile pe puncte, iar 875 de biți cu polii expliciți plus șase de contor depășesc lățimea. Împachetarea la repaus pe 842 nu dovedește acces reversibil la cost mic.

**O fuziune posibilă.** Dacă singurul consumator este faza, la ieșirea N_P,D pentru P produsul celor 35 de pătratice se poate păstra greutatea P(x) până la frunze. P este public și nenul peste K. Pe fiecare mască la poziția x se aplică transpusa înmulțirii cu P(x)⁻¹, apoi transformarea de bază. La întoarcere se inversează ambele. Aceasta rezultă din dualitatea produsului scalar binar și evită cerința de conversie N_P↔N_M estimată la 32.926 T pe sens. Spre deosebire de M, P nu este presupus constant într-o fibră. Nu se poate scala un întreg numărător local printr-un singur factor. [weighted.py](../chair/weighted.py) a testat efectiv varianta M, cu [593.948 CX clasice suplimentare](../receipts/weighted.json) pentru ambele sensuri și aceeași coadă. Extinderea la P este o identitate, fără reluare nouă a măștilor. Nici omisiunea conversiei nu face competitiv modelul de 467.390 T.

## 6. Comparație de circuite la h=6, inclusiv cazul zero

[Neon Tower](../neon_tower/REPORT.md) și [Astra Tower](../astra_tower/REPORT.md) folosesc aceeași bază, dar variantele compacte și ferestrele controlate au intrări diferite. Am comparat [testul Neon](../neon_tower/check.py) cu [testul Astra](../astra_tower/check.py) și [cele două](../neon_tower/receipt.json) [recipise](../astra_tower/receipt.json).

| Contract | Astra, T dus / întors | Neon, T dus / întors | Ce se poate compara |
|---|---:|---:|---|
| Pereche locală | 211 / 226, Q=876 | 174 / 168, Q=874 | Astra include recunoașterea unei ferestre interioare cu vecinii ei. Neon primește grupul deja selectat. |
| Toate ferestrele de grad brut doi, restul intact | 6.560 / 7.070, Q=876 | 7.976 / 7.772, Q=869 | Același contract pe 116.993 de rânduri. Astra costă cu 1.416 / 702 T mai puțin, Neon atinge un vârf cu 7 fire mai mic. |
| Triplă locală | 1.041 / 1.059, Q=876 | 698 / 682, Q=876 | Aceeași distincție privind selecția. Nu ambele prețuri includ predicatul ferestrei. |
| Toate ferestrele de grad brut trei | 33.467 / 34.061 | Necunoscut | La Astra intrarea are deja perechile transformate. Neon a compilat tripla izolată. |
| Grupuri cu cel mult trei puncte reale, inclusiv umplere lungă | 34.856 / 35.465 | Necunoscut pe același contract | La Astra grupurile mari rămân h=6. Nu este frontiera de fază. |
| Toate gradele, h=6↔frunze | Necunoscut pe acest port | 125.714 / 125.714, Q=869 | Neon acoperă registrul dens complet. |
| Toate gradele, h=6↔h=9 | Necunoscut pe acest port | 147.936 / 147.936, Q=876 | Include câte o transformare roll de 22.222 T. |

**Diferența exactă la zero.** Un zero local cu prefix exterior nenul este o poziție reală cu g≠0. În grupa p₆=0, poziția zero este umplere cu g=0, eventual repetată. Grupul brut include umplerea. Minimalitatea gradului real nu se deduce din coeficienții interiori nuli.

- La două poziții, Neon enumeră binom(64,2)+1=2.017 locatori, inclusiv (0,0). Pentru (0,x) probează atât primul reziduu nul cât și nenul. Sunt 6.049 instanțe cu regimurile de amplitudine. Astra distinge explicit și proveniența lui zero, deci binom(64,2)+63+1=2.080 configurații cu câte un vector de amplitudini. Nu este o contradicție în numărul de locatori.
- La trei poziții, Neon enumeră binom(64,3)+63+1=41.728 locatori. Pe fiecare (0,x,y) distinct alege **unul** dintre regimuri în funcție de paritatea indicelui. Astra adaugă și varianta de umplere pentru fiecare pereche nenulă distinctă, deci încă binom(63,2)=1.953, total 43.681. Nicio suită nu enumeră toate reziduurile. Circuitul compact Neon a mai trecut pe 90.542 de grupuri reale de grad brut trei.
- La trecerea comună Astra, șirul inițial de umplere se marchează prin prefixul temporar 63 și se lasă până la trei poziții la capăt. La Neon complet [pasul zero](../neon_tower/full_h6_h9.py) marchează coeficienții nuli inițiali din fiecare grup, inclusiv rădăcina locală zero reală. G rămâne viu. Un divizor nul între două rădăcini egale apare numai pentru zerouri de umplere, unde sursa este zero. Valoarea locală 63 rămasă se deduce după cele 62 de treceri nenule.

**Bugetul trecerii complete.** La Neon, 1.031+60.089+21.981+41.616+997=125.714 T pe sens. Cei 90 de biți economisiți prin împachetarea celor patru biți superiori se împart cu 34 de egalități păstrate. Rămân 92 liberi la plafonul 876. Variantele izolate rapide cu 43, respectiv 51 de auxiliare ar cere Q=883 și 891 la o frontieră complet ocupată. Trecerea densă pe perechi plătește deja 1.031+997 pentru împachetare și refacere. Fără acestea nucleul ei costă 5.948 / 5.744 T. Ar deveni interesant numai cu împachetarea partajată, fără a compara acest subtotal cu o trecere completă. Diferența măsurată între cele două programe dense pe perechi este 2.118 T dus–întors.

[Rezultatul Neon prin fază](../neon_tower/receipt.json) este 2·125.714+1.722+19.215=272.365 T, Q=876, 135.077 coeficienți HMR per probă. Are 102.400 ponderate și 40 dirijate cu zero erori. Nu se mai adaugă coada de 65.381 T. Dacă s-ar impune întâi h=9 prin roll invers și apoi coada R6, ar rezulta 2·147.936+65.381=361.253 T. Diferența față de traseul direct este **88.888 T**, deoarece sunt două traversări roll în fiecare sens pe acea compunere redundantă. Diferența de 44.444 T este doar cea dintre două cozi care pornesc de la porturi diferite, h=9 și frunze. Păstrarea împachetării între etape nu este taxată ca economie. Circuitul de fază cere 750 de fire de date la intrare și nu primește gratuit 34 de egalități suplimentare.

**Astra parțial.** Pe 94.262 dintre 102.400 de probe ponderate ieșirea coincide cu h=9. Celelalte 8.138 nu pot fi eliminate statistic. Primul exemplu este rândul 22, sloturile 8…11. La portul separat cu 17 perechi publice și un singleton, 2.788+3.247+20.937=26.972 T până la fază și retur este condiționat de un producător care rupe și grupele mari la limitele prescrise și distribuie numărătorii. Nu este o proprietate a frontierei dense h=6.

**Grup public, nu registru dens.** [Gemini Workspace](../gemini_workspace/receipt.json) a implementat la grad 35 un grup public de capacitate 35, cu prefix cunoscut ca limită de bloc, la 305.493 T pe sens și Q=876. Cele 256 de cazuri includ 136 de rânduri cu un singur grup de grad 35, 44 de martori și 76 de grupuri ponderate extinse. Varianta hibridă de 283.029 T pe sens la Q=868 păstrează grupa u=0 în formă polinomială, restul ca frunze. La r=8 sunt 30.126 T pe sens, Q=228 izolat. [Selecția din test](../gemini_workspace/check.py) extrage un singur grup din fiecare dintre cele 102.400 de probe și îl completează la opt poziții. Nu taxează selectarea și aplicarea la toate grupurile cuantice. Același raport dă o ridicare Half-GCD pe cuvinte la 494/512 intrări, cu un contraexemplu de rang 35 unde S₀…S₁₇=0, S₁₈=1. Cei 46.200 T proiectați pe ramura normală nu sunt un preț pentru H complet.

**Gemini Projection.** Cei [192 T pe sens](../gemini_projection/receipt.json) sunt pentru rescrierea exclusivă a locatorului de grad doi către forma gradată, 23 de fire suplimentare. Nu includ numărătorul și nici ieșirea sortată. La gradele 1…35, [referința pe cuvinte](../gemini_projection/gf64_transfer.py) recuperează 31.588 de grupuri în 2.138 de rânduri. Contorul AncillaBudget rezervă blocuri nominale. Indicii k, ramura pe mască, selecția lungimii variabile și înlocuirile de cuvinte sunt operații Python. Contabilitatea de 36 nu reprezintă o dovadă a vârfului tuturor controalelor unei rețele de porți.

## 7. Buget pe drumuri și prioritate

La Q=876 și zero erori, plafonul de lucru din [mandat](../BRIEF.md) și [R6](../../pair_council_06/RESULTS.md) este strict sub 317.236,432078 T pentru proba întreagă. Fiecare CCX, CCZ sau CSWAP contează o dată. Numerele de mai jos măsoară operațiile cunoscute pe drumuri distincte. Un spațiu rămas pozitiv este condiționat de existența tuturor etapelor lipsă și de Q≤876.

| Drum | Subtotal T în ambele sensuri, inclusiv faza | Ce rămâne la Q=876 |
|---|---:|---|
| S↔h=9 prin pencil sau §2, coada R6 | 65.381 | <251.855,432078 pentru întreg producătorul și inversa |
| S↔(T₀…T₆₁,E) prin CX, close, norme ponderate, coadă | 65.381 | <251.855,432078 pentru completare și transferuri, ambele sensuri |
| S↔(S_low,U), radical, continuare ponderată, coadă | 80.437 | <236.799,432078 pentru intrare, etichete și continuare. Patru biți sunt încă vii |
| S↔(S_low,D), fused, continuare ponderată, coadă | 79.189 | <238.047,432078 pentru producătorul portului și transferuri |
| H optimizat, norme clasice, coadă R6 | 1.572.049 | Depășire deja cu 1.254.812,567922 |
| H optimizat urmat de unit și coadă ponderată | 1.581.405 | Depășire deja cu 1.264.168,567922, fără transfer |
| H și h=6 necunoscute, Astra ≤3, completare lipsă, coadă | 135.702 | <181.534,432078, numai dacă există completarea pe pachetul mixt |
| H și h=6 necunoscute, Neon direct la frunze și fază | 272.365 | <44.871,432078 pentru S↔h=6 |
| Producător alternativ de perechi publice, Astra, fază | 26.972 | <290.264,432078 pentru **alt** producător |
| Un singur grup public de 35, Workspace, coadă | 676.367 | Depășire pe acel program local, fără generalizare la tot registrul |

**H măsurat.** [Astra H](../astra_h/receipt.json) costă 780.350 T pe sens la (N,D), respectiv 786.524 la (S_low,D). [series7.py](../chair/series7.py) folosește un punct la infinit pentru clasa lungă, normalizează formele proporționale și le reunește numai peste operații comutative. Testează tensorii și coeficienții HMR. [Rezultatul](../receipts/series7.json) are 694.150 CCX și 59.184 CSWAP, adică 753.334 T pe sens, 69.930 HMR și Q=876. Cele 11.947 produse principale devin 11.638, ceea ce explică 12.978 din cele 27.016 T economisite pe sens. Diferența rămasă, 14.038 T, vine din schimbarea prețului controalelor prin HMR. Nu se atribuie toate cele 54.032 T dus–întors interpolării. Chiar cei 488.796 T pe sens numai pentru produse depășesc bugetul ambelor sensuri.

[combine.py](../chair/combine.py) conectează porturile prin inversarea statică a ordinii lui N, verifică valorile și amprentele, apoi apelează normele clasice și își reia porțile la h=9. Între H direct, H invers și coadă sunt 18.968.678.400 coeficienți HMR verificați în lotul ponderat. [combined.json](../receipts/combined.json), [phase.json](../receipts/phase.json) și [weighted.json](../receipts/weighted.json) au aceleași cohorte și același jurnal de coadă. Primele două au același hash h=9 comun, cel ponderat diferă conform greutăților. Aceleași 102.400 de probe ponderate nu se însumează între verificări.

**Adaptorii disponibili.** [unit.py](../chair/unit.py) la (N,D) și [shift_moments.py](../chair/shift_moments.py) la (S_low,D) costă fiecare 4.678 T pe sens, Q=872, 824 HMR. Acestea sunt operații alternative de ponderare, fără separarea fibrelor. [fused.py](../chair/fused.py) transformă direct (S_low,D) în (N_M,D) la 6.904 T pe sens, Q=872, 824 HMR. [Diferența măsurată](../receipts/fused.json) este 7.896 T în ambele sensuri față de 2·(6.174+4.678), pe aceleași intrări și ieșiri. Dacă H livrează deja N,D, unicul pas unit este mai ieftin decât conversia la S_low și apoi fused. Niciunul dintre aceste prețuri nu include obținerea lui D. O aplicare de [radical](../receipts/radical.json) costă 7.428 CCX + 100 CSWAP și 1.936 HMR pe sens. Patru biți de ieșire însoțesc cele 840 de date.

**Prioritate experimentală.** Prima țintă ar fi producerea în spațiu mic a primei dependențe G₁ și a unei singure relații R₁ folosind proiecția ocupată [locator9](../chair/locator9.py) sau operatorul de deplasare. Pe 35 de prefixe distincte, R₁ este relația X+P(Z) și trebuie să producă exact cele 35 de sufixe. Pe 8+8+8+8+3 trebuie să lase suficiente date pentru toate cele opt niveluri. Testul de trecere cere 840 de biți de intrare și cel mult 36 de fire curate, o scriere care păstrează informația de tangentă, un retur cu toate auxiliarele refăcute și semne independente plătite. Nu acord credit pentru păstrarea unei copii a intrării. Argumentul din §4.2 exclude ca restul, după scrierea prefixelor, să fie pur și simplu o selecție liniară fixă din S.

## 8. Reproducere și domeniu

Comanda de mai jos reface numai [testele independente](check.py) ale sintezei. Nu reexecută circuitele celorlalți și nu scrie în directoarele lor.

    $env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\synthesis'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py

Ultima rulare a durat 16,047 s sub guard, RSS maxim 25.403.392 octeți. Valorile de timp și RSS pot varia. Testul reface 84 de trasee, verifică legătura cu canalele polinomiale, extensia la 62, martorul de grad 35, cele 80 de diferențe de momente și concordanța aritmetică dintre recipisele enumerate în [receipt.json](receipt.json). Verificarea contra martorilor propriului test este separată de măsurătorile publicate în documentele locale citate. Toate intrările în calcule pornesc din S unde se revendică transformarea directă. Pozițiile etalon sunt folosite exclusiv la construcția și verificarea probelor. Nu am rulat GPU, KMB sau verificatorul oficial. Sinteza nu acordă o nouă certificare.

