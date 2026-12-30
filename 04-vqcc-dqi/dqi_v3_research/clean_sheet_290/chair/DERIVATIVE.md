# O familie cu derivată unitară și fără rădăcini false

**VERIFIED, algebră pe corpul instanței.** Ideea este să mutăm selecția punctelor într-un test liniar în coeficienții unui polinom necunoscut. Pentru fiecare suport admis există o alegere care funcționează. Nu am un circuit ieftin și reversibil care să o găsească din sindrom.

## 1. De la momente la un test liniar

Fie F corpul de ordin 4096, U un suport de k≤35 puncte distincte nenule, gₓ=xeₓ și Sᵢ=Σₓgₓxⁱ pentru 0≤i<70. Punem

    D(X) = ∏_{x∈U} (X+x)
    N(X) = Σ_{x∈U} gₓ D(X)/(X+x).

Seria la infinit a lui N/D are coeficienții Sᵢ în fața lui X^(−i−1). Este identitatea de fracții simple. Pentru context, [Vandermonde și momente](https://www-users.cse.umn.edu/~boley/publications/papers/Winnipeg.pdf#page=1) și [idempotenții rădăcinilor simple](https://arxiv.org/pdf/1609.05720) explică reprezentările folosite.

Fie L,W de grad <k cu L(x)=√x și W(x)=gₓ pe U. Pentru k=0 alegem L=W=0. Atunci

    Z(X) = X + L(X)² = D(X) C(X),     Z′(X)=1.

D divide Z, iar Z nu are rădăcini multiple. Pentru un punct public a, egalitatea L(a)=√a este afină în cei 35 de coeficienți rezervați lui L. Dacă acesta ar fi singurul test necesar, W(a)/a ar furniza liniar amplitudinea.

**VERIFIED, contraexemplu.** În subgrupul de ordin 65 generat de 99=2⁶³, alegem oricare 35 de puncte și eₓ=1/x. Rezultă L=X³³ și W=1, deoarece x⁶⁶=x. Orice două suporturi distincte din familie pot fi distinse printr-o mască pe diferența lor simetrică. Aceleași două polinoame apar pentru C(65,35)=3.009.106.305.270.645.216 suporturi. Dacă păstrăm fizic L și W în 840 de fire fixe și vrem o codificare independentă de mască pentru toate suporturile, trebuie să adăugăm cel puțin 62 de biți. Limita 902 este specifică acestei opțiuni.

## 2. Două moduri de a evita eroarea

**VERIFIED, primul mod.** Un numărător mai lung elimină contribuția rădăcinilor false. Definim

    H(X) = partea polinomială a lui Z(X) Σ_{i=0..69} Sᵢ X^(−i−1) = C(X) N(X).

Deoarece gradul lui Z este cel mult 68, termenii lipsă din serie nu contribuie. Pe U avem C(x)D′(x)=1, deci H(x)=gₓ. În orice altă rădăcină a lui Z avem C(x)=0. Formula este echivalentă cu o identitate Bézout modulo D și nu justifică prin ea însăși un preț mai mic.

[Implementarea](unit_derivative.cpp) calculează H prin trei formule. Pe lângă produsul CN și convoluția de mai sus, separăm paritățile indicilor, în spiritul [secțiunilor seriilor în caracteristică pozitivă](https://arxiv.org/pdf/1602.00545). Pentru a≥0 punem

    Eₐ = Σ_{a<j<k} Lⱼ √S_{2(j−a)−1}
    Oₐ = Σ_{a<j<k} Lⱼ √S_{2(j−a)−2}
    H  = S₀ + E(X)² + X O(X)².

Păstrarea densă simultană a lui L și H costă până la (35+68)×12=1.236 biți, fără memorie temporară.

**VERIFIED, al doilea mod.** Păstrăm W de grad <35 și înlocuim L printr-un polinom de grad ≤35,

    Lₜ = L + tD,       Zₜ = X + Lₜ² = D(C+t²D).

Pentru fiecare a nenul din afara lui U există exact un t interzis, (√a+L(a))/D(a). Sunt 4.095−k puncte în afara suportului și 4.096 opțiuni. Rămân cel puțin k+1 alegeri admisibile. Pentru orice alegere admisibilă, rădăcinile nenule ale lui Zₜ sunt exact U. Originea nu este o poziție în instanță. Cum W nu se schimbă, o frontieră cu (Lₜ,W) ocupă 36×12+35×12=852 de biți. Lista de poziții nu trebuie memorată în paralel. Odată obținută perechea, nu mai este nevoie să știm t sau k ca să evaluăm faza.

**VERIFIED, limita alegerii fixe.** Niciun t universal nu merge. Pentru t=0 avem familia de ordin 65. Pentru t nenul și un suport format dintr-un singur a nenul diferit de t⁻² obținem Zₜ=(X+a)(1+t²(X+a)). A doua rădăcină a+t⁻² este nenulă, iar W este constant nenul. O listă fixă de încercări nu oferă în sine o alegere coerentă.

## 3. Ce s-a măsurat

**VERIFIED.** [Protocol Python](measure.py) și [rezultate](../receipts/unit_derivative.json). Am folosit 102.400 de probe din distribuția cerută, 144 suplimentare cu toate greutățile și două exemple din subgrup. Compararea directă în toate cele 4.095 de puncte a fost activată pentru 400 de probe ponderate și pentru cele dirijate. Pe toate celelalte, gcd cu X⁴⁰⁹⁶+X izolează rădăcinile raționale, iar evaluarea pe suport și identitățile polinomiale verifică vectorul întreg, deci și faza pentru orice mască.

- Cu t=0, 64.394 de suporturi ponderate au rădăcini nenule străine. W este greșit în cel puțin un punct pentru 64.383 de probe.
- H=C N are zero nepotriviri. Alegerea clasică a primului t valid a reușit în fiecare probă. În 38 de cazuri toate valorile binare de la 0 la 15 au eșuat. Cel mai mare prim t valid observat a fost 22.
- Pe cele 400 de probe ponderate verificate exhaustiv, numărul de alegeri admisibile a variat între 1.455 și 1.582, cu media 1.519,9775. Acesta este un rezultat de eșantionare. Limita universală demonstrată mai sus rămâne k+1.

**PROJECTED.** Pentru varianta incorectă cu W și t=0, media probabilității de semn greșit pe aceste suporturi, peste măști uniforme, este 64.383/(2×102.400). Orice diferență nenulă de vector este detectată de jumătate dintre măști. Varianta se respinge.

Nu am transformat alegerea lui t, obținerea lui W, restabilirea lui S sau memoria temporară în porți. Nu există un test HMR sau un scor pentru acest concept algebric. Un parcurs clasic prin toți t, cu ieșire la primul succes, nu poate fi introdus gratuit în circuit.
