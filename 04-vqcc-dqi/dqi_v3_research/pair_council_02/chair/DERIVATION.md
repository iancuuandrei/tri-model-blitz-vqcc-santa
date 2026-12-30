# Extragerea reversibilă a perechilor din momente

Folosesc corpul F cu 4.096 de elemente dat de modulul 0x1053. Poziția x este un element nenul în baza puterilor lui 2, ordonat după întregul pe 12 biți. Valoarea asociată este g=xe. Un schimb Eᵣ conservă primele 2r−2 momente și schimbă ultimele două cu cea mai mică pereche (x,g) dacă suportul are r puncte. La un suport mai mic, ieșirea este (0,0). Contribuția extrasă se scade din prefix printr-o operație separată. Contractul de ansamblu este [cel al rundei precedente](../../clean_sheet_290/chair/EXCHANGE.md).

**VERIFIED, domeniu.** Am implementat E₁, E₂, E₃ și inversele la nivel de porți. E₄ este o identitate algebrică și o referință de test. Niciun cost al acesteia nu intră în subtotalul de porți. Toate identitățile de mai jos sunt derivate pentru această instanță. Nu presupunem prioritate în literatură.

## 1. Înmulțirea și împărțirea în loc

[Circuitul binar](boolean.py) folosește porțile X, CX, CCX, SWAP, CSWAP, HMR și corecții Z sau CZ condiționate de bitul clasic măsurat. Identitatea m(v+plată)=0 este verificată pe fiecare fir înainte de refolosire. Nu se folosește măsurarea pentru a lua decizii despre suport. Porțile de cost nenul sunt necondiționate clasic. Un singur bit clasic de măsurare este suficient pentru această parte.

**VERIFIED.** Pentru o împărțire cu numitor a și valoare v, folosim inversul totalizat h=a⁴⁰⁹⁴. Dacă un schimb activ întâlnește a=0, avem demonstrat v=0. Pentru un XOR într-o destinație separată putem admite un numărător arbitrar la a=0. Codul separă cele două operații.

În [programul cu norme păstrate](retain.py) scriem F ca extensie pătratică a subcorpului de ordin 64. În coordonate α+βc cu c⁶⁴=c+1, norma este n=α²+αβ+(c²+c)β². Evaluăm apoi inversul w al lui n prin subcorpul de ordin 8. Normele sunt în baza proprie fiecărei extensii. Am verificat toate cele 4.096 de intrări și fiecare transformare de coeficienți.

| Pas | VERIFIED T | Date vii după pas |
|---|---:|---|
| Formăm n | 15 | n pe 6 fire |
| Norma mică, inversul ei și w | 6+3+12 | n și w pe 12 fire după ștergerea nivelului mic |
| h=a⁶⁴w | 30 | n,w,h pe 24 de fire |
| Transferul fiecărui cuvânt | 42 | 12 fire de lucru refolosite |
| Plata lui h, refacerea normei mici și ștergerea lui w,n | 6+3 | zero fire temporare |

Totalul pentru b cuvinte cu divizor comun este 75+42b. Împărțirea sau înmulțirea se face calculând întâi produsul într-un cuvânt liber. După schimb, vechiul cuvânt se plătește cu celălalt factor, a sau h. Pentru controlul cuantic adăugăm un CSWAP pe fiecare din cei 12 biți ai transferului și două schimburi controlate a↔h în jurul plății. Dacă transferul e inactiv, valoarea de șters este produsul inițial. Dacă e activ, factorul invers reconstituie vechea dată. Costul suplimentar este 36 T. Primul exemplu cu lanț de puteri folosea 378 T pentru un singur cuvânt. Am schimbat durata de viață a intermediarilor și am refolosit înmulțiri cunoscute.

Pentru **E₁**, intrarea este (g,gx), iar ieșirea este (x,g). Folosim un transfer și o permutare fixă. Cazul (0,0) rămâne (0,0). Costul este 117 T pe sens.

## 2. Schimbul E₂

**VERIFIED.** [Programul](two.py) are un singur bit persistent f=[S₀=0]. Dacă f=1, schimbăm S₀ cu S₁ și numim primele două cuvinte d,q. Altfel d=S₀ și q=S₁. Prin împărțirea grupată și două operații liniare sau biliniare pregătim

    t=q/d,   R=S₂/d+t²,   U=S₃/d+t(S₂/d).

În cazul vid d=0 și toate numărătoarele sunt zero. Pentru două puncte reale a<b, de valori g,h, notăm u=a+b și y=(a+t)/u.

- Pentru f=0, d=g+h, t=(ga+hb)/d și y=h/d. Prin dezvoltare obținem R=u²y(y+1) și U=uR. Produsul gh și u sunt nenule, deci R≠0. Pentru un singur punct, t este acel punct și R=U=0.
- Pentru f=1 și două puncte, g=h, d=gu, t=0, R=u și U=u²+ab. În particular y=a/u.

În primul caz înlocuim U cu U/R. În al doilea schimbăm R și U. Adunăm u² în R doar când f=1. Împărțim apoi R la u². Obținem în ambele cazuri (z,u), unde z=y²+y. În cazurile cu umplere ambele sunt zero.

### Alegerea ordinii

Folosim permutarea binară liniară L(y)=y²+y+c·bit₀(y), cu c=2048 de urmă unu. Nucleul lui y²+y este {0,1}, iar imaginea are urmă zero. Prin urmare L este inversabilă. Pentru z de urmă zero, L⁻¹(z) este unica soluție cu bitul inferior nul.

Cele două valori candidate ale poziției diferă prin u. La cel mai semnificativ bit nenul al lui u, poziția mai mică are bitul zero. Construim c₀=t+u·(y fără bitul inferior). Calculăm printr-un lanț de produse dacă toți biții superiori ai lui u sunt nuli. Aceste indicatoare permit adunarea bitului corespunzător din c₀ la bitul inferior al lui y. Produsul care generează c₀ ignoră chiar bitul suprascris, deci și plata HMR rămâne valabilă. Când u=0, alegem y=1 pentru un singur punct și y=0 pentru suportul vid.

### Amplitudinea și umplerea

Calculăm B=uy și îl translatăm prin t numai dacă B≠0. Pentru două puncte reale, B este nenul înainte și după translație. Pentru umplere B rămâne zero. Putem astfel anula indicatorul cu același test de zero pe rezultat. Acum B este a.

Pentru f=0 obținem g=d(1+y). Pentru f=1, împărțim mai întâi y la a și obținem g=dy/a. În ramura vidă se folosește 0/0=0. Pentru un singleton, y=1 dă corect valoarea de umplere zero. În final refacem q și ordinea prefixului, apoi ștergem f. Inversa trece prin aceleași identități în ordine inversă și își plătește propriile măsurători.

**VERIFIED.** [Programul inițial](../receipts/e2_powers.json) a costat 2.678 T pe sens. [Cel cu norme păstrate](../receipts/e2.json) a costat 1.112 T pe sens, inclusiv 108 CSWAP, cu 387 HMR. Izolat pe tabloul necomprimat atinge 877 de qubiți. Am verificat 102.400 de reziduuri din lotul ponderat, 40 de cazuri comune și 15.358 de probe dirijate cu toate valorile de umplere, anulări ale lui S₀ sau S₁ și toate pozițiile posibile ale bitului de comparație. Numerele de probe se referă la rânduri de test, fără pretenția că toate sunt distincte.

## 3. Schimbul E₃

**VERIFIED.** [Identitățile](three.py) folosesc șase momente (A,B,C,D,E,F). Construim H cu rânduri (A,B,C), (B,C,D), (C,D,E). Determinantul este A(CE+D²)+EB²+C³. Dacă rămân exact trei puncte, factorizarea Vandermonde îl face nenul. În cazul deficient, coloana (D,E,F) este în imaginea lui H, deci adjuncta aplicată acelei coloane dă zero. Astfel toți cei trei numărători pot fi împărțiți simultan cu invers totalizat la zero.

Rezultatul este (f,e,d), cu locatorul X³+dX²+eX+f. Înlocuind X cu Y+d obținem Y³+pY+q, unde p=e+d² și q=f+de. Pentru trei puncte distincte q≠0, deoarece altfel două rădăcini ar coincide. Pentru umplere p=q=0.

### Rădăcinile fără căutare în toate punctele

Punem ρ=1+L⁻¹(p³/q²) și Z=qρ. Pentru cubica scindată există t,u cu tu=p și t³+u³=q. Într-adevăr, transformarea Fourier pe trei elemente cu ω³=1, ω≠1, scrie rădăcinile translate ca t+u, ωt+ω²u, ω²t+ωu. Înmulțirea factorilor dă identitățile de mai sus. Prin urmare t³,u³ sunt rădăcinile lui Z²+qZ+p³. Rezultă că p³/q² are urmă zero și că Z ales este un cub. Alegerea ρ cu bit inferior unu evită rădăcina zero când p=0 și q≠0.

Cu η=2⁴⁵⁵ de ordin 9 și ω=η³, orice cub nenul Z are Z⁴⁵⁵=ωʲ pentru j din {0,1,2}. Definim o permutare afină binară C care trimite ωʲ în η⁻ʲ. Cele trei puncte sunt distincte, la fel și imaginile lor, deci putem extinde această corespondență la o permutare afină. Folosim

    t = Z¹⁵² C(Z⁴⁵⁵),    u = p/t.

Corectitudinea urmează din 3×152=456. În cazul nul t=u=0. Pentru produsul Z⁴⁵⁵ folosim (Z⁷)⁶⁵, iar Z¹⁵²=(Z³)⁸ Z¹²⁸. Programul verifică toate cele 1.366 de cuburi incluzând zero. Combinăm d,t,u în loc prin transformarea Fourier și luăm minimul cu două comparații. Copiem rezultatul x, restaurăm cele trei rădăcini și inversăm transformarea. Obținem amplitudinea prin

    g = (C + (x+d) B + (e+x(x+d)) A) / (x²+e).

Aici litera C din numărător reprezintă momentul S₂. Numitorul este derivata locatorului. Pentru umplere folosim un XOR cu inversul zero într-o destinație distinctă. Acest detaliu este necesar deoarece S₂ nu trebuie să se anuleze la greutate mai mică.

### Restaurarea ultimelor două momente

Scădem temporar contribuția perechii selectate din A,B,C,D. Reziduul are cel mult două puncte. Pentru aceste patru valori notăm Δ=AC+B² și m=[Δ=0]. Folosim recurența cu coeficienții

    l = (AD+BC+mB)/(Δ+mA),    p₂ = (BD+C²)/(Δ+mA).

Pentru două puncte Δ≠0. Pentru unul, Δ=0, A≠0, AD+BC=BD+C²=0, deci l=B/A și p₂=0. Cazul vid este nul. Rezultă momentele E′=lD+p₂C și F′=lE′+p₂D. Restabilim prefixul, apoi adunăm gx⁴ și gx⁵ în cele două rezultate.

În [implementarea cu porți](cubic.py), pe dus scriem x,g în două cuvinte temporare, le schimbăm cu ultimele două intrări, apoi anulăm vechile intrări cu formula de restaurare. La retur ordinea este inversată. Ambele sensuri trebuie să plătească ambele formule. Prefixele au aceeași valoare la ieșire și la intrare.

**VERIFIED.** [Registrul E₃](../receipts/e3.json) dă 4.245 T pe sens. Locatorul costă 1.083, minimul 1.154, amplitudinea 243, curățarea locatorului 705 și restaurarea 1.060. Cele 1.048 de măsurători per sens au fost verificate pe 110.628 de cazuri, incluzând subgrupuri cu p=0 și minor principal anterior nul. Nu există un salt de două poziții presupus universal.

## 4. O identitate pentru E₄

**VERIFIED pentru valori.** Factorizăm conceptual X⁴+dX³+eX²+fX+h în (X²+uX+v)(X²+wX+t). Pentru o partiție a patru rădăcini distincte în două perechi, notăm β=uw și z=e+β=v+t. Avem u+w=d, f=uz+dv și vt=h. Din (f+uz)(f+wz)=d²h obținem

    β³ + (e²+df)β + dfe+f²+d²h = 0.

Cele trei grupări ale punctelor dau trei valori β nenule și distincte. Diferența dintre două produse este produsul a două diferențe nenule de puncte. Aplicăm rutina cubică, apoi rezolvăm X²+dX+β pentru u,w. Dacă d≠0, v=(f+uz)/d. Dacă d=0, u=w și alegem orice rădăcină a lui X²+zX+h, deoarece ordinea perechilor nu contează. În acest caz z≠0 pe suportul complet, altfel cei doi factori ar fi identici. Mai rămân două ecuații pătratice. Din cele patru puncte alegem minimul. Eticheta se obține aplicând funcționala de momente lui D(X)/(X+x) și împărțind la derivata în x.

[Referința](four.py) verifică și toate rădăcinile, plus cele două momente restaurate, pe [107.558 de probe](../receipts/e4_algebra.json). Dintre ele, 5.118 au primii trei termeni nuli. Inversa referinței folosește cel mai mare bloc Hankel principal nesingular de ordin cel mult trei, fără a presupune că blocurile mai mici sunt toate nesingulare. Lipsesc sinteza reversibilă, prețul în porți, lățimea și testul de fază. Calculul dens al determinanților este doar o metodă de verificare.
