<!-- SPDX-License-Identifier: Apache-2.0 -->
# max_exit · De la cofactor la Chien și direct înapoi la momente

**Fără build.** #76 rămâne la 306,231705418 B CERTIFIED. La grad 35, am redus estimarea aritmetică dus–întors de la 139.788 la 114.000 T în același model cu o singură coloană. Simplificarea returului reduce totalul la 113.847 T. Pragul de 96.788,425 T trebuie să acopere și celelalte costuri lipsă. Recuperarea directă a celor 70 de momente cere 15.525 T PROJECTED, adică 72.525 T împreună cu ieșirea la dus. Aceasta lasă deschisă rescrierea reversibilă a locatorului.

## VERIFIED pe cuvinte

- 102.400 de probe ponderate, 14 istorice și 664 dirijate. Zero diferențe la (D,K), la restaurarea celor 71 de cuvinte și la recuperarea separată a lui S. Amprentele pentru (D,K) coincid cu [runda 06](../../free_width_arch_06/receipts/involution.json).
- 100.214 locatori completați, inclusiv 90.673 cu suport nenul și grad al completării de cel puțin doi. Două cazuri vide. Identitatea ultimilor doi pivoți a trecut inclusiv 131 de pași cu salt.
- [Recipisă](receipt.json) · [Calcul](check.py) · [Predare](handoff.json). Reproducerea folosește din acest director mediul prescris și `python -I -B ..\guard.py check.py`. Toate costurile de mai jos sunt proiecții. Porțile, HMR, faza, controlul coerent și lățimea globală rămân neverificate.

## Retur direct după Chien

Returul citește exclusiv D,K. Pentru demonstrație, ξ parcurge rădăcinile lui D cu multiplicitate, inclusiv zero. Cu τⱼ=Σξ ξʲ și τ₀=1 în caracteristica doi, pentru 0≤i<70 avem

    Sᵢ = Σⱼ₌₀³⁴ Kⱼ τᵢ₊ⱼ.

La pozițiile active K(ξ)=wξ, iar completarea contribuie zero. Nu trebuie determinat gradul efectiv. Fie d=z³⁵D(1/z)=e(z²)+z o(z²). Din Στⱼ zʲ=1+z d′/d rezultă

    τ₂ᵢ = τᵢ²,     τ₂ᵢ₊₁ = [zⁱ] e(z) o(z) / sqcoeff(d)(z).

Operația sqcoeff ridică la pătrat coeficienții fără să schimbe indicii. Obțin cele 52 de sume de puteri impare direct din coeficienți, prin u=1/d mod z⁵², apoi e o · sqcoeff(u). Extind u prin u=d u². Pentru fiecare precizie n aleg h≥⌈n/2⌉, apoi pentru fiecare paritate extrag coeficienții lipsă printr-un produs de mijloc. Dacă intervin p intrări consecutive din u și r rezultate, sunt suficiente p+r−1 înmulțiri sau mai puține prin calcul direct. Arborele este în recipisă. Costă 35 M pentru e o, 143 M și o inversă pentru u, 86 M pentru produsul trunchiat și 104 M pentru cele 70 de valori Hankel. Totalul este 368 M și o inversă.

**Buget asimetric.** La dus rămân 74.315 T pentru prefix, proiecții și pivoți, minimum 6.552 T pentru frontierele separate și 57.000 T pentru ieșirea regulată. Cu returul direct subtotalul devine 153.392 T, lăsând sub 105.358,425 T din plafonul de 258.750,425 T fără Chien pentru ținta de 285 B. Am înlocuit tot returul o singură dată. Acest calcul nu se adună cu economia variantei simetrice.

**Obstacol concret.** Pe 2.048 de cazuri ponderate alese cu pas 50, rangul afin binar al lui D împreună cu cele 70 de momente este 1.272, iar cu K adăugat este 1.692. La 889 Q nu putem citi simultan D și S prin funcții afine. Pentru D și primele 35 de momente rangul este 852. Aici merită testată mai întâi rescrierea lui K în loc. Rămâne de găsit o actualizare în loc sau o ștergere cu fază corectată, inclusiv a scării. Martorul nu exclude o succesiune de reprezentări neliniare.

## Involuția ponderată

În X, la dus citesc gradul k din cadrul logic și pun Y=B, D=FA. La retur primesc numai D,K. Recuperez k prin lanțurile publice de divizibilitate din [runda 06](../../free_width_arch_06/chair/involution.py), apoi A=D/F și Y=K/F. În ambele sensuri calculez

    R = (D Y)′ mod A = D′Y mod A,     J = R⁻¹ mod A.

La poziția activă x avem B(x)A′(x)wₓ=1 și D′(x)=F(x)A′(x). Deci K=F J dă wₓ pe suport, zero pe completare. La retur J=B. La k=0 păstrez D=F și K=0.

**Împărțire scurtă.** Răstorn ordinea coeficienților lui A,D,Y la gradele declarate k,35,k−1, obținând a,d,y. Fie ε=1−(k mod 2). Inversarea lui (D Y)′ la gradul k+33 păstrează doar indicii de paritate ε din d y. Rezultatul este p=z^ε w². Obțin w prin două produse între parități și rădăcini pătrate de coeficienți. Pentru a q ≡ p mod z³⁴ sunt suficiente 17 poziții de împărțire.

    h = w/a mod z¹⁷,     q = z^ε a h² mod z³⁴,
    rev_(k−1) R = (p + a q)/z³⁴.

**Ultimii doi pivoți.** Pentru A=f B+C și B=g C+E, fie ρ(H)=√(H′) ca polinom în X. Din A B=f B²+g C²+C E rezultă

    ρ(F A B) = ρ(F f) B + ρ(F g) C + ρ(F C E).

Am extras câturile din rândurile terminale pentru a verifica inclusiv salturile. Când k=35 și pașii sunt liniari, scalările costă 35+34=69 M. Chiar cu ρ(C E) disponibilă ating exact prețul produsului direct. Refacerea separată a lui ρ(C E) mai costă 65 M.

## Inversa din două capete

Fie M(f) matricea cu rânduri (f,1) și (1,0). În cazul regulat, după n−1 câturi, P=M(f₁)…M(fₙ₋₁) verifică (A,R)ᵀ=P(r,g)ᵀ pentru primul rest constant g. Din determinantul unu rezultă g=P₂₁ A+P₁₁ R. Ajunge P₁₁/g. Formez din stânga prima linie (u,v) a prefixului. Din dreapta formez prima linie (s,t) a sufixului răsturnat, începând cu (fₙ₋₁/g,1/g). Prin simetria matricilor J=u s+v t. La salturi folosesc gradele efective și o singură coloană Bézout.

**Tarife.** 42 T/M și 69 T pentru formarea unei inverse scalare, fără ștergere. Pătratele și operațiile publice la grad fix sunt liniare. Testez coeficienți și tarifez interpolarea în d+1 puncte pentru grad d.

- Împărțirea triunghiulară de lungime l cere l scalări și T(l) produse încrucișate, cu T(1)=0, T(l)=l−1+minᵢ(T(i)+T(l−i)). La grad 35, w,h,q,R costă 69+71+66+35=241 M și o inversă. Pentru R ajung 35 evaluări nenule după anularea primelor 34 de poziții.
- Coborârea obișnuită cere G(n)=n(n−1)/2+3(n−1) M și n−1 inverse. Un cât liniar cere 3 M, restul de grad cel mult j−2 cere j−1 evaluări. O pereche de continuanți de lungime s>0 cere L(s)=s(s+3)/2−2 M.
- Primele b câturi vin din câte 2b coeficienți superiori. Construiesc produsul de b matrici, înmulțesc perechea inițială cu inversa acestui produs și reutilizez prima linie în (u,v). Costul în M este 3b+b²−1+L(b)+L(b−1)+4(n−b)−2+G(n−b). Aici b²−1 însumează produsele de mijloc 2i−1 pentru i=2…b. Cele două resturi cer câte două produse în n−b−1 și n−b puncte, fiind cunoscuți cei doi coeficienți superiori ai primului.
- Pentru despărțirea după l, cu cel puțin două câturi pe fiecare braț, sinteza cere L(l)−L(b)+L(n−1−l)+2(n−1)+2 M și inversa lui g. Am enumerat toate despărțirile și lungimile unui singur bloc, inclusiv varianta fără bloc.

## Ce se poate partaja cu ferestrele

La retur R=D′(K/F) mod A este chiar V=B⁻¹ mod A. Pentru (A,V) ultimul rest nenul este 1 deoarece produsul matricilor originale este transpus. În lotul ponderat, g=1 în toate cele 101.669 de retururi regulate și în numai 28 din 101.667 de cazuri regulate la dus. Economisesc la retur 2 M și o inversă, adică 153 T. Folosirea lui V pentru momente și inversa neponderată au sens și la un numitor intermediar cu rădăcini multiple. Aplic ponderarea numai la ieșirea adevărată.

La intrarea m regăsesc V din (A,B), inversez coeficienții la gradele declarate, formez δ=[V/A] în z la pozițiile 2m…2m+7 și dau E=A(T+δ) mod z⁸ celor patru pași unitari. Din ieșirea de grad m+4 folosesc direct inversa cofactorului nou, iau cele opt poziții originale și desfac patru împărțiri. Fiecare test a inclus 103.078 de cazuri cu bit furnizat, pachet și sufix păstrate conform contractului, inclusiv datele ocupate pe ramura oprită.

| m | Active | Numai cele două inverse, T | Cu cele două dezvoltări, T | Prag strict, T |
|---:|---:|---:|---:|---:|
| 9 | 102.104 | 13.476 | 23.976 | 14.184 |
| 17 | 101.880 | 33.396 | 52.800 | 19.368 |
| 25 | 88.732 | 60.456 | 89.268 | 24.552 |

Sunt subtotaluri cu inversele scalare furnizate la port, înainte de pivoți și control. Refolosesc algoritmul. Nu transfer gratuit vreun rezultat între grade.

## Comparația simetrică

La n=35 aleg b=9 și l=17. Inversarea cere 703+354=1.057 M plus 35 inverse. Cu reducerea, rezultă 1.298 M și 36 inverse pe sens. Comparatorul favorabil din runda 06 păstrează produsul D′Y și împărțirea lungă (279 M), dar oprește coborârea înaintea ultimei împărțiri și construiește doar coloana necesară (1.326 M). Diferența de 307 M pe sens aparține acestor programe. Chiar și numai registrele explicite A, cele două resturi și perechea prefixului ar cere 36+53+19=108 cuvinte la ieșirea blocului. Nu este o limită generală.

Pe distribuția ponderată, aplicarea încercării regulate fiecărui caz, urmată de o recurență directă suplimentară la 733 de excepții la dus și 731 la retur, dă **97.371,741 T** în medie. Dacă folosesc și la excepții interpolarea și omit normalizarea redundantă la retur, obțin o estimare superioară de **96.717,769 T** în acest model. Marja acelui tarif este doar **70,656 T**. Alegerea ramurilor după date este clasică în test. Nu echivalez media cu prețul unui circuit care execută coerent și ramurile inactive.

Pentru verificarea estimării, la o împărțire cu scădere h pe traseul de grad inițial n, buclele directe consumă c=(h+1)(n−h+2) M. Împărțirea capului, interpolarea restului și actualizarea cofactorului cer împreună n+1+h+1+T(h+1) ≤ c/2+3+7(h−1) M. Verific inegalitatea pentru toate 1≤h<n≤35 și însumez cu Σh≤34 pe apel, păstrând scalarea finală. Numărătorile și ipotezele sunt în recipisă. Scriptul final reunește validările făcute în două treceri pe loturi și recalcularea registrului de costuri.
