<!-- SPDX-License-Identifier: Apache-2.0 -->
# Împărțirea prin derivată cu două rânduri și fără grad transmis

**Rezultat.** Am obținut pe cuvinte transformarea reversibilă completă de la (D,P) la (D,Z). La o rădăcină nenulă r a lui D, expresia liniară publică r⁻³³ Z(r) dă K(r). Programul folosește aceleași 71 de cuvinte și o bandă de câturi în locul coeficienților consumați. Nu calculează o secvență Frobenius și nu adaugă un rând la terminal.

**Limita de 45.000 T nu este atinsă.** Două segmente fizice independente costă împreună 31.348 T dus-întors, cu un vârf de 889 Q fiecare, adică 852 de biți de date și 37 auxiliari. Între ele rămâne de implementat rezolvarea sistemului redus. Chiar dacă ignorăm costul actualizării locatorului, numai actualizările bilineare ale celor două părți drepte pe calea cu 17 pași ordinari cer 45.696 T în modelul separat de mai jos. Subtotalul și limita includ operații comune și nu se adună.

## 1. De ce funcționează pentru toate gradele

Toți coeficienții sunt în GF(4096), în ordine crescătoare. În [program](check.py) formez datele de probă din primele 70 de momente. Pentru blocul de lungime 2j din [sinteza pe perechi](../chair/double35.py), matricea cu rânduri (d,zʲ⁺¹) și (zʲ⁻¹,0) înmulțită la dreapta cu diag(z²,1) devine simetrică. Inversarea ordinii blocurilor întregi dă astfel numărătorul pe al doilea rând. Scriu w(z)=zᵐD(1/z) și p(z)=zᵐ⁻¹P(1/z), cu p=0 la m=0. Verific w S = p mod z⁷⁰ înainte de conversie. De aici încolo singurele intrări sunt D și P, extinse cu zerouri.

    W(z) = z³⁵ D(1/z) = c(z²) + z a(z²)
    N(z) = z³⁴ P(1/z)
    W′(z) = a(z²),    A = a₁₇ = D₀ ≠ 0.

A se citește din date. Scriu h = 35−m numai în demonstrație. Factorul comun al lui W și W′ este z²ˢ până la o unitate, unde s = ⌊h/2⌋. Într-adevăr, W are h zerouri la origine și rădăcini simple nenule în rest, iar derivata are numai grade pare. Pentru h impar, ordinul derivatei este h−1. Pentru h par este cel puțin h. Cum W+zW′=c(z²), rezultă că gcd(a,c) este Tˢ până la o unitate. N este multiplu de zʰ, inclusiv N=0 când m=0. Aceasta permite rezolvarea sistemului singular fără niciun factor de completare ales după grad.

Definesc B(u,v) prin matricea coeficienților în Y și T ai lui

    [u(Y)v(T) + v(Y)u(T)]/(Y+T).

Din caracteristica doi rezultă

    B(W,W′)(z,t) = a(z²)a(t²) + (z+t) B(a,c)(z²,t²).

Primul termen are rang unu. Cele două blocuri încrucișate sunt aceeași matrice H = B(a,b), pentru b = c + γa și γ = c₁₇/A. Avem deg b < 17. Notez N = E(z²) + z O(z²). Păstrez γ și p₀ = E₁₇/A pe locurile de sus ale lui c și E. Formez f = (E+p₀a)[:17]. Cele două părți drepte sunt f și O, ambele divizibile cu Tˢ.

Rezolv B(W,W′)u = N fără matrice explicită. Pentru indicii pari 0…32 ai lui u trebuie H u_par = O, iar pentru cei impari H u_impar = f. Aleg zero în primele s poziții ale ambelor soluții. Ultima necunoscută respectă A u₃₄ = p₀ + Σᵢ₌₀¹⁶ aᵢ u₂ᵢ. Nu o formez.

Pun Y = B(W,1)u, Z(X) = X³⁴Y(1/X). Primele 34 de poziții ale lui Z sunt produsul D(X)·Σⱼ₌₀³³ uⱼ Xʲ trunchiat la X³⁴. În poziția finală termenii pari se anulează, deci

    Z₃₄ = p₀ + Σⱼ₌₀¹⁶ cⱼ₊₁ u₂ⱼ₊₁.

Pentru W(t)=0, evaluarea primei variabile în matricea Bézout dă N(t) = W′(t) Y(t). La t=1/r pentru D(r)=0, W′(t)=r⁻³³ D′(r), N(t)=r⁻³⁴ P(r). Rezultă exact Z(r)=r³³ P(r)/D′(r). Înmulțirea lui D și P cu o unitate λ păstrează γ și p₀, multiplică H cu λ² și cele două părți drepte cu λ. Soluțiile se împart cu λ și Z rămâne identic. Pentru m=0, b=f=O=0 și Z=0, inclusiv pentru D₀ arbitrar nenul.

## 2. Stiva de câturi în cele 35 de locuri rămase ale locatorului

La gradul activ d țin U de lungime d+1 și V de lungime d, pornind de la a,b. Dacă V≠0, pun e=deg V, k=d−e, U=qV+R. Pentru M cu coloane 1,…,Tᵉ⁻¹,V,…,Tᵏ⁻¹V avem

    B(U,V) = M diag(B(V,R), J(q)) Mᵀ,
    J(q)ᵢⱼ = qᵢ₊ⱼ₊₁,      0 ≤ i,j < k.

Identitatea rezultă prin înlocuirea lui U în fracție. Aplic M⁻¹ ambelor rânduri de date prin împărțire descrescătoare la V. Pe cele k locuri de sus aplic J⁻¹, o rezolvare triunghiulară după inversarea ordinii. Toate elementele diagonale sunt egale cu qₖ≠0. La urcare aplic M⁻ᵀ prin produsele scalare în ordine opusă. Sensul invers folosește Mᵀ, J și M. Nu păstrez un șir separat de condiții sau de grade.

După fiecare împărțire, zona activă devine

    [ V₀…Vₑ | R₀…Rₑ₋₁ | k−1 zerouri | qₖ,…,q₀ ].

Ultimele 2k locuri sunt cadrul salvat. Fiecare V este multiplu de Tˢ, deci reducerea modulo V păstrează divizibilitatea ambelor părți drepte cu Tˢ. Când V=0, U este o unitate înmulțită cu Tˢ și cele două resturi de lungime s sunt zero. Blocul final nul acționează pe primele s poziții, pe care le las la zero. Prima poziție nenulă din întreaga zonă de 35 de cuvinte redă s. La urcare primul nenul după 2e+1 cuvinte redă k din lungimea prefixului nul. Programul reface toate cele 35 de cuvinte și verifică egalitatea. Gruparea după un cursor de 5 biți și permutările vectorizate sunt operații pe cuvinte. Costul lor coerent rămâne necunoscut.

[Experimentul Euclid anterior](../../free_width_arch_01/chair/euclid17.py) folosea două cozi Laurent pentru un locator de grad fix completat fără rădăcini multiple. Aici sistemul de 17 poate fi singular. Tratamentul părții nule, banda care se citește înapoi și prima eliminare cu reconstrucția transpusă permit intrarea directă din rândurile brute pentru orice m.

## 3. Ce este fizic

Am verificat două segmente de porți, fiecare înainte și înapoi cu probă de fază pe date și plata individuală a semnelor HMR. Primul primește (D,P) și formează γ, p₀, b și f. Apoi încearcă pasul d=17, e=16. Al doilea primește cele două soluții scurte pe 16 locuri și coeficienții superiori păstrați de primul. Acesta aplică J⁻¹, împărțirea transpusă, reface locatorul și formează ieșirea de scanare. Pentru b₁₆ nul se omite numai pasul euclidian local în ambele segmente. În acest caz mijlocul are de rezolvat tot H. Restul operațiilor de intrare și ieșire continuă să funcționeze. La pivot nenul, aplicarea lui J⁻¹ pe locul superior se mută după rezolvarea blocului mic, fiind pe o coordonată independentă.

La coborâre, q₁=U₁₇/b₁₆ și q₀=(U₁₆+q₁b₁₅)/b₁₆. Un singur produs polinomial la 17 puncte actualizează cele 16 locuri inferioare ale lui U. Pentru fiecare dintre f și O, coeficientul superior împărțit la b₁₆ actualizează celelalte 16. La urcare coeficientul păstrat se împarte la q₁, se adună produsul scalar cu b[:16] și se împarte la b₁₆. Un registru de 12 biți acumulează produsul scalar înainte de mascare, iar plata sa folosește direct termenii aceluiași produs. Controlul de pivot se recalculează din b₁₆. Nicio ramură nu cere o inversă la zero.

| Segment local | Dus T | Retur T | Vârf Q |
|---|---:|---:|---:|
| Separare și coborâre | 4.066 | 4.066 | 889 |
| Urcare și ieșire | 11.608 | 11.608 | 889 |

În total s-au verificat 219.415.648 perechi semn–intrare. Am folosit calculul de câmp și simulatorul Apache-2.0 din rundele precedente, inclusiv [interpolarea transpusă](../../free_width_arch_01/chair/chart.py) și [înmulțirea cu măsurare](../../free_width_arch_02/chair/unit.py). Separarea costă 1.614 T, coborârea 2.452 T, urcarea 2.686 T, iar formarea ieșirii 8.922 T pe sens. Cele două teste au intrări proprii furnizate de programul pe cuvinte. Nu există o simulare continuă între segmente.

## 4. Obstacol de cost restrâns

Martorul din [rezultate](receipt.json) este cazul 99.582 din lotul ponderat, cu indexare de la zero. Are grad 35 și toți cei 17 pași cu k=1. Consider implementări care materializează separat fiecare strat biliniar generic al coborârii și urcării. Un produs de 42 T înmulțește o formă liniară în V[:e] și una în ceilalți operanzi, cu combinații liniare gratuite peste corp. Același tarif se aplică la retur. Modelul nu admite partajarea între straturi și cere corectitudine pentru toți operanzii stratului, inclusiv când datele reale ar fi dependente.

La coborâre, pentru v=V[:e], actualizările pe date sunt (xv,yv). Imaginile lor generează 2e dimensiuni. La urcare apar (vᵀX,vᵀY). Formele din (X,Y) trebuie să separe toate cele 2e dimensiuni, deoarece altfel un vector nenul din nucleul lor ar da zero pentru orice v. Rezultă cel puțin 4Σₑ₌₀¹⁶ e = 544 produse pe sens, adică 45.696 T dus-întors.

Chiar dacă se combină și actualizarea locatorului în fiecare strat, limita crește la 3e produse pe strat. La coborâre coeficientul q₀ adaugă un al treilea bloc independent q₀v. La urcare, prin restricția q₁=0 a hărții bilineare generice rămâne (q₀v,vᵀX,vᵀY). Din formele în (q₀,X,Y) aleg 2e cu restricții independente la q₀=0. Pentru q₀=1 există X,Y care le anulează simultan. Restul produselor trebuie să reproducă v, deci sunt cel puțin e. Împreună rezultă 816 produse pe sens sau **68.544 T dus-întors**, fără divizări, control și transformările exterioare. Este o limită pentru această factorizare. Nu exclude alte coordonate, fuziunea mai multor etape, operații pe biți ori exploatarea relațiilor speciale dintre operanzi.

## 5. Verificări și predare

| Lot | Cazuri | Primul pivot nul | 17 pași ordinari la grad 35 | Scanări ale celor 4.095 de puncte |
|---|---:|---:|---:|---:|
| Ponderat | 102.400 | 13 | 2.800 | 17 |
| Istoric | 14 | 0 | 0 | 7 |
| Dirijat | 664 | 10 | 46 | 36 |

Toate cele 103.078 de cazuri trec dus-întors pe cuvinte. Verific independent D′K = P mod D după reducerea lui Z și eliminarea lui X³³. Cele trei amprente normalizate (D/D₀,K) coincid cu [referința](../receipts/lookahead.json). Am verificat toate cele 70 de momente la câte un caz pe grad prezent în fiecare lot, prin scanare completă. Aceste 60 de scanări reprezintă un eșantion. Lotul dirijat acoperă gradele 0…35, inclusiv două intrări nule. În lotul ponderat am observat 341 de salturi euclidiene cu k=2, inclusiv 13 la primul pivot.

În plus, am testat câte 35 de vectori de bază pentru fiecare dintre cele 17 salturi inițiale, pe locatori fără rădăcini multiple, care pot avea rădăcini în extensii ale corpului. Un test separat parcurge toate cele 4.095 de scări comune nenule ale perechii cu rădăcini 1,…,35 în reprezentarea corpului și P=1 înaintea scalării. Ambele segmente de porți rulează pe toate cele 107.768 de intrări, inclusiv aceste probe suplimentare, fără erori de valori, semne, fază ori auxiliare.

Reproducere în directorul alocat, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`. Vârful RSS indicat de gardă a fost de 175.345.664 octeți. [Predare](handoff.json). Lipsesc rutarea coerentă, porțile întregului mijloc și integrarea scanării. Nu revendic scor sau economie netă.

