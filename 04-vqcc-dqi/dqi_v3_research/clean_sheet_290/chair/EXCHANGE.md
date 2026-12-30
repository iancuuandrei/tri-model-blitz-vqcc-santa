# O arhitectură bazată pe extragerea unei perechi din ultimele două momente

**VERIFIED, domeniul afirmației.** Am verificat actualizarea reversibilă a momentelor, ultima extragere, împachetarea și operația de fază. Suma acestor componente este **220.377 T** la vârf local **877**. Pentru celelalte 34 de extrageri în fiecare sens există o specificație reversibilă pe intrările promise și o implementare clasică de referință. Prețul lor în porți și vârful întregului circuit rămân necunoscute. Un calcul clasic folosit pentru testare nu este o operație permisă gratuit pe datele cuantice.

## 1. Un singur tablou de 70 de cuvinte

**VERIFIED, matematic.** În pasul cu r locuri active, primele 2r cuvinte sunt Sⱼ=Σgₓxʲ pentru 0≤j<2r și cel mult r puncte. Fiecare x este chiar elementul din corp, în baza binară de puteri, iar gₓ=xeₓ. Celelalte 70−2r cuvinte conțin perechile extrase. Ordonăm elementele după reprezentarea binară numerică. Permutarea față de ordinea oficială x=2^j afectează doar adresele clasice ale măștilor, cunoscute la compilare.

Pasul pe care îl numim Eᵣ lasă primele 2r−2 momente neschimbate și înlocuiește ultimele două cu (a,g). Dacă sunt mai puțin de r puncte, perechea este (0,0). Altfel, a este cel mai mic punct al suportului curent, iar g amplitudinea lui scalată. Urmează transformarea

    Rⱼ ← Rⱼ + g aʲ,     j=0,…,2r−3.

Vorbim despre o funcție parțială injectivă. Din prefix și pereche putem forma 2r−2 momente ale unui suport de mărime cel mult r−1. Ele determină acel suport și amplitudinile unic. Diferența dintre două soluții ar avea cel mult 2r−2 poziții și momente nule, ceea ce contrazice inversabilitatea matricei Vandermonde pe poziții distincte. Adăugând perechea recuperăm și cele două momente lipsă. Rezultă că, la fiecare prefix fixat, Eᵣ se poate extinde la o permutare a celor două cuvinte. Existența nu garantează o sinteză ieftină.

În ordinea r=35,34,…,1 obținem întâi umplerea cu zerouri și apoi punctele în ordine crescătoare. Indexarea inversă a perechilor este o convenție fixă de cablare. După aplicarea fazei revenim în ordine inversă. Întâi inversăm actualizarea și apoi Eᵣ.

## 2. Actualizarea în loc, fără lista puterilor

**VERIFIED.** Pentru m=2r−2>0 facem trei operații.

1. De la j=m−1 până la 1 aplicăm Rⱼ ← Rⱼ + a Rⱼ₋₁.
2. Adunăm g în R₀.
3. De la j=1 până la m−1 aplicăm Rⱼ ← Rⱼ + a Rⱼ₋₁.

La primul parcurs, Rⱼ₋₁ este încă vechi. La al doilea conține deja gaʲ⁻¹ în plus. Cele două contribuții ale vechii valori se anulează, rămânând exact gaʲ. Transformarea este o involuție. Pentru r=1 nu există prefix. Pentru umplere (a,g)=(0,0) folosim aceeași ordine de porți.

Pentru a fixa exact costul, am construit independent un multiplicator biliniar prin evaluare pe șapte elemente nenule din GF(8). Folosim baza 1,β,β² cu β=2⁵⁸⁵ în subcorp și baza 1,2,2²,2³ peste subcorp. Un produs de polinoame cubice se interpolează din cele șapte evaluări. Fiecare produs din subcorp folosește trei produse diagonale și trei produse ale sumelor pe perechi. Rezultă 42 de termeni de rang unu. Pentru fiecare, pregătim formele de control în loc prin CX, conjugăm cu difuzarea unui bit al destinației, aplicăm un CCX și anulăm schimbările de coordonate. Intrările și ținta sunt trei cuvinte distincte.

[Sursa și verificarea](shear.py) probează toate cele 144 de perechi de vectori ai bazei. Biliniaritatea extinde egalitatea la toate perechile. Ordinea explicită a porților este verificată și pe 4.096 de cazuri cu țintă inițial nenulă sau arbitrară. Pe lotul mare, schimbările liniare sunt combinate algebric și toate produsele sunt evaluate pe plane de biți. Un apel are 42 CCX, 1.332 CX, zero HMR și zero fire suplimentare. Nu presupunem nicio îmbunătățire a costului înmulțirii individuale.

Suma 2Σ_{r=2..35}(2r−3)=2.312 apeluri pe sens dă 97.104 T și 3.079.992 CX pe sens. Aceste calcule nu stabilesc prețul obținerii lui a sau g.

## 3. Extragerea realizată în porți pentru r=1

**VERIFIED.** Aici intrarea este (g,gx), iar ieșirea este (x,g), inclusiv (0,0) în cazul vid. [Circuitul izolat](last.py) folosește uⱼ=g^(2ʲ−1). Din g obținem u₂=g·g², u₃=g·u₂² și u₅=u₂·u₃⁴. Ștergem u₃ și u₂. Construim u₁₀=u₅·u₅³² și u₁₁=g·u₁₀², apoi ștergem u₁₀. Avem u₁₁²=g⁴⁰⁹⁴, inversul lui g pentru g nenul și zero pentru g nul.

Pe dus, x este produsul dintre u₁₁² și vechiul al doilea cuvânt. Putem șterge vechiul cuvânt plătind semnul HMR prin forma biliniară gx. Pe retur construim gx și plătim semnul lui x prin u₁₁²(gx). Recalculăm u₁₀ din u₅ pentru a șterge u₁₁, apoi u₂,u₃ pentru a șterge u₅. Pătrările intră direct în formele binare de control. Când operanzii coincid, o paritate se pregătește pe firul auxiliar separat. Cele trei cuvinte temporare și un fir însumează 37 de qubiți peste cei 840. Fiecare sens folosește 378 CCX, 108 HMR și 2.358 CZ condiționate pentru restituirea semnelor.

## 4. Conversia între tabloul de perechi și Elias–Fano

**VERIFIED.** [Împachetarea](pack.py) lucrează numai pe cei cinci biți superiori hᵢ. Cei șapte biți inferiori și cele 12 componente ale valorii rămân la locul lor. Alocăm inițial 32 de poziții de marker și apoi câte una în plus. La pasul i inversăm bitul H[i+hᵢ]. Indicatorul pentru valoarea j este XOR-ul monomurilor cu mulțimea de biți S⊇j. Un parcurs în adâncime are 26 de produse neliniare cu restituire HMR și cel mult patru temporare simultane.

Trebuie să eliberăm cei cinci biți hᵢ. În fereastra H[i..i+31] ultimul marker este chiar la indicele hᵢ. Pentru i=0, poziția este o sumă liniară. Altfel, definim E₃₂=1 și Eⱼ=∏_{p≥j}(1+H[i+p]) pentru j=31,…,1. XOR-ul indicilor j ponderați cu Eⱼ+Eⱼ₊₁, pentru j între 1 și 31, este hᵢ. Îl adunăm peste vechea reprezentare, care devine zero. E₃₁ este afin. Celelalte 30 de produse sunt evaluate în grupuri de 7,7,6,5,5. Reținem numai capetele grupurilor, plătim HMR pe intermediare și refacem 21 de intermediare pentru a putea curăța capetele. La al doilea slot, vârful este 840−5+33+9=877. De atunci scade. Inversarea recuperează hᵢ înainte de eliminarea markerului, de la dreapta la stânga. Fiecare sens are 35×26+34×51=2.644 T.

La frontieră avem 731 de fire ocupate. Operația de fază folosește [varianta cu x numeric și g](../receipts/scan_field.json) a [scanării](SCAN.md). Adresele măștilor sunt permutate static și măștile sunt transformate prin transpusa înmulțirii cu x⁻¹. Nu este necesar un logaritm cuantic și nu păstrăm în paralel un al doilea tablou de sindroame.

## 5. Cum se testează schimburile încă lipsă

**VERIFIED pentru referința clasică.** [Decodorul pentru datele de control](reference.cpp) primește doar cele 70 de sindroame. Calculează rangul k al matricei Hankel și inversează blocul principal de ordin k. Scriind Vᵢⱼ=xⱼⁱ și H=V diag(g) Vᵀ, acest bloc este întotdeauna nesingular pentru k>0. Pentru k=0 folosim cazul vid. Nu presupunem că minorii de ordin mai mic sunt nenuli. Eliminarea folosește pivotare clasică.

Rezolvăm H d=(Sₖ,…,S₂ₖ₋₁)ᵀ, completăm cu termenul monic și verificăm recurența pe toate momentele. Căutăm rădăcinile nenule în ordinea numerică. Pentru v(x)=(1,x,…,xᵏ⁻¹)ᵀ, la orice rădăcină x avem

    1/gₓ = v(x)ᵀ H⁻¹ v(x) = Σ_{i=0..k−1} (H⁻¹)ᵢᵢ x^(2i).

Prima egalitate urmează din factorizarea Vandermonde. A doua folosește simetria și caracteristica doi. Aceasta furnizează o referință separată de formula cu derivata locatorului.

Lotul ponderat este comun cu [scanarea în baza corpului](../receipts/scan_field.json). După decodare comparăm toate perechile cu adevărul de referință, apoi verificăm actualizările pe acele perechi și fiecare sufix de două momente. Pentru inversele E₂,…,E₃₅ ne folosim explicit de tabelul de adevăr al probei. Nu există un fir gratuit care păstrează acest tabel. Toate semnele HMR ale părților implementate sunt verificate prin egalitatea fiecărui coeficient separat. Măsurătorile și costul potențial ale părților neimplementate rămân necunoscute. [Rezultat și registru](../receipts/shear.json)

## 6. Criteriul decisiv

**PROJECTED.** Dacă vârful total rămâne 877, suma tuturor schimburilor E₂,…,E₃₅ și a inverselor lor, incluzând memorie temporară, orice pregătire comună și orice plată de fază, trebuie să fie sub 96.136,386314 T. Media orientativă pe cele 68 de operații este 1.413,770387 T. Acest preț mediu nu este o construcție. Un algoritm cu stare comună poate repartiza costurile inegal. Dacă vârful urcă la 889 rămân sub 87.649,263129 T.

Un selector care repetă o căutare de 4.095 de puncte la fiecare pas pierde bugetul chiar și la un singur T per punct pe o singură direcție. Această concluzie privește doar o asemenea scanare repetată. Următoarea ipoteză utilă este un calcul comun al selecției care recuperează și g, eventual prin diagonala de mai sus. Testul relevant este extragerea primelor două perechi consecutive și revenirea pe toate tipurile de suport, inclusiv cazul de 35 de puncte cu 34 de minori nuli. Se contabilizează pregătirea comună. O implementare care cere matricea H⁻¹ densă sau lista de rădăcini pe lângă starea de 840 de fire nu se încadrează în acest plan.

## 7. De ce primul schimb este dificil

**VERIFIED, limită pentru interfața precisă de mai sus.** Presupunem că fiecare Eᵣ pornește cu memoria auxiliară resetată și este corect pe promisiunea întreagă. Fixăm r puncte nenule ordonate. Lăsăm liberi cei 12r biți ai valorilor g, inclusiv valoarea zero care elimină punctul. Sindroamele sunt liniare în acești biți. Toate perechile extrase înaintea pasului r sunt zerouri de umplere pentru această familie. Ieșirea pasului r este

    (a₁, g₁) · ∏_{i=1..r} [gᵢ ≠ 0].

Fiecare indicator are grad binar 12. Orice combinație nenulă de biți din a₁ are, pentru o alegere potrivită a primului punct, grad 12r. La r=35, gradul este cel puțin 420. Termenii din g₁ au grad 12(r−1)+1, fiindcă g₁ anulează singur cazul g₁=0.

Mai precis, alegem pe rând primul punct dintre cei 12 vectori ai bazei și încă r−1 puncte mai mari. Coeficientul monomului complet al celor 12r biți în cele 24 de ieșiri dă primele 12 linii ale formei (I,0). Alegem apoi primul punct egal cu 1 și câte un singur bit din primul bloc împreună cu toți biții rămași. Rezultă 12 linii de forma (C,I). Matricea are rang 24, iar gradele selectate sunt cel puțin d=12r−11. Aceste funcționale de coeficienți anulează orice polinom în intrări de grad <d, inclusiv după restricțiile liniare diferite.

Cu rezultatele HMR și măștile fixate, după t produse binare neliniare gradul nu poate depăși t+1. Pentru inducție, tratăm primul produs drept variabilă nouă, aplicăm ipoteza celorlalte t−1 produse, apoi substituim în forma multilineară. Substituția crește gradul cu cel mult unu. Un CSWAP introduce un singur produs, controlul înmulțit cu diferența țintelor. Orice operație afină combină doar direcțiile deja apărute.

Primele d−2 produse nu contribuie la matricea de coeficienți. Fiecare produs ulterior poate adăuga cel mult o direcție. Pentru r≥2 sunt necesare astfel d−2+24=12r+11 porți taxate pe dus. Prin sumare obținem **cel puțin 7.922 T** pentru schimburile independente E₂,…,E₃₅. [Certificatul de coeficienți](../receipts/degree.json) și [codul](degree.py) verifică rangul și suma.

Este o condiție necesară pentru această ordine cu umplere la început. Este prea mică pentru a exclude ținta. Nu o dublăm automat la retur și nu o adunăm dacă o sinteză viitoare partajează starea neliniară între pași.
