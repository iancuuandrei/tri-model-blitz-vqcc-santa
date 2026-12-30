<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum recuperăm momentele la fiecare tăietură

[Concluzii](../RESULTS.md) · [Calculul bugetelor](budget.py) · [Traseul continuu](chain.py)

## 1. Invariantul reziduului

Lucrăm peste GF(4096), cu polinomul 0x1053. Vectorii în z sunt în ordinea crescătoare a indicilor. Scriem S pentru seria celor 70 de momente. La gradul efectiv m, starea logică cuprinde A, B și un reziduu e. Rândurile au lungimile m+1 și m, inclusiv zerourile de la capăt. La o tăietură k avem m≤k și n=2k. Am consumat n poziții fizice, dintre care s=n−2m sunt încă în e. Cele 70−n poziții următoare sunt în forma brută S.

    A S = V + z^(2m) e                 deg V < m
    B S = W + z^(2m−2) C               deg W < m−1,  m>0.

Identitățile se folosesc la precizia disponibilă. În prima formulă e înseamnă întreaga serie teoretică. Doar primele s poziții sunt pe fire. A₀ este nenul. C este reziduul de dinaintea ultimului pas, fără zerourile de început.

Pentru un avans de grad h, e=z^(h−1) U, f=(A U)⁻¹ mod z^(h+1) și

    a=f A+z^(h+1) B,     b=z^(h−1) A,     z^(h+1) e′=f U+C.

Înlocuirea în aS dă noul numărător fV+z^(h+1)W de grad sub m+h. Restul este z^(2m+h−1)(fU+C)=z^(2m+2h)e′. Pentru bS noul numărător este z^(h−1)V și noul C este U. La primul pas pornim cu A=1 și S=z^(h−1)U. Egalitatea fU=1+z^(h+1)e′ dă V=z^(h−1). La m=0 transferul de intrare este identitatea.

Prin inversarea ordinii la lungimile declarate, în X=1/z, fiecare treaptă este o matrice simetrică cu prima linie (revₕ f,1) și a doua (1,0). Produsul ordonat are prima coloană (revₘ A,revₘ₋₁ B), iar elementul din dreapta sus este revₘ₋₁ V. Determinantul este 1. Inversarea ordinii factorilor transpune produsul. Rămâne același A, iar B și V își schimbă rolurile. Câturile se pot recupera, deoarece gradul fiecărui rest scade strict. Ultimul rest nenul este 1 în această convenție. [Implementarea mirror](path35.py) tratează explicit și salturile. Este o involuție pe perechile admisibile.

## 2. Când putem arunca prima jumătate a trecutului

Pentru a alimenta patru poziții nu trebuie accesate ambele parități complete ale lui S. Fie p gradul efectiv al lui A **în z**, calculat după eliminarea zerourilor de la capăt. Fie l=m−p. Definim un vector de m cuvinte

    R = ( S[0:l], S[n−p:n] ).

În cazul p=m el conține exact ultimele m momente consumate. La p<m primele l cuvinte păstrează informația pe care recurența nu o mai atinge. Pe un exemplu cu m=7 și p=5 păstrăm S₀,S₁ și ultimele cinci momente. Dacă p=0 păstrăm integral primele m și nu împărțim niciodată la un coeficient dispărut.

### Din B în R

Din (A,B) obținem V prin involuția de mai sus. Cu r=e[0:s] neschimbat, calculăm S[0:n]=(V+z^(2m)r)/A mod zⁿ și reținem pozițiile lui R. Acesta este un algoritm de referință cu temporare. Nu îi atribuim lățimea stării de intrare.

### Din R în B

Pentru j=n−1,…,m, notăm yⱼ=0 dacă j<2m și yⱼ=rⱼ₋₂ₘ în rest. Calculăm

    S[j−p] = ( yⱼ + Σ_{i=0}^{p−1} Aᵢ S[j−i] ) / Aₚ.

Toate pozițiile din sumă sunt deja cunoscute, fiind strict mai mari decât j−p. Se reconstituie exact pozițiile n−p−1,…,m−p. Golul rămas are lungimea l și este dat în R. Rezultă V=[AS]₀,ₘ. Aplicăm aceeași involuție pe (A,V) și recuperăm B. Nici j, nici o ramură de calcul nu cer să citim cele patru poziții care se vor schimba. Inversa rămâne validă înainte și după proiecție.

[Verificarea izolată](exchange.py) compară toate cuvintele refăcute pe traseele unitare. [Traseul complet](path35.py) face operațiile corespunzătoare pentru m≤k, inclusiv la opriri și când un salt traversează tăietura.

## 3. Patru ieșiri dintr-un singur produs

Fie T=S[n:n+4]. Pentru 0≤j<4,

    Eⱼ = Σ_{i=0}^{min(j,m)} Aᵢ Tⱼ₋ᵢ + Σ_{i=j+1}^{m} Aᵢ Rₘ₊ⱼ₋ᵢ .

Dacă i>p, coeficientul Aᵢ este nul. Pentru toate celelalte contribuții din a doua sumă avem m+j−i≥l, deci fiecare cuvânt de acolo coincide cu momentul corect. Prima sumă este triunghiulară, cu diagonală A₀. Inversa elimină a doua sumă prin XOR și rezolvă prima în ordine crescătoare. E este chiar segmentul de reziduu care urmează după r.

### Ce este implementat pe porți

În [recent.py](recent.py), la m=k un program începe cu (A,R,T), iar altul cu (A,B,E). La ambele capete se păstrează cuvintele nefolosite, controlul furnizat și, unde este cazul, inversa mascată. Primul program face J₄(A)T pe loc. Pe ramura oprită diagonala devine 1, iar coeficienții stricți devin 0. Urmează a doua sumă, prin evaluarea a m+3 forme ale coeficienților, cu completare implicită cu zero. Inversa rulează în ordinea opusă.

În tariful local verificat, o înmulțire costă 42 T. Mascarea unei forme cu 12 biți costă 12 T. Pentru J₄ sunt patru scalări, cinci produse mascate și o mască de diagonală. Costul este 4×42+5×54+12=450 T. Proiecția completă costă 450+54(m+3)=54m+612 T pe sens. O pereche de pași în E costă 84m+1.302 T înainte și 84m+1.326 T înapoi. Aceste formule s-au verificat la toate cele 14 valori impare de la 7 la 33. Prețurile exclud deschiderea de 69 T și închiderea de 39 T făcute doar pentru a testa separat fiecare program.

**Lipsesc porțile schimbării B↔R.** Sunt disponibile 71×12+1+12+24=889 fire în aceste implementări. Cele două programe folosesc aceleași m registre pentru B sau R. Copierea externă din verificatorul izolat marchează o interfață neimplementată. În traseul pe cuvinte am calculat efectiv schimbarea.

## 4. Limita la granițele impuse

La fiecare tăietură am folosit aceleași 2.048 de traiectorii ponderate cu 35 de avansuri unitare. Rangul afin binar al tuturor celor 71 de cuvinte și al inversei mascate este 864 în fiecare reprezentare. Rangul reunit este 864+12m, separat pe latura brută și pe latura E. Un singur eșantion care atinge acest rang este un martor suficient. La m=33, rangul reunit este 1.260. [Valorile și amprentele](../receipts/exchange.json) permit refacerea eliminării binare.

În modelul testat fixăm rezultatele HMR și controlul pe o ramură regulată. XOR, permutările și constantele nu cresc spațiul afin al funcțiilor de intrare disponibile. O poartă CCX introduce cel mult un nou produs. Ștergerile cu semne corectate nu adaugă funcții de date. Dacă toate auxiliarele de la fiecare graniță sunt curate, cu excepția pachetului precizat, fiecare trecere cere cel puțin 12m astfel de produse. Există două schimbări la dus și două la întors. Pentru programe care expun separat toate aceste stări, suma este cel puțin 4×12×Σm=13.440 T. Această limită nu impune nimic unei implementări care fuzionează proiecția și pivotul sau transmite alte date la interfață.

La extrema cealaltă, transcrierea directă a coborârii pe câturi este prea scumpă. Doar produsele M·b[1:] dintr-o singură parte a recurenței, la fiecare dintre cele patru schimbări per tăietură, ar costa 4×42×Σm(m−1)/2=523.320 T la tariful scalar ales. Acesta este costul unei subrutine într-o implementare naivă, fără valoare de limită generală.

## 5. Din cofactor direct la valorile Chien

În această secțiune A și B sunt polinoamele de la capăt în X, după inversarea ordinii. Fie k gradul lui A, F completarea publică de grad 35−k și D=FA. Păstrăm pe D coeficientul dominant original. Pentru o poziție activă x cu pondere wₓ=x eₓ, identitatea determinantului și reziduul fracției raționale dau

    B(x) A′(x) wₓ = 1.

Dacă k>0, definim o singură operație pe clasa unui polinom Y inversabil modulo A,

    Φ(Y) = (D′ Y)⁻¹ mod A.

Rădăcinile lui A sunt distincte și nenule, iar F nu are nicio rădăcină în grupul multiplicativ al corpului de bază. Prin urmare D′=F A′ la rădăcinile lui A și este inversabil modulo A. În particular Φ(Φ(Y))=Y. La dus producem

    (D,K) = (FA, F Φ(B)).

La o rădăcină activă, K(x)=F(x)/(F(x) A′(x) B(x))=wₓ. La rădăcinile de completare K este zero. Dacă k=0, alegem D=F și K=0. La retur determinăm k folosind doar D, apoi împărțim exact D și K la același F și aplicăm aceeași funcție Φ. Pentru k=0 nu există apel de inversare. Nu folosim o listă păstrată de poziții, scara de la intrare sau numărătorul din algoritmul vechi.

**Determinarea lui k.** Factorii Fₖ sunt cei din geometria nativă. Fₖ(0)=0 exact pentru k par. Pe fiecare paritate, Fₖ divide Fₖ₋₂. Algoritmul caută cel mai mic k compatibil pentru care Fₖ divide D. Deoarece toate rădăcinile rămase ale lui D sunt poziții nenule din corp, niciun factor suplimentar din acest lanț nu poate fi furnizat de A. [involution.py](involution.py) a verificat cele 36×4.095 evaluări nenule, inclusiv cazul fără completare, și toate divizibilitățile din lanț. Controlul coerent al acestor teste nu are încă preț.

### De ce este aceeași funcție de fază

În convenția #76, pe mulțimea zerourilor locatorului avem K₇₆ = U P² K mod D. Dacă Mₓ este matricea binară de înmulțire cu U(x)P(x)², atunci pentru orice mască b

    bᵀ Mₓ K(x) = (Mₓᵀ b)ᵀ K(x).

Masca transpusă este publică pentru fiecare punct. În [chain.py](chain.py) testăm înmulțirea vectorizată și implementarea scalară din sursa #76 pe toate cele 4.026×12×12 perechi punct–bază–bază. Acolo unde D nu este zero, această egalitate despre K nu este necesară. Amprenta K₇₆ este verificată pe coeficienții reduși modulo D, inclusiv completarea. Acesta este un test al identității de fază. Nu a fost emis circuitul Chien modificat.

### Costul problemei rămase

[Implementarea de referință](involution.py) folosește un algoritm de împărțire cu câturi și temporare. Reutilizează aritmetica din [auditul ieșirii](../astra_exit/check.py) ca să inverseze D′Y modulo A. Pentru o inversare cu rest constant final g, numărătorul auxiliar se împarte și la g. Presupunerea g=1 este permisă la involuția de la secțiunea 1 în scara sa proprie. Nu este valabilă automat aici.

În acest model Φ înlocuiește întreaga ieșire, normalizarea și vechiul convertor S3. Un cost nou pentru Φ se introduce o singură dată. Rămân de plătit calculul lui D′Y mod A, inversarea, completarea, selectarea gradului și revenirea. Exactitatea identității nu garantează un algoritm suficient de ieftin.

## 6. Bugetul pentru un circuit complet

Prețul la Q=889, în miliarde, îl calculăm din scorul cu zero erori al arhivei. Aceeași funcție de scor este folosită de [budget.py](budget.py). Ținând Chien la 43.965,040407 T, înlocuim împreună vechea parte frontală și S3. Subtotalul local este 14.226+47.376+83.832=145.434 T. Include convenția unei singure deschideri și închideri globale de pachet. Cele 108 T sunt cuprinse numeric în prefix și mutate la sfârșitul rutei. Această adunare presupune costul traseului regulat și disponibilitatea controalelor.

| Țintă PROJECTED | Rămân pentru toate costurile lipsă cu S3 înlocuit, T | Din care rămân după minimul de 13.440 T, dacă schimbările sunt separate |
|---|---:|---:|
| <300 B | <129.248,818 | <115.808,818 |
| <290 B | <118.627,223 | <105.187,223 |
| <285 B | <113.316,425 | <99.876,425 |
| <280 B | <108.005,627 | <94.565,627 |

Cifrele sunt rotunjite. Comparatoarele exacte sunt în [registrul de calcul](../receipts/budget.json). Coloana din dreapta trebuie să acopere și orice depășire a minimului de rang. Dacă se schimbă Chien, lățimea sau probabilitatea de eroare, se recalculează bugetul. Un modul comun care evită granițele B și R trebuie comparat cu întreaga sumă înlocuită.
