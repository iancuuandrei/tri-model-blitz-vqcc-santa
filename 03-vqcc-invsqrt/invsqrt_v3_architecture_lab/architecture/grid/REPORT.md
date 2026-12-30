# InvSqrt pe 36 de qubiți · Curbura în cifrele câtului

**Cel mai bun circuit complet verificat rămâne la 59.791,84 puncte așteptate.** Fișierul de control are scorul 59.791,83 în [verificarea existentă](../chair/fusion36/official_default.json), cu 200.540.928 de rulări. SHA-256 corespunde cu [binarul](../chair/fusion36/output/invsqrt.kmb). Distanța până la 58.000 este de 1.791,84 puncte după modelul de cost.

**Rezultatul nou este o coordonată de 17 biți și un program reversibil cu 16 funcții booleene.** Am verificat [tabelele efective](controllers.bin) la dus și la întors pentru toți cei 3.133.452 de x, împreună cu porțile fizice dinainte și de după transformare. Sunt zero erori de fază și de restaurare. Am folosit câte o realizare a măsurărilor auxiliare pentru fiecare intrare. Costul în porți al celor 16 funcții este necunoscut. Pentru această variantă nu există încă un KMB complet și nici o verificare oficială. [Rezultat hibrid](tables.json) · [Cod](tables.py)

## De ce schimbăm coordonata

După normalizare, fie n = x·4ᵏ, q = ⌊√n/8⌋, d = 2q + 1, c = 4d și g = n − c². Păstrăm cele trei excepții de normalizare și de fază pentru x = 1, 2, 3. În vechea cale producem două câturi și evaluăm explicit curbura. În noua cale vrem direct argumentul lui MAIN.

    B = 2²⁶
    p* = B(c/√n − 1)
    H ≈ floor((p* − 1/2)/4), saturat pe 17 biți cu semn
    U = (8H + 5) XOR tag(k)
    tag = 0 pentru k ≤ 7, 1 pentru k = 8, 3 pentru k = 9

Centrul celulei de cuantizare dă 8H + 5. Diviziunea finală primește astfel 2²⁷ + U ≈ 2²⁷ c/√n. Factorul c se simplifică cu divizorul d. Noul cod elimină DIV1, DIV2, FIVE, LIFT și RECOVER din formula centrală. ROOT, CENTRE, MAIN și rutarea fazei rămân.

Identitatea care ne permite să alegem o cifră fără o nouă rădăcină sau împărțire este

    p* ≥ p + 1/2  ⇔  g ≤ floor(c² ((1 + (p + 1/2)/B)⁻² − 1)).

În [mid.py](mid.py) folosim pragul cubic T(p) cu rotunjiri întregi pe etape. Pentru w = 2p + 1 și a = w d² el este

    T(p) = (−(a << 9) + ((3 a w) >> 19) − ((((a w) >> 20) w) >> 24)) >> 31.

Toate deplasările la dreapta sunt aritmetice. T(0) = −1, deci semnul inițial se obține din complementul lui g. Aceasta evită incrementarea pentru negare. Aproximarea cubică și pragul rațional exact sunt distincte. Pentru varianta inițială fără decalaj, [verificarea cu isqrt](inverse.json) găsește 7.527 de diferențe de o unitate la 19 biți. Testul relevant pentru acceptare rămâne eroarea față de faza de referință, calculată pentru fiecare x.

## Cum suprascriem intrarea

[peel.py](peel.py) pornește cu cei 15 biți ai lui g și două poziții zero. Produce H₁₆ = [g ≥ 0] prin X și CNOT. Pentru j de la 15 la 0, prefixul deja scris fixează mijlocul celulei p și i = min(j,14). Valoarea T(p) − g încape în i+1 biți cu semn la fiecare pas. [Intervalele exhaustive](peel.json) justifică lățimile inclusiv lângă capetele domeniului.

    p = (2·(word_semnat >> (j+1)) + 1) << (j+2)
    m = 2ⁱ − 1
    f = 1 XOR bitᵢ(T(p)) XOR [(word AND m) > (T(p) AND m)]
    la j = 15 includem și bitul 14 al lui g în f
    wordⱼ ← wordⱼ XOR f

Aceasta este identitatea bitului de semn al unei diferențe. Pentru j ≤ 14, bitul vechi al lui g este chiar ținta. Controlul citește prefixul, q și biții de sub țintă. Aceeași transformare, aplicată de la j = 0 la 15, recuperează g. Nu se propagă niciun cuvânt de rest între pași. [Simularea cu praguri](direct.json), [cea cu tabele](tables.json) și [cea cu primul rest în porți](anchor.json) au aceleași amprente SHA-256 pentru H, pentru cuvântul de fază și pentru faza efectivă.

Fiecare tabel are 23 de intrări binare și un bit de ieșire. Ordinea în fișier este j = 15…0, câte 1 MiB pe tabel, cu adresa zero pe bitul cel mai puțin semnificativ al primului octet. Cei șapte biți superiori ai adresei sunt q − 128. Ceilalți 16 sunt registrul de 17 biți din care am scos ținta. Formula și încărcarea sunt în [extend.py](extend.py) și [tables.py](tables.py).

## Costul real și condiția de trecere

| Parte din noua variantă | Produse echivalente Toffoli |
|---|---:|
| NORM, ROOT și CENTRE, dus și întors | 182,75 |
| Introducerea scalei prin firul deja disponibil | 0 |
| MAIN, inclusiv returul | 405,50 |
| END, inclusiv refacerea biților | 127,50 |
| **Porți asamblate în jurul celor 16 funcții** | **715,75** |
| 33 de rotații și un T, din marja de fază | 234,775160 |
| **Buget strict pentru toate cele 16 funcții în ambele sensuri** | **< 660,585951** |

    scor = 36 × (715,75 + 234,77516030951054 + C)

C include sinteza, curățarea temporarelor și orice corecție de fază datorată măsurării. Bugetul presupune maximum 36 de qubiți. La fiecare decizie, cele 17 poziții de date, cei 7 biți ai lui q, scala pe 4 biți și marcajul suplimentar lasă 7 poziții curate. Rotațiile sunt calibrate pe faza reală. Marja minimă este 71.635.034 unități de 2⁻⁶⁴ rotații la x = 244.456. Raportul maxim eroare/toleranță este 0,9989761.

[Comparația asamblărilor](outside.json) arată două economii la MAIN. Utilizarea temporară a firului U₂ aduce 7,50 produse în corp și încă 2,25 în primele patru rânduri. U₀ și U₁ rămân disponibile pentru scară. FOLD_K economisește 4 produse față de interfața inițială de 19 biți. Aceste măsurători privesc porțile din jurul transformării.

## Ce putem elimina dintre implementări

| Implementare testată | Ce știm pentru transformarea centrală |
|---|---|
| Rest și prag absolut la fiecare pas | Cel puțin 670 de produse dacă ambele sensuri explicitează aceste valori și interfețele sunt curate. [Rang GF(2)](cuts_mid.json) |
| Primul rest în porți, apoi celelalte resturi | 452,50 măsurate plus minimum 215. Total ≥ 667,50. [Porți](first.json) · [Verificare](check_mid.json) |
| Primul rest în porți și 15 controale separate | 452,50 plus cel puțin 278 pe intrări legale. Total ≥ 730,50 în acest model. [Verificare](anchor.json) · [Grade](degree.json) |
| Scriere directă, pragul cubic impus inclusiv pe codurile imposibile | Cel puțin 678 dacă fiecare predicat este sintetizat separat în ambele sensuri. [Calcul](degree.json) |
| **Scriere directă, tabele completate pe codurile imposibile** | **Cel puțin 640 în modelul separat**, cu doar 20,59 până la plafon. Costul realizabil este necunoscut. [Certificat](forms.json) |

În primul prototip al pragului, o implementare cu o parte liniară și două tabele costa 2.427 de produse. [forest.py](forest.py) exprimă ⌈q(q+1)/4⌉ prin 64q și 27 de diferențe XOR. Le împărțim în patru grafuri fără cicluri. Fiecare muchie poate folosi firul copilului ca sursă, iar după adunare inversăm schimbarea de bază. Cu decalajul de jumătate de unitate și [cele două ieșiri reziduale](vector.py), primul prag costă 219 la dus și 233,50 la întors. Este un cost măsurat pentru o singură etapă.

### Ce demonstrează limitele

Rangul GF(2) se calculează pe 32.768 de martori valizi. Pe o ramură fixată a măsurătorilor, fiecare produs nou crește rangul funcțiilor disponibile cu cel mult unu. Un eșantion poate da o limită inferioară, fără să demonstreze corectitudinea întregii funcții. La scrierea directă, stocarea simultană a tuturor biților unui prag și a stării curente ar cere până la 43 de fire independente în primele rânduri. [Ranguri pe rând](peel_cuts.json)

Fiecare control are 8.388.608 adrese posibile și numai 2.350.089 sau 2.350.090 adrese atinse. Prin eliminare GF(2) pe adresele libere am anulat coeficienți de grad înalt în forma algebrică normală. [Tabelele alese](extension3.json) au grade 20, 19, …, 19. Pentru primul control, q = 128…191 și g = −8.192…8.191 dau un subspațiu afin de dimensiune 20 format exclusiv din intrări legale. Cele 526.201 rezultate egale cu unu au paritate impară. Gradul 20 este astfel minim pentru acest control. [Martor](certificate.json)

O funcție de grad d cere cel puțin d−1 produse într-o rețea XOR–AND. Putem fixa câte o intrare afină a primului produs rămas pentru a-l elimina. Dacă partea de grad d supraviețuiește pe orice subspațiu de codimensiune r, limita crește la d−1+r. [forms.py](forms.py) testează dacă produsul exterior al formei de grad maxim cu una sau două forme liniare independente se poate anula. Pentru r = 2, orice pereche independentă dă o matrice alternantă de rang 2. În nucleele enumerate, rangul minim nenul este 20 sau 22. Primul control suportă o restricție, celelalte 15 suportă câte două. Rezultă 20 de produse pe control și sens, în total 640.

Această limită presupune cele 16 funcții **exact așa cum sunt completate în fișier**, evaluate separat, cu ținta exclusă din control, temporare curate și fără produse păstrate de la altă cifră. Pentru completări arbitrare pe adresele neatinse, martorii de pe domeniul legal justifică numai 314 în același model. Limitele nu exclud sinteza simultană, alte completări sau o arhitectură care păstrează produse între decizii. Cele 57.578.151 de monomii ale dezvoltării brute arată de ce gradul redus, singur, nu oferă un circuit ieftin.

## Cele patru piste Gemini 4 Neon

Am confirmat `gemini-4-neon-xhigh` pentru toate cele patru execuții. Rapoartele de mai jos descriu experimente independente. Valorile de bloc nu sunt adunate între variante.

- [Möbius și Padé](../grid_pade/REPORT.md). Pentru divizorul deplasat cu b = 9 și f₂ = 2, am reprodus local 601,375 produse pe 43 de qubiți pentru DIV2. Varianta cu 42 nu încape în implementarea testată. [Reverificare pe 16.384 de intrări](pade.json)
- [Cifre redundante și transformarea restului](../grid_digits/REPORT.md). O variantă trece numeric, dar prototipul parțial cu patru adunări costă 112,50 față de bugetul condiționat de 62,69. [Măsurători](../grid_digits/proto_results.json)
- [Centrul celulei](../grid_center/REPORT.md). Pentru α = 2, modelul cu termen cubic trece testul de fază, însă 2.398 de intrări depășesc lățimea de 18 biți pentru D. [Rezultate](../grid_center/exp_lp_clean.json)
- [Ultima împărțire](../grid_terminal/REPORT.md). Întârzierea unui bit constant a redus MAIN cu 11,25 în prototipul liniar. Am integrat aceeași idee pe U₂, cu o economie măsurată de 9,75 în [varianta noastră](late.py).

## Reproducere și pasul următor

Am folosit Python 3.13, NumPy 2.5.5 și SciPy 1.18.1, câte un fir pentru bibliotecile numerice. Din directorul `grid` al arhivei, `python -B verify.py` verifică fișierul de control, cele 16 tabele, gradele, martorul de un milion de intrări și un test hibrid scurt. `python -B verify.py --full` reia fiecare x. Pentru regenerarea funcțiilor, rulați `python -B extend.py 3`, apoi `python -B forms.py` și `python -B tables.py`. Ultimul script regenerează tabelele dacă fișierul lipsește. Arhiva include rapoartele și măsurătorile celor patru piste ca anexe. Singurul KMB este controlul inițial.

**Următorul experiment pe care l-aș face este sinteza comună a primelor două cifre.** Începem cu adresele valide ale perechii și lăsăm libere valorile neatinse. Putem păstra temporar un produs între actualizările lui H₁₅ și H₁₄. Testul urmărește simultan costul dus–întors, maximum șapte auxiliare și restaurarea tuturor biților. Pentru o pereche, media disponibilă este de 82,57 produse, cu posibilitatea de a compensa între perechi.
