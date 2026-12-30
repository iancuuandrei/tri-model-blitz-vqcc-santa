<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ce costă cele două arhitecturi

Toate scorurile de programe neconstruite sunt **PROJECTED**. Estimările de aici sunt eliminatorii pentru programele cu separarea și tarifele specificate. Nu sunt limite pentru toate circuitele reversibile. Rezultatele **VERIFIED** sunt fie teste efective de porți în domeniul indicat, fie calcule exacte ale unui model declarat.

## 1. Bugetul întreg

La zero erori observate păstrăm R₀=1,1912604648115832 și limita strictă T(Q)=300·10⁹/(R₀ Q²). Pentru S3 izolat se scad 236.340,159951 T din plafon, pentru frontul S→(D,N) se scad 132.891,804150, iar pentru S→(D,K) se scad 43.965,040407. Aceste cantități sunt reconstituite din etapele arhivate. Dacă o propunere modifică și alte etape sau distribuția măștilor, sunt necesare alte prețuri. [Toate lățimile și pragurile întregi](../receipts/width.csv) · [Parametri și exemple](../receipts/budget.json).

La 889 Q sunt libere 24 de fire pentru un S3 compatibil și 49 pentru un front nou. La 960 Q bugetele sunt respectiv 95 și 120. Aceasta explică de ce un presupus S3 de 50.000 T ar fi sub 300 B la 913 Q, dar ar da 301,401 B la 940 Q. Pentru aceleași etape fixe, 937 Q este ultima lățime admisă la 50.000 T, iar 963 Q la 35.000 T.

## 2. Programul A cu produse separate

Pentru n=17, s=∑ₘ₌₀¹⁶m=136. În ramura de referință cu toate scăderile de grad egale cu unu, tariful unei înmulțiri scalare separate este 42 T în baza din #76. Cele două parcurgeri ale locatorului în fiecare sens cer 4s produse, actualizările resturilor celor două părți drepte încă 4s, iar produsele scalare din completarea momentelor încă 4s. Pentru fiecare aplicare a unui factor sau a inversei lui taxăm numai un produs, cu toate controalele oferite. Cele două componente ale câtului locatorului costă 8n în total, cele două câturi ale sarcinilor 4n și cele două scalări ale fiecărei coordonate de frontieră 8n. Pentru ultima categorie folosim h/aₙ, apoi, după adunarea produsului scalar, împărțirea la bₘ. Sunt apeluri distincte.

    (12×136 + 20×17)×42 = 82.824 T > 82.307,698458 T.

Modelul oglindește transformările la întoarcere. Nu include formarea inverselor, corecția celui de-al doilea coeficient al câtului, pregătirea inițială, împachetarea ieșirii, programarea salturilor sau plata fazelor. Chiar cu aceste omisiuni favorabile ar rezulta 300,486087 B la 889 Q. O factorizare cu produse comune poate ieși din această clasă. [Cod și registru](euclid17.py).

## 3. Repararea tăieturii din R7

În variabila z=1/X scriem seria S de la gradul zero. Pentru tăietura m alegeți fracția redusă N₁/D₁ care reproduce primele 2m momente, cu D₁(0)=1, și cofactorii normalizați astfel încât

    N₁ Q₁ + D₁ P₁ = z^(2m−2).

Se ia ultimul convergent de grad cel mult 18 accesibil din primele 36 de momente. Ordinul m poate fi mai mic decât 18. Pentru r=35−m punem

    E = (D₁ S + N₁) / z^(2m)
    C = (Q₁ S + P₁) / z^(2m−2)
    F = E / C mod z^(2r).

Diviziunile prin puteri ale lui z elimină prefixe zero. Relația determinantului dă D₁ C+z²Q₁E=1, deci C(0)=1 și 1/C=D₁+z²Q₁F. Nu există împărțire prin Q₁(0) sau F(0). Forma este echivalentă cu forfecarea din [R7](../../pair_council_07/gemini_workspace/hgcd_lifting.py). Dacă Δ este diferența dintre coada lui S și predicția din fracția stângă, H=D₁²Δ și A=z²Q₁/D₁, atunci F=H/(1+AH). Reaplicarea aceleiași transformări restituie H. Calcularea predictorului și a coeficienților ei are cost.

Odată obținută fracția dreaptă N₂/D₂ pentru F, unirea matematică dă

    N = N₁ D₂ + z² P₁ N₂
    D = D₁ D₂ + z² Q₁ N₂.

Înmulțirea cu adjuncta matricei restituie N₂,D₂ dacă stânga este disponibilă. Această condiție este critică. O pereche quantum auxiliară care ar păstra stânga nu este inclusă gratuit într-un candidat. În [lifting.py](lifting.py) această inversă se verifică prin referință pe cuvinte cu acces la stânga. Nu este dovada unui program de suprascriere a unirii.

**VERIFIED, test la nivelul superior.** 102.362 de cazuri ponderate folosesc m=18, 38 folosesc m=17. Toate cele 38 au fost trimise separat implementării originale din R7. Aceasta raportează non_normal_pade_order_lt_2m pe fiecare. Cele 14 cazuri istorice folosesc m=18. Au apărut 30 de cazuri cu Q₁(0)=0 și 57 cu F(0)=0 dar coada F nenulă. Noua formulă și inversa au trecut pe toate. Din 631 de cazuri construite, 154 nu avansează la limita de 18. Pentru acestea se verifică doar transformarea identitate a tăieturii. Soluția completă pe cuvinte din direct.py le tratează prin salturi mai lungi. [Rezultate](../receipts/lifting.json).

## 4. Ce ascundea estimarea de 46.200 T

În R7 o extrapolare pe ramura normală a însumat 1.100 de înmulțiri pe sens. O confruntăm cu o implementare în care fiecare operație de serie se face separat, asupra domeniului întreg al acelui subprogram, la tariful de 42 T. Într-un arbore binar echilibrat cu 35 de frunze, modelul din [price.py](price.py) dă 554 produse la reuniri, 232 la predicție, 174 la acțiunea lui D₁² pe cele două parități, 135 la construirea coeficientului A, câte 189 la AH și la produsul final. Suma de 1.473 dă **61.866 T pe sens** înaintea costurilor lipsă. Recalcularea se referă la acest algoritm separat. Nu dovedește că orice variantă de Half-GCD are acest preț.

Justificarea tarifelor este următoarea. Un produs trunchiat la l coeficienți cu primul vector de lungime p≤l cere cel puțin l+p−1 produse biliniare separate când cele două argumente sunt libere. Dintre formele stângi se pot alege p−1 independente împreună cu funcționala termenului constant. Se alege apoi primul vector cu termen constant unu, anulând acele p−1 forme. Înmulțirea sa trunchiată este inversabilă pe l coordonate, deci mai sunt necesare l produse. Pentru o fereastră de s rezultate consecutive ale convoluției cu un vector de lungime m, aplatizarea în celălalt operand dă m+s−1, fiindcă toate acele coordonate apar cu coeficienți liniari distinct identificabili. Această argumentare nu justifică adunarea rangurilor dacă etapele se suprapun. Pentru diferența dintre memorie redusă și reversibilitate ne-am raportat la operațiile studiate de [Giorgi, Grenet și Roche](https://arxiv.org/abs/2002.10304) și la [acumularea pe registre ocupate](https://arxiv.org/abs/2307.12712).

La rădăcina 18+17, păstrarea lui A ca 32 de cuvinte suplimentare ar implica 1.224 Q. Păstrarea celor 33 de coeficienți neconstanți ai lui C ar implica 1.236 Q. Numai coloana Q₁ de 18 cuvinte, dacă rămâne suplimentară, ar duce la 1.056 Q înainte de orice altă cerință.

## 5. Căutarea la lățime variabilă

Am comparat și o altă schemă bazată direct pe E/C. La fiecare n=m+r, L=2r. Cu b cuvinte disponibile, prețul local în produse de corp este

| Operație | Tarif în model |
|---|---:|
| Unirea celor patru produse separate cu termenul constant al numitorilor eliminat | 3(n−1)+[m≥2] × (n−2) |
| E, produs de mijloc | m+L−1 |
| Coeficienți ai lui C în pachete fără partajare între pachete | L−1+⌈(L−1)/b⌉(m−1) |
| Împărțirea triunghiulară în loc la C, cu toate reconstrucțiile subblocurilor oferite | T(L) |
| Refacerea separată a lui Q₁ din N₁,D₁ prin Euclid scalar, m≥2 | m(m−1)+2m−4 |

T(1)=0 și T(L)=L−1+min₀<ⱼ<ᴸ(T(j)+T(L−j)). La coeficienții lui C, un pachet de k forme independente cere cel puțin k+m−1 produse în modelul separat. Orice combinație nenulă de coeficienți are rang m deoarece primele m translații ale unui polinom nenul sunt independente. După anularea a k−1 contribuții de ieșire rămân cele m necesare. Nu presupunem stocarea simultană a întregului C. La Q₁ se taxează ∑₁ᵐ⁻¹j actualizări de rest, m−1 produse pentru termenii constanți ai câturilor și ∑ⱼ₌₂ᵐ⁻¹(j+1) pentru recurențele vectorului invers. Inversările folosite în acea refacere sunt încă oferite gratuit.

Pentru fiecare tăietură, stânga se calculează cu b cuvinte. În varianta de păstrare a lui Q₁, dreapta și pachetele de C au b−m. În varianta de refacere taxăm o singură reconstrucție pe sens și îi acordăm chiar stocarea gratuită. Recursia are nevoie de o frunză activă în fiecare subarbore. Numărul de cuvinte întregi care trebuie păstrate libere la toate nivelurile copilului este ⌈(43−((Q−840) mod 12))/12⌉. Toți arborii ordonați cu 35 de frunze sunt reprezentați prin aceste subprobleme. Numărul lor Catalan este 812.944.042.149.730.764. Nu am enumerat fiecare arbore separat.

**VERIFIED, frunză izolată.** Pentru perechea (a,b), [leaf.py](leaf.py) transformă b în b/a pe a nenul și lasă b intact când a=0, semnalând nevoia de prelucrare ulterioară. Două teste reversibile de zero costă 22 T, o inversare cu norme păstrate 66 T și produsul 42 T, în total 130 T pe sens și 43 de fire auxiliare. Am verificat toate cele 124 de măști pe intrare, pe lotul de 102.414 și pe 12.288 exemple suplimentare cu toți numitorii posibili. Cele 21 de numitoare inițiale nule au nevoie de un pas ulterior. [Recipisă](../receipts/leaf.json).

**PROJECTED, rezultat.** Fără costul real al frunzei și fără rezervarea de spațiu, cea mai favorabilă estimare pentru frontul nou apare la 889 Q cu 181.104 T și 295,620193 B. Plata diferenței de 35×2×(130−42)=6.160 T o mută la 301,419698 B. După rezervarea și reoptimizarea spațiului, minimul aceluiași model este 303,317718 B la 889 Q, cu 189.280 T la front și etapele rămase conform arhivei. În intervalul 920…1.150 minimul este 314,338033 B la 920 Q. Nu este un candidat pentru build. Reconstrucția datelor inițiale după ce stânga a fost suprascrisă, programul coerent pentru toate salturile, curățarea completă, toate fazele și compilarea rămân neprețuite. [Toate cele 262 de lățimi](../receipts/screen.csv).

## 6. Varianta directă

În implementarea separată a celor două sisteme H, acordăm 304 produse la proiecții, 304 la expandare, 34 la blocul diagonal, 150 la construcția polinoamelor, 136 la fiecare trecere de resturi și 50 la calculul capetelor. Adică 1.114 pe sens, 93.576 T în total. Cu cele 31.584 T reale ale bazei, aceasta ar ajunge la 125.160 T. Primul pivot fizic de 622 T nu se adună din nou. Este o probă a altei implementări pentru începutul eliminării.

În acest model frontul produce D,N și chiar acordăm S₀…S₃₄ fără cost la ieșire, în loc de a cere reconstrucția lor. Ansamblul depășește 300 B pe tot intervalul. Scorurile sub 300 din coloanele care acordă stocări incompatibile sau cofactori gratuiți sunt exclusiv experimente de sensibilitate. Nu le folosim ca dovadă de fezabilitate.

Un progres real ar schimba recurența. Exemplele relevante sunt o interfață în care Q₁ apare fără bancă și fără reconstrucție, un produs comun pentru E și C sau o ieșire care produce D și valorile prin aceeași factorizare. Nicio limită de mai sus nu le exclude.



## 7. Asamblarea frontului nou cu S3 alternativ

Acesta este un test al capcanei de a combina două subtotaluri. Pe 889 Q, 189.280 T pentru front plus 82.824 pentru S3 plus 43.965,040407 pentru scanare ar însemna **297,572099 B PROJECTED**, dar lipsesc operațiile de la frontierele lui S3. Prima trecere de test a găsit și o permutare necesară. Cuvântul constant, calculat pe ultimul registru, trebuie readus la început. Cele 816 SWAP de biți din testul final includ ambele sensuri ale acestei rotații.

Am legat interfața monică neponderată. D are coeficient dominant unu, deci avem 35+35 cuvinte pe 840 de fire. În [joint.py](joint.py) N se obține din D și primele momente prin ecuația-cheie, apoi se verifică prin amprenta (D,N) din direct.py. Nici acest calcul, nici rezolvarea blocului central prin momente nu primesc cost zero. Cele două părți sunt prețuite în subtotalurile de mai sus. La ieșire verificăm amprenta comună (D,K₀), ecuația de la fiecare capăt, toate cele 70 de momente și revenirea pe firele de date. În test, scanarea este reprezentată de o fază liniară martor, cu prețul de scanare tratat separat. Primul și ultimul apel se bazează pe [pair67.py](../../source76/pair67.py) și pe tensorul Apache-2.0 al aceleiași surse.

| Porți executate la cele două frontiere | VERIFIED pe sens | Dus și retur |
|---|---:|---:|
| Separarea simultană y₀ și B cu A comun | 1.173 | 2.346 |
| Refacerea B₀=B+γA | 714 | 1.428 |
| Coeficientul constant H+∑ᵢ B₀,ᵢ F₀,ᵢ₋₁ | 714 | 1.428 |
| Ceilalți 34 de coeficienți prin matricea triunghiulară a lui L inversat | 5.922 | 11.844 |
| **Total** | **8.523** | **17.046** |

[Recipisă](../receipts/joint.json). Zero auxiliare suplimentare și zero măști HMR la frontiere, pe cele 102.414 intrări. Aceste operații nu includ pivoții și împărțirile interioare. Prețul cu același tarif urcă la **313,620536 B PROJECTED**. Chiar acordând gratuit toate cele 14.280 T de normalizare ale programului A, mai rămân 68.544+17.046=85.590 T pentru S3, iar cel mai bun punct din cele 262 este **300,176228 B PROJECTED**. Diferența de 187,182 T nu este decalajul unui circuit real. O abordare care schimbă baza înainte de a ajunge în aceste registre poate modifica inclusiv prețul de 17.046 T.
