<!-- SPDX-License-Identifier: Apache-2.0 -->
# Trei teste structurale pentru S3

Rezultatele de mai jos sunt **VERIFIED** în modelele precizate. Prețurile unor componente presupuse sau ale unor programe încă neconstruite sunt **PROJECTED**. Fiecare restricție contează. Niciun rezultat nu stabilește un optim al circuitului complet.

## 1. Mutarea înmulțirii prin interpolare

În [cross_move.py](cross_move.py), mᵢ=X²+X+dᵢ, R=∏ⱼ>ᵢmⱼ, R₀=∏ⱼ>ᵢ(dᵢ+dⱼ). Coeficienții de interpolare sunt

    λⱼ = R₀ / ((dᵢ+dⱼ) ∏ₖ>ᵢ,ₖ≠ⱼ(dⱼ+dₖ)).
    Vⱼ = Cⱼηⱼ mod mⱼ.

Apelul direct_cross multiplică q cu suma ponderată a Vⱼ, **după** interpolare, modulo mᵢ. Mutarea lui q în fiecare modul local mⱼ păstrează coeficientul în X, dar schimbă termenul constant cu

    q₁ ∑ⱼ λⱼ(dᵢ+dⱼ)Vⱼ,₁.

Identitatea rezultă imediat din X²=X+dⱼ. În [recipisă](../receipts/cross_move.json) există și prima intrare completă la care am găsit abaterea. Reziduul calculat greșit (619,426) diferă cu 2.460 de cel cerut (3063,426) în prima componentă, prin XOR. La primul nivel diferă 204.688 din 204.800 de rânduri ponderate și 28 din 28 istorice. Corecția funcționează pe ambele rânduri și toate cele șapte niveluri. La ieșire am verificat D′K=P²N modulo D.

**VERIFIED, ranguri.** Fie s numărul de cuvinte scalare din sufix, între 14 și 2. Matricea termenilor q⊗C necesari înainte de a vedea η, cu câte un rând pentru fiecare coordonată de intrare și ieșire a contracției, are rang 2s peste F. Dacă adăugăm evaluările plătite pentru E și refacerea capului, obținem 2s+3 în locul celor s+3 existente. Proiecția în X este deja disponibilă. Termenul constant adaugă s direcții independente. [Astra](../astra_fusion/REPORT.md) a obținut separat dimensiunea 28 la primul nivel.

**PROJECTED, filtru de cost.** Presupunem că se materializează toate aceste direcții înainte de cele două contracții și se plătește fiecare produs scalar separat la 42 T. În a doua fază rămâne aplicarea unei matrice arbitrare de dimensiune 2×s la două coloane. Aplatizarea are rang 2s. Un algoritm cu exact 2s produse ar impune o bază de matrici de rang unu pe acea felie, dar fiecare matrice nenulă acționează asupra ambelor coloane independente și are rang cel puțin doi. De aici rezultă minimum 2s+1 produse. Acordând inclusiv cele 99 T de restaurare a capului, marjele teoretice pe dus sunt −333, −249, −165, −81, +3, +63, +117 T. Suma părților pozitive este 183 T. Câmpul de 366 T din fișier este doar dublarea ipotetică, fără valoare de limită la retur, unde source_reentry are alt contract. Niciuna dintre marje nu este realizată. Fuziunea [BRIDGE.md](BRIDGE.md) schimbă momentul în care intervine η, ieșind din această clasă.

## 2. De ce subspațiile de rang 12 și 48 nu dau automat circuite de 12 și 48 de porți

Cele opt apeluri xform3_polarized cheltuiesc 11.040 T statice în #76. Păstrăm cele 25 de produse mixte pe rând și punct și studiem corecțiile pătratice pure G și U. Sunt 96 de puncte în total și 24 de unități. Pentru G se folosesc 20 porți pe punct, pentru U se folosesc 80 pe unitate. Testul nou unește cele cinci evaluări de extensie într-o singură problemă de algebră binară per corecție. [Cod](lift_test.py) și [rezultate](../receipts/lift.json).

Polarizarea produsului a(x)b(x) este matricea alternantă a⊗b+b⊗a, de rang doi dacă formele sunt independente. Termenii afini sunt liberi. Fie S spațiul tuturor celor 20, respectiv 80, de astfel de matrici folosite de sursă. Sunt independente. S este suma directă a cinci blocuri de dimensiune 4, respectiv 16. Ieșirile au doar rang 12, respectiv 48, dar pe oricare trei blocuri proiecția are rang complet 12, respectiv 48. Pentru U ajung primele nouă puncte din sursă.

### Enumerarea tuturor matricilor de poartă în S

Elementul ω=70 satisface ω²+ω+1=0 în baza sursei. Toți generatorii lui S sunt invarianți la înmulțirea simultană a intrărilor cu ω. Pentru o matrice polară de rang doi invariantă, spațiul coloanelor ei este un plan binar invariant. Înmulțirea indusă pe covectori nu are puncte fixe nenule. Prin urmare planul este de forma ⟨a,ωa⟩, cu trei alegeri echivalente ale primului vector. Pe un plan binar există o singură matrice alternantă nenulă cu acest spațiu de coloane.

Pe 12 biți am enumerat toate cele 1.365 de plane. Doar 25 sunt în S, câte cinci pe fiecare bloc. În cazul U, restricțiile la fiecare jumătate coincid cu S de la G. Proiecția fiecărui plan pe o jumătate este zero sau un plan dintre cele 25. Rămân 2×25+3×25²=1.925 de candidați. Sunt admise 425, câte 85 pe bloc. Niciunul dintre ei nu atinge simultan două blocuri. Rezultă exact 20 și 80 de porți minime dacă generatorii noi rămân în S, chiar cu distribuire arbitrară spre ieșiri.

### Extensie cu cel mult două direcții noi modulo S

Aici păstrăm numai generatoare de rang doi invariante la ω. În cazul G, clasele nenule modulo S au 1.280 de clase cu câte un plan și 30 cu câte două. La U folosim proiecția pe cele două jumătăți. Când prima clasă diagonală este nenulă, sunt cel mult două alegeri ale primei linii. Pentru fiecare astfel de a normalizat, aplicația b ↦ blocul mixt al planului (a,b), modulo vechile forme mixte, are nucleul zero. Testul a verificat toate cele 1.340 de linii exterioare. Schimbarea jumătăților tratează cazul simetric. Dacă ambele clase diagonale sunt nule, testul găsește 1.500 de clase exterioare distincte cu câte un reprezentant. Astfel fiecare clasă nenulă conține cel mult două plane în ambele probleme.

Pentru e=1 sau 2 dimensiuni suplimentare, n porți exterioare distincte satisfac n≤2(2ᵉ−1). Contribuția lor care revine în S are dimensiune cel mult h=n−e. Fie kᵢ deficitul de porți interne față de dimensiunea blocului i, limitat inferior la zero. Pe orice trei blocuri cu deficit, rangul deplin obligă suma deficitelor să fie cel mult h. Aceeași concluzie pentru unul sau două blocuri rezultă prin proiecție. În consecință ∑kᵢ≤h+2⌊h/3⌋≤n. În acest model nu există reducere nici cu cele două direcții suplimentare.

### Limita de 18 pentru G chiar cu plane arbitrare

În acest paragraf eliminăm ipoteza de invarianță și restricția la S, dar corecția G rămâne separată, de adâncime multiplicativă unu. Cele 4.095 de combinații nenule ale celor 12 ieșiri dau 10 forme polare de rang 6, 210 de rang 8, 1.545 de rang 10 și 2.330 de rang 12. Dintre cele 45 de perechi de forme de rang 6, doar 10 au suma de rang cel mult 8.

Dacă ar ajunge 17 porți, eventual completate cu porți nefolosite, vectorii coeficienților de ieșire ar forma un cod binar liniar de dimensiune 12 și distanță cel puțin 3. Fie E mulțimea celor 17 coloane nenule distincte din matricea sa de control de rang 5. O triplă din E de sumă zero reprezintă un cuvânt de greutate trei și deci una dintre cele zece forme de rang 6. Sunt cel mult 10 triple.

Pentru f indicatorul lui E și transformata Walsh nenormalizată avem ∑ f̂³ = 32·6·număr_triple și ∑ f̂²=32·17. Sunt identități de ortogonalitate pe grupul binar. Scoțând coeficientul trivial 17, cel mai mic coeficient este cel mult (32·60−17³)/(32·17−17²) = −11,737… și este impar, deci cel mult −13. Cel mult două puncte rămân în hiperplanul par. Două puncte pare și 15 impare ar crea cel puțin 2×7=14 triple. Rămân un punct par și toate cele 16 impare, care dau opt triple prin același punct. Fiecare dintre cele 28 de perechi de triple ar da prin sumă o formă de rang cel mult 8, deși lista are doar zece asemenea perechi. Contradicție.

**PROJECTED.** Chiar atingerea a 18 în loc de 20 la fiecare dintre cele 96 de puncte ar da cel mult 192 T. Acest rezultat nu limitează un martor mixt diferit, produse în cascadă sau o resinteză comună a mai multor familii.

## 3. Verificarea independentă a variantei 3B de la Neon

[Neon](../neon_walk/REPORT.md) a comprimat faza unei împărțiri într-o urmă scalară. Scriem (a,c) pentru numitor și (T₀,T₁) pentru combinația liniară de ținte dependentă de măști. În F avem N=a²+ac+δc² și X=T₀c+T₁a+σ. La coborârea spre corpul de ordin 64 avem C=N₀²+N₀N₁+δ′N₁², R=N₀X₁+N₁X₀. Programul plătește 99+42+17=158 T față de 218, dar păstrează 24+12+9 fire în plus. [Test independent](trace_width.py) și [recipisă](../receipts/trace_width.json).

### Lățime indiferent de ordinea celor 42 de produse

Păstrăm tensorul concret din al doilea pas și nu recalculăm produsele sau controalele. Controalele rămase și rezultatele parțiale sunt accesibile liniar, cu cele 865 fire externe ocupate și nefolosite pentru stocare suplimentară. Toate cele 42 de matrici de produse sunt independente. Pe fiecare dintre cele trei porturi, în fiecare grup de șase, minimele rangurilor pentru 0…6 termeni sunt 0,1,2,2,3,3,3. Oricare patru dintre cele șapte grupuri sunt în sumă directă, verificat pe toate cele 35 de cvadruple la fiecare port.

După t produse, fie kᵢ câte au fost calculate din grupul i. Pentru fiecare port de control adunăm cele mai mari patru ranguri minime ale submulțimilor de mărime 6−kᵢ. Pentru ieșire procedăm la fel cu kᵢ. Cele două intrări sunt independente, iar ieșirile parțiale au componente pătratice independente de controalele liniare. N și X pot varia independent cât timp numitorul este nenul, condiția N≠0 nu produce identități suplimentare de grad doi. Am verificat toate cele 1.716 distribuții neordonate. După zece produse rezultă minimum 30 de fire, deci Q≥895 în această familie. Distribuția (0,0,0,0,0,4,6) dă limita 12+12+6. Nu am construit un program la 895.

### Plata prin refacerea controalelor după phase17

Analizăm separat schema care măsoară C,R și le plătește folosind numai CZ pe proiecții liniare disponibile din N,X. La orice mască nenulă pe R, forma pe N,X are rang polar 24 chiar și cu masca pe C, prin blocul mixt nesingular. Trebuie regăsite toate cele 24 de coordonate. Cu C,R și cele nouă fire ale phase17 în 24 de ajutoare pot rămâne doar trei proiecții. Presupunem că restul sunt refăcute prin AND de forme afine ale datelor inițiale, fără reutilizarea altor produse exterioare, iar combinațiile de ținte sunt libere pe întreg domeniul local.

Cel puțin nouă direcții independente ale lui X trebuie produse fără ajutorul celor trei proiecții păstrate. Orice combinație nenulă are rang polar 48 pe a,c,T₀,T₁, verificat prin rangul împerecherii scalare pentru fiecare mască. Fiecare combinație cere minimum 24 de AND. Pentru un cod binar de dimensiune nouă și distanță cel puțin 24, limita Griesmer dă 24+12+6+3+2+1+1+1+1=51. Pentru a o vedea, se elimină suportul unui cuvânt minim de greutate d. Dimensiunea scade cu unu și distanța rămasă este cel puțin ⌈d/2⌉, alegând dintre fiecare cuvânt și suma lui cu cel minim. Se repetă argumentul.

**PROJECTED.** Chiar dacă rezolvăm gratuit suprapunerea la dus, acest mod de refacere separat dă cel puțin 209 T pe ramura în care masca lui R este nenulă. Nu evaluăm aici o medie taxată. Un program care plătește semnul direct fără refacerea acestor coordonate, sume combinate cu alte datorii, controale care folosesc rezultate neliniare sau o altă descompunere nu este exclus.



### Aducerea combinației de ținte pe un registru ocupat

Testul Neon pornește de la perechi normalizate și compune în simulator T=∑μᵢtᵢ folosind coeficienți clasici derivați din măști. [trace_route.py](trace_route.py) repetă testul cu scara din F10 și implementează distinct transformarea reversibilă de intrare și ieșire. Pentru fiecare intrare alege una dintre cele opt adâncimi, prin indicele public al exemplului, și verifică separat un apel cu trei ținte și unul cu o țintă. Nu sunt 16 execuții pentru fiecare exemplu.

Se comută pe primul loc prima țintă cu multiplicator nenul, prin permutări controlate doar de date clasice. Matricea binară de înmulțire cu μ are 24 coloane. Reducerea la identitate folosește un program fix de 828 de adunări posibile de rânduri cu condiții clasice. Ordinea inversă aplică înmulțirea direct pe cuvântul țintei. Se adună celelalte valori prin CX condiționate de aceleași măști și la final se inversează totul. La lipsa pivotului, porțile care ar citi T folosesc proiecția nulă. Masca scalară rămâne activă. Nu se măsoară țintele. Limitele de 4.248 și 1.656 CX condiționate includ restaurarea celor două interfețe.

**VERIFIED, simulare locală.** Fiecare familie a primit 102.414 exemple în scara F10, cu măști aleatoare și cazuri direcționate pentru toți pivoții, dintre care 907 fără pivot în fiecare familie. Toate valorile inițiale sunt restituite. Cele două calcule independente ale numărătorului și fazei coincid, cu 9.217.260 de coeficienți HMR verificați în total, fără dublarea numărului prin retestarea acelorași semne. Calculele condițiilor clasice sunt simulate. Nu există un preț final al programului clasic sau o validare a dimensiunii lui. Transformarea liniară nu are nevoie de qubiți noi. Calculul dual propriu-zis păstrează vârful local de 910 Q. [Rezultate](../receipts/trace_route.json).



## 4. Două rânduri cu același operand în direct_cross

**VERIFIED, demonstrație directă pentru contracția internă.** Ne interesează tensorul peste F care produce concomitent xᵀAy, xᵀBy, xᵀAz, xᵀBz. Fie s=2k cu k locuri. A este inversabilă, iar pe fiecare bloc de două dimensiuni A⁻¹B are polinom caracteristic X²+dⱼ⁻¹X+dⱼ⁻¹. Fiecare factor este ireductibil. La k>1 produsul lor este reductibil, fără rădăcini în F. Distincția este necesară la interpretarea rezumatului [Neon](../neon_cross/REPORT.md).

Iată o limită fără a presupune independența copiilor care au x comun. Într-o scriere cu t produse scalare considerăm matricea de forme pe (y,z). Ea are rang 2s, deoarece A este inversabilă, iar cele două rezultate cu A separă toate intrările. Extindem scalarii la un corp de descompunere și alegem un x nenul astfel încât xᵀB=λxᵀA, cu λ în afara lui F. Rezultatul la acest x are imagine de dimensiune doi, generată de (1,λ,0,0) și (0,0,1,λ).

Selectăm cele h produse cu factor stâng nenul la x. Coloanele lor de ieșire sunt definite peste F. Spațiul lor conține atât imaginea de mai sus, cât și conjugata sa prin Frobenius, deci are rang patru. Înmulțirea fiecărei coloane cu factorul stâng nenul păstrează rangul. Ca produsul cu matricea formelor active de pe (y,z) să aibă rang doi, aceasta din urmă poate avea rang cel mult h−2. Cele t−h forme inactive pot adăuga cel mult t−h la rang. Rezultă 2s≤t−2, deci **t≥4k+2**. Două contracții separate cu s+1 produse fiecare ating limita scalară. Pentru un singur rând același argument cu o singură direcție și conjugata ei dă t≥2k+1.

Acest argument privește doar contracția înainte de înmulțirea cu q și doar algoritmi biliniari peste F. Pentru k=1,2 este mai ieftin să calculăm direct în extensie cu 99 T pe loc decât cu 42 T pe produs scalar. Fuziunea locală din BRIDGE schimbă numărul de locuri la intrare. Este compatibilă cu limita.

## 5. Returul Hermite cu o singură inversă de normă

**VERIFIED, test independent al semnelor expuse.** [neon_cross/check.py](../neon_cross/check.py) compară cele două inversări cu măști aleatoare și un control negativ. [jet_signs.py](jet_signs.py) substituie fiecărui rezultat HMR un vector distinct din baza spațiului măștilor și urmărește fiecare coeficient. Se păstrează în plus faza externă pe registre ocupate. Pentru fiecare rutină scalară condiționată folosim valoarea exactă a funcției de fază pentru fiecare bit al măștii, cu costul de referință. Interiorul acestor două rutine rămâne un contract. Datele sunt refăcute în scara terminalului, la m₁. Cele 50 de duplicate pentru împachetarea la 64 de biți sunt excluse din numărătoare.

| Celulă la m₁ | Dus | Retur | Măști vizibile | Coeficienți verificați | Erori locale |
|---|---:|---:|---:|---:|---:|
| #76 | 297 | 810 | 244 | 24.989.016 | 0 |
| Normă partajată cu pătrarea inversei | 297 | 823 | 221 | 22.633.494 | 0 |

**PROJECTED.** Economia de 86 T la normalizare este depășită de încă un produs la 99 T. Regresia pe opt celule ar fi de 104 T statice. [Recipisă](../receipts/jet_signs.json).
