<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cele 17 cuvinte ale companionului

**VERIFIED pe cuvinte.** Pot suprascrie toate cele 17 poziții din V. La citire rămân **858 de biți**, inclusiv cei șase pentru h. În cazul generic, inversa coboară toate cele 17 trepte euclidiene. Oprirea la nouă trepte păstrează opt cuvinte. O bază rațională fixă nu rezolvă problema printr-o singură rescriere triunghiulară în modelul demonstrat mai jos.

**PROJECTED.** Nu am un circuit măsurat la 889 Q sau o cale tarifată sub 300 B. Chiar pe traseul regulat de grad 35, modelul cu 42 T pe produs dă 69.216 T dus–întors pentru varianta compactă, înaintea inverselor și a controlului. Nu s-au construit fișiere de concurs. `build=false`, `net_saving=null`.

## Starea și operația inversă

Folosesc [F,P din R16](../../free_width_arch_16/chair/DERIVATION.md) și h deja păstrat. Pun q=X²+X+2048, Y=X², φ(Y)=q(X)², h=4j+2t+u cu t,u biți, n=17−2j. Scot exact q²ʲ din ambele rânduri, cu resturi nule. Câturile f,p au următoarele descompuneri în polinoame de Y.

* La u=0, f=qᵗD=B+XA și p=qᵗG=S+Xv.
* La u=1, p=qᵗD=A+XB și f=qᵗ⁺¹G=v+XS. Înlocuiesc f prin f+cp cu c=f₂ₙ/p₂ₙ. Derivata produsului rămâne identică deoarece (cp²)′=0. În poziția anulată țin temporar c. Îl recitesc exclusiv din ceilalți coeficienți, tratând acea poziție drept zero. Modulo q, (f+cp)/qᵗ=qG+cD coincide cu cD. Împart pe prima coordonată nenulă din p/qᵗ=D mod q și șterg c prin XOR. La retur refac c, adun multiplii lui p și înmulțesc c cu p₂ₙ. Locul liber ține Bₙ=0, apoi L₀=0.

A are grad n, B are grad cel mult n, S are n+1 cuvinte și v are n. A,B sunt coprime deoarece qᵗD este simplu. Calculez W=AS+Bv. Reintroduc factorii în pozițiile eliberate. L este F la paritate pară și XP la cea impară. U=φ²ʲW verifică U(X²)=(FP)′. La fiecare rădăcină nenulă r a lui L, r q(r) U(r²) e(r)=1. Completarea nu introduce rădăcini nenule.

## Rescriere cu oprire aleasă

Pentru bugetul k păstrez coada începând la min(k,n). Adun produsul deplasat al cozii cu B după recursie și îl scot înainte de inversă. Într-un apel d=deg A, B are grad declarat m≥d, v are b≤d cuvinte, iar S are cel puțin b+m−d. Registrul este 0^(d−b),v,S. Împart B la A în loc, obținând restul C de grad c și câtul Q în aceleași m+1 poziții. S←S+Qv păstrează AS+Bv sub forma AS+Cv.

Pun r=max(0,c+b−d). Dacă r>0, primii d+r coeficienți ies recursiv din Cv+A·S[:r]. Intru cu 0^(c−r),S[:r],v, o simplă permutare deoarece c−r=d−b. Avem r<b. La r=0, Cv încape în primele d locuri. La întoarcere adun A·S[r:] de la poziția r. Partea înaltă a produsului suprascrie intrarea printr-un triunghi cu diagonala A_d nenulă. La b=0 ajunge acest ultim produs. Refac B din cât și rest înainte să ies. Returul redistribuie aceiași coeficienți în ordine inversă și reface toate zerourile. Nu măsor V și nu las istoric de pivoți. Într-o conectare la R16, cele 816 semne HMR deja existente rămân în sarcina sintezei după refacerea exactă a lui F,P.

| k | Coada maximă | Biți la citire cu h | Cu un bit pe nivel în transformare | Cu 27 de auxiliari la citire | Produse pe sens la h=0, scăderi unitare |
|---:|---:|---:|---:|---:|---:|
| 9 | 8 | 954 | 963 | 981 | 580 |
| 17 | 0 | 858 | 875 | 885 | 824 |

**PROJECTED pentru implementare.** La citire păstrez numai L[36], U[35], coada de 17−k cuvinte și h[6 biți]. Testez succesiv fiecare c cu un bit local, șters după refacerea rândurilor. În principiu, operațiile scalare pot folosi transpoziții controlate între cuvinte și NOT multicontrolat cu un bit împrumutat. La k=17 rămân 14 poziții până la 889 chiar cu toate cele 17 controale vii. Această construcție lentă separă calculul spațiului de costul unei aritmetici rapide. Cei 27 de auxiliari aparțin [celulei R16](../../free_width_arch_16/max_pullback/REPORT.md). Modelul `regular` folosește interpolarea și [triunghiul R09](../../free_width_arch_09/chair/terminal_sweep.py). Nu am simulat porți.

## Limita pentru o bază fixă, doar pe rădăcini

La h=0 presupun citire liniară fixă β(r), inclusiv baze raționale cu numitor public nenul. O ultimă direcție fixă g≠0 din G poate schimba un cuvânt principal și s auxiliare, aceleași poziții pentru toate D. Presupun dependență afină în G pentru fiecare D. Pe **630 de locatoare monice fizice**, câte 39 de intrări au dat rang afin 35 al lui G după scalarea momentelor și reextragerea benzii. Relația se extinde astfel la orice g.

Între 35 de grupuri disjuncte cu câte 18 rădăcini comune există unul pe care g nu se anulează deloc. Pentru acel grup, fixez M de grad 18 și variez complementul monic J de grad 17. Diferența la r comun este M′(r)J(r)g(r). Înlocuind câte o rădăcină din J, diferențele acoperă toate polinoamele de grad sub 17 prin baza Lagrange. Împreună cu J inițial rezultă rang 18 la cele 18 puncte. Prin urmare 1+s≥18. Limita este atinsă de produsul care păstrează v integral.

**Recodificare neliniară fixă.** În coordonatele normalizate D/λ, λG cu λ=D₃₅, orice valori nenule ale companionului pe suport sunt realizabile, alegând erorile prin formula de citire. Aici admit chiar un cod injectiv fix ψᵣ(y) pentru y=D′(r)G(r), cu citire liniară binară. Ultimul bit poate afecta un bit principal și s biți auxiliari. Cele 205 variații ale lui J din fiecare grup au rang binar **205** și proiecție de rang 12 la fiecare r. Pentru orice funcțională care anulează diferențele de cod, fiecare componentă locală aplicată lui ψᵣ are diferență constantă în fiecare dintre aceste direcții, fiindcă valorile y sunt independente. Aleg 12 direcții de bază. Hipercubul fără origine este conex, deci funcția este afină pe valorile nenule. Pe spațiul generat de diferențele locale ale codului, panta o determină unic. Pantele trebuie să anuleze cele 205 direcții, deci rămân cel mult 216−205=11 dimensiuni în anulator. Fiecare cod are cel puțin 12 dimensiuni afine, fiind injectiv pe 4.095 de valori. Rezultă 1+s≥18·12−11, adică s≥204 biți sau 17 cuvinte.

Pentru ψ(y)=1/y limita crește. Diferențele 1/z+1/(z+1) au rang afin binar 12 pe z≠0,1. Orice pas nenul schimbă doar scara. Fixând un suport de 35 de puncte fără zerouri ale direcției și variind câte o valoare, obțin rang **420**. Pe 842 de intrări normalizate construite din momente am verificat explicit pasul G→G+1. Aici s≥419 biți pentru ultima direcție binară. Acest argument nu acoperă o citire care primește separat D′ și G, o scară suplimentară dependentă de date sau mai multe treceri între registre.

### Citire locală din doi factori

Pentru o celulă care vede exclusiv D(x), D′(x), G(x) normalizate la x≠0, ipoteza de independență din [R16](../../free_width_arch_16/chair/DERIVATION.md) se poate demonstra. Cer D(x)=z arbitrar, D′(x)=d≠0 și aleg G constant nenul arbitrar. La z=0 includ x între rădăcini și aleg 34 de diferențe nenule distincte, diferite de x, de produs d. După primele 32 rămâne o pereche cu produs impus, cu peste 4.000 de alegeri admisibile pentru primul element.

La z≠0, inversele diferențelor trebuie să aibă suma d/z și produsul 1/z. Aleg 31 de elemente distincte nenule diferite de 1/x, de suma cerută, lăsând ultimele două să corecteze o diferență nenulă. Adaug patru elemente de sumă zero și produsul rămas. Pentru fiecare produs nenul există exact (4096−2)(4096−4) cvadruple ordonate distincte nenule. Aleg primele trei și folosesc bijectivitatea ridicării la a patra pentru distribuția egală a produselor. Cele 32 de valori interzise exclud cel mult 4·32·4096·2 variante, fiindcă după două coordonate fixate rămâne o ecuație pătratică. Rezultă chiar pe acest domeniu grad binar minim 34 și minimum 32 T pentru o celulă izolată cu mască nenulă, incluzând selecția. Aceasta nu exclude partajarea între puncte.

## Gradul exact al inversei

Fie H produsul celor 34 de factori X+a pentru a=1,…,34 și Dₜ=H(X)(X+t). Aleg o formă ℓ pe coeficienții impari V₁ ai lui G care anulează H și are ponderi Lagrange wₐ nenule pe toate cele 34 de puncte. Pentru 35 de coordonate z cu β(r)z=Dₜ′(r)G(r),

    ℓ(V₁) = Σₐ wₐ β(a)z / (H′(a)(t+a)).

Pentru 68 de valori t, câte 39 de intrări la scara fizică au rang afin 35. Citirea β pe suport este deci inversabilă. Dacă Q(t)ℓ(V₁)=P(t)z+p(t), cu P,Q de grad cel mult 33, compararea coeficienților lui z și înmulțirea cu H(t) dau identități de grad cel mult 67 valabile în 68 de puncte. La fiecare t=a rezultă Q(a)=0 fiindcă β(a)≠0. Aceasta impune grad cel puțin 34. Numitorul H atinge limita. La citirea uzuală, determinantul matricei AS+Bv are chiar acești 34 de factori, fiind nul la fiecare rădăcină dublă și de grad cel mult 34 după eliminarea ultimului coeficient monic.

În modelul normalizat pot fixa z evitând cele 4.095 de hiperplane β(r)z=0 într-un corp de 4.096 de elemente. Argumentul rămâne valabil chiar pentru o dependență neliniară de z. Pentru U=1, pe toate cele **4.061** de valori valide ale lui t am verificat fracția redusă de grade 33/34, rangul 68 care exclude 33/33 și gradul polinomial exact 4.060. Coeficientul dominant este 4013. Aceasta este o limită de grad într-o familie, fără conversie în cost T.

## Reproducere și proveniență

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Cu prefixul CPU prescris, `python -I -B ..\guard.py check.py`. Verificare în ambele sensuri pentru 102.400 de cazuri ponderate, 14 istorice, 664 dirijate dintre care 134 cu salturi, șase suplimentare și 651 sintetice. Ultimul lot acoperă toate cele 18 bugete. Cele 3.178.965 de valori și urmele ponderate coincid cu regenerarea [R10](../../free_width_arch_10/chair/dense_scan.py). Am folosit [R13](../../free_width_arch_13/chair/odd.py) și [R16](../../free_width_arch_16/chair/reciprocal.py) pentru banda, perechea și returul la momente, [R12](../../free_width_arch_12/max_bridge/check.py) pentru aritmetica polinomială. Extracția, programarea fizică a ramurilor și calificarea rămân deschise.
