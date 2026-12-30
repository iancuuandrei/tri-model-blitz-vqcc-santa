<!-- SPDX-License-Identifier: Apache-2.0 -->
# E₃₅ și E₃₄ dintr-un singur prefix de 66 de momente

**VERIFIED, algebră.** Am obținut o parametrizare completă, inclusiv când creionul Hankel adiacent este identic singular. Patru coordonate noi descriu completarea. Pătratica lor poate fi ireductibilă pe o intrare perfect validă. Mai puternic, chiar după o prelucrare arbitrară a celor 66 de cuvinte comune, **nicio hartă de grad binar cel mult doi în sufix nu poate produce cei patru termeni pentru E₂ pe pozițiile corecte, chiar cu amplitudini alese liber, nenule pe pozițiile reale**. Obstacolul se aplică separat la k=34 și la k=35. La k=35 persistă chiar dacă prima pereche este fixată la (1,1).

[check.py](check.py) execută din S selecția numerică, extragerea valorilor și calculul invers din ieșire. [Registrul](receipt.json) cuprinde 515 cazuri locale, cu zero erori. **Nu propun un circuit pentru build.** Evaluarea explicită a tuturor polinoamelor auxiliare depășește lățimea.

## 1. Baza calculată numai din prefix

Scriu seria la infinit H=Σ Sᵢ X^(−i−1) și L=Σ₀⁶⁵ Sᵢ X^(65−i). Pentru orice P, împart PL=Nₚ X⁶⁶+Rₚ, cu deg Rₚ<66. Un numitor monic de grad j descrie o completare cu numărătorul Nₚ exact când deg Rₚ<j. Într-adevăr H−Nₚ/P începe cel mai devreme la X⁻⁶⁷. Folosesc −∞ drept gradul lui zero.

Pornesc cu rândurile (0,X⁶⁶) și (1,L). Cât timp restul curent are grad cel puțin cât gradul primei componente curente, fac pasul Euclid pe resturi și aceeași combinație pe primele componente. La prima trecere notez rândul curent (U,R) și pe cel anterior (V,F). Normalizez separat U și F la coeficient dominant unu. Rezultă

    d = deg U,  e = 1+deg F,  d+e = 67,
    deg R < d,  deg V < e,
    U F + V R = X⁶⁶,            U Nᵥ + V Nᵤ = 1.

Gradul primei componente curente este 66−deg F, prin inducție pe câturi. Normalizarea păstrează determinantul, deoarece numai UF îi dă termenul dominant. Pentru cele două rânduri definesc Nᵤ=(UL+R)/X⁶⁶ și Nᵥ=(VL+F)/X⁶⁶. La L=0 avem d=0, V=0, F=X⁶⁶ și Nᵥ=1, păstrând rândul inițial al modulului. Rândurile generează toate (P,Rₚ) prin operațiile euclidiene inversabile. În combinația cu multiplicatori A,B, ordinul max(deg P,1+deg Rₚ) este exact max(d+deg A,e+deg B), deoarece cei doi termeni dominanți sunt pe componente diferite.

**Creionul adiacent.** Pentru H₀=(Sᵢ₊ⱼ) și H₁=(Sᵢ₊ⱼ₊₁), 0≤i,j<33, coeficienții lui det(XH₀+H₁) sunt minorii obținuți eliminând succesiv câte o coloană din matricea Hankel 33×34. Dezvoltarea pe coloane lasă numai selecțiile fără repetiții. Nucleul acestei matrice corespunde rândurilor de ordin ≤33, deci are dimensiune (34−d)₊+(34−e)₊. Polinomul este un multiplu scalar nenul de U la d=33, de V la d=34 și **identic zero** în rest. Pentru H₀ mai cer deg P≤32, deci rang H₀=33−|33−d|. În particular d=32 și 34 dau același rang 32. Pentru gₓ=1/D′(x) la k=35 avem S₀…S₃₃=0, S₃₄=1, d=35. Toți cei 34 de minori principali inițiali sunt nuli. Algoritmul nu împarte la acești minori.

### Toate completările reduse

    D = A U + B V,    N = A Nᵤ + B Nᵥ,
    A monic, deg A = k−d,    deg B ≤ k−e.

Un grad negativ impune B=0. Cer gcd(A,B)=1, echivalent cu gcd(N,D)=1 prin determinantul unitar. Pentru suport fizic mai cer D(0)≠0 și D | X⁴⁰⁹⁶+X, ceea ce asigură rădăcini simple din corp. Dacă B=0, reducerea impune A=1. Rezultă următoarele grade înainte de umplere.

| k | d admis | (deg A, plafon deg B) în aceeași ordine |
|---|---|---|
| 34 | 33, 34 | (1,0), (0,1) |
| 35 | 32, 33, 34, 35 | (3,0), (2,1), (1,2), (0,3) |
| ≤33 | k | (0, B nul) |

**Identitatea pentru cele două perechi.** Pentru completările i și j ale aceluiași prefix,

    Nᵢ Dⱼ + Nⱼ Dᵢ = Aᵢ Bⱼ + Aⱼ Bᵢ,     grad ≤ kᵢ+kⱼ−67 ≤ 3.

Orice poziție comună este o rădăcină. O poziție cu aceeași amplitudine dă rădăcină dublă prin anularea polului în diferența fracțiilor. Două perechi reale comune forțează egalitatea completărilor. Pentru două suporturi de 34, chiar o singură pereche comună este suficientă. Prefixul poate totuși corespunde unor greutăți diferite. Împărțirea suportului 1…67 cu g=1/D′ în 32+35 sau 33+34 dă aceleași 66 de momente pe cele două părți, dar S₆₆ diferit.

## 2. Ultimele patru cuvinte devin o fracție scurtă

Scriu revⱼ P=zʲP(1/z) și lucrez modulo z⁴. Pun u=rev_d U, v=rev_e V, r=rev_{d−1} R, f=rev_{e−1} F, cu r=0 la d=0. Atunci u(0)=f(0)=1, v(0)=0 și uf+vr=1. Pentru t=S₆₆+S₆₇z+S₆₈z²+S₆₉z³ obțin

    W = (r+ut)/(f+vt),           t = (r+fW)/(u+vW).
    A* W = B*,                   A*=rev_{k−d} A,   B*=rev_{k−e} B.

Ultima ecuație vine din anularea celor patru coeficienți superiori ai lui X⁴(AR+BF)+D rev₃ t. Pentru B=0 iau B*=0. Matricea transformării are determinant unu, deci orice sufix are exact o imagine W. Pe promisiune W determină următorul tabel. Scriu W=x+yz+hz²+jz³, Δ=y²+xh. La fiecare rând B*=A* W mod z⁴. Când W=0, iau k=d, A*=1, B*=0.

| d și condiție pentru W≠0 | k | A* |
|---|---:|---|
| 35 | 35 | 1 |
| 34, h=0 | 34 | 1 |
| 34, h≠0 | 35 | 1+(j/h)z |
| 33, Δ=0 | 34 | 1+(y/x)z |
| 33, Δ≠0 | 35 | 1+((yh+xj)/Δ)z+((h²+yj)/Δ)z² |
| 32 | 35 | x/W mod z⁴ |

Acestea sunt ecuațiile de anulare a coeficienților de peste gradul lui B*. Pivoții indicați sunt nenuli la gradele respective. Într-adevăr, la k=35 o soluție singulară compatibilă a sistemului pătrat ar produce doi numitori monici distincți de grad 35 pentru aceleași 70 de momente. Înmulțirea în cruce și reducerea numitorului real de grad 35 exclud aceasta. La k=34,d=33, x este chiar constanta nenulă B. La d≤31 nu există W≠0 pe promisiune.

**Cost condiționat.** Cu prefix fixat clasic, W=r/f+(1/f²)t/(1+(v/f)t). Dacă v/f=l₁z+l₂z²+l₃z³, singurii termeni neliniari peste biți sunt l₁²t₀²t₀ și l₁²t₀²t₁ în coeficienții 2 și 3. Restul este afin prin Frobenius. În ordine descrescătoare a indicilor, două acumulări de produs la prețul de referință dau **PROJECTED cel mult 84 T pe sens** numai pentru această transformare cu constante. În problemă prefixul e cuantic. Nici pregătirea bazei, nici multiplicările prin coeficienții ei nu sunt gratuite.

### De ce E₂ pe W dă poziții greșite

La d=33, iau D=∏₁³⁵(X+i), N=X²+X+2876 și gᵢ=N(i)/D′(i). Tr(2876)=1, deci N nu are nicio rădăcină în corp. Cum deg L=33, V=1 și Nᵥ=0, rezultă A=N. Testul dă W=(378,0,20,20), Δ≠0, însă pozițiile reale sunt (1,2) cu greutăți (1239,3900). Cu N=X² apare o rădăcină dublă la zero. La k=34 și N=X, polul scurt este zero, dar b=1 și v=740. Pe aceste intrări nimic nu justifică interpretarea fracției scurte drept cele două perechi cerute.

## 3. Obstacol chiar după prelucrare arbitrară a prefixului

O hartă de grad binar ≤2 în sufix poate avea orice coeficienți care depind de prefix. Includ astfel toate aplicațiile afine și un strat de produse de forme afine. Am construit familii în care până și S₆₆ este fix. Pe ele atât sufixul cât și W sunt afine în cei 12 biți ai unui parametru t. Pentru W aceasta rezultă din formula precedentă, deoarece t₀ de acolo este constant.

**Familia de 35.** Pentru t din imaginea lui x↦x³⁵ pe F*, aleg Dₜ=X³⁵+t, Nₜ=1. Cum 4095=35·117, am 117 suporturi disjuncte. Singurele momente nenule sunt S₃₄=1 și S₆₉=t. La t=1, primele poziții sunt (1,207). La t=4088, ele sunt (402,505). Nici primele 69 de cuvinte nu determină pozițiile.

**Familia de 34.** Pun c=2876, C=(X²+X+c)¹⁷, E=X³²+X² și Dₜ=C+tE. Pentru fiecare x∈F în afara subcorpului de 16 elemente grupez x după t=C(x)/E(x), cu gₓ=1/(E(x)C′(x)). Enumerarea de control a celor 4.095 de intrări posibile dă exact 120 de clase de 34. Fiecare clasă e întreaga mulțime a rădăcinilor lui Dₜ. E′=0, C′=(X²+X+c)¹⁶, iar Tr(c)=1. Prin reziduuri, pentru t≠s,

    Hₜ + Hₛ = (t+s)/(Dₜ Dₛ).

Coeficientul lui X³³ din Dₜ este 1 și cel al lui X³² este c+t. Rezultă S₀…S₆₆ comune și (S₆₇,S₆₈,S₆₉)=constantă+(t,0,t+t²). Adăugarea perechii (1,1) la fiecare suport păstrează proprietatea, fixează prima pereche la k=35 și mută minimul vechi pe locul al doilea.

**Certificat de rang.** Evaluez 1, cei 12 biți și cele 66 produse distincte de doi biți ai lui t pe fiecare familie, apoi păstrez coloanele independente M. Pentru coeficienți în corp, rangul lui M este același ca peste biți. Testez existența unui polinom de grad ≤r având cele r poziții alese drept rădăcini, fiecare coeficient fiind o funcție de grad binar ≤2 a sufixului. Pentru fiecare astfel de poziție x adaug rândul [Mₜ,xMₜ,…,xʳMₜ]. Nu impun monicitate.

| Familie | r | dim M | Rang în corp / coloane |
|---|---:|---:|---:|
| 120 de suporturi cu k=34 | 1 | 55 | **110 / 110** |
| 117 suporturi cu k=35 | 2 | 67 | **201 / 201** |

Soluția unică are toți coeficienții zero pe familie. La k=34 aceasta exclude deja scrierea lui b ca raport a două funcții pătratice. La k=35 exclude producerea directă a locatorului celor două poziții, chiar cu scară liberă.

**Extindere la amplitudini artificiale.** Pentru k=34, momentele T₁,T₂ de ieșire către un selector mic ar fi λb și λb². Rangul 110 obligă λb=0, deci λ=0, chiar dacă poziția zero ar avea o greutate arbitrară. Pentru cele 120 de suporturi extinse la k=35, momentele dorite ar fi Tⱼ=μ+λbʲ. Atunci T₀+T₁ și T₁+T₂ sunt λ(1+b) și bλ(1+b). Rangul 110 obligă din nou λ=0, fiindcă b≠1. Aceasta exclude inclusiv alegerea ponderilor după date. Pe familia separată a celor 117 suporturi, testul de patru momente cu greutăți libere are rang 234/268 și singur ar fi neconcludent. Pentru momentele cu greutățile reale, toate cele 48 de coloane binare adaugă 48 de dimensiuni modulo M în fiecare familie.

Această limită privește interfața descrisă. Permite dependență arbitrară de prefix, inclusiv de o bază deja calculată, dar nu exclude funcții de grad mai mare în sufix, o altă ordine sau o stare actualizată intercalat.

## 4. Selecția efectivă, amplitudinile și inversa

Refac A,B din tabel folosind gradele nominale 35−d,35−e pentru inversarea coeficienților. Obțin D₊=AU+BV=X^(35−k)D, cu zerourile de umplere incluse. Nu am nevoie de N în registru. Pentru a găsi ambele ranguri, folosesc plierea aditivă din [analiza precedentă](../../pair_council_02/neon_split/REPORT.md) cu un test comun de multiplicitate. Nu folosesc lista de rădăcini.

1. L₀=X, wₕ=Lₕ(2ʰ), Lₕ₊₁=Lₕ²+wₕLₕ. Aici 2ʰ este adresa numerică cu un singur bit. Nucleul lui Lₕ constă din cele 2ʰ adrese inferioare, prin inducție. F₀=D₊. Pentru h=0…10 descompun Fₕ(Y)=P(Z)+YQ(Z), Z=Y²+wₕY, și calculez Fₕ₊₁=P²+wₕPQ+ZQ². Este produsul Fₕ(Y)Fₕ(Y+wₕ). Rădăcinile lui Fₕ sunt Lₕ(x), cu multiplicitățile păstrate.
2. Pornesc cu a=b=0. Pentru h=11…0, jumătatea stângă pentru prefixul p este nevidă exact când Fₕ(Lₕ(p))=0 și are cel puțin două elemente exact când și derivata se anulează. Primul traseu ia stânga dacă e nevidă. Cât timp a=b, al doilea ia stânga doar dacă are cel puțin două poziții. După despărțire fiecare caută minimul în propria jumătate. Pe fiecare traseu care ia dreapta pun bitul h în 1. Deciziile se iau simultan. Aceasta include două zerouri de umplere fără o ramură specială.
3. Pentru x≠0, gₓ=A(x)/(V(x)D₊′(x)) dacă V(x)≠0, altfel gₓ=B(x)/(U(x)D₊′(x)). Identitățile N₊V+D₊Nᵥ=A și N₊U+D₊Nᵤ=B garantează formula și un numitor valid. Verific explicit V(1)=0 pe două cazuri. Pentru x=0 pun g=0. Scriu starea [S′₀…S′₆₅,b,v,a,u] scăzând ambele contribuții din prefix.
4. Inversa citește numai acea stare. Baza recalculată din S′ are d≤33, deci W=0, iar ultimele patru momente reziduale sunt r/u mod z⁴, unde u este seria inversată a lui U pentru prefixul rezidual. Adaug contribuțiile ambelor perechi la toate cele 70 de momente. Niciun sufix din referință nu intră în inversă.

**PROJECTED, motiv de respingere a implementării directe.** La gradul fix 35, P are grad ≤17, Q e monic de grad 17. După scoaterea părții liniare, produsul P(Q+Z¹⁷) are grad ≤33. Programul cu 34 de evaluări pe pliere la 42 T/produs consumă 11·34·42=15.708 T numai pentru formarea polinoamelor pe dus. O inversare simetrică ar da 31.416 T doar aici, peste reperul local de 22.020,964505 T pentru blocul întreg în ambele sensuri. Un singur polinom dens suplimentar lângă S ar ridica lățimea la 1.260. Această evaluare exclude doar programul explicit. Conversia reversibilă a prefixului în loc, selecția îngustă, curățarea și semnele HMR nu sunt rezolvate. Cele 9.216 T de actualizări din subtotalul anterior includ etapele la lungimi 68 și 66, iar formula comună de aici are alte capete. Nu adaug aceste prețuri și nu revendic economii.

**VERIFIED, domeniu exact.** Rularea locală prin guard.py a testat 515 cazuri, inclusiv 151 la k=34 și 270 la k=35, toate valorile admisibile d pentru aceste două k, toate greutățile și familia cu minori nuli. Am comparat D₊, ambele perechi, toate cele 66 de momente rămase și restaurarea celor 70. Zero nepotriviri. Vârf RSS 27.561.984 octeți. Eliminarea de matrice apare numai în certificatul negativ. Enumerarea corpului apare la fabricarea datelor și a aritmeticii de referință. Nu am testat porți, HMR sau lotul ponderat și nu am rulat verificatorul oficial.

Reproducere în mediul din [mandat](../BRIEF.md), din acest director.

    python -I -B ..\guard.py check.py


