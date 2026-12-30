<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI #76 · panourile aliniate din S1

**Verdict. Păstrăm #76.** La aceeași interfață, cel mai ieftin dintre cele trei programe testate adaugă **3.184 T statice**. Toate trei restituie exact valorile, firele temporare și fazele în testul local. Nu propun o construcție completă. Nu atribui nicio economie scorului.

## VERIFIED · sursa și costul

Am urmărit apelurile din `confluent_ext.Ext.old_double` de la intrarea în coordonate, înainte de B₂, până după ultimul B. Rămân intacte cele patru interogări inițiale, schimbul condiționat și fuziunea finală cu norma ori împărțirea. Pentru a=7…16, cu m=a−3, succesiunea este B₂ urmat de m perechi Aⱼ,Bⱼ de la j=3 la a−1. La retur ordinea este inversată. Capetele sunt cuvintele 4, apoi 2j−1 și 2j. W1=words[2a−1] poartă n, carry poartă d, W2=words[2a] poartă E. E și d sunt ținte ocupate.

Pe sens, cele 85 A și 95 B însumează 1.660 + 14.110 + 14.110 = 29.880 T în registrele arhivate. Cele 360 de apeluri de 166 T costă 59.760 T. Cu 20 de intrări de 84 T rezultă 61.440 T. Am reconstruit tabelele cu ordinea și coeficienții din `placement.json` și am verificat 103.680 de perechi de biți pentru cele 180 de poziții distincte.

| Program | T pe panou, un sens | T pe cele 20 de panouri | În plus |
|---|---:|---:|---:|
| #76 | 250 + 332m | 61.440 | 0 |
| Suma capetelor A în coordonate aliniate | 250 + 349m + r | 64.624 | 3.184 |
| Diferența P a țintei la B | 597 + 369(m−1) + r | 67.584 | 6.144 |
| Coeficient comun M refăcut la fiecare utilizare | 597 + 381(m−1) + r | 69.384 | 7.944 |

r=42 la retur din nodurile 10…16, altfel 0. În `seam76.handoff`, norma de 12 biți traversează grupul de interogări. La cele 840+24+1+12=877 de fire ocupate, retrag norma prin HMR cu faza corectată din ultimul cap B și o reconstruiesc la ieșire. Cele 7×42 T sunt incluse. Vârful este 889 Q, respectiv 888 Q la celelalte apeluri. Nu creditez cele două economii ulterioare de câte 1 T ale arhivei.

## Identitatea pe tot panoul

Scriem F=GF(4096), K=F[θ], θ²=θ+2048. La o pereche A,B, n=x înainte de A, D=(d+A x)/k după A, P=B D și n'=(x+P)/k după B. Aici A și B sunt capetele în baza nodului. Notăm cu Rⱼ(x) corecția lui E din A și cu Sⱼ(D) pe cea din B. Sunt aplicații aditive în argument. Pentru C₂=0, Cⱼ=Cⱼ₋₁+Rⱼ, reprezentăm acumulatorul la intrarea în pereche prin E*=E+Cⱼ₋₁(x). Atunci

    E*' = (E* + Sⱼ(D) + Cⱼ(P)) / k.

Într-adevăr, Cⱼ(x)+Cⱼ(x+P)=Cⱼ(P). Toate aplicațiile Cⱼ folosite aici sunt F-liniare în argument. La ultima pereche vrem E însuși. Folosim Cⱼ(x) înainte de ultimul B, când x este încă în d. Relația se aplică și pentru x, D, P sau un cap nul. Divizorii k sunt constante publice nenule.

* În coordonatele aliniate, Rⱼ este aceeași funcție biliniară a lui A și x pentru orice j din rând. De aceea Cⱼ este evaluat pe XOR-ul capetelor A din prefix. Cele două proiecții diagonale din `aligned_wronskian.geometry` costă 2×42. Interogarea A costă 99, B rămâne la 166. Rezultă 349 în loc de 332. Schimbarea unei singure diagonale din A economisește 62−42=20 și necesită o corecție de 42 în aceeași schemă.
* În coordonatele inițiale, Rⱼ(x)=√Aⱼ,₁ x, Cⱼ(x)=Uⱼ x, Uⱼ=∑ᵢ₌₃…ⱼ √Aᵢ,₁. Un B la 186 T furnizează simultan P și Xⱼ(B)D, unde Xⱼ(B,z)=√B₀+(z+√κⱼ)√B₁. Capturăm P prin două copii XOR ale lui d înainte și după acumulare. Se măsoară doar diferența curată. Faza fiecărui bit măsurat se restituie prin CZ condiționate pe forme din B și D. În total 99+186+84=369.
* Putem folosi și Mⱼ(z)=Xⱼ(B,z)+Uⱼ B(z). Coeficienții sunt comuni tuturor rândurilor a>j. În varianta executată, formăm cele două produse de 42 T, adăugăm partea liniară, acumulăm MⱼD în W2 și BD în carry, apoi retragem partea liniară și măsurăm produsele. Semnele se plătesc pe Uⱼ,B. Cu interogarea A rezultă 3×99+84=381.

**Fuziune la ultima pereche.** Cele două variante fără aliniere inițială intră în coordonatele originale chiar înainte de B final. După A avem d=x, n=D. Trebuie adăugat Ux + √k L(√(xD)), unde L(v)=cv+conj(v). Imaginea lui L are o singură direcție ℓ=L(1) peste F. Scriem x=ℓs+t. În această bază cele două ieșiri sunt Us+√s Y₀+√t Y₁ și Ut, unde ℓY₀=√k L(√(ℓD)), ℓY₁=√k L(√D). Transpunerea tabelei de 62 pentru (vh,vh²) prin dualitatea urmei dă hY₀+h²U cu h=√s. Costul este 62+42+42=146 T față de 168 T separat. Am verificat toate cele 8.640 de perechi de biți ale celor zece aplicații. Diferența de 440 T se află deja în ambele variante. În #76 nu există aici o pereche separată de 168 T.

## Ce s-ar putea partaja

În varianta M sunt 75 de utilizări interioare pe sens, cu multiplicitățile 10,10,10,9,8,7,6,5,4,3,2,1. Între nodurile 15 și 16 trebuie păstrate M₃…M₁₃. Pe cele 2.818 traiectorii de greutate 35, am inclus în matrice toate capetele, stările brute ale rândurilor viitoare după corecția inițială, valorile terminale și corecțiile lor, carry, indicatorii, normele reținute și constanta. Rangul binar crește de la 1.801 la 2.113 când adăugăm cele 13 cuvinte UⱼBⱼ. Independența celor 312 coloane o implică și pe cea a celor 264 cerute la această frontieră. Cu acces afin și cele 864 de fire nemodificate ar fi necesare cel puțin 1.128 Q. Rămâne posibilă recompunerea neliniară.

Un dreptunghi ar folosi Bⱼ și Mⱼ cu D din două sau trei rânduri și cu țintele carry și W2 ale fiecăruia. Următorul D depinde de carry calculat la sfârșitul rândului curent. Mai mult, între două rânduri θ trece la θ+δ. Diferența δ între două etichete pare distincte are δ²+δ nenul în toate cele 45 de perechi. De exemplu, la 7→8, δ=2 și defectul este 6. Transformarea fixează F dar nu este multiplicativă, cum ar cere o compensare prin schimbări liniare doar pe celălalt operand și rezultat după normalizarea la 1.

Am verificat formulele din #68 pe toate monoamele booleene de grad cel mult doi și am comparat spațiile proiecțiilor la toate locurile din ridicarea directă cu generator θ, permițând orice schimbare inversabilă de bază în interiorul fiecărui loc.

| Formulă | T pe loc | Cost ideal dacă s-ar potrivi | Separat | Potriviri în ridicarea testată | Evaluare comună la 0,1,∞ peste F |
|---|---:|---:|---:|---:|---:|
| OUT3x2_GF16 | 50 | 11×50=550 | 594 | 0 între 825 de proiecții | 3×5×50=750 |
| OUT2x2_GF64 | 55 | 7×55=385 | 396 | 0 între 525 de proiecții | 3×3×55=495 |

La ultima coloană se reprezintă D printr-un polinom liniar în z în baza nodului propriu. Cele trei valori dau produsul pătratic, redus apoi modulo z²+z+κₐ. Este o metodă de a forța coeficientul comun, chiar dacă acordăm gratuit simultaneitatea. Pentru m destinații, extensia polarizată GF16 cu doi operanzi comuni costă 10m+4(m+2)=14m+8 pe loc. Ridicarea prin F cere 15 locuri, deci deja 210m+120 față de 198m. Pentru diagonalele aliniate, chiar împărțirea ideală a dreptunghiurilor întregi din lista testată cere minimum 2×154/4=77 T pe perechea de corecții. Bugetul disponibil este de 67 T.

Pentru corecțiile aliniate, martorul de greutate 35 distinge 98 de spații afine de control din capetele A și 170 la celălalt operand. Fiecare are rang 13 cu unitatea inclusă. În graful neorientat, inclusiv după comutarea operanzilor, nu apare niciun dreptunghi 2×2 sau 3×2 pe cuvinte întregi. O diferență pe eșantion exclude egalitatea pe întregul domeniu.

## Limita pentru formarea separată a coeficienților

Fie b numărul de cuvinte M dintr-un grup. Uⱼ sunt variabile F independente pe domeniul algebric întreg, deoarece sumele de prefix sunt inversabile pe pante. Fiecare Bⱼ are două componente F independente. Partea neliniară este (Uⱼ Bⱼ)ⱼ. O paritate de ieșire nenulă pe t blocuri are formă polară de rang 24t. Într-un bloc, înmulțirea cu orice U nenul este bijectivă pe K, deci matricea biliniară a parității are 12 rânduri independente. Prin polarizare simetrică rangul se dublează.

Considerăm orice scriere cu porți AND de adâncime unu pe forme afine, inclusiv amestecate, urmate de ieșiri afine. Fiecare coloană de ieșire reprezintă contribuția unei porți AND. Suportul oricărei parități pe coloane are mărime cel puțin 12t, fiindcă o poartă aduce rang polar cel mult doi.

Alegem o mulțime maximală de coloane independente a căror anulare păstrează o proiecție de dimensiune cel puțin patru a spațiului parităților pe fiecare bloc. În câtul după aceste coloane, orice coloană nenulă aparține imaginii unui bloc rămas de dimensiune exact patru. Altfel o puteam adăuga. Coloanele inițiale generează toate cele 24b coordonate, prin independența parităților neliniare. Câtul are deci dimensiune cel mult 4b, iar cel puțin 20b coloane sunt anulate. O paritate uniformă în spațiul rămas activează în medie cel puțin 15b/16 blocuri. Fiecare coloană neanulată contribuie în medie 1/2. Costul este cel puțin 20b + 24×15b/16 = **42,5b**. Acest argument cuprinde amestecarea tuturor produselor de pregătire dintr-un panou.

Chiar la adâncime arbitrară, pentru un singur M separat sunt necesare minimum 35 AND. Într-un program de r porți, o combinație nenulă a celor 24 de ieșiri anulează contribuțiile liniare ale ultimelor 23 de porți. Paritatea obținută cere minimum 12 AND. Într-adevăr, fiecare AND se poate liniariza succesiv prin cel mult o restricție afină, iar o formă polară de rang 24 nu este nulă pe niciun subspațiu de codimensiune sub 12. Rezultă r−23≥12.

## PROJECTED · limite precise

* Varianta M proaspătă are bugetul 332−3×99=35 T de pregătire pe poziție și o pierdere fixă de 15 T pe panou. Chiar cu pregătire mixtă comună de adâncime unu, rotunjită separat pentru fiecare panou, pierde minimum 1.430 T înainte de restaurarea normei. Pentru o pregătire separată la adâncime arbitrară pierde minimum 300 T.
* Pentru varianta P, o înmulțire U×P izolată și mixtă de adâncime unu cere minimum 43 T din cele 47 disponibile. Cu 150 de poziții interioare și pierderea de 15×20, plafonul este 300 T economisite înainte de normă. Ipoteza este un multiplicator separat pe domeniul întreg, fără reutilizarea funcțiilor interne ale lui B.
* Dacă am stoca fiecare M o singură dată pe sens, 150×35−24×84−300=2.934 T ar deveni accesibile înainte de costurile de stocare, dar lățimea nu permite acest program. Chiar acordând gratuit potrivirea dreptunghiurilor întregi 2×2 și 3×2 din ridicarea directă K, ele pot adăuga cel mult 2.398 T prin împachetarea disjunctă a multiplicităților. Înlocuind și pregătirea pe fiecare sens cu limita de 12×42,5, plafonul acestui model este 6.328 T. Nu este o limită generală pentru alte recurențe, adâncimi, ridicări, corecții distribuite sau circuite cu aritmetică și faze fuzionate.

## Reproducere

În PowerShell, din directorul alocat, cu prefixul obligatoriu al rundei și comanda de mai jos, `check.py` regenerează doar `receipt.json` și `handoff.json`. Sursele și tabelele folosite sunt identificate în recipisă. Datele de test nu aleg niciun coeficient al circuitului.

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\direct76_night_01\aligned'; $env:TEMP=$env:TMP=(Get-Location).Path; python -I -B ..\guard.py check.py
```

Am reconstituit scara exactă a lui carry și am regăsit cele 2.867.592 de capete testate la nodurile 3…16. Cele 102.400 de probe ponderate și 14 istorice includ 52.275 de cazuri cu n final nul înainte de schimb. Fiecare candidat a trecut 2.048.280 de evaluări pe panouri și 377.293.176 de coeficienți de fază HMR, fără discrepanțe de biți, fază, spectatori sau auxiliari. Semnele sunt verificate pentru toate măștile prin liniaritate. Fără plata fazei, varianta cea mai ieftină ar avea 187.830.256 de coeficienți negativi. Simularea locală comprimă conjugările CNOT din jurul CCX și CZ în operațiile de paritate echivalente și numără porțile. Nu am produs sau verificat un circuit de concurs.

