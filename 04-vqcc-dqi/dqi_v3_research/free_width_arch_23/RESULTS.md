<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · De la 70 de momente la perechea F,G fără banda de cifre

**VERIFIED, pe cuvinte.** Am eliminat atât prefixul consumat din R22, cât și banda intermediară de 35 de cifre. La fiecare graniță rămân două polinoame și sufixul necitit, în **71 de cuvinte GF(4096), adică 852 de biți de date**. Cele trei implementări au trecut pe toate cele 103.732 de intrări. Inversa citește numai perechea terminală. Dimensiunea tablourilor temporare, controlul coerent și vârful fizic nu sunt cuprinse în cei 852 de biți.

**VERIFIED, operație izolată pe porți.** Două actualizări ale reziduului scurt se pot grupa într-o adunare a unui produs în extensie. Cu cei trei operanzi furnizați am măsurat **99 T** în loc de **168 T** pe sens, cu 72 Q în total pentru operația locală. Pe 102.400 de triplete reale de la gradul 17 au trecut toate valorile, faza și returul. Circuitul izolat nu folosește HMR. Generarea multiplicatorului nu este inclusă.

**PROJECTED.** Pentru 35 de trepte simple, în modelul în care plătim toate perechile după primele două din fiecare apel, numai aceste acumulări ar costa **104.544 T** dus și întors. Cele trei operații de citire din [R19](../free_width_arch_19/RESULTS.md) costă 215.664 T în programul lor. Dacă ar putea fi mutate la 889 Q la același preț, subtotalul ar fi 320.208 T, cu 1.560,142 T peste bugetul pentru 300 B. Ar mai trebui adăugate operațiile pe polinoame, construcția multiplicatorilor, deciziile și curățarea. Estimarea privește o implementare fixă. Nu este o limită pentru orice recurență și nu este un scor al circuitului.

[Rezultate](RESULTS.json) · [Calcul direct](chair/projection.py) · [Inversa scurtă](chair/short.py) · [Două reduceri simultane](chair/folded.py) · [Buget](chair/consolidate.py) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## Identitatea care permite suprascrierea

Lucrăm cu q=X²+X+2048. H este partea polinomială a lui q³⁵ înmulțit cu seria momentelor. După i poziții, scriem H=Hₗ+qⁱHᵣ, cu Hₗ de grad sub 2i. Produsul blocurilor din [R16](../free_width_arch_16/chair/DERIVATION.md) este

    [[F,qG],[A,qB]],    FB+GA=qⁱ⁻¹,    FHₗ+A=0 mod qⁱ.

F,G au grade declarate i,i−1. F este o unitate modulo q. Al doilea rând nu este stocat. Când i>0 definim

    Q = (FHₗ+A)/qⁱ,    R = (GHₗ+B)/qⁱ⁻¹,    FR+qGQ=1.

Bara de fracție reprezintă o împărțire exactă. A doua se deduce din prima prin determinant, folosind că F este inversabil modulo q. Deoarece gradul lui Hₗ este sub 2i și al lui A sub i, avem deg Q < deg F chiar la pierderea termenului conducător. Așadar Q este unicul reprezentant redus al inversei lui qG modulo F. La F constant luăm Q=0. La început F=1 și G=0.

La următoarea treaptă este suficientă fereastra joasă din

    L = F(Q+F Hᵣ).

La pas simplu, d=1/L mod q. Dacă L are ordin e la q, h=2e+1 și d este inversa lui L/qᵉ modulo qᵉ⁺¹. Noua pereche este

    F′=dF+qᵉ⁺¹G,    G′=qᵉF.

La oprire, când toată precizia rămasă din L se anulează, aplicăm completarea din R16. Pentru fiecare poziție rămasă operația este (F,G)↦(qG,F). La granița de grad i sunt i+1, i−1+1 și 2(35−i) coeficienți. Suma este 71 inclusiv la i=0.

## Returul primește numai perechea terminală

Ordinele la q ale celor două rânduri indică numărul pozițiilor de completare. După îndepărtarea lor, la fiecare pas e este ordinul lui G′. Recuperăm F=G′/qᵉ, d=F′/F mod qᵉ⁺¹ și G=(F′+dF)/qᵉ⁺¹. În fereastra de h poziții, L=qᵉ/d modulo qʰ. În fereastra de oprire luăm L=0. Pozițiile anterioare se refac din

    Hᵣ = (L+FQ)/F² mod qʰ.

Astfel, nici gradul real, nici lista pivoților, nici deciziile de salt nu sunt intrări ale programului invers.

## Proiecția scurtă și cazurile de grad redus

[Prima implementare](receipts/projection.json) urmărește coeficientul lui qG în eliminarea euclidiană a lui qG și F. Pentru un rând de grad declarat d, coeficientul este înmulțit cu Xⁱ⁺¹⁻ᵈ. Astfel, o eliminare folosește doar actualizarea X(u+tv) modulo qᵏ, chiar când decalajul gradelor variază. Important este primul rest constant nenul. O altă reprezentare a aceleiași inverse modulo F poate diferi printr-un multiplu de F și schimba complet restul modulo q.

[A doua implementare](receipts/short.json) pornește cu scara X⁻ⁱ⁻¹. După 2i reduceri suma gradelor declarate este unu. Rândul de grad zero a fost păstrat din momentul în care a atins acest grad. La granițele omogene, ambii coeficienți conducători nu se pot anula, fapt păstrat de prioritatea acordată termenului nul. Dacă rândul constant ar fi nul, celălalt ar avea grad efectiv unu, imposibil prin coprimalitate. Am verificat și numeric că selecția de rezervă nu a fost necesară. Nu trebuie salvat un al treilea reziduu. Pentru Q sunt suficiente cel mult ⌈i/2⌉ poziții în baza q.

[Gruparea](receipts/folded.json) ordonează rândurile la începutul fiecărei perechi. Suma gradelor este impară, deci rândul mai lung este unic. Dacă rândul scurt are coeficientul conducător nenul, cele două reduceri ale rândului lung au același divizor. Pentru decalajul s și coeficienții succesivi t,z, reziduul nescalat modulo q se actualizează cu (tθˢ+zθˢ⁻¹)v, unde θ este rădăcina lui q. Dacă pe rândul scurt lipsește un singur termen, eliminăm întâi acel zero și aplicăm o singură reducere cu decalaj s+1. Dacă lipsesc doi, deplasăm rândul fără produs. Pe ferestrele mai lungi folosim implementarea a doua.

## Verificări și domenii

* **VERIFIED.** 102.400 de intrări ponderate, 14 istorice, 664 dirijate, șase suplimentare cu salt și 648 sintetice. Toate lungimile impare de la 1 la 35 apar în testele sintetice. În lotul ponderat, 758 de trepte au F fără coeficientul conducător. Testele independente acoperă încă 5.320 de perechi de polinoame pe 665 de combinații de grad declarat și efectiv.
* **VERIFIED.** La dus, pe 51.401.955 de perechi reale din ferestrele scurte ponderate, 12.523 au necesitat eliminarea unui termen nul, iar două au cerut eliminarea a doi termeni. Pe același lot, numărul reducerilor elementare scade de la 111.594.037 la 108.318.308 prin oprirea la suma de grade unu. Sunt operații în programul numeric, nu porți.
* **VERIFIED la interfață.** Pe lotul ponderat, amprenta perechii F,G este `26c9c533d028a46d49cc4680e24a2ae0d371363751a28af4b37b51cc1c44b597`. Coincide cu [R16](../free_width_arch_16/receipts/reciprocal.json), inclusiv gradul de completare. Acolo fusese verificată relația reciprocă la toate cele 3.178.965 de incidențe ale suportului. Acea verificare nu constituie o simulare pe porți a programului prezent.
* **PROJECTED.** În modelul de cost acordăm gratuit primele două perechi de la fiecare prefix. Rămân 2Σᵢ₌₁…₃₄ max(i−2,0)=1.056 apeluri ale produsului de 99 T. Nu am convertit frecvențele ramurilor clasice din calculator în reduceri ale costului cuantic.

## Două cifre din aceeași proiecție

**VERIFIED, domeniu parțial.** Am reprodus independent [experimentul Astra](max_rolling/REPORT.md), cu ambele fișiere JSON identice octet cu octet. La trecerea de la gradul 4 la 5, pentru proiecțiile succesive, sunt 10.110 T la dus și 10.194 T la retur la 888 Q. Două evaluări separate pe aceeași interfață cer 29.916 T. Economia locală este 9.612 T. Au trecut pe porți 102.648 de intrări, inclusiv 102.198 din cele 102.400 ponderate. Celelalte 202 de probe ponderate rămân la verificarea pe cuvinte.

**PROJECTED.** Însumând costurile de deplasare și întoarcere din [modelul generic](max_rolling/receipt.json) pentru gradele pare 4 până la 32 se obțin 2.017.320 T, înaintea cazurilor excepționale. Nu extindem câștigul local la un circuit de concurs.

## Absorbția reziduului în sufix

**VERIFIED.** [Neon](neon_local/REPORT.md) a eliminat inversa modulară de grad i din proiecția repetată prin starea U = Q + FH pe sufix. Am reluat independent programul. Ambele fișiere JSON coincid octet cu octet. La nivel de cuvinte au trecut cele 103.732 de intrări. Pentru treptele simple, de la momente la perechea F,G și înapoi, pe 103.016 intrări admise s-au verificat 10.148.518.224 de perechi semn HMR–intrare. Sunt 491.088 T la dus și 500.880 T la retur la 900 Q. Cele 134 de cazuri dirijate cu salturi au rămas în afara acestui circuit.

La gradele 16–18, gruparea celor două cifre reduce local 70.092 T la 49.002 T pe 102.784 de probe. Vârful crește de la 900 la 936 Q. Nu extrapolăm această economie la alte grade. [Program](neon_local/check.py) · [Recipisă](neon_local/receipt.json).

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au construit fișiere de concurs și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele și costurile. `./replay.ps1 -Full` regenerează cele trei rezultate.
