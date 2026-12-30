<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două transformări pentru instanța DQI

**VERIFIED, algebră și controale numerice.** Prețurile de circuit sunt separate în [COST.md](COST.md). Folosim F de ordin 4096 cu polinomul 0x1053. Toate semnele de scădere devin adunări. Un polinom apare în ordine de grad crescător dacă nu specificăm că este inversat. Scriem [·]₊ pentru partea polinomială a unei serii Laurent la infinit.

## Intrările, scara și ieșirile

Momentele sunt Sⱼ=∑ₓ wₓ xʲ pentru 0≤j<70, wₓ=x eₓ. Cele 70 de cuvinte au 840 de biți. Constructorul din [direct.py](direct.py) folosește exclusiv aceste momente la decodare. El reconstruiește numărul de poziții, apoi completează locatorul monic prin factorul public al greutății determinate. Pe domeniul completat cerem valori zero la rădăcinile adăugate. Încadrarea greutății într-un circuit cu număr fix de pași rămâne neimplementată.

[Controlul de intrare](../receipts/budget.json) fixează ordinea, sămânța 0x76D310 și histograma wₖ² a celor 102.400 de probe din primul consiliu S3. Urmează 14 sindroame individuale din audit/controls și audit/extra ale arhivei. Sunt distincte de cele 4.352 de probe din replay-ul istoric complet. Pentru S3 izolat folosim cuvintele fizice din [reconstrucția F10](../../s3_chien_s2_council_01/chair/native76.py). Pentru traseul de la zero, perechea generată este monică. Cele două calcule se întâlnesc numai la comparația cu reperul.

Dacă D este monic completat, N₀/D este funcția rațională ∑ wₓ/(X+x), iar K₀ este interpolantul lui w, atunci

    D′ K₀ ≡ N₀          (mod D)
    D₇₆ = λD
    N₇₆ = λ(U N₀ mod D)
    K₇₆ = U P² K₀ mod D.

U este polinomul public de noduri al sursei și P=∏ᵢ(X²+X+dᵢ) este produsul celor opt cuadratice ale convertorului. Factorul nenul λ este coeficientul dominant al datelor reale. Compararea cuvintelor a verificat inclusiv scara lui N. Formula pentru N₀ rezultă prin înmulțirea descompunerii în fracții simple cu D și evaluarea la rădăcini. Convenția momentelor contează. Pentru context despre ecuația-cheie folosim [Bras-Amorós și O'Sullivan](https://crises-deim.urv.cat/uploads/publications/481.pdf). Identitățile și prețurile specifice de aici sunt verificate local.

## A. S3 fără deflație la locuri CRT

Pornim numai din D₇₆ și N₇₆. Extragem rădăcinile pătrate ale **coeficienților**, păstrând indicii. În X=t² rezultă

    L(t)=B₀(X)+t A(X),    Y(t)=sqrt_coeff(N₇₆)
    B=B₀+γ A,             γ=lc(B₀)/lc(A)
    H=lc₃₄(Y)/lc(A),      Y+HA=y₀(X)+t y₁(X).

A are grad 17. B și fiecare y au grad sub 17. Căutăm separat u,v cu A u+B v=y și deg v<17. Dacă F este șirul primilor 17 coeficienți negativi din v/A la infinit, atunci v=[A F]₊ și u=[B F]₊. Rezultă o problemă Bézout cu două părți drepte. Legătura clasică dintre matricile Hankel și Bézout apare în [García-Armas, Ghorpade și Ram](https://arxiv.org/pdf/1011.1760). Următoarea recurență lucrează cu momentele la infinit.

Pentru a,b la un pas, n=deg a, m=deg b, d=n−m. Descompunem a=q b+c și y=h b+y′. Copilul lucrează cu b,c,y′. Coeficientul său de lângă c este u deoarece b(s+q u)+a u=y′. Mai direct, din a u+b v=y rezultă c u+b(v+q u+h)=y′. Fracțiile satisfac

    v/a + u/b = y/(ab).

Membrul drept începe cel mai devreme la X^(−m−1), deci primele m momente ale lui F vin direct de la copil. Pentru j=0…d−1 se calculează succesiv

    bₘ F[m+j] = [X^(−1−j)] y/a + ∑ᵢ₌₀ᵐ⁻¹ bᵢ F[i+j].

Indexarea lui F începe la coeficientul lui X⁻¹. Primii d coeficienți ai lui y/a sunt determinați din h și b, fiindcă y′ are grad sub m. Inversa obține aceiași coeficienți din F, de unde h prin cele două transformări triunghiulare inverse. Se reconstruiesc apoi y=h b+y′ și a=q b+c. Gradul real al lui b este selectat în calculul pe cuvinte. Nu am trecut acest control ca operație gratuită într-un circuit.

Intercalând u=u₀+t u₁ și v=v₀+t v₁, obținem W=H+u+(t+γ)v. Atunci A W=Y+L v. Prin pătrare, D′₇₆ K=N₇₆ modulo D₇₆ unde K=square_coeff(W). Ordinea descrescătoare a coeficienților pozitivi ai lui W dă o transformare triunghiulară inversabilă cu diagonala lc(A) a celor 34 de momente intercalate. Termenul constant restituie H. K este K₇₆ fără factorul P². Acesta se mută în măștile scanării.

[Rezultatul](../receipts/euclid17.json) conține 409 salturi de grad pe lotul ponderat și niciunul pe cele 14 cazuri istorice. Toate au fost rezolvate la nivel de cuvânt. Cele 612 cazuri suplimentare acoperă fiecare grad al primului cât, cu 34 de intrări de bază pentru părțile drepte și două dense per grad. După readucerea factorului, amprenta K₇₆ coincide cu cea anterioară. Subtotalul cu produse separate depășește deja bugetul.

## B. De la sindrom direct la (D,K₀)

### B1. Recuperarea locatorului

La infinit, polinomul de 70 de termeni definește seria rațională modulo X⁻⁷¹. Fracțiile continue ale raportului dintre ∑ⱼ Sⱼ X^(69−j) și X⁷⁰ dau polinoamele de legătură. Recursia euclidiană se oprește înaintea primului rest cu grad sub 35, după construirea convergentului a cărui fracție corespunde celor 70 de termeni. Dacă două fracții proprii de grade ≤35 coincid în acești termeni, numărătorul diferenței trebuie să fie zero, deoarece gradul produsului celor doi numitori nu depășește 70. Fracția redusă fixează numitorul monic și greutatea. Completarea suplimentară la gradul 35 este aceea din geometria #76.

### B2. Rezolvarea directă prin urmă

Fie L(t)=sqrt_coeff(D). Fiecare rădăcină x a lui D corespunde unei rădăcini ρ=√x a lui L. Lucrăm, dacă este nevoie, în corpul de descompunere al polinomului. L este fără pătrate pe domeniul admis. F=L′/L=∑ρ1/(t+ρ). Matricea Tᵢⱼ=[t^(−1−i−j)] F este V Vᵀ cu Vᵢρ=ρⁱ, deci este inversabilă. Pentru μᵢ=√Sᵢ, 0≤i<35, vectorul k al coeficienților lui sqrt_coeff(K₀) rezolvă

    T k = μ.

Într-adevăr, (Vᵀ k)ρ=√wₓ. Pentru punctele de completare această valoare este zero. Pe traseul de evaluare directă nu construim N₀. Pe retur, din D,K₀ restituim N₀=D′K₀ mod D și dezvoltăm N₀/D pentru a obține cele 70 de momente. Acest retur este o verificare de bijecție pe cuvinte. Eliminarea reversibilă a tuturor datelor de lucru trebuie prețuită separat.

### B3. Blocurile care sar peste pivoți nuli

Pentru seria proprie F=B/A cu A monic, pornim cu R₀=A, R₁=B și Rᵢ=qᵢRᵢ₊₁+Rᵢ₊₂. Definim P₋₁=0, P₀=1, Pᵢ₊₁=qᵢPᵢ+Pᵢ₋₁. Fie nᵢ=deg Pᵢ și dᵢ=deg qᵢ. Coloanele tʲPᵢ pentru 0≤j<dᵢ formează o bază prin gradele lor distincte. Funcționala de asociere este Λ(g)=[t⁻¹] Fg. Avem F Pᵢ=polinom+Rᵢ₊₁/A, deci Pᵢ este ortogonal la gradele sub nᵢ+dᵢ−1. Prin urmare blocurile diferite sunt ortogonale. În același bloc,

    Pᵢ Rᵢ₊₁/A = 1 / (qᵢ+Pᵢ₋₁/Pᵢ+Rᵢ₊₂/Rᵢ₊₁).

Termenii adăugați lui qᵢ sunt strict proprii. Primii 2dᵢ−1 coeficienți negativi coincid cu cei din 1/qᵢ. Prin înmulțire triunghiulară, inversa blocului Gram are elementele [t^(1+j+k)]qᵢ. Dacă Vₚ conține coloanele bazei în ordinea blocurilor, rezultă T⁻¹=Vₚ diag(Gᵢ⁻¹) Vₚᵀ. Aici d₀=1 și toate gradele următoare sunt pare, deoarece 1/F=t+B₀(t²)/A(t²). [Pozza și Pranić](https://arxiv.org/pdf/1903.11395) oferă context despre relația dintre momente, polinoame ortogonale și salturile de grad. Deducția peste F și verificările pe instanța DQI sunt proprii.

**VERIFIED.** [direct.py](direct.py) a dat zero diferențe la revenire și aceeași ieșire în convenția #76 pe 102.400+14 intrări. Am forțat toate cele 630 de combinații 1≤d≤k≤35 cu suport {1,…,k} și wₓ=x^(k−d)/D′(x) pentru D fără completare. Aceste etichete dau N₀=X^(k−d), deci primul salt are grad d. Se adaugă cazul greutății zero. În lotul ponderat, 731 traiectorii au sărit un grad la locator, 409 la etapa de urmă, două în ambele, deci 1.138 de traiectorii distincte ar invalida cel puțin o presupunere de regularitate. [Recipisă](../receipts/direct.json).

### B4. Reducerea la două sisteme care au aceeași matrice

Scriem B₀/A=γ+∑ᵢ≥₁ hᵢ X⁻ⁱ. Pentru 0≤j≤33 punem φⱼ=[tʲ/F]₊. Fie J matricea cu coloanele 1,φ₀,…,φ₃₃. Este unitar triunghiulară. Scriem δⱼ=tʲ/F+φⱼ, o serie strict negativă. Atunci Fφⱼ=tʲ+Fδⱼ, fără termen de grad −1, deci coloana constantă este ortogonală pe celelalte. În Fφᵢφⱼ, contribuția la t⁻¹ este doar [t⁻¹] tʲδᵢ, fiindcă Fδᵢδⱼ începe la t⁻³. Rezultă

    Jᵀ T J = 1 ⊕ [[0,H],[H,0]],   Hᵢⱼ=hᵢ₊ⱼ₊₁,   0≤i,j<17,

după gruparea indicilor pari și impari ai lui φ. Astfel, rezolvarea celor două sisteme H cu aceleași controale, dar părți drepte diferite, este suficientă. Programul [chart.py](chart.py) construiește H⁻¹ prin fracțiile continue ale lui (B₀+γA)/A, verifică explicit și H aplicat soluției, apoi compară toți coeficienții cu prima construcție. În circuit sunt disponibile h₀…h₁₇. Referința pe cuvinte generează h₁₈…h₃₃ separat pentru verificarea inversă.

**VERIFIED, numai pe porțile implementate.** Componentele J și Jᵀ se aplică prin același algoritm triunghiular, citind cuvintele în ordine inversă pentru transpusă. Pentru un bloc cu a cuvinte la intrare și b la ieșire, forma Toeplitz are a+b−1 coeficienți. Se descompune într-o sumă de progresii geometrice la a+b−1 puncte distincte prin inversarea unei matrice Vandermonde publice. Fiecare termen cere o singură înmulțire a două forme liniare pe registre disjuncte. Pivotăm pe un cuvânt existent, distribuim produsul prin conjugare cu CX și restaurăm ambele intrări. La J distanțele active sunt impare, ceea ce separă două blocuri. Repartiția este căutată exact prin programare dinamică pentru această schemă. Pentru context privind acumularea biliniară folosim [Dumas și Grenet](https://arxiv.org/pdf/2307.12712).

La pregătire se împart în loc cele 18 cuvinte ale lui B₀ inversat la A inversat, cu termen constant unu, pentru a obține h₀…h₁₇. Această operație și inversa au câte 59 de produse scalare. Cele două transformări J au câte 129. Patru aplicări din fiecare tip dau 4×(59+129)×42=31.584 T, pe 840 de fire. [Registrul](../receipts/chart.json) conține separat proba de pivot. Transformările mijlocii complete H⁻¹ se introduc ca valori de referință în această simulare, la ambele sensuri. Nu li se atribuie cost zero în comparația arhitecturilor.

### B5. Pivotul implementat

Pentru matricea [[a,b],[b,c]], Δ=ac+b². Marcăm z=[Δ=0], g=z[a=0]. Coeficienții sunt a*=a+g, b*=(1+z)b, c*=(1+z)c+z și Δ*=Δ+za*. Dacă Δ≠0 funcționează rezolvarea completă, inclusiv pentru a=0. Dacă Δ=0, a≠0 se aplică doar primul pivot, păstrând a doua valoare. Altfel se păstrează ambele intrări și se cere un bloc mai lung. Acest ultim caz nu este rezolvat de pivotul local.

[pivot.py](pivot.py) aplică adjuncta prin trei produse pe pereche și normalizează cele două cuvinte cu inversa lui Δ*. La dus plătește semnele cu matricea directă, la retur cu cele două proiecții intermediare normalizate și adjuncta. Arborii de test zero, norma, inversele din turn, registrele temporare și fanionul sunt refăcute local. Cei 622 T pe direcție cuprind 42 pentru determinant, 46 pentru testele și restaurările de zero, 24 pentru corecția determinantului, 24 pentru pregătirea coeficienților, 66 pentru inversă și 420 pentru cele două părți drepte. Fiecare bit HMR are propriul coeficient, care trebuie să dispară. 840+92=932 este vârful local cu operanzi deja în registrele de date. Nu se includ păstrarea fanioanelor peste alte apeluri și controlul următorului pas.

[Recipisa pivotului](../receipts/pivot.json) acoperă câte 102.414 exemple la capul momentelor și la prima pereche a lui H, plus 16.384 de cazuri dirijate. Pe loturile de date s-au întâlnit 21 și 26 de primi pivoți nuli cu determinant nenul, respectiv 19 și 21 de determinanți nuli care cer pas scurt. Testul integrat în J repetă a doua familie de măști. Nu o adunăm de două ori.

### B6. Convenția măștilor de scanare

La x activ, notați cu G(x) factorul public din compensarea adaptivă a lui #76. Factorul anterior este G/(x U P²). Pentru S3 izolat devine G/(x U), pentru un decodor nou urmat de S3 anterior devine G/(x P²), iar pentru ieșirea directă este G/x. Acțiunea pe masca binară este **transpusa** multiplicării cu acea constantă. Toți factorii sunt nenuli la cele 4.026 de puncte scanate, inclusiv pivotul virtual. Astfel se păstrează exact mulțimea măștilor nule și deciziile despre cele 259 de relații de scurtare. Un factor global nenul la D păstrează testul de rădăcină. O coloană monică explicită se poate introduce și retrage cu 12 qubiți curați pentru scanare.

[scan.py](scan.py) verifică, pentru toate cele patru convenții, baza completă de biți a măștii și a valorii pe fiecare punct, precum și inversa rețelei clasice. Au trecut 2.318.976 de perechi de biți, fără T suplimentare pentru schimbarea scalarului. Nu s-a compilat scanarea integrală sau programul clasic complet. Media de 43.965,040407 rămâne condiționată de păstrarea transportului măștilor și a etapelor de compensare. [Recipisă](../receipts/scan.json).
