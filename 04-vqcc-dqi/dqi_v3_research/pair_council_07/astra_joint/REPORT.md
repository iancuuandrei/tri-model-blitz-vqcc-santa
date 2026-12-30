<!-- SPDX-License-Identifier: Apache-2.0 -->
# Runda 7 · Astra Joint · De la 70 de momente la ambele frontiere printr-un creion Hankel

**VERIFIED pe cuvinte.** Există un drum în ambele sensuri care elimină pasul intermediar global cu D și N. Are o tăietură nouă de **840 de biți**, cu inversă pe promisiune, înainte de h=6. Din ea obțin proiecția și tangenta pe fiecare fibră prin restricția aceleiași forme bilineare. Când toate cele 35 de greutăți dintr-o fibră au suma zero, restricția rămâne nesingulară. Pe 309 probe am refăcut ambele pachete locale și momentele inițiale, fără erori.

**VERIFIED pe porți, strict local.** Din noul pachet se poate aduna momentul lipsă S₇₁ într-o țintă arbitrară cu **1.470 T pe sens, Q=852**, fără HMR. Am verificat valorile și restaurarea pe 102.400 de probe ponderate, 40 dirijate comune și 344 de verificări suplimentare. Această operație intră în calculul creionului.

**PROJECTED pentru circuitul complet.** Principala problemă este dezvăluirea coerentă a nucleelor creionului. Eliminarea densă folosită de referința CPU este mult prea scumpă. Nici transformarea din momente în pachet nu are încă sinteză reversibilă. T la dus, T la întors și vârful Q global sunt necunoscute. Fără scor sau recomandare de build.

[Programul pe cuvinte](joint.py) · [Porțile S₇₁](odd.py) · [Produsele pe blocuri](blocks.py) · [Probe și martori](check.py) · [Rezultate](receipt.json) · [Predare](handoff.json)

## 1. Contract și traseu efectiv

Folosesc K=GF(4096), modulul 0x1053. Pozițiile reale sunt distincte și nenule la intrare, cu gₓ=x eₓ nenul. Zerourile de umplere nu intră în sumă. Pe frontiere primesc sau emit numai pachete de 105 octeți, cu ordinea biților little-endian. Cele 35 de cuvinte de locator și prefix sunt urmate de cele 35 ale numărătorului. Coeficienții sunt în ordinea crescătoare a puterilor, fără termenul monic. Baza pe 12 biți este cea din R6, cu vectorii

    1, 937, 1198, 70, 196, 1441, 12, 959, 1853, 808, 1328, 2937.

Programul de test folosește următoarele funcții, fără etichete sau grade transmise între ele.

    S[0..69] → chart → (B,V) pe 105 octeți
             → first_from_packet → h=6 pe 105 octeți
             → second → h=9 pe 105 octeți
             → merge → h=6 pe 105 octeți
             → restore → S[0..69].

În plus, unchart inversează separat prima tăietură. restore(h9,9) verifică direct și celălalt drum de întoarcere. Referința CPU utilizează liste și tablouri temporare. Lungimea unui pachet măsoară informația la tăietură, nu memoria de lucru.

## 2. Cele două funcționale de ridicare la pătrat

Scriu λ(f)=Σ gₓ f(x), Sⱼ=λ(Xʲ). La capacitate r folosesc matricea Hankel (Sᵢ₊ⱼ) de ordin r. Rangul său k este numărul punctelor reale. Într-adevăr, pentru Wᵢₓ=xⁱ, ea este W diag(g) Wᵀ. Primele k coloane sunt independente, minorul principal de ordin k este nesingular, iar restul coloanelor sunt combinații ale lor. Afirmația nu cere nesingularitatea minorilor de ordine mai mici. Eliminarea caută pivot pe coloană cu permutare de linii.

Numesc H minorul de ordin k și L=(Sᵢ₊ⱼ₊₁) de același ordin. Pentru k>0 rezolv

    H A = (√S₂ⱼ)ⱼ,           H B = (√S₂ⱼ₊₁)ⱼ,       0≤j<k.

Rădăcina pătrată în K este Frobenius la puterea 11. Prin Vandermonde, pentru orice punct real,

    gₓ A(x)² = 1,            gₓ B(x)² = x.

Aceste două proprietăți sunt suficiente, chiar dacă pentru B aleg un alt reprezentant cu aceleași valori pe suport. Pentru orice j≥0,

    S₂ⱼ   = (Σᵢ Aᵢ Sⱼ₊ᵢ)²,     S₂ⱼ₊₁ = (Σᵢ Bᵢ Sⱼ₊ᵢ)².                   (1)

Demonstrația este ridicarea la pătrat a sumelor λ(XʲA) și λ(XʲB). Pentru generarea lui Sₜ, t≥2r, cel mai mare indice citit este ⌊t/2⌋+r−1<t. Formula nu cere un coeficient al recurenței globale. La k=0 toată seria este nulă.

### 2.1 O tăietură reversibilă de exact 840 de biți

Fixez n=35 la rădăcină. Aleg B de grad <n astfel.

- La k=n folosesc soluția din H de mai sus.
- La 0<k<n impun B(0)=1 și scriu B=1+XU, cu deg U<k. Rezolv L U=(√S₂ⱼ₊₁+Sⱼ)ⱼ. Matricea L este nesingulară deoarece greutățile efective gₓ x sunt nenule. Prin evaluare rezultă aceeași identitate gₓ B(x)²=x.
- La k=0 aleg B=1.

B este nenul în toate cazurile. Fie d cel mai mic indice cu B_d≠0. Prin construcție, d>0 implică k=n. Scriu n cuvinte pentru B, inclusiv zerourile de la capăt, și exact n cuvinte pentru

    V = (S₀,S₂,…,S₂d−₂, Sₙ₊d,Sₙ₊d₊₁,…,S₂ₙ₋₁).

Primul segment este vid pentru d=0. Din B recitesc d, deci nu transmit nici k, nici o ramură de excepție.

**Inversa pe promisiune.** Așez momentele din V la indicii lor. Pentru j=n−1,…,d, în această ordine, calculez

    Sⱼ₊d = (√S₂ⱼ₊₁ + Σᵢ>d Bᵢ Sⱼ₊ᵢ) / B_d.

Toți indicii citiți sunt strict mai mari decât j+d. La d=0 am terminat. În caz contrar, j=d−1 ar duce la o ecuație cu două soluții. Aleg valoarea exactă prin

    Σᵢ≥d Bᵢ² S₂ᵢ₋₁ = Σₓ gₓ B(x)² / x = k mod 2 = 1.                (2)

Toate pozițiile sunt nenule la rădăcină. Coeficientul lui S₂d−₁ este B_d²≠0, iar ceilalți termeni sunt deja disponibili. Pentru j=d−2,…,0 calculez S₂ⱼ₊₁ prin (1). Acum j+d>2j+1, deci toate sursele sunt cunoscute. Astfel se recuperează exact cele 70 de momente. La pasul h=9 folosesc forma generală din §2, valabilă și pentru o poziție locală zero cu g nenul, fără a împărți prin acea poziție.

**Martor pentru condiția B(0)=1.** Fie U grupul de ordin 65 generat de 2⁶³. Folosesc primele 35 de elemente în ordinea puterilor, respectiv celelalte 30, cu g=x⁻⁵. Fără condiția din zero ambele soluții minimale sunt B=X³. Diferența momentelor este Σₓ∈U xʲ⁻⁵, nulă pentru 0≤j≤69 în afară de j=5. Dar V reține numai S₀,S₂,S₄ și S₃₈…S₆₉. Cele două pachete necorectate coincid. Cu condiția din zero pachetele diferă și se inversează corect. [chart_trials](check.py) verifică și toate d=0…34 prin g=x^(1−2d) la rang 35.

### 2.2 Ce se poate calcula direct în pachet

Pentru i≥d avem Vᵢ=S₃₅₊ᵢ, iar pentru i<d, Bᵢ=0. Rezultă

    S₇₁ = (Σᵢ₌₀³⁴ Bᵢ Vᵢ)².

Nu se execută nici măcar un test asupra lui d în acest circuit. S₇₁ apare la poziția 7 din șirul proiectat de la §3. La prima trecere, extend_from_packet refolosește B chiar și când k<n, generează A o singură dată dacă sunt necesare momente noi și citește S₇₁ din produsul de mai sus. Referința reface temporar S din pachet. Păstrarea simultană a B și a tuturor momentelor nu încape la Q=876.

## 3. Proiecția și tangenta dintr-o singură restricție

În pasul de corp q=64, apoi q=8, folosesc γ=12, apoi 70 și δ=γ^q+γ, deci δ=937, apoi 1. În coordonatele aliniate, x=v+γu, u=(x^q+x)/δ, u,v în GF(q). Gândește x ca poziție locală a părintelui. Greutatea g rămâne mereu în K. Aplic (1) până la indicele 2k+q−2 inclusiv. La primul pas sunt necesare cel mult S₇₀…S₁₃₂.

Pentru fiecare dintre cele q valori publice a ale coordonatei superioare formez **același creion liniar în a** cu intrările

    P(a)ᵢⱼ = Sᵢ₊ⱼ₊q + Sᵢ₊ⱼ₊₁ + δ a Sᵢ₊ⱼ,          0≤i,j<k.
    P(a)   = W diag(gₓ δ(uₓ+a)) Wᵀ.

Echivalent, det P(Z) / (δᵏ det H) = ∏ₓ(Z+uₓ). Multiplicitatea reală m a fibrei a se citește ca dimensiune a nucleului, indiferent de anulările dintre g. Pentru a include umplerea în F ar mai intra Z^(r−k). Programul nu memorează F.

Dacă s=rang P(a)=k−m este k, nu emit nimic pentru acea fibră reală. Dacă s<k, prima coloană dependentă, de indice s, produce **C** monic de grad s, cu P(a)·coeff(C)=0. Coloanele sunt numerotate de la zero. Același argument Vandermonde aplicat doar exteriorului arată că

    C(X) = ∏_{x cu uₓ≠a} (X+x).

La s=0 avem C=1. La s=k nu adaug o coloană de grad k și nu construiesc locatorul global. Determinarea lui C are un cost real. Testez rangul pentru toate valorile publice a, fără ca un oracol să-mi spună care sunt ocupate.

Pe fibra nevidă notez Y=X+γa. Restrâng forma λ(fh) la baza C, CY,…,CY^(m−1), folosind vectorul λ(CYⁱ) pentru tangenta de rang unu. Sunt suficiente

    bⱼ = λ(C²Yʲ),  0≤j≤2m−1,         tⱼ = λ(CYʲ),  0≤j≤2m−2.
    Rᵢⱼ=bᵢ₊ⱼ,                         Jᵢⱼ=bᵢ₊ⱼ₊₁,  0≤i,j<m.

Pentru b, gradul maxim citit este 2s+2m−1=2k−1. Pentru t este s+2m−2≤2k−2. Nu mai trebuie extinsă seria. Translația se face prin coeficienții binomiali modulo doi.

Fie Wₐ matricea Vandermonde locală pe v. Atunci R=Wₐ diag(g C²) Wₐᵀ, J=Wₐ diag(g C² v) Wₐᵀ și t[:m]=Wₐ (g C). Toate C(x) de pe fibră sunt nenule. În particular R este nesingulară și la Σg=0. Pentru ε²=0 obțin identitatea comună, unde t₀ desemnează aici vectorul t[:m],

    det(ZR+J+ε t₀ t₀ᵀ) / det R
       = ∏(Z+v) · (1+ε Σ g/(Z+v))
       = Dₐ(Z) + εNₐ(Z).                                           (3)

Se vede prin trecerea la baza diagonală și dezvoltarea determinantului în ε. Factorul (g C)²/(g C²) este exact g. Egalitatea este polinomială, deci nu e necesară evaluarea într-un pol.

În [compress](joint.py) folosesc aceeași matrice R la **două coloane din dreapta**.

    R d = (bₘ,…,b₂ₘ₋₁)ᵀ,           R p = t[:m].

Prima dă coeficienții lui Dₐ sub termenul monic. A doua dă p(v)=1/C(x) pe fiecare punct al fibrei. Astfel ℓⱼ=Σᵢ pᵢ tᵢ₊ⱼ=Σₓ∈a gₓ vₓʲ, pentru j<m. Coeficientul lui Nₐ de indice l este Σᵢ₌ₗ₊₁ᵐ dᵢ ℓᵢ₋ₗ₋₁, cu dₘ=1. Aceste ecuații implementează (3) fără un determinant polinomial stocat. Când fibra conține toate rădăcinile, perechea produsă este deja cea cerută la ieșire. Pentru prefixul zero această ieșire poate coincide chiar cu polinoamele de la rădăcină.

### 3.1 Umplere, a doua trecere și retur

La grupa zero adaug r−k factori Y, prin deplasarea în sus a ambelor liste de coeficienți. Celelalte grupe vide rămân (1,0) și nu ocupă sloturi. Scanarea a în ordinea numerică a coordonatelor din turn produce ordinea cerută.

La trecerea următoare citesc h=6 exclusiv din octeți, formez primele 2r momente locale din Nₐ/Dₐ și reaplic §2 și §3 la q=8. Un sufix zero real cu g nenul dă o coloană Vandermonde validă și rămâne în calculul rangului. Zerourile comune din numărător și locator nu contribuie la momente. Le reintroduc după citirea rangului.

La retur h=9→6 translatez polinoamele după cei trei biți intermediari și înmulțesc local perechi duale prin (d,n)(e,f)=(de,df+ne). La h=6→S dezvolt fiecare fracție strict proprie până la 70 de momente, aplic translația transpusă a prefixului și însumez. Nu se recompune niciun părinte global. Faptul că returul citește exclusiv ieșirea dovedește injectivitatea pe promisiune, fără a stabili un program de ștergere a temporarelor din sensul direct.

## 4. De ce nu ajung pur și simplu cele două polinoame A,B

Aici folosesc soluțiile minimale la k fix, nu varianta cu condiție în zero. Pun M(X)=X A(X)²+B(X)². Atunci deg M≤2k−1, M′=A², iar fiecare punct real al suportului este o rădăcină simplă nenulă, cu g=1/M′(x). Reciproc, oricare k asemenea rădăcini, ponderate prin această formulă, satisfac aceleași două sisteme din §2. Unicitatea soluției la k fix dă exact perechea A,B de pornire.

Prin urmare ambiguitatea maximă este **binom(2k−1,k)**. Pentru atingere aleg un M monic cu 2k−1 rădăcini distincte nenule și separ coeficienții impari și pari prin rădăcina pătrată. Sunt momente distincte pentru suporturi distincte, deoarece diferența ar fi o relație Vandermonde pe cel mult 2k puncte.

- La k=35 sunt 56.093.138.908.331.422.716 alegeri. Păstrarea literală a ambelor polinoame cere încă **66 de biți** de selecție în cel mai rău caz. Cu 840+36 fire această tăietură nu este injectivă.
- Chiar dacă proiecția F ar fi disponibilă, aleg toate cele 64 de sufixe din prefixul 1 și cinci din prefixul 2 ca rădăcini ale lui M. Orice 34 din prima grupă și una din a doua dau același F și aceeași pereche A,B. Cele 5·binom(64,34)=8.101.440.052.651.737.120 alegeri cer cel puțin **63 de biți** suplimentari.
- Verificarea finită include toate submulțimile pentru k=1…5, 37 de alegeri la k=35 și două pachete h=6 diferite cu proiecție fixă. Cardinalitatea mare este demonstrată algebric. Nu s-au enumerat toate alegerile de ordin 35.

Limita se referă exact la păstrarea literală a lui A și B. Tăietura (B,V) din §2.1 evită acea ipoteză.

## 5. Porți, spațiu și componente neprețuite

### 5.1 VERIFIED exclusiv operația locală S₇₁

[odd.py](odd.py) verifică toți cei 144 de termeni ai tablei produselor vectorilor de bază pentru tensorul binar simetric cu 42 de produse din [shear.json](../../clean_sheet_290/receipts/shear.json). Pentru fiecare pereche de forme expun cei doi biți prin CX în propriile cuvinte. Aplic un CCX și distribui ieșirea pătrată prin conjugări CX pe țintă. Desfac toate schimbările de bază. Nu am controale sau temporare suplimentare și nu măsor nimic.

| Fire | Funcție |
|---|---|
| 0…419 | B intact |
| 420…839 | V intact |
| 840…851 | z ← z XOR S₇₁ |

La dus și separat la întors sunt 1.470 CCX, 45.920 CX, zero CCZ, CSWAP sau HMR. Sunt 2.940 T pentru operație și anularea ei la Q=852. Testez ținte zero și ocupate, compar toate firele și aplic lista inversă. Nu există semne HMR de corectat.

Pe lotul comun, constructorul de probe al acestui bloc izolat interpolează B din pozițiile de referință, cu punctul 0 suplimentar la rang mic. Nu prețuiesc această interpolare drept convertor de intrare. Pentru cele 344 de teste suplimentare am generat pachetul din momente, inclusiv d=0…34. Cele 344 cuprind cele 309 verificări ale traseului și 35 pentru ordinele lui B. Există suprapunere cu lotul comun.

### 5.2 VERIFIED algebra blocurilor și PROJECTED prețul produselor

La k=n=35, dacă A,B și S₃₅…S₆₉ sunt deja disponibile, [blocks.py](blocks.py) calculează Tⱼ=S₇₀₊ⱼ, j=0…62, în 273 de produse izolate. Pentru un bloc de l coeficienți și m ieșiri, cᵢ=Σⱼ aⱼ bᵢ₊ⱼ folosește l+m−1 produse. În punctele distincte α cu baza Lagrange Lα, adun la cᵢ termenii

    αⁱ (Σⱼ aⱼ αʲ) (Σₜ bₜ [Xᵗ]Lα).

Identitatea urmează din interpolarea monomului Xⁱ⁺ʲ. Ridicarea la pătrat a ieșirilor este liniară pe biți. Testez matricile de interpolare și opt intrări arbitrare în raport cu bucla scalară.

1. Pentru T₂ᵣ₊ₚ la r=0…15, p=0,1, adun partea din cele 35 de momente date. Sunt 2·50 produse.
2. Pentru r=h…2h−1, h=1,2,4,8, adun contribuția din T₀…T₂ₕ₋₂. Ea citește ultimele 2h−1 cuvinte din nucleul de paritate p. Sunt 2·(1+4+10+22) produse.
3. Pentru r=16…31 la paritate pară, respectiv până la 30 la paritate impară, ajung cele 32 de ieșiri deja disponibile și coada intrării. Sunt 50+49 produse.

Prețul izolat proiectat este 273·42=11.466 T pe sens, fără HMR, la registre disjuncte. Registrele brute ale acestei versiuni au 12·(35+35+35+63)=2.016 biți și ajung la 2.436 dacă momentele mici se păstrează. Acest model include deja S₇₁. Nu adaug peste el prețul din §5.1. Nu încape la Q=876.

### 5.3 Ce oprește o revendicare competitivă

La k=35, o desfășurare densă pe toate cele 64 de valori a face numai pentru actualizările submatricelor 64·Σᵢ₌₀³⁴ i²=875.840 produse. La 42 T pe produs izolat modelul dă 36.785.280 T la dus. Acesta este un motiv să eliminăm implementarea densă ca opțiune de circuit. Nu este o limită pentru creionul structurat.

Rămân neprețuite conversia S↔(B,V), rangul și selecția coerentă a pivoților, obținerea lui A, extinderea la lățime mică, nucleele simultane ale creionului, restricțiile locale, translațiile și diviziunile cu date cuantice, gruparea variabilă, refacerea auxiliarelor și returul complet. Nu există încă un program de porți care să dovedească respectarea celor 36 de fire disponibile. Orice variantă cu HMR ar trebui să plătească separat fiecare semn independent. Plafonul comun de 251.855,432078 T pentru toate aceste operații în ambele sensuri, după coada de 65.381 T din R6, rămâne neatins.

O direcție testabilă este extragerea simultană a primelor coloane dependente din P(Z), păstrând numai câte o relație pentru fiecare grad necesar. Invarianta de verificat este că spațiul nucleului la a are baza C, XC,…,X^(m−1)C. Orice substitut pentru eliminarea densă trebuie să producă exact această restricție inclusiv la pivot principal nul și sumă de reziduuri nulă.

## 6. Dovezi și reproducere

| Parte verificată | Domeniu | Rezultat |
|---|---|---|
| Proiecții în baza aliniată | 4.096 + 64 coordonate | zero diferențe |
| Traseu complet, pe cuvinte | 128 ponderate R6, 40 dirijate comune, 69 dirijate suplimentare R6, 72 locale | 309 treceri și retururi exacte |
| Fibre reale la h=6 | 4.367, dintre care 232 cu Σg=0 | maxim 35 reale cu Σg=0 |
| Fibre reale la h=9 | 5.392, dintre care 246 cu Σg=0 | maxim 8 reale cu Σg=0 |
| XOR S₇₁ și inversa, porți | 102.400 ponderate + 40 comune + 344 verificări suplimentare | zero erori de valoare sau restaurare |

Înaintea comparațiilor am verificat amprentele ambelor tablouri R6 și ale intrărilor cu [tower.json](../../pair_council_06/receipts/tower.json). Am comparat și construcția directă a coeficienților locali din puncte, strict în test. Indicii exacți, martorii, amprentele codului, pachetelor și porților se află în [receipt.json](receipt.json). Lotul de 102.400 se referă numai la blocul pe porți. Nu pretind aceeași acoperire pentru traseul complet.

Comanda din directorul alocat este

    $env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\astra_joint'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py

Sunt necesare referințele R6 în poziția curentă și mediul local Python cu NumPy și psutil. Toate calculele au rulat prin guard pe un procesor logic, fără GPU. Fără build, KMB, verificator oficial sau upload.

**Surse locale consultate.** [Brieful](../BRIEF.md), [R6 rezultate](../../pair_council_06/RESULTS.md), [sinteza §§1–3 și 6](../../pair_council_06/synthesis/SYNTHESIS.md), [gradarea](../../pair_council_06/synthesis/graded.py), [frontierele](../../pair_council_06/chair/TAIL.md), [obstrucția coeficient cu coeficient](../../pair_council_06/chair/OBSTRUCTION.md), [baza](../../pair_council_06/chair/tower.py), [codificarea locală](../../pair_council_06/chair/tower.cpp), [R5 H](../../pair_council_05/astra_link/MATH.md), [conectarea H](../../pair_council_05/chair/linked_H.py), [cohorta R3](../../pair_council_03/chair/dual.py), [convenția pentru tensor](../../pair_council_02/chair/boolean.py). Demonstrațiile de mai sus sunt deducții locale, fără pretenție de prioritate bibliografică.
