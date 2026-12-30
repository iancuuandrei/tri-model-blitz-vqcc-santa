<!-- SPDX-License-Identifier: Apache-2.0 -->
# max_state · O frontieră pentru algoritmul quotient-difference

**Verdict · fără build.** Perechea de rânduri admite o codificare mobilă în 2m+2 cuvinte de câmp, inclusiv spațiul pachetului. Două actualizări dau exact coeficienții monici ai pasului, fără refacerea lui R sau V. Pe traseul 9→35 o singură intrare și o singură ieșire în fiecare sens cer deja, împreună cu mișcarea interioară, **388.416 T** în modelul restrâns de celule independente de mai jos. La 285 B rămân sub 235.316,425 T după prefixul de 23.434 T și Chien, inclusiv pentru restul lucrărilor. #76 rămâne reperul certificat din brief, 306,231705418 B.

## Invariantul

Scriu pᵢ pentru rândul inversat în x și împărțit la kᵢ=Dᵢ[0]. Dacă fᵢ=Lᵢ+Mᵢz, atunci

    pᵢ = (x+αᵢ) pᵢ₋₁ + βᵢ₋₁ pᵢ₋₂
    αᵢ = Mᵢ/Lᵢ,   βᵢ₋₁ = kᵢ₋₂/kᵢ,   h₀=1/L₁.

Funcționala F(xʲ)=Sⱼ servește demonstrației. Anulările lui Dᵢ S dau ortogonalitatea, cu hᵢ=F(pᵢ²)=1/(kᵢ kᵢ₊₁). La intrare extrag J=(h₀,α₁,β₁,…,αₘ) prin împărțiri ale lui A la B și ale resturilor în ordinea gradelor descrescătoare. Nu citesc momentele consumate. La ieșire L₁=1/h₀, Lᵢ₊₁=1/(βᵢLᵢ), Mᵢ=αᵢLᵢ. Recurența inițială reface ambele rânduri în scara cerută și calculez din nou inversa scalară de ieșire.

Aleg σ=0 sau 1. Pentru s=0 pun P₀=1, apoi Pₛ=(x+σ)xˢ⁻¹. Scriu Yₛ=F(Pₛ), σ₀=σ și σₛ=0 pentru s>0. Matricea tridiagonală a înmulțirii cu x are diagonala α, supradiagonala 1 și subdiagonala β. După adăugarea lui σₛ I o factorizăm în bidiagonalele L(e)U(q), cu L inferior triunghiular de diagonală 1 și U de diagonală q și supradiagonală 1. La s=0 obțin qᵢ⁰=αᵢ+σ+eᵢ₋₁⁰, eᵢ⁰=βᵢ/qᵢ⁰, cu e₀=0. Schimbarea funcționalei de la F(Pₛ ·) la F(Pₛ₊₁ ·) dă UL+σₛ I. Într-adevăr, pentru matricea curentă H avem HL=L(UL+σₛ I), prima linie a lui L este unitară și prima coloană a lui U este q₁ ori primul vector. Luând momentele pe prima coordonată rezultă

    Yₛ₊₁ = q₁ˢ Yₛ
    qᵢˢ⁺¹ = qᵢˢ + eᵢˢ + eᵢ₋₁ˢ⁺¹ + σₛ
    eᵢˢ⁺¹ = qᵢ₊₁ˢ eᵢˢ / qᵢˢ⁺¹.

La n=2m−1 păstrez numai frontiera de n termeni în ordinea Q₁,E₁,Q₂,E₂,…,Qₘ, unde Qᵢ=qᵢ^(n−2i+1) și Eᵢ=eᵢ^(n−2i). Aceste litere desemnează aici celule interne. Adaug Yₙ, ultimul moment brut Sₙ dedus din Y și un cod de selecție. Sunt exact 2m+2 cuvinte. Cu sufixul de 70−2m cuvinte și bitul c, frontiera are 865 biți. Pachetul extern este consumat, apoi refăcut. Aceasta este dimensiunea logică la tăieturi.

### O deplasare și inversa

Când sosește t, pun Y′=t+σSₙ, Q′₁=Y′/Yₙ, E₀=0. Calculez alternativ, cât timp indicii există,

    E′ᵢ = Qᵢ + Q′ᵢ + Eᵢ₋₁ + σ [2i=n+1]
    Q′ᵢ₊₁ = Qᵢ E′ᵢ / Eᵢ.

Acestea sunt aceleași identități rezolvate în direcția nouă. Inversa citește t din ultimul moment brut, găsește Yₙ=Y′/Q′₁ și Sₙ=Yₙ la σ=0 sau Sₙ=Y′+t la σ=1. Parcurg i crescător. Prima ecuație dă Qᵢ cu Eᵢ₋₁ deja recuperat, apoi Eᵢ=Qᵢ E′ᵢ/Q′ᵢ₊₁. Cele două deplasări pentru o pereche produc eₘ⁰ și qₘ₊₁⁰. Cu qₘ⁰ deja la capăt am βₘ=qₘ⁰eₘ⁰ și αₘ₊₁=qₘ₊₁⁰+σ+eₘ⁰. Această proiecție monică este suficientă pentru avans. Implementarea nu expune f în scara inițială la fiecare pas.

### Anulări și schimbări de coordonate

Un qᵢˢ nul invalidează acea factorizare de la gradul i+⌈s/2⌉ încolo. Fie d₀ prima invalidare pentru σ=0 și d_J primul grad la care ambele variante sunt invalide. Înlocuiesc valorile încă absente cu 0 și păstrez d₀+36d_J ≤1295. Testul inițial calculează primele anulări din J. Un zero folosit drept santinelă după o împărțire imposibilă afectează numai celule de grad cel puțin egal. Aleg în ordine σ=0, σ=1, apoi J însuși cu un cuvânt zero. La schimbare refac J din frontiera validă de intrare și avansez o dată în J. Returul folosește doar codul ieșirii pentru a desface schimbarea exact la gradul ei, inclusiv dacă se sare direct din prima variantă în J.

În J scriu xᵐ=pₘ+Σ cᵢpᵢ prin m înmulțiri tridiagonale. Termenii necunoscuți se obțin simultan din perechea proaspătă

    hₘ = t₀ + Σ_{i<m} hᵢ cᵢ²
    αₘ₊₁ hₘ = t₁ + Σ_{i<m} αᵢ₊₁ hᵢ cᵢ²,    βₘ=hₘ/hₘ₋₁.

Ortogonalitatea dă prima sumă, iar F(xpᵢ²)=αᵢ₊₁hᵢ și caracteristica doi dau a doua. Aceleași sume restituie perechea brută la retur. Toate h sunt nenule pe ramura regulată. Nu cer un ultim coeficient nenul în z, rădăcini simple sau o derivată inversabilă.

## VERIFIED · 103.078 de probe pe fiecare interfață

Am folosit controlul c furnizat pentru drumul regulat până la capătul indicat. Zero diferențe pentru toată imaginea de intrare și ieșire, inclusiv pachete, control, sufix și datele reale (1,S) la c=0. Inversa a primit exclusiv ieșirea. Am comparat și fiecare pereche (β,α) cu referința, respectiv fiecare frontieră de la dus cu cea produsă la retur.

| Interval | Active | Inactive | Aₘ=0 | A cu rădăcină multiplă | 0→1 | 0→J | 1→J |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9→13 | 102.104 | 974 | 22 | 29 | 2.162 | 57 | 62 |
| 17→21 | 101.880 | 1.198 | 28 | 27 | 3.112 | 281 | 255 |
| 25→29 | 88.732 | 14.346 | 15 | 28 | 3.279 | 637 | 650 |
| 9→35 | 2.794 | 100.284 | 0 | 1 | 596 | 94 | 93 |

Ultimul test trece continuu prin toate ferestrele, fără conversii impuse la gradele intermediare. Are 72.644 de pași și 75.438 de egalități între stările codificate, pe cele 2.794 de probe ponderate cu nivel 35. Loturile se suprapun. Am observat 783 de schimbări de coordonate. Un martor cu indexare de la zero este proba 100.545. La gradul 11 trece direct din σ=0 în J cu codul 407. Proba 101.630 trece din σ=1 în J la gradul 12 cu codul 435. Pentru rădăcini multiple am verificat dacă părțile pară și impară ale rândului inversat au factor comun.

## PROJECTED · Prețuri în modelul aritmetic

Cifrele sunt pentru ramura regulată cu σ=0 până la capăt și control furnizat. M este un produs variabil la 42 T, I o inversare scalară. Cele două capete includ consumarea și refacerea pachetului. Nu adaug testul de 69+39 T. Pentru k≥2, conversia pe rânduri spre J cere 2k−2 + Σᵢ₌₃…ₖ(i+2) M și k−1 I. Din J plătesc 2k−1 + Σᵢ₌₂…ₖ(i+1) M și k+1 I. Estimarea presupune interpolarea produsului cu factorul de grad unu pe coada de i−1 coeficienți la coborâre și pe i coeficienți la urcare. Codul calculează direct coeficienții. Recipisa conține separat și costul programului direct.

J→frontieră și frontiera→J folosesc fiecare 2(k−1)²+3k−2 M. Cele (k−1)² celule cu raport produc câte un e în interior. Inițializarea cere k−1 produse, iar scalarea lui Y încă 2k−1. Numărul de I este k(k−1) la dus și k² la desfășurare. Un pas k→k+1 în coordonate mobile cere 4k M și 2k+1 I pe sens. Mai taxez 1 M la dus pentru a expune β la test.

| Interval | Intrare și ieșire dus, M | Intrare și ieșire retur, M | Mișcare dus + retur, M | Total M + I | T la I gratuit | Reper strict T |
|---|---:|---:|---:|---:|---:|---:|
| 9→13 | 225 + 452 | 459 + 222 | 340 | 1.698 + 698 | 71.316 | 14.184 |
| 17→21 | 773 + 1.152 | 1.167 + 762 | 596 | 4.450 + 1.802 | 186.900 | 19.368 |
| 25→29 | 1.641 + 2.172 | 2.195 + 1.622 | 852 | 8.482 + 3.418 | 356.244 | 24.552 |
| 9→35 | 225 + 3.147 | 3.176 + 222 | 4.498 | 11.268 + 4.944 | 473.256 | 138.528 |

La 9→13, ignorând complet intrările, ieșirile, verificarea lui β și toate inversele, mișcarea singură dă 14.112 T. Marja ar fi 72 T. La 17 și 25 aceleași ipoteze dau 24.864 și 35.616 T. Traseul 9→35 se compară o singură dată cu 125.424+13.104 T dacă se păstrau frontierele curate separate. Nu adun ferestrele suprapuse și nu scad separat minimul de rang.

**Limita restrânsă.** Cer ca fiecare raport uv/w să fie un modul separat pe trei argumente independente nenule. Permit gratuit funcții unare aplicate separat lui u, v sau w înaintea combinării, apoi operații afine binare. Cu un singur M, biliniaritatea lasă numai termeni dependenți de cel mult două argumente. Suma pe un cub cu câte două valori distincte pentru fiecare argument trebuie să dispară. Pentru raport ea este (u₁+u₂)(v₁+v₂)(1/w₁+1/w₂)≠0. Prin urmare fiecare celulă cere minimum două M, chiar cu 1/w gratuit. La a→b se folosesc pe ambele sensuri 2[(a−1)²+(b−1)²]+Σₖ₌ₐ…ᵦ₋₁(4k−2) asemenea celule. Minimele sunt 48.384, 134.400, 263.424 și 388.416 T în ordinea tabelului. Argumentul nu exclude partajarea între celule, alte codificări sau circuite binare generale.

La o invalidare la k+1 rulez deplasarea încercată, desfac frontiera de la k și folosesc pasul J de k²+3k+1 M și 2 I. Dacă plec din σ=0, încerc suplimentar frontiera σ=1 la k+1. Returul J folosește același număr de M fără I, apoi reface frontiera dacă traversăm pragul. Returul 1→0 desface suplimentar și reface frontiera la k. [Recipisa](receipt.json) include tariful fiecărei ramuri și totalurile aritmetice pentru toate datele active. Selecția coerentă, costul curățării și vârful temporarelor rămân necunoscute. Un circuit care execută ramurile controlat nu poate folosi simpla medie clasică drept tarif.

## Reproducere și limite

Din directorul alocat, cu prefixul din brief, se rulează `python -I -B ..\guard.py check.py`. [Program](check.py) · [Rezultate](receipt.json) · [Predare](handoff.json).

Nu am construit porțile sau demonstrat încadrarea temporarelor în cele 24 de fire rămase. HMR, faza, lățimea globală, generarea controlului, salturile și ieșirea către Chien rămân deschise. `build=false`, `net_saving=null`.
