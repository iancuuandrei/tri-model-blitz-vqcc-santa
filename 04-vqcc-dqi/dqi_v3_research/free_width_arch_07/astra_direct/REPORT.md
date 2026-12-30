<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra direct · Două coloane ale matricei Hankel la 7→9

**Verdict · fără build.** Din A, B, T, c și pachetul c/A₀ obțin direct ambii pivoți și rândurile noi. Varianta scurtă consumă **146 M + 9 I la dus, 149 M + 8 I la întors**. La 42 T/M numai produsele ar costa **12.390 T** pentru pragul strict de 6.120 T. Am verificat algebra și o limită pentru formulele care formează explicit coeficienții de mai jos. Costul unui circuit arbitrar rămâne deschis.

## Identitatea pentru ambii pivoți

Pe traseul regulat scriu aᵢ(y)=yⁱDᵢ(1/y), kᵢ=Dᵢ[0], fᵢ=(Lᵢ,Mᵢ). Atunci aᵢ=(Lᵢy+Mᵢ)aᵢ₋₁+aᵢ₋₂. Funcționala F(yʲ)=Sⱼ servește doar demonstrației. Anulările din Dᵢ₋₁ S dau F(aᵢ₋₁ yʲ)=0 pentru j<i−1 și F(aᵢ₋₁ yⁱ⁻¹)=1/kᵢ. Prin urmare bazele sunt ortogonale, F(aᵢ₋₁²)=1/Lᵢ și F(y aᵢ₋₁²)=Mᵢ/Lᵢ². Ultima relație rezultă prin înmulțirea recurenței cu aᵢ₋₁.

Pentru P=A₀y⁷ scriu P=Σ Lᵢuᵢaᵢ₋₁ și yP=Σ Lᵢwᵢaᵢ₋₁. Prin recurență, Lᵢwᵢ=uᵢ₋₁+Mᵢuᵢ+uᵢ₊₁, cu uᵢ=0 în afara lui 1…8. Pătratul în caracteristica doi elimină produsele încrucișate. Perechile (F(P²),F(yP²)) și (F((yP)²),F(y(yP)²)) sunt exact A₀²T, în această ordine. Rezultă următoarea listă, cu h=1/A₀ și λ=u₇=A₁h.

    σ = (α,β) = A₀²(T₀,T₁) + Σᵢ₌₁…₇ fᵢ uᵢ²
    u₈ = α = 1/L₈                 f₈ = σ/α²
    w₇ = λ² + h(A₂ + B₀α)         w₈ = β + λα
    τ = A₀²(T₂,T₃) + Σᵢ₌₁…₈ fᵢ wᵢ²
    w₉ = α/L₉ = A₀/D₀            f₉ = (α/τ₀)² τ
    Q = f₈ A + z² B              D = f₉ Q + z² A

**Retur fără istoric.** Împart D la Q și Q la A în ordinea lui y. Obțin f₉, A, f₈, B. Reconstitui α=A₀/Q₀, β=M₈α² și τ=f₉(A₀/D₀)² din pachetul de ieșire. Refac aceleași sume din A, B, le adun la σ și τ și înmulțesc cu h². Niciun pas nu împarte prin A₇ sau B₆.

## Calculul din rândurile vii

Folosesc reducerea pe o singură coloană din metoda duală a rundei 06. Extinderea de aici include ambii pivoți în aceeași identitate. Pentru P+a₇, pornesc cu p=A[1…7], a=A, b=B în ordinea descrescătoare a puterilor lui y. Pentru i de la 7 la 2 execut

    Lᵢ = a₀/b₀                Mᵢ = (a₁ + Lᵢ b₁)/b₀
    uᵢ = p₀/a₀                t = p₀/b₀
    wᵢ = (p₁ + uᵢ a₁ + uᵢ₊₁ b₀)/a₀      pentru i < 7
    p ← p[1…] + t b[1…]
    (a,b) ← (b, (a + fᵢ b)/z²)

La i=2 omit restul cunoscut D₀=1. La i=1 folosesc f₁=a, u₁=p₀/a₀ și w₁=(a₁u₁+u₂)/a₀. Actualizarea lui p elimină coeficientul dominant prin adăugarea lui t b. Substituția lui uᵢ₋₁ în recurența pentru wᵢ dă formula locală. Nu formez V, R, seria anterioară sau o schimbare externă de reprezentare.

**Cele patru reziduuri.** Varianta `with_E` separă termenul w₇°=λ²+hA₂. Definind (γ,η)=A₀²(T₂,T₃)+Σᵢ₌₁…₆ fᵢwᵢ²+f₇(w₇°)², obțin A₀²X=(α,β,γ,η). Într-adevăr, continuarea unică a momentelor consumate cu AS nul la pozițiile 14…17 anulează toți termenii multipli de a₇ în cele două forme pătratice. În acest calcul u₈ dispare și rămâne w₇°. Diferența față de T este X. Cu b₂=hA₂ obțin E=AX la precizia de patru termeni.

    E₀ = hα                         E₁ = h w₈
    E₂ = h(γ + λβ + b₂α)            E₃ = h(η + λγ + b₂β + A₃E₀)
    τ = (γ,η) + f₇(B₀E₀)² + f₈w₈²

La c=0, inversele auxiliare sunt extinse cu 0 la argumentul 0. La dus maschez 1/α și 1/τ₀, la retur 1/Q₀ și 1/A₀. Cele două produse de rând devin nule. Patru măști complementare păstrează datele ocupate din capetele lui Q și D. Pachetul este zero.

## VERIFIED · Operații pe caz

| Variantă | Sens | M | Inverse | Pătrate | Adunări | Scalări fixe | Măști de 12 biți |
|---|---|---:|---:|---:|---:|---:|---:|
| Fără E explicit | Dus | 146 | 9 | 19 | 504 | 271 | 6 |
| Fără E explicit | Întors | 149 | 8 | 19 | 452 | 227 | 6 |
| Cu E explicit | Dus | 157 | 9 | 20 | 512 | 271 | 6 |
| Cu E explicit | Întors | 160 | 8 | 20 | 460 | 227 | 6 |

Cele șase împărțiri costă 18+20 M. După produsul Lᵢ b₁, coada de lungime n=i−1 cere n evaluări, inclusiv la infinit. Coloana cere 51 M. Trei produse de matrice 2×2 prin Strassen și f₇u₇² costă 23 M. La dus se adaugă 8 M pentru pivoți, 7 M pentru deplasarea coloanei și 9+10 M pentru rânduri. La întors se adaugă 21+9+7 M. Calculul separat al lui E adaugă 11 M pe sens. Numerele includ refacerea pachetului intern. Nu adaug deschiderea și închiderea de test.

În ambele variante, **103.078 probe, zero diferențe** pe toate cele 71 de cuvinte, c, pachete și ambele câturi în ambele sensuri. Din cele 102.209 active, 102.168 sunt ponderate, 14 istorice și 27 dirijate. Sunt 28 cu A₇=0 și 26 cu B₆=0. Cele 869 inactive păstrează (1,S). E a fost verificat separat în ambele sensuri. Amprenta ieșirii coincide cu cea din runda 06.

## Martor de rang și limite

Pentru Cᵢ=Bez(aᵢ,aᵢ₋₁) folosesc numărătorul simetric împărțit prin x+y. Recurența dă Cᵢ₊₁=Cᵢ+Lᵢ aᵢ aᵢᵀ cu completare prin zero. Am verificat ambele deplasări pe primele 3.840 de probe ponderate active. Am inclus în același test 109 cuvinte din triunghiurile lui C₇,C₈,C₉ și 60 din reducere (20 din D₁…D₅, 21 din resturile p, 12 din f₂…f₇ și 7 din u₁…u₇).

În fiecare sens, rangul binar al intrării cu constanta este 865. Acord gratuit toate valorile inverselor din ambele programe, inclusiv ambele pachete. Rangul ajunge la 985, apoi la 1.213 cu datele finale și la 3.241 cu familia de 169 de cuvinte. Creșterea de **2.028 biți** este maximă. Astfel, orice proiecție binară fixă de rang 12r a acestei familii adaugă exact 12r dimensiuni peste cele două porturi și inverse.

**PROJECTED.** Dacă singurele operații neliniare suplimentare sunt produse de corp la 42 T, fiecare adaugă cel mult 12 dimensiuni. Sunt necesare cel puțin 19+r produse pe sens, chiar pentru valori formate la momente diferite. Cu **108 cuvinte independente cumulate** pe ambele sensuri rezultă 146 M, adică **6.132 T**. Familia de 60 de cuvinte a reducerii, în ambele sensuri, impune 6.636 T. Formarea C₇ și C₈ în ambele sensuri impune 6.972 T. Chiar dacă acord orice 22 de alte cuvinte neliniare în total în locul inverselor precizate, ultimul caz cere cel puțin 42×(2×(20+64)−22)=6.132 T, prin rangul de 1.105 al celor două porturi fără inverse acordate.

Aceste limite presupun porturi independente la începutul fiecărui sens. Nu exclud alte funcții intermediare sau circuite la nivel de bit. Prețul inverselor, lățimea fizică, semnele HMR, faza, curățarea, controlul, salturile și integrarea globală rămân deschise. **build=false, net_saving=null**.

Reproducere în directorul alocat, cu prefixul din BRIEF și `python -I -B ..\guard.py check.py`. [Cod](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json)
