# Când se pot folosi selectoarele mici la primul pas

**VERIFIED, limită pentru o familie precisă.** O idee naturală este să alegem printr-un indice scurt una dintre mai multe transformări binare liniare gratuite ale celor 70 de momente. Cerem fiecărei transformări ca, pe orice intrare cu o singură poziție reală x și valoare g, să ofere primele 2b momente ale aceleiași poziții, cu o nouă valoare Lₓ(g) care poate fi zero. Pe o intrare generală vrem să alegem o transformare care lasă între una și b poziții nenule, apoi să aplicăm selectorul de b puncte. Ignorăm costul obținerii indicelui și al recuperării amplitudinilor brute, pentru a da acestei idei toate avantajele.

Rezultatul principal este că pentru b=2 sunt necesari **cel puțin 186 de biți de selecție**, iar pentru b=3 cel puțin **185**. O selecție unică prin cei 36–49 de biți suplimentari nu este suficientă. Numerele nu sunt limite pentru toate circuitele reversibile. Nu se aplică unei familii în care o hartă păstrează pozițiile doar pe suportul pentru care a fost aleasă, unei hărți care mută sau unește pozițiile, unei stări rescrise în loc ori unui algoritm adaptiv care consumă succesiv mai multe informații.

## 1. Forma obligatorie pe o poziție

Orice aplicație binară liniară F→F pentru F de ordin 4096 se scrie unic Σ cₚ g^(2ᵖ), 0≤p<12. Unicitatea rezultă din limita numărului de rădăcini pentru un polinom nenul de grad cel mult 2048. Cele 12 constante de corp dau 144 de parametri binari, exact dimensiunea cerută, deci reprezentarea există.

La intrarea Sᵢ=gxⁱ rezultă pentru ieșirea de indice j

    Uⱼ = Σₚ g^(2ᵖ) Pⱼ,ₚ(x^(2ᵖ)),         grad Pⱼ,ₚ ≤ 69.

Condiția Uⱼ=xʲU₀ și unicitatea de mai sus înseamnă că pentru y=x^(2ᵖ) și eₚ=2^(12−p) modulo 4095 avem

    Pⱼ,ₚ(y) = y^(j eₚ) P₀,ₚ(y)        pe F*.

Comparăm coeficienții modulo y⁴⁰⁹⁵+1. Pentru orice exponent inițial t, toate pozițiile t+j eₚ, luate modulo 4095, trebuie să rămână între 0 și 69 pentru j=0,…,2b−1. La fiecare pas plecăm din acest interval și saltul este de cel mult 2048, deci înfășurarea modulară nu poate salva vreun termen. Prin urmare grad P₀,ₚ≤69−(2b−1)eₚ.

## 2. Câte valori pot dispărea

O hartă care anulează toate pozițiile nu poate furniza un punct real și o eliminăm. Alegem un polinom inițial nenul. Aplicând limita de grad obținem cel mult d=70−2b poziții pe care Lₓ este identic nulă. Pentru orice altă poziție, putem ridica Lₓ(g) la puterea D, cea mai mare putere a lui doi care nu depășește 69/(2b−1). Această schimbare conservă nucleul. Exponenții lui g devin puteri ale lui doi de la 1 până la D după reducere modulo 4095. Polinomul nenul rezultat are cel mult D rădăcini, inclusiv g=0. Cel mult D−1 dintre cele 4.095 de valori admise sunt anulate.

Pentru b=2 avem d=66 și D=16. Pentru b=3 avem d=64 și D=8. Dacă transformarea este liniară chiar peste F, avem un singur exponent și zero valori nenule anulate în afara celor d poziții.

## 3. Numărarea exactă

Punem n=4095 și h=D−1. Există C(n,35)n³⁵ intrări cu 35 de poziții. Pentru o singură transformare, un plafon al numărului de intrări cu cel mult b poziții supraviețuitoare este

    Σᵢ C(d,i) C(n−d,35−i) nⁱ
         × Σ_{j=0..min(b,35−i)} C(35−i,j) (n−h)ʲ h^(35−i−j).

Atribuim deliberat fiecărei poziții numărul maxim permis de valori anulate. Acest lucru poate doar să mărească evenimentul «cel mult b supraviețuitori». Am inclus și rezultatele complet nule, chiar dacă nu pot rezolva problema. Pentru a acoperi toate intrările, numărul de transformări înmulțit cu acest plafon trebuie să fie cel puțin cât domeniul. [Certificatul cu întregi](filters.py) verifică limitele de exponenți, plafonul și rotunjirea.

| b | VERIFIED, biți minimi pentru hărți liniare peste F | VERIFIED, biți minimi pentru hărți binare liniare |
|---:|---:|---:|
| 1 | 211 | 168 |
| 2 | 202 | 186 |
| 3 | 193 | 185 |
| 4 | 185 | 177 |
| 8 | 156 | 152 |
| 16 | 105 | 104 |

Chiar și această cerință permisivă ignoră dacă punctul minim a supraviețuit. Ea arată de ce simpla disponibilitate a unor circuite mici pentru E₂ și E₃ nu închide selecția de la r=35. [Numerele complete](../receipts/filters.json) sunt reproductibile local.
