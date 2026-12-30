<!-- SPDX-License-Identifier: Apache-2.0 -->
# Marcaje plătite la restaurarea benzii și două produse absorbite

## Inversarea perechilor

[Programul de bază](../../free_width_arch_09/chair/REVERSAL.md) pregătește perechile în ordine inversă. Fie fᵢ indicatorul că perechea i începe un bloc cu două grade, iar aᵢ,bᵢ cele două cuvinte de intrare. Atunci

    tᵢ = (1+fᵢ₋₁)[aᵢ=0],   fᵢ = tᵢ[bᵢ≠0],   f₋₁=f₃₄=0.

În [recycle.py](recycle.py) măsurăm tᵢ la prima citire în loc să refacem fiecare lanț de controale. După schimburi măsurăm fᵢ în ordinea nouă. Plata lui tᵢ folosește restaurarea ordinii inițiale, iar fᵢ reapare la începutul ultimei permutări. Nicio decizie a programului nu depinde de valoarea măsurată.

La pasul de sinteză i≥1, Z marchează un rând cu primul cuvânt zero după suprimarea unității de la un ceas gol. Atunci j, semnalul de început al blocului dublu, este (1+Z)[a=0]. La închidere primul cuvânt a primit deja un coeficient nenul. La un ceas gol Z=1. În ambele cazuri j=0. Pentru un început dublu, (a,b,c,w,z)=(0,u,v,w,0) trebuie să devină (v,w+1,0,0,u). Ajung trei schimburi condiționate de j, urmate de adunarea lui j la bitul constant al celui de-al doilea cuvânt.

În starea de ieșire, când Z=1, Q₁+D₂ este nul la un ceas gol și nenul la închiderea unui salt. Testul controlat de Z înlocuiește testul pe 24 de fire. La retur, după restaurarea perechii, Z[a=0] indică un ceas gol. Măsurăm Z și j, apoi la reconstituirea benzii în ordine inversă plătim semnele lor folosind j=fᵢ și Z=fᵢ₋₁+tᵢ+fᵢ. Pentru ultimul pas, f₃₄ este zero. Primul pas păstrează convenția de pornire separată.

**VERIFIED.** Pentru sinteză și retur costul scade de la 100.899 la 94.270 T pe aceleași porturi. Testul compară inclusiv amprenta benzii inversate și toate semnele rămase până la ultima permutare.

## Interpolarea cu două evaluări mai puțin

La revenire, pentru m≥2 avem q=m−1 poziții de actualizat. Se cere partea de la gradul 2 în sus din

    F(X)=(z+aX+bX²)(x₂+x₃X+…+xₘXᵐ⁻²).

În locul a q+2 evaluări, [short_tail.py](short_tail.py) folosește q puncte nenule r=1,…,q. La fiecare punct valoarea dorită este (F(r)+F₀+rF₁)/r². Cele două contribuții suplimentare sunt deja în calculele de capăt.

- F₀=z x₂ se obține din diferența cuvântului w înainte și după adunarea lui jαx₂. La ultimul pas z=0.
- F₁=a x₂+z x₃ este diferența primului cuvânt al rândului inferior după două adunări deja plătite. Termenul cu x₃ se omite când nu există.

Distribuim liniar cuvântul dinainte și după schimbare către aceleași destinații. În caracteristica doi rezultă exact suma celor două momente de citire. A treia cifră b poate conține corecția de reprezentare, fără a afecta F₀ sau F₁. Pentru punctul r folosim r/X înmulțit cu polinomul său Lagrange din grila care conține și zero. Astfel coeficienții de interpolare după împărțirea prin r² se obțin din linia veche, de la poziția 1, împărțită prin r. Programul verifică toate monomiile până la gradul q+1 pentru fiecare q.

**VERIFIED.** La cele 33 de apeluri de la m=2 până la 34, costul scade cu 33×2×42=2.772 T la retur. Noul total al sintezei este 37.740+53.758=91.498 T, la 889 Q. [Testul de porți](../receipts/short_tail.json) include 102.469 de intrări din seturile de cercetare și 1.296 sintetice. Scăderea de 9.401 T față de sinteza anterioară privește aceeași bandă deja pregătită.
