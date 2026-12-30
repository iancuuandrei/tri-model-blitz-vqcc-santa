<!-- SPDX-License-Identifier: Apache-2.0 -->
# Un singur rest pentru ambele amplitudini

După Fᵣ avem Q=X²+sX+p și C monic de grad m=r−2. Cele două contracții produc valorile asociate cu uC(a) și vC(b). Punctele a,b satisfac Q(a)=Q(b)=0. Putem împărți C la Q și folosi același rest liniar înainte și după conversia factorului în poziții.

## 1. Ordinea exactă a operațiilor

**VERIFIED, identități.** Pentru m≥3 scriem C=Q B+R₁X+R₀. Termenul monic al lui B nu se stochează. Modificăm în loc cele m cuvinte ale lui C ca să obținem R₀,R₁,B₀,…,Bₘ₋₃. Apelăm mai întâi contracțiile pe C inițial. La dus efectuăm împărțirea suplimentară cât timp s,p sunt încă vii, înainte de conversia în a,b. În acest mod nicio evaluare nu depinde de disponibilitatea gratuită a pozițiilor.

La capătul superior adunăm s în cₘ₋₁ și actualizăm cₘ₋₂ cu s cₘ₋₁+p. Aplicăm transformările în perechi din [împărțirea în loc](DIVISION.md) la indicii m−4, m−6,…,1, apoi adunăm p c₂ în c₀. Acesta este termenul corect la indice zero deoarece R₀ este restul constant. Inversa parcurge pașii în ordine inversă. Fiecare sens al acestei transformări costă 1+3(m−3)/2+1=(3m−5)/2 produse de corp.

După conversia în a,b avem pe primul cuvânt trei modificări consecutive

    R₀  →  R₀+aR₁  →  R₀+bR₁  →  R₀.

Prima modificare folosește un produs cu a, a doua cu a+b, ultima cu b. Între ele, cele două transferuri de câte 117 T folosesc exact C(a), respectiv C(b). Când un slot e nul și evaluarea e zero, valoarea transferată e zero. Această situație este permisă de înmulțirea în loc cu invers totalizat.

Pentru refacerea lui C, a+b este liniar. Calculăm p=ab într-un singur temporar de 12 biți și îl eliberăm prin HMR cu semne restituite din a,b. Acest temporar și cei 36 de biți folosiți la transferuri nu coexistă. La retur ordinea este inversată. Începem cu a,b pentru a pregăti împărțirea, iar după recuperarea lui s,p folosim factorul acum disponibil ca să refacem C înaintea inverselor contracțiilor. La m=1 evaluările sunt XOR între termenul constant și poziție. Nu aplicăm o împărțire cu grad negativ.

## 2. Formula de preț

Pentru m≥3 sunt necesare pe sens 3m−5 produse pentru împărțirea lui C și inversa ei, trei produse pentru evaluările succesive și unul pentru p. Prețul celor două evaluări cu transferuri este deci

    42(3m−1)+234 T.

Pentru m=1 este 234 T. Însumând ambele sensuri și toate cele 17 niveluri se obțin 79.188 T. Înlocuim etapa de 85.332 T a variantei transpuse. Economia suplimentară este de 6.144 T. Cele două metode de evaluare nu sunt taxate împreună. Refolosim în continuare actualizările de momente scurte de 39.864 T pe întregul lanț.

[Codul](shared4.py) rulează această variantă pe aceleași plane de biți ca [varianta transpusă](paired4.py). [Registrul complet](../receipts/chain_remainder.json) confirmă amprentele tuturor frontierelor, fiecare semn de măsurare implementat și revenirea la starea inițială. Operația H și selecția XOR a lui s,p pentru r≥5 au încă implementări de valoare pe CPU.
