<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra nine · Prefixul H de la 0 la 9

**VERIFIED · 12.099 T dus + 12.015 T întors = 24.114 T la 889 Q.** Prefixul închis depășește pragul de 20.346 T cu **3.768 T**. Față de prefixul mixt 0→9 din runda 06, cu aceleași amprente de intrare, control și ieșire, scade de la 31.482 T cu **7.368 T**. Rezultatul este local. Cei 24.006 T interni exclud o singură închidere și redeschidere de pachet.

| Grad de intrare m | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Pachet la 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dus | 807 | 1.791 | 2.109 | 1.815 | 1.623 | 1.215 | 1.047 | 912 | 741 | 39 |
| Întors | 777 | 1.791 | 2.067 | 1.773 | 1.563 | 1.245 | 1.077 | 912 | 741 | 69 |

## Ordinea corecțiilor

Pornim cu (1,S) și bitul comun furnizat c. Pe ramura activă, t = d₀H₀, L = 1/(d₀t), M = H₁/t² și a = (L+Mz)d + z²q. În e = dH + z²qe² grupăm H₀, H₁ și e₀² în termenul rândului nou. Cu indici în afara suportului egali cu zero obținem

    eₖ = t²aₖ + Σᵢ₌₀…ₖ₋₂ dᵢHₖ₋ᵢ + Σⱼ≥₁ qₖ₋₂₋₂ⱼ eⱼ².
    (H₂ₖ,H₂ₖ₊₁) += (L,M)eₖ²,   1 ≤ k ≤ 8−m.

La m=1, q₀=1. La m=2,3 păstrăm e₁ pentru corecțiile din e₄ și e₅. La m=3 formăm a₄ înaintea lor, apoi actualizăm q₀,q₁ prin trei produse. La m=4 formăm întâi a₄,a₅ și păstrăm q₀ pentru e₄. La retur plătim semnele amânate ale lui e₁ din d₀H₁ și d₁H₀ pe măsură ce refacem operanzii mascați.

La **m=2**, ordinea indicilor este **5,4 → formarea lui a₂,a₃ → 2,6,3,1**. Corecția 2 schimbă H₄,H₅. În e₆, coeficientul lui e₂² devine q₀+Ld₂+Md₁ = a₂. Putem folosi un singur registru liber pentru e₆, împrumutând temporar H₆ prin identitatea

    (d₀+a₂)H₆ + a₂(√H₆+e₂)² = d₀H₆ + a₂e₂².

Plătim semnele în ambele baze și restaurăm H₆ înainte de corecția 3. La m=4, dus, procedăm analog cu H₄, q₀ și e₁. Cele opt cuplaje din formula inițială au fiecare peste 102.000 de contribuții nenule în lot.

## Ce împiedică atingerea pragului

În modelul care facturează separat fiecare termen, pivoții de bază cu închiderea costă 9.852 T. Cele 36 de perechi pe sens adaugă 6.048 T, iar termenii direcți ai lui e, în număr de 0,13,15,14,10,6,3,1,0 pe rând, adaugă 5.208 T. Chiar și această sumă parțială ajunge la **21.108 T**, cu 762 T peste prag. În implementare se mai plătesc 1.176 T pentru cuplaje și 1.830 T peste tarifele de bază. Calculul din pricing delimitează numai această facturare. Un algoritm cu produse comune poate ieși din model.

## Verificare și domeniu

[Programul](check.py) a parcurs toate cele 103.078 de cazuri. Pe 102.209 active, inclusiv 28 cu D₇[7]=0, ieșirea este (D₉,D₈) cu ultimele 52 de momente intacte. Cele 869 inactive păstrează datele ocupate. La toate cele nouă tăieturi în ambele sensuri s-au comparat datele, pachetul, controlul, faza și auxiliarele. Cele 1.467 + 1.341 măsurări au produs **289.443.024 verificări semn–intrare**, fără erori. Lățimea este 71×12+1+36 = 889 Q. Inversa pornește din ieșirea fizică închisă, după proba de fază. Reproducerea folosește prefixul cerut și comanda din check.py.

**PROJECTED · build=false, net_saving=null.** La gradul 7 sunt deja prezente patru cuvinte H. Diferența față de prefixul 0→7 nu măsoară o trecere de la momente brute la această tăietură. Controlul, salturile, continuarea după 9 și ieșirea globală rămân deschise. [Recipisă](receipt.json) · [Rezumat](handoff.json)
