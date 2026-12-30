<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra seven · Prefixul H de la 0 la 7

**VERIFIED · 7.083 T dus, 7.143 T întors, 889 Q.** Ambele sensuri trec pragul de 7.203 T. Față de 9.927 T pe sens, reducerea locală este de **5.628 T dus–întors**. Intrarea conține 1, cele 70 de momente brute și bitul comun c furnizat pentru șapte trepte unitare.

| T pe rândul de intrare m | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Pachet la 7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dus | 639 | 1.371 | 1.455 | 1.131 | 963 | 828 | 657 | 39 | 7.083 |
| Întors | 609 | 1.371 | 1.455 | 1.161 | 993 | 828 | 657 | 69 | 7.143 |

Față de baza veche 4.281 + 1.485 T, diferențele sunt **1.317 și 1.377 T**. Sunt diferențe de prefix, fiindcă s-au schimbat inclusiv rândurile 1–4. În interiorul circuitului rămân 14.226 − 108 = 14.118 T fără închiderea și redeschiderea pachetului final.

## Refolosirea rândului nou

Pe ramura activă scriem t = d₀x, u = 1/d₀, L = u/t, M = y/t² și a = (L+Mz)d + z²q. În e = dH + z²qe², termenii cu H₀, H₁ și e₀² însumează t²aⱼ. Rezultă exact coeficienții necesari, cu zerouri în afara suportului.

    e₁ = t²a₁
    e₂ = d₀H₂ + t²a₂
    e₃ = d₀H₃ + d₁H₂ + t²a₃
    e₄ = d₀H₄ + d₁H₃ + d₂H₂ + q₀e₁²       (m = 1, 2)
    e₅ = d₀H₅ + d₁H₄                        (m = 1)

Aplicăm (L,M)eⱼ² în H[2j,2j+1] în ordine descrescătoare la dus și crescătoare la retur. Păstrăm L, M, t, a₁ și un singur cuvânt pentru eⱼ. Două cuvinte provin din pivotul consumat. Cu 71×12 + 1 + 36 = 889 Q, LT permite ștergerea prin HMR și refacerea lui u. La c=0, L=M=0, iar a₁ și t transportă cele două date ocupate, în ordine diferită după sens.

La m=2, e₄ se calculează cât timp q₀ este încă disponibil. Împrumutăm H₄ prin identitatea

    (d₀+q₀)H₄ + q₀(√H₄ + t²a₁)² = d₀H₄ + q₀e₁².

Plătim semnul înainte și după restaurarea lui H₄. La dus, după măsurarea lui M, folosim chiar firele eliberate pentru uL și plătim M = ua₁ + d₁(uL). La retur, pentru m=2, adunăm M(d₁+d₂) în ambele cuvinte superioare și (L+M)d₂ în primul. Obținem q₀ și q₁+Md₁. După e₄, același produs Md₁ reface ultimul cuvânt și intră în a₀ = a₁ + Md₁ + (L+M)(d₀+d₁). Acest ultim pas funcționează și la m=1.

## Verificare și limită

Pe toate cele **103.078** de intrări am comparat toate cuvintele, controlul și pachetul la fiecare dintre cele șapte tăieturi în ambele sensuri. Au fost active 102.224 ponderate, 14 istorice și 30 dirijate. Cele 810 inactive au rămas intacte. Cele 1.029 + 927 măsurări au dat **201.620.568 verificări semn–intrare**, fără erori de valoare, fază, semn sau curățare. Amprentele intrării, controlului și ieșirii coincid cu cele din runda 05. Datele de referință servesc numai comparației. Reproducerea folosește prefixul din BRIEF și comanda protejată din check.py.

**PROJECTED · 289,830101813 B.** Înlocuim prefixul o singură dată. Partea frontală ajunge la (102.798 − 5.628) + 65.016 + 12.768 = **174.954 T**, cu marjă strictă de 180,459 T până la 290 B. Proiecția presupune încă accesul la 1 T/bit de rang pentru 14 legături și 6.084 T pentru capete. Rămân de construit accesul fizic, controlul și salturile, apoi de verificat interfața S3 și lățimea globală. **build=false**, **net_saving=null**. Singurul rezultat certificat rămâne #76 la 306,231705418 B.
