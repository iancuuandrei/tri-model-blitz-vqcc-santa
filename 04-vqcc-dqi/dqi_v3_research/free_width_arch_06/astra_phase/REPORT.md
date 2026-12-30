<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra phase · Prefix DQI 0→7

**VERIFIED local.** 7.143 T înainte și 7.203 T înapoi, maximum 889 Q, cu bitul comun de control furnizat. Pentru aceleași porturi și aceeași închidere a pachetului, costul dus–întors scade de la 19.854 la 14.346 T. Cele **5.508 T** sunt diferența dintre două prefixe. Am schimbat și interiorul lui 0→5. Excesul față de convenția 4.281 + 1.485 este 1.377 T înainte și 1.437 T înapoi. Aceste diferențe includ modificările de la gradele anterioare.

## Unde rămâne informația

La gradul n, fie d,q rândurile încă vii, x,y primele două cuvinte H și t = d₀x. Pe ramura activă avem u = 1/d₀, L = u/t, M = y/t² și a = (L+zM)d + z²q. După interpolare păstrez **simultan** a₁,…,aₙ₊₁ și ambii multiplicatori. Pentru r ≥ 1,

    eᵣ = t² aᵣ + Σ_{i=0}^{min(n,r−2)} dᵢ Hᵣ₋ᵢ + Σ_{j≥1} qᵣ₋₂₋₂ⱼ eⱼ².

Indicii din afara rândului dau zero. Formula rezultă din e = dH + z² q e², deoarece x = L t², y = M t² și e₀ = t. În special e₁ = t²a₁, e₂ = d₀H₂ + t²a₂ și e₃ = d₀H₃ + d₁H₂ + t²a₃. Primele două cuvinte consumate și contribuția din qᵣ₋₂ sunt astfel deja codificate în aᵣ. Calculez eᵣ pe 12 fire și fac XOR cu (L,M)eᵣ² în perechea ocupată H₂ᵣ,H₂ᵣ₊₁. Ordinea r = 6−n,…,1 păstrează sursele până la ultima folosire. Inversa trece în ordine crescătoare.

La n=1, singura contribuție veche suplimentară este e₁² în e₄, fiindcă q₀=1. La n=2 calculez e₄ = d₀H₄ + d₁H₃ + d₂H₂ + q₀e₁² **înainte** să suprascriu q₀. În acest scop formez temporar a₁ din d₀M + d₁L și e₁ din t²a₁, apoi măsor a₁ și folosesc spațiul pentru e₄. După interpolare plătesc ștergerea lui e₁ din t²a₁ cu a₁ refăcut. La întoarcere, după refacerea lui q₀ și inversarea perechii, măsor e₁. Plătesc aceleași 12 semne mai târziu din d₀y și d₁x, pe măsură ce fiecare sursă mascată reapare. Nu este necesară prezicerea rezultatului măsurării.

## Spațiu, faze și control

Din cele 889 Q, 71×12 sunt date, 1 este controlul, 12 sunt pachetul și 24 sunt temporare. Măsurarea lui a₀=d₀L și a lui u=tL eliberează loc pentru a₁ și eᵣ. După proiecții, K=tL²=uL permite restaurarea în aceleași registre prin L=d₀K, u²=tK, M=ua₁+Kd₁ și a₀=d₀²K. Aceste identități plătesc și ștergerile. Pe c=0, x și y sunt păstrate temporar prin schimburi controlate, iar L=M=0. La ieșire restabilesc ordinea fizică a cuvintelor, inclusiv conținutul inițial al perechilor nefolosite. Singurul acces la momentele brute este intrarea inițială. Banda de referință furnizează controlul și valorile de test.

| T pe rând în ordinea gradului de plecare | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Pachet la 7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Înainte | 639 | 1.383 | 1.503 | 1.131 | 963 | 828 | 657 | 39 | 7.143 |
| Înapoi | 609 | 1.425 | 1.437 | 1.173 | 1.005 | 828 | 657 | 69 | 7.203 |

## Validare și buget

[check.py](check.py) verifică la fiecare dintre cele 14 treceri toate cuvintele fizice, controlul, pachetul unde există și registrele libere. [receipt.json](receipt.json) include amprentele intrării, controlului și ieșirii, identice cu cele arhivate. Pe toate cele 103.078 de cazuri, 102.268 active și 810 inactive, rezultatul a fost corect la fiecare trecere. Cele 1.077 de măsurări la dus și 1.035 la întors au dat 217.700.736 perechi semn–intrare verificate, inclusiv 1.236.936 cu plata amânată. Zero erori de valoare, fază sau restaurare.

**PROJECTED.** Înlocuiesc o singură dată prefixul în calculul anterior. Cele 108 T de deschidere și închidere sunt comune și se anulează în diferență. Obțin 102.798 − 5.508 + 65.016 + 12.768 = **175.074 T** pentru partea frontală, adică **289,943079192** B în acest scenariu și numai 60,459 T până la prag. Accesul pentru următoarele 14 legături rămâne estimat prin rang. Lipsesc și producerea controlului, salturile, validarea capetelor, integrarea cu S3 și lățimea globală. **Fără build și fără economie netă declarată.** Rămâne certificat doar #76 la 306,231705418 B.
