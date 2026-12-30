<!-- SPDX-License-Identifier: Apache-2.0 -->
# Șapte momente exclud o singură etapă pătratică, în orice ordine

**VERIFIED, domeniu.** Consider toate regulile care aleg două poziții reale distincte când suportul are 35 de puncte. Regula poate depinde de toată intrarea. Nu solicit minimul numeric, ordinea pe grupe sau un algoritm particular pentru alegere. Reziduul trebuie să aibă momentele reale ale celorlalte 33 de puncte. Chiar cu prelucrarea arbitrară a primelor 69 de momente, cele șapte cuvinte R₀, R₁, R₃, R₇, R₈, R₁₀ și R₄₅ nu pot fi toate de grad binar cel mult doi în ultimul cuvânt S₆₉.

## Dovadă

Folosesc familia lui [Astra](../astra_joint/REPORT.md) cu suportul x³⁵=t, g=x⁻³⁴=x/t. Parametrul t descrie subgrupul de ordin 117. Avem S₃₄=1, S₆₉=t și celelalte momente zero. În fiecare clasă aleg arbitrar a,b distincte. Fie Tₘ=Sₘ+Rₘ=(a^(m+1)+b^(m+1))/t și h(t)=T₀=(a+b)/t. Avem h(t)≠0, indiferent de alegere.

Dacă m+1=2ˡ−35q, atunci

    Tₘ(t) = t^(2ˡ−q−1) h(t)^(2ˡ).

Toate funcțiile de pe cele 117 elemente cu valori în corp au o dezvoltare unică în caracterele tᵉ cu 0≤e<117, prin Vandermonde. Orice formă binară liniară în t este o combinație de t^(2ⁱ), 0≤i<12. De aceea, dacă rezultatul este binar pătratic, el are suport doar în

    A = {0, 2ⁱ, 2ⁱ+2ʲ mod 117 pentru 0≤i,j<12}.

Mulțimea are 67 de elemente. Pe fiecare dintre cele șapte rânduri din tabel, hₑ≠0 implică 2ˡ(e+1)−q−1 mod 117 ∈ A, dacă Tₘ este pătratic. Nu există anulări între exponenți diferiți ai lui h deoarece 2 este inversabil modulo 117. Adăugarea lui Sₘ constant nu schimbă condiția.

| m | l | q | Exponenți ai lui h care mai pot fi nenuli |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 67 |
| 1 | 1 | 0 | 41 |
| 3 | 2 | 0 | 26 |
| 7 | 3 | 0 | 15 |
| 8 | 10 | 29 | 9 |
| 10 | 8 | 7 | 3 |
| 45 | 8 | 6 | 0 |

Ar rezulta h=0 identic, contradicție.

## Ce s-a verificat

[Programul](spectrum.py) a comparat formula cu suma calculată din amplitudini pe fiecare dintre cele 117 clase și fiecare dintre cele 595 de perechi posibile dintr-o clasă. Sunt 487.305 egalități pentru certificatul din tabel și 1.601.145 incluzând întreaga familie de 23 de momente accesibile prin această formulă. A verificat și rangurile matricelor de evaluare. Dintre submulțimile acestor 23 de momente, niciuna de dimensiune ≤6 nu dă intersecție vidă prin acest test. Există 512 submulțimi de dimensiune 7 care o dau. [Registrul](../receipts/spectrum.json) include măștile pentru reproducerea intersecției.

Rezultatul se aplică inclusiv unei selecții adaptate la împachetarea pe 16 grupe. Nu limitează toate funcțiile care produc numai etichete, nici toate reprezentările alternative ale reziduului. Un circuit cu mai multe straturi de produse dependente de ultimul cuvânt rămâne posibil. Nu rezultă un cost numeric universal al selecției.
