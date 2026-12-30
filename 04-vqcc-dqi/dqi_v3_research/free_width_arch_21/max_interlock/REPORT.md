<!-- SPDX-License-Identifier: Apache-2.0 -->
# #76 · Două actualizări S2 și primul cofactor S3

**Raportul r se poate obține înainte de ultimul produs S2. La 889 Q, varianta costă cu 72 T statice în plus.** Pe 15 puncte refolosesc imediat datele primului pas. Nu am eliminat o trecere întreagă sau un serviciu de pivot.

| Aceleași 71 de cuvinte | Dus | Retur | Împreună |
|---|---:|---:|---:|
| #76 | 5.257 | 5.822 | 11.079 |
| Raport anticipat | 5.329 | 5.822 | 11.151 |

Egalitate la **11.079 T**, ținta de 2.000 la **cel mult 9.079 T**. Pentru produsele de la dus, pragurile sunt 4.827 și 2.827 față de 4.899 obținute. Am inclus două închideri de 338, scalarii 141 și 170, raportul 289 și restaurarea 317. Traversările mediane și reapariția inverselor rămân identice, fără credit.

## Reprezentarea testată

În F de modul 0x1053, pe rădăcinile coeficienților, x=z², Fᵢ=z²+z+√κᵢ, κ₀=2048, κ₁=2054. J,L au 33 și 34 de cuvinte, p₁,p₀ câte două.

    n = F₁J + p₁L = h(x) + z w(x)
    d = F₀L + p₀n = V(x) + z A(x)
    H = h₁₇/A₁₇,   γ = V₁₇/A₁₇,   U = h + HA,   B = V + γA
    M = x² + x + 3092,   r = A/B mod M,   C = (A + rB)/M.

Păstrez din A și V restul modulo M, coordonata constantă modulo f=x²+x+2048, valorile 0…12 și vârful. Proiecția Q are nucleul G(z²)·⟨1,z⟩. În Q(p₀n) pot înlocui n cu (z+u)n*, unde u=4 și n*=(n+G(z²)n(u)/G(u²))/(z+u). Gradul lui n* este cel mult 33. Ajung 35 de produse. Consum mai întâi 20 de controale L. La cele 14 rădăcini raționale distincte ale lui G(z²) și la ∞, citesc direct n și rescriu imediat L.

Actualizez U,B la M în baza (a,a+m₀,a+m₁), cu a la punctul 0 și m₀,m₁ la M. La desfacere, corecția scalară comună omisă din [pair67](../../source76/pair67.py) rămâne exclusiv la 0. O plătesc odată cu celelalte 14 poziții. Bordura rămâne la 1.173 T.

Acum r ocupă firele lui A mod M. Pentru α rădăcină a lui f și θ=α+√2048, calculez p₀(θ)n(θ)=V(α)+θA(α). Recuperez liniar cele două coordonate lipsă, cu determinant 2048. Costă 99 T față de 42 eliminate din S2. C la f, în 13 puncte și la ∞ costă 687 față de 672 T. Revin la bazele GF(16) din [fwalk_unified](../../source76/polarized_gf16_kernels.py) înainte de următoarea împărțire.

## Obstrucția și limitele ei

Aplicația n ↦ (Qn,Qzn) are rang 34. La doar 34 de produse bilineare, o bază a intrării efective ar trebui să dea felii de rang unu. Orice asemenea n satisface Q(pn)=0 pentru un p liniar nenul. Cum M(z²) divide pn și este prim cu p, n aparține unui spațiu de dimensiune 31. Rezultă rang exact **35**. Omiterea ambelor coordonate din V cere 36. La C, imaginea are 16 dimensiuni, iar feliile de rang unu se anulează la f și acoperă cel mult 14. Rangul scalar este 17.

Pentru p₀=p₁=H=γ=0, A mod M în {0,1} și B mod M în {1,2} dau XOR-ul 2088 pentru cele patru rapoarte. Citirea afină e imposibilă. Chiar oferind r, 56 de dreptunghiuri lasă în C o diferență mixtă de rang 16 peste F.

Pentru cascade consider identități raționale regulate la aceleași capete și r=1, cu transformări publice liniare și produse între date și scalari funcție de capete și r. Diferențiala transferului are cel mult un termen de rang unu per produs, prin regula lanțului. La dus adaug la J,L multipli de M(z²) cu 27 și 28 de coeficienți liberi. La retur adaug la U+zW multipli de F₀F₁ cu 30 de coeficienți, iar la C,B multipli de f₀f₁ cu 12 și 13, unde fᵢ=x²+x+κᵢ. Pivoții calculați rămân constanți în aceste variații.

După anularea liniară a transformării nominale, primele 27/30 de coloane ating numai variațiile lui p₀. Le elimin prin substituție, apoi proiectez p₀. În ieșirea d elimin analog 31/28 rânduri independente pentru γ,r. Pentru matricele X,Y,Z rămase ale lui H și p₁, matricea [Y X 0 / Z 0 X / 0 Z Y] are rang 84/75. Un termen simplu contribuie cel mult doi. Rezultă **100+96** produse.

Acord gratuit la retur două produse de vârf și trei pentru rB mod M. La 42 T pe produs rămân minimum 8.022 din 9.486 T. Economia maximă în model este 1.464 T. Cu reducerea ambelor borduri ajunge la 1.974, cu o închidere gratuită la 1.802, iar cu ambele servicii r eliminate și rB refăcut la 99 T la 1.971. Concesiile sunt separate. Limita lasă deschise tensorii binari noi, alte porturi și identitățile speciale pe eșantion.

## Verificare

[Recipisă](receipt.json) · [Predare](handoff.json) · [Cod](check.py). 102.400 de cazuri ponderate la scara F10, 14 istorice și 512 dirijate. Zero diferențe la interfață, la următoarele trei câturi și la revenirea din ordinea fizică. Am simulat pe biți cele 4.899 CCX din blocul de produse și am comparat individual cei 4.940.448 de coeficienți HMR cu capetele reconstruite. Vârf local 852+13+24. Transformările publice și serviciile native păstrate sunt verificate pe cuvinte, inclusiv valorile pentru măștile amânate. Cazul B mod M nul este un control negativ. Fără evaluare globală.

După prefixul CPU din mandat, `python -I -B ..\guard.py check.py` a reprodus ambele JSON-uri octet cu octet. Apache-2.0. [Atribuiri #76](../../source76/NOTICE), [porturi S2](../../source76/stack/code/confluent_ext.py), [bordură S3](../../source76/stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py), [retur](../../source76/return_pass.py), [date și studiu S3](../../s3_chien_s2_council_01/RESULTS.md), [limita pe o singură grilă S2](../../direct76_night_01/s2_batch/REPORT.md).
