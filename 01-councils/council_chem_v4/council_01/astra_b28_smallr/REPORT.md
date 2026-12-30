<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul de chimie 1 · Pista B

**NO-GO pentru 28/63/24 cu schema 4+7 testată.** Am obținut **5.791 CCX/trecere și 319.693.192,63** pe tabela care lasă mai mult loc la e₂. Chiar limita inferioară pentru această împărțire este **4.875 CCX și 286.162.653,39**. Niciuna dintre cele cinci configurații cu blocări nu a trecut chimia.

**CERTIFIED** rămâne exclusiv referința #86 din brief, 274.279.553,92 la 3.996 CCX/trecere pe 11/127/37. Aici nu s-au construit KMB și nu s-au rulat săruri.

## 28/63/24 · VERIFIED

Evaluatorul oficial a dat pe `submission_b63.npz` e₁/e₂ = **19,890813 / 19,020459 mHa**. Marjele efective sunt 0,109187 / 0,979541 mHa. `submission.npz` și `submission_28_63_24_j5_rank426.npz` au același SHA-256 și dau 18,117687 / 19,797210 mHa. Am compilat prima tabelă după plantarea celor cinci semne pe bănci de 16. Abaterea maximă după alinierea semnelor a fost 7,78×10⁻¹⁶, iar evaluatorul a reconfirmat trecerea. λ_eff = 46,92998997874666, Q = 390, Tₙₗ = 410 + 3525 + 1950 = 5885.

- Costurile B0…B14 sunt **405, 385, 386, 384, 384, 384, 384, 385, 386, 384, 384, 384, 386, 385, 385**.
- Cele 2.608 produse high, 165 produse low și 3.018 scrieri însumează 5.791 CCX. Am folosit căutarea de plane #84, cele trei grupuri de cinci și amânarea monomialului de grad 4. Cele 15 tranziții au m=30. Programul simbolic verifică XOR-ul în ambele sensuri pe cele 1.840 de adrese, refacerea auxiliarilor și anularea coeficienților de fază la 2.773 HMR. Lățimea maximă este 128. Numărătoarea este exactă pentru construcția găsită.
- **De ce continuă reîncărcările.** După 11 biți de selecție și 35 pentru cuvinte rămân 82 de qubiți. Constanta, cei 7 biți high și 5 semne dau 13 direcții high gratuite după B0. Cu 3 produse low active încap 92 de direcții high, iar cu 5 încap 90. Am numărat 1.453 de evacuări intermediare. Pragul de 184 nu se transferă la acest program cu 115 bănci.
- **Demonstrația limitei.** Fiecare dintre cele 45 de matrici mixte are rang 114. O scriere cu fanout acoperă cel mult două direcții, deci sunt necesare ≥171 scrieri pe tranziție și ≥11 produse low. După eliminarea controalelor gratuite, fiecare grup cere 107 direcții high la B0, apoi 102. Fiecare dintre cele două frontiere poate transmite cel mult 82. Rezultă ≥157, respectiv ≥142 produse high, deci ≥339 + 14×324 = **4.875 CCX**. Argumentul privește aceste cuvinte și cele trei grupuri succesive cu producție separată high/low. Nu acoperă circuite generale.

## Blocări L=12 · VERIFIED

| Blocări | m | CCX per follower | e₁/e₂ direct, mHa | e₁/e₂ după refit, mHa |
|---:|---:|---:|---:|---:|
| 1 | 24 | 302 | 46,179 / 20,241 | 39,937 / 20,252 |
| 1 | 23 | 290 | 50,561 / 20,566 | — |
| 1 | 22 | 273 | 54,300 / 20,841 | 40,908 / 20,836 |
| 2 | 24 | 302, 302 | 180,930 / 35,708 | — |
| 2 | 22 | 273, 273 | 185,327 / 36,691 | — |

Am mutat la final perechi sau triple de rotații terminale disjuncte. Două baleieri #85 de schimburi locale în fiecare grup de 63 și între cele 76 de rânduri one-body au mutat 995, respectiv 1.128 de rânduri între bănci. Cu W transportat, vectorii au rămas identici până la semn la <9×10⁻¹⁶. Au urmat trei încercări de proiecție pe cod. Pentru două cazuri am ajustat W în 24 de pași, offseturile și cuvintele one-body cu XOR comun pe perechea blocată. Gapurile finale au fost 3,923130 și 3,921312 Ha, peste prag, fără a atinge ținta internă de 3,914912. Liniuța marchează un refit nemăsurat. **Zero blocări admise în test** este un rezultat local, fără enumerare exhaustivă a celor 63! permutări.

**PROJECTED.** Pentru m=22 am măsurat 130 + 11 + 132 = 273 CCX și o limită de 248 pe tranziție. Cu același profil de rang pentru toate cele 14 blocări și B0 cu limita 339, minimul ar fi 3.811 CCX (247,24M). Dacă s-ar planta încă 8 controale high independente pe ambele capete, relaxarea permite 234 pe tranziție, deci 3.615 CCX (240,07M). Aceste controale suplimentare nu există în tabela de bază. Nici atingerea limitei, nici chimia lanțului nu sunt demonstrate.

## Capacitatea continuă a părții cu doi electroni

**VERIFIED**. Unitatea tuturor erorilor din tabel este mHa. Limita inferioară este globală în aritmetică exactă, evaluată numeric în FP64. Limita superioară este eroarea unei factorizări construite, fără condiții pe λ, e₁ sau pe grila de unghiuri.

| R/B/C | A | s | H₈/H₁₆ | Q | Tₙₗ | Limită inf. | Start | 4 baleieri PSD | După pasul pe U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3/127/127 | 457 | 9 | 58/29 | 403 | 6210 | 5,171 | 3613,94 | 1362,59 | 1191,88 |
| 4/127/108 | 584 | 10 | 73/37 | 403 | 6658 | 2,828 | 4312,10 | 1334,47 | 1124,80 |
| 5/127/86 | 711 | 10 | 89/45 | 404 | 6641 | 2,893 | 3791,44 | 1343,89 | 1110,69 |
| 6/127/72 | 838 | 10 | 105/53 | 404 | 6658 | 2,828 | 4304,78 | 1330,05 | 1087,12 |
| 7/127/61 | 965 | 10 | 121/61 | 404 | 6615 | 2,997 | 4750,18 | 1448,38 | 1161,64 |
| 8/127/54 | 1092 | **11** | 137/69 | 404 | 6658 | 2,828 | 4355,21 | 1378,46 | 1084,99 |
| 9/127/48 | 1219 | **11** | 153/77 | 405 | 6658 | 2,828 | 19,326 | 17,593 | **17,570** |
| 24/63/18 | 1588 | 11 | 199/100 | 387 | 4777 | 2,828 | 99,344 | 56,209 | 55,356 |
| 28/63/15 | 1840 | 11 | 230/115 | 387 | 4719 | 3,262 | 119,834 | 63,625 | 62,748 |

Pentru M deplasată în baza simetrică izometrică, orice soluție produce YᵀY de rang ≤ R min(B,C). Limita inferioară însumează în cuadratură spectrul negativ și coada pozitivă după acest rang. Fiecare limită superioară a fost recalculată direct prin ‖YᵀY−M‖F. C = min(127, ⌊432/R⌋).

La R=3…8 am pornit direct din M, cu 48 de pivoți Nyström, diagonalizarea fiecărui factor simetric și selecția proiectoarelor prin Cholesky pivotat ponderat. La R=9, 24 și 28 am inițializat cu factorii proprii continui din #78, V3 și #60, trunchiați spectral la C. În toate cazurile am ortonormalizat local proiectoarele, apoi am optimizat fiecare bloc prin proiecția PSD de rang C a reziduului celorlalte blocuri. Am actualizat toate direcțiile U pe sfera unitate cu gradient precondiționat diagonal. Pornirile diferă, deci erorile mari la R≤8 arată limita inițializării scurte. Fiecare interval conține 13. Nicio formă testată nu demonstrează atingerea sau imposibilitatea acestui prag. Chiar la e_c=13 rămâne un buget de 15,199 mHa pentru √(e₂²−e_c²), fără garanție de cuantizare sau de e₁.

## Comparația de cost

**VERIFIED** pentru bugetele maxime întregi din SpinFreeData_V1. **PROJECTED** pentru scorurile în milioane în ipoteza chimiei admise, cu λ_eff=46,935, J=5 și 7 biți.

| Formă | Q | Tₙₗ | <243,73M | <220M | <200M | La 3.996 CCX |
|---|---:|---:|---:|---:|---:|---:|
| 11/127/37 | 405 | 6439 | 3191 | 2567 | 2041 | 274,31M |
| 28/63/24 | 390 | 5885 | 3715 | 3066 | 2520 | 254,01M |
| 24/63/18 | 387 | 4777 | 4320 | 3667 | 3116 | 231,93M |
| 28/63/15 | 387 | 4719 | 4349 | 3696 | 3145 | 230,88M |

Pentru formele mici am estimat costul unui leader M8 ca H₈−(s−3+6)+4+96, cu încă 5 la B0. La 10 blocări, fiecare follower m=22 costă H₁₆−(s−4+6)+143 pentru L=12 sau H₁₆−(s−4+6)+69 pentru L=6. Ipotezele includ cinci semne comune, fără reîncărcări, și 96 de scrieri pe leader. Sunt prețuri orientative, fără dovada unui loader sau a unei chimii admise la aceste dimensiuni.

| Formă | Fără blocări | 10×22/12 | 10×22/6 |
|---|---:|---:|---:|
| 5/127/81 | 222,08M | 222,08M | 194,02M |
| 6/127/67 | 230,65M | 227,62M | 199,55M |
| 7/127/58 | 240,43M | 234,37M | 206,30M |
| 8/127/51 | 249,29M | 240,19M | 212,12M |
| 9/127/48 | 263,04M | 250,88M | 222,74M |

**NEXT-COUNCIL.** Aș porni V8-OMEGA la 9/127/48 din factorii #78 reproiectați, cu reoptimizare simultană U și W înainte de cuantizare. Pentru scor sub 243,73M trebuie și ≤3.082 CCX la λ_eff=46,935. Aș păstra 24/63/18 ca test separat de capacitate. Bugetul e mai bun, dar exemplul continuu rămâne la 55,36 mHa.

Reproducere în mediul din BRIEF.md prin `python -I -B ..\guard.py check.py`. Peak RSS **744.497.152 octeți**, un nucleu, fără GPU sau WSL. `bounds.json` memorează rularea proprie sub guard, cu verificarea hashurilor. În absența lui, scriptul reface toate cele nouă probe. `receipt.json` include SHA-256, ranguri, costuri, urmele refiturilor și rezultatele `evaluate_dfthc_angle_words` pe integralele reconstruite din cache.

