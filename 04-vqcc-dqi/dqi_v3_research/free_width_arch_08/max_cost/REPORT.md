<!-- SPDX-License-Identifier: Apache-2.0 -->
# Audit de cost · Q = 889

**Verdict · păstrăm #76, 306,231705418 B CERTIFIED.** Pentru 285 B trebuie economisite peste **22.551,458 T taxate/probă**. Cu proiecțiile și pivoții actuali, porturi curate, revenire la (1,S) la dezactivare, normalizare și S3, depășirea este de **peste 4.037 T** chiar dacă prima conversie include controlul. Limita condiționată este **288,801066 B**. Fuziunea care schimbă porturile rămâne deschisă.

[Calcul](check.py) · [Recipisă detaliată pe 13 situri](receipt.json) · [Predare](handoff.json). Reproducere cu prefixul mandatului și `python -I -B ..\guard.py check.py`. Teste noi pe cuvinte și registre de cost. Porți noi, HMR, fază globală, Q global, scor nou și economie netă necunoscute. Fără build.

## VERIFIED · Costurile comparabile

CCX + CCZ + CSWAP din cele trei trageri [arhivate](../../../dqi_astra76_grandfusion_q889/RESULTS.json) dau 99.921.998.959 / 307.200 = **325.266,923695 T**. Tragerile oficiale se regăsesc în cele 512.000 native. Cele 4.352 istorice sunt separate. Zero erori raportate. Defalcarea este reconstituită, cu Chien prin diferență.

| #76, ambele sensuri | T statice | T medii taxate |
|---|---:|---:|
| Extracție, terminal vechi și sinteză | 192.551 | 192.375,119544 |
| S3 | 88.959 | 88.926,763743 |
| Chien | 44.286 | 43.965,040407 |

Din 326.113 T brute rămân 325.796 statice. Diferența static–taxat de 529,076305 T aparține circuitului vechi. În proiecție taxez integral fiecare T local, fără ponderare după activări.

**Pachetul reciproc.** Prefixul 0→9 de 11.759 + 11.675 = 23.434 T include închiderea de 39 la dus și redeschiderea de 69 la retur. Cu pachetul viu sunt 23.326 T. Păstrez o singură pereche globală de 108 T, mutabilă numai cu interfață compatibilă. Cele 26 de teste ulterioare dau 128.232 − 26×108 = 45.396 proiecții + 80.028 pivoți = **125.424 T**. Subtotalul regulat este **148.858 T**, echivalent cu 145.434 − 14.226 − 5.784 + 23.434. Tăietura 7 și minimul ei de 336 T au ieșit. Cei 8.048 T câștigați față de alt prefix 0→9 nu se mai scad.

**Controale.** Am refăcut din S pașii unitari, măștile, amprentele celor 71 de cuvinte și continuările cu salturi. Ieșirea logică și inversa terminală de referință coincid pe 102.400 ponderate, 14 istorice și 664 dirijate. Am regăsit 1.721 de salturi, inclusiv 731 ponderate. Doar 2.794 de intrări au 35 de pași unitari, deși 2.864 ating gradul 35. La gradul 9 sunt deja 356 de sosiri prin salturi. Între controalele 9 și 35 se dezactivează 99.415 intrări.

| Fereastră | Active prima pereche → control comun | Diferență | T locale | Minim separat | Prag intern strict | Max. întreg cu testul de 108 |
|---|---:|---:|---:|---:|---:|---:|
| 9→13 | 102.167 → 102.104 | 63 | 13.224 | 960 | <14.184 | 14.291 |
| 17→21 | 101.932 → 101.880 | 52 | 17.640 | 1.728 | <19.368 | 19.475 |
| 25→29 | 98.625 → 88.732 | 9.893 | 22.056 | 2.496 | <24.552 | 24.659 |

Proiecția pe (A,R,T) costă 54m+612 pe sens, pivoții pe (A,B,E) costă 84m+1.302 și 84m+1.326. Lipsesc schimbările B↔R. Pentru 2+2, cele patru teste vechi includ 432 T artificiale. Un singur test nou exclude numai 108. Cu masca comună, cadrul intermediar B reconstruit coincide cu intrarea logică a perechii a doua, dar diferă de ieșirea arhivată a primei perechi. Pragurile compară blocuri izolate.

## Martori verificați și limite condiționate

Fixez rezultatele HMR. Un T introduce cel mult o funcție binară independentă. Cu rang afin, costul dus–întors între porturile X și Y este cel puțin 2 rang(X,Y) − rang(X) − rang(Y). Adun doar etape disjuncte cu auxiliare curate, fără istoric sau selecții suplimentare. Pe cele 2.794 de traiectorii integral unitare, fiecare port B și R are rang 864 cu pachet și sufix, iar perechea are 864 + 12m atât înainte cât și după proiecție. Rezultă 4 × 12 × Σm = **13.104 T** la m = 9,11,…,33.

**Controlul.** Adaug la traiectoriile comune primele cel mult 1.024 ponderate dezactivate la fiecare m. Calculez rangul binar r al diferențelor pe coordonatele identice în ramura comună. Includ indicatorul 1 și vechiul pachet 1/A₀. Diferențele sunt zero pe ramura comună, deci adaugă r dimensiuni rangului reunit. Intrarea are rang 864 cu vechiul control 1, ieșirea cel mult 865 cu noul control. Suplimentul pe ambele sensuri este cel puțin 2r−1.

| Ipoteze alternative | Diferențe incluse | r la 33 | Supliment peste 13.104 |
|---|---|---:|---:|
| Rânduri păstrate la oprire, port relaxat | control și pachet | 13 | 325 T |
| Restaurare (1,S) integrată cu intrarea în R | plus pozițiile A, deoarece B și R sunt deja independente | 421 | 5.153 T |
| Restaurare (1,S) separată B→B | plus pozițiile A și B | 817 | 9.017 T |

[Remascarea existentă](../../free_width_arch_04/receipts/mask3.json) cu ambele controale furnizate costă 13 × 138 = 1.794 T, fără generarea lor. Acest tarif alternativ nu se adună cu minimele.

**Ieșirea.** Normalizarea de 6.084 T păstrează scara și lasă cofactorul. Pentru conversie separată exactă în numărător, am reprodus [limita de 654 T](../../free_width_arch_06/astra_exit/REPORT.md) și am întărit-o la **662 T**. La scări fixate rămân cel puțin 3.500·4.095³² alegeri regulate pe 35 de poziții, prin excluderea minorilor Hankel nuli și fixarea celor două scări. Pe (w,1/w) orice formă liniară nenulă în a doua coordonată se reduce prin scalarea lui w la bitul inferior al inversei. Înmulțirea cu o constantă urmată de citirea aceluiași bit generează toate formele liniare. Transformata Walsh exactă, cu valoare zero la w=0, dă maxim absolut 127 în locul majorării 515. Pentru h restricții afine independente, numărul s admis satisface 2ʰs ≤ 4.095+(2ʰ−1)127 și s(s−1)/2 ≤ 2^(24−h)−1, deoarece suma a două perechi distincte le determină. Maximizarea produsului plafoanelor pe 35 de blocuri după eșalonare exclude codimensiunea 53. Rang ≥788, deci 2(788−457)=662 T la 889 Q, acordând gratuit toate cele 37 de fire suplimentare.

Cu aceeași scară și porturi curate de câte 852 biți, rangul reunit măsurat la grad 35 este 1.272 atât cu numărătorul C, cât și cu K direct. Rezultă alternativ **840 T**. Ieșirea directă D=FA, K=F·[(D′B)⁻¹ mod A] înlocuiește întreg S3, normalizarea și conversia. Gradul, completarea, inversarea, măștile și returul rămân de plătit. Identitatea cere ieșirea reală. Cele 270 de singularități ale lui A′ din [auditul anterior](../../architecture_review_07/evidence.json) sunt incidențe pe tăieturi ponderate, la 269 de intrări distincte.

## PROJECTED · Buget și direcție

Valorile sunt rotunjite. Plafonul strict în T este 10⁹·țintă/(1,1912604648115832·Q²) la zero erori. Ultima coloană păstrează S3, 6.084 și 662 după schimbările separate, înaintea controlului.

| Țintă | Total T | După 148.858 și Chien | După încă 13.104 | Rest cu ieșirea veche |
|---|---:|---:|---:|---:|
| 285 B | 302.715,465 | 109.892,425 | 96.788,425 | 1.115,661 |
| 290 B | 308.026,263 | 115.203,223 | 102.099,223 | 6.426,459 |
| 300 B | 318.647,858 | 125.824,818 | 112.720,818 | 17.048,054 |

Cu 654 regăsim proiecția incompletă de 283,942 B și restul de 1.123,661 T la 285 B. Cu 662 și 5.153 T rămân **1.273,459 T** la 290 B. La 890 Q plafonul de 285 scade cu 679,877 T. La 901 Q, primul cuvânt suplimentar peste cele 24 de fire libere, scade cu 8.009,756 T. După minimul schimbărilor lipsesc atunci 148,095 T chiar pentru S3 singur.

**Filtru pentru cele trei fuziuni.** Ele acoperă șase situri. Se scot o dată 52.920 locale și 5.184 de minim condiționat. Rămân 23.434 + 72.504 + 7.920 = 103.858 T cu celelalte șapte situri separate. Cu Chien și ieșirea revizuită, cele trei fuziuni și toate lipsurile trebuie să coste împreună **<59.219,661 T** la 285 B. Dacă intrările celor trei ferestre păstrează portul B cu (1,S) la oprire și control produs separat, chiar submulțimile vechi dezactivate impun 73+113+1.249 T. Celelalte șapte intrări în R impun încă 3.405 T. Rămân **<54.379,661 T**, deci minimum 3.725 T întregi de scos față de suma reperelor 58.104.

Aș integra controlul și oprirea cu actualizarea rândurilor la 25→29 și aș testa ieșirea directă spre Chien. Dacă schimbările B↔R separate folosesc exclusiv produse de corp la 42 T ca sursă de neliniaritate, rangul impune 45.864 T în loc de 13.104. Cu S3 singur, acest model depășește deja 300 B.
