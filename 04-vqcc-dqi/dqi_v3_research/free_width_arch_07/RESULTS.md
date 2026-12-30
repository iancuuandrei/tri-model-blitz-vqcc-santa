<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 07 · Fuziunea cu pivotul 7→9

**CERTIFIED · 306,231705418 B, 889 Q.** [Arhiva #76](../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne singurul circuit certificat din această serie. Cele 325.266,923695 T/shot, 325.796 T statice și rezultatele cu zero erori pe 307.200 de probe oficiale, 512.000 native și 4.352 istorice sunt citate din arhivă.

**VERIFIED · Am redus prefixul complet 0→9 de la 31.482 la 23.434 T dus–întors, o economie locală de 8.048 T, adică 25,56%.** Pentru 7→9 din starea deja formată avem un circuit controlat de 32.036 T. Ambele costuri au fost măsurate la 889 Q. Niciuna dintre variante nu atinge pragul urmărit. Nu avem o economie globală verificată.

[Derivare și implementare](chair/DERIVARE.md) · [Rezultate structurate](RESULTS.json) · [Comparații și bugete](receipts/budget.json) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256)

## 1. Prețul celor două interfețe

**VERIFIED.** La intrarea 0 avem (1,S). La intrarea 7 primim doar A=D₇, B=D₆, patru momente proaspete, sufixul ocupat, controlul și inversa mascată. Niciuna dintre implementările de mai jos nu primește o copie externă a trecutului. La gradul 9 cerem aceleași D₉,D₈ și aceleași 52 de momente rămase. Testul intern exclude perechea artificială de deschidere și închidere a pachetului de la 7.

| Circuit pe porți | 0→9, T dus + întors | 7→9 intern, T dus + întors |
|---|---:|---:|
| [Runda 06](../free_width_arch_06/receipts/ladder.json) | 31.482 | — |
| [Anticipare pe o singură diagonală](astra_look/REPORT.md) | 36.744 | — |
| [Primul circuit al rundei](receipts/fixed.json) | 25.464 | 38.034 |
| [Păstrarea temporară a lui e₁](astra_nine/REPORT.md) | 24.114 | — |
| [Corecții partajate și ordine nouă](receipts/order.json) | 24.112 | 36.886 |
| [Restaurare selectivă](receipts/causal.json) | — | 32.546 |
| **[Circuit combinat](receipts/combined.json)** | **11.759 + 11.675 = 23.434** | **16.105 + 15.931 = 32.036** |

La intrarea 7, recuperarea selectivă redeschide intern rânduri până la gradul 1. Aceasta explică de ce un sufix aparent mai scurt poate costa mai mult decât tot prefixul. Când pornim din S, calculăm contribuțiile pentru pozițiile 14…17 înainte de a pierde sursele. Grupăm termenii binari comuni, folosim rândul nou în proiecția următoare și plătim semnele HMR când reapar factorii.

**VERIFIED · Comparație la gradul 7.** Aceeași partajare a coborât [prefixul scurt](receipts/short.json) de la 14.226 la **13.886 T**. L-am testat cu ambele controale. Cu activarea comună pentru nouă pași, amprenta de ieșire coincide cu intrarea cerută de circuitul intern. Succesiunea celor două blocuri ar costa 13.886+32.036=45.922 T fără închideri duplicate. Varianta integrată este mai ieftină cu 22.488 T față de această succesiune. Nu însumăm această diferență cu diferența față de runda 06.

## 2. Unde se află pragul

Cei 6.120 T ai vechii comparații pentru 7→9 sunt compuși din 5.784 T măsurați în blocuri care primesc datele necesare la port și un minim de 336 T pentru cele patru schimbări de reprezentare. Nu exista un circuit complet de 6.120 T. [Auditul independent](astra_bound/REPORT.md) obține 6.188 T pentru aceeași structură cu ipoteze suplimentare de exactitate și fără citirea cozii. Limita nu se aplică unei fuziuni arbitrare.

| Comparație | Prag strict | Cost realizat | De eliminat pentru a trece |
|---|---:|---:|---:|
| 7→9 din starea formată | <6.120 T | 32.036 T | 25.917 T |
| 0→9 cu vechiul reper | <20.346 T | 23.434 T | 3.089 T |
| 0→9 cu noul prefix scurt | **<20.006 T** | **23.434 T** | **3.429 T** |

## 3. Corectitudine

- **VERIFIED · Lot comun.** 102.400 de probe din distribuția wₖ², 14 istorice și 664 dirijate. Controlul pentru nouă pași activează 102.209 și păstrează celelalte 869 pe ramura oprită. Printre active se află toate cele 28 cu A₇=0.
- **VERIFIED · Lot de stres separat.** [106.470 de intrări sintetice](receipts/adversarial.json), inclusiv 12.285 la fiecare grad efectiv 0…7 și 4.095 de perechi cu aceleași 19 cuvinte locale, dar controale diferite. Nicio diferență față de rezultatul cerut. Perechile pot avea pachete și sufixe diferite.
- **VERIFIED · Porți.** În 13 teste locale am verificat 4.831.046.028 de perechi semn HMR–intrare. Zero erori de valoare, fază sau restaurare. Loturile și programele se suprapun. Acest număr nu este un număr de probe oficiale.
- **VERIFIED · Traseu mixt.** [Testul de integrare](receipts/chain.json) citește efectiv cele 71 de cuvinte după porțile prefixului, rezolvă ramurile rămase și restul până la 35 pe cuvinte, aplică ieșirea directă pentru Chien și revine la starea cerută de inversa pe porți. Pentru fiecare lot coincid amprentele ieșirii din runda 06. Se regăsesc toate cele 731 de salturi de grad doi din lotul ponderat. Controlul la dus și cel la retur au fost calculate din datele disponibile pe fiecare parte. Între c₇ și c₉ diferă 59 de intrări. Nu avem porți pentru generarea acestor controale.

## 4. Ce se schimbă la ținta de 285 B

**PROJECTED.** Pentru varianta cu prefixul integrat înlocuim prefixul vechi și cele două blocuri locale de la 7 o singură dată. Subtotalul regulat devine 145.434−14.226−5.784+23.434=**148.858 T**. Dispare din calcul minimul de 336 T de la gradul 7. Celelalte 13 interfețe au împreună un minim de 13.104 T dacă se păstrează granițele cu auxiliare curate. În raport cu ipoteza optimistă din runda 06, suma crește cu 3.088 T. Motivul este înlocuirea unui minim teoretic printr-un cost măsurat.

| Scor urmărit la 889 Q | Buget rămas cu Chien păstrat și S3 înlocuit | După minimul celor 13 interfețe separate |
|---|---:|---:|
| <300 B | <125.824,818 T | <112.720,818 T |
| <290 B | <115.203,223 T | <102.099,223 T |
| **<285 B** | **<109.892,425 T** | **<96.788,425 T** |
| <280 B | <104.581,627 T | <91.477,627 T |

Ultima coloană trebuie să acopere depășirea minimului, toate controalele, salturile, rutarea și întreaga ieșire în locul S3. Dacă se păstrează S3, normalizarea de 6.084 T și minimul separat de 654 T pentru conversie, limita optimistă este **283,942 B**. Mai rămân doar 1.123,661 T până la 285 B în acel model. Nu este un scor al unui circuit executabil. Pragurile exacte sunt în [registrul de calcul](receipts/budget.json).

## 5. Ce a arătat consiliul

Toate cele șapte lucrări au rulat pe GPT‑6.3 Astra Max și au fost reproduse local. Două au livrat prefixe pe porți. Celelalte cinci au testat alternative și limite pe cuvinte.

- [Două coloane Hankel](astra_direct/REPORT.md) obțin transferul fără V sau R. Formula consumă 295 produse și 17 inversări pe ambele sensuri.
- [Fuziunea cu D₈](astra_fuse/REPORT.md) folosește chiar Q₀,Q₁,Q₂ la al doilea pivot. Partea biliniară comună costă 36+39 produse în familia demonstrată. Istoricul scump ridică totalul la 293 produse și 17 inversări.
- [Funcționala de reziduu](astra_trace/REPORT.md) identifică limite de 6.156 și 6.300 T în două modele restrânse. O schimbare a intermediarilor poate ieși din aceste modele.
- [Arborele de câturi](astra_route/REPORT.md) evită algebric toate cele 56 de schimbări. A trecut inclusiv toate cele 1.721 de salturi din loturile reunite. Varianta de 213.804 T PROJECTED cere 215 cuvinte de câmp la retur în planificarea analizată și nu încape la 889 Q.
- [Auditul](astra_bound/REPORT.md), [anticiparea](astra_look/REPORT.md) și [prefixul H](astra_nine/REPORT.md) au furnizat martorii de control, testul unei alternative complete și programarea folosită în circuitul comun.

**Următorul experiment recomandat.** Pentru 0→9 trebuie să formăm împreună termenii direcți ai lui e și coeficienții rândului următor. Dacă păstrăm fiecare produs direct separat și pivoții de bază la tarifele de acum, chiar acordând gratuit toate cuplajele și grupând ideal cele două brațe, rezultă 20.394 T. Merită atacată o singură operație comună pentru rândurile 2…4, cu buget pentru întregul prefix și cu restabilirea registrelor inclusă. Reordonarea izolată a celor două brațe nu este suficientă în acest model.

## 6. Integritate

[Scriptul de reproducere](replay.ps1) verifică manifestul, bugetul și o probă scurtă a circuitului combinat. Opțiunea `-CheckOnly` controlează integritatea, `-Full` reia cele opt teste centrale și `-Members` adaugă reproducerea celor șapte contribuții. Utilizăm datele și sursele anterioare numai în citire, inclusiv [tensorul Apache-2.0](../source76/tensor.py) și [termenii de corp mic](../source76/polarized_gf16_kernels.py).

CPU, CUDA dezactivat, maximum două fire de calcul și sub 400 MB pe proces. Nu am emis KMB, rulat verificatorul oficial sau efectuat upload. Condiția de build cere o economie netă verificată pe ansamblu, care rămâne necunoscută. [Licență](LICENSE) · [Atribuiri](NOTICE)
