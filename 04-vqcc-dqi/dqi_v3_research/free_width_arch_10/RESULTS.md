<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · De la banda pregătită la fază și înapoi

**VERIFIED.** Cel mai ieftin circuit conectat din această rundă costă **296.374 T** la **889 Q**, cu zero diferențe de valoare, fază sau curățare în lotul ponderat. Intrarea este banda de coeficienți deja pregătită. Față de primul circuit cu aceleași porturi și aceeași scanare din această rundă, am eliminat **49.002 T**.

**PROJECTED.** Pentru un scor sub 300 B la aceeași lățime și același factor de eroare, toate operațiile lipsă trebuie să coste împreună mai puțin de **22.273,858 T**. La 285 B rămân **6.341,465 T**. Costul pregătirii reversibile a benzii din momente rămâne necunoscut. Unitatea T este o poartă CCX sau CCZ din simulatorul local. Nu avem un scor nou de competiție.

[Rezultate structurate](RESULTS.json) · [Dovezi](receipts) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Cum am redus costul

| Nucleu VERIFIED | Dus T | Retur T | Vârf local Q | Întregul traseu măsurat T |
|---|---:|---:|---:|---:|
| [Două părți drepte pe același orar](receipts/full_path.json) | 90.692 | 90.692 | 889 | 345.376 |
| [O inversă pentru trei operații](receipts/shared17.json) | 86.022 | 86.022 | 888 | Test separat |
| [Refacerea semnelor la întoarcere](receipts/joint_unwind.json) | 79.209 | 85.336 | 889 | 328.537 |
| [Salt de două grade în doi pași scalari](receipts/joint_split.json) | 71.670 | 71.670 | 878 | 307.332 |
| [O scalare pe cifră și pe rând](receipts/joint_carry.json) | **66.191** | **66.191** | **878** | **296.374** |

Acestea sunt alternative. Fiecare traseu conectat atinge 889 Q. Ultimul conține 41.309 T pentru sinteză, 858 T pentru intrare, 66.191 T pentru nucleu, 8.166 T pentru ieșire, 45.045 T pentru scanare, apoi 8.166, 66.191, 858 și 59.590 T în sens invers. [Derivarea și cazurile de oprire](chair/SOLVER.md) explică în ce fel cele două schimbări ale blocului de salt fac calculul reversibil fără un grad furnizat.

## Ce s-a verificat

- [Circuitul continuu](chair/joint_carry.py) a trecut pe toate cele 102.400 de probe din distribuția wₖ², 14 cazuri istorice de cercetare și 33 din 664 de cazuri dirijate. Sunt 102.447 de intrări și 8.376.374.061 de verificări individuale semn HMR–intrare. Lotul ponderat conține 731 de salturi duble la sinteză și 356 la rezolvarea comună.
- [Scanarea tuturor coordonatelor](chair/SCAN.md) compară toate cele 12 contribuții binare din fiecare punct cu erorile generate inițial. Cele 5.031.936.000 de comparații au trecut pe cele 102.400 de intrări ponderate. Am testat și o mască densă independentă pentru fiecare probă. Este același lot reutilizat.
- [Nucleul izolat](receipts/carry17.json) admite 102.468 de intrări, inclusiv 54 din cele 664 dirijate. Testul constructiv independent acoperă încă 20.292 de coloane, cu toate cele 6.764 de secvențe de pași de unu și doi până la gradul 17 și toate cele 18 opriri. Acoperirea tiparelor lasă neenumerate valorile generale ale coeficienților.
- **Limită de domeniu.** La cele 631 de cazuri dirijate din afara traseului conectat, 22 trec doar sinteza, 21 doar nucleul și 588 cer extinderea ambelor. Algoritmul pe cuvinte le acoperă. Încadrarea lor se face în verificatorul local înainte de execuție. Nu se introduc grade sau alte decizii din verificator în porțile circuitului.

## O alternativă pentru care nu mai trebuie normalizat prefixul

**VERIFIED pe cuvinte.** [Rezultatul despre proiecție și factorizarea Sylvester](chair/NO_PROJECTION.md) permite alte valori ale lui K în afara rădăcinilor nenule. Noul calcul folosește o singură fereastră de 34 de coeficienți și nu citește ordinul factorului de completare. În 90.078 de cazuri ponderate reprezentantul se schimbă. Cele 103.078 de intrări trec comparația pe suport și returul complet. Costul fizic și implementarea pe loc sunt deschise.

[Calculul pe patru pivoți](max_fuse/REPORT.md) a redus separat costul pe pașii ordinari. [Factorizarea globală](neon_factor/REPORT.md) a oferit forma Hankel și o actualizare aditivă a formei Bézout. [Faza prin parcurgere ciclică](max_scalar/REPORT.md) a dat o formulă fără căutarea rădăcinilor și limite pentru două clase de implementări. Nicio sumă din aceste variante nu se adună la reducerea traseului principal. Registrul [consiliului](COUNCIL.json) distinge contribuțiile reproduse de cele în curs.

## O altă implementare a aceluiași nucleu

**VERIFIED, izolat.** [Varianta cu adunare condiționată](max_shift/REPORT.md) a coborât costul nucleului de la 132.382 la 121.736 T la 889 Q. Am reprodus local ambele versiuni ale programului, inclusiv testele de salturi consecutive. Diferența locală față de carry17 este 10.646 T. Integrarea în circuitul continuu se testează separat în runda 11.

## Extracția din momente

**VERIFIED pe cuvinte.** [Varianta cu două reziduuri](max_adapt/REPORT.md) produce exact banda folosită de circuit și reface momentele la toate cele 103.078 de cazuri. Pe martorul cu 35 de pași simpli, numărul de produse și scalări pe sens a scăzut de la 23.900 la 8.511. Numărul de inversări a crescut de la 35 la 148 la dus și 110 la retur. **PROJECTED.** Chiar limita condiționată de 141.624 T dus și întors pentru etapele separate din această familie depășește marja la 300 B. Limita nu se aplică unei sinteze care schimbă și intrarea și tranzițiile.

## Ce lipsește până la concurs

| Scor țintă PROJECTED | Limită strictă de T medii la 889 Q | Marjă față de traseul măsurat |
|---|---:|---:|
| 300 B | 318.647,858 | 22.273,858 T |
| 290 B | 308.026,263 | 11.652,263 T |
| 285 B | 302.715,465 | 6.341,465 T |
| 280 B | 297.404,668 | 1.030,668 T |
| 275 B | 292.093,870 | −4.280,130 T |

Lipsesc intrarea fizică din cele 70 de momente brute, tratarea salturilor mai lungi, programul complet de măști și biți clasici, măsurarea integrată, verificarea oficială și reproductibilitatea construcției. Reducerile au fost măsurate între prototipuri care pornesc din aceeași bandă. Rămâne închisă etapa de generare a fișierului de concurs până când există o economie globală verificată de cel puțin 500 T. Fără emitere, verificator oficial sau upload.

**CERTIFIED, exclusiv arhiva [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q, 325.266,923695 T taxate pe probă, 325.796 T statice, zero erori pe 307.200 de probe oficiale. Nu am repetat certificarea în această rundă.

## Reproducere

În PowerShell, din acest director, folosește `./replay.ps1 -CheckOnly` pentru amprente și identități între recipise. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` repetă programele de coordonare și compară exact recipisele, iar `-Members` include și calculele membrilor reproduși. Sunt necesare intrările din [studiul 09](../free_width_arch_09/RESULTS.md). Se poate reface memoria temporară a acelui studiu cu propriul script și parametrul `-Full`. În această rundă nu se scrie în arhivele anterioare. Rulările locale folosesc numai CPU.
