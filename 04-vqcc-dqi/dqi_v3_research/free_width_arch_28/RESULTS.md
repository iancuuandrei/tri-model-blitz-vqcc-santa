<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Conversie la 876 Q și eliminarea adaptorului din sinteză

**VERIFIED, comparabil cu R27.** De la aceeași pereche D*,P* până la fază și înapoi, [programul nou](chair/final_pair.py) scade de la 188.559 T la **143.237 T** și de la 880 la **876 Q**. Economia pe segment este de **45.322 T, adică 24,04%**. Au trecut cele 103.737 de intrări și 5.856.472.335 de verificări HMR. Amprentele intrării, fazei de scanare și fazei totale coincid cu [R27](../free_width_arch_27/receipts/combined_scan.json).

**VERIFIED, cu sinteza inclusă.** [Programul mixt](chair/linked4.py) costă **211.421 T la 876 Q**. Cele patru coordonate inferioare sunt încă brute la intrare, iar cele 31 de cifre superioare sunt furnizate. Tot ce urmează până la fază și înapoi a fost executat în același simulator. Pe 102.400 de probe ponderate nu au apărut erori de valoare, fază sau restaurare. La intrarea în scanare erau 3.060 de semne HMR restante. Toate s-au închis, inclusiv cele din sinteză. În total s-au verificat 6.705.152.000 de perechi semn–intrare. Acest traseu conține deja un convertor și o scanare.

**PROJECTED.** Pentru 285 B rămân **100.345 T** în afara traseului mixt, inclusiv returul, controlul salturilor și orice remediu pentru singularități, la un vârf global de 876 Q. Nu avem un circuit complet la acest cost. Un eșantion independent a expus încă un pivot nul la ultimul nivel S3. [Studiul următor](../free_width_arch_29/BRIEF.md) păstrează acest contraexemplu.

[Rezultate agregate](RESULTS.json) · [Demonstrații și proveniență](chair/DERIVATION.md) · [Calculele bugetului](chair/consolidate.py) · [Manifest](RESEARCH.sha256) · [Reproducere](replay.ps1) · [Notificări și surse](NOTICE)

## Măsurători pe trasee distincte

| Intrare VERIFIED | Formare coloană și retur | Adaptor și retur | Convertor și retur | Scanare | Total T | Vârf Q |
|---|---:|---:|---:|---:|---:|---:|
| [D*,P*, prima versiune](receipts/pair_scan.json) | — | 6.804 | 94.848 | 44.031 | 145.683 | 876 |
| [D*,P*, optimizare și două schimburi](receipts/final_pair.json) | — | 6.804 | 92.402 | 44.031 | **143.237** | **876** |
| [Bandă simplă, adaptor separat](receipts/tape_scan.json) | 68.680 | 6.762 | 94.848 | 44.016 | 214.306 | 877 |
| [Bandă simplă cu completare directă](receipts/woven.json) | 68.680 | 0 | 94.848 | 44.031 | 207.559 | 876 |
| [Bandă conjugată, factorii inițiali](receipts/conjugate.json) | 68.680 | 0 | 94.848 | 44.031 | 207.559 | 876 |
| [Patru coordonate și 31 de cifre](receipts/joint4.json) | 74.988 | 0 | 94.848 | 44.031 | 213.867 | 876 |
| [Aceeași intrare mixtă, optimizare și un schimb](receipts/linked4.json) | 74.988 | 0 | 92.402 | 44.031 | **211.421** | **876** |

Diferența dintre primele două rânduri este de 2.446 T, exact economia [nucleului Astra](max_cross/REPORT.md) reprodus independent. Din coloana inițială eliminăm întregul adaptor de 6.762 T prin scrierea factorilor de completare la ceasurile inactive. La 876 Q scanarea costă cu 15 T mai mult. Economia netă pe acest port este de 6.747 T. [Varianta Frobenius](chair/conjugate.py) separă factorul de oprire al sintezei de factorii convertorului prin operații liniare.

În [testul separat de intrare](receipts/start4.json) au fost încărcate toate cele 70 de momente efective. Am testat cele patru transformări inferioare pe 103.737 de exemple, cu verificarea a 237.661.467 de perechi semn–intrare. Celelalte 31 de coordonate de serie rămân neschimbate în acel test. Conversia lor în cele 31 de cifre furnizate traseului mixt rămâne de construit. Cele 6.308 T de la intrare sunt incluse în ultimele două rânduri.

## Bugete la 876 Q

Ipoteza **PROJECTED** este aceeași penalizare la zero erori observate ca în arhiva oficială. Plafoanele sunt numere întregi pentru un cost fix strict sub țintă. [Calculul](chair/consolidate.py) folosește raportul prețului și al costului mediu certificat.

| Ținta | Plafon total T | Rest pentru formarea D*,P* | Rest după portul mixt |
|---|---:|---:|---:|
| Sub 280 B | 306.297 | 163.060 | 94.876 |
| Sub 285 B | 311.766 | 168.529 | 100.345 |
| Sub 290 B | 317.236 | 173.999 | 105.815 |
| Sub 300 B | 328.175 | 184.938 | 116.754 |

Niciun cost al benzii ori al perechii nu a fost dedus din măsurătoarea oficială. Programul direct de la D*,P* și cel mixt sunt alternative. Estimările incomplete ale intrării din R27 omiteau operații la aproape toate treptele și involuția finală. Ele nu constituie o prognoză de scor.

## Ce s-a întâmplat pe loturile independente

- **VERIFIED, pe cuvinte.** [Ambele numărătoare](receipts/transfer.json) au trecut pe cele 103.737 de intrări, cu verificarea celor 3.210.509 apariții ale rădăcinilor pentru fiecare numărător. Înainte de completare, 90.078 dintre cele 102.400 de probe ponderate aveau un pivot nul. Cele opt exemple construite din [testul de singularitate](receipts/singular.json) arată de ce simpla eliminare a factorilor multipli nu este o garanție universală.
- [Lotul nou cu amplitudini](receipts/fresh.json), de 1.024.000 intrări, a dat două salturi triple la pozițiile 21 și 6 și un pivot S3 nul la greutatea 34. Acestea sunt eșecuri de domeniu pe cuvinte. [Circuitul Astra pentru salturi](max_jumps/REPORT.md) a fost testat separat pe 102.400+3 benzi conjugate. [Reproducerea](receipts/jump_replay.json) a măsurat 111.380 T la 880 Q, fără eroare la proba de fază. Este cu 42.700 T peste coloana simplă și produce o altă completare. Varianta generală de 283.519 T la 880 Q pentru toate salturile impare este prea scumpă pentru buget.
- [Prima transpoziție](receipts/reorder.json) a reparat pivotul la greutatea 34 și exemplele perechi. Pe [un alt milion de suporturi](receipts/order_samples.json) s-a anulat un pivot de la nivelul 7. [Calculul tuturor ordinilor](receipts/orders.json) a găsit 34.440 din 40.320 de ordini admise simultan pe 12 exemple. Prima dintre acestea a trecut din nou toate cele 4.096.000 de suporturi deja observate și, pe porți, cele 12 exemple suplimentare de la D*,P*.
- **VERIFIED, limita rămasă.** După înghețarea ordinii, [ultimul eșantion de suporturi](receipts/fixed_order.json) a produs **un pivot nul din 2.048.000**, la greutatea 31 și la nivelul 8. Acesta rămâne în raport. Nu alegem ordinea pentru fiecare intrare și nu confundăm eșantioanele folosite la alegerea ei cu un test independent. Rezultatul se referă numai la condițiile de pivot din S3.
- [Auditul static](neon_places/REPORT.md) arată de ce un transfer literal al sursei #76 cere modificarea condițiilor de lățime în cinci locuri. Măsurătorile R28 provin din simulatorul propriei implementări și nu presupun aplicarea acelor modificări.

## Extragerea în blocuri de trei cifre

**VERIFIED, reproducere independentă.** [Programul Neon](neon_front/REPORT.md) a refăcut cele 70 de momente pe 103.737 de intrări și a regăsit amprentele R27 ale perechii D*,P*. Blocul fizic 16→19 primește seria locală de 19 cifre și prefixul deja calculat. Costul este de 22.344 T la dus și 22.956 T la retur, total 45.300 T, cu vârf de 888 Q. Au trecut 102.400 de probe ponderate și 621.158.400 de perechi semn–intrare. Un test negativ a depistat o corecție omisă. [Recipisa](neon_front/receipt.json) și [predarea](neon_front/handoff.json) au fost reproduse octet cu octet.

**PROJECTED.** Pentru familia și tarifele definite în acel studiu, minimul modelului de extracție și sinteză este 398.604 T înaintea tratării excepțiilor și a scanării. Nu rezultă o limită generală pentru extracția la un loc pătratic. Comparația cu prețul pe cifră din R27 este orientativă, deoarece stările de intrare sunt diferite.

## Reproducere și limite

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, bugetele, identitatea fazelor și datoriile HMR. `./replay.ps1` adaugă probe scurte. `./replay.ps1 -Full` regenerează determinist testele de coordonare, iar `-Members` include și rapoartele membrilor marcate drept reproduse. Datele de lucru din R25 sunt citite cu verificarea amprentei. Fiecare proces Python este limitat prin [guard.py](guard.py). Fișierele temporare și lucrările încă nelivrate nu sunt în manifest.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q, 325.266,923695 T taxate pe probă, fără erori în 307.200 de probe oficiale. Nu există un scor nou al întregului decodor. Nu s-au emis fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a făcut niciun upload.
