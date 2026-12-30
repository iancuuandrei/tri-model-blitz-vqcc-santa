<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Ultimul pivot și costul corecției

**VERIFIED, de la patru coordonate brute și 31 de cifre furnizate.** [Programul cu ramura reparată](chair/safe4.py) costă **212.050 T la 877 Q**. Toate cele 102.400 de probe ponderate au trecut, cu 6.733.209.600 de perechi semn HMR–intrare și zero erori observate de valoare, fază ori restabilire. La scanare erau 3.048 de semne restante. La retur au rămas zero. Faza totală coincide cu cea din [R28](../free_width_arch_28/receipts/linked4.json). Cele 31 de cifre de 24 biți aflate încă la intrare trebuie produse din momente.

**PROJECTED.** Pentru 285 B, în ipoteza zero erori la 877 Q, rămân **99.006 T** pentru restul intrării, retur, salturile coerente și orice altă corecție necesară. Extracția fizică rămâne de măsurat. Un cost net global și un scor nou nu au fost stabilite.

[Rezultate agregate](RESULTS.json) · [Demonstrație](chair/DERIVATION.md) · [Verificarea cifrelor](chair/consolidate.py) · [Reluare](replay.ps1) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## De unde vin costurile

| Traseu VERIFIED la 877 Q | Intrare și retur | Convertor și retur | Scanare | Total T |
|---|---:|---:|---:|---:|
| [De la D*,P*](receipts/last.json), 103.737 de intrări | 6.762 | 93.046 | 44.016 | **143.824** |
| [De la patru coordonate și 31 de cifre](receipts/safe4.json), 102.400 de intrări | 74.988 | 93.046 | 44.016 | **212.050** |

Prețul de 74.988 T include cele 6.308 T pentru formarea primelor patru cifre și 68.680 T pentru prima coloană cu completarea încorporată. În primul rând perechea este deja furnizată. Prețul de 6.762 T este exclusiv adaptorul. Fiecare rând conține toate operațiile de la frontiera sa până la fază și înapoi. Cele două rânduri sunt alternative.

Față de [R28](../free_width_arch_28/RESULTS.md), convertorul plătește 322 T în plus în fiecare sens. Un bit de control trăiește în cadrul de grad trei. Al paisprezecelea acumulator al scanării economisește 15 T, iar adaptorul separat costă cu 42 T mai puțin. Pe traseul mixt creșterea este de 629 T și un qubit. Pe cel de la pereche, de 587 T și un qubit. Comparat cu [R27](../free_width_arch_27/receipts/combined_scan.json) pe aceleași 103.737 de intrări D*,P*, sunt **44.735 T și trei qubiți economisiți**. Numărul de verificări HMR pe acest traseu este de 5.881.369.215.

## Ce s-a reparat

**VERIFIED.** La gradul trei, când b este multiplu al locului pătratic Q, împărțirea prin restul său este imposibilă. Circuitul detectează cazul și folosește coeficientul superior al lui b și restul lui a. [Demonstrația](chair/DERIVATION.md) arată de ce ambele sunt nenule și cum se refac valorile și controlul.

- [Testul de la pereche](receipts/last.json) include separat cele 12 exemple din R28 și suportul de greutate 31 care anulase primul pivot al ultimei poziții pe lotul nou de 2.048.000 de suporturi. Am verificat pe aceste 13 intrări inclusiv scanarea, faza și 737.035 de perechi semn–intrare. Ordinea locurilor este fixă.
- [Testul cu oracol invers independent](receipts/terminal.json) a trecut toate cele 102.400 de cazuri sintetice, inclusiv 25.600 de activări ale ramurii noi și 140.185.600 de verificări HMR. Acest test forțează activarea controlului. Nu estimează frecvența lui.
- Lotul de 2.048.000 de suporturi din R28 a măsurat regularitatea pivoților. Reproducerea fizică suplimentară de aici vizează martorul eșuat. Nu susținem că am simulat integral două milioane de faze.

## Bugete

| Ținta PROJECTED | Plafon total T | Disponibil după pereche | Disponibil după intrarea mixtă |
|---|---:|---:|---:|
| Sub 280 B | 305.599 | 161.775 | 93.549 |
| Sub 285 B | 311.056 | 167.232 | 99.006 |
| Sub 290 B | 316.513 | 172.689 | 104.463 |
| Sub 300 B | 327.427 | 183.603 | 115.377 |

Calculul folosește raportul certificat al lui #76, cu o lățime globală ipotetică de 877 Q. Costurile circuitelor experimentale sunt statice. Orice penalizare suplimentară reduce plafonul. Formarea celor 31 de cifre din seria brută și integrarea ieftină a salturilor triple sunt obiectivele [consiliului](COUNCIL.json). Cele două cazuri noi de salt au trecut printr-o [implementare separată](../free_width_arch_28/receipts/jump_replay.json) la 880 Q. Acest preț nu este inclus în cele 212.050 T. Nu există încă o garanție de regularitate pentru primele șapte niveluri S3.

## Cele două verificări Astra

**VERIFIED, rulări independente.** Cele două experimente au rulat pe GPT-6.3 Astra cu efort maxim. Reproducerile locale protejate au dat rezultate și fișiere de predare identice octet cu octet. Cele 102.400 de seturi de momente și cifrele obținute de [metoda pe intervale](max_frontier/REPORT.md) au aceleași amprente ca la [extracția R30](../free_width_arch_30/receipts/linked30.json). Pe 103.730 de cazuri operația izolată a costat 4.554 T la 840 Q, cu operanzii furnizați. **PROJECTED.** Pentru toată extracția regulată, estimarea aritmetică de 222.258 T depășește bugetul chiar înainte de alocarea fizică și control.

**VERIFIED.** [Coloana cu salturi triple](max_sparse/REPORT.md) a costat 33.337 T la dus și 46.261 T la retur, în total 79.598 T la 880 Q. În [implementarea conectată R30](../free_width_arch_30/receipts/sparse30.json) sunt identice intrarea, ieșirea, vârful, cele 972 de măști restante la mijloc și costurile pe ambele sensuri. Diferența față de R28, de 31.782 T, privește două ieșiri cu completări diferite. Costul de 79.598 T este deja inclus integral în R30.

Versiunea din [max_sparse](max_sparse/check.py) măsoară separat norma e pe trei biți la prima inversare în fiecare dintre cele 34 de împărțiri la retur. Varianta R30 apelează [narrow](../free_width_arch_11/max_pair24/check.py) și inversează direct același registru. Astfel sunt 9.835 față de 9.733 măsurări la retur, adică 102 măsurări suplimentare, fără diferență de T. Toate semnele se închid în fiecare execuție. Pe cele 106.348 de intrări, diferența dintre 1.405.069.776 și 1.394.222.280 de perechi verificate este exact 106.348 × 34 × 3.

`./replay.ps1 -Members` repetă testele coordonatorului și ambele verificări independente. [Manifestul](RESEARCH.sha256) include cele patru fișiere ale fiecărei contribuții.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, fără erori observate. Nu s-au construit fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a făcut niciun upload. În PowerShell, din acest director, `./replay.ps1 -CheckOnly` verifică amprentele și bugetele. `./replay.ps1` adaugă probe scurte, iar `./replay.ps1 -Full` regenerează cele trei experimente.
