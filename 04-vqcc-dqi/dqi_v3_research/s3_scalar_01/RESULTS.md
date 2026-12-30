<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · S3 scalar pe interfața originală #76

**VERIFIED.** Varianta Euclid–Hankel cu două trepte grupate costă **155.252 T la 889 Q**. Am ținut ocupate toate cele 865 de fire de intrare și am folosit 24 temporare. Pe 102.400 de probe ponderate nu au apărut erori de valoare, de fază sau de restaurare. Cele 409 intrări cu salt de două grade sunt incluse. [Proba conectată](receipts/fused_scan.json) a folosit aceleași fire pentru conversie, scanarea a 4.026 de puncte și retur. Sunt 199.279 T în total, dintre care 44.027 în scanarea de test. Am verificat 6.262.374.400 de perechi mască HMR–intrare și 4.947.148.800 de contribuții binare ale amplitudinilor.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, fără erori observate. **PROJECTED.** Pentru 300 B la 889 Q, ținând fixe celelalte etape, întregul S3 trebuie să coste strict sub 82.307,698459 T. Noul circuit depășește și pragul intermediar de 86.900 T. Nu este eligibil pentru generare sau calificare.

[Rezultate agregate](RESULTS.json) · [Demonstrații și surse](chair/DERIVATION.md) · [Verificarea automată](chair/consolidate.py) · [Manifest](RESEARCH.sha256) · [Reproducere](replay.ps1) · [Licență și proveniență](NOTICE)

## Cele două realizări pe porți

| Etapă VERIFIED | S3 scalar | Două trepte grupate |
|---|---:|---:|
| Dus | 78.594 | 77.994 |
| Retur | 77.858 | 77.258 |
| Total S3 | 156.452 | 155.252 |
| Vârf cu cele 13 fire externe | 889 Q | 889 Q |
| Măsurări HMR în S3 | 18.040 | 20.896 |
| Total cu scanarea de test | 200.479 | 199.279 |

[Prima implementare](chair/scalar.py) eliberează temporar bitul de control al unui salt folosind ultima poziție nulă a divizorului rotit. [Varianta grupată](chair/fused_s17.py) realizează două actualizări simultan prin șapte produse, inclusiv operația transpusă. Cei 1.200 T economisiți sunt față de prima coloană din tabel. [Scanarea inițială](receipts/scan.json) și [scanarea grupată](receipts/fused_scan.json) au aceleași amprente pentru date, măști, suport și fază. Am verificat separat faza liniară a celor 69 de puncte omise. În simulator, probele sunt fixe și publice. Nu se confundă cu medii oficiale taxate.

## Limitele constatate

- [Referința pe cuvinte](receipts/front.json) trece pe toate cele 103.004 intrări admise după sinteză. Pe cele 664 de cazuri dirijate, 74 au eșuat anterior în modelul #76 S1. Din cele 590 rămase, 320 cer salturi de grade 3–13. Sunt în afara domeniului circuitului pe porți.
- Pe porți trec și cele 14 istorice, alte 270 de cazuri dirijate și [7.752 de cazuri construite](receipts/patterns.json) pentru toate cele 2.584 de tipare de pași de unu și doi. [Controlul negativ](receipts/controls.json) detectează un semn greșit pe cazul dirijat 496, cu salt de 13, și detectează și o plată omisă intenționat.
- Chiar dacă ștergem din [prima numărătoare](receipts/bounds.json) toate cele 45.696 T ale actualizărilor celor două rânduri, rămân 110.756 T. Într-un alt scenariu **PROJECTED** facem gratuite controlul, transferul marcajelor, inversările și centrul. Cea mai ieftină grupare tarifată a celor două rânduri ajunge la 92.712 T. Această concluzie privește numai operațiile și tarifele definite în [program](chair/bounds.py).

## Rezultatele independente, ambele reproduse octet cu octet

[GPT‑6.3 Astra Max, ieșirea directă Horner](max_euclid/REPORT.md) a obținut același K pe toate cele 103.004 cazuri admise. A acoperit toate cele 65.536 de compoziții ale lui 17 pe cuvinte. **VERIFIED** doar pentru ieșire, 139.304 T la 889 Q. **PROJECTED** cel puțin 98.532 T pentru conversia cu o bază fixă în modelul său, chiar sub ipoteze optimiste. Aceste cifre nu se adună.

[GPT‑6.3 Astra Max, registrul de 12 biți](max_carry/REPORT.md) a înlocuit transportul dintre locuri cu o normă. **VERIFIED** celula de normalizare singură costă 1.323 T la 876 Q, cu 445 la dus și 878 la retur. Forma afină solicită cel puțin 888 Q la tăietura analizată. **PROJECTED** implementarea compactă cu produse separate costă cel puțin 123.284 T statice pentru S1, cu 8.100 T peste cele 115.184 T statice ale #76. Depășește și pragul de +5.000 T. Câștigul de lățime nu a fost verificat global.

## Bugetul condiționat de zero erori

| Q global ipotetic | Total dacă media T rămâne fixă | Plafon S3 întreg pentru 300 B | Plafon S3 întreg pentru 290 B |
|---|---:|---:|---:|
| 889 | 306,232 B | 82.307 T | 71.686 T |
| 880 | 300,063 B | 88.858 T | 78.018 T |
| 876 | 297,341 B | 91.835 T | 80.896 T |

**PROJECTED.** La 876 Q sunt admise în plus strict sub 2.908,696 T în tot circuitul pentru a trece de 300 B. O creștere de 5.000 T ar da circa 301,912 B. Cifra de 82.789 T atribuită extern unui S3 este o ipoteză. La 889 Q ea ar însemna 300,453 B. Nu am documente comparabile care să confirme costul sau metoda acelui circuit. Am folosit totalul oficial din arhivă și atribuirea pe etape din fișierul de rezultate.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, etapele, costurile și bugetele. `./replay.ps1` adaugă probele scurte. `./replay.ps1 -Full` compară toate rulările coordonatorului, iar `./replay.ps1 -Members` include și cele două reexecutări independente. Toate folosesc CPU și limita de memorie a rundei. Niciun fișier de concurs nu este emis sau încărcat.
