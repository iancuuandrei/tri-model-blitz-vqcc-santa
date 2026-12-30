<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Ce trebuie să încapă între 280 și 290 B

**VERIFIED, de la D*,P* până la fază și înapoi.** [Programul integrat](chair/combined_scan.py) măsoară **188.559 T la 880 Q**. Sunt 71.988 T la dus, 43.971 T la scanare și 72.600 T la întoarcere. Am eliminat 4.740 T față de [R26](../free_width_arch_26/RESULTS.md), pe aceleași intrări, măști și ieșiri. Toate cele 103.737 de intrări au trecut, cu zero erori observate de valoare, fază sau curățare. Cele 408 semne HMR păstrate peste scanare s-au închis la retur. Simulatorul a verificat 6.488.645.613 perechi semn–intrare și 5.010.497.100 de contribuții binare ale amplitudinilor.

**PROJECTED.** Pentru 285 B la 880 Q rămân **120.380 T** întregi pentru formarea perechii, inversă și tot ce lipsește. Adunarea operațiilor de intrare deja izolate produce 281,439 B numai dacă operațiile lipsă sunt gratuite. Am construit complet o trecere intermediară, de la gradul 18 la 19. Înlocuind costul parțial cu cel măsurat, același model urcă la **314,974 B**, cu alte operații încă omise. Astfel varianta directă cu aceste module separate depășește ținta. Acest calcul nu stabilește o limită asupra altor implementări.

[Rezultate și bugete](RESULTS.json) · [Demonstrații](chair/DERIVATION.md) · [Controlul sumelor](chair/consolidate.py) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## Bugetele exacte la 880 Q

Folosim coeficientul de scor dedus din măsurătoarea arhivată a lui #76 la zero erori. Numerele de mai jos sunt plafoane întregi pentru un cost fix. Orice penalizare suplimentară sau un vârf global mai mare micșorează bugetul.

| Țintă PROJECTED | Plafon total T | Disponibil după 188.559 T | După operațiile izolate | După înlocuirea la 18→19 |
|---|---:|---:|---:|---:|
| Sub 280 B | 303.519 | 114.960 | −1.560 | −37.912 |
| Sub 285 B | 308.939 | 120.380 | +3.860 | −32.492 |
| Sub 290 B | 314.359 | 125.800 | +9.280 | −27.072 |

Ultimele două coloane sunt scenarii parțiale. Valoarea negativă reprezintă reducerea minimă necesară înainte de a plăti restul. La 889 Q, pentru sub 285 B încap 109.416 T în afara citirii. Dacă intrarea ar putea fi construită la 115.000 T inclusiv retur, la 880 Q ar rezulta aproximativ 280,04 B. Aceasta este o specificație de buget.

## Ce s-a construit efectiv

* **VERIFIED pe cuvinte.** [Produsul Y=UV](chair/product.py) absoarbe cele două resturi într-un singur sufix. La fiecare treaptă este suficientă jumătatea inferioară a unui rest. Inversa citește numai ieșirea. [Varianta cu diagonala unitate](chair/normalized_product.py) păstrează scara și jumătățile independente în 71 de cuvinte persistente. Ambele au refăcut toate cele 70 de momente pe 103.737 de intrări, inclusiv salturile impare. Amprenta perechii D*,P* este identică cu cea folosită de circuitul de ieșire. Temporarele, deciziile coerente și conversia finală din F,G în D*,P* nu au un cost fizic global.
* **VERIFIED pe porți, prima treaptă.** [De la momentele brute](receipts/first.json), 2.839 T la dus și 2.917 T la retur la 876 Q, inclusiv transformarea inițială liniară. Toate cele 18.050.238 de verificări HMR au trecut. Sunt 103.686 de pași simpli, două opriri și 49 de intrări pentru care deplasarea primei cifre nule trebuie urmată de tratamentul saltului. Circuitul acoperă operația elementară pe toate aceste intrări.
* **VERIFIED pe porți, 34 de tăieturi separate.** [Actualizarea F,G și a jumătății superioare](receipts/spine.json) a costat cumulat 50.486 T la dus și 60.278 T la retur la 876 Q. Fiecare tăietură a trecut pe 102.400 de probe ponderate. În aceste 110.764 T sunt incluse 65.484 T pentru continuanți și 45.280 T pentru actualizările superioare. Pivoții și cifrele inferioare sunt furnizate la intrarea fiecărei operații. Legăturile dintre operații nu sunt construite. La lungime doi lăsăm ambele cifre în porțiunea inferioară.
* **VERIFIED pe porți, o tăietură completă.** [18→19](receipts/whole18.json) primește doar F,G,Y, produce următoarea stare, aplică o probă de fază și reface toate registrele. Costă 19.661 T la dus și 19.949 T la retur la 876 Q. Au trecut toate cele 102.400 de probe ponderate și 539.750.400 de verificări HMR. Este un pas simplu pe întreg acest lot.
* **VERIFIED pe porți, reprezentare normalizată separată.** [Prima jumătate a pasului 18](receipts/lower.json) costă 6.930 T în ambele sensuri, față de 11.088 T cu produsele directe pe exact același port. Ambele folosesc 852 Q fără auxiliare suplimentare și fără HMR. Am verificat valorile, faza și returul pe 102.400 de intrări. Acest rezultat nu se scade din pasul complet în baza q.

## De unde vin cei 36.352 T lipsă la o singură treaptă

| Operații VERIFIED pentru 18→19 în baza q | T dus-întors |
|---|---:|
| Continuanți și actualizare superioară, incluse anterior | 3.258 |
| Prima înmulțire triunghiulară | 10.896 |
| Prima corecție prin pătrare | 5.720 |
| Produs și inversare pentru pivot | 1.452 |
| A doua corecție prin pătrare | 4.488 |
| Refacerea cifrei W₀ | 4.400 |
| A doua operație triunghiulară | 9.396 |
| Total | 39.610 |

În primul scenariu adunăm 188.559 + 5.756 + 110.764 = 305.079 T. În al doilea înlocuim o singură tăietură, deci 305.079 − 3.258 + 39.610 = 341.431 T. Ambele sunt **PROJECTED**. Trecerea la 285 B cere înlocuirea unei părți din operațiile deja tarifate și tratarea mai multor cifre împreună. Prima țintă este perechea de operații triunghiulare, care însumează 20.292 T în [implementarea directă](chair/whole18.py).

## Domeniul scanării

[Diagonala imediată](../free_width_arch_26/max_diag/REPORT.md) și [selecția coeficienților](../free_width_arch_26/chair/MASKS.md) au fost legate în același program. Economiile lor izolate se suprapun pe comenzile de salt. Am plătit 662 T în plus față de simpla lor adunare. Cele 128.286 de intrări structurale trec în [noul circuit](receipts/combined.json), la 880 Q. Sunt acoperite toate tiparele cu salturi de unu până la trei. Există [un contraexemplu cu 15](../free_width_arch_25/receipts/holdout.json) în orientarea nouă. [Solverul universal](../free_width_arch_26/max_all/REPORT.md) acoperă toate gradele la 889 Q și costă 168.022 T numai pentru nucleu. Nu am inclus acest preț în varianta de 880 Q.

## Două verificări suplimentare ale intrării

**VERIFIED, reproducere independentă.** [Gruparea primelor două trepte](max_pair/REPORT.md) a costat 12.185 T la 876 Q față de 15.715 T pentru același calcul descompus pe cifre. Toate cele 157.472.766 de verificări HMR au trecut. S-au testat fizic 103.653 de intrări, iar cele 84 rămase au trecut pe cuvinte. Pentru același început, totalul incomplet de 116.520 T conținea doar 8.928 T. Înlocuirea lui cu etapa completă adaugă 3.257 T. Diferența locală de 3.530 T dintre cele două implementări complete nu se poate scădea din 116.520 T.

**VERIFIED, reproducere independentă.** [Cele două proiecții la pasul 8](max_translate/REPORT.md) reduc costul de la 43.683 la 40.056 T la 879 Q, cu 546.344.421 de verificări HMR pe 103.651 intrări admise. Alte 86 trec pe cuvinte. Diagonalele aceleiași implementări pe toate treptele simple cer minimum 168.096 T, fără o limită generală pentru alte familii. [Recipisa perechii](max_pair/receipt.json) și [cea a proiecțiilor](max_translate/receipt.json) au fost reproduse octet cu octet.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, fără erori observate. Nu există un scor nou al întregului decodor. Nu s-au construit fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele și bugetele. `./replay.ps1 -Full` regenerează cele opt experimente. Pentru scanare utilizăm datele temporare generate de [R25](../free_width_arch_25/replay.ps1), cu amprenta verificată înainte de citire.
