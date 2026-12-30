<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Citire directă cu un singur bit de paritate

**VERIFIED, de la banda simplă.** Circuitul la **1.095 Q și 283.644 T** realizează scanarea ponderată și revine la banda de 35 de cifre. Față de [varianta de 1.101 Q a studiului 16](../free_width_arch_16/max_pullback/REPORT.md), economia pe aceleași 107.038 de benzi este **6 qubiți și 2.948 T**. Nu avem o calificare integrală.

**PROJECTED.** Chiar înainte de extragere, la această lățime lipsesc 73.611,604 T până la 300 B. Dacă am coborî la 889 Q fără să creștem prețul în T, ar rămâne strict sub 35.003,858 T pentru întregul rest al circuitului la 300 B sau 19.071,465 T la 285 B. Reducerea la 889 Q rămâne o ipoteză.

[Program](chair/parity.py) · [Recipisă](receipts/parity.json) · [Rezultate](RESULTS.json) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Eliminarea conversiei finale

Fie q=X²+X+2048, m gradul locatorului D, h=35−m și u=h mod 2. Când citim cifrele simple în ordinea lor, un zero de la sfârșit transformă (F,P) în (qP,F). Două zerouri consecutive înmulțesc ambele componente prin q. Alegând F pentru u=0 și XP pentru u=1, obținem

    L = Xᵘ q^⌊h/2⌋ D.

În fiecare punct nenul al corpului de bază sunt nenule și X și q. Prin urmare L se anulează exact pe același suport ca XʰD. Evaluatorul comprimat se calculează înaintea conversiei și are aceeași valoare în ambele variante. Putem elimina cele 1.416 T în fiecare direcție pentru transformarea L↔XʰD. Am calculat separat coeficienții așteptați ai lui L din martorul XʰD și am comparat toate firele, inclusiv după scanare.

Am înlocuit registrul de șase biți pentru h cu paritatea testelor de zero ale celor 35 de cifre. Pe domeniul actual, toate aceste zerouri sunt terminale. La retur, [împărțirea extinsă cu valoarea zero](../free_width_arch_16/chair/right.py) reconstruiește cifrele fără să mai testeze h. Odată ales L, avem [L(0)=0]=u, fiindcă D nu are rădăcina zero. Această relație șterge paritatea înainte de produs și o reface la retur. Simularea nu folosește un grad furnizat din exterior.

| Etapă pe porți, VERIFIED | Dus T | Retur T |
|---|---:|---:|
| Paritatea zerourilor | 805 | 805 |
| Produsul în ordine directă | 27.846 | 37.638 |
| Alegerea locatorului | 432 | 432 |
| Ștergerea și refacerea parității | 11 | 11 |
| Produsul comprimat | 6.150 | 4.764 |
| Scanarea, executată o dată | 204.750 | 0 |
| **Total** | **239.994** | **43.650** |

Cele 2.948 T provin din conversia eliminată și simplificarea netă a controlului. La granița scanării rămân 1.068 de qubiți vii și 816 semne HMR amânate. Selectorul și calculul urmei ridică vârful la 1.095 Q. Cele 17 cuvinte suplimentare de informație păstrate pentru retur rămân principalul cost în lățime.

## Teste și domeniu

**VERIFIED.** Cele 107.038 de benzi includ 14 istorice, 530 dirijate cu cifre simple, 102.400 ponderate și 4.094 de martori de grad doi. În toate cele 4.095 de puncte s-au verificat selectorul și contribuția de fază. Măștile publice trec prin toate funcționalele nenule o dată. La cele 3.199.340 de incidențe ale suportului s-au verificat amplitudinile și valorile ponderate. Amprentele măștilor, fazei, suportului și evaluatorului coincid cu R16. Toate cele 13.471.053.414 perechi semn HMR–intrare au trecut, cu zero erori de retur sau curățare.

Sunt deschise obținerea benzii din momente, controlul coerent al salturilor, reducerea lățimii și calificarea integrală. Studiul pornește de la toate cele 35 de cifre pregătite. [R18](../free_width_arch_18/RESULTS.md) pornește la altă graniță, cu patru coeficienți inițiali și 31 de cifre pregătite. Câștigurile lor nu se adună.

## Două încercări de reducere a memoriei

**VERIFIED, pe cuvinte.** Am rerulat independent ambele programe Astra Max. Cele patru fișiere JSON de rezultate și predare coincid octet cu octet. Ambele au trecut pe cele 102.400 de probe ponderate, plus cazurile dirijate și de regresie proprii fiecărei metode.

* [Rescrierea celor 17 cuvinte](max_companion/REPORT.md) lasă 858 de biți logici la citire, cu gradul complet reținut. La retur, inversarea impune din nou calculul reziduurilor în implementarea testată. Limita de grad rațional 34 privește familia construită în raport.
* [Actualizarea de la gradul 16 la 20](max_defect/REPORT.md) folosește un singur determinant Hankel de ordin patru și cel mult trei corecții locale. Nu cere perechea intermediară de grad 18. Testul acoperă salturi impare până la 35.

**PROJECTED.** Prima rescriere ar costa 69.216 T pe traseul regulat fără inversări și control. A doua are o estimare de 382.110 T folosind inversa compusă. Aceste estimări au domenii diferite. Niciuna nu stabilește un nou vârf fizic sau un câștig față de traseul de mai sus.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale. Nu s-au construit fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, operațiile și amprentele. `./replay.ps1 -Full` regenerează în memorie și compară întreaga recipisă. Testele folosesc cele două cozi CPU comune.
