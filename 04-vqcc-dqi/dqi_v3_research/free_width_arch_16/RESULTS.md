<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Sinteză în ordine directă și citirea amplitudinii inverse

**VERIFIED.** Pentru banda fără salturi am construit un circuit care extrage perechea de polinoame U,V în **65.484 T la 876 Q**, cu retur și verificarea fiecărui semn HMR. Din aceste polinoame obținem identitatea

    r Q(r) (UV)′(r) = 1/e(r)

pentru orice rădăcină adevărată nenulă r. Aici Q=X²+X+2048. Pe cele 3.178.965 de incidențe din lotul ponderat, relația a avut zero nepotriviri. Ar fi apărut 3.178.187 de valori greșite dacă foloseam direct partea stângă drept amplitudine.

**PROJECTED pentru celulele izolate de aici.** Citirea separată a produsului celor doi factori la fiecare punct costă prea mult. Celula concretă repetată de 4.095 de ori ar cere **434.070 T** numai pentru fază. Următoarea problemă este transformarea comună care evită inversarea pentru fiecare punct. Scorul complet rămâne necunoscut.

[Rezultate](RESULTS.json) · [Demonstrații](chair/DERIVATION.md) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Cele trei verificări

1. **VERIFIED pe porți, [sinteza](receipts/right.json).** La intrare avem 35 de cifre de 24 biți deja pregătite. Folosim toate zerourile de la sfârșit ca pași (F,G)↦(QG,F). Am eliminat cele două marcaje pe treaptă și am făcut primul ceas prin alegerea registrelor. Costul este de 27.846 T la dus și 37.638 T la retur. Pe 102.944 de probe, dintre care 102.400 ponderate, și 4.608 cazuri sintetice am verificat valoarea, faza, refacerea intrării și toate firele temporare. Față de [prima coloană](../free_width_arch_13/receipts/first_column.json) sunt cu 3.196 T și un qubit mai puțin, cu alt rezultat aritmetic. Nu scădem diferența dintr-un circuit care folosește prima coloană.
2. **VERIFIED pe cuvinte, [transformarea completă a perechii](receipts/reciprocal.json).** Pornim din momente și revenim la ele, fără lungime sau istoric furnizate inversei. Cele 103.732 de probe includ 14 istorice, 664 dirijate, 102.400 ponderate, 648 sintetice cu salturi și șase cazuri independente din testul precedent. Cele șase și 134 de cazuri dirijate necesită salturi care nu intră în circuitul de cifre simple. Din cele 102.400 de probe ponderate, 51.635 au completare de lungime impară. Selectarea locatorului între U și V rămâne de implementat fizic.
3. **VERIFIED pe porți, [faza izolată](receipts/cells.json).** Pe toate cele 3.178.965 de incidențe reale folosim o coordonată publică pe incident, repartizată între cele 12 posibilități. Adăugăm 131.072 de teste de selector pe variantă. Cu reciproca deja calculată, costul este 53 T la 881 Q și verificăm 95.991.073 de perechi semn–intrare. Cu doi factori costul este 106 T la 883 Q și verificăm 165.501.850 de perechi. Toate semnele, fazele și restaurările au trecut. Aceste măsurători încep cu evaluările furnizate în registre.

## Două contribuții Astra Max reproduse independent

**VERIFIED pe porți de la banda simplă.** [Citirea din produsul de prefixe](max_pullback/REPORT.md) conectează sinteza, calculul polinomului U, alegerea locatorului, scanarea tuturor punctelor și returul. Cele 107.038 de benzi, incluzând 102.400 de probe ponderate, au trecut verificările de valoare, fază și curățare. S-au verificat 13.786.815.514 perechi semn–intrare. Această metodă folosește un alt circuit de urmă care cere 39 T în plus față de cei 11 T ai selectorului. Prețul efectiv este **286.592 T la 1.101 Q**, incluzând 204.750 T la scanare. Pentru calculul produsului comprimat rămân vii 18 cuvinte suplimentare, inclusiv un cuvânt de completare. În comparația la aceeași intrare, costul T scade cu 20.405 față de traseul de 306.997 T la 889 Q, iar Q²T crește de la 242.626.176.037 la 347.407.108.992. Prețul scanării de 434.070 T din primul model nu se adună la acest circuit.

**VERIFIED pe cuvinte și pe deschiderea de două cifre.** [Conversia directă la perechea monică](max_directpair/REPORT.md) obține D*,A* fără o bandă intermediară. Varianta cu memorie suplimentară reface cele 103.732 de intrări pe cuvinte. Pentru primele două poziții, simularea fizică raportează 376 T la dus și 1.044 T la retur la 889 Q. Toate cele 44.397.296 de verificări HMR au trecut. **PROJECTED.** Pentru varianta cu prefix și coloană suplimentară, programul aritmetic fix cere 677.226 T. Nu este încadrat în lățimea globală. Nu putem combina acest rezultat monic cu citirea din produsul de prefixe fără un circuit între cele două interfețe.

Pentru ambele contribuții, fișierele `receipt.json` și `handoff.json` s-au reprodus octet cu octet în directoare izolate.

## Unde se aplică limita de grad

| Intrarea unei celule | Grad minim, VERIFIED | Minim condiționat T pe punct | T măsurat pe punct | Repetare fără partajare, PROJECTED |
|---|---:|---:|---:|---:|
| Un cuvânt cu reciproca | 23 | 21 | 53 | 217.035 T |
| Doi factori ai reciprocei | 34 | 32 | 106 | 434.070 T |

Limitele presupun o mască nenulă, un selector pe 12 biți și operanzi nenuli independenți. Demonstrația din [nota tehnică](chair/DERIVATION.md) permite orice prelungire la operanzi nuli. La 4.095 de celule independente rezultă minimum 85.995 T, respectiv 131.040 T. Aceste limite nu se aplică automat unei conversii comune, unui domeniu restrâns sau unui circuit care reutilizează rezultate între puncte.

**Lipsesc la nivel global** extragerea reversibilă din momente, executarea salturilor pe porți, o implementare în buget a citirii, contabilitatea clasică și calificarea. Cele trei teste locale și cele două contribuții au interfețe diferite. Costurile lor nu formează un scor.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, zero erori observate. Nu s-au construit fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele și costurile. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` regenerează și compară toate recipisele, iar `-Members` include contribuțiile marcate ca reproduse. Datele anterioare se citesc fără modificare. Toate simulările folosesc [garda CPU](guard.py).
