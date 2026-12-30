<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Eliminarea materializării seriei Fᵣ

**Verdict.** Putem trece direct de la (D,Q,E) la perechea dreaptă sau la locatorul părinte și putem reface intrarea fără a construi seria Fᵣ. Am demonstrat transformarea la nivel algebric și am realizat pe porți transferul primelor opt cuvinte dintre două blocuri. Lipsește circuitul complet. Niciun câștig net nu este validat pentru build.

**CERTIFIED** rămâne [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md) cu **306,231705418 B**, 889 Q, 325.266,923695 T taxate pe probă și 325.796 T statice. Arhiva raportează 0/307.200 oficial, 0/512.000 nativ și 0/4.352 la reluarea istorică. Aceste loturi nu se adună. Nu am repetat verificarea oficială. Pragul de 304,332 B este reperul public furnizat, fără verificare nouă a clasamentului.

## Rezultatul comun

**VERIFIED.** Au fost reproduse local toate cele opt contribuții din [registrul consiliului](COUNCIL.json), trei GPT-6.3 Astra Max și cinci Gemini 4 Neon Extra. [Comparația independentă](chair/bind_all.py) a reconstituit din momente locatorul normalizat și perechea dreaptă. Pentru fiecare contribuție am verificat amprentele disponibile după conversia la ordinea și completarea folosite de autor. [Amprentele coincid](receipts/bind_all.json). Niciun scor de componentă nu a fost cumulat cu altă variantă a aceleiași operații.

- **VERIFIED pe cuvinte.** Toate cele 102.400 de probe din distribuția wₖ², 14 cazuri istorice și 664 dirijate au trecut recurența coordonatorului în ambele sensuri, inclusiv cele 19 tăieturi posibile și salturi de grad până la 35. Dintre cele dirijate, 631 sunt comune, iar 33 sunt martori suplimentari. Avem 103.078 de cazuri în acest test. Rulările celorlalte metode reutilizează aceleași date.
- **VERIFIED pentru suprascriere.** Am păstrat reziduul vechi și am recodificat cele m poziții ale cofactorului. Starea intermediară ocupă exact 70 de cuvinte dacă dimensiunile ramurii sunt date. Decodarea folosește doar serii cu termen constant nenul. Am verificat cele șase blocuri cu praguri 23, 27, 30, 32, 34, 35 și inversa fără listă de salturi. [Demonstrație și algoritm](chair/ASSEMBLY.md) · [Test](chair/exchange.py) · [Date](receipts/exchange.json).
- **VERIFIED pe porți.** Pentru m=18, avans de cinci și E₀≠0, am calculat în loc primele opt cuvinte ale reziduului următor. Circuitul împrumută cinci cuvinte deja ocupate din D. Ele sunt restaurate la nivel de bit. Vârful local este **883 Q**, inclusiv datele și un bit furnizat pentru alegerea ramurii. Pe lotul ponderat am obținut 102.243 de activări și 157 de treceri identice. Acestea din urmă au altă tăietură, un salt la început sau un avans insuficient și necesită alte operații. [Circuit](chair/bridge.py) · [Numărători](receipts/bridge.json).

| Circuit izolat, VERIFIED | T dus | T întors | Vârf local | Verificări ale semnelor HMR |
|---|---:|---:|---:|---:|
| [Citirea lui A₁…A₉](receipts/opening.json) | 2.202 | 2.202 | 883 Q | 113.798.112 |
| [Actualizarea a opt cuvinte, inclusiv operațiile de citire](receipts/bridge.json) | 11.850 | 11.850 | 883 Q | 564.042.816 |
| [Două celule de ordin doi urmate de continuarea pe cuvinte](receipts/two.json) | 6.062 | 6.062 | 889 Q | 231.719.344 |
| [Intrare de ordin doi și ștergerea etichetei](receipts/hybrid.json) | 1.164 | 1.164 | 884 Q | 65.969.920 |

Sunt experimente distincte. Prima linie este inclusă în metoda celei de-a doua. Ultimele linii testează intrări alternative. Fiecare număr HMR reprezintă perechi semn–intrare. Am verificat și valoarea, faza externă și resetarea tuturor temporarelor testate. Etapele pe cuvinte din afara circuitelor nu au preț sau verificări de fază. Vârful global al unei implementări noi rămâne necunoscut.

## Ce ar costa întregul circuit

**PROJECTED.** Comparația păstrează la 889 Q un front parțial de 94.896 T și 132.891,804150 T pentru S3 și scanare. Pentru un solver care livrează direct părintele, plafonul strict rămas este de 90.860,054 T la 300 B și 80.238,459 T la 290 B. Am acordat gratuit conversia cofactorului final în numărătorul cerut de S3. Modelul și toate omisiunile sunt explicate în [analiză](chair/ASSEMBLY.md).

| Ipoteză, PROJECTED | T pentru partea înlocuită, ambele sensuri | Scor total la 889 Q |
|---|---:|---:|
| Tarife separate, omitere gratuită a pașilor în funcție de date | 80.259,565 | 290,020 B |
| Același model, introducând transferul fizic de opt cuvinte | 96.819,257 | 305,610 B |
| Tarife separate, traseu normal complet | 102.228 | 310,703 B |
| Traseu normal complet cu transferul fizic de opt cuvinte | 118.788 | 326,294 B |

Proiecția de 290,020 B presupune acces gratuit la operanzi suprascriși și salturi condiționale gratuite. Citirea simultană prin aplicații afine a tuturor operanzilor primului bloc ar cere cel puțin 1.176 de fire. Noua reprezentare depășește această obiecție la nivel de stare printr-o citire neliniară. Această citire are un cost real. La introducerea circuitului scădem integral prețul atribuit primului transfer înainte de a adăuga cele 23.700 T măsurate. Acordăm gratuit celelalte 16 cuvinte pe calea normală. [Contabilitate](receipts/reprice.json).

**VERIFIED, enumerarea modelului.** Am cercetat toate cele 65.536 de partiții fixe ale traseului normal și 262 de lățimi între 889 și 1.150. Chiar cu un transfer la alegere gratuit, optimul este **303,981 B PROJECTED**. Modelul coboară sub 300 B abia cu două gratuități și sub 290 B cu șase. Acestea sunt scenarii ipotetice. [Enumerare](chair/frontier.py) · [Rezultate](receipts/frontier.json).

**Decizie.** Păstrăm #76. Pentru următoarea variantă, merită construită împreună actualizarea celor doi polinomi și a reziduului, astfel încât să reutilizeze aceleași produse. Reducerea unui singur transfer nu ajunge în modelul actual. Pe traseul normal lipsesc cel puțin 136 de produse de câmp pe sens la 300 B și 262 la 290 B la tariful simetric de 42 T. În plus trebuie plătite operațiile încă absente.

## Dovezi și reproducere

- [Deducția recurențelor directe și a capetelor de circuit](chair/DERIVARE.md) · [Sinteza consiliului, demonstrația recodificării și analiza costurilor](chair/ASSEMBLY.md).
- [Rezultate structurate](RESULTS.json) · [17 experimente și datele lor](receipts/) · [Registru cu concluziile fiecărei contribuții](COUNCIL.json) · [Manifest](RESEARCH.sha256) · [Licență](LICENSE) · [Atribuții](NOTICE).
- În PowerShell 7, din directorul rundei, [replay.ps1](replay.ps1) cu `-CheckOnly` verifică manifestul, cele 91 de fișiere ale rundei anterioare și consistența măsurătorilor. `-Full` repetă experimentele coordonatorului, iar `-Members` le repetă și pe cele ale consiliului. Datele de intrare și codul de referință din rundele anterioare rămân doar în citire. Timpii de execuție și memoria pot varia.
- Execuție CPU cu cel mult două calcule active, limite de memorie aplicate prin [guard.py](guard.py). Niciun KMB deschis sau emis în rundă. Nu s-au rulat verificările oficiale și nu s-a făcut niciun upload.
