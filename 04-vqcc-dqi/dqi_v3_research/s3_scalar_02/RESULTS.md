<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · S3 scalar II pe interfața #76

**CERTIFIED** din [arhiva #76](../../dqi_astra76_grandfusion_q889/RESULTS.md), **306,231705418 B** la 889 Q, cu 325.266,923695 T taxate pe probă și zero erori observate pe 307.200 de probe oficiale, 512.000 native și 4.352 istorice. Nicio calificare nouă în acest studiu.

**VERIFIED** pe porți. Am redus conversia scalară cu **10.688 T**, de la [156.452 T](../s3_scalar_01/RESULTS.md) la **145.764 T** pe ipoteza salturilor de cel mult două grade. Reducerea este între prototipuri. Această variantă eșuează pe un caz dirijat cu salt de 13 grade. Varianta cu schimbarea coordonatelor și salt triplu a trecut toate cele 103.004 intrări admise după sinteză și încă 102.400 de intrări noi. Costă **173.904 T**. Ambele depășesc pragul de 86.900 T după două runde. Închid această arhitectură scalară la nivel de cercetare.

**PROJECTED** la 889 Q, cu restul etapelor și penalizarea de eroare menținute fixe, S3 trebuie să coste sub **82.307,698458 T** pentru 300 B, sub **71.686,103178 T** pentru 290 B și sub **66.375,305538 T** pentru 285 B. Referința S3 din arhivă are 88.959 T statice și 88.926,763743 T medii atribuite. Cifra externă de 82.789 T este o ipoteză fără registru comparabil disponibil.

[Agregare numerică](RESULTS.json) · [Demonstrații și ipoteze](chair/DERIVATION.md) · [Consiliu](COUNCIL.json) · [Verificare](chair/consolidate.py) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## Patru măsurători la aceeași frontieră

Toate costurile de mai jos sunt **VERIFIED** în simulator, pe 865 de fire de date și 24 auxiliare. Coloana de scanare însumează S3, o probă directă cu măști nenule la toate cele 4.026 de puncte și returul complet. Această probă costă 44.027 T și folosește 259 de relații de urmă. Nu o folosim ca medie taxată oficial. Deschiderea liniară pentru cele 69 de puncte omise este verificată [separat](../s3_scalar_01/receipts/fused_scan.json).

| Variantă | Dus T | Retur T | S3 total T | Cu scanare T | Perechi mască HMR–intrare cu scanare |
|---|---:|---:|---:|---:|---:|
| [Corecție la vârf și trei rânduri](receipts/scan.json) | 74.864 | 74.128 | 148.992 | 193.019 | 5.969.920.000 |
| [Plăți reordonate și grupare](receipts/delay_scan.json) | 74.032 | 72.560 | 146.592 | 190.619 | 5.965.004.800 |
| [Intrare și ieșire cu inversă comună](receipts/edge_scan.json) | 73.618 | 72.146 | **145.764** | 189.791 | 5.942.886.400 |
| [Coordonate noi și salt triplu](receipts/triple_scan.json) | 88.408 | 85.496 | 173.904 | 217.931 | 6.599.475.200 |

Pe lotul ponderat inițial de 102.400 de intrări, toate cele patru scanări au trecut cu aceeași amprentă a datelor, suportului și fazei, fără erori de valoare, fază ori restabilire. Au fost controlate 4.947.148.800 de contribuții binare ale amplitudinilor per scanare. Verificarea începe la D,N. Nu am convertit costul întregului circuit folosind aceste teste locale.

## Corectitudine

- [Primele trei variante](receipts/edge_controls.json) acoperă cele 409 salturi duble ponderate și 7.752 de teste sintetice. Un control care omite intenționat o plată este detectat. Pe cazul dirijat 496, varianta cea mai ieftină are o diferență HMR la poziția 253.
- [Translația fixă la 2 și inversarea condiționată](receipts/chart.json) au eliminat toate cele 320 de cazuri dirijate cu salt mai lung de două grade. Au apărut 413 pași dubli și un pas triplu pe lotul ponderat. [Circuitul pentru trei grade](receipts/triple.json) a trecut toate cele 102.400 de intrări ponderate, 14 istorice și 590 dirijate admise. Alte 74 de intrări dirijate au fost oprite în modelul anterior de S1.
- [Lotul nou](receipts/fresh.json), cu sămânța locală 0xD017BEEF, a trecut pe toate cele 102.400 de intrări, cu 3.180.348 de rădăcini verificate pe cuvinte și 2.476.851.200 de verificări HMR pe porți. S-au observat 403 pași dubli și zero salturi mai lungi după transformare. Pe acest lot am folosit o probă de fază în centrul S3.
- [Toate cele 19.513 tipare](receipts/patterns.json) de pași 1, 2 și 3 au trecut pe trei exemple fiecare. [Un contraexemplu sintetic de grad patru](receipts/limits.json) produce încă o diferență de semn. În afara domeniului declarat nu există o garanție de corectitudine.

## Ce s-a putut combina

**GPT‑6.3 Astra Max.** Am reprodus octet cu octet [baza mobilă](max_panel/REPORT.md). [Modelul combinat](receipts/combined.json) folosește cele 103.004 verificări algebrice ale lui Astra, [cele zece forme de produs](receipts/prefix.json) și [economia de 828 T](receipts/edge.json) verificată pe interfața scalară. Toate sumele din tabel sunt **PROJECTED**. Coloana a treia include numai două scalări independente la fiecare pas al centrului, pe ambele sensuri. Pregătirea completă a coeficienților, inversările, selecția, curățarea și încadrarea globală în 889 Q rămân nevalidate.

| Ipoteză de cost pentru factori | Centru gratuit | Cu 2.856 T pentru scalările centrale |
|---|---:|---:|
| Toți factorii gratuiți | 79.778 | 82.634 |
| Un T pe bit suplimentar, două treceri | 81.679 | 84.535 |
| 42 T pe cuvânt suplimentar, două treceri | 85.992 | 88.848 |
| Plus refacerea numitorului în celelalte două treceri | 88.570 | 91.426 |

În modelul direct de [146.592 T](receipts/budget.json), chiar dacă păstrăm numai transferurile, produsele superioare și transformarea triunghiulară, rămân 82.432 T. Aceste calcule descriu familiile tarifate. Nu exclud alte descompuneri.

**Gemini Neon Extra.** [Studiul ultimului nivel](neon_leaf/REPORT.md) a fost reprodus octet cu octet. Varianta cu rădăcina ρ ar economisi 554 T față de blocul de 4.664 T pe ramura regulată, dar are 43 de anulări de pivot în lotul ponderat. Varianta cu c liniar ar economisi 352 T din 2.594 pe ramura regulată, cu 28 de anulări. [Protecția nouă](chair/pole33.py) repară cele 28 de cazuri în 484 T la 889 Q. [Măsurarea](receipts/pole.json) dă 2.726 T, deci **132 T în plus** față de #76. [Testul suplimentar](receipts/stress.json) trece pe 102.400 de cazuri construite dinspre ieșire, inclusiv 25.600 de anulări forțate. Prețul anterior de 644 T pentru protecție era un reper de implementare. Pentru fișierul Neon, amprenta din predare folosește text cu LF, iar manifestul verifică exact octeții CRLF de pe disc.

## Interpolarea între patru niveluri în arhitectura originală

[Al doilea studiu Astra Max](max_pencil/REPORT.md) a fost reprodus independent octet cu octet. Au trecut pe cuvinte 103.004 intrări. **PROJECTED** pentru patru niveluri, 828 T de economie înainte de stocare. La 889 Q, în modelul agentului cu pachete separate, plafonul este 96 T înainte de plata fazelor.

Am testat o altă ordonare care [absoarbe corecția de urmă în produsul de la sursă](chair/TRANSPORT.md). **VERIFIED** la 889 Q pe 103.004 intrări, inclusiv 364 cu termeni superiori nuli, fără diferențe de valoare, fază ori restabilire. [Operația completă pe capete](receipts/echo.json) costă 23.964 T față de 9.648 T pentru interpolările #76. Am scos din comparație 471 T pentru refacerea și reintrarea sursei în test. Toate cele 24 de măști păstrate peste proba de fază se achită la retur. Omiterea trecerii care anulează datele vechi schimbă fiecare ieșire testată.

[Calculul rangurilor](receipts/response.json) arată un punct de pornire diferit. La fiecare frontieră admisă, cele 11 componente necesare au rang zece când variază datele pe un rând. Cele șase ieșiri au rang șase chiar dacă variază numai cele opt cuvinte ale sufixului. Acest rezultat justifică testarea unei transformări a sufixului în propriile registre. Nu implică o economie de porți.

## Reproducere și limite

Din directorul acestui raport, în PowerShell, `./replay.ps1 -CheckOnly` controlează manifestul și legăturile dintre rezultate. `./replay.ps1` adaugă probe scurte. `./replay.ps1 -Full` repetă testele coordonatorului, iar `./replay.ps1 -Members` adaugă reexecutarea rapoartelor deja validate. Programul folosește doar CPU. Nu s-au generat fișiere de concurs, nu s-a pornit verificatorul oficial și nu s-a făcut niciun upload.
