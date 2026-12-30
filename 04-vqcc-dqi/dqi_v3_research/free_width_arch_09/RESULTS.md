<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · De la perechi de coeficienți la ponderile pentru scanare

**VERIFIED, subtotal de porți.** Pentru varianta cu pași inițiali goi și cele două sisteme în coordonate de serie, operațiile măsurate costă împreună **118.947 T dus și întors**. Primii 100.899 T formează un circuit continuu de la banda de coeficienți până la numărător și numitor. Restul de 18.048 T măsoară două segmente separate de o transformare care există deocamdată pe cuvinte.

**PROJECTED.** Pentru un scor sub 285 B la 889 Q, cu același factor de eroare și aceeași taxă medie Chien ca referința, toate operațiile lipsă trebuie să coste **sub 139.803,425 T**. Nu există un scor nou al întregului circuit. Sunt deschise pregătirea benzii din momente, rezolvarea comună de ordin 17 și salturile lungi pe porți. Mai trebuie revalidate scanarea, faza completă, biții clasici și lățimea globală.

[Snapshot verificabil](RESULTS.json) · [Dovezi](receipts) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## Măsurători la aceeași limită de lățime

| Interval VERIFIED | Dus T | Retur T | Vârf Q | Intrări de referință |
|---|---:|---:|---:|---:|
| [Bandă → D și cofactor](receipts/bridge35.json) | 37.550 | 56.480 | 889 | 102.469 |
| [Bandă → D și numărător, rotație](receipts/direct35.json) | 46.068 | 64.998 | 889 | 102.469 |
| [Bandă → D și numărător, factor comun](receipts/idle35.json) | 41.309 | 59.590 | 889 | 102.469 |
| [Pregătire duală](receipts/dual_frame35.json) | 858 | 858 | 876 | 103.078 |
| [Ieșire duală](receipts/dual_frame35.json) | 8.166 | 8.166 | 876 | 103.078 |

Primele trei rânduri sunt alternative. Numai ultimele două se adaugă la al treilea în subtotalul ales. Rezolvarea centrală și pregătirea benzii nu au primit cost zero. Costurile lor sunt necunoscute. Unitatea T este o poartă CCX sau CCZ în simulatorul local.

**VERIFIED, acoperire.** În cele 102.469 de intrări ale sintezei intră toate cele 102.400 de probe din distribuția wₖ², 14 cazuri istorice de cercetare și 55 din cele 664 de cazuri dirijate. Am observat 731 de salturi de două grade în lotul ponderat. Celelalte 609 cazuri dirijate cer salturi mai lungi. Ele trec pe cuvinte, iar etapele terminale izolate le primesc direct. Traseul fizic dintre bandă și numărător nu le acoperă încă.

În [varianta cu factor comun](chair/idle35.py) s-au verificat individual 2.149.389.744 perechi semn HMR–intrare și s-a păstrat o fază de control între dus și întors. Au fost zero erori de valoare, de fază sau de curățare. Un lot separat de 1.296 de cazuri sintetice include opriri, salturi, segmente goale și coeficienți de închidere nuli. Faza de control verifică reversibilitatea, iar calificarea oficială rămâne separată.

## Cum se leagă calculele

1. [Reflexii](chair/REFLECTION.md) și [fracții pe momente brute](chair/RECIPROCAL.md). Patru calcule independente verifică ieșirea normalizată și refacerea momentelor. Schimbarea de variabilă se poate elimina din implementare. Fracția simplă cere 1.489 de salturi de lungime trei în 1.484 de exemple ponderate. Pe aceeași bandă simplă, costul sintezei se reduce de la 147.342 la 126.708 T prin plata semnelor la retur. Acest test separat nu intră în suma de mai sus.
2. [Programul în 35 de pași](chair/PAIRED.md). Pentru aceeași bandă de perechi și aceleași porturi, [martorul simetric](receipts/paired_gates.json) costă 108.968 T, iar [interpolarea comună la dus](receipts/carry35.json) costă 90.753 T. Diferența locală este 18.215 T. [Orientarea](receipts/entry35.json) adaugă 3.277 T pentru ieșirea cu cofactor. Aceste etape sunt deja incluse în primul rând.
3. [Ordinea inversată](chair/REVERSAL.md) înlocuiește cofactorul cu numărătorul. Testul algebric verifică FS=p la toate cele 70 de poziții și VP=1 modulo locator. Am eliminat rotația dependentă de grad folosind ceasuri inițiale goale. Returul include un test al activității vechi pentru a distinge un ceas gol urmat de o pereche nenulă de un salt.
4. [Prima ieșire ponderată](chair/TERMINAL.md) izolează un sistem cu două părți drepte și un modul de grad 17. Funcționează inclusiv cu factorul comun de la zero. Etapele exterioare costă 38.204 T în ambele sensuri și lasă 31 Q pentru operația centrală.
5. [Coordonatele de serie](chair/DUAL.md) dau același K pe toate cele 103.078 de exemple și refac P exact. Noul nucleu are 37 Q disponibili și nu are nevoie de un grad furnizat. Sunt 1.563.388 de coborâri de un grad și 356 de două grade în lotul ponderat. Etapele exterioare costă 18.048 T. Cele două variante au operații centrale diferite.

[Proiecția pe patru cuvinte](chair/PROJECTION.md) este o altă arhitectură. Subtotalul ei de 120.024 T omite 52 de treceri de reprezentare și două conversii terminale. Nu se cumulează cu arhitectura de mai sus.

## Praguri

| Țintă PROJECTED | Limită T/shot la 889 Q | Buget strict pentru toate costurile lipsă |
|---|---:|---:|
| 300 B | 318.647,858 | 155.735,818 |
| 290 B | 308.026,263 | 145.114,223 |
| 285 B | 302.715,465 | 139.803,425 |
| 280 B | 297.404,668 | 134.492,627 |
| 275 B | 292.093,870 | 129.181,830 |

S-a scăzut din fiecare limită suma de 118.947 T și valoarea medie Chien de 43.965,040407 T, reconstruită din referință. Calculele cu precizie completă sunt în [RESULTS.json](RESULTS.json). Un nou program poate schimba și costul scanării. Nu se scade niciuna dintre reducerile locale din scorul certificat.

**CERTIFIED, exclusiv arhiva [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q și 325.266,923695 T taxate pe probă, fără erori la 307.200 de probe oficiale. Nu s-au produs fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a făcut niciun upload.

## Reproducere

În PowerShell, din acest director, execută `./replay.ps1 -CheckOnly` pentru amprente și identități între recipise. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` recalculează seriile și circuitele în ordinea dependențelor, cu verificare exactă a rezultatelor. `-Members` include și lucrările din cheia replayed. Tablourile intermediare din tmp sunt regenerate din intrările interne și validate prin SHA-256. Testele folosesc exclusiv CPU. Directorul păstrează licența Apache-2.0.
