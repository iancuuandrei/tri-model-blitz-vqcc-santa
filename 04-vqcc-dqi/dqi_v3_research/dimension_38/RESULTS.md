<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI R38 · Filtrul dimensional

**VERIFIED** Am eliminat respingerea automată după suma dimensiunilor în motorul R38. Pe cele **47.945 de ferestre identice** din comparația pereche, motorul a dat 45.713 excluderi locale și 2.232 de scurtări. A păstrat toate cele 602 scurtări R37. **Niciun rang global nu a scăzut. Economia demonstrată pe circuit este 0 T.**

**CERTIFIED** Reperul istoric [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md) este 306,231705418 B, Q = 889, media 325.266,923695 T/shot, cu 0 erori în 307.200 de probe oficiale. Diferența până la 300 B este 6,231705418 B. R38 nu a produs o nouă certificare. Cel mai mic număr de produse găsit rămâne 42 pentru mul12, 62 pentru wr12, 99 pentru mul24 și 166 pentru reprezentarea comună.

## Ce s-a comparat

**VERIFIED** R37 respingea o fereastră când suma celor două dimensiuni de intrare după alegerea orientării depășea 13. La sumă cel mult 13, produsul lor este cel mult 42, deci limita adițională de 63 nu cauza alte respingeri. R37 încerca uneori prefixe până la 10 termeni. O soluție pe prefix este o soluție pe fereastra completă după readăugarea termenilor neatinși. O excludere pe prefix nu este o excludere pe fereastra completă.

**VERIFIED** [Primul lot](results/parents.json) conține 77 de intrări de pornire, 4.500 de extrageri din stări ale generatorului R37 și 50 de scheme comune. Sunt 2.431 de formule diferite după eliminarea ordinii. Cele 50 de scheme comune au primit câte 23 de selecții pentru fiecare lungime. [Replica](results/newparents.json) are 3.862 de formule suplimentare, fără dubluri în raport cu primul lot, și nu conține reprezentări comune. Datele reproduc generatorul prin rulări seriale cu buget fix. Nu au fost salvați indicii ferestrelor istorice din noapte, deci acestea sunt eșantioane noi. Procentul istoric de 89,91% includea reîncercările pe prefixe.

**VERIFIED** [Tabelul agregat](results/metrics.json) și [graficul interactiv](results/coverage.html) disting schimbarea metodei de rezolvare de schimbarea selecției.

| Probe pereche | Ferestre | Scurtări R37 | Scurtări R38 | Excluderi R38 | Fără verdict R38 |
|---|---:|---:|---:|---:|---:|
| Lot 1 | 28.635 | 301 | 1.327 | 27.308 | 0 |
| Lot 2 | 19.310 | 301 | 905 | 18.405 | 0 |
| **Total** | **47.945** | **602** | **2.232** | **45.713** | **0** |

| Familie | Ferestre | Scurtări R37 | Scurtări R38 | Dintre care revin la rangul de referință |
|---|---:|---:|---:|---:|
| mul12 | 11.425 | 71 | 1.111 | 573 |
| wr12 | 20.810 | 524 | 818 | 237 |
| mul24 | 9.960 | 7 | 303 | 138 |
| Comună, 60 de biți de ieșire | 5.750 | 0 | 0 | 0 |

**VERIFIED** R37 a dat 3.300 de verdicte pe ferestre complete. Au rămas 44.645 de ferestre fără verdict. Dintre cele 42.800 respinse inițial după dimensiune, R37 a scurtat 343 prin prefixe. R38 a scurtat 1.609 și a exclus restul de 41.191. Cele 1.266 de scurtări suplimentare din această categorie apar pe 740 de identificatori de părinte. Pe toate dimensiunile, cele 1.630 de scurtări suplimentare apar pe 867 de identificatori. Identificatorii pot reprezenta aceeași formulă. Numai 948 din cele 2.232 de scurtări au revenit până la rangul de referință. Celelalte au rămas deasupra. Toate cele 38.910 selecții pornite de la rangul de referință au fost excluse local.

**VERIFIED** Timpii însumați pentru selecție și căutare au fost 22,223 s pentru R37 și 6,551 s pentru R38 pe aceste selecții. Sunt măsurători din rulări individuale, fără costul verificărilor ulterioare, sensibile la încărcarea mașinii. Nu sunt estimări de scor cuantic.

## Ce s-a schimbat matematic

**VERIFIED** Cei cinci agenți au executat GPT-6.3 Astra cu efort max. Contribuțiile au fost [decizia rapidă](fast/PROOF.md), [limitele de rang](bound/PROOF.md), [selecția](choose/README.md), [reconstrucția prin relații](deep/PROOF.md) și [auditul independent](review/REVIEW.md). Auditul a vizat prima versiune a metodei cu două direcții suplimentare. Am corectat ipoteza pentru nucleul deja complet, am separat cheile pentru replicare și am înregistrat toți indicii. Cheia pilot corelată 38101 a fost exclusă. Primele probe din audit nu acoperă extensiile ulterioare.

**VERIFIED** [Motorul](chair/pipeline.cpp) folosește rangurile matriciale reale ale celor trei moduri. Dacă d este rangul maxim, o reducere de la k la cel mult k−1 are loc pentru cel mult k−1−d direcții suplimentare. [Metoda pe clase](chair/PLANE.md) tratează explicit până la două. [Extensiile](chair/PROOF.md) tratează trei prin adăugarea unui produs reprezentativ, patru pe spații comprimate și cazurile rămase prin paritate, transformata Walsh și reconstrucție. În [interfața compusă](chair/rescue.h), lipsa unui certificat sau consumarea bugetului rămâne UNKNOWN.

**VERIFIED** În cele 59 de ferestre rămase după prima fază a comparației pereche, 22 au cedat la paritate și compatibilitatea coloanelor, 15 la proiecția urmată de lema de ordin patru, 12 prin excluderea reconstrucțiilor. Enumerarea pe patru dimensiuni a dat 6 scurtări, iar reconstrucția din ponderi alte 4. [Testul compus](results/cross.txt) a reprodus toate cele 59 de verdicte și a dat zero excluderi false pe 1.800 de controale pozitive, cu 854 de reconstrucții la buget mic. [Testul exhaustiv](results/exact_rank_check.txt) a confruntat ultima etapă cu rangurile minime calculate independent pentru toate cele 262.143 de tabele binare nenule 2×3×3. Tensorul nul a fost inclus în tabelul de distanțe.

## Selecție și reinserție

**VERIFIED** Cu [selectorul experimental](choose/choose.cpp) am obținut 6.781 de scurtări, 41.114 excluderi și 50 de ferestre fără verdict din 47.945 de selecții diferite de cele pereche. Etapa secundară a costat aproximativ 104,1 s însumate. Nu adunăm aceste câștiguri la cele de mai sus. Toate cele 50 de cazuri deschise pornesc peste rangul de referință, 49 în mul24 și unul în mul12. Cele 38.910 selecții pornite la rangul de referință au fost excluse și aici. Eșantioanele se pot suprapune.

**VERIFIED** [Pilotul cu reinserție](chair/pilot.py) a consumat câte 24.576 de selecții per variantă, cu același buget în pași. După o admitere diferită, părinții din pașii următori se pot schimba. Scurtările locale au fost 259 la control și 2.655 cu varianta mixtă. Arhiva pilotului a admis 167, respectiv 696 de candidați propuși de această operație. Dintre aceștia, 44 și respectiv 309 au egalat cele mai bune ranguri existente.

**VERIFIED** În [urmărirea celor 309 admiteri distincte](results/feedback.json), cele 6.180 de selecții noi reprezintă 6.172 de perechi distincte de părinte și mulțime de indici. Prima etapă a exclus 6.178. [Verificarea de paritate](results/basecheck.json) a exclus încă două. Cele 56 de formule mul12 de rang 42 din acest grup generează 56 de spații diferite de matrici de intrare. [Distanța minimă până la cele 12 spații inițiale](results/distances.json) a variat între 2 și 14. Limita R37 despre un singur spațiu fix nu se transferă automat la distanța față de banca întreagă.

## Extinderea la 15–18 produse

**VERIFIED** [Testul extins](results/wider.json) a acoperit cele 56 de admiteri mul12 și 12 scheme inițiale, fiecare la rang 42. Pe 600 de ferestre cu o scurtare construită, varianta extinsă a recuperat 452 și nu a exclus fals niciuna. În cele 1.632 de încercări reale nu a găsit nicio scurtare. Prima etapă a exclus 1.496, inclusiv toate cele 816 alese uniform. Din selecțiile concentrate pe relații au rămas 136 de cazuri, distribuite pe lungimi de la 15 la 18 în număr de 2, 6, 35 și 93.

**VERIFIED** Cele 1.496 de excluderi implică imposibilitatea scurtării pentru 1.271.850 de submulțimi de câte 14 produse, deduplicate după părinte și indici. Orice scurtare a unei submulțimi ar scurta și fereastra mai mare. Universul corespunzător celor 68 de părinți are 3.594.495.577.440 de asemenea submulțimi. Rezultatul este local și nu demonstrează optimalitatea rangului 42.

**VERIFIED** [Retestarea pe paritate](chair/frontier.py) a eliminat 126 dintre cele 136. O [implementare C++ independentă](chair/recheck18.cpp) a reconstruit rangurile secțiunilor și a reprodus toate cele 126 de excluderi. Totalul final este **1.622 din 1.632**. Aceste dovezi acoperă prin incluziune **1.569.434** de perechi de părinte și submulțime de 14 indici. [Rezultatul final](results/wider_final.json) descrie și cele zece cazuri neînchise, pe patru scheme, șase cazuri din banca de pornire și patru provenite din reinserție. Încercarea suplimentară de proiecție nu a dat un verdict asupra lor.

| Lungime | Ferestre | Excluderi locale | Deschise | Scurtări |
|---|---:|---:|---:|---:|
| 15 | 408 | 406 | 2 | 0 |
| 16 | 408 | 406 | 2 | 0 |
| 17 | 408 | 405 | 3 | 0 |
| 18 | 408 | 405 | 3 | 0 |

## Ce merită continuat

**VERIFIED** [Cele zece cazuri](results/open18.jsonl) au indici de la zero, coordonatele termenilor și amprenta formulei din [bancă](common/widebank.txt). Toate au intrările din spații de dimensiune opt sau nouă după eliminarea termenilor izolați. În nouă cazuri modul de ieșire admite o contracție de rang unu. Cele două ferestre de lungime 18 de pe părinții 4 și 5 au câte 18 termeni rămași și dimensiuni 9×9×10. Pentru ele, o rescriere în 17 produse ar reduce direct formula completă la 41.

**PROJECTED** Următorul experiment ar trebui să caute descompunerea pe cele două ferestre împreună cu restricții simultane din toate cele trei moduri. Pentru fiecare mod, o coloană propusă trebuie să fie compatibilă cu profilul de paritate și cu toate contracțiile în care ponderea atinge rangul. Apoi produsele trebuie asociate între moduri astfel încât suma să reconstruiască fiecare secțiune. Testele prezente de paritate pe ferestrele mari sunt condiții necesare separate. Faptul că o fereastră le trece nu constituie o estimare a șansei de succes.

**PROJECTED** [Recensământul R37](../meta_flip_37/results/expanded_census.json) are 3.331 de poziții mul12, 792 de poziții wr12 și 523 de poziții mul24. La Q = 889, erori zero și o economie taxată de un T per produs eliminat, un mul12 de rang 41 pe toate pozițiile ar proiecta 303,095642 B. La rang 40 proiecția este 299,959578 B. Scenariul simultan 37 / 60 / 96 ar proiecta 287,582906 B. Niciunul dintre aceste ranguri nu a fost atins în R38.

## Validare, limite și incidente

**VERIFIED** [Verificarea martorilor](results/witnesses.json) a folosit un oracol independent în bazele originale și acumulatorul CX/CCX din sursa #76. Prima etapă a verificat 6.293 de părinți distincți, 2.519 de formule distincte obținute prin scurtare și toate cele 863 de admiteri din cele două brațe ale pilotului. Martorii suplimentari au fost verificați în [agregare](chair/aggregate.py), cu aceleași teste de porți. În total au fost verificate 9.615 apariții de scurtări din control și cele două variante, inclusiv suprapuneri. Cele 45.166.464 de comparații de exponenți pe măștile elementare implică egalitatea semnelor pentru orice mască prin liniaritate. Operațiile aditive nu au HMR intern. Ținta cu biți inițiali arbitrari și intrările au fost restaurate la retur. Lățimile locale sunt 36 de fire pentru mul12, 48 pentru wr12 și 72 pentru mul24. Blocul comun are 108 coordonate virtuale. Nu a apărut o scurtare care să necesite transportul pe registrele fizice.

**VERIFIED** [Testul ponderat](results/weighted.json) a înlocuit un produs de la pivotul 7 în modelul aritmetic S1, cu câte un martor reprezentativ din fiecare familie standard. A comparat calea de 24 de biți cu rezultatele separate pe 12 biți și cu referința. Pe 102.400 de intrări au fost zero nepotriviri și zero singularități observate în convertor. S-au comparat 147 de perechi de valori pe probă, adică 15.052.800 de vizite. Este un test de interfață, fără o măsurare nouă a lățimii globale sau a scorului.

**VERIFIED** O execuție pentru al doilea lot experimental a depășit limita de timp. Agregarea a refuzat fișierul incomplet. După confirmarea închiderii procesului, am păstrat ieșirea parțială și am refăcut doar verificarea afectată, cu același buget de operații. [Reluarea](results/retry.json) a reprodus primii 4.115 octeți și s-a închis cu 96 de verdicte de etapă. La lărgirea la 18 termeni, compilatorul a semnalat comparații între contoare cu semn și fără semn în căutarea constructivă. Această parte revine cu UNKNOWN dacă nu reconstruiește o soluție. Excluderile provin din testele de rang și paritate.

**VERIFIED** Rulările de cercetare au folosit numai CPU, maximum două cozi seriale simultan, sub 400 MB RSS per proces în măsurătorile înregistrate. Sub încărcare ridicată am mutat procesele proprii pe câte un nucleu și am folosit prioritatea normală pentru testele extinse. Nu am repornit supravegherea R37. Cele 139 de elemente sigilate R37 au fost reconfirmate. Nu s-au emis circuite, nu s-a rulat verificatorul oficial, nu s-a făcut upload. [Instrucțiunile de reproducere](REPRODUCE.md) și [manifestul](EVIDENCE.sha256) identifică datele și pașii de verificare.
