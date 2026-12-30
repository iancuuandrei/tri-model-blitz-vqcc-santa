<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Calculul comun al numitorului, cofactorului și reziduului

**CERTIFIED** rămâne [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md), **306,231705418 B**, 889 Q, 325.266,923695 T taxate pe probă, 325.796 T statice, zero erori la 307.200 de probe oficiale. Nu am reluat certificarea și nu am creditat nicio economie globală.

**Decizie de cercetare.** Merită păstrată combinația dintre scările reciproce și arborele recursiv. Am verificat transformarea completă pe cuvinte și am construit pe porți primele trei avansuri pe ramura obișnuită. Pentru o implementare competitivă trebuie generată direct corecția sufixului din rândurile noi. Reconstrucția separată a coeficienților suprascriși consumă deja prea mult în modelul de 290 B. Nu există un circuit complet eligibil pentru build.

Am primit și am reprodus local toate cele opt contribuții, trei de la GPT-6.3 Astra Max și cinci de la Gemini 4 Neon Extra. Am verificat separat 19 experimente și calcule de sinteză. [Registrul rundei](COUNCIL.json) · [Date consolidate](RESULTS.json).

## 1. Ce am realizat

**VERIFIED, algebră și teste pe cuvinte.** Scările reciproce d=tD, q=Q/t, e=tE mută vechiul numitor în cofactorul următor prin reetichetare la un pas obișnuit. Rândul nou primește cofactorul vechi cu coeficient unu. Costul părții de grad mare scade în modelul de interpolare de la 867 la 459 de produse pe sens. O scară suplimentară de 12 biți rămâne vie. La 889 Q mai avem 37 de fire peste cele 852 de date, inclusiv pentru control.

Am generalizat împărțirile fixe la arbori binari ordonați. Programarea dinamică acoperă exact **35.357.670** de forme. Patru ating minimul de 257 de produse de transfer pe sens față de 403 în modelul comparabil cu blocuri fixe. Pentru arborele ales am executat ambele sensuri pe cele 102.400 de probe din distribuția wₖ², 14 cazuri istorice și 664 dirijate. Am comparat amprentele datelor, ale scării și ale ieșirilor cu recurența independentă. Zero diferențe. Nu se formează seria Fᵣ și nu se păstrează o listă de salturi pentru inversă.

**VERIFIED, circuit izolat.** Am conectat două pivoturi, operațiile asupra ambelor rânduri și transferul de două cuvinte la 18→19→20. În prima etapă am utilizat temporar cele 12 fire ale scării cunoscute pentru a păstra un operand necesar la transfer. Cele trei porturi de interes, la intrare, după primul avans și la ieșire, au aceleași amprente înainte și după optimizare.

| Comparație la aceleași porturi | T pe sens înainte | T pe sens după | Q după |
|---|---:|---:|---:|
| [Pivot cu normă refolosită](receipts/pivot_scale.json) | 168 | 147 | 889 |
| [Primul nod comun](receipts/fusion.json) | 2.724 | 2.601 | 889 |
| [Primele trei avansuri, aceeași ieșire](receipts/cascade.json) | 10.764 | 5.166 | 889 |
| [Puntea 18→23 din runda precedentă](astra_wires/REPORT.md) | 11.850 | 8.862 | 889 |

Acestea sunt comparații locale. Primul nod cuprinde deja operațiile de pivot și are alte porturi decât puntea 18→23. Nu adunăm economiile. La primul nod, 102.329 de probe ponderate active și 71 de probe dezactivate au trecut, împreună cu toate probele istorice și dirijate. Au fost verificate **59.372.928 de semne HMR pe intrări**, faza martor, valoarea și toate temporarele. Circuitul primește bitul de activare. Cele 71 de cazuri dezactivate au rămas intacte și trebuie rezolvate separat pe porți.

**Extindere pe porți.** După două avansuri, trebuie corectate pozițiile care vor fi consumate de al treilea. Am realizat două programe cu aceleași porturi și aceeași selecție. [Recalcularea pe patru cuvinte ocupate](chair/borrow.py) necesită 10.764 T pe sens. [Actualizarea imediată a patru poziții](chair/cascade.py) reduce prețul la **5.166 T pe sens**, cu 158.327.808 verificări HMR. Dintre probele ponderate, 102.293 sunt active și 107 sunt dezactivate. Nu taxăm selecția în aceste două teste.

[Derivare și limite](chair/RECIPROCAL.md) · [Arbore](chair/gauge_tree.py) · [Primul circuit](chair/connected.py) · [Operația comună](chair/fusion.py)

## 2. Ce înseamnă proiecția sub 290 B

**PROJECTED.** Pentru q=889 păstrăm în calcul cele 94.896 T ale frontului rămas și 132.891,804150 T ale conversiei și scanării. Partea înlocuită trebuie să coste sub 90.860,054 T la 300 B și sub 80.238,459 T la 290 B. Aceste plafoane acordă deja gratuit conversia Q→N de la ieșirea nouă.

| Variantă sau ipoteză | T dus–întors ale părții înlocuite | Scor global PROJECTED |
|---|---:|---:|
| Scări reciproce, împărțiri fixe | 92.016 | 301,088 B |
| Aceleași împărțiri, pivot cu normă refolosită | 91.302 | 300,416 B |
| Arbore recursiv, acces gratuit la operanzi | 79.038 | 288,870 B |
| Cu primul nod tarifat la valoarea măsurată | 79.260 | 289,079 B |
| Cu primele trei avansuri înlocuite prin circuitul de 5.166 T pe sens | 81.180 | **290,886 B** |
| Recuperare separată succesivă a prefixului consumat, arbore reoptimizat | cel puțin 80.684 | cel puțin 290,419 B |
| Recuperare separată succesivă și a divizorului necesar | cel puțin 81.500 | cel puțin 291,188 B |

Ultimele două rânduri sunt calcule condiționate de o arhitectură și de tarifele de bază specificate. Sunt scenarii diferite de substituirea primului nod. Nu reprezintă limite universale. La 289,079 B ar mai încăpea 978,459 T. După înlocuirea pe trei avansuri, depășirea este de 941,541 T față de 290 B. Nu avem implementarea pentru restul nodurilor la tariful de rang, accesul neliniar la date, selecția coerentă, realinierea ramurilor, păstrarea scării prin S3 și conversia finală. Numai trei produse suplimentare de câmp pe ordin recuperat ar duce deja modelul reoptimizat la 300,179 B.

**VERIFIED, limită de acces.** Pe 2.500 de intrări valide am verificat 136 de reuniuni de coeficienți care acoperă toate alegerile de sufix din arborii normali. Citirea afină simultană a unui prefix de patru sau mai multe cuvinte deja consumate și a stării de lucru necesită cel puțin 900 de fire. La 889 Q rămâne un singur arbore în această familie. Chiar cu lățime variabilă, minimul modelului care respectă această condiție ajunge la 319,325 B la 900 Q. [Dovezi de rang](receipts/tree_ranks.json) · [Acces succesiv](receipts/serial.json).

**PROJECTED după reoptimizare.** În [a doua optimizare a arborelui](receipts/retree.json) am folosit forma măsurată a porților pentru transferurile după un singur avans. Am taxat separat recuperarea coeficienților la transferurile mai lungi. Dacă folosim pași succesivi și pentru copiii stângi de două avansuri, rezultatul este **297,328 B**. Aceasta lasă sub 2.838,055 T pentru toate costurile neincluse până la 300 B. Extinderea aceleiași strategii la trei avansuri duce deja la **302,043 B** în această familie.

## 3. Piste complementare

- [Coeficienți amânați și evaluare ciclică](chair/DEFERRED.md). Am aplicat aceeași matrice celor două rânduri și am extras din ea numărătorul scurt care reface prefixul consumat. Am verificat inclusiv corecția ciclică din ieșire. Circuitul cu matrice furnizată ocupă 1.045 Q. Cu trei factori furnizați pentru un singur punct folosim 877 Q, dar toate cele nouă pachete simultane ar cere 1.173 Q.
- [Frontieră comună Astra](astra_blocks/REPORT.md). Am extins separat testul optimizat de la 8.870 la toate cele 103.078 de cazuri și am reprodus egalitatea inclusiv la întoarcere. Varianta favorabilă ajunge la 298,603 B. Taxarea separată a termenului de margine dă 307,460 B. [Reluarea integrală](receipts/twin.json).
- [Momente viitoare intacte](chair/raw.py). Algoritmul lucrează pe perechea cu scară și momentele inițiale încă neconsumate. Poate evita refacerea vechiului prefix printr-o corecție modulară. La 290 B avem cel mult 273 de produse pe sens pentru toate corecțiile, aproximativ 16 pe avans. Implementarea numerică directă depășește acest buget numai cu deplasările polinomiale. [Măsurători](receipts/raw.json).
- [Transpuse și HMR](neon_adjoints/REPORT.md). Partajarea unui singur argument nu garantează o economie de rang pentru ieșiri disjuncte. Rezultatul este restrâns la ipotezele bilineare demonstrate. Scările reciproce modifică însăși reprezentarea pe care o primește operația.
- [Ranguri și Winograd](neon_tensor/REPORT.md). Nucleul de 126 T la un punct primește inclusiv produsele din controale. Testul prin diferențiale privește identități raționale formale. Nu adoptăm afirmația de universalitate pentru toate circuitele binare. Pe corpul finit, xy și x⁴⁰⁹⁶y au aceleași valori, dar diferențialele mixte formale diferă. În plus, însumarea limitelor pe pași ar cere separarea costurilor între pași.
- [Convoluții](neon_convolution/REPORT.md). Un produs de mijloc la 18→23 cere 46 de produse în modelul generic analizat. Cele 26 de cazuri cu coliziune pentru coordonatele D,A,u,T privesc domeniul algebric al acelei reprezentări. Circuitul alternativ de 9.780 T pe sens la 883 Q are altă interfață decât puntea Astra.
- [Bézout](neon_bezout/REPORT.md). Primii nouă coeficienți neconstanți ai numitorului se pot înlocui reversibil cu cei ai reziduului adiacent. Împachetarea costă 2.016 T pe sens la 876 Q, iar operația de deschidere 1.386 T pe sens la 888 Q. Prețurile sunt ale unor componente distincte.
- [Alte coordonate](neon_coordinates/REPORT.md). Am comparat ieșirile pentru trei planuri de blocuri cu aceleași amprente. Proiecția de 287,136 B pentru forma cu transferuri matriciale presupune registre disponibile și tarife de rang. Varianta explicită cu scriere în loc depășește 350 B în modelul analizat.

## 4. Următoarea operație de construit

La un nod cu numitor vechi d, numitor nou a, prefix consumat H și sufix T, trebuie implementată direct acțiunea

    T ↔ (a T + ⌊a H/z^(2t)⌋)/d

pe traseul normal, împreună cu extensia la grade lipsă din [demonstrație](chair/RECIPROCAL.md). Prioritatea este calculul produsului de mijloc în timp ce se actualizează perechea și înainte ca sursele să fie suprascrise. O operație care produce simultan corecția și datele pentru rânduri poate evita debitul de recuperare separată. Testele cele mai utile sunt acum **18→21→22 și 28→31→32**, fiecare după trei avansuri. La un adaos egal peste costurile deja incluse, pragul de 300 B permite cel mult **709 T suplimentare pe intervenție și sens**, presupunând gratuit tot restul operațiilor lipsă. Aceasta ar însemna maximum 1.176 și 1.272 T pe sens pentru cele două transferuri. [Calcul și demonstrație](chair/RECIPROCAL.md).

**Primul candidat direct.** Am testat deja [o formulă care ocolește reconstrucția lui H](chair/direct3.py). Folosește numai cele două rânduri noi și două poziții din sufix. A dat zero erori la cele 102.293, respectiv 64.708 de activări ponderate, plus toate activările istorice și dirijate. Celelalte cazuri nu aparțin acestei ramuri. Prețul candidatului este încă prea ridicat. Ar cere 43+47=90 de produse pe sens. Planul permite cel mult **58 de produse în total pe sens** cu inverse și control gratuite. Prin înlocuirea celor două tarife, [acest candidat](receipts/direct3.json) ar duce la **302,506 B PROJECTED**. Ținta concretă este partajarea a cel puțin 32 de produse între calculul capetelor, al inversei și al proiecției.

## 5. Reproducere

În PowerShell 7, din directorul rundei, [replay.ps1](replay.ps1) cu `-CheckOnly` verifică [manifestul](RESEARCH.sha256), cele 84 de fișiere ale rundei anterioare și consistența măsurătorilor. `-Full` repetă experimentele coordonatorului. `-Members` adaugă predările marcate ca reproduse. Datele anterioare sunt accesate exclusiv în citire. Aceleași probe sunt reutilizate între experimente. Nu adunăm mărimile loturilor, măsurătorile HMR sau prețurile unor componente suprapuse.

Execuție CPU cu cel mult două calcule active și gardă de memorie per proces. [Licență](LICENSE) · [Atribuții](NOTICE). Fără KMB, verificator oficial sau upload.
