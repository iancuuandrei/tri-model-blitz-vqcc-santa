<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 5 · Selectoarele F₃₅…F₅ și transformarea H

**Verdict.** Am redus partea implementată a lanțului AB cu **3.828 T pe aceeași interfață ca în runda 4**. Avem și o referință care leagă H, toate selectoarele, extragerea, faza și returul. Costul ei exclude pragul de 290 B. Nu există un scor oficial nou.

**CERTIFIED, exclusiv arhiva.** [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne la 306,231705418 B, Q=889, 325.266,923695 T/shot, zero erori în 307.200 de probe oficiale. Nu am deschis binarul, emis KMB, rulat verificatorul sau făcut upload.

[Sinteza finală Astra](synthesis/SYNTHESIS_1.md) · [Rezultate structurate](RESULTS.json) · [Dovada de conectare](receipts/join.json) · [Reluare](replay.ps1) · [Amprente](RESEARCH.sha256)

## 1. Comparație la aceeași frontieră

**VERIFIED, porți parțiale.** La intrare în aritmetica AB, H furnizează primele 35 de momente și locatorul D. La gradele 35…9, se cere selectorului să adune pozițiile a,b prin XOR. La 7 și 5 se cer s=a+b și p=ab. F₃ este implementat integral. Prețurile de mai jos includ aritmetica, împachetarea și faza. Exclud atât H cât și apelurile de selecție la r≥5, cu inversele lor. Vârful local al operațiilor taxate este 876 de qubiți.

| Cod și domeniu | Dus T | Retur T | Fază T | Subtotal T |
|---|---:|---:|---:|---:|
| [R4 AB](../pair_council_04/receipts/q2chain.json) | 79.268 | 84.311 | 19.215 | 182.794 |
| [R5 AB compatibil, ambele conversii incluse](receipts/compatible_chain.json) | 79.580 | 80.171 | 19.215 | **178.966** |
| [R5 AB cu numărător livrat direct de H](receipts/numerator_chain.json) | 73.406 | 73.997 | 19.215 | **166.618** |

Primele două rânduri sunt comparabile direct. Dusul crește cu 312 T, returul scade cu 4.140 T. Asimetria de retur scade de la 5.043 la 591 T. Pentru SP, aceleași funcții la toate gradele r≥5 trec de la 184.614 la 180.450 T, o economie de 4.164 T. Ultimul rând mută condiția de intrare la H. Diferența de 16.176 T față de runda 4 include conversii evitate și nu se poate scădea din #76.

**Rezultatul matematic.** În locul momentelor curente, păstrăm numărătorul N al fracției Σ gₓw(x)/(X+x) împreună cu D. Alegem q=X²+sX+p și scriem D=qC, C=qE+R, N=qF+T. Dacă u,v sunt valorile extrase, γ=(bu+av)+(u+v)X. Atunci

    N′ = F + γ E + (u+v)R₁.

Astfel dispare reconstruirea succesivă a tuturor momentelor din cele două puncte. Formula funcționează inclusiv la două zerouri de umplere. [Demonstrație, ordine și plăți HMR](chair/NUMERATOR.md) · [Circuit](chair/numerator.py) · [Schimbarea reversibilă de bază cu 147 de produse](chair/triangular.py).

**VERIFIED, variante de compunere.** Egalitatea stărilor la fiecare frontieră permite să alegem interfața mai ieftină local. Dacă cerem același tip de selector la dus și la întoarcere rezultă 166.233 T pentru aritmetica directă. Dacă permitem tipuri diferite pe cele două sensuri, rezultă 165.798 T. Ambele sunt sume pe frontiere verificate. Costul selectorului depinde de alegere. [Pragurile exacte pentru fiecare apel](receipts/selector_budget.csv) sunt diferențele T_SP−T_AB. O alegere independentă nu se aplică automat unei implementări care păstrează istoric.

## 2. Un lanț de referință care leagă toate etapele

**VERIFIED, execuții locale.**

- [Astra a construit selectoarele](astra_selector/REPORT.md) cu un singur contor. La Q=876 costă 1.349.664 T pe sens. [Registrul](astra_selector/receipt.json) include 102.400 de probe din wₖ² și 154 dirijate. Cei 16 locatori și toate ieșirile au fost verificați din nou prin amprente. Costul este prea mare.
- [Neon F₅](../pair_council_04/neon_quintic/REPORT.md) livrează direct (s,p,C), la 9.945 T pe dus și 9.973 T la întoarcere. [Integrarea pe numărători](chair/quintic.py) costă 11.223 și 11.210 T **cu tot cu aritmetica nivelului**. Scoatem 1.278 și 1.363 T deja contabilizate. Adaosul net este 19.792 T, deoarece la întoarcere dispar trei produse. [Test complet la r=5](receipts/quintic.json) pentru ambele ponderări, inclusiv 154 de cazuri dirijate pe lângă lotul ponderat.
- [H de la Astra](astra_link/MATH.md) produce direct (N₁,D) fără conversia de 6.174 T pe sens. [L-am reluat](chair/linked_H.py) pe [102.400 de cazuri ponderate și 40 dirijate](receipts/linked_H.json) în ambele sensuri. Toate cele 70 de cuvinte au fost refăcute. Simularea lui H operează pe cuvinte. Nu avem o reluare binară completă a lui H.
- [Execuția comună](chair/council_chain.py) aplică H, cele 30 de apeluri Astra de la r=35 la r=7, F₅ Neon, F₃, împachetarea, faza și toate inversele. [Rezultat](receipts/council_chain.json) pe 128 de cazuri ponderate și 114 dirijate, fără selector clasic de rădăcini. Zero erori, inclusiv la plățile HMR executate. H rămâne la nivel de cuvinte. [Controlul lotului mare](chair/join.py) leagă testele componentelor prin amprente cu verificări independente. Cele două verificări au acoperiri diferite.

**VERIFIED, subtotal de referință fără H.** Plecăm de la 166.618 T, adăugăm 19.792 T pentru F₅ și 2.469.664 T pentru celelalte 30 de apeluri. Obținem 2.656.074 T.

**PROJECTED.** Programul de cuvinte al lui H ar mai cere 3.215.440 T pe sens, ceea ce ridică referința la 9.086.954 T. La Q=876 și zero erori, pragul de 290 B cere strict sub 317.236,4320781094 T. Referința este o verificare de compunere. Nu reprezintă un candidat pentru build. Niciuna dintre economiile de componente nu constituie o economie netă demonstrată față de #76.

## 3. Cercetare comună

**VERIFIED, domenii delimitate.**

- [H din două extensii](chair/ANCHORS.md) și [o singură inversă pentru două fluxuri](chair/CONFLUENT.md) dau formule fără divizori nuli la retur. Câte 102.400 de intrări ponderate și 388 dirijate, cu rang k și D canonic corect. Ecuația înainte rămâne Hankel de rang k. Aritmetica extinsă este clasică, fără sinteză reversibilă taxată. [Faza U](receipts/phaseU.json) și [faza N](receipts/phaseN.json) au fost executate din nou cu ponderile aferente fiecăreia, inclusiv toate măștile și restaurarea lor. Aceste măsurători nu acoperă ponderea distinctă a variantei cu o inversă.
- [Geometrie Gemini](gemini_geometry/REPORT.md) și [contor Astra](astra_selector/REPORT.md) dau împreună [sufixele în două ferestre diferite](chair/SUFFIX.md). Am testat toate cele 14 grade AB pe 102.400+154 de intrări. Ultimii trei biți ai ambelor poziții costă 109.696 T dus–întors dacă prefixele sunt deja disponibile. [Limitele de rang](chair/OBSTRUCTIONS.md) exclud emisia separată pe intervale de maximum șase etichete pentru AB direct. Pentru circuitul de sufix cu F₅ fixat, emisia directă pe fiecare prefix adaugă cel puțin 27.768 T, depășind deja pragul cu 6.637,568 T înainte de H și F₇.
- [Rezultatul spectral Gemini](gemini_spectral/REPORT.md) și [masca pe numărător](chair/PROJECTOR.md) permit testarea exactă a ferestrelor cu două puncte. T²N=TN funcționează în toate cazurile, inclusiv în cele 90.193 de probe ponderate unde T²≠T în inel. Dintre ferestrele cu cel puțin trei poziții, 31.520 au determinantul de două puncte nenul. Am verificat criteriul de anulare care le respinge. Este o identitate algebrică, fără cost reversibil demonstrat.
- [Sisteme integrabile și Hankel](gemini_hankel/REPORT.md) confirmă separat conversia de 147 de produse și dau o descompunere alternativă în 70 de cuvinte. [Selecția globală](../pair_council_04/neon_global/REPORT.md) oferă o conversie de 169 sau 175 de produse. Nu cumulăm alternativele. [Fuziunea Tellegen](gemini_fusion/REPORT.md) ar costa 200.226 T pe domeniul vechi după corecția suprapunerilor și livrează operații utile pentru împărțire cu 24 sau 30 de fire auxiliare.

## 4. O arhitectură nouă pentru selecție și H

**VERIFIED, algebră și stocare între niveluri.** [Arborele de fracții pe prefixe](chair/TREE.md) separă după câte un bit, de la cel mai semnificativ la cel mai puțin semnificativ. Toate zerourile de umplere merg în același copil. Astfel dispare singularitatea împărțirii de grade fixe din analiza anterioară. Pentru fiecare tăietură, numărătorii, locatorii, identitatea ramurilor și toate gradele lor se pot stoca în **851 de biți**. Folosim biții cunoscuți ai coeficientului subdominant și un cod prefix pentru repartizarea celor 35 de sloturi.

[Am executat](chair/tree.cpp) toate cele 12 scindări pe niveluri și returul, cu serializare și recitire la fiecare frontieră. [Rezultat](receipts/tree.json) pe 102.400 de probe din wₖ² și 154 dirijate, fără erori la perechi, codare sau restaurare. La Q=876 ar rămâne 25 de fire auxiliare între niveluri. Încă lipsesc un algoritm reversibil pentru despărțire, gestiunea registrelor cu lungimi variabile și costul conversiei în fază. **851 este lățimea unei reprezentări de date**, fără lățimea calculelor intermediare. Această cale înlocuiește selecția repetată Fᵣ. Nu îi atribuim un cost în T sau un scor.

**VERIFIED, legătura cu sinteza Astra.** Am conectat [codarea Witt](synthesis/SYNTHESIS_1.md) la o singură stare serializată la nivelul nouă. [Testul comun](receipts/tree_witt.json) obține toate cele 14 perechi de prefixe cerute de gradele AB din numărul de poziții al fiecărei ramuri. Din 1.433.600 de perechi pe lotul ponderat, 211.279 au prefixe identice. Zero erori, inclusiv pe încă 2.156 de perechi dirijate și la inversarea transferului. Codarea este reversibilă algebric. Un circuit pentru accesarea registrelor cu lungime variabilă rămâne deschis. [Reverificarea sintezei](receipts/recheck.json) reconciliază calculele Astra cu registrul actualizat.

## 5. Ce trebuie rezolvat

**PROJECTED.** Cu AB direct și F₅ fixat la prețul verificat, H, inversa sa și selectoarele F₃₅…F₇ în ambele sensuri împart mai puțin de 130.826,432078 T. Este necesară o stare comună care evită căutările repetate și normalizările pe sufixul complet. Condiția concretă pentru o propunere este să transforme (N,D) în (N′,C,b,v,a,u) și înapoi cu costul informației de selecție inclus o singură dată. Alternativa poate elimina H, caz în care trebuie să pornească din cele 70 de momente și să le restaureze.

## 6. Reproducere și limite

[Reluare PowerShell](replay.ps1) folosește un singur fir, fără GPU, și un plafon de memorie per proces. Opțiunea -CheckOnly verifică amprentele fără a executa experimente. Opțiunea -Quick folosește probe dirijate. Rularea integrală recalculează experimentele coordonatorului și revalidează rapoartele cercetătorilor folosite la compunere. Folosește PowerShell 7.5+, Python cu NumPy și psutil și compilatorul g++ MinGW. Este necesară păstrarea structurii de directoare a rundelor anterioare. [Cele 11 fișiere livrate târziu](LATE_R4.sha256) sunt fixate separat de [cele 55 de intrări inițiale](../pair_council_04/RESEARCH.sha256).

Loturile sunt locale. Nu cumulăm probele între variante. HMR verifică semnul pentru fiecare rezultat de măsurare implementat. Niciun subtotal nu include o funcție lipsă la preț zero într-un scor pretins. Un test local fără erori nu demonstrează zero erori pentru un circuit complet în concurs.
