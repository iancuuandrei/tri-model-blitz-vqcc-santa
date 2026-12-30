<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · R36 · Inversare cu plata fazei la reapariția normei

**VERIFIED · decizia rundei.** Cele două variante au economisit peste 656 T medii pe probă. Ambele au câte o eroare de valoare în cele trei serii oficiale. Niciuna nu trece pragul local de zero erori. Nu există un rezultat sub 300 B. Cele patru erori native distincte au explicații și corecții în modelul algebric. Implementarea completă a corecțiilor este încă deschisă.

**CERTIFIED · reperul #76** a obținut 306,231705418 B, la 889 de qubiți și 325.266,923695 T taxate pe probă. A trecut 307.200 de probe oficiale, 512.000 native și 4.352 istorice. Cele trei serii oficiale se suprapun cu trei dintre seriile native.

**VERIFIED · înainte de scrierea circuitului**, generatorul complet a scăzut de la 326.113 la 325.449 T brute, la exact 889 de qubiți. Toate cele 195 de poziții ale vechii inverse înguste au fost identificate în ordine. 166 au trecut la 15 T, iar 29 păstrează 19 T. Schimbarea de 664 T a fost verificată în [contabilitatea generatorului](receipts/gate.json).

**PROJECTED · înainte de măsurare**, iau o rezervă de 2 T pentru cache și 7,5 T în medie pentru reconstrucția normei în 32 de locuri, inclusiv la masca nulă. Rezultă o economie de 654,5 T pe probă și un scor de 305,615508 B la zero erori. Chiar și la acest scor, mai sunt necesare aproximativ 5.965 T pe probă pentru 300 B și 16.587 pentru 290 B. Proiecția a autorizat trecerea la construcție după testele izolate.

## Calificarea candidaților

**VERIFIED, construcție.** Cele două compilări independente din fiecare arhivă dau binare identice. Ambele variante au 889 de qubiți, 325.132 T statice, 97.517 biți clasici, index maxim 97.516, zero porți Z_POW, 70 de registre S și 4.095 de registre E disjuncte. Față de cele 325.796 T statice din #76 economia finală este 664 T.

| VERIFIED pe CPU | R36b | R36c |
|---|---:|---:|
| Dimensiunea binarului | 574.348.131 octeți de circuit | 578.396.511 octeți de circuit |
| T medii native pe 512.000 de probe | 324.610,241086 | 324.610,265971 |
| Erori de valoare native | 3 | 1 |
| Erori de fază native | 0 | 0 |
| Scor mediu nativ | 306,413807322 B | 305,894191229 B |
| Erori pe 4.352 de probe istorice | 0 | 0 |
| [Regresii noi](cmain/receipts/regressions36.json) | 3 pe 768 de probe | 0 pe 768 de probe |
| Decizie la pragul zero | Respins | Respins |

- [R36b](candidate/receipts/008850d0c956783f/engine.json) are SHA-256 `008850d0c956783fd75f2e49139374c094eb0bb39a4e4b2af2514bbcc81e6188`. [R36c](cmain/receipts/e1dee6e5f47112a9/engine.json) are SHA-256 `e1dee6e5f47112a9eb34622db29539762e7cae6262f204e18aeed663eeef5b86`.
- [Schimbarea publică de coordonate](chair/CHART.md) transformă simultan cele 70 de cuvinte și măștile duale printr-un automorfism. Exponentul este ales printr-o regulă publică asupra locurilor de interpolare. Testul rezolvă cele trei cazuri R36b, dar păstrează masa mulțimii excepționale sub distribuția simetrică. Fiecare binar are alte probe, generate din propria amprentă. Trecerea de la trei erori la una nu demonstrează o rată mai mică.

### Comparația oficială

**VERIFIED.** Cele trei serii oficiale se suprapun cu primele trei serii native ale aceluiași circuit. Nu adun aceste volume. Pentru fiecare valoare și fiecare serie, [reconcilierea](RECONCILE.json) compară toate câmpurile comune, inclusiv cele 17 contoare de operații, lățimea, adâncimea de reacție, identificatorul și scorul. Media taxată este suma numărului de CCX, CCZ și CSWAP împărțită la numărul de probe. Statutul PASS al programului oficial permite o eroare rară. Criteriul local de zero erori respinge ambele rezultate.

| Rezultat pe trei serii | #76 CERTIFIED | [R36b VERIFIED](QUALIFICATION.json) | [R36c VERIFIED](QUALIFICATION_C.json) |
|---|---:|---:|---:|
| Scor mediu | 306,231705418 B | 306,081245851 B | 306,081361065 B |
| T medii pe probă | 325.266,923695 | 324.610,172155 | 324.610,294320 |
| Reducere medie față de #76 | — | 656,751540 T | 656,629375 T |
| Erori de valoare pe 307.200 de probe | 0 | 1 | 1 |
| Erori de fază | 0 | 0 | 0 |

**PROJECTED.** Pentru varianta R36c, cu aceleași T medii și fără erori observate, scorul ar fi 305,613503201 B. La 889 de qubiți diferențele până la praguri sunt de 5.962,435910 T pe probă pentru 300 B și de 16.584,031191 pentru 290 B. Acesta este un calcul condiționat. Numerele nu sunt rezultate obținute de corecția algebrică.

**Execuție.** Am folosit CPU, WSL și două procese de verificare, cu CUDA ascunsă. La proba inițială fără serializare, alocatorul moștenit din #76 avea drept destinație temporară anonimă `/var/tmp` din WSL. Nu pot confirma dacă a creat efectiv fișiere acolo. Pentru R36b și R36c am limitat alocările temporare proprii la directorul de pe D. Programul Google și biblioteca de simulare au fost verificate prin SHA-256. Nu le-am modificat. În timpul construcției sistemul de fișiere WSL a pierdut temporar accesul la discul D. Am diagnosticat incidentul într-un spațiu privat de montare, creat cu drepturi root și coborât la utilizatorul obișnuit înainte de accesul la proiect. Construcțiile au continuat prin accesul normal la D. Un caracter de sfârșit de linie Windows a împiedicat prima salvare a raportului istoric R36c. Raportul final provine din repetarea completă a testului cu lansatorul corectat.

În încercarea cu alocare standard, procesul verificatorului s-a blocat la limita de 3 GiB. Am oprit numai procese DQI proprii, după verificarea PID-urilor. Lansările finalizate folosesc [alocatorul local](chair/large36.sh) pentru a păstra pe disc doar blocurile de cel puțin 768 MiB. Vârfurile măsurate au fost 2,875267 GiB la R36b și 2,875317 GiB la R36c. Încercările întrerupte nu intră în scoruri. Nu am repornit WSL și nu am făcut upload.

**Arhivare.** Am reprodus cele 43 de experimente și am verificat fișierele celor cinci contribuții inițiale. Am rectificat afișarea maximului din jurnalul căutării asimetrice și am reprodus încă o dată același recensământ. Am reverificat pe Windows toate cele cinci fișiere din manifestul SHA-256 al reperului #76, inclusiv binarul. [Manifestul local](RESEARCH.sha256) identifică datele incluse în pachetul de cercetare. [Programul de împachetare](chair/bundle36.py) recitește fiecare membru și compară suma de control. Pachetul păstrează ambele arhive sursă, scripturile, rapoartele și probele de calificare. Nu include fișierele de circuit, mediul WSL, seturile de date de intrare și dependențele rundelor anterioare. Reproducerea completă folosește workspace-ul original.

## Rezultate suplimentare, în afara binarelor

**VERIFIED.** [Recuperarea pivoților singulari](chair/PIVOTS.md) a refăcut toate cele 16.380 de amplitudini și fazele celor patru intrări ratate de R36b și R36c. La testele cu intrări construite, noua orientare a refăcut toate cele 4.224 de capete, iar folosirea orientării vechi a eșuat pe 128 din 128 de cazuri. Testul conversiei în ambele sensuri a trecut pe 103.208 intrări. Două intrări dirijate cu toate momentele nule sunt contabilizate separat la primul nod. Pe 103.206 intrări, varianta de retur a verificat semnele HMR ale inverselor locale și refacerea măștilor de capăt după propagare. Schimburile controlate ar adăuga 14.592 T numai în S2. Nu am trecut la o construcție completă.

**VERIFIED.** [O pereche de intrări valide](chair/ENCODING.md) cere orientări opuse, deși toate cele 70 de cuvinte și întregul registru auxiliar coincid dacă se elimină bitul. Recodarea prin valoarea lipsă a transformării fracționare a recuperat orientarea, valoarea și derivata în 1.651.360 de vizite. Nu am încă un program de porți care calculează această recodare la costul necesar.

**VERIFIED.** [Demonstrația pentru ordinul 13](chair/ORBITS.md) exclude cel mult 41 de produse binare atunci când două orbite complete ale aceleiași acțiuni sunt deja prezente. Testul cu 52 de produse pentru perechea de ieșiri nu reușește sub simetriile suplimentare din studiu. Rămâne deschis cazul general.

**VERIFIED, analiză suplimentară.** [Al doilea consiliu](chair/FOLLOWUP.md) și [registrul celor patru modele executate](FOLLOWUP.json) completează studiul inițial. Cele 6.209.895 de triplete de orbite lungi ale ridicării la pătrat nu admit o completare cu cinci produse biliniare. În familia simetrică stabilă, minimul exact este 45. Am testat și o implementare mai ieftină a corecției de orientare, bazată pe reziduuri. **PROJECTED** cu bitul de control disponibil, schimbarea locală scade suprataxa de la 14.592 la 3.312 T. Rămâne un cost suplimentar, cu vârf local 890 dacă se păstrează selectorul separat.

[Simetria la puterea a patra](chair/LIFTS.md) lasă mai multă libertate. **VERIFIED** în cele două familii descrise, nici 181.723.476 de completări simetrice, nici 1.250.823.488 de completări care permit controale diferite nu dau 39 de porți. Familiile se suprapun. Cazul asimetric păstrează proiecții egale în subcorp și ponderi de ieșire legate prin acțiune.

## Schimbarea concretă

În locul unei inverse construite printr-un turn de norme, am căutat orbite de câte trei produse binare. Pentru anumite poziții, cuvântul de intrare C apare din nou în circuit. Am folosit acea apariție pentru a anula fazele măsurătorilor de mai devreme, prin termeni de grad doi în C. Calculatorul păstrează șapte biți clasici pe grup. Ultimul bit este plătit înainte de eliberarea grupului. Nu este necesar un registru cuantic suplimentar pentru faze.

| Parte a generatorului | Apeluri înlocuite VERIFIED | Economie brută VERIFIED |
|---|---:|---:|
| Extragere | 30 | 120 T |
| Conversie | 24 | 96 T |
| Conversie la retur | 48 | 192 T |
| Sinteză la retur | 33 | 132 T |
| Extragere la retur | 31 | 124 T |
| Total | 166 | 664 T |

**VERIFIED.** La alte 14 apeluri de retur S1 am păstrat plata originală a condiției de zero, fiindcă apelul următor este condiționat. Alte 15 apeluri rețin o normă pe trei biți. Aceste două categorii nu intră în economie. În 22 de apeluri de tip stream și 10 închideri cu normă păstrată, norma este reconstruită și la mască nulă pentru a stinge datoria separată. Inversarea scalară destinată măștii are propriul test de zero. Prețul suplimentar mediu pentru cele 32 de cazuri este calculat drept 32 × 15 / 64.

## Probe și limite

- **VERIFIED.** [Programul autonom](chair/leaf36.py) conține cele două variante. Cea cu 14 produse atinge 16 fire păstrând sursa. Combinată cu aritmetica de 12 biți, atinge 54 T și 21 de fire suplimentare, cu 0 erori pe toate cele 4.096 de intrări și 103.004 valori reale. Această variantă mai lată rămâne separată de candidatul îngust.
- **VERIFIED.** Varianta la 12 fire folosește 15 CCX și 13 măsurători HMR, dintre care 7 au o corecție ulterioară. După produsul al zecelea, formele liniare și pătratice ale celor 12 fire au rang 63 pe intrările nenule. Se poate aplica orice semn boolean al lui C pentru o mască deja cunoscută. [Demonstrația și căutarea](chair/DERIVATION.md) precizează contractul.
- **VERIFIED.** [Testul de retur](receipts/reverse.json) acoperă 33 × 103.004 intrări, 131.317 numitori zero și 1.023.138.732 verificări de semne incluzând ramurile alternative de mască. Pe fiecare poziție, blocul local scade de la 113 la 109 T pe ramura nenulă, cu aceeași ieșire. [Prima aproximare](receipts/synthesis.json) care reutiliza datele din sensul înainte este retrasă. Dădea 42.419 situații în care capătul inițial era nenul și numitorul zero. Parcurgerea efectivă în sens invers restituește inițial zero și permite corecția ulterioară prevăzută de algoritm.
- **VERIFIED.** [Cele 147 de interfețe S1 și S3](receipts/routes.json) au fost analizate pe 102.400 de probe ponderate, 14 istorice și 590 dintre cele 664 dirijate. Celelalte 74 sunt respinse anterior de traseul de referință. Niciun caz lipsă nu a fost numărat ca reușită. Verificarea interfețelor furnizează separat cuvântul ulterior. [Verificarea controlerului](receipts/abi.json) exercită toate intrările mici și detectează deliberat o rambursare pe cuvânt greșit. Aceste teste nu înlocuiesc calificarea completă.

## Consiliul Gemini 4 Neon Extra

**VERIFIED.** Pentru toți cei cinci participanți am verificat modelul executat și am reprodus local rezultatele și rezumatele identice octet cu octet. [Registrul consiliului](COUNCIL.json) păstrează hash-urile. Concluziile de rang sunt limitate la bugetele căutărilor.

| Studiu | Rezultat |
|---|---|
| [Înmulțirea pe 12 biți](neon_mul12/REPORT.md) | 37.812 vârfuri la rang 42, fără certificat de rang 41. |
| [Înmulțirea pe 24 de biți](neon_mul24/REPORT.md) | Nouă familii verificate pe toate cele 576 de perechi de bază. Cel mai bun rang găsit este 99. |
| [Faze cubice](neon_phase/REPORT.md) | A recuperat 25 pornind de la 30. Nicio scădere sub 25, 62 sau 70 pe blocurile reale testate. |
| [Revenirea Berlekamp–Massey](neon_decode/REPORT.md) | Revenirea fără istoricul fiecărui pas funcționează cu starea de grad și informația de decalaj. În familia examinată, 35 de cazuri distincte cer cel puțin șase biți. Varianta fizică testată pe trei pași atinge 1.795 de qubiți. |
| [Evaluarea amplitudinilor](neon_weights/REPORT.md) | Eliminarea derivatei a eșuat pe toate cele 102.400 de probe ponderate. Identitatea corectată a trecut cele 3.178.965 de rădăcini. A rămas necesară inversarea. |

[Justificarea rangului, sursele și limitele concluziilor](chair/BOUND.md) includ și excluderea simetrică pentru rang cel mult patru în cât. O economie printr-un produs simetric necesită minimum 11 coloane în afara spațiului inițial. La 2.931 de produse standard pe 12 biți după înlocuirile finale, rangul 36 ar valora **PROJECTED 289,675 B** pe reperul original. Acest rang nu a fost obținut.

## Reproducere pe CPU

[Manifestul](RESEARCH.sha256) identifică documentele, codul și rezultatele. În acest director, [replay.ps1](replay.ps1) face testele rapide, iar opțiunile `-Full` și `-Members` refac și experimentele, respectiv studiile participanților. Folderul de lucru păstrează separat probele limitate și ieșirile oficiale. [Arhiva R36b](source36b.zip) și [arhiva R36c](source36c.zip) conțin codul izolat al fiecărui candidat și instrucțiunile WSL. Folosește o copie proaspătă pentru fiecare construcție. Prima arhivă locală a avut o incompatibilitate cu alocarea pe DrvFS. Varianta b face maparea înainte de ștergerea numelui temporar. Programul aritmetic este același. Sursa veche și arhivele de referință sunt intacte. Niciun upload.
