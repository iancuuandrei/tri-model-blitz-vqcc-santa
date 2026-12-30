<!-- SPDX-License-Identifier: Apache-2.0 -->
# R38 · Reproducerea experimentului

Toate comenzile pornesc din directorul acestei runde. Se folosesc PowerShell, Python în mod izolat, NumPy, psutil și compilatorul g++ pentru Windows. Rularea este locală, CPU, cu afinitate la un singur nucleu per proces de calcul. Cele două cozi folosesc mutexuri. Se lucrează într-o copie separată a directorului R38 la același nivel cu directoarele de referință. Pentru reproducerea de la zero se păstrează codul și documentația și se pornește cu directoare goale pentru tmp și results. Evită regenerarea fișierelor în exemplarul cu date sigilate. Sunt necesare R37 și sursele de referință din laborator în pozițiile existente. Comenzile nu pornesc serviciul nocturn.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=$env:TMPDIR=Join-Path $PWD 'tmp'

python -I -B guard_build.py chair/freeze.py
python -I -B guard_build.py chair/replicate.py
python -I -B guard.py chair/baseline.py
python -I -B guard.py chair/bench.py compile
python -I -B guard.py chair/spacecheck.py
python -I -B guard.py chair/bench.py oldB:0:-1:38100 sameB:0:98:38100 pickB:1:98:38100
python -I -B guard.py chair/bench.py oldA:0:-1:38601 sameB:0:98:38601 pickB:1:98:38601
python -I -B guard_build.py chair/pilot.py compile
python -I -B guard.py chair/pilot.py run
python -I -B guard.py chair/witnesses.py oldA oldB sameB pickB
python -I -B guard.py chair/weighted.py
python -I -B guard.py chair/qualify.py compile test
python -I -B guard.py chair/qualify.py sameB_38100:cert_:60000000 sameB_38601:cert_:60000000
python -I -B guard.py chair/qualify.py pickB_38100:cert_:60000000 pickB_38601:cert_:60000000
python -I -B guard.py chair/cross.py
python -I -B guard.py chair/summarize.py
python -I -B guard.py chair/feedback.py
python -I -B guard.py chair/basecheck.py
python -I -B guard.py chair/wider.py
python -I -B guard.py chair/frontier.py
python -I -B guard.py chair/recheck18.py
~~~

Pe un set de rezultate existent, verificarea manifestului cu [integrity.py](chair/integrity.py) este doar în citire. Comanda se rulează după setarea acelorași variabile de mediu.

~~~powershell
python -I -B guard.py chair/integrity.py
~~~

## Interpretarea rezultatelor

- [freeze.py](chair/freeze.py) reproduce stări ale generatorului prin pași determinați, fără execuții concurente. [replicate.py](chair/replicate.py) folosește alte semințe și elimină toate formulele repetate peste primul lot sau în interiorul celui de-al doilea, modulo ordinea termenilor. Aceasta nu exclude izomorfisme.
- Primul lot folosește cheia 38100. Cheia 38101 a scos în evidență o corelație între dimensiunile adiacente și a fost exclusă din rezultate. [panels.hpp](chair/panels.hpp) separă câmpurile pentru cheia de replicare 38601. Cele două liste de semințe utilizate sunt disjuncte. [aggregate.py](chair/aggregate.py) verifică indicii ordonați pentru fiecare fereastră pereche, inclusiv încercările fără scurtare. Selectorul alternativ schimbă ferestrele.
- În [bench.py](chair/bench.py) selectorul 0 este cel din R37, iar 1 este cel experimental. Politica −1 execută vechea căutare, incluzând prefixele. Politica 98 folosește substituția, testele noi și o încercare pe prefix la lipsa unui verdict. Pentru cazurile rămase, [qualify.py](chair/qualify.py) produce un tabel secundar cu prefixul cert_. Acesta conține numai cazurile anterior necunoscute. Un rând pozitiv într-un fișier .wins conține ID-ul încercării, părintele, lungimea inițială și finală, indicii originali și triplele rezultatului. Rândurile se îmbină după ID, fără însumarea dublă a încercărilor.
- Interfața integrată [combined38](chair/rescue.h) primește până la 14 termeni. Se folosesc obiectele listate în [qualify.py](chair/qualify.py). Parametrul perAxis pentru verificarea aprofundată a fost 60.000.000. Bugetul implicit este mai mic. Rezultatul este o lungime strict redusă, PROVED pentru imposibilitate locală sau UNKNOWN când nu există dovadă. [cross.cpp](chair/cross.cpp) compară apelul compus cu rezultatele obținute în două faze.
- Pilotul este o comparație separată a motoarelor de căutare în buclă închisă. Politica 34 limitează căutarea în trei dimensiuni la 160.000 de unități. Alternează trei selecții noi cu una originală. Certificarea secundară lentă se execută în afara pilotului. [feedback.py](chair/feedback.py) formulează o nouă serie de încercări pe schemele admise. [basecheck.py](chair/basecheck.py) verifică separat cazurile rămase la rangul optim observat.
- În [wider.py](chair/wider.py) domeniul este limitat la factori de 12 biți. S-au mărit capacitatea suportului la 18 termeni, spațiul matricilor binare la 12×12 și dimensiunea etichetelor la 32 de biți. Cele 4.096 de contracții acoperă orice mod. Se păstrează restricțiile de efort pentru căutarea constructivă. O epuizare a acesteia nu este o excludere. Fiecare excludere pe o fereastră implică aceeași proprietate pe orice submulțime. Altfel, o scurtare a submulțimii ar putea fi completată cu termenii neschimbați ai ferestrei.
- Toate rândurile de timp sunt observații ale mașinii locale și nu sunt constante reproductibile. Pilotul are buget în pași, iar duratele depind de încărcarea mașinii. O rulare întreruptă a produs un martor parțial și zero rânduri de verdict. [finish.py](chair/finish.py) documentează recuperarea punctuală, nu se folosește în execuția normală. [retry.json](results/retry.json) fixează contorul și verificarea prefixului. Fișierele exploratorii extra_, final_, same0, same1, same4, pick0, pick1, pick4, sameA și pickA nu intră în totalurile finale.
