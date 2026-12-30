# InvSqrt · măsurători pe circuitul complet

Rezultatele sunt în [REPORT.md](REPORT.md) și [results.json](results.json). Directorul acestui fișier este `measure35`. Păstrează alături directoarele chair, new_m6 și reciprocal cu structura din arhivă.

## Ce conține pachetul

- Sursa C++ pentru cele zece perechi pe 35 de qubiți, simulatorul de porți, simulatorul KMB, interfețele Python și costurile observate.
- Cinci implementări aritmetice complete în format KMB, inclusiv [varianta cu reutilizare](reuse/invsqrt.kmb). Sursele comune și licențele aferente se găsesc în chair/fusion36.
- Rapoartele de verificare și hărțile de instrucțiuni. Cele două KMB de circa 808 MB și fluxul intermediar pair.ops se regenerează la cerere. Fișierele KMX cu numele wings reprezintă părți ale circuitului. Doar KMB-ul asamblat conține și recurența.
- Setul de date sintetice intermediare, executabilele compilatorului, vqk și verificatorul Google nu sunt distribuite. Setul de date se regenerează din codul inclus.

## Verificare și regenerare

Pentru a verifica metadatele și hashurile din arhivă, rulează în directorul measure35 cu Python 3.13 și NumPy

```text
python -B receipts.py --portable
```

Pentru regenerare am folosit CPython 3.13, NumPy cu bitwise_count, SciPy, g++ și WSL. Folosește o copie extrasă într-un director nou. Generatoarele scriu în subdirectoarele lor. Începând din measure35, pregătește mai întâi referința numerică, apoi compilează circuitele fără tabele de praguri.

```text
python -B ../reciprocal/check5.py
python -B exact.py
```

Aceste comenzi folosesc coeficienții întregi păstrați în reciprocal/int5.json. Pentru a genera cele două variante cu tabele este nevoie de aproximativ 2 GB liberi. În WSL cu g++ care acceptă C++20

```bash
g++ -std=c++20 -O3 -march=native pairs.cpp -o out/pairs
./out/pairs out
python -B wings.py
python -B wings.py --fast
python -B assemble.py
python -B assemble.py fast
```

Pentru a reproduce verificările directe pe toate intrările, pe un procesor x86-64 cu AVX-512 și OpenMP

```bash
g++ -std=c++20 -O3 -march=native -fopenmp replay.cpp -o out/replay
OMP_NUM_THREADS=9 out/replay out 3133452
g++ -std=c++20 -O3 -march=native -fopenmp bcheck.cpp -o out/bcheck
OMP_NUM_THREADS=10 out/bcheck fast/paired35.kmb 1168 11519 36772529 3133452
python -B receipts.py
```

Argumentele din bcheck sunt lungimea părții inițiale, lungimea blocului central exterior perechilor, numărul de instrucțiuni din recurența directă și domeniul verificat. Se aplică exact versiunii păstrate. Pot fi recalculate din fast/wings.json și numărul de octeți din out/pair.ops împărțit la patru. Simulatoarele folosesc un istoric eșantionat pe fiecare intrare și verifică toate datele și semnele la ieșire.

## Verificatoare externe

Cu vqk instalat și cu pachetul Kickmix al competiției disponibil în mediul Python, din measure35

```text
vqk verify invsqrt reuse/invsqrt.kmb --threads 4 --shots-per-x 1
vqk verify invsqrt fused/invsqrt.kmb --threads 4 --shots-per-x 1
vqk verify invsqrt out/paired35.kmb --threads 12 --shots-per-x 1
vqk verify invsqrt fast/paired35.kmb --threads 5 --max-x 16384 --shots-per-x 1
python -B /path/to/verify_submission_invsqrt.py reuse/invsqrt.kmb --batch-size 6132 --max-workers 4 --shots-per-x 1
python -B /path/to/verify_submission_invsqrt.py fused/invsqrt.kmb --batch-size 6132 --max-workers 4 --shots-per-x 1
```

Fișierele verify.json, google1.json, vqk_full.json și vqk_sample.json sunt rezultatele păstrate. Pentru un test separat, trimite ieșirea într-un fișier nou pentru comparație. Hashul verificatorului Google este consemnat în ambele fișiere google1.sha. Nu am făcut o depunere la concurs.

