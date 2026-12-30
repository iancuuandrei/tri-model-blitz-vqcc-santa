<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI R37 · Raport final din 30 decembrie 2026

**VERIFIED · Niciun record nou și 0 T de economie demonstrată.** Toate cele 40 de valuri s-au încheiat. Niciun candidat nu a trecut pragul local pentru integrare. N-am generat un circuit, n-am rulat verificatorul oficial și n-am făcut upload.

**CERTIFIED · #76 rămâne reperul** cu 306,231705418 B, 889 de qubiți și 325.266,923695 T medii pe probă. Scorul provine din evidența anterioară #76. R37 nu a produs o nouă măsurătoare oficială. Ținta sub 300 B rămâne deschisă.

## Acoperire verificată

**VERIFIED** în [jurnalele valurilor](../waves.jsonl), [raportul R37](../summary.json) și [verificarea independentă](audit.json). Volumele sunt numere de mutări și pot include reveniri în configurații vizitate anterior. Rangurile reprezintă cele mai mici descompuneri găsite, fără pretenția de optimalitate globală.

| Probă | Rang găsit | Valuri | Transformări | Timp motor (s) | RSS maxim observat (MB) |
|---|---:|---:|---:|---:|---:|
| `wr12` | 62 | 14 | 238.528.818.640 | 8.059,55 | 28,60 |
| `mul12` | 42 | 13 | 134.450.105.915 | 7.803,28 | 38,58 |
| `mul24` | 99 | 13 | 99.929.790.666 | 7.801,42 | 29,44 |
| **Total** | | **40** | **472.908.715.221** | **23.664,25** | **38,58** |

[Graficul interactiv](coverage.html) permite schimbarea între volumul transformărilor și acoperirea căutării locale.

* **VERIFIED** [Verificatorul](../../verify_and_benchmark.py) a controlat 77 de scheme standard pe 17.568 de perechi de vectori ai bazei. Rezultatul este identic cu [banca inițială](../bank_check.json). Nu există fișiere de record pentru niciuna dintre probe. [Rezultatul verificării](verification.json) include distribuția pe ranguri și amprenta băncii.
* **VERIFIED** O a doua implementare a evaluat bit cu bit cele 77 de scheme și, separat, cele 50 de scheme comune cu 166 de produse pe 28.800 de perechi. Toate coincid cu formulele cerute. La blocul comun au existat 11.036.638 selecții de ferestre și niciun candidat mai scurt.
* **VERIFIED** Recalcularea din coordonatele salvate pentru 180 de configurații #68 și 180 de configurații #76 a confirmat 207.360 de perechi de bază și 9.953.280 de egalități pentru măștile elementare de ieșire. [Testul de porți anterior](../bit_proof.json) acoperă operația aditivă, restaurarea și semnele HMR exterioare. Aceste verificări au domeniu local. Calificarea unui decodor complet pe distribuția reală rămâne necesară pentru orice circuit nou.

## Unde s-a limitat căutarea

**VERIFIED** Contoarele de mai jos provin din ultimele linii cumulative ale fiecărui val care a folosit algoritmul pe ferestre. Populația include subferestrele încercate după scurtarea unui grup și selecțiile din banca comună. Eticheta probei identifică motorul gazdă. O reducere locală poate doar să anuleze o creștere de rang din aceeași explorare.

| Gazdă | Încercări | Omise la filtrare | Căutare limitată | Excluderi locale | Reduceri interne |
|---|---:|---:|---:|---:|---:|
| `wr12` | 62.062.800 | 52.423.656 | 924.859 | 8.556.948 | 157.337 |
| `mul12` | 27.240.136 | 24.627.062 | 2.143.718 | 461.747 | 7.609 |
| `mul24` | 66.171.025 | 62.740.381 | 2.361.787 | 1.061.094 | 7.763 |
| **Total** | **155.473.961** | **139.791.099** | **5.430.364** | **10.079.789** | **172.709** |

**VERIFIED** Filtrul de dimensiune a omis 89,91% dintre încercări. Alte 5.430.364 au rămas fără verdict complet din cauza bugetului pe perechi sau a limitei de două dimensiuni suplimentare. La `mul12`, 2.143.718 din cele 2.613.074 de încercări rămase după filtrare au fost limitate, adică 82,04%. Aceasta este principala limitare observată la analiza ferestrelor pentru `mul12`. Datele nu dovedesc inexistența unui rang inferior. [Demonstrația de distanță](../../DISTANCE.md) este valabilă față de schema cu șapte blocuri din #76. Distanțele măsurate față de alte familii nu certifică atingerea unui rang mai mic.

**PROJECTED** Conform [recensământului](../expanded_census.json), scăderea ipotetică a lui `mul12` de la 42 la 40 în toate cele 3.331 de poziții eligibile ar economisi 6.662 T și ar da circa 299,960 B. Calculul presupune lățime, taxare și costuri de fază neschimbate și zero erori. Nu s-a găsit această schemă. Nu am adunat o economie la blocul comun peste economiile componentelor lui.

## Închidere și incidente

**VERIFIED** Rularea din [jurnalul principal](../../logs/overnight_hunt.log) acoperă 01:25:00–07:59:57 EET, în total 6 h 34 min 57 s. Există o singură pornire a supraveghetorului, 40 de porniri și 40 de încheieri de val, cu 40 de semințe distincte. Primele 39 de valuri au avut câte 600 s solicitate. Ultimul a avut 258 s pentru a respecta ora-limită. Intervalul maxim înregistrat între închiderea unui val și pornirea următorului a fost de 2 s, la precizia de o secundă a jurnalului.

**VERIFIED** Nu apar întreruperi, reporniri sau erori de integritate în căutare. Toate cele [16 verificări](../../logs/checks.jsonl) au înregistrat decizia de continuare. Au fost folosiți 10 lucrători CPU la prioritate BelowNormal cu vizibilitatea CUDA goală. RSS maxim observat a fost 38,58 MB pentru motor și 24,70 MB pentru supraveghetor. Niciunul dintre cele 41 de procese identificate prin PID și ora de creare nu mai rulează. [Sarcina recurentă a fost dezactivată](monitor.json). Niciun proces nu a fost repornit la închidere.

**VERIFIED** În pregătirea variantelor, prima compilare cu optimizare O3 a atins plafonul de memorie, iar primul prototip cu doi generatori nu a acoperit a doua direcție în teste. S-au folosit numai variantele calificate, cu schimbări între valuri. [Notele](../../NIGHT.md) și [istoricul versiunilor](../../logs/releases.jsonl) precizează remediile. Aceste incidente de pregătire nu au oprit căutarea.

## Reproducerea verificării

Comenzile pornesc exclusiv verificări locale în directorul R37. Ultima compară din nou dovezile cu [rezultatul salvat](audit.json). Raportul curent al supraveghetorului se regenerează la fiecare apel al scriptului de raportare.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=$env:TMPDIR=Join-Path $PWD 'tmp'
python -I -B verify_and_benchmark.py
python -I -B guard.py chair/report.py
python -I -B guard.py chair/receipt.py
python -I -B guard.py results/overnight_final/audit.py
~~~

[Verificarea de integritate](../../PROOFS.sha256) acoperă cele 139 de elemente statice din R37. [Totalurile finale](audit.json) includ amprentele fișierelor de rulare, iar [manifestul de închidere](SHA256SUMS.txt) fixează conținutul acestui raport și al fișierelor asociate.
