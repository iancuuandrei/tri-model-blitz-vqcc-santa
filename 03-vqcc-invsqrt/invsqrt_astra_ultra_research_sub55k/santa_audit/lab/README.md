# Santa Lab · Analiză de structură și test de regresie

Python 3.10+ fără pachete externe. Kitul nu include programe ale concurenților sau fișierele competiției. Conține un instrument de diagnostic, un pilot ordonat numai din B și un exemplu de sinteză pe date sintetice. Nu conține un solver complet. Instrucțiunile de implementare sunt în documentul separat `Santa_Prompt_Agenti.md`.

## Test rapid

Rulează în directorul extras, cu verificările Python activate.

```sh
python witness.py
```

Trebuie să vezi `PASS`, costul 9 pentru cea mai mică reuniune dintre optimele individuale și un exemplu comun de 8. Testul verifică și destinația peste sursă, operandul repetat, valorile inițiale, o țintă suprascrisă, împărțirea neexactă, zero, citirea înainte de inițializare, limita valorică și indexul de registru.

## Folosirea pilotului B

`pilot_B.csv` conține toate cele 492 de ID-uri din familiile independent și mixed, inclusiv rezerva. Coloana `candidate_root_pc` folosește poziții de la zero în B73, separate prin spații, în ordinea descrescătoare a mărimii regiunii. `deep_ops` este suma mărimilor regiunilor cu minimum șase operații și adâncime multiplicativă de cel puțin trei. Pozițiile devin invalide după rescriere. Recalculează-le pentru noul program.

| Etapă | Cu semnal | Control fără semnal |
|---|---:|---:|
| debug | 6 | 0 |
| dev | 24 | 12 |
| test | 48 | 24 |
| reserve | 71 | 307 |

Primele șase exemple sunt cele cu cele mai mari valori `deep_ops`. Următoarele sunt alese prin ordonarea unui hash cu seed fix pe ID. La fiecare al doilea puzzle semnalat adaug un control disponibil din aceeași familie cu lungimea cea mai apropiată. Această asociere este aproximativă, nu o randomizare cauzală. În plus compară pe aceleași puzzle-uri cu ferestre alese aleator la buget egal.

## Reproducere, folosind numai B

Înlocuiește numele de fișiere cu căile locale dacă se află în alt director. Intrările sunt în `07-santa-2026/sota_strike/santa_astra73_shared_dag_sub122k` sau în echivalentul istoric `03-santa-2026-elf-calc`. Fișierele de ieșire sunt create exclusiv, deci alege nume noi la a doua rulare.

```sh
python cone_audit.py submission_from_scratch.csv family.json --out rows_B.csv --cones cones_B.csv
python pilot.py submission_from_scratch.csv family.json split_local.csv
python structural_control.py submission_from_scratch.csv family.json
```

Cu datele oficiale poți reface analiza marcând prima producție a fiecărei ținte. Definește această versiune drept diagnostic suplimentar și păstrează împărțirea inițială pentru comparația prestabilită.

```sh
python cone_audit.py submission_from_scratch.csv family.json --puzzles puzzles.csv --out pinned_B.csv --cones pinned_cones_B.csv
```

Opțiunea `--edges` numără separat cele două citiri ale aceluiași operand. Coloana `one` reprezintă numărul de noduri cu un singur consumator conform modului ales, indiferent dacă sunt ținte protejate. `ops` este lungimea programului, `mass6` este numărul instrucțiunilor din regiuni de cel puțin șase, `deep_mass` impune suplimentar trei înmulțiri pe același drum. Când folosești `--puzzles` se verifică aritmetica și acoperirea țintelor pe intrări în formatul așteptat. Verificarea oficială completă rămâne separată.

## Reproducerea comparației A și B, în afara procesului de optimizare

Această secțiune este numai pentru auditul istoric. Se poate sări în întregime dacă se lucrează exclusiv cu B. `anatomy.csv` se află în `santa_astra_ultra_research_118k/results`.

```sh
python cone_audit.py submission_best_frontier.csv family.json --cones cones_A.csv
python paired.py cones_A.csv cones_B.csv
python crosscheck.py cones_B.csv anatomy.csv
```

`paired.py` folosește exclusiv exporturile structurale fără `--puzzles` pentru cifrele din studiu. `crosscheck.py` agregă metricile numerice existente ale echipei. Fiecare sumă este verificată pe setul de ID-uri și lungimile programelor B. Acest pas nu recalculează țintele. `structural_control.py` verifică doar tipare literale cu versiuni SSA identice, fără verificarea legalității unei rescrieri.

## Proveniență și integritate

Commit analizat în `iancuuandrei/tri-model-blitz-vqcc-santa`, `5718d5251b40d494b1244d14e04ac5a970c937f7`. Compară prin ID și documentează versiunile înainte de rulare.

| Fișier | SHA-256 al copiei studiate |
|---|---|
| submission_from_scratch.csv | `ea09d81eb6da4f7ab72121eccd38beef8f3d1601cff6427d507b0b994d39da54` |
| submission_best_frontier.csv | `9f8bc3a5e904cd11d9376c00a76a5cc019f5e679a4e47f3763b4d2660558c2f0` |
| family.json | `b076817c70bf1bffe7e7d3b499b4ad48126b39602d9034f1711559d0f4f1b140` |
| anatomy.csv | `bd71709cdedcd07ed470baf9f66e52cd9955ced7759724f0975e07286c153137` |
| pilot_B.csv | `84acc56f9a6e7fb68b47869671ea49dcc8850ca99d6c750b149dcda14af344bc` |
