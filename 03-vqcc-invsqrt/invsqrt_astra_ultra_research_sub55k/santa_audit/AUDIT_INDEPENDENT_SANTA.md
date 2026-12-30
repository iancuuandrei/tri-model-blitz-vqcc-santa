# Santa 2026 | Audit independent al studiului, promptului și kitului

**Verdict.** Cifrele principale din studiu se reproduc. Semnalul de adâncime multiplicativă identifică o diferență reală între programele A și B. Randamentul unei căutări ghidate de el rămâne nedemonstrat. Aș păstra experimentul, cu două modificări înainte de lansare. Aș trata țintele deja produse drept operanzi reutilizabili și aș păstra o parte din buget pentru ferestre fără semnal.

**Am refăcut verificarea numerică pe datele care îi lipseau autorului.** Am folosit toate cele 1.000 de puzzle-uri oficiale, cele două CSV-uri #73 și arbitrul local `elf-calc`, fără modificări. Separat, am scris un interpretor pe întregi Python și o partiționare în ordine inversă a instrucțiunilor. Am comparat rezultatele cu laboratorul abia după recalculare. Nu am lansat campania C0–C3 din prompt și nu am făcut vreo trimitere pe Kaggle. Analiza A/B este retrospectivă. Arhiva de reproducere nu conține programele A sau B.

## 1. Rezultatul nou care schimbă testul sintetic

Cu intrările 2, 5 și 11 și limita 10.000, minimele individuale sunt într-adevăr 3, 3 și 3. Există 5, 1 și 1 mulțimi minime distincte. Cea mai mică reuniune dintre aceste soluții costă 9. Exemplul comun propus de autor costă 8, iar textul evită corect să declare că este optim.

| Ce permite căutarea | Minim sau rezultat | Natura dovezii |
|---|---:|---|
| Exclusiv variantele individuale minime | 9 | Toate reuniunile |
| Familia propusă `b·h+r` cu același h și b, r inițiale | 8 | Martorul găsit de kit, h = 15 |
| Țintele nu devin operanzi | **7** | Optim prin enumerare |
| Se pot citi și țintele atinse | **6** | Optim global prin enumerare |

Programul optim folosește doar șase instrucțiuni.

| Pas | Calcul | Valoare |
|---:|---|---:|
| 1 | 11 − 2 | 9 |
| 2 | 9 × 5 | 45 |
| 3 | 9 × 9 | 81 |
| 4 | 81 + 5 | **86** |
| 5 | 86 − 45 | **41** |
| 6 | 86 + 81 | **167** |

**Demonstrație.** În cel mult șase instrucțiuni putem păstra simultan toate valorile, având nouă registre din 48. Repetarea unei producții sau renunțarea la o valoare disponibilă nu poate îmbunătăți minimul. Fiecare dintre cele trei ținte trebuie produsă măcar o dată. În consecință orice soluție în cel mult cinci pași are cel mult două valori auxiliare. După fiecare auxiliar produc imediat toate țintele deja realizabile într-un pas, până la stabilizare. Această mutare înainte păstrează costul și oferă tuturor continuărilor cel puțin aceiași operanzi. Cele 1, 13 și 168 de stări distincte la 0, 1 și 2 auxiliare nu ating simultan toate țintele. La trei auxiliare există două stări complete din 2.735. Avem atât limita inferioară, cât și martorul.

Dacă țintele sunt obligatoriu terminale, pot muta toate cele trei scrieri la sfârșit. Enumerarea auxiliarilor găsește primul succes la patru. Folosesc 7 = 5+2, 35 = 7×5, 121 = 11×11 și 46 = 35+11. Apoi 41 = 46−5, 86 = 121−35 și 167 = 121+46. [Cod independent](exact_toy.py) · [Certificat și registre](toy_certificate.json).

**Implicație pentru prompt.** O țintă realizată în interiorul ferestrei poate deveni intermediar pentru celelalte obiective. La extragerea din graful de rețete, fixați obligația de acoperire, permiteți muchii ieșite din ținte și respingeți ciclurile. La testele de regresie păstrați separat rezultatele 9, 8, 7 și 6. Acest exemplu nu cuantifică nicio economie pe setul oficial.

## 2. Reproducerea rezultatelor reale

| Verificare | A #73 | B #73 | Concluzie |
|---|---:|---:|---|
| [Arbitru A](replay/verify_A.log) și [arbitru B](replay/verify_B.log), 1.000 de puzzle-uri | 123.778 | 134.048 | Ambele acceptate |
| independent, 241 de rânduri | 43.978 | 49.407 | 5.429 în plus în B |
| mixed, 251 de rânduri | 32.743 | 36.223 | 3.480 în plus în B |
| Celelalte 508 | 47.057 | 48.418 | 1.361 în plus în B |
| Cele 492, operații private după definiția numerică | 33.409 | 39.519 | Diferență 6.110 |
| Cele 492, înmulțiri | 23.298 | 27.889 | Diferență 4.591 |
| Intermediari mari, non-ținte, cel puțin doi consumatori distincți | 11.733 | 9.335 | Cu 2.398 mai puțini în B |

Am verificat **10.000 de celule** din tabelul numeric original, câte cinci măsuri pe două programe pentru fiecare puzzle. Diferențe găsite **zero**. Am comparat toate regiunile din cele 492 de puzzle-uri pe ambele piste, cu și fără protejarea țintelor. Se confirmă atât cele 236 de regiuni semnalate B fără două înmulțiri private adiacente, cât și cele 112 din 443 de cazuri cu program B mai lung, dar fără exces de masă la pragul șase. Numărarea separată a operanzilor repetați reproduce controlul 9.263 și 17.503. Am refăcut și testele literale pentru cele 1.606 grupuri multiplicative, cele patru excluderi și cele 217 expresii cu un factor comun. O singură expresie are ambii producători de produse cu câte un singur consumator. [Rezultate pe ID](individual_metrics.csv) · [Audit numeric](audit.json).

Un instantaneu local ulterior, `santa_evo_milp_engine`, are A = 123.777 și B = 134.048 la reverificare. Șase programe B diferă la lungime egală. Studiul folosește corect instantaneul declarat. Un alt fișier la același scor nu garantează aceleași poziții în program. [Comparația fișierelor](source_checks.json) păstrează identificatorii și amprentele.

## 3. Ce se întâmplă dacă protejăm țintele

O scriere poate trebui păstrată pentru că atinge o țintă, chiar dacă graful ar indica un singur consumator. Am refăcut partiționarea folosind prima producție a fiecărei ținte care lipsește inițial. Pe cele 492 de puzzle-uri, B are **3.105** producții de ținte folosite ulterior. Dintre ele, 2.593 au un singur consumator distinct. Nu am găsit ținte produse de două ori pe această cohortă.

| Indicator | A inițial | A protejat | B inițial | B protejat |
|---|---:|---:|---:|---:|
| Regiuni de ≥6 operații, ≥3 înmulțiri pe un drum | 52 | 35 | 547 | 516 |
| Operații în acele regiuni | 428 | 224 | 4.940 | 3.485 |
| Puzzle-uri cu semnal | 43 | 28 | 149 | 129 |

- Din 547 de rădăcini, 203 conțin în interior cel puțin o țintă. Sunt 310 obligații interne. Numai 414 rădăcini rămân semnalate. Se pierd 133 și apar 102 noi. Masa scade cu 1.455 de operații, 29,45%. Acesta este un efect de delimitare.
- Asocierea structurală rămâne vizibilă. La aceeași identitate de puzzle, dimensiune 6–10, tip de rădăcină și formă, ponderea profundă inițială este 4,35% în A și 17,65% în B. Cu ținte protejate, devine 5,69% și 19,25%, pe 165 de puzzle-uri cu suprapunere, pondere totală 452. Populația și semnificația tipului de rădăcină s-au schimbat.
- Față de A, cele 149 de cazuri B semnalate inițial au într-adevăr 4.158 de operații în plus, 3.225 în ramuri private și 146 de diferențe private pozitive. Cele 129 cu semnal protejat au +3.712 și +2.950, cu 127 pozitive. Aceste distanțe la un alt program nu sunt economii recuperabile demonstrate.

Am refăcut `pilot_B.csv` identic, inclusiv SHA-256. [Suplimentul de pilot exclusiv B](pilot_pinned_B.csv) păstrează toate ID-urile, rolurile, ordinea și etapele. Adaugă rădăcinile protejate în coloane separate. Pe dezvoltare rămân semnalate 20/24 dintre cazurile pozitive și pe test 42/48. Niciun control negativ nu devine pozitiv. [Trasabilitatea tuturor celor 547 de rădăcini](root_survival.csv) permite auditarea individuală.

## 4. Puterea predictivă și cauzalitatea

**Control retrospectiv suplimentar.** Am luat `B0.csv` înainte de cele nouă îmbunătățiri #73, am verificat 134.057 cu arbitrul și am reconstruit semnalul pe B0. În familiile independent și mixed s-au economisit istoric șapte instrucțiuni. Două sunt pe cele 149 de rânduri semnalate, cinci pe celelalte 343. Ratele sunt 1,34% și 1,46%. Niciuna dintre valorile care au dispărut din programele îmbunătățite nu avea producția în regiunile semnalate de la început. Această comparație măsoară dispariția valorilor, nu toate schimbările de definiții. Chiar și `scored_0087`, exemplul B17, este fără semnal. [Rezultatul pe rânduri](retrospective.json) include și cele două victorii din celelalte familii.

Cele șapte evenimente sunt prea puține pentru a declara superioritatea vreunei cohorte. Metodele vechi nu sunt tratamentul C3. Rezultatul justifică un control randomizat pe aceleași puzzle-uri și păstrarea ferestrelor fără semnal. Testul desemnat în fișier este o parte a unui set deja cunoscut. Pentru o evaluare ulterioară, separați analiza întregului set de optimizarea parametrilor.

**Controalele de lungime sunt imperfecte.** Dintre cele [36 de perechi](control_pairs.csv), 11 au lungime identică și 18 au diferență absolută peste 10. Mediana diferenței absolute este 11,5, maximul este 48. Rândurile pozitive însumează 503 operații în plus față de cele cu care sunt împerecheate. Aș raporta câștigul pe aceeași instanță la buget egal ca măsură principală și aș folosi cohortele ca diagnostic secundar.

**Verificarea exemplului real.** La `scored_0744`, scrierea 150 are valoarea 730.311.335.062.906.856. Factorul nou este 1.630.206 și nu exista în B73. Nicio țintă internă nu este pierdută. Am înlocuit instrucțiunile 143, 144 și 146, am menținut programul la 305 pași și am obținut adâncimea 3 în loc de 4. Arbitrul a acceptat CSV-ul integral cu scorul 134.048. Modificările exacte sunt în [atestarea executabilă](source_checks.json). Rezultatul este o mutare neutră, fără economie.

## 5. Riscuri ale kitului și ale promptului

| Prioritate | Constatare | Remediu |
|---|---|---|
| Ridicată | `dag.hpp` din #73, linia 102, deschide automat `priority_independent.csv` relativ la directorul curent. `synth.cpp` folosește implicit ordonarea prioritară. Lista are 242 de ID-uri și adaugă `scored_0635`. | Rulați C0 într-un director curat, cu intrări explicite și `order=0`. Eliminați deschiderea fișierului din adaptorul B. Doar schimbarea ordinii nu împiedică citirea. |
| Ridicată | La același scor B pot diferi scrierile. Filtrul brut schimbă și pozițiile eligibile după protejare. | Blocați SHA-256 al puzzle-urilor, programelor, familiilor și splitului. Recalculați graful după fiecare modificare. |
| Medie | `crosscheck.py` verifică ID-urile și lungimile B. Am modificat un singur câmp `B_private` pe o copie și controlul a trecut. | Recalculați din programe și date numerice. Acesta este rolul [interpretorului independent](independent.py). |
| Medie | `cone_audit.check` este un test de aritmetică. Un CSV cu antet inversat trece toate cele 1.000 de rânduri Python și este respins de arbitrul Rust. Un obiect gol și un șir gol pot fi acceptate ca programe fără scrieri în cazurile sintetice. | Validați schema, lungimea UTF-8, forma de listă, câmpurile, unicitatea și seturile de ID-uri. Folosiți `elf-calc verify` pentru arbitrul final. |
| Medie | `pilot.py --puzzles` nu cere identitate completă între ID-urile puzzle-urilor și B. O omisiune în afara cohortelor selectate poate trece. | Cereți egalitatea celor trei mulțimi înainte de filtrare. |
| Mică | `witness.py` caută într-adevăr candidații, apoi citește `join()[15]`. Martorul nu este codificat în generator. | Selectați minimul dintre candidații validați, testați 15 separat și adăugați controlul global 6. |

[Controalele negative](negative_controls.json) sunt teste deliberate pe fixture-uri și copii temporare. Fișierele originale sunt intacte. Verificarea filiației fiecărui seed istoric din B ar necesita dovezi suplimentare. Nu am găsit motiv să reclasific B drept A.

## 6. Ce se poate afirma din sursele invocate

- `forest.hpp` limitează structura `Rewrite` la trei operații și folosește pentru varianta cu ieșiri multiple cap 128 și lățime 26. `synth.cpp` are separat moduri Walk, Joint și latent. Am agregat cele 1.000 de rânduri B3, cu 78.700 de grupuri, 16.090.770 de intrări și câștig 0. B17 schimbă un singur rând, `scored_0087`, din 260 în 259.
- Am reexecutat numeric cele 24 de programe istorice C2 și J3 pe aceleași 12 ID-uri. Scorurile de 4.657 și 4.108 și diferența de 549 sunt corecte. Timpii CPU înregistrați au fost 2,7058 și 114,6737 secunde, aproximativ 42,38×, cu seed-uri 201 și 501. Nu este o ablație la timp sau seed egal. B73 costă 2.733 operații pe aceleași ID-uri. La `scored_0098` se confirmă 29/31 și 8/28 produse înalte cu doi operanzi medii.
- [Guerrero Juarez](https://www.ajuarez93.com/competitions/santa-2026) descrie cele 2.783 de variante și căutarea fără scurtare. [Raportul Triwalk v4](https://github.com/cataluna84/santa-2026-elf-calculator/blob/main/docs/reports/triwalk_v4_report.md) confirmă 4.527 pentru control, 4.526 pentru tratament și 4.523 combinat pe 32 de puzzle-uri. Acestea sunt raportări ale autorilor, fără reluarea căutării lor în acest audit.
- Reperele despre [rescrierea DAG](https://people.eecs.berkeley.edu/~alanmi/publications/2006/dac06_rwr.pdf), [sinteza multi-ieșire](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SAT.2024.23), [extragerea din e-grafuri](https://arxiv.org/abs/2408.17042) și [planificarea registrelor](https://arxiv.org/abs/1804.02452) sunt pertinente ca metode. Niciuna nu stabilește un câștig pe Santa. Nu am reprodus experimentele lucrărilor academice.

## 7. Reproducere și limite

[Arhiva de cod și teste](Santa_Audit_Repro.zip) include kitul original, generatorul pilotului și verificările independente. Se extrage într-un director nou. Cu Python 3.10+ pe Windows, configurați variabila `SANTA_ROOT` pentru directorul local al concursului dacă diferă de valoarea implicită din `budget.py`, apoi rulați `python -B run.py`. Sunt necesare cele două arhive istorice de lucru din `sota_strike`, directorul `santa_evo_milp_engine`, puzzle-urile și executabilul local `target/release/elf-calc.exe`. Verificările folosesc un singur fir și doar biblioteca standard. [Comenzi și amprente](replay/replay_manifest.json) · [Atestarea reproducerii din arhivă](clean_replay.log) · [Amprentele atașamentelor](inputs.sha256).

Instantaneul de referință declarat în studiu este `5718d5251b40d494b1244d14e04ac5a970c937f7`. Copia locală folosită pentru audit nu a expus un istoric Git în rădăcinile verificate. Identitatea materialelor analizate a fost stabilită prin SHA-256. Rezultatele se referă la aceste date și la implementarea locală a arbitrului. Nu constituie un scor nou pe platformă sau o dovadă că metoda propusă va reduce B73.
