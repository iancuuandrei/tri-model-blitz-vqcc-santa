# InvSqrt · De unde vin cele 1.346 de puncte

**28 decembrie 2026 · Analiză pe circuitele emise · Un scor mai mic este mai bun**

**59.869,15 pentru key13 și 58.523,22 pentru cel mai bun circuit din catalogul public consultat.** Diferența este de 2,30% față de costul public. Amândouă folosesc 36 de qubiți și 33 de rotații fine. Din 37,40625 porți aritmetice suplimentare, aproximativ 35,91 se adună în împărțirea principală, normalizare și pregătirea fazei. Aș păstra formula matematică actuală și aș schimba momentul la care eliberăm și refacem biții.

## 1. Ce am comparat

Am verificat 234 de identificatori SHA-256 diferiți din [catalogul public](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks), păstrat în [manifestul din 28 decembrie](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/manifest.csv). 36 au un scor raportat sub key13 pe saltul implicit. Mai multe variante provin din aceeași familie. Am rulat local cele două circuite din comparația principală și un control experimental. Scorurile private ale echipelor din clasamentul general nu pot fi deduse de aici.

| Test | key13 | Circuitul public | Controlul cu 37 de qubiți |
|---|---:|---:|---:|
| Verificator oficial, salt implicit, raport existent | 59.869,1479 | 58.523,2173 | — |
| Media rapoartelor complete, 64 de măsurări pe intrare | 59.869,1453 (3) | 58.523,2162 (2) | — |
| Retestare locală vqk, 1 măsurare pe intrare | 59.869,4606 | 58.523,5006 | 61.116,1232 |
| Cost mediu calculat din instrucțiuni și marja de fază | 59.869,1350 | 58.523,2112 | 61.115,9165 |
| Porți aritmetice executate în medie | 1.424 | 1.386,59375 | 1.412,75 |
| Instrucțiuni | 21.966 | 33.245 | 21.511 |
| Adâncime de reacție | 1.325 | 2.182 | 1.302 |

Toate cele trei retestări au trecut pe 3.133.452 de intrări, cu zero erori observate. Nu am repetat verificările complete cu 64 de măsurări. Am confruntat hashurile cu rapoartele existente. Cele două medii complete includ salturi diferite. Pentru diagnostic folosesc valorile așteptate și, ca reper comun măsurat, saltul implicit.

- **key13** are SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`. Am regenerat [binarul](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/output/invsqrt.kmb) identic din sursă. [Raportul implicit](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/official_key13_default.json), [rularea A](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/official_key13_astra_sub55k_A.json), [rularea B](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/official_key13_astra_sub55k_B.json) și [verificarea semnelor](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/output/measurement_proof.json) se referă la această versiune. Binarul din rădăcina proiectului rămâne key12.
- **Circuitul public** are SHA-256 `2f3501ecf914d515b5139d9d0c55754ffa69bb3739bfe6f9d60229119a89dcf2`. Syed Asad Ali este autorul generatorului inițial. [Atakan Aldemir](https://www.kaggle.com/code/atakanaldemir/qcc-carry-paths-and-phase-budgets?scriptVersionId=389564710) publică ultima modificare și cele două rapoarte, [implicit](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/atakanaldemir/results/invsqrt-full.json) și [alternativ](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/atakanaldemir/results/invsqrt-alternate-full.json). Am citit notebook-urile ca surse și am analizat binarul separat de generatorul nostru.
- **Reperul anterior** de 58.583,97 aparține variantei `6e0676676da0`. V30 cu hash `064a11bfb481` avea 58.597,44 pe saltul implicit. De la V30 la exemplarul actual s-au economisit doar 74,25 puncte în medie. Ultima descoperire publicată economisește 1/8 dintr-o poartă, adică 4,5 puncte. Chiar dacă am obține același câștig, aproape toată diferența ar rămâne.

## 2. Cum funcționează circuitul nostru

[Generatorul](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/build.py:12) construiește un circuit care aplică faza corespunzătoare lui 1/√x. La final trebuie să avem din nou intrarea x pe 22 de qubiți, iar memoria de lucru să fie zero. Un bit intermediar măsurat poate elibera o poziție, dar rezultatul măsurării poate introduce o schimbare de semn. Corectarea semnului intră în costul ștergerii.

1. [NORM](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/vendor/norm_root.py) mută x în perechi de biți și reține exponentul k. Pentru x din {1, 2, 3} folosește trei valori alese separat.
2. [ROOT și CENTRE](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/front.py) calculează primele cifre ale rădăcinii și restul față de centrul `8q + 4`. Rămân șapte biți variabili ai lui q și un divizor impar `d = 2q + 1`.
3. [DIV1](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/vendor/imodel.py) continuă recurența rădăcinii. [FOLD_K](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/scale.py) comprimă exponentul la trei biți și mută distincția dintre clasele mari în biții de jos ai dividendului. DIV2 folosește divizorul impar pentru un cât semnat P.
4. [FIVE, LIFT și RECOVER](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/folded.py) aplică o corecție de ordin superior. [Modelul numeric](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/oracle.py) produce un numărător pe 20 de biți, `U = 2P + corecție(P)`. [Câteva parități intermediare](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/idle.py) modifică ultimul bit pentru a îmbunătăți faza.
5. [MAIN](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/bm.py) produce cifrele câtului prin adunări și scăderi succesive. [Prima parte](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/reduced.py) folosește deja reprezentări diferite pe cele două sensuri. Ultimii șapte pași îngustează progresiv restul.
6. [END](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/endpoint.py) recuperează biții de care depinde faza și [îi rutează](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/router.py) în funcție de scală. [Unghiurile](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/angles.py) sunt calibrate pe valorile reale ale acestor biți. Apoi circuitul reface toate registrele și compensează semnele produse de măsurări.

[Verificatorul](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py:317) înmulțește lățimea maximă cu suma dintre porțile aritmetice executate în medie și costul de fază în echivalenți Toffoli. CCX, CCZ și CSWAP contează fiecare drept o unitate când se execută. Corecțiile Z, CZ și operațiile XOR nu se taxează direct. De aceea un program cu 11.279 de instrucțiuni în plus poate fi mai ieftin.

| Cost mediu pe execuție | key13 | Public |
|---|---:|---:|
| Produse cu probabilitate 1 | 1.335 | 1.297 |
| Contribuția tuturor celorlalte produse | 89 | 89,59375 |
| Sinteza celor 33 de rotații | 238,78153 | 237,67601 |
| Porți T directe, împărțite la 4 | 0,25 | 1,375 |
| Cost total de fază | 239,03153 | 239,05101 |

**În total, faza este deja cu 0,70 puncte mai ieftină la noi.** Aproape toată diferența vine din cele 38 de produse suplimentare care se execută mereu. Aceasta este o identitate contabilă. Nu implică o corespondență individuală între cele două liste de instrucțiuni.

## 3. Unde apare diferența

Am separat sensul direct de restaurare. Pentru key13 am confruntat [registrul de costuri](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/output/stages.json) cu un calcul independent pe binar. Pentru circuitul public am identificat limitele după operanzi, secvențele repetate, rotații și transformările descrise de autor. [Intervalele alese](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/audit.json) sunt explicite. Sumele sunt exacte pe acele intervale, atribuirea unei porți unui bloc învecinat rămâne interpretabilă. De aceea grupez DIV1 și FOLD_K.

| Etapă | Noi, direct + retur | Public, direct + retur | Puncte în plus la noi |
|---|---:|---:|---:|
| NORM | 52 + 42,75 | 46 + 37,625 | +400,50 |
| ROOT și CENTRE | 44 + 44 | 44 + 44 | 0 |
| DIV1 și codarea scalei | 150 + 181,5 | 150 + 181,5 | 0 |
| DIV2 | 122 + 121 | 121 + 120 | +72 |
| Corecția de ordin superior | 56 + 63 | 56 + 63,5 | −18 |
| MAIN | 186 + 229,25 | 185 + 211,96875 | +658,125 |
| END, inclusiv refacerea locală | 132,5 | 126 | +234 |
| Costul unghiurilor și T directe | 239,03153 | 239,05101 | −0,701 |
| **Total** | **59.869,135** | **58.523,211** | **+1.345,924** |

**94,5% din diferența pe MAIN apare la retur.** Numai în 12 adunări omoloage se plătesc 123 de produse la noi și 114 în circuitul public. În fiecare rând ambele au 8 produse necondiționate. Noi mai plătim în medie 2,25 pentru curățare, ei 1,5. În acel interval ei au patru qubiți temporari la zero, noi trei. Această interpretare are și un test cauzal în secțiunea 5.

## 4. Ce fac diferit autorii circuitului public

**Păstrează un semnal ieftin până când acesta le folosește în altă etapă.** La intrarea în ROOT, registrele de date de 22 de biți coincid pe 3.133.449 din 3.133.452 de x. Excepțiile sunt 1, 2 și 3. În circuitul public, pe acele intrări apare `x << 18`. La noi apar 4.194.301, 1.527.887 și 1.600.561. Circuitul public păstrează în plus pe q32 indicatorul `x ≤ 15` și îl folosește la comprimarea scalei. La intrarea în DIV2, cei trei biți de scală coincid pe tot domeniul.

Mai târziu, instrucțiunea 9150 combină q32 cu q27 prin XOR. La 9151, q32 este măsurat și eliberat. La 12311, același indicator se găsește pe q20, iar rezultatul măsurării de la 9151 controlează o corecție Z pe q20. Am verificat egalitatea celor două semnale pentru toate intrările, cu două istorii fixe de măsurare. Numerotarea începe de la zero și exclude cele 23 de directive de registru. Acest test urmărește datele, nu demonstrează prin el însuși toate fazele pe toate ramurile.

**Aleg împreună permutarea, valorile intermediare și ordinea de ștergere.** În [Phase Checks V12](https://www.kaggle.com/code/atakanaldemir/qcc-phase-checks-and-shorter-xor-networks?scriptVersionId=388844309), un produs folosit pentru schimbarea a două poziții contribuie și la alte parități. Este posibil prin XOR înainte și după produs. În [One Square V5](https://www.kaggle.com/code/atakanaldemir/qcc-one-square-two-xor-networks?scriptVersionId=389476004), o retenție mai lungă a unui transport reduce costul unei alte ramuri. În [Carry Paths](https://www.kaggle.com/code/atakanaldemir/qcc-carry-paths-and-phase-budgets?scriptVersionId=389564710), o măsurare mai devreme permite recalcularea unui transport numai la nevoie.

Noi folosim deja această idee în câteva locuri. [Trecerea key9 → key11](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/RESEARCH_DOSSIER_INVSQRT_SUB55K.md:321) a câștigat circa 267 de puncte printr-o proiecție de 24 de biți la calcul și 23 la restaurare. [Trecerea key12 → key13](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/RESEARCH_DOSSIER_INVSQRT_SUB55K.md:464) a mutat o corecție pentru x = 4 în rețeaua finală și a câștigat 72 de puncte. Aceeași alegere a afectat și x = 7 și 10. Toate trei au rămas în toleranță.

## 5. Experiment nou pe key13

Am lăsat neschimbate aritmetica directă și unghiurile. Am oferit planificatorului încă o poziție temporară numai la returul celor șapte pași finali și al celor 12 rânduri din MAIN. [Scriptul](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/probe_window.py) regenerează mai întâi martorul original octet cu octet. Varianta de control alocă fizic q36, deci ajunge la Q = 37.

| Element | key13 | Control | Economie brută |
|---|---:|---:|---:|
| 12 rânduri principale la retur | 123 | 114 | 9 |
| Ultimii șapte pași la retur | 40,75 | 38,5 | 2,25 |
| Toată aritmetica după simplificare | 1.424 | 1.412,75 | 11,25 |
| Scor așteptat | 59.869,13 | 61.115,92 | −1.246,78 |

[Controlul Q37](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/recheck_Q37.json) trece toate intrările la o măsurare pe x. La aceeași lățime de 36, economia brută ar valora **405 puncte**, înainte de costul eliberării și refacerii poziției. Q37 este un instrument de diagnostic.

**Candidatul q26.** În key13, 3.239 de instrucțiuni consecutive, de la 8184 până la 11422 inclusiv, nu ating q26. Acest qubit este 1 pentru 1.537.196 de intrări. Ar trebui măsurat, folosit ca temporar, refăcut exact înainte de 11423 și compensat semnul. [Sondajul pe tot domeniul](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/window.json) a dat rezultatele de mai jos.

| Date disponibile la refacere | Adrese distincte | Adrese contradictorii |
|---|---:|---:|
| q15…q21 | 128 | 31 |
| q15…q21 și q34 | 191 | 0 |
| q15…q21, q34 și q27 | 255 | 0 |

De exemplu, x = 4.225 și x = 67 coincid pe cei șapte biți ai divizorului, dar cer valori opuse pe q26. Adăugarea lui q34 elimină ambiguitatea. Asta dovedește că valoarea este determinată de cele opt intrări. Rămâne de găsit o implementare ieftină.

### Cât poate salva refacerea separată

Am demonstrat că **sunt necesare cel puțin patru produse** pentru a calcula separat q26 la această frontieră din celelalte valori simultan prezente. Se presupun starea celorlalte fire din key13 la 11423, q26 gol și absența unui rezultat auxiliar nou păstrat din pașii anteriori.

Fixăm rezultatele măsurărilor. Între produse, transformările biților sunt afine peste GF(2). Un circuit cu t produse folosește cel mult 2t forme liniare ale biților inițiali ca părți ale operanzilor, pe lângă produsele anterioare. Un CSWAP folosește controlul și diferența XOR a celor două date. Dacă o diferență între două intrări anulează toate formele, toate produsele coincid prin inducție. Diferența ieșirii trebuie atunci să fie constantă pentru acea deplasare.

Am găsit un spațiu de deplasări de dimensiune 8. Pentru fiecare dintre cele 255 de deplasări nenule avem două perechi de intrări legale. Biții disponibili au aceeași diferență în ambele perechi, dar diferența cerută pe q26 este 0 într-o pereche și 1 în cealaltă. Trei produse ar lăsa cel puțin două dimensiuni în nucleul comun, în contradicție cu martorii. [Cele 510 perechi](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/q26_witness.json) folosesc 852 de intrări distincte. Un [al doilea simulator pe KMX](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/check_witness.py) a confirmat perechile cu [trei istorii de măsurare](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/check_witness.json).

La prețul actual al fazei și cu aceeași planificare, economia netă maximă în acest model este de 11,25 − 4 = 7,25 produse. Cel mai optimist scor este **59.608,13**, chiar dacă toate celelalte costuri suplimentare ar fi zero. Patru este o limită inferioară, nu o construcție. O reprezentare nouă care transmite deja o parte din valoare sau care o consumă împreună cu prima adunare schimbă ipoteza demonstrației.

### O capcană din planificator

Pentru cele 12 rânduri, [planificatorul static](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/vendor/invsqrt_fc_narrow.py:428) estimează 10,5 produse cu trei temporare și 9,5 cu patru. În [circuitul efectiv emis](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/core.py:360) avem 10,25 și 9,5. În timpul emiterii, [o reconstrucție poate stinge și o corecție de semn mai veche](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/vendor/invsqrt_fc_narrow.py:378). Un filtru bazat doar pe estimarea statică ar prezice 12 produse economisite pe cele 12 rânduri. [Testul controlat](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/window.json) arată 9, o diferență de **108 puncte**. Scorul final key13 ține deja cont de acest efect. Riscul apare când alegem dinainte ce variante merită construite.

Și documentația păstrează o versiune veche. [README-ul din key13](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/key13/README.md:27) descrie în continuare schimbările din #69. Pentru a relua căutarea aș fixa hashul binarului, registrul de costuri și comparația pe aceleași intrări înainte să interpretez numele unei variante.

## 6. Ce aș schimba în căutare

**Primul experiment ar reuni END cu returul MAIN până la rândul 12.** Aș lăsa libere alegerea bitului măsurat, paritatea păstrată în locul lui și ordinea de reconstrucție. Aș cere aceleași valori pe fire la ieșirea din rândul 12 și același efect total asupra fazei. În interior merită permisă o reprezentare diferită. Scopul este să folosim al patrulea temporar pe cele 12 rânduri și să integrăm refacerea în adunarea care consumă bitul. O refacere separată beneficiază de cel mult 11,25 produse brute. La 36 de qubiți sunt necesare peste 7,476 echivalente nete ca să coborâm sub 59.600.

**Al doilea experiment ar reuni normalizarea cu tratarea intrărilor mici, comprimarea scalei și decodarea finală.** Aș testa același semnal pentru 1…15 la mai multe momente și aș permite ca un produs să contribuie la mai multe ieșiri prin XOR. Aș puncta împreună NORM, DIV1, FOLD_K și END, inclusiv toate corecțiile la retur. Varianta publică ocupă o poziție suplimentară la început. Costul ei în etapa următoare trebuie inclus înainte de a credita cele 11,125 produse din NORM. Cele două experimente ating END, deci câștigurile lor nu pot fi adunate înainte de integrare.

Aș elimina din prima rundă trei piste care au date contrare clare.

- **Încă o rotație eliminată izolat.** [Varianta cu 32](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/vqk_c32a.json) a punctat 60.726,47. Cele 29 de produse suplimentare față de key12 au depășit economia de fază.
- **Un număr mai mic de comutări cu aceleași ieșiri obligatorii.** [Cele două variante cu 28 de comutări în partea centrală](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/council_01/astra_norm/REPORT.md) au costat cu 2,25 produse mai mult după refacerea completă.
- **Un singur bloc de 35 de qubiți.** Douăsprezece etape din registrul key13 ating 36. La Q35, pentru a bate costul public ar încăpea doar 9,06 echivalente suplimentare în tot circuitul. Ar fi nevoie de un plan de memorie pentru toate etapele.

**Pragul corect pentru a depăși exemplarul public este de peste 37,3868 echivalente nete la Q36.** Egalarea exactă a celor trei costuri estimate pentru MAIN, NORM și END ar duce la aproximativ 58.576,51. Ar rămâne circa 53,30 puncte. Pentru 55.000 trebuie economisite peste 135,25 echivalente, deci actuala comparație explică doar o parte din drumul până acolo.

## Reproducere și limite

[Datele agregate](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/audit.json) conțin hashurile, intervalele și costurile. [Contorul](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/inspect_inv.py) urmărește ramurile condiționate și suprascrierile biților clasici. Verificarea presupune măsurări HMR independente pe ramura activă. Costul rotațiilor folosește marja determinată pe domeniul întreg. Pentru circuitul public, marja și prețul corespund ambelor rapoarte complete publicate. Verificările intermediare ale stării clasice folosesc rezultatele HMR toate zero și toate unu. Acestea nu epuizează toate combinațiile de măsurări.

În directorul acestui raport, cu rezultatele vqk păstrate, se pot rula în ordine comenzile de mai jos. Scripturile citesc sursele din proiectul original și scriu numai în directorul separat de analiză.

```powershell
python -B inspect_inv.py
python -B probe_window.py
python -B audit_compare.py
python -B check_witness.py
```

[Rezultatul local key13](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/recheck_key13.json), [cel public](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/recheck_2f35.json) și [controlul](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/public/compare/recheck_Q37.json) au fost obținute cu `vqk verify invsqrt <binar> --threads 1 --shots-per-x 1`. Nicio modificare în proiectul de concurs, nicio promovare și nicio trimitere pe Kaggle.
