# InvSqrt sub 58.000 · rezultate din 29 decembrie 2026

**Cel mai bun circuit complet din această rundă are scorul așteptat 59.755,83993.** Verificatorul Google rulat local a dat PASS și 59.755,83942 la 64 de măsurări pe intrare. Pentru a trece sub 58.000 la 36 de qubiți trebuie să economisim încă peste 48,77333 echivalente Toffoli. Niciun circuit nu a fost trimis extern.

Rezultatul structural este o împărțire nouă pe 35 de qubiți. Am construit și verificat ambele părți ale circuitului care înconjoară corecția. Fiecare își restabilește intrările și eliberează memoria temporară. **Corecția are un buget de 95,330817 produse pentru ambele sensuri.** Varianta care încheie pătratul pe șase biți înaintea celorlalte operații cere cel puțin 114,75 cu blocurile măsurate. Cifra de 57.300 din studiul preliminar presupunea economii netestate și costuri proiectate.

## 1. Ce putem rula integral

| Circuit | Q | Aritmetică medie | Fază | Scor așteptat |
|---|---:|---:|---:|---:|
| Referința locală `fusion36` | 36 | 1.422 | 238,884443 | 59.791,83993 |
| `skip`, cu două modificări în DIV1 | 36 | 1.421 | 238,884443 | 59.755,83993 |

Folosesc produse Toffoli echivalente, inclusiv probabilitățile ramurilor de măsurare. O poartă T directă valorează 0,25 în coloana de fază. Scorul este numărul de qubiți înmulțit cu suma celor două costuri. Verificarea cu eșantionare poate devia ușor de la medie.

* [Circuitul KMB](skip/output/invsqrt.kmb) are SHA-256 `df43e6992f94bb2a46a7192a71eaf728d7d7718096f69abb35ed99cf1b36e06a`. Am regenerat fișierul din surse și am verificat că reprezentarea KMX se recodifică identic.
* [Rezultatul Google](skip/output/google64.json) acoperă 200.540.928 de rulări, pe toate cele 3.133.452 de intrări. Raportul maxim eroare/toleranță este 0,9990484567, la x = 732. [vqk](skip/output/vqk.json) a trecut separat cu o măsurare pe intrare.
* [Verificarea semnelor](skip/output/measurement_proof.json) tratează cele opt combinații ale celor trei măsurări de depășire și verifică prin coeficienți restul măsurărilor. [Verificarea domeniului](skip/output/domain.json) a confirmat toate cele 33 de controale, faza, restabilirea intrării și memoria curată. Marja minimă absolută este 38.669.880 unități de 2⁻⁶⁴ ture, la x = 346.169.
* Cele două piste DIV1 și skip-carry au exploatat independent aceleași identități afine ale firelor joase la întoarcere. Rândurile 6 și 7 economisesc fiecare 0,5 produse. Am păstrat varianta cu 1.202 măsurări și 21.843 de operații. [Costurile pe etape](skip/output/stages.json) includ o singură dată economia totală de 36 de puncte.

## 2. Unde se consumă bugetul la 35 de qubiți

Am ales varianta cu șase biți variabili ai divizorului, cinci biți fracționari în prima împărțire și unul în a doua. Cu q între 64 și 127 folosim v = q − 64 și d = 2q + 1. Prin P notez rezultatul semnat pe 20 de biți după codificarea scalei.

| Bloc emis | Produse dus și întors | Starea verificării |
|---|---:|---|
| Normalizare, extragerea rădăcinii și centrarea | 165 | 95 + 54 + 16 |
| DIV1, inclusiv refacerea celor doi biți joși | 381 | 161 + 220 |
| DIV2 și refacerea ultimului bit fracționar | 246,5 | 117 + 124,5 + 5 |
| Comprimarea și refacerea scalei | 17 | 1 + 16 |
| **Prima parte** | **809,5** | [KMX](m6_0/u5_front.kmx) și [cost](m6_0/u5_front.json) |
| Inițializarea împărțirii principale | 91 | 42 + 49 |
| Cele 14 rânduri și 6 rânduri finale | 274,5 | 217 + 57,5 |
| Cifrele înalte, scara și aplicarea fazelor | 146 | 7 + 15 + 101 + 9,5 + 13,5 |
| **A doua parte** | **511,5** | [KMX cu T contabilizat în prima parte](m6_0/back_without_t.kmx) |
| Costul celor 33 de rotații și al porții T | 240,812040 | Aceeași bază de unghiuri pe domeniul întreg |
| **Buget strict disponibil** | **< 95,330817294** | 58.000 / 35 − 809,5 − 511,5 − 240,812039849 |

[Verificarea celor două fișiere](m6_0/u5_bridge.json) citește porțile prin QHDL. Am oprit primul circuit la operația 5.226 și am extras P, v și min(k,7). Toate cele șase fire rămase sunt zero. Am calculat conversia intermediară în numere întregi și am rulat al doilea circuit. Am verificat apoi inversa, faza totală față de referința calculată cu rădăcină întreagă și toți coeficienții semnelor de măsurare din cele două programe.

Cele 3.133.452 de stări de intrare în partea a doua sunt distincte. Marja minimă este 28.958.391 la x = 1.075.946. Raportul maxim eroare/toleranță este 0,9999543821. **Legătura dintre cele două fișiere este software.** Nu avem încă un KMB complet pentru 35 de qubiți sau un scor al verificatorului oficial pentru această arhitectură.

Am măsurat și varianta de control cu trei resturi și bitul superior al scalei păstrate [până la inversă](m6_0/bridge.json). Aceasta costa 792,125 în prima parte. [Prima versiune cu șase fire curate](m6_0/clean_bridge.json) costa 812,25. Eliberarea firelor a costat net 20,125. În versiunea U5 am redus ulterior costul normalizării cu 2,75. Reconstituirea primelor două resturi a costat 21 și a permis o reducere de 20,875 în DIV2. Am recuperat un al treilea rest dintr-o formă pătratică de rang multiplicativ cinci. Clasificatorul scalei folosește doar informație din P și v când scara saturată este 7.

### Codificarea care face conversia injectivă

Scriem P = 64T + L, unde 0 ≤ L < 64. S(T) este pătratul calculat cu termenii bipolari și rotunjirea la jumătate de unitate din [modelul numeric](../neon58_short/test_breakthrough.py). C(T) este [corecția binomială pe șapte biți](../neon58_short/verify_a1_pass.py), cu valoarea pozitivă limitată superior la 60. Am ales

    F(T) = 2 floor((S(T) + min(C(T),60) + 1) / 2) + (T mod 2)
    U    = 2P + F(T)

Paritatea lui U recuperează direct paritatea lui T. Pentru T cu aceeași paritate, intervalele [128T + F(T), 128T + F(T) + 126] sunt disjuncte. [Testul de inversare](short_bridge.py) verifică separarea intervalelor și recuperarea lui P. Am verificat injectivitatea pe toate cele 2²⁰ valori ale lui P. Încadrarea în 21 de biți semnați a fost verificată pe intrările legale ale problemei.

Formula inițială fără paritate pierde 2.048 de valori distincte pe grila completă P. Pe domeniul concursului, păstrarea lui v și a scalei separa deja stările. Avantajul parității este că acum P se poate recupera din U singur. Am păstrat paritatea până în împărțirea principală, unde 60 de CNOT-uri o transformă în ultimul bit de precizie. Inversa reface paritatea. Limitarea termenului pozitiv la 60 elimină nouă depășiri și restrânge cifra superioară H la intervalul 16…31. U ajunge între −1.032.379 și 1.048.574.

Dintr-un singur bit vizibil al câtului, e = (Y >> 20) & 1, se poate verifica exact H = floor((16.384 + d(1 − 2e)) / (4d)). În circuit, proiecția pe 24 de biți la dus și 23 la întors permite refolosirea controlului cifrelor superioare. Am verificat separat [varianta cu faza calculată integral la sfârșit](m6_0/backend.json), care costă 512,5. Mutarea porții T în normalizare economisește un produs. A doua variantă, cu doi biți fracționari la DIV2, a obținut [marja de 43.713.178](m6_1/backend.json) în partea finală. Costul primei părți de mai sus aparține exclusiv variantei cu un bit fracționar.

### De ce un pătrat separat ratează ținta

Am implementat [compresia celor două coloane joase](short_compress.py) folosind identitatea pentru transportul a trei biți, maj(a,b,c) = c XOR ((a XOR c) AND (b XOR c)). Transporturile intră direct în șase adunări. Blocul restabilește toate firele temporare. Am verificat aritmetica și inversa pe 1.048.576 de valori. Emiterea directă cu biții joși păstrați costă 102,5. [Versiunea cu rezultat pe șase biți](m6_0/compress6.json) costă 77,75, iar [versiunea cu al șaptelea bit](m6_0/compress7.json) costă 96,75.

După prima variantă păstrăm numai T, W = (L + floor((S + 1)/2)) mod 64, v și scara saturată. Comparăm acest set A cu setul B cerut de circuitul următor, format din U, v și scara saturată. Considerăm funcțiile logice ale firelor pe 49 de intrări legale, cu o coloană suplimentară de unu.

| Spațiu generat peste GF(2) | Rang |
|---|---:|
| A | 30 |
| B | 31 |
| A împreună cu B | 49 |

Un CNOT sau un X nu mărește spațiul afin. Un produs adaugă cel mult o direcție nouă. Un schimb controlat depune același produs în cele două destinații. Fixând rezultatele măsurărilor, aceeași limită se aplică pe fiecare ramură. Așadar conversia separată cere cel puțin 49 − 30 = 19 produse înainte și 49 − 31 = 18 la întoarcere. [Certificatul](m6_0/u5_bound.json) se recalculează cu [short_bound.py](short_bound.py).

Rămân 17,580817 după blocul de 77,75, față de minimum 37. **Scorul ar fi cel puțin 58.679,67** dacă păstrăm cele două circuite exterioare, aceste unghiuri și ambele interfețe curate. Limita este locală. Nu exclude o reprezentare care mută operații peste granițele blocurilor.

### Ce merită construit mai departe

Aș păstra formula injectivă și aș elimina starea W. Pentru c = min(C,60), suma de introdus în partea de sus a lui U conține termenul de transport ((S+1) mod 2) · (c mod 2). Acesta se formează chiar în coloana în care se combină ultimele transporturi ale pătratului. Merită sintetizată direct transformarea (T,L) → (U >> 1,T mod 2), cu bitul de paritate folosit și la inversă. Testul decisiv este un cost total sub 95,330817, cu șase fire curate la intrare și cinci la ieșire. La o implementare separată cu ambele interfețe fixe, pătratul ar trebui să scadă sub 58,330817 chiar dacă restul atinge limita de rang.

## 3. Celelalte piste și limitele lor

### Normalizarea cu cinci semnale

[Pista NORM](../neon58_norm/REPORT.md) a găsit o rută inversă cu patru biți de scară și un singur produs, f₁ AND f₂. Pe 36 de qubiți, prețul refacerii semnelor schimbă economia de două produse într-o pierdere netă de 0,25. Am reconstruit atât [U5 singur](u5/output/google1.json), cât și [U5 cu modificările DIV1](skip_u5/output/google1.json). Ambele trec verificatorul Google și vqk la o măsurare pe intrare. Scorurile așteptate sunt 59.800,83993 și 59.764,83993, fiecare cu 9 puncte peste controlul corespunzător.

[Adaptarea la 35 de qubiți](short_u5.py) păstrează cele trei cazuri mici și faza specifice lui m = 6. Am amânat materializarea primului semnal de prag până după eliberarea parității impare. Inversa coboară de la 45,75 la 43 de produse. Diferența de 2,75 echivalează cu 96,25 puncte dacă restul circuitului rămâne identic. Am verificat pe tot domeniul că interfața rămâne aceeași. Limita de rang folosește aceleași 49 de intrări.

### Alte rezultate

* [MAIN](../neon58_main/REPORT.md) a recuperat un al patrulea fir de transport pe 19 rânduri. Economia brută este 11,25, refacerea costă 18. Rezultatul integral așteptat urcă la 60.034,84. [END](../neon58_end/REPORT.md) a obținut 126 în loc de 131,5 numai cu un fir suplimentar în experimentul de 37 de qubiți. Nu am transferat aceste economii în calculul pe 36.
* [Skip-carry](../neon58_skip/REPORT.md) și [DIV1](../neon58_div/REPORT.md) au produs două realizări ale aceleiași economii. Estimarea inițială de 0,5 × 40 presupunea o schemă de adunare diferită de cea utilizată efectiv. [Certificatul pe 32 de intrări](tail_free.json) exclude și înlocuirea ultimului selector din DIV2 cu v6, chiar cu ultimul bit din U ales liber, când păstrăm restul traseului și aceleași 33 de funcții de fază.
* Pentru [primitivele aritmetice](../neon58_primitive/REPORT.md), adunarea cu constantă nu acoperă operanzii variabili din CENTRE. La divizorul de 9 biți, exemplul COMP-N-SUB consumă 32 de produse față de 16 sau 18,25 în rândurile curente. Am tratat separat ipotezele din [Khattar și Gidney](https://arxiv.org/abs/2407.17966), [Gidney](https://arxiv.org/abs/2507.23079) și [Mukhopadhyay, Gheorghiu și Krovi](https://arxiv.org/abs/2603.18110). Costurile citate aici provin din programele locale.
* [Radix 4](../neon58_radix/REPORT.md) a costat 47,5 produse pentru două cifre semnate, plus pregătirea lui 3d, față de 32 sau 36,5. Pe rândurile 8 și 7 din MAIN, toate cele 131.072 de perechi de divizor și rest local apar efectiv. [Paritatea bitului superior](cube.json) dă gradul 17 și cel puțin 16 produse la dus, exact cât folosim. Aceasta privește rândurile cu aceeași ieșire locală, fără alte semnale neliniare păstrate.
* Pe [35 de qubiți cu divizorul vechi](../neon58_width/REPORT.md), selecția separată Q11(v,semnul lui U) cere [cel puțin 10 produse](planes.json), iar bugetul optimist era de 8,946. În varianta proprie cu centru impar am recuperat cifrele înalte din v și șase biți ai câtului. Dintre [720 de ordini](frames.json), numai ordinea descrescătoare permite toate cele șase actualizări din v și bitul superior al restului. Partea aritmetică a costat 75,25, cu actualizările furnizate din exterior. Calculul lor separat și oglindit cere cel puțin 64 de produse pe acest set de intrări, față de un buget de 46,696.
* [Divizorul scurt](../neon58_short/REPORT.md) a dat ideea binomială folosită în secțiunea 2. Pentru m = 5, variantele testate au ratat precizia. Estimările de 347,5 pentru DIV1 și 95,75 pentru FIVE de la m = 6 foloseau adunătoare aproximând lățimile. Am măsurat separat operațiile reale și am verificat valorile la ieșire. Tabelele preliminare ale agenților rămân documente de lucru.
* Pentru faza originală, [665 de intrări distincte](proof.json) sunt suficiente pentru a exclude ștergerea oricărei rotații sau înlocuirea oricărei perechi printr-o singură funcție booleană a perechii. Am acoperit 528 × 16 = 8.448 de cazuri. O combinație întreagă cu suma coeficienților zero anulează toate coloanele supraviețuitoare. Distanța referinței ponderate față de un multiplu de 1/8 tură depășește toleranța ponderată. Martorii rămân valizi indiferent de alegerea bitului U0. Cu toate cele 33 de controale fixe, un certificat separat pe 29 de intrări limitează câștigul din recalibrare la 91,51 puncte pentru 36 de qubiți. Rezultatele se aplică numai bazei originale.

## 4. Reproducere

Toate cele nouă piste s-au încheiat. [Metadatele de execuție](agents.json) confirmă `gemini-4-neon-xhigh` pentru fiecare.

Am folosit Python 3.13.7, NumPy 2.5.5 și SciPy 1.18.1. Din directorul `architecture/council58`, comenzile următoare verifică rezultatele și refac prototipurile. Fișierele cache NumPy sunt regenerate local. Directorul `skip` este inclus și poate fi reconstruit cu `python -B build.py` apoi `python -B ledger.py` din interiorul lui.

```text
python -B results.py
python -B check_merge.py
python -B tail_bound.py
python -B short_bound.py --u5
python -B short_clean.py --u5
python -B short_end.py
python -B short_compress.py
python -B short_bridge.py --u5
```

Ultima comandă necesită variabila `QHDL_SCRIPTS` către directorul extern cu `qhdl_bitsim.py`. Pentru regenerarea celei de-a doua părți fără T, se rulează `python -B short_bridge.py` înaintea variantei `--u5`. În WSL, `SHOTS=64 WORKERS=4 bash replay.sh skip/output` folosește instalarea locală a verificatorului și vqk. Pentru un test proaspăt se copiază doar KMX și KMB într-un director nou și se dă acel director ca argument. Scriptul verifică hashurile rezultatelor deja existente.

Arhiva păstrează licențele, sursele proprii, materialele de lucru ale pistelor încheiate și manifestul SHA-256. Verificatorul Google, vqk, QHDL și mediul Python sunt dependențe externe. Singurul candidat complet recomandat din această rundă este [skip/output/invsqrt.kmb](skip/output/invsqrt.kmb).

