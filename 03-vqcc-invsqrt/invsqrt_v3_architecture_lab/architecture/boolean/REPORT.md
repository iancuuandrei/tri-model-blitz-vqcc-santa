# InvSqrt · Sinteza booleană a împărțirii 9 + 10

**Rezultat.** Cel mai bun circuit din experiment are 44 de qubiți și un scor așteptat de **93.688,13**. Verificatorul Google local a măsurat 93.688,20. Controlul anterior de 36 de qubiți rămâne la [59.791,84](../chair/fusion36/output/stages.json). Nu am coborât sub 58.000.

Am înlocuit ambele funcții întregi rămase în simulatorul hibrid. Circuitul de 36 de qubiți recalculează cei trei biți la retur, iar variantele mai late îi păstrează în trei poziții rezervate. Toate fișierele de mai jos sunt circuite complete.

| Implementare | Q | Transformare dus | Retur | Refacere biți | Cost nou total | Scor așteptat | Google local |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Cu refolosirea firelor](reuse/invsqrt.kmb) | 44 | 325 | 327 | 0 | **652** | **93.688,13** | 93.688,20 |
| [Aceeași regulă, păstrare](best/invsqrt.kmb) | 43 | 350 | 353 | 0 | 703 | 96.450,11 | 96.449,99 |
| [Regula de 116 frunze, păstrare](q43/invsqrt.kmb) | 43 | 383 | 386 | 0 | 769 | 99.213,25 | 99.213,26 |
| [Regula de 116 frunze, recuperare](q36/invsqrt.kmb) | 36 | 1.126 | 1.134,25 | 4.106 | 6.366,25 | 284.563,25 | 284.563,15 |
| [Sinteză directă a celor 13 ieșiri](direct287/invsqrt.kmb) | 287 | 355 | 355 | 0 | 710 | 650.241,45 | 650.240,72 |

„Cost nou total” acoperă transformarea restului, inversa sa și decodarea celor trei biți, în echivalenți Toffoli. Include operațiile condiționate de măsurători la probabilitățile lor de execuție. Zero la refacere înseamnă că prețul este plătit în lățimea circuitului. [Scoruri, prețuri și SHA-256](results.json) · [Verificarea formatelor](roundtrip.json)

## 1. Ce a ieșit din sinteza directă

În [joint_dag.py](joint_dag.py) am generat un graf comun XOR–AND pentru cei 13 biți variabili ai lui R/2. Biții de produs ai pătratului, termenii mici și coloanele corecției sunt comprimate împreună. Nu apare un registru separat pentru pătrat, pentru T sau pentru corecția K. Graful produce ieșirile în **244 de produse**. Alte **111 produse** eliberează cele șapte poziții independente ale vechiului rest. Inversa blocului consumă încă 355. Păstrarea produselor temporare pentru ștergerea lor prin măsurători ridică vârful la 287 de qubiți. [Cost detaliat](direct287/cost.json)

Pe 36 și 43 de qubiți am sintetizat aceleași valori numerice cu o programare diferită. Aceasta folosește porți locale pentru coloane, transporturi și bucăți ale termenului pătratic. Cele două variante au unghiurile recalibrate. La 36 de qubiți rămân strict sub **72,826284** produse pentru cele două blocuri. Bugetul anterior de 67,652976 presupunea o altă marjă de fază. Raportul dintre costul efectiv și bugetul actual este aproximativ 87,4.

| Componentă pe 36 de qubiți | Produse |
|---|---:|
| Corecția și transporturile joase, ambele sensuri | 618 |
| Deplasarea și operațiile liniare | 152,25 |
| Coloanele pătratice | 1.490 |
| Recuperarea semnului și a celor doi biți ai restului | 4.106 |
| **Totalul blocurilor sintetizate** | **6.366,25** |

Doar recuperarea reprezintă 64,5% din acest total. Costurile vechilor segmente liniare și ale îmbinării însumează 313,25. Celelalte etape consumă 987, iar faza costă 238,03482755. Împreună dau 36 × (6.366,25 + 313,25 + 987 + 238,03482755) = 284.563,25.

## 2. Cum am eliminat o evaluare a corecției

Fie d = 2q + 1, m = ⌊4g/d⌋, z = 2m+1 și a = 8g−zd. Trebuie calculată expresia

    R/2 = 4(a+d) − S − sign(z) T
    S = ⌊(3z²+64)/128⌋.

Adresa lui T conține cinci biți de amplitudine, cinci de rest și patru de divizor. Pentru fiecare dintre cele 12.800 de celule accesibile am testat ce valori păstrează faza în toleranță. [Programarea dinamică](trees.cpp) poate testa oricare dintre cei 14 biți la fiecare nod. [Căutarea](joint_search.py) permite și o deplasare condiționată a termenului de rest. Nodurile comune produc simultan biți pentru mai multe ieșiri.

Observația centrală este că y = (a−1)/2 satisface

    y = −1−m−q−2mq  (mod 4)
    y mod 4 = NOT(m XOR q) mod 4.

Transportul din bitul zero al lui m+q este exact bitul anulat de termenul 2mq. Cele două poziții joase devin astfel disponibile prin operații afine. Am putut depune doi biți de transport direct pe ele. Prima implementare recitea arborele pentru a-i șterge. [Programarea în spațiu limitat](narrow.py) elimină acea citire.

Pentru inversa grafului direct folosim aceeași congruență. Din v = R/2 + S − 4d = 4a − sign(z)T, scădem 4(a mod 8), cunoscut din m și q. Cu T între −19 și 7, adăugăm 7 dacă z este pozitiv sau 19 dacă este negativ. Partea rămasă peste multiplul de 32 este în intervalul 0…26. Deplasarea cu cinci poziții ne restituie exact a >> 3.

## 3. Cum funcționează decodorul pe 36 de qubiți

La intrarea în DIV2 măsurăm semnul suprapunerii și două poziții din restul final. La întoarcere, [decode.py](decode.py) refolosește temporar cifrele joase ale lui D pentru a calcula un rest cu precizie redusă. Prima țintă devine chiar semnul cuvântului de comparație. După calcularea celorlalte două ținte anulăm operațiile la o lățime cu un bit mai mică. Astfel păstrăm semnul, fără o copie suplimentară.

[threshold.py](threshold.py) alege coeficienții unui polinom întreg pentru cele 513 combinații de intrare accesibile decodorului. Fiecare coeficient trebuie să permită aceeași decizie și adresă. Nu îi cerem să aproximeze pătratul mai precis decât este necesar. Verificarea pe întregul domeniu acoperă separat semnul, adresa, cei doi biți intermediari, intrările restaurate, auxiliarele și fazele de măsurare. [Rezultate interne](checks.json)

## 4. Ce îmbunătățește scorul pe 44 de qubiți

A doua căutare a folosit unghiurile recalculate și a eliminat cerința de compatibilitate cu decodorul, deoarece acești trei biți sunt păstrați. Am obținut o regulă de 83 de frunze. Nu presupunem că această regulă poate înlocui direct varianta care eliberează și reface biții.

Cu aceeași regulă și aceleași unghiuri pe 43 de qubiți, prețul transformării este 703. Cu refolosirea firelor libere la retur, celelalte etape scad de la 987 la 945,5, iar segmentele liniare și îmbinarea scad de la 313,25 la 292. Pe aceiași 43 de qubiți, scorul analitic scade de la 96.450,11 la 93.751,86. Al 44-lea qubit permite o altă împărțire a coloanelor. Transformarea scade de la 703 la 652 și scorul ajunge la 93.688,13.

Am compilat variantele de la 39 la 50 de qubiți, iar pentru minim am emis și verificat fișierul complet. [Căutarea pe lățimi](widths.json) · [Detaliile pe 44 de qubiți](reuse/cost.json) · [Verificarea celor două transferuri](checks83.json)

    44 × (325 + 327 + 292 + 945,5 + 239,77571955) = 93.688,13.

În această configurație, chiar eliminarea gratuită a celor 652 de produse ar lăsa scorul la 65.000,13. Lățimea și costul etapelor rămase exclud pragul de 58.000 pe acest traseu. Câștigul față de [varianta precedentă de 43 de qubiți](../direct/results.json) este 1.386,26 puncte în scorul așteptat. Față de controlul de 59.791,84 pierdem 33.896,29.

## 5. O limită inferioară cu ipoteze explicite

[Certificatul](bounds.json) păstrează unghiurile recalibrate pentru varianta de 36 de qubiți, convenția celor 14 biți și intervalul −19…7 al lui T. Nu impune condițiile suplimentare de retur. Pentru fiecare dintre cele șase deplasări testate, optimizăm complet ordinea interogărilor de câte un bit. Un subarbore devine o singură frunză dacă există o ieșire comună admisă pentru toate celulele sale. În caz contrar alegem împărțirea care minimizează suma celor două costuri. Celulele fizic inaccesibile sunt libere.

Minimul între cele șase familii este 72 de frunze. Dacă toate indicatoarele de frunză apar în spațiul liniar al firelor vizitate în fiecare sens, acestea dau cel puțin 72 de direcții independente peste GF(2). Frunzele inaccesibile se pot elimina. La intrare avem cel mult 28 de direcții incluzând constanta, folosind relația de paritate demonstrată mai sus. La ieșire avem cel mult 34. O poartă de produs adaugă cel mult o direcție la un istoric fix al măsurătorilor.

    (72 − 28) + (72 − 34) = 82 > 72,826284.

Cu blocurile și faza păstrate, aceasta dă un scor minim de 58.330,25 chiar înainte de un cost suplimentar al decodorului. Limita privește implementările care expun aceste indicatoare în ambele sensuri. Nu se extinde la toate rețelele XOR–AND, la alte coduri, la utilizarea unor auxiliare curate numai condiționat sau la alt set de unghiuri. Nu reprezintă o realizare de 82 de produse.

## Verificare și reproducere

Toate cele cinci circuite au trecut vqk și verificatorul Google local nemodificat, cu un eșantion de măsurători pentru fiecare dintre cele 3.133.452 de intrări și sarea implicită. Nu am rulat regimul de 64 de eșantioane și nu am trimis un circuit la concurs. Prețurile așteptate provin din auditarea instrucțiunilor KMX. Kickmix a citit ambele formate și le-a recodificat identic octet cu octet. Fișierele de verificare sunt lângă fiecare circuit.

Pentru a reconstrui în memorie toate cele cinci fișiere și a audita prețurile și hashurile, folosiți directorul boolean al arhivei cu Python, NumPy și SciPy. Fixați la 1 firele BLAS, OpenMP, MKL și NumExpr.

```text
python -B verify.py
python -B check.py
```

Intrările pentru compilare sunt incluse. Pentru refacerea etapelor finale într-o copie extrasă, comenzile următoare scriu din nou circuitele compacte.

```text
python -B finalize.py 36 43
python -B lastpass.py --emit
python -B recycle.py
```

Refacerea căutării inițiale de coeficienți necesită și g++ în mediul Windows. Se pot rula synthesis.py, decoder_fit.py, opt_tree.py, joint_search.py, selected.py --fit, finalize.py --fit, certificate.py și lastpass.py --search în această ordine. Căutarea poate alege alte soluții la schimbarea versiunilor bibliotecilor. Pentru compararea cu rezultatele înregistrate păstrați coeficienții incluși.

Cu Kickmix și instrumentele originale instalate se pot repeta verificările externe pentru circuitul ales.

```text
python -B roundtrip.py
vqk verify invsqrt reuse/invsqrt.kmb --threads 1 --shots-per-x 1
python -B verify_submission_invsqrt.py reuse/invsqrt.kmb --batch-size 6132 --max-workers 1 --shots-per-x 1
```

