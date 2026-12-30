# InvSqrt · Costul corecției în două perechi

**Scorul cel mai mic obținut cu această corecție este 115.048,57, pe 54 de qubiți.** Controlul rămâne la 59.791,84. Niciuna dintre variantele testate nu trece sub 58.000.

Cea mai ieftină implementare a operației locale consumă 316 produse echivalente pe un circuit de 76 de qubiți. Din acestea, 88 sunt cele două perechi propriu-zise. Aproape jumătate din costul corecției este generarea și ștergerea termenului constant T. În varianta de 36 de qubiți trebuie refăcute porțiuni din T și din operanzi pe parcurs.

## Rezultate pe circuitele complete

Scorul așteptat provine din instrucțiunile Kickmix, cu ponderile exacte ale condițiilor de măsurare. Coloana Google este scorul unei execuții locale a verificatorului nemodificat, cu un eșantion pe x. Diferențele mici provin din măsurătorile aleatorii.

| Q | Perechea 0–1 | Perechea 2–3 | Corecția dus | Retur | Corecția totală | Scor așteptat | Google local |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 36 | 1.285,625 | 1.110,375 | 3.846 | 4.931,125 | 8.777,125 | 370.751,55 | 370.751,36 |
| 54 | 98 | 110 | 413 | 196 | 609 | 115.048,57 | 115.048,90 |
| 71 | 41 | 49,5 | 212 | 108 | 320 | 130.748,57 | 130.749,21 |
| 76 | 41 | 47 | 212 | 104 | 316 | 139.652,22 | 139.652,37 |

Costurile celor două perechi includ întoarcerea lor și sunt deja incluse în corecția totală. Pe 36 de qubiți, restabilirea coloanelor fracționare este contabilizată separat în FRACTION_RESTORE. Fiecare variantă este o implementare concretă. Valorile nu sunt minime globale.

Calculele complete, hashurile SHA-256 și scorurile independente se află în [results.json](results.json). Fișierele KMB se pot deschide din [Q36](q36/invsqrt.kmb), [Q54](q54/invsqrt.kmb), [Q71](q71/invsqrt.kmb) și [Q76](q76/invsqrt.kmb).

## Unde s-a pierdut economia

În toate cele patru circuite am măsurat aceleași costuri în afara corecției.

| Etapă | Produse dus și întors |
|---|---:|
| Normalizare, rădăcină inițială și centrare | 182,75 |
| Cele două împărțiri liniare, cu semne și resturi | 514,5 |
| Codarea scalei după a doua împărțire | 20 |
| Împărțirea finală | 415,25 |
| Ieșire, decodare, rutare și restaurare | 153,5 |
| **Total înaintea corecției și fazei** | **1.286** |

Cele 33 de unghiuri fine, un T direct și marja de 63.973.028 unități de 2⁻⁶⁴ rotații costă 235,5291515. Formula rezultată este

    scor = Q × (1.286 + costul corecției + 235,5291515)

La 36 de qubiți avem nevoie de o corecție strict sub **89,58196** produse. Estimarea inițială de 121,58196 presupunea că scala va costa 10 și ieșirea 131,5. Cele două etape au adăugat 32 de produse față de acea estimare. Chiar cu prețul de 119 al corecției din control, celelalte etape ale noii implementări ar da 59.059,05.

În [Q76](q76/cost.json) termenul T costă 156, adunarea lui și rotunjirea 22, panta 28, cele două perechi 88, iar propagarea transportului 22. În [Q54](q54/cost.json), aceleași categorii costă 277, 22, 80, 208 și 22. În [Q36](q36/cost.json), T costă 4.867,5, perechile 2.396, refacerea părții fracționare 858 și transportul cu reconstrucție 655,625.

## Cum am implementat operația

Modelul de intrare este cel din studiul precedent, cu cele 256 de constante T, cele două ajustări D[50] = 3 și D[106] = 1 și unghiurile întregi recalibrate. P este un întreg cu semn pe 19 biți. I = (P >> 11)+128, K = (P >> 7) mod 16, r = K mod 2. Definim B = 32 + ⌊(3I+1)/4⌋ + D[I]. Pentru j în {0, 2} scriem

    m = B >> (4−j)
    b = (B >> (3−j)) mod 2
    C = 2^(3+j)
    L = 1 XOR Kⱼ XOR Kⱼ₊₁
    W = m−C + L·(2(m−C)+1)
    Aⱼ = (−1)^(Kⱼ₊₁+1) · (W+b)

Aⱼ este exact jumătate din suma celor două rânduri originale. Semnul este implementat prin complementarea acumulatorului, iar b intră direct în transportul adunării. Pentru ambele perechi suma originală este pară. Putem împărți T la doi prin trunchiere înainte de adunare.

    G = 8(P mod 128) + ⌊T[I]/2⌋ + 4(1−r) + A₀ + A₂
    U = 256⌊P/128⌋ + 2⌊G/8⌋ + r

În [multiply.py](multiply.py), Q54 transformă temporar prefixul I în 3I+129. Biții superiori dau panta înaintea celor două ajustări. Șapte măsurători ale transporturilor sunt rambursate explicit când refacem prefixul. Calculele pe Q71 și Q76 păstrează operanzii perechilor prin împărțirea finală. [streaming.py](streaming.py) generează T dintr-o rețea XOR–AND, grupează coloanele prin eliminare peste GF(2) și repară semnele la ștergere. Pe Q36 [compact.py](compact.py) acumulează cele două valori semnate din subcuvinte, cu numai trei cifre fracționare și paritatea transportului. În această versiune, coeficienții nu încap simultan în registre.

Am păstrat trei biți de scală prin corecție și am folosit decodoare pătratice exacte pe cele 255 de intrări ale clasei saturate. Codul experimental cu doi biți de scală și deplasarea ±1 este o ipoteză separată. Rezultatele de aici se aplică scalei pe trei biți. Generatorul controlului original a rămas neschimbat.

## Ce putem exclude matematic

Pentru Q36 am verificat direct pe firele circuitului cele trei sume modulo 2¹¹ și cei patru biți ai transportului. Aceleași coloane apar la dus și la întors. Pe intrările 1…65.536, rangul GF(2) al reuniunii acestor coloane cu intrarea și ieșirea este 76. Intrarea curată are rang 30, ieșirea curată 31, cu tot cu coloana constantă.

La un istoric fix al măsurătorilor, X, CX și SWAP nu extind spațiul coloanelor. O poartă CCX sau CSWAP îl poate extinde cu cel mult o direcție. Porțile de fază nu modifică datele. Rezultă cel puțin 46 produse la dus și 45 la întors, în total **91**. Limita condiționată a scorului este **58.051,05**. [Certificatul](bounds.json) și [programul de reverificare](bounds.py) indică exact semnalele folosite.

Concluzia privește numai circuitele care expun aceleași coloane în ambele direcții, cu registre auxiliare curate la capete și restul facturii fix. Un retur asimetric, eliminarea uneia dintre sume sau schimbarea scalei pot evita ipotezele. Aș opri optimizarea locală a variantei actuale și aș testa o reprezentare în care transportul se deduce direct din ieșire, fără a reconstitui ambele sume intermediare.

## Verificare și reproducere

- Verificatorul Google local și vqk au acceptat fiecare dintre cele patru fișiere KMB pe 3.133.452 de intrări. Am folosit un eșantion per intrare în fiecare verificator și sarea implicită. Nicio trimitere la concurs. Nu am rulat regimul de 64 de eșantioane per intrare.
- La nivel de bloc am verificat toate cele 524.288 de coduri P, inclusiv cele neatinse în circuitul complet, cu date auxiliare împrumutate aleatoriu. [test_block.py](test_block.py) compară ambele rezultate parțiale cu formula pe patru rânduri și verifică U modulo 2²⁰, întoarcerea datelor, eliberarea temporarelor și semnul final. Am eșantionat un istoric de măsurare per cod. Acesta nu constituie o demonstrație pentru fiecare combinație de măsurători.
- Modulul local Kickmix a recitit perechile KMX și KMB, le-a comparat și a reprodus octeții fiecărui KMB. [roundtrip.json](roundtrip.json) păstrează numărul de operații și hashurile. Prețurile așteptate provin din auditarea instrucțiunilor efectiv emise.
- În directorul paircost, folosind Python cu NumPy și SciPy, cu un singur fir pentru BLAS, OpenMP, MKL și NumExpr, se pot rula comenzile de mai jos. Folosiți o copie a arhivei pentru regenerare. Prima comandă reverifică datele existente, iar următoarele regenerează fișierele experimentului.

```text
python -B receipts.py
python -B run.py
python -B test_block.py
python -B bounds.py
python -B receipts.py
```

Verificatoarele externe rămân cele instalate în proiect. O rulare echivalentă pentru Q54 folosește comenzile de mai jos, cu calea către instrumentele instalate.

```text
vqk verify invsqrt q54/invsqrt.kmb --threads 1 --shots-per-x 1
python -B verify_submission_invsqrt.py q54/invsqrt.kmb --batch-size 6132 --max-workers 1 --shots-per-x 1
```

