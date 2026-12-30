# Actualizarea tuturor momentelor cu trei cuvinte de lucru

**VERIFIED, comparăm exact aceeași operație internă.** Contribuția unei perechi cunoscute (x,g) este adunată prin XOR la m=2r−2 cuvinte active. Trebuie să implementăm Rⱼ ← Rⱼ+gxʲ pentru 0≤j<m. Domeniul include (0,0). R nu trebuie să conțină zerouri. Nu presupunem nicio relație între R și pereche pentru corectitudinea acestei operații.

## 1. De ce putem elimina aproape jumătate dintre produse

Metoda veche folosește doi pași pentru fiecare j>0. Calculează în sens descrescător Rⱼ←Rⱼ+xRⱼ₋₁, adună g în R₀, apoi parcurge în sens crescător aceeași scară de operații. [Demonstrația precedentă](../../clean_sheet_290/chair/EXCHANGE.md) dă 2.312 produse pe sens pentru r de la 35 la 2.

Plecam de la g și construim direct valorile de adunat. La fiecare muchie punem un singur bit în exponentul j. Dacă părintele este gxⁱ, fiul este gxⁱ·x^(2ᵗ), unde bitul t nu aparține lui i. Deoarece Frobenius este liniar în baza binară, putem integra transformarea în formele de control ale înmulțirii, fără qubiți suplimentari.

Vizităm biții din exponent în ordine strict crescătoare. Fiecare exponent admis are un drum unic. O frunză se adună direct în destinația ei, indiferent de valoarea anterioară. Un nod interior se scrie într-un cuvânt curat de 12 biți, se copiază prin CX în destinație și se păstrează cât timp calculăm descendenții. După revenire, ambii factori sunt încă vii. Măsurăm fiecare bit și plătim coeficientul lui prin CZ condiționate de rezultat. Astfel ștergerea nu necesită o înmulțire suplimentară taxată.

Pentru cel mult patru biți nenuli avem nevoie de maximum trei cuvinte temporare, întrucât ultima muchie este frunză. Varianta [binară](tree.py) tratează separat cele 52 de apariții cu cinci sau șase biți nenuli. Pentru ele aplică operația veche cu salt egal cu valoarea bitului minim al exponentului, înainte și după arbore. Această variantă a trecut [verificarea separată](../receipts/tree.json) la 50.736 T pe sens.

## 2. Înlăturarea excepțiilor prin baza patru

Pentru m<32 rămânem la arborele binar. Pentru m≥32, rezervăm un cuvânt cu x³. Un exponent se scrie în baza patru. Cifra nenulă din poziția t selectează unul dintre factorii de mai jos.

| Cifra | Factor | Cuvânt de control și transformare |
|---:|---|---|
| 1 | x^(4ᵗ) | x cu 2t pătrări |
| 2 | x^(2·4ᵗ) | x cu 2t+1 pătrări |
| 3 | (x³)^(4ᵗ) | x³ cu 2t pătrări |

Cel mai mare exponent este 67. Sub 64 încap trei cifre. Între 64 și 67 sunt cel mult două cifre nenule. Prin urmare orice drum are lungime cel mult trei. Două cuvinte temporare pentru noduri interioare și un cuvânt pentru x³ încap în 36 de fire. Pentru x³ folosim două forme ale aceluiași registru, cu reducerea liniară a celui de-al doilea control după schimbarea de bază a primului. Plata HMR se face din x rămas viu. Acest calcul nu reordonează o căutare Chien.

**VERIFIED.** Pentru j=0 sunt suficiente 12 porți CX. Pentru fiecare j>0 există o singură muchie de cost 42 T. În total pe un sens sunt Σ(2r−3)=1.156 muchii și 19 calcule ale cubului pentru r=17,…,35. Avem 1.175×42=49.350 T pe sens. Cele 84+285 noduri interioare și cele 19 cuvinte cub dau 4.656 măsurători pe sens. [Codul](linked.py) și [registrul pe niveluri](../receipts/linked.json) dau operațiile exacte.

| Actualizare | VERIFIED T pe sens | VERIFIED T dus și retur |
|---|---:|---:|
| Scara precedentă | 97.104 | 194.208 |
| Arbore binar cu excepții | 50.736 | 101.472 |
| Arbore binar și bază patru | **49.350** | **98.700** |

Între primul și ultimul rând sunt 95.508 T. Aceeași transformare este o involuție. Prețurile nu includ obținerea perechilor. Reducerea este față de schița anterioară pentru această componentă, fără o comparație end-to-end cu #76.

## 3. Unde se împachetează perechile

**VERIFIED.** La început, 840 de fire conțin momentele și perechile deja selectate. Actualizările mari ocupă temporar până la 876 de fire. O reprezentare cu markeri începută prea devreme ar concura cu aceste temporare.

1. Păstrăm perechile extrase în două cuvinte fiecare până când rămân trei perechi de selectat. Pentru primele 32 de schimburi și inversele lor, [testul integrat](chain.py) folosește valori de referință. Nu le atribuie preț zero.
2. Împachetăm cei cinci biți superiori ai primelor 32 de poziții, în ordinea obținerii. Rămân 32×19+63=671 de biți ocupați de perechi și 6×12=72 de biți de momente. Rezultă 743 de fire vii. Față de 840 am eliberat 97 de fire. Versiunea inițială atinge 877 în timpul împachetării. În versiunea finală atingem 876.
3. E₃ folosește cel mult 132 de temporare peste 743, deci vârful lui este 875. E₂ și E₁ vin după el. La rândul lor, în această planificare, ating 780 și 779. Nu adunăm vârfuri din intervale diferite.
4. Adăugăm ultimii trei markeri. Intrarea fazei are 731 de fire. [Faza indexată numeric](../../clean_sheet_290/receipts/scan_field.json) a fost testată anterior pe aceleași valori și aceleași măști. Aici verificăm egalitatea markerilor, a biților inferiori și a valorilor la interfață printr-un test separat. Nu pretindem că am rerulat porțile fazei în interiorul noului proces.
5. După fază eliberăm cei trei markeri finali, executăm inversările pentru r=1,2,3 și abia apoi despachetăm restul. La întoarcere tabloul de 840 de fire este refăcut înainte de actualizările mari.

## 4. Verificarea fizică și limitele concluziei

**VERIFIED.** Pentru fiecare dintre cele șapte transformări necesare ale multiplicatorului am verificat toate cele 144 de perechi de vectori ai bazei și o implementare fără combinarea CX pe 4.096 de ținte arbitrare. Pe lotul mare, operațiile liniare din jurul fiecărui CCX se calculează în formă combinată. Semnele HMR ale nodurilor se compară cu o dezvoltare separată în baza polinomială. Pentru schimburile E₁–E₃ avem simulare pe fire, inclusiv operațiile liniare și fiecare plată de fază. Orice rezultat al unei măsurători este permis, valoarea nu depinde de alegerea sa.

[Rezultatul compus cu grupuri fixe](../receipts/chain.json) contabilizează 36.638 de măsurători pe probă pentru toate componentele cunoscute, inclusiv subprogramul de fază al rundei precedente. Sunt 3.751.731.200 coeficienți pe lotul ponderat. Am folosit aceleași 102.400 de intrări și 40 de cazuri suplimentare, fără a însuma testele care refolosesc probe. Primele 32 de schimburi nu au încă nicio garanție de cost sau lățime.


## 5. Versiunea finală la 876 de qubiți

**VERIFIED.** La slotul i, imediat după rezervarea markerilor și înainte de eliberarea celor cinci biți superiori, sunt vii 840−5i+32+i=872−4i fire. Inserția în adâncime are cel mult patru temporare. Pentru i=0 ștergerea biților vechi este liniară. Pentru i≥1 folosim cel mult c=min(30,4+4i) fire temporare. În algoritmul precedent, lanțul de 30 de produse care găsește ultimul marker păstra cinci grupuri de mărime fixă, indiferent de spațiul disponibil.

Acum alegem cel mai mic k cu kc−k(k−1)/2≥30. Alocăm ultimului grup c−k+1 produse. Celelalte grupuri au fiecare cel puțin un produs și, în ordine de la 0, cel mult c−j produse pentru grupul j. Fiecare grup anterior păstrează un singur capăt. La curățare refacem numai produsele interioare ale primelor k−1 grupuri, în total 30−c. De exemplu, la i=1 grupurile sunt (8,7,6,5,4). Pentru i≥7 avem c=30 și nu refacem niciun produs. Sunt 72 de refaceri pe întregul tablou în fiecare sens.

Costul împachetării devine 35×26+34×30+72=2.002 T pe sens. Este aceeași ordine la întoarcere, cu operațiile de citire și adăugare inversate. [Testul final](../receipts/chain_space.json) a verificat valoarea, revenirea și toate corecțiile, cu aceleași date. Vârful parțial este max(876 actualizări, 876 împachetare, 875 schimb cubic, 861 fază)=876. Numărul de măsurători este 35.354 pe probă, adică 3.620.249.600 de coeficienți HMR pe lotul ponderat al componentelor cunoscute. Cazurile din cele două planificări nu se însumează.
