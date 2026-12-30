<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum se leagă varianta de 879 Q și cea de 881 Q

## Sinteză cu numai două cuvinte de lucru

În [narrow.py](narrow.py) am păstrat polinoamele, ordinea de ieșire și plata semnelor din [sinteza precedentă](RECYCLE.md). Pentru coeficienții z,a,b aplicăm acum aceeași interpolare la dus. Mai întâi adăugăm toți termenii produsului de la gradul 2 în sus. Calculăm separat două produse pentru termenul liniar și unul pentru termenul constant, folosind diferența în registrele de destinație pentru a distribui corecțiile. În acel moment b a avut deja ultima utilizare. Îl măsurăm și refolosim imediat cele 12 fire pentru termenul de grad 1.

Dacă Z este semnalul unui ceas gol sau al închiderii unui salt, primul cuvânt al rândului vechi este zero. Pe acea ramură stocăm acolo a. Coeficientul de ordin doi al multiplicatorului devine 1. Două adunări liniare înainte și după schimb anulează contribuția lui a la rezultatul de ordin doi. Înainte de stocarea termenului liniar, recuperăm a și refacem zeroul. Pe ceasul complet gol același multiplicator se aplică unui rând nul și nu schimbă niciun rezultat.

Marcajul de corecție al unui pas este produsul dintre semnalul Z al pasului anterior și complementul semnalului curent. Rândul vechi este tocmai al doilea rând la pasul următor. La retur, după refacerea primului cuvânt al acestui rând, refacem indicatorul și îl păstrăm până la pasul corespunzător. La schimbarea ordinii benzii, un lanț de controale care nu încape este tăiat în două. Calculăm prefixul într-un fir temporar, îl folosim la capătul al doilea și reluăm prefixul pentru curățare. Programul alege împărțirea numai din numărul public de controale și cel de fire libere.

**VERIFIED.** Sinteza costă 38.847+53.288=92.135 T. Am verificat 102.469 de intrări de referință și 1.296 sintetice. Toate amprentele de la intrare, de la ordinea inversată și de la D*,P* coincid cu studiul 09. Vârful măsurat este de 879 Q, față de 889 Q înainte.

## Fără marcaje păstrate pe tot parcursul coborârii

În [primul control](qcore.py) păstrarea unui singur indicator până la diagonală costă 122.762 T pe nucleu la 880 Q. În [al doilea](zero_core.py) nu păstrăm niciun astfel de indicator. La primul pas nu există cuvânt anterior de schimbat. În rest, conducătorii de cât codifică pozițiile salturilor, iar urcarea reface indicatorul din pasul precedent și plătește semnul măsurat. Costul este de 122.828 T la 879 Q. Ambele trec datele reale admise și toate cele 6.764 de tipare sintetice.

## Patru grade fuzionate

Când primele patru grade folosesc [două interpolări comune](../max_weave/REPORT.md), indicatorii de început trebuie să fie simultan accesibili în acel bloc. [Noua implementare](local_weave.py) păstrează trei indicatori și folosește al patrulea direct la ultima operație a blocului. Înainte de pasul următor, la o pereche marcată schimbăm cele două valori conducătoare respective. Efectuăm aceste trei schimburi condiționate în ordine. Rezultatul zero codifică atunci poziția marcajului. Pe o oprire ambele valori sunt nule. Măsurăm cele trei marcaje, iar al patrulea rămâne cât este necesar legăturii cu pasul cinci.

La urcare refacem mai întâi cele trei marcaje din cuvintele fizice, stingem individual fiecare semn și efectuăm schimburile în ordine inversă. Abia apoi se aplică transpusa transformării grupate. Am verificat porturile și toate semnele la 102.468 de intrări plus 20.292 de coloane sintetice. [Nucleul](../receipts/local_weave.json) consumă 59.874 T pe sens la 881 Q. Cele două fire suplimentare față de 879 Q permit o reducere de 3.080 T la același orar al sintezei. În [testul cu toate măștile binare](../receipts/woven_dense.json) am păstrat exact aceeași distribuție a erorilor și aceeași fază ca la 879 și 889 Q.
