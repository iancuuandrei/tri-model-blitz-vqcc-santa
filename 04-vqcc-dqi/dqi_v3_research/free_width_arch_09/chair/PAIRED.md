<!-- SPDX-License-Identifier: Apache-2.0 -->
# Sinteză în 35 de pași cu salturi și opriri

În [recurența pe momente](RECIPROCAL.md) aleg c=2. După primele 2m poziții, rândurile sunt A de lungime m+1 și B de lungime m. Fiecare pas consumă două locuri de pe banda de coeficienți. Primul rând are inițial o singură unitate fizică. Cu 70 de cuvinte pe bandă, sunt în total 852 de qubiți de date. Granița de 889 lasă 37 auxiliari. Producerea benzii din momente se testează separat la nivel de cuvinte.

## Același orar pentru o pereche sau un salt

În lipsa unui salt, la intrarea (a,b) cu a≠0, actualizarea este

    D=(a+bX)A+X²B,    Q=A.

Pe banda unui salt de lungime două apar (0,u,v,w), unde u≠0. Formula algebrică finală este

    D=(u+vX+wX²)A+X³B,    Q=XA.

Pentru a avea mereu aceeași ordine a firelor, primul pas formează Y=D[2:]+A, unde decuparea păstrează ordinea crescătoare a coeficienților. Lasă (0,Y) și A ca rânduri fizice, cu D₀,D₁ în locul celei de-a doua perechi. Pasul următor recunoaște primul rând cu termen constant nul și D₀≠0 în pereche. Adună Y la A și scrie (D₀,D₁,Y+A) pe rândul rezultat. Celălalt rând rămâne (0,Y).

În acest punct reprezentarea lui Q este modificată. Primul coeficient este 0 și partea rămasă este Q[1:]+D[2:]. Convenția este recunoscută la următoarea intrare completă prin A₀≠0 și B₀=0. Corecția se aplică numai la B[1:]. Marcajul B₀ rămâne disponibil până la anularea controlului. Este o extindere a convenției din [experimentul de la gradul 25](../max_lift/REPORT.md). Aici sursa este o bandă de câturi, iar traseul acoperă toate ferestrele, inclusiv salturi concatenate.

O pereche de zerouri după epuizarea benzii produce (X²B,A), după corectarea eventualei convenții anterioare. Din starea nouă, pentru a identifica prima jumătate a unui salt, se testează primul coeficient al rândului rezultat și primul cuvânt al următoarei perechi. Ele sunt 0 și nenul la salt, ambele zero la oprire. La capăt nu se citește în afara benzii. Restul deciziilor se reconstituie din termenul constant al rândului care s-a păstrat.

## O înmulțire polinomială

Notez prin j indicatorul primului pas al saltului, prin μ pe cel al închiderii și prin τ corecția B[1:]. Pornesc de la polinomul C din tabel.

| Caz | C₀ | C₁ | C₂ |
|---|---:|---:|---:|
| Pereche obișnuită | 0 | a | b |
| Prima jumătate a saltului | u | v | w+1 |
| A doua jumătate | 0 | 0 | 1 |
| După oprire | 0 | 0 | 0 |

Adaug τ la C₂. Calculez CA prin m+3 puncte de interpolare, cu excepția ultimului pas în care C₀ este garantat zero. Coeficienții de la gradul 3 în sus se acumulează pe B. Efectul lui τ asupra gradelor 2 și 3 se anulează anticipat cu τA₀ și τA₁. Prin urmare tocmai B[1:] primește corecția. La prima jumătate a unui salt, coeficienții 0 și 1 devin D₀ și D₁ pentru perechea următoare, iar cel de grad 2 este Y₀. În cazul obișnuit, coeficienții 1 și 2 devin capul nou. Dacă A₀ e zero, acești doi pini au fost preîncărcați cu perechea curentă și termenii adăugați sunt zero.

La salt, cuvântul pentru termenul constant al produsului a devenit zero prin schimburile condiționate. Pe celelalte ramuri, poate conține date utile din pasul următor, dar produsul are termen constant zero. Interpolarea aditivă îi păstrează valoarea exactă.

[Martorul simetric](paired_gates.py) separă primele produse înainte de prelucrarea cozii. [Varianta cu măsurări amânate](carry35.py) interpolează direct și măsoară C₀,C₁,C₂ după ultima utilizare la dus. Semnul fiecărui bit este plătit la refacerea celor trei coeficienți în pasul invers. Masca lui τ se plătește din diferența bitului în care se adună τ înainte și după adunare. Niciun rezultat individual de măsurare nu furnizează o decizie de ramificare.

## Ieșirea fără grad transmis

Fie h=35−m după ultima pereche completă, A,B acum rândurile canonice la m. După h deplasări duble rândurile de la 35 sunt

    h par, h>0     (X^h A, X^h B)
    h impar        (X^(h+1) B, X^(h−1) A).

La h=0 se desface întâi eventuala corecție a lui B[1:]. În ambele relații, primul termen nenul al listei (rând1₀,rând2₀,rând1₂,rând2₂,…,rând1₃₄,rând2₃₄) este exact la h, deoarece A₀≠0. Lungimea sufixului nu este o intrare a circuitului.

La h impar se schimbă cele 35 de perechi de cuvinte dintre rând1[1:] și rând2. Primul rând are apoi forma X^h A pentru orice h. Prin inversarea ordinii coeficienților în fiecare rând se obțin polinoamele de ieșire în ordine crescătoare, extinse cu zerouri. Suma XOR a celor 35 de indicatori de prefix nul dă paritatea lui h. Aceiași indicatori se obțin după schimb prin citirea primului rând în ordine. [Circuitul de ieșire](entry35.py) folosește această identitate pentru a stinge semnele HMR, păstrează indicatorul de la 12 și eliberează temporar primii 11, apoi îi reface. La ieșire nu rămâne niciun bit de orientare.

## Ce verifică probele

[Referința numerică](double35.py) include toate lungimile de salt. Schema fixă a sintezei are două tipuri de bloc admise și include completarea prin zerouri. Selectarea probelor admise se face în bancul de probe înainte de circuit. Nu există un test intern care să rezolve salturile mai lungi. La ieșirea separată se pot testa și acele intrări prin furnizarea directă a rândurilor algebrice. Aceasta nu califică automat segmentul precedent.

Testele pe porți rulează secvențe comune pe biți, verifică valorile la granița centrală, introduc o fază de control și impun refacerea tuturor datelor și curățarea completă la retur. Simulatorul compară individual funcția fiecărui bit măsurat cu plata sa. Această verificare a coeficienților acoperă toate alegerile de semne pentru intrările testate. Faza de control nu înlocuiește evaluarea Chien.
