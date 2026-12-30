<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum legăm perechea de la gradul 7 de următorii doi pivoți

[Rezultat](../RESULTS.md) · [Implementare comună](combined.py) · [Buget](../receipts/budget.json)

## 1. Două probleme cu ieșiri identice

Lucrăm peste GF(4096) cu polinomul 0x1053. Coeficienții sunt în ordinea crescătoare a puterilor lui z. La un pas unitar,

    d=Dₘ,   q=Dₘ₋₁,   a=Dₘ₊₁=(L+zM)d+z²q,   D₀=1,   D₋₁=0.

La m=7, notăm A=D₇ și B=D₆. Pe ramura activă, portul intern conține A, B, T=S[14:18] și cele 52 de momente rămase. Mai sunt disponibile controlul c, pachetul c/A₀ și 24 de fire curate. Ieșirea are D₉,D₈, aceeași coadă și c/D₉[0]. Pe ramura oprită cerem conservarea datelor ocupate. Pachetul este nul. Pentru testul închis de la 0, intrarea este (1,S), iar pachetul de la gradul 9 este închis înaintea probei de fază și redeschis după aceasta.

[Simulatorul](fixed.py) verifică limitele la fiecare trecere. Datele de referință sunt calculate independent prin recurența în e. Se verifică toate cuvintele, inclusiv cele 52 care rămân intacte, pachetul, controlul, faza, datoriile de măsurare și auxiliarele. Pentru 7→9 se scad din prețul de test numai fabricarea pachetului de la gradul 7 și ștergerea sa în final, 69+39 T. Pentru 0→9 păstrăm în preț chiar operațiile de 39+69 T la gradul 9.

## 2. De ce putem refolosi rândul nou

Cu e=[d S] de la indicele 2m și H=(e+z² q e²)/d, tranziția activă are forma

    t=d₀H₀=e₀,   L=1/(d₀t),   M=H₁/t²,
    z²H′ = H + (L+zM)e².

La m=0 avem H=S. Scrierea e=dH+z² q e² arată că termenii care folosesc H₀,H₁ și e₀ sunt exact t²aᵣ. Indicii din afara rândului dau zero. Pentru r≥1,

    eᵣ = t²aᵣ + Σ_{i=0}^{r−2} dᵢ Hᵣ₋ᵢ + Σ_{j≥1} qᵣ₋₂₋₂ⱼ eⱼ².

Perechea (H₂ᵣ,H₂ᵣ₊₁) primește (L,M)eᵣ² înainte de a pierde capul H₀,H₁. Un registru temporar pentru eᵣ este suficient dacă programăm atent actualizările lui q. [Varianta inițială](sweep9.py) a format temporar a₂ de două ori și a restaurat q₀ de fiecare dată.

### Schimbarea ordinii la m=2

După r=5,4 actualizăm coeficienții a₂,a₃ și apoi perechea de indice 2. Acum H₄,H₅ conțin deja Le₂²,Me₂² în plus. În calculul lui e₆,

    d₂ H₄ + d₁ H₅ + q₀ e₂²
       = d₂ (H₄+Le₂²) + d₁ (H₅+Me₂²) + a₂ e₂².

Am folosit a₂=q₀+Ld₂+Md₁. Ordinea este 5,4, actualizarea rândului, 2,6,3,1. La retur ordinea este inversată. Eliminăm opt produse de 42 T în fiecare sens în raport cu prima schemă cu restabilirea lui q₀. Aceeași reordonare a fost găsită independent de [Astra](../astra_nine/REPORT.md). O contabilizăm o singură dată.

Pentru cuplajul rămas împrumutăm H₆ prin identitatea

    (d₀+a₂)H₆ + a₂ (√H₆+e₂)² = d₀H₆ + a₂ e₂².

Rădăcina pătrată este o aplicație liniară binară. În varianta combinată păstrăm temporar e₁ pentru două actualizări. La retur măsurăm registrul eliberat și plătim semnele la reapariția factorilor din d₀H₁+d₁H₀. Ordinea măsurărilor și a corecțiilor este verificată pe fiecare fir.

## 3. Cum împărțim corecțiile binare

[bank7.py](bank7.py) citește construcția polarizată Apache-2.0 din [tensor.py](../../source76/tensor.py) și verifică funcția pe termenii liniari și pătratici ai celor 24 de biți. Un produs xy poate fi scris ca 25 de termeni care amestecă ambele registre, 17 corecții pătratice doar în x, 17 doar în y și termeni liniari. Pentru n perechi cu scalari comuni L,M, cele 17 corecții în argumentul eᵣ² sunt scrise simultan în cele două destinații. Cele 17 în L și cele 17 în M sunt distribuite tuturor perechilor din grup. Rezultă

    cost clasic al celor două brațe = 84n T
    cost în grup                   = 67n + 34 T.

La dus, corecțiile comune sunt ultimele. La retur sunt primele. Intrările de ordin mic încă necesare sunt păstrate intacte. La m=2, perechea r=2 este folosită de r=6 înainte de final și rămâne în afara grupului. Pentru 0→9, grupurile profitabile au 8, 7, 5, 5, 4 și 3 perechi. Economisim 340 T pe sens față de varianta Astra de 24.114 T. [short.py](short.py) verifică și profitul de 170 T pe sens la 0→7.

**Limita unui anumit calcul.** Dacă păstrăm pivoții de bază ai lui H la tariful de 9.852 T și fiecare termen direct al lui e taxat separat la 42 T, obținem 21.108 T fără cuplaje și fără surplusul de la pivoți. Chiar și cu gruparea ideală a tuturor brațelor, reducerea maximă între aceste două moduri de plată este 714 T. Rămân 20.394 T. Limita este specifică acestui mod de facturare. Ea explică de ce trebuie schimbat calculul lui e însuși sau trebuie împărțite produse cu pivotul.

## 4. Circuitul pornit strict din A,B,T

La întoarcerea spre un grad mai mic refacem numai pozițiile lui H citite pentru cele patru corecții noi și pentru sursele lor intermediare. Restul pozițiilor rămân în reprezentarea mai avansată. Tabelul indică pozițiile absolute, de la zero, în vectorul celor 70 de momente. Pivoții ocupați sunt tratați separat.

| Grad de plecare al rândului | Poziții vechi pe care le transformăm |
|---|---|
| 1 | 4, 5, 7, 8, 9 |
| 2 | 6, 7, 8, 9, 10 |
| 3 | 8, 9, 10, 11 |
| 4 | 10, 11, 12 |
| 5 | 12, 13 |
| 6 | niciuna |

Pentru verificarea [acestei scheme](causal.py), un cuvânt înghețat la gradul b este comparat cu reprezentarea H de la max(m,b). De exemplu la m=1, poziția absolută 6 rămâne în forma H de la gradul 2. Avem nevoie de H₅,H₆,H₇ la gradul 1 pentru contribuțiile care ajung la pozițiile 14…17 și de H₂,H₃ pentru pașii inferiori. Putem omite H₄.

La gradul 1, d=L+zM și pachetul t este S₀ pe ramura activă. Ajung exact ramurile

    S₁=t² M
    S₃=H₁+M S₁²,  S₇=H₅+M S₃²
    S₂=H₀+L S₁²,  S₄=H₂+L S₂²,  S₈=H₆+L S₄².

Adăugăm (L,M)S₇² și (L,M)S₈² la T. Cuvântul public D₀=1 servește temporar la stocare și este restaurat. Cu controlul zero fiecare termen din H folosit aici este mascat. Cele două ramuri costă împreună 522 T pe sens. Celelalte rânduri refac coeficienții și aplică treptat corecțiile. Nu avem acces la o copie a lui S sau la o pereche (B,R) furnizată din afară.

Această construcție îndeplinește portul 7→9 și are costul măsurat de 32.036 T. Ea redeschide intern rânduri până la gradul 1. Nu am găsit un pas local la prețul cerut care să evite această redeschidere.

## 5. Control și traseu complet

Pe lotul comun, c₇ și c₉ diferă la 56 de probe ponderate și 3 dirijate. Când legăm două circuite folosim c₉ inclusiv în porțiunea 0→7. Amprenta celor 71 de cuvinte după această porțiune este identică cu intrarea cerută pentru 7→9. Pentru [traseul legat](chain.py), am reconstruit independent controlul la dus din momente prin recurența pe cuvinte. La retur deducem gradul din ieșire și refacem câturile. La gradul 9 trebuie să existe nouă pași unitari consecutivi. Un coeficient constant nul pe rândul precedent semnalează un salt. 203 probe ponderate și 153 dirijate ajung la gradul 9 prin salturi. Simplul test al gradului final ar produce un control greșit.

[chain.py](chain.py) citește efectiv planurile de biți ale simulatorului după închiderea pachetului la 9, rulează ramura oprită și restul până la 35 pe cuvinte, aplică transformarea terminală reversibilă, revine la cele 71 de cuvinte și le compară integral înainte de a aplica inversa pe porți. Nu generează un control cuantic și nu simulează pe porți partea de la 9 la 35. Rezultatele se compară cu amprentele [rutei integrale precedente](../../free_width_arch_06/receipts/chain.json).

## 6. Grade rare și cazuri care cer control

[adversarial.py](adversarial.py) pornește din D₀=1 și alege șapte câturi de forma 1+μz, cu μ binar. Dintre cele 128 de secvențe sunt selectați martori pentru toate gradele efective 0…7 ale lui A. Trei alegeri distincte pentru al optulea cât și toate cele 4.095 scalări nenule dau 12.285 intrări la fiecare grad. Seria de 18 momente este completată prin rezolvarea Vandermonde pe 18 poziții distincte nenule. Ponderile nule corespund unor poziții absente.

Am extins separat martorul de control din [auditul Astra](../astra_bound/REPORT.md). La scalarea ponderilor cu λ, A se înmulțește cu 1/λ, B rămâne fix și T se înmulțește cu λ. Construim o intrare inactivă cu aceleași 19 cuvinte locale ca intrarea activă. Se pot deosebi sufixele, controlul și pachetul. La toate cele 4.095 de scalări, cele două rezultate cerute sunt diferite. Aceste 8.190 intrări și cele 98.280 precedente sunt distincte pe primele 18 momente. Testul suplimentar nu are distribuția ponderată oficială.
