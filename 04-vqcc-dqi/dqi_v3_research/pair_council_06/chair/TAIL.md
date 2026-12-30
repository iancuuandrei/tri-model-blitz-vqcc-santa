<!-- SPDX-License-Identifier: Apache-2.0 -->
# Frontiere locale și circuitul până la fază

## Contractul pentru h=6,9,10,11

După h biți fixați, notăm cu P valoarea prefixului completată cu zerouri și cu w=12−h lungimea sufixului. Un nod de grad m ocupă m perechi de cuvinte. În primul cuvânt se repetă prefixul și se introduc w biți pentru coeficientul local al locatorului. Al doilea conține toți cei 12 biți ai coeficientului numărătorului. Polinoamele sunt translate cu X=Y+P, în ordinea crescătoare a puterilor lui Y, cu termenul monic al locatorului implicit. Cele 35 de sloturi ocupă 840 de biți. Grupurile sunt ordonate după prefix. Intervalul cu zero poate conține mai mulți factori de umplere.

**VERIFIED, legătura la cele două capete.** [tower.cpp](tower.cpp) calculează din momente referințele R5 și păstrează la h=1 exact codificarea în 851 de biți. [restore.cpp](restore.cpp) pornește numai de la cuvintele locale h=9 și recuperează h=6, pachetul h=1, părintele și toate cele 70 de momente. [Verificarea](../receipts/restore.json) acoperă 116.993 de intrări. Cele 102.626 comune cu [prima scindare](ROOT.md) au același SHA-256 la h=1, iar cele 102.440 comune cu faza au aceleași intrări ca [H din runda 5](../../pair_council_05/receipts/linked_H.json).

## VERIFIED · Transformarea directă pe CPU

[Ipoteza și demonstrația Astra](../synthesis/SYNTHESIS.md) dau o cale de la (N,D) la h=6 și apoi la h=9. Fie q=64 sau 8, x=v+γu, u,v în GF(q), δ=γ^q+γ și ε²=0. Pentru fiecare intrare folosim coeficienții polinomului dual D+εN. Deformarea cu parametrul formal t, plierile aditive și normalizarea dau

    J(Z,t) = ∏ (Z+u+t x+t^q x^q+ε(1+δt)g).

La o proiecție u de multiplicitate m, substituția Z=u+t(Y+γu) dă locatorul local la ordinul m în t și numărătorul local la ordinul m−1 în partea duală, până la același factor nenul. Acesta se citește ca derivată Hasse de ordin m a lui F=J(Z,0) în partea fără ε. Ordinele necesare se reduc la a doua multiplicitate maximă dacă se recuperează un grup maximal prin două împărțiri exacte. E nevoie în general de acces la părintele original.

În [norm.cpp](norm.cpp) am făcut o implementare independentă. Fiecare substituție W=X²+ηX folosește eliminare descrescătoare a monoamelor. Se evaluează direct cele 64, apoi cele 8 poziții din corpul proiectat. Coeficienții locali se obțin prin derivate Hasse. Interpolez apoi prin Newton câte două polinoame pe mulțimea prefixelor cu multiplicitate cel puțin j. Implementarea Python a consiliului folosește resturi normalizate modulo Gⱼ. Cele două calcule produc aceleași pachete de 105 octeți pe cele 290 de intrări comune. În C++ pachetul a fost scris, recitit fără lista inițială a prefixelor și inversat la fiecare pas.

[Rezultatul independent](../receipts/norm.json) include 102.400 de probe din distribuția wₖ² și 14.593 de cazuri dirijate. Am comparat toate cuvintele celor 2.652.327 de grupuri de nivel 6 și 3.273.984 de grupuri de nivel 9 cu referința care aplică scindări binare. Am reluat porțile Astra de 844 T, Q=876 pentru adunarea locală a derivatelor și am recompus părintele pe toate probele. Rezultatul este identic cu [adunarea LR′ la rădăcină](../receipts/mask.json).

Cele 840 de poziții ale pachetului sunt stocare între operații. Referința C++ folosește memorie clasică pentru coloane, factori și controale. Nu avem o sinteză reversibilă a acestui drum. Nici distribuția ordinului maxim observat pe probele ponderate nu permite oprirea condiționată. Probele dirijate ating ordinul 17 în primul pas și 8 în al doilea.

## VERIFIED · Locatorul de nivel 9 și distribuția pe opt sufixe

În baza polinomială inițială, proiecția pe ultimii trei biți pierde informație. Exemplele (1,7) și (3,5) au aceeași reprezentare (7,6). [Enumerarea](../receipts/lowproj.json) găsește 16 repetiții. Reducerea modulo z³+z+1 este corectă pe aceste produse. Suma gradelor celor șapte polinoame nenule de cel mult doi este 10. Nu are loc o reducere de grad 12 înainte de proiecție. În baza aliniată, sufixele sunt deja în GF(8).

La capătul unui grup, scriem polinomul reciproc în forma 1+e₁t+…+e₇t⁷. Un sufix nenul y este prezent exact dacă

    e₁ + e₂/y + … + e₇/y⁶ = y.

[labels8.py](labels8.py) verifică cele 128 de submulțimi. Un registru temporar cu șapte indicatori controlează diferența XOR dintre coeficienți și lista sufixelor ordonate. Ștergem indicatorii prin verificarea sufixelor de ieșire. La retur ordinea construcțiilor se inversează. Sufixele zero nu contribuie la polinomul reciproc, iar lungimea grupului este păstrată de prefixele repetate. Circuitul cuprinde toate cele 35 de capete posibile și nu primește m. Costul este 8.007 T pe sens.

## VERIFIED · Numărătorul

Fie yᵢ sufixele unui grup, în ordine crescătoare, și Bᵢ=∏_{k<i}(Y+yₖ). Pentru a adăuga în dreapta un factor cu sufixul yⱼ și reziduul gⱼ, noul numărător este (Y+yⱼ)N+gⱼBⱼ. Identitatea (Y+yⱼ)Bᵢ=Bᵢ₊₁+(yᵢ+yⱼ)Bᵢ dă operațiile, în ordinea descrescătoare a lui i,

    nᵢ₊₁ ← nᵢ₊₁ + nᵢ
    nᵢ   ← (yᵢ + yⱼ)nᵢ.

Conversia Newton–monom se face apoi prin nⱼ₋₁ ← nⱼ₋₁+yᵢnⱼ cu i descrescător și j crescător. Ramurile inactive folosesc identitatea. Când două sufixe sunt egale și aparțin aceluiași grup, ele sunt zerouri de umplere, iar sursa ce ar fi împărțită la zero este zero. Dacă indicii sunt prea îndepărtați pentru un grup de opt valori, sursa poate fi numai din umplere. La distanța șapte, orice sursă reală activă implică sufixele 0 și 7. La distanța șase, diferența poate fi 6 sau 7. Astfel folosim operații controlate cu constante la aceste distanțe.

[roll.py](roll.py) păstrează pe intervale egalitățile prefixelor vecine cât timp sunt utile. În [baza aliniată](tower.py) avem α=937, β=70 și γ=12. Vectorii sunt (1,α,α²) înmulțiți succesiv cu 1, β, γ, βγ. Coordonatele joase formează GF(8) și GF(64). Bitul 11 rămâne identic pentru toate cele 4.096 de elemente. Un produs cu un sufix se descompune în patru produse peste GF(8), fiecare cu șase AND-uri. Pentru un scalar de doi biți ajung cinci AND-uri pe componentă. Inversarea cu zero fixat folosește trei monoame pătratice. Vechiul cuvânt se măsoară abia când poate fi reconstituit din scalar și cuvântul nou. Pentru fiecare rezultat HMR se testează separat că XOR-ul dintre bitul vechi și termenii de corecție este zero pe toate probele.

| Element în baza aliniată | Spre perechi | Retur |
|---|---:|---:|
| Locator | 8.007 | 8.007 |
| Monom ↔ Newton | 5.057 | 5.057 |
| Newton ↔ reziduuri | 9.158 | 9.158 |
| **Total T** | **22.222** | **22.222** |

## VERIFIED · Faza și revenirea

[end_to_end.py](end_to_end.py) începe cu frontiera locală. După desfacerea în perechi, codorul R2 reduce 840 de fire la 750 la intrarea în fază. Ordonarea pozițiilor în turn cere o permutare publică a măștilor și aplicarea transpusei schimbării de bază după corecția g=xe. Aceasta adaugă 499.712 operații XOR clasice incluzând restaurarea, fără T. Toate cele 4.095 de măști independente revin la amprenta inițială.

| Variantă | Spre perechi | Retur | Împachetare ambele sensuri | Fază | Total T |
|---|---:|---:|---:|---:|---:|
| [h=10, patru sufixe](../receipts/end_to_end.json) | 6.598 | 6.598 | 1.722 | 19.215 | 34.133 |
| [h=9, proiecție cubică](../receipts/end_to_end8.json) | 27.964 | 24.751 | 1.722 | 19.215 | 73.652 |
| [h=9, aceleași intrări și teste reutilizate](../receipts/end_roll.json) | 26.074 | 22.861 | 1.722 | 19.215 | 69.872 |
| [h=9, turn aliniat](../receipts/end_tower.json) | 22.222 | 22.222 | 1.722 | 19.215 | **65.381** |

Toate rândurile cu fază au Q=876. Reducerea de 3.780 T între primele două variante h=9 păstrează intrarea. Diferența suplimentară de 4.491 T implică altă organizare a datelor primite. Rezultatele pe h=10 și h=11 încep mai târziu. [h=11 local](../receipts/tail.json) are nevoie de 748 T pe sens la Q=850, cu numărătoare deja translate. [Varianta Gemini](../gemini_phase/REPORT.md) pornește de la o frontieră distinctă de 750 de biți, cu numărătoare netranslate, și costă 25.131 T cu faza și returul incluse.

Blocul aliniat a trecut pe 116.993 de intrări. Testul integrat cu faza folosește cele 102.400 ponderate și 40 dirijate comune cu R2, inclusiv 51.168 de faze negative ponderate. Pe fiecare probă au fost verificați 45.381 de coeficienți HMR, în total 4.647.014.400 numai pe lotul ponderat. Nu sunt probe oficiale.

## Alternativă separată cu N păstrat până la frunze

[defer.py](defer.py) pornește de la pozițiile deja sortate și N original. Regrupează conversia în 17 diviziuni pătratice, apoi convertește 595 de diferențe la câte 117 T. [Pe 104.605 intrări](../receipts/deferred.json), costul este 89.607 T la dus și 86.583 T la întors, Q=876. Cu împachetare și fază, subtotalul prin compunere este 197.127 T. Producerea pozițiilor și H lipsesc. Această cale înlocuiește întregul bloc de numărătoare distribuite.
