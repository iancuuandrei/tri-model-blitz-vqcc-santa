<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra look · 0→9 cu o singură diagonală de reziduuri

**Verdict · 18.342 T dus + 18.402 T întors = 36.744 T la 889 Q.** Depășim pragul strict de 20.346 T cu 16.398 T. Pe traseul regulat cu bit furnizat, circuitul pornește din (1,S), produce (D₉,D₈) și coada intactă, apoi revine doar din ieșiri. Evită schimbul B↔R. Pachetul se închide la 9. **build=false**, **net_saving=null**.

## Ce putem anticipa înainte de 7

La intrarea în rândul i folosim d=Dᵢ, q=Dᵢ₋₁, e=[dS] de la poziția 2i și Fᵢ=(Lᵢ,Mᵢ)=fᵢ₊₁. Perechile sunt în ordinea puterilor lui z. Dacă a=(Lᵢ+zMᵢ)d+z²q, atunci z²de′=ae+1 implică z²H′=H+Fᵢe². Pentru i=0…6 definim

    Wᵢ=eᵢ[7−i],   Zᵢ=eᵢ[8−i],   gᵢ=Fᵢ/Lᵢ².
    Wᵢ₊₁=LᵢZᵢ+MᵢWᵢ+Wᵢ₋₁,      W₋₁=0.

A doua egalitate rezultă direct din recurența lui d. Ridicarea la pătrat separă contribuția lui Zᵢ în trei termeni. Termenii cu Wᵢ₋₁ și Wᵢ₊₁ pot fi mutați la rândul vecin. Pun g₋₁=g₇=0 și acumulez în cele patru locuri ocupate inițial de S[14:18].

    T[0:2] ^= Fᵢ Wᵢ²
    T[2:4] ^= Kᵢ Wᵢ²,    Kᵢ=gᵢ₋₁+Mᵢ²gᵢ+gᵢ₊₁.

La margine lipsește exact g₆W₇²=(AB mod z²)X₀², fiindcă W₇=A₀X₀. Deci **T conține X la 7**. Refacerea lui H costă pe sens 12 T pentru cX₀ și 5×42 T pentru produsul trunchiat, în total **222 T**. La retur aplic aceeași operație XOR.

Programul folosește H numai pe vechiul interval până la 14. Pentru i≥1 extrage W prin e=dH+z²qe² local. Scriind x=H₀, y=H₁ și w=W/(d₀²x), prima contribuție este (x,y)(d₀w)². A doua începe cu (dq mod z²)(W/d₀)². La i<6 îi adaug H[2:4](d₀w)²+(x,y)(d₁w)², deoarece a₁/a₀=Mᵢ/Lᵢ+d₁/d₀ și gᵢ₊₁=a₀²H′[0:2]. La i=6 îi adaug doar (x,y)(d₀yw/x)². La i=0 ambele perechi folosesc S[0:4](S₇/S₀)². Astfel nicio treaptă nu citește un f viitor sau Z. Mascarea factorului comun anulează operațiile pe ramura inactivă.

**Spațiu.** Zero cuvinte persistente în plus. Cele patru acumulatoare înlocuiesc T. W ocupă tranzitoriu un cuvânt. Cele 36 de fire peste 71×12+1 includ pachetul și două cuvinte libere. La schimbarea inversei păstrez un singur cuvânt și folosesc celelalte două pentru calcul. La fiecare tăietură rămân 865 de fire ocupate, cu pachet, și 24 curate.

## VERIFIED · porți contorizate

| Componentă | Dus | Întors |
|---|---:|---:|
| Nucleu 0→7, fără închiderea de la 7 | 7.044 | 7.074 |
| Proiecția rândului 0 | 210 | 210 |
| Formarea surselor 1…6 și pregătirea scărilor | 4.200 | 4.200 |
| Actualizările 1…6 | 2.160 | 2.160 |
| Refacerea scărilor și eliminarea surselor | 2.814 | 2.814 |
| X↔H | 222 | 222 |
| Pivoții 7→9 | 1.653 | 1.653 |
| Pachet la 9 | 39 | 69 |
| **Total** | **18.342** | **18.402** |

Proiecțiile costă 9.384 T pe sens. Numai readucerea auxiliarelor și scărilor în forma cerută pentru rândurile 1…6 consumă pe **un sens** întregul buget de 2.814 T rămas pe ambele sensuri.

[Programul](check.py) verifică toți biții la fiecare dintre cele nouă tăieturi, inclusiv ambele forme la 7, controlul, coada, faza și curățarea. Au trecut 102.209 active, dintre care 28 cu A₇=0, și 869 inactive. Cele 3.078+2.970 măsurări au dat 623.415.744 verificări semn–intrare. Zero erori. Amprenta ieșirii coincide cu referința recent la 7. Reproducerea folosește prefixul din BRIEF și `python -I -B ..\guard.py check.py`. [Recipisă](receipt.json) · [Predare](handoff.json)

## Martor pentru împărțirea calculului între rânduri

Fixez nucleul fizic 0→7 și pivoții H de la 7→9. Pe cele 8.174 de traiectorii active dintre primele 8.192 ponderate acord gratuit constanta, intrarea sensului și **toate** produsele CCX ale nucleului, indiferent de moment. Acord inclusiv gᵢWᵢ₋₁² și gᵢWᵢ₊₁² la orice rând. Ultimul termen acoperă gratuit X↔H. În acest spațiu, oricare dintre cele 128 de alegeri de rânduri unde eliminăm Z are aceeași contribuție centrală gᵢ(MᵢWᵢ)², modulo termenii acordați. Pentru acumulare la fiecare rând, diferența a două stări consecutive expune fiecare contribuție.

| Rang binar cumulativ | Dus | Întors |
|---|---:|---:|
| Intrare, constantă și produsele nucleului | 7.134 | 7.001 |
| Cu termenii vecini gratuiți | 7.446 | 7.313 |
| Cu W₁…W₆ | 7.518 | 7.385 |
| Cu primele perechi | 7.686 | 7.553 |
| Cu cele centrale | 7.854 | 7.721 |

Creșterea de **408 biți pe sens** cere minimum 34 M dacă operațiile noi sunt combinații afine binare și produse de corp cu 12 biți de ieșire. La 42 T/M rezultă **14.226+3.306+2×34×42=20.388 T**, cu 42 T peste prag chiar oferind conversia gratuit. Expunerea tuturor Z₁…Z₆ pe parcurs duce la 40 M pe sens. Expunerea tuturor Kᵢ în varianta cu o diagonală cere 48 M pe sens. Rangurile se referă la reuniunea valorilor de-a lungul programului.

Dacă se expun W₁…W₆ și toate perechile Kᵢ, rangul mai acoperă și gruparea pe perechi de rânduri. Cele 6+14 cuvinte și cele 4 contribuții independente pentru fiecare dintre 4 grupuri disjuncte dau minimum 36 M pe sens. Independența sumelor disjuncte rezultă din independența celor 28 de contribuții individuale față de W și K.

**Limită.** Aceste tarife condiționate lasă deschise grupările fără asemenea intermediari, modificarea nucleului și folosirea directă a produselor de biți. Pentru modelul de rang porțile, HMR și Q global rămân null. Prototipul local măsurat nu include obținerea controlului, salturile, rutarea și integrarea până la S3. Niciun scor global nou.
