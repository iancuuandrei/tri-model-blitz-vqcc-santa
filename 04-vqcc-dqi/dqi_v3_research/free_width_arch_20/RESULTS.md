<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · 14.396 T eliminate la 889 Q de la intrarea mixtă

**VERIFIED, segment conectat.** De la patru coeficienți inițiali și 31 de cifre deja convertite, până la aplicarea fazei în toate punctele și înapoi, am măsurat **295.395 T la 889 Q**. Pe aceleași porturi, [R18](../free_width_arch_18/RESULTS.md) costă 309.791 T. Toată diferența provine din rezolvitor. În ambele simulări acesta păstrează patru biți pentru oprire în timpul scanării.

**PROJECTED.** Pentru 300 B mai încap strict sub **23.252,858 T**, pentru 290 B sub **12.631,263 T**, iar pentru 285 B sub **7.320,465 T**. Presupunem același factor de penalizare ca la referința fără erori și același vârf global. [Prima inversare normalizată din R17](../free_width_arch_17/receipts/ratio.json) cere deja 39.798 T. Dacă păstrăm acea operație fără suprapunere, lipsesc 16.545,142 T până la 300 B chiar înainte de restul extragerii. O nouă intrare trebuie să reducă și costul conversiei deja conectate sau să evite explicit pregătirea cifrelor.

[Programul integrat](chair/linked.py) · [Rezultate](RESULTS.json) · [Lotul ponderat](receipts/weighted.json) · [Regresiile](receipts/linked.json) · [Verificarea bugetelor](chair/consolidate.py) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## Reduceri succesive la aceeași interfață

| Variantă, VERIFIED | Dus T | Retur T | Total T | Economie față de rândul anterior |
|---|---:|---:|---:|---:|
| [R18](../free_width_arch_18/receipts/tight.json) | 85.540 | 86.836 | 172.376 | |
| [Evaluare comună](receipts/crossing.json) | 84.316 | 85.612 | 169.928 | 2.448 |
| [Comparații comune](receipts/thresholds.json) | 83.034 | 84.330 | 167.364 | 2.564 |
| [Control pe întregul traseu](receipts/controls.json) | 79.370 | 80.666 | 160.036 | 7.328 |
| [Pereche transpusă](receipts/adjoint.json) | 78.342 | 79.638 | 157.980 | 2.056 |

La dus se adaugă 31.665 T de sinteză, 858 T de pregătire și 8.166 T de ieșire triunghiulară. Rezultă 119.031 T. Scanarea costă 45.045 T o singură dată. La întoarcere sunt 8.166 T, 79.638 T, 858 T și 42.657 T, în total 131.319 T. Am verificat fiecare sumă direct din contoarele operațiilor. Cele 2.688 de semne HMR amânate până după scanare sunt corectate la retur.

### Evaluare comună la granița coeficienților

Am reprodus independent [rezultatul Neon din R15](../free_width_arch_15/neon_transport/REPORT.md), inclusiv fișierele JSON identice octet cu octet. În R20 am folosit schema punctelor de evaluare și am modificat programarea registrelor. La treapta m, încărcăm încă un coeficient pentru m impar, doi pentru m par. În produsul numitorului folosim aceleași prime m evaluări ca în produsul datelor. Coeficienții suplimentari sunt activați numai la schimbare de roluri, când multiplicatorul α al numitorului este zero. Pe celelalte ramuri coeficienții suplimentari sunt zero. Rezultă exact produsul scurt cerut în ambele situații. [Implementarea](chair/crossing.py) verifică restricția matricelor de evaluare înainte de a le folosi.

La trecerea dintre cuvinte avem 852 de fire de date, patru pentru oprire, două registre de câte patru biți și un indicator. Rămân 24 de fire. După prima mască eliberăm pragurile prin HMR și corectăm fazele. La vârf rămân doar cele două cuvinte temporare de câte 12 biți. După eliberarea celui de-al doilea, refacem pragurile. Costul este inclus. Nu am adăugat separat economia rutării raportată la 939 Q.

### Un singur arbore pentru comparații

Pentru registrul d de patru biți definim Tₖ=[d<k], T₀=0 și T₁₆=1. Fie 2ʲ cea mai mare putere a lui doi care divide k, L=k−2ʲ și H=k+2ʲ. Atunci

    Tₖ = T_L ⊕ ((T_H ⊕ T_L) ∧ ¬dⱼ).

În afara intervalului [L,H) cele două praguri coincid. În interior decide bitul j. [Arborele](chair/thresholds.py) generează doar strămoșii pragurilor cerute, începând cu T₈=¬d₃. Fiecare nod nou, în afara rădăcinii, costă un CCX și un HMR cu faza corectată în ordine inversă. Am verificat toate cele 16 valori ale lui d la fiecare dintre cele 16 trepte. Vârful arborelui este de zece fire. [Controlul](chair/controls.py) aplică aceleași principii la selecția din istoricul excepțiilor, deplasarea cuvintelor și reconstrucția centrală. La deplasări, intervalul final poate fi lăsat deschis la dreapta deoarece înălțimea nu depășește limita treptei din R18.

### Două coordonate transpuse cu un cuvânt temporar

În baza 1,X,q,Xq,… cu q=X²+X+2048, pentru o pereche care începe la indice par, notăm cele trei intrări prin y₀,y₁,y₂. Coeficienții cifrei sunt a,b. [Calculul](chair/adjoint.py) folosește

    p₀ = a(y₀+y₁)
    p₁ = (a+b)y₁
    p₂ = b(2048 y₀+y₂)
    z₀ = p₁+p₀
    z₁ = p₁+p₂.

Formăm p₁, îl adunăm condiționat la ieșirea impară, apoi adunăm p₀ în același cuvânt și folosim z₀ la ieșirea pară. Plata HMR folosește direct z₀=ay₀+by₁. Refacem loc pentru p₂ și încheiem ieșirea impară sub același control. Datele de margine au formule separate. Acest calcul necesită trei produse de corp și trei adunări controlate pentru fiecare pereche mascată, înainte de costul selecției. Verificarea pe baza tensorului a comparat 732.672 de cazuri cu programul anterior, inclusiv biții de control și revenirea pe fire inițial ocupate.

## Acoperire și limite

* **VERIFIED, rezolvitor.** Fiecare dintre cele patru variante a trecut separat cele 4.181 de istorii din modelul polinomial R18, 3.325 de cazuri pe coloanele excepționale și 103.078 de cazuri de referință. Ultimul lot include 102.400 de probe din wₖ², 14 istorice și 664 dirijate. Ultima variantă a verificat pe acest lot 2.235.967.976 de perechi semn HMR–intrare. Amprentele intrării și ieșirii coincid cu R18.
* **VERIFIED, circuit conectat.** În cele 102.400 de probe ponderate am verificat 419.328.000 de selectoare, 5.031.936.000 de coeficienți binari și 7.961.395.200 de perechi semn HMR–intrare. Au fost 3.178.965 de incidențe ale suportului. Cele 2.768 de cazuri de regresie din opt suporturi au încă 86.918 incidențe și 215.206.464 de perechi semn HMR–intrare. Amprentele măștilor, suporturilor și fazelor coincid cu R18. Zero diferențe de valoare, fază ori auxiliare. Lotul ponderat este reutilizat între teste.
* **PROJECTED, lipsuri.** Pregătirea celor 31 de cifre din cele 70 de momente, controlul coerent al salturilor impare, integrarea controlului de concurs, bugetul clasic și calificarea integrală sunt deschise. Nu convertim subtotalul într-un scor de concurs.
* **CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au construit fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele porturilor și costurile. `./replay.ps1` adaugă două teste scurte, iar `./replay.ps1 -Full` regenerează și compară toate cele șase rezultate. Scripturile sunt executate sub [limitele CPU și memorie](guard.py).
