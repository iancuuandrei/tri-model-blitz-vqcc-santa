<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Ce am conectat pe porți și ce costă

**VERIFIED.** Cu aceleași cadre la granițele aritmetice, am redus subtotalul ales de la **167.578 la 146.232 T**, dus și retur. Controlul a trecut de la un test comun pentru două grade la două decizii locale, cu o singură inversă transportată între ele. Diferența de **21.346 T** aparține celor două prototipuri de aici. Nu se poate scădea din scorul unui alt decodor.

[Derivare și limite](chair/DERIVARE.md) · [Două grade printr-un determinant](chair/DOUA_GRADE.md) · [Buget](receipts/handoff_budget.json) · [Rezultate](RESULTS.json) · [Reproducere](replay.ps1)

## Circuitul local

| Ambele sensuri, T | [Pereche](receipts/routed.json) | [Pași individuali](receipts/units.json) | [Inversă transportată](receipts/remask.json) |
|---|---:|---:|---:|
| Prefixul de nouă grade cu control furnizat | 23.434 | 23.434 | 23.434 |
| Proiecții și inverse locale | 38.688 | 38.688 | 38.688 |
| Actualizările rândurilor și inversele de capăt | 82.836 | 82.420 | 79.716 |
| Activare și ștergere, inclusiv trecerea internă | 22.620 | 3.536 | 4.394 |
| **Subtotal al porților simulate** | **167.578** | **148.078** | **146.232** |

**VERIFIED.** Pentru varianta finală am testat câte 102.400 de probe din distribuția wₖ², 14 istorice și 664 dirijate. Am comparat amprentele intrărilor și ieșirilor fiecărui pas, am refăcut toate cele 70 de momente și am verificat 1.720.577.976 perechi semn HMR–intrare. Zero diferențe de valoare, fază locală sau curățare. Vârful măsurat în secțiunile de porți este de 889 Q. Același lot se reutilizează. Numărul de semne nu reprezintă un număr de probe oficiale.

Programul [remask.py](chair/remask.py) calculează cei doi indicatori de nenulitate cu două lanțuri de câte 11 produse și un CCX final. Între pași, la rândurile x,b și primul reziduu e, c=[x≠0][b≠0] și p=c/x, cu inversa lui zero definită ca zero. Formăm f=[b=0]⊕[e=0]. Actualizăm c cu f[x≠0] și p cu f·inv0(x). Operația este o involuție. Tariful este 22 + 12 + 67 + 22 = 123 T. Pachetul apare și dispare la cele două capete cu 67+37 T. În total, 2×23+123+104=273 T pe pereche și sens, față de 344. Diferența de 1.846 T pentru 26 de traversări este deja inclusă în tabel.

**Operații încă pe cuvinte.** Calculul bitului de intrare și excepțiile din prefix, schimbarea dintre cofactor și momente, alinierea gradului, execuția salturilor și opririlor, inversarea ponderată de ieșire și legătura cu Chien. Costul global, lățimea globală și corecțiile de fază ale acestor operații sunt necunoscute. Un test separat la portul E a realizat și toate salturile din trei ferestre pe porți, însă enumerarea lor separată este prea scumpă pentru acest buget.

## Un singur pas și pentru saltul de două grade

**VERIFIED pe cuvinte.** [jump2.py](chair/jump2.py) actualizează ambii numitori printr-o matrice de determinant z⁴. Nu împarte prin primul reziduu. La retur decide numai din rândurile disponibile dacă transformarea s-a aplicat. Pe lotul ponderat s-a aplicat de 1.102.103 ori în cazul obișnuit și de 254 de ori la un salt de două grade. Celelalte 477 de salturi ponderate cer o altă aliniere sau recurența generală. Au existat 99.816 ferestre complete cu determinant nul, inclusiv la sfârșitul suportului, și 129.027 de vizite cu grad incomplet. Am reprodus amprenta pentru Chien în toate cele trei loturi. Separat, 4.095 de cazuri impuse de salt și 4.095 cu determinant nul au trecut verificările algebrice. [Recipisă](receipts/jump2.json)

**VERIFIED pe porturile vechi.** [Proiecția GF(64)](receipts/pool64.json) și [cei doi pivoți E](max_hmr/REPORT.md) reduc două seturi de operații disjuncte cu 3.744 și 3.172 T. Aceste 6.916 T compară componente cu intrări furnizate, înainte de integrare. Nu se adună cu reducerea de 21.346 T. [Auditul de stare](max_audit/REPORT.md) și [testul codării](receipts/aliases.json) includ o coliziune reală a variantei fără grad. Noua codare trece și 2.542.995 de combinații sintetice de tăietură, grad și scară.

## Bugetul pe care trebuie să-l închidem

| Țintă PROJECTED la 889 Q | Pentru toate operațiile lipsă cu Chien neschimbat | După minimul de rang pentru cele 52 de treceri separate |
|---|---:|---:|
| <300 B | <128.450,818 T | <115.346,818 T |
| <290 B | <117.829,223 T | <104.725,223 T |
| **<285 B** | **<112.518,425 T** | **<99.414,425 T** |

Limita de rang 13.104 T presupune granițe curate expuse separat la toate cele 13 îmbinări. Ea nu este un cost realizat. Dacă singura sursă de neliniaritate a schimbărilor este produsul scalar la 42 T, în acel model minimul devine 45.864 T. Vechiul S3, normalizarea și conversia separată la minimul de 662 T ar depăși împreună chiar plafonul de 300 B cu peste 13.085 T. Din acest motiv continuăm cu [inversarea unificată](../free_width_arch_09/chair/unified.py) și o [reprezentare a locatorului prin reflexii](../free_width_arch_09/chair/mirror70.py).

**CERTIFIED din arhivă.** [Circuitul de referință](../../dqi_astra76_grandfusion_q889/RESULTS.md) are 306,231705418 B, 889 Q și 325.266,923695 T taxate pe probă. Nu s-au rulat noi calificări oficiale și nu s-a generat sau încărcat un circuit de concurs. Cod Apache-2.0. [Atribuiri](NOTICE).
