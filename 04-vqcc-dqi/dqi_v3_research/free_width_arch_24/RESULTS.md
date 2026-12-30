<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Citirea directă a numărătorului și 70 de puncte eliminate

**VERIFIED, segment pe porți.** Pornind din perechea D*,P*, aplicarea fazei și revenirea la aceeași pereche costă **219.924 T la 889 Q**. Sunt incluse 43.896 T pentru scanarea scurtată. Față de scanarea celor 4.095 de puncte de la aceeași intrare fizică, diferența este de **1.149 T**. Operația pe momente pentru corecția fazei este testată separat și costă 840 de operații Z condiționate, zero T. Circuitul dintre momente și perechea de polinoame este implementat pe cuvinte. Costul său fizic rămâne necunoscut.

**PROJECTED.** Pentru vârful global de 889 Q și penalizarea de referință, costul întregii intrări, inclusiv returul, controlul și integrarea, trebuie să fie strict sub 98.723,858 T pentru 300 B, sub 88.102,263 T pentru 290 B și sub 82.791,465 T pentru 285 B. Chiar și modelul din [R23](../free_width_arch_23/RESULTS.md) care tarifează doar o parte din actualizările reziduului ar cere 104.544 T pe traseul de grad 35. Cifrele nu se scad din #76. La limita de 300 B deja lipsesc 5.820,142 T în acel model, înainte de celelalte operații.

[Arhitectură și buget](chair/FRONTIER.md) · [Rezultate](RESULTS.json) · [Conversie](chair/port.py) · [Citire completă](chair/continuous.py) · [Citire scurtată](chair/gauge.py) · [Schimbarea măștilor](chair/coordinates.py) · [Manifest](RESEARCH.sha256) · [Proveniență](NOTICE)

## O singură transformare pentru ambele sensuri

Considerăm seria la infinit a celor 70 de momente. Pe suporturi valide avem S=P/F, cu m=deg F cel mult 35, deg P<m, F(0)≠0 și m rădăcini simple nenule. Folosim scara lui F din [R23](../free_width_arch_23/chair/folded.py). Notăm h=35−m, q=X²+X+2048 și H partea polinomială a lui q³⁵ S. Polinomul A=q³⁵P+FH are grad sub m. Scriem H=Hₗ+qᵐHᵣ cu Hₗ redus modulo qᵐ.

Pentru m>0, identitatea terminală de determinant este FB+GA=qᵐ⁻¹. Prin urmare

    Q = (F Hₗ + A)/qᵐ = F Hᵣ + qʰ P,
    qGQ = 1 mod F,
    P = (qʰ⁺¹ G)⁻¹ mod F.

F este coprim cu q. F și G sunt coprime prin determinant. Deoarece ambele argumente au grad sub m, aceeași operație aplicată lui P dă înapoi G fără schimbare de scară. Pentru m=0 cele două rânduri secundare sunt nule.

[Programul](chair/port.py) scoate completarea în q din R23 și introduce Xʰ în ambele rânduri. Pentru h nenul obține Hᵣ ca Q/F modulo qʰ, apoi împarte Q+F Hᵣ exact prin qʰ. La întoarcere h este ordinea lui D* la X. Intrarea inversă conține numai D*=XʰF și P*=XʰP. Calea numerică nu pune la dispoziția porților niciun pivot sau grad.

## Ce s-a verificat de la momente

**VERIFIED pe cuvinte.** [Recipisa](receipts/port.json) acoperă 102.400 de probe ponderate, 14 istorice, 664 dirijate, șase suplimentare și 648 sintetice. Toate cele 103.732 de intrări au fost reconstruite exact pe traseul invers. Separat, dezvoltarea directă a raportului P*/D* la infinit a reprodus toate cuvintele. Pentru cele 103.078 de cazuri care au și un tabel de referință din R10, ambele polinoame coincid la aceeași scară nenulă. Amprenta perechii D*,P* în lotul ponderat este `7c10a56c93a6ae46dd0d1fc28f87169b8dc37bd40e1f77f900fbfbc852540560`.

[Simularea completă a citirii](receipts/continuous.json) a primit ieșirea calculată din momente. [A doua simulare](receipts/gauge.json) reconstruiește aceeași intrare și ieșirea intermediară folosind tabelele existente. Ambele amprente trebuie să coincidă înaintea testului. Cele două simulări folosesc aceleași 102.400 de probe. Măștile celei de-a doua simulări sunt generate în noile coordonate clasice.

| Porți, VERIFIED | Scanare completă | Scanare scurtată |
|---|---:|---:|
| Pregătire și rezolvare la dus | 79.200 | 79.200 |
| Ieșire triunghiulară la dus | 8.166 | 8.166 |
| Scanare | 45.045 | 43.896 |
| Ieșire triunghiulară la retur | 8.166 | 8.166 |
| Rezolvare și refacere la retur | 80.496 | 80.496 |
| **Total T** | **221.073** | **219.924** |
| Perechi semn HMR–intrare | 6.942.003.200 | 6.863.155.200 |

Ambele trasee ating 889 Q și păstrează 1.632 de măști HMR peste scanare. Verificarea completă a controlat 419.328.000 de selectoare și 5.031.936.000 de coeficienți binari. Cea scurtată a controlat 412.160.000 de selectoare și 4.945.920.000 de coeficienți. Am verificat separat faza care acoperă toate cele 3.178.965 de incidențe ale suportului. Zero diferențe de valoare, fază, semne sau curățare.

## Cele 70 de momente în faza inițială

Fie Λ extragerea bitului inferior în baza de corp. Pentru orice mască binară μ există un unic coeficient c astfel încât μ·v=Λ(cv) pentru toate valorile v. Am verificat corespondența pe toate cele 4.096 de elemente. Alegem 70 de puncte nenule distincte din ordinea fixă a lui #76. Există un unic polinom W(X)=Σⱼ₌₀…₆₉ cⱼXʲ⁺¹ care realizează valorile cerute la aceste puncte. Matricea de interpolare este Vandermonde înmulțită cu o diagonală nesingulară.

    Σₓ Λ(W(x)e(x)) = Σⱼ Λ(cⱼ Sⱼ).

Înlocuim pe cele 70 de poziții măștile prin coeficienții din dreapta. La celelalte puncte adăugăm valorile lui W la măști. Această schimbare inversabilă păstrează 49.140 de biți clasici de intrare și permite scanarea a 4.025 de puncte. [Testul de coordonate](receipts/coordinates.json) verifică cele 840 de coloane ale hărții inițiale, apoi restabilirea tuturor măștilor și faza pe 64 de seturi dense de date arbitrare. Realizarea liniară explicită necesită 20.636.482 adunări binare clasice pe sens. Numărul de operații diferă de numărul de biți de stocare. Alocarea într-un fișier de concurs nu a fost verificată.

## Cele 379 de relații

Am păstrat ordinea și forma pătratică din [#76](../source76/trace_plan.py). La intrarea în scanare sunt 852 de fire de date și patru pentru oprire. Am alocat 22 de acumulatoare și 11 fire temporare. Suma este 889. Pentru grupurile de puncte care anulează toate monoamele de la gradul 0 la 105 se anulează și suma urmelor lui D*(x)³. În ultimul punct refacem unul dintre cele cinci produse din prima treaptă prin celelalte patru și paritatea acumulată. Am verificat bit cu bit produsul refăcut înainte de folosire, inclusiv plata HMR la eliberare. Formula costului este 11×4.025−379=43.896 T. Din economia față de scanarea completă, 770 T provin din punctele omise și 379 T din relații. O parte din aceste idei este deja folosită de #76.

## O singură inversare la locul pătratic

**VERIFIED pe cuvinte.** [Astra](max_twisted/REPORT.md) a obținut K și returul complet pentru 103.078 de cazuri printr-o ridicare urmată de o rezolvare Hankel. Am repetat independent programul și am comparat ambele amprente. Au fost necesare salturi de grad în 384 din 102.400 de cazuri ponderate. Aducerea în registre a lui D*, K și r prin forme afine simultane cere cel puțin 1.068 Q pe sublotul de rang. Cu toate cele 33 de componente ale lui σ limita ajunge la 1.248 Q.

**PROJECTED.** Pentru două generări ale coloanei rezultă 88.044 T, iar cu regenerare și retur explicit rezultă 159.120 T, înaintea controlului. Prima cifră presupune stocarea sau ștergerea ieftină. Niciuna nu intră în totalul fizic. [Recipisă independent reprodusă](max_twisted/receipt.json).

## Completare înaintea convertorului

**VERIFIED, reproducere independentă.** [Adaptorul](neon_compat/REPORT.md) înlocuiește puterile lui X de ordin cel puțin doi cu factori pătratici distincți fără rădăcini în corpul de bază. Costă 3.654 T pe sens, 7.308 T la 889 Q, și eliberează toate auxiliarele înainte de convertor. Pentru fiecare dintre numărătorii P și A, pe 103.733 de intrări în orientarea inițială au trecut testele adaptorului și calculul convertorului pe cuvinte. Din cele 102.400 de probe ponderate ar fi eșuat 90.078 fără adaptare. Am reprodus identic [recipisa](neon_compat/receipt.json) și [rezumatul](neon_compat/handoff.json).

**PROJECTED.** Combinarea cu porțile convertorului moștenit și scanarea din #76 ar da 140.553 T statice, de la perechea furnizată la fază și înapoi. Validarea pe cuvinte nu măsoară acest ansamblu. Rămân de tratat singularitățile interne, chiar cu o completare corectă.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au construit fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul, amprentele și costurile. `./replay.ps1 -Full` regenerează cele patru rezultate.
