<!-- SPDX-License-Identifier: Apache-2.0 -->
# R29 · Extracție prin diferențe de fracții pe un arbore

**VERIFIED pe cuvinte.** Din cele 70 de momente am obținut intrarea mixtă R28 și am recuperat toate momentele pe **103.730 de cazuri**. Returul primește doar primele patru coordonate t brute și cele 31 de cifre q. Pe 102.400 de intrări ponderate, amprenta portului este identică cu [R28 linked4](../../free_width_arch_28/receipts/linked4.json), `f226f82b2df16d30128489fabf4c723c96b0d9c6e8f8b87a148e4e64d937426a`.

**PROJECTED.** Nu ating 100.345 T la 876 Q. Modelul aritmetic cu tăieturile optimizate dă **222.258 T dus-întors**, cu 121.913 T peste buget înainte de curățare și comenzi. **VERIFIED pe porți izolate.** Proiecția a opt cifre costă **4.554 T la 840 Q**, cu cei doi operanzi deja calculați. Nu există un circuit complet sau un scor nou. `build=false`, `net_saving=null`.

## Trei matrici, câte una pe poziție

Urmez [convenția R28](../../free_width_arch_28/chair/start4.py). Inversez ordinea momentelor, ridic fiecare cuvânt la pătrat și aplic [baza R12](../../free_width_arch_12/max_bridge/check.py) prin Horner. Scriu $S=H(X(t))/(1+t)$, $t=(X+θ)/(X+\bar θ)$, $θ^2+θ=2048$. Cifrele aparțin extensiei E de 24 de biți peste corpul F cu 4.096 elemente. Pentru $a$ în E pun $L_r(a)=(a+\bar a t)(1+t)^{2r}$.

Desfac blocul [R13](../../free_width_arch_13/chair/TAPE.md) $0^e,a_0,\ldots,a_e$, $a_0\ne0$, în pași cu determinant exact $t$. Un contor semnat pornește la zero. Cât timp este nenegativ, el numără zerourile de la începutul blocului. Valoarea negativă indică numărul de continuări rămase, cu semn schimbat.

$$
Z=\begin{pmatrix}1&0\\0&t\end{pmatrix},\quad
U_e(a)=\begin{pmatrix}L_e(a)&t\\1&0\end{pmatrix},\quad
V_r(a)=\begin{pmatrix}1&0\\L_{r-1}(a)&t\end{pmatrix}.
$$

Z incrementează contorul. U îl schimbă din $e$ în $-e$. V se aplică la $-r$ chiar dacă cifra este zero, apoi incrementează contorul. Produsul $Z^e U_e(a_0)V_e(a_1)\cdots V_1(a_e)$ are primul rând $(\sum_{s=0}^e t^s L_{e-s}(a_s),t^{e+1})$ și al doilea $(t^e,0)$. Este exact omogenizarea blocului q. Termenul constant al numitorului rămâne nenul chiar în interiorul saltului. Nu este necesară anticiparea primului nenul ori a opririi.

## Ce se transmite de la stânga la dreapta

Punctul de plecare este deplasarea dintre fracții adiacente din [R23](../../free_width_arch_23/max_rolling/REPORT.md) și [R27](../../free_width_arch_27/max_pair/REPORT.md). Aici o aplic între capetele oricărui interval, chiar și când se taie un bloc incomplet. Fie $T_i$ produsul primelor i matrici, cu prima coloană $(F_i,A_i)$, $f_i=F_i(0)$ și $φ_i=A_i/F_i$. La intrarea în intervalul $[i,i+n)$ avem n coeficienți din $(S+φ_i)/t^i$. Dacă $j=i+k$ și prima coloană a produsului local pe $[i,j)$ este $(B,C)$, atunci

$$
\frac{φ_j+φ_i}{t^i}=\frac{C}{F_i F_j}.
$$

Termenii cu B se anulează, iar factorul lui C este $\det T_i=t^i$. Pe o frunză cu valoarea x, cifra este $\operatorname{inv}_0(f_i^2 x)$ pentru Z sau U și $f_i^2x$ pentru V. Inversa citește același contor din prefix și împarte la $f_i^2$ fie inversa extinsă a cifrei, fie cifra însăși.

La nod calculez $D=F_i F_j$, $M=CD$ modulo $t^n$. După fiul stâng, adun prin XOR în fiul drept numai coeficienții $[k,n)$ din $M z^2$, unde $z=1/D\bmod t^{\lceil n/2\rceil}$. Este suficient fiindcă $z^2$ își dublează precizia. Din $z=Dz^2$ urmează

$$
z_0=1/D_0,\qquad z_s=\sum_{v=0}^{\lfloor s/2\rfloor}D_{s-2v}z_v^2\quad(s>0).
$$

Sunt necesare cel mult 18 poziții pentru z. Nu inversez cozi complete la fiecare grupă și nu aplic două matrice triunghiulare cozii la fiecare pas. La retur refac expresia din cifrele stângi și aplic XOR după revenirea din fiul drept. Cele patru poziții mici se refac separat prin același algoritm. Tablourile de lucru din [program](check.py) nu sunt un plan de alocare cuantică.

## Proiecția transpusă pe porți

Pe $[18,35)$ cu tăietura 27, țintele sunt $[t^9,\ldots,t^{16}]M z^2$. Separ paritățile. Pentru o paritate, cu u coeficienți utili, d ieșiri și $a=u-d$, cer $y_j=\sum_{i=0}^{u-1}z_i^2 m_{a+j-i}$, cu $m$ nul la indici negativi. Împerecherea cu un vector w dă produsul scalar între m precedat de $d-1$ zerouri și convoluția $\operatorname{rev}(z^2)w$. Transpusa [Vandermonde R17](../../free_width_arch_17/chair/ratio.py) folosește $u+d-1$ puncte. Perechile $(9,4)$ și $(8,4)$ cer 12+11 produse E. Formula directă ar cere 56, adică 11.088 T în ambele sensuri la același tarif.

Am reconstruit [tensorul R12](../../free_width_arch_12/chair/digit.py) și verificat toate cele 576 de perechi de biți. Fiecare termen binar este un CCX conjugat prin stele CX pe trei grupe disjuncte. Simulatorul aplică efectul exact pe planuri de biți. Pe 103.730 de rânduri am măsurat **2.277 T și 1.037.258 CX pe sens**, 816 fire active și 24 intacte, fără HMR. Toate valorile, proba Z și returul au trecut. Omiterea deliberată a unui termen activ a fost detectată.

**Limita de conectare.** În cazul simplu, C are grad declarat 8 și numai 9 cuvinte F independente. M și z sunt determinate de C și de 17 cuvinte E din D. Cu cele 8 ținte și toate cele 60 de fire libere la 876 Q, portul simultan poate distinge cel mult $2^{9·12+17·24+8·24+60}=2^{768}$ stări. Cele 27 de cifre simple arbitrare și 8 ținte au peste $2^{839}$ valori. Portul integral nu poate codifica reversibil acea familie. Argumentul nu exclude domeniul restrâns al suporturilor RS. Cele două parități pot fi servite separat, cu cel mult 22 de cuvinte E active per apel. Producerea lor pe rând rămâne deschisă.

## Cost și reproducere

| PROJECTED, dus și retur | Echilibrat | Tăieturi optimizate |
|---|---:|---:|
| Proiecții și formarea lui z peste ordinul zero | 65.934 | 68.904 |
| Frunze, scări și inverse de ordin zero | 34.614 | 34.416 |
| Continuanți F și C | 78.792 | 68.460 |
| Produsele D și M | 51.894 | 50.478 |
| Total aritmetic | 231.234 | 222.258 |

Ipotezele sunt 35 de pași simpli activi, 42 T/produs F, 99 T/produs E, 228 T/inversă E după [tariful R13](../../free_width_arch_13/chair/CONTROLS.md), pătrări și schimbări de bază gratuite. Folosesc $r_{i+1}=f_i x_i=1/f_{i+1}$, deci $z_0=r_i r_j$. La două poziții, corecția este $r_{i+1}^2(\bar a_i+1/a_{i-1})$, cu ultimul termen zero la origine. Calculez F până la gradul 34 și C din ultimele $k-1$ cifre locale prin evaluări [R13](../../free_width_arch_13/chair/first_column.py). Pentru D,M aleg între interpolare în F și trunchiere în E. Am inclus și conversia inversă a primelor patru poziții. Programarea dinamică minimizează acest model aditiv, cu prima tăietură la 13. Cele 4.554 T izolate aparțin arborelui echilibrat și nu se scad din total. Lipsesc păstrarea și ștergerea fizică a cadrelor, comenzile coerente, integrarea salturilor în coloana R28 și pivoții singulari S3.

Am folosit [corpul #76](../../source76/chart63.py), primele 70 de coloane [R06](../../free_width_arch_06/six.py) citite pe felii, [recurența independentă și familia de salturi R13](../../free_width_arch_13/chair/odd.py) și [martorii R28](../../free_width_arch_28/receipts/fresh.json). Din 664 de cazuri dirijate, 134 au salturi. Familia de 648 acoperă toate lungimile impare 1–35. Doi dintre cei trei martori R28 au salt. Separat, 1.536 de benzi arbitrare au trecut prin două parantezări, inclusiv 483 incomplete. Am verificat 20 de forme de tensor și 26.112 comparații cu împărțirea directă.

Rulare în acest director cu prefixul CPU prescris, apoi `python -I -B ..\guard.py check.py`. [Recipisă](receipt.json) · [Predare](handoff.json). Apache-2.0, fără emitere, calificare sau upload.
