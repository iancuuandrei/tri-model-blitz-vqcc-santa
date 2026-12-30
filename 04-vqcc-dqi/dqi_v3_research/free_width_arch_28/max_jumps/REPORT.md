<!-- SPDX-License-Identifier: Apache-2.0 -->
# R28 · Prima coloană cu toate salturile impare

**VERIFIED pe porți.** Din cele 35 de cifre R13, circuitul general produce exact cele 71 de cuvinte $(X^hD,X^hA)$ și reface banda după o probă de fază. Costă **283.519 T la 880 Q**. Programul pentru salturi de maximum 7 acoperă tot lotul R27 la **150.862 T**, însă are contraexemple pe suporturi valide. Cele trei limite sunt alegeri publice de circuit. Circuitul deduce toate comenzile din cei 840 de biți ai benzii.

| Salt maxim | Dus T | Retur T | Recodare inclusă, ambele sensuri | Total T | Q maxim | Semne HMR la probă |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 48.963 | 62.417 | 12.020 | 111.380 | 880 | 923 |
| 7 | 67.526 | 83.336 | 20.626 | 150.862 | 880 | 954 |
| 35 | 126.173 | 157.346 | 78.926 | 283.519 | 880 | 1.003 |

La limita 3, extinderea față de R13 simplu (68.680 T) costă 42.700 T. La limita 35, deplasările și testele lor costă singure 134.019 T dus-întors. Toate variantele lasă 852 Q la proba de fază.

## Descompunerea

Cu $q=X^2+X+2048$, fie $d=\sum_{j=0}^e q^j d_j$, $d_0\ne0$. Recodăm blocul natural $0^e,d_0,\ldots,d_e$ în $d_0,0,d_1,\ldots,0,d_e$. Din dreapta citim coeficienții în ordine descrescătoare. În fiecare ceas aplicăm

$$ (F,G)\ \longmapsto\ (qG+b\,N(F),F). $$

$N$ elimină din multiplicand puteri ale lui $q$ prin deplasări binare controlate de zerourile de jos. Pe o cifră de date intră $F=q^jF_0$ cu $j\le e$ și $F_0$ unitate la $q$, deci $N(F)=F_0$. După o cifră $b$ și separatorul zero, perechea devine $(q^{j+1}F_0,qG+bF_0)$. Inducția Horner dă la final $(dF_0+q^{e+1}G_0,q^eF_0)$. Pentru trei ceasuri citim $d_1,0,d_0$. La separator, multiplicandul poate chiar dispărea. Restul și cifra sunt atunci zero și inversa extinsă cu $0^{-1}=0$ reface cifra. Pe date împărțim restul primului rând prin $N(F)\bmod q$. Rândul al doilea păstrează $F$ intact.

## Marcajele și oprirea

$R_i=1$ indică o cifră urmată de separator. La poziția $i$ în banda inițială, cele două marcaje precedente nule permit începerea unui bloc. Un prefix de $e$ zerouri înaintea primei cifre nenule aprinde $R_i,R_{i+2},\ldots,R_{i+2e-2}$. O fereastră complet nulă, până la limita posibilă inclusiv, înseamnă umplere. La poziția $p$ schimbăm cifrele $p,p+k$ pentru fiecare $k$ crescător cu $R_p R_{p+2}\cdots R_{p+2k-2}=1$. Schimburile anterioare ultimului mută doar zerouri.

De la dreapta la stânga, poziția $i$ este inactivă exact dacă cifra și $R_{i-1},R_{i-2}$ sunt nule. Contorul acumulează lungimea $h$ pe măsură ce măsurăm marcajele. La retur, $h=\operatorname{ord}_X D^*$, apoi $R_{i-1}$ se reface din cifra nulă la $i$, $R_{i-2}=0$ și poziția activă $i+1$. În ceasurile inactive se scoate temporar $X^r$ și se scrie $X^{r+1}$. Cele 6 măsurări ale lui $h$, marcajele, comenzile deplasărilor și cele 816 semne ale cifrelor se achită individual.

**Coliziune verificată.** Pentru $A=10+6X$, ambii locatori $q+A$ și $q^2+A$ se descompun în rădăcini simple nenule. Benzile $(1,A)$ și $(1,0,A,0)$ completate cu zerouri coincid după intercalare. Diferența dintre lungimile 2 și 4 trebuie deci păstrată chiar pe suporturi valide. [Recipisa](receipt.json) include rădăcinile și amplitudinile în orientarea inversată.

## Lățime și verificare

Înmulțirea se desparte într-un cât prin $r$ evaluări și un rest de 99 T. În timpul produsului de 24 de biți, dacă $h>0$, termenul constant al multiplicandului e nul. Dacă multiplicandul a fost deplasat, coeficientul superior e nul. Stocăm acolo condiționat biții de control și îi restaurăm după produs. La $r=1$, pentru $h\ge4$ folosim cifra următoare încă nulă. Sunt cel mult 852+4+24 Q în produs.

Simulatorul evaluează porțile neliniare pe planuri de biți și compune liniar transformările fără ancile. Am verificat toate cele 765 de perechi de biți din tensorii de rang 6, 15, 42 și 99. În varianta generală am verificat **107.532 de rânduri și 10.925.788.860 de perechi semn–rând**, fără erori de valoare, fază sau retur. O corecție CZ omisă deliberat a fost detectată. RSS maxim 193.990.656 octeți.

* Cele 103.737 de intrări R27 au amprentele originale, inversate și $D^*,P^*$ identice cu [R27](../../free_width_arch_27/receipts/product.json). Am recuperat $P^*$ prin împărțirea exactă $(H D^*+A^*)/q^{35}$. Cele 102.400 de probe ponderate nu au salturi. În lotul dirijat, 134 din 664 de rânduri au salturi. Limita 3 admite 580 și exclude 84. Limita 7 admite toate cele 664.
* În plus am verificat greutatea zero, cele două intrări cu aceeași intercalare și 1.318 cazuri R13 orientate pentru a forța salturi de la 1 la 35. Dintre ultimele, 392 ies din domeniul variantei cu limita 7. Pentru proba structurală generală am păstrat 2.474 de benzi artificiale și am exclus din lot 239 care nu îndeplinesc $\operatorname{ord}_X D^*=35-m$. Selecția de domeniu este numai în generatorul de teste.

**PROJECTED.** Dacă citirea încape la 140.000 T și 880 Q, din plafonul de 308.939 T pentru 285 B rămân 57.559 T la limita 3 și 18.077 T la limita 7. Varianta generală depășește plafonul cu 114.580 T înainte de extracție. Adunarea cu cei 140.553 T statici R24 la 889 Q ar da 251.933, 291.415 și 424.072 T. Lipsesc extracția fizică din momente cu retur, integrarea cu măștile inversate, tratamentul singularităților S3 și calificarea globală. Fără emitere, scor sau economie netă.

[Codul](check.py) este autonom, Apache-2.0. Sursele formulelor sunt [R13](../../free_width_arch_13/chair/TAPE.md), [R16](../../free_width_arch_16/chair/right.py), [normele R11](../../free_width_arch_11/max_pair24/check.py), [tensorul R12](../../free_width_arch_12/chair/digit.py), [locurile mixte](../../source76/tensor.py), [bugetul R24](../../free_width_arch_24/neon_compat/REPORT.md) și [orientarea R27](../../free_width_arch_27/chair/DERIVATION.md). Reproducerea folosește prefixul CPU impus și `python -I -B ..\guard.py check.py`.

