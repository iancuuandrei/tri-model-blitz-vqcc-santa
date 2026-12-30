<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 1 · Pista C · Involuții ANGLE

**GO pentru un singur B14 la 149 CCX cu L=7. NO-GO pentru extinderea imediată la <200M.** Pe #85, am schimbat 204 unghiuri pe 68 de rânduri din 17 bănci. Am recompilat și B13, afectat de 131 dintre schimbări. Pe #83, câștigul fără modificarea chimiei vine din împerecherea scrierilor. **CERTIFIED** rămâne exclusiv #86, 274.279.553,9219718 în trei verificări oficiale anterioare.

## Pragul de 150 · VERIFIED pe 11/127/42

| Construcție | m, L | CCX B13 / B14 | e₁ / e₂ (mHa) | Verdict |
|---|---|---:|---:|---|
| #85 T, arhivă | 22, 6 | 331 / 149 | 17,012470 / 19,694667 | trece |
| Aceleași cuvinte, grupare nouă | 22, 6 | 331 / **148** | identic | trece |
| Dreptunghi suplimentar, ambele capete libere | 22, **7** | **296 / 149** | **17,394389 / 19,728742** | trece |
| Varianta cu B13 fix | 22, 7 | 331 / 149 | 22,436610 / 19,920166 | ratează e₁ |
| #85 V9, două blocări, arhivă | 16, 12 | 183 / 183 | 19,657012 / 19,992561 | trece |

Am recalculat chimia martorilor #85. Costurile vechi provin din arhivă. Pentru varianta reușită Λ=283,25167038, E_gap=3,91505978 Ha, λ_eff=46,93151131, Q_ANGLE=128. Este o modificare a tabelei deja coantrenate #85. B14 are 79 produse înalte + 1 corecție de capăt + 3 produse joase + 66 scrieri. Rangurile m și L sunt cele ale desfășurărilor pe ieșire și pe adresa joasă, după eliminarea termenilor de pe axe.

Pe două direcții de ieșire independente u,v și trei funcții joase a,b,c, planele `u×(a,b)`, `v×(a,c)`, `(u⊕v)×(b,c)` au rang 6. Scriu două coloane prin `(f⊕b)(g⊕a)` și corecții pe axe. Tratez separat tripletele (a,b,ab) și (c,d,cd) din #85. La 148 CCX adaug produsul P·Q cu câte un selector afin din fiecare triplet. Îl introduc în două plane cu parteneri P și Q până la constante. Produsele joase suplimentare se reduc la P·Q sau zero. Două baze duale aleg coeficientul pe bănci. Am evaluat 6.000 de configurații prin costul local și am recalculat fizic selecția. Funcția a șaptea este cuplată de primele șase. Nu oferă o coloană complet liberă.

**PROJECTED.** Pentru varianta de rang 7, cele 13 costuri de prefix păstrate din #85 plus cele două tranziții noi dau 4.812 CCX/pas și 316,296M la Q=407, T_nl=6.935. Un singur loader sub 150 nu rezolvă scorul total.

### Involuții pe toate cele 35 de fire · VERIFIED

În cele 28 de tranziții B1…B14 din #83 f08 și #86, rangul diferențelor liniare este 30, iar pentru cele 630 de monoame de grade 1 și 2 este 615. Cei 15 invarianți neconstanți sunt explicați integral de cele cinci parități de semn și cele zece produse ale lor. Rezultatul privește exclusiv funcțiile de grad ≤2 ale datelor. Nicio bancă M16 nu are XOR integral nul.

Am conjugat încărcarea XOR cu `T(z)=z⊕t·p(z)q(z)`. Paritățile acoperă împreună toate cele 35 de fire și anulează t, deci T²=I. Pe f08 se schimbă 532–577 diferențe pe tranziție în reprezentarea internă. T costă două CCX în plus pentru fiecare pereche. Fiecare rând de mai jos păstrează exact cuvintele fizice.

| Tabelă | Tranziții | Reper arhivat | Împerechere | Cu T |
|---|---:|---:|---:|---:|
| #83 f08, m=22 | 8 | 246 | **241** | 243 |
| #83 f06, m=20 | 6 | 232 | **229** | 231 |
| #86 B14, m=24 | 1 | 262 | 264 | 266 |

La f08, după 13 scrieri din ultimul grup rămân cel mult 74 de forme înalte. Păstrez două produse timpurii care, împreună cu semnele și adresa, generează prin produse de grad ≤2 toate cele 93 de funcții independente. Din celelalte 77 de fire pot elibera două prin schimbare de bază și HMR fără CCX suplimentar. Astfel încap simultan ultimele cinci funcții joase.

La f06 cele trei blocuri fixe de cinci coloane au toate rang înalt 91. O poartă împerechează cel mult două coloane. Așadar 3×⌈91/2⌉=138 scrieri sunt necesare și suficiente în acea partiție. Cu baza de 80+11 rezultă 229. Limita nu este globală.

La B1, m=30, atât #83 f08 cât și #86 au rang înalt 183 la M8, deci necesită cel puțin 92 de scrieri pereche. Testul alternativ M32 cu eliberare timpurie a părintelui a costat 548 CCX și un CCZ condiționat, peste reperul 273. Media teoretică este 548,5. Eliberarea în ordinea obișnuită ar evita acel 0,5. Verificatorul facturează media observată.

**PROJECTED.** Pentru Q=405 și T_nl=6.439, păstrând celelalte costuri arhivate, ambele versiuni #83 ajung la 3.852 CCX/pas. La f08 rezultă 268.808.274,49 pentru λ_eff=46,92951528. La f06 rezultă **268.782.323,33** pentru λ_eff=46,92498463. Aliasul live a trecut de la f08 la f06 în timpul consiliului. Am fixat ambele arhive prin SHA-256 și am reconstituit exact cuvintele fizice ale fiecăreia.

### Aritmetică modulară pe bazele reci #78 · VERIFIED

| M | b | CCX B0 / B14 | e₂ B14, 42 / 37 copii (mHa) | Minimum de rânduri schimbate, 42 / 37 |
|---:|---:|---:|---:|---:|
|16|2|291 / 321|581,590 / 487,642|1.342 / 1.361|
|16|3|371 / 401|525,287 / 389,624|1.333 / 1.340|
|16|4|451 / 481|333,313 / 285,188|1.163 / 1.186|
|32|2|256 / 286|820,725 / 772,143|1.388 / 1.407|
|32|3|336 / 366|700,721 / 625,918|1.379 / 1.389|
|32|4|416 / 446|574,201 / 457,364|1.267 / 1.281|

Cele 24 de proiecții au ratat ambele teste de eroare. Bazele intacte au e₂ de 17,304 / 18,968 mHa. La B0 comprim direct cuvintele prin `out ^= B+r`. Cel mai mic e₂ la B0 a fost 1.679,609 mHa. La B14 fixez x=B13 și comprim suma `s=x+y`. Reflexia `z ↦ ~z+(B+1)+r = s−z` schimbă exact x și y. Toate operațiile sunt modulo 128. Pentru centrul c, folosesc `B=c−2^(b−1)` și `0≤r<2^b`.

Tranzițiile 63→64 și 127→0 costă câte o unitate modulară, verificate și în trei circuite sintetice. Problema rămasă este dispersia simultană pe cinci axe. Centrele minimizează costul ponderat pe cerc pentru partiția curentă. Folosesc șase evaluări și atribuiri ungare în fiecare ρ, separat și în primele 76 de rânduri. Permut W odată cu vectorii. Controlul permutat M16, b=4 a reprodus chimia inițială.

**Limită independentă de căutare.** Două sume sunt compatibile dacă distanța circulară pe fiecare axă este sub `2^b`. Rândurile exacte ale unei bănci formează o clică. Dacă `d_i` include rândul însuși și toți vecinii compatibili din grup, suma `Σ 1/d_i` peste acele rânduri este cel mult 1. Aleg întâi gradele mari și aplic limita cu aritmetică întreagă separat pe grupuri. Ultima coloană limitează modificările necesare cu sursa fixă. Nu este o limită asupra e₂ după reantrenare.

Fizic, ambele mărimi folosesc un decodor 5+6 cu 40+26 produse, 16 scrieri pe bit rezidual și 35 suplimentare pentru centre la M16. B0 folosește 5×6 CCX pentru transport, B14 folosește două asemenea adunări. B0 costă `66 + 80b + 35[M=16] + 30`. Reflexia adaugă 30. Acestea sunt costuri ale implementării. Pentru o schemă cu baze complete fără parități gratuite și coloane pereche fixe care trebuie să acopere întreg produsul, la M16 și b=2 limita este `85+11+ceil(15×10/2)=171` înainte de sumă. Nu se extinde la familii codificate.

### Bănci rare · VERIFIED pe B14

| Țintă | Bănci active n × M | CCX / Q | e₂ la ambele loturi zero, 42 / 37 copii (mHa) | e₂ la unghiuri speciale, 42 / 37 (mHa) |
|---:|---:|---:|---:|---:|
|30%|65 × 16|305 / 126|3.521 / 3.085|3.615 / 3.050|
|50%|46 × 16|283 / 104|3.657 / 4.549|3.815 / 4.567|
|70%|56 × 8|166 / 107|6.454 / 6.344|6.516 / 6.933|

În sufix am impus fie x=y=0, fie două liste fixe diferite din {0, ±16, ±32}. În ambele cazuri aplic masca XOR constantă prin X. Cu p=log₂M, formula exactă aici este `Σᵢ ceil(n/2^i) + M−1−p + 15(M−1)` pentru i=1…10−p. Termenii acoperă prefixele, baza joasă și scrierile împerecheate. Am rotunjit la bănci întregi. Dacă doar y devine zero, sursa trebuie ștearsă. Implementarea generală M32 costă 546 CCX, cu e₂ minim de 2.275,686 mHa. Toate cele 18 intervenții au ratat. Costurile sunt pentru B14. Modificarea lui x necesită și recompilarea B13.

### NEXT-COUNCIL · V8-OMEGA

Păstrați f06 și f08 ca martori pentru verificarea oficială ulterioară. Pentru antrenare, testați două tranziții consecutive cu dreptunghiul comun, păstrând libere toate cele trei capete. Comparați la același buget cu L6 și măsurați inclusiv intrarea în primul capăt schimbat. Nu extrapolați 149 CCX la un pas întreg.

### Reproducere și limite

În directorul pistei, cu variabilele din BRIEF, rulați `python -I -B ..\guard.py check.py`. Cele 82 de circuite simbolice includ trei probe sintetice. Bilanțul este 241.572 stări direcționate, 8.266 HMR, 24.351.636 coeficienți de fază nuli, 492/492 mutații respinse, Q maxim 128, Z_POW=0. Formele afine independente și ținta ortogonală se implementează prin schimbare de bază CNOT/X, un CCX și revenire. Fiecare rezultat HMR apare doar în faze. Am verificat selecția, datele și memoria auxiliară pentru ambele sensuri pe toate adresele legale.

Am folosit cache-ul consiliului și deplasările oficiale fixe. 11 comparații între calculul Gram compact și evaluatorul oficial nemodificat au diferit cu sub 6×10⁻¹⁶ Ha la erori. Am evaluat ambele variante de rang 7 direct cu evaluatorul oficial. Am reluat măsurători valide din execuțiile anterioare ale aceleiași piste, cu hashuri verificate. O nouă rulare pe rezultatul final recalculează totul. RSS maxim 790.007.808 octeți. Fără GPU, WSL, simulare nativă, KMB sau certificări noi.

