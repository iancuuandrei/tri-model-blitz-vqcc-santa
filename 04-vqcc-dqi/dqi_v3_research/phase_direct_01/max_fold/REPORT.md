<!-- SPDX-License-Identifier: Apache-2.0 -->
# Intercalarea ferestrelor Frobenius

**PROJECTED.** Pentru masca comună, intercalarea care restaurează N după fiecare interval cere cel puțin **131.276 T** la 889 Q. Limita întregului circuit este **304,710461 B** în această familie. Rămâne deschisă trecerea directă între proiecții, fără restaurarea lui N la fiecare pas.

**VERIFIED.** La \(h=128\), o fereastră de 35 de cuvinte din mijlocul produsului inferior, citită împreună cu cele 32 de cuvinte ale reciprocei, cere **cel puțin 960 Q**. La 889 Q sunt posibile cel mult **29** de cuvinte inferioare independente din acea bandă dacă păstrăm cele 32 superioare. Dacă păstrăm toate cele 37 de cuvinte ale etapei normalizate din `middle35.py`, limita devine **24** în fiecare fereastră centrală testată. Limita acordă cele 13 fire externe și HMR gratuit.

**CERTIFIED.** Numai #76, cu 306,231705418 B, 325.266,923695 T/shot și 889 Q. **PROJECTED.** Restul circuitului păstrează 192.375,119544 T și factorul de scor #76. La 960 Q bugetul întregii înlocuiri este de aproximativ **80.882,361** T pentru 300 B și **71.773,778** T pentru 290 B. Nu propun un build.

## VERIFIED · Programul analizat

După deschiderea liniară pe 70 de momente folosesc \(L=nd^{h-1}\), \(V_s=([z^s]1/d)^h\). Împart indicii inferiori și superiori în ferestre de maximum 35. Pe dreptunghiul \(I\times J\) faza ar necesita numai CZ pe forme binare, cu exponentul

\[
 \operatorname{Tr}\sum_{i\in I,s\in J} L_i R_{i+hs} V_s .
\]

Pot muta ferestrele în orice ordine fără a forma \(Z\). Testul algebric primește operanzii separați. Limita taxează numai lățimea la citirea simultană.

| \(h\) | Q minim la citire integrală¹ | Perechi în dreptunghiuri excluse la 889 Q / total² | Perechi excluse și după compresie formală |
|---:|---:|---:|---:|
| 8 | 912 | 67.988 / 136.183 | 66.098 |
| 16 | 996 | 32.857 / 131.423 | 29.400 |
| 32 | 996 | 36.558 / 121.903 | 34.300 |
| 64 | 996 | 33.990 / 102.863 | 29.400 |
| 128 | 960 | 26.315 / 65.374 | 0 |

¹ Limită inferioară peste toate cele 35 de decalaje ale grilei inferioare, cu prima fereastră superioară la zero.  
² Pentru grila pornită la zero, număr perechile cu \(2\le i+hs\le4026\), inclusiv indicii repetați și coeficienții accidental nuli. Fiecare tăietură are 116 dreptunghiuri active. La \(h=128\), 52 dintre ele sunt excluse în forma brută. Numărătoarea reprezintă termeni ai formulei, fără a-i echivala cu porți T.

## VERIFIED · De ce dispare informația

Pe o ramură HMR corectă, stările vii disting intrările. Dacă se pot citi simultan \(u\) forme afine independente, iar pe \(M\) intrări ele iau împreună cel mult \(2^v\) valori, atunci
\[
 Q\ \ge\ \lceil\log_2 M\rceil+u-v.
\]
Într-adevăr, fiecare valoare lasă cel mult \(2^{Q-u}\) stări.

Fixez 35 de poli nenuli distincți. Scriu \(d=d_0ab\), \(n=d_0(bn_A+an_B)\) prin fracții simple. Atunci
\[
 L/d_0^h=b^h a^{h-1}n_A + a^h b^{h-1}n_B.
\]
Primul termen are goluri determinate de \(b^h\), întrucât \(\deg(a^{h-1}n_A)<h\deg a\).

* Pentru \(b=1+z^{21}\) rămân 14 poli în A. Pe \([14h,21h)\), întregul \(L\) depinde numai de cele 21 de amplitudini B și de scară. Reciproca depinde doar de scară. Deci \(v\le264\).
* Pentru două clase multiplicative distincte de ordin 13, \(b=1+c z^{13}+e z^{26}\). Rămân nouă poli în A. Pe \([9h,13h)\) și \([22h,26h)\) rezultă \(v\le324\).

Acord câte 12 biți suplimentari pentru fiecare poziție inferioară din afara benzii. Pe domeniul general #76, eliminarea binară pe intrările ponderate confirmă rangul afin integral al fiecărei benzi extinse împreună cu **toată** reciproca necesară. La \(h=128\), banda centrală cu șapte vecini de fiecare parte dă 11.304 / 11.304 biți pe 11.369 intrări. Pentru prima familie, \(Q\ge420+12(35+32)-264=960\). Orice 734 de combinații binare independente din bandă și reciprocă depășesc 889 Q.

Imediat înainte de faza normalizată, cele 37 de cuvinte superioare sunt \(d_0,d_0H_{1..31},d_{32..35},1/d_0\), cu \(H=1/d\). Pe suportul fix depind tot de o singură scară. Pentru fiecare fereastră completă de 35 din banda centrală, pe grila de la zero, rangul binar comun cu această stare este 864 pe 1.024 intrări. Rezultă \(Q\ge420+864-264=1.020\). Cei 18.860 T verificați anterior presupun proiecțiile \(Z\) deja furnizate.

Pentru compresia formală permit combinații afine arbitrare ale ambelor laturi. O matrice de rang \(r\) peste corp produce prin urmă o formă polară binară de rang \(24r\), prin nedegenerarea urmei. Orice citire afină simultană prin care se factorizează faza pe operanzi formali trebuie să aibă cel puțin acest rang. Pentru masca comună și \(h\le64\), primul dreptunghi superior împreună cu fereastra centrală aleasă la fiecare decalaj are rang 35. La \(h=128\) trunchierea reduce rangul, deci această extensie nu exclude compresia locală.

**Reciproca mobilă singură.** Pentru orice 35 de poli dintr-o clasă de ordin \(t\mid4095\), \(d/d_0\) divide \(1+c z^t\). Rezultă \(H_s=0\) dacă \(s\bmod t>t-35\). Sunt \((4095/t)\binom t{35}\) suporturi distincte. La \(t=105\), expunerea celor 34 de zerouri de la 71 la 104 cere **926 Q**. La \(t=455\), indicii 421…454 cer **1.006 Q**. Pentru ferestre de 35 din \(H_{1..b-1}\) cu capete scurtate, toate decalajele eșuează la \(h=8,16\), cu limite minime 913 și 890 Q. La \(h=32\) sunt excluse 26 din 35 de decalaje.

## PROJECTED · Proiecții locale cu revenire la N

La \(h=128\), împart 0…4.026 în intervale consecutive I de 1…35 coeficienți. Păstrez cele 37 de cuvinte normalizate și pornesc fiecare interval cu N restaurat. Pregătesc \(Z_s(I)=\sum_{i\in I}L_i R_{i+128s}\), execut exact operația de fază din `series35.contract` pe prefixul activ, apoi refac N. Această variantă acoperă întreaga fază și nu cere simultan toate proiecțiile.

Pentru \(a=\min I\), \(b_a=1+\lfloor(4026-a)/128\rfloor\) și \(r_I=\mathrm{rang}(R_{i+128s})_{i\in I,s<b_a}\), modelul cere
\[
 T\ \ge\ 17558+\sum_I\left(42(b_a-1)+2\max(0,12r_I+864-Q)\right).
\]
Cei 17.558 T sunt drumul dus–întors din `middle35.py` fără faza finală. Fiecare citire folosește un acumulator de 12 biți, \(b_a-1\) produse, CZ cu \(1/d_0\) și corecții HMR pe operanzi încă vii. Pe 1.792 de intrări am verificat că fiecare I are toți biții \(L_I\) independenți modulo cele 864 de fire ale perechii formate din starea superioară și N. Ferestre suprapuse de maximum 70 acoperă toate I. Așadar \(Z(I)\) cere \(12r_I\) direcții noi. Reuniunea generatoarelor de la început și de la citire are rang cel puțin \(864+12r_I\), ignorând constanta. Orice stare conține cel mult Q direcții. Fiecare poartă taxată poate adăuga cel mult una, inclusiv la CSWAP. Același argument se aplică la revenire deoarece citirea restaurează operanzii.

Cu intervale de 35, numai drumul normalizat și citirile costă 91.772 T. Cu intervale de 24 costă 125.624 T. Am minimizat pe toate partițiile prin programare dinamică pe sufixe, la fiecare Q între 889 și 1.164. La 889 Q minimul limitei se descompune în **91.772 T** pentru fază și **39.504 T** pentru pregătiri și reveniri. De la 1.164 Q, restul circuitului depășește singur 310 B. Aceste limite privesc masca fixată și citirile dense fără comasare. Media pe măști rămâne necunoscută.

## VERIFIED · Câte intrări trec prin #76

Pentru fiecare suport fix există cel puțin \(M=4095^{34}(4095-561)\) alegeri acceptate, deci \(\lceil\log_2 M\rceil=420\). Justificarea folosește doar cazul de greutate 35. În orientarea originală pornesc cu \(D=\prod(X+x)\) monic și \(N/D=\sum w_x/(X+x)\), \(w_x=xU(x)e_x\). Fie \(M_j\) produsul primelor \(j\) module pătratice #76, cu repetiții. Determinantul aplicației
\[
 (A,B)\mapsto AD+BN\bmod M_j,\qquad \deg A,\deg B<j
\]
are grad cel mult \(j\) în reziduuri. Nu e identic nul. Activând exact \(j\) reziduuri, înmulțirea lui \(A+BN/D\) cu numitorul redus dă grad \(<2j\). Divizibilitatea cu \(M_j\) impune anularea, iar cei \(j\) poli impun \(B=A=0\). Limita reuniunii pe grila nenulă pierde cel mult \(\sum_{j=1}^{33}j/4095=561/4095\).

La reducere, \(p=D_i/N_i\bmod m_i\), \(D_{i+1}=N_i,\ N_{i+1}=(D_i+pN_i)/m_i\). Prin inducție \(M_i N_i=AD+BN\), cu grade cel mult \(i-1,i\). Perechea \((A,B)\) e nenulă, căci matricea fiecărui pas după eliminarea numitorului are determinant \(m_i\ne0\). Un pivot nul ar anula determinantul următor. Pentru modulele duble, derivarea lui \(N_{i+1}D_{i+1}/P_{i+1}=(D_iN_i+pN_i^2)/P_i\), unde \(P_i\) este produsul rămas până la nod, dă actualizarea auxiliară a lui #76. La rădăcina modulului repetat \(m'_i=1\) dă \(N_{i+1}D_{i+1}=(D_iN_i)'+p'N_i^2\). Pentru \(S=\sum_x xe_x/(X+x)\), relația \(US=\lfloor US\rfloor+N/D\) justifică datele inițiale la nodurile lui U, la zero și la infinit. Perechea rămâne coprimă inclusiv la infinit prin recurența inversă. Pentru gradele terminale \(2,1\), alegerea capătului unde \(N_{33}\ne0\) lasă după anularea celor doi coeficienți un rest nenul la capătul opus. Un rest nul ar da \(D_{33}=pN_{33}\), incompatibil cu coprimalitatea omogenă. Sinteza reface perechea până la o scară nenulă.

## VERIFIED · Control și reproducere

Orientarea originală a admis 102.400 / 102.400 ponderate, 14 / 14 istorice și 590 / 664 dirijate. Toate perechile admise au gradul D 35 și fracția corectă, inclusiv 51.635 ponderate cu \(D(0)=0\) și 24 cu gradul N 33. Cele 74 respinse la S1 includ 72 de fracții greșite și două intrări nule. Pe 749 de intrări, inclusiv toate probele istorice și dirijate admise, fiecare dintre cele cinci tăieturi a reprodus toți cei 4.027 de coeficienți și cele trei măști, fără erori. Omiterea benzii centrale la \(h=128\) a schimbat bitul fazei în 360 de cazuri. Reducerea polinomială independentă a reprodus și scara #76 pe 1.408 intrări structurate.

Excluderea privește citirea simultană exactă pe domeniul admis. Ferestre mai înguste, citiri succesive, coordonate neliniare și identități care folosesc numitorul comun rămân deschise. Nu am testat un circuit fizic și nu estimez frecvența acestor suporturi în scor.

Rulare în acest director cu prefixul CPU comun și `python -I -B ..\guard.py check.py`. Surse Apache-2.0 pentru #76 de Syed Asad Ali și colaboratorii din `source76/NOTICE`, portul `free_width_arch_30/neon_bridge`, aritmetica din `s3_scalar_01/chair/front.py`, deschiderea și martorii `phase_direct_01/chair`, contracția și oracolul de referință `max_cartier`. Identificatorii și certificatele numerice se află în `receipt.json`.
