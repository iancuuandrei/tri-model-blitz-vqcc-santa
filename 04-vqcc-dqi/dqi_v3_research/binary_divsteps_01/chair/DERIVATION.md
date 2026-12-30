<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum am construit inversa

## Rezultat și convenții

**VERIFIED.** Lucrez în $\mathbb F_2[u]/(u^6+u+1)$, cu bitul de ordin zero la dreapta și $0^{-1}=0$. Număr porțile CCX și CCZ taxate de probă. Un AND logic are un produs de două parități. Un program cu AND-uri are nevoie separat de o alocare reversibilă a firelor și de corecții pentru fiecare măsurătoare HMR.

[leaf36.py](leaf36.py) este o implementare autonomă. Funcția inverse14 se poate verifica pe toate valorile, cu Python și biblioteca standard. Pentru varianta fizică cu intrare păstrată, [wide36.py](wide36.py) construiește matricele și porțile. Funcția inplace15 este o a doua soluție, destinată unui alt contract. Folosește șase fire de intrare și șase de lucru. La capăt are șase fire de rezultat și șapte biți de măsură care trebuie consumați când reapare cuvântul inițial. Cele două soluții folosesc programe diferite.

## De la o transformare de ordin trei la o căutare finită

Pun $\omega=u^{21}$ și $\rho f(x)=f(\omega x)$. Am verificat că $u$ generează grupul multiplicativ și că $\omega^2+\omega+1=0$. Reprezint fiecare funcție booleană ce se anulează în zero printr-un vector cu 63 de coordonate, evaluate pe puterile lui $u$. Cele șase coordonate de intrare generează $X$, iar coordonatele inversei generează $Y$.

O înmulțire $a b$ generează cel mult trei funcții sub acțiunea lui $\rho$. Proiecția pe componenta invariantă este $1+\rho+\rho^2$. Restul unui triplet are dimensiune cel mult doi și este detectat de $1+\rho$. Spațiile $X$ și $Y$ nu au componentă invariantă. Fiecare componentă nenulă din $Y$ are grad boolean cinci. După primele două triplete, gradul este cel mult patru. În familia cu cinci triplete, ultimele trei trebuie deci să furnizeze fiecare exact două direcții noi din $Y$, la fiecare pas modulo spațiul $W$ deja cunoscut. Pentru un $a$ fix impun

$$ (1+\rho)(ab)\bmod (W+Y)=0,\qquad (1+\rho)(ab)\bmod W\ne0. $$

Prima relație este liniară în $b$. [cascade36.cpp](cascade36.cpp) parcurge nucleul ei și filtrează a doua relație. Permutările prin rotație și schimbările bazei unui plan de operanzi sunt tratate împreună când produc același spațiu. Familiile în care primele două triplete cresc fiecare rangul cu trei sunt singurele explorate aici.

**VERIFIED.** Normalizarea primului plan de urme dă reprezentanții 2, 6, 14, cu orbite de 36, 18, 6 rapoarte. Pentru fiecare, am examinat 43.435 de plane pentru al doilea triplet. Au rămas 75 de prefixe utile. Extinderea dă 109, 95, apoi 3.242 de spații distincte. Verificarea Python a primilor 2.048 de martori a refăcut toate cele 64 de valori. Martorii 39 și 304 au rang total 20, inclusiv cele șase intrări. Ultimul produs dependent dispare după exprimarea tuturor rezultatelor în acea bază. [shortened.json](../receipts/shortened.json) conține cele două liste de 14 porți. Nu am stabilit un minim global.

## Lățime și ștergere

**VERIFIED.** Pentru o expresie fixă, la fiecare tăietură proiectez rezultatele și controalele folosite ulterior pe variabilele produse până atunci. Aceste proiecții generează spațiul necesar. O înmulțire poate suprascrie un fir dacă proiecția pe coordonatele anterioare rămâne inversabilă și cele două controale sunt păstrate. Testul de rang din [live36.py](live36.py) acoperă toate ordinele topologice ale expresiei alese. Lățimea la acest nivel este o condiție necesară pentru strategia testată.

Un fir care poartă $h$ este măsurat cu rezultatul clasic $m$. Pentru a corecta $(-1)^{mh}$ este suficient ca $h$ să aparțină spațiului generat de firele rămase și produsele lor luate câte două. Plata folosește porți Z și CZ controlate clasic. Construiesc lanțul de ștergeri în sens invers. Când mai multe forme se pot șterge, aleg combinațiile lor liniare prin eliminare gaussiană.

**VERIFIED.** Cu acest procedeu, primul martor de 14 porți păstrează intrarea la un vârf de 16 fire. Integrat între normă și înmulțirea comună, obțin $15+14+25=54$ T pentru o inversă pe 12 biți cu intrare păstrată. Vârful este 33 de fire în total, dintre care 21 suplimentare. Versiunile care trebuie să rețină și norma pe trei biți au alt contract.

## De ce putem ajunge la 12 fire

**VERIFIED.** Am păstrat și muchiile care ajung la același spațiu intermediar. Din 12.228 de alegeri terminale, 129 au adăugat doar două dimensiuni. Prin recompunere la spații egale și eliminarea duplicatelor selectate, [join36.py](join36.py) testează 4.911 expresii. Trei au vârf 12 pentru valoare. În cele 3.456 de finaluri cu suprascriere testate de [tail36.py](tail36.py), ștergerea locală blocată la cele șase ieșiri nu acceptă un prim fir nou. [anchor36.py](anchor36.py) testează și o familie restrânsă de porți suplimentare. Nu exclud alte programări.

Ideea care rezolvă cazul de interes este că un apel ulterior reconstruiește chiar intrarea $C$ sau inversează din nou $C^{-1}$. Pentru o măsurătoare pot alege

$$ h=Q_{\rm acum}(w)+Q_{\rm mai\ târziu}(C) $$

unde ambele polinoame au grad cel mult doi și $w$ sunt firele încă prezente. Prima parte se plătește imediat. Pentru a doua parte păstrez doar bitul clasic deja măsurat. Înlocuirea lui $C$ cu valoarea sa exactă la următoarea apariție produce același semn pentru fiecare intrare și pentru orice mulțime a rezultatelor HMR. Este obligatoriu ca plata să fie executată și când masca altui apel este nulă. Aici folosesc proprietatea normei $N(v^{-1})=N(v)^{-1}$, valabilă și pentru inversa extinsă în zero.

**VERIFIED.** Dintre cele 108 ordini finale testate, 72 funcționează cu această regulă. Proiecția părții pătratice amânate are dimensiune patru. Implementarea păstrează direct șapte măsurători, fără să presupună compresia lor. [narrow36.py](narrow36.py) execută calculul normei, inversa, înmulțirile celor patru sferturi, măsurarea inversei, reconstrucția normei și plata fazelor. Toate cele 64 de măști de ieșire sunt verificate inclusiv masca nulă. Costul este raportat pe o singură ramură nenulă. Controalele negative omit efectiv un termen de fază.

**VERIFIED.** După a zecea poartă, cele 12 fire și cele 66 de produse între perechi au rang 63 pe cele 63 de intrări nenule. Prin urmare orice fază booleană pe aceste intrări se poate corecta cu Z și CZ controlate de un bit clasic deja disponibil. Un semn constant acoperă zeroul. [chain36.py](chain36.py) verifică întreaga bază, faza testului de zero și trei inversări succesive cu plăți în ambele orientări. Aceasta permite un test de zero local, fără să dovedească eliminarea gardienilor de fază exteriori.

## Limita ipotezelor

Eșantionul local este fix. Închiderea porților pe acesta și testarea exhaustivă a cuvintelor mici nu implică o rată universală de eroare zero. [synth36.py](synth36.py) păstrează încercarea abandonată de folosire a valorilor de pe sensul înainte. La un rest zero, coeficientul restituit local poate fi zero până la refacerea ulterioară a capetelor. În [reverse36.py](reverse36.py) pornesc din starea de ieșire, calculez rapoartele în ordinea de retur și verific restul înaintea fiecărei împărțiri. Doar această a doua serie este folosită pentru pozițiile S2. Datele interfețelor S1 și S3 rămân teste separate la nivel de cuvânt și porți.
