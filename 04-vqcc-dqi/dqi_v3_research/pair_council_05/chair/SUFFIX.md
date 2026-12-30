<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două ferestre distincte pentru ultimele poziții

**VERIFIED, condiționat de prefixe.** Am combinat [translația Artin–Schreier a lui Gemini](../gemini_geometry/REPORT.md) cu [circuitul de transport al lui Astra](../astra_selector/REPORT.md). [Codul](suffix.py) testează bit cu bit ambele sensuri pentru fiecare grad r=35,33,…,9. La intrare avem D intact și două registre de 12 biți. În cei nouă biți mari ai fiecărui registru presupunem scris prefixul corespunzător lui a, respectiv b. Cei trei biți mici pot fi arbitrari. Transformarea le adaugă prin XOR sufixele corecte, fără să modifice prefixele. Pentru apelul complet mai trebuie obținute sau șterse ambele prefixe.

## De ce nu este necesar un prefix comun

Fie u,v valorile numerice ale prefixelor cu sufixul de m biți pus la zero. Etichetele dintr-o fereastră au forma u+t cu t între 0 și 2^m−1, suma fiind cea din corp. Ordinea după t este ordinea numerică originală în acea fereastră.

1. Deplasez D cu u. Selectez prima rădăcină din fereastra care începe la 0, cu multiplicitatea lui 0 limitată la unu. Acesta este sufixul lui a.
2. Deplasez cu u+v, folosind temporar XOR-ul prefixelor deja stocate. Acum am D(X+v). Dacă u=v caut a doua rădăcină din fereastră. Dacă u≠v caut prima. Număr a doua apariție a lui zero exact când primii doi coeficienți ai polinomului translatat sunt nuli. Repetiția este posibilă doar pentru poziția de umplere. O poziție reală cu sufix zero este o rădăcină simplă.
3. Deplasez cu v și recuperez D. Se aplică aceeași transformare pe drumul invers. Prefixele rămân intacte și cele două ținte mici se curăță.

Pentru r impar, fiecare bit al unei translații controlate cere 6(r−1) CCX. În coordonatele Y=X/δ și Z=Y²+Y, schimbarea Y←Y+1 lasă Z invariant și adaugă coeficientul lui YZʲ peste cel al lui Zʲ. Termenul monic produce o modificare afină. Cele trei translații folosesc 3(12−m) asemenea operații, fără alte fire. La r=35 și m=3 sunt 5.508 T din cele 6.116 T pe sens.

## Contorul

Contorul are m biți. Pentru prima fereastră îl inițializez la −1+[D(0)=0] modulo 2^m, unde D este polinomul translatat în acel moment. În a doua inițializez

    −1 − [u=v] + [D₀=0] + [D₀=D₁=0]  modulo 2^m.

Ultima condiție se calculează folosind primul bit al contorului înainte de adăugarea deplasamentului. Pentru t=1…2^m−1 incrementez la o rădăcină. Transportul în afara contorului comandă direct XOR-ul lui t pe țintă. Sunt cel mult 2^m−1 etichete de parcurs, deci nu există un al doilea transport. Dacă rezultatul căutat este zero, inițializarea sare deja peste transport și ținta rămâne corectă. Folosesc conjugarea prin complement pentru a implementa decrementele parcurgerii inverse. Apoi anulez inițializarea.

Pentru evaluare formez 1+D(t) pe fiecare bit de ieșire în registrul lui D₀ prin X și CX. În timpul numărării aplic planul de produse și măsurători al lui Astra, cu transportul superior redirecționat prin CX și un CCX către biții sufixului. Refac evaluarea și verific toate plățile HMR. Un fir suplimentar pentru prefix nu este necesar.

## Rezultat și limită

[Înregistrarea completă](../receipts/suffix.json) cuprinde 102.400 de probe din wₖ² și 154 dirijate la fiecare dintre cele 14 grade. La r=35, în 11.617 din cele 102.554 de cazuri prefixele diferă. Zero nepotriviri. Costul este de 109.696 T pentru toate apelurile și inversele lor, cu vârf local 876 și 1.386.905.600 de coeficienți HMR verificați pe lotul ponderat.

Aplic [martorii pentru emisie directă](OBSTRUCTIONS.md) informației din cele nouă poziții mari. Dacă fiecare prefix public nenul actualizează separat și definitiv registrul său, pe cele două familii de teste apar respectiv ⌊(4096−r)/8⌋ și ⌊(4097−r)/8⌋ prefixe nenule. Fiecare contribuie cel puțin o direcție pe un suport disjunct. Scăderea celor 26 de dimensiuni afine pe apel dă cel puțin 27.768 T pe cele 28 de apeluri. Testul presupune calcul de prefix din (N,D) fără altă stare neliniară. La întoarcere sufixele se curăță înaintea prefixelor.

**PROJECTED.** Pentru AB cu F₅ Neon fixat, 186.410+109.696+27.768=323.874 T, cu 6.637,568 T peste plafonul la Q=876 chiar înainte de H și F₇. Această excludere privește exact circuitul de sufix implementat și metoda precizată de emisie pe prefix. Prefixe comune mai multor niveluri, un transfer care suprascrie D sau o altă ordonare nu intră în demonstrație.
