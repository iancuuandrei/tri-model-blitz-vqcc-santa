# InvSqrt · Costul celor zece perechi pe circuite reversibile

**Metoda este corectă și depășește mult pragul de 58.000 în toate implementările testate.** Cel mai ieftin circuit complet din experiment are scorul așteptat **1.344.432,87**. Controlul anterior rămâne la 59.791,84. Păstrăm controlul ca variantă de lucru.

## Ce am măsurat

Prețul este \(Q(A+C_{\text{fază}})\). A include numărul mediu de CCX, CCZ și CSWAP pe ramurile executate, inclusiv curățare și retur. Am numărat condițiile din instrucțiunile coborâte în Kickmix, cu probabilități raționale. Toate variantele folosesc 33 de rotații fine și o poartă T directă, cu o marjă minimă de 259.568.636 unități de 2⁻⁶⁴ rotații. Rezultă 226,19407008 echivalente pentru fază. Măsurătorile finite variază ușor față de această medie.

| Implementare completă | Q | Cele zece perechi dus și întors | Total aritmetic | Scor așteptat |
|---|---:|---:|---:|---:|
| [Tabele, prima versiune](out/cost.json) | 35 | 37.358.624 | 37.375.499,125 | 1.308.150.386,17 |
| [Tabele, partea finală optimizată](fast/cost.json) | 35 | 37.358.624 | 37.359.666 | 1.307.596.226,79 |
| [Aritmetică, registre complete](arithmetic/cost.json) | 263 | 6.340 | 9.269,75 | 2.497.433,29 |
| [Aritmetică, registre scurtate](compact/cost.json) | 216 | 5.250 | 8.123,75 | 1.803.587,92 |
| [Aritmetică, registre scurtate și reutilizare](rolling/cost.json) | 216 | 4.564 | 7.437,75 | 1.655.411,92 |
| [Aritmetică, actualizare directă pe pereche](fused/cost.json) | 199 | 5.250 | 7.215,75 | 1.480.946,87 |
| [Aritmetică, reutilizarea rezultatului intermediar](reuse/cost.json) | 199 | 4.564 | 6.529,75 | 1.344.432,87 |

În coloana perechilor este numai calculul de la starea inițializată până la cifrele lui D și invers. La 199 de qubiți, pregătirea registrelor aritmetice, ROOT și operațiile lor inverse mai însumează 1.248 de produse. Diferența rămasă de 717,75 acoperă normalizarea, codul scalei, împărțirile următoare și rutarea. [Rezultatele și hashurile](results.json) sunt recalculate de [receipts.py](receipts.py).

## De ce nu ajungem la 58.000

În varianta optimizată pe 35 de qubiți am măsurat **1.042 de produse** în afara primei recurențe, față de 826 presupuse în bugetul inițial. Astfel, recurenței îi rămân

\[
58.000/35-1.042-226,19407008=388,94878706.
\]

Așadar chiar dacă am atinge limita inferioară anterioară de 349 cu aceleași interfețe, am avea mai puțin de 40 de produse pentru orice cost peste acea limită. Scorul la 349 este doar o ipoteză. Anterior, 605 era o alocație calculată cu estimări pentru blocurile rămase. Am înlocuit acele estimări cu măsurători.

În varianta cu tabele, ultimele două perechi absorb **72,79%** din costul primei recurențe. La 199 de qubiți, chiar și scenariul ipotetic în care am transporta gratuit pe 35 de fire cele 4.564 de produse măsurate la reutilizare ar depăși bugetul rămas de 11,73 ori, fără a mai socoti pregătirea registrelor. Costul este specific acestor construcții. Nu avem o demonstrație că orice metodă de calcul a aceleiași funcții trebuie să coste atât.

## 1. Implementarea pe 35 de qubiți

[pairs.cpp](pairs.cpp) generează operații X, CX și CCX. La fiecare pereche folosește doar informațiile deja disponibile pe fire. Cu \(s\) semnul, \(h\) pasul, \(R=N-B_c(a)\) și \(T=s[B_c(a+sh)-B_c(a)]\), comparatorul alege între un pas de \(h/2\) și unul de \(3h/2\). Magnitudinea pentru semnul negativ se codifică prin \(-R-1\), astfel încât egalitatea are sensul corect. Primii opt pași folosesc comparație cu transporturi și o translație condiționată. Ultimii doi folosesc extensii ale mapării reversibile pe prefixele accesibile. Toate citirile tabelelor sunt convertite în porți și incluse în numărătoare.

Generatorul comprimă semnalele pe grupuri de până la trei biți, folosind forme polinomiale peste GF(2) și combinațiile care nu apar drept grade de libertate. Biții de adresă folosiți temporar sunt restaurați la terminarea selecției. Returul primei etape parcurge invers fiecare instrucțiune emisă. Ordinea fizică a celor 21 de biți din D este consemnată în [harta instrucțiunilor](out/pair.map).

| Pereche, index de la zero | CCX înainte | CCX dus și întors |
|---|---:|---:|
| 0 | 3.660 | 7.320 |
| 1 | 18.446 | 36.892 |
| 2 | 75.141 | 150.282 |
| 3 | 126.144 | 252.288 |
| 4 | 226.622 | 453.244 |
| 5 | 483.031 | 966.062 |
| 6 | 1.438.147 | 2.876.294 |
| 7 | 2.711.384 | 5.422.768 |
| 8 | 8.774.035 | 17.548.070 |
| 9 | 4.822.702 | 9.645.404 |
| **Total** | **18.679.312** | **37.358.624** |

În [head5.py](head5.py), pentru împărțirea finală, am înlocuit generarea unui octet prin tabel cu patru adunări în registre de 24 de biți. Trei parități ale divizorului sunt transformate pe loc în trei parități ale cifrelor superioare din Y. Cele două recodificări și împărțirea finală costă acum 561,75 produse împreună. [wings.py](wings.py) leagă etapele. [assemble.py](assemble.py) construiește binarul complet și verifică prin recitire toate fluxurile de operanzi. Cele două fișiere KMB mari se pot regenera separat.

## 2. Implementarea aritmetică fără tabele de praguri

[exact.py](exact.py) înlocuiește comparația cu pragul întreg prin semnul unui polinom. Fie \(d=2q+1\), \(c=16d\), \(K=2^{19}d-a\). Păstrăm pe fire

\[
H=NK^2-2^{46}d^4,\qquad G=2NK.
\]

Pentru K pozitiv, \(H\ge0\) este exact condiția \(N\ge B_c(a)\), inclusiv la egalitate. Pentru o deplasare semnată W avem identitățile exacte

\[
G_m=G-NW,\qquad H'=H-WG_m,\qquad G'=G_m-NW.
\]

În `fused`, prima direcție s este dată de semnul lui H, iar a doua direcție t de transportul către bitul de semn al lui \(H-sh(G-shN)\). La a doua decizie nu păstrăm un rest intermediar. Apoi aplicăm actualizarea comună cu \(W=sh+th/2\). În `reuse` păstrăm rezultatul polinomial al primului subpas și îl folosim la al doilea. Astfel se elimină o parte din calculul transporturilor. Cele două implementări emit aceleași cifre.

În variantele scurtate, biții superiori care nu mai sunt necesari pentru H devin chiar biții de rezultat. Cele 38 de zerouri din partea inferioară a valorii inițiale sunt luate în lucru treptat. Constanta dinamică d se multiplică prin adunări cu semn folosind \(d=96+\sum_{i=0}^4(2v_i-1)2^i\), cu v biții variabili ai lui q. Am restaurat registrul N înainte de calculul lui G pentru a evita a doua copie permanentă. Aceste schimbări coboară vârful de la 263 la 199 de qubiți.

## Ce anume a trecut

- [Simularea porților din cele zece perechi](out/complete.log) a verificat fiecare frontieră pentru 3.133.452 de intrări și a refăcut toate cele 35 de fire la retur. Simularea folosește operațiile efective din fluxul compilat.
- [vqk pe primul KMB de 35 de qubiți](out/vqk_full.json) a trecut toate cele 3.133.452 de intrări. Pentru [versiunea optimizată](fast/bcheck.json), simulatorul local [bcheck.cpp](bcheck.cpp) citește direct fiecare flux KMB, verifică perechile inverse și rulează toate instrucțiunile pentru fiecare intrare, cu măsurători eșantionate. Separat, [vqk](fast/vqk_sample.json) a rulat pe primele 16.384 de intrări ale acestei versiuni.
- Cele cinci circuite aritmetice au trecut vqk pe tot domeniul. Am verificat și toate stările H și G relevante pe un eșantion de 2.048 de intrări per circuit.
- Verificatorul Google local nemodificat a dat PASS pe întregul domeniu pentru [actualizarea directă](fused/google1.json) și [varianta cu reutilizare](reuse/google1.json). Scorurile eșantionate au fost 1.480.946,77 și 1.344.432,66.
- Pentru aceste rulări am folosit **o măsurătoare per intrare**, în locul celor 64 implicite. Nu am rulat toate istoriile de măsurare și nu am înscris nimic în competiție. Diferențele de cost sunt mult mai mari decât fluctuațiile observate la măsurare.

## Recomandare

Aș păstra implementarea de control și aș opri optimizarea incrementală a acestei recurențe. Lecția utilă este că identificarea perechilor și reversibilitatea lor matematică nu rezolvă generarea ieftină a pragurilor. Pentru următoarea arhitectură, aș cere o implementare reversibilă a comparației și a actualizării pe firele disponibile înainte de a investi în calibrarea unghiurilor pe întregul domeniu.

