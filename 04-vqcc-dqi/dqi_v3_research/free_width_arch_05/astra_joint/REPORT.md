<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_joint · Interpolarea rândului și actualizarea reziduului

**Verdict.** Pentru recurența pe două reziduuri, cu separarea rezultatelor la fiecare rând, interpolarea deja plătită nu poate absorbi niciunul dintre produsele benzii noi. Rangul biliniar comun este exact **m+r+2**, suma rangurilor celor două aplicații. Singurul produs recuperabil în varianta cu un coeficient păstrat provine din repetarea evaluării la zero în rândul vechi.

La legătura **18→25→27** rămân **44 M** suplimentare la dus. Chiar dacă punem gratuit la dispoziție evaluarea la zero la fiecare pas, rămân **38 M**, adică **1.596 T PROJECTED**. Sunt cu 325 T peste cei 1.271 T disponibili, înaintea accesului la operanzi. Pentru toate cele opt legături, varianta la fel de favorabilă cere cel puțin **17.724 T PROJECTED** pe cele două sensuri împreună în modelul de mai jos. Am lăsat complet netaxat suplimentul la întoarcere al primului rând analizat. Pragul pentru 290 B este strict sub 12.726,459 T.

Rezultatul este o imposibilitate restrânsă, la nivel de cuvinte. Nu propun build și nu atribui o economie netă ori un scor nou. Referința certificată rămâne #76 la 306,231705418 B.

## 1. Care produse se întâlnesc efectiv

Folosesc corpul cu 4.096 de elemente. În formule, M din perechea (L,M) este un coeficient. În tabele, M după o valoare numerică înseamnă o înmulțire între două elemente variabile din corp. Indicii pornesc de la zero și limitele din dreapta sunt exclusive.

În pasul j≥2 pun m=17+j, d=A_{j−1}, q=A_{j−2}, e=E_{j−1}, v=E_{j−2}, a=A_j și f=L+Mz. Relația pentru E_j și aceea pentru e dau

    z² d E_j = a e + 1 = f d e + z² q e + 1 = d (f e + v).
    z² E_j = f e + v.

Pentru o bandă E_j[s:s+r] sunt suficiente x=e[s+1:s+r+2] și g=v[s+2:s+r+2]. Cu w=d[1:m+1], cele două transformări sunt

    P = (L+Mz) w                                  lungime m+1
    H_i = M x_i + L x_{i+1},  0 ≤ i < r           lungime r
    a[2:] = q + P[1:]                            E_j[s:s+r] = g + H.

În funcția high din implementarea fizică folosită de compact, u=1/d₀ pe ramura activă. După schimbul pivotului, L=u a₀. Se adună L d₁ în a₁, rezultă b=M d₀ și apoi M=u b. Registrul lui a₀ este refolosit pentru M. Valorile în punctele 1,…,m actualizează q. La final, valoarea în zero P₀=L d₁ reface a₁ din b și contribuie la interpolarea în q. Astfel, baza conține **m+1** produse ale interpolării, inclusiv punctul zero. Produsul L d₁ anterior formării lui M este separat în bază. Nu l-am scăzut de două ori.

Exemplul natural de împachetare este w+z^m x. În produsul cu f, pozițiile m+1,…,m+r dau exact H. La poziția m apare însă M d_m + L x₀, iar la extremitatea de sus rămâne M x_r. Pentru a recupera rândul trebuie separată suma de la poziția m. Argumentul următor acoperă orice amestec liniar fix, inclusiv alte suprapuneri sau transformări ciclice.

## 2. Rangul comun exact

**Clasa studiată.** În timpul vieții lui f se admite un strat de coloane de forma

    (α L + β M) · (λ w + μ x + ν S),

cu forme liniare peste corp și constante fixe. S conține celelalte semnale de la pasul respectiv, precizate în secțiunea 3. O coloană folosită la mai multe ieșiri se numără o singură dată. Permitem adunări afine binare arbitrare la ieșire, inclusiv pătrate și schimbări de bază. Cele două rezultate trebuie să poată fi citite astfel înainte de următorul pas. Se admit stocarea lor într-un cod liniar inversabil și adunarea directă în ținte ocupate. Modelul nu transportă un produs neliniar suplimentar între pași.

**Limita inferioară.** După eliminarea semnalelor auxiliare, justificată pe date mai jos, aplicația de la (w,x) la (P,H) are o matrice pătrată B(L,M) de ordin N=m+r+1. Primul bloc are dimensiuni (m+1)×m și al doilea r×(r+1). Pentru orice pereche nenulă, primul bloc are rang m prin injectivitatea înmulțirii de polinoame. Al doilea are rang r printr-un minor triunghiular. Rezultă rangul N−1.

În schimb, cele două matrice B(1,0) și B(0,1) nu au nucleu drept comun nenul. Pe blocul x, cele două proiecții văd împreună toate cele r+1 poziții. Nici nucleul stâng comun nu conține un vector nenul, deoarece cele două deplasări ale lui w acoperă cele m+1 poziții și blocul H este surjectiv. Ambele aplatizări au rang N.

Cu numai N coloane ar exista o factorizare

    B(L,M) = U diag(α_i L + β_i M) V.

Atât U cât și V ar fi inversabile prin cele două aplatizări. Nicio formă diagonală nu poate fi identic zero. Alegem L=1 și un M care evită rădăcinile celor cel mult N forme, posibil deoarece N<4096. Partea dreaptă ar avea rang N, contradicție. Alegerea perechii se face în identitatea formală a coeficienților obținută prin proiecție, fără vreo presupunere despre distribuția lui f în fișierul de intrare.

**Realizarea limitei.** Fie Vₙ matricea Vandermonde în nodurile 0,…,n−1 ale corpului și Wₙ primele n−1 coloane. Cu p vectorul nodurilor de dimensiunea corespunzătoare,

    P = V_{m+1}^{−1} diag(L+p M) W_{m+1} w
    H = W_{r+1}ᵀ diag(M+p L) V_{r+1}^{−ᵀ} x.

Rezultă exact N+1=m+r+2 produse. A doua transformare este transpusa înmulțirii cu M+Lz. Inversarea celor doi coeficienți contează. Programul verifică ambele matrici de coeficienți pe baza canonică, apoi verifică evaluările explicite pe un sublot de 12 traiectorii pentru fiecare lățime maximă.

**Concesia P₀.** Dacă P₀ este deja citibil și poate fi adunat liniar, omit coloana zero din prima interpolare. Limita exactă scade la N. Într-o factorizare admitem o completare arbitrară la monomul L d₁ pe toate ieșirile. La (0,1), nucleul drept impune w=0 și x[0:r]=0. La (1,0) dispare și x_r, indiferent de completare. Aplatizarea pe intrări păstrează rang N. Această concesie permite reutilizarea valorii prin adunare, fără a introduce produse de grad superior în f.

## 3. De ce argumentul se aplică traiectoriilor reale

Nu tratez numitorii succesivi drept variabile independente. La fiecare pas iau valori din aceleași traiectorii de la gradul 18. Pentru lățimea maximă, p este numărul de poziții deja produse în E_j în segmentul scurt. Aici s=p și r=34−2j−p. În timpul interpolării, pe ramura activă, cele 74 de cuvinte de date și auxiliari sunt

    d, q, e[2:p+2], E[2j+p:], u, e₀+a₀, b, L, M.

E este reziduul inițial de la 18. Controlul activ este constant în martor. În plus acordăm gratuit x, g, e₀ și e₁. Dacă p>0, x₀=e[p+1] este deja în stare și îl includem o singură dată. În aceste semnale separăm w și x de restul S. Pentru proiecție am acordat gratuit inclusiv toate produsele L S, M S. Pentru j≥3 am adăugat în același spațiu și produsele lui L și M cu țintele actualizate a[2:] și E_j[p:]. Aceste concesii lărgesc explicit clasa folosită în demonstrație.

Pe fiecare lot scad prima observație prin XOR, adică elimin constantele. Fac eliminare Gauss exactă peste GF(2) pe coordonatele binare. După semnalele auxiliare și țintele vechi, adăugarea tuturor cuvintelor

    L w, L x, M w, M x

crește rangul cu **24(m+r+1)** biți pe fiecare dintre cele 14 rânduri. Pentru j=7, de exemplu, rangul crește de la 4.068 la 5.148, exact 1.080 biți. Orice relație valabilă pe ramura completă trebuie să fie valabilă și pe acest martor finit. Prin urmare coeficienții acestor produse pot fi comparați separat chiar și pe intrările corelate. Restrângerea benzii păstrează proprietatea, deoarece putem trece toate produsele nefolosite în spațiul auxiliar.

O citire binară liniară T aplicată unei coloane nu slăbește argumentul de rang peste corp. Pe fiecare produs independent extrag componenta liniară peste corp prin

    π(T) = Σ_{z≠0} T(z)/z.

Avem π(id)=1 în caracteristica doi și π(T∘(z↦c z))=c π(T), prin schimbarea variabilei pentru c≠0 și direct pentru zero. Aplicată fiecărei ieșiri, această proiecție păstrează coeficienții doriți și produce cel mult un termen de rang unu pe coloană. Astfel se justifică factorizarea din secțiunea 2 și în prezența citirilor afine binare.

La **întoarcere**, pentru j=3,…,15, țintele (q,g) adaugă și ele toate cele 12(m+r) coordonate independente înainte de produsele principale. Înlocuirea lor prin (q+P[1:],g+H) este o schimbare triunghiulară inversabilă în această familie. Produsele auxiliare cu ambele variante sunt deja eliminate. Rezultă aceeași limită la întoarcere, inclusiv pentru o subbandă. La j=2, q₀=D₀=1 și o parte din g se suprapune cu sufixul brut. Nu deduc din acest martor limita de întoarcere la j=2.

### Spațiul necesar în timpul interpolării

La j=3,…,15, starea din timpul interpolării are rang afin binar 888. Cu P₀ citibil simultan ajunge la **900**, peste 889 chiar fără a adăuga controlul constant în lot. La j=2 rezultă 876 și 888 datorită cuvântului constant. La j=7, pentru singura fereastră de patru poziții, x=E₆[1:6] adaugă 60 de biți independenți la cei 888. Cu g=E₅[2:6] se mai adaugă 48, deci în total **996**. Aceste valori sunt limite pentru citirea afină simultană a semnalelor enumerate. Nu sunt vârfuri Q măsurate.

## 4. Numărarea benzilor și a produselor

Pentru fiecare poziție i cerută în E_j sunt necesare pozițiile i+1 și i+2 din E_{j−1} și i+2 din E_{j−2}. Programul propagă cererile în ordine descrescătoare prin reuniuni de mulțimi. Elimină la fiecare pas prefixul deja plătit. Pentru singura legătură 25 acordă gratuit și ieșirile de la 22, 23 și 24. Nu tarifează nimic pentru extinderea primului reziduu E₁.

| j | E_j cerut numai pentru 25 | E_j cerut pentru toate | m+1 deja plătite | Supliment M numai pentru 25 | Supliment M pentru toate |
|---:|:---:|:---:|---:|---:|---:|
| 2 | [5,14) | [4,30) | 20 | 10 | 27 |
| 3 | [4,12) | [2,28) | 21 | 9 | 27 |
| 4 | [3,10) | [0,26) | 22 | 8 | 27 |
| 5 | [2,8) | [0,24) | 23 | 7 | 25 |
| 6 | [2,6) | [0,22) | 24 | 5 | 23 |
| 7 | [0,4) | [0,20) | 25 | 5 | 21 |
| 8 | — | [2,18) | 26 | — | 17 |
| 9 | — | [0,16) | 27 | — | 17 |
| 10 | — | [2,14) | 28 | — | 13 |
| 11 | — | [0,12) | 29 | — | 13 |
| 12 | — | [2,10) | 30 | — | 9 |
| 13 | — | [0,8) | 31 | — | 9 |
| 14 | — | [2,6) | 32 | — | 5 |
| 15 | — | [0,4) | 33 | — | 5 |

La 25 singur, E₁[6:16] este gratuit. În total, 179 M pe cele șase rânduri minus 135 M deja plătite lasă 44 M. Cu toate P₀ oferite, 173−135=38 M. Pentru cele opt legături, E₁[6:32] este gratuit. După reuniunea benzilor, 609−371=238 M, respectiv 595−371=224 M. Cele două scenarii descriu calcule alternative.

| Scenariu | M suplimentare dus | M suplimentare întors, fără j=2 | T dus la 42 T/M | T cumulat fără suplimentul invers j=2 |
|---|---:|---:|---:|---:|
| 25 | 44 | 34 | 1.848 | 3.276 |
| 25, P₀ oferit | 38 | 29 | 1.596 | 2.814 |
| Opt legături | 238 | 211 | 9.996 | 18.858 |
| Opt legături, P₀ oferit | 224 | 198 | 9.408 | 17.724 |

Coloanele T sunt **PROJECTED** la tariful convențional. Folosesc aceeași bază de 67.512 T și nu mai adaug tariful pentru triunghiuri. Cu oglindire completă a coloanelor, inclusiv j=2, varianta celor opt legături cere 19.992 T fără concesie și 18.816 T cu concesie. Oglindirea este o ipoteză suplimentară. Limita de 17.724 T de mai sus nu depinde de ea. Aceste valori exclud costurile legării registrelor și ale primului reziduu. Nu decid fezabilitatea la 300 B.

## 5. Validare și limite

**VERIFIED pe cuvinte.** Au fost parcurse 102.400 de intrări ponderate, 14 istorice și 664 dirijate. Numerele de activări la 22, 23, 24, 25, 27, 29, 31, 33 sunt 102.427, 102.331, 102.161, 101.799, 99.107, 89.146, 64.605 și 28.054. Zero diferențe pentru valori, anularea locală prin XOR, restaurarea de referință și păstrarea lui T la dezactivare. La 25, dintre cele 1.279 de cazuri dezactivate, 1.206 aveau T nenul. Pentru restaurarea de referință am verificat explicit

    T = (D Y + (A E[:h])[h:h+n]) / A  modulo z^n.

D și prefixul lui E sunt folosite exclusiv pentru verificarea acestei inverse. Generarea benzilor folosește valorile vechi din traiectorie. La tăietura din dreapta sunt oferite numai A, B, T, controlul și reciprocul mascat. Nu am implementat accesul la x și g sau la E₁ extins.

Martorii de rang folosesc prefixe de 3.896 până la 5.768 de cazuri din ultimele 5.888 de intrări ponderate cu nivel cel puțin 33, în ordine inversă. Lotul sursă include 2.805 cazuri de nivel 35, 3.080 de nivel 34 și 3 de nivel 33. Selecția include continuări dincolo de ultima tăietură. Amprentele indicilor, matricilor și ieșirilor se află în receipt.json.

Rezultatul acoperă transformări liniare peste corp înaintea produselor și citiri afine binare după ele. Rămân deschise schimbarea variabilei reziduale, un cod neliniar între pași, o separare amânată a celor două rezultate sau o aritmetică la nivel de biți diferită de coloanele studiate. Nu am validat selecția coerentă, opririle și salturile în circuit, eliberarea auxiliarilor, HMR sau fazele. Costul efectiv în porți și vârful Q rămân nule în sensul JSON null.

Reproducerea folosește prefixul PowerShell impus de consiliu și comanda protejată `python -I -B ..\guard.py check.py`. Cele două fișiere JSON sunt scrise numai în directorul astra_joint.
