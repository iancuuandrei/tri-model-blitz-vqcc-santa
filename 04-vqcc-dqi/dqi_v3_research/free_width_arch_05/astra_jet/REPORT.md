<!-- SPDX-License-Identifier: Apache-2.0 -->
# Astra Jet · Paritatea și rapoartele dintre numitori

**Verdict · fără build.** Există o schimbare de coordonate care scoate din fiecare fereastră împărțirea prin vechiul D. Pentru a o folosi, trebuie să transformăm reziduul la gradul 18 și să putem reciti partea consumată. În familia biliniară precizată mai jos, produsele separate pe parități cer exact **176 M** pentru cele opt proiecții complete la dus sau **150 M** numai pentru corecții. Demonstrația păstrează recurența tuturor numitorilor. Aceste limite privesc o familie formală de pași unitari. Nu sunt limite pentru orice decodor sau pentru cele 103.078 de probe ca mulțime finită.

## 1. O singură transformare pentru toate gradele

Lucrăm peste K = GF(4096), cu x = z². Indicele [i] din formulele pe perechi indică pozițiile 2i și 2i+1, iar indicele cu virgulă indică un coeficient scalar în z. Fie t = k−18, h = 2t, n = 2d și J_d o trunchiere la d perechi. La nodul curent A = A_t și B = A_{t−1}. Notăm cu C și G soluțiile recurenței numitorilor inițiate prin C₀ = 1, C₁ = f₁ și G₀ = 0, G₁ = 1. Avem

    A_t = C_t D + x G_t q
    x^t D E_t = A_t E + G_t
    C_t G_{t−1} + G_t C_{t−1} = x^{t−1}.

Ultimele două egalități rezultă prin inducție din identitățile rândului. Introducem o serie comună S și o ieșire proiectivă Z_t.

    S = (E + x q E²) / D                    Z_t = A_t E_t
    A_t² S + C_t G_t = x^t Z_t + x^{2t+1} q D E_t².                 (1)

Pentru (1), înmulțim cu D și grupăm A_t(A_t E + G_t) + x q (A_t E + G_t)². Gradul lui C_t G_t este cel mult 2t−1. După eliminarea primelor t perechi, ultimul termen începe abia la perechea t+1. În toate ferestrele cerute rezultă

    Z_t[0:d] = (A_t² S)[t:t+d]              Y = J_d(Z_t / A_t).     (2)

Pătratul lui A_t în z are numai poziții pare, cu ponderile w_i = A_{t,i}². Fie S^p_i = S_{2i+p} pentru p = 0,1. Coeficientul r din canalul p al ieșirii este suma w_{t+r−i} S^p_i pentru i de la 0 la t+r. Corecția O_t păstrează doar i < t. Pentru d = 2 termenul omogen aplicat celor două perechi de intrare are diagonala w₀ și subdiagonala w₁. Recuperăm perechile succesiv cu (1/A_{t,0})². La d = 1 rămâne doar diagonala.

La gradul 18 coeficientul D₀ este 1 pe ramura studiată. Putem inversa S fără alegerea unei rădăcini. În E = D S + x q E², poziția i din membrul drept folosește din E doar poziții strict mai mici. Costul acestei schimbări se plătește o singură dată pe sens dacă lucrăm în noile coordonate pe întregul traseu.

## 2. Deplasarea efectivă a corecției

Scriem R = B/A, f = f_{t+1} și F = A_{t+1}/A_t = f + xR. Relația exactă x Z_{t+1} = F² Z_t + F dă imediat f = 1/Z_t[0] modulo x pe un pas permis. Pentru f = a + bz, următoarea pereche de pivot este

    Z_{t+1}[0] = a² Z_t[1] + b² Z_t[0] + R[0].                     (3)

Formula folosește cele două perechi din fereastra de patru cuvinte. Ea permite extragerea multiplicatorului următor fără a converti întâi Z în Y. Prețurile vechi ale rândurilor cu intrare Y nu certifică rândurile cu intrare Z.

Ca să trecem la următoarea legătură t+d, de lățime 2e, punem la zero în S numai perechile de la t+d încolo și numim seria rezultată S*. Rândurile până la t+d folosesc același prefix. Notăm

    U = (A_t² S*)[t:t+d+e]        K = F² U + F  modulo x^{d+e}.

Primele d perechi din U sunt Z_t. Celelalte e sunt o continuare calculată cu prefixul vechi. Când d = 1, corecția O_{t+1} este K[1:1+e]. Când d = 2 și g = f_{t+2} avem

    ρ = A_{t+2}/A_t = g F + x
    x² Z_{t+2} = ρ² Z_t + gρ
    O_{t+2} = (g² K + x² U + xg)[2:2+e].                         (4)

În ultima linie xg se află integral înaintea ferestrei. Aplicăm (1) pentru S* și folosim d+e ≤ t+1. Astfel folosim termenul vechi numai la pozițiile unde este valabil. Codul testează (4) prin comparație cu produsul direct pentru O de la nodul următor. Multiplicatorii provin exact din pașii corespunzători, fiecare fiind temporar.

| Trecere | Cuvinte suplimentare din U | Cuvinte din R | M pentru K și pasul g | M pentru R cu inversa lui Aₜ,₀ furnizată |
|---|---:|---:|---:|---:|
| 22→23, 23→24 | 2 | 2 | 4 | 3 |
| 24→25 | 4 | 4 | 10 | 10 |
| 25→27, 27→29, 29→31, 31→33 | 4 | 6 | 26 | 21 |

Sumele sunt pe trecere și folosesc formula directă pe coeficienți. La 25→27, cei 26 M cuprind și (3). Nu adunăm încă o dată pivotul. Chiar cu R furnizat, cele patru poziții suplimentare din U nu sunt produse de fereastra de la 25. Ele au fost calculate separat pentru test. Operația de deplasare și proiecția directă de la secțiunea următoare se evaluează separat.

## 3. Numărătoarea pe cuvinte

Un M este un produs între două elemente variabile din K. Pătratele și aplicațiile liniare fixe sunt gratuite doar în acest model. Pentru d = 1 folosim câte un produs scalar de lungime t+1 pe canal sau t pentru corecție. Pentru d = 2 folosim o interpolare transpusă. Punem m = t pentru corecție și m = t+1 pentru proiecția completă. Fie V matricea Vandermonde în m+1 puncte distincte λ. Evaluăm forma cu ponderi

    v = V^{−T} (w_{t+1}, w_t, ..., w_{t+1−m})
    p_i = v_i Σ_{j<m} λ_i^j S^p_j.

Suma λ_i p_i dă prima poziție și suma p_i dă a doua. Numai pentru proiecția completă adăugăm w₀ S^p_{t+1} în a doua poziție. Cele două parități folosesc aceeași transformare a ponderilor. Verificarea aplică efectiv interpolarea și compară cuvânt cu cuvânt.

| k | M corecție | M proiecție completă | M inversă spre S din Z | M pentru Y ↔ Z pe sens |
|---|---:|---:|---:|---:|
| 22 | 8 | 10 | 10 | 3 |
| 23 | 10 | 12 | 12 | 3 |
| 24 | 12 | 14 | 14 | 3 |
| 25 | 16 | 20 | 22 | 10 |
| 27 | 20 | 24 | 26 | 10 |
| 29 | 24 | 28 | 30 | 10 |
| 31 | 28 | 32 | 34 | 10 |
| 33 | 32 | 36 | 38 | 10 |
| **Total** | **150** | **176** | **186** | **59** |

La 25, conversia directă cu inversa scalară deja prezentă ridică prețul de la 20 la 30 M la dus și de la 22 la 32 M la întors. La 42 T/M ar fi 1.260 și 1.344 T față de alocația de 1.271 T pe sens. Estimarea nu acoperă încă pregătirea sau accesul. Nu folosim această comparație ca preț al unui circuit.

Numărătoarea școlară pentru transformarea inițială și inversa ei este 216 M pentru x q E² și 441 M pentru D pe sens. Primul număr este suma min(18,32−2i) pentru 0 ≤ i < 16, iar al doilea este suma 34−i pentru 1 ≤ i ≤ 18. Rezultă 657 + 176 + 59 = **892 M la dus** și 657 + 186 + 59 = **902 M la întors**, presupunând că prefixele sunt disponibile. Aceasta este o metodă explicită de referință. Prețul pregătirii admite optimizări. Modelul nu oferă acces la S după suprascriere și nu deduce vreun cost din cei 67.512 T ai bazei.

## 4. De ce dependența dintre numitori nu anulează limita în această familie

Considerăm toate traiectoriile formale de 17 pași unitari, cu D₀ = 1, D₁ până la D₁₆ liberi, q fix și f_i = a_i + z b_i unde a_i este nenul. Putem fixa ceilalți coeficienți inițiali. Fiecare alegere definește un prefix valid de recurență prin E = G₁₇/A₁₇ modulo x¹⁷. Într-adevăr,

    G_{i+1}/A_{i+1} + G_i/A_i = x^i D/(A_i A_{i+1}).

Prin telescopare, primii doi coeficienți ai lui E_i sunt cei ai lui 1/A_{i+1} pentru i < 17. Nu presupunem că aceste alegeri apar toate în loturile oficiale.

**Modelul restrâns.** Un produs are un factor afin peste K în lista W a celor 83 de ponderi w_{t,i} = A_{t,i}², cu 0 ≤ i < t+d, și un factor afin peste K în cele 34 de poziții ale seriei S. Ieșirile sunt combinații liniare fixe, cu termeni afini gratuiți. Permitem ca același produs să participe la oricâte noduri. În varianta separată, fiecare produs citește un singur canal al lui S. În varianta amestecată poate citi ambele. Sunt excluse produsele în cascadă, alte funcții ale multiplicatorilor și transformări binare arbitrare ale factorilor. Pătratul explicit din W este deja acordat.

**Independența formelor, fără independența numitorilor.** Punem H_i = C_i G_i. Determinantul recurenței și caracteristica doi dau

    H_i = f_i² H_{i−1} + x² H_{i−2} + x^{i−1} f_i
    S = H₁₇ / A₁₇² mod x¹⁷.                                         (5)

Pentru i = 1 folosim H₁ = f₁ și H₀ = 0. Derivata formală în a_i sau b_i anulează toate pătratele. Din (5), derivata lui S în a_i are numai poziții pare, iar cea în b_i numai poziții impare. În canalul respectiv prima poziție afectată este i−1, cu coeficient nenul (a_{i+1}⋯a₁₇ / A_{17,0})². Matricea derivatelor este astfel triunghiulară pe fiecare canal.

O relație cu coeficienți constanți între produsele (1,W) ⊗ (1,S) s-ar scrie L_*(W) + Σ L_{p,r}(W) S^p_r = 0 cu L afine. Derivând de la i = 17 în jos, fiecare L_{p,r} se anulează identic. Rămâne L_* = 0. La rândul lor, 1 și ponderile sunt liniar independente. Pentru cel mai mare t încă prezent într-o relație afină, coeficientul lui a_t² izolează combinația corespunzătoare a A_{t−1,i}². Polinomul A_{t−1} = C_{t−1}D + x G_{t−1}q este triunghiular în D₁ până la D₁₆ cu diagonală nenulă, iar A_{t−1,0} este nenul. Rezultă că toate ponderile din acel rând au coeficient zero. Repetăm până la ultimul rând.

Argumentul cu derivate se aplică și identităților valabile pe întreaga familie definită peste corpul finit. Înainte de derivare, înmulțim relația cu (A_{17,0}²)¹⁷. Fiecare coeficient din H₁₇ și A₁₇² are grad cel mult doi în fiecare variabilă individuală. Rezolvarea în serie pentru primele 17 perechi din (5) dă după aducere la acest numitor grad individual cel mult 34. Termenul afin în W adaugă maximum doi. Gradul 36 este sub cardinalul minim 4.095 al fiecărei mulțimi de evaluare. Prin interpolare în câte o variabilă, identitatea este polinomială. Abia apoi lucrăm cu derivata rațională. Rezultă independența celor 84 × 35 = **2.940 de funcții** pe familia formală. Ea nu este o afirmație despre rangul empiric al eșantionului.

**Rangul produselor.** Putem deci compara matricile coeficienților ce leagă S de ieșiri, câte una pentru fiecare pondere. Pentru un canal, coeficienții au suporturi disjuncte în pozițiile (ieșire, intrare). Dimensiunea spațiului lor este 83 pentru harta completă sau 75 pentru corecții, unde dispare w₀ din fiecare rând. Un produs biliniar aduce cel mult o matrice de rang unu. Rezultă minimum 75 M pe canal pentru corecții. Construcția de mai sus atinge acest minim.

Pentru harta completă mai trebuie cinci produse pe canal. În fiecare dintre cele cinci ferestre de patru cuvinte numim P prima linie și Q a doua linie din același canal. Avem P = QJ, unde J deplasează coeficienții liniei cu o coloană spre indici mai mici și completează cu zero. Aplicația Δ care extrage simultan cele cinci diferențe P + QJ se anulează pe întregul spațiu țintă.

Fie U spațiul generat de matricile de rang unu ale algoritmului, care trebuie să conțină spațiul țintă. Pentru un generator cu vectorul de intrare l și vectorii de ieșire p și q pe aceste cinci perechi, Δ produce p l + q(lJ). Dacă p este nenul, ultima coloană nenulă a rezultatului este un multiplu nenul al lui p. Toți acești vectori p trebuie să genereze K⁵, fiindcă cele cinci rânduri P ale țintei pot varia independent în prima coloană. Într-un spațiu de matrice, dimensiunea anvelopei vectorilor care apar drept ultimă coloană nenulă este cel mult dimensiunea spațiului. Pentru a vedea aceasta, filtrăm după ultima coloană permisă. Dimensiunea imaginii din acea coloană este creșterea dimensiunii la pasul respectiv. Prin urmare dim Δ(U) ≥ 5, iar dim U ≥ 83 + 5 = 88. Pe ambele canale separate limita exactă este **176 M**, inclusiv dacă se partajează produse între noduri.

Cu paritățile amestecate, blocurile diagonale sunt două copii identice. Dimensiunea spațiului țintă rămâne 83, iar același argument cu J pe două blocuri dă zece direcții pentru p. Obținem doar **≥93 M** pentru harta completă. Pentru corecții, un element nenul are rang cel puțin doi prin duplicarea celor două blocuri. Un spațiu de dimensiune 75 fără elemente de rang unu nu poate fi generat de 75 de astfel de elemente. Rezultă **≥76 M**. Nu susținem optimalitatea acestor două limite amestecate.

La 42 T/M, două evaluări ale hărții complete cu produse separate pe parități ar costa 14.784 T. Două evaluări ale corecțiilor amestecate cer cel puțin 6.384 T în acest model. A doua cifră depășește cei 4.974,459 T rămași la 290 B numai dacă se păstrează tariful vechi de 7.752 T pentru triunghiuri. Schimbarea coordonatelor poate schimba și acest tarif. Niciunul dintre aceste calcule nu măsoară un nou scor.

## 5. Ce nu spun rapoartele scurte

**Interfața inițială, k = 25.** Fixăm f₁ până la f₇, D, E și înlocuim q prin q + z¹² L, unde L are patru coeficienți liberi. Atunci A se schimbă cu z¹⁴ G₇ L și B cu z¹⁴ G₆ L. Prefixul de 14 poziții al lui E rămâne compatibil și T rămâne identic. Din determinant, diferența dintre rapoartele B/A are ordin cel puțin 26 în z. Totuși diferența dintre răspunsuri este G₇ E L / D modulo z⁴. Factorul lui L este o unitate. Toate cele patru poziții pot varia liber chiar dacă se oferă toate f trecute, cele două prefixe de 14 poziții și raportul la precizia de 26 de poziții. Aceasta lasă disponibile în principiu pozițiile înalte din A și B.

**Interfața cu S.** Pe aceeași familie de pași până la t fixăm f₁,…,f_t, q și sufixul S[t:]. Punem W(x) = A_t². Modificăm D la indicii t−d,…,t+d−1, toți între 1 și 16. Prefixele în z de lungime t−d din A și B nu se schimbă. Diferența în R are ordin cel puțin 3t−d, fiindcă C_{t−1}A_t + C_t A_{t−1} = x^t q. În schimb, prin triunghiularitate și bijectivitatea pătratului, putem alege arbitrar cei 2d coeficienți de la t−d până la t+d−1 ai variației lui 1/W. Acest lucru rămâne valabil după înmulțirea variației cu vechiul W.

Deplasarea înaintea acțiunii omogene este X = (H_t / W)[t:t+d]. Din (1) avem H_t/W = S modulo x^t. Deoarece t ≥ 2d, variația lui X este dată exact de produsul lui S cu cei 2d coeficienți liberi de mai sus, extras pe fereastră. Notăm cu S_i coloana celor două parități la perechea i. Pentru d = 1 matricea este (S₁, S₀). Pentru d = 2 ea este

    [ S₂   S₁   S₀   0  ]
    [ S₃   S₂   S₁   S₀ ].

Cu [i,j] = det(S_i,S_j), determinantul ultimei matrice este [2,0]² + [1,0]([2,1]+[3,0]). Dacă acesta este nenul, toate cele patru poziții pot varia independent. Partea omogenă este fixă deoarece t−d ≥ d. Corecția O variază și ea cu rang complet. Acest test privește citirea simultană a prefixelor scurte și a raportului. Nu exclude prelucrarea pozițiilor înalte în timpul actualizării sau o altă codare.

## 6. Verificarea pe datele comune

[Program](check.py) · [Rezultate separate](receipt.json) · [Predare](handoff.json)

**VERIFIED pe cuvinte.** Pe 102.400 de probe ponderate, 14 istorice și 664 dirijate am verificat 824.624 combinații de probă și nod. Din ele 689.630 sunt active și 134.994 oprite. Am obținut **zero diferențe** la ieșiri, la restaurarea ferestrelor pregătite, la inversarea transformării inițiale, la pivoturile permise și la cele șapte deplasări aplicabile. Ramura oprită copiază exact T ocupat în ambele sensuri, indiferent de valoarea de referință rezervată lui Y. Sunt 28.054 de traiectorii comune până la 33. Această selecție nu cere continuarea până la 35.

| k | Active | Oprite | Determinant nenul pe active |
|---|---:|---:|---:|
| 22 | 102.427 | 651 | 102.398 |
| 23 | 102.331 | 747 | 102.302 |
| 24 | 102.161 | 917 | 102.132 |
| 25 | 101.799 | 1.279 | 101.773 |
| 27 | 99.107 | 3.971 | 99.082 |
| 29 | 89.146 | 13.932 | 89.125 |
| 31 | 64.605 | 38.473 | 64.591 |
| 33 | 28.054 | 75.024 | 28.048 |

La 25, prima pereche a permis 100.963 de actualizări, iar a doua 99.107. La 24→25 s-au verificat 101.799 de deplasări, la 25→27 s-au verificat 99.107. Dintre cele 1.279 de probe oprite la 25, în 1.206 fereastra inițială avea cel puțin un cuvânt nenul. Numărul de determinanți nenuli se referă la matricea evaluată pe datele furnizate. Variațiile argumentului formal nu au fost prezentate drept alte probe oficiale.

Pe primele 2.048 de traiectorii aliniate, rangurile peste K, incluzând constanta, sunt 84 pentru lista de ponderi, 76 pentru cele folosite la corecții, 35 pentru S și 118 pentru reuniunea ponderilor cu S. Aceste măsurători privesc listele liniare. Un test exploratoriu separat, pe o matrice de evaluare cu 1.516 rânduri și 1.512 coloane, a dat rangul 1.510 pe fiecare paritate. Nu îl folosim ca dovadă a rangului complet și nu îl repetăm în programul final. Limita formală de la secțiunea 4 se bazează pe (5).

În aceleași 2.048 de cazuri măsurăm și rangul afin binar, pornind de la starea propusă A, B, sufixul S[t:] și inversa primului coeficient al lui A. Controlul este constant. Coloanele următoare adaugă fiecare la bază numai datele indicate.

| k | Bază | Cu O | Cu continuarea U | Cu raportul R necesar | Cu U suplimentar și R | Cu prefixul consumat din S |
|---|---:|---:|---:|---:|---:|---:|
| 24 | 864 | 888 | 912 | 912 | 960 | 1.008 |
| 25 | 864 | 912 | 912 | 936 | 984 | 1.032 |
| 27 | 864 | 912 | 912 | 936 | 984 | 1.080 |

În particular nici cele patru cuvinte din continuarea lui U luate singure cu baza nu pot fi citite simultan prin funcții afine ale celor 889 de fire. Citirea a câte două poziții, recalcularea și modificările neliniare de codare rămân deschise.

**Decizie.** Păstrăm rezultatul certificat #76 de 306,231705418 B. Nu am proiectat porți pentru control, schimbarea de reprezentare a rândurilor și terminările timpurii. Semnele HMR, faza, curățarea auxiliarilor și vârful de qubiți nu au fost măsurate. În fișierele JSON, câmpurile pentru costul circuitului și economia netă au valoarea `null`. Nu propunem un nou scor.

Pentru reproducere, din directorul alocat se aplică prefixul PowerShell cerut în mandat și se execută numai `python -I -B ..\guard.py check.py`. Cele două fișiere JSON sunt scrise determinist de program.
