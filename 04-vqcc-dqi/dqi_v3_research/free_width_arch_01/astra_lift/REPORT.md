<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cofactorul poate fi consumat pe loc la fuziune

**Decizie pentru 300 B — fără build.** Perechea normalizată $(D_1,Q_1)$ încape în aceleași $2m$ cuvinte ca $(D_1,N_1)$. Am construit o fuziune în care câtul extras din stânga ajunge imediat în dreapta. Inversa citește câtul din dreapta, fără istoric. Aceasta rezolvă la nivel de cuvinte problema coloanei lipsă din pasul de fuziune. Schimbarea orientării, accesul la momente și prețul treptelor fac varianta studiată prea scumpă.

**VERIFIED, prima treaptă pe porți cu grade cunoscute.** O treaptă obișnuită la $18+17$ costă **1.896 T pe sens, Q = 906**. Dacă primul salt este 2, costă **2.190 T**. Nu există un circuit complet de selecție. **PROJECTED**, la Q = 906 rămân strict sub **173.910,156419 T** pentru întregul traseu $S\leftrightarrow(D,N)$ după păstrarea mediilor convertorului și scanării din #76. Numai fuziunea normală de la rădăcină cere 68.004 T dus–întors în modelul de tarifare pe trepte. Bugetul rămas este sub 105.906,156419 T.

## 1. Ce se păstrează și cum dispare cofactorul

Folosesc litere mici pentru coeficienți crescători în $X$. Pentru reprezentarea în $z$ din lifting, $d=X^mD_1(1/X)$ este monic, $n_1=X^{m-1}N_1(1/X)$, $q=X^{m-1}Q_1(1/X)$ și $p=X^{m-2}P_1(1/X)$, cu $p=0$ la $m=1$. Atunci

$$n_1q+dp=1,\quad \deg n_1,\deg q<m.$$

Așadar $n_1$ este unicul invers al lui $q$ modulo $d$ de grad sub $m$. Această afirmație rămâne valabilă la $d(0)=0$ sau $Q_1(0)=0$. Ea dă o codare, fără a evalua gratuit inversul.

Pornesc cu $(A,B,U,V)=(d,q,d_2,n_2)$, $\deg A=i$, $\deg U=j$, $\deg B<i$, $\deg V<j$, $i+j=n$. Dreapta este completată cu puteri ale lui $X$ până la gradul $r$, inclusiv când numărătorul e zero. Pentru $k=\deg B\ge0$, $h=i-k$, fac o singură treaptă

$$a=\lfloor A/B\rfloor,\quad R=A+aB,\quad W=aU+V,\qquad
(A,B,U,V)\longmapsto(B,R,W,U).$$

- Se păstrează $AU+BV$ și produsul coeficienților dominanți ai lui $A,U$, egal cu 1. Noul grad din dreapta este $j+h$.
- $\lfloor W/U\rfloor=a$ deoarece $\deg V<j$. Inversa este aceeași treaptă cu perechile schimbate. Cele $h-1$ poziții nule peste termenul dominant din $B$ completează vechiul $U$ la lungimea noului $V$. Fiecare salt, indiferent de grad, se consumă întreg.
- La final $A=c$, $B=0$. Produsul matricelor simetrice $T(a)=\left(\begin{smallmatrix}a&1\\1&0\end{smallmatrix}\right)$ în ordinea extragerii are prima coloană $(d,q)^t/c$. A doua are grade mai mici și determinantul este 1, deci este $c(n_1,p)^t$. În dreapta s-a aplicat transpusa produsului. Rezultatul normalizat este $(cU,V/c)=(dd_2+qn_2,n_1d_2+pn_2)$. Cu $(U,V)=(1,0)$ aceeași operație schimbă $N_1\leftrightarrow Q_1$, păstrând $D_1$.
- Normalizarea intermediară $(A,B,U,V)\mapsto(\lambda A,B/\lambda,U/\lambda,\lambda V)$ trece printr-o treaptă cu $\lambda$ înlocuit de $1/\lambda$. De aceea inversa pe cuvinte pornește numai din $(d_{\rm tot},n_{\rm tot},1,0)$ și normalizează la final. Ea se oprește înainte ca următoarea împărțire să coboare gradul sub 17. Astfel reface chiar și tăietura 17 fără un bit primit din tur.

**Întoarcerea directă a lui $(D,Q)$.** La un nod normal pot evita schimbarea explicită de orientare dacă părintele cere direct $(D,Q)$. Pentru $M_i=\left(\begin{smallmatrix}d_i&q_i\\n_i&p_i\end{smallmatrix}\right)$ avem $(M_1M_2)^t=M_2^tM_1^t$. Inversez rolurile copiilor și execut treptele pornind cu $(d_2,n_2,d_1,q_1)$. Am verificat ieșirea $(d,q)$ pe 2.048 de prefixe normale de grad 18, cu copiii rezolvați din momente. Cerința de normalitate contează. Dacă partea dreaptă este completată cu un factor comun $X^u$ pentru $u>0$, perechea ei nu se reduce la o constantă. Nici orientarea directă nu furnizează automat fereastra din §2.

**Registre.** Intrarea și ieșirea normalizate au 70 de cuvinte independente. Treapta pe porți ține fizic și cei doi coeficienți dominanți reciproci, deci 72 de cuvinte, apoi 42 de fire auxiliare. Nu am ascuns o coloană, o bandă de câturi sau un registru $S$. La sfârșitul unei serii de trepte, pentru un circuit complet trebuie curățată și scara $c$. Faptul că algoritmul clasic poate recupera intrarea fără ea nu îi șterge coerent firele.

## 2. Acces real la momente înainte de schimbarea orientării

La ieșirea stângă aleg întâi $(D_1,N_1)$. În notația din lifting scriu $S=S_{<2m}+z^{2m}H$, iar $L=2r$. Pentru $e=\deg_z D_1$ recuperez $S_0,\ldots,S_{m-1}$ în locul lui $N_1$ prin împărțirea triunghiulară la $D_1$. Primele $m-e$ poziții rămân intacte. Avansez ultimele $e$ momente cu exact $m$ poziții prin recurența

$$S_t=\sum_{v=1}^e D_{1,v} S_{t-v},\qquad m\le t<2m.$$

La întoarcere împart la $D_{1,e}\ne0$. Dacă $e=0$ nu există recurență. Fereastra rezultată $J=(S_{2m-e},\ldots,S_{2m-1})$ este suficientă pentru

$$E = D_1 H + \left\lfloor D_1 J/z^e\right\rfloor \pmod {z^L}.$$

Apoi derulez fereastra înapoi și refac $N_1$. Numai acum schimb $(D_1,N_1)$ în $(D_1,Q_1)$ prin treptele de la §1. Al doilea produs cu prefixul dispare datorită identității

$$D_1 C+z^2 Q_1 E=1,\qquad
S_{\rm dreapta} = D_1\frac{E}{1+z^2Q_1E} \pmod {z^L}.$$

În caracteristica doi, $x\mapsto x/(1+z^2Q_1x)$ este o involuție. Inversa întâi împarte la $D_1$, apoi aplică aceeași involuție. Nu se împarte niciodată la $E_0$. În calculul cozii, prefixul vechi, $P_1$ și $Q_1$ de referință servesc doar la verificări după ce se formează $E$ și orientarea nouă. Involuția este o referință pe cuvinte cu memorie CPU. Costul ei complet rămâne necunoscut.

**Obstrucție finită pentru citire afină simultană.** Pe primele 2.048 de rânduri ponderate, toate la $m=18$, matricea diferențelor binare față de primul rând pentru $(D_1[1..18],Q_1,S_{18..35},H)$ are rang **1.056 din 1.056**. Orice stare din care toate aceste valori ar fi disponibile simultan prin funcții afine fixe pe biți are cel puțin 1.056 de biți, chiar dacă producerea stării a fost neliniară. Lipsesc 167 la Q = 889 și 150 la Q = 906. Dovada folosește doar faptul că o imagine afină nu crește dimensiunea afină. Rămân permise citirea succesivă, controlul neliniar și alte reprezentări care evită acest set de valori simultane.

## 3. Prima treaptă este măsurată. Arborele este tarifat separat.

Împart cele $h+1$ cuvinte superioare din $A$ la capul lui $B$ în ordine descrescătoare. În aceleași poziții se află acum $a$. Adun prin XOR coeficienții inferiori din $aB$ peste cele $k$ poziții joase din $A$ și din $aU$ peste cele $j$ poziții din $V$. La sfârșit înmulțesc capul $a$ cu capul lui $U$, obținând partea superioară din $W$. Pozițiile superioare conțin acum chiar datele necesare inversei. Celelalte două polinoame sunt controale nemodificate.

Fie $l(t,h)=t+\min(h,t-1)$ pentru $t>0$, cu $l(0,h)=0$, și $b(t,h)=h+1+\sum_{v=1}^h\min(t,v)$. Prețul unei trepte pe un sens este

$$132+42\,[l(k,h)+l(j,h)+b(k,h)+b(j,h)]\ {\rm T}.$$

- Cei 132 T provin din două inverse scalare de 66 T. Fiecare folosește 30 de fire împreună cu rezultatul. Încă 12 fire țin un produs. Cuvântul vechi este măsurat și semnul este plătit contra produsului invers, apoi se curăță turnul normelor.
- Cele două produse joase utilizează interpolarea la $l(t,h)$ puncte, cu forme ținute temporar chiar în operanzi și distribuire prin CX peste destinații ocupate. Prețul $b$ include scalările și toate produsele din triunghiul capului. Formula nu include identificarea gradelor.
- În testul pe porți compar fiecare ieșire cu împărțirea polinomială, introduc o fază liniară pe ieșire și inversez. Verific fiecare coeficient HMR separat, restaurarea tuturor firelor și faza. Numerele de mai sus sunt pentru dispozitive diferite pe dimensiuni publice. Suma frecvențelor lor nu este un preț de multiplexare cuantică.

### PROJECTED · Defalcare disjunctă pe ramura normală la rădăcină

| Operație la $m=e=18$, $r=17$ | T pe sens |
|---|---:|
| Trepte de fuziune din $(d,q,d_2,n_2)$ | 34.002 |
| Trepte de schimbare a orientării cu dreapta goală | 21.024 |
| Deschiderea și refacerea primelor 18 momente | 4.956 |
| Avansul și revenirea ferestrei active | 11.490 |
| Adunarea contribuției ferestrei la $E$ | 1.470 |
| Cele două înmulțiri triunghiulare cu $D_1$ pe 34 de poziții | 11.844 |
| Rescalarea celor două rezultate cu ambii factori disponibili | 4.452 |
| **Subtotal pentru rădăcină** | **89.238** |

Pentru avansul de 18 pași la $e=m$ folosesc costul unei înmulțiri triunghiulare superioare cu diagonala $D_{1,m}$ și al unei rezolvări triunghiulare inferioare cu diagonala 1. Sunt $2\,\mathrm{tri}(m)+m$ produse la avans, încă atâtea la revenire și o inversă scalară comună. Rescalarea are $2m+2n$ produse, cu factorii reciproci încă prezenți. Aceasta lasă nerezolvată curățarea scărilor. **178.476 T dus–întors** depășesc bugetul la Q = 906 cu **4.565,843581 T** înaintea copiilor, a involuției și a rutării.

Am verificat și toate formele ordonate ale arborelui de 35 de frunze prin programare dinamică. Pentru lungimea $u$ și $e$ subdiagonale, tariful unei înmulțiri triunghiulare este $J(1,e)=0$ și
$$J(u,e)=\min_{0<a<u}\{J(a,e)+J(u-a,e)+\min(a,e)+\min(u-a,e)-1\}.$$
Aceasta este o alegere de program cu produs separat peste fiecare bloc dintre cele două părți. Recurența exterioară adună copiii și costul nodului și minimizează peste toate cele 34 de tăieturi posibile la rădăcină. O frunză folosește 130 T pe sens din măsurătoarea consiliului.

**Test restrâns.** Chiar dacă elimin din registrul de costuri schimbarea orientării, prelucrarea ferestrei, rescalarea, partea Möbius și toate controalele, păstrarea treptelor de fuziune, a celor două produse distincte cu $D_1$ și a frunzelor dă minimum **225.076 T** dus–întors, la prima tăietură 11. Excesul este **51.165,843581 T** la Q = 906. La orice Q mai mare bugetul scade. Dacă elimin inclusiv ambele capete din fiecare treaptă și frunzele, actualizările joase și cele două produse cu $D_1$ dau 164.472 T. La Q = 906 mai rămân 9.438,156419 T pentru toate operațiile scoase, din care cele 35 de frunze ar lua 9.100 T.

Acestea sunt optime ale tabelelor pentru ramura normală, cu toate nodurile executate. Nu sunt limite inferioare asupra altor circuite, asupra unei execuții care sare peste subarbori epuizați sau asupra unor operații combinate. Concluzia privește programul separat. O continuare utilă ar trebui să combine direct actualizarea lui $E$ cu orientarea dreaptă, ori să elimine traversarea repetată a tuturor gradelor din stânga.

## 4. Probe și limite

- **VERIFIED pe cuvinte.** Toate cele 102.400 de probe ponderate și 14 istorice au refăcut exact $S$ pornind doar de la perechea finală. Amprenta ieșirii în ordinea din lifting și amprenta monică după înlocuirea umplerii cu cea din direct coincid cu cele două referințe. În lotul ponderat s-au întâlnit 38 de tăieturi la 17, 30 de valori $Q_1(0)=0$, 26 de valori $d(0)=0$, 57 de copii drepți nenuli cu primul moment zero și 429 de trepte de grad 2 în fuziune. Scara finală a fost diferită de 1 de 102.368 de ori.
- **VERIFIED dirijat pe cuvinte.** Cele 631 de probe au inclus salturi de fuziune de la 1 până la 18 și 171 de copii nuli. În 154 de cazuri stânga a fost goală. Pentru acestea referința a rezolvat direct problema întreagă. Este o identitate fără progres recursiv.
- **VERIFIED pe porți.** Prima treaptă a fost executată în ambele sensuri pe cele 102.414 intrări ponderate și istorice ale testului local, în trei grupuri publice $(i,k,j)$. Au fost 102.346 de cazuri $(18,17,17)$, 38 de cazuri $(17,16,18)$ și 30 de cazuri $(18,16,17)$. Cele 896 de probe sintetice suplimentare au inclus coeficienți dominanți nemonici și salturi până la 35. În total s-au verificat **22.758.768 de coeficienți HMR** fără eroare de valoare, restaurare sau fază. Numai treapta izolată are acest statut.
- **PROJECTED pe traseele individuale.** Aplicând tariful fiecărei trepte întâlnite, fuziunea de la rădăcină ar da 33.994,543066 T pe sens în medie ponderată dacă gradele ar fi deja rutate. Rămân sub 105.921,070286 T pentru restul ambelor sensuri, inclusiv rutarea. Această medie condiționată nu este un consum de circuit complet.

Pentru integrarea cu #76 mai trebuie implementate pe porți schimbarea umplerii, transformarea publică a numărătorului și scara terminală. Rezerva pentru convertor și scanare este condiționată de această compatibilitate.

Pentru reproducere în PowerShell se aplică mediul CPU din mandat.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_01\astra_lift'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py
~~~

Rezultatele deterministe sunt în [receipt.json](receipt.json), iar interfața pentru integrare în [handoff.json](handoff.json). [check.py](check.py) importă în regim de citire funcțiile consiliului, inclusiv simulatorul Neon și aritmetica derivată din #76, Apache-2.0, cu creditele Syed Asad Ali / Matt Liston / Arena. Testele au folosit doar datele locale permise. Nu am produs un circuit complet și nu revendic o economie netă ori un scor nou.

