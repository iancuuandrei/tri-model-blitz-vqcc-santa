<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo76o113e · co-proiectare nativă în patru tranziții

**CERTIFIED** rămâne exclusiv #86, cu 274.279.553,92 și 3/3 săruri, conform mandatului. Referința simbolică #83 este 270.328.790,79. Niciuna nu a fost recertificată aici.

**Ipoteza de lucru.** Eșecurile #87 și #88 pe tabele înghețate nu identifică o cauză unică. #85 a ajustat deja împreună mai multe variabile după inițializare. Testez momentul impunerii codului într-o subproblemă. Căutarea ordinii folosește un calendar diferit în fiecare braț. Nu atribui întregul deficit al formelor 9/127/45 ori 10/127/43 ordinii etapelor.

**NO-GO pentru producție.** Zero din cinci brațe trec pragurile chimice. La același buget L12, metoda nativă crește e₂ cu **204,881 mHa (+15,53%)** și e₁ cu 1.124,204 mHa. Ambele costă 4.279 CCX/trecere. Nicio îmbunătățire validă față de 270,33M. Chiar la λ_eff ipotetic 46,94, cele patru tranziții L12 ar da 285,10M cu acest compilator.

**NEXT-COUNCIL.** Păstrați optimizarea comună ca experiment, cu o probă de recuperare a unei singure perechi terminale în același cod de la primul pas. Activați și ancorele sale. Măsurați limita dicționarului după fiecare pas și respingeți mutările care cresc eroarea exactă. Măriți adâncimea numai după recuperarea simultană a ambelor erori și a gap-ului pe acest control. Nu porniți direct un antrenament cu 12–14 tranziții pe baza acestor rezultate.

## Rezultate [VERIFIED] pe FeMoCo76o113e

| Caz | e₁ (mHa) | e₂ (mHa) | λ_eff | Gap (Ha) | CCX/trecere | Bornă e₂ (mHa) |
|---|---:|---:|---:|---:|---:|---:|
| #78, control reordonat | 19,6466 | 18,9678 | 46,934851 | 3,914912 | — | — |
| Secvențial, după rotunjire | 6818,9346 | 1300,0355 | 117,750930 | 23,805752 | — | 211,4761 |
| Secvențial + L12 | 6374,9365 | 1319,1591 | 121,109230 | 25,126056 | 4279 | 226,4020 |
| L12 nativ | 7499,1406 | 1524,0400 | 135,788538 | 31,259319 | 4279 | 228,4994 |
| L12 cu suport rar | 7611,8420 | 1557,9734 | 135,407290 | 31,098728 | 4279 | 264,1805 |
| L6 nativ | 7519,3615 | 1599,5648 | 140,208630 | 33,222800 | 4259 | 298,1167 |
| Omotopie L6/L12 | 7499,1406 | 1524,0400 | 135,788538 | 31,259319 | 4279 | 228,4994 |

Ultima coloană este o bornă **pentru dicționarul final fix**. Dacă \(Z\) ortonormalizează coloanele lui \(P^T\), relaxez toate constrângerile pe \(W\) la o singură matrice PSD de rang cel mult 407 în acel spațiu. Prin proiecție ortogonală, păstrez cele mai mari 407 valori proprii pozitive din \(Z^TMZ\). Rămâne \(\sqrt{\|M\|_F^2-\sum_i(\lambda_i^+)^2}\). Cu \(Z=I\), limita universală la rang 407 este numai 3,80608 mHa. La ranguri 289 și 290 este 20,18731 și 19,85843 mHa. Rezultatele nu stabilesc optimul global al formei sau al codurilor.

**Diagnosticul decisiv.** Înainte de proiecție, e₂ este deja 1.300,0355 mHa. Proiecția mai adaugă 19,1237 mHa. Chiar o ajustare PSD fără separarea în \(\rho\) nu poate coborî sub 211,4761 mHa pe acel dicționar. Trebuie schimbate direcțiile. Pentru L12 nativ, limita este 228,4994 mHa. După cinci pași, nici corecțiile limitate ale offseturilor nu restabilesc gap-ul de 3,914912. Cele două erori peste prag fac scorul oficial infinit. Produsele brute din receipt.json sunt doar diagnostice.

**Ce s-a mișcat.** Controlul a reordonat 1.374 de adrese și cinci poziții de muchii. Niciun braț nativ nu a acceptat o altă ordine. Au fost testate numai permutări locale, fără mutări între bănci. L12 nativ a schimbat efectiv ponderile și offseturile (\(\|\Delta W\|_F=0,001261,\ \|\Delta o\|_F=0,035548\)). Omotopia a ales exclusiv L12 și reproduce exact același tabel. Timpii celor două brațe principale sunt 8,84 s și 8,51 s. Este o singură inițializare. Testul derivatelor pe o direcție comună a dat abatere absolută \(3,32\cdot10^{-10}\). Vârful RSS confirmat de guard este 576.724.992 octeți.

În dezvoltare am corectat ordinea inițială nevalidă a arborelui. O primă versiune instabilă a depășit memoria la evaluarea oficială. Tabelul reține exclusiv rularea completă, cu corecții limitate și referință mapată.

## Ce separă experimentul

Din baza #78 cu \(R/B/C=11/127/37\) păstrez topologia, 55 coloane de frontieră și inițializarea \(W,o\). Reordonez rotații disjuncte, fixez reprezentantul de semn și șterg 20 de coloane terminale pe toate cele 1.473 de adrese. Orientarea semnată a prefixelor provine deci tot din #78. Cele 29.460 de cuvinte active pornesc cu diferența XOR zero față de lotul precedent. Testul este rece doar pe aceste coordonate și evaluează toți cei 76 de orbitali. Forma și topologia sunt fixe în comparație. Ordinea muchiilor terminale, ordinea adreselor în fiecare bancă și fiecare \(\rho\), coeficienții, \(W,o\) pot evolua împreună. Sparsitatea impune și o modificare inițială a ancorelor.

Brațele cu buget comun primesc cinci evaluări de fizică, cinci actualizări \(W,o\) și zece apeluri ale solverului de cod. Controlul continuu rotunjește și evaluează ordinea inițială plus nouă reordonări. Metoda nativă testează ordinea curentă și o alternativă la fiecare pas. La varianta rară, alternativa schimbă numai adresele. Comparația principală folosește L12 în ambele brațe. Celelalte coduri sunt ablații cu cost CPU diferit. Brațul mixt are două solvere pe încercare. La fiecare pas precondiționez eroarea pe secțiunea vizibil–vizibil / vizibil–ascuns prin Gauss–Newton amortizat, cu 36 coordonate vizibile și 40 ascunse. Adaug din pasul doi o corecție din gradientul complet, plafonată la 2% din amplitudinea ramurii. Pentru \(W,o\) folosesc gradientul complet la fiecare pas, cu rază 0,0006 și corecții Newton de normă cel mult 0,001 pentru gap. Niciun unghi continuu propus nu devine stare în brațele native. Costul local este \(c_i(q)=m_i[1-\cos((q-t_i)\pi/64)]\), cu \(m_i\) dat de sensibilitatea și amplitudinea ramurii. Propunerile sunt locale, fără garanție de coborâre.

- **L12.** Pentru fiecare bancă, bandă și tranziție, cei trei biți inferiori ai lui \(D\) sunt constanți, iar cei trei superiori folosesc toate monoamele low cu excepția 11, 14, 15. Echivalent, cele patru grupe definite de biții 0 și 2 au aceeași paritate XOR de trei biți. Enumăr opt sindroame inferioare și rezolv exact prețurile separabile pentru cele opt stări de paritate pe fiecare grupă. Această optimalitate privește doar pasul local.
- **L6.** \(D(h,l)=f_h(l_0,l_1)\oplus g_h(l_2,l_3)\) pe toate cele șase planuri. Două baleieri pe rânduri și coloane, cu 64 valori pe actualizare.
- **Suport rar.** L12 cu șase bănci întregi de masă mică anulate pe fiecare dintre ultimele zece perechi terminale. 60 perechi bancă–bandă, câte 16 adrese și ambele capete nule. O bancă nulă local nu elimină automat o poartă partajată global.
- **Omotopie.** Aleg între L6 și L12 separat pe fiecare lot după prețul de coardă plus \(\nu_t C_k\), cu \(\nu_t=10^{-4}(t/5)^2\) pentru \(t=1,\ldots,5\).

### Contabilitatea circuitelor [VERIFIED simbolic]

Pentru \(h=0,\ldots,91\), cele 92 de monoame formează o bază triunghiulară. Constanta, șapte biți high și cinci semne lasă 79 de produse. Monomul 92 corectează adresa solitară după reciclarea memoriei low. Pentru loturile 1–14, semnele expuse prin CX sunt invariante. O scriere pereche \((f\oplus z)(g\oplus y)\) produce \(fy\oplus gz\) după corecțiile \(fg,yz\) prin CX. Cele două forme low independente oferă pivoți pentru CX reversibile. Produsele auxiliare sunt șterse în ordine inversă prin HMR și CZ condiționat pe operanzii încă disponibili. Identitatea de fază este \(mxy\oplus mxy=0\). Registrele de selecție și de cuvinte ocupă 11+35, iar maximul auxiliar este 82.

Rezultă 80+8+90=178 pentru L12 și 80+3+90=173 pentru L6. Șablonul liber folosește 80+11+225=316. **La intrare semnele se schimbă.** Circuitul 0 nu le utilizează drept controale. Generează baza high de la 0 la 86, elimină produsele care nu sunt predecesori ai ultimelor șase monoame, completează baza până la 92 și aplică semnele prin CX din baza high. Monoamele 87–91 costă încă 5×15 scrieri mixte și încă o parcurgere low. Totalul de intrare este \(85+22+225+75=407\). Programul reconstruiește diferențele din produse, verifică ambele sensuri pe toate cele 44.190 de combinații lot–adresă–sens și controlează operandul fiecărei ștergeri low. Acestea sunt costuri ale construcției, fără minimizare, emitere KMX sau simulare nativă.

**Capacitate.** Într-o bancă completă, L6 și L12 au exact aceeași dimensiune binară condiționat de ancoră. L6 are \(30(1+6)=210\) biți liberi, L12 are \(30+15\cdot12=210\), față de \(16\cdot30=480\) în codul liber. Independența rezultă din baza ANF pe cubul complet. Patru tranziții dau \(4(92\cdot210+30)=77.400\) biți față de 176.760 la ordine și semne fixe. Se elimină 99.360 de grade binare. L12 păstrează mai multe opțiuni pentru biții mari. Diferența observată între ele include și calitatea solverului local. Aceste numere nu sunt o bornă de eroare.

## Praguri [PROJECTED]

Folosesc \(Q=405,\ T_{\rm nonloader}=6.439\) din SpinFreeData_V1, \(J=5,\ b_{\rm rot}=7\), \(Z_{\rm POW}=0\). Presupun că toate porțile de chimie trec și \(\lambda_{\rm eff}=46,94\). Pragurile stricte de 243M și 200M cer cel mult 3.171, respectiv 2.040 CCX pe trecere. Pornind de la 407+14×316, fiecare înlocuire economisește 138 sau 143 CCX. Pentru 243M sunt necesare minimum 13 tranziții L12 (237,88M) sau 12 L6 (240,85M). Cu 14 tranziții L6 după intrarea liberă, 2.829 CCX ar da 229,97M. Nicio potrivire chimică la această adâncime nu a fost demonstrată. Pentru 200M, menținând intrarea de 407, cele 14 tranziții trebuie să coste în medie cel mult 116,64 CCX sau trebuie schimbat unul dintre ceilalți factori.

## V8-OMEGA [PROJECTED] · o singură stare

Păstrați \(\xi=(R,B,C,\tau,\pi,\{c_k,\Phi_k\},W,o)\), unde \(\tau\) este arborele ordonat, \(\pi\) permută adresele în interiorul fiecărui grup \(\rho\) și separat pe cele 76 de adrese unicorp, iar \(c_k\) selectează profilul circuitului. Pentru adresa fizică \(a=\pi(i)\), folosiți \(h=\lfloor a/16\rfloor,\ l=a\bmod16\) și monoamele \(g_j(h)\) cu măști 3, 5, 6, 9, 10. Pentru rularea rece, inițializați ancore distincte admisibile și \(W\) nenul cu semne reproductibile. Fiecare candidat pornește cu propriul circuit. Diferența \(D_k(h,l)\) este XOR-ul monoamelor low permise de cod, cu coeficienții \(\Phi_{h,k}\), inclusiv constanta. \(x_{-1}=0,\ x_k=x_{k-1}\oplus D_k\). Bitul 6 este bitul 5 XOR \(g_j(h)\). Rotațiile folosesc \(\theta=q\pi_{\rm math}/64\).

**Forward.** \(P_i=\mathrm{pack}(u_i u_i^T)\) este triunghiul izometric, \(X_\rho=W_\rho^TP_\rho,\ R_2=X^TX-M_{\rm shifted}\). \(H_0=H1_{\rm THC}-113S/2+\beta_1I,\ H=H_0-\mathrm{unpack}(X^To)\), \(E=Q_1^T\mathrm{diag}(d)Q_1-H\), cu cele 76 de rânduri \(Q_1\) și perechile proprii \(d,V\) reasociate Hungarian, cu vectori pe linii. \(J=(\|R_2\|^2+\alpha\|E\|^2)/2+\mu\lambda_{\rm eff}+\nu_t C_{\rm pass}\). CPU folosește \(\alpha=0,125,\ \mu=2\cdot10^{-6}\). \(H2_I=o+\sum_b W\). Deplasările oficiale rămân fixe.

**Backward pe o atribuire stabilă.** Cu \(g=E_{\rm gap}\), \(a=\mu g/\lambda_{\rm eff}, b=\mu(\Lambda-g)/\lambda_{\rm eff}\), \(v_i=Q_{1,i}EQ_{1,i}^T\),

\[
G_H=V^T\mathrm{diag}(\alpha v+(a+b)\operatorname{sgn}d-b)V-\alpha E,\qquad
G_X=2XR_2-o\,\mathrm{pack}(G_H)^T.
\]
\[
G_o=-X\,\mathrm{pack}(G_H)+bo+\tfrac a2 s\,\operatorname{sgn}z,\quad
G_W=P G_X^T+\tfrac a2 s(\operatorname{sgn}W+\operatorname{sgn}z).
\]

Aici \(z=H2_I,\ s=\|W\|_1+|z|\) pe coloană, iar produsele pentru \(W\) sunt pe blocuri. \(G_{u_i}=2\,\mathrm{unpack}((WG_X)_i)u_i,\ G_{Q_1}=2\alpha\,\mathrm{diag}(d)Q_1 E\). La o rotație cu ieșire \((x,y)\), derivata în radiani este \(xG_y-yG_x\), iar adjuncții se rotesc invers. Pentru normalizare aplicați \((I-uu^T)/\|u_{\rm brut}\|\).

**Pas comun.** Biții nu au derivată clasică. Propuneți împreună mutări de subarbore, permutări legale, coduri și activarea sau retragerea unei copii ori a unui grup \(\rho\), cu \(R\min(B,C)\ge290\). Regenerați adresele, baza de funcții high, numărul de produse și costul SpinFreeData pentru forma propusă. Un coeficient XOR schimbă toate capetele până la următoarea ancoră liberă. Sumați prețurile de coardă pe segment, rezolvați coeficienții direct în cod și reevaluați inclusiv tranziția de ieșire. Propuneți \(W,o\) precondiționate în același pas și retractați \(o\) prin Newton pe \(g=3,914912\). Selectați între stările integral decodate folosind \(J\) exact și porțile separate. Pentru cost, \(\nu_{t+1}=[\nu_t+\gamma(C_{\rm pass}-C_{\rm țintă})]_+\), cu \(\nu_0>0\). Păstrați ultimul candidat admisibil. Nu există proiecție de export.

**VRAM [PROJECTED]** pentru \(R\le11,\ B=127,\ C\le45\), o singură stare evaluată simultan, FP64, fără graf autograd și fără tensor \(76^4\) pe GPU. Două matrici \(2926^2\) ocupă 130,7 MiB, trei matrici pentru \(P,\nabla P,A\) sub 94 MiB, patru pentru \(X,\nabla X\) și copii sub 45 MiB, două normale \(1397^2\) sub 30 MiB. Rezerv 128 MiB pentru stările discrete, prețuri și trellis procesat pe blocuri, 128 MiB pentru restul parametrilor și adjuncți, 512 MiB pentru spațiul de lucru BLAS/solver și 1.536 MiB pentru context și allocator. Total planificat sub 2,55 GiB. La depășirea a 3,5 GiB reduceți blocurile sau refuzați pasul. Arhitectura necesită verificarea consumului efectiv pe RTX 5050. Nicio măsurătoare GPU în acest studiu.

### Reproducere

Pentru [check.py](check.py), folosiți mediul PowerShell prescris de BRIEF.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\astra_joint_codesign'
$env:TMP=$env:TEMP=$PWD.Path
python -I -B ..\guard.py check.py
```

Fișierul [receipt.json](receipt.json) păstrează hash-urile SHA-256, numărul de adrese verificate, istoricul și consumul maxim. Cache-ul comisiei oferă hash-ul FCIDUMP, verificat față de constanta oficială. Deplasările și hash-ul lor sunt verificate din arhiva oficială. Tensorul despachetat este mapat local doar pentru citire la evaluare, apoi șters. Nu s-a recitit fișierul ASCII. Zero GPU, WSL, KMB, încărcări sau certificări noi.
