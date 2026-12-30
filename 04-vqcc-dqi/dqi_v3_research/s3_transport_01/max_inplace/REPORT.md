<!-- SPDX-License-Identifier: Apache-2.0 -->
# #76 · Coloana 1 intră direct în celula finală

**VERIFIED local.** La 889 Q, pe ambele rânduri și în ambele sensuri, porțiunea schimbată scade de la **5.151 la 5.058 T statice**. Diferența de **93 T** provine integral de la dus. La proba locală, numărul biților de mască în așteptare scade de la 1.608 la 1.512. Înlocuirea singură este insuficientă pentru 300 B. Singurul scor certificat folosit aici rămâne 306,231705418 B din arhiva #76.

## Un singur temporar de 24 de fire

Scriu \(m_i=X^2+X+d_i\), \(\Delta_{ij}=d_i+d_j\), \([f]_j=f\bmod m_j\), \(\beta_{i,j}=\prod_{k=i,k\ne j}^7\Delta_{jk}^{-1}\), \(w_{ij}=\beta_{i+1,j}/\Delta_{ij}\), \(R_j=1/\beta_{j,j}\). În ordinea descrescătoare a nivelurilor, capul \(h_j\) de după centru primește corecțiile locurilor deja parcurse. Contracția obișnuită adaugă doar contribuțiile locurilor rămase și aplică scara \(R_j\). Rezultatul este \(S=[B_j\eta_j]_j=R_jz_j\).

Înainte de restaurarea sursei peste \(r_j\), las S în cap și calculez în temporar \(T=[r_j S]_j=[A_j\eta_j]_j\). Pentru \(i=j-1,\dots,0\) execut în ordine

\[
 h_i\gets h_i+w_{ij}[q_iT]_i,\qquad
 S\gets \Delta_{ij} S+[q_iT]_j,\qquad
 T\gets \Delta_{ij} T+[r_i S]_j.
\]

Ultima linie folosește noul S. Identitățile \(B_i=m_iB_{i+1}+q_iA_{i+1}\) și \(A_i=m_iA_{i+1}+r_iB_i\) dau prin inducție \(S=[B_i\eta_j]_j,\ T=[A_i\eta_j]_j\). Astfel fiecare cap primește exact termenul său din contracția #76. Nu materializez cele 11 proiecții și nu parcurg din nou conținutul vreunui registru împrumutat. Regula funcționează și la \(r_i=0\). Nu cere un pivot suplimentar.

La locul j aleg \(\theta_j=X+\sqrt{d_j}\), cu \(\theta_j^2=X\bmod m_j\). Transform public cele două rânduri în \(U=\eta_{\rm par}+\theta_j\eta_{\rm impar}, W=\eta_{\rm impar}\). Parcurg mai întâi W. La ieșirea din fiecare rând scriu \(S+(\gamma+\theta_j)T\) în același cap. Pentru W adun \(\beta_{0,j}[X]T_W\) în H, iar pentru U adun \(T_U\) la rezultatul lui W. După desfacerea bazei obțin perechea Hermite exactă. Măsor T în baza nativă după fiecare rând. Temporarul este liber înainte de următorul produs, inclusiv la restaurarea sursei. Rămân ocupate toate cele 71 de cuvinte și cele 13 fire externe.

**Corecția de bază contează.** La trecerea lui W, în capul par al lui i trebuie adăugat și \(w_{ij}[q_i[\theta_j T_W]_j]_i\), pentru a anula partea lui W din trecerea ulterioară a lui U. Cele două reduceri ale lui \(q_iT_W\) dau doar \(ac,bd,ad+bc\) pentru \(q_i=a+bX,T_W=c+dX\). În coordonata constantă a corecției apar \(d_j ad+d_i bc\). Deoarece \(d_i\ne d_j\), rangul în cele patru monomuri crește la 4. Implementarea folosește tensorul exterior #76 de 154 T pentru W și trei produse de 42 T pentru U. Sunt 28 de perechi de locuri, fiecare verificată pe 576 de perechi de biți pentru fiecare rând. Argumentul de rang privește formele peste GF(4096), fără o pretenție de optimalitate binară.

## Unde se schimbă #76

* În [fwalk_unified](../../source76/polarized_gf16_kernels.py), după reconstrucția cozii lui \(A_1\) și înainte de retragerea lui \(r_1\), aplic coloana descrisă. Înlocuiesc apelul «source_to_payloads» cu «source_return» și păstrez masca lui \(r_1\) și masca inversei normei. Trecerea prin nivelul 0 costă \(2\cdot99+154+126=478\) T peste costul de 366 T al unei coloane fără traversare.
* La rădăcină, doar la dus, folosesc locurile 2…7. Păstrez \(R_0,w_{0j}\) din mulțimea originală. Interpolez \(A_1\) redus modulo produsul celor șase locuri la 13 puncte. Ponderea fiecărui produs în cele două ieșiri este \((1+p,1)\), prin extragerea coeficientului lui X din produsul cu \(1+X\). Reducerile originale plătesc faza. Omit jetul 1 la dus.
* La retur, celula 1 folosește [reverse_pair_fused0](../../source76/fused_cell.py) cu propriile măști. După împărțirile originale, produsele \(A_0W,A_0U\) plătesc exact cei 48 de coeficienți măsurați, prin faze biliniare controlate de biți clasici. Restabilesc **toate cele șapte locuri** în contracția rădăcinii. La nivelul 1 «restore_divide_fused0» reface simultan \(B_1\eta_1\) și \(r_1\), inclusiv cele două plăți reținute. Celelalte rânduri și etape păstrează același contract.

| Operații comparate | #76 | Coloana 1 |
|---|---:|---:|
| Restaurarea sursei și împărțirea celor două rânduri la dus | 571 | 99 |
| Transformarea în celula 1 la dus | 297 | 844 |
| Contracția rădăcinii la dus | 1.458 | 1.290 |
| Returul celulei 1 cu urmă, contracția completă, reintrarea la 1 | 810 + 1.458 + 557 | 810 + 1.458 + 557 |
| **Total static** | **5.151** | **5.058** |

## Cât se poate extinde

În modelul testat o coloană aleasă trece prin **toate** nivelurile exterioare. Pentru submulțimea \(J\subseteq\{1,\dots,7\}\) rămân \(k_i=\#\{j>i:j\notin J\}\) locuri obișnuite la fiecare nivel. Taxez pe rând \(f(0)=0\), \(f(k)=99+\min(99k,42(2k+1))\) pentru \(k>0\). Totalul comparabil, cu operațiile comune de la rădăcină în afara sumei, este

\[
 16169+2\sum_i f(k_i)+868(7-|J|)+\sum_{j\in J}(99+366+478j).
\]

**PROJECTED pentru cele 128 de selecții.** Numai \(J=\{1\}\) îmbunătățește referința. **VERIFIED în simularea locală** pentru cele patru selecții din tabel, cu returul inclus.

| Coloane în flux | Dus | Retur | Total static | Diferență |
|---|---:|---:|---:|---:|
| Niciuna | 12.676 | 16.169 | 28.845 | 0 |
| 1 | 12.583 | 16.169 | 28.752 | −93 |
| 1, 2, 3 | 13.327 | 16.169 | 29.496 | +651 |
| 1…7 | 16.639 | 16.169 | 32.808 | +3.963 |

## Verificare și proveniență

[check.py](check.py) folosește portul Apache-2.0 [R30 neon_bridge](../../free_width_arch_30/neon_bridge/check.py) pentru intrările originale, simularea pe planuri de biți și inversări, împreună cu [max_pencil](../../s3_scalar_02/max_pencil/check.py) pentru oracolul pe cuvinte. De la #76 provin programarea măștilor, normele, produsele pe subcorpuri și celulele finale. Filiația include Syed Asad Ali și echipa Balram Srinivasan pentru închiderea cu norma păstrată. [Recipisa](receipt.json) include amprentele și registrele de cost.

Din 103.078 de cazuri, 74 dirijate se opresc în S1. Pe fiecare dintre cele patru configurații, cele 102.400 de cazuri ponderate, 14 istorice și 590 dirijate admise trec verificarea \(D'K=P_0^2N\bmod D\), recuperarea lui D,N și proba locală. Sunt incluse 364 de intrări cu un coeficient de vârf intermediar nul. Înlocuirea ordinii corecte a lui \(\theta_j\) modifică toate cele 651 de ieșiri din control. Alterarea unui singur coeficient de mască este respinsă în celula 1.

Testul pornește de la capetele de după centru și locatorul redus, generează reversibil toate controalele utilizate și compară cele 71 de cuvinte din baza publică de scanare. Verifică individual coeficienții măștilor, reface intrarea și închide toate măștile. Pregătirea și închiderea auxiliare sunt comune ambelor variante și excluse din prețul de înlocuire. Operațiile liniare publice sunt simulate în bloc. În test, evaluările sursei folosesc punctele 0…15, echivalente ca număr de produse cu grila subcorpului din #76. Istoricul comun al lui \(q_7\) este exclus după restaurare. Nu am rulat generatorul, Chien sau verificatorul competiției. La substituție directă rezultă **88.866 T statice S3, PROJECTED**. Costul taxat și scorul complet rămân nemăsurate. [Predare](handoff.json) cu «build=false» și «net_saving=null».
