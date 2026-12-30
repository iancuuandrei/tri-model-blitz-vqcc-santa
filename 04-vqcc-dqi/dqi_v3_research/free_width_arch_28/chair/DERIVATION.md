<!-- SPDX-License-Identifier: Apache-2.0 -->
# Calculul pe 71 de cuvinte

În acest studiu, **VERIFIED** înseamnă o identitate demonstrată sau o verificare reproductibilă pe domeniul declarat. O cifră **PROJECTED** folosește un cost ori o ipoteză care nu a trecut prin circuitul complet. **CERTIFIED** se referă exclusiv la rulările oficiale arhivate.

## 1. De ce completarea lui D este și o condiție de existență

În convenția de la [R27](../../free_width_arch_27/chair/DERIVATION.md), z este inversul unui punct inițial x. Cele 70 de momente sunt inversate. Dacă e este amplitudinea inițială, masa la z în seria inversată este \(e x^{70}\). Pentru un locator F de grad m și numărătorul P avem \(P(z)/F'(z)=e x^{70}\). La intrare pot apărea o scară comună nenulă și un factor \(X^h\), unde \(h=35-m\). Factorul nu schimbă acest raport la rădăcinile nenule ale lui F.

Convertorul din [sursa arhivată](../../source76/stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py) rezolvă o identitate în întreg inelul de resturi. Scriem \(D=Xa^2+v^2\), \(D'=a^2\) și \(M=\prod_i (X^2+X+\delta_i)^2\), cu cele opt locuri din [chart63](../../source76/chart63.py). Rezultatul K are grad sub 35 și trebuie să satisfacă

\[
 D'K \equiv MN \pmod D.
\]

Pentru \(D=X^hF\) și \(F(0)\ne0\) fără factori multipli, \(\gcd(D,D')=X^{2\lfloor h/2\rfloor}\). La \(h\ge2\) inversa nu este unică. Deși există soluții pe suport, împărțirile obișnuite ale convertorului pot ajunge la zero. În cele 102.400 de probe ponderate, exact 90.078 au această problemă înainte de adaptare.

Fie \(s=\lfloor h/2\rfloor\) și \(s_k\) biții lui s. Folosim familia din [R24](../../free_width_arch_24/neon_compat/REPORT.md),

\[
 H_h=X^{h\bmod2}\prod_{k=0}^4 L_k^{s_k},\quad
 L_k=\prod_{c\in C_k}(X^2+X+c),\quad |C_k|=2^k.
\]

Urma absolută a fiecărui c este 1. Mulțimile sunt disjuncte între ele și față de cele opt locuri ale lui M. Fiecare factor pătratic este ireductibil. \(H_h F\) nu are factori multipli. Pe suport,
\((H_h F)'(z)=H_h(z)F'(z)\).
Putem transforma simultan numitorul și numărătorul. Cu N provenit din P, câștigul scanării devine \(z^{70}/M(z)\). Cu numărătorul ponderat \(A=q^{35}P+HF\), la același câștig se adaugă diviziunea prin \(q(z)^{35}\). Sunt transformări liniare cu puncte publice. Testul verifică toate cele 12 contribuții binare pentru fiecare punct parcurs și fiecare intrare. Restul de 70 de puncte este tratat prin transformarea liniară a măștilor din [R25](../../free_width_arch_25/chair/opposite.py).

## 2. Un contor fără 17 indicatori persistenți

[clip.py](clip.py) păstrează la pasul r valoarea \(\min(s,r)\). Se calculează bitul \(p_r\) care arată că primele 2r cuvinte ale numitorului sunt nule. Sunt necesare numai cele două cuvinte noi și \(p_{r-1}\). Înainte de actualizare, registrul este cel mult r−1. Prin urmare este egal cu r−1 exact când toate pozițiile nenule ale reprezentării lui r−1 sunt unu. Acest test permite anularea vechiului indicator. La o putere a lui doi, indicatorul este chiar noul bit de ordin maxim.

O adunare condiționată prin XOR cu \(r\mathbin{\mathrm{xor}}(r-1)\) actualizează contorul. Straturile controlate înlocuiesc puterile lui X. Odată aplicate, cei cinci biți se șterg prin câte un test la o rădăcină a lui \(L_k\). F nu se anulează în aceste extensii. Inversa reface biții din numitorul primit, inversează straturile și inversează contorul. La 876 Q, pe fiecare sens avem **VERIFIED** 506 T pentru ordin, 2.772 T pentru straturi și 124 T pentru semnături.

## 3. Împărțirea directă a celor două numărătoare

[direct17.py](direct17.py) lucrează pe 36+35 cuvinte. Separă părțile pare și impare după radical. Normalizează cuvântul de vârf al lui v și termenul superior al primului numărător prin coeficientul superior al lui a. Avem acum perechea \(a,b=v+\gamma a\), de grade declarate 17 și cel mult 16, și două coloane Y.

La fiecare nivel \(Q_i=X^2+X+\delta_i\), bara reprezintă reducere modulo \(Q_i\). Se formează

\[
 r=\bar a/\bar b,\quad c=(a+rb)/Q_i,\quad
 q_i=\bar b/\bar c,\quad e=(b+q_i c)/Q_i,
 \qquad h_j=\bar Y_j/\bar c,\quad Y'_j=(Y_j+h_jc)/Q_i.
\]

Împărțirile lui \(q_i,h_0,h_1\) împart calculul normei lui c. Capetele \(h_j\) conțin direct raportul necesar cozii. Pentru a adăuga un produs la un cât folosim coordonatele \((w\bmod Q_i,w(k)/Q_i(k))\) pe puncte k distincte. Fiecare k cere un produs în corpul de bază. Punctul suplimentar pentru polinomul mai scurt se obține prin extrapolare liniară. După cele opt niveluri, b este constant. Normalizăm valorile de la frunză și actualizăm de jos în sus, pentru fiecare coloană,

\[
 h_j\gets h_j+q_i\tau_j,\qquad
 \sigma_j\gets\sigma_j+(h_j)_1,\qquad
 \tau_j\gets\tau_j+r_1\sigma_j.
\]

Se șterge \(\sigma_j\) adunând din nou coeficienții superiori ai capetelor deja actualizate. La revenirea din recursie, pentru fiecare i, fie \(R_i=\prod_{l>i}(\delta_i+\delta_l)\). Se construiește o singură pereche temporară

\[
 Z_i=\sum_{l>i}
 \frac{R_i}{(\delta_i+\delta_l)\prod_{k>i,k\ne l}(\delta_l+\delta_k)}
 [c\,T_l]_{Q_l}.
\]

Apoi \(T_i=(R_i h_j+q_i Z_i)/\bar b\). Numitorul este chiar \(\bar b=q_i\bar c\). După folosire, măsurările celor 24 de fire ale lui \(Z_i\) sunt compensate prin aceleași forme bilineare. Se restaurează rândurile a,b. Cele opt celule terminale implementează matricea cu rânduri \((v,Xa),(a,v)\) pe cele două coloane prin două scalări cu \(v+\sqrt{X}a\) și o adunare de produs. Interpolarea și revenirea din radical dau K. [Oracolul separat](squarefree.py) verifică identitatea modulară pe coeficienți. [Testul conectat](pair_scan.py) compară explicit toate firele cu rezultatul lui.

| Familie VERIFIED | Dus T | Retur T |
|---|---:|---:|
| Deschidere și închidere | 2.556 | 2.556 |
| Pivoți pe b | 6.912 | 7.560 |
| Pivoți pe c | 6.048 | 6.888 |
| Transformările lui a,b | 11.424 | 11.424 |
| Cele două numărătoare | 5.376 | 5.376 |
| Frunză și recurență | 2.202 | 2.202 |
| Interpolare încrucișată | 6.930 | 6.930 |
| Celule terminale | 3.048 | 7.416 |
| **Total** | **44.496** | **50.352** |

Această implementare diferă de #76. Comparația relevantă cu R27 este prețul de la aceeași pereche, cu aceeași fază. Cifrele statice arhivate pentru #76 depind de alte alegeri de resurse și de optimizări ulterioare.

## 4. Completare gratuită în numărul T al sintezei

[Prima coloană din R13](../../free_width_arch_13/chair/TAPE.md) citește banda de la capăt. Când mai întâlnește o cifră nulă la începutul citirii, perechea de intrare este \((X^m,0)\), iar următoarea este \((X^{m+1},0)\). În [idle28.py](idle28.py) selectăm în schimb \((H_m,0)\) și \((H_{m+1},0)\).

Un test de zero se aplica deja bitului de vârf. Înainte și după acesta, o rețea de CX propagă valoarea acelui bit în pozițiile inferioare nenule ale lui \(H_m\). Dacă bitul avea inițial valoarea u, fiecare țintă primește u și \(u+\text{test}\). Efectul lor este doar testul. Astfel se adună întregul polinom printr-o singură operație neliniară de test. Din primul pas activ, transformarea \((B,G)\mapsto(dB+qG,B)\) propagă factorul comun H fără alte produse.

La retur folosim testul \(B\bmod q=0\) fără a transporta un bit peste împărțire. Pe ramura inactivă, numărătorul și numitorul împărțirii sunt ambele nule. Extinderea cu inversa lui zero egală cu zero reface d și permite restabilirea lui B prin testul asupra lui d. Acest argument privește numai oprirea. O cifră nulă în interiorul părții active cere logica distinctă a salturilor.

Când \(q=X^2+X+2048\) apare și în H, testul poate confunda o stare activă cu una inactivă. Am păstrat două experimente. [Primul](woven.py) înlocuiește 2048 cu 2049 numai în H. [Al doilea](conjugate.py) aplică Frobenius coeficienților de intrare și factorilor lui H înaintea coloanei, apoi radicalul tuturor celor 71 de cuvinte. Pentru \(c\in C_k\), \(c^2\ne2048\) deoarece 2464, radicalul lui 2048, este în afara tuturor mulțimilor. La scanare regăsim H inițial și \(q_*=X^2+X+2464\) în numărător. Corecția publică este \(z^{70}/(M(z)q_*(z)^{35})\). Ambele variante sunt fixe pe întregul lot.

## 5. Contraexemple cu locator fără factori multipli

[singular.py](singular.py) construiește câte o intrare pentru fiecare greutate 28–35. Fie \(\theta^2+\theta=\delta_0\) și \(D=(X+t)\prod_{l=1}^{17}(X^2+X+c_l)\), cu \(t=0\) la greutate pară și \(t=4095\) la greutate impară. Factorii reali în perechi au \(c_l=r_l^2+r_l\). Ceilalți provin din H. Coeficientul lui \(X^{34}\) este \(t+1\). Condiția \(b(\theta)=0\), după pătrare, este \(D(\theta)+(\theta+t+1)D'(\theta)=0\). Prin derivata logaritmică, aceasta este echivalentă cu

\[
 \sum_l(\delta_0+c_l)^{-1}=(\delta_0+t^2+t)^{-1}.
\]

Două perechi libere sunt suficiente în exemplele construite pentru a rezolva această ultimă egalitate. Toate punctele sunt nenule și distincte înainte de completare. Acesta este un obstacol intern al împărțirilor.

Pentru \(D_\lambda(X)=\lambda^{35}D(X/\lambda)\), rezultă \(b_\lambda(X)=\lambda^{17}b(X/\lambda)\). Un b identic nul ar face D produsul unui factor liniar și al unui pătrat de grad 34, imposibil pentru un D fără factori multipli. Deoarece gradul lui b este cel mult 16 și perechile conjugate \(\{\theta/\lambda,(\theta+1)/\lambda\}\) sunt disjuncte pentru scalări nenule distincte din corpul de bază, **cel mult opt** scalări anulează primul pivot. Testul a verificat exhaustiv cele 4.095 de scalări pentru fiecare dintre cele opt exemple. Rezultatul se limitează la prima împărțire. El nu garantează regularitatea restului și nu furnizează o comutare coerentă gratuită.

## 6. Ordinea locurilor depinde de mulțimea deja parcursă

În [orders.py](orders.py) verificăm toate cele 8! ordini ale împărțirilor din S3. Ordinea punctelor Chien rămâne fixă. Fie \(Q=X^2+X+\delta\). Pentru un pas reușit, matricea numărătoare a transformării \((a,b)\mapsto(c,e)\) este

\[
 U_Q=\begin{pmatrix}Q&Qr\\q&Q+qr\end{pmatrix},
 \qquad (c,e)^T=U_Q(a,b)^T/Q^2,\quad \det U_Q=Q^2.
\]

Pentru mulțimea S de k locuri consumate, fie \(J=\prod_{i\in S} Q_i^2\). Rândurile produsului U se află în modulul perechilor \((u,v)\) cu \(ua+vb=0\bmod J\), unde a,b sunt cele de la început. Reducerea este surjectivă pentru că a și b sunt prime între ele. Indicele modulului este idealul \((J)\) și determinantul produsului este chiar J. Rândurile lui U formează deci o bază. Dacă două ordini au reușit pe S, matricea \(VU^{-1}\) este polinomială.

Gradele celor patru intrări ale lui U sunt cel mult \((2k,2k+1\,;\,2k-1,2k)\) în ordinea rândurilor. Aceleași limite se aplică lui V. În \(V\,\mathrm{adj}(U)/J\) elementul de sub diagonală are numărătorul de grad cel mult \(4k-1\), deci se anulează. Elementele diagonale sunt constante, iar cel de sus din dreapta are grad cel mult unu. Cele două stări sunt legate prin

\[
 \widetilde a=\lambda^{-1}a+\beta b,\qquad
 \widetilde b=\lambda b,\quad \lambda\ne0,\ \deg\beta\le1.
\]

Testul de nenulitate a restului lui b nu depinde de bază. În noua bază, \(\tilde r=\lambda^{-2}r+\lambda^{-1}\beta\), exact, deoarece gradul rămâne sub doi. Astfel \(\tilde c=\lambda^{-1}c\), iar al doilea test este și el invariant. Putem memora o singură stare reușită pentru fiecare submulțime. Orice ordine care ajunge acolo are aceleași continuări admisibile.

**VERIFIED.** Pentru cele 12 exemple declarate sunt 256 de stări, 1.024 de muchii și 9.163 de verificări ale schimbării de bază pe intrări care se reunesc. Numărarea dinamică și enumerarea celor 40.320 de ordini pe muchiile calculate dau 34.440 de ordini admise simultan. Verificarea directă suplimentară de la polinoamele de intrare s-a făcut la fiecare a 503-a ordine și la trei ordini de control. [Prima ordine comună](../receipts/orders.json) a fost fixată înaintea ultimului eșantion independent. Ea schimbă între ele primele două și ultimele două locuri. M rămâne același. Reordonarea nu este un tratament universal al pivoților nuli.

## 7. Legarea optimizărilor și contractele de intrare

[max_cross](../max_cross/REPORT.md) înlocuiește proiecția lui \(Z_i\) printr-o formă liniară pe \(2m+1\) evaluări dacă \(m\ge3\), unde m este numărul locurilor rămase. Compensează semnele HMR prin formula inițială, împarte produsele la trei deflații și schimbă costul centrului și al marginilor. În [final_pair.py](final_pair.py) executăm pe aceleași fire adaptorul, noul convertor, scanarea și întoarcerea. Pe partea de intrare din [linked4.py](linked4.py) aplicăm întâi cele patru transformări din [start4.py](start4.py), apoi coloana cu factorul încorporat și radicalul. Același simulator păstrează măștile HMR până la debitarea tuturor semnelor.

[Programul inițial pe patru cifre](../../free_width_arch_14/chair/FRONT.md) ar depăși cu un qubit plafonul de 876. Am folosit varianta îngustă de împărțire pe cozi și inversa autonomă din R23 la ultimele două poziții, când există indicatorul de ocolire. Cele 6.308 T suplimentare se descompun în 2.545 la dus și 3.763 la întoarcere. Pentru verificarea de la momente am efectuat doar operațiile neliniare pe primele patru și am păstrat restul ca serie. În testul mixt, celelalte 31 de poziții conțin deja cifrele transformate. Acesta este punctul încă deschis.

În proba separată [jump_replay.py](jump_replay.py) verificăm pe același lot de 102.400 de benzi conjugate și cele trei exemple proaspete programul de la [max_jumps](../max_jumps/REPORT.md). Acesta pornește din reprezentarea tuturor blocurilor și produce o coloană cu \(X^h\). Nu îl substituim automat sintezei cu \(H_h\). Programul său de poartă testează saltul pe toată banda, cu indicatori calculați din date, fără identificarea externă a excepțiilor.
