<!-- SPDX-License-Identifier: Apache-2.0 -->
# max_width · Un singur control pentru patru grade

**VERIFIED.** La portul E am implementat pe porți toate cele zece tranziții posibile, în ambele sensuri, la **889 Q**. Între pași rămân cele 71 de cuvinte, bitul c și pachetul p, în total 865 Q. Rămân liberi 24 de qubiți. Niciun bit separat de istoric nu trece în pasul următor. Costul depășește toate pragurile chiar înainte de conversia T ↔ E.

| Fereastră | Pași unitari | Detectare opriri | Salturi cu rutare | T dus + întors | Prag strict |
|---|---:|---:|---:|---:|---:|
| 9→13 | 13.752 | 696 | 43.068 | **57.516** | <14.184 |
| 17→21 | 16.440 | 696 | 49.020 | **66.156** | <19.368 |
| 25→29 | 19.128 | 696 | 54.972 | **74.796** | <24.552 |

Am exclus doar 69+39 T pentru pachetul de test de la intrare. Programul execută toate ramurile în ordine fixă. Cele șase salturi includ selecția, aritmetica, permutarea fizică pe firele rows35, schimbarea pachetului și curățarea. Pragurile includ minimul separat din BRIEF.

## Cum se șterg controalele

La frontiera k, c=1 înseamnă că gradul k a fost atins și p=1/D₀. În repaus c=p=0. Intrarea dezactivată (1,S) are cuvântul fizic 0 egal cu 1. La gradul i calculez z=c[E₀=0] și adun z/D₀ în p. Pe z mut cei trei biți inferiori ai cuvântului 0 în pivotul nul E₀ și scriu codul i−m+2 în locul eliberat. După c⊕=z șterg z folosind [c=0 și codul respectiv]. La retur, după inversarea pasului unitar, refac z din cod, restaurez E₀ și p și șterg z cu c[E₀=0]. Cele patru opriri și intrarea dezactivată cer trei biți dacă eticheta este singurul discriminant al acestor cinci clase.

La fiecare k execut întâi pasul unitar, apoi h=2…k−m în ordine crescătoare. Din starea etichetată cu i=k−h plec dacă E[h−1]≠0. Coeficienții anteriori sunt logic zero conform testelor deja făcute. Un bit temporar preia predicatul. Șterg vechiul c cu [p≠0], mut predicatul în c și desfac eticheta înaintea saltului. Pachetul succeselor anterioare rămâne protejat.

După salt adaug c/D₀ în p. Ramurile reunite au indicatorul t=[p≠0]. Pentru un salt j avem Q=z^(j−1)A și A₀≠0. Dintre succesele de până acum, exact noul salt are primii h−1 coeficienți ai lui Q nuli. Șterg c cu t[Q[:h−1]=0] și îl înlocuiesc cu t. Inversa desface reuniunile în ordine descrescătoare, exclusiv din ieșire.

## Aritmetica și granița fizică

Pentru salt scriu E=z^(h−1)(U+z^(h+1)Y), cu U de lungime h+1. Involuția w=1/U mod z^(h+1) folosește w=U w² la această precizie. După scalarea Uᵢ/U₀² și schimbul pivotului, plătesc semnele HMR ale vechilor Uᵢ din U₀ mascat și valorile scalate. Transform temporar w în f=w/A, acumulez produsul median în B și readuc w. Dacă D=w+z^(h+1)Bnou, coada devine (D Y + Bnou U + [wU] de la h+1)/A, trunchiată la lungimea cozii. Suprapunerea folosește w/w₀=(1,J,K,L) și U/U₀=(1,J,K+J²,L+J³), trunchiate după h. La h=4 coada e vidă.

**Pe cuvinte**, în X=1/z, calculez R=X^(2m)/rev(B) mod rev(A) prin Euclid extins inițializat cu X^(2m) mod rev(A). Dacă P=rev_(m−1)(R), atunci E=A T+P mod z⁸. Într-adevăr, rev(V)·rev(B)=1 mod rev(A), iar partea cu puteri nepozitive a lui X^(2m+1) rev(V)/rev(A) este P/A. Algoritmul folosește doar A,B,T. Inversa rezolvă A T=E+P după întoarcerea porților. Porțile, HMR și Q pentru conversie rămân necunoscute.

## Probe

| Fereastră | Active cu c fix | Ajung la m | Ajung la m+4 din m | Opriri definitive | Așteaptă peste limită | Salturi h=2 / 3 / 4 |
|---|---:|---:|---:|---:|---:|---:|
| 9→13 | 102.104 | 102.565 | 102.487 | 40 | 38 | 79 / 8 / 1 |
| 17→21 | 101.880 | 102.674 | 102.531 | 80 | 63 | 81 / 7 / 2 |
| 25→29 | 88.732 | 102.133 | 89.477 | 12.643 | 13 | 68 / 6 / 0 |

Fiecare fereastră are 103.078 de probe reale. La c=[level≥m+4] verific inclusiv identitatea pe (1,S). Pentru opriri și salturi bitul furnizat indică atingerea gradului m, inclusiv după salturi anterioare. Unde diferă, testez și copia dezactivată în aceeași simulare. Numai referința clasifică opririle definitive după reziduul complet. Circuitul păstrează gradul fără să citească sufixul.

Verific cele 71 de cuvinte, c și p la fiecare grad în ambele sensuri, faza, fiecare semn HMR și toate auxiliarele. **Zero erori** pe 4.849.407.588 de perechi semn–intrare din loturile originale, 5.106.193.636 cu duplicările și câte 256 de probe sintetice pe fereastră. Probele sintetice acoperă toate cele 16 succesiuni de pași și opriri, inclusiv 25→29 direct.

## PROJECTED · De ce nu aș extinde direct această rutare

Dacă păstrăm subtotalul regulat de 148.858 T și adăugăm separat acest mecanism pe 9→35, există 26 de teste de oprire și 325 de salturi distincte cu h≥2. Pentru 26 de grade suspendate și intrarea dezactivată presupun o etichetă unică de b=5 biți și aceleași primitive fără fuziune. Pe sens, oprirea costă 12+69+2b=91 T. Saltul cere cel puțin (2b+12)+11+b+69+11+12=130 T pentru selecție, două teste de p, desfacerea etichetei, actualizarea pachetului și primul test de Q.

Permutarea explicită actuală mai cere cel puțin trei schimburi controlate de câte 12 T. Pentru h=2, E₁,E₂,E₃,A₀ formează un ciclu de patru. Pentru h≥3, D₀,D₁,Q₀,Q₁ pleacă din E[h−1],E[h],E₀,E₁. Toate se mută și primele două destinații E[2h−2],E[2h−1] sunt în afara acestor patru poziții. Cel puțin șase poziții se mișcă.

Rezultă **2×(26×91+325×166)=112.632 T** numai pentru aceste operații, peste cei 109.892,425 T disponibili la 285 B chiar fără minimul separat. Limita privește strict enumerarea fizică descrisă. O implementare cu aritmetică sau rutare comună poate evita ipotezele.

Lipsesc selecția inițială, porțile T ↔ E, continuarea peste limitele brute, salturile mai lungi și ieșirea completă. Lățimea globală este necunoscută. Arhiva #76 rămâne la 306,231705418 B. **build=false, net_saving=null**.

Reproducere din acest director cu mediul din BRIEF și `python -I -B ..\guard.py check.py`. Rezultatele pe ferestre se află în [receipt.json](receipt.json) și [handoff.json](handoff.json).
