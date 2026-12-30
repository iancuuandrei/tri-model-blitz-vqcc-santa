<!-- SPDX-License-Identifier: Apache-2.0 -->
# #76 S1 · Un scalar între cele 17 locuri

**Verdict.** Norma de 12 biți poate înlocui transportul de 24 biți între grupuri și permite intrarea în terminal la **852 Q**. Resping cele două realizări studiate pentru întregul S1. Varianta afină cere **888 Q**. Varianta compactă cu produse bilineare separate cere cel puțin **123.284 T statice** față de **115.184 + 5.000 = 120.184 T** admise. Limita privește această familie. O factorizare comună a transportului și a corecției rămâne deschisă.

## VERIFIED · Coordonate și retur

În K/F din #76, cu θ²=θ+2048, bara înseamnă conjugare peste F. Proiectez tripletul (n,d,e) modulo înmulțirea comună cu o unitate de normă 1. Păstrez șase cuvinte F

    A=N(n), D=N(d), B=d·bar(n), C=e·bar(n) dacă n≠0, altfel C=e·bar(d).

Când n și d sunt nenule, N(B)=AD. Tripletul este determinat până la unitatea de normă 1 și când una dintre coordonate se anulează. Grupul începe cu scalarul l≠0, valoarea Y și corecția G din geometria #76. Atunci D=l, A=lN(Y), B=l·bar(Y), C=BG pentru Y≠0 și lG la zero. Returul dă l=D, Y=bar(B)/D și G=C/B sau C/D la B=0.

Pentru semipasul fizic n′=(d+pn)/k, d′=n, e′=(e+tn)/u, folosesc exact coeficienții din geometria inițială, cu u=1 pe A și u=k pe B.

    A′=(D+Tr(p·bar(B))+N(p)A)/k²,  D′=A,  B′=bar(B+pA)/k
    C′=(C+tA)B′/(uA)                     dacă AA′≠0
    C′=C/(ku) dacă A=0,  C′=(C+tA)/u dacă A′=0.

Inversa folosește A=D′, B=k·bar(B′)+pA, apoi D din prima egalitate. Pe ramura regulată C=uC′·bar(B′)/A′+tA, deoarece N(B′)=AA′. Cele două ramuri la zero se inversează direct. Testul local compară în ambele sensuri cele 256 de semipășiri cu tripletul complet pe 65.536 de cazuri, inclusiv anulări forțate.

La ieșire f=[A=0] selectează a=A sau D. Pentru f activ, B=0 și C are deja ancora d. Rezultă PA=B/a la rădăcina locului, x=C/a+√PA₁, PB=inv0(x)² și l′=1/a. Aleg același scalar inversat la fiecare grup, inclusiv primul și ultimul. Este o convenție diferită de resetările și ultimul pivot direct din sursă. Terminalul secvențial primește λ=l′, fără celălalt semiregistru sau bit de alegere. Simulez ambele treceri terminale, sinteza fizic scalată, cele 33 de închideri, transferul de la slotul 17 și permutările inverse. Egalitatea cu (D,N) din R30 se verifică până la același factor nenul, care se simplifică în N/(U·D′). U și câștigul public rămân identice.

## VERIFIED · Lățime și cost

- **Celula izolată de normalizare.** Cu 792 Q exteriori, intrarea are 864 Q. După măsurarea lui D și f rămân 852 Q. Dusul costă 445 T și poartă 97 măști până la retur. La retur E=f este furnizat pe portul de 853 Q. Cum f implică PA=0, un schimb controlat între l′ și PA₀, urmat de testarea lui l′ la zero, eliberează E. Inversa de 24 Q încape la 876 Q. Desfac parcarea, apoi formez W=N(PA)⊕f folosind chiar E ca bit inferior și 11 ajutoare. Produsul aW recuperează D inițial. Refac E printr-o proiecție de 12 T și A prin A←a⊕fD. La A=0 și PA=0 plata lui B/A este exactă prin inv0. Returul costă 878 T. Toate cele 465 de măști sunt plătite. Cele trei teste negative detectează parcarea omisă, semnul reciprocului și semnul lui D.
- **Predarea lui E.** După refacerea celulei, bitul precedent este [A=0 și PB_precedent=0]. Șase conjuncții pe câte șase fire și una finală costă 35 T. Fazele celor șase rezultate măsurate adaugă 24 T statice condiționate. Vârful este 875 Q și ieșirea are 865 Q. Aceste 59 T sunt separate de cele 1.323 T ale celulei.
- **Familia afină.** La tăietura dinaintea ultimului cap PB, consider două continuări independente p=1 și p=2. Cer aceeași stare înainte de citirea lui p și citire afină binară a (A′,B′,e′·bar(n′)) pentru p fix. Cele două B′ dau A,B, iar A′ dă D. Ultimele ieșiri, după eliminarea termenilor cunoscuți în t, dau atât e·bar(n), cât și e·bar(d). Rangul binar comun măsurat este 96, inclusiv după eliminarea constantei și a celor 768 biți exteriori variabili, la locurile 4, 8, 12, 16 pe câte 2.048 stări. Capul citit mai ocupă 24 Q. Rezultă 792+96=888 Q. Aceste continuări sunt teste ale interfeței, nu afirmații despre frecvențele cuvintelor RS.
- **Familia compactă.** Rămân 12 ajutoare la 864 Q, sau 11 cu E viu. Produsul nativ pentru C cere 24, deci lipsesc 12 sau 13 Q. Pentru p=i+jθ execut cinci produse F în ordine, D⊕=jB₀, B₁⊕=jA, D⊕=iB₁, B₀⊕=iA, D⊕=(i²+2048j²)A. Blocul are exact 210 T pe sens și zero ajutoare, inclusiv la inversare. Numărând numai acest bloc și produsul K de 99 T, depășesc bugetul la apelul 389 din 392 cu 120.201 T. Am oprit estimarea acolo.

O limită independentă pentru produse **separate, bilineare, pe domeniul întreg** folosește codul binar al măștilor de ieșire. Pentru k ieșiri și rang cel puțin d al oricărei combinații nenule, un tensor cu r termeni dă un cod [r,k,≥d]. Testul Hamming după puncturare și recurența codului rezidual dau 32 pentru F, 69 pentru K și 46 pentru scalarea K cu F. Ignor primele patru semipășiri ale fiecărui grup. Rămân 182 de tip A și 210 de tip B în ambele sensuri. Cele cinci produse, tA, produsul K și scalarea finală cer cel puțin 182×(6×32+69+46)+210×(5×32+69+2×46)=123.284 T. Lipsesc încă inversele scalare, testele, normalizările și toate plățile. Nu extind limita la tensori fuzionați.

## VERIFIED · Probe și excepții

Am rulat în orientarea originală 102.400 de rânduri ponderate, 14 istorice și 664 dirijate. Algoritmul folosește numai cele 70 de momente. Cu testul de coadă de la slotul 1 și permutările de retur până la 1, toate cele 103.078 de intrări revin exact. Perechea este proporțională pe cele 103.004 reușite ale referinței. Am verificat identitatea polinomială completă, gradul și domeniul pivoților S3. Pe cele 678 de rânduri mici am verificat și toate cele 4.095 de puncte nenule. Celula fizică de la locul 16 a trecut pe toate rândurile, cu 47.931.270 perechi mască–rând și fără datorii finale.

Pe cele 664 de probe dirijate, referința respinge două intrări nule și 72 cu grade impare până la 15. Alte 63 cu grade pare 2–14 trec înainte, dar modelul cu permutări oprite la slotul 15 lasă un cap la 15 în locul slotului de grad minus unu. Extinderea doar a testelor lasă aceste 63 de erori, doar a permutărilor lasă 72, iar împreună dau zero. Cele două intrări nule trec numeric cu inv0, în afara ipotezei regulate Y₀≠0.

## PROJECTED · Limite și proveniență

Fără build, scor nou sau economie netă. Au fost simulate pe porți doar celula, predarea bitului și blocul de cinci produse. Traseul complet este verificat la nivel de cuvinte. Nu revendic un circuit global la 876 Q sau o dovadă pentru orice sindrom. În aval, estimarea 852+24 presupune retargetările din R28. Costurile și lățimile de aici nu se adună la economiile altei arhitecturi.

Apache-2.0. Syed Asad Ali și echipa #76 pentru geometrie, capete, terminal și sinteză. R30 neon_bridge pentru run_76_batch, aritmetică, tensori și simularea măștilor. R28 neon_places și s3_chien_s2_council_01/neon_width pentru duratele de viață. source76/service_bound.py pentru testul elementar de coduri. Scriptul local implementează proiecția, inversa, tăietura de rang și celulele descrise. Reproducerea folosește exclusiv comanda autorizată din BRIEF.md.
