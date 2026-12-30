<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 scalar cu schimbarea bazei între pași

**Verdict.** Mai multe împărțiri se comprimă într-un schimb și trei produse pe punct pentru numitor și ambele rânduri. Pentru două ceasuri, formarea explicită a celor trei factori consumă deja economia în modelul pe cuvinte. Nu recomand integrarea acestei variante.

## VERIFIED pe cuvinte

Cu orientarea originală #76, au trecut 102.400/102.400 probe ponderate, 14/14 istorice și 590/664 dirijate. Celelalte 74 au eșuat în S1. Am inclus toate cele 409 salturi duble ponderate și cele 320 de intrări dirijate cu salt maxim 3–13. Alte 408 teste sintetice acoperă 51 de tipare, până la saltul 17. Am verificat D′K=N modulo D, identitatea adjunctei, restituirea din D,K și amprentele R32 pentru D,N,K și seriile Y. Factorul public suplimentar al #76 dispare din K și din divizorul scanării. Câștigul 1/(x U₇₆(x)) trece pe toate cele 4.095×12 valori de bază.

### Ce rămâne între două cadre

Grupez k grade din n, fără să tai un salt. Păstrez cele patru polinoame evaluate în m=n−k puncte publice 0,…,m−1. Câturile cer cel mult 2k coeficienți superiori pe numitor și k pe rând. După o cădere de g grade păstrez cel mult 2(k−g) și k−g. La ieșire sunt suficiente evaluările și conducătorul noului deîmpărțit. La retur refac prin recurență vârfurile de lungime k+1 și k, apoi interpolez.

Într-un punct, o împărțire dă (A,C,J) → (C,A+qC,J+fC), cu J,f vectori de lungime doi. Pe mai multe împărțiri obțin (aA+bC,cA+dC,J+lA+eC), ad+bc=1. În coordonatele curente scriu

    A=X/t+sY, C=tY, J=W+rY.
    z=d/c, u=ts+t²z, p=r+t(e+lz).
    X′=Y, Y′=X+uY, W′=W+pY.
    t′=c/t, s′=a/t, r′=l/t.

Substituția dă transferul prin ad+bc=1. În test schimb baza după fiecare pereche de împărțiri și după ultima împărțire rămasă singură. Dacă c=0, schimb liniile numitorului și permut coloanele la următoarea intrare. Am observat 1.010 schimburi în 6.653.156 de cadre punctuale ponderate și 70 în 27.400 dirijate. Omiterea lui rY la ieșire schimbă 6.026 de valori ponderate. Am comparat și cu închiderea directă prin trei forfecări cu factorii (d+1)/c, c, (a+1)/c și patru produse lA,eC.

Pentru adjunctă, fie H blocul celor k coeficienți superiori ai coloanelor X^j Cᵢ ale cifrelor, E evaluările lor și V matricea Vandermonde pe m puncte. Pentru partea joasă y și cifrele centrale z, partea de sus este

    λ = V⁻ᵀ y
    y_sus = H⁻ᵀ(z + Eᵀ λ) + V_susᵀ λ.

Ultimul termen elimină contribuția gradelor m,…,n−1 din interpolare. În baza mobilă, coeficienții aferenți lui l,e în Eᵀ λ sunt λ(Y′/t+tzY), λtY, înainte de anularea permutării. Diagonala centrală folosește blocul (qᵢ₊ⱼ₊₁) și la salturi.

## VERIFIED pentru rang, PROJECTED pentru cost

La prima comprimare t=1, s=r=0. Impunerea ieșirii în forma de mai sus forțează u=d/c și p=e+lu. Pe eșantionul extins de 5.120 de intrări ponderate regulate fără poli, rangul binar suplimentar este exact 36m pentru toate cele 120 de ferestre cu k≥2. Permit gratuit toate formele afine ale D,N,K,Y, cifrelor înainte și după centru, câturilor, conducătorilor și stărilor de la ambele capete. Filtrul fără poli este exclusiv pentru rang. O ieșire neliniară de 12 biți adaugă cel mult 12 dimensiuni. Pentru k=2, cel puțin 3m rezultate noi plus 3m produse pe date egalează cele 6m produse directe, înainte de ieșire.

Pentru a închide un panou folosesc varianta mai scurtă cu șapte produse pe punct. În cele 105 ferestre cu k≥3 rangul factorilor expliciți este 12(2m+min(k,m)) pentru numitor și încă 24(min(k−1,m)+min(k,m)) pentru rânduri. La 17→10 rezultă 324+312=636 biți.

Programul minimizează costul pe partiții regulate ale gradului 17. Păstrează 35.592 T din R32 pentru intrare, scalări și triunghi. Scoate 49.796 T pentru control, inversări, transfer de marcaje și centru. Taxează produsele pe date cu 42 T în toate cele patru treceri. Pe fiecare trecere, vârfurile celor două rânduri cer k(k−1) produse. Pentru numitor, la pasul i plătesc convoluția mediană pe min(n−i,2(k−i)) termeni la coborâre și min(n−i,k−1) la urcare. Plătesc lungimea plus unu pentru fiecare fereastră nevidă, exceptând coada totală de un termen. La k=2 permit gruparea R32 a rândurilor.

* Cu formarea factorilor gratuită rezultă **80.952 T** pe partiția testată 7+5+1+1+1+1+1.
* La refacerea factorilor doar în cele două treceri directe, scad câte 24 de biți pentru eventuale valori păstrate. Un T pe bit independent rămas duce la **82.920 T**, peste plafonul de 82.307,69 T.
* Cu 42 T pe rezultat de 12 biți ies **87.588 T**. Dacă refac și factorii numitorului în cele două treceri transpuse, ies **90.360 T**.

Aceste prețuri presupun interfața explicită între formarea factorilor și produsele pe date. Pregătirea adjunctei, selecția și ștergerea sunt gratuite în modelul optimist. Rezultatul nu limitează o fuziune binară sau transportul peste interpolări. Cele 71 de cuvinte și 13 fire externe ocupă 865 Q. Adăugarea simultană a t,s,r și a schimbului în zece puncte ar duce la 1.355 Q. Recomputația și plata semnelor HMR rămân neimplementate. Fără circuit, scor nou sau economie netă.

Surse locale Apache-2.0. Date R06, aritmetică și run_76_batch din R30 neon_bridge, identități R09 DUAL și R10 SOLVER, intercalare, tarife și amprente R32 chair, verificarea câștigului după R32 max_euclid. Atribuirile #76 sunt păstrate în source76/NOTICE și s3_scalar_01/NOTICE. Baza mobilă, testul de rang și calculul acestor panouri sunt proprii.
