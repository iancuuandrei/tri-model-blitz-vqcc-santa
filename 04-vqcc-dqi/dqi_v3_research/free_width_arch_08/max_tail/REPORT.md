<!-- SPDX-License-Identifier: Apache-2.0 -->
# max_tail · De la 25 direct la Chien

**Verdict · fără build.** Din A,B și ultimele 20 de momente obțin direct D,K, fără rândurile standard la 29 sau cofactorul terminal. Varianta rapidă costă **149.256 T PROJECTED** dus–întors. Datele cerute simultan au rang afin binar **1.464**, peste cele 889 de fire. Comprimarea rezolvă o singură frontieră. Recalcularea prefixului la ieșire depășește bugetul.

## VERIFIED · cuvinte

Pe 103.078 de probe am verificat toate cele 71 de cuvinte, controlul furnizat, pachetul și revenirea. **Zero diferențe.** Activez la nivel ≥m+r în piloți și ≥m la intrarea terminală. La zero păstrez (1,S) ocupat și pachetul nul.

- La 25 intră 101.272 de probe, dintre care 101.258 ponderate și 14 istorice. Se opresc 801 chiar la 25, 10.026 la 29 și în total 98.469 înainte de 35. Apar 105 salturi de doi, inclusiv 13 peste 29. Exemplul cu indicele 25.023 trece de la 28 la 30. La 29 mai are două poziții din cât de calculat.
- La 29 intră separat 88.732 de probe. Am comparat D,N și am refolosit aceeași conversie D,K și inversa ei pe ieșirile identice. Cele 664 de probe dirijate originale sunt inactive la ambele intrări. Am completat coloanele inactive cu referința exclusiv pentru verificarea [amprentelor rundei 06](../../free_width_arch_06/receipts/involution.json).
- Pe alte 55 de intrări RS cu pas final de 1…10, inclusiv 24 de salturi strict peste 29, am verificat și ponderile la rădăcini. Pentru locatorul P de grad k și un polinom a de grad i am pus \(w_x=1/(P'(x)a(x))\). Astfel \(aN\bmod P=1\). Testul verifică saltul k−i prin recurența independentă.

## Comprimarea de la 29

În \(X=1/z\), matricea prefixului \((A,B;V,H)\) are determinant 1. Din A,B extrag câturile euclidiene. Aplicând apoi \(f_2,\ldots,f_m\) asupra coloanei (1,0) obțin V,H. Tarifez recuperarea. În z calculez

    δ = [V/A]_(2m,2r) folosind (VA)(1/A)²
    x = T + δ,    e = A x,    c = 1/A + z² B x     mod z^(2r).

Aici c este al doilea reziduu. La saltul h avem \(e=z^{h-1}u,\ f=c/u\bmod z^{h+1}\) și \((e',c')=((c+fu)/z^{h+1},u)\). Înregistrez h−1 zerouri și h+1 coeficienți ai lui f. La oprire continui cu zerouri.

**Zece perechi fixe.** Lungimile sunt 20,18,…,2. Schimbul de reziduuri cade numai la sfârșitul perechii. Consum două zerouri, un zero urmat de L sau doi coeficienți L,M. Cu \(a=1/e_0\) sau \(1/e_1\) după primul zero și \(1/0=0\) în aritmetica mascată, \(L=c_0a,\ M=(c_1+L e_1)a\). Anulez M după primul zero. După deplasarea lui c, coada primește \(L e[2:]+M e[1:-1]\). Toate înregistrările coincid cu versiunea poziție cu poziție.

După opt poziții înlocuiesc seriile de 12 cu raportul g=e/c, respectiv g=c/e în cursul împărțirii. Orientarea rezultă din primele opt poziții scrise. Fixez numitorul la 1 și continui. La inversarea simbolică a unei poziții, din raportul următor b refac g prin \(zb\) la un zero de căutare, \(1/(f_0+zb)\) la primul coeficient și \(f_j+zb\) la următorii. La intrare \(x=g/(A²+z²ABg)\).

Pe primele 2.048 de traiectorii cu 35 de pași unitari, păstrând A,B și pachetul, rangul afin binar este 864 la intrare, 1.104 cu δ, 1.008 cu primele opt poziții și ambele reziduuri, **864 cu raportul**. În ultimul caz rămân 24 de biți curați la frontieră. Orice citire afină simultană din 889 de fire are rang cel mult 889. Martorul permite încă un calcul succesiv sau neliniar.

## Ieșirea directă și returul

Pornesc în X cu \((U,W)=(F_k,0)\), apoi aplic invers pașii locali \((U,W)\leftarrow(fU+W,U)\). Identific k din înregistrare. La poziția j cu salt h, gradul lui U este cel mult r−j−h înaintea produsului. Aceleași r−j+1 puncte de interpolare ajung pentru orice h. Obțin 11+10 poziții la 25, inclusiv la oprire.

    D = A U + B W,     N = V U + H W.

Aceste patru produse costă 138 M. A,B,V,H,U,W și pachetul au împreună rang 1.464. Alternativ consum A,B prin noi împărțiri, aplicând fiecare cât asupra lui U,W. Cele două perechi ocupă împreună 72 de poziții, plus pachetul și controlul. Rangul la începutul acestei faze este 876. Am verificat ambele metode pe toate intrările active.

Numai la ieșirea completată fără rădăcini multiple scriu \(Y=X^2,\ D=E(Y)+X O(Y),\ N=N_0(Y)+X N_1(Y)\). Avem \(O=D'\) și \(\gcd(E,O)=1\). Adaptez [proiecțiile Hankel S3](../../free_width_arch_01/astra_s3/REPORT.md) fără factor public în K. Cu \(R=E^{-1}\bmod O\), fie \(v_i\) primele 17 puteri negative din \(N_iR/O\). Ajung 34 de poziții comune din R/O.

    J_i = [O v_i]₊,  T_i = [E v_i]₊ + [N_i/O]₊
    E J_i + O T_i = N_i
    K = T_0 + Y J_1 + X (T_1 + J_0).

Rezultă \(D'K=N+D(J_0+XJ_1)\). Termenul \([N_0/O]_+\) este constant. Pentru R folosesc sloturi fixe i=17,…,2. Dacă resturile a,b au grade cel mult i și \(t<i\), aliniez b cu \(X^{i-1-t}\). Elimin puterea i a lui a. Numai la t=i−1 elimin și puterea următoare și schimb resturile. Actualizez identic coeficienții Bézout. La t=0 păstrez rezultatul până la scalarea finală. Am observat 405 intrări cu salturi în această etapă.

**Retur.** Exclusiv din D,K obțin \(N=D'K\bmod D\), apoi \(T=[N_z/D_z]_{2m,2r}\) cu gradele declarate 34 și 35. Primele m împărțiri euclidiene ale lui D,N dau \(f_1,\dots,f_m\), din care refac A,B. Factorul F rămâne în resturi. Nu cer k. În piloți desfac r pași din D,Q. Prin determinant, cu W local necompletat am \(T=\delta+W/(A D)\bmod z^{2r}\).

## PROJECTED · același tarif

Bugetez 42 T/M, 69 T pentru formarea inversei scalare, 39 T pentru închiderea pachetului. Pătratul și operațiile binare liniare fixe sunt gratuite. Piloții exclud doar deschiderea și închiderea artificială de la intrare. Nu scad nimic la opriri.

Pentru s ieșiri consecutive ale unui produs de lungimi p,q aleg minimul dintre termenii direcți, p+q−1 și \(\min(p,q)+s-1\) prin interpolare transpusă. Împărțirea liniară de grad i cere în model 3 M și o inversă pentru cap, apoi i−1 M prin interpolarea produsului cu termen constant cunoscut. Pentru \(J=a J^2\) formez numai jumătatea nouă pe două parități.

| Traseu | M + I | Dus T | Retur T | Total T | Prag strict pentru rânduri |
|---|---:|---:|---:|---:|---:|
| 9→13 | 550 + 25 | 12.402 | 12.501 | 24.903 | 14.184 |
| 17→21 | 1.188 + 41 | 26.352 | 26.451 | 52.803 | 19.368 |
| 25→29 | 2.082 + 57 | 45.678 | 45.777 | 91.455 | 24.552 |
| 29→35, rânduri | 2.866 + 69 | 62.598 | 62.613 | 125.211 | 41.688 |
| 25→35, rânduri | 2.815 + 69 | 61.842 | 61.227 | 123.069 | 66.240 |
| 29→D,K | 3.665 + 83 | 91.323 | 68.373 | 159.696 | — |
| 25→D,K direct | 3.423 + 79 | 87.375 | 61.881 | **149.256** | — |
| Cu raport la 29 | 3.468 + 80 | 89.334 | 61.881 | 151.215 | — |
| Cu raport și recalcularea câturilor | 4.301 + 104 | 125.976 | 61.881 | 187.857 | — |

Compar pe domeniul activ comun. Cu rânduri obișnuite, 25→29 și 29→35 costă împreună 216.666 T, față de 123.069 T cu blocul unic. Pentru D,K, modulele separate ar costa 251.151 T față de 149.256 T la fuziune. Ruta separată cere o cale suplimentară pentru cazurile care nu ajung la 29.

La 285 B cu Chien păstrat, din plafonul de 258.750,425 T scad 89.470 T în exteriorul blocului, adică 148.858−59.280−108. Mut cei 108 T de închidere globală la capăt o singură dată. Cu minimul de 6.144 T pentru granițele anterioare separate, varianta directă lasă 13.880,425 T, iar după compresie 11.921,425 T. **Recalcularea depășește plafonul cu 24.720,575 T**, sau 18.576,575 T dacă renunț la minim.

Lipsesc implementarea reversibilă în 889 Q, curățarea temporarelor și a scării, controalele, ruta anterioară, completarea, măștile Chien, semnele HMR și faza. Păstrez #76 la 306,231705418 B CERTIFIED. **build=false, net_saving=null**.

Reproducere cu prefixul din BRIEF și `python -I -B ..\guard.py check.py`. [Cod](check.py) · [Rezultate](receipt.json) · [Predare](handoff.json)
