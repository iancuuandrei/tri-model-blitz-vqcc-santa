<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_fuse · D8 în calculul pivotului pentru D9

**Verdict · fără build.** Am fuzionat corecția cu primele trei cuvinte ale lui Q = D8. În modelul biliniar de mai jos, partea celor doi pivoți are cost exact **36 M la dus și 39 M la întors**. Calculul contribuțiilor mai vechi adaugă 109 M pe sens în prototip. Totalul de **293 M și 17 inversări** depășește ținta de 6.120 T chiar înainte de tariful inversărilor. M ca unitate de cost înseamnă un produs variabil în GF(4096).

## Identitatea

Scriu \(a_i(X)=X^iD_i(1/X)\), \(k_i=D_i[0]\), \(f_i=(L_i,M_i)\), cu \(L_i=k_i/k_{i-1}\). Fie \(k=A_0\), \(f=f_8=(L,M)\), \(g=f_9=(N,P)\). Perechile se citesc în ordinea coeficienților în z. Notez \(T_l=(S_{14},S_{15})\), \(T_h=(S_{16},S_{17})\).

Pentru funcționala \(F(X^j)=S_j\), relația de pivot dă
\[
(F(a_{i-1}^2),F(Xa_{i-1}^2))
=[D_{i-1}^2 S]_{2i-2,2}=D_{i-1}/D_i\bmod z^2=f_i/L_i^2.
\]
Într-un pătrat sumele se separă. Dezvolt \(k X^7=a_7+\sum_{i=1}^7 L_i U_i a_{i-1}\), cu \(p=U_7=A_1/k\). Pentru \(i\le6\), coeficienții corespunzători din \(k X^8\) sunt \(L_i W_i\), unde \(W_i=(U_{i-1}+M_i U_i+U_{i+1})/L_i\), \(U_0=0\). Rezultă direct din recurența în X.

Calculul pe datele vii pornește cu \(r_7=A[1:]\). La coborâre, \(U_i=r_i[0]/k_i\), \(t_i=r_i[0]/k_{i-1}\), \(r_{i-1}=r_i[1:]+t_iD_{i-1}[1:]\). Câturile din primele două cuvinte refac rândurile. Folosesc cele trei produse de matrice 2×2 în câte șapte înmulțiri pentru
\[
(C_l,C_h)=\sum_{i=1}^6 f_i (U_i^2,W_i^2),\qquad
K=k^2T_l+C_l,\quad V=k^2T_h+C_h .
\]
În cod, H grupează \(C_l,C_h\). V de aici este o pereche locală. Nu folosesc numărătorul vechi sau momentele consumate.

**Pasul comun.** Polinomul \(Q_0 X^8+Q_1 X^7+a_8\) are grad cel mult șase. În baza \(L_i a_{i-1}\), coordonata 7 este \(s=Q_2/k\), iar celelalte șase sunt \(L W_i+t U_i\), cu \(t=Q_1/k\). Aplicând F pătratelor și pătratelor înmulțite cu X obțin, în ordinea execuției,

    Y = K + p² f₇                 f = (1/Y₀, Y₁/Y₀²)
    Q = f A + z² B                (L,t,s) = (Q₀,Q₁,Q₂)/k
    Z = L² V + t² K + s² f₇      g = (1/Z₀, Z₁/Z₀²)
    D = g Q + z² A

La întoarcere împart D prin Q, apoi Q prin A. Produsele \(h=NQ_1,\ \ell=LA_1\) determină pantele, sunt punctele zero pentru interpolarea cozilor și dau chiar \(y=h/D_0,\ p=\ell/Q_0\). Cu \(J=k/Q_0,\ x=k/D_0,\ z'=Q_2/Q_0\),

    Y = (J, J² M)                 K = Y + p² f₇
    V = x² g + y² K + z'² f₇     (T_l,T_h) = ((K,V) + (C_l,C_h))/k²

Nicio împărțire nu folosește A₇. Codul verifică separat cele două dezvoltări, prin reducerea simultană a cozilor A[1:] și Q[2:].

## Ce pot împărți produsele celor două rânduri

Am testat o factorizare comună pe primele 5.632 de cazuri ponderate active. Fiecare produs înmulțește o formă liniară din lista stângă cu una din lista dreaptă. Fiecare rezultat cerut admite o combinație liniară peste corp a produselor plus o funcție afină binară a bazei gratuite. Rădăcinile pătrate fixează coordonatele, componentă cu componentă. Semnalele dependente pot intra în produse chiar dacă ordinea nu ar fi realizabilă. Prototipul le produce în ordine.

- **Dus.** Baza cuprinde portul de intrare, C, \(f_7,L,N\). Stânga conține \(L,M,N,P,p,t,s,k,1/k\). Dreapta conține \(A,Q,\sqrt{T},\sqrt V,\sqrt K,\sqrt{f_7},\sqrt{Y_1},\sqrt{Z_1}\). Cer 28 de cuvinte \(Q,D,p,t,s,\sqrt M,\sqrt P,\sqrt K,\sqrt V\), plus \(p\sqrt{f_7}\) și \(\sqrt Z\).
- **Întors.** Baza cuprinde portul de ieșire, C, \(f_7,1/Q_0,1/k\). Stânga conține \(L,M,N,P,p,x,y,z',1/k,1/Q_0,1/D_0,J\). Dreapta conține \(A,Q,D[0:2],h,\ell,\sqrt M,\sqrt g,\sqrt K,\sqrt{f_7},\sqrt V,\sqrt C\). Cer 31 de cuvinte \(A,B,f,g,h,\ell,p,J,x,y,z',\sqrt{Y_1},\sqrt T\), plus \(p\sqrt{f_7}\) și \(\sqrt V\).

Primele 28 și 31 de cuvinte adaugă 336, respectiv 372 de dimensiuni binare. În ambele sensuri rămân independente încă 14 cuvinte, inclusiv față de **toate celelalte** produse încrucișate. Sunt cele două din \(p\sqrt{f_7}\) și cele 12 din triunghiul inferior cu diagonala inclusă al tabelului de blocuri
\[
(L,t,s)^\top(\sqrt V,\sqrt K,\sqrt{f_7})
\quad\text{sau}\quad
(x,y,z')^\top(\sqrt g,\sqrt K,\sqrt{f_7}).
\]
Așadar coeficienții lor sunt fixați chiar pe traiectoriile valide. Rangurile finale sunt 3.925 și 5.461.

Elimin 28+2, respectiv 31+2 produse din ultima pereche de rezultate prin combinarea cu ieșirile anterioare, independente. Așez coeficienții rămași într-o matrice 6×6 cu liniile indexate de scalarul stâng și componenta rezultatului, coloanele de cuvântul drept. Blocurile de sub diagonală sunt nule și diagonala este formată din trei identități 2×2. Fiecare produs are rang cel mult unu. Mai trebuie șase produse. Programul atinge ambele limite prin interpolare și formulele de mai sus. Produsul pentru p este inclus o singură dată. Acest rezultat privește exact listele și citirile indicate.

## Obstrucție pentru calculul trecutului

Separat, admit orice operații afine binare și acord toate inversele \(1/k_i,1/L_i\) pentru i=1…9. Fiecare produs de corp adaugă cel mult 12 dimensiuni. În ambele sensuri rangul binar crește de la 1.057 la 2.317 pentru cele 105 cuvinte urmărite chiar dacă apar la momente diferite. Fiecare submulțime păstrează rangul integral. Cerând cele 19 cuvinte de destinație, D1…D5 și \(f_2,\ldots,f_9\), obțin deja 55. Două continuări independente ale argumentului dau următoarele limite.

| Ce se mai formează | M minime pe sens | T dus–întors la 42 T/M |
|---|---:|---:|
| U, W, K, V și cele două rapoarte t,s sau y,z' | 74 | 6.216 |
| Numai resturile r₁…r₆ peste cele 55 | 76 | 6.384 |
| Toate cuvintele urmărite, inclusiv C și t₂…t₇ | 105 | 8.820 |

Aceste limite nu se adună. În plus, acord gratuit la dus chiar rezultatele \(1/Y_0=L\) și \(1/Z_0=N\). Sunt două dintre cele 16 cuvinte ale pivoților, deci scad exact 24 de dimensiuni din câștigul de rang la dus. Toate celelalte inversări executate sunt deja acoperite de \(1/k_i\). Prima familie, care poate omite toate resturile, cere încă **72+74 M = 6.132 T**, cu 12 T peste prag. Rămân deschise alte reprezentări ale trecutului și circuitele pe biți.

## Verificare și buget

**VERIFIED.** Cu bitul de control furnizat au fost 102.209 cazuri active, dintre care 28 cu A₇=0, și 869 de ocoliri. Zero diferențe pe toate cele 103.078 de porturi în ambele sensuri, inclusiv sufixul, bitul, pachetul și datele ocupate. Amprenta celor 71 de cuvinte de ieșire coincide cu cea din runda 06. Dus 145 M + 9 inversări, întors 148 M + 8 inversări. Reproducere din acest director cu prefixul impus și `python -I -B ..\guard.py check.py`.

**PROJECTED.** Doar produsele costă 12.306 T la tariful ipotetic. Sub 6.120 T încap 145 M. Dacă păstrăm separat blocul de 36+39 M, pentru trecut rămân cel mult 70 M în ambele sensuri împreună. Lipsesc tarifele inversărilor, controlul coerent, salturile, curățarea și fazele HMR. Cost fizic, Q global, scor nou și economie netă necunoscute. Fără emitere sau upload.
