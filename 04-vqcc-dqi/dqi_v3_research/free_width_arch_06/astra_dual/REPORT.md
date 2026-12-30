<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_dual · Patru coeficienți dintr-o singură împărțire succesivă

**Verdict · fără build.** La 5→7 obțin δ în 74 M + 4 inversări și H în **76 M + 4 inversări** pe sens. M este un produs variabil în GF(4096). Chiar cu inversele gratuite, familia care formează toate valorile intermediare de mai jos cere cel puțin **45 M**. La tariful condițional de 42 T/M încap 34 M. Limita privește această familie de programe pe cuvinte.

## Identitatea duală

Scriu \(a_i(y)=y^i D_i(1/y)\), \(k_i=D_i[0]\), \(f_i=L_i+M_i z\). Atunci
\(a_i=(L_i y+M_i)a_{i-1}+a_{i-2}\), \(L_i=k_i/k_{i-1}\).
În demonstrație, \(v_i\) este inversarea pe \(i\) poziții a lui \([D_i S]_{0,i}\), cu \(v_0=0\). Relația \(v_i a_{i-1}+v_{i-1}a_i=1\) rezultă prin anularea coeficienților sub \(2i-2\) înainte de inversarea ordinii. La \(2i-2\) rămâne \(k_i[D_{i-1}S]_{2i-2}=1\) prin pivot. Funcționala
\(F_i(P)=[y^{-1}]P v_i/a_i\) la infinit dă \(\delta_j=F_m(y^{2m+j})\).

Diferența \(F_i+F_{i-1}\) extrage \([y^{-1}]P/(a_i a_{i-1})\), deci se anulează sub gradul \(2i-2\). Prin coborâre, pentru \(j\le i\),
\(F_m(a_{i-1}a_{j-1})=[y^{-1}]a_{j-1}/a_i=[i=j]/L_i\).
Similar, \(F_m(y a_{i-1}^2)=M_i/L_i^2\). Aceste relații rămân valabile când ultimul coeficient al lui A sau B este zero.

Reduc \(P=k_m y^m\) modulo \(a_m\). Scriu restul în baza \(a_{i-1}\) cu coeficienții \(t_i=L_i u_i\). Înmulțirea cu \(y\) dă pentru \(yP\bmod a_m\) coeficienții \(L_i w_i=u_{i-1}+M_i u_i+u_{i+1}\), cu \(u_0=u_{m+1}=0\). Pătratul elimină termenii încrucișați. Rezultă

\[
 k_m^2\begin{pmatrix}\delta_0&\delta_2\\\delta_1&\delta_3\end{pmatrix}
 =\sum_{i=1}^m \binom{L_i}{M_i}\begin{pmatrix}u_i^2&w_i^2\end{pmatrix}.
\]

## Calcul pe datele vii

La nivelul \(i\), notez \(a=D_i,\ b=D_{i-1}\) în ordinea inițială și \(r\) restul în ordinea descrescătoare a puterilor lui \(y\). Pornesc cu \(a=A,\ b=B,\ r=A[1:]\). Indicii lipsă dau zero.

    L = a₀/b₀             M = (a₁ + L b₁)/b₀
    u = r₀/a₀             t = r₀/b₀
    w = (r₁ + u a₁ + uᵢ₊₁ b₀)/a₀
    r ← r[1:] + t b[1:]
    (a,b) ← (b, (a + (L+Mz)b)/z²)

La vârf \(w_m=A_2/k_m+u_m^2\). La \(i=2\) noul b este 1, iar la \(i=1\) perechea \((L,M)\) este chiar a. Nu reconstruiesc V sau prefixul S. Ultimii doi scalari duali coincid cu \(k_m S_m,k_m S_{m+1}\), calculați din rânduri.

**Conversia în H costă încă 2 M.** Las termenul \(i=m\) la sfârșit. După obținerea lui \(X_0\), înlocuiesc \(w_m\) cu \(w_m+k_m k_{m-1}X_0\) numai în coloana a doua. Într-adevăr \(AB\bmod z^2=f_m B_0^2\). La retur folosesc \(H_0=X_0\) înainte de a restaura T. Înmulțirea ambelor coloane cu \((c/k_m)^2\) anulează toate adunările la \(c=0\). Inversa auxiliară a lui zero este extinsă cu zero.

## VERIFIED · cost și probe

Cele două cozi costă \(m(m-1)-1\) M. Pentru \(n=i-1\), produsul \((L+Mz)(b_1+\cdots+b_n z^{n-1})\) are termenul liber \(L b_1\) deja calculat. Îl elimin și împart prin z la n puncte nenule distincte, deci ajung n produse noi. Actualizarea lui r cere tot n. La \(i=2\) rămâne numai actualizarea lui r. Celelalte costuri sunt \(3(m-1)\) M pentru câturi, \(5m-4\) M pentru \(u,t,w\), \(7(m-1)/2+4\) M pentru contracție prin Strassen în perechi, 4 M pentru scară și 2 M pentru H. Totalul este \(m^2+(21m-3)/2\) M și \(m-1\) inversări. Operațiile liniare binare sunt gratuite în acest calcul.

Am testat 103.078 de intrări la fiecare dintre cele 15 tăieturi. Cele 1.401.528 de cazuri active și 144.642 inactive au dat zero diferențe pentru X, H și ambele întoarceri. La \(m=5\) sunt 102.280 ponderate, 14 istorice și 35 dirijate active. Am verificat ambele matrice ale interpolării pentru fiecare n de la 2 la 32, programul numărat pe toate probele la 5 și pe 64 active la fiecare alt grad. Restul probelor folosesc diagonalele echivalente. Pe sens, cele 14 legături ulterioare cer 9.429 M și 266 inversări, toate 15 cer 9.505 M și 270 inversări.

## Ce exclude rangul

Pe primele 2.048 de traiectorii ponderate cu nivel 35, fiecare bit este un vector peste probe. Urmăresc spațiul generat de toate valorile produse chiar la momente diferite. Intrarea, constanta, pachetul și toate inversele de pivot ocupă cel mult \(865+12(m-1)\) dimensiuni în oricare sens. Admit operații afine binare gratuite și, în afara inverselor acordate, numai produse de corp ca operații neliniare. Fiecare adaugă cel mult 12 dimensiuni. La 5 rangul trece de la **913** la 1.141 cu rândurile și resturile, la 1.285 cu \(L,M,t\), la 1.405 cu \(u,w\), apoi la **1.453** cu H. Rezultă 45 M chiar cu reutilizare. Eliminarea oricăror zece cuvinte cerute lasă cel puțin 35 M.

Pornind la fiecare tăietură doar de pe porturile admise, suma limitelor pe sens este **1.149 M**. Chiar cerând numai rândurile și resturile intermediare obținem **1.067 M** din \(19+41+71+(89+87+\cdots+67)\). De la 11, numai rândurile și resturile ating deja plafonul eșantionului. Descreșterea limitei reflectă acest plafon.

Separat, la 5, pe 512 probe, cele patru actualizări de cozi adaugă 8, 6, 4 și 1 dimensiuni peste intrările liniare locale. Cele 100 de monomiale mixte ale contracției au rang incremental 100, inclusiv cu \(w_m\) modificat. În modelul cu module biliniare separate, contracția \(2\times m\) cu \(m\times2\) cere cel puțin \(3m+1\) produse. Dacă toate matricele de ieșire ale termenilor au rang unu, gruparea (intrare stângă, coloană) contra (intrare dreaptă, rând) dă o permutare de rang \(4m\). Altfel normalizez un termen inversabil la identitate. Proiecția pe urmă și cele două elemente extradiagonale îl elimină. Feliile rămase sunt \(I,B=E_{12}\otimes I_m,C=E_{21}\otimes I_m\). Matricea bloc simetrică cu diagonală zero și blocurile superioare \(I,B,C\) are rang \(6m\), deoarece \(BC+CB=I\). Fiecare termen rămas contribuie cel mult doi. Astfel limita modulară este \(m(m+2)\) M pentru operanzi formali, 35 M la 5. Nu o adun la limita binară.

## PROJECTED · decizie

Pentru înlocuirea celor 15 legături rămân fixe \(180582-65016-12768-2\cdot4161=94476\) T. Sub pragul de 290 B încap **960 M pe sens** la 42 T/M chiar ignorând inversările. Rămân deschise proiecțiile care evită aceste stări și algoritmii care reutilizează date între tăieturi. Nu sunt limite pentru circuite arbitrare. Lipsesc implementarea reversibilă în 889 Q, curățarea, semnele HMR, controlul, salturile și interfața S3. Lățimea, costul fizic, scorul nou și economia netă rămân necunoscute (`null`). #76 rămâne singurul rezultat certificat.
