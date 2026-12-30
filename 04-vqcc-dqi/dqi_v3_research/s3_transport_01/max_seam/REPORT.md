<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru pași S2 și două cadre S3

**Verdict.** Formula directă evită scrierea intermediară a celor două polinoame. Nu am eliminat un produs sau o inversare cu economie netă. În modelul de mai jos, cu serviciile native pentru capete, cel mai bun dintre cele opt blocuri pierde **cel puțin 656 T statice**. Chiar oferind gratuit acele servicii, plafonul este **4.559 T**, sub cele peste 6.619 T necesare la 889 Q. Rămâne scorul certificat #76 de 306,231705418 B.

## VERIFIED · Formula și proba de retur

În F de ordin 4096 pun \(X=z^2\). Rădăcinile coeficienților dau \(L=R_0,\ R_1\) cu \(L(z)^2=D(z^2),\ R_1(z)^2=N(z^2)\). La ultimul pas, intrările locale N,D,P corespund lui \(R_2,R_1,p_0\). Pentru \(k=1..4\) compun matricile \([[p_i,F_i],[1,0]]\), cu \(F_i=z^2+z+\sqrt{\kappa_i}\), \(\kappa=(2048,2054,2054,2068)\). Rezultă exact \(R_i=p_iR_{i+1}+F_iR_{i+2}\).

    L=V+zA,  R₁=u+zv,  s=A₁₇,  γ=V₁₇/s,  H=u₁₇/s
    B=V+γA,  Y=(u+HA,v)
    A=mC+rB,  B=mE+qC,  Y=mY′+hC

* Pentru \(j=1,2\), la fiecare \(m=X^2+X+d\) folosesc \(r=[A/B],q=[B/C],h=[Y/C]\). Cer s și resturile B,C nenule. Două cuvinte de vârf din fiecare intrare și resturile modulo \(\prod_{i<j}m_i(z^2)^2\) ajung pentru capete. Fiecare cadru consumă cel mult două puteri ale lui m.
* La retur urc numai modulo \(G_k=\prod_{i<k}F_i\). Recuperez \(p_i=[R_i]\operatorname{inv}_0([R_{i+1}])\) la \(F_i\) și împart suma exactă prin \(F_i\). Păstrez astfel și a doua cifră la factorul repetat.
* Pentru fiecare x compun direct cele două etape în patru coordonate, în \(F[z]/(z^2+x)\). Înmulțirea cu \(a+bz\) are matricea \([[a,xb],[b,a]]\). Atât \(F_i^2=x^2+x+\kappa_i\), cât și \(m_i(x)\) sunt nenule.
* Cu \(M=\prod_0^7m_i\), pornesc la frunză cu S=0,T=Y/B. Urc prin \(S=mS'+qT'+M_{i+1}h,\ T=mT'+rS\), unde \(M_{i+1}\) este produsul rămas. Intercalez rândurile cu 1,z. Pentru \(Z=MH+S+(\gamma+z)T\) verific \(AZ+LT=MR_1\) pe coeficienți. Deci \(K(z^2)=Z^2\) satisface **\(D'K=M^2N\bmod D\)**. Din K și locator inversez separat cele opt celule, urma, contracțiile, centrul și rândurile.

### Pivoții nu se obțin gratuit

La L fix, sarcinile S3 și K sunt liniare în \(R_1\). Dacă [a,b] este primul rând al produsului primelor i matrice, variația \(G_i\xi\) în \(R_1\) fixează capetele anterioare. Adjuncta dă \(p_i=(R_i+b\xi)/(R_{i+1}+a\xi)\bmod F_i\), cu determinant L. La a,L și numitor inițial nenule aleg variațiile care multiplică numitorul cu 1,2,4,7. Intrările și K au sumă zero. Capetele au sumă nenulă, fiindcă inversele celor patru scalari au sumă nenulă.

Invers, perturb L cu \(G_4\prod_{\ell<i}m_\ell(z^2)^2 W,\ \deg W<8\), la \(R_1\) fix. Cele patru capete S2 rămân identice. Harta spre \(A_i,B_i\bmod m_i^2\) are rang opt în ambele cadre. Variez B la A fix pentru r, apoi A printr-un multiplu de m la B fix pentru q. Cele opt grupuri de martori locali exclud recuperarea afină pe interfața regulată. Nu exclud o inversare comună nouă.

## VERIFIED · Ranguri. PROJECTED · Costuri

Modelul permite la fiecare x un strat de produse între funcții ale capetelor și forme F-liniare publice ale celor patru date, cu distribuire liniară gratuită. La capete fixe, pot varia independent ambele intrări prin multipli de \(G_k\prod_{i<j}m_i(z^2)^2\) cu multiplicatori liniari în z. Aceștia păstrează vârfurile și pivoții locali.

1. Pe 32 de controale ponderate, la **toate cele 4096 de puncte**, diferențele matricelor față de prima au rang 16 la dus și 9, 10 sau 12 la retur. Un produs furnizează o singură matrice de rang unu.
2. La retur, ultimele două coloane variabile sunt p blocuri cu rânduri (a,0),(b,a) în baza \(1,z+\sqrt x\), p=1 la k=1, altfel 2. Nucleul proiecției are cel mult 7 dimensiuni la (1,1), când imparul din \(R_1\) nu depinde de E, și 8 altfel. Rangurile măsurate ating suma acestui plafon și 2p. Proiecția cere 3p produse. Elimin p direcții independente ale primelor rânduri dintr-o descompunere în rang unu. În rândurile secunde rămân \((b_i+\sum\lambda_{it}a_t,a_i)\), cu 2p coordonate libere. Adăugând nucleul obțin minimele **10, 11, 14**.
3. Formez coeficienții o singură dată pentru ambele sensuri, cu acces binar liniar gratuit la 1,s,γ,H,p,r,q,h. Pe 2.560 de controale, (4,2) cere 1.908 biți independenți suplimentari, deci cel puțin 159 rezultate noi de 12 biți. Orice 13 puncte ajung. După eliminarea numitorilor publici, gradul în x la dus este ≤\(3j+\lfloor(k+2)/2\rfloor\). La retur, pentru \(R_{\ell+1}\) adjuncta are grad ≤ℓ în z, iar raționalizarea cu \(G_\ell\) adaugă 2ℓ. Cu paritatea și urcarea, gradul în x este ≤\(3j+\lfloor(3k+1)/2\rfloor\le12\). Interpolarea este liniară pe biți.

Taxez 42 T pe produs în ambele straturi, doar \(17-2j\) puncte pe sens. Compar sinteza și coborârea inițială cu ultima urcare și închiderea. Restul #76 rămâne fix. Capetele includ \(338k+141+170+j(289+655+515+317)\) T. Ultima coloană dă plafonul cu aceste servicii păstrate.

| k,j | #76 dus | #76 retur | Capete | Date min. | Coeficienți min. | Δ maxim T |
|---|---:|---:|---:|---:|---:|---:|
| 1,1 | 6107 | 6278 | 2425 | 16380 | 2562 | −8982 |
| 2,1 | 7577 | 8002 | 2763 | 18900 | 3402 | −9486 |
| 3,1 | 9005 | 9684 | 3101 | 18900 | 4074 | −7386 |
| 4,1 | 10391 | 11324 | 3439 | 18900 | 4662 | −5286 |
| 1,2 | 9114 | 9173 | 4201 | 14742 | 4788 | −5444 |
| 2,2 | 10584 | 10897 | 4539 | 16380 | 5418 | −4856 |
| 3,2 | 12012 | 12579 | 4877 | 16380 | 6090 | −2756 |
| 4,2 | 13398 | 14219 | 5215 | 16380 | 6678 | −656 |

Cu interpolare completă la \(18-2j,\lceil(36-k)/2\rceil\) puncte, cel mai bun plafon devine −3.092 T. La doar 1 T pe bit nou de control, grila scurtă permite cel mult +4.114 T cu serviciile native. Limitele exclud cascade pe date, produse comune între puncte și reutilizarea internelor serviciilor. Patru ieșiri proaspete lângă cele 865 Q vii ar cere 913 Q. Nu am un program fizic la 889 Q.

## Verificare și surse

[Programul](check.py) a folosit run_76_batch în orientarea originală. Au trecut în S3 102.400 ponderate, 14 istorice și 590 dirijate, inclusiv 364 cu vârf intermediar nul. Alte 74 s-au oprit în S1. Toate cele 824.032 de comparații de bloc au trecut în ambele sensuri la 18 puncte. Amprentele D,N,K coincid cu max_pencil. Pe opt rânduri dirijate, inv₀ la pivot nul întoarce alt cap decât originalul, trei la poziția 1 și cinci la 3, cu 101 biți diferiți în baza măștilor. Am reprodus returul nativ inclusiv aici. Nu certific refacerea originalelor sau fazele HMR. Fără emisie sau verificator.

[Recipisă](receipt.json) · [Predare](handoff.json) · [Atribuiri Apache-2.0](../../source76/NOTICE). Syed Asad Ali, copyright 2026, constructor inițial. Echipa Balram Srinivasan pentru închidere. Am folosit R30 neon_bridge, emit_finish_member, fwalk_unified, held_phase_splice, held_mask_timing, registrele audit și s2_batch. max_interlock este reperul anterior pentru raportul anticipat.
