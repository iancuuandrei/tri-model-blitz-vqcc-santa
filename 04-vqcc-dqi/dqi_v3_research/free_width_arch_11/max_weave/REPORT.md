<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Patru grade cu salturi duble

**VERIFIED.** Pentru nucleul dual, [solve_gates(s,w,reverse)](check.py) costă **59.328 T pe sens, 118.656 T dus-întors, la 889 Q**. Folosește aceleași 71 de cuvinte ca [max_shift](../../free_width_arch_10/max_shift/REPORT.md), aceleași permutări publice și niciun indicator de grad extern. Din reducerea locală de 3.080 T față de 121.736 T, fuziunea explică 2.208 T, transferul conducătorului 704 T și ultima cifră nefolosită 168 T.

## Baza comună

În fiecare dintre primele patru ceasuri, notez cu j testul de zero al capului lui C, cu Lⱼ=1+j+jX și cu Q câtul liniar. Pe coeficienții de sub gradul m=13, pasul din max_shift dă

    P = Lⱼ C,    T = B + Q P,    B′ = C + T,    C′ = T + j B′.

Coloanele de date sunt cele patru P. Cu p,q,r,h indicatorii în ordine, aleg E=B₃+C₃ și V=C₃ chiar înaintea pasului trei. Din recurență rezultă C₂=(1+q)E+qV, C₁=C₂+(1+p)B₂ și C₄=(1+r)(B₃+Q₃V)+rV. Perechea E,V rămâne o schimbare de bază inversabilă chiar când C₂=C₃.

Pentru cifrele a,b,c,d ale unui rând, scriu Q₂=αX+β, Q₃=λX+μ, b′=b+(1+p)βa și c′=c+[(1+r)μ+rλ]d. Prin substituție, suma aP₁+bP₂+cP₃+dP₄ este egală modulo Xᵐ cu

    E (e₀ + X e₁) + V (u + (1+X) z + X² v)
    e₀ = (1+p)a + (1+q)b′ + (1+r+h)d
    e₁ = pa + (1+q)αa + hd
    u  = c′ + (1+p)a + qb′ + d + (1+h)λd
    z  = hc + (r+h)c′ + hd + qb′ + (1+h)λd
    v  = qαa + hλd.

La al doilea ceas al saltului, conducătorul câtului este zero. Pe porțiunea activă nu există două începuturi de salt pe ceasuri consecutive. Când r=h=1 avem două opriri, cu E=V=0 sub m. Dacă numai al patrulea pas este o oprire, C₄=0 sub m. Aceste observații acoperă și sufixul monomial. Testul algebric separat compară 64 de perechi de polinoame pe cele opt tipare active și baza celor opt monoame.

## Execuție și cost

Amân coada pasului trei. Pentru a decide între salt și oprire la pasul patru folosesc temporar coeficientul de grad m−1 din B₃+Q₃C₃. Acesta e citit doar când h=1, deci r=0 sau cele două ceasuri sunt oprite. Îl măsor și achit semnele din cele două produse și coeficientul original. Interpolez în m+1, respectiv m+2 puncte. Cifra c ține temporar u, astfel încât ajung două cuvinte auxiliare pentru z,v. La transpunere achit semnele produselor scalare din coeficienții încă disponibili.

Pe sens, cele patru actualizări inițiale ale datelor costau 10.800 T. Acum costă 1.824 T la capete și 7.248 T pe porțiunea fuzionată. Amânarea numitorului adaugă 624 T, inclusiv refacerea inversei. Diferența este 1.104 T pe sens.

După primul ceas al unui salt păstrez copia conducătorului în B. La pasul următor se împarte exact la el însuși. Corectez cifra 1 printr-un bit comandat de j_anterior·(1+j_curent), cu semnul achitat. La fiecare dintre cele patru traversări se înlocuiesc 16 operații de câte 12 T cu 16 de câte 1 T. La gradul unu, β nu mai participă la vreo coadă sau legătură diagonală. Omit astfel câte o scalare de 42 T.

## Verificare și limită

Am verificat biții de ieșire și returul complet după proba de fază. Amprentele de intrare și ieșire coincid cu cele din max_shift. Am verificat individual 8.381 de semne HMR pe sens și pe intrare. Au trecut 14 intrări istorice, 54 dirijate și toate cele 102.400 ponderate, cu 356 de salturi duble ponderate. Cele 20.292 de coloane din `all_patterns.histories()` acoperă toate cele 6.764 de tipare și cele 18 opriri. Există 1.827 de tipare cu salt peste marginea blocului, dintre care 1.073 au și un salt vecin la acea margine. Sunt trei probe per tipar. Au fost zero erori de valoare, fază sau auxiliare pe 2.057.703.120 perechi semn HMR–intrare. Vârful RSS a fost 147.234.816 de octeți.

**PROJECTED.** Pentru un bloc suplimentar la m=9, aceeași formulă de preț dă un cost în plus de 480 T dus-întors. Acest al doilea bloc nu a fost rulat. Rămân în afara testului 610 intrări dirijate cu salturi mai lungi, pregătirea benzii și integrarea globală cu scanarea. Fără scor global, build=false și net_saving=null.

Reproducere în max_weave cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`. [Recipisă](receipt.json) · [Predare](handoff.json). Căile `sources_sha256` sunt relative la max_weave. Simulatorul, aritmetica și funcțiile reutilizate provin din experimentele Apache-2.0 importate prin carry17 și max_shift.

