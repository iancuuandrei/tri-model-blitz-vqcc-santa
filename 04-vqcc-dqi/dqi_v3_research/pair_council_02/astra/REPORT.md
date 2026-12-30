<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două extrageri din aceeași fracție

**Verdict.** Fracția care descrie pozițiile rămase încape în tabloul de 70 de cuvinte. Am o actualizare comună pentru două poziții, cu recuperarea ambelor amplitudini și retur explicit. **PROJECTED** la 877 de qubiți locali, subtotalul devine **257.253 T**. Pentru a trece sub 290 de miliarde rămân strict sub **59.260,386314 T** pentru conversie, selecția pozițiilor și inversele lor împreună. Prima operație lipsă dinspre intrare este conversia coerentă a lui S. Chiar cu fracția deja dată, lipsește selectorul coerent. Nu am un circuit complet sau o economie netă.

## 1. Interfața și identitatea comună · VERIFIED algebric

În F de modul 0x1053, la r locuri active și k poziții reale păstrez cei r coeficienți ai lui D de sub termenul monic și r coeficienți ai lui N.

    D = X^(r−k) ∏(X+x)             N = Σ gₓ D/(X+x)             gₓ = x eₓ

Primele 2r momente sunt coeficienții lui N/D la infinit, începând cu X⁻¹. Două asemenea fracții cu aceleași momente coincid prin înmulțire în cruce și grad. Polii nenuli sunt simpli și au reziduuri nenule. Ei determină k și implicit umplerea. Trecerea de la S la (D,N) este injectivă pe promisiune.

Selectorul cerut scrie în 24 de fire curate cele mai mici două rădăcini a,b în ordine numerică, inclusiv zerourile cu multiplicitate. Lasă (D,N) intacte și celelalte 13 fire libere. Blocul consumă a,b și livrează (a,g),(b,h) și fracția B/R a celorlalte r−2 locuri. Acesta este efectul a două schimburi și actualizări consecutive în alte coordonate. Nu materializez prefixul de momente între ele.

    s = a+b                 p = ab                  Q = X²+sX+p
    D = Q R                 R = Q T + U             U = u₀+u₁X
    N = Q W + J             J = j₀+j₁X
    L = g(X+b)+h(X+a)       N = Q B + L R

La a≠b, J(a)=s g U(a) și J(b)=s h U(b). Deoarece J(b)+J(a)=s j₁, rezultă

    v = (j₀+a j₁)/s         g = v/U(a)              h = (j₁+v)/U(b)
    B = W + L T + (g+h)u₁.

Ultima formulă este câtul lui (N+LR)/Q. Pentru un singur zero, N este divizibil cu X, a=0, g=0 și R(0)≠0. Pentru două zerouri avem Q=X², J=0, g=h=0, chiar când R(0)=0. Folosesc peste tot aceeași împărțire cu 0/0 definit zero, numai pe intrări cu numărător nul când numitorul este nul.

## 2. Ordine în loc și cost · PROJECTED

1. Formez p într-un cuvânt, s prin XOR. Împart D la **Q²=X⁴+s²X²+p²** de sus în jos. Sus rămâne T. Jos rămâne QU, adică (p u₀, s u₀+p u₁, u₀+s u₁, u₁). Recuperez u₀ printr-un produs. Primele două cuvinte se șterg prin HMR cu corecții CZ bilineare în operanzii încă disponibili. Pozițiile a,b le iau locul prin redenumirea firelor. La retur refac explicit cele trei produse înaintea inversării împărțirii.
2. Împart N la Q în aceeași ordine și adun a j₁ în j₀. Șterg p prin HMR din a,b. Aplic [E₁](../../clean_sheet_290/chair/last.py) pentru v, apoi adun v în j₁ prin XOR. Prin trei adunări cu factorii a,s,b, cuvântul u₀ trece prin U(a), U(b) și revine la u₀. La primele două opriri aplic E₁ pe câte un numărător. Fiecare apel păstrează numitorul. Cele 37 de fire îi sunt disponibile integral.
3. Formez bg+ah într-un cuvânt, actualizez W în B și șterg cuvântul prin HMR din cele două produse. Refac p, formez R din T,U de jos în sus, apoi șterg p. Pe retur inversez ordinea și folosesc E₁ invers. La final rămân din nou a,b lângă D,N. Curățarea lor prin selectorul invers este încă de plătit.

Vârful auxiliar local este max(24+12,37). Nu presupun un registru persistent liber în timpul E₁. Produsele cu termen monic și pătrările sunt afine. Am preluat 42 T pe produs distinct și 378 T pe E₁ pe sens din [registrul anterior](../../clean_sheet_290/chair/EXCHANGE.md). Toate operațiile se execută și pe umplere. Controlul clasic al corecțiilor CZ nu introduce porți taxate.

Pentru r≥5, numărul produselor pe dus în afara celor trei E₁ este 2(r−4)+2(r−2)+2(r−4)+2(r−4)+10 = 8r−18. Cele patru grupe sunt împărțirile lui D și N, produsul LT și refacerea lui R. Cele zece sunt două formări ale lui p, una pentru u₀, una pentru J(a), trei deplasări ale lui u₀, două pentru termenul liber al lui L și una pentru (g+h)u₁. La r=3, T=0 și u₁=1, deci rămân 4 produse pe dus și 6 la retur. La r=1, D=X+x și N=g furnizează deja ultima pereche.

| Domeniu | Dus | Retur |
|---|---:|---:|
| Primul bloc, r=35, inclus mai jos | 12.138 T | 12.264 T |
| Toate cele 17 blocuri, r impar de la 35 la 3 | 2.276 produse + 51 E₁ | 2.326 produse + 51 E₁ |
| Costul blocurilor | 114.870 T | 116.970 T |
| Biți HMR prevăzuți, inclusiv E₁ | 6.504 | 6.096 |

Din 220.377 T scot 194.208 T pentru actualizarea momentelor și 756 T pentru vechiul ultim schimb. Păstrez o singură dată 5.288 T pentru împachetare și 20.125 T pentru fază. Adaug 231.840 T pentru blocuri. La Q=889 marja scade la 50.773,263129 T.

**PROJECTED · Resping varianta directă de selecție.** Testul clasic separă toate pozițiile printr-un singur arbore de cmmdc cu Tr(2ʲX), folosind puterile comune modulo locatorul fără umplere. La k=35, programul dens cu împărțire monică reduce X⁶⁴ în 30 de pași, primul afin, iar pătratul restului de grad cel mult 34 în 34 de pași fixați. Programul care taxează separat cele 35 de produse pe pas consumă deja (29+34)·35·42 = **92.610 T** pe dus. Această excludere privește programul descris, fără a evalua alte metode de selecție.

## 3. Ce poate păstra o memorie de 37 de biți · VERIFIED, limite condiționate

**Cu fracția în registre.** Dacă D,N și primele două perechi complete trebuie să fie simultan accesibile prin operații afine, sunt necesare **888 de fire**. Același prag se aplică pentru D,N și primele patru poziții. Într-o relație afină fixez 34 de puncte A din {1,…,35} și încă un x>35. Variația lui gₓ generează toți multiplii lui ∏_{y∈A}(X+y) în N, fără să schimbe ieșirile cerute. Cele 35 de polinoame formează o bază prin evaluare diagonală. Dispare deci partea în N. Variația lui x are diferențe care acoperă tot corpul, fiind peste jumătate din corp de alegeri. Aceeași bază elimină partea în D. Fiecare poziție timpurie poate varia acum separat pe mai mult de jumătate din corp cu vecinii fixați la extreme, iar fiecare amplitudine poate varia independent. Rezultă 840+48 direcții. Blocul de mai sus eliberează fire înainte să materializeze g,h.

**Cu momentele în registre.** Admit chiar o memorie c de 37 de biți calculată arbitrar din S, inclusiv din amplitudini. Restul intrării este accesibil prin d parități binare ale momentelor, cu postprocesare nelimitată. După prima ieșire corectă, actualizarea prefixului este doar o translație cunoscută în acest model. Pentru primele două perechi complete, la r=35, rezultă următoarele necesități.

| Alegerea parităților citite | d minim demonstrat |
|---|---:|
| Fiecare după toate răspunsurile precedente | 208 |
| Două grupuri alese după c, al doilea poate depinde și de prima pereche | 376 |
| Aceleași grupuri independent de c, al doilea poate depinde de prima pereche | 413 |

Demonstrație. Aleg uniform primele două poziții din 1…256 cu amplitudini nenule, în total P=C(256,2)·4095² posibilități μ. Celelalte 33 de poziții sunt uniforme distincte din 257…4095 cu amplitudini independente nenule. Orice paritate nenulă din S este suma unor Tr(gₓ f(x)), cu f nenul de grad ≤69, prin dualitatea urmei. Media semnului pe o amplitudine din coadă este 1 într-un zero al lui f și −1/4095 altfel. Condiționat de μ, modulul fiecărui coeficient Walsh neconstant al distribuției lui S este deci cel mult

    λ = max_{0≤z≤69} |[t³³](1+t)^z (1−t/4095)^(3839−z)| / C(3839,33).

Pentru o valoare presupusă a memoriei, fiecare frunză adaptivă este un subspațiu afin sau vidă. Prin dezvoltarea indicatorului în caractere, probabilitatea sa diferă de măsura uniformă pe 840 de biți cu cel mult λ. Maximum 2^d frunze și C=2³⁷ presupuneri dau condiția necesară P≤C(1+2^d λ).

În două grupuri, pentru c și μ fixate, evenimentul de succes depinde de cel mult d parități fixe, căci prima ieșire trebuie să coincidă cu cea din μ. La măsură uniformă u, abaterea este cel mult λ√(2^d u) prin Parseval și Cauchy–Schwarz. Evenimentele pentru μ diferite sunt disjuncte la c fixat. Sumând rezultă P≤C(1+λ√(2^d P)). Dacă paritățile sunt comune, reunesc întâi evenimentele peste c la fiecare μ. Suma măsurilor uniforme este cel mult C, deci P≤C+λ√(2^d PC). Pragurile din tabel sunt calculate prin comparații întregi. Aceste limite măsoară accesul la date.

**Consecință pentru schimburi cu memorie comună.** Fixez rezultatele HMR și controalele clasice, într-un program exact pentru toate intrările. Între memoria c deja calculată și cele două ieșiri, fie t numărul de produse binare din schimburi. Exclud doar actualizarea standard separată, care livrează prefixul translatat fără alte informații. Fiecare CCX sau CSWAP introduce un produs cu două forme afine în S, c și produsele anterioare. Pentru CSWAP folosesc controlul și diferența țintelor. Sunt suficiente 2t parități ale lui S și încă 48 pentru ieșiri, toate alese independent de c. Din 2t+48≥413 obțin **t≥183** pe dus pentru E₃₅ și E₃₄ împreună. Această limită permite stare mixtă persistentă și nu se adună cu limita pentru auxiliare resetate.

## 4. Control independent · VERIFIED doar pentru algebră

[check.py](check.py) pornește din S, reconstruiește fracția prin Euclid pe seria trunchiată și X⁷⁰, elimină factorii comuni și normalizează termenul liber. Partiționarea prin urmă folosește o singură dată toate cele 12 coordonate duale. Inversa blocului este comparată și cu două adunări separate de fracții simple. [EVIDENCE.json](EVIDENCE.json) consemnează **155 de cazuri, 2.635 de blocuri pe sens, 5.270 de prefixe și zero nepotriviri**. Sunt incluse toate greutățile, inclusiv 0, 1, 35 și familia eₓ=1/(xD′(x)) pe locatorul necompletat. Pentru k=35 cu 34 de minori inițiali nuli, primele perechi sunt (121,296) și (567,3237).

Rulare prin `python -I -B ..\guard.py check.py`, vârf RSS 23.257.088 octeți. Probele nu urmează wₖ². Nu am sintetizat porțile, verificat fizic toate semnele HMR sau măsurat vârful global. Nu am rulat verificatorul ori construit un circuit. Contractul folosit este cel din [mandat](../BRIEF.md) și antetul local oficial, liniile 1–28. Nu am folosit surse externe.
