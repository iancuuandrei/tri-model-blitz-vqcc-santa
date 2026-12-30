<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două cifre fizice din momente. Salturi și marcaje

## Circuitul de intrare

Fixăm θ²+θ=2048, t=(X+θ)/(X+θ̄) și X=θ+t/(1+t). Pentru H definit în [derivare](TAPE.md), scriem s(t)=H(X(t))/(1+t). Primele 35 de coordonate peste extensie dau o bază liniară a celor 70 de momente. Dacă toate sunt nule, H are la θ un zero de multiplicitate cel puțin 35, deci și la θ̄. Gradul său este sub 70. [Codul](head.py) construiește matricea, o reduce complet la identitate, apoi implementează fizic schimbările pe rânduri. Numărul de CX la dus pentru această parte este 177.559.

Fie a=s₀, b=s₁. Primele două cifre ale benzii sunt

    u = inv₀(a)
    v = inv₀((u²+[a=0]) b + conjugat(u)).

Pentru a nenul, coeficientul constant din 1/s este u, iar cel de ordin unu este u²b. Polinomul omogen al primului digit este u+t·conjugat(u). După anularea cifrei și scoaterea lui t, noul coeficient constant este u²b+conjugat(u). Dacă a=0, b≠0, primul bloc are salt trei și prima sa cifră după zero este inv₀(b). Dacă a=b=0, ambele cifre sunt zerouri atât la oprire cât și la un salt mai lung. Harta este o permutare inclusiv în aceste cazuri.

Pentru o cifră c, notăm n=Norm(c), p=inv₀(n). Calculăm n, formăm p și retragem n prin HMR din c. Scalăm fiecare jumătate a lui c cu p și conjugăm. Semnele jumătăților vechi se plătesc la retur. Putem retrage p imediat deoarece este norma rezultatului. Costul este 42+66+84=192 T. La retur ținem n până când toate semnele locale ale scalărilor sunt stinse. Retragem n prin relația n=inv₀(p) înaintea lui p, ceea ce ridică prețul la 228 T. Pentru a doua valoare care se recuperează simultan cu a, folosim aceeași normă la pătrat. Numai produsul cu conjugatul la pătrat și cele două scalări rămân de plătit. Cele două marcaje de zero folosesc 46 T pe sens.

**VERIFIED.** La dus sunt 192+99+192+46=529 T. La retur sunt 228+99+84+228+46=685 T. În mijloc rămân 72 de semne HMR. [Testul de la intrarea brută](../receipts/head.json) include toate cele 103.078 de cazuri de referință, cele șase cazuri suplimentare de salt și 648 sintetice. Recuperarea completă, inclusiv transformarea de bază, trece pe toate cele 103.732 de intrări la 877 Q.

**Separarea costurilor.** Circuitul de aici lasă cele 33 de coordonate superioare în baza t. [Traseul mixt](mixed.py) primește primele două coordonate în baza t și următoarele 33 deja convertite în bandă. Are nevoie ca viitorul convertor să păstreze sau să restituie aceste prime două coordonate. Cele două teste se suprapun pe porți și nu se însumează.

## Testarea tuturor lungimilor impare

Într-un bloc de lungime h=2e+1 cu e≥1, există e cifre nule Z și e+1 cifre ale lui d. La intrarea în bloc, F are r+1 locuri, G are r. [Programul local](blocks.py) folosește chiar zerourile lui Z și încă o cifră auxiliară pentru a construi qᵉ⁺¹G. Conversia lui d din baza q este liniară. Adunăm produsul dF prin r+2(e+1) evaluări. Măsurăm vechiul d după schimb și folosim acum zerourile pentru a produce qᵉF.

La retur separăm din nou F, iar în celălalt rând izolăm e+1 cifre de rest și un cât cu r coordonate. Înainte de a rescrie restul adăugăm la cât interpolarea restului împărțit punctual prin qᵉ⁺¹. Pentru fiecare cifră i a împărțirii, contribuțiile din cifrele j<i deja restaurate sunt produsele dⱼFᵢ₋ⱼ în extensie și transporturile dⱼ,₁Fᵢ₋ⱼ₋₁,₁ din poziția precedentă. Costă 99+42=141 T pentru fiecare pereche. Toate împărțirile folosesc F₀. În loc să refacem fiecare normă la curățare, folosim apariția imediat următoare. Ultima trecere își plătește complet propriile semne.

Cu l=e+1 și r>0, costurile **VERIFIED** sunt

    dus    = 42 (r+2l)
    retur  = 42 r + 291 l + 81 + 141 l(l−1)/2.

Când r=0, F=1 și G=0. Este suficientă schimbarea publică de bază în ambele sensuri. [Testele](../receipts/blocks.json) acoperă 289 de combinații (r,e), toate cele 17 valori e pozitive și 1.168 de vizite. Pentru r=32, h=3, avem 1.512+2.148=3.660 T la 876 Q. Într-un test separat am impus acel salt pe 102.400 de cozi provenite din lotul ponderat. Aceste cazuri nu măsoară frecvența apariției naturale.

## Recodare în flux pentru salturile de trei grade

La h=3 un bloc are forma (0,A,B), cu A nenul și B arbitrar. Inversarea brută de la capăt amestecă zerourile de umplere cu indicatorii de început. [Recodarea](stream.py) mută blocul în (B,0,A). În ordinea citirii pentru sinteză primim astfel (A,0,B). Prima cifră este nenulă, iar a doua, nulă, distinge local blocul. O cifră simplă nenulă nu poate fi urmată de un zero după pornire, deoarece fiecare bloc nou începe acum printr-o cifră nenulă.

Parcurgem intrarea în ordine cu un bit c inițial nul. La i=0…32 aplicăm

    c ← c XOR [Tᵢ=0 și Tᵢ₊₁≠0]
    dacă c, rotim la dreapta cele trei poziții i,i+1,i+2.

Imediat după o rotație, următoarea pereche este (0,A), deci c se stinge și nu există a doua rotație. La poziția următoare, A este nenul. Astfel B poate fi zero și două salturi pot fi alăturate. În rest pornim cu c=0. Ultimul c se stinge din ultimele două cifre. Pentru inversă efectuăm operațiile în ordine inversă. Programul nu citește un indice de salt. Testul verifică toate marcajele locale pe banda rezultată, indiferent de valorile lui B.

**VERIFIED.** Ambele sensuri costă câte 3.964 T la 865 Q, inclusiv curățarea indicatorului. Au trecut 135.768 de cazuri cu 618.559.008 verificări de semne. Ele includ 32.768 de benzi sintetice cu 153.189 de salturi. Această etapă realizează recodarea, fără să comute încă aritmetica fiecărui ceas. Recodarea necondiționată ar adăuga 7.928 T. O ieșire în acest format direct din extractor ar putea evita trecerea separată. Acea economie rămâne ipotetică.
