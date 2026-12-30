<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · 17 ceasuri pentru orice salt între 1 și 17

**VERIFIED, nucleu local.** [Programul](check.py) măsoară **84.011 T la dus și 84.011 T la retur, 168.022 T la 889 Q**. Pentru a coborî strict sub 157.980 T mai trebuie eliminate 10.043 T. [Recipisă](receipt.json) · [Predare](handoff.json)

Portul are 71 de cuvinte de câte 12 biți. A și B sunt intercalate în ordine crescătoare, apoi U și V la fel și scalarul T intact. Cer deg B=17, deg A≤17, gcd(A,B)=λXˢ și Xˢ | U,V. Rezolv cele două sisteme Bézout cu prefixul nul impus, cu ieșirile în ordinea `dual_solver17.order(w)`. Nu intră niciun grad din exterior.

## O aliniere pe bloc, o adunare controlată pe cuvânt între ceasuri

Pentru saltul d pun P=Xᵈ⁻¹C. Testele prefixului nul dau h=d−1, iar C=0 are control separat. Fiecare strat de deplasare cu f=2ʲ folosește doar k−f schimburi pe k cuvinte. La continuare, următorul divizor este deja aliniat. Contorul de cel mult cinci biți scade cu unu și numai un bloc nou poate injecta un h nenul. Rețeaua rămâne fixă la toate cele 17 ceasuri. Schimburile de aliniere cer **9.432 T pe sens**. Separat, prefixele și antetele cer 3.825 T, contorul 405 T, opririle 408 T și mutarea lui α 384 T.

Elimin primele două grade prin R=B+(αX+β)P. Păstrez U′=P+R. La sfârșitul blocului al doilea polinom devine R, deoarece Bez(P+R,R)=Bez(P,R). În interiorul blocului el trebuie să devină V=P/X. La pasul următor U′=XV+R, deci conducătorul câtului este 1 și următoarea constantă este exact cifra următoare din câtul inițial.

În `glide`, m=k−1 și P₀ este conducătorul lui P. Scriu coada lui U′ și R în ordinea fizică descrescătoare ca serii ascendente în Z. Ramura de continuare cere V=P₀+Z(U′_coadă+R). Ultimul coeficient al cozii lui P este zero. Pot reduce exact modulo (1+Z)ᵐ. În baza W=1+Z, trecerea de la R la V cere doar

    R ← R + j · (P₀ + (1+W) U′_coadă + W R)   mod Wᵐ.

Actualizez de sus în jos. Schimbarea Pascal de bază folosește numai CX. Costul este **12m T**, adică **3.264 T pe sens** pentru toate tranzițiile și inversarea lor. Pe subspațiul comun al celor două ramuri, diferența V+R acoperă toate cele 12m coordonate când variez primele m cuvinte ale lui P. Fiecare CCX comandat direct de j crește rangul diferenței dintre ramuri cu cel mult unu. Cu operații liniare gratuite și numai astfel de CCX, 12m este deci și un prag inferior pentru tranziția izolată.

## Centru, control și probe

La continuare elimin cifra 1 printr-un CX și mut α la sfârșitul blocului. Rezultă antetul (0,…,0,α). Pe un sufix oprit toate antetele și datele active sunt nule. La urcare, un antet nul înseamnă oprire dacă și restul antetelor sunt nule. Altfel indică o continuare. Într-un bloc care începe la p, cele i−p cifre deja rezolvate stau în ordine inversă. Astfel, la i adaug produsele βₖ·rₖ pentru p≤k<i, împart la α și mut cifra nouă în fața prefixului. Aceasta este rezolvarea triunghiulară urmată de inversarea ordinii din [factorizarea R10](../../free_width_arch_10/chair/SOLVER.md). Partea extradiagonală și permutările costă 13.197 și 3.384 T pe sens. Aici rămâne principalul cost al suportului pentru salturi lungi.

Măsor inversa la coborâre și achit semnele când o recalculez la urcare. Păstrez atunci norma de șase biți pe durata scalărilor. Refac prefixele și contorul din antetele fizice. Vârful include toate cele 852 de fire de date.

Au trecut 104.410 intrări de referință, inclusiv 102.400 ponderate cu momente inversate și 664 dirijate în fiecare orientare. În orientarea inițială apar 93 de salturi de 15. Am verificat ecuațiile prin înmulțire modulară. În 90.078 de cazuri ponderate, reprezentantul K diferă de cel arhivat, dar diferența se anulează modulo locatorul fără umplutură, conform [R25](../../free_width_arch_25/chair/opposite.py).

Am construit înapoi din λXˢ toate cele 131.072 de tipare posibile de grade, cu un eșantion de coeficienți pe tipar. Am verificat separat 6.720 de coloane de bază pentru tranziție și 11.616 pentru aliniere. Returul a refăcut toate firele după proba de fază. Zero erori de valoare, fază sau auxiliare pe **4.924.399.584 de perechi semn HMR–intrare**. Vârful RSS a fost de 132.853.760 de octeți.

**PROJECTED.** Nu am integrat extragerea din momente sau scanarea. Fără scor global, build=false și net_saving=null.

Reproducere în acest director cu prefixul CPU convenit și `python -I -B ..\guard.py check.py`. Simulatorul și operațiile de corp provin din lanțul Apache-2.0 importat prin [fold](../../free_width_arch_11/chair/fold.py) și [carry17](../../free_width_arch_10/chair/carry17.py). Am folosit și [normele R03](../../free_width_arch_03/chair/pivot_scale.py), [interpolarea R10](../../free_width_arch_10/max_shift/check.py), [pragurile R20](../../free_width_arch_20/chair/thresholds.py) și convențiile [R25](../../free_width_arch_25/chair/triple.py).
