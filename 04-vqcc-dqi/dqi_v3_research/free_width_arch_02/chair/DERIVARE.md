<!-- SPDX-License-Identifier: Apache-2.0 -->
# Calculul direct al copilului drept

Aceasta este analiza coordonatorului. Folosim F de ordin 4096 în caracteristica doi și variabila z la origine. Q desemnează cofactorul, iar lățimile în qubiți sunt precizate separat. Lucrăm cu sindroamele deplasate S din [runda anterioară](../../free_width_arch_01/chair/DERIVARE.md). Rezultatele de mai jos presupun momente valide provenite din cel mult 35 de poziții distincte, cu valori nenule. Legitimitatea acestei promisiuni contează în criteriul de terminare.

## 1. Identitatea care permite eliminarea seriei

La ultimul grad normal m≤18 punem r=35−m. În ordinea crescătoare a puterilor lui z avem D(0)=1, deg D≤m, deg N,deg Q<m și

    N Q + D P = z^(2m−2),          D S + N = z^(2m) E.

La m=0 folosim D=1, Q=N=0 și E=S. Cazul fără progres se rezolvă direct pe întregul rest. În acest caz inițial datele brute coincid cu seria de intrare și nu este necesară vreo conversie.

Pentru un convergent drept de grad t scriem (u,v), v(0)=1, deg u<t, deg v≤t. Numitorul și numărătorul părintelui parțial sunt

    A = Dv + z²Qu,                  M = Nv + z²Pu.

Pentru m>0 rezultă D(AS+M)=z^(2m)(AE+u). Pentru m=0 formula se păstrează cu M=u. Deoarece AS+M se anulează până la ordinul 2(m+t), avem

    AE + u = z^(2t) D E_t.                                   (1)

La final, când t este gradul adevărat al copilului și E_t se anulează, rezultă AE=u mod z^(2r). Aceasta e ecuația Padé necesară, verificabilă fără calculul lui Fᵣ. Reciproc, din v și u rezultă E=u/A mod z^(2r), deoarece A(0)=1. Toate împărțirile de serii cu termen constant unu sunt bine definite. Trebuie în continuare tarifate.

## 2. Recurența pe un singur reziduu

[Cod](sweep.py) · [Rezultate pe cuvinte](../receipts/sweep.json)

Considerăm o stare generică (D,Q,E) după m poziții. Dacă E este nenul, notăm h=1+ord_z(E), U=E/z^(h−1), ρ=U₀ și

    α = ρ/(D U) mod z^(h+1),      α(0)=1.
    A = D α + ρ z^(h+1) Q,        B = z^(h−1) D/ρ,
    E' = (A U + ρ)/(z^(h+1) D) mod z^(2r−2h).                (2)

La m=0 aceeași formulă citește Q=0. Primele h+1 poziții din AU+ρ sunt zero prin definiția lui α. În reprezentarea la infinit, α este câtul normalizat de grad h. Pentru a verifica direct, numărătorul următor este Nα+ρ z^(h+1)P și celălalt cofactor este z^(h−1)N/ρ la m>0. Pentru m=0 numărătorul următor este ρz^(h−1). Substituția dă determinantul z^(2(m+h)−2) și noua ecuație de reziduu. La fiecare pas gradul crește cu h, iar reziduul se scurtează cu 2h. Nu construim C sau Fᵣ. Pentru date valide, h nu depășește gradul rămas. O fracție proprie de grad cel mult r care are primele r momente zero este nulă, deoarece înmulțirea cu numitorul lasă numărătorul de grad sub r identic zero.

**Inversa fără istoric.** La ieșire, datele sunt D₁,Q₀,D₂,Q₁,… urmate de reziduul rămas. La terminare acesta este nul. Pentru gradul final k>0, coeficientul z^(2k−2) din identitatea Bézout garantează că Dₖ și Qₖ₋₁ nu sunt ambele nule. Ultima pereche nenulă determină k. Starea integral nulă reprezintă k=0. Din starea nouă A,B,E' se obțin

    h = 1+ord_z(B),                ρ = 1/B_(h−1),
    D = ρ B / z^(h−1),            α = A/D mod z^(h+1),
    Q = (A+Dα)/(ρz^(h+1)),        E = z^(h−1)(ρ+z^(h+1)DE')/A.

Oprirea la prima valoare a gradului ≤18 restituie tocmai tăietura inițială. Continuarea până la zero reface cele 70 de momente. Nici tăietura, nici lista salturilor de pe traseul inițial nu intră în inversă. La capăt, conversia din (D,Q) în (D,N) s-a făcut pe cuvinte pentru a confrunta amprenta cu arhiva. Poate costa suplimentar într-un circuit.

**VERIFIED.** Cele 102.400 de probe din distribuția wₖ² și 14 martori istorici au produs 1.335.387 de tranziții de grad unu și 302 de grad doi pe partea dreaptă. Tăietura de intrare a fost 18 de 102.376 ori și 17 de 38 de ori. Toate cele 664 de probe dirijate au trecut, inclusiv 158 cu m=0 și salturi până la 35. Acestea acoperă toate cele 19 tăieturi, fără a reprezenta o enumerare exhaustivă a traseelor. Numărul de cuvinte la granița fiecărei trepte este exact 2m+2r=70. Selecția ramurilor și temporarele din aritmetica Python rămân clasice.

**VERIFIED pe porți, numai treapta h=1.** În [unit.py](unit.py), la ρ=E₀ nenul, b=E₁/ρ, α₁=D₁+b, A₁=b. Celelalte poziții ale lui A folosesc registrele lui Q. Cofactorul B se păstrează sub forma (ρ,D). Înmulțirea cu A și împărțirea prin D rescriu întreaga coadă. La ρ=0 toate registrele sunt păstrate, iar cazul trebuie reluat de o treaptă mai lungă. La m=18 se măsoară 16.426 T pe sens, 883 Q, din care 7.602 T la înmulțirea cu A și 6.966 T la împărțirea prin D. Pe 57 de intrări locale treapta nu poate avansa. Însumarea separată a treptelor normale de la 18 până la 34 costă 305.848 T dus și întors chiar înainte de schimbarea orientării și rutare. [Registru](../receipts/unit.json).

## 3. Păstrarea lui E și citirea unei ferestre

[Cod](window.py) · [Rezultate și martori de rang](../receipts/window.json)

În (1), deg u<t. Pentru indicii cel puțin 2t, coeficienții din AE sunt tocmai cei ai lui D E_t, deplasați. Păstrăm E inițial. Căutăm primul indice 2t+h−1 nenul. Din cei h+1 coeficienți care încep acolo și D inițial reconstituim capul lui E_t/z^(h−1). Aplicăm (2) numai pe cei doi polinomi curenți. La fiecare pas normal citim două forme de convoluție. Nu se transformă nicio coadă. La întoarcere, din numitorul și cofactorul final desfacem pașii până la tăietură și acumulăm (v,u) pornind de la (1,0) prin

    (v,u) ← (αv + z^(h+1)u/ρ, z^(h−1)ρv).

La sfârșit (1) reface E din acești doi polinomi și din D,Q. Am verificat separat fiecare coeficient al perechii drepte față de referința veche. Numai verificatorul formează seria veche pentru acest control.

**VERIFIED, obstacol pentru citirea afină simultană.** Pentru m=18 am luat, la fiecare pas ales, 2.048 de stări valide care ajung la acel pas. Am scăzut prin XOR prima stare și am calculat rangul binar exact. Fiecare matrice de intrare este identificată în recipisă prin SHA-256. Dacă toți biții celor două polinoame A,B și ai lui E ar fi citibili simultan ca funcții afine fixe din q fire, rangul afin nu ar putea depăși q.

| t | A, B și E în întregime | Plus prima poziție a lui D inițial | Doar prefixele de lungime ≤2t+1 ale A fără constanta 1 și B, plus E |
|---:|---:|---:|---:|
| 0 | 840 | 840 | 432 |
| 2 | 888 | 900 | 528 |
| 3 | 912 | 924 | 576 |
| 9 | 1.056 | 1.068 | 864 |
| 13 | 1.152 | 1.164 | 1.056 |
| 16 | 1.224 | 1.236 | 1.200 |

Limita se aplică și dacă starea codificată a fost produsă neliniar. Nu exclude citirea succesivă, controlul neliniar sau înlocuirea prefixului lui E.

## 4. Înlocuirea prefixului consumat

[Cod](compact.py) · [Rezultate](../receipts/compact.json)

A treia reprezentare păstrează D,Q și, în primele 2t poziții ale lui E, u și v fără termenul constant al lui v. Restul pozițiilor sunt încă E în ordinea inițială. Calculăm previziunea P=u/A doar la indicii solicitați și discrepanțele δ=(E+u/A)/z^(2t). Din (1) rezultă E_t=Aδ/D. Dacă h−1 este ordinul lui δ și X=δ/z^(h−1), atunci

    ρ=X₀,                    α=ρ D/(A² X) mod z^(h+1).

Pentru t>0, cu uqₜ+vpₜ=z^(2t−2) actualizăm

    u' = uα + ρ z^(h+1) pₜ,       v' = vα + ρ z^(h+1) qₜ.

Pentru primul salt avem u'=ρz^(h−1), v'=α. Calculul predicției folosește u/A=uA/A². În caracteristica doi, A² are numai exponenți pari. Un coeficient solicitat devine produsul scalar între o singură paritate a lui uA și prefixul inversei seriei cu coeficienții lui A ridicați la pătrat. La ieșire, capătul rămas se anulează numai după verificarea predicției. În 99.596 de intrări locale existau acolo valori nenule. Simpla abandonare a cozii ar pierde informație.

**VERIFIED la nivel de cuvinte.** Am obținut aceeași amprentă a perechii drepte ca în secțiunea 3 și am refăcut E pentru toate cazurile. Sunt 70 de cuvinte la frontiera pașilor. Implementarea folosește temporare pentru A, inversa, produsele polinomiale, cofactorul și rutarea după grad. Vârful cuantic al întregii recurențe rămâne necunoscut. Nu este corect să se atribuie 840 Q întregii implementări.

## 5. Celula fizică pentru primele două ordine

[Celulă de bază](pair.py) · [Grad adaptiv](adaptive.py) · [Integrare](hybrid.py) · [Recipisă](../receipts/hybrid.json)

Porturile sunt D₁,D₂,D₃,Q₀,Q₁,E₀,…,E₃. Pentru m<3 lipsesc unele coeficiente. Le reprezentăm prin poziții nule disjuncte din E₄…E₈ deoarece ord E≥18−m. Testul presupune porturile deja aliniate. Cei 840 de biți de date sunt incluși în lățime, chiar dacă simulatorul manipulează explicit numai porturile active.

Dacă a=E₀ este nenul, după primul ordin avem u=a, v=1+bz cu b=D₁+E₁/a. Scriem A=1+Az·z+Bz·z²+Cz·z³+… . Predicțiile de la 2 și 3 sunt

    a (Az²+Bz),        a (Az³+Cz),
    Az=D₁+b,           Bz=D₂+D₁b+Q₀a,      Cz=D₃+D₂b+Q₁a.

Notăm cu w,l discrepanțele celor două poziții. Dacă w≠0, punem c=D₁+l/w. Rezultatul este u=a+ac z, v=1+(b+c)z+(bc+w/a)z². Dacă a=0, E₁≠0, avem un salt de doi. Atunci u=E₁z, v₁=D₁+E₂/E₁ și v₂=E₃/E₁+v₁²+D₁v₁+D₁²+D₂. Când nu există încă o pereche de grad doi, celula livrează ultimul grad normal disponibil, zero sau unu. În varianta integrată, pe gradul unu se păstrează w,l în locul valorilor originale pentru a evita calcularea repetată a predicției.

**Ștergerea etichetei.** La ieșirea din recurență, notăm cu u,v perechea finală, v₀=1. Determinantul de ordin doi al seriei u/v este

    G = u₁² + u₀(u₂+u₁v₁+u₀v₂).

Identitatea se obține comparând primii trei coeficienți ai fracției. Gradul inițial a fost doi exact când G≠0. Pentru G=0 distingem gradul unu de gradul zero prin u₀. Cei cinci coeficienți sunt suficienți pentru a șterge coerent eticheta fără Fᵣ și fără tabela de salturi. Folosim trei înmulțiri, o ridicare la pătrat liniară, test de zero pe 12 biți și corecții HMR. Rezultă 3×42+11=137 T pe sens. Inversa restabilește eticheta prin același circuit.

[hybrid.py](hybrid.py) consumă efectiv ieșirea celulei de intrare în recurența pe cuvinte. Inversa reconstruiește frontiera de ordin doi din rezultatul final folosind congruența dintre fracții și verifică egalitatea pe fire înaintea apelului invers. Intrarea costă 1.027 T pe sens, vârf local 884 Q, cu un bit suplimentar încă viu. Ștergerea acelui bit costă 137 T pe sens, vârf local 875 Q. Numai aceste două componente însumează 2.328 T în ambele sensuri. Mijlocul este aritmetică pe cuvinte. Nu s-au verificat semne HMR pentru o implementare cuantică a mijlocului.
