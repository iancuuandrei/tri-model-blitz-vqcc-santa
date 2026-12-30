<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cât din intrare trebuie să vadă un selector

**VERIFIED, domeniu.** Consider funcții pe intrările promise la începutul celor două schimburi. O proiecție este o hartă binară liniară fixă folosită o singură dată. Permitem apoi calcule neliniare arbitrare. Rangul minim pentru indicatorii de mai jos este exact. El măsoară informația cerută la intrare. Un circuit poate refolosi fire și poate intercala operații.

| Funcție | Rang binar minim | Un prefix suficient |
|---|---:|---|
| k ≥ 34, cel puțin o pereche reală | 816 | S₀…S₆₇ |
| k = 35, ambele reale | 828 | S₀…S₆₈ |
| Orice paritate nenulă din a sau din b | 840 | S₀…S₆₉ |

Pentru ultima linie permit inclusiv un termen afin separat al tuturor celor 840 de biți. Pozițiile se ordonează după valoarea numerică, iar zerourile de umplere sunt la stânga. Nu impun ordinea aceasta altor arhitecturi.

## Indicatorii

Pun v(x)=(1,x,…,x⁶⁹) și Vₚ cu primele p linii din coloanele v(x) ale suportului. Matricea Hₚ,₃₅=(Sᵢ₊ⱼ) este Vₚ diag(g) V₃₅ᵀ. Factorul din dreapta este surjectiv pe cele k coordonate. Prin Vandermonde rangul lui H este min(p,k). Aleg p=34 și 35. Niciun minor principal intermediar nu trebuie presupus nenul.

Pentru necesitate fixez m=68 sau 69. Oricare m coloane distincte generează un subspațiu de 12m dimensiuni binare. O proiecție de rang mai mic se anulează pe un z nenul din acest subspațiu. Scriu z ca sumă de t≤m termeni g v(x) nenuli. Dacă t≥35 împart termenii în 35 și t−35. Două intrări valide au deci aceeași proiecție și indicatori diferiți. Dacă t<35, pun cei t termeni pe o parte, apoi completez ambele părți cu aceleași m−34−t puncte noi cu valori egale. Greutățile devin m−34 și m−34−t.

**Martori expliciți.** Pentru m puncte 1…m iau D=∏(X+x) și gₓ=1/D′(x). Coeficientul lui X^(m−1) în interpolarea lui Xʲ este Σgₓxʲ, adică 0 până la m−2 și 1 la m−1. Separ punctele 1…35 de restul. La m=68 se confundă greutățile 35 și 33 pe 67 de momente. La m=69 se confundă 35 și 34 pe 68. La m=70 ambele au 35 de poziții, iar pe 69 de momente candidatul (1,2) este imposibil de deosebit de (36,37). Valorile exacte sunt în [registru](../receipts/information.json).

## Chiar și un bit de poziție

Fie j=1 sau 2, ℓ o formă binară nenulă pe corp și f(S)=ℓ(pⱼ) pentru slotul j. Demonstrez că pentru orice z≠0 există perechi de intrări valide cu diferența z atât cu Δf=0 cât și cu Δf=1.

Pentru Δf=0 descompun z în baza a 70 de coloane distincte cu ℓ(x)=0. Distribui termenii nenuli în două loturi de cel mult 35. Toate punctele și umplerile dau zero.

Pentru Δf=1 aleg o bază cu j puncte mici în {1,…,15} cu ℓ=0 și 70−j puncte mai mari cu ℓ=1. Există cel puțin 7 puncte mici și 2.040 de puncte mari eligibile. Notez u numărul termenilor nenuli mari, v numărul celor mici.

- Dacă u≥35, pun 35 mari în primul lot. În al doilea lot numărul umplerilor plus numărul punctelor mici este 70−u≥j.
- Dacă 1≤u<35, pun toate punctele mari active în primul lot și toate punctele mici active în al doilea. Adaug ambelor loturi aceleași 36−j−u puncte mari noi cu valori egale. Primul lot are 36−j puncte mari. Al doilea are cel mult 35, iar umplerile plus punctele mici însumează j−1+u≥j.
- Dacă u=0, aleg o altă bază cu punctele mici disjuncte de cele inițiale. Reprezentarea nouă are cel puțin 71−v termeni nenuli. Altfel am avea o dependență între cel mult 70 de coloane distincte. Reintrăm în primul caz.

Primul lot dă valoarea 1 în slotul j, al doilea 0. Astfel nicio direcție nenulă nu are derivată constantă pe toate perechile valide. O scriere f(S)=F(L S) ⊕ ℓ₀(S) ⊕ c ar avea derivată constantă pe orice direcție din nucleul lui L. De aici rezultă rangul 840. [Testul independent al cazurilor finite](information.py) verifică măștile, efectivele și martorii. Demonstrația pentru direcții arbitrare este cea de mai sus.

**Corolar limitat la circuitul boolean.** Fixez rezultatele măsurărilor HMR, independente de date, într-o implementare exactă prin porțile admise. La t produse binare, fiecare operand este o formă afină din intrare plus o combinație a produselor anterioare. Cele cel mult 2t forme liniare sunt suficiente pentru întreaga parte neliniară, prin inducție. Un CSWAP folosește un singur produs, controlul înmulțit cu diferența țintelor. Un CCZ schimbă doar faza. Prin urmare, pentru a produce chiar și bitul descris direct din S trebuie t≥420. Acesta este un prag modest pentru calculul complet până la bit. Nu îl adun la prețul altui etaj și nu îl aplic din nou după o pregătire neliniară.

Argumentul se extinde la r sloturi active cu 2r momente pentru 3≤r≤35, înlocuind 35 cu r și 70 cu 2r. Pentru extragerile de după primul bloc ar trebui verificat separat dacă restricția impusă de prefixul deja extras permite toate suporturile folosite în demonstrație.
