<!-- SPDX-License-Identifier: Apache-2.0 -->
# Faza direct din numărătorul brut

**Pragul de 95.000 T rămâne deschis.** Recurența de mai jos evită împărțirea prin derivată și căutarea rădăcinilor, dar este scumpă. Pentru varianta prin produse Frobenius am obținut două limite condiționate.

## Un tur care reface intrarea

În GF(4096) pun F = rev₃₅ D*, p = rev₃₄ P*, m = deg F și Lₙ = M₄₀₉₅₋ₙ. Avem F₀ ≠ 0, deg p < m, iar la m = 0 avem p = 0. La fiecare pas execut în ordine

1. Înlocuiesc p₀ cu c = p₀/F₀ și aplic faza (−1)^Tr(Lₙc).
2. Adun cFⱼ în pⱼ pentru j = 1…34.
3. Dacă m = 35, înmulțesc p₀ cu F₃₅. Dacă 0 < m < 35, adun pₘ/Fₘ în p₀. La m = 0 omit corecția.
4. Rotesc cele 35 de locuri la stânga cu o poziție.

La grad intermediar, pₘ era zero și acum conține cFₘ. Corecția eliberează exact ultimul loc. Pasul este o permutare inclusiv pe cozi arbitrare. Pe intrările valide produce (p+cF)/z, deci c este momentul curent. F divide 1+z⁴⁰⁹⁵ deoarece rădăcinile sale sunt simple și nenule în corp. După 4.095 de pași revin exact p și F. Folosesc L₀+L₄₀₉₅ la primul pas. Aceasta acoperă orice mască de 4.096 de cuvinte.

Cei șase biți ai lui m se calculează și se șterg din F prin teste de zero pe sufixe. Peste cei 852 de biți de date nu păstrez momente sau ponderi. Pentru fiecare valoare nenulă a scalarului, scalarea este liniară inversabilă și se poate selecta prin controale. Un control multiplu se poate descompune recursiv repetând de două ori operațiile d ⊕= AND(A), apoi t ⊕= d·AND(B), cu d împrumutat și restaurat. Aceasta justifică spațiul logic. Numai pasul 2 la 42 T pe produs ar costa **5.847.660 T**.

## Limita pentru arbori de produse

Modulo z⁴⁰⁹⁶ avem F⁴⁰⁹⁶ = F₀. Separ A = pFˢ și B = F⁴⁰⁹⁵⁻ˢ/F₀ după orice submulțime a celor 12 puteri binare. Pentru s = 2ᵏ−1, B este (1/F) ridicat la 2ᵏ și trunchiat. Faza este urma lui AᵀHB, cu Hᵢⱼ = Lᵢ₊ⱼ pentru i+j < 4.096 și zero altfel.

Admit toți arborii binari, cu ultima contracție și factorul 1/F₀ gratuite. Celelalte noduri implementează separat tensorul întreg al convoluției trunchiate, cu operanzi generici, F₀ variabil și 42 T pe produs de forme liniare peste corp. Transpunerea unui asemenea tensor păstrează rangul. Pentru nodurile fără p cu același număr de frunze taxez numai maximul limitelor lor, chiar dacă refolosirea ar fi imposibilă.

Pentru r poziții de ieșire și t perechi de indici care dau ultima poziție, rangul este cel puțin r−1+t. Feliile de ieșire sunt independente prin suporturi disjuncte. Aleg r−1 termeni ai descompunerii independenți pe primele r−1 ieșiri. Îi anulez printr-o combinație a feliilor care păstrează ultima felie cu coeficient 1. Perechile ultimei poziții dau o submatrice triunghiulară după inversarea coloanelor, cu t unități pe diagonală.

[Programul](check.py) examinează toate cele 4.095 de separări și elimină subarborii când costul deja impus nu mai poate îmbunătăți martorul. Minimul relaxării este 700 + 106 + 19 + 79 + 281 = **1.185 produse pe sens**, deci **99.540 T** la două treceri egale. Martorul cu s = 15 din [recipisă](receipt.json) atinge numai minimul relaxării.

## Dacă returul ar fi gratuit

Doar 26 de separări trec filtrul de 95.000 T când taxez o singură dată dimensiunile celor două produse finale generice. Presupun că ambele rezumate liniare pe biți sunt disponibile simultan și suficiente pentru faza pe A,B generice. Compresia poate depinde de mască. Orice diferență pierdută în A trebuie anulată de Hᵀ, altfel există B care schimbă urma. Simetric, rezumatul lui B determină HB. Astfel HᵀA și HB trebuie să se poată citi liniar din aceeași stare.

Pe primele 960 de rânduri ponderate de grad 35 folosesc Lₙ = 2ⁿ în corp, modificat în 25 de poziții. Eliminarea binară pe proiecții, cu o coloană constantă, se oprește la rang 891. Rezultă **cel puțin 890 Q** pentru fiecare separare rămasă, inclusiv cu 1/F₀ mutat pe p sau cu ambele polinoame normalizate. Filtrul de cost privește factorii bruți. Rămân posibile procesarea pe bucăți, fuziunea nodurilor și folosirea dependențelor specifice intrărilor valide.

## Verificare

Cele 102.400 de cazuri ponderate, 664 dirijate și 14 istorice trec ciclul complet pe cuvinte pentru două măști dense, inclusiv una produsă prin SHAKE. Coincid primele 70 de momente cu amprentele de referință. Verific independent (D*)′K = P* modulo D* și suma geometrică pe o perioadă. K intervine numai în verificare. Pe 67 de cazuri acoperind gradele 0…35 compar separat toți cei 4.096 de coeficienți cu produsul pentru s = 7.

Reproducere în directorul alocat, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`. Vârf RSS 105.660.416 octeți. [Predare](handoff.json). Fără construcție de concurs, măsurare fizică a porților, scor sau economie netă.
