<!-- SPDX-License-Identifier: Apache-2.0 -->
# Împărțirea reversibilă a locatorului după alegerea factorului

## 1. Ce trebuie furnizat

Pentru r=35,33,…,5, cerem exclusiv o operație care adună prin XOR s=a+b și p=ab în două cuvinte țintă, păstrând Dᵣ. Nu trebuie să furnizeze C, pozițiile a,b separat sau valorile lor. La început s,p sunt scrise în 24 de fire curate. În primele trei etape ale lanțului, din 36 de fire disponibile la Q=876 mai rămân 12 pentru realizarea selectorului. În etapele târzii se eliberează fire prin împachetarea pozițiilor. Aceasta este condiția schemei de aici. Un selector care modifică D în loc poate avea altă limită.

[Referința CPU](selector.cpp) calculează numai cei doi coeficienți din locator. La două zerouri de umplere sunt amândoi nuli. La unul singur s este prima rădăcină reală și p=0. În rest selectăm cele mai mici două rădăcini. Programul citește o limită inferioară dedusă din ultima poziție produsă în lanț, inclusiv din markerii împachetați, pentru a accelera căutarea clasică. Pornirea de la 1 dă aceeași funcție. La retur, aplicăm din nou XOR-ul după refacerea locatorului și cerem explicit zero pe toate cele 24 de fire. Nu am implementat în porți acest XOR pentru gradele r≥5. F₃ este separat și nu folosește acest ajutor.

## 2. Două cuvinte actualizate cu trei produse

Fie m=r−2 și D=(X²+sX+p)C cu C monic de grad m. Pentru formarea produsului păstrăm C₀…Cₘ₋₁ pe pozițiile unde trebuie să apară D₂…Dₘ₊₁. Un pas pe două poziții consecutive cu valori inițiale L,R,U,V cere

    L ← L+sR+pU
    R ← R+sU+pV.

Executăm în această ordine

    L ← L + s(R+U)
    L,R ← L+(s+p)U, R+(s+p)U
    R ← R + p(U+V).

Primul pas citește R înainte de orice modificare. Produsul comun se distribuie prin două straturi de CX în jurul unei singure înmulțiri. Fiecare sumă dintr-un control este formată temporar prin CX și apoi anulată. Mersul înapoi este exact inversa celor trei operații. Dacă V=1 este termenul monic, ultima linie folosește pU și o adunare liniară a lui p.

Pentru formarea lui D₂…Dₘ₊₁ parcurgem perechile cu indicii j=0,2,…,m−3 în ordine crescătoare și adunăm s în ultimul cuvânt. Pentru împărțire, întâi adunăm s în ultimul cuvânt, apoi anulăm perechile descrescător. Costul este 3(m−1)/2 produse de corp de câte 42 T în fiecare sens. Nu avem un al doilea registru pentru C.

## 3. Cele două poziții joase și eliberarea selectorului

La dus rămân D₀=pC₀ și D₁=sC₀+pC₁. Schimbăm aceste două cuvinte cu s,p. Măsurăm D₀ și D₁ prin HMR și compensăm toți termenii biliniari prin CZ condiționate de rezultat. Cei patru operanzi sunt încă vii. La retur, folosim două cuvinte curate pentru D₀,D₁ și le construim cu trei produse. Apoi formăm restul lui D, schimbăm firele și apelăm din nou selectorul XOR pentru eliberarea lui s,p.

[Implementarea](split4.py) interzice accesul la alte cuvinte ale stării. Fazele lui D₁ sunt verificate prin dezvoltarea separată a fiecărei coordonate binare. În rest folosim circuitele de corp verificate în rundele anterioare.

| Nivel | Împărțire, T | Refacere, T | HMR pe dus |
|---|---:|---:|---:|
| r=35, m=33 | 2.016 | 2.142 | 24 |
| r=5, m=3 | 126 | 252 | 24 |
| Cele 16 niveluri însumate | 17.136 | 19.152 | 384 |

Țintele de 24 de biți ale selectorului sunt incluse în măsurarea locală de lățime. Circuitul său intern rămâne necunoscut. Aceste prețuri privesc exclusiv polinoamele de pe promisiune. [Programul cu blocuri variabile](BLOCKS.md) și [pasul prin pătratul factorului](SQUARE.md) înlocuiesc parțial această primă versiune.
