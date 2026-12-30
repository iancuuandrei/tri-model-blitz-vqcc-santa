# InvSqrt pe 35 de qubiți · calculul direct al corecției reciproce

**Întrebarea decisivă este dacă prima etapă poate fi implementată în mai puțin de 604,9488 produse echivalente, dus și întors.** Acest buget presupune că restul etapelor respectă costurile din tabel. Modelul numeric trece integral. Avem un bloc reversibil pentru a doua împărțire. Nu există încă un circuit complet de 35 de qubiți.

## Ce calculăm

În generatorul de control, prima recurență aproximează diferența dintre rădăcină și centrul celulei. Împărțirea următoare o normalizează. Urmează o corecție neliniară de 119 produse, apoi încă o împărțire.

Putem pune neliniaritatea în definiția cifrelor primei recurențe. Pentru \(x\ge4\), alegem \(N=x4^k\) în intervalul \([2^{20},2^{22})\). Pentru 1, 2 și 3 am păstrat valorile normalizate speciale și fazele fixe ale generatorului de control. Fie

\[
q=\lfloor\sqrt N/32\rfloor,\quad d=2q+1,\quad c=16d,\quad A=c-\frac{c^2}{\sqrt N}.
\]

Alegerea lui \(A\) dă identitatea exactă \(1-A/c=c/\sqrt N\). Stocăm un cod întreg \(D=\lceil-2^{15}A\rceil-1\). Convenția la egalitate este importantă. Cu divizorul scurt \(d\), a doua împărțire aproximează \(P\simeq 128D/d\). A treia primește direct \(U=2P\) și produce

\[
Y\simeq\frac{2^5(2^{27}+2P)}d\simeq\frac{2^{36}}{\sqrt N}.
\]

Astfel dispare toată transformarea intermediară din FIVE, LIFT și RECOVER. Ultimele două împărțiri au reguli întregi pentru cifrele joase. Validarea folosește regulile respective, inclusiv rotunjirile, codurile de scală și controlul fazei. Trecerea de la \(Y\) la fază folosește \(k\), iar eroarea permisă rămâne \(2^{-24}/\sqrt{x}\) rotații complete.

## Cum se obțin cifrele, fără rădăcină reală în recurență

Pentru o aproximație întreagă \(a\) a lui \(2^{15}A\) definim

\[
B_c(a)=\left\lceil\frac{2^{30}c^4}{(2^{15}c-a)^2}\right\rceil,\qquad R=N-B_c(a).
\]

Pornim cu \(a=0\), \(R=N-c^2\). Pentru \(j=0,\ldots,19\), alegem \(s=+1\) dacă \(R\ge0\), altfel \(s=-1\). Calculăm \(a'=a+s2^{19-j}\) și \(R'=R+B_c(a)-B_c(a')\). La sfârșit \(D=-a-[R\ge0]\). Pe tot domeniul, ultimul rest a avut numai valorile −1 și 0. De aceea semnul final conține întregul rest.

Formula cu împărțire pe numere mari definește funcția de verificat. Implementarea C++ folosește întregi pe 128 de biți pentru a verifica deciziile. Costul ei CPU nu spune cât costă un circuit Kickmix pentru acele decizii. Avantajul potențial vine din generarea directă a diferenței sau din actualizarea simultană a restului și a cifrei de ieșire.

## Ce este verificat

- [Simulatorul C++](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/check5.cpp) parcurge toate cele 20 de decizii la fiecare intrare. Verifică și inegalitatea \(B_c(-D-1)\le N<B_c(-D)\), independent de drumul până la acel cod. Python a calculat țintele cu rădăcina pătrată întreagă. Ambele implementări dau aceeași marjă minimă, 259.568.636 unități de \(2^{-64}\) rotații, la \(x=13.453\). [Rezultatele verificării independente](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/check5.json) și [cei 33 de coeficienți](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/int5.json) acoperă 3.133.452 de intrări și zero erori numerice. Raportul maxim eroare/toleranță este 0,999217.
- \(D\) variază de la −520.169 la 532.479. Un cod de 20 de biți cu semn pierde 17.445 de cazuri. Folosim 21 de biți și alocăm semnul direct drept control la prima operație din DIV2. Am folosit XOR cu 1 pentru \(k=8\) și XOR cu 3 pentru \(k=9\). Paritățile de la intrarea și ieșirea rutei pentru bitul 11 coincid pe cele 12 intrări din ultima clasă.
- Nu există conflicte la decodarea claselor saturate pe cheile testate \((q,D_{cod})\), \((q,P)\) și \((Y,q\bmod4,R_{final}\bmod4)\), unde ultimul rest aparține împărțirii finale. Cei patru biți superiori ai lui \(Y\) sunt determinați de \(q\) și bitul 21 din \(Y\). Aceste proprietăți permit decodoare. Costul lor rămâne de măsurat.
- [Blocul DIV2 emis în simulator](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/divider5.py) folosește 35 de qubiți. [Testul de reversibilitate](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/divider5_q35_3133452.json) a verificat pentru toate intrările rezultatul, refacerea cuvântului de intrare și eliberarea temporarelor. S-a eșantionat câte un istoric de măsurători la fiecare intrare. Costul este 109 înainte și 114 la retur, inclusiv 5 pentru rest. Nu s-au verificat exhaustiv toate ramurile cuantice ale acestei variante.

## Bugetul pentru 58.000

| Componentă | Produse echivalente | Baza numărului |
|---|---:|---|
| Normalizare | 97,75 | Prototip Q35 pe 5.024 de intrări și cinci inițializări pentru măsurători |
| ROOT și CENTRE | 54 | Modelul cu cinci biți variabili pentru q |
| Codarea scalei | 10 | Ipoteză, decodorul trebuie refăcut |
| A doua împărțire | 223 | Blocul de 35 de qubiți testat integral pe date |
| Împărțirea finală | 309,75 | Estimare, programul complet nu este emis |
| Rutare și restaurare locală | 131,5 | Bugetul preluat din control |
| Fază | 226,19407 | Marja verificată, 33 de rotații și ipoteza unei singure porți T directe |
| Total fără prima recurență | 1.052,19407 | Amestec de măsurători și estimări |
| Disponibil primei recurențe | <604,94879 | 58.000/35 minus totalul de mai sus |

Cu aceste ipoteze, o primă etapă de 600 ar lăsa doar 173,21 puncte până la plafon. Pentru o rezervă de 1.000 de puncte, ea ar trebui să coste mai puțin de 576,38. Niciuna dintre cele două valori nu este un rezultat obținut.

## Reproducere pe calculatorul curent

Se rulează din acest director cu CPython 3.13, NumPy cu bitwise_count, SciPy și g++ cu suport pentru întregi pe 128 de biți. Sursa de referință este în directorul vecin chair/fusion36. Funcțiile numerice pentru divizorul variabil sunt în new_m6. Scripturile nu au nevoie de internet. Fișierele mari de stări se regenerează local.

```powershell
python -B check5.py
python -B divider5.py
python -B price5.py
python -B windows.py
python -B degree5.py
python -B direct_bound.py
```

Primul test folosește coeficienții păstrați în int5.json. Pentru a relua căutarea numerică se poate rula integer.py după check5.py. Acesta testează și alte două lățimi, iar rezultatul care a trecut integral este int5. Rezultatele Linprog pot alege alt vârf numeric dacă se schimbă versiunea HiGHS. Verificarea finală din check5.py este pe coeficienții întregi.

Pentru varianta exploratorie cu șapte biți, trial1, se pot rula audit.py, main_block.py și budget.py. Acolo am verificat că valoarea inițială zero a bitului inferior permite măsurarea lui la retur și schimbarea celor 80 de CX și două X care îl ținteau în corecții condiționate de fază. [Rezultatul pe blocul MAIN izolat](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/trial1_main_3133452.json) este 186 înainte și 218 la retur. Câștigul local de 11,25 nu a fost adăugat la estimarea pentru varianta cu cinci biți.

