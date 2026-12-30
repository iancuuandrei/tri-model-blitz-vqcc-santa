<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două registre de grad cuantic în 35 de sloturi

**VERIFIED, porți locale pentru primul nivel.** Putem opera pe ambii copii fără deplasarea polinoamelor. Dacă producătorul lasă cele 70 de cuvinte pe cele două benzi descrise mai jos și livrează m și n, ambii copii trec simultan prin împărțirea sintetică la X+2, iar (V(2),R(2)) ajung pe 24 de fire fixe la **1.692 T pe sens, Q=875**. La întoarcere se șterg valorile citite, se refac toți coeficienții și se recuperează ambele grade. Pentru acces aleator la copilul drept cu indice și grad cuantice, citirea unei perechi costă **1.404 T pe sens, Q=876**.

Am implementat și conversia exactă în pachetul de 851 de biți din [tree.cpp](../../pair_council_05/chair/tree.cpp), la h=1. În acel pachet, împărțirea la X+1 a celor patru polinoame împreună cere **857 T pe sens, Q=874**, fără rearanjarea datelor. Demonstrez mai jos o limită de 828 T pe un domeniu extins explicit.

**Limita rezultatului.** Primesc coeficienții copiilor deja produși în locul celor ai părintelui. Costul transformării aritmetice (N,D) → (U,L,V,R,m,n) rămâne necunoscut. Nu există un al doilea exemplar al părintelui în lățimile raportate. Rezultatul acoperă prima despărțire, cu d=35 public. Nu aplic aceste costuri automat celorlalte 11 niveluri.

## Contract și costuri

În corpul cu modul 0x1053, scriu L=X^m+L⁻ și R=X^n+R⁻. Avem m+n=35, D=LR, N=UR+VL. Toți vectorii de coeficienți sunt în ordine crescătoare a puterilor, cu 12 biți pe cuvânt, bitul inferior întâi. Perechea vidă este (0,1). Valorile de test provin din descompunerea pe bitul superior al etichetelor, cu toate umplerile în stânga. Circuitul primește datele, nu rădăcinile.

| Modul verificat | T dus | T retur | Q maxim | HMR pe sens |
|---|---:|---:|---:|---:|
| Ștergere sau refacere n din m | 2 | 2 | 853 | 1 |
| Două benzi și m, împărțire la X+2 | 850 | 850 | 851 | 34 |
| Aceeași operație cu citire (V(2),R(2)) | 1.690 | 1.690 | 875 | 34 |
| Două benzi, m și n, operație cu citire | 1.692 | 1.692 | 875 | 35 |
| Două benzi, m și t cuantice, XOR (Vₜ,Rₜ) | 1.404 | 1.404 | 876 | 0 |
| Două benzi și m → R5 | 2.654 | 2.654 | 862 | 107 |
| Două benzi, m și n → R5 | 2.656 | 2.656 | 862 | 108 |
| U,L⁻,V,R⁻ consecutive, m și n → R5 | 860 | 860 | 853 | 40 |
| R5 → împărțire în loc la X+1 | 857 | 857 | 874 | 30 |
| R5 → XOR pereche la t=0 public, oricare copil | 873 | 873 | 875 | 34 |
| Două benzi, m și n → R5 → împărțire la X+1 → citire dreapta | 4.386 | 4.386 | 875 | 172 |

Rândurile compuse includ componentele. Ultimul traseu executat costă 8.772 T dus–întors. Cel direct la X+2 costă 3.384 T dus–întors. Sunt puncte de evaluare și interfețe diferite. 2 înseamnă elementul cu reprezentarea binară 0x002. Nu adun părți din variante diferite.

## 1. Două benzi, o singură tăietură

În [route.py](route.py), firele 0…419 țin F=U‖R⁻ și 420…839 țin G=L⁻‖V. Pentru j<m accesul la (Uⱼ,Lⱼ) folosește (Fⱼ,Gⱼ), iar pentru j≥m accesul la (Vⱼ₋ₘ,Rⱼ₋ₘ) folosește (Gⱼ,Fⱼ). Firele 840…845 țin m în binar, 846…851 pot ține n. Cu m=4a+b rezultă n=4(8−a)+(3−b). Singurele două neliniarități pentru a face XOR cu n sunt q=m₂ OR m₃ și q OR m₄. Un auxiliar temporar ajunge. După anularea lui n rămân 846 de fire active.

Pentru un polinom P într-un bloc de lungime d, țin implicit p_d, egal cu 1 la numitor și 0 la numărător. Transformarea pentru scalarul a este

    q_d = p_d
    q_i = p_i + a q_{i+1},  i=d−1,…,0
    P(X) = q_0 + (X+a) Σ_{i=1}^d q_i X^{i−1}.

La retur folosesc aceeași adunare în ordine crescătoare. Într-un bloc vid nu scriu cuvinte. Pentru ambele benzi parcurg muchiile k=34,…,1. Actualizarea din k în k−1 se execută numai când m≠k. La m=k pun termenul monic în G[k−1]. La capătul 34 pun termenul monic în F dacă m<35 și în G dacă m=35. Înmulțirea cu 2 este liniară, cu reducere la biții 0,1,4,6. Folosesc o schimbare temporară de bază pe sursă, CX și CCX pe fiecare bit și refac baza. Rezultă 34×24 T pe date.

Cele 36 de frunze ale arborelui de decizie pentru m sunt vizitate într-o ordine fixă. Prima ramificare folosește direct un bit sau complementul său. La fiecare dintre celelalte 34 de ramificări calculez z=p x, unde p este indicatorul prefixului, iar x bitul următor. Indicatorul celuilalt fiu este p+z. Refac z înainte de eliberare. Doar cinci astfel de fire coexistă. Traversarea descrescătoare întâlnește m=k exact când coeficienții constanți ai copilului drept sunt gata la k. Pot face XOR în ținta fixă cu încă 35×24 T. Pentru m=35 adaug prin CX doar 1 în componenta R. La retur ținta este consumată înainte ca valorile ei sursă să se schimbe. Lățimea cu citire este 840+6+24+5=875.

## 2. Citire cu indice t cuantic, fără RAM cuantic

[quantum_read](route.py) păstrează F,G,m,t și aplică Y ← Y XOR (Vₜ,Rₜ) pe 24 de biți arbitrari. Domeniul este 0≤m,t≤35. Pentru t=n citește (0,1), pentru t>n citește (0,0). Firele 846…851 țin t în locul lui n. Avem exact 840+6+6+24=876 de fire.

- Dacă m<35, bitul superior F[34] este n modulo 2. Dacă m=35, acolo se află un bit arbitrar din U, iar în G[34] bitul superior al lui L⁻ este zero. Schimb acești doi biți condiționat de m₅m₁m₀, egal cu [m=35] pe domeniu. După anularea parității, firul 419 este liber în fiecare ramură. La citirea lui R₃₄ regenerez bitul din 1 XOR m₀. Schimbul se inversează la ieșire. Omisiunea cazului m=35 a eșuat pe lotul dirijat comun la indexul local 2, firul 852.
- Cu firul liber adun m în t modulo 64, păstrând m. Dacă suma reală depășește 63, j=(m+t) mod 64 este între 0 și 6 și m≥29. Dacă j<8 fără depășire, m≤7. Pentru grupul 0…7 cer în plus m₄ XOR m₅=0. Aceasta respinge exact depășirile sub promisiunea de intrare. Pentru j între 36 și 63 nu ating ținta.
- Folosesc firul liber drept indicator al adresei curente. Două egalități la adrese Gray succesive diferă prin XOR-ul unei singure conjuncții care omite bitul schimbat. Pentru o conjuncție de k literali folosesc 4k−8 CCX cu k−2 fire împrumutate din F[0]. Aplic de două ori scara de produse și inversa ei în jurul unei adunări în indicator. Prima scară omite primul produs. Diferența la vârf este produsul tuturor literalilor, iar contribuțiile inițiale împrumutate se anulează. Fiecare scară reface firele înaintea citirii datelor.
- Cele trei grupuri costă 344, 884 și 140 T. Expunerea bitului și adunarea costă 8+10 T la fiecare capăt. În total 1.404 CCX, fără HMR. Inversa vizitează grupurile și adresele în ordine contrară.

## 3. Legătura exactă la pachetul R5

Pentru cele două benzi rotesc G la dreapta cu m cuvinte și schimb Fⱼ cu Gⱼ pentru j≥m. Scriind G=AB cu |B|=m, obțin U‖A și B‖R⁻. Concatenarea este exact U‖L⁻‖V‖R⁻. Identitatea acoperă și cele două grade extreme.

Rotația este adunarea lui m în coordonatele (j mod 5,j mod 7). [SWITCH](route.py) conține secvențe explicite de 7 și 12 transpoziții și măștile lor pentru toate reziduurile. Le verific pe permutările finite la generare. Cele 7 linii de câte 5 și 5 coloane de câte 7 costă (7×7+5×12)×12=1.308 CSWAP. Produc 4+6 indicatori pentru reziduurile nenule în 34 T. A doua parcurgere îi șterge și actualizează un cursor [j≥m] pentru schimbul de sufixe. Costul este 34+420 T. Vârful este 846+10+1+5=862. Pentru un producător care livrează deja cele patru blocuri consecutive, aceste trei etape lipsesc.

Fie P cei 840 de biți consecutivi. Bitul 839 este n mod 2 inclusiv la n=0, când corespunde lui L. Îl anulez prin Clifford. Pentru 1≤m≤34, P[24m−1]=0 este bitul superior al lui L⁻. Îl aduc la poziția 0 prin 815 schimburi adiacente controlate și o parcurgere de 34 T. În ramurile cu un singur copil nu deplasez nimic. Acesta este costul decalajului de un bit al formatului canonic.

Antetul are 13 biți cu valoarea m+3 pentru 1≤m≤34. La m=35 are 12 biți cu valoarea 0, la m=0 are 12 biți cu valoarea 1. În ultimele două cazuri bitul 12 este deja date. Recodific temporar 35→61 și 0→63, apoi adun 3 modulo 64. Rezultatele 0 și 2 permit păstrarea bitului de date în locul bitului inferior al codului. În ramurile mixte acel loc conținea zeroul adus mai sus. Refac indicatorii după cei patru biți superiori nuli și bitul 1. Antetul costă 9 T. Permutarea fixă de ieșire este explicită. Pentru ambele grade de intrare rezultă 2+849+9=860 T din blocuri consecutive și 860+34+1.308+454=2.656 T din cele două benzi.

## 4. Operare în pachetul canonic, fără deplasări

La adâncimea 1 primii șapte biți sunt zero. Notez cu x numărul pe biții 7…11 și cu y bitul 12. Dacă x=0 atunci m=35, dacă x=1 atunci m=0, altfel m=2x+y−3. În primele două cazuri y este primul bit de date. Următoarele formule din [native.py](native.py) sunt folosite la compilare, pentru fiecare clasă posibilă de antet. Toate ramurile execută același flux de porți.

Pentru o citire la indice public t, începuturile lui U, L⁻, V, R⁻ sunt respectiv s, s+12m, 12+24m, 432+12m, unde s=12+[0<m<35]. O parcurgere cu 36 de frunze comasează perechile de coduri pentru x=0 și x=1. Un cuvânt absent este zero, termenul monic este 1, bitul omis se obține din grad și prefix. Pentru 0≤t≤34, costul pe o pereche este 34+24(35−t)−1 T. Cele cinci auxiliare ocupă zerouri din antet. Am testat t=0 la ambii copii, t=17 la dreapta și t=34 la stânga. Accesul cu t cuantic din §2 este pe cele două benzi.

La împărțirea sintetică la X+1, biții corespondenți din doi coeficienți consecutivi rămân la distanță 12. Pentru i de la 850 la 12 aplic

    q_i = p_i XOR A_i(m) q_{i+12} XOR B_i(m).

A este 1 dacă ambii biți se află în același polinom și sunt fizic prezenți. B include termenul monic la bitul 0 al coeficientului subdominant și, unde e cazul, bitul superior omis al lui R⁻ la actualizarea coeficientului anterior. Omiterea rămâne validă fiindcă adunarea lui 1 nu modifică bitul 11. Nu citesc dincolo de pachet. Parcurgerea inversă folosește i crescător.

Pentru a produce toate măștile, notez cu Tⱼ(x) produsul biților lui x selectați de j, T₀=1. Mulțimea 0…18 este închisă la submăști. Matricea Tⱼ(x) este triunghiulară cu diagonala 1. Orice funcție de grad este astfel o sumă liniară din

    Tⱼ(x), j=0…18     și     y Tⱼ(x), j=2…18.

Coeficientul lui y se anulează pentru x=0 și x=1, de unde cele două omisiuni. Cinci dintre Tⱼ sunt fire de intrare și unul e constant. Produc celelalte 13, apoi încă 17 produse cu y. Pentru fiecare A neconstant folosesc temporar unul dintre termenii săi ca pivot, aplic un CCX și refac pivotul. B cere doar Clifford. Cele 124 de măști distincte au fost verificate pe toate cele 38 de antete, inclusiv cele două valori arbitrare ale lui y la fiecare extremă. Rezultă 30+827=857 T și 851−7+30=874 fire.

### O limită locală pentru această interfață

**Domeniu extins.** Fixez oricare dintre cele 38 de clase ale antetului și permit independent toți biții 13…850. Aceasta conservă convenția de omitere, dar permite și coeficienți care nu provin din suportul Reed–Solomon. Limita privește transformarea exactă de mai sus pe acest domeniu, în modelul boolean cu porți de permutare și corecții de fază. Nu o transfer subdomeniului concursului.

Pentru fiecare i=12…838, Aᵢ variază cu antetul. Acest fapt e verificat exhaustiv în [truth](native.py). În qᵢ XOR pᵢ, primul bit liber care poate apărea este pᵢ₊₁₂, cu coeficient Aᵢ. În orice combinație nevidă, cel mai mic i selectat păstrează deci un coeficient neconstant al unui bit liber. Combinația nu poate fi afină în intrare. Avem 827 direcții independente modulo funcțiile afine. În plus, q₈₃₉ XOR p₈₃₉=B₈₃₉ depinde doar de antet. Este egal pe codurile 2x+y=0,1 și diferit pe 4,5. O funcție afină nu poate avea ambele proprietăți, deoarece în ambele comparații se schimbă numai y. Obținem 828 direcții. La inversă, coeficientul lui qᵢ₊₁₂ în pᵢ are aceeași proprietate.

Un CCX introduce cel mult o direcție nouă. Un CSWAP adaugă același produs în cele două ieșiri, deci introduce tot cel mult una. Cliffordii de permutare, resetarea HMR și fazele diagonale nu pot mări acest rang, fixând rezultatele independente de date. Sunt necesare cel puțin **828 T în fiecare sens** în acest model. Circuitul de 857 T este cu 29 T deasupra limitei.

## 5. Fazele, probele și reproducerea

La fiecare HMR al lui z cu rezultat r, contribuția la exponentul semnului este rz. Pentru z=ab plătesc CZ(a,b) condiționat de r. Pentru z=a OR b adaug și Z(a), Z(b) condiționate de r, deoarece a OR b=a+b+ab peste GF(2). La ștergerea bazei din §4, y s-ar fi putut modifica tocmai în ramurile x=0,1. Toate Tⱼ cu j≥2 sunt atunci zero, deci produsul plătit rămâne exact cel inițial. Refac pivoturile și șterg produsele în ordine inversă. [Simulatorul](gates.py) cere anularea separată a coeficientului fiecărui rezultat pe toate benzile de probă. Nu eșantionează un semn agregat.

[check.py](check.py) a executat fiecare sens și l-a comparat cu o referință separată. Inversa primește rezultatul referinței. Suplimentar am compus efectiv ambele trasee cu citire din primul tabel și inversele lor, verificând inclusiv toate zerourile de lucru. Referința produce copiii prin adăugarea fracțiilor din etichete și g, construiește pachetul după convenția R5 și verifică identitatea de împărțire cu reducere polinomială. Formarea referinței nu este sinteză de porți pentru scindare.

- [Registrul local](receipt.json) include 102.400 de cazuri ponderate wₖ² și 40+114 dirijate din [dual.inputs()](../../pair_council_03/chair/dual.py). SHA-256 pentru primele 102.440 este `2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`.
- Am adăugat 30.206 probe cu originea afină și fiecare bit liber separat pentru fiecare m, în afara condiției de factorizare. Rezultă 132.760 de cazuri pe circuit. Pentru citirea cuantică s-au adăugat toate cele 1.296 de perechi (m,t) cu date și ținte variate.
- Zero diferențe de valoare, restaurare sau fază în rularea finală. S-au controlat 185.067.440 de coeficienți de semn, incluzând reluările din traseele compuse. Vârful raportat de gardă a fost 110.747.648 octeți.
- Rulare CPU din acest director cu prefixul obligatoriu din [BRIEF.md](../BRIEF.md), apoi `python -I -B ..\guard.py check.py`. Sursele folosite sunt interne și amprentele fișierelor de intrare sunt în registru. Nu am folosit rezultate externe de literatură.

**PROJECTED, pasul rămas.** Producătorul trebuie să transforme (N,D) în coeficienții copiilor și să livreze gradul m, eventual și n, eliberând auxiliarele proprii. Pentru varianta cu două benzi și un singur grad, la intrarea în calculul de 850 T mai sunt necesare cinci fire curate. Pentru trecerea la nivelul doi trebuie construită și actualizarea coerentă a noului antet. H, aritmetica separării, arborele complet și faza globală nu au un cost dedus aici.
