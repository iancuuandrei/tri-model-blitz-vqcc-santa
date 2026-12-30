# Ce anume exclud limitele de cost

Avem un model numeric cu 20 de decizii binare. La o frontieră păstrăm biții lui q, clasa de scală, prefixul deja ales și restul în complement față de doi. Semnul unei măsurători este fixat când analizăm o ramură. CCX și CSWAP introduc fiecare cel mult un produs boolean nou. Porțile diagonale pot corecta faza fără să producă o nouă coloană de date. Orice limită valabilă pe fiecare ramură se aplică și costului mediu. Păstrarea unui rezultat neliniar suplimentar între pași, o altă bază pentru rest sau comprimarea a două decizii în același pas schimbă ipotezele.

## Primul test, spațiul

Considerăm pe intrări legale coloanele de adevăr ale tuturor semnalelor. O familie de rang r peste GF(2), incluzând coloana constantă, necesită cel puțin r−1 fire dacă semnalele trebuie accesibile simultan prin schimbări afine de bază. La pasul j=4, adică a cincea decizie, pragul complet alături de rest și celelalte date necesită cel puțin 40 de fire în testul cu cei patru biți de scală. Aceasta exclude pregătirea cuvântului complet la acea frontieră. [Rezultatele ferestrelor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/windows.json) folosesc 6.652 de intrări legale. O restricție care dă un rang prea mare este suficientă pentru a infirma implementarea pe tot domeniul.

## Pragul pregătit separat

Pentru a nu păstra tot cuvântul, alegem grupuri de biți consecutivi, de jos în sus. Fiecare grup al diferenței de prag se sintetizează din q și prefix, apoi actualizează porțiunea corespunzătoare a restului. La granița grupului supraviețuiesc datele actualizate și transportul. Temporarele pentru generarea pragului redevin curate. Alegerea grupurilor poate fi diferită în cele două sensuri.

1. Un produs introduce cel mult o direcție nouă. Pentru trecerea de la datele X la datele Y, rangul lui X reunit cu Y minus rangul lui X este o limită inferioară.
2. Un circuit cu t produse are grad algebric cel mult t+1. Înlocuind variabilele auxiliare ale produselor în ordine inversă, fiecare înlocuire mărește gradul cu cel mult unu. O funcție de grad d costă deci cel puțin d−1 produse.
3. Am fixat k=0 și q între 32 și 47. Am selectat submulțimi complete de combinații ale cifrelor accesibile și am calculat coeficienții algebrici prin transformarea Möbius binară. În pasul j=15 apare un termen de grad 18. [Martorii](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/degree5.json) păstrează cifrele fixate, numărul celor libere și monomul pentru fiecare coloană. Zero în zonele netestate înseamnă lipsa unei limite suplimentare.
4. Pentru fiecare segment aplicăm maximul celor două limite la generare. Apoi măsurăm rangul suplimentar al transporturilor și ieșirilor în prezența operanzilor. O programare dinamică minimizează suma peste toate împărțirile contigue care trec filtrul de lățime.

[Limitele pentru generarea separată](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/degree_price5.json) sunt 376 la intrare și 372 la retur. Totalul de minimum 748 depășește cele 604,9488 disponibile chiar dacă nu facturăm alte datorii de fază. Pentru a încăpea cu aceeași metodă ar trebui recuperate peste 143 de echivalente din celelalte etape. Limita nu acoperă orice reprezentare a funcției inverse a rădăcinii.

## Actualizarea directă

Aici permitem un circuit arbitrar XOR–AND pentru fiecare pas, cu restul și semnul la intrare și cu noul rest și cifrele la ieșire. Nu se impune un cuvânt separat pentru prag. Am construit familii de intrări pentru care toate firele inițiale sunt funcții afine ale unor variabile independente. La sensul direct alegem N în jurul lui B(a). La retur alegem în jurul lui B(a′). Verificăm intervalul fiecărui prefix înainte de includerea familiei.

Pentru orice d≥2, fie r numărul de direcții independente ale coeficienților ieșirii de grad cel puțin d pe reuniunea acestor familii. Primele d−2 produse nu pot contribui la acești coeficienți. Fiecare produs ulterior poate contribui cu cel mult o direcție independentă. Dacă r>0 avem cel puțin d−2+r produse. Combinăm maxima acestor limite cu rangul discret la frontiere. Pentru testul suplimentar de rang din budget.py am permis chiar orice sumă de produse de perechi de coordonate existente. Dacă închiderea nu ajunge la ieșire fără ieșirea din spațiul comun al intrărilor și ieșirilor, mai trebuie cel puțin o direcție intermediară.

| Familie cu 20 de frontiere | Direct | Retur | Total de cel puțin |
|---|---:|---:|---:|
| Generare separată în ambele sensuri | 376 | 372 | 748 |
| Actualizare directă la retur | 376 | 278 | 654 |
| Actualizare directă la intrare | 296 | 372 | 668 |
| Actualizare directă în ambele sensuri | 296 | 278 | 574 |

[Certificatul pe ambele sensuri](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/direct_bound.json) nu arată că 574 este atins. Este cea mai mică valoare pe care demonstrația o mai permite. Un circuit cu toate aceste frontiere ar trebui să piardă mai puțin de 31 de produse față de ea, inclusiv curățarea temporarelor și toate corecțiile.

## Ce putem schimba

Pentru două cifre consecutive putem decide dacă alegem intervalul apropiat sau îndepărtat folosind o singură comparație, apoi actualiza restul o singură dată. Semnul și alegerea intervalului sunt o transformare afină a celor două decizii originale. Limitele obținute prin însumarea a 20 de frontiere nu se transferă acestui program. Este esențial ca implementarea fizică să evite refacerea implicită a aceleiași frontiere la comparație.

