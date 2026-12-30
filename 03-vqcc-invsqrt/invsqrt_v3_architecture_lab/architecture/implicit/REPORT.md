# InvSqrt · Împărțirea fără pantă explicită

**Putem folosi același divizor impar de la prima până la ultima cifră.** Mutăm restul o singură dată după nouă pași, apoi calculăm zece cifre și îmbinăm rezultatul cu un singur bit comun. Pe toate cele 3.133.452 de intrări am verificat precizia fazei, restaurarea dividendului și simularea hibridă împreună cu celelalte etape.

**Nu avem încă un circuit complet sub 58.000.** Referința verificată rămâne [59.791,84](../chair/fusion36/output/stages.json). Pe 36 de qubiți, bugetul rămas în varianta de bază este strict sub **67,652976 produse echivalente Toffoli** pentru transformarea restului în ambele sensuri și recuperarea a trei biți. Aceste operații sunt simulate prin formule întregi. Restul este implementat în porți. Nu am produs un KMB pentru noua variantă și nu am rulat verificatorul Google pe ea.

## Ce am măsurat

| Bloc din varianta 9 + 10 | Dus | Retur | Total |
|---|---:|---:|---:|
| 9 pași liniari | 72 | 72,5 | 144,5 |
| 10 pași liniari | 67 | 86,25 | 153,25 |
| Îmbinarea cu un bit comun | 7 | 8,5 | 15,5 |
| **Prima împărțire, partea sintetizată** | **146** | **167,25** | **313,25** |

Normalizarea, centrarea, celelalte două împărțiri, scala și ieșirea au fost recompilate cu noile selecții de fază. Suma a rămas 987. Marja minimă este 20.213.879 unități de 2⁻⁶⁴ rotații. Cele 33 de rotații și poarta T costă 243,208134688 echivalenți. Dacă C include toate porțile încă nesintetizate, inclusiv curățarea temporarelor și semnele de măsurare, atunci

    scor = 36 × (987 + 243,208134688 + 313,25 + C)
    scor < 58.000  ⇔  C < 67,652976423.

Bugetul presupune că rămânem la 36 de qubiți. O implementare care cere un fir suplimentar trebuie reevaluată la noua lățime. [Registrul porților](trim9.json) · [Simularea hibridă](hybrid_trim.json) · [Domeniu și fază](domain9.json) · [Calculator de buget](budget.html)

În prima încercare am folosit 12 cifre liniare pentru a estima deplasarea, apoi 9 pentru a termina câtul. Suprapunerea de trei biți a ocupat tot spațiul de lucru. La 36 de qubiți numai cele două segmente consumă 197,25 + 216 = 413,25 produse, peste bugetul de 380,94. [Blocurile inițiale](blocks.json) · [Formula inițială](inverse.py)

Pentru suprapunerea de un bit, prima implementare măsura 318,125 produse cu tot cu îmbinare. Următoarea a redus la 313,25 prin refolosirea parității și scurtarea decrementării. Câștigul față de încercarea 12 + 9 provine în principal din reducerea suprapunerii și disponibilitatea firelor auxiliare. Diferența dintre măsurători nu este o economie demonstrată pe două circuite complete.

## Ideea matematică

Folosim aceeași normalizare ca în control. Pentru intrările obișnuite, n = x·4ᵏ, q = ⌊√n/8⌋, d = 2q+1, c = 4d și g = n−c². Cele trei valori speciale pentru x = 1, 2, 3 și fazele lor fixe rămân cele existente. Intrarea primei împărțiri este (g, d, k). Coordonata căutată este s = c−c²/√n. Dacă t = g/(2c), atunci

    s = t − 3t²/(2c) + 5t³/(2c²) + …
    64g − 128cs = 192t² − 320t³/c + …

Prima relație rezultă din dezvoltarea lui 1/√(1+g/c²). De aici vine ideea de a corecta dividendul. La scara aleasă 128cs = 512ds. O singură deplasare K a lui 64g poate absorbi curbura. După aceea rămâne împărțirea obișnuită la d. Seria motivează coordonata. Acceptarea se bazează pe verificarea întreagă a tuturor intrărilor.

### 1. Prefixul și corecția

Primele nouă decizii cu semn din [packed.py](packed.py) calculează în loc

    m = ⌊4g/d⌋,    z = 2m+1,    a = 8g−zd,    −d ≤ a < d.

Nu se execută o împărțire separată pentru a obține m. Aceasta este identitatea rezultatului celor nouă adunări cu semn. În special t = (z+a/d)/64. Aproximând t prin z/64, termenul principal al lui K este 3z²/64. Am forțat K să fie par și am căutat corecția mică rămasă în intervalele de valori care păstrează faza acceptabilă.

    S = ⌊(3z²+64)/128⌋
    i = min(⌊|z|/8⌋,31),    j = ⌊(a+512)/32⌋,    l = ⌊(d−256)/16⌋
    K = 2 [S + sign(z) T(i,j,l)]
    R = 8(a+d)−K.

T este o funcție de 14 biți, cu valori între −19 și 6. [Arborele cu 225 de frunze](onebit.json) este o reprezentare numerică, fără un preț atribuit în porți. [overlap.cpp](overlap.cpp) verifică offline 45 de corecții posibile, cu toate semnele de rotunjire ale etapelor următoare și cu toleranța exactă. Arborele folosește un rezultat comun pe o regiune numai atunci când același rezultat este permis pentru toate intrările regiunii.

### 2. Ultimele zece cifre

Deoarece z = 2m+1, avem R = 64g−16md−K. Cei zece pași j = 9,…,0 pornesc de la R. La fiecare pas, σ este +1 pentru rest nenegativ și −1 pentru rest negativ. Actualizăm

    vⱼ = d·2^(j−6)                         pentru j ≥ 6
    vⱼ = ⌊(d + 2^(5−j)) / 2^(6−j)⌋        pentru j < 6
    r ← r − σ vⱼ,    B ← 2B + σ,    B inițial = 0.

Fie h = [R < 0]. La final E = 1024m + B − [r < 0], iar D = ~E = −E−1 este cuvântul consumat de etapa următoare. Deoarece −1024 ≤ B−[r<0] ≤ 1023, semnul primei decizii este singura informație care traversează îmbinarea. Avem E >> 10 = m−h. În varianta de bază, h este unu pe 560.636 de intrări.

Nu formăm vechea pantă pe 14 biți nici la dus, nici la întors. Cele două segmente folosesc numai d, deplasări și rotunjiri. R este par. După j=6 restul este impar și după fiecare pas fracționar paritatea este bitul corespunzător din d. La final r₀ = d₆. [gates9.py](gates9.py) recuperează un fir din această proprietate fără a debita o operație de produs. Decrementarea lui m se poate limita la cei opt biți inferiori numai fiindcă pentru m = 0 nu apare h = 1 pe domeniul verificat.

### 3. Returul

Rămân trei biți suplimentari la intrarea în a doua împărțire. Sunt h, r₁ și r₂. Semnul r₃ se găsește în D₀, iar r₀ a fost eliberat. Îi măsurăm și îi reconstruim la retur din D și d, înainte de corecțiile de fază Z. [compact_inverse.py](compact_inverse.py) folosește

    E = ~D,    b = E >> 10,    e = E mod 1024,    ρ = bd mod 4,    u = 2b+1
    χ = ⌊(3u²+32)/64⌋ + 16 sign(u) [e ≥ 512]
    W = ⌊((2e+1)d + 128χ + 2048ρ + 4096)/8192⌋
    v = 4W−ρ,    h = [v ≥ d],    a = 2v−(1+2h)d,    z = u+2h.

Motivul este că 8192g−(2E+1)d−128χ rămâne între −3363 și 3259 pentru toate intrările. O eroare mai mică de 4096 în modul asigură rotunjirea la întregul corect. Separând bd în multipli de patru și rest, obținem g = ⌊bd/4⌋+W. Pentru h ne trebuie numai ρ și W. Acest calcul evită produsul întreg bd. [Testul de retur](decoder.json)

Pentru ceilalți doi biți, suma celor zece greutăți vⱼ este 16d−⌊d/64⌋. În coloanele joase se obține direct

    (r >> 1) mod 4 =
      [−K/2 − ⌈⌊d/64⌋/2⌉ − Σ(j=0..7) bit(E,j+1) vⱼ] mod 4.

Identitatea folosește anularea termenilor de ordin superior la reducerea modulo 8. Ea nu cere refacerea succesivă a celor zece resturi. Verificarea numără toate cele opt combinații ale celor trei biți.

După inversarea segmentului final avem din nou R, z și d. Pentru a inversa deplasarea, calculăm v = R/2 + S − 4d = 4a − sign(z)T. Deoarece |T| ≤ 19, sunt cel mult două celule adiacente posibile pentru a. Coeficienții lor diferă cu cel mult cinci. Media lor rotunjită în jos are eroare de cel mult trei, sub jumătatea pasului opt dintre două valori posibile ale lui 4a. Rezultă exact a = 2⌊(v+sign(z)T_aprox)/8⌋+1. Implementarea [hybrid.py](hybrid.py) folosește doar informația disponibilă după inversarea celor zece cifre.

## Cât de aproape suntem în realitate

[Calculul de rang](cuts9.json) ține fixe blocurile măsurate și interfețele lor. Pentru un istoric al măsurătorilor de ștergere, un produs adaugă cel mult o direcție liniară nouă peste GF(2). Rangurile sunt calculate pe 65.536 de exemple, dintre care 64.827 distincte. Un eșantion ajunge pentru o limită inferioară, fiindcă adăugarea altor rânduri nu reduce rangul.

Considerăm o transformare separată a restului, cu auxiliare curate la ambele capete, și un decodor separat din D, q și k. Dacă la dus și retur transformarea expune aceleași funcții suplimentare, rangul reuniunii lor cu intrarea și ieșirea se taxează de două ori, scăzând rangul de intrare 28 și rangul de ieșire 34. Pentru decodor scădem rangul de 31 al interfeței sale de intrare. Aceste limite privesc valorile expuse pe parcurs, chiar dacă nu apar simultan.

| Valori pe care construcția le expune | Minim de produse încă necesare | Scor minim cu blocurile actuale |
|---|---:|---:|
| S, ajustarea semnată și K/2 în ambele sensuri, decodor direct | 70 + 3 = 73 | 58.192,49 |
| S și ajustarea semnată în ambele sensuri, decodor cu χ | 52 + 16 = 68 | 58.012,49 |
| R direct, decodor cu toate cuvintele formulei de mai sus | 20 + 59 = 79 | 58.408,49 |
| R direct și numai cei trei biți la ieșirea decodorului | 20 + 3 = 23 | 56.392,49 |

Ultima linie este o limită slabă. Nu există o implementare măsurată de 23 de produse. Niciuna dintre limite nu exclude toate circuitele fără pantă. Nu sunt acoperite o schimbare a codificării, o altă regulă de corecție sau un retur care nu expune aceleași intermediare.

## Experiment separat cu paritate impusă

[parity.py](parity.py) impune (K/2) mod 2 = 1 XOR d₄. Atunci r₁ se recuperează din șase produse Eⱼ₊₁·(d₆₋ⱼ XOR d₅₋ⱼ) și termeni afini. Le-am sintetizat și inclus în simulator. Pentru această variantă corecția folosește o regulă numerică de 17 biți și un coeficient 21 în loc de 16 în χ. Am prins 176 de cazuri cu g = 0 în care o primă alegere a semnului provoca împrumut peste zero. Am ales valoarea negativă în celula centrală relevantă și am reverificat domeniul integral.

Marja devine 47.000.916 unități, costul fazei scade la 237,584012 și mai rămân 67,277100 produse pentru transformare, inversa ei și ceilalți doi biți. Regula are acum 131.072 de celule numerice. Costul ei în porți rămâne necunoscut. [Verificarea fazei](domain17.json) · [Simularea cu cele șase porți](hybrid17.json)

## Următorul experiment decisiv

Aș păstra structura 9 + 10 și aș schimba variabila căutată la sinteză. Pentru fiecare celulă sunt cunoscute ajustările admise. Se poate căuta o rețea comună de produse care scrie direct biții lui R/2 pe intrările valide și satisface aceste intervale, fără a obliga rețeaua să reproducă T sau K/2 ca registre. La retur, țintele sunt direct h și biții restului. O soluție trebuie să încapă pe 36 de fire, să refacă toate semnele și să coste împreună sub plafonul corespunzător. Transcrierea arborelui numeric ca tabel reversibil ar pierde această libertate.

## Reproducere

Python cu NumPy și SciPy, un singur fir pentru BLAS, OpenMP, MKL și NumExpr. Din directorul implicit al arhivei, verificările principale folosesc regulile și unghiurile incluse.

```text
python -B summary.py --all
python -B verify9.py
python -B verify9.py --parity
python -B compact_inverse.py
python -B gates9.py --all --trim
python -B hybrid.py --all --trim
python -B hybrid.py --all --trim --parity
python -B cuts9.py
```

Simulările hibride au câte un istoric de măsurători pe intrare. Ele combină porți reversibile cu transformări întregi explicit identificate în sursă. Compară registrul restaurat și faza cu codul numeric. Testele numerice de fază folosesc referințe întregi independente cu isqrt. O verificare externă a circuitului nou va deveni posibilă după sintetizarea blocurilor lipsă.

Pentru a regenera regulile numerice se pot rula packed.py și parity.py pe Windows cu g++ disponibil. Acestea compilează local overlap.cpp dacă lipsesc matricile intermediare. Arhiva include sursa și regulile alese. Nu sunt necesare biblioteci DLL precompilate. Într-o copie extrasă se pot rula certificate.py și blocks.py --all pentru prima încercare. [Rezumat și hashuri](summary.json)

