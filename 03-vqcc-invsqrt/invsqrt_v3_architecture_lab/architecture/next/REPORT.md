# InvSqrt · Cum putem trece sub 58.000

**Rezultatul complet rămâne 59.791,84.** Pentru varianta nouă am obținut două împărțiri reversibile cu cost așteptat de 514,5 produse la 36 de qubiți. Am verificat numeric o corecție pe 12 biți și un mod de a transporta o clasă de scală prin rotunjire. Lipsește circuitul complet al noii variante. Nu am făcut o trimitere la concurs.

Aș construi întâi corecția în două perechi, păstrând 36 de qubiți. Aș testa separat decodarea scalei pe 35, unde avem mai mult loc în scor dacă reușim să respectăm lățimea.

## Bugetul întreg

Controlul [fusion36](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/../chair/fusion36/output/stages.json) are 1.422 produse și 238,884443 echivalente de fază. [Trei rulări ale verificatorului local](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/../chair/fusion_results.json) au dat media 59.791,83849. Pentru același număr de qubiți trebuie recuperate peste 49,77333 echivalente. Simpla reducere la 35 de qubiți la cost intern constant ar da 58.130,96.

În scenariile următoare păstrez **ca ipoteză** costurile pentru NORM 94,75, ROOT și CENTRE 88, MAIN 415,25 și END 131,5. Orice scumpire se scade din spațiul disponibil. Acest lucru contează mai ales la Q35, unde mai multe etape ale generatorului actual ating 36 de qubiți. Am inclus câte 33 de rotații, un T direct și marja de fază a modelului nou.

| Q | Împărțiri măsurate local | Fază numerică | Plafon strict pentru corecție și scală | Scenariu cu 110 pentru corecție și 10 pentru scală |
|---|---:|---:|---:|---:|
| 36 | 514,5 | 235,52915 | 131,58196 | 57.583,05 |
| 35 | 525 | 235,52915 | 167,11371 | 56.351,02 |

Ultima coloană reprezintă un calcul de sensibilitate. De exemplu, la Q36 o corecție cu prețul vechi de 119 plus o scală de 10 ar da 57.907,05 și ar lăsa numai 2,58 produse pentru toate depășirile. Aș ținti 110 pentru a păstra o rezervă de 11,58. La Q35, același obiectiv lasă 37,11 produse pentru toate costurile suplimentare, inclusiv reducerea lățimii.

## 1. Două împărțiri și o cifră implicită

Pentru centrul c = 4d, d = 2q+1, folosim Δ = n−c² și p ≈ −2²⁵ Δ/c². Prima împărțire se aplică direct lui Δ, a doua folosește din nou d. Ele înlocuiesc continuarea rădăcinii și împărțirea din control, cu un total anterior de 321,5 + 243 = 564,5. Această schimbare impune o altă corecție.

Pentru rândul j = 1…8 al cozii primei împărțiri, bⱼ este bitul j−1 al lui d și b₀ = 0. Putem scrie restul pe cinci biți fracționari drept Rⱼ = 2rⱼ + bⱼ. În actualizarea lui r, alegem bitul de rotunjire bⱼ₋₁ dacă semnul anterior este negativ și bⱼ altfel. Într-adevăr, pentru s = 1 la semn negativ avem

    2(2s−1)·select(s, bⱼ₋₁, bⱼ) = (2s−1)(bⱼ₋₁+bⱼ) + bⱼ₋₁−bⱼ.

Ultimii doi termeni se anulează între pași. Semnul lui R este cel al lui r. [Testul de echivalență](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/atlas.json) nu a găsit nicio diferență de cât. Selecția și returul au un preț. Varianta brută cu patru biți costa 492,5 și rata precizia. Varianta cu cinci costa 516,5. Cu bitul implicit, [blocul reversibil Q36](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/virtual_full.json) costă 245 înainte și 269,5 înapoi. Am simulat toate cele 3.133.452 de intrări, cu un istoric al măsurătorilor per intrare. [Q35](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/virtual.json) a fost testat pe primele 65.536 de intrări. Ambele au trecut verificarea datelor și a semnelor pe cazurile simulate.

## 2. Căutăm corecții acceptabile pentru fază

În loc să fixăm fiecare cifră a polinomului, calculăm pentru fiecare grup de P ce deplasări H sunt compatibile simultan cu toate intrările, la unghiuri inițial fixe. La U = 2P + H alegem paritatea lui H egală cu cea a grupei. În [căutarea finită](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/atlas.py) toate cele 4.096 de grupe pe 12 biți admit o alegere. Pentru 11 biți, în 57 de grupe n-am găsit o valoare în fereastra căutată. Acest rezultat depinde de unghiuri, paritate și fereastră.

[Modelul obținut](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/candidate.json) folosește 8 biți de prefix și 4 de poziție în interval. Fie I = (P >> 11)+128, a = 2(I−128)+1, K = (P >> 7) mod 16, r = K mod 2. Definim B = ⌊3a/8⌋ + 128 + D[I]. D este zero în afara a două poziții, D[50] = 3 și D[106] = 1. Termenul constant T[I] are 256 de valori. Găsirea unei realizări ieftine pentru el este o problemă deschisă.

    Vⱼ = 2^(4+j)−1−2⌊B/2^(4−j)⌋
    Sⱼ = (1−2Kⱼ)Vⱼ
    U = 2P + 2⌊(T[I] + Σ Sⱼ + 8(1−r))/16⌋ + r

În suma pe j = 0…3 sunt 22 de termeni XOR ponderați. Asta nu dă costul adunărilor. Funcția întreagă înainte de limitarea la 20 de biți este injectivă pe toate cele 524.288 de valori ale lui P. Am verificat intervalul pe toate valorile atinse. [Recalibrarea](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/refit.json) a ridicat marja minimă de la 21.899.755 la 63.973.028 unități de 2⁻⁶⁴ rotații. Costul fazei a scăzut de la 242,67421 la 235,52915.

**Calculul direct pe perechi.** Pentru j = 0 și 2, termenul comun al fiecărei perechi este

    Sⱼ + Sⱼ₊₁ = (1−2Kⱼ₊₁) [(3−2(Kⱼ XOR Kⱼ₊₁)) Vⱼ + 1−2B₍₃₋ⱼ₎].

Prin urmare alegem V sau 3V și injectăm corecția mică în transport. [Identitatea](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/pairs.json) a trecut toate cele 524.288 de coduri. Domeniile celor două perechi sunt −34…34 și −142…142. Aș alimenta direct cele două adunări cu fragmentele necesare din B și T, evitând registre pentru fiecare rezultat selectat.

Pentru a elimina variantele scumpe am calculat rangul peste GF(2) al coloanelor de biți evaluate pe 65.536 de intrări. Dacă sunt expuse în ambele sensuri aceleași sume pe zece coloane, fiecare produs poate adăuga cel mult o direcție nouă la un istoric fix al măsurătorilor. Cu registre auxiliare curate, limitele inferioare sunt 2R−30−31. Cu B și T explicite, cele patru adunări cer cel puțin 151 de produse, iar cele două perechi cel puțin 115. Dacă la perechi expunem și operanzii selectați ajungem la cel puțin 139. Cu B și fără T separat, limita este 91. Sunt limite pentru reprezentări precise ale calculelor, fără concluzii de cost realizabil sau de economie. Ele preced codarea suplimentară de scală.

## 3. Codăm o clasă de scală prin rotunjire

Fie F = min(k,7) mod 4 și g = [k≥4]. Obiectivul este să putem păstra numai cei doi biți ai lui F într-o parte din circuit și recupera g la nevoie. În modelul liniar, cu aceleași unghiuri recalibrate, este suficient

    U′ = U + g·(2F₀−1).

Deplasarea schimbă paritatea numai pentru 16.383 de intrări. O putem include algebric în ultima rotunjire încercând r′ = r XOR g și adăugând 8g(2F₀−1) lângă T, în formula cu 8(1−r′). Un simplu XOR pe bitul cel mai mic dă 14 erori de fază.

Am transferat ideea și asupra lui fusion36. Înainte de ajustarea bitului inferior din MAIN, x = 9 și x = 318 nu tolerează niciun semn cu unghiurile vechi. După ajustare, pe cuvântul matematic V, alegem semnul cu [o expresie XOR și un AND](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/selector.json). Biții sunt numerotați de la zero.

    b = V₁₂ ⊕ V₁₃ ⊕ V₁₄ ⊕ V₁₆ ⊕ q₁ ⊕ q₃ ⊕ q₄ ⊕ q₅ ⊕ q₆
        ⊕ [V₆ AND (V₀ ⊕ V₇ ⊕ q₃ ⊕ q₄)]
    V′ = V + g·(2b−1)

[Retestare independentă a regulilor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/check.json) cu unghiurile fixate, pe 3.133.452 de intrări pentru fiecare model. Zero erori de fază și de interval. Zero coliziuni pe fiecare dintre cheile (F, q, V′) și (F, q mod 8, Y, rest mod 4), cu U′ în loc de V′ pentru modelul liniar. Marjele minime rămân 63.973.028 și 38.669.880. Aceste verificări demonstrează că informația necesară pentru recuperare există în cheile matematice. Faza a fost evaluată cu k de referință. Nu am sintetizat decodorul, nu am demonstrat disponibilitatea simultană a firelor lui V după ajustarea treptată și nu am redus încă lățimea maximă a unui circuit complet. Un AND acoperă alegerea semnului, iar deplasarea, recuperarea și curățarea trebuie plătite separat.

Aș căuta un decodor comun pentru g, transport și selecția rutării. [Meuli și colaboratorii](https://arxiv.org/abs/1908.01609) prezintă sinteza cu rețele XOR–AND și optimizarea sub constrângeri de spațiu. Aplicarea aici cere prețurile locale pentru porți, retur și semne. Dacă decodorul sau celelalte etape consumă rezerva, varianta pe 36 de qubiți poate păstra scala obișnuită.

## Reproducere

În acest director, folosiți Python cu NumPy și SciPy, cu un singur fir pentru BLAS, OpenMP, MKL și NumExpr. Sunt necesare directoarele vecine new_linear și chair/fusion36. Pentru reverificarea celor două modele cu parametrii salvați rulați `python -B check.py`. Pentru testul porților celor două împărțiri rulați `python -B virtual.py --full`.

Pentru regenerare, [atlas.py](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/atlas.py) compilează local [slack.cpp](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/next/slack.cpp) cu MinGW g++ pe Windows. Urmează convolution.py, adapt.py, confirm.py, pairs.py, refit.py, scale_probe.py, transfer.py, selector.py și check.py în această ordine. Ecranul preliminar rounding.py este opțional. Fișierul transfer.json conține încercările respinse. Regula finală a controlului este în selector.json. Niciunul dintre prototipuri nu este o depunere KMB completă.
