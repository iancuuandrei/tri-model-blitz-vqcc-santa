# Auditul returului cu polinoame de recurență

**Decizie.** Am preluat formula de la [Neon](../neon_return/REPORT.md), cu o verificare nouă pentru ambele direcții. Absorbția amplitudinii este posibilă când poziția se păstrează până la sfârșitul pasului. Selectarea acelei poziții pe dus, ștergerea ei la retur și conversia inițială și finală rămân operații deschise. Nu folosim concluzia generală de imposibilitate din raportul inițial.

## 1. Ce am verificat

În ordinea de absorbție descrescătoare a punctelor y, cu umplere (0,0) la sfârșit, punem σ(z)=∏(1+yz) și Ω(z)=σ(z) Σᵢ Sᵢ zⁱ. După adăugarea unei valori h=ye la poziția y, cu polinoamele vechi în partea dreaptă, avem

    σ_nou = (1+yz) σ
    Ω_nou = (1+yz) Ω + h σ.

Pentru r−1 puncte deja absorbite, inversăm ordinea coeficienților folosind gradul nominal r−1 pentru σ. Împărțirea sintetică la X+y produce restul D=∏(y+yᵢ). Dacă y este real, D este nenul prin distinctivitate. Dacă D este zero, y este o poziție de umplere și h este zero. Schimbul (D,h) ↔ (D,hD) se poate face cu [noul transfer](retain.py) de 117 T. Nu este necesară o împărțire neliniară separată pentru fiecare coeficient. Factorul (1+yz)²=1+y²z² permite completarea locatorului prin actualizări la distanță doi.

[Sursa testului](return_ro.py) folosește un calcul direct al recurenței pentru comparație, apoi înregistrează separat porțile de absorbție și operațiile inverse. Comparăm după fiecare pas întregul vector σ și Ω, iar la despărțire restabilim h. Verificarea măsurătorilor privește exclusiv transferurile interne. Cuvântul y rămâne viu. Nu am ascuns o măsurătoare HMR a lui y în pasul de test.

| Operații într-un sens | VERIFIED, preț T |
|---|---:|
| 1.751 de produse obișnuite și 561 cu Frobenius | 97.104 |
| 34 de transferuri a câte 117 T | 3.978 |
| **Subtotal condiționat de pozițiile disponibile** | **101.082** |

Prima poziție și prima valoare se identifică direct cu primele două cuvinte ale fracției. Noul preț scade cu 8.874 T pe sens față de registrul agentului, care folosea 378 T pentru fiecare transfer. Cele 36 de fire temporare pentru transfer și cuvântul temporar de 12 biți pentru completarea polinomului apar în momente diferite.

**VERIFIED, domeniu.** [Registrul independent](../receipts/return_ro.json) tratează blocuri cu poziția dată la despărțire sau păstrată la absorbție. Pentru fiecare astfel de bloc, vârful este 876 de qubiți. Am verificat 102.400 de probe din distribuția oficială, 40 de cazuri comune și 36 de cazuri cu toate greutățile. Nu au apărut erori de valoare sau semne interne neplătite. Cele două direcții au însumat 334.233.600 de coeficienți HMR verificați pe lotul ponderat. Am întâlnit 306.947 de apeluri cu ambii operanzi nuli în fiecare direcție pe lotul extins. Acest preț presupune că o operație între două blocuri eliberează sau furnizează poziția. Testul reutilizează pozițiile din datele de referință. Dacă se păstrează toate cele 34 de cuvinte în plus, ar trebui 408 biți de stocare la final. Dacă se măsoară, costul corecțiilor este necunoscut.

**PROJECTED.** Pentru varianta care folosește aceleași operații și la despărțire, împachetarea de 4.004 T și faza de 20.125 T, subtotalul ar fi 2×101.082+4.004+20.125=226.293 T. La un vârf global ipotetic de 876 de qubiți rămân sub 90.943,432078 T (rotunjit în jos la șase zecimale) pentru cele două conversii și selectarea și ștergerea pozițiilor. Acesta este un buget alternativ. Nu îl adunăm la subtotalul din reprezentarea cu momente.

## 2. De ce argumentul de grad trebuie restrâns

**VERIFIED, contraexemplu la transferul direct al demonstrației.** Fixăm r puncte x₁<…<xᵣ. Amplitudinile pot varia, inclusiv anulând oricare punct. Atunci poziția de extras, cu convenția de umplere din Eᵣ, este x₁ atunci când toate valorile sunt nenule și zero altfel. În coordonatele momentelor, intrările sunt liniare în amplitudini și familia dă efectiv grad 12r pentru o proiecție care distinge x₁ de zero.

În reprezentarea rațională însă, chiar unul dintre biții de intrare poate avea acest grad. Coeficientul σᵣ este produsul P=∏ xᵢ dacă toate punctele sunt prezente și zero altfel. Pe familia fixată avem deci

    y = (x₁ / P) σᵣ.

Înmulțirea cu acea constantă este binară liniară. Pentru fiecare familie fixată, valoarea se poate obține printr-o aplicație de grad unu în coordonatele disponibile. Am verificat [408 familii](../receipts/degree_ro.json), câte 12 pentru fiecare r din 2…35, în [certificatul local](degree_ro.py). Coeficientul depinde de suport. Nu am obținut o singură aplicație liniară universală. Exemplul arată de ce argumentul formulat pe intrări liniare în g nu se aplică automat când σ este deja prezent. Nu includem în registru limitele de cost asupra tuturor circuitelor intercalate din raportul agentului.

## 3. Ce se poate păstra pentru următoarea arhitectură

Dacă σ pentru reziduul de cel mult r−1 puncte este disponibil în același timp cu primele 2r−2 momente, relația σ² Σᵢ Sᵢzⁱ=σΩ dă

    S₂ᵣ₋₂ = Σᵢ₌₁…ᵣ₋₁ σᵢ² S₂ᵣ₋₂₋₂ᵢ
    S₂ᵣ₋₁ = Σᵢ₌₁…ᵣ₋₁ σᵢ² S₂ᵣ₋₁₋₂ᵢ.

În dreapta cele două expresii nu se folosesc reciproc, iar pătrarea coeficienților este liniară. Acest lucru permite o corecție de fază biliniară când operanzii rămân disponibili. Nu furnizează gratuit locatorul și nici un loc pentru acesta. [Datele inițiale](../neon_return/evidence.json) includ 18.428 de verificări ale identităților.

