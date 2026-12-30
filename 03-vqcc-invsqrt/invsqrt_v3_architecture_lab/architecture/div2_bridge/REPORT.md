# InvSqrt pe 36 de qubiți. Integrarea celor 12 biți în DIV2

**Cea mai ieftină integrare testată costă 41.056 de produse suplimentare, față de bugetul strict de 73,2782568.** Scorul așteptat al circuitului complet este **1.533.377,98**. Același calcul pornit după DIV2 și după codificarea scării economisește 644 de produse. Referința [fusion36](../chair/fusion36/output/invsqrt.kmb) rămâne cea mai bună, la 59.791,84.

Am verificat cinci circuite complete pe toate cele 3.133.452 de intrări cu verificatorul oficial local și cu VQK. Fiecare a folosit o realizare a măsurătorilor per intrare. Pentru cele trei variante cu cod pe patru biți am verificat suplimentar faza exactă a fiecărei intrări și restaurarea tuturor firelor cu un cititor KMB independent pe Windows. Am păstrat aceeași tabelă W12, aceleași unghiuri și aceeași bază de 36 de qubiți. Nu am trimis nimic la concurs.

## Cost pe circuit complet

| Variantă | Produse suplimentare | Scor așteptat | Google local | VQK local |
|---|---:|---:|---:|---:|
| [Două părți, în DIV2](integrated/cost.json) | 107.766,625 | 3.934.960,48 | 3.934.960,46 | 3.934.960,70 |
| [Două părți, după DIV2](after_div2/cost.json) | 105.606,625 | 3.857.200,48 | 3.857.200,39 | 3.857.200,65 |
| [Patru biți, rămân două rânduri](packed7/cost.json) | 41.060 | 1.533.521,98 | 1.533.522,27 | 1.533.521,89 |
| [Patru biți, rămâne un rând](packed8/cost.json) | **41.056** | **1.533.377,98** | **1.533.377,98** | **1.533.378,17** |
| [Patru biți, după DIV2](packed_late/cost.json) | 40.412 | 1.510.193,98 | 1.510.194,11 | 1.510.194,04 |

Costul suplimentar este exact termenul care lipsea în studiul anterior. Cele 1.283 de produse din exteriorul corecției și cele 14,5 pentru incrementarea octetului superior erau deja incluse în buget. Controlul de 59.791,84 folosește o altă arhitectură și nu intră în suma de mai jos.

~~~text
Conversia completă                         41.056 + 14,5 = 41.070,5
Aritmetica integrală                  1.283 + 41.070,5 = 42.353,5
Faza, inclusiv poarta T directă                           240,3328543
Scor așteptat                 36 × (42.353,5 + 240,3328543) = 1.533.377,98275
~~~

Verificatorul execută operațiile condiționate conform măsurătorilor. De aici rezultă micile diferențe între scorurile locale și valoarea așteptată calculată din KMX. [Rezultatele și hashurile](results.json) includ identificatorul fiecărui KMB.

## Ce s-a integrat efectiv

Scriem P = 2048H + 64j + l, cu 0 ≤ j < 32 și 0 ≤ l < 64. La ieșirea din rândul −3, t = 32H + j este deja disponibil. DIV2 mai are de produs cele șase cifre ale lui l. Am păstrat W12 din experimentul precedent și am factorizat-o astfel

~~~text
m(H) = min W12(32H + i) pentru 0 ≤ i < 32
e(t) = W12(t) − m(H)
A = 2l + 3e(t)
z = A mod 128
σ = floor(A/128)
j′ = (j + σ) mod 32
D = 128(j + σ) + z + 3m(H)
Z = D mod 4096
c = floor(D/4096)
U = 4096(H + c) + Z
~~~

Diferența e este între 0 și 16. Valoarea 16 apare la două adrese fizice, 4096 și 4128. Am reprezentat celelalte valori pe patru fire. Pentru cele două excepții, circuitul injectează separat termenul lipsă de 48 în A.

În [packed.py](packed.py), citirea lui e pornește în interiorul recurenței DIV2. Fiecare semn folosit pentru ultima oară primește XOR-ul de propagare al adunătorului pe firul său. Adunătorul care urmează omite aceste porți deja executate. Identitatea floor(3e/2) = e + floor(e/2) permite folosirea aceluiași registru pentru ambele contribuții. Bitul de paritate al lui e devine direct Z₀. Transportul și adunarea lui 3m(H) se finalizează după ultima cifră și codificarea scării. La retur, cele patru XOR-uri sunt inversate înainte de refacerea fazelor asociate scării și restului DIV2.

Pentru refacerea lui σ calculăm e′ = e(32H + j′). O preimagine fără trecere în celula vecină există exact când z și e′ au aceeași paritate și z ≥ 3e′. Pe ieșirile valide, o diferență de paritate implică σ = 1 și z < 48. Astfel folosim comparația

~~~text
σ = [floor(z/2) < e′ + floor(e′/2) + 32 × ((z XOR e′) AND 1)].
~~~

[receipts.py](receipts.py) verifică această identitate, suma, ambele proiecții și absența coliziunilor pe toate cele 524.288 de cuvinte P, inclusiv cele pe care intrările fizice nu le ating. Cele 512 praguri pentru transportul global sunt calculate la compilare și sintetizate în porți în [compare_block](packed.py). Simularea nu introduce valori în registre pe parcursul execuției circuitului.

## De ce integrarea pierde

[Am variat punctul de pornire](placements.json) fără să schimbăm funcția numerică. Dacă mai rămân 6, 5, 4, 3, 2 sau 1 rânduri, costurile suplimentare sunt respectiv 41.095,5, 41.084, 41.074, 41.066, 41.060 și 41.056. Pentru cele șase poziții am măsurat porțile emise în ambele sensuri. Am exportat și verificat complet ultimele două poziții și varianta de după DIV2.

În punctul cel mai ieftin din interiorul împărțirii, 31 de fire sunt ocupate înainte de citirea celor patru biți. După împărțire și comprimarea scării sunt ocupate 29. Cele două auxiliare disponibile în plus reduc costul citirii înainte de la 10.665 la 9.897. Ștergerea la retur urcă de la 1.510 la 1.634. Diferența netă este de 644 de produse. La ultima poziție testată, rândurile aritmetice DIV2 au același cost total de 250,5 în ambele variante.

| Operație, în varianta integrată cea mai ieftină | Dus | Retur | Total |
|---|---:|---:|---:|
| Generarea codului local și ștergerea lui | 10.665 | 1.510 | 12.175 |
| Adunarea locală și reconstituirea biților | 308 | 7.189 | 7.497 |
| Actualizarea lui j | 5 | 5 | 10 |
| Refacerea transportului local σ | 0 | 12.801 | 12.801 |
| Adunarea lui 3m(H) | 1.816 | 2.062 | 3.878 |
| Refacerea lui c | 0 | 4.695 | 4.695 |
| **Total suplimentar** | **12.794** | **28.262** | **41.056** |

Într-o descompunere separată, [placements.py](placements.py) atribuie 39.498 de produse operațiilor de tabel, 1.080 celor două excepții și 478 aritmeticii rămase. Pentru această atribuire suprimă pe rând emisia fiecărei categorii, menținând alocarea. Aceste măsurători parțiale sunt diagnostice. Limita de 41 din analiza anterioară privea o altă separare a operațiilor și nu prezice costul sintezei.

**Decizie.** Aș abandona implementarea bazată pe citirea exactă a lui W12. Chiar și cele 478 de produse aritmetice rămase după excluderea tabelelor și a celor două excepții depășesc bugetul de 73,28. Rezultatul privește adunătoarele, codificarea și sinteza testate. O recurență care produce direct cifrele corectate poate avea alt cost.

## Reproducere

În directorul div2_bridge, cu Python, NumPy și SciPy, verificarea rezultatelor incluse se face prin prima comandă. Celelalte comenzi reconstruiesc circuitele și compară momentele la care se poate începe corecția. Păstrați aserțiunile Python active.

~~~text
python -B receipts.py
python -B build.py --sample 4096
python -B build.py --late --sample 1600
python -B packed.py --point -7 --sample 4096
python -B packed.py --point -8 --sample 4096
python -B packed.py --late --sample 2048
python -B placements.py
~~~

Pentru reluarea verificatoarelor locale sub Linux, setați VQCC_BASE la proiectul VQCC și VQK_BINARY la executabilul VQK. [official.sh](official.sh) folosește verificatorul oficial nemodificat, un eșantion la fiecare x și o conversie KMX → KMB comparată octet cu octet. Fără REVERIFY=1 reutilizează rezultatele deja salvate și verifică hashurile.

~~~text
REVERIFY=1 bash official.sh integrated after_div2 packed7 packed8 packed_late
~~~

Pentru reluarea independentă pe Windows, folosiți un compilator C++20. Fiecare fișier native.json din variantele pe patru biți provine din executarea de mai jos pe KMB-ul corespunzător. Fișierul temporar expected.bin se generează local, ocupă 75.202.848 de octeți și conține unghiul așteptat, referința și toleranța pentru fiecare x.

~~~text
python -B oracle12.py
g++ -std=c++20 -O3 -march=native -pthread replay.cpp -o replay.exe
./replay.exe packed8/invsqrt.kmb expected.bin 3 22733
~~~

Codul pornește de la implementările locale new_linear, paircost, chair/fusion36 și rethink_rate. Cititorul KMB adaptează grid_pairs/readback.cpp. Licențele și atribuirile de bază sunt păstrate în chair/fusion36.
