# DQI · Consiliul pentru o arhitectură nouă sub 290B

**Verdict.** Nu avem încă un circuit complet sub 290B. Avem o arhitectură nouă cu o întrebare măsurabilă. Putem obține perechile ordonate de poziții și amplitudini din sindrom, pe rând, în mai puțin de 96.136,386314 T cumulat pentru operațiile lipsă la un vârf global de 877 de qubiți? Acesta este un buget PROJECTED. Prețul efectiv este necunoscut.

**CERTIFIED, exclusiv arhiva.** [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne reperul cu 306,231705418 miliarde, Q=889, 325.266,923695 T/shot și zero erori în 307.200 de probe oficiale. Nu am reverificat circuitul oficial în această rundă. [Auditul anterior](../RESULTS.md) explică suprapunerea loturilor, integrarea phase17 și prețurile etapelor. Noua cale nu presupune păstrarea etapelor S1, S2, S3 sau Chien.

## Ce s-a construit

La fiecare pas dorim să înlocuim ultimele două momente active cu o pereche (x,g), unde x este valoarea poziției în corp și g=xe. Un parcurs reversibil scade contribuția acelei perechi din celelalte momente. Încap exact 70 de cuvinte de câte 12 biți, inclusiv perechile deja extrase. Umplerea cu zerouri tratează greutățile mai mici. Grupăm biții superiori ai pozițiilor, aplicăm faza folosind măștile clasice, apoi revenim în ordine inversă. Am demonstrat că schimbul este injectiv pe domeniul promis. [Demonstrația și costurile](chair/EXCHANGE.md) descriu exact partea lipsă.

| Componentă | VERIFIED, T dus | VERIFIED, T retur | VERIFIED, T total | Q local |
|---|---:|---:|---:|---:|
| Actualizare prin două treceri triunghiulare | 97.104 | 97.104 | 194.208 | 840 |
| Schimbul pentru ultima pereche | 378 | 378 | 756 | 877 |
| Împachetarea pozițiilor | 2.644 | 2.644 | 5.288 | 877 |
| Faza pe lista împachetată, inclusiv toate corecțiile proprii | — | — | 20.125 | 861 |
| **Subtotal al componentelor implementate** | | | **220.377** | **877** |
| Celelalte 34 de schimburi și inversele lor | necunoscut | necunoscut | necunoscut | necunoscut |

**VERIFIED, domeniu.** [Registrul de cost](receipts/shear.json), [semnele fazei](receipts/scan_field.json) și [codul de verificare](chair/shear.py) privesc același lot de 102.400 de probe din distribuția wₖ² și 40 de cazuri dirijate. Pentru fiecare probă aleatoare, scanarea a folosit toate cele 4.095 de măști independente. Am obținut zero nepotriviri la decodarea clasică din sindrom, actualizarea momentelor la frontierele testate, împachetare, fază, restaurare și restituirea fiecărui semn HMR implementat. Scanarea verifică 19.072 de coeficienți HMR per probă, la care se adaugă 5.288 în împachetare dus și retur și 216 în schimbul final dus și retur. Condițiile sunt verificate pentru ambele rezultate ale fiecărei măsurători. În [centralizator](RESULTS.json) sunt 24.576 de coeficienți HMR per probă, adică 2.516.582.400 pe lotul ponderat al acestei căi.

Acest test este compus din module de cercetare. [Referința C++](chair/reference.cpp) citește numai S și folosește o matrice Hankel, o eliminare pivotată și o căutare densă pentru a furniza perechile testelor. Pentru schimburile inverse lipsă folosim momentele de referință. Nici operațiile clasice, nici memoria acestor oracole de test nu sunt contabilizate ca un circuit realizat. Nu am înlocuit Chien din #76 cu o căutare de 20.125 T. Cele două intrări sunt diferite. Nu există o economie netă demonstrată.

## Buget și următorul test

**PROJECTED.** Pentru zero erori, bugetul operațiilor lipsă este strict sub 290×10⁹/(R₀ Q²)−220.377. [Contractul Google, secțiunea III.2](https://arxiv.org/pdf/2610.23832#page=12) și [calculul Fable](fable/REPORT.md) dau R₀=1,1912604648115832.

| Q global ipotetic | Maxim întreg pentru operațiile lipsă, T | Buget mediu orientativ pe fiecare dintre cele 68 de operații, T |
|---:|---:|---:|
| 877 | 96.136 | 1.413,77 |
| 880 | 93.982 | 1.382,09 |
| 889 | 87.649 | 1.288,96 |

**Decizie de cercetare.** Prioritatea este extragerea comună a primelor două perechi, cu contabilitatea reală a inițializării, a revenirii și a informației păstrate între pași. Pentru 877 de qubiți sunt disponibile 37 de fire peste tabloul de 840. O căutare completă repetată pentru fiecare rădăcină ar depăși bugetul chiar și cu numai o poartă taxată pe punct pe dus. O ipoteză mai promițătoare folosește aceeași stare pentru selecție și pentru calculul lui g prin diagonala inversei Hankel. Formula este verificată clasic. Păstrarea matricei dense este exclusă de bugetul de spațiu. Dacă alegerea minimului este prea costisitoare, următoarea arhitectură trebuie să schimbe ordinea ieșirilor și să recalculeze costul împachetării.

**VERIFIED, limite cu ipoteze explicite.** În ordinea cu zerouri la început, un bit al primei poziții poate necesita grad 420. Pentru schimburi independente cu auxiliare resetate, am demonstrat o limită de 7.922 T numai pe dus. [Certificatul](receipts/degree.json) nu exclude ținta. Dacă sindromul este deja restaurat și memoria rămasă depinde numai de suport, o ultimă ștergere gratuită a unei proiecții fixe nenule din valorile brute cere cel puțin 73 de biți laterali. Valorile g au o excepție utilă prin Σg=S₀. [Limitele pentru retur](chair/BOUNDS.md) detaliază exact când se aplică.

## Ce a adus consiliul

**VERIFIED pentru inventar și reluarea scripturilor.** Au lucrat GPT‑6.3 Astra Max, Claude Fable 5.2 xhigh și patru instanțe Gemini 4 Neon Extra. [Bibliografia](LITERATURE.md) are 39 de lucrări distincte menționate cu pasaje consultate de cei patru agenți Neon și 46 în întregul grup, după eliminarea dublurilor și a surselor locale. Am reluat local toate cele șase scripturi. Afirmațiile de prioritate științifică sau de optimalitate globală nu sunt verificate. Rapoartele individuale păstrează ipotezele autorilor. Dacă o cifră diferă, rezultatele de mai jos precizează domeniul validat.

| Autor | Ce rezistă verificării | Decizie |
|---|---|---|
| [Astra](astra/REPORT.md) · [reproducere](receipts/astra.json) | VERIFIED, rang 433 al certificatului și 408 direcții pentru obstrucția interpolantului. | Am păstrat ideea Elias–Fano și am schimbat datele asociate pozițiilor. [Scanarea](chair/SCAN.md) folosește valori directe și o transformare a măștilor. |
| [Fable](fable/REPORT.md) · [reproducere](receipts/fable.json) | VERIFIED, pragul de 290B la Q=889 cere sub 308.026,263129 T. | Un lot fără erori nu demonstrează corectitudinea universală. Pentru singularități rare căutăm și martori dirijați. |
| [Neon, momente](neon_moments/REPORT.md) · [reproducere](receipts/neon_moments.json) | VERIFIED, fracțiile continue au revenit corect în 579 de teste. Programul enumerat are 58.380 produse pe sens. | PROJECTED, 4.903.920 T numai pentru aceste produse dus și retur la 42 T. Înlocuirea directă pierde bugetul. |
| [Neon, fază](neon_phase/REPORT.md) · [reproducere](receipts/neon_phase.json) | VERIFIED, identități Cartier pe 10 cazuri pentru K=0…4. Rangul 256 este observat la K=4 pentru matricea încercată. | PROJECTED, la K=2 prețul de 50.324 T presupune 13.188 de qubiți. Rangul măsurat la alt K nu este o dovadă că orice planificare are acea lățime. |
| [Neon, reversibilitate](neon_reversible/REPORT.md) · [reproducere](receipts/neon_reversible.json) | VERIFIED, pe 15 teste, 12 T au corectat măsurătorile a 35 de produse cu același control și factor. | Sunt necesari operanzii vii. Nu scădem automat acele costuri din returul #76. |
| [Neon, geometrie](neon_geometry/REPORT.md) · [reproducere](receipts/neon_geometry.json) | VERIFIED, 96 de teste pentru identitatea de grad înjumătățit. Inversarea în câtul nesplit a dat 13 contraexemple. | Am corectat distribuția aproximată de raport și am calculat ratele de coliziune prin [numărare](chair/BOUNDS.md). |

**VERIFIED, test adversarial.** Pe [102.400 de probe](receipts/obstructions.json), 786 au avut un minor principal nul, 376 un minor par nul, iar 25.870 au avut un numitor nul în recurența QD testată. Am construit și un suport de greutate 35 cu primii 34 de minori nuli. Acesta invalidează o limită universală de două poziții pentru salt, chiar dacă loturile obișnuite nu conțin asemenea cazuri. Datele nu măsoară o rată de eroare a campionului.

**VERIFIED, o a doua direcție.** Pentru [polinomul cu derivată unitară](chair/DERIVATIVE.md) există cel puțin k+1 alegeri care evită toate rădăcinile nenule false și permit o reprezentare de frontieră de 852 de biți. Testul clasic a găsit o alegere în toate cele [102.400 de probe](receipts/unit_derivative.json). În 38 dintre ele nu a mers niciuna dintre primele 16 alegeri. Nu avem selecția coerentă în buget. Păstrăm rezultatul ca ipoteză algebrică separată.

## Reproducere și limite operaționale

- [Protocolul propriu](replay.ps1) folosește PowerShell 7, Python cu NumPy și psutil, plus MinGW g++ C++20. [Reluarea celor șase contribuții](members.ps1) rulează separat, pe rând, fără acces la rețea. Pentru bugetul Fable este necesar fișierul local de rezultate din #76.
- **VERIFIED, incident de memorie.** Prima rulare a scanării a păstrat tabelele în închiderea recursivă și s-a oprit la 433.811.456 octeți RSS, peste limita de 400.000.000. Lotul incomplet a fost exclus. Am întrerupt ciclul de referințe, am eliberat explicit tabelele și am adăugat [o limită Windows](chair/limit.py) de 295.000.000 octeți pentru memoria angajată per proces de test. Am măsurat separat RSS. Rezultatele păstrate sunt sub plafon. Vârful raportat între execuțiile finale măsurate este 168.583.168 de octeți RSS. [Manifestul](RESEARCH.sha256) identifică sursele și rezultatele, fără copiile de lucru ale articolelor și bibliotecile temporare.
- Codul de cercetare este [Apache‑2.0](LICENSE). [Nota despre surse](NOTICE) separă textele terților de codul original. Am folosit doar CPU. Nu am deschis sau emis un fișier de circuit, nu am executat verificatorul oficial și nu am încărcat nimic pe Kaggle. Directoarele de referință au rămas în citire.
- **Gate de build închis.** Sunt necesare cele 34 de schimburi lipsă în ambele sensuri, lățimea globală demonstrată, semnele HMR pe întregul calcul și economia netă verificată de cel puțin 500 T înainte de a lua în considerare un build.

