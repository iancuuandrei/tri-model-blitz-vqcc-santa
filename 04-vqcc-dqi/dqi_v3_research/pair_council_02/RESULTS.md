# DQI · Consiliul 2 pentru extragerea perechilor

**Verdict.** Am implementat și verificat ultimele trei schimburi E₁, E₂ și E₃, în ambele sensuri. Toate actualizările de momente costă împreună 80.280 T, față de 98.700 T în prima implementare din această rundă și 194.208 T în runda precedentă. Mai lipsesc **E₄…E₃₅ și inversele lor**. Pentru E₄ avem o referință algebrică verificată, fără preț în porți. Nu există încă un scor complet sub 290B.

**CERTIFIED, exclusiv arhiva.** [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne reperul la 306,231705418 miliarde și 889 de qubiți. Nu l-am recompilat sau reverificat. Cele 61 de intrări din [manifestul precedent](../clean_sheet_290/RESEARCH.sha256) corespund fișierelor de pe disc.

## Rezultatul care schimbă bugetul

**VERIFIED, subtotal de module.** Pornim cu 70 de momente ale distribuției discrete. Când obținem un punct x și amplitudinea scalată g, îi scoatem contribuția din prefixul încă activ. Folosim descompunerea propusă de Neon pentru a calcula mai multe puteri ale aceleiași poziții cu produse comune. După primele cinci perechi începem împachetarea progresivă pe 16 grupe. La nivelurile mari păstrăm maximum trei cuvinte de lucru, iar pe parcurs ajungem la cinci fără să depășim vârful de 876. Înainte de E₃ sunt eliberate 81 de fire. [Ordinea și planificarea finală](chair/ORDER.md) · [Integrarea și verificările](chair/FUSION.md) · [Arborele anterior](chair/UPDATE.md) · [Derivările schimburilor](chair/DERIVATION.md)

| Operație | VERIFIED, runda precedentă, T | VERIFIED, această rundă, T |
|---|---:|---:|
| Actualizările de momente, dus și retur | 194.208 | 80.280 |
| E₁ și inversa | 756 | 234 |
| E₂ și inversa | lipsea | 2.224 |
| E₃ și inversa | lipsea | 8.682 |
| Împachetarea și despachetarea | 5.288 | 1.722 |
| Faza măștilor, cu restituire | 20.125 | 19.215 |
| **Subtotal cunoscut** | **220.377** | **112.357** |
| **Vârf al componentelor cunoscute** | **877** | **876** |

Diferența de **108.020 T** față de [planul de lucru anterior](../clean_sheet_290/RESULTS.md) include prețul celor două schimburi noi. Ambele subtotaluri omit schimburi. Nu există o economie netă demonstrată față de #76. Sursa cifrelor este [registrul consolidat](RESULTS.json), cu [detalii pe operații](receipts/fusion_group16.json).

**VERIFIED, câștig incremental.** Față de [varianta precedentă la 133.777 T](receipts/chain_space.json), integrarea directă a actualizării Neon a redus subtotalul la [118.351 T](receipts/fusion_neon.json). Programarea în 32 de grupe a ajuns la [115.501 T](receipts/fusion_early.json). Adaptarea la 16 grupe a mai redus 3.144 T după includerea celor 192 T suplimentare pentru E₃ dus și retur. Subtotalul este acum **112.357 T** la același vârf parțial de 876 de qubiți.

## Ce s-a executat

- **VERIFIED E₂.** 1.112 T pe sens, 387 de măsurători pe sens. Rezolvăm ecuația pătratică printr-o transformare liniară peste biți și alegem punctul mai mic după primul bit diferit. Schema acoperă și cele două valori g egale. [117.798 de cazuri](receipts/e2.json), zero nepotriviri.
- **VERIFIED E₃.** 4.341 T pe sens, 1.072 de măsurători pe sens, vârf local 873 după comprimare. Folosim cubica în caracteristică doi, o secțiune afină pentru rădăcina cubică și două comparații. [110.628 de cazuri](receipts/e3_group16.json), zero nepotriviri. Costul este peste media disponibilă pentru pașii următori.
- **VERIFIED E₄, algebră.** Produsul sumelor din fiecare dintre cele trei partiții în două perechi satisface o cubică. Recuperăm apoi cei doi factori pătratici, inclusiv în cazul în care suma celor patru puncte este zero. [107.558 de teste](receipts/e4_algebra.json), fără erori de valoare, restaurare sau set al rădăcinilor. Nu atribuim acestei referințe o lățime, un preț T sau o verificare HMR.
- **VERIFIED, legături între module.** Am verificat pe același lot de 102.400 de probe din distribuția wₖ² și 40 de cazuri dirijate toate actualizările, împachetarea progresivă, schimburile cunoscute și returul. Am verificat separat [scanarea pe 16 grupe](receipts/phase16.json) pe toate cele 4.095 de măști independente ale fiecărei probe, cu aceleași amprente ca în verificarea anterioară. La interfață, starea de 750 de fire coincide bit cu bit. Registrul compus conține 31.745 HMR pe probă, adică 3.250.688.000 de coeficienți verificați pe lotul ponderat. Nu adunăm loturile suprapuse. Nu sunt probe oficiale.
- **Limită esențială.** Până la E₃, testul introduce din datele de referință perechile corecte. La revenire introduce sufixele de două momente de referință. O realizare cuantică trebuie să producă aceste date din starea vie, să plătească fazele și să-și elibereze auxiliarele. Costurile și lățimea acestor operații lipsă sunt necunoscute.

## Criteriul pentru alegerea următorului algoritm

**PROJECTED.** Pentru zero erori și R₀=1,1912604648115832, calculat anterior conform [contractului Google](https://arxiv.org/pdf/2610.23832#page=12), suma tuturor etapelor lipsă trebuie să fie strict sub 290×10⁹/(R₀ Q²)−112.357.

| Q global ipotetic | PROJECTED, plafon întreg pentru toate schimburile lipsă | PROJECTED, medie per operație din cele 64 |
|---:|---:|---:|
| 876 | 204.879 T | 3.201,24 T |
| 877 | 204.156 T | 3.189,94 T |
| 880 | 202.002 T | 3.156,28 T |
| 889 | 195.669 T | 3.057,33 T |

La Q=876 sunt disponibile inițial 36 de fire peste cele 840. E₃ a beneficiat de 81 de fire eliberate prin comprimarea pozițiilor deja cunoscute. Un selector pentru E₃₅ nu are acces la acestea. Nici prețul, nici spațiul pasului cubic nu se extrapolează la primul pas.

**VERIFIED, excludere condiționată.** Am demonstrat că alegerea unei transformări dintr-o familie fixă de filtre binare liniare care păstrează poziția pe orice singleton are nevoie de cel puțin 186 de biți de indice pentru a reduce 35 de puncte la cel mult două și de 185 pentru cel mult trei. [Demonstrație](chair/FILTERS.md) · [Certificat](receipts/filters.json). Aceasta elimină varianta în care tot indicele încape în spațiul auxiliar inițial. Nu exclude filtre alese progresiv, date mutate în loc sau transformări care schimbă punctele.

**PROJECTED, metodă densă.** Recalcularea independentă a unui produs matrice–vector dens la fiecare r de la 4 la 35 necesită 14.896 de produse dacă taxăm fiecare intrare separat. La 42 T înseamnă 625.632 T doar pe dus, chiar cu matricile gata pregătite. Este un cost al metodei descrise. Nu este o limită pentru structuri Hankel sau luarea în comun a mai multor ieșiri.

## Ce au adus agenții

- [Astra](astra/REPORT.md) a verificat actualizarea a două perechi prin fracții N/D și revenirea pe 5.270 de prefixe în 155 de cazuri. Am reprodus independent [rezultatul algebric](astra/EVIDENCE.json). La 35 de puncte, accesul afin simultan la N,D și două perechi întregi cere cel puțin 888 de fire în reprezentarea analizată. **PROJECTED**, programul inițial al agentului avea 257.253 T înaintea conversiei și selecției. Dacă toate cele 102 apeluri de tip E₁ admit înlocuirea de 378→117 T și se folosește noua împachetare, proiecția devine 229.347 T. Cele două economii nu pot fi transferate automat, iar această proiecție nu intră în registrul principal.
- [Neon, subspații](neon_split/REPORT.md) a verificat [93 de cazuri algebrice](neon_split/evidence.json). Merită păstrată ideea de a selecta un prefix în algebra locatorului prin idempotenți și de a recupera amplitudinea prin produsul scalar cu momentele. Un singur astfel de scalar nu poate testa dacă o grupă este vidă, fiindcă valorile se pot anula. Materializarea unui operator de 420 de biți pe lângă 840 de biți depășește bugetul în această variantă. Costul de 543 de înmulțiri pentru îmbinarea echilibrată este într-o singură direcție, de la perechi date.
- [Neon, retur](neon_return/REPORT.md) a separat absorbția amplitudinii de ștergerea poziției. În [auditul propriu](chair/RETURN.md) am folosit transferul de 117 T. **VERIFIED** pe 102.400 de probe ponderate și 76 dirijate, blocurile cu poziția dată sau păstrată au costat 101.082 T pe sens, cu zero erori de valoare și de fază internă. **PROJECTED**, dacă folosim această reprezentare pe ambele sensuri, rămân 90.943 T întregi pentru conversii și tratarea pozițiilor la Q=876. Argumentul de grad 420 pe momente nu se transferă direct la coeficienții locatorului. [Contraexemplul condiționat](receipts/degree_ro.json) arată exact de ce.
- [Neon, produse simultane](neon_fusion/REPORT.md) a găsit planul inițial de 41.637 T pe sens, pe care l-am reprodus în secvența curentă și îmbunătățit la 40.212 T. [Auditul afirmațiilor auxiliare](receipts/fusion_limits.json) confirmă contraexemplul Newton, corectează rangul la min(B,35−B) și restrânge afirmația despre măștile locale pentru suporturi ordonate.
- [Neon, ordonare](neon_order/REPORT.md) a propus o reprezentare pe 16 grupe, o variantă complet neordonată și o selecție după rangul numărat de la dreapta. [Auditul și integrarea](chair/ORDER.md) confirmă că 16 grupe ajung pentru fază. Ordinea în interiorul fiecărei grupe este liberă pentru scanare. Pentru selecția diadică, o permutare fixă este suficientă. [Testul de revenire](receipts/dyadic.json) arată că planificarea alternativă costă 1.632 T în plus în componentele cunoscute. Selectoarele ei trebuie să economisească mai mult de atât ca să devină preferabilă.
- Consiliul s-a încheiat cu cinci rapoarte livrate, de la Astra și cele patru instanțe Neon. Fable 5.2 a respins automat cererea de analiză a limitelor. Nu am relansat-o și nu am înlocuit modelul.

**Decizie.** Prioritatea este un selector care produce mai multe poziții din aceeași stare calculată din momente. Prima probă utilă este E₃₅ împreună cu E₃₄ și inversele, cu prețul complet al inițializării. O altă ordine de ieșire e acceptabilă dacă include și costul corespunzător pentru fază. E₄ oferă un test al valorii pentru interfața mică. Repetarea unei rezolvări dense la toate nivelurile nu încape în buget.

## Reproducere

[Protocolul PowerShell](replay.ps1) rulează testele proprii, verificarea rezultatului Astra și integrările pe 32 și 16 grupe ale programelor Neon prin [limitatorul de resurse](guard.py). Sunt necesare PowerShell 7.5+, Python cu NumPy și psutil și directorul precedent în citire. Codul este [Apache‑2.0](LICENSE). [Manifest](RESEARCH.sha256). Scripturile de cercetare folosesc exclusiv CPU. Măsurătorile RSS sunt în registrul JSON. Nu am emis niciun circuit, nu am executat verificatorul oficial și nu am făcut upload. Pragul de build rămâne închis.
