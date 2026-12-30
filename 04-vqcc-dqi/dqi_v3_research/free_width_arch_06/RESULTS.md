<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 06 · Recuperarea momentelor consumate

**CERTIFIED · 306,231705418 B la 889 Q.** [Arhiva #76](../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne reperul. Are 325.266,923695 T/shot, 325.796 T statice, zero erori pe 307.200 de probe oficiale, 512.000 native și 4.352 istorice. Valorile sunt preluate din arhivă.

**VERIFIED · Am recuperat momentele la nivel algebric și am închis prefixul 0→7 pe porți cu 5.628 T mai puțin dus–întors.** Avem un traseu reversibil pe cuvinte din cele 70 de momente până la valorile pentru Chien. Cele 14 legături rămase au acum două blocuri testate fiecare, cu o schimbare de registre încă neimplementată între ele. Nu avem un scor nou sau o economie netă verificată pe întregul circuit.

[Derivare și limite](chair/DERIVARE.md) · [Rezultate structurate](RESULTS.json) · [Bugete](receipts/budget.json) · [Consiliu](COUNCIL.json) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256)

## 1. Ce am rezolvat

**Recuperarea trecutului.** La gradul m, fie p gradul efectiv al numitorului în ordinea crescătoare a puterilor lui z. La tăietura n păstrăm primele m−p momente și ultimele p dintre cele consumate. Ocupăm exact m cuvinte. Recurența inversă reface toate pozițiile dintre aceste două grupuri. Locurile folosite pentru primele m−p cuvinte sunt înmulțite numai cu coeficienți nuli în proiecția următoare. Astfel folosim aceeași formulă și când p scade.

- [Testul schimbării](receipts/exchange.json) a acoperit 1.299.199 de treceri disponibile la gradele impare 7…33, dintre care 308 cu p<m. Zero diferențe la recuperarea perechii și a momentelor.
- [Coliziunile](receipts/collisions.json) arată de ce contează corecția. La m=5, A=(1007,131,131,1007,0,0), două intrări au aceleași ultime cinci momente consumate și aceeași coadă. Se deosebesc doar la S₁. Prin redimensionarea pozițiilor am construit 4.095 de asemenea perechi. Toate sunt separate prin păstrarea lui S₀,S₁ și a ultimelor trei momente. Pe cele trei familii testate am obținut zero coliziuni în 12.285 de perechi. Dovada generală este în [secțiunea 2](chair/DERIVARE.md).
- [Proiecția directă](receipts/recent.json) calculează E=[A S] pe cele patru poziții următoare după ce primește reprezentarea R. S-a măsurat la toate cele 14 tăieturi, inclusiv reversul și ramura inactivă. Am înlocuit două produse pe parități printr-un singur produs pe poziții consecutive. Noul consumator de E este mai scump. După includerea lui, suma locală a proiecțiilor și pivoților scade cu 10.668 T înainte de a prețui accesul. Această diferență compară interfețe diferite.

**Ieșirea comună spre Chien.** În ordinea polinoamelor în X, cu completarea F și D=FA, am folosit transformarea Φ(Y)=(D′Y)⁻¹ mod A. Ea este propria inversă. K=FΦ(B) dă valoarea dorită la fiecare poziție activă și zero la completare. La retur, D determină gradul. [Testul ieșirii](receipts/involution.json) reproduce amprenta K₇₆ pe toate cele 102.414 probe ale comparației native. Această formulă permite evaluarea întregii ieșiri împreună cu S3. Implementarea pe cuvinte folosește împărțiri cu cost fizic deschis.

**Traseul continuu.** [chain.py](chair/chain.py) a parcurs S → (A,B) → (D,K) → (A,B) → S pe 102.400 de probe din distribuția wₖ², 14 istorice și 664 dirijate. Zero diferențe. Pe lotul ponderat s-au executat 3.177.503 pași unitari, 731 salturi de grad doi și 1.433.600 de transferuri, inclusiv 129.062 cu grad efectiv sub tăietură. [Recipisa](receipts/chain.json) verifică și 579.744 de perechi de vectori de bază pentru transpunerea măștilor la cele 4.026 de puncte. Acestea sunt verificări de algebră. Controlul coerent și fazele întregului circuit rămân de construit.

## 2. Măsurători pe porți

Aceleași intrări fizice, același control furnizat și aceleași ieșiri au fost comparate pentru 0→7. Fiecare variantă a trecut 103.078 de cazuri cu 889 Q, dintre care 102.268 active și 810 conservate pe ramura inactivă.

| Variantă VERIFIED | T dus | T întors | T total | Reducere locală față de runda 05 |
|---|---:|---:|---:|---:|
| [Runda 05](../free_width_arch_05/receipts/seven_rows.json) | 9.927 | 9.927 | 19.854 | 0 |
| [Frontieră mixtă E/H](receipts/hybrid.json) | 8.841 | 8.877 | 17.718 | 2.136 |
| [Acumulare în pivot](receipts/ladder.json) | 8.799 | 8.835 | 17.634 | 2.220 |
| [Astra cu plata amânată a fazei](astra_phase/REPORT.md) | 7.143 | 7.203 | 14.346 | 5.508 |
| **[Astra cu reutilizarea rândului nou](astra_seven/REPORT.md)** | **7.083** | **7.143** | **14.226** | **5.628** |

Cele mai bune două variante recuperează termenii de ordin mic folosind coeficienții rândului deja produs. Sunt alternative. Se folosește numai ultima. [Extinderea directă 0→9](receipts/ladder.json) a costat 31.482 T în implementarea mixtă. După scăderea propriului prefix 0→7 și a rândurilor suplimentare, legătura costă 10.542 T față de ipoteza de 2.748 T. Diferența privește acea implementare.

În 35 de teste locale pe porți, cele 3.749.153.016 perechi semn HMR–intrare au trecut fără diferențe de valoare, fază sau restaurare. Loturile se suprapun. Sunt incluse 28 de blocuri pentru cele 14 tăieturi, două pentru 5→7 și cinci teste de prefix din runda curentă. Contorul nu indică un număr de probe oficiale.

## 3. Cât mai trebuie pentru 285 B

**PROJECTED.** Dacă schimbăm numai prefixul, calculul vechi trece de la 295,129 B la 289,830 B. Auditul a arătat că cei 6.084 T rezervați acopereau normalizarea. Cu păstrarea ei și o ieșire separată la minimul demonstrat de 654 T, scenariul anterior ajunge deja la 290,446 B, încă fără un tarif real pentru acces.

Pentru arhitectura cu R, subtotalul blocurilor regulate este 14.226 T pentru prefix, 47.376 T pentru proiecții și 83.832 T pentru rândurile care le consumă. Totalul de **145.434 T** exclude schimbările B↔R, controlul, salturile și ieșirea. Contabilizăm o singură dată închiderea și redeschiderea pachetului de inversă.

Cu Chien la tariful vechi și cu înlocuirea integrală a normalizării și a S3, rămân **sub 113.316,425 T** pentru tot ce lipsește la 285 B. Dacă se expun separat stările B și R cu auxiliare curate, limitele de rang consumă cel puțin 13.440 T. În acest caz, pentru noua ieșire, control, salturi și depășirea minimului rămân **sub 99.876,425 T**. La 290 B rămân sub 105.187,223 T în aceleași condiții.

Scenariul separat cu vechea normalizare, S3 păstrat și ambele minime de rang dă 281,035 B. Este o limită optimistă în acel model. Nu există un circuit la acest cost. Transcrierea directă a refacerii prin câturi eșuează grav la cost, deoarece numai o parte a înmulțirilor scalare ar consuma 523.320 T. [Ipoteze și calcul](chair/DERIVARE.md)

## 4. Ce merită continuat

Recomand un singur test de integrare la m=7. Din (A,B,T) trebuie produse direct rândurile la gradul 9 și pachetul, fără să expunem nici R nici V. Ținta de comparație pentru ambele sensuri este 2×990+1.890+1.914+4×84=6.120 T, cu pachetul intern. Un rezultat sub acest prag ar depăși schema separată chiar la minimul ei de rang. Trebuie verificate din nou toate valorile, semnele HMR, registrele ocupate și martorii cu grad redus. Reducerea se poate înscrie în buget abia după includerea tuturor tranzițiilor înlocuite.

[Funcționala duală](astra_dual/REPORT.md) elimină materializarea lui V, dar familia cu toți intermediarii expuși este prea scumpă. [Stocarea](astra_storage/REPORT.md) a furnizat coliziunile folosite mai sus. [Transportul între ferestre](astra_stream/REPORT.md) arată că un rezumat autonom cu 24 de biți pierde informație în modelul său. [Regruparea](astra_route/REPORT.md) testează două traversări complete și delimitează costul produselor separate. [Auditul ieșirii](astra_exit/REPORT.md) justifică bugetul comun cu S3. Toate cele șapte lucrări Astra Max s-au reprodus local.

## 5. Reproducere și limite

[replay.ps1](replay.ps1) verifică manifestul și compară registrele. Opțiunea `-CheckOnly` controlează integritatea, `-Full` reface cele zece programe centrale, iar `-Members` adaugă și reluarea celor șapte contribuții. Se folosesc sursele locale și datele din rundele precedente, doar în citire. [Manifestul](RESEARCH.sha256) protejează codul și rapoartele curente. Datele intermediare din tmp se verifică prin [amprenta traiectoriilor](receipts/tape.json).

Cercetare CPU, sub 400 MB pe proces, cu maximum două execuții de calcul simultane și CUDA dezactivat. Fără emitere KMB, verificator oficial sau upload. Condițiile de build nu sunt îndeplinite. [Licență](LICENSE) · [Atribuiri](NOTICE)
