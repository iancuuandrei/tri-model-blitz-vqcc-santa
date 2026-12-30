<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 2 · Revizie oarbă B · sisteme și compilator

**CERTIFIED · #89, rezultat preluat.** 3/3, 267.477.822,73494348 puncte, 3.817 CCX/trecere, 128 qubiți ANGLE. Nicio stivă nouă nu are certificare.

**Nu recomand încă o antrenare integrală.** Graful nu furnizează tabelele de tranziție.

**VERIFIED · costuri.** Am construit patru familii sintetice cu 15 circuite, cinci parități de semn, 22 de coordonate libere și opt parități LSB între benzi. Costurile exacte din tabel sunt ale acestor construcții. Costul unui nou tabel FCIDUMP nu poate fi dedus din forme.

| Stivă | Decizie | CCX propuse | Bază¹ | Corecții | CCX totale | Scor PROJECTED |
|---|---|---:|---:|---:|---:|---:|
| 1A | KILL | 3520 | 4232 | +575 | 4807 | 304.658.649,9 |
| 2A | REVISE | 2600 | 2430 | +779 | 3209 | 216.875.318,4 |
| 2B | REVISE | 2240 | 2452 | +779 | 3231 | 244.839.048,3 |
| 2C | REVISE | 2450 | 2332 | +779 | 3111 | 214.864.166,4 |

¹ Același program fără corecțiile separate. Scorurile presupun îndeplinirea criteriilor chimice și λ din propunere, 46,86 la 1A/2B și 46,88 la 2A/2C. `verify.py:389–516,546–555` dă `λ (T_nl + 2·CCX_trecere) Q_total`. Perechile `(T_nl,Q_total)` sunt (6439,405), (5444,390) și (5530,390) pentru 1A/2B, 2A și 2C.

## Unde cedează bugetul

- **VERIFIED · 1A.** `284 + 2×271 + 12×230 = 3586`. Chiar cu 12×228 și reducerea medie ipotetică de 2,5 rămân 3559,5. D20 cere m≤20. D19 la r=8 are m=22 și folosește opt controale pure în plus. KILL pentru suma 3520 la prețurile citate. **PROJECTED** 3586 ar da 258,314 M înaintea excepțiilor.
- **VERIFIED · 2B.** `2240 − 14×149 = 154` pentru prima încărcare. #89 cere 284. Totalul devine 2370. Cu 12 tranziții și încă doi lideri de 271 rezultă 2614. Nici 14×141 + 284 = 2258 nu ajunge la 2240. **PROJECTED** 2370 ar da 212,158 M.
- **PROJECTED · 2A/2C.** Pentru <200 M, la 14 tranziții cuplate și primul circuit din construcția mea, rămân 317/372 CCX pentru toate excepțiile, în medie 22,64/26,57. La 12 tranziții, baza ajunge la 2794/2696 față de plafonul 2747/2704. Aș testa întâi 2C pe CPU, cu același cod pe toate băncile. Păstrați #89 până la verificarea cuvintelor, fazelor și chimiei.

## Ce am verificat

**VERIFIED · lățime.** `A=76+RB` cere 11 qubiți de selecție, cinci cuvinte de câte 7 și lasă 82 auxiliari. Baza ANF pe `h=adresă>>4` are H=93/92/87 elemente. Un follower plătește `H−1−7−5=80/79/74` produse înalte. Împart cei șapte biți în 4+3. Cele 13 produse interne rămân disponibile. Fiecare combinație liniară de produse între grupe se șterge prin HMR și câte un CZ condiționat pe termen, cu zero qubiți noi. La H=93 eliberez un rând înainte de al treilea produs jos. Ultima pereche cere cel mult 44 direcții plus cinci indicatoare, sub cele 66 locuri rămase pentru produse între grupe. Vârfurile pe follower sunt 128/128/123. Prima încărcare atinge 128 la toate formele și nu presupune cuvinte utile. Costă `H−8 + 11 + 240 + reîncărcări` cu 30/23/0 reîncărcări, deci 366/358/330. Liderii 271–284 din #89 sunt ipoteze optimiste de transfer.

**VERIFIED · Split-L.** În biții `a,b,c,d` ai indexului jos cu biții 2 și 3 inversați, iau `p=ab, q=cd, r=pq`. În `(u⊕g)(v⊕f) = uf ⊕ vg ⊕ uv ⊕ fg`, termenii puri se corectează cu CNOT. Pentru o parte din MSB înlocuiesc `p` cu `p⊕r`. Uniunea are rang 7, fiecare bit are numai șase coeficienți independenți. La H=93 rezultă `80+3+66=149`. Este o construcție proprie cu restricția de cuplare din D15. A șaptea funcție independentă pe 15 MSB adaugă 15 scrieri, deci 164. Un exemplu cu spații disjuncte de rang 7 și 6 costă `80+9+4×15+3×7=170`. La H=92 se scade un CCX, iar la H=87 se scad șase.

**VERIFIED · băncile.** `verify.py:194–197,284–287` plasează rândurile 0–75 primele. Banca 4 conține 64–75 **și 76–79**. În coordonatele inversate cele patru rânduri protejate au c=d=0. Rămân 15 coeficienți neconstanți în fiecare din primele patru bănci și 12 în banca mixtă. În același cod decuplarea costă **+0**. Pentru corecții arbitrare aplic după nucleu scrieri cu indicatorul băncii, extras din baza existentă, și o funcție joasă.

- La L=15 cu opt parități ancorate plătesc cel mult 40 de scrieri, sau 50 la m=20. Păstrarea simultană a tuturor produselor la H=93 ar cere 46+80+11=137 qubiți, sau 129 chiar cu opt controale suplimentare. Gruparea 5+5+5 depinde de ordinea eliberărilor. După eliberarea bazei înalte, programul meu reface opt produse și plătește +48 la rang 8 pe toate băncile. O tranziție a costat +47. Folosește 176 scrieri principale în locul factorizării dependente de tabel din #89. La 5+5+5 cu parități folosite drept controale, corecția unilaterală nu repară controale deja invalide în sens invers.
- La Split-L fie C spațiul corecțiilor obligatorii de paritate, Fᵢ spațiul liber pe grupa de biți și n=15 sau 12. Completez C simultan modulo cele două spații până la dimensiunea `maxᵢ(n + rang C − rang(C + Fᵢ))`. La fiecare pas există un vector în afara reuniunii a două subspații proprii. Plata efectivă este numărul măștilor de ieșire nenule plus opt produse joase refăcute o singură dată. Două exemple de rang complet cer exact **+53** (45+8) și **+80** (72+8). În proba cu date pseudoaleatoare am obținut +55…+57 pe tranziție, total +779. Am folosit aceeași inițializare pseudoaleatoare și aceleași parități pentru cele trei forme. Aceste valori nu sunt limite universale.

**VERIFIED · metodă.** 174.000 tranziții direcționate pe cele patru familii, comparație bit cu bit pe adrese legale, reluare inversă până la zero, verificarea fiecărui coeficient de fază al bazei. Alte 104.400 de tranziții aparțin probelor individuale. Verificarea este algebrică. Ultima execuție prin guard a durat 4,515 s după obținerea mutexului, cu vârf RSS de 36.986.880 octeți. `receipt.json` conține rangurile, ocuparea la fiecare grupă, SHA-256 și memoria procesului. `verdict.json` include scenariile pentru 12–14 tranziții și plafoanele.

## Verificator și hardware

**VERIFIED · interfața.** `circuits.py:87–102,168–188,263–266,419–429,445–447,533–557` primește obiecte Kickmix și fișiere KMX sau KMB. Filtrul textual respinge Z_POW. Chiar și pentru KMX, `verify.py:582–590` cere digestul prin `to_file(...,format="kmb")`. Numărul de qubiți vine din `Circuit.num_qubits`. Un bit clasic de măsură refolosit și o condiție clasică nu cer qubit nou. Am presupus că PUSH se închide local cu POP. Simulatorul resetează starea între circuite. La 64 repetări sunt 94.272/93.568/89.088 shot-uri pe salt, aceleași shot-uri în ambele sensuri. Un CCZ condiționat de un HMR echitabil costă în medie 0,5 pe trecere. În 64 de cazuri booleene am obținut zero erori, iar fără CCZ am obținut 4. La gradul patru, o condiție PUSH cu un qubit reciclat a dat 0/256 erori și un cost mediu suplimentar de 1. Mutarea corecției CZ în afara condiției a produs 16/256 erori. **PROJECTED** Câștigul de 2,5 din D20 este o valoare așteptată, cu fluctuații de la un salt la altul. Extensia Kickmix lipsește în mediul izolat. Codurile binare CCZ_IF/PUSH_CONDITION sunt **neconfirmate**. Nu le-am creditat în totaluri.

**VERIFIED · unități.** Maximul #89 este 955.808 **KiB** = 933,40625 MiB. Marja la 960 este 26,59375 MiB. Limita istorică `ulimit -v` era 3 GiB de spațiu virtual. **PROJECTED** Față de #89, creșterea unei copii FP64 `RC×76²` adaugă 7,27 MiB la 2A și 16,61 la 2C. Două copii simultane duc sensibilitatea la 947,95 și 966,63 MiB. Etapa simulării păstrează vederi `table[0]` din 15 loturi de circa 51–54 MiB cumulat. Simularea și evaluarea chimiei sunt succesive. Cele 14 tranziții nu multiplică aria de lucru cu 14. Contează instrucțiunile rezidente, indicii de biți și alocatorul. Nicio formă nouă nu are garanție de 960 MiB.

**PROJECTED · RTX 5050.** D16 validează formula gradientului pe CPU. 2,55 GiB reprezintă un buget de proiectare, cu 972,8 MiB până la 3,5 GiB. Inventarul meu de tablouri împachetate însumează 228–240 MiB înainte de temporare, context, biblioteci și memorie rezervată. Un singur tensor FP64 `R×B×C×76²` materializat ar adăuga 1.588–2.278 MiB. Patru tablouri dense `76⁴` adaugă 1.018 MiB. Calculați pe blocuri cu 2.926 de perechi și refolosiți tampoanele. Pentru două înmulțiri dense, efortul `4×2926²×RC` este 13,94/19,59/26,85 GFLOP pe evaluare. 2C cere aproximativ 1,93× calculul lui 2B doar pentru aceste operații. Înainte de extindere, măsurați după încălzire vârfurile alocate, rezervate și ale procesului, plus timpul sincronizat pe evaluare și pe refacerea discretă. Timpii #89 de 43,17–58,16 s măsoară verificarea pe CPU. Durata antrenării rămâne necunoscută.

Reproducere în acest director cu mediul din BRIEF și `python -I -B ..\guard.py check.py`.

