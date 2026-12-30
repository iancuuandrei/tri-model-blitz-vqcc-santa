<!-- SPDX-License-Identifier: Apache-2.0 -->
# D-CHEM-0026 · Două produse mixte cu un CCX

**GO pentru co-antrenare. NO-GO pentru înlocuirea directă a tabelului.** Am folosit doar tranziția `k=7` (indexare de la zero), coloanele 30–34 → 35–39. Pentru A=1.462 am trunchiat primul exemplu la 1.462 de rânduri. Acesta este un test de dimensiune.

**CERTIFIED** se referă exclusiv la rezultatele sursă comunicate în mandat. Nu am rulat evaluarea chimică sau certificarea. **VERIFIED** înseamnă simulare locală a porților explicite. **PROJECTED** acoperă extrapolarea la 15 loturi și eventuala păstrare a acurateței.

## VERIFIED · Mecanism

Scriu `h=a>>5`, `s=a₄`, `l=a&15`. În GF(2), pentru două funcții superioare `u,v` și două inferioare `p,q`,

```
(u ⊕ q)(v ⊕ p) ⊕ uv ⊕ pq = up ⊕ vq.
```

O poartă CCX aplică produsul din stânga. Absorb `uv` și `pq` în tabelele pure cu CX, dacă bazele ANF le conțin. În familia de antrenare aleg `u=θ₀(h)`, `v=θ₀(h)⊕θ₁(h)`, `q=s·p(l)`. Rezultă `θₛ(h)·p(l)`. Fiecare coeficient θ poate fi ales independent în fiecare bancă de 16. Masca de ieșire se aplică prin conjugare cu CX inclusiv pentru un registru inițial arbitrar. Nu folosesc qubiții cuvintelor ca spațiu curat.

**Definiție locală.** `L16` este rangul variației pe 16 poziții după scăderea prin XOR a primei poziții din fiecare bancă. Echivalența cu `L` din compilatoarele anterioare rămâne neconfirmată. `d` este numărul coeficienților locali independenți pe bancă, verificat prin rang inclusiv pe ultimul fragment. Varianta `local` are toate cele L16 moduri locale. În `shared`, patru moduri au coeficienți locali, iar celelalte L16−4 au coeficienți comuni pentru două bănci. Ambele includ un decalaj comun de 30 de biți pentru fiecare pereche de bănci.

## VERIFIED · Ce poate fi compilat fără pierdere

| A și transformare | Scrieri mixte | Fără HMR | Cu HMR | Q |
|---|---:|---:|---:|---:|
| 1.473, bază adaptată | 272 | 404 | 338 | 114 |
| 1.473, h₀ ⊕= l₀, axe fizice | 360 | 492 | 426 | 114 |
| 1.840, axe fizice | **420** | **574** | **497** | 125 |
| 1.840, h₀ ⊕= l₀(1⊕s) | 420 | 576 | 499 | 125 |

Pe A=1.840 fixez M=32, baze ANF complete, corecții pure și o partiție a celor 30 de axe fizice în perechi sau singletonuri. Fiecare cuvânt contribuie cu cinci biți separați și o axă comună pentru biții 5 și 6, identici în diferență. Fiecare scriere aplică unei singure grupe un produs de două forme liniare în bazele deja calculate. Nicio scriere nu controlează o altă scriere.

Pentru fiecare pereche elimin termenii puri pe primele 57 de bănci complete. Concatenez cele două matrice centrate de 56×31. O poartă mixtă adaugă cel mult două coloane independente. Din cele 435 de perechi posibile, 425 au rang 56 și 10 au rang 55. Deci orice pereche cere minimum 28 de scrieri. Fiecare axă separată are rang 31 și cere minimum 16. Limita totală este 420. La construcție completez pozițiile absente ale băncii 57 printr-o combinație liniară de rânduri care respectă primele 16 poziții. Caut în spațiul rândurilor o bază de forme `(w,0)`, `(0,w)` și `(w,w)`. Grupez câte două forme cu aceeași mască de ieșire.

Baza superioară consumă 58−1−6=51 CCX, cea inferioară 32−1−5=26. Minimul este exact **în această clasă**. Fiecare bază completă are nevoie de atâtea produse independente, iar inversarea explicită a bazei este obligatorie în varianta unitară a clasei. Nu rezultă un minim pentru toate circuitele M=32 sau pentru toate loturile.

Toate cele 15 perechi alese admit descompunerea 24+24+8. Totalul de 420 se compară cu 480 scrieri mixte pe axe independente și 930 produse simple în coordonatele inițiale.

**Transformări de adresă.** Separat, pe 92 și 114 bănci complete de 16, am modificat bitul inferior al indicelui de bancă prin 15 parități nenule și 32 de combinații cu unul sau două produse. După centrarea pe ambele axe, rangul ieșirilor trece de la 22 la 30 la A=1.473 și rămâne 30 la A=1.840. Rangul pe bănci rămâne 91, respectiv 113. Pe controlul sintetic `Δ=b[(a>>4)⊕l₀l₁]`, rangul mixt coboară 30→0 după transformarea inversă. Circuitele fără HMR costă 112 și 134 CCX.

## VERIFIED · Parametri antrenabili

Pentru A=1.462 și 1.473 decodific 46 valori ale lui h cu 39 CCX. La 1.473 singurul rând în plus cere un CCX terminal direct în ieșire. Notez costul acestuia cu ε. Pentru `t` moduri locale am nevoie de `L16−4` monoame neliniare pe l și `t` produse cu s. Rămân `d+L16−t` scrieri. Costul este

```
fără HMR    2(39 + L16 − 4 + t) + d + L16 − t + ε
cu HMR        39 + 2 L16 − 4 + d + ε
```

Numărul de scrieri este minim pentru aceste exemple cu bazele fixate. După eliminarea funcțiilor pure de h și de (s,l), rangul în ieșiri atinge chiar `d+L16−t`. Fiecare produs poate adăuga cel mult o direcție în ieșiri. Minimele de mai jos se aplică grilei testate, L16 de la 7 la 12.

| d minim | 1.473 fără HMR | 1.473 cu HMR | 1.462 fără HMR | 1.462 cu HMR |
|---:|---:|---:|---:|---:|
| 8 | 104 | 58 | 103 | 57 |
| 12 | 108 | 62 | 107 | 61 |
| 16 | 112 | 66 | 111 | 65 |
| 20 | **116** | **70** | **115** | **69** |

Minimele apar la L16=7, Q=94 pentru `shared`. La L16=12 și d=20, `shared` atinge 131/130 CCX fără HMR. Cu toți coeficienții locali, A=1.473 și d=20, costul fără HMR este 119 la L16=7 și 139 la L16=12. **Cu d=30, integral local, obțin 129 la L16=7 și 133 la L16=8.**

În exemplul cubic cu L16=5, eliberarea anticipată a produsului intermediar reduce Q de la 94 la 93. Corecția `CCZ_IF` ridică media de la 67 la 67,5. Pentru cost aleg HMR cu `CZ_IF`, care se încadrează deja în 128.

## PROJECTED · Pragul pentru 28/63/24

La L16=7, Q=109, costul verificat pe un singur lot proiectat este `122+d` fără HMR sau `61+d` cu HMR. La d=125 fără HMR și d=186 cu HMR obțin **247 CCX**, respectiv **3.705/pas** dacă toate cele 15 loturi acceptă același buget. La d=120 fără HMR rezultă 242 și 3.630/pas. Cu Q total 390 și Tₙₗ=5.885, la 3.705/pas scorul ar fi `5.185.050 × λ_eff`. Pragul de 243,73M cere λ_eff < 243.730.000 / 5.185.050 ≈ 47,006297 și toate condițiile de acuratețe îndeplinite.

**Risc major.** Proiecția minimizează distanța Hamming pentru măștile alese. La d=186 păstrează doar 2.350 din 9.200 de cuvinte și 3 din 1.840 de rânduri. Eroarea circulară medie este 10,237 trepte din 128. La A=1.473, d=20, `shared`, L16=7 păstrează 364 din 7.365 de cuvinte. Rezultatele susțin un test de antrenare de la început. Nu atestă un scor sub 243,73M.

**NEXT-COUNCIL.** Antrenați mai întâi varianta `local`, cu mască pentru fiecare bit și cost fixat prin numărul de coeficienți. Reconstituiți succesiv loturile prin XOR. Măsurați separat lotul inițial, fiecare tranziție și ambele erori la rece. Eliminați orice configurație care încalcă toleranțele. Pentru o încercare fără pierdere, testați amestecul a mai mult de două coordonate pe mască.

## Reproducere și limite

219 circuite, inclusiv 109 fără măsurători. Q≤125, zero `Z_POW`. Am verificat 659.254 de tranziții pe intrările cerute (2A/circuit), tot atâtea cu registre de cuvinte arbitrare și 1.644 de mutații respinse. Simulatorul local urmărește simbolic faza fiecărui rezultat HMR și verifică adresa, cuvintele și întreg spațiul de lucru. `kickmix` nu este instalat în Python izolat. Nu am rulat simulatorul oficial. Timp în `guard.py` 25,525 s după obținerea mutexului, RSS maxim 56.520.704 octeți, un nucleu.

Din acest director, cu variabilele și restricțiile din mandat, rulați `python -I -B ..\guard.py check.py`. Fișierul `circuits.jsonl.gz` conține registrele și porțile în ordinea aplicării. Pentru HMR și porțile condiționate ultimul indice este clasic. `receipt.json` conține amprentele intrărilor și ale fiecărui circuit, rezultatele și mutațiile. `discovery.json` respectă schema consiliului.
