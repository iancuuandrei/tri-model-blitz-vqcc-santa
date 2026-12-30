<!-- SPDX-License-Identifier: Apache-2.0 -->
# S2 din #76 · Gruparea produselor unui singur pas

**Verdict.** Nu propun o construcție nouă. În familia de mai jos, grila nativă nu admite reducerea celor **52.668 T**. Dacă admitem gratuit alte grile CRT, economia nu poate depăși **14 T** pe întregul dus și retur. Este o limită superioară, fără vreun candidat pozitiv. Numai pașii 32 și 27 la dus lasă câte o marjă de 7 T. Cei 500 T nu sunt accesibili aici.

## Interfața și limitele concluziei

În `fused_crt_synthesis.py` din arhiva sursă, r = 34−i, N are r coeficienți, D are r+1 și P are doi. Actualizarea calculează A = fᵢN + PD, păstrează D și expune (D,A). fᵢ = X² + X + 2048 + t² + t, t = 2·ORDER[⌊(i+1)/2⌋] ca etichetă binară. În baza comună a extensiei rădăcina este t+θ. Înregistrarea vechiului cap folosește (P₀+tP₁,P₁). La retur r evaluări plus reziduul a al lui A expun exact cuvintele necesare. Se păstrează închiderea cu p = a·inv₀(d), d = D mod fᵢ. La d=0 se utilizează p=0.

| Bloc | Apeluri | #76, T statice | Limită inferioară cu altă grilă, T |
|---|---:|---:|---:|
| Produse la dus | 660 | 27.720 | 27.706 |
| Produse la retur | 594 | 24.948 | 24.948 |
| Închideri păstrate | 33 | 11.154 | 11.154 |

Am verificat apelurile și tarifele cu `synthesis_slots.csv`, `charge_paths.csv` și metadatele de resurse. Intrare și ieșire 865 Q, vârf nativ 889 Q. Produsele de 42 T sunt necondiționate. Cele 132 porți condiționate sunt în închideri. Nu se cumulează economii din postprocesare. Nu reiau perechea cu derivată din [#67](../../../dqi_astra67_s2_synth_terminal_q889/METHOD67.md), care costa 900 T înaintea curățării și cerea 925 Q în programul analizat.

**Modelul exact.** F = GF(4096), E = GF(8). Partiționăm evaluările fiecărui apel în grupe de k≤9 puncte, fiecare inclusă într-o imagine a dreptei proiective peste E printr-o schimbare publică de coordonate peste F. Grupul își livrează propriile rezultate. După schimbarea celor două coordonate ale lui P și absorbția constantelor în D și ieșiri, factorii sunt A+tB pentru t∈E, respectiv B la infinit. Sunt permise ponderi binare arbitrare pe toate cele 12k ieșiri ale grupei. În fiecare dintre cele șapte proiecții ale turnului ales pentru `field_tensor.accumulate_product`, o poartă biliniară poate combina oricare dintre biții celor două coordonate și oricare dintre biții tuturor celor k valori D. Cerem tensorul complet pe aceste intrări, inclusiv relația între D când există. Argumentul este algebric și nu necesită ca fiecare intrare formală să apară separat în eșantion.

În #76, `instrumentation.py:install` redirecționează produsul implicit la `toom12()`. Compararea separată cu `isolated/stack/google_terms.json` din arhiva de dovezi a confirmat toate cele 42 de triplete din `tower_terms.json`. Cele șapte proiecții πⱼ au spații de forme Uⱼ de dimensiune 3. Verificarea pe baza binară din `tower_terms.json` dă dim Σ(Uⱼ⊗Uⱼ) = 63 = 7·9. De aceea coeficienții încrucișați sunt determinați separat în fiecare proiecție, chiar când ieșirile se combină între proiecții. Se aplică identic fiecărei perechi de cuvinte independente după normalizare. Injecțiile de ieșire ale fiecărei proiecții au rang 3 și admit inverse la stânga. Rangul se păstrează și la transpunerea celor trei moduri.

La retur cele r valori D sunt libere. La dus orice grup propriu are valori D libere, prin interpolare. Numai grupul ce conține **întreaga** grilă are o ecuație cu toate ponderile nenule. O absorbim prin scalări publice, obținând ΣDₜ=0. Grila originală conține la dus întotdeauna 0,1,2,3. Biraportul lor (2/3)² are eticheta 2698, iar puterea a opta are eticheta 3581 în F. Deci biraportul nu aparține lui E. Nicio schimbare omografică nu le aduce pe toate într-un singur grup eligibil. Pentru grile alternative am verificat explicit și cosete afine peste E, inclusiv inversa CRT și cele două coordonate ale reziduului pentru fiecare fᵢ.

## Certificatul de rang

**1. Un scalar pe n cuvinte independente.** Într-o descompunere binară cu R termeni, la x∈E nenul sunt activi wₓ termeni. Matricea Mₓ a multiplicării pe cele n cuvinte este inversabilă de ordin 3n. Scriem Mₓ = UₓVₓ folosind doar termenii activi. Defectul eₓ = wₓ−3n este rangul proiectorului I + VₓMₓ⁻¹Uₓ. Pentru fiecare formă binară nenulă l a scalarului, dintre cele patru x cu l(x)=1 există un triplet cu suma inverselor zero. Restricția la liniile și coloanele termenilor etichetați cu l folosește aceleași submatrice U,V în cele trei proiectoare. Suma acestor blocuri este identitatea. Numărul bₗ de termeni etichetați cu l nu depășește suma celor trei defecte.

Fiecare x apare de trei ori între cele șapte triplete. Rezultă R ≤ 3 Σeₓ = 3(4R−21n), deci R ≥ ⌈63n/11⌉. Pentru n=4 și R=23 sunt 3.003 compoziții ale defectului total 8. Niciuna nu trece simultan integritatea bₗ = 1 + Σ_{l(x)=1} eₓ/2 și inegalitățile tripletelor. Limitele f(n) pentru n=0…9 sunt **0, 6, 12, 18, 24, 29, 35, 41, 46, 52**.

**2. Fascicul cu k valori D independente.** Considerăm cele nouă restricții (A,B)=x·v, câte una pentru fiecare direcție v peste E. Orice formă binară nenulă a perechii se anulează pe exact o direcție, deci bugetul total activ este 8R. Restricția care anulează punctul t reduce problema la un scalar pe k−1 cuvinte cu intrarea și ieșirea t inactive. Celelalte 9−k restricții costă fiecare cel puțin f(k).

Presupunem o primă abatere R≤6k−1, k≥2. La punctul t, fie nₜ numărul de termeni anulați. Printre termenii activi, fie a,b rangurile proiecțiilor pe controlul Dₜ și pe ieșirea t. Se pot elimina **a+b** termeni înaintea limitei f(k−1). Într-adevăr, cele două familii de linii sunt ortogonale cu ponderi diagonale date de formele active într-un scalar formal de trei biți. Aceste ponderi sunt nenule peste corpul funcțiilor raționale. După alegerea a coloane pivot pe prima familie, cealaltă își păstrează rangul pe complement. Eliminarea binară a controalelor inactive, apoi a ieșirilor inactive, scoate astfel a+b coloane distincte. Faptul că submatricea inactivă este nulă e o identitate liniară în cei trei biți.

Dacă nₜ≤6 și una dintre familii lipsește, cei nₜ termeni singuri trebuie să acopere produsul local, deci nₜ=6. Cele șase produse proiectate pe oricare două moduri sunt independente, altfel s-ar comprima sub 6. Nulitatea blocului transversal forțează astfel izolarea termenilor pe celălalt mod. Eliminând punctul rămân cel mult R−6 termeni, contrar inducției. Singurul caz nₜ>6 posibil este 7 la k=9. Atunci R−7=f(8)=46, deci a=b=0. În cei șapte termeni, cele două familii proiectate pe câte două moduri locale au rang cel puțin 6. Din blocurile transversale nule rezultă cel mult o direcție reziduală în fiecare dintre modurile D și ieșire. Contribuția celor șapte termeni la punctele rămase costă astfel cel mult un termen, deoarece ambele moduri sunt unidimensionale sau nule. Din nou rămân cel mult R−6.

Prin urmare o primă abatere ar cere 8R ≥ k(f(k−1)+2)+(9−k)f(k), imposibil la toate k=2…9. Baza este f(1)=6. Verificarea acoperă toate cele 511 submulțimi nevide. **Rangul este exact 6k** în fiecare proiecție.

**3. Întreaga grilă la dus.** După normalizare, ΣDₜ=0 reprezintă, prin interpolare omogenă, un polinom de grad k−2 în k puncte. Ieșirea reprezintă produsul de grad k−1. Orice direcție v reduce la un scalar pe k−1 cuvinte. Pentru t corespunzător lui v, fie 3−h rangul proiecției termenilor activi pe ieșirea evaluată în t, chiar dacă t e în afara grilei. Cele h componente rămase folosesc numai cei nₜ termeni inactivi. Rezultă

- R−nₜ ≥ f(k−1)+3−h prin eliminarea ieșirilor inactive.
- nₜ ≥ c(h), cu c = (0,3,5,6). Fiecare dintre cele 2ʰ−1 măști nenule cere rang 3 și un termen apare în cel mult 2ʰ⁻¹ măști.
- La nₜ=c(h), independența termenilor proiectați pe P și pe cele h ieșiri forțează controalele D să depindă numai de D(t). Impunând D(t)=0 dispar acești termeni, apoi se elimină încă 3−h prin proiecția ieșirii inactive. Factorul liniar comun se înlătură gratuit, rămânând problema de mărime k−1. Folosim deci și R−nₜ−(3−h) ≥ g(k−1), unde g este limita cu o relație. La k=2, prin transpunere rezultă g(2)=f(2).

Pentru k=6, R=35, aceste teste și Σnₜ=35 lasă opt direcții cu nₜ=4 și una cu nₜ=3. În fiecare direcție numărăm perechile ordonate de forme ale lui P care coincid după restricție, incluzând zerourile. Totalul este cel puțin R²+8R = **1.505**. Două forme diferite coincid pe o direcție, cele identice pe nouă. După eliminarea celor 3−h coloane, enumerăm profilele comune bₗ din pasul 1. Pentru r termeni și cinci cuvinte, Σeₓ=4r−105, bₗ=30−r+Σ_{l(x)=1}eₓ/2 și paritatea lui eₓ este 1 plus o formă liniară. Readăugăm toate coloanele eliminate la frecvența maximă pentru a majora suma pătratelor. Rezultă cel mult 8·(4²+147)+3²+max(162,178) = **1.491**, contradicție.

Limitele g(k) pentru k=4…9 sunt **23, 30, 36, 42, 48, 53**. Față de 6k, numai k=4 și k=9 lasă câte o unitate incertă pe proiecție, în total 2·7=14 T.

## Controale mixte și verificare

Argumentul acoperă și porți mixte care devin de rang încrucișat ≤1 în proiecția lor după o singură substituție liniară comună D←D+L(P) în variabilele libere. Substituția păstrează tensorul încrucișat și schimbă doar partea în P. De exemplu, (u(LP)+v(D))(v(LP)+u(D)) are după substituție aceeași parte în P pe ambele controale. Corecțiile sunt și ele porți și trebuie să respecte condiția. Pentru o pereche independentă admitem chiar amestecări arbitrare în interiorul fiecărei proiecții. Independența Uⱼ⊗Uⱼ separă și formele polare pure. În 11 porți, cele 63 de măști de ieșire cer 336 din 352 incidențe, după rangurile polare. Paritatea ponderilor este o formă liniară. Doar paritatea nulă încape în diferența de 16. Cele 14 măști simple cer atunci minimum 4 porți fiecare. Excesul de 2 rămas nu poate mări suma pe un singur cuvânt, divizibilă cu 4. Fiecare cuvânt folosește deci 7 porți, cel puțin 3 comune. Oricare două comune pot fi selectate simultan pe ambele cuvinte. Ar rezulta o mască dublă de pondere ≤4, deși minimul e 6.

**Verificare pe cuvinte.** Am verificat amprentele matricelor native F10 și ale capetelor inițiale. Am separat desfacerea cu capetele vechi de cea cu p recuperat. Recompunerea la dus și resturile de la retur au trecut pe 102.400 traiectorii ponderate și 14 istorice. În 3.379.662 pași au apărut 128.767 pivoți nuli și 42.136 capete schimbate înainte de ripple. Pe rândul 1, poziția 19, κ=2126, avem a=d=0, P=(2781,1908), p=(0,0) și 15 coeficienți D nenuli. Identificarea celor două capete ar fi greșită.

Rezultatul privește sume de produse de forme afine, fără cascade. Rămân în afara demonstrației amestecarea liberă a proiecțiilor pe intrări, anularea între grupe la ieșire și circuitele mixte fără substituția de mai sus la k>2. Nu am produs un circuit și nu am verificat semne HMR pe porți sau scoruri noi. `build=false`, `net_saving=null`.

**Reproducere.** Din directorul atribuit, după prefixul de mediu din mandat, `python -I -B ..\guard.py check.py` generează [receipt.json](receipt.json) și [handoff.json](handoff.json). [Cod](check.py) sub Apache-2.0. Sursele inițiale și creditele sunt în [NOTICE](../../source76/NOTICE), inclusiv Syed Asad Ali și echipa Balram Srinivasan pentru închidere. [Runda anterioară](../../s3_chien_s2_council_01/RESULTS.md) furnizează matricile de control. [Arhiva #76](../../../dqi_astra76_grandfusion_q889/RESULTS.md) rămâne singura calificare folosită.

