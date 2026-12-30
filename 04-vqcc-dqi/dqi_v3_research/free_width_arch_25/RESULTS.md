<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Momentele în ordine inversă și tratarea salturilor de trei grade

**VERIFIED, porți de la perechea D*,P* până la fază și înapoi.** [Circuitul cu salturi triple](receipts/three_scan.json) a costat **202.233 T la 882 Q**. Au trecut **103.737 de intrări**. S-au verificat 5.010.497.100 de contribuții binare ale amplitudinilor și **6.511.675.227** de perechi semn HMR–intrare. Zero erori de valoare, fază sau curățare. Față de subtotalul [R24](../free_width_arch_24/RESULTS.md), diferența aritmetică este de 17.691 T și șapte qubiți. Se schimbă orientarea momentelor și familia de salturi admisă. Diferența nu se scade din scorul #76.

**PROJECTED.** Pentru un rezultat sub 285 B, cu penalizarea de referință, rămân strict sub **105.306,540 T** pentru pregătirea și retragerea perechii dacă întregul program încape la 882 Q. La 889 Q rămân 100.482,465 T. Bugetele pentru 300 B sunt 121.492,832 T și respectiv 116.414,858 T. [Transformarea de intrare și inversa](chair/inverted.py) au trecut pe cuvinte pe toate cele 103.732 de intrări inițiale, iar pe noii martori au fost testate separat. Costul lor pe porți este încă necunoscut.

[Programul de scanare](chair/three_scan.py) · [Demonstrație](chair/DERIVATION.md) · [Rezultate structurate](RESULTS.json) · [Fișiere de control](RESEARCH.sha256) · [Reproducere](replay.ps1) · [Proveniență](NOTICE)

## Măsurători la aceeași orientare

| Variantă VERIFIED | Nucleu pe sens | Scanare | Dus și întors cu scanare | Vârf Q | Domeniu |
|---|---:|---:|---:|---:|---|
| [Patru pași fuzionați](receipts/opposite.json) | 59.328 | 43.842 | 180.546 | 889 | Salturi de unu sau doi |
| [Marcaje pe durată scurtă](receipts/compact.json) | 59.874 | 43.956 | 181.752 | 881 | Salturi de unu sau doi |
| [Completare de rang unu](receipts/repair.json) | 64.623 | 43.842 | 191.136 | 889 | Cel mult o corecție cu factor X eligibil |
| [Trei pași generali](receipts/three_scan.json) | 70.122 | 43.941 | 202.233 | 882 | Orice succesiune de unu, doi sau trei |

Fiecare total include 858 T pentru intrare și 8.166 T pentru ieșire în fiecare sens. Primele trei simulări includ scanarea densă a lotului ponderat. Celelalte 1.332 de probe trec și prin returul cu o fază de test. La completarea de rang unu cei cinci martori au un test separat, fără preț pentru încă o scanare. Pentru cele trei trepte generale, întregul lot a parcurs efectiv aceeași scanare densă.

Am inversat cele 70 de poziții ale intrării. Punctul x devine 1/x și transformăm liniar valoarea locală înainte de aplicarea măștii originale. În lotul dirijat, cele 610 cazuri cu salt mai mare de două grade au dispărut. La orientarea nouă 339 de probe ponderate conțin 341 de salturi duble. [Comparația](receipts/orientation.json) acoperă 103.078 de cazuri cu referințe. [Intrările inversate](receipts/inverted.json) mai includ șase cazuri suplimentare și 648 sintetice. Descompunerea măștilor de pe cele 70 de puncte omise se verifică prin [matricea completă](receipts/coordinates.json).

## Cât de departe se aplică

**VERIFIED, doar suporturi.** [Primul lot independent](receipts/holdout.json) a dat zero salturi mai lungi de doi în 2.048.000 de intrări. [Al doilea](receipts/further.json) a dat cinci salturi triple în 8.192.000 de intrări. Distribuția ponderii este cea publică. Amplitudinile se pot marginaliza exact pentru această măsurătoare. Nu sunt 10.240.000 de simulări pe porți. Cele cinci suporturi au ponderi 29, 31, 33, 33 și 33. Gradele la care s-a folosit corecția sunt 9, 5, 16, 11 și 14.

[Programul](chair/patterns.py) generează prin recurență inversă toate cele 42.762 de tipare posibile cu salturi până la trei și oprire la orice grad de la 0 la 17. Am testat trei familii de coeficienți pentru fiecare. Cele 128.286 de intrări au trecut pe porți, inclusiv 2.237.307.840 de verificări semn HMR–intrare. Nu este o enumerare exhaustivă a coeficienților de corp.

Există un [contraexemplu de grad 15](receipts/holdout.json) în orientarea nouă. Permutarea nu schimbă distribuția teoretică a unui suport uniform. Niciuna dintre cele patru implementări pe porți nu oferă încă acoperire universală.

## Consiliu

**VERIFIED pe cuvinte.** [Astra, înlocuirea lui B](max_swap/REPORT.md) folosește un factor de scară pentru a reface b și completarea exactă. Într-o singură bancă starea persistentă are 864 de biți. Transportul demonstrat folosește două bănci și 1.272 de biți înaintea auxiliarelor. Am reluat programul independent pe 103.078 de cazuri. Recipisa și fișierul de predare coincid octet cu octet. **PROJECTED.** Prețul în model pentru patru schimbări de reprezentare și două dezvoltări este 116.916 T. Nu este inclus în variantele de mai sus.

**VERIFIED pe cuvinte.** [Astra, aplicarea directă](max_action/REPORT.md) a refăcut K și returul complet pe 103.078 de cazuri și 10.080 de coloane suplimentare, fără r, σ sau a doua bancă de date. Am reprodus independent ambele fișiere JSON octet cu octet. Normalizarea prin rădăcina normei mută rangul afin al stării cu inversa la q de la 900 la 876 de fire în sublotul testat. Acest rang nu măsoară auxiliarele pe porți.

**PROJECTED.** Eliminarea factorilor publici înainte de recurență revine la aceeași matrice Bézout folosită în experimentul cu momente inversate. Maximul dinamic de 97.386 T omite programarea fixă a salturilor și costul complet de retur. În [R26](../free_width_arch_26/RESULTS.md), dispozitivul concret pentru salturile de până la trei are un cost diferit. Aceste numere sunt alternative.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au construit fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul și compară toate totalurile. `./replay.ps1 -Full` regenerează și datele de lucru din intrări. `./replay.ps1 -Members` repetă și experimentele consiliului deja reproduse.
