<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · 274.976 T la 881 Q de la banda pregătită la fază și înapoi

**VERIFIED.** Cel mai mic produs Q²×T al porțiunii măsurate apare la 881 Q. [Noul circuit](chair/joint_woven.py) a eliminat 21.398 T și 8 qubiți față de varianta cu 296.374 T din [studiul 10](../free_width_arch_10/RESULTS.md). Reducerea față de prima simulare de 345.376 T este 70.400 T. Au trecut atât proba cu patru monomii, cât și [scanarea tuturor coordonatelor binare](receipts/woven_dense.json).

**PROJECTED.** Pentru un scor sub 300 B la 881 Q, toate etapele lipsă au împreună un buget strict sub **49.485,154 T**. La 285 B bugetul scade la **33.262,097 T**. Traseul începe cu banda de 70 de coeficienți deja pregătită. Costul intrării fizice din momentele brute rămâne necunoscut. Nu există un scor nou al întregului circuit și nu s-a trecut la construcția fișierului de concurs.

[Rezultate structurate](RESULTS.json) · [Dovezi](receipts) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Consiliu](COUNCIL.json) · [Atribuiri](NOTICE)

## Măsurători la aceleași porturi

| Traseu, VERIFIED | Q | Sinteză dus și întors | Cele două cadre | Nucleu comun | Scanare | Total T |
|---|---:|---:|---:|---:|---:|---:|
| [R10, o scalare pe cifră](../free_width_arch_10/receipts/joint_carry.json) | 889 | 100.899 | 18.048 | 132.382 | 45.045 | 296.374 |
| [Adunare condiționată la salt](receipts/joint_shift.json) | 889 | 100.899 | 18.048 | 121.736 | 45.045 | 285.728 |
| [Marcaje reutilizate și interpolare scurtă](receipts/joint_short.json) | 889 | 91.498 | 18.048 | 121.736 | 45.045 | 276.327 |
| [Lățime minimă măsurată](receipts/joint_narrow.json) | 879 | 92.135 | 18.048 | 122.828 | 45.045 | 278.056 |
| [Fuziune pe patru grade](receipts/joint_woven.json) | **881** | **92.135** | **18.048** | **119.748** | **45.045** | **274.976** |

**VERIFIED.** [Intervenția asupra numitorului](../free_width_arch_10/max_shift/REPORT.md) înlocuiește schimbul și cele două rotații ale cozilor printr-o schimbare de bază care cere o singură adunare condiționată pe poziție. Diferența bilaterală este 10.646 T. Am repetat independent calculele la 102.468 de intrări admise și la 20.292 de coloane sintetice. Testul integrat anterior folosea aceleași 35 de poziții ale ieșirii K.

**VERIFIED.** [Intervenția asupra sintezei](chair/RECYCLE.md) transferă plata marcajelor în ultima permutare și recuperează două produse din diferențele unor cuvinte deja modificate. Prima economie este de 6.629 T, a doua de 2.772 T. Suma de 9.401 T apare integral și în simularea comună. Singurele prețuri însumate provin din operații distincte din același circuit.

**VERIFIED.** [Varianta îngustă](chair/WIDTH.md) refolosește un cuvânt de capăt și păstrează doar indicatorul necesar pasului următor. Ea adaugă 637 T la sinteză și 1.092 T la nucleu, eliberând 10 fire. [Fuziunea](max_weave/REPORT.md) a coborât separat nucleul la 118.656 T cu 889 Q. [Am limitat durata de viață a marcajelor sale](chair/local_weave.py) la primele patru grade. Nucleul rezultat costă 119.748 T la 881 Q. Fiecare rând din tabel este o simulare continuă. Nu se adună economiile din variante cu vârfuri diferite.

## Verificări independente și domeniu

Pe traseul final, la dus sunt 38.847+858+59.874+8.166=107.745 T. După cele 45.045 T de scanare urmează 8.166+59.874+858+53.288=122.186 T la retur. Există 1.425 de semne HMR încă de plătit la intrarea în scanare. Pentru fiecare intrare se verifică separat toate cele 13.700+45.045+18.261=77.006 de măsurări. Vârful local al întregii porțiuni este 881 Q.

- [Patru monomii](receipts/joint_woven.json). Au trecut cele 102.400 de probe din wₖ², 14 cazuri istorice de cercetare și 33 dintre cele 664 dirijate. Cele 102.447 de cazuri includ 731 de salturi duble ponderate în sinteză și 356 în nucleu. Sunt 7.889.033.682 verificări semn HMR–intrare. Amprenta fazei este identică pe toate cele cinci variante din tabel.
- [Măști dense independente](receipts/woven_dense.json). S-au comparat toate cele 419.328.000 de decizii și toate cele 5.031.936.000 de contribuții binare ale erorilor originale la scanarea celor 4.095 de puncte. Lotul ponderat are 3.178.965 de incidențe nenule. Cele 7.885.414.400 de perechi semn HMR–intrare, faza rezultată și toate auxiliarele au trecut fără diferențe. Acest test reutilizează cele 102.400 de probe ponderate.
- **Limită.** Dintre cele 631 de cazuri dirijate din afara circuitului integrat, 22 sunt admise doar de sinteză, 21 doar de nucleu, iar 588 cer extinderea ambelor. Selecția se face în test înaintea simulării. Niciun salt, grad sau bit de eroare nu intră în program ca sfat extern.

## O alternativă care folosește un singur rând

[Factorizarea Sylvester](chair/FOLD.md) tratează două sisteme simultan printr-o transformare de 34 de cuvinte, o permutare și transpusa primei transformări. **VERIFIED pe cuvinte.** Cele 103.078 de cazuri au trecut, inclusiv diferențe de grad până la 15. În 90.067 de probe ponderate, reprezentantul K se schimbă în afara rădăcinilor nenule. Am verificat egalitatea modulo locatorul adevărat și refacerea exactă a intrării.

**VERIFIED pe porți.** [Prima realizare](receipts/fold_gates.json) folosește 106.944 T dus-întors la 876 Q pentru nucleul separat. Acoperă toate cele 18 opriri, 102.044 probe ponderate, 14 istorice, 54 dirijate și 54 sintetice. Verificarea cuprinde 1.127.912.640 de perechi semn–intrare. Varianta încă exclude cele 356 de cazuri ponderate cu salt dublu. Nu am înlocuit prețul de 119.748 T din totalul verificat.

O altă factorizare folosește [un singur loc pătratic fix](max_place/REPORT.md) și 17 cuvinte în centru. A trecut pe cuvinte toate cazurile, cu 2.232 de produse și 54 de inverse în modelul de corp. [Calculele semiliniare](neon_window/REPORT.md) verifică trei reprezentări fără fereastră separată și arată prin contraexemple unde eșuează inversarea directă pe bordura de zerouri. Niciuna dintre aceste două intervenții nu intră în totalul fizic.

## Alte construcții reproduse

**VERIFIED.** [Varianta simplectică](neon_symp/REPORT.md) folosește 58.876 T la dus și 61.044 T la retur la 889 Q. Are 411 semne HMR păstrate peste mijloc. Am reprodus testul separat pe 102.468 de intrări și 20.292 de coloane sintetice. [Împărțirea la un pivot pătratic](max_pair24/REPORT.md) are trei implementări. Cele patru apeluri costă împreună 2.352 T cu 24 de fire de lucru, 2.328 T cu 27 și 2.172 T cu 36. Sunt măsurători la aceeași interfață locală de două cifre.

**VERIFIED pe cuvinte.** [Construcția directă](max_direct/REPORT.md) reface toate cele 70 de momente după obținerea perechii D*,P*, fără stocarea benzii întregi. Acoperă toate cele 103.078 de cazuri. **PROJECTED.** Pentru varianta cu două acțiuni separate ale lui F și transferuri pe operanzi generici, doar acele etape cer minimum 134.484 T dus-întors. Acest prag este condiționat de model. Nu este costul întregii intrări.

## Bugetul rămas

| Scor țintă PROJECTED | Limită T/shot la 881 Q | Marjă strictă |
|---|---:|---:|
| 300 B | 324.461,154 | 49.485,154 T |
| 290 B | 313.645,783 | 38.669,783 T |
| 285 B | 308.238,097 | 33.262,097 T |
| 280 B | 302.830,411 | 27.854,411 T |
| 275 B | 297.422,725 | 22.446,725 T |

Calculul folosește același factor de penalizare ca la referința fără erori. Nu se acordă reduceri pentru scurtarea scanării sau pentru alte operații încă neintegrate. [Varianta cu două reziduuri](../free_width_arch_10/max_adapt/REPORT.md) pregătește banda pe cuvinte, dar trece peste buget în modelul în care etapele rămân separate. Limita nu exclude schimbarea întregii recurențe.

**CERTIFIED, exclusiv arhiva [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B, 889 Q, 325.266,923695 T taxate pe probă și zero erori în 307.200 de probe oficiale. Pentru o nouă calificare trebuie închise intrarea din momente, salturile mai lungi, programul complet de măști și biți clasici, măsurarea și verificarea ansamblului. Fără emitere, verificator oficial sau upload.

## Reproducere

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul și legăturile dintre costuri și amprente. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` repetă programele de coordonare și compară exact recipisele, iar `-Members` include contribuțiile marcate ca reproduse. Datele de intrare și simulatorul sunt cele din studiile anterioare, citite fără modificare. Rulările folosesc exclusiv CPU.
