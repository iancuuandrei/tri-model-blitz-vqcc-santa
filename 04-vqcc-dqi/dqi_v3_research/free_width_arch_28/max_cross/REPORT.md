<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 de grad 17 · Proiecția sumei CRT și deflația comună

**VERIFIED, convertor izolat.** Am măsurat **43.240 T la dus și 49.162 T la retur, 92.402 T la 876 Q**. Față de cele 94.848 T din [direct17.py](../chair/direct17.py) economia este **2.446 T**. Nucleul recursiv singur economisește 2.012 T. Contribuțiile din tabel se pot aduna în programul testat. Reutilizarea uneia într-o altă variantă cere reverificarea suprapunerilor.

| Segment | Economie dus (T) | Economie retur (T) |
|---|---:|---:|
| Proiecția din `cross()` | 330 | 330 |
| Trei deflații cu același C | 528 | 528 |
| Centru, produse și inversă | 148 | 148 |
| Deflația inițială și scările exterioare | 250 | 184 |
| Total | 1.256 | 1.190 |

## Identitatea nouă

În $F=\mathrm{GF}(4096)$, notăm $Q_j=X^2+X+d_j$, $L=\prod_{j>i}Q_j$, $m=7-i$, $N=2m$ și $U=C\bmod L$. Pentru fiecare dintre cele două șiruri de perechi $T_j$ folosim forma liniară

$$\lambda(f)=\sum_{j>i} w_{ij}[X]\big((fT_j)\bmod Q_j\big).$$

Dacă $a+bX$ este un rest, coeficientul lui $X$ în $(1+X)(a+bX)\bmod Q_j$ este $a$. Prin urmare perechea cerută este $(\lambda((1+X)U),\lambda(U))$. Ambele polinoame au grad cel mult $N$. Cu polinoamele Lagrange $\ell_p$ pe $N+1$ puncte publice rezultă

$$Z=\sum_p (1+p,1)\,U(p)\lambda(\ell_p).$$

Fiecare termen cere o singură înmulțire de 42 T. Pentru $m\ge3$ costă mai puțin decât $99m$ T. La $m=1,2$ rămâne suma directă. Păstrăm produsul final de 99 T cu $q_i$ pe fiecare șir. Rezultă **6.600 T/sens**, față de 6.930. Cele 24 de fire pentru $Z$ se eliberează imediat prin HMR. Plata folosește direct expresia originală modulo $Q_j$ pe coeficienții restaurați. Toate cele 672 de perechi de vectori de bază peste $F$ au trecut.

## Legarea și durata de viață

* La lungimile 15, 13, 11 și 9, cele trei actualizări cu același $C$ folosesc aceleași puncte din $\mathrm{GF}(16)$. Costul trece de la $126k$ la $95k+240$ T. Am reconstruit corecțiile binare din constanta publică `CROSS_GF16_5` și am folosit `OUTER2X2_GF4_11` pentru produsele cu două perechi, 154 T în loc de 168 T. Ambele constante și polarizarea provin din [#76, Apache-2.0](../../source76/polarized_gf16_kernels.py). Ridicarea produsului exterior urmează [R27](../../free_width_arch_27/chair/first.py).
* Pentru un scalar $b$, la dus măsurăm $1/b$ după folosire. La ultima înmulțire plătim semnele valorilor vechi prin cele două jumătăți ale lui $\bar b/N(b)$. Norma și turnul inversei ocupă $6+(3+3+6)=18$ fire, iar fiecare jumătate ocupă încă 6. La exterior raportul curent reapare după împărțirea de la retur. Numai identificatorii măsurărilor trec peste probă. Primitivele provin din [R01](../../free_width_arch_01/chair/pivot.py), [R04](../../free_width_arch_04/astra_pivot/check.py) și [R11](../../free_width_arch_11/max_pair24/check.py).

## Verificare și limite

[check.py](check.py) folosește perechile inversate $D^*,P^*$ din [R25](../../free_width_arch_25/receipts/inverted.json), cu umplerea și referința independentă pe cuvinte din [R24](../../free_width_arch_24/neon_compat/check.py). Costurile bazei au fost reproduse pe 103 intrări. Varianta nouă a trecut pe toate cele **102.400** de intrări ponderate $w_k^2$. Niciun pivot nul observat. Zero erori de valoare, de fază sau de curățare. La probă au rămas 852 Q și 2.052 semne HMR, dintre care 36 adăugate aici. Returul a închis toate semnele. Au fost verificate **1.132.953.600** perechi semn–intrare. [Recipisă](receipt.json) · [Transfer](handoff.json).

Implementarea folosește 15.868.616 CX, cu 717.952 mai multe față de bază. Cele 36 de semne suplimentare de la probă sunt 24 pentru cele două inverse și 12 pentru raportul exterior. Nu ocupă fire cuantice. Pivoții, măștile lor și celulele finale rămân cele din [R28](../chair/direct17.py). Faza de probă și controlul restaurării provin din [R03](../../free_width_arch_03/astra_gauge/check.py). Pentru integrare, `convert_gates(s, regs, rev=False)` păstrează portul de 71 de cuvinte. Reproducerea folosește `python -I -B ..\guard.py check.py` cu prefixul CPU prescris.

**PROJECTED.** Nu sunt incluse pregătirea perechii, adaptorul, scanarea Chien sau tratarea pivoților singulari în afara lotului. Faza este o probă locală. Nu revendicăm scor global. `build=false`, `net_saving=null`.
