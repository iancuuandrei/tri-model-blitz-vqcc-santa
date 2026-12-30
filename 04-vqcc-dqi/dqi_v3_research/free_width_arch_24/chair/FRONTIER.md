<!-- SPDX-License-Identifier: Apache-2.0 -->
# Unde trebuie redus costul total

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, cu 889 Q. La aceeași lățime și penalizare, economiile medii necesare sunt de peste 6.619,065 T pentru 300 B, 17.240,661 T pentru 290 B și 22.551,458 T pentru 285 B.

## Rezultatele care se pot combina

* [R20](../free_width_arch_20/RESULTS.md) a redus cu 14.396 T rezolvitorul de 889 Q din R18. Intrarea mixtă conține patru coeficienți inițiali și 31 de cifre pregătite. Între această intrare și întoarcere sunt 295.395 T măsurate.
* [R21](../free_width_arch_21/RESULTS.md) a confruntat direct trei modificări cu interfețele lui #76. Costurile și limitele lor se referă la porțile care rămân efectiv pe aceste interfețe.
* [R22](../free_width_arch_22/RESULTS.md) a verificat proiecția centrală a pivotului. Cu toate datele expuse în paralel, la ultimul pas sunt 1.284 Q pe operația izolată. Reprezentarea Astra cu o jumătate de serie rezolvă spațiul persistent pe cuvinte. Prețul translațiilor ei se adaugă separat.
* [R23](../free_width_arch_23/RESULTS.md) produce direct F,G pe cuvinte fără banda de cifre. Registrul persistent are 852 de biți. Testul operației de 99 T primește deja multiplicatorul și cele două date. Dimensiunea tuturor temporarelor pentru calculul acestor operanzi rămâne deschisă.
* [R24](RESULTS.md) transformă F,G în D*,P* printr-o involuție. Costul măsurat de la D*,P* include deja rezolvitorul din R20. Dispariția sintezei din acest subtotal mută granița programului măsurat. Noua cale preia pregătirea integrală de la momente.

## Prioritatea de cercetare

La pasul obișnuit, este necesar numai Q mod q, unde Q=(qG)⁻¹ mod F. Recalcularea fiecărui Q de la zero domină modelul. La pasul terminal este nevoie de Q întreg o singură dată. Un candidat care propagă informația necesară de la un pas la următorul trebuie să dea și tranziția inversă din starea oferită, inclusiv atunci când gradul lui F scade. Testul minim de compatibilitate este coinciderea perechii D*,P* și refacerea celor 70 de momente pentru toate loturile din [port.json](receipts/port.json).

Pe partea de citire, schimbarea relevantă este folosirea perechii la intrarea unei conversii mai ieftine. Trebuie verificate scara comună, ponderile publice, ordinea de la X=0, fiecare semn de măsurare și toate ramurile singulare. Un înlocuitor fizic se compară cu același port D*,P* pe ambele sensuri. Nicio proiecție de aici nu justifică singură construcția sau calificarea unui fișier de concurs.
