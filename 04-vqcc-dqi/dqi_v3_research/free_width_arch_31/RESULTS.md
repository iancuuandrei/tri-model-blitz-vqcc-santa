<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Transfer la 12 locuri publice

**VERIFIED, exclusiv pe cuvinte.** [Programul](chair/block31.py) pornește din cele 70 de momente în ordine inversă. Folosește 11 locuri pătratice cu multiplicitate trei și unul cu multiplicitate doi. Cele 102.400 de probe ponderate, 14 istorice, 664 dirijate și cinci exemple suplimentare au revenit exact din perechea finală. [Recipisa](receipts/block31.json) păstrează amprentele. Pe lotul ponderat s-au întâlnit 164.105 poli intermediari și 240.004 zerouri, inclusiv după oprire. Aceste evenimente nu sunt erori. Nu a apărut niciun salt de trei la intrarea în blocurile ponderate.

În [jets31.py](chair/jets31.py), scriu seria locală S=U/V și păstrez Z=V³·[t²]S, W=U³·[t²](1/S). Rezultă UZ+VW=(V²·[t]S)². Inversarea schimbă U cu V și Z cu W. La adunarea lui a+bt+ht² actualizez Z′=Z+hV³, W′=W+aZ′+hUV²+b²V³, U′=U+aV, V′=V. Sunt identități polinomiale, inclusiv la polii din interior. La trecerea la următorul loc folosesc seria publică ρ′=q/ρ, care preia scalarea pasului. Controlul de referință recalculează separat ambele serii polinomiale. Verificarea finală folosește un alt modul pentru locator și relația completă A=MP+DH.

**PROJECTED.** Nu s-au construit porți, nu s-a verificat faza și nu există un câștig global. Rămân neacoperite salturile care traversează capetele blocurilor. La schimbarea priorității spre S3 din #76, am oprit dezvoltarea acestei variante și am cerut anularea celor două delegări. [Continuarea cercetării](../s3_scalar_01/BRIEF.md) folosește interfața originală #76.
