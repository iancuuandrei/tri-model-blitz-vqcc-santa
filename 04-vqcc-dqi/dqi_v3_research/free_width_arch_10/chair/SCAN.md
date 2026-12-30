<!-- SPDX-License-Identifier: Apache-2.0 -->
# Verificarea scanării, semn cu semn

**VERIFIED.** [Programul continuu](full_path.py) pornește din cele 70 de cuvinte ale benzii. Folosește 840 de fire inițiale, un registru de 12 qubiți adăugat în sinteză și cel mult 37 de auxiliare suplimentare când aceste 71 de cuvinte sunt vii. Verifică restaurarea tuturor firelor și a fazei. Verifică separat plata fiecărui bit măsurat prin HMR, inclusiv cele 1.357 de rezultate încă în așteptare la intrarea în scanarea variantei [joint_carry](joint_carry.py).

## Două teste independente

- [Patru monomii](../receipts/joint_carry.json). Pe 102.447 de intrări, calculăm faza pentru exponenții 0, 11, 45, 69, rotind alegerea între coloane. La fiecare rădăcină nenulă x, K(x)=x eₓ. Faza XOR a contribuțiilor Tr(xⁱK(x)) trebuie să fie Tr(Sᵢ). Cele patru familii țin de cele 70 de momente cunoscute. Un test separat acoperă funcționalele din afara acestui spațiu.
- [Toate coordonatele](dense_scan.py). Regenerăm pozițiile și erorile celor 102.400 de probe ponderate, cu sămânța de cercetare 0x76D310. Înainte de folosire refacem din ele toate cele 70 de momente și comparăm fiecare poziție cu fișierul de intrare. Reprezentarea rară a erorilor aparține verificatorului local. Circuitul primește numai banda, iar comenzile publice ale fazei provin dintr-un generator separat cu sămânța 0xEC02115.

La fiecare dintre cele 4.095 de puncte evaluăm polinoamele cu operații liniare pe coeficienți. Un lanț de 11 CCX calculează indicatorul D*(x)=0. Controlăm CZ prin biții măștii clasice după scalarea lui K(x) cu 1/x. Pentru fiecare poziție și fiecare bit j, programul compară direct

    [D*(x)=0] · bitⱼ(K(x)/x) = bitⱼ(eₓ).

În afara suportului, eₓ=0. Egalitatea tuturor coeficienților binari implică egalitatea fazei pentru orice mască liniară pe fiecare dintre acele intrări. Ca verificare separată a legării semnelor, generăm efectiv câte o mască densă pe fiecare probă și verificăm paritatea totală la finalul returului. Din lanțul de 11 CCX retragem fiecare țintă prin HMR și plata semnului folosind controalele sale.

[Recipisa detaliată](../receipts/dense_scan.json) raportează 3.178.965 de incidențe nenule, 419.328.000 de decizii, 5.031.936.000 de coeficienți binari și 8.372.531.200 de perechi semn HMR–intrare. Nu s-au observat diferențe. O probă este o intrare, indiferent câte comparații executăm pe ea. Costul local este 4.095×11=45.045 T. Nu folosim scurtarea din #76, nu credităm reduceri dependente de măști și nu presupunem validarea controlerului competiției.
