<!-- SPDX-License-Identifier: Apache-2.0 -->
# Interpolare Hermite locală și locator fără repetări

**Coordonatele de lucru au 799 de biți.** Pentru o poziție x=γu+βw+v în baza R6, cu u∈GF(64), w,v∈GF(8), avem y=ψ(γu)+w, ψ(x)=x⁸+x. Facem interpolarea peste GF(8) la u fix. Nu identificăm imaginea de nouă biți cu un corp.

În cele 35 de sloturi h9, inclusiv umplerea, păstrez un plan de 66 de marcaje la pozițiile i+⌊u_i/2⌋, cei 35 de biți inferiori ai lui u, 34 de egalități u și 34 de egalități (u,w) între vecini. Aceste informații sunt date cuantice. Pentru fiecare segment u de lungime n, cu r chei w distincte, păstrez coeficienții submonici ai lui F_u(W)=W^(n−r)∏_{w distinct}(W+w). Exponentul suplimentar este recuperabil din marcaje. F_u nu este G₁, G₂ sau locatorul cu multiplicități reale.

În două polinoame de grad sub n păstrez resturile modulo (W+w)^m ale locatorului local submonic și numărătorului local, în ordinea crescătoare a puterilor lui W+w. Aici m include umplerea doar la (0,0). Fiecare slot poartă astfel încă 3+3+12 biți. Primele resturi de locator dau direct sufixul real pe fiecare singleton fără umplere. La cheia zero, ordinul locatorului în V este chiar umplerea p și pe singletonul real citesc coeficientul de ordin p. Din aceste date pot reconstitui G₁,G₂,C₁ și toate momentele prin CRT și fracțiile locale. Nu presupun un producător reversibil de pachete din S.

Circuitul în lucru desface F_u prin șase baleieri pe constante, dezvoltă separat copiile și transformă prin Newton ambii interpolanți în listele de resturi Hermite. Voi separa costul pentru păstrarea numărătorilor deja locali. Nici o listă externă de rădăcini.
