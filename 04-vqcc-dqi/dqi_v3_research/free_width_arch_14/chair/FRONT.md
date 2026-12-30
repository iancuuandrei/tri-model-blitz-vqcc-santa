<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru cifre direct din primele patru coordonate ale seriei

[Programul de porți](jet_four.py) primește cele 70 de momente în 840 de fire. Aplică schimbarea de bază liniară din [studiul 13](../../free_width_arch_13/chair/CONTROLS.md). Pentru q=X²+X+2048, rădăcina θ a lui q și conjugata sa θ̄, folosim t=(X+θ)/(X+θ̄) și H, partea polinomială a lui q³⁵ S. Intrarea locală este

    H(X(t))/(1+t) = a + b t + c t² + d t³ + O(t⁴).

Fiecare coeficient are 24 de biți și este scris în baza 1,θ. Cele 31 de coordonate superioare nu intervin în formarea primelor patru cifre. Toate intră în proba de fază și se refac la ieșire.

## Pasul obișnuit

Pentru a nenul punem u=1/a. Prin înmulțire directă, coeficienții succesivi până la gradul 3 din inversa seriei sunt

    u,   u² b,   u²(c+u b²),   u²(d+u² b³).

Coeficientul mixt bc apare de două ori și dispare. Prima cifră este u. Din a doua poziție scoatem termenul conjugat al cifrei. Următoarele trei cuvinte devin deci

    u² b + conjugat(u),   u²(c+u b²),   u²(d+u² b³).

Aplicăm același pas în lungimi 3, 2 și 1. La dus, înainte să măsurăm b, avem deja u²b. Cu un singur produs suplimentar adunăm (u²b)b² în d. La retur, după restaurarea scalărilor și înainte de restituirea lui a, refacem u²b într-o cifră temporară. Semnul acesteia se plătește din factorii prezenți. Normele sunt partajate la împărțirile prin aceeași cifră.

Pentru a=0, alegem u=0. Cele două contribuții neliniare de deplasare trebuie să dispară, iar scalarea cu u² se înlocuiește cu scalarea cu unitatea. În special, la poziția a patra calculăm mai întâi produsul (u²b)b², apoi adunăm controlat b la u²b. Dacă am injecta unitatea mai devreme, d ar primi nejustificat b³ la a=0.

## Primul salt cu trei grade

Dacă a=0 și b≠0, primul bloc începe cu o cifră nulă. Punem v=1/b și C=v²c. Coeficienții primi din inversa seriei după eliminarea lui t sunt

    v,   C,   v²(d+v c²).

Polinomul de grad trei al blocului are în t forma v+C t+conjugat(C)t²+conjugat(v)t³. În baza q, cifrele lui d(X) sunt v și C+conjugat(v), deoarece primul termen al lui d(X) se omogenizează prin înmulțire cu (1+t)². Primele patru poziții ale benzii sunt astfel

    0,   v,   C+conjugat(v),   inv₀(v²(d+v c²)+conjugat(C)).

Imediat după procesarea poziției a doua avem deja C+conjugat(v) în a treia. Nu trebuie inversată. Schimbăm temporar a treia poziție cu prima, despre care știm că este zero pe această ramură. Pasul al treilea aplică astfel identitatea, iar după schimbul înapoi adunăm la ultima poziție conjugata celei de-a treia plus v. Acel termen este tocmai conjugat(C).

În general, la pozițiile 3 și 4, indicatorul de ocolire este produsul dintre testul de zero cu două poziții mai devreme și testul de nenulitate imediat anterior. Dacă pozițiile 1 și 2 sunt ambele nule, prima cifră nenulă poate începe oricât de târziu. Pentru pozițiile aflate în fereastra de patru, dezvoltarea de mai sus cere doar v și eventual C+conjugat(v). Aceleași formule se aplică și pentru oprire. Indicatorul se șterge după schimbul invers din cele două controale restaurate. Niciun bit de ramură nu este furnizat programului.

## Măsurători

| Poziția în pas, VERIFIED | Dus T | Retur T | Ambele sensuri T |
|---|---:|---:|---:|
| 1 | 757 | 1.264 | 2.021 |
| 2 | 535 | 883 | 1.418 |
| 3 | 549 | 858 | 1.407 |
| 4 | 380 | 416 | 796 |
| Total | 2.221 | 3.421 | 5.642 |

[Recipisa](../receipts/jet_four.json) cuprinde 103.732 de intrări, 218.355.860 de verificări semn HMR–intrare și un vârf de 877 Q. La mijloc sunt încă 240 de rezultate de măsurare de plătit. Cele 648 de intrări sintetice includ 63 de ocoliri la poziția a treia și 56 la a patra. Niciunul dintre acești indicatori nu s-a activat în lotul ponderat inițial. Cele șase exemple suplimentare de salt au prima poziție problematică după acest prefix.

**Limita de integrare.** În [programul comun](joint_four.py) intrarea are primele patru coordonate t și ultimele 31 de cifre q deja pregătite. Programul de aici, luat separat, ajunge la primele patru cifre pornind de la momente, dar lasă sus 31 de coordonate t. Păstrarea acestor distincții este necesară pentru a nu omite etapa cu cost încă necunoscut.
