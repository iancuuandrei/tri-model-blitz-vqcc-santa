<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · 4.181 de istorii ale pivoților și 309.791 T la 889 Q

**VERIFIED, segment de la intrarea mixtă.** Circuitul de la patru coeficienți inițiali și 31 de cifre deja pregătite la fază și înapoi costă **309.791 T la 889 Q**. Am redus ambele sensuri cu 1.424 T, în total **2.848 T** față de [varianta R15 de aceeași lățime](../free_width_arch_15/receipts/narrow_weighted.json). Acest câștig se referă numai la aceeași interfață.

**PROJECTED.** Pentru 300 B mai încap strict sub **8.856,858 T**. Pentru 290 B trebuie eliminate încă **1.764,737 T** și pentru 285 B încă **7.075,535 T** înainte să plătim pregătirea celor 31 de cifre. [R17](../free_width_arch_17/RESULTS.md) reface interfața pe cuvinte, dar numai prima inversare normalizată din acea implementare cere 39.798 T. Nu există un scor nou al circuitului întreg.

[Rezultate](RESULTS.json) · [Dovezi](receipts) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## De ce sunt mai puține trasee decât sugera controlul inițial

Numim b o treaptă excepțională, f o recuperare, iar punctul un pas obișnuit din starea echilibrată. În [R15](../free_width_arch_15/receipts/paths.json) am testat 12.870 de trasee admisibile pentru automatul abstract. Acesta permitea o nouă creștere după o recuperare. [Analiza lui Q²ᵉ](../free_width_arch_15/neon_twostep/REPORT.md) arată că aritmetica este mai restrictivă.

Fie Q=X²+X+2048. La o excepție cu Qᵉ divizor exact al lui C≠0, împărțirile succesive prin Q lasă B fix și cresc dezechilibrul de e ori. Rezultatul C/Qᵉ este o unitate modulo Q. La fiecare pas de recuperare îl păstrăm fix și actualizăm numai B. Urmează exact e recuperări, apoi un pas obișnuit dacă mai există o treaptă. Imediat după o recuperare, C nu poate fi zero și nici divizibil prin Q.

Astfel, între două secvențe bᵉfᵉ există cel puțin un punct. Codificăm o asemenea secvență prin e piese consecutive de lungime doi și fiecare punct printr-o piesă de lungime unu. Codarea este bijectivă. Șiruri consecutive de piese duble formează o singură secvență. Fără oprire, 16 trepte dau Σᵢ binom(16−i,i)=1.597. Pentru o oprire la s între 1 și 16, ultimul pas anterior este obligatoriu obișnuit, deci rămân 16−s trepte libere. La s=17 nu există pași anteriori. În total sunt 4.181 de istorii, cu înălțime maximă 8. Un indice enumerativ separat cere 11 biți fără oprire sau 13 cu oprire. Aceste lungimi nu dau singure un circuit ieftin și nici o limită pentru codări care refolosesc datele.

### Realizarea fiecărei istorii

[Generatorul](chair/geometry.py) reconstruiește perechile în ordine inversă. Fără oprire începem cu (B₁,C₁)=(X,1). La oprirea de grad s începem cu (Bₛ,Cₛ)=(Xˢ,0). Aplicăm, spre grade mai mari,

    b     (B,C) ← (B,QC)
    f     (B,C) ← (QB+C,C)
    .     (B,C) ← (QC+αB,B)

Alegem α=X la prima treaptă deasupra unei opriri și α=1 în rest. B rămâne o unitate modulo Q. Pe o recuperare, C este unitate prin construcție. Numai treptele b readuc un factor Q în C. La pasul obișnuit, termenul QC are grad strict mai mare decât B, cu excepția primei trepte peste o oprire, unde α=X asigură gradul. Fiecare pereche are factor comun exact Xˢ, cu s=0 fără oprire.

O coborâre independentă, care nu primește alegerile generatorului, a recuperat toate istoriile. S-au verificat 15.494 tranziții după recuperări, cu zero încălcări. [Recipisă](receipts/geometry.json). Este o demonstrație pentru modelul polinomial al rezolvitorului. Nu pretindem că fiecare martor este un locator cu rădăcini simple în corpul de bază sau că are probabilitate nenulă în distribuția reală.

## Reducerea măsurată pe porți

1. **Un singur schimb pe toată lățimea unei trepte.** La ceasurile 15…3 folosim fₘ₊₁ calculat din istoricul comprimat. Pe ramura fₘ₊₁=1 știm deja că nu apare un eveniment nou. Testăm restul nul numai pe ramura complementară, apoi aplicăm o singură permutare inclusiv pe primele două cuvinte. Ridicarea unei opriri autentice se face înaintea testului. Pașii 2 și 1 păstrează detectorul scurt.
2. **Păstrarea celor patru biți de oprire.** Locatorul este același la cele două vizite. Calculăm o singură dată max(s−2,0), păstrăm acești patru biți la ieșire și în timpul scanării și îi curățăm la retur. [Simularea conectată](chair/linked.py) confirmă separat valoarea fiecărui bit din locatorul de referință, disjuncția registrelor și faptul că în această fereastră rămân exact 856 de fire vii între operații. Vârful global al segmentului rămâne 889.

| Modificare pe un sens, VERIFIED | T economisite |
|---|---:|
| Un calcul al opririi evitat | 982 |
| Permutări și comenzi mutate din rutare | 1.176 |
| Teste suplimentare de zero | −26 |
| Refacerea comenzilor din istoric | −708 |
| **Total pe sens** | **1.424** |

[Nucleul izolat](receipts/tight.json) costă 85.540 T la dus și 86.836 T la retur. S-au verificat 4.181 de martori de traseu, 3.325 de cazuri dirijate cu toate multiplicitățile și 103.078 de cazuri de referință. Intrările și ieșirile ultimelor două loturi au aceleași amprente ca în R15. Pentru martorii de traseu verificarea independentă aplică și sistemul inițial valorilor produse.

[Regresia pe opt suporturi](receipts/linked.json) folosește 2.768 de vectori de amplitudine. [Testul ponderat](receipts/weighted.json) folosește 102.400 de probe din distribuția wₖ² și verifică 419.328.000 de selectoare și 5.031.936.000 de contribuții binare. Amprentele pentru intrare, ieșire, suport, măști și fază sunt comparate exact cu R15. Am verificat toate cele 7.992.524.800 de perechi semn HMR–intrare din lotul ponderat. Zero erori de valoare, fază, selecție sau curățare. Toate aceste măsurători sunt locale.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale. Nu s-au construit fișiere de concurs, nu s-a lansat verificatorul oficial și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` verifică manifestul și legăturile cu R15. `./replay.ps1` adaugă testele scurte, iar `./replay.ps1 -Full` regenerează în memorie și compară toate recipisele.
