<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Raportul par–impar al unei serii inversate

**VERIFIED pe cuvinte.** [Programul de extragere](chair/power_four.py) convertește 70 de momente la intrarea mixtă a [circuitului R14](../free_width_arch_14/RESULTS.md). Sunt exact patru coordonate t brute și 31 de poziții q pregătite. La întoarcere primește doar această intrare mixtă. Toate cele 103.732 de intrări au fost refăcute. Pe cele 102.944 de probe admise de circuit și pe sublotul de 102.400 de probe ponderate, amprentele intrărilor fizice coincid octet cu octet. Cele șase exemple suplimentare de salt și cele 648 de cazuri sintetice au fost verificate pe cuvinte.

**VERIFIED pe porți, prima serie normalizată.** Folosirea raportului par–impar economisește **28.512 T** față de inversarea prin puteri, pe aceeași intrare. Ambele operații au fost simulate pe toate cele 102.400 de probe ponderate, în 840 Q, fără qubiți auxiliari și fără HMR. Simularea verifică toate cuvintele la mijloc, faza aplicată și restabilirea tuturor biților.

| Primul bloc, VERIFIED | Dus T | Retur T | Total T |
|---|---:|---:|---:|
| [Puteri 3, 5 și 17](receipts/principal.json) | 34.155 | 34.155 | 68.310 |
| [Raport recursiv și interpolare](receipts/ratio.json) | 19.899 | 19.899 | **39.798** |

**VERIFIED, opt simulări separate.** [Programul tuturor lungimilor](chair/windows.py) a măsurat porțile de inversare la lungimile 32, 28, …, 4. Suma pe cele opt operații este 135.828 T. Intrările fiecăreia sunt deja normalizate. **PROJECTED.** Executarea acestor operații într-un singur circuit ar avea de adăugat construirea și retragerea cadrelor, normalizarea, controlul ramurilor, cele trei cifre terminale și legătura completă cu sinteza. Aceleași opt operații prin puteri ar necesita 202.752 T, conform numărării produselor. La 877 Q, chiar în bugetul optimist de 85.536,641 T rămas în R14 pentru 300 B, noua sumă depășește limita cu 50.291,359 T. Cele 28.512 T nu se scad dintr-un alt circuit.

[Rezultate](RESULTS.json) · [Testul de la momente](receipts/hybrid.json) · [Recipise](receipts) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256) · [Atribuiri](NOTICE)

## De la două programe Astra la patru cifre brute

[Prima contribuție](../free_width_arch_14/max_foldjet/REPORT.md) grupează câte trei cifre de control și transformă coada printr-o fracție liniară. [A doua](../free_width_arch_14/max_ratio/REPORT.md) separă părțile pare și impare într-un raport de polinoame. Folosesc aceeași separare direct pe inversa unei serii unitare, cu altă recurență. La finalul extracției pe cuvinte refac cele patru coordonate t brute prin inversa locală a primelor patru poziții din R14. La retur, reconstruiesc primele cifre din aceste patru coordonate fără să citesc alte poziții ale seriei inițiale.

Fie U=(aP+b)/(cP+d) cu ad+bc=1 în caracteristica doi. După îndepărtarea unei eventuale puteri tᵉ după regulile R14, c₀ și z=(cP+d)₀ sunt nenule. Atunci

    cU+a = 1/(cP+d)
    r = (cP+d)/z,      r₀=1.

Prima trecere scrie coeficienții pozitivi ai lui r descrescător peste P. Păstrez 1/z în poziția de capăt pe durata inversării. După inversarea lui r, refac U₀=(1/z+a₀)/c₀, apoi pozițiile pozitive în ordine crescătoare prin împărțire cu c. La întoarcere a și d schimbă rolurile. Calculele de cadre rămân pe cuvinte și au registre temporare neprețuite.

## O inversă care păstrează raportul

Pun s=t² și scriu r=X(s)+tY(s), cu X₀=1. Fie 1/r=U(s)+tV(s). Din termenii impari ai produsului rezultă XV=YU, deci

    θ = Y/X = V/U
    U = 1 / (X(1+sθ²)),      V=Uθ.

[Programul de porți](chair/ratio.py) scrie θ peste Y, înmulțește X prin 1+sθ², inversează recursiv seria mai scurtă și scrie V peste θ. La întoarcere inversează fiecare pas. Pătratul este polinomial, deci θ² are coeficienți nuli la indicii impari. Termenul constant al lui X rămâne implicit, iar firul care ține scara este neatins. La precizii impare, X are o poziție în plus. În calculul lui θ se ignoră numai această poziție superioară.

Pentru x←(1+tC)x păstrez C în alte fire. Împart x în k coeficienți inferiori și n−k superiori. Actualizez partea superioară, însumez contribuția celei inferioare, apoi o actualizez și pe aceasta. Cu j de la 0 la n−k−1 contribuția între jumătăți este

    zⱼ = Σᵢ Cₖ₋₁₊ⱼ₋ᵢ xᵢ,        0 ≤ i < k.

Împerecherea cu un vector y este produsul scalar dintre C și convoluția rev(x)·y. Cele n−1 puncte Vandermonde sunt suficiente. În rețeaua transpusă, coloanele care se anulează din cauza pătratului polinomial sunt omise. [Tabelul public](../free_width_arch_09/chair/defer13.py) e verificat la construcție, iar fiecare hartă este comparată cu tensorul de coeficienți înainte să fie folosită. Pentru lungimea 32 apar 201 produse la 99 T pe sens.

La lungimile mici alegem varianta cu costul mai mic între recurență și [puterile din R10](../free_width_arch_10/max_adapt/REPORT.md). Pentru o serie R cu R₀=1 și precizie sub 256, R²⁵⁶=1. Puterile succesive 3, 5 și 17 realizează R²⁵⁵. Fiecare strat de exponent p+1 are diagonală unu pe pozițiile pozitive. Se actualizează descrescător termenii cu indicii j și i−pj, amândoi sub i pentru j≥1. Returul este ascendent. Dacă p≥n, stratul respectiv poate fi omis.

## Costul măsurat pe fiecare lungime

[Opt simulări separate](receipts/windows.json) folosesc aceleași 102.400 de probe din distribuția wₖ². Pentru o poziție activă, coeficienții de la intrare sunt calculați pe cuvinte prin înmulțire polinomială, verificând cifrele cu banda R13. Când un bloc depășește gradul intrării, în acea poziție testăm seria unitate. Alegerea datelor are loc numai la construirea probelor. Circuitul fiecărei lungimi aplică același program tuturor registrelor. Nu am tarifat o comandă de ocolire prin acest test.

| Lungime | Poziții active | Serie unitate la pozițiile inactive | T dus și retur |
|---|---:|---:|---:|
| 32 | 102.400 | 0 | 39.798 |
| 28 | 102.400 | 0 | 31.878 |
| 24 | 102.400 | 0 | 24.948 |
| 20 | 102.400 | 0 | 18.216 |
| 16 | 102.399 | 1 | 11.682 |
| 12 | 102.194 | 206 | 6.732 |
| 8 | 95.752 | 6.648 | 2.376 |
| 4 | 47.133 | 55.267 | 198 |

Sunt 757.078 apariții active în total, identic cu numărul de blocuri regulate din extragerea pe cuvinte. Testele au verificat valoarea, faza și returul la fiecare lungime. Calculul individual folosește numai CX și CCX, cu o probă Z la granița centrală și zero măsurări HMR. Fiecare dintre cele opt simulări include exact 840 de fire.

## Domeniu și reproducere

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale. Nu există un scor nou. Nu s-au construit fișiere de concurs, nu s-a lansat verificarea oficială și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul și legăturile cu datele precedente. `./replay.ps1` adaugă două teste scurte. `./replay.ps1 -Full` regenerează în memorie și compară exact toate cele patru recipise. Sunt două cozi CPU comune cu studiile anterioare.
