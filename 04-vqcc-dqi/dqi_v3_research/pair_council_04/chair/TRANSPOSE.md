<!-- SPDX-License-Identifier: Apache-2.0 -->
# Evaluarea cofactorului cu produse comune

## Legătura cu Fᵣ

Fᵣ livrează s,p și C. După conversia în pozițiile a,b, cele două valori temporare sunt uC(a) și vC(b). Procedura din runda 3 folosea două împărțiri sintetice legate, apoi inversa lor, ca să obțină C(a) și C(b) și să lase toate cuvintele lui C intacte. Aici schimbăm programul de evaluare pentru exact aceleași intrări și ieșiri. Este o reducere de cost și când selecția este tratată ca o operație complet separată.

## 1. Transpunerea unui grup de produse

Cu F de ordin 4096, fie un calcul biliniar care dă simultan u x^(2ᵇ) pentru mai mulți indici b. Folosim descompunerile explicite din runda 2. Pentru fiecare b scriem

    u x^(2ᵇ) = Σᵢ fᵢ(u) gᵢ(x) γᵢ,ᵇ,

unde fᵢ,gᵢ sunt forme binare și γᵢ,ᵇ sunt constante de corp. Pentru coeficienți independenți wᵦ folosim asociativitatea produsului în corp și perechea nedegenerată Tr(uv). Orice formă fᵢ este Tr(uδᵢ) pentru un unic δᵢ. Înmulțind fiecare relație cu wᵦ, însumând și aplicând urma, obținem

    Σᵦ wᵦ x^(2ᵇ) = Σᵢ δᵢ gᵢ(x) · (Σᵦ Tr(γᵢ,ᵇ wᵦ)).

Numărul produselor taxate este același. Destinația este un cuvânt cu conținut inițial arbitrar. Construim fiecare paritate prin CX în firele de control existente și distribuim produsul unui singur CCX prin conjugare cu CX pe destinație. Controlul și destinația sunt disjuncte. Toate modificările de bază sunt inversate imediat.

[Programul de transpunere](transpose.py) construiește matricea Gᵢⱼ=Tr(2ⁱ·2ʲ) în baza de biți și inversa ei prin enumerarea celor 4.096 de elemente. Verifică porțile pe fiecare pereche de vectori de bază și pe 4.096 de combinații suplimentare cu ținte nenule sau arbitrare pe grup. [Registrul tensorilor](../receipts/transpose.json) cuprinde 18 forme de grup, 6.480 de produse de bază și 73.728 de cazuri suplimentare. Nu presupunem că aceste descompuneri sunt optime între toate circuitele.

## 2. Arborele în loc

Fie C monic de grad m=r−2. Nu materializăm termenul dominant. Adunăm x în Cₘ₋₁. Cele m cuvinte 0,…,m−1 devin nodurile unui arbore în care un copil j al lui k satisface j=k+2ᵇ. Procesăm părinții descrescător și adunăm într-un singur grup de produse suma tuturor copiilor înmulțiți cu puterea aferentă.

Fiecare coeficient ajunge la rădăcină cu exponentul egal cu suma diferențelor de pe drum, deci cu exponentul j. Termenul x adăugat în Cₘ₋₁ contribuie xᵐ. La rădăcină avem C(x). Cât timp valoarea este vie aplicăm transferul de 117 T. Parcurgem arborele în ordine inversă și anulăm termenul x. Fiecare grup este o involuție. Comparăm bit cu bit toate cele m cuvinte cu starea dinaintea operației. Niciun fir suplimentar nu este cerut de arbore. Transferul folosește până la 36 de fire, declarate separat. La m=1 rădăcina este C₀+x.

[Optimizatorul](trees4.py) enumeră grupurile care costă strict mai puțin decât produsele independente de 42 T. În orice arbore grupele cu părinți diferiți au mulțimi de copii disjuncte. Reciproc, o selecție de grupe disjuncte se extinde la un arbore prin atașarea fiecărui copil rămas la un părinte mai mic permis. Nu se pot forma cicluri. Programarea dinamică tratează cel mai mic copil rămas, fie singur, fie în fiecare grup fezabil care îl conține. Este exactă pentru familia de diferențe 2ᵇ și prețurile de grup disponibile. Nu restricționează forma altor descompuneri.

La m=33, un parcurs costă 1.071 T față de 1.344 T. În fiecare sens, facem câte un parcurs și o restaurare pentru fiecare dintre a și b. Repetăm la retur. Pe toate cele 17 niveluri economisim 8·1.752=14.016 T.

## 3. Actualizarea momentelor scurte

[Planificatorul](update4.py) a recompilat operațiile de tip g xʲ pentru lungimile impare efective m=1,3,…,33, cu cel mult trei cuvinte temporare. Reutilizează generatorul de grupuri din runda 2 pe un set diferit de lungimi. Am păstrat trei încercări determinate de semințe explicite. Rezultatul este un program executabil pentru fiecare lungime. Nu afirmăm optimalitate aici. Fiecare copil temporar este măsurat când ambii factori ai săi sunt încă vii, iar coeficientul fiecărui rezultat HMR se rambursează prin porți condiționate.

[Simulatorul](paired4.py) aplică explicit CX, CCX, CSWAP, HMR, Z și CZ condiționate pentru aceste programe și pentru evaluarea transpusă. Folosește același contract pentru perechi și verifică semnele HMR înainte de refolosirea firelor.

| În ambele sensuri | Runda 3 cu F₃ nou | Varianta transpusă cu același F₃ | Diferența în T |
|---|---:|---:|---:|
| Evaluări și scalări | 99.348 | 85.332 | −14.016 |
| Actualizări de momente | 44.976 | 39.864 | −5.112 |
| Restul modulelor cunoscute | 58.200 | 58.200 | 0 |
| Subtotal | 202.524 | 183.396 | −19.128 |

Domeniul măsurătorilor de lanț este precizat în [registrul integrării](../receipts/chain_transposed.json). Cifrele nu includ conversia inițială H și nici operațiile F₃₅ până la F₅. Contabilitatea care adaugă efectiv împărțirea și refacerea locatorului este separată.
