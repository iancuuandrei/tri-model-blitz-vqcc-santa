<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două erori de interpolare dau direct prima coloană

**VERIFIED pe cuvinte.** Locatorul monic D∗ și numărătorul A∗ coincid cu referința, iar returul reface toate cele 70 de momente pe 102.400 de probe ponderate, 664 dirijate și 14 istorice. În niciun pas nu construiesc banda de 35 de cifre. Din interfața de porți pornesc și 648 de intrări sintetice și cele șase cazuri suplimentare R13.

**VERIFIED pe porți, numai deschiderea.** Pe 103.732 de intrări am măsurat **376 T la dus și 1.044 T la retur, în total 1.420 T la 889 Q**. Toate cele 44.397.296 de perechi semn–intrare au trecut. Rămân 48 de semne la mijloc, achitate integral la retur. Zero erori de valoare, fază sau curățare.

**PROJECTED.** Restul circuitului rămâne deschis. Cele două programe cu durată aritmetică fixă depășesc bugetul chiar înaintea rutării. Nu am construit un decodor de concurs. `build=false`, `net_saving=null`.

## Harta și inversa

În F=GF(4096) aleg q=X²+X+2048 și rădăcina θ în extensia pătratică E. Pun t=(X+θ)/(X+θ̄). H este partea polinomială a produsului dintre q³⁵ și seria momentelor P/D. La ieșire verific D∗=X³⁵⁻ᵐD și A∗=X³⁵⁻ᵐ(q³⁵P+HD), după normalizarea comună. Rezultă H=A∗/D∗ mod q³⁵. Pun S=H(X(t))/(1+t) mod t³⁵. Pentru un polinom de grad declarat k, pălăria desemnează înmulțirea prin (1+t)ᵏ după substituție. Coeficienții opuși sunt conjugați. Cele 71 de cuvinte F de la gradul i sunt

    D[0…i], A[0…i−1], S[i…34]          D̂ S = Â mod tⁱ.

Păstrez sufixul intact până la consum. Coeficientul lui Xⁱ în D poate fi zero. Normalizez perechea prin Dᵢ dacă e nenul, altfel prin Aᵢ₋₁. Perechea începe la (1,0). Pentru i>0, coloana auxiliară de grade declarate i−1 și i−2 rezolvă

    D B + A G = σ qⁱ⁻¹.

În varianta compactă σ=1. Unicitatea vine din coprimalitate și din faptul că D și A nu pierd simultan gradul. [Rezolvitorul](check.py) elimină câte o poziție conducătoare. În p·y+r·x=z, dacă r are pivot și limitele sunt a,b, scad p←p+u Xᵃ⁻ᵇr, u=pₐ/rᵦ. Când pₐ=0 nu e nevoie de termenul deplasat. Ultima poziție din x modificat este zₐ₊ᵦ₋₁/rᵦ. Scot contribuția ei și cobor. La revenire adun u Xᵃ⁻ᵇy. Schimb rolurile ca să scurtez rândul deficitar sau cel mai lung dacă ambele sunt pline.

Notez R=(D̂ S+Â)/tⁱ. Pentru o coloană locală (U,V) actualizarea este

    D′ = D U + q G V,   A′ = A U + q B V,
    V̂/Û = D̂ R/(σ+t Ĝ R) mod tʰ.

Ultima formulă se obține din D̂·t(Ĝ S+B̂)=tⁱ(σ+t Ĝ R). La origine matricea este identitatea. Pentru doi pași iau r=R₀, s=R₁, p=D̂₀r, P=σp, W=σ(D̂₁r+D̂₀s)+pĜ₀r. La origine σ=1, P=r, W=s. Cei doi coeficienți ai raportului local sunt P/σ² și W/σ². Rezolv direct condițiile de conjugare

    a = P W̄ + P̄²,     c = N(P)+N(W),      b = aP
    Û = σ²(a + ct + ā t²),               V̂ = b + b̄ t.

Aici N(x)=x x̄ și aW+cP=b̄. Când a≠0, Ĵ=P̄+Pt și K=N(p) satisfac UK+VJ=N(a)q. Coloana auxiliară poate deci avansa cu (J,K), iar σ′=σN(a). Această formă accelerată păstrează și prefixul deja consumat al lui S. La capăt de bloc ocupă cel mult 211 cuvinte inclusiv coloanele redundante și scara, înainte de temporare. Varianta compactă reface prefixul din Â/D̂ și coloana din ecuația Bézout. Ea nu expune coada modificată ori prefixele de factori din R14.

La grade pare reunesc doi pași dacă încap și a≠0. Pentru P≠0, anularea lui a înseamnă W=P²/P̄, exact anularea celei de-a doua discrepanțe. Când nu pot grupa și R≠0, folosesc e=ord R, h=2e+1, V=qᵉ și primii e+1 coeficienți ai lui Û egali cu σ/(D̂ R/tᵉ) mod tᵉ⁺¹. Completez restul prin conjugare. Noua coloană auxiliară este qᵉ(D,A), cu σ neschimbat. La h=1 pot înmulți (U,V) și σ′ prin N(p) pentru a evita inversarea. Dacă R=0 la toată precizia rămasă, închid perechea cu X³⁵⁻ⁱ. Gradul ponderat scade cu h la reducerea inversă din [R12](../../free_width_arch_12/max_bridge/REPORT.md), deci un salt real încape. La oprire determinanții și unitatea lui D modulo q asigură coprimalitatea. Două perechi admisibile au determinant de grad sub 70 divizibil prin q³⁵, deci reprezintă același raport. Rădăcinile nenule permit citirea completării din ordinul lui D∗ la X.

**Retur local.** Reconstitui G′,B′ din noua pereche. Ordinul lui G′ la q dă e și perechea anterioară este proporțională cu (G′,B′)/qᵉ. Dacă e=0 și gradul curent este par, iau d=D′/G′ mod q. Când (D′+dG′)/q e unitate la q, erau doi pași simpli. Cobor direct prin ((D′,A′)+d(G′,B′))/q. Completez locurile eliberate cu coeficienții din Â′/D̂′. Nu păstrez alegerile. Toate aceste fragmente provin din același raport final. Returul compus rezolvă o singură împărțire cu numitor unitar la t=0, inclusiv după completare.

## Conectare și verificări

La origine pun f=[r=0], z=[a=0], d=a+z r̄²+f, b′=d(r+f s̄). Ies b′,d,c, f,z și cele 33 de poziții intacte. La z=0 se citește direct coloana. La f=1 avem d=1. La z=1 și f=0 avem d=r̄², c=0. În toate cazurile x=b′/d, r=x+f b′ și s=(b̄′+cr)/d. Calculez b′ din d·x la retur pentru a elibera la timp cele 24 de fire. Plătesc semnele lui c din cele două norme după refacerea lui s. Verific toți cei 854 de pini și o probă de fază pe cei 840 de pini inițiali. Continuarea primește exclusiv valorile acestor 854 de pini, inclusiv în cele 505 ocoliri. Din perechea finală refac și compar fiecare pin înainte de verificarea momentelor. După deschidere lucrez numai pe cuvinte.

[Recipisa](receipt.json) separă varianta accelerată de reluarea compactă. Pe cele 1.856 de intrări ponderate de grad 35 verificate compact sunt 35.264 de granițe identice în ambele sensuri. Toate loturile mici trec și prin această reluare. În lotul dirijat apar 57, 39 și 50 de salturi de 3, 5 și 7. Cele 324+324 construcții verifică ordinele prescrise la ambele capete, până la h=35. În lotul ponderat apar 378 de prefixe cu Dᵢ=0 și 379 cu D(0)=0. Am respins explicit trei intrări în afara domeniului, cu defect prea târziu sau locator terminal la zero ori la infinit.

## Cost pe ambele sensuri

Folosesc tarifele R13 de 42 și 99 T pe produs F și E, respectiv 102 și 228 T pe inversă. Tabelul tarifează formulele complete pe cuvinte. Nu însumez proba izolată pe porți cu aceleași operații pe cuvinte.

| Program fix, PROJECTED | Dus | Retur compus | Total |
|---|---:|---:|---:|
| 71 de cuvinte la granițe | 4.495.452 | 18.246 | 4.513.698 |
| Cu prefix și coloană suplimentară | 658.980 | 18.246 | 677.226 |

Numai refacerea coloanei costă 3.540.114 T în prima linie. În a doua, formarea alternativelor impare costă 293.784 T. La 889 Q, înlocuirea extracției și sintezei din [R15](../../free_width_arch_15/RESULTS.md) lasă strict sub 80.330,858 T pentru 300 B. Niciuna dintre linii nu încape. Nu am tarifat selecția coerentă, mutările condiționate, ștergerea fizică sau legătura spre nucleul final.

Chiar la grad 35 fără excepții, dacă emit numai pașii necesari, obțin 172.029 T, dintre care 47.040 T pentru actualizarea coloanei auxiliare. Rămân 124.989 T dacă ignor acest cost. Acest calcul diagnostic depășește bugetul întreg cu 44.658,142 T. Eliminarea izolată a coloanei nu ajunge.

În cele două programe fixe rezerv la fiecare grad și divizorul pentru saltul maxim, iar la gradele pare și blocul de două poziții. Pun unități în divizorii inactivi. Pentru defectul de lungime h, înmulțesc D cu coeficienții de la i în sus ai lui H mod qⁱ⁺ʰ. Partea omisă are grad sub 2i. Ajung 2(i+h) puncte F, verificate pentru h=2. La retur împart o fereastră de lungime n în două. Produsul încrucișat este Hankel și folosește n−1 puncte, prin Vandermonde transpusă. Recurența C(1)=1, C(n)=C(⌊n/2⌋)+C(⌈n/2⌉)+n−1 dă 182 produse și o inversă E.

Rangurile pe intrările reale impun 52.752 T pentru expunerea granițelor canonice după fiecare pereche la dus și retur, la 889 Q. La patru grade limita scade la 27.804 T. Am admis 37 de biți suplimentari pe graniță și primitive de minimum 42 T pentru maximum 12 dimensiuni binare noi. Limita presupune vizitarea acelorași granițe la retur. Împărțirea compusă evită această ipoteză. Următorul pas util este calculul direct al unui bloc de patru grade fără a materializa cele două perechi succesive.

**Proveniență.** [R11](../../free_width_arch_11/chair/fold.py) furnizează aritmetica F și hărțile de test. [R12](../../free_width_arch_12/chair/digit.py) și [max_pair24](../../free_width_arch_11/max_pair24/REPORT.md) furnizează tensorul, normele, împărțirea și simulatorul prin [deferred](../../free_width_arch_12/chair/deferred.py). [R13](../../free_width_arch_13/chair/TAPE.md) furnizează convenția de răsucire și [cazurile de salt](../../free_width_arch_13/receipts/distribution.json). [R14](../../free_width_arch_14/chair/RANK.md) descrie modelul de rang. Formulele proiective, citirea inversă, comenzile și programul local sunt derivate aici. Apache-2.0. [Predare](handoff.json). Rulare cu prefixul CPU prescris și `python -I -B ..\guard.py check.py`.
