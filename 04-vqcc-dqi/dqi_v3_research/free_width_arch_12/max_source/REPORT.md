<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · O singură scară pentru retur și începutul sintezei

**VERIFIED pe cuvinte.** Din 70 de momente am obținut locatorul și numărătorul ponderat, am trecut prin [solverul pătratic R11](../../free_width_arch_11/max_place/check.py) și am refăcut exact intrarea. Pe 16 martori ponderați de grad 35, returul extracției folosește **17 inverse în extensie față de 33** la transportul lui n pe aceeași geometrie. Comparația privește exclusiv transportul scării.

**PROJECTED.** Chiar cu interpolare, produsele izolate costă **183.009 T** dus-întors înaintea inverselor. O limită inferioară condiționată de celulele descrise mai jos dă **152.544 T**, peste bugetele de 132.794 T și 148.726 T. Nu recomand construcția în această formă. [Cod](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json).

## Intrarea și factorul public

Pornesc de la pașii Hermite din [modelul #76](../../source76/stack/fixed_input/src/dqi_v8/v8_model.py) și [corecția diferențială](../../source76/stack/fixed_input/src/dqi_end/confluent_model.py) ale decodorului lui Syed Asad Ali și colaboratorilor, Apache-2.0. Aleg 17 locuri duble distincte și un singur capăt peste corpul de bază la infinit. În corpul F cu 4.096 elemente, θ²+θ=2048, αᵢ=θ+2i cu 2i eticheta binară pară, qᵢ=X²+X+κᵢ polinomul minim, Q=∏qᵢ și U=Q².

Pentru S=ΣsⱼX⁻ʲ⁻¹=P/D, G este partea polinomială a lui US. Atunci N=UP+GD are grad sub m=deg D. În fiecare loc, N/D și G au aceeași valoare și aceeași derivată. Cu L=Q/(X+αᵢ), identitatea U/(X+αᵢ)=(X+αᵢ)L² dă

    Fᵢ = Σ Lⱼ² s₂ⱼ          Gᵢ = Σ Lⱼ² s₂ⱼ₊₁
    Yᵢ = Gᵢ + αᵢ Fᵢ        Yᵢ′ = Fᵢ.

Aplic aceeași matrice publică 35×35 pe ambele parități. Ultimul rând folosește Qⱼ² și dă primele două momente f,g ale lui N/D la infinit. Verific inversa matricei prin eliminare.

## Anularea și returul

Pornesc nodul i cu (n,d,e)=cᵢ(Yᵢ,1,√Yᵢ′), c₀=1. La o pereche anterioară cu capete A,B evaluate în αᵢ și k=qⱼ(αᵢ), folosesc urma relativă Tr și

    L(a)=√Tr(a)       Sₖ(b)=√b+√k·√Tr(b)
    r=(d+A n)/k       n′=(n+B r)/k       d′=r
    e′=(e+L(A)n+Sₖ(B)r)/k.

Aici e² este derivata produsului nd. La compunerea celor două împărțiri, termenii cu nr se anulează. La nodul curent, pentru o pereche completă, scriu

    A=d/n,     v=e+L(A)n,     cᵢ₊₁=1/v,     B=(n cᵢ₊₁)².

La retur am deja z=1/cᵢ₊₁. Obțin n=√B·z, d=A n, e=z+L(A)n. Desfac perechile vechi și găsesc d=cᵢ. **Aceeași inversă** 1/d reface Yᵢ și √Yᵢ′ și devine z la pasul următor. Plătesc o inițializare și 16 inverse la granițele interne. Martorul care păstrează n are nevoie și de 17 inverse pentru √B. Capetele celor două execuții sunt identice.

Din c₁₇ aleg drept λ prima coordonată nenulă. Păstrez componenta înaltă și bitul de alegere. Pornesc la infinit cu λ(f,1,√g). Acolo k=1, iar pentru H=H₀+H₁X valoarea este H₁ și panta H₀. În locul lui L și Sₖ folosesc √H₀ și √(H₀+H₁). Dacă rămâne un grad, intrarea sintezei este exact (N,D)=(n,dX+e²/n). Inversa citește e=√(ND₀). După desfacerea pașilor de la infinit recuperez λ din d. Împreună cu λ, cei 13 biți păstrați refac c₁₇. Interfața are **865 biți de date**, lăsând 24 până la 889.

La epuizare înaintea perechii, n=e=0 și trec mai departe 1/d. După o jumătate, v=0 și trec 1/n. Sufixul de capete nule lasă la infinit un singur scalar în d sau n după paritate. Pornesc cu N=0, D egal cu acel scalar și aplic X pe pozițiile goale. La o poziție activă fac (N,D)←(D,qᵢN+H D). Rezultă exact (D⁎,N⁎)=sX³⁵⁻ᵐ(D,N) pentru o scară comună s. La retur m se citește din ordinul lui D⁎. Câtul D⁎/N⁎ modulo qᵢ reface capul activ și împărțirea exactă la qᵢ desface pasul.

Dacă pivotul nul contrazice tiparul de oprire, codul rezervat (componentă înaltă zero, selector unu) indică ruta Euclid pe X⁷⁰ și momentele inversate. Returul ei folosește U⁻¹ modulo D și împărțirea seriei. Această rezervă folosește temporare largi și rămâne netarifată.

## Legătura cu ieșirea

La fiecare rădăcină nenulă r, solverul produce Kᵤ(r)=N⁎(r)/(D⁎)′(r)=U(r)K(r). Înainte de masca binară a punctului compun evaluarea cu înmulțirea publică prin 1/U(r). Am verificat toate cele 49.140 de coloane binare și congruența Kᵤ=UK modulo D pe fiecare caz. Nu este necesară o împărțire polinomială suplimentară la ieșirea fizică. Returul solverului primește Kᵤ întreg. Costul controlerului de scanare modificat rămâne de măsurat.

## Preț și limită condiționată

În model, M și I sunt produsul și inversa în F, K și J analogii în extensie. Folosesc 42 T/M și 102 T/I ca în [R09](../../free_width_arch_09/chair/DUAL.md), 99 T/K ca în [interogarea simplă #76](../../source76/stack/code/confluent_ext.py), J=3M+I prin normă. Sunt tarife aritmetice izolate. Pe traseul complet de grad 35, interpolarea cere l+1 produse la adăugarea unui cap la un numitor de lungime l. La retur, termenul constant al acestuia dispare în câtul la qᵢ. Ajung l produse, unul dacă l=2. Am verificat toate lungimile pe cei 16 martori.

| S1+S2 | M | K | I | J |
|---|---:|---:|---:|---:|
| Dus interpolat | 1.040 | 473 | 1 | 34 |
| Retur interpolat | 1.005 | 508 | 1 | 51 |
| Ambele, înmulțiri directe | 3.270 | 981 | 2 | 85 |

Cu inverse separate rezultă **202.593 T** pentru varianta interpolată. Limita de mai jos presupune porturi generice independente, fără rezultate neliniare păstrate între celule. Fiecare coordonată F nouă costă minimum 42 T. Într-o interogare a unei perechi vechi admit orice prelucrare gratuită a controalelor, combinații F-liniare ale datelor și înmulțiri succesive control × dată de tip M sau K.

**O pereche veche cere minimum 294 T în acest model.** După scalări publice, în ambele sensuri scriu

    x′=x+a y,    y′=y+b x′,    w′=w+L(a)y+S(b)x′.

L și S sunt semiliniare pentru rădăcina pătrată, de rang 1 și 2 în oricare ordine. Pentru forma Tr(λx′+μy′+νw′), coeficienții pe x,y sunt g(b)=λ+μb+νS(b) și a g(b)+νL(a). Dacă (μ,ν)≠0, g variază. Diferențele mixte în a,b acoperă cele două dimensiuni din y, iar variația în b mai dă una pe x. Pentru λ singur rămân două. Deci avem șase coordonate noi.

Dacă produsele ar furniza exact șase, fiecare ieșire intermediară ar fi în spațiul final modulo datele inițiale. Primul produs poate acoperi cel mult două dimensiuni de variație, deci trebuie să dea x′ prin K. La al doilea produs, variația în b la a fix dispare pe x′=0. Multiplicatorul variază, astfel că operandul de date se anulează acolo. Pe x′=0, x=ay și termenul νL(a)y nu se poate obține liniar din y,ay dacă ν≠0. Rămâne y′, din nou un K.

Pentru a da o coordonată din w′ cu un M, pun y=0 dacă S este bijectivă sau x′=0 dacă L este bijectivă. Prin dualitatea urmei ar rezulta pentru o bijecție semiliniară T

    T(z)=u+v z+t(z)(r+s z),    t(z) în F.

Dacă s=0, variația z→c z cu c în F ar impune T(z) pe o dreaptă fixă, separând c de √c. Dacă s≠0, translatarea la r/s și aceeași variație impun T(z) în F·s z pentru orice z. O bijecție semiliniară cu automorfism netrivial nu păstrează toate dreptele, după compararea a doi vectori independenți, a sumei și a unei sume ponderate. Rămân trei K sau cel puțin șapte coordonate, la minimum min(297,294) T.

Cele 15 granițe interioare includ deja scalarea nodului următor. Cele cinci cuvinte în extensie (n,d,e,Y,g) devin (A,B,c,cY,cg). Toate cele zece coordonate F sunt noi în ambele sensuri. Variația lui Y,g separă ultimele două produse. Scriind d=An, e=1/c+L(A)n, diferențele mixte în n,c separă B=(nc)². Formele binare pe c și 1/c sunt independente prin exponenții distincți ±2ⁱ modulo 2²⁴−1 într-o dezvoltare a urmei absolute. Variația independentă a lui A,n încheie argumentul.

La infinit, trei coordonate noi apar pe pereche prin variația independentă a valorii și pantei. În sinteză, variațiile produsului HD cu H=1 sau X acoperă toate cele l+1 coordonate. Astfel limita pe sens este 136×294 + (15×10 + 17×3 + 663)×42 = **76.272 T**. O schimbare de reprezentare între perechi sau un circuit binar general iese din acest model.

## Reproducere și limite

[Experimentul](check.py) rulează cu prefixul CPU impus și `python -I -B ..\guard.py check.py`. Aritmetica și hărțile provin din [fold](../../free_width_arch_11/chair/fold.py). Rezultatele de referință intervin după retur. Loturile de 102.400 ponderate, 664 dirijate și 14 istorice trec integral fără rezervă. Recalcularea independentă a salturilor R09 dă 731 duble ponderate și lungimi 1…35 pe lotul dirijat. Au trecut și 25 de alegeri ale componentei înalte la scara finală ponderată. Patru cazuri sintetice cu pivoți singulari trec prin rezervă și refac toate cele 47 de ponderi. Vârful RSS al ultimei rulări a fost 141.557.760 de octeți.

Următorul test de lățime ar lega cei 13 biți rămași de [împărțirea cu 24 de auxiliari](../../free_width_arch_11/max_pair24/REPORT.md), la limita de 889 Q. Rămân de testat opririle coerente, rezerva, costul tuturor porților, semnele HMR, curățarea și scanarea integrată. Nicio măsurătoare de scor global. **build=false, net_saving=null.**
